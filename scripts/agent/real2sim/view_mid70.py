"""Livox MID-70 desktop viewer. Run with mjlab_training/.venv/bin/python."""
import math
import signal
import socket
import struct
import subprocess
import threading
import time
import zlib
from collections import deque
from contextlib import contextmanager
from functools import lru_cache

import glfw
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont


PEER = ('192.168.10.19', 65000)
BG, PANEL, LINE = '#09121d', '#101f2e', '#233545'
WHITE, MUTED, MINT, AMBER = '#e9f4ff', '#99b1c7', '#50e3bd', '#ffbc68'
VIEWS = ['侧视', '俯视', '三维']
RANGES = [1., 2., 4., 8.]
WINDOWS = [50, 100, 200, 500]


@contextmanager
def local_address():
    # Only change the active wired session on this bench. Leave saved profiles untouched.
    def network(*args):
        return subprocess.check_output(['nmcli', *args], text=True).strip()

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
        route.connect(PEER)
        ip = route.getsockname()[0]
    if ip.startswith('192.168.10.'):
        yield ip
        return
    if network('-g', 'GENERAL.CONNECTION,IP4.ADDRESS', 'device', 'show', 'eno1').splitlines() != [
            'codex-jetson-temporary', '10.42.0.1/24']:
        raise RuntimeError('请先给雷达网口分配 192.168.10.x/24 地址')
    network('device', 'modify', 'eno1', 'ipv4.method', 'manual',
            'ipv4.addresses', '10.42.0.1/24,192.168.10.222/24')
    try:
        time.sleep(.7)
        yield '192.168.10.222'
    finally:
        if '192.168.10.222/24' in network('-g', 'IP4.ADDRESS', 'device', 'show', 'eno1'):
            network('device', 'reapply', 'eno1')


# Livox SDK Communication Protocol v1, general commands and Cartesian data type 2.
def crc16(data):
    crc = 0x4c49
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x8408 if crc & 1 else 0)
    return crc


def crc32(data):
    return zlib.crc32(data, 0x564f580a)


def stream(ip, samples, stop):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as cmd, \
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as data:
        cmd.bind((ip, 0))
        data.bind((ip, 0))
        cmd.settimeout(.5)
        data.settimeout(1.)
        seq = 0

        def request(code, payload=b''):
            nonlocal seq
            seq = (seq + 1) % 65536
            head = struct.pack('<BBHBH', 170, 1, 15 + len(payload), 0, seq)
            frame = head + struct.pack('<HBB', crc16(head), 0, code) + payload
            cmd.sendto(frame + struct.pack('<I', crc32(frame)), PEER)
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                ack, src = cmd.recvfrom(1400)
                if src[0] != PEER[0] or len(ack) < 16 or ack[4] != 1 or ack[9:11] != bytes([0, code]):
                    continue
                if crc16(ack[:7]) != int.from_bytes(ack[7:9], 'little') or \
                        crc32(ack[:-4]) != int.from_bytes(ack[-4:], 'little'):
                    continue
                if ack[11]:
                    raise RuntimeError(f'雷达拒绝命令 {code}')
                return ack[11:-4]
            raise TimeoutError

        ports = struct.pack('<HHH', data.getsockname()[1], cmd.getsockname()[1], 0)
        request(1, socket.inet_aton(ip) + ports)
        try:
            if request(3)[1] != 1:
                raise RuntimeError('雷达尚未就绪')
            request(4, b'\x01')
            try:
                beat = time.monotonic()
                previous = 0
                while not stop.is_set():
                    packet, src = data.recvfrom(1600)
                    now = time.monotonic()
                    if src[0] != PEER[0]:
                        continue
                    if len(packet) != 1362 or packet[9] != 2:
                        raise RuntimeError('需要单回波直角坐标点云')
                    timestamp = int.from_bytes(packet[10:18], 'little')
                    # Discard buffered packets from an earlier session on a clock jump.
                    if previous and not 0 < timestamp - previous < 100_000_000:
                        samples.clear()
                    previous = timestamp
                    samples.append((now, packet))
                    if now - beat > .7:
                        request(3)
                        beat = now
            finally:
                request(4, b'\x00')
        finally:
            request(6)


def receive(ip, samples, stop):
    while not stop.is_set():
        try:
            stream(ip, samples, stop)
        except (OSError, RuntimeError) as exc:
            print(f'{exc}，等待重连', flush=True)
            stop.wait(1)


def points(packets):
    # Each point contains three signed millimetre coordinates, reflectivity and tag.
    raw = np.frombuffer(b''.join(packets), np.uint8).reshape(-1, 1362)
    xyz = raw[:, 18:].reshape(-1, 14)[:, :12].copy().view('<i4')
    return xyz[(xyz != 0).any(axis=1)].astype(np.float32) * .001


@lru_cache
def font(size):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', size)


class Viewer:
    def __init__(self):
        self.views = [0, 1, 2]
        self.range_id, self.window_id = 2, 1
        self.pitch, self.az, self.el = 0, .55, .52
        self.paused = self.slice = False
        self.drag = None
        self.cursor = (0, 0)
        self.buttons = []
        self.xyz = np.empty((0, 3), dtype=np.float32)
        self.palette = [tuple(map(int, rgb)) for rgb in np.vstack((
            np.linspace((83, 136, 255), (50, 230, 203), 128),
            np.linspace((50, 230, 203), (255, 189, 79), 128)))]

    def click(self, x, y):
        for (l, t, r, b), action in self.buttons:
            if l <= x <= r and t <= y <= b:
                if action == 'pause':
                    self.paused = not self.paused
                elif action == 'range':
                    self.range_id = (self.range_id + 1) % len(RANGES)
                elif action == 'window':
                    self.window_id = (self.window_id + 1) % len(WINDOWS)
                elif action == 'slice':
                    self.slice = not self.slice
                elif action in (-1, 1):
                    self.pitch = max(-45, min(75, self.pitch + action))
                elif action == 'reset':
                    self.pitch, self.az, self.el = 0, .55, .52
                elif action == 'rotate':
                    self.drag = x, y
                else:
                    i = self.views.index(VIEWS.index(action))
                    self.views[0], self.views[i] = self.views[i], self.views[0]
                return

    def move(self, x, y):
        self.cursor = x, y
        if self.drag:
            self.az += (x - self.drag[0]) * .009
            self.el = max(-1.5, min(1.5, self.el + (y - self.drag[1]) * .009))
            self.drag = x, y

    def draw(self, width, height, samples, now):
        image = Image.new('RGB', (width, height), BG)
        draw = ImageDraw.Draw(image)
        self.buttons = []
        window = WINDOWS[self.window_id]
        fresh = samples and now - samples[-1][0] < .5
        if not self.paused:
            packets = [p for ts, p in samples if ts >= now - window * .001]
            self.xyz = points(packets) if packets else np.empty((0, 3), dtype=np.float32)
        dirty = fresh and samples[-1][1][4] & 0xc0
        status = '等待雷达连接' if not fresh else '前窗遮挡或脏污' if dirty else '实时接收'
        radius = RANGES[self.range_id]

        def label(x, y, text, color=WHITE, size=16, anchor='lm'):
            draw.text((x, y), text, fill=color, font=font(size), anchor=anchor)

        def button(x, w, text, action, active=False):
            box = (x, 72, x+w, 108)
            draw.rounded_rectangle(box, 7, fill='#143c40' if active else PANEL,
                                   outline=MINT if active else LINE)
            label(x+w/2, 89, text, MINT if active else WHITE, 15, 'mm')
            self.buttons.append((box, action))

        label(22, 32, 'MID-70', MINT, 26)
        label(140, 32, '安装视图', WHITE, 21)
        label(252, 34, PEER[0], MUTED)
        label(width-185, 33, f'{len(self.xyz):,} 个非零点', MUTED, 16, 'rm')
        label(width-24, 32, '●  '+status, MINT if fresh and not dirty else AMBER, 17, 'rm')
        button(20, 108, '继续播放' if self.paused else '暂停画面', 'pause', self.paused)
        button(140, 110, f'范围  {radius:g} m', 'range')
        button(262, 136, f'累积  {window} ms', 'window')
        button(410, 155, '侧视  中间 ±30 cm' if self.slice else '侧视  全宽', 'slice', self.slice)
        button(width-352, 40, '−', -1)
        label(width-231, 89, f'下倾补偿  {self.pitch}°', WHITE, 16, 'mm')
        button(width-150, 40, '+', 1)
        button(width-98, 78, '复位', 'reset')

        # Undo downward tilt around the sensor's lateral axis for display only.
        a = math.radians(self.pitch)
        x0, y, z0 = self.xyz.T
        x = x0*math.cos(a) + z0*math.sin(a)
        z = z0*math.cos(a) - x0*math.sin(a)
        colors = np.clip(128 + z*180/radius, 0, 255).astype(np.uint8)
        split, mid = int(width*.64), (height+70)//2
        panels = [(20, 126, split-6, height-56), (split+6, 126, width-20, mid-6),
                  (split+6, mid+6, width-20, height-56)]
        for index, (l, t, r, b) in enumerate(panels):
            v = self.views[index]
            draw.rounded_rectangle((l,t,r,b), 12, PANEL, outline=LINE)
            label(l+16, t+23, VIEWS[v], WHITE, 18)
            hint = ['上方为高处', '上方为左侧', '拖动旋转'][v] if index == 0 else '点击放大'
            label(r-16, t+23, hint, MUTED, 14, 'rm')
            if index:
                self.buttons.append(((l,t,r,b), VIEWS[v]))
            elif v == 2:
                self.buttons.append(((l,t,r,b), 'rotate'))
            left, right, top, bottom = l+48, r-20, t+48, b-35
            cy = (top+bottom)/2
            scale = (right-left)/radius
            if v != 2:
                step = radius / (8 if not index else 4)
                count = int((bottom-cy)/(scale*step))
                for i in range(-count, count+1):
                    sy = cy - i*scale*step
                    draw.line((left,sy,right,sy), '#436174' if i == 0 else LINE)
                    label(left-7, sy, f'{i*step:g}', MUTED, 12, 'rm')
                for i in range(round(radius/step)+1):
                    sx = left + i*scale*step
                    draw.line((sx,top,sx,bottom), LINE)
                    label(sx, bottom+16, f'{i*step:g}', MUTED, 13, 'mm')
                u, w = left + x*scale, cy - (z if v == 0 else y)*scale
                draw.polygon([(left-4,cy-6),(left+6,cy),(left-4,cy+6)], fill=WHITE)
            else:
                scale = min(right-left, bottom-top)*.76/radius
                ca, sa, ce, se = math.cos(self.az), math.sin(self.az), math.cos(self.el), math.sin(self.el)

                def project(f, s, h):
                    f = f - radius/2
                    return ((left+right)/2 + scale*(ca*f-sa*s),
                            cy - scale*(se*(sa*f+ca*s)+ce*h))

                for k in np.linspace(0, radius, 9):
                    draw.line((*project(k,-radius/2,0), *project(k,radius/2,0)), LINE)
                    draw.line((*project(0,k-radius/2,0), *project(radius,k-radius/2,0)), LINE)
                for name, end, color in [('前',(.22,0,0),AMBER),('左',(0,.22,0),MINT),('上',(0,0,.22),'#89acff')]:
                    p = project(*(q*radius for q in end))
                    draw.line((*project(0,0,0), *p), color, 2)
                    label(*p, name, color, 13, 'mm')
                u, w = project(x,y,z)

            visible = (u>=left)&(u<=right)&(w>=top)&(w<=bottom)&(x>=0)&(x<=radius)
            if not v and self.slice:
                visible &= abs(y) <= .30
            px, py = u[visible].astype(int), w[visible].astype(int)
            # Group by colour to draw the whole cloud without a Python loop per point.
            bins = colors[visible] // 8
            order = np.argsort(bins, kind='stable')
            coords = np.column_stack((px, py))[order]
            for j, group in enumerate(np.split(coords, np.cumsum(np.bincount(bins))[:-1])):
                if len(group):
                    draw.point(group.ravel().tolist(), fill=self.palette[j*8+4])
                    if not index:
                        group[:,1] += 1
                        draw.point(group.ravel().tolist(), fill=self.palette[j*8+4])
            if self.paused or not fresh:
                label((l+r)/2, t+23, '已暂停' if self.paused else '无数据', AMBER, 15, 'mm')
            mx, my = self.cursor
            if index == 0 and v != 2 and left <= mx <= right and top <= my <= bottom:
                draw.line((left,my,right,my), '#7594ac')
                draw.line((mx,top,mx,bottom), '#7594ac')
                axis = '高度' if v == 0 else '左向'
                value = f'前方 {(mx-left)/scale:.2f} m    {axis} {(cy-my)/scale:+.2f} m'
                tx = max(left, min(mx+10, right-236))
                ty = my-37 if my > top+37 else my+8
                draw.rounded_rectangle((tx,ty,tx+236,ty+29), 5, BG, outline=LINE)
                label(tx+118, ty+14, value, MINT, 14, 'mm')

        label(22, height-28, '单位  m     原点为雷达中心     横轴向前', MUTED, 15)
        label(width/2-92, height-28, '低', MUTED, 14)
        for i in range(144):
            draw.line((width/2-68+i,height-32,width/2-68+i,height-24), self.palette[i*255//143])
        label(width/2+85, height-28, '高', MUTED, 14)
        label(width-20, height-28, '下倾补偿仅用于显示，调至地面水平', MUTED, 15, 'rm')
        return image


def main():
    if not glfw.init():
        raise RuntimeError('请在桌面会话中运行')
    stop = threading.Event()
    samples = deque(maxlen=650)
    viewer = Viewer()
    try:
        window = glfw.create_window(1280, 800, 'Livox MID-70 | 实时点云', None, None)
        if not window:
            raise RuntimeError('无法打开点云窗口')
        glfw.set_window_size_limits(window, 980, 620, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glPixelZoom(1, -1)

        def mouse(win, button, action, mods):
            if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
                viewer.click(*glfw.get_cursor_pos(win))
            else:
                viewer.drag = None

        glfw.set_mouse_button_callback(window, mouse)
        glfw.set_cursor_pos_callback(window, lambda win, x, y: viewer.move(x, y))
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        with local_address() as ip:
            reader = threading.Thread(target=receive, args=(ip, samples, stop), daemon=True)
            reader.start()
            try:
                while not stop.is_set() and not glfw.window_should_close(window):
                    start = time.monotonic()
                    width, height = glfw.get_framebuffer_size(window)
                    if width and height and not glfw.get_window_attrib(window, glfw.ICONIFIED):
                        image = viewer.draw(width, height, list(samples), start)
                        GL.glViewport(0, 0, width, height)
                        GL.glWindowPos2i(0, height)
                        GL.glDrawPixels(width, height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, image.tobytes())
                        glfw.swap_buffers(window)
                    glfw.wait_events_timeout(max(.001, .05-(time.monotonic()-start)))
            finally:
                stop.set()
                reader.join(timeout=3)
    finally:
        glfw.terminate()


if __name__ == '__main__':
    main()
