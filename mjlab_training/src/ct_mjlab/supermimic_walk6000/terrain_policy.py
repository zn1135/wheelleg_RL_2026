"""单个共享参数的轮腿策略。网络输入不含地形编号、地面高度或物理真值。"""
from pathlib import Path

import torch
from torch import nn

from ct_mjlab.rsl_rl.algorithms.symmetry import mirror_action, mirror_obs
from ct_mjlab.supermimic.networks import mlp
from ct_mjlab.wheel_odometry import WHEEL_ODOMETRY

CONTRACT = 'walk6000-supermimic-course-v1'
PARKING_CONTRACT = 'walk6000-supermimic-course-brake-v1'
DIRECT_CONTRACT = 'walk6000-supermimic-course-direct-v2'
AUTO_STOP_PROFILE = 'direct-height-stop-v2'
MEMORY = 125 + 8 + 6
RADIUS = WHEEL_ODOMETRY['radius_m']
HALF_AXLE = .2084


def sensors(obs):
    return torch.cat((obs[:, :6], obs[:, 9:19]), 1)


def leg_height(x):
    # 本车四髋闭链，仅估算轮子支撑时的高度，腾空时不能用来判跳高。
    flex = ((x[:, 6]-x[:, 7]-x[:, 8]+x[:, 9])*.25).clamp(-.14, .61)
    return ((.13479691*flex-.05725852)*flex-.28684338)*flex+.33710113


def auto_stop(height, estimated, reference, rolling):
    # 升降中按较高的一侧限幅。只用指令、髋角估高和轮速，不读仿真真值。
    high = torch.maximum(height,estimated)
    limit = 1.75 + 32.*(.35-high).clamp(0.,.06) + .9*(reference.abs()-1.25)
    # 高位原地也会前漂。沿用轮速反馈，限制其对内部参考的修正量。
    weight = ((height-.30)/.04).clamp(0.,1.)
    hold = weight*(-1.4*rolling-.10).clamp(-.12,.12)
    return limit.clamp(.9,4.), hold


class CourseActor(nn.Module):
    def __init__(self):
        super().__init__()
        # 150 个已有通道 + 运动参考、起跳相位与误差。只计算一套共享权重。
        # 保留已学会的平衡特征，更新同一个策略的增量输出层。
        self.low_brake = False
        self.stop_decel = None  # 仅在直连仿真试驾时覆盖，训练和导出沿用原限幅。
        self.net = mlp(162, (256, 128), 6, normalized=True).requires_grad_(False)
        self.delta = nn.Sequential(nn.Linear(128+25+12, 96), nn.SiLU(), nn.Linear(96, 6))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.register_buffer('basis', torch.tensor([1., -1., 0., -1., 1., 0.]), persistent=False)
        self.register_buffer('limit', torch.tensor([6., 6., 15., 6., 6., 15.]), persistent=False)
        obs = mirror_obs(torch.arange(1., 26.))
        ctx = torch.arange(151., 163.) * torch.tensor([1., -1., 1., 1., 1., -1., 1., 1., 1., 1., 1., 1.])
        feature = torch.cat([obs.sign()*(obs.abs()+25*i) for i in range(6)]+[ctx])
        for name, mapping in (('feature', feature), ('motor', mirror_action(torch.arange(1., 7.)))):
            self.register_buffer(name+'_idx', mapping.abs().long()-1, persistent=False)
            self.register_buffer(name+'_sign', mapping.sign(), persistent=False)
        self.register_buffer('thrust', torch.tensor([-2.85,5.,0.,2.85,-5.,0.]), persistent=False)
        self.register_buffer('fold', torch.tensor([1.8,-3.,0.,-1.8,3.,0.]), persistent=False)
        self.register_buffer('roll', torch.tensor([-1.,1.,0.,-1.,1.,0.]), persistent=False)
        self.register_buffer('delta_scale', torch.tensor([1.,1.,2.,1.,1.,2.]), persistent=False)
        self.memory = None

    def initialize(self, path):
        data = torch.load(path, map_location='cpu', weights_only=True)
        if data['contract'] != 'walk6000-supermimic-height-start-wheel-feedback-v2':
            raise ValueError('Expected the verified single low-speed actor')
        weights = data['actor']
        weights['net.0.weight'] = torch.nn.functional.pad(weights['net.0.weight'], (0, 12))
        self.net.load_state_dict({k.removeprefix('net.'):v for k,v in weights.items()})

    def network(self, features):
        other = features.index_select(1, self.feature_idx) * self.feature_sign
        inputs = torch.cat((features, other))
        hidden = self.net[5](self.net[4](self.net[3](self.net[2](self.net[1](self.net[0](inputs))))))
        out = self.net[-1](hidden)
        correction = self.delta(torch.cat((hidden, inputs[:, :25], inputs[:, -12:]), 1))
        # 局部反馈共用 256/128 主干、一次镜像推理，不切换模型。
        left, right = torch.cat((out,correction),1).chunk(2)
        a, b = left.chunk(2,1)
        c, d = right.chunk(2,1)
        return (.5 * (a + c.index_select(1, self.motor_idx) * self.motor_sign),
                .5 * (b + d.index_select(1, self.motor_idx) * self.motor_sign))

    def forward(self, sensor, command, memory):
        hist = memory[:, :125]
        v, w, trim, avg, integral, yaw_i, age, ready = memory[:, 125:133].unbind(1)
        previous = memory[:, 133:]
        vx, wz, height = command.unbind(1)
        # 高于实体支撑行程的单个脉冲触发一次预压、蹬伸、收腿和落地。时钟来自指令。
        age = torch.where(age > 0., (age+1.)*(age < 262.), (height > .45).float())
        t = age - 141.
        armed = age > 0.
        flight = (t >= 0.) & (t < 100.)
        push = (t >= 0.) & (t < 13.)
        tuck = (t >= 13.) & (t < 27.)
        jump = push | tuck
        zref = torch.where(armed, torch.where(t < 0., .203, .262), height.clamp(.182, .367))
        estimated = leg_height(sensor)
        accel = torch.where(vx.abs() <= .5, .012, .020)
        auto = self.low_brake and self.stop_decel == 'auto'
        if self.low_brake:
            released = (vx == 0.) & (wz == 0.) & ~armed
            # 只修正低位停车时的内部参考，起跳期间不使用触地滚动假设。
            rolling = (sensor[:,12]-sensor[:,15]) * (.5*RADIUS/.05)
            stop = (vx.abs()<.05) & (wz.abs()<.05) & ~armed
            gain = ((.25-height)/.04).clamp(0.,1.)
            vx = vx + stop*gain*(-1.4*rolling).clamp(-.08,.08)
            if auto:
                limit,hold = auto_stop(height,estimated,v,rolling)
                active = released & (height >= .26)
                accel = torch.where(active,limit*.01,accel)
                # 快停稳时复用速度积分项，抵消慢速滚动。重新起步前清掉停车补偿。
                slow = v.abs() <= .15
                parking_i = torch.where(active & slow,
                    (integral-.01*avg*(avg.abs()<.08)).clamp(-.12,.12),0.)
                vx = torch.where(active,(hold+parking_i).clamp(-.15,.15),vx)
                integral = torch.where(~active & slow & (height>=.26),0.,integral)
                self.brake_info = torch.stack((estimated,rolling,limit,vx),1)
            elif self.stop_decel is not None:
                accel = torch.where(released,self.stop_decel*.01,accel)
        v = v + (vx-v).clamp(-accel, accel)
        w = w + (wz-w).clamp(-.18, .18)
        encoder = (sensor[:, 12] - sensor[:, 15]) * (.5 * RADIUS / .05)
        avg = avg + .15*(encoder-avg)
        yaw = sensor[:, 2]*4.
        # 双轮相反轴向。去掉匀速滚动分量后，低速平衡特征可以在更大的速度范围复用。
        error = v-avg
        spinning = ((w.abs()-3.)/4.).clamp(0., 1.)
        steady = (vx.abs() > .05) & (error.abs() < .23) & ((v-vx).abs() < .02) & ~armed
        integral = torch.where(vx.abs() > .05, (integral + steady*.004*error.clamp(-.08,.08)).clamp(-.15,.15), 0.)
        yaw_i = torch.where(wz.abs() > .05, (yaw_i+.005*(w-yaw).clamp(-.4,.4)).clamp(-.55,.55), 0.)
        # 停车修正已计入内部速度，不能再次叠加到轮速目标。
        if auto:
            integral = torch.where(active,parking_i,integral)
        u = v*(1.125-.735*spinning) + (torch.where(active,0.,integral) if auto else integral)
        omega = w*(1.05+.07*spinning+.085*spinning*v.abs().clamp(max=1.)) + yaw_i + .35*(w-yaw).clamp(-1.,1.)
        left, right = (u-HALF_AXLE*omega)/(RADIUS*10.), (-u-HALF_AXLE*omega)/(RADIUS*10.)
        command_v = (v-u).clamp(-.6, .6)
        command_w = torch.zeros_like(w)
        rollrate = sensor[:, 0]+(.72*spinning)*sensor[:, 3]*sensor[:, 2]
        pitchrate = sensor[:, 1]+(.72*spinning)*sensor[:, 4]*sensor[:, 2]
        gyro = torch.stack((rollrate,pitchrate,sensor[:, 2]-.25*w),1)
        requested = torch.stack((command_v*2., command_w*.25, zref.clamp(.186,.30)*5.),1)
        velocity = torch.stack((sensor[:, 10],sensor[:, 11],sensor[:, 12]-.5*left,
                                sensor[:, 13],sensor[:, 14],sensor[:, 15]-.5*right),1)
        obs = torch.cat((gyro,sensor[:, 3:6],requested,sensor[:, 6:10],velocity,previous),1)
        hist = torch.where(ready[:,None]>0.,torch.cat((hist[:,25:],obs),1),obs.repeat(1,5))
        dz = estimated-zref
        trim = torch.where(t==0.,0.,(trim+.32*dz.clamp(-.04,.04)).clamp(-1.5,1.5))
        catch = torch.minimum((t-46.)/8., (77.-t)/8.).clamp(0.,1.)
        features = torch.stack((v/3., w/12., (zref-.27)*10., error.clamp(-2.,2.), trim,
            (w-yaw).clamp(-2.,2.), dz.clamp(-.1,.1)*10., armed, push, tuck, catch, flight),1)
        residual, correction = self.network(torch.cat((obs,hist,features),1))
        # 对稳态只作细调，陀螺或轮速突变时保留克服障碍的动作余量。
        impact = (sensor[:,1].abs()*1.7 + sensor[:,3].abs()*1.4 + dz.abs()*2. - .105).clamp(0.,1.)
        authority = torch.where(armed, .035 + .08*catch, .065 + .20*spinning + .82*impact)
        change = correction.tanh() * self.delta_scale
        residual = residual + authority[:,None]*change
        base = (residual + trim[:,None]*self.basis).clamp(-3.,3.)
        zero = torch.zeros_like(v)
        wheels = torch.stack((zero,zero,left,zero,zero,right),1)
        regular = base - catch[:,None]*1.65*self.basis
        # PD 目标前馈给出蹬伸、收腿的主要行程，网络每拍仍能修正六路输出。
        thrust = torch.where(push[:,None],self.thrust,self.fold)
        action = torch.where(jump[:,None],thrust+.025*residual.tanh()+.06*change,regular)
        # 起跳时抵消前后髋的响应差。腾空期间依据俯仰与角速度调整轮子反作用力矩。
        pitch = sensor[:, 3]
        balance = (32.*(pitch+.025) + 2.4*sensor[:,1]).clamp(-5.,5.)
        kick = -2.30+.59*v
        midair = (t>=0.) & (t<54.)
        adjust = torch.where(push,kick,balance)
        spin = torch.stack((zero,zero,adjust,zero,zero,-adjust),1)
        action = torch.where(midair[:,None] & (self.basis==0.),spin+.015*residual.tanh()+.032*change,action)
        action = action + (spinning*sensor[:,4])[:,None]*self.roll
        action = (action+wheels).clamp(-self.limit,self.limit)
        state = torch.stack((v,w,trim,avg,integral,yaw_i,age,torch.ones_like(v)),1)
        return action, torch.cat((hist,state,base),1), flight, zref, change

    def reset(self, done=None):
        if done is None:
            self.memory = None
        elif self.memory is not None:
            self.memory = self.memory.masked_fill(done[:,None],0.)

    @torch.no_grad()
    def act(self, obs, history):
        if self.memory is None:
            self.memory = obs.new_zeros(len(obs),MEMORY)
        cmd = obs[:,6:9] / obs.new_tensor([2.,.25,5.])
        action, self.memory, self.flight, self.zref, _ = self(sensors(obs),cmd,self.memory)
        return action


def load_policy(path, device):
    data = torch.load(Path(path),map_location='cpu',weights_only=True)
    if data['contract'] not in (CONTRACT,PARKING_CONTRACT,DIRECT_CONTRACT):
        raise ValueError('Not a SuperMimic all-terrain policy')
    if data['contract'] == PARKING_CONTRACT and not data.get('inference_only'):
        raise ValueError('The low brake version is inference-only')
    from ct_mjlab.playback.plant import verified_assets
    assets=verified_assets('supermimic_walk6000')
    direct = data['contract']==DIRECT_CONTRACT
    if direct:
        from .direct_can import TIMING
        assets['direct_can']=TIMING
    if data['assets'] != assets:
        raise ValueError('Course policy and active robot assets differ')
    actor = CourseActor()
    actor.direct = direct
    actor.low_brake = direct or data['contract'] == PARKING_CONTRACT
    actor.load_state_dict(data['actor'])
    return actor.to(device).eval().requires_grad_(False)
