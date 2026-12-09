"""Export PACE2 type-25 frames from the existing Jetson raw RX logger.

Firmware coordinates and Nm are preserved. fit and validation never merge.
A quality result describes collection completeness, not parameter validity.
"""
import argparse
import csv
import hashlib
import json
import math
import shutil
import struct
import zlib
from pathlib import Path

LOG = struct.Struct('<IIQ')
HEADER = struct.Struct('<4sBBHQIIQ')
HIPS = ('lf', 'lr', 'rf', 'rr')
LAYOUT = 2026120606
LENGTH_LAYOUT = 2026120605
PREVIOUS_LAYOUT = 2026120604
NO_LENGTH_LAYOUT = 2026120603
OLDER_LAYOUT = 2026120602
LEGACY_LAYOUT = 20261206
TRAINING_CONTRACT = '782d675f01403df63d2e98936d36e51c38aab056'
PHASES = ('prepare', 'prehold', 'sweep', 'posthold', 'wait', 'done', 'blocked', 'exit', 'ready')
FIELDS = ['sequence', 'trial', 'h7_us', 'layout', 'segment', 'elapsed_us', 'flags', 'fault',
          'reason', 'saturated_mask', 'board_drops', 'phase', 'dataset', 'band', 'axis',
          'actual_dt_us', 'control_ns']
for group in ('feedback_rx_ns', 'submit_begin_ns', 'submit_end_ns', 'submit_status', 'driver_state',
              'target_fw_rad', 'angle_fw_rad', 'velocity_fw_rad_s', 'raw_pd_fw_nm',
              'request_fw_nm', 'feedback_fw_nm'):
    FIELDS += [f'{group}_{h}' for h in HIPS]
FIELDS += ['wheel_request_l_nm', 'wheel_request_r_nm', 'left_length_m', 'left_angle_rad',
           'right_length_m', 'right_angle_rad', 'wire_aux_scalar_0', 'wire_aux_scalar_1']
FIELDS += [f'auxiliary_nm_{h}' for h in HIPS]
FIELDS += ['kp', 'kd', 'nominal_period_us', 'limit_nm']
FIELDS += [f'model_sign_{h}' for h in HIPS] + ['completed_mask']
FIELDS += [f'quat_{q}' for q in 'wxyz']
WIRE_FIELDS=FIELDS.copy()
FIELDS += ['prep_length_error_m','prep_swing_error_rad','legacy_left_knee_margin_rad','legacy_right_knee_margin_rad',
           'length_reference_l_m','length_reference_r_m']
FIELDS += [f'center_fw_rad_{h}' for h in HIPS]
FIELDS += ['amplitude_rad','sweep_direction','frequency_start_hz','frequency_end_hz']


def recipe(row):
    if row['layout']==LAYOUT:
        return row['amplitude_rad'], (1.5 if row['dataset']==0 else 5.0), (5.0 if row['dataset']==0 else 1.5)
    if row['dataset']==0 or row['layout']==LEGACY_LAYOUT:
        return (.15,.1,1.5) if row['band']==0 else (.06,1.5,5)
    return (.12,1.5,.1) if row['band']==0 else (.05,5,1.5)


def frames(path, stats):
    buffer = bytearray()
    with path.open('rb') as source:
        while header := source.read(LOG.size):
            if len(header) != LOG.size:
                stats['truncated_log'] = True
                break
            kind, size, _ = LOG.unpack(header)
            if size > 64 * 1024 * 1024:
                raise ValueError('invalid log record size')
            data = source.read(size)
            if len(data) != size:
                stats['truncated_log'] = True
                break
            if kind != 1:
                continue
            buffer.extend(data)
            while len(buffer) >= 8:
                start = buffer.find(b'JRL2')
                if start < 0:
                    del buffer[:-3]
                    break
                del buffer[:start]
                if len(buffer) < HEADER.size:
                    break
                _, version, kind, size, _, trial, sequence, us = HEADER.unpack_from(buffer)
                total = HEADER.size + size + 4
                if version != 2 or total > 384:
                    stats['bad_headers'] += 1
                    del buffer[0]
                    continue
                if len(buffer) < total:
                    break
                if zlib.crc32(buffer[:total-4]) != struct.unpack_from('<I', buffer, total-4)[0]:
                    stats['crc_errors'] += 1
                    del buffer[0]
                    continue
                if kind == 25:
                    if size not in (336,340):
                        raise ValueError(f'unknown PACE2 payload: {size}')
                    yield decode(bytes(buffer[32:32+size]), trial, sequence, us)
                del buffer[:total]
    stats['partial_frame_bytes'] = len(buffer)


def decode(p, trial, sequence, us):
    values = [sequence, trial, us, *struct.unpack_from('<8I', p), *p[32:36],
              struct.unpack_from('<I', p, 36)[0], struct.unpack_from('<Q', p, 40)[0]]
    values += list(struct.unpack_from('<12Q', p, 48)) + list(p[144:152])
    values += list(struct.unpack_from('<36f', p, 152))
    values += [*struct.unpack_from('<2fIf', p, 296), *struct.unpack_from('<4bI4f', p, 312)]
    row = dict(zip(WIRE_FIELDS, values, strict=True))
    if row['layout'] not in (LAYOUT, LENGTH_LAYOUT, PREVIOUS_LAYOUT, NO_LENGTH_LAYOUT, OLDER_LAYOUT, LEGACY_LAYOUT):
        raise ValueError('unknown PACE2 layout')
    supplemental=row['layout']==LAYOUT
    if len(p)!=(340 if supplemental else 336):
        raise ValueError('PACE2 layout and payload size disagree')
    if row['segment'] >= (8 if supplemental else 16) or row['phase'] >= len(PHASES):
        raise ValueError('invalid segment or phase')
    labels=(row['segment']//4,1,row['segment']%4) if supplemental else (row['segment']//8,(row['segment']%8)//4,row['segment']%4)
    if (row['dataset'], row['band'], row['axis']) != labels:
        raise ValueError('segment labels disagree')
    current=row['layout']>=2026120604
    old_knee=row['layout'] in (OLDER_LAYOUT,LEGACY_LAYOUT)
    row['prep_length_error_m']=(max(abs(row['left_length_m']-.255),abs(row['right_length_m']-.255)) if row['layout']>=LENGTH_LAYOUT else row['wire_aux_scalar_0']) if current else None
    row['prep_swing_error_rad']=(max(abs(row['left_angle_rad']),abs(row['right_angle_rad'])) if row['layout']>=LENGTH_LAYOUT else row['wire_aux_scalar_1']) if current else None
    row['length_reference_l_m']=row['wire_aux_scalar_0'] if row['layout']>=LENGTH_LAYOUT else (.255 if current and row['flags']&1 else None)
    row['length_reference_r_m']=row['wire_aux_scalar_1'] if row['layout']>=LENGTH_LAYOUT else (.255 if current and row['flags']&1 else None)
    row['legacy_left_knee_margin_rad']=row['wire_aux_scalar_0'] if old_knee else None
    row['legacy_right_knee_margin_rad']=row['wire_aux_scalar_1'] if old_knee else None
    for h in HIPS:
        row[f'center_fw_rad_{h}']=None if current else row[f'auxiliary_nm_{h}']
        if not current:row[f'auxiliary_nm_{h}']=0.0 if row['flags']&1 else None
    row['amplitude_rad']=struct.unpack_from('<f',p,336)[0] if supplemental else None
    amplitude,f0,f1=recipe(row)
    row['amplitude_rad']=amplitude
    row['frequency_start_hz']=f0;row['frequency_end_hz']=f1
    row['sweep_direction']='forward' if f1>f0 else 'reverse'
    return row


def attach_center_anchor(rows):
    """v4's actual elapsed=0 target is the segment center; never invent a missing start."""
    anchor=next((r for r in rows if r['layout']>=2026120604 and r['flags']&1 and r['elapsed_us']==0 and r['phase']==1),None)
    if anchor is not None:
        for r in rows:
            if r['layout']>=2026120604:
                for h in HIPS:r[f'center_fw_rad_{h}']=anchor[f'target_fw_rad_{h}']
    return anchor


def assess(rows):
    anchor=attach_center_anchor(rows)
    active = [r for r in rows if r['flags'] & 1 and 1 <= r['phase'] <= 5]
    errors = []
    if not active:
        return {'usable_for_fit': False, 'errors': ['no active PD samples'], 'samples': len(rows)}
    seg = active[0]['segment']
    if any(r['layout'] not in (LAYOUT,LENGTH_LAYOUT) for r in active):
        errors.append('legacy firmware; not the latest collection contract')
    if any(r['layout']!=active[0]['layout'] for r in rows):
        errors.append('mixed collection layouts')
    if active[0]['layout']>=LENGTH_LAYOUT and anchor is None:
        errors.append('missing measured segment-start target anchor')
    if active[0]['elapsed_us'] != 0 or active[-1]['elapsed_us'] != 30000000:
        errors.append('segment endpoints incomplete')
    if not active[-1]['completed_mask'] & (1 << seg):
        errors.append('no successful completion marker')
    running = [r for r in active if r['elapsed_us'] < 30000000]
    if not 14999 <= len(running) <= 15001:
        errors.append('not approximately 15000 PD samples per 30s segment')
    if any(abs((r['control_ns']-active[0]['control_ns'])//1000-r['elapsed_us']) > 1 for r in running):
        errors.append('elapsed time disagrees with H7 control clock')
    gaps = [b['control_ns']-a['control_ns'] for a,b in zip(running,running[1:])]
    if any(g <= 0 or g > 3000000 for g in gaps):
        errors.append('control time reversal or missed 2ms sample')
    if any(b['sequence']-a['sequence'] != 1 for a,b in zip(active,active[1:])):
        errors.append('missing sequence')
    if active[-1]['board_drops'] != active[0]['board_drops']:
        errors.append('board queue drops')
    if any(r['flags'] & 16 or r['fault'] or r['saturated_mask'] or r['reason'] for r in rows if r['flags'] & 1 and r['phase'] != 7):
        errors.append('fault, saturation or blocked marker')
    if any((r['flags'] & 66) != 66 for r in active):
        errors.append('invalid final output or CAN submission')
    if any(r['wheel_request_l_nm'] != 0 or r['wheel_request_r_nm'] != 0 for r in active):
        errors.append('nonzero wheel request')
    max_pd_error = max(abs(r[f'raw_pd_fw_nm_{h}']-(20*(r[f'target_fw_rad_{h}']-r[f'angle_fw_rad_{h}'])-r[f'velocity_fw_rad_s_{h}'])) for r in active for h in HIPS)
    if max_pd_error > 0.0002:
        errors.append('pure PD reconstruction mismatch')
    max_wave_error = 0.0
    for r in active:
        x = max(0.0, min(20.0, r['elapsed_us']/1e6-5))
        e = max(0.0, min(1.0, min(x,20-x)/2))
        w = e**3*(10-15*e+6*e*e)
        a,f0,f1=recipe(r)
        if not math.isfinite(a) or (r['layout']==LAYOUT and abs(a-.20)>1e-6):
            errors.append('supplement amplitude contract mismatch')
        offset = a*w*math.sin(2*math.pi*(f0*x+(f1-f0)*x*x/40))
        for i,h in enumerate(HIPS):
            center=r[f'center_fw_rad_{h}']
            if center is not None:
                expected=center+(r[f'model_sign_{h}']*offset if i==r['axis'] else 0)
                max_wave_error=max(max_wave_error,abs(r[f'target_fw_rad_{h}']-expected))
            if not all(math.isfinite(r[f'{f}_{h}']) for f in ('target_fw_rad','angle_fw_rad','velocity_fw_rad_s','request_fw_nm','feedback_fw_nm')):
                errors.append('nonfinite motor data')
            if r[f'feedback_rx_ns_{h}'] <= 0 or not 0 <= r['control_ns']-r[f'feedback_rx_ns_{h}'] <= 200000000:
                errors.append('expired feedback')
            if not r['control_ns'] <= r[f'submit_begin_ns_{h}'] <= r[f'submit_end_ns_{h}'] or r[f'submit_status_{h}']:
                errors.append('invalid submission timing/status')
            extra=r[f'auxiliary_nm_{h}']
            if extra is None or not math.isfinite(extra) or abs(r[f'request_fw_nm_{h}']) > 40 or abs(r[f'request_fw_nm_{h}']-(r[f'raw_pd_fw_nm_{h}']+extra)) > .0002:
                errors.append('final torque differs from joint PD plus recorded auxiliary torque')
        if r['kp'] != 20 or r['kd'] != 1 or r['nominal_period_us'] != 2000 or r['limit_nm'] != 40:
            errors.append('PD contract mismatch')
        if any(not math.isfinite(r[f'{s}_length_m']) or r[f'{s}_length_m'] < .14 for s in ('left','right')):
            errors.append('geometry guard violation')
    if max_wave_error > 0.00005:
        errors.append('MD trajectory mismatch')
    length_errors=[abs(r[f'{side}_length_m']-.255) for r in active for side in ('left','right')]
    return {'usable_for_fit': not errors, 'errors': sorted(set(errors)), 'samples': len(rows),
            'max_length_error_m':max(length_errors),
            'length_within_10mm_fraction':sum(e<=.010 for e in length_errors)/len(length_errors),
            'center_anchor_sequence':anchor['sequence'] if anchor else None,
            'center_anchor_h7_us':anchor['h7_us'] if anchor else None,
            'center_fw_rad':[active[0][f'center_fw_rad_{h}'] for h in HIPS],
            'pd_samples_before_end': len(running), 'max_pure_pd_error_nm': max_pd_error,
            'max_waveform_error_rad': max_wave_error,
            'dt_ns_min': min(gaps,default=None), 'dt_ns_max': max(gaps,default=None)}


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()


def export(source, output, firmware, hardware_id, rig_note, build_identity=None):
    source_stat=source.stat()
    identity=None
    if build_identity is not None:
        identity=json.loads(build_identity.read_text(encoding='utf-8'))
        if identity.get('artifact_sha256',{}).get(firmware.name) != digest(firmware):
            raise ValueError('firmware does not match build identity')
    output.mkdir(parents=True,exist_ok=False)
    stats = {'crc_errors':0, 'bad_headers':0, 'truncated_log':False}
    groups = {}
    last_us=None
    stats['h7_time_reversals']=0
    for row in frames(source,stats):
        if last_us is not None and row['h7_us'] <= last_us:
            stats['h7_time_reversals']+=1
        last_us=row['h7_us']
        groups.setdefault((row['layout'],row['trial'],row['segment']),[]).append(row)
    if not groups:
        raise ValueError('no PACE2 samples: board firmware / capture is not PACE2')
    reports = []
    layouts=sorted({key[0] for key in groups})
    supplemental=layouts==[LAYOUT]
    for (layout,trial,seg),rows in groups.items():
        attach_center_anchor(rows)
        dataset = 'fit' if rows[0]['dataset']==0 else 'validation'
        folder = output/dataset
        folder.mkdir(exist_ok=True)
        band_label=('val_' if dataset=='validation' and layout!=LEGACY_LAYOUT else '')+('low' if rows[0]['band']==0 else 'high')
        version_suffix=f'_v{layout}' if len(layouts)>1 else ''
        name = f'{seg:02d}_{band_label}_{HIPS[seg%4]}_trial{trial:04d}{version_suffix}.csv'
        with (folder/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS)
            writer.writeheader();writer.writerows(rows)
        reports.append({'layout':layout,'trial':trial,'segment':seg,'dataset':dataset,'band_label':band_label,
                        'amplitude_rad':rows[0]['amplitude_rad'],
                        'sweep_direction':rows[0]['sweep_direction'],
                        'file':f'{dataset}/{name}',**assess(rows)})
    good = {r['segment'] for r in reports if r['usable_for_fit']}
    stream_ok=len(layouts)==1 and not any(stats[k] for k in ('crc_errors','truncated_log','h7_time_reversals'))
    fit_segments=set(range(4 if supplemental else 8))
    validation_segments=set(range(4,8) if supplemental else range(8,16))
    result = {'source':source.name,'source_sha256':digest(source), 'firmware_sha256':digest(firmware),
              'training_contract':TRAINING_CONTRACT if supplemental else '9308d4efe37cf1dcec5432d1f225e11d52a27524','layouts':layouts,
              'collection_profile':'high_frequency_supplement_8' if supplemental else 'historical_16_segments',
              'user_overrides':{'amplitude_rad':.20,'direct_formal':True,'extra_20Nm_gate':False} if supplemental else None,
              'quality_scope':'collection completeness and recorded control contract only; not SNR, parameter identifiability or physics acceptance',
              'xml_knee_guard_enabled':False,
              'v5_auxiliary_fields':'272/276 actual left/right length reference; 280..295 four auxiliary Nm: preparation compensation+length PD, formal length PD',
              'formal_control':'joint P20/D1 plus length PD mapped by shared force map; center=measured target at actual elapsed=0',
              'firmware_file':firmware.name, 'hardware_id':hardware_id,'rig_note':rig_note,
              'build_identity_file':build_identity.name if build_identity else None,
              'firmware_identity_basis':'operator-supplied HEX with matching build metadata; telemetry identifies layout, not running HEX hash',
              'clock':'H7 Mono_Ns_Get DWT monotonic ns; no motor-internal clock available',
              'submit_timing':'CAN HAL call begin/end; HAL_OK is acceptance, not on-bus or motor execution time',
              'coordinates':'calibrated firmware continuous rad/Nm; model=sign*(fw-zero)+constant branch; use build source mapping',
              'fit_complete':fit_segments<=good and stream_ok, 'validation_complete':validation_segments<=good and stream_ok,
              'complete_8_segments':supplemental and set(range(8))<=good and stream_ok,
              'complete_16_segments':not supplemental and set(range(16))<=good and stream_ok,
              'stream':stats,'segments':reports,
              'training':'select parameters on fit only; freeze candidates before independent validation; record spring hypothesis'}
    shutil.copy2(source,output/'records.bin')
    if (source.stat().st_size,source.stat().st_mtime_ns)!=(source_stat.st_size,source_stat.st_mtime_ns) or digest(output/'records.bin')!=result['source_sha256']:
        raise ValueError('raw log changed during export; use a frozen local copy')
    shutil.copy2(firmware,output/firmware.name)
    if build_identity is not None:shutil.copy2(build_identity,output/build_identity.name)
    (output/'manifest.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# PACE2 训练端交接','',f'硬件：{hardware_id}',f'台架及气弹簧实况：{rig_note}',
           '',f'fit {len(fit_segments)}段齐全：{result["fit_complete"]}；validation {len(validation_segments)}段齐全：{result["validation_complete"]}。',
           '失败及准备段均保留。逐段质量详见 manifest.json；完整性通过不等于拟合通过。',
           '坐标为固件连续角，四髋顺序 LF/LR/RF/RR。时间均为同一 H7 单调时钟。',
           '提交开始/结束是 CAN HAL 调用边界，不是总线发出或电机内部执行时刻。',
           '训练端只用 fit 选参，冻结后评估 validation；请记录气弹簧假设。']
    lines+=[('用户确认高频补采：正式8段；正扫1.5→5Hz和独立反扫5→1.5Hz，各四轴、峰值均0.20rad；不使用0.08/0.10/0.12试探阶梯，不加入20Nm额外门槛，最终仍±40Nm。' if supplemental else '历史v5：validation为val_low 0.12rad/1.5→0.1Hz与val_high 0.05rad/5→1.5Hz；不冒充本轮高频补采。'),
            'v4正式控制已改为关节扫频PD＋腿长PD。raw_pd与auxiliary分别记录关节矩和腿长修正矩，最终请求是两者合成；训练闭环必须实现同一长度环，不能直接用旧版纯关节PD回放。',
            '中心只从该段实录elapsed=0目标锚点读取后展开到CSV，不补造缺失首拍。±10mm是跟踪要求，不是超差撤力或删除数据条件；详见误差统计。']
    if supplemental:
        lines+=['训练端仍须逐轴按1.5–2.5、2.5–3.5、3.5–5Hz评分：相干基频峰峰值>=0.30度、SNR>=6dB、相干性>=0.70且至少一个周期；不足标INSUFFICIENT_MOTION_SNR。完整性通过不等于频域通过。',
                '幅值0.20rad高于训练端原MD已提供的0.12rad仿真筛选范围；这是用户明确覆盖项，不引用原GPU成绩证明本幅值已通过。']
    (output/'交接.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('records',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--firmware',type=Path,required=True)
    p.add_argument('--hardware-id',required=True)
    p.add_argument('--build-identity',type=Path,help='defaults to pace2_build_identity.json next to firmware; required for actual handoff')
    p.add_argument('--rig-note',required=True,help='actual rig pose, clearance, installed gas springs')
    args=p.parse_args()
    build_identity=args.build_identity or args.firmware.with_name('pace2_build_identity.json')
    if not build_identity.is_file():p.error('missing build identity; run tools/build_pace2.py and retain its metadata')
    result=export(args.records,args.output,args.firmware,args.hardware_id,args.rig_note,build_identity)
    print(json.dumps({'output':str(args.output),'fit_complete':result['fit_complete'],
                      'validation_complete':result['validation_complete']},ensure_ascii=False))


if __name__=='__main__':
    main()
