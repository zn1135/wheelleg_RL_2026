"""17.1 kg 老车 Jetson 直连。仿真延迟与实测组合，网络接口由各任务保留。"""
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import DisturbanceState

VERSION = 'chuanliantui-jetson-direct-5ms-v1'
TASKS = tuple('fudan_ppo_'+name for name in ('walk','step','jump','down','up'))
# sensor_delay_ms 在缓冲分配时表示最大回看长度，实际读数按 IMU、LF、LR、RF、RR、LW、RW。
TIMING = dict(action_delay_ms=5., sensor_delay_ms=5., hip_torque_delay_ms=[1.36,1.48],
              hip_torque_tau_ms=[9.28,12.21], feedback_ms=[1,5,5,4,4,1,1])
TAU = ((8.8,9.5),(10.5,13.))
# 每行最后一列是该组合的实测次数。保留双轮、IMU、四髋之间的相关性。
CORE = (
    (1,5,5,4,4,1,1,7337), (0,5,5,4,4,1,1,7032), (1,5,5,4,4,0,1,4452),
    (1,5,5,4,4,1,0,4394), (0,5,5,4,4,0,1,4286), (0,5,5,4,4,1,0,4272),
    (1,5,5,4,4,0,0,2271), (0,5,5,4,4,0,0,2234), (2,5,5,4,4,1,1,223),
    (2,5,5,4,4,0,1,152), (2,5,5,4,4,1,0,137), (2,5,5,4,4,0,0,61),
    (1,5,4,4,4,1,0,3), (1,5,4,4,4,1,1,1), (0,5,4,4,4,1,1,1), (0,5,5,5,4,0,0,1))
# D16 静置二阶差分估计的半幅。按归一化后的 25 维网络输入排列。
NOISE = [.00189,.00203,.00130]+[0.]*6+[.000072,.000066,.000076,.000054,
         .000596,.000775,.00751,.001137,.000668,.00858]+[0.]*6
COUNT = sum(row[7] for row in CORE)


def checkpoint_uses_direct(saved):
    """PT、旧 ONNX 和专项导出保存配方的位置不同。缺少标识的旧存档沿用旧时序。"""
    settings = [saved[k] for k in ('disturbances','training_disturbances') if saved.get(k)]
    settings += [saved[k]['domain_rand'] for k in ('dr','training_recipe','jump_config')
                 if (saved.get(k) or {}).get('domain_rand')]
    if not any('direct_can' in item for item in settings):
        return False
    if any(item.get('direct_can') != VERSION for item in settings):
        raise ValueError('Mismatched direct CAN timing versions')
    for item in settings:
        for field,kind in (('delay_ms_range','action'),('sensor_delay_ms_range','sensor'),
                           ('action_delay_ms','action'),('sensor_delay_ms','sensor')):
            if field in item and list(item[field]) != [TIMING[kind+'_delay_ms']]*2:
                raise ValueError('Direct CAN checkpoint delay mismatch')
    return True


def configure(cfg, scale=1.):
    """在各任务完成配方配置后同步时序。强度 0 保留名义延迟，只关掉波动。"""
    d = cfg.domain_rand
    if not hasattr(cfg, '_before_direct'):
        cfg._before_direct = ({name: getattr(d, name) for name in (
            'delay_ms_range', 'sensor_delay_ms_range', 'hip_torque_delay_ms', 'hip_torque_tau_ms')},
            cfg.normalization.noise_scales)
    d.direct_can = VERSION
    d.delay_ms_range = [TIMING['action_delay_ms']] * 2
    d.sensor_delay_ms_range = [TIMING['sensor_delay_ms']] * 2
    d.hip_torque_delay_ms = [[value, value] for value in TIMING['hip_torque_delay_ms']]
    d.hip_torque_tau_ms = [[center+(x-center)*scale for x in pair]
                           for center, pair in zip(TIMING['hip_torque_tau_ms'], TAU, strict=True)]
    cfg.normalization.noise_scales = [x*scale for x in NOISE]
    return cfg


def legacy(cfg):
    """仅重建旧存档所声明的原时序，其余任务字段保持不变。"""
    if not hasattr(cfg, '_before_direct'):
        return cfg
    from copy import deepcopy
    cfg = deepcopy(cfg)
    old, noise = vars(cfg).pop('_before_direct')
    scale = getattr(cfg, 'dr_scale', 1.)
    vars(cfg.domain_rand).pop('direct_can')
    for name, values in old.items():
        if name.startswith('hip_'):
            setattr(cfg.domain_rand, name, [[x*scale for x in pair] for pair in values])
        else:
            setattr(cfg.domain_rand, name, [x*scale for x in values])
    cfg.normalization.noise_scales = [x*scale for x in noise]
    return cfg


def source_config(cfg, saved):
    """按源版本复核学习状态。迁移只允许直连时序和噪声变化。"""
    if checkpoint_uses_direct(saved):
        if getattr(cfg.domain_rand, 'direct_can', None) != VERSION:
            raise ValueError('Cannot load a direct CAN checkpoint into a legacy training configuration')
        return cfg
    return legacy(cfg)


class DirectFeedback(DisturbanceState):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ages = self.ids.new_tensor(TIMING['feedback_ms']).expand(len(self.ids),-1).clone()
        self.nominal = self.ages[0].clone()
        # sensor_frame 的速度通道采用网络顺序 LF、LR、LW、RF、RR、RW。
        self.columns = self.ids.new_tensor([0]*6+[1,2,3,4,1,2,5,3,4,6])
        self.table = self.ids.new_tensor(CORE)
        self.cumulative = self.table[:,7].cumsum(0)

    def draw(self, scale=1.):
        index = torch.randint(COUNT,self.ids.shape,device=self.ids.device)
        sampled = self.table[torch.searchsorted(self.cumulative,index,right=True),:7]
        if scale < 1.:
            sampled = torch.where(torch.rand((len(index),1),device=index.device)<scale,sampled,self.nominal)
        self.ages.copy_(sampled)

    def observed(self):
        slot = (self.sensor_head-self.ages.index_select(1,self.columns)) % len(self.sensors)
        return self.sensors.gather(0,slot.unsqueeze(0)).squeeze(0)
