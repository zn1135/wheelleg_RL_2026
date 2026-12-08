"""Fudan-only wheel response after PD limits; controller gains and XML gain remain separate."""
import torch
import math

from ct_mjlab.envs.chuanliantui.huananhu_action import wheel_response_input
from . import wheel_physics


def request_delay_ms(sim):
    if sim.wheel_motor_delay_ms is not None:
        return sim.wheel_motor_delay_ms
    return wheel_physics.record(sim.wheel_model).get('request_delay_ms', 0.0)


def response_record(cfg=None):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
    sim=(cfg or FudanWalkCfg()).sim
    return dict(version='fudan-wheel-response-v1',gain=sim.wheel_motor_gain,
        delay_ms=request_delay_ms(sim),time_constant_ms=sim.wheel_motor_time_constant_ms,
        time_constant_range_ms=sim.wheel_motor_time_constant_range_ms,
        torque_limit_nm=sim.wheel_motor_torque_limit_nm)


def configure_response(cfg,record):
    # 旧模型没有此字段，必须恢复无附加响应，不能继承当前训练设置。
    record=record or dict(version='fudan-wheel-response-v1',gain=1.,delay_ms=0.,
        time_constant_ms=0.,time_constant_range_ms=None,torque_limit_nm=None)
    if record['version']!='fudan-wheel-response-v1':raise ValueError('Unknown wheel response version')
    for key in ('gain','delay_ms','time_constant_ms','time_constant_range_ms','torque_limit_nm'):
        setattr(cfg.sim,'wheel_motor_'+key,record[key])


def configure_checkpoint_response(cfg, checkpoint):
    cfg.sim.wheel_model = wheel_physics.checkpoint_profile(checkpoint.get('physical_wheel_model'))
    configure_response(cfg, checkpoint.get('wheel_response'))


class WheelMotorResponse:
    def __init__(self,action,sim_cfg):
        self.action=action;self.dt=action._env.physics_dt;self.n=action.num_envs
        self.mechanical=sim_cfg.wheel_model in wheel_physics.MECHANICAL_PROFILES
        self.rolloff=wheel_physics.record(sim_cfg.wheel_model).get('positive_power_rolloff_rad_s')
        self.worlds=torch.arange(self.n,device=action.device)
        self.configure(sim_cfg.wheel_motor_gain,request_delay_ms(sim_cfg),
            sim_cfg.wheel_motor_time_constant_ms,sim_cfg.wheel_motor_torque_limit_nm,
            sim_cfg.wheel_motor_time_constant_range_ms)

    def configure(self,gain=1.,delay_ms=0.,time_constant_ms=0.,torque_limit_nm=None,time_constant_range_ms=None):
        a=self.action
        def column(value):return torch.as_tensor(value,device=a.device,dtype=a._torques.dtype).expand(self.n).clone()
        self.gain=column(gain);delay=column(delay_ms);self.tau_s=column(time_constant_ms)*.001
        if self.mechanical and ((self.gain!=1).any() or torque_limit_nm is not None):
            raise ValueError('Mechanical wheel plant requires unit output gain and the existing torque cap')
        if not all(torch.isfinite(x).all() and (x>=0).all() for x in (self.gain,delay,self.tau_s)):
            raise ValueError('Wheel gain/delay/time constant must be finite and nonnegative')
        delay_ticks = delay / (1000 * self.dt)
        taps = delay_ticks.floor() if self.mechanical else delay_ticks.round()
        self.delay_steps = taps.long()
        self.delay_fraction = delay_ticks - taps if self.mechanical else torch.zeros_like(delay_ticks)
        self.interpolate_delay = bool(self.delay_fraction.any())
        self.alpha=-torch.expm1(-self.dt/self.tau_s.clamp(min=1e-12))
        self.tau_range_ms=time_constant_range_ms
        if self.tau_range_ms is not None:
            if (len(self.tau_range_ms)!=2 or not all(math.isfinite(v) for v in self.tau_range_ms)
                    or not 0<=self.tau_range_ms[0]<=self.tau_range_ms[1] or (self.tau_s!=0).any()):
                raise ValueError('Use an ordered nonnegative tau range with fixed tau set to zero')
        self.limit=torch.full((self.n,2),float('inf'),device=a.device)
        if torque_limit_nm is not None:
            self.limit.copy_(torch.as_tensor(torque_limit_nm,device=a.device).expand(self.n,2))
            if not (self.limit>0).all() or torch.isnan(self.limit).any():
                raise ValueError('Wheel output torque limit must be positive shaft Nm or +inf/None for bypass')
        history_length = int((self.delay_steps + (self.delay_fraction != 0)).max()) + 1
        self.history=torch.zeros((history_length,self.n,2),device=a.device)
        self.state=torch.zeros((self.n,2),device=a.device);self.head=0
        self.enabled=bool(self.rolloff is not None or (self.gain!=1).any() or (self.delay_steps!=0).any()
            or self.interpolate_delay or (self.tau_s!=0).any() or torch.isfinite(self.limit).any()
            or (self.tau_range_ms is not None and self.tau_range_ms[1]>0))
        self.last_limited=torch.zeros_like(self.state);self.last_delayed=torch.zeros_like(self.state)
        self.last_ctrl=torch.zeros_like(self.state);self.last_shaft_torque=torch.zeros_like(self.state)
        self.reset(slice(None))

    def apply(self,limited,velocity):
        self.last_limited.copy_(limited)
        if self.enabled:
            self.history[self.head].copy_(limited)
            tap = self.head - self.delay_steps
            delayed=self.history[tap%len(self.history),self.worlds]
            if self.interpolate_delay:
                older = self.history[(tap-1)%len(self.history),self.worlds]
                delayed = torch.lerp(delayed, older, self.delay_fraction[:,None])
            self.head=(self.head+1)%len(self.history)
            # tau=0逐值旁路，避免在无滞后候选中引入浮点相减误差。
            self.state.copy_(torch.where(self.tau_s[:,None]==0,delayed,
                self.state+self.alpha[:,None]*(delayed-self.state)))
            command=self.state*self.gain[:,None]
        else:
            delayed=limited;command=limited
        if self.rolloff is None:
            ctrl=wheel_response_input(command,velocity,self.action._wheel_response)
        else:
            knee, no_load = self.rolloff
            fraction = ((no_load - velocity.abs()) / (no_load - knee)).clamp(0., 1.)
            ctrl = command * torch.where(command * velocity > 0., fraction, 1.)
        xml_gain=self.action._wheel_response[:,0]
        shaft=ctrl*xml_gain
        clipped=shaft.clamp(-self.limit,self.limit)
        ctrl=torch.where(torch.isfinite(self.limit),clipped/xml_gain,ctrl)
        self.last_delayed.copy_(delayed);self.last_ctrl.copy_(ctrl);self.last_shaft_torque.copy_(clipped)
        return ctrl

    def reset(self,ids):
        if self.tau_range_ms is not None:
            # 一个机器人双轮共用时间常数；只重抽本次复位的环境。
            self.tau_s[ids]=torch.empty_like(self.tau_s[ids]).uniform_(*self.tau_range_ms)*.001
            self.alpha[ids]=-torch.expm1(-self.dt/self.tau_s[ids].clamp(min=1e-12))
        self.history[:,ids]=0.;self.state[ids]=0.
        for field in (self.last_limited,self.last_delayed,self.last_ctrl,self.last_shaft_torque):field[ids]=0.

    def fixture(self):
        # -1表示没有额外输出上限，夹具中不保存非有限值。
        result = dict(wheel_motor_gain=self.gain,wheel_motor_delay_steps=self.delay_steps,
            wheel_motor_tau_s=self.tau_s,wheel_motor_limit_nm=torch.where(torch.isfinite(self.limit),self.limit,-1.))
        if self.interpolate_delay:
            result['wheel_motor_delay_fraction'] = self.delay_fraction
        return result
