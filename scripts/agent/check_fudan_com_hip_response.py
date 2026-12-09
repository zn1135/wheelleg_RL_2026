"""CUDA checks of the isolated old-car COM and post-PD hip response."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale
from ct_mjlab.envs.chuanliantui.model import ACTUATED_JOINTS
from scripts.agent import check_fudan_real_car_training_plant as base
from scripts.agent.fudan_ppo_walk.check_hip_spring_dr import check_direct_gyro, check_spring_range

FIXED_DELAY=(7.218,11.485)
FIXED_TAU=(13.129,11.454)
FREQUENCIES=(9.3,10.5)
HIP_GROUP={'lf0':0,'rf0':0,'lf00':1,'rf00':1}
N=16


def env_for(task,cfg,play=False):
    return task_registry.make_env(task,env_cfg=cfg,play=play,num_envs=N,
                                  seed=30001,device='cuda:0')[0]


def isolated_or_training(task,mode):
    old_car=task in base.OLD_TASKS
    play=mode in ('play','legacy_handoff_play','2027')
    cfg,ppo=task_registry.get_cfgs(task,play=not old_car)
    if mode in ('legacy','legacy_handoff_play','handoff','handoff_zero'):
        cfg=jump_config(play=play,legacy_plant=mode.startswith('legacy'),
                        real_handoff=mode!='legacy',real_plant_training=True)
    if mode in ('zero','handoff_zero'):
        configure_dr_scale(cfg,0.)
    if not old_car:
        # The protected 2027 environment only supports its direct mechanical wheel plant.
        cfg.sim.wheel_model='mechanical'
    train=mode in ('train','handoff')
    e=env_for(task,cfg,play)
    try:
        a,sim=e.action,e.env.sim
        mass=base.mass_receipt(e,train,not old_car)
        torso=sim.mj_model.body('robot/base_link').id
        diff=sim.model.body_ipos[:,torso]-sim.get_default_field('body_ipos')[torso]
        e.reset()
        if train:
            offset=diff.new_tensor([.021,0.,0.])
            assert (abs(diff-offset)<=.03+1e-7).all()
            assert (abs(diff.mean(0)-offset)<.015).all()
            assert a.hip_torque_response_enabled
            assert e.disturbance_config.action_delay_ms==(10.,20.)
            assert e.disturbance_config.sensor_delay_ms==(0.,5.)
            assert ((a.disturbances.action_steps>=10)&(a.disturbances.action_steps<=20)).all()
            assert ((a.disturbances.sensor_steps>=0)&(a.disturbances.sensor_steps<=5)).all()
            if hasattr(a,'hip_fifo'):
                assert not a.hip_fifo.any() and not a.hip_tau.any()
        else:
            assert tuple(e.cfg.domain_rand.com_offset)==(0.,0.,0.)
            assert not a.hip_torque_response_enabled
            if mode=='legacy':
                # The explicit historical randomized recipe keeps its zero-centered COM DR.
                low,high=e.cfg.domain_rand.com_range
                assert ((diff>=low-1e-7)&(diff<=high+1e-7)).all()
            else:
                assert diff.eq(0.).all()
            if hasattr(a,'hip_delay'):
                assert not a.hip_delay.any() and not a.hip_tau.any()
        if mode in ('zero','handoff_zero'):
            assert a.disturbances.action_steps.eq(0).all()
            assert a.disturbances.sensor_steps.eq(0).all()
            assert tuple(e.cfg.domain_rand.com_offset)==(0.,0.,0.)
        limit=250. if train else 150.
        if not old_car:
            reference=import_module('ct_mjlab.envs.2027_wheelleg.model').load_spec().compile()
            limit=float(reference.actuator('left_gas_spring_motor').ctrlrange[1])
        check_spring_range(e,limit)
        check_direct_gyro(e)
        names=tuple(ACTUATED_JOINTS[i] for i in a._leg_action_ids.tolist())
        assert names==('lf0','lf00','rf0','rf00')
        dofs=a._motor_v_adr[a._leg_action_ids]
        hip=sim.model.dof_frictionloss[:,dofs]
        generator=torch.Generator(device=e.device).manual_seed(421)
        lag={}
        lr=0.
        for _ in range(50):
            control=torch.rand(N,6,device=e.device,generator=generator)*.2-.1
            obs,critic,reward,done,info,history=e.step(control)
            assert all(t.isfinite().all() for t in (obs,critic,reward,history,sim.data.qpos,sim.data.qvel))
            assert not sim.wp_data.overflow.numpy().any()
            bias=a._spring_force_bias
            lr=max(lr,float((bias[:,0]-bias[:,1]).abs().max()))
            if train:
                assert lr<=20 and ((bias>=90)&(bias<=155)).all()
                assert ((hip>=.2)&(hip<=1.8)).all()
                assert a.action_delay_steps.eq(0).all()
                for label,table,intervals in (('delay_ms',a.hip_torque_delays_ms,a.cfg.hip_torque_delay_ms),
                                             ('tau_ms',a.hip_torque_time_constants_ms,a.cfg.hip_torque_tau_ms)):
                    lag.setdefault(label,[])
                    for side,g in (('front',0),('rear',1)):
                        values=table[:,a._hip_response_groups==g]
                        assert torch.equal(values[:,0],values[:,1])
                        lo,hi=intervals[g]
                        assert ((values>=lo)&(values<=hi)).all()
                        if side not in [r['group'] for r in lag[label]]:
                            lag[label].append(dict(group=side,range=[float(values.min()),float(values.max())]))
            else:
                assert bias.eq(0.).all()
                if old_car:
                    assert hip.eq(0.).all()
        return dict(mass=mass,com_mean_m=diff.mean(0).tolist(),com_min_m=diff.min(0).values.tolist(),
                    com_max_m=diff.max(0).values.tolist(),actuator_chain_enabled=a.hip_torque_response_enabled,
                    observed_dr=lag,hip_axes=list(names),spring_cap_n=limit,max_spring_lr_n=lr,
                    hip_friction_nm=base.bounds(hip),gyro_x_direct=True,
                    num_envs=N,policy_steps=50,nonfinite=0,capacity_overflows=0,optimizer_updates=0)
    finally:
        e.close()


def expected_response(delay,tau,hz,dt):
    delay_steps=delay*1e-3/dt
    shift=np.floor(delay_steps)
    frac=delay_steps-shift
    w=2*np.pi*hz*dt
    z=np.exp(-1j*w)
    alpha=-np.expm1(-dt/(tau*1e-3))
    return z**shift*((1-frac)+frac*z)*alpha/(1-(1-alpha)*z)


@torch.inference_mode()
def frequency_fixture(task):
    cfg,_=task_registry.get_cfgs(task)
    cfg.domain_rand.hip_torque_delay_ms=[[x,x] for x in FIXED_DELAY]
    cfg.domain_rand.hip_torque_tau_ms=[[x,x] for x in FIXED_TAU]
    e=env_for(task,cfg)
    try:
        a,sim=e.action,e.env.sim
        legs,wheels=a._leg_action_ids,a._wheel_action_ids
        dt=e.env.physics_dt
        assert dt==.001 and a.cfg.pd_decimation==5
        ids=[sim.mj_model.actuator(f'robot/{name}_motor').id for name in ('lf0','lf00','rf0','rf00')]
        for ar,j in zip(a._motor_v_adr[legs].tolist(),ids,strict=True):
            joint=int(sim.mj_model.actuator_trnid[j,0])
            assert sim.mj_model.jnt_dofadr[joint]==ar
            assert sim.mj_model.actuator_gainprm[j,0]==1.
        e.reset()
        a.reset()
        a.disturbances.action_steps[:]=15
        command=a._torques.new_tensor([.4,-.25,.2,.5,-.35,-.3]).expand(N,-1)
        a.process_actions(command)
        for tick in range(17):
            a.apply_actions()
            torch.testing.assert_close(a._control_actions[:,legs],command[:,legs],rtol=0.,atol=0.)
            desired=0.*command[:,wheels] if tick<15 else command[:,wheels]
            torch.testing.assert_close(a._control_actions[:,wheels],desired,rtol=0.,atol=0.)
            assert a.action_delay_steps.eq(0).all()
        assert a.disturbances.action_steps.eq(15).all()
        assert a.wheel_motor.enabled and a.wheel_motor.interpolate_delay
        wheel_delay=e.wheel_physics_profile['request_delay_ms']
        assert abs(wheel_delay-2.7132669228886384)<1e-8

        def run(requests):
            a.reset()
            series=[]
            commands=torch.as_tensor(requests,device=e.device,dtype=a._torques.dtype)
            for i,req in enumerate(commands):
                # Inject an already-clipped request at the production post-PD boundary.
                a._pd_tick=1
                a._torques[:,legs]=req
                a.apply_actions()
                e.env.scene.write_data_to_sim()
                sim.forward()
                series.append(sim.data.actuator_force[0,ids].clone())
                if i%100==0:
                    assert not sim.wp_data.overflow.numpy().any()
            return torch.stack(series).cpu().numpy()

        group=np.array([0,1,0,1])
        d=np.array(FIXED_DELAY)[group]
        tau=np.array(FIXED_TAU)[group]
        whole=d.astype(int)
        frac=d-whole
        alpha=-np.expm1(-1./tau)
        step=run(np.full(100,20.))
        y=np.zeros(4)
        expected=[]
        for tick in range(len(step)):
            u=20*((1-frac)*(tick>=whole)+frac*(tick>=whole+1))
            y=y+alpha*(u-y)
            expected.append(y.copy())
        err=float(abs(step-np.array(expected)).max())
        assert err<2e-5
        fifo_peer=a._hip_torque_fifo[:,1].clone()
        state_peer=a._motor_response_torque[1].clone()
        a.reset(torch.tensor([0],device=e.device))
        assert not a._hip_torque_fifo[:,0].any() and not a._motor_response_torque[0].any()
        assert not a.disturbances.actions[:,0].any()
        assert torch.equal(fifo_peer,a._hip_torque_fifo[:,1]) and torch.equal(state_peer,a._motor_response_torque[1])

        t=np.arange(2100)*dt
        basis=np.column_stack([np.ones(len(t))]+[func(2*np.pi*f*t) for f in FREQUENCIES for func in (np.sin,np.cos)])
        signal=basis@np.array([0.,6.,0.,4.,0.])
        observed=run(signal)
        params=np.linalg.lstsq(basis[400:],observed[400:],rcond=None)[0]
        measured={}
        for i,hz in enumerate(FREQUENCIES):
            actual=(params[i*2+1]+1j*params[i*2+2])/([6.,4.][i])
            theory=expected_response(d,tau,hz,dt)
            continuous=np.exp(-2j*np.pi*hz*d*.001)/(1+2j*np.pi*hz*tau*.001)
            phase_error=abs(np.angle(actual/theory,deg=True))
            cont_error=abs(np.angle(actual/continuous,deg=True))
            gain_error=abs(abs(actual)-abs(theory))
            assert phase_error.max()<=2. and cont_error.max()<=2. and gain_error.max()<1e-4
            measured[str(hz)]=dict(actual_gain=abs(actual).tolist(),actual_phase_deg=np.angle(actual,deg=True).tolist(),
                theory_discrete_gain=abs(theory).tolist(),theory_discrete_phase_deg=np.angle(theory,deg=True).tolist(),
                theory_continuous_gain=abs(continuous).tolist(),theory_continuous_phase_deg=np.angle(continuous,deg=True).tolist(),
                max_phase_error_deg=float(phase_error.max()),max_continuous_phase_error_deg=float(cont_error.max()),
                max_gain_error=float(gain_error.max()))
        return dict(axes=['lf0','lf00','rf0','rf00'],actuator_ids=ids,delay_by_axis_ms=d.tolist(),
                    tau_by_axis_ms=tau.tolist(),frequency_response=measured,step_max_error_nm=err,
                    local_reset_zero_and_peer_unchanged=True,hip_pre_fifo_ms=0.,wheel_pre_fifo_probe_ms=15.,
                    wheel_motor_delay_ms=wheel_delay,control_step_s=dt)
    finally:
        e.close()


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    result=dict(passed=False,backend='MuJoCo Warp CUDA',optimizer_updates=0,
                cases={},frequency={})
    with patch('torch.optim.Adam.step',side_effect=AssertionError('GPU checks cannot train')):
        for task in base.OLD_TASKS:
            result['cases'][task]={}
            for mode in ('train','play','zero'):
                result['cases'][task][mode]=isolated_or_training(task,mode)
                print(task,mode,'pass',flush=True)
            result['frequency'][task]=frequency_fixture(task)
            print(task,'step and frequency pass',flush=True)
        for mode in ('legacy','legacy_handoff_play','handoff','handoff_zero'):
            result['cases']['fudan_ppo_jump'][mode]=isolated_or_training('fudan_ppo_jump',mode)
            print('jump',mode,'pass',flush=True)
        result['cases']['2027_wheelleg_walk']={'play':isolated_or_training('2027_wheelleg_walk','2027')}
    result['passed']=True
    (args.output/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
