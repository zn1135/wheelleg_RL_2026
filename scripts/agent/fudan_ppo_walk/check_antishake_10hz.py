"""Zero-update CUDA validation for the opt-in Walk gyro perturbation."""
import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale, dr_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.roll_antishake import configure

TASK = 'fudan_ppo_walk'
N = 16
DEVICE = 'cuda:0'


def make(enabled=False, play=False, scale=1.):
    torch.manual_seed(39843)
    cfg, _ = task_registry.get_cfgs(TASK)
    configure_dr_scale(cfg, scale)
    configure(cfg, enabled)
    e, _ = task_registry.make_env(TASK, env_cfg=cfg, play=play, num_envs=N, seed=39843, device=DEVICE)
    return e


def obs_pair(e):
    """Compare paths with the same legacy white-noise sample."""
    rng = torch.cuda.get_rng_state()
    observed,critic = e.observations()
    original_history = e._history_frame
    perturbation = vars(e).pop('_roll_antishake')
    torch.cuda.set_rng_state(rng)
    try:
        baseline,other_critic = e.observations()
    finally:
        e._roll_antishake = perturbation
        e._history_frame = original_history
    assert torch.equal(observed[:,1:],baseline[:,1:]) and torch.equal(critic,other_critic)
    delta = observed[:,0]-baseline[:,0]
    expected = perturbation.value(e.total_steps,e.dt)*e.cfg.normalization.angular_velocity
    torch.testing.assert_close(delta,expected,atol=2e-7,rtol=0.)
    return delta


@torch.inference_mode()
def check():
    disabled = {}
    vanilla,_ = task_registry.get_cfgs(TASK)
    false_config,_ = task_registry.get_cfgs(TASK)
    configure(false_config,False)
    assert dr_record(vanilla)==dr_record(false_config) and vanilla.rewards.scales==false_config.rewards.scales
    for name,flags in [('flag_off',{}),('play',dict(enabled=True,play=True)),('dr_zero',dict(enabled=True,scale=0.))]:
        e=make(**flags)
        try:
            assert not hasattr(e,'_roll_antishake') and 'walk_antishake_10hz' not in dr_record(e.cfg)
            obs,critic,h=e.reset()
            assert all(torch.isfinite(x).all() for x in (obs,critic,h))
            if name=='dr_zero':
                assert all(e.cfg.rewards.scales[k]==vanilla.rewards.scales[k] for k in ('action_rate','action_smooth'))
            disabled[name]=dict(active=False,phase_state_allocated=False,finite=True)
        finally:
            e.close()
            gc.collect()
    for task in ('fudan_ppo_step','fudan_ppo_jump','smp','supermimic'):
        assert not getattr(task_registry.get_cfgs(task)[0],'walk_antishake_10hz',False)
    e=make(enabled=True)
    try:
        e.reset()
        p=e._roll_antishake
        age=e.total_steps
        measured=[]
        for offset in range(400):
            e.total_steps=age+offset
            measured.append(obs_pair(e).clone())
        e.total_steps=age
        v=torch.stack(measured).cpu().numpy()
        active=p.amplitude.cpu().numpy()>0.
        freq=np.fft.rfftfreq(len(v),e.dt)
        power=abs(np.fft.rfft((v-v.mean(0))*np.hanning(len(v))[:,None],axis=0))**2
        peaks=freq[power[:,active].argmax(0)]
        assert active.any() and not active.all() and ((peaks>=8)&(peaks<=12)).all()
        assert not v[:,~active].any()
        peer=[a[1:].clone() for a in (p.frequency,p.amplitude,p.phase,p.start_step)]
        before=p.frequency[0].clone()
        e.reset_idx(torch.tensor([0],device=DEVICE))
        assert not torch.equal(before,p.frequency[0])
        assert all(torch.equal(b,a[1:]) for a,b in zip((p.frequency,p.amplitude,p.phase,p.start_step),peer))
        assert p.start_step[0]==e.total_steps
        generator=torch.Generator(device=DEVICE).manual_seed(11963)
        assert e.cfg.rewards.scales['action_rate']==1.5*vanilla.rewards.scales['action_rate']
        for _ in range(50):
            u=torch.rand((N,6),generator=generator,device=DEVICE)*.4-.2
            obs,critic,r,_,_,history=e.step(u)
            assert all(torch.isfinite(x).all() for x in (obs,critic,r,history))
            assert torch.equal(obs,history[:,-25:])
            assert not e.env.sim.wp_data.overflow.numpy().any()
        return dict(passed=True,optimizer_updates=0,num_envs=N,policy_steps=50,capacity_overflows=0,
                    nonfinite=0,disabled=disabled,enabled_recipe=dr_record(e.cfg)['walk_antishake_10hz'],
                    measured_peaks_hz=peaks.tolist(),active_initial_envs=int(active.sum()),
                    actor_gyro_only=True,critic_and_peer_reset_untouched=True,history_last_frame_matches=True)
    finally:
        e.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    with patch('torch.optim.Adam.step',side_effect=AssertionError('Checks never update optimizers')):
        result=check()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
