"""v20 奖励专项。用解析几何检查死区、过沿时序、限幅及梯度，不调用优化器。"""
import math
from types import SimpleNamespace

import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_step.handoff import handoff_rewards, leg_geometry


@torch.inference_mode(False)
@torch.enable_grad()
def check_handoff_rewards(env):
    cfg, device, dt = env.cfg, env.device, env.dt
    n = 16
    def fill(value):
        return torch.full((n,), value, device=device, dtype=torch.float64)
    def check(x, expected):
        torch.testing.assert_close(x, torch.as_tensor(expected, dtype=x.dtype, device=device), atol=1.e-8, rtol=1.e-6)

    swing, gap = fill(.06), fill(.01)
    swing[1:3] = swing.new_tensor([.22,-.22])
    gap[1:3] = gap.new_tensor([.065,-.065])
    swing.requires_grad_()
    gap.requires_grad_()
    q = torch.zeros(n,4,dtype=swing.dtype,device=device)
    q[:,0] = 1.
    theta = torch.stack([swing, fill(0.)],dim=1)
    length = torch.stack([gap+.25,fill(.25)],dim=1)
    wheel = torch.stack([length*theta.sin(), torch.ones_like(theta)*.03, -length*theta.cos()],dim=2)
    data = SimpleNamespace(xpos=wheel, xanchor=torch.zeros_like(wheel))
    ids = [0,1]
    got = leg_geometry(data,ids,ids,q)
    check(got[0],theta)
    check(got[1],length)

    modes = fill(1.).long()
    modes[4] = 0
    crossed = fill(False).bool()
    crossed[5:12] = True
    v = fill(1.5)
    v[3] = v[6:12] = 0.
    cmd = torch.stack([v,fill(0.),fill(.35)],1)
    actual = v.clone()
    actual[12:] = actual.new_tensor([1.45,1.60,1.70,1.70])
    actual.requires_grad_()
    dist = fill(-.20)[:,None].repeat(1,2)
    dist[5:12] = .25
    dist[15] = -.04
    age = fill(0.).long()
    age[7:9] = age.new_tensor([79,80])
    supported = fill(True).bool()
    supported[9] = False
    ticks = fill(0.).long()
    ticks[7] = 29
    limited = fill(0.).long()
    limited[11] = 1
    torques = torch.zeros(n,6,dtype=swing.dtype,device=device)
    torques[10:12,2] = 3.9
    torques[10:12,5] = -3.9
    angle = fill(math.radians(5.))
    probe = SimpleNamespace(cfg=cfg, dt=dt, modes=modes, crossed=crossed, commands=cmd,
        handoff_ticks=age, handoff_support_ticks=ticks, handoff_limit_ticks=limited,
        env=SimpleNamespace(sim=SimpleNamespace(data=data)), wheel_ids=ids, hip_ids=ids,
        robot=SimpleNamespace(data=SimpleNamespace(root_link_quat_w=q)), linear=actual[:,None],
        contacts=SimpleNamespace(top_all_substeps=supported), normal_support=fill(True).bool(),
        support_height=fill(.20)[:,None].repeat(1,2), action=SimpleNamespace(torques=torques,_wheel_action_ids=[2,5]),
        gravity=torch.stack((angle.sin(),fill(0.),-angle.cos()),1),
        angular=torch.stack((fill(0.),fill(math.radians(30.)),fill(0.)),1))
    r = handoff_rewards(probe,dist,fill(0.))
    check(r['split_swing'][:3]/dt,[0.,-.006,-.006])
    check(r['split_length'][:3]/dt,[0.,-.096,-.096])
    check(r['nominal_state'][3:6]/dt,[-.018,0.,-.018])
    check(r['align_length'][3:6]/dt,[-.02,0.,-.02])
    check(r['handoff_support'][5:10]/dt,[0.,.35*(.25+.75/30),.35,0.,0.])
    check(r['handoff_unloaded'][8:10]/dt,[0.,-.45])
    check(r['handoff_tilt'][6:9]/dt,[-.08,-.08,0.])
    check(r['handoff_rate'][6:9]/dt,[-.035,-.035,0.])
    check(r['handoff_saturation'][10:12]/dt,[0.,-.08])
    check(r['approach_band'][12:]/dt,[0.,0.,-.06,0.])
    ds,dl,dv = torch.autograd.grad(sum(x.sum() for x in r.values())/dt,(swing,gap,actual))
    check(ds[:6],[0.,-.12,.12,-.6,0.,-.6])
    check(dl[:6],[0.,-4.8,4.8,-4.,0.,-4.])
    check(dv[12:],[0.,0.,-1.2,0.])
    assert all(x[4]==0 for x in r.values())
    return dict(geometry=True, swing_gradient=ds[:4].tolist(), length_gradient=dl[:4].tolist(),
                speed_gradient=dv[12:].tolist(), window_ticks=80, support_ticks=30,
                continuous_limit_checked=True, zero_vx_and_crossed_checked=True, passed=True)
