"""Continuous visual imitation of the rolling PPO controller.

The estimator uses the observed wheel speeds as a motion model. Each camera update
can revise the estimate. No pose, floor flag, trial index or contact enters inference.
"""
import torch
from torch import nn
from ct_mjlab.playback.plant import sha
from ct_mjlab.sensors import D430DepthEncoder
from .coach import Coach

VISION = 'down-vision-rolling-student-v2'


def load_sensor(teacher,coach,sensor):
    data=torch.load(sensor,map_location='cpu',weights_only=True)
    if data['version']!=VISION or data['teacher']!=sha(teacher):
        raise ValueError('Incompatible sensor or teacher')
    net=Range().cuda().eval().requires_grad_(False)
    net.load_state_dict(data['sensor'])
    if 'settling' in data:
        coach.settling=data['settling'].cuda()
    if 'braking' in data:
        original=coach.feedback.state_dict()
        assert set(data['braking'])=={k for k in original if k.startswith(('brake.','hold.'))}
        coach.feedback.load_state_dict({**original,**data['braking']})
    if 'touchdown' in data:
        from .touchdown_ppo import Touchdown
        coach.touchdown=Touchdown().to(coach.noise_scale.device).eval().requires_grad_(False)
        coach.touchdown.load_state_dict(data['touchdown'])
    if 'level' in data:
        assert 'touchdown' not in data
        coach.level=data['level'].cuda()
    if 'balance' in data:
        from .balance_ppo import Balance
        coach.balance=Balance().to(coach.noise_scale.device).eval().requires_grad_(False)
        coach.balance.load_state_dict(data['balance'])
    if 'damping' in data:
        from .response import Damping
        coach.damping=Damping(data['damping']).to(coach.noise_scale.device)
    if 'antiroll' in data:
        coach.antiroll=data['antiroll'].cuda()
    if 'roll_smooth' in data:
        coach.roll_smooth=data['roll_smooth'].cuda()
    if data.get('lip_lowspeed_unlock',False):
        coach.lip_lowspeed_unlock=True
    if 'right_landing' in data:
        from .right_landing import Catch
        coach.right_landing=Catch(data.get('catch_threshold',.020),data.get('catch_speed_limit')).to(coach.noise_scale.device).eval().requires_grad_(False)
        coach.right_landing.load_state_dict(data['right_landing'])
    if 'lip_robust' in data:
        from .lip_robust import LipGuard
        coach.lip_robust=LipGuard().to(coach.noise_scale.device).eval().requires_grad_(False)
        coach.lip_robust.load_state_dict(data['lip_robust'])
    return net,data


class Range(nn.Module):
    """预测当前轮轴到首沿的有符号距离。前进为正，经过后距离变负。"""
    def __init__(self):
        super().__init__()
        self.encoder = D430DepthEncoder(proprio_dim=26, latent_dim=1)

    def initial(self,n):
        return self.encoder.head[0].weight.new_zeros(1,n,129)

    @staticmethod
    def movement(o):
        return (.006*(o[...,15]-o[...,18])).clamp(-.02,.035)

    def forward(self,obs,depth,state):
        odo=state[0,:,128:]
        features=torch.cat((obs,odo),1)
        output,hidden=self.encoder(depth*3.,features,state[:,:,:128].contiguous())
        distance=.8+.25*output[:,0]-odo[:,0]
        advance=odo+self.movement(obs)[:,None]
        return distance,torch.cat((hidden,advance[None]),2)

    def sequence(self,obs,depth,index):
        b,t,_=obs.shape
        delta=self.movement(obs)
        odo=torch.cat((delta[:,:1]*0.,delta[:,:-1]),1).cumsum(1)
        # 训练时相同的保持帧只做一次卷积，重放时仍逐拍更新 GRU。
        e=self.encoder
        visual=e.cnn(depth.reshape(-1,1,27,48)*3.).reshape(b,depth.shape[1],-1)
        inputs=torch.cat((visual[:,index],obs,odo[:,:,None]),2)
        fused=e.fusion(inputs)
        h,_=e.gru(fused)
        return .8+.25*e.head(h).squeeze(-1)-odo


class Student(nn.Module):
    """只读 PPO 动作层与相机记忆联合执行。动作用原观测顺序，首拍全零状态。"""
    def __init__(self,coach,sensor):
        super().__init__()
        self.coach=coach
        self.sensor=sensor

    def initial(self,n):
        return self.sensor.initial(n).new_zeros(1,n,249)

    def forward(self,obs,depth,state):
        v=state[0]
        distance,hidden=self.sensor(obs,depth,state[:,:,:129])
        # 旧底座中的上阶保留槽在独立直下任务中不使用。
        prior=torch.cat((v[:,129:146],v.new_zeros(len(v),111),v[:,146:246],
                         v.new_full((len(v),1),-2.),v.new_zeros(len(v),3),v[:,246:249]),1)
        action,h,_=self.coach.act(obs,prior,distance,obs.new_zeros(len(v),4))
        carry=torch.cat((hidden[0],h[:,:17],h[:,128:228],h[:,232:]),1)
        return action,carry[None]


class Camera:
    def __init__(self,net,n):
        self.net=net
        self.h=net.initial(n)
        self.distances=[]

    def reset(self):
        self.h.zero_()
        self.distances=[]

    def step(self,obs,depth):
        d,self.h=self.net(obs,depth,self.h)
        self.distances.append(d.clone())
        return d
