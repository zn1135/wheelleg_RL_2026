"""直下专项：在已学习的 2.5 m/s 动作上，PPO 选择触沿反应和连续反馈修正。"""
import hashlib
import torch
from torch import nn
from scripts.agent.aa_joint.down25_export import Forward
from scripts.agent.aa_joint.straight import symmetric

VERSION = 'down-vision-rolling-ppo-v2'
PRIOR = '3917684fb62849d7cf6e8a6b442f13fbb0345657a51b6aefd78ca972d55c824a'


def mlp(n, out):
    net=nn.Sequential(nn.Linear(n,64),nn.ELU(),nn.Linear(64,48),nn.ELU(),nn.Linear(48,out))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def components(v):
    return (v[:,:3]-v[:,3:])*.5


def state(o):
    # 正向合量。左右偏差仍由原有的车身反馈通路处理。
    angle=(o[:,9:11]-o[:,11:13])*.5
    vel=components(o[:,13:19])
    prev=components(o[:,19:25])
    return torch.cat((o[:,1:2]*4.,o[:,3:4]*12.,angle*4.,vel[:,:2]*4.,
        (vel[:,2:3]-1.2)*2.,prev[:,:2],prev[:,2:3]*.25,o[:,2:3]*4.,o[:,4:5]*6.),1).clamp(-4.,4.)


class Feedback(nn.Module):
    def __init__(self):
        super().__init__()
        self.start=mlp(12,1)
        self.lift=mlp(27,3)
        self.cross=mlp(27,3)
        self.brake=mlp(27,3)
        self.hold=mlp(27,3)
        self.surface=mlp(19,3)
        self.register_buffer('centers',torch.linspace(0.,1.,10))
        self.register_buffer('scale',torch.tensor([[.38,.25,1.4],[.12,.12,.8],[.09,.10,.60],[.014,.015,.09]]))
        self.register_buffer('sigma',torch.tensor([.38,.28,.23,.22]))
        self.register_buffer('factor',torch.tensor([1.,1.,1.,1.]))
        self.register_buffer('band',torch.linspace(-1.,.2,7))

    def logit(self, x, distance):
        # 初始化在旧策略的过沿区间，之后由网络根据当前状态每拍做出起动选择。
        wheel=(.5*x[:,6]+1.2)*1.2
        init=.06+.094*wheel+.035*x[:,1]
        return (init-distance)/.013 + 4.*self.start(x).flatten()

    def features(self, x, h, a, index, age):
        elapsed=torch.where(index==0,age/35.,(age-35.)/80.)
        elapsed=torch.where(index==2,h[:,4]/65.,elapsed)
        elapsed=torch.where(index==3,(h[:,4]-65.)/150.,elapsed)
        phi=(1.-9.*(elapsed[:,None]-self.centers).abs()).clamp(0.,1.)
        return torch.cat((x,components(a)*.35,(h[:,3:4]-1.25)*2.,elapsed[:,None],phi),1).clamp(-5,5)

    def mean(self,x,index,distance):
        z=self.lift(x)
        for i,net in enumerate((self.cross,self.brake,self.hold),1):
            z=torch.where((index==i)[:,None],net(x),z)
        # 过第一沿后也读当前地形，比较地形进度与本体响应，避免只按经过的拍数动作。
        near=(1.-5.*(distance[:,None]-self.band).abs()).clamp(0.,1.)
        adjust=self.surface(torch.cat((x[:,:12],near),1))
        return torch.where((index<=1)[:,None],z+.6*adjust,z)


class Coach(nn.Module):
    """直下专用，输入不含台阶编号或未来信息。学生用连续图像替代教师的地形量。"""
    def __init__(self):
        super().__init__()
        # 旧 Walk 加载器保留了未参与推理的价值网络。固定其初始化，便于校验整份底座。
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(3821)
            self.prior=Forward('0').eval().requires_grad_(False)
        self.feedback=Feedback().cuda()
        self.names=('start','lift','cross','brake','hold')
        self.register_buffer('noise_scale',torch.tensor(1.,device='cuda'))
        self.register_buffer('settling',None)
        self.register_buffer('level',None)
        self.touchdown=None
        self.balance=None
        self.damping=None
        self.right_landing=None
        self.lip_robust=None
        self.lip_lowspeed_unlock=False
        self.register_buffer('antiroll',None)
        self.register_buffer('roll_smooth',None)

    def initial(self,n):
        h=torch.zeros(n,235,device=self.noise_scale.device)
        h[:,228]=-2.
        return h

    def act(self,o,h,distance,noise):
        f=self.feedback
        x=state(o)
        logit=f.logit(x,distance)
        if self.lip_lowspeed_unlock:
            near_stall=(distance<.25)&(o[:,15]-o[:,18]<1.2)&(o[:,15]-o[:,18]>.10)
            waiting=(h[:,1]==0)&(o[:,6]>0)&((o[:,15]-o[:,18]>1.)|near_stall)
            start=(logit>=noise[:,0])|near_stall
            stall_kick=waiting&near_stall
        else:
            waiting=(h[:,1]==0)&(o[:,6]>0)&(o[:,15]-o[:,18]>1.)
            start=logit>=noise[:,0]
            stall_kick=None
        # 用每拍地形决策选择运动分支，屏蔽旧版一次预读积分触发。
        virtual=torch.where(start,0.,torch.maximum(distance,distance.new_full((),.6)))
        prior=torch.where(waiting,virtual,h[:,0])
        phased=self.settling is not None and self.settling.shape[0]>42
        if phased:
            from .settle import brake_phase
            phase=brake_phase(h[:,4],h[:,3],self.settling.expand(len(o),-1))
            inputs=torch.cat((prior[:,None],h[:,1:4],phase[:,None],h[:,5:232]),1)
        else:
            inputs=torch.cat((prior[:,None],h[:,1:232]),1)
        if stall_kick is not None:
            o_prior=torch.cat((
                o[:,:15],
                torch.where(stall_kick,o.new_full((len(o),),1.1),o[:,15])[:,None],
                o[:,16:18],
                torch.where(stall_kick,o.new_full((len(o),),-1.1),o[:,18])[:,None],
                o[:,19:],
            ),1)
            a,carry=self.prior(o_prior,inputs[None])
        else:
            a,carry=self.prior(o,inputs[None])
        carry=carry[0]
        age=carry[:,1]
        braking=o[:,6]==0.
        idx=torch.where(braking,2+(carry[:,4]>65).long(),(age>35).long())
        active=braking|((age>0)&(age<=115))
        tick=torch.where(braking,carry[:,4],age)
        period=torch.where(idx==3,8.,4.)
        decide=active&(((tick-1)%period==0)|(tick==36)|(braking&(tick==66)))
        feat=f.features(x,carry,a,idx,age)
        mean=f.mean(feat,idx,distance)
        z=mean+noise[:,1:]*self.noise_scale*f.sigma[idx,None]
        effect=f.scale[idx]*f.factor[idx,None]*z.tanh()
        correction=torch.where(decide[:,None],effect,h[:,232:])
        correction=torch.where(active[:,None],correction,0.)
        result=a+symmetric(*correction.unbind(1))
        if self.settling is not None:
            from .settle import command
            result=command(o,result,carry[:,4],self.settling.expand(len(o),-1))
        if self.touchdown is not None:
            result=self.touchdown(o,result,distance)
        if self.level is not None:
            from .landing import level
            result=level(o,result,distance,self.level.expand(len(o),-1))
        if phased:
            # 内存第 4 位仍然是实际收到零速命令的拍数，不累加提前量。
            ticks=torch.where(carry[:,4]>0.,h[:,4]+1.,0.)
            carry=torch.cat((carry[:,:4],ticks[:,None],carry[:,5:]),1)
        if self.balance is not None:
            result=self.balance(o,result,carry[:,4])
        if self.damping is not None:
            result=self.damping(o,result,carry[:,4])
        if self.antiroll is not None:
            from .rest import quiet
            result=quiet(o,result,carry[:,4],self.antiroll.expand(len(o),-1))
        if self.roll_smooth is not None:
            from .rest import quiet
            # 高腿长 Step-hold 早期（ticks>=5）抑制 ~10 Hz 左右髋差动 roll 抖动
            p=self.roll_smooth.expand(len(o),-1)
            result=quiet(o,result,carry[:,4],p[:,:8])
            if p.shape[1]>8:
                start,span=p[:,0],p[:,1]
                kd,lim=p[:,8],p[:,9]
                w=((carry[:,4]-start)/span).clamp(0.,1.)
                df=(kd*4.*o[:,0]).clamp(-lim,lim)
                result=result+w[:,None]*torch.stack((df,-df,torch.zeros_like(df),df,-df,torch.zeros_like(df)),1)
        if self.right_landing is not None:
            result=self.right_landing(o,result,distance,age,carry[:,0])
        if self.lip_robust is not None:
            result=self.lip_robust(o,result,distance,age)
        out=torch.cat((carry,correction),1)
        gate=torch.stack([distance,logit,waiting,start],1)
        motor=torch.cat([idx[:,None],decide[:,None],mean,z],1)
        return result,out,torch.cat((feat,gate,motor),1)

    def digest(self):
        h=hashlib.sha256()
        for k,v in self.prior.state_dict().items():
            h.update(k.encode())
            h.update(v.cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def restore(self,path):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['version']==VERSION and ck['prior']==self.digest()
        self.feedback.load_state_dict(ck['feedback'])
        self.settling=ck['settling'].to(self.noise_scale.device) if 'settling' in ck else None
        return ck


class Captured:
    def __init__(self,w,net):
        self.w=w
        self.net=net
        self.prior=net.digest()
        self.h=net.initial(w.n)
        self.dist=self.h.new_zeros(w.n)
        self.noise=self.h.new_zeros(w.n,4)
        self.noise[:,0]=0.
        def forward():
            self.action,carry,self.log=net.act(w.d.obs,self.h,self.dist,self.noise)
            self.h.copy_(carry)
        for _ in range(2):forward()
        self.g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g,stream=w.stream,capture_error_mode='thread_local'):
            forward()
        self.reset()

    def reset(self):
        self.h.zero_()
        self.h[:,228]=-2.

    def step(self,distance,noise=None):
        self.dist.copy_(distance)
        if noise is None:self.noise.zero_()
        else:self.noise.copy_(noise)
        self.g.replay()
        return self.action
