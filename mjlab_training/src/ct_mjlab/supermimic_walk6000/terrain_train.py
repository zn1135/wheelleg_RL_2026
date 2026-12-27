"""Single-policy SuperMimic for the identified serial-leg robot. No teacher or PPO."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from ct_mjlab.supermimic.networks import mlp
from ct_mjlab.utils.reward_yaml import load_reward_section
from .buffer import ReplayBuffer
from .course import CourseEnv, TRACKS
from .terrain_policy import CourseActor, CONTRACT, DIRECT_CONTRACT, MEMORY, sensors

HORIZON = 16
WORLD_STEPS = 6
INITIAL = '09a21ed6a0775af73016dd4abfb0cc9d4642da190c814c280ccc3b8cfb85d3c5'
STATE = 28
TERRAIN = 9


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def layout(n, device):
    # 分组与保留集的十拍间隔互质，所有组都既有训练样本又有留出样本。
    i = torch.arange(n, device=device) % 31
    track = torch.where(i < 15, 0, (i-15) % (len(TRACKS)-1) + 1)
    track = torch.where(i == 29, 8, torch.where(i == 30, 13, track))
    return i, track


class CourseReplay(ReplayBuffer):
    widths = dict(state=STATE, target=STATE, action=6, history=18, command=3, memory=MEMORY,
                  ground=TERRAIN, hit=1)
    row_bytes = 4 * sum(widths.values()) + 2

    def window(self, length, batch, *, policy=False, holdout=False):
        ids = self.holdout if holdout else self.train
        if self.count < length:
            raise ValueError('Replay is shorter than requested window')
        draws = batch*2 if policy else batch
        first = max(0, self.count - self.steps)
        start = torch.randint(first, self.count-length+1, (draws,), device=self.device)
        worlds = ids[torch.randint(len(ids), (draws,), device=self.device)]
        if policy:
            # 不从失败状态启动想象。保留结束前的片段，屏蔽首次结束之后的所有输入。
            valid = (~self.data['done'][start % self.steps, worlds]).nonzero().flatten()
            if not len(valid):
                raise ValueError('No live starts')
            keep = valid[torch.arange(batch, device=self.device) % len(valid)]
            start, worlds = start[keep], worlds[keep]
        times = (start + torch.arange(length,device=self.device)[:,None]) % self.steps
        rows = {}
        for key, values in self.data.items():
            if policy and key in ('state','memory','history'):
                rows[key] = values[times[0],worlds]
            elif key in (('command','ground','done') if policy else ('state','action','target','ground','history','done','hit')):
                rows[key] = values[times,worlds]
        done = rows['done']
        rows['mask'] = torch.cat((torch.ones_like(done[:1]), ~done[:-1])).cumprod(0).bool()
        if policy:
            for key in ('command','ground'):
                # 越过原回合末尾时延续最后一条有效指令与地形，不借用复位后的任何量。
                idx = rows['mask'].long().cumsum(0)-1
                rows[key] = rows[key].gather(0, idx[...,None].expand_as(rows[key]))
        return rows


def state(env):
    # 前 16 项为延迟后的传感量，后 12 项只供世界模型和价值网络训练。
    return torch.cat((sensors(env.obs),env.linear,env.angular,env.gravity[:,:2],
                      env.height[:,None],env.measurement(),env.load[:,None]),1)


class Samples:
    def __init__(self, n, seed, device, actor):
        self.group, track = layout(n,device)
        self.env = env = CourseEnv(track,seed,training=True,direct=getattr(actor,'direct',False))
        self.actor = actor
        self.mem = env.obs.new_zeros(n,MEMORY)
        self.offsets = env.obs.new_tensor([-.12,-.06,-.03,0.,.025,.05,.09,.16,.28])
        self.plan = env.obs.new_empty(n,6)
        self.age = torch.zeros_like(track)
        self.roll(torch.arange(n,device=device))
        self.second = False

    def roll(self, ids):
        speed, turn, height, sign, wait, duration = torch.rand(6,len(ids),device=ids.device)
        group = self.group[ids]
        track = self.env.track[ids]
        sign = torch.where(sign<.5,1.,-1.)
        v = sign*(.15+speed*2.85)
        w = torch.zeros_like(v)
        h = .186+height*.165
        v = torch.where(group==0,0.,v)
        v = torch.where((group>=4)&(group<7),0.,v)
        w = torch.where((group>=4)&(group<7),sign*(4.+turn*8.),w)
        moving_spin = (group==7)|(group==8)
        v = torch.where(moving_spin,.25+speed*1.25,v)
        w = torch.where(moving_spin,sign*(5.+turn*3.5),w)
        hop = (group>=9)&(group<=12)
        v = torch.where(hop,torch.where(group<=10,0.,1.+speed*.9),v)
        h = torch.where(hop,.20+height*.10,h)
        v = torch.where(track>0,1.1+speed*1.2,v)
        h = torch.where(track>0,.235+height*.105,h)
        h = torch.where((track>0)&(track<=4),.30+.06*height,h)
        # 按回合随机起步时刻和运行时长，防止整批只看到同一相位。
        self.plan[ids] = torch.stack((v,w,h, (wait*80).floor(), (duration*85+140).floor(),sign),1)
        self.age[ids] = 0

    def commands(self):
        v,w,h,wait,trigger,sign = self.plan.unbind(1)
        g = self.group
        t = self.age - wait
        v = torch.where((g==3)&(t>310),-v,v)
        v = torch.where((g==13)&(t>265),0.,v)
        v = torch.where((g==7)|(g==8),v*((t-95.)/80.).clamp(0.,1.),v)
        changing = (g==0)|(g==5)|(g==14)
        h = torch.where(changing,.274+.079*torch.sin(t*.029+sign),h)
        hop = (g>=9)&(g<=12)
        if self.second:
            hop |= (g==1)|(g==13)
        h = torch.where(hop & ((t==trigger)|(t==trigger+336)),.56,h)
        return torch.stack((v*(t>=0), w*(t>=0), h),1)

    @torch.no_grad()
    def collect(self, noise):
        env = self.env
        cmd = self.commands()
        env.set_command(cmd)
        before = state(env)
        wheel_x = env.env.sim.data.xpos[:,env.wheel_ids,0].mean(1,keepdim=True)
        levels = env.ground_at(wheel_x+self.offsets)
        ground = levels-levels[:,3:4]
        action, mem, flight, _, _ = self.actor(before[:,:16],cmd,self.mem)
        rnd = torch.randn_like(action)*noise
        # 起跳对提前一拍的轮速很敏感，保留小幅探索。
        action = action + rnd*torch.where(flight[:,None], .16, 1.)
        action = action.clamp(-self.actor.limit,self.actor.limit)
        history = env.action_history
        done = env.transition(action,flight)
        end = state(env)
        hit = env.grounded | env.unloaded
        self.age += 1
        lateral = (env.position[:,1]-env.env.scene.env_origins[:,1]).abs()
        stop = (self.age>=790) | (env.position[:,0].abs()>19.) | (lateral>1.75)
        row = dict(state=before, target=end, action=action, history=history, memory=self.mem,
                   ground=ground, command=cmd, done=done|stop, failure=done, hit=hit[:,None].float())
        env.action_history = torch.cat((action,history[:,:12]),1)
        self.mem = mem.masked_fill(row['done'][:,None],0.)
        env.reset_rows(row['done'])
        self.roll(row['done'].nonzero().flatten())
        return row


class Dynamics(nn.Module):
    """Predict sensor and physical increments under the fixed 1/5/10 ms plant."""
    def __init__(self):
        super().__init__()
        self.net = mlp(STATE+24+TERRAIN, (384,256,192), STATE+1, normalized=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # 历史模型保留原掩码。直连由恢复入口切换为六路在本拍内都可影响物理终态。
        self.direct = False
        self.register_buffer('causal',torch.tensor([1.,0.,0.,1.,0.,0.]))
        self.register_buffer('unit', torch.tensor([.3,.5,1.5,.16,.16,1., .4,.4,.4,.4,
            .3,.3,1.8,.3,.3,1.8, 2.,1.,1., 1.,2.,6., .2,.2,.3,.12,.12,1.]))
        self.register_buffer('step',torch.tensor([.04,.08,.075,.012,.012,.012,
            .022,.022,.022,.022, .08,.08,.12,.08,.08,.12, .06,.06,.12,.2,.3,.27,.015,.015,.012,.01,.01,.6]))

    def forward(self, s, a, history, terrain):
        x = torch.cat((s/self.unit, a*self.causal, history, terrain*12.),1).clamp(-12.,12.)
        delta = self.net(x)
        if self.direct:
            # 髋反馈回看 4～5 ms，采样时本拍动作还未产生髋力矩。其他通道可读当拍动作。
            old = self.net(torch.cat((x[:,:STATE],torch.zeros_like(a),x[:,STATE+6:]),1))
            delta = torch.cat((delta[:,:6],old[:,6:12],delta[:,12:13],old[:,13:15],delta[:,15:]),1)
        return s+delta[:,:STATE]*self.step, delta[:,STATE]-4.

    def objective(self, batch):
        x = batch['state'][0]
        pred, logits = [], []
        for i in range(WORLD_STEPS):
            x, contact = self(x,batch['action'][i],batch['history'][i],batch['ground'][i])
            pred.append(x)
            logits.append(contact)
        diff = (torch.stack(pred)-batch['target'])/self.step
        # 失效终态参与拟合。只屏蔽同一窗口内复位后的其他回合。
        err = F.smooth_l1_loss(diff,torch.zeros_like(diff),reduction='none').mean(2)
        event = batch['hit'][:,:,0]
        classification = F.binary_cross_entropy_with_logits(torch.stack(logits),event,reduction='none')
        mask = batch['mask'].float()
        return ((err+.12*classification*(1.+12.*event))*mask).sum()/mask.sum().clamp(min=1.)


class CourseLearner:
    def __init__(self, initial, device, resume=None):
        if sha(initial)!=INITIAL:
            raise ValueError('Expected verified 3500/3750/3875/4000 inference weights')
        self.actor = CourseActor()
        self.actor.initialize(initial)
        self.actor.to(device)
        self.world = Dynamics().to(device)
        self.critic = mlp(STATE+TERRAIN+3+8,(256,128),1,normalized=True).to(device)
        self.rewards = load_reward_section('supermimic_walk6000','course')
        self.phase = torch.zeros((),device=device)
        self.discount = .99**torch.arange(HORIZON,device=device)[:,None]
        self.act_params = list(self.actor.delta.parameters())
        self.start = dict(actor_updates=0,critic_updates=0,world_updates=0)
        self.restore = None
        if resume:
            from ct_mjlab.playback.plant import verified_assets
            from .direct_can import TIMING
            saved = torch.load(resume,map_location='cpu',weights_only=True)
            assets = verified_assets('supermimic_walk6000')
            if saved['contract']==DIRECT_CONTRACT:
                assets['direct_can'] = TIMING
            if (saved['contract'] not in (CONTRACT,DIRECT_CONTRACT) or saved.get('inference_only')
                    or saved['assets']!=assets or saved['initialization_sha256']!=INITIAL
                    or saved['tracks']!=TRACKS or saved['rewards']!=self.rewards
                    or saved['horizon']!=HORIZON or saved['world_window']!=WORLD_STEPS
                    or saved['actor_updates']!=saved['critic_updates'] or not saved['actor_updates']):
                raise ValueError('Expected a complete course checkpoint for the identified old car')
            self.start = {k:saved[k] for k in self.start}
            self.restore = saved['optimizers']
            self.actor.load_state_dict(saved['actor'])
            self.critic.load_state_dict(saved['critic'])
            self.world.load_state_dict(saved['world'])
            self.actor.low_brake = self.actor.direct = self.world.direct = True
            self.world.causal.fill_(1.)
            for name, opt in self.restore.items():
                if not opt['state'] or any(int(v['step'])!=saved[name+'_updates'] for v in opt['state'].values()):
                    raise ValueError('Optimizer counter mismatch for '+name)

    def context(self,s,mem,cmd,ground):
        m = mem[:,125:133]
        return torch.cat((s/self.world.unit,ground*12.,cmd,m[:,:6],m[:,6:7]*.01,m[:,7:]),1).clamp(-12.,12.)

    def reward(self, x, cmd, act, prev, contact, zref, age, changes):
        c = self.rewards
        jump = (age>=141.) & (age<241.)
        push = (age>=144.) & (age<=157.)
        air = (age>=163.) & (age<=187.)
        landing = (age>=195.) & (age<=226.)
        vz = x[:,:,18]
        pitch = x[:,:,22]
        roll = x[:,:,23]
        height = x[:,:,24]
        diff = height-zref
        speed_error = x[:,:,16]-cmd[:,:,0]
        yaw_error = x[:,:,21]-cmd[:,:,1]
        # 高速与低速都保留二次项。奖励不能因把轮子抬离地面而提高。
        speed = torch.exp(-4.*speed_error.square()) - .2*speed_error.clamp(-4.,4.).square()
        turn = torch.exp(-yaw_error.square())-.06*yaw_error.clamp(-6.,6.).square()
        height_reward = torch.exp(-diff.square()/.001)-100.*diff.clamp(-.15,.15).square()
        posture = (roll.square()+pitch.square()).clamp(max=1.)
        tilt = torch.sigmoid((.61-posture.clamp(min=1.e-6).sqrt())/.04)
        safe = torch.sigmoid((height-.16)/.006)*tilt*(1.-contact.sigmoid())
        clearance = x[:,:,25:27].amin(-1)
        thrust = push*vz.clamp(-2.,3.)/3.
        flight = air*torch.tanh(clearance*4.)
        soft = landing*(torch.tanh((height-.205)*12.)-.22*vz.abs())
        tracking = c['speed']*speed+c['yaw']*turn
        control = c['acceleration']*(act-prev).square().mean(-1) + c['correction']*changes.square().mean(-1)
        r = (1.+tracking*torch.where(jump,.18,1.) + c['height']*height_reward*(~jump)
             - c['posture']*posture*10.-c['pitch_rate']*x[:,:,19:21].square().sum(-1).clamp(max=36.)
             + (1.+self.phase)*(c['takeoff']*thrust+c['air']*flight+c['landing']*soft)
             - c['failure']*(1.-safe)-control)
        return .01*r, safe

    def imagine(self,batch):
        x, mem, hist = batch['state'], batch['memory'], batch['history']
        cmd = batch['command']
        ground = batch['ground']
        states, results, actions, logs, targets, ages, changes = [],[],[],[],[],[],[]
        for i in range(HORIZON):
            states.append(self.context(x,mem,cmd[i],ground[i]))
            action, mem, _, zref, change = self.actor(x[:,:16],cmd[i],mem)
            x,logit = self.world(x,action,hist,ground[i])
            hist = torch.cat((action,hist[:,:12]),1)
            results.append(x)
            logs.append(logit)
            actions.append(action)
            targets.append(zref)
            ages.append(mem[:,131])
            changes.append(change)
        states.append(self.context(x,mem,cmd[-1],ground[-1]))
        actions = torch.stack(actions)
        prev = torch.cat((batch['history'][None,:,:6],actions[:-1]),0)
        rew,safe = self.reward(torch.stack(results),cmd,actions,prev,torch.stack(logs),
                               torch.stack(targets),torch.stack(ages),torch.stack(changes))
        # 固定展开，避免 cumprod 反向在含零判定时同步主机。
        prefix = [safe[0]]
        for survive in safe[1:].unbind(0):
            prefix.append(prefix[-1]*survive)
        alive = torch.stack(prefix)
        weight = torch.cat((torch.ones_like(safe[:1]),alive[:-1]))
        terminal = self.critic(states[-1]).flatten()
        objective = (self.discount*weight*rew).sum(0)+ .99**HORIZON*alive[-1]*terminal
        # 价值网络能读取地形和物理状态，演员只读取当前传感量、指令和历史。
        with torch.no_grad():
            values = self.critic(torch.stack(states)).squeeze(-1)
            target = values[-1]
            returns = []
            for i in reversed(range(HORIZON)):
                target = rew[i]+.99*safe[i]*(.05*values[i+1]+.95*target)
                returns.append(target)
        return -objective.mean(),torch.stack(states[:-1]).detach(),torch.stack(returns[::-1]),actions

    def gradients(self, batch):
        self.critic.requires_grad_(False)
        self.world.requires_grad_(False)
        try:
            loss,states,values,actions = self.imagine(batch)
            loss.backward()
        finally:
            self.world.requires_grad_(True)
            self.critic.requires_grad_(True)
        value_loss = F.smooth_l1_loss(self.critic(states).squeeze(-1), values)
        value_loss.backward()
        return loss, value_loss, actions


class Update:
    """用 CUDA Graph 重放固定形状的前向与反向，优化器更新始终显式计数。"""
    def __init__(self, model, params, lr, objective, batch, stream):
        self.model = model
        self.params = list(params)
        self.optimizer = torch.optim.Adam(self.params, lr=lr, fused=True)
        self.batch = {k:v.clone() for k,v in batch.items()}
        self.objective = objective
        self.graph = torch.cuda.CUDAGraph()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.compute()
            with torch.cuda.graph(self.graph,stream=stream):
                self.values = self.compute()
        torch.cuda.current_stream().wait_stream(stream)

    def compute(self):
        self.model.zero_grad(set_to_none=True)
        result = self.objective(self.batch)
        if isinstance(result,tuple):
            loss,critic,actions = result
            stats = torch.stack((loss.detach(),critic.detach(),actions.detach().abs().amax()))
        else:
            result.backward()
            stats = result.detach().reshape(1)
        return stats

    def step(self, batch, *, learn):
        for k,v in batch.items():
            self.batch[k].copy_(v)
        self.graph.replay()
        norm = nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
        nn.utils.clip_grad_value_(self.params,.1)
        if learn:
            self.optimizer.step()
        return torch.cat((self.values,norm.reshape(1)))


class Engine:
    def __init__(self, learner, replay, batch):
        self.learner = learner
        self.replay = replay
        self.batch = batch
        stream = torch.cuda.Stream()
        self.world = Update(learner.world,learner.world.parameters(),.0004,learner.world.objective,
                            self.world_batch(),stream)
        # 反向捕获同时写 actor 和 critic 两组梯度，优化器各自独立。
        self.critic = torch.optim.Adam(learner.critic.parameters(),lr=.00025,fused=True)
        def gradients(b):
            learner.critic.zero_grad(set_to_none=True)
            return learner.gradients(b)
        self.policy = Update(learner.actor,learner.act_params,.000085,gradients,self.policy_batch(),stream)
        if learner.restore:
            for name,opt in self.optimizers().items():
                opt.load_state_dict(learner.restore[name])
            learner.restore = None

    def world_batch(self, holdout=False):
        return self.replay.window(WORLD_STEPS,self.batch,holdout=holdout)

    def policy_batch(self):
        return self.replay.window(HORIZON,self.batch,policy=True)

    def policy_step(self, learn):
        metrics = self.policy.step(self.policy_batch(),learn=False)
        critic_norm = nn.utils.clip_grad_norm_(self.learner.critic.parameters(),1.,error_if_nonfinite=True)
        if not torch.isfinite(metrics).all():
            raise FloatingPointError('Nonfinite rollout or policy gradient')
        if learn:
            self.policy.optimizer.step()
            self.critic.step()
        return torch.cat((metrics,critic_norm.reshape(1)))

    def optimizers(self):
        return dict(world=self.world.optimizer, actor=self.policy.optimizer, critic=self.critic)


def save(directory, name, engine, stream, counts, elapsed, args):
    learner = engine.learner
    record = dict(contract=DIRECT_CONTRACT if args.resume else CONTRACT, initialization_sha256=INITIAL, input_sha256=sha('source.sha256'),
        args=vars(args), plant=stream.env.installed, assets=stream.env.assets, tracks=TRACKS,
        horizon=HORIZON, world_window=WORLD_STEPS, elapsed_s=elapsed, **counts,
        transitions=engine.replay.count*stream.env.num_envs, rewards=learner.rewards,
        actor=learner.actor.state_dict(), world=learner.world.state_dict(),
        critic=learner.critic.state_dict(), optimizers={k:o.state_dict() for k,o in engine.optimizers().items()})
    if args.resume:
        record.update(parent_sha256=sha(args.resume),parent_updates=learner.start,
                      new_actor_updates=counts['actor_updates']-learner.start['actor_updates'])
    target = directory/name
    if target.exists():
        raise FileExistsError(target)
    temp = target.with_suffix('.tmp')
    torch.save(record,temp)
    temp.replace(target)


def train(args):
    started = time.monotonic()
    end = started + args.seconds
    directory = Path(args.log_dir)
    directory.mkdir(parents=True,exist_ok=False)
    device = 'cuda:0'
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_name()
    if 'Blackwell' not in gpu:
        raise ValueError('This run requires the requested G4')
    pre = json.loads(Path(args.preflight).read_text())
    if not (pre['passed'] and pre['gpu']==gpu and pre['adam_updates']==0
            and pre['source']==sha('source.sha256') and pre['initial']==sha(args.initial)
            and pre['envs']==args.num_envs and pre['batch']==args.batch
            and pre.get('resume_sha256')==(sha(args.resume) if args.resume else None)):
        raise ValueError('Check does not match these inputs')
    learner = CourseLearner(args.initial,device,args.resume)
    sampler = Samples(args.num_envs,args.seed,device,learner.actor)
    replay = CourseReplay(args.num_envs,384,device)
    writer = SummaryWriter(str(directory))
    counts = learner.start.copy()
    if args.resume:
        if not pre.get('direct_verified') or pre['parent_updates']!=counts:
            raise ValueError('Direct-CAN preflight required for this parent')
        print('RESTORED',counts,sha(args.resume),flush=True)
        if counts['actor_updates']>=10950:
            learner.phase.fill_(1.)
            sampler.second = True
    def seconds():
        return time.monotonic()-started
    try:
        for _ in range(64):
            replay.append(sampler.collect(.045))
        engine = Engine(learner,replay,args.batch)
        print('PREFLIGHT_VERIFIED',gpu,pre['source'],flush=True)
        # 就绪、预采集与世界模型预热也计入墙钟预算，提前留出保存时间。
        for tick in range(-args.warmup,args.updates):
            if time.monotonic() >= end-12.:
                break
            if tick>=0 and counts['actor_updates']==10950:
                learner.phase.fill_(1.)
                sampler.second = True
                print('PHASE_2',counts,seconds(),flush=True)
            t = max(0,tick)/args.updates
            if args.resume:
                t = min(1., (learner.start['actor_updates']+max(0,tick))/15950.)
            row = sampler.collect(.035*(1.-.7*t))
            replay.append(row)
            for _ in range(4 if tick<0 else 2):
                wm = engine.world.step(engine.world_batch(),learn=True)
                counts['world_updates'] += 1
            if tick < 0:
                if tick%100==0:
                    print('warmup',tick,seconds(),float(wm[0]),flush=True)
                continue
            engine.policy.optimizer.param_groups[0]['lr'] = (.000015+.00007*(1.+math.cos(t*math.pi))*.5)
            metrics = engine.policy_step(True)
            counts['actor_updates'] += 1
            counts['critic_updates'] += 1
            index = counts['actor_updates']
            if index%50==0 or index==1:
                if sampler.env.env.sim.wp_data.overflow.numpy().any():
                    raise RuntimeError('GPU solver capacity exceeded')
                with torch.no_grad():
                    test = learner.world.objective(engine.world_batch(holdout=True))
                values = dict(world=float(wm[0]),test=float(test),loss=float(metrics[0]),
                    value=float(metrics[1]),actor_grad=float(metrics[3]),critic_grad=float(metrics[4]),
                    done=float(row['failure'].float().mean()),contact=float(row['hit'].mean()))
                if not all(math.isfinite(value) for value in values.values()):
                    raise FloatingPointError(values)
                for key,value in values.items():
                    writer.add_scalar('course/'+key,value,index)
                print('step',index,'time',round(seconds(),2),*(f'{k}={v:.6g}' for k,v in values.items()),flush=True)
            if index%500==0 or index in (50,125,250,10950) or (args.resume and tick in (49,124,249)):
                save(directory,f'course_{index}.pt',engine,sampler,counts,seconds(),args)
                writer.flush()
        save(directory,'final.pt',engine,sampler,counts,seconds(),args)
        print('TRAINING_COMPLETE',counts,'seconds',seconds(),flush=True)
    finally:
        writer.close()
        sampler.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial',required=True)
    parser.add_argument('--preflight',required=True)
    parser.add_argument('--resume')
    parser.add_argument('--log-dir',required=True)
    parser.add_argument('--num-envs',type=int,default=4096)
    parser.add_argument('--batch',type=int,default=1024)
    parser.add_argument('--seed',type=int,default=71)
    parser.add_argument('--warmup',type=int,default=650)
    parser.add_argument('--updates',type=int,required=True)
    parser.add_argument('--seconds',type=int,required=True)
    args = parser.parse_args()
    if not (0<args.updates<=15950 and 0<args.seconds<=14400):
        parser.error('Updates or time exceeds approved budget')
    train(args)


if __name__=='__main__':
    main()
