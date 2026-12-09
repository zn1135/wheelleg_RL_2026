"""Different-height single platforms for native MuJoCo interaction."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / 'artifacts/fudan_ppo_step/20261117-v7-final3200-01/training/model_final.pt'


class ManualStepPolicies:
    """Select compatible walk, step and optional parking Actors."""
    def __init__(self, walk_checkpoint, step_checkpoint, step_policy, step_metadata, *,
                 start_step=False, parking_checkpoint=None):
        from dataclasses import replace
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_record
        from ct_mjlab.fudan_ppo_walk.policy import load_policy
        walk_policy, walk_metadata = load_policy(walk_checkpoint)
        self.training_disturbances = dict(walk=walk_metadata['disturbances'], step=step_metadata['disturbances'])
        # 与坡道交互相同：不施加训练外力/推扰，保留原动作和传感延迟。
        conditions = replace(from_record(walk_metadata['disturbances']), pushes=False,
            external_force_range=(0., 0.), external_torque_range=(0., 0.))
        walk_metadata = dict(walk_metadata, disturbances=conditions.record())
        keys = ('contract', 'reset_contract', 'reference', 'control', 'control_timing',
                'physical_wheel_model', 'wheel_response', 'disturbances')
        for key in keys:
            # JSON统一list/tuple表示；参数值、物理时序及历史语义必须相同。
            if json.dumps(walk_metadata[key], sort_keys=True) != json.dumps(step_metadata[key], sort_keys=True):
                raise ValueError(f'Walk/step physical interface differs: {key}')
        self.policies = dict(walk=walk_policy, step=step_policy)
        self.metadata = dict(walk=walk_metadata, step=step_metadata)
        paths = dict(walk=walk_checkpoint, step=step_checkpoint)
        if parking_checkpoint is not None:
            parking, parking_metadata = load_policy(parking_checkpoint)
            for key in keys + ('physical_leg_load',):
                if json.dumps(parking_metadata.get(key), sort_keys=True) != json.dumps(step_metadata.get(key), sort_keys=True):
                    raise ValueError(f'Step/parking physical interface differs: {key}')
            if (self.metadata['step']['training_recipe']['step'].get('command_curriculum') != 'fixed_forward_2mps'
                    or parking_metadata['task'] != 'fudan_ppo_step'):
                raise ValueError('Parking handoff requires a fixed-forward stair policy and a stair parking policy')
            self.policies['parking'] = parking
            self.metadata['parking'] = parking_metadata
            self.training_disturbances['parking'] = parking_metadata['disturbances']
            paths['parking'] = parking_checkpoint
        self.checkpoints = {role: dict(checkpoint=str(Path(path).resolve()),
            sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(), iterations=self.metadata[role]['iterations'])
            for role, path in paths.items()}
        self.mode = self.initial_mode = 'step' if start_step else 'walk'
        self.walk_height = .26
        self.transitions = []
        self.reset_parking()

    @property
    def parking_enabled(self):
        return 'parking' in self.policies

    def reset_parking(self):
        self.has_driven = False
        self.active_role = self.mode

    def apply_step_command(self, command):
        if self.parking_enabled and self.mode == 'step':
            command[:2] = (self.step_keyboard_speed if command[0] > 0. else 0., 0.)

    @property
    def height_max(self):
        return .35 if self.mode == 'step' else .30

    @property
    def command_limits(self):
        return (2.5, 2.) if self.mode == 'step' else (3., 10.)

    @property
    def step_keyboard_speed(self):
        step = self.metadata['step']['training_recipe']['step']
        if step.get('command_curriculum') == 'fixed_forward_2mps':
            return float(step['approach_speed'][0])
        return 1.

    @property
    def normal_step_turn(self):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import FRICTION_RECIPE
        version = self.metadata['step']['training_recipe']['step'].get('version')
        return self.mode == 'step' and not self.parking_enabled and version == FRICTION_RECIPE

    @property
    def keyboard_commands(self):
        if self.mode == 'walk':
            return (3., 2.)
        yaw = 0. if self.parking_enabled else 2. if self.normal_step_turn else .5
        return (self.step_keyboard_speed, yaw)

    def limit_keyboard_turn(self, command):
        if self.normal_step_turn and abs(command[0]) > 1e-6:
            command[1] = np.clip(command[1], -1., 1.)

    def select(self, mode, env):
        if mode == self.mode:
            return False
        if mode not in ('walk', 'step'):
            raise ValueError('Expected walk or step policy')
        previous = self.mode
        if mode == 'step':
            self.walk_height = float(np.clip(env.command[2], .22, .30))
            env.command[2] = .35
        else:
            env.command[2] = self.walk_height
        # 不复位物理、PD、上一动作、FIFO或125维历史；下一个策略拍直接选新Actor。
        self.mode = mode
        self.reset_parking()
        self.transitions.append(dict(time_s=float(env.data.time), before=previous, after=mode,
                                     height_command_m=float(env.command[2])))
        return True

    def act_inference(self, observation, history):
        self.active_role = self.mode
        if self.parking_enabled and self.mode == 'step':
            vx = float(observation[0, 6])
            self.has_driven |= vx > 0.
            if self.has_driven and vx == 0. and float(observation[0, 7]) == 0.:
                self.active_role = 'parking'
        return self.policies[self.active_role].act_inference(observation, history)

    def record(self):
        return dict(initial_mode=self.initial_mode, active_mode=self.mode, active_role=self.active_role,
                    checkpoints=self.checkpoints, transitions=self.transitions,
                    training_disturbances=self.training_disturbances,
                    playback_disturbances={role: value['disturbances'] for role, value in self.metadata.items()})


def layout(metadata):
    step = metadata['training_recipe']['step']
    heights = [h for h in step['heights'] if h > 0]
    if len(heights) > 9:
        raise ValueError('Native platform selection supports up to nine heights')
    result = [dict(key='0', height=0., offset=(-25., -2., 0.), label='0: flat')]
    for i, height in enumerate(heights):
        result.append(dict(key=str(i + 1), height=height,
            offset=(10. * (i % 3) - 15., 4. * (i // 3) - 6., 0.),
            label=f'{i + 1}: {height * 1000:g} mm'))
    for item in result:
        x, y, _ = item['offset']
        item['spawn'] = (x + (4. - step['approach_distance'][1] if item['height'] else 5.), y + 2.)
        item['edge'] = (x + 4., y + 2.) if item['height'] else None
    return result


def build_model(metadata):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.terrain import PlatformCfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import mechanical_spec
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import make_env_cfg
    step = metadata['training_recipe']['step']
    spec = mechanical_spec()
    spec.worldbody.add_body(name='terrain')
    # 直接使用训练的盒体生成器，尺寸、侧障碍和垂直沿保持一致。
    for item in layout(metadata):
        level = step['heights'].index(item['height'])
        config = PlatformCfg(mode='up' if level else 'flat', size=tuple(step['patch_size']),
            heights=tuple(step['heights']), width=step['width'], depth=step['depth'],
            side_obstacle_level=step['side_obstacle_level'],
            side_obstacle_height=step['side_obstacle_height'],
            approach_distance=tuple(step['approach_distance']))
        output = config.function(level / (len(step['heights']) - 1), spec, np.random.default_rng(1))
        for index, geometry in enumerate(output.geometries):
            geom = geometry.geom
            geom.name = f'step_{item["key"]}_{index}'
            geom.pos = np.asarray(geom.pos) + item['offset']
            geom.rgba = ((.22, .27, .31, 1.) if index == 0 else
                         (.25 + item['height'], .62 - item['height'], .35, 1.) if index == 1 else
                         (.42, .43, .47, 1.))
    model = spec.compile()
    make_env_cfg(play=True).sim.mujoco.apply(model)
    model.opt.timestep = metadata['control_timing']['physics_dt']
    model.geom_friction[:, 0] = .8
    terrain_id = model.body('terrain').id
    model.geom_priority[model.geom_bodyid != terrain_id] = 1
    model.vis.headlight.ambient[:] = .4
    model.vis.headlight.diffuse[:] = .5
    return model
