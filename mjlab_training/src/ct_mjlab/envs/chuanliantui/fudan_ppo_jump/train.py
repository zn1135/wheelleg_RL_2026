"""独立模型、预算和日志；使用共用的复旦 PPO 采样和优化器。"""
from datetime import datetime
import json
import time
import torch
from ct_mjlab.fudan_ppo_walk.contract import make_network
from ct_mjlab.envs import task_registry
from ..direct_can import source_config
from ct_mjlab.utils.task_registry import LOG_ROOT
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import FudanRunner, snapshot
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale, dr_record, without_real_car_training_plant
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import (TASK, LANDING_RECIPE, STOP_SINK_RECIPE, PRELOAD_RECIPE,
                     PEAK_RECIPE, ADDITIVE_PEAK_RECIPE, SENSOR_DR_RECIPE, REAL_HANDOFF_RECIPE, jump_config, recipe_record,
                     SHORT_DELAY_ADDITIVE_PEAK_RECIPE, configure_clean_contact, without_clean_contact)

PRELOAD_5200_SHA = '1f1ae7d029c6f741a84b6b703d2ce496a4787c4d29c0934deeb9582c2aa17f80'


def load_jump_policy(checkpoint, device="cpu"):
    jump_saved = torch.load(checkpoint,map_location=device,weights_only=False)
    saved_recipe = jump_saved.get('jump_recipe')
    saved_sim = jump_saved.get('jump_config', {}).get('sim', {})
    real_plant = jump_saved.get('jump_config', {}).get('domain_rand', {}).get('scale_base_inertia_for_added_mass', False)
    cfg = jump_config(landing=saved_recipe==LANDING_RECIPE,
                                      stop_sink=saved_recipe==STOP_SINK_RECIPE,
                                      preload=saved_recipe==PRELOAD_RECIPE, peak=saved_recipe==PEAK_RECIPE,
                                      peak_additive=saved_recipe in (ADDITIVE_PEAK_RECIPE, SHORT_DELAY_ADDITIVE_PEAK_RECIPE),
                                      short_delay=saved_recipe==SHORT_DELAY_ADDITIVE_PEAK_RECIPE,
                                      sensor_dr=saved_recipe==SENSOR_DR_RECIPE,
                                      real_handoff=saved_recipe==REAL_HANDOFF_RECIPE,
                                      legacy_plant=saved_sim.get('wheel_model') == 'mechanical',
                                      real_plant_training=real_plant)
    if real_plant:
        configure_dr_scale(cfg, jump_saved.get('dr_scale', 1.))
        if not jump_saved['jump_config']['domain_rand'].get('direct_can'):
            from ..direct_can import legacy
            cfg = legacy(cfg)
    configure_clean_contact(cfg, 'clean_contact' in jump_saved.get('jump_config', {}).get('rewards', {}))
    recipe = recipe_record(cfg)
    if (jump_saved.get('contract') != JumpRunner.contract or jump_saved.get('task') != TASK or
            jump_saved.get('jump_recipe') != recipe['version'] or jump_saved.get('partial_update') or
            jump_saved.get('jump_config') != recipe):
        raise ValueError('Expected a complete matching Jump checkpoint')
    jump = make_network().to(device).eval()
    jump.load_state_dict(jump_saved['model_state_dict'])
    return jump, jump_saved


class JumpRunner(FudanRunner):
    contract = 'fudan-jump-physical25-history125-v1'

    def load(self, path, **kwargs):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        restored_cfg = source_config(self.env.cfg, saved)
        target = recipe_record(restored_cfg)
        source = saved.get('jump_config')
        clean_contact = 'clean_contact' in target['rewards']
        clean_contact_migration = clean_contact and source == recipe_record(without_clean_contact(restored_cfg))
        if clean_contact and source != target and not clean_contact_migration:
            raise ValueError('Clean-contact continuation requires the exact original Jump recipe')
        landing_migration = target['version'] == LANDING_RECIPE and source == recipe_record(jump_config())
        stop_sink_migration = target['version'] == STOP_SINK_RECIPE and source == recipe_record(jump_config(landing=True))
        preload_migration = target['version'] == PRELOAD_RECIPE and source == recipe_record(jump_config(stop_sink=True))
        peak_migration = target['version'] in (PEAK_RECIPE, ADDITIVE_PEAK_RECIPE) and source == recipe_record(jump_config(preload=True))
        sensor_dr_migration = target['version'] == SENSOR_DR_RECIPE and source == recipe_record(jump_config(preload=True))
        handoff_migration = target['version'] == REAL_HANDOFF_RECIPE and source in (
            recipe_record(jump_config(preload=True)), recipe_record(jump_config(preload=True, legacy_plant=True)))
        real_plant = getattr(self.env.cfg.domain_rand, 'scale_base_inertia_for_added_mass', False)
        short_delay = target['version'] == SHORT_DELAY_ADDITIVE_PEAK_RECIPE
        if short_delay and (not source or saved.get('jump_recipe') != source.get('version')):
            raise ValueError('Jump checkpoint recipe tag differs from its configuration')
        plant_migration = real_plant and not short_delay and source == recipe_record(without_real_car_training_plant(self.env.cfg))
        short_delay_from_additive_peak = False
        if real_plant and short_delay and not clean_contact:
            scale = getattr(self.env.cfg, 'dr_scale', 1.)
            original = jump_config(peak_additive=True, real_plant_training=True)
            configure_dr_scale(original, scale)
            # 父类允许迁移时不再比较扰动，提前核对源存档中单独保存的两份配置。
            original = source_config(original, saved)
            source_dr = dr_record(original)
            disturbances = from_task_config(original).record()
            original = recipe_record(original)
            # 整份比对也会拒绝多出或缺失的字段，仅放行 v6 的两项指定差异。
            short_delay_from_additive_peak = (
                scale > 0. and saved.get('dr_scale') == scale and saved.get('jump_recipe') == ADDITIVE_PEAK_RECIPE
                and saved.get('dr') == source_dr and saved.get('disturbances') == disturbances
                and source == original and target == dict(original, version=SHORT_DELAY_ADDITIVE_PEAK_RECIPE,
                    domain_rand=original['domain_rand'] if 'direct_can' in original['domain_rand'] else
                    dict(original['domain_rand'], hip_torque_delay_ms=[[3., 9.5], [7., 14.]])))
        additive_from_preload = False
        if real_plant and target['version'] == ADDITIVE_PEAK_RECIPE and not clean_contact:
            scale = getattr(self.env.cfg, 'dr_scale', 1.)
            original = jump_config(preload=True, real_plant_training=True)
            configure_dr_scale(original, scale)
            original = recipe_record(source_config(original, saved))
            additive_from_preload = (scale > 0. and saved.get('dr_scale') == scale and source == original
                and all(original[k] == v for k, v in target.items() if k not in ('version', 'rewards'))
                and target['rewards'] == dict(original['rewards'],
                    scales=dict(original['rewards']['scales'], wheel_peak_gain=64.0)))
        preload_from_clean = False
        if real_plant and target['version'] == PRELOAD_RECIPE and not clean_contact and source is not None:
            scale = getattr(self.env.cfg, 'dr_scale', 1.)
            original = jump_config(real_plant_training=True)
            configure_dr_scale(original, scale)
            configure_clean_contact(original, True)
            preload_from_clean = (scale > 0. and saved.get('dr_scale') == scale
                                  and source == recipe_record(source_config(original, saved))
                                  and all(source[k] == v for k,v in target.items() if k not in ('version','rewards')))
        migration = (landing_migration or stop_sink_migration or preload_migration or peak_migration
                     or sensor_dr_migration or handoff_migration or plant_migration or short_delay_from_additive_peak)
        if source != target and not (migration or clean_contact_migration or preload_from_clean or additive_from_preload):
            raise ValueError('Jump checkpoint configuration differs')
        if sensor_dr_migration or handoff_migration or (real_plant and migration):
            kwargs = dict(kwargs, allow_disturbance_change=True)
        result = super().load(path, **kwargs)
        if handoff_migration:
            result['source_speed_limit'] = self.env.speed_limit
            self.env.speed_limit = self.env.cfg.commands.velocity_max
            result['speed_limit'] = self.env.speed_limit
        if migration or clean_contact_migration or preload_from_clean or additive_from_preload:
            result['jump_recipe_migration'] = dict(source=source['version'], target=target['version'],
                optimizer_states_restored=True)
            if clean_contact_migration:
                result['jump_recipe_migration']['clean_contact'] = target['rewards']['clean_contact']
            if preload_from_clean:
                result['jump_recipe_migration']['clean_contact_to_preload'] = True
            if additive_from_preload:
                result['jump_recipe_migration']['real_plant_preload_to_additive_peak'] = True
            if short_delay_from_additive_peak:
                result['jump_recipe_migration'].update(short_delay_from_additive_peak=True,
                    hip_torque_delay_ms_before=source['domain_rand']['hip_torque_delay_ms'],
                    hip_torque_delay_ms_after=self.env.cfg.domain_rand.hip_torque_delay_ms)
            (self.log_dir/'restore_report.json').write_text(json.dumps(result,indent=2)+'\n')
        return result

    def height_profile(self):
        return None  # 此任务只有腾空高度奖励。

    def checkpoint_metadata(self):
        recipe = recipe_record(self.env.cfg)
        return dict(**super().checkpoint_metadata(), task=TASK, jump_recipe=recipe['version'],
                    command_scale=self.env.cfg.normalization.command, jump_config=recipe)

    def log_task_metrics(self):
        takeoffs, landings, duration, peak, stable = self.env.totals.tolist()
        self.writer.add_scalar('Jump/takeoffs_total', takeoffs, self.iteration)
        self.writer.add_scalar('Jump/landings_total', landings, self.iteration)
        if self.env.train_peak:
            self.writer.add_scalar('Jump/highest_landed_peak_m', self.env.highest_landed_peak.item(), self.iteration)
        if landings:
            for name, value in [('airtime_s', duration), ('peak_wheel_clearance_m', peak),
                                ('stable_landing_rate', stable)]:
                self.writer.add_scalar('Jump/'+name, value/landings, self.iteration)


def train(args):
    if any(getattr(args, name, None) is not None for name in
           ('ppo_init', 'bc_init', 'smp_prior', 'smp_weight', 'wheel_std', 'viewer')) or any(
           (args.phase_mix, args.bc_finetune, args.preserve_history_v2, args.migrate_history_v2)):
        raise ValueError('Jump starts from scratch or resumes a Jump checkpoint')
    if (args.iterations is None) == (args.deadline is None):
        raise ValueError('Supply one positive --iterations or future --deadline')
    if args.iterations is not None and args.iterations <= 0 or args.deadline is not None and not args.deadline > time.time():
        raise ValueError('Invalid Jump budget')
    if not args.device.startswith('cuda') or not args.num_envs or args.num_envs < 4 or args.num_envs % 4:
        raise ValueError('Use CUDA and a positive --num-envs divisible by 4')
    if args.precheck is None:
        raise ValueError('Supply the Jump GPU --precheck report')
    cfg, ppo = task_registry.get_cfgs(TASK)
    if getattr(args,'jump_real_handoff',False):
        cfg = jump_config(real_handoff=True, real_plant_training=True)
    elif getattr(args, 'jump_peak_additive_short_delay', False):
        cfg = jump_config(peak_additive=True, short_delay=True, real_plant_training=True)
    elif getattr(args, 'jump_peak_additive', False):
        cfg = jump_config(peak_additive=True, real_plant_training=True)
    elif getattr(args, 'jump_peak', False):
        cfg = jump_config(peak=True, real_plant_training=True)
    elif getattr(args,'jump_sensor_dr',False):
        cfg = jump_config(sensor_dr=True, real_plant_training=True)
    elif getattr(args,'jump_preload',False):
        cfg = jump_config(preload=True, real_plant_training=True)
    elif getattr(args,'jump_stop_sink',False):
        cfg = jump_config(stop_sink=True, real_plant_training=True)
    elif getattr(args,'jump_landing',False):
        cfg = jump_config(landing=True, real_plant_training=True)
    configure_dr_scale(cfg, args.dr_scale)
    configure_clean_contact(cfg, getattr(args, 'jump_clean_contact', False))
    recipe = recipe_record(cfg)
    proof = json.loads(args.precheck.read_text())
    if not (proof.get('passed') and proof.get('task') == TASK and proof.get('recipe') == recipe['version']
            and proof.get('config') == recipe and proof.get('worlds') == 20 and proof.get('optimizer_updates') == 0):
        raise ValueError('Expected the matching 20-world Jump precheck')
    log = args.log_dir or LOG_ROOT / TASK / datetime.now().strftime('%Y%m%d_%H%M%S')
    log.mkdir(exist_ok=False, parents=True)
    snapshot(log)
    if args.seed is not None:
        ppo.seed = args.seed
    torch.manual_seed(ppo.seed)
    env, _ = task_registry.make_env(TASK, env_cfg=cfg, train_cfg=ppo,
                                    num_envs=args.num_envs, device=args.device)
    try:
        runner, _ = task_registry.make_alg_runner(env, TASK, train_cfg=ppo, log_dir=log,
                                                 resume=args.resume, device=args.device)
        result = runner.learn_until(args.deadline or float('inf'),
            None if args.iterations is None else runner.iteration + args.iterations)
        print(json.dumps(result, indent=2))
    finally:
        env.close()
