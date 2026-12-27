"""Opt-in Walk large-pitch log-tail penalty and 5% full-reversal sampling without parking_fix."""

REVERSAL_ENV_RATIO = .05
PITCH_FLOOR_DT = -4.


def configure(cfg, enabled):
    vars(cfg.commands).pop('reversal_env_ratio', None)
    vars(cfg).pop('walk_pitch_step3', None)
    if not enabled or getattr(cfg, 'dr_scale', 1.) == 0.:
        return
    if getattr(cfg, 'walk_parking_fix', False):
        raise ValueError('--walk-pitch-step3 and --walk-parking-fix are mutually exclusive')
    cfg.commands.reversal_env_ratio = REVERSAL_ENV_RATIO
    cfg.walk_pitch_step3 = True


def record(cfg):
    if not getattr(cfg, 'walk_pitch_step3', False):
        return None
    return dict(version='fudan-walk-pitch-step3-log-tail-v1',
                pitch_floor_dt=PITCH_FLOOR_DT,
                reversal_env_ratio=float(cfg.commands.reversal_env_ratio))
