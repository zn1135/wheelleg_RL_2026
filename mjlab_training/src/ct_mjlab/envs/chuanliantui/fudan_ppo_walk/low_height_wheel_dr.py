"""Opt-in Walk height coverage and independent wheel dry-friction DR."""

from .parking_fix import HEIGHT_RANGE, PARKING_HEIGHTS
from .wheel_physics import FITTED_G1_SYMMETRIC

WHEEL_FRICTION_RANGE = (.08, .25)
WHEEL_AXES = ('lfwheel', 'rfwheel')


def configure(cfg, enabled):
    # 停车覆盖层始终最后应用，避免反序关闭时还原到另一层的临时值。
    parking = getattr(cfg, 'walk_parking_fix', False)
    if parking:
        from . import parking_fix
        parking_fix.configure(cfg, False)
    original = vars(cfg).pop('_walk_low_height_wheel_dr_commands', None)
    if original is not None:
        vars(cfg.commands).update(original)
        vars(cfg.domain_rand).pop('wheel_friction_range', None)
    vars(cfg).pop('walk_low_height_wheel_dr', None)
    if not enabled or getattr(cfg, 'dr_scale', 1.) == 0. or not hasattr(cfg, '_nominal_plant_dr'):
        if parking:
            parking_fix.configure(cfg, True)
        return
    commands = dict(height_range=list(HEIGHT_RANGE), parking_heights=list(PARKING_HEIGHTS))
    cfg._walk_low_height_wheel_dr_commands = {name: getattr(cfg.commands, name) for name in commands}
    vars(cfg.commands).update(commands)
    cfg.walk_low_height_wheel_dr = True
    scale_friction(cfg, getattr(cfg, 'dr_scale', 1.))
    if parking:
        parking_fix.configure(cfg, True)


def scale_friction(cfg, scale):
    from .wheel_physics import record
    nominal = record(FITTED_G1_SYMMETRIC)['frictionloss'][0]
    cfg.domain_rand.wheel_friction_range = [nominal + scale*(x-nominal) for x in WHEEL_FRICTION_RANGE]


def record(cfg):
    return dict(version='fudan-walk-low-height-wheel-dr-v1',
                height_range=list(cfg.commands.height_range), parking_heights=list(cfg.commands.parking_heights),
                wheel_friction_range=list(cfg.domain_rand.wheel_friction_range), wheel_axes=list(WHEEL_AXES),
                independent_by_environment_and_wheel=True)
