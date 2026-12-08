"""Fudan wheel plant: direct unit-gain torque plus native joint mechanics."""
import hashlib
import json

import mujoco
import numpy as np

from ct_mjlab.envs.chuanliantui.model import MODEL_XML,load_spec

PARAMETERS=MODEL_XML.with_name('wheel_mechanical.json')
FITTED_G1_SYMMETRIC = 'fitted_g1_symmetric'
FITTED_PARAMETERS = MODEL_XML.with_name('wheel_fitted_g1_symmetric.json')
MECHANICAL_PROFILES = ('mechanical', FITTED_G1_SYMMETRIC)
PROFILE_VERSIONS = {
    'legacy_curve': 'legacy-wheel-curve-v1',
    'mechanical': 'fudan-mechanical-wheel-v1',
    FITTED_G1_SYMMETRIC: 'fudan-fitted-g1-symmetric-v1',
}


def record(profile):
    if profile=='legacy_curve':return dict(version=PROFILE_VERSIONS[profile])
    if profile not in MECHANICAL_PROFILES:raise ValueError(f'Unknown wheel model: {profile}')
    path = FITTED_PARAMETERS if profile == FITTED_G1_SYMMETRIC else PARAMETERS
    raw = path.read_bytes()
    values=json.loads(raw)
    for name in ('armature','damping','frictionloss'):
        a=np.asarray(values[name],dtype=float)
        if a.shape!=(2,) or not np.isfinite(a).all() or (a<0).any():
            raise ValueError(f'Invalid mechanical wheel {name}')
    result = dict(version=PROFILE_VERSIONS[profile],parameter_sha256=hashlib.sha256(raw).hexdigest(),
        wheel_order=['lfwheel','rfwheel'],armature=values['armature'],damping=values['damping'],frictionloss=values['frictionloss'],
        actuator_gain=1.,speed_shaping=False,extra_output_gain=1.)
    if profile == FITTED_G1_SYMMETRIC:
        result.update(speed_shaping=True, positive_power_rolloff_rad_s=values['positive_power_rolloff_rad_s'],
                      request_delay_ms=values['request_delay_ms'])
    return result


def checkpoint_profile(saved):
    if not saved:
        return 'mechanical'  # Fudan checkpoints predating the plant record.
    for profile, version in PROFILE_VERSIONS.items():
        if saved.get('version') == version and saved == record(profile):
            return profile
    raise ValueError('Checkpoint wheel plant differs from the available physical profiles')


def mechanical_spec(profile='mechanical'):
    spec=load_spec();values=record(profile)
    for i,name in enumerate(values['wheel_order']):
        joint=spec.joint(name)
        joint.armature=values['armature'][i]
        joint.damping[:]=0.;joint.damping[0]=values['damping'][i]
        joint.frictionloss=values['frictionloss'][i]
        motor=spec.actuator(name+'_motor');motor.gaintype=mujoco.mjtGain.mjGAIN_FIXED
        motor.gainprm[:]=0.;motor.gainprm[0]=1.
        # V=1,p=0只给历史诊断提供恒等占位；实际机械路径直接提交力矩。
        motor.gainprm[1]=1.
    return spec
