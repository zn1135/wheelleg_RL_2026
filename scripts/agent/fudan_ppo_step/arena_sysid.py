"""Replay the unchanged collision surfaces along either original RMUC 2027 highway entrance."""
import hashlib
import itertools
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

from ct_mjlab.envs.chuanliantui.fudan_ppo_step.terrain import PlatformCfg

CACHE = Path('artifacts/rmuc2027/cache/a8361078526604a12de391a035c412fac2ef0a35437307aca0c07e80a643c231.mjb')
CACHE_SHA = 'cab0ee8c36cee4ea0e8527b1f5f62821502ef908cc82dfefbd93e47223a69d15'
ORIGINAL = 'ffd1eb7d1d1a2d1654125d8f316fdb0fdac6d001'


def cast(model, data, x, y, group):
    distance = mujoco.mj_ray(model,data,np.array([x,y,3.]),np.array([0.,0.,-1.]),
                             np.eye(6,dtype=np.uint8)[group],True,-1,None)
    if distance<0:
        raise ValueError(f'Missing field surface at ({x},{y})')
    return 3.-distance


class Field:
    def __init__(self, side):
        with CACHE.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==CACHE_SHA
        model = mujoco.MjModel.from_binary_path(str(CACHE))
        data = mujoco.MjData(model)
        mujoco.mj_fwdPosition(model,data)
        sign = -1 if side=='red' else 1
        self.edge = np.array([5.76*sign,5.405*sign,0.])
        self.rotation = np.array([[0.,sign,0.],[-sign,0.,0.],[0.,0.,1.]])
        rotations = data.geom_xmat.reshape(-1,3,3)
        centers = data.geom_xpos+np.einsum('nij,nj->ni',rotations,model.geom_aabb[:,:3])
        half = np.einsum('nij,nj->ni',np.abs(rotations),model.geom_aabb[:,3:])
        surface = (model.geom_group==3)&((model.geom_contype+model.geom_conaffinity)>0)
        model.geom_rgba[:,3] = surface
        intersect = (np.abs(centers-self.edge)<=half+[2.5,3.6,1.6]).all(-1)
        ids = np.flatnonzero(surface & intersect)
        assert len(ids) and (model.body_weldid[model.geom_bodyid[ids]]==0).all()

        def ray(x,y):
            pos = self.edge+self.rotation.T @ np.array([x,y,0.])
            return cast(model,data,*pos[:2],3)

        self.slope = (ray(-.6,0.)-ray(-1.6,0.))
        self.z0 = ray(-1.2,0.)+1.2*self.slope
        self.edge[2] = self.z0
        self.rays = [(x,y,ray(x,y)-self.z0) for x,y in itertools.product(
            (-1.6,-1.2,-.8,-.3,-.05,-.005,.005,.05,.25,.6,1.,1.5,1.95,2.05),
            (-.47,-.3,-.15,0.,.15,.3,.47))]
        self.spawn = np.array([30.8,32.,ray(-1.2,0.)-self.z0+.008])
        self.details = dict(source_commit=ORIGINAL,source_path=str(CACHE),sha256=CACHE_SHA,side=side,
            edge=self.edge.tolist(),slope_deg=float(np.rad2deg(np.arctan(self.slope))),
            width_m=5.,length_m=7.2,geoms=ids.tolist(),count=len(ids),spawn_clearance_m=.008,
            scope='All static original collision bodies intersecting the test corridor. No visual mesh substitution.')
        geometry = []
        self.fields = []
        for gid in ids:
            name = f'field_{gid}'
            kind = mujoco.mjtGeom(int(model.geom_type[gid]))
            pos = self.rotation @ (data.geom_xpos[gid]-self.edge)+[32.,32.,0.]
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat,(self.rotation @ rotations[gid]).ravel())
            props = dict(name=name,type=kind,group=0,pos=pos,quat=quat)
            for attr in ('condim','priority','solref','solimp','friction','solmix','margin','gap','contype','conaffinity'):
                props[attr] = getattr(model,'geom_'+attr)[gid].copy()
            vertices = None
            if kind==mujoco.mjtGeom.mjGEOM_MESH:
                mid = model.geom_dataid[gid]
                start = model.mesh_vertadr[mid]
                vertices = model.mesh_vert[start:start+model.mesh_vertnum[mid]].copy()
                props['meshname'] = name
            elif kind==mujoco.mjtGeom.mjGEOM_HFIELD:
                hid = model.geom_dataid[gid]
                nr,nc = model.hfield_nrow[hid],model.hfield_ncol[hid]
                start = model.hfield_adr[hid]
                elevation = model.hfield_data[start:start+nr*nc].copy().reshape(nr,nc)
                self.fields.append((name,model.hfield_size[hid].copy(),elevation))
                props['hfieldname'] = name
            else:
                assert kind==mujoco.mjtGeom.mjGEOM_BOX
                props['size'] = model.geom_size[gid].copy()
            geometry.append((props,vertices))
        self.geometry = geometry

    def patch(self):
        original = PlatformCfg.function

        def build(section,difficulty,spec,rng):
            if section.mode!='up' or difficulty<.5:
                return original(section,difficulty,spec,rng)
            output = []
            body = spec.body('terrain')
            for name,size,h in self.fields:
                spec.add_hfield(name=name,size=size,nrow=h.shape[0],ncol=h.shape[1],userdata=h.flatten())
            for props,vertices in self.geometry:
                if vertices is not None:
                    spec.add_mesh(name=props['name'],uservert=vertices.flatten())
                output.append(TerrainGeometry(geom=body.add_geom(**props)))
            return TerrainOutput(origin=self.spawn.copy(),geometries=output)

        return patch.object(PlatformCfg,'function',build)

    def verify(self,env):
        model = env.env.sim.mj_model
        data = mujoco.MjData(model)
        mujoco.mj_fwdPosition(model,data)
        for name,size,h in self.fields:
            actual = model.hfield(name)
            np.testing.assert_allclose(actual.data.reshape(h.shape),h,atol=1e-6)
        origin = env.terrain.terrain_origins[1,1].cpu().numpy()
        errors = [abs(z-cast(model,data,origin[0]+1.2+x,origin[1]+y,0)) for x,y,z in self.rays]
        self.details.update(ray_count=len(errors),max_ray_error_m=max(errors),ray_samples=self.rays)
        assert max(errors)<.002, sorted(errors)[-6:]
        assert abs(self.slope+np.tan(np.radians(1.5)))<.002
        return self.details
