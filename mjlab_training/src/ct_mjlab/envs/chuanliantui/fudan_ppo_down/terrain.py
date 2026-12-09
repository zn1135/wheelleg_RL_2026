"""中央开口的两级落差与外侧平地。"""
from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains import SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

from .config import DownCourse


@dataclass(kw_only=True)
class DownSectionCfg(SubTerrainCfg):
    course: DownCourse
    mode: str

    def function(self, difficulty, spec, rng):
        del rng
        body = spec.body('terrain')
        objects = []
        edge, center = self.course.edge_x, self.size[1] / 2
        profile = self.course.profile

        def add(label, color, kind, **kwargs):
            geom = body.add_geom(name=f'down_{self.mode}_{round(difficulty, 4)}_{label}',
                type=kind, group=0, friction=(.8, .005, .0001), rgba=color, **kwargs)
            objects.append(TerrainGeometry(geom=geom, color=color))

        def box(label, color, left, right, width, low, high):
            add(label, color, mujoco.mjtGeom.mjGEOM_BOX,
                pos=((left+right)/2, center, (low+high)/2),
                size=((right-left)/2, width/2, (high-low)/2))

        box('floor', (.21, .25, .30, 1.), 0., self.size[0], self.size[1], -.20, 0.)
        if self.mode == 'flat':
            return TerrainOutput(origin=np.array((edge, center, 0.)), geometries=objects)

        levels = self.course.levels()
        level = round(difficulty * (len(levels) - 1))
        lower, rise, drop, depth = levels[level]
        approach = lower + drop - rise
        thickness = profile['lip_thickness_m'] if rise else 0.
        width = profile['width_m']
        if self.size[0] - edge - depth < self.course.floor_extension_m:
            raise ValueError('Down tile lacks the exterior floor extension')

        box('approach', (.30, .40, .49, 1.), edge-thickness-profile['approach_length_m'],
            edge-thickness, width, -.06, approach)
        if thickness:
            box('lip', (.86, .48, .20, 1.), edge-thickness, edge, width, -.06, approach+rise)
        if level == len(levels)-1:
            # Extrude the measured centerline heights across the tapered apron outline.
            half = width/2
            left_knee, left_face = profile['apron_taper']['left']
            right_knee, right_face = profile['apron_taper']['right']
            outline = [(edge, -half), (edge+left_knee, -half), (edge+depth, left_face),
                       (edge+depth, right_face), (edge+right_knee, half), (edge, half)]
            vertices = [(x, center+y, z) for z in (-.06, lower) for x, y in outline]
            mesh = spec.add_mesh(name=f'down_{self.mode}_{level}_landing_shape',
                                 uservert=np.array(vertices).flatten())
            add('landing', (.25, .54, .48, 1.), mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name)
        else:
            box('landing', (.25, .54, .48, 1.), edge, edge+depth, width, -.06, lower)
        distance = profile['approach_length_m'] - .22 if self.mode == 'before' else .64
        return TerrainOutput(origin=np.array((edge-thickness-distance, center, approach)),
                             geometries=objects)
