"""图 4-17 A–A 入口，三面直立台阶与带后围沿的顶台。"""
from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains import SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

from .config import UpCourse


@dataclass(kw_only=True)
class UpSectionCfg(SubTerrainCfg):
    course: UpCourse
    flat: bool

    def function(self, difficulty, spec, rng):
        del rng
        row = round(difficulty * (len(self.course.levels()) - 1))
        name = f'up_{row}_{"flat" if self.flat else "stairs"}'
        body = spec.body('terrain')
        center = self.size[1] / 2
        objects = []

        def box(label, left, right, width, low, high, color):
            geom = body.add_geom(name=f'{name}_{label}', type=mujoco.mjtGeom.mjGEOM_BOX,
                group=0, friction=(.8, .005, .0001), rgba=color,
                pos=((left + right) / 2, center, (low + high) / 2),
                size=((right - left) / 2, width / 2, (high - low) / 2))
            objects.append(TerrainGeometry(geom=geom, color=color))

        box('floor', 0., self.size[0], self.size[1], -.20, 0., (.21, .25, .30, 1.))
        edge = self.course.first_edge_m
        if not self.flat:
            first, second, top, depth = self.course.levels()[row]
            profile = self.course.profile
            summit = edge + 2 * depth
            end = summit + profile['summit_depth_m']
            box('step1', edge, edge+depth, profile['clear_width_m'], -.06, first, (.27, .52, .53, 1.))
            box('step2', edge+depth, summit, profile['clear_width_m'], -.06, second, (.38, .63, .57, 1.))
            box('step3', summit, end, profile['summit_width_m'], -.06, top, (.29, .43, .57, 1.))
            box('rim', end, end+.16, profile['summit_width_m'], -.06, top+profile['rear_rim_height_m'],
                (.85, .48, .23, 1.))
        return TerrainOutput(origin=np.array((edge, center, 0.)), geometries=objects)
