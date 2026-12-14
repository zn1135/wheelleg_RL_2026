"""Survey the original RMUC2027 collision cache using static vertical rays."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from scripts.agent.fudan_ppo_down.measure_arena_lip_drop import ARENA, CACHE, REVISION, ROOT, runs, sha


CACHE_SHA = 'cab0ee8c36cee4ea0e8527b1f5f62821502ef908cc82dfefbd93e47223a69d15'
X_BOUNDS = (-14.05, 14.05)
Y_BOUNDS = (-8.05, 8.05)
GRID_SPACING = .01
SECTION_SPACING = .002
FINE_SPACING = .0001
REPORT_ROOT = ROOT / 'artifacts/fudan_ppo_up/20261210-highland-3step-measure'


class CollisionRays:
    """Use MuJoCo's original intersection routines with a conservative XY index."""

    def __init__(self, cache):
        self.model = model = mujoco.MjModel.from_binary_path(str(cache))
        self.data = data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        collision = (model.geom_group == 3) & ((model.geom_contype | model.geom_conaffinity) != 0)
        collision &= np.array([model.geom(i).name.startswith('arena/') for i in range(model.ngeom)])
        self.ids = ids = np.flatnonzero(collision)
        model.geom_rgba[:, 3] = collision
        self.groups = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
        self.origin = np.array([0., 0., 5.])
        self.down = np.array([0., 0., -1.])
        self.geomid = np.empty(1, np.int32)
        self.normal = np.empty(3)
        self.index_size = .10

        rotations = data.geom_xmat[ids].reshape(-1, 3, 3)
        local = model.geom_aabb[ids]
        centers = data.geom_xpos[ids] + (rotations @ local[:, :3, None])[..., 0]
        radii = (abs(rotations) @ local[:, 3:, None])[..., 0] + 1e-5
        lo, hi = centers - radii, centers + radii
        self.index = {}
        bin_min = np.floor(lo[:, :2] / self.index_size).astype(int)
        bin_max = np.floor(hi[:, :2] / self.index_size).astype(int)
        mesh, hfield, box = (mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_HFIELD, mujoco.mjtGeom.mjGEOM_BOX)
        for i in np.argsort(-hi[:, 2]):
            geom = int(ids[i])
            kind = model.geom_type[geom]
            if kind == mesh:
                vertex_cast = mujoco.mj_rayMesh
                args = (model, data, geom)
            elif kind == hfield:
                vertex_cast = mujoco.mj_rayHfield
                args = (model, data, geom)
            elif kind == box:
                vertex_cast = mujoco.mju_rayGeom
                args = (data.geom_xpos[geom], data.geom_xmat[geom], model.geom_size[geom])
            else:
                raise ValueError(f'Unhandled collision geometry: {kind}')
            item = (geom, vertex_cast, args, kind == box, *lo[i, :2], *hi[i, :2], hi[i, 2])
            for ix in range(bin_min[i, 0], bin_max[i, 0] + 1):
                for iy in range(bin_min[i, 1], bin_max[i, 1] + 1):
                    self.index.setdefault((ix, iy), []).append(item)

    def cast(self, x, y):
        """Top world Z and geom ID, for a vertical ray starting at 5 m."""
        self.origin[:2] = (x, y)
        key = (int(np.floor(x / self.index_size)), int(np.floor(y / self.index_size)))
        highest, hit = -np.inf, -1
        for geom, intersect, args, box, x0, y0, x1, y1, z_max in self.index.get(key, ()):
            if z_max < highest:
                break
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            if box:
                dist = intersect(*args, self.origin, self.down, mujoco.mjtGeom.mjGEOM_BOX)
            else:
                dist = intersect(*args, self.origin, self.down)
            if dist >= 0. and 5. - dist > highest:
                highest, hit = 5. - dist, geom
        return (highest if hit >= 0 else np.nan), hit

    def reference(self, x, y):
        self.origin[:2] = (x, y)
        dist = mujoco.mj_ray(self.model, self.data, self.origin, self.down, self.groups,
                            True, -1, self.geomid, self.normal)
        if dist < 0:
            return np.nan, -1, np.full(3, np.nan)
        return 5. - dist, int(self.geomid[0]), self.normal.copy()

    def line(self, x, y):
        return np.fromiter((self.cast(float(a), float(b))[0] for a, b in zip(x, y)), dtype=float, count=len(x))


def scan_grid(rays, xs, ys):
    return np.array([rays.line(xs, np.full_like(xs, y)) for y in ys])


def scan_stair_candidates(xs, ys, height):
    """Look for three consecutive positive risers and a continuous fourth surface."""
    from scipy.ndimage import binary_closing, label, maximum_filter1d

    found, narrow = [], []
    step = GRID_SPACING
    for axis in (0, 1):
        positions, cross, raster = (xs, ys, height) if axis == 0 else (ys, xs, height.T)
        for sign in (1, -1):
            q = positions if sign == 1 else -positions[::-1]
            oriented = raster if sign == 1 else raster[:, ::-1]
            hits = np.zeros_like(oriented, dtype=bool)
            triples = {}
            for row, z in enumerate(oriented):
                # The 40 mm span finds an edge even if it lies across several 10 mm cells.
                dh = z[4:] - z[:-4]
                edges = []
                for band in runs((dh >= .115) & (dh <= .290)):
                    k = int(band[len(band) // 2]) + 2
                    if k < 10 or k >= len(z) - 76:
                        continue
                    before, after = z[k-9:k-5], z[k+5:k+9]
                    if (np.ptp(before) < .012 and np.ptp(after) < .012
                            and .115 <= np.median(after) - np.median(before) <= .290):
                        edges.append(k)
                for e0, e1, e2 in zip(edges, edges[1:], edges[2:]):
                    if not (14 <= e1-e0 <= 85 and 14 <= e2-e1 <= 85):
                        continue
                    st = z[e2+8:e2+76]
                    if not np.isfinite(st).all():
                        continue
                    x = q[e2+8:e2+76]
                    gradient, center = np.polyfit(x, st, 1)
                    if abs(gradient) > .06 or np.quantile(abs(st - (gradient*x + center)), .94) > .010:
                        continue
                    hits[row, e0] = True
                    triples[row, e0] = [float(q[k]) for k in (e0, e1, e2)]
            expanded = maximum_filter1d(hits, size=5, axis=1)
            connected, _ = label(binary_closing(expanded, structure=np.ones((3, 1), dtype=bool)) | expanded)
            clusters = {}
            for (row, col), edges in triples.items():
                clusters.setdefault(int(connected[row, col]), []).append((row, edges))
            for pairs in clusters.values():
                rows = sorted({i for i, _ in pairs})
                transverse = cross[[rows[0], rows[-1]]]
                candidate = dict(axis=axis, sign=sign,
                    cross_center_m=float(np.mean(transverse)),
                    coarse_cross_range_m=transverse.tolist(),
                    coarse_edge_longitudinal_m=np.median([edge for _, edge in pairs], axis=0).tolist(),
                    sampling_slides=len(rows))
                # A narrow sliver cannot be a traversable entrance. Keep it in the audit.
                (found if len(rows)*step >= .35 else narrow).append(candidate)
    return found, narrow


def route_coordinate(route, q, lateral=0.):
    q, lateral = np.broadcast_arrays(q, lateral)
    sign = route['sign']
    cross = route['cross_center_m']
    if route['axis'] == 0:
        return sign*q, cross + sign*lateral
    return cross - sign*lateral, sign*q


def route_line(rays, route, q, lateral=0.):
    x, y = route_coordinate(route, q, lateral)
    return rays.line(x, y)


def plane_value(plane, q, lateral=0.):
    return plane[0]*q + plane[1]*lateral + plane[2]


def fit_tread(rays, route, start, end):
    q, lateral = np.meshgrid(np.linspace(start, end, 18), np.linspace(-.27, .27, 9))
    q, lateral = q.ravel(), lateral.ravel()
    z = route_line(rays, route, q, lateral)
    design = np.column_stack((q, lateral, np.ones_like(q)))
    plane = np.linalg.lstsq(design, z, rcond=None)[0]
    error = abs(z - design @ plane)
    keep = error <= max(.002, 4 * np.median(error))
    assert keep.mean() > .80 and np.isfinite(plane).all()
    return np.linalg.lstsq(design[keep], z[keep], rcond=None)[0]


def bounds_for_band(coordinates, mask, center):
    mid = int(np.argmin(abs(coordinates - center)))
    found = next((indices for indices in runs(mask) if indices[0] <= mid <= indices[-1]), None)
    if found is None:
        raise ValueError(f'Reference position {center} is outside the expected tread')
    return float(coordinates[found[0]]), float(coordinates[found[-1]])


def refine_band(sample, fit, coordinates, center, tolerance):
    z = sample(coordinates)
    lo, hi = bounds_for_band(coordinates, abs(z - fit(coordinates)) <= tolerance, center)
    refined = []
    for boundary, side in ((lo, -1), (hi, 1)):
        fine = np.arange(boundary - SECTION_SPACING, boundary + SECTION_SPACING + .00005, FINE_SPACING)
        mask = abs(sample(fine) - fit(fine)) <= tolerance
        mask &= fine*side >= (boundary-SECTION_SPACING*side)*side - FINE_SPACING/2
        refined.append(float((fine[mask].min() if side == -1 else fine[mask].max()) + side*FINE_SPACING/2))
    return refined


def face_measurement(rays, route, near, lower, upper, lateral=0.):
    q = np.arange(near-.048, near+.048 + .00005, FINE_SPACING)
    z = route_line(rays, route, q, lateral)
    bottom, top = plane_value(lower, q, lateral), plane_value(upper, q, lateral)
    fraction = (z - bottom) / (top - bottom)
    fronts = [float(q[np.flatnonzero(fraction >= f)[0]] - FINE_SPACING/2) for f in (.1, .5, .9)]
    pos = fronts[1]
    high, low = float(plane_value(upper, pos, lateral)), float(plane_value(lower, pos, lateral))
    x, y = route_coordinate(route, pos, lateral)
    start_x, start_y = route_coordinate(route, pos-.06, lateral)
    origin = np.array([start_x, start_y, (high+low)/2])
    unit = np.zeros(3)
    unit[route['axis']] = route['sign']
    normal = np.empty(3)
    geom = np.empty(1, dtype=np.int32)
    dist = mujoco.mj_ray(rays.model, rays.data, origin, unit, rays.groups, True, -1, geom, normal)
    assert 0.04 < dist < .08, (pos, dist, normal)
    face_angle = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0., 1.))))
    width = fronts[2]-fronts[0]
    coarse_q = near + np.arange(-.04, .0401, SECTION_SPACING)
    coarse_z = route_line(rays, route, coarse_q, lateral)
    coarse_fraction = ((coarse_z - plane_value(lower, coarse_q, lateral))
                       / (plane_value(upper, coarse_q, lateral) - plane_value(lower, coarse_q, lateral)))
    coarse_pos = float(coarse_q[np.flatnonzero(coarse_fraction >= .50)[0]] - SECTION_SPACING/2)
    assert abs(pos - coarse_pos) <= SECTION_SPACING
    direct = [rays.reference(*route_coordinate(route, t, lateral))[0] for t in q[::5]]
    np.testing.assert_allclose(z[::5], direct, atol=1e-7, rtol=0., equal_nan=True)
    after = (q >= fronts[2] + .008) & (q <= fronts[2] + .030)
    overshoot = float(np.max(z[after] - top[after]))
    return dict(longitudinal_m=pos, world_xy_m=[float(x), float(y)], centerline_world_z_m=high,
          riser_height_m=high-low, step_center_2mm_m=coarse_pos,
          face_10_90_horizontal_m=width, face_angle_deg=face_angle,
          face_type='vertical' if face_angle >= 89.9 else 'near-vertical (field grade)',
          face_normal_world=normal.tolist(), horizontal_ray_position_m=float(pos-.06+dist),
          max_above_upper_plane_m=overshoot, face_geom=rays.model.geom(int(geom[0])).name), (q, z)


def side_samples(rays, route, q, fit, bounds):
    sides = {}
    for name, index, direction in (('right', 0, -1), ('left', 1, 1)):
        boundary = bounds[index]
        offsets = np.array([.005, .02, .05, .10, .20, .30, .45])
        lateral = boundary + direction*offsets
        z = route_line(rays, route, np.full_like(lateral, q), lateral)
        relative = z - plane_value(fit, q, lateral)
        valid = relative[:6][np.isfinite(relative[:6])]
        max_height = float(valid.max()) if len(valid) else None
        min_height = float(valid.min()) if len(valid) else None
        if not len(valid):
            type_name = 'no collision surface in sampled band'
        elif abs(relative[0]) <= .008:
            type_name = 'same-height shoulder beside the opening'
        elif max_height >= .06:
            type_name = 'raised neighboring wall or rim'
        elif min_height <= -.06:
            type_name = 'drop to adjacent lower surface'
        else:
            type_name = 'shallow edge transition'
        sides[name] = dict(type=type_name,
            height_relative_to_tread_m=[float(v) if np.isfinite(v) else None for v in relative],
            horizontal_offsets_from_opening_m=offsets.tolist(),
            max_height_within_300mm_m=max_height, min_height_within_300mm_m=min_height)
    return sides


def width_at(rays, route, q, fit, span=1.62):
    coordinates = np.arange(-span, span + SECTION_SPACING/2, SECTION_SPACING)
    return refine_band(lambda lateral: route_line(rays, route, np.full_like(lateral, q), lateral),
        lambda lateral: plane_value(fit, q, lateral), coordinates, 0., .008)


def riser_opening(rays, route, q, lower, upper):
    def clearance(lateral):
        near, far = q-.016, q+.016
        low_z = route_line(rays, route, np.full_like(lateral, near), lateral)
        high_z = route_line(rays, route, np.full_like(lateral, far), lateral)
        return np.maximum(abs(low_z-plane_value(lower, near, lateral)),
                          abs(high_z-plane_value(upper, far, lateral)))

    lateral = np.arange(-3.40, 3.401, SECTION_SPACING)
    return refine_band(clearance, np.zeros_like, lateral, 0., .008)


def approach_clearance(rays, route, q0, fit):
    distances = np.arange(.012, 8.0, SECTION_SPACING)
    offsets = np.linspace(-.30, .30, 31)
    q = q0 - distances
    sections = []
    for off in offsets:
        z = route_line(rays, route, q, off)
        valid = np.isfinite(z) & (abs(z-plane_value(fit, q, off)) <= .008)
        miss = np.flatnonzero(~valid)
        sections.append(float(distances[miss[0]]-SECTION_SPACING*.5) if len(miss) else float(distances[-1]))
    # 一次窄缝不缩短净空。持续 >=8 mm 的坡面、台沿或障碍视为助跑边界。
    continuous = []
    for off in offsets:
        z = route_line(rays, route, q, off)
        bad = ~np.isfinite(z) | (abs(z-plane_value(fit, q, off)) > .008)
        first = next((indices[0] for indices in runs(bad) if len(indices) >= 4), None)
        continuous.append(float(distances[first]-.001) if first is not None else float(distances[-1]))
    return dict(center_length_m=continuous[len(offsets)//2], corridor_width_m=.60,
        length_over_full_corridor_m=min(continuous), offsets_m=offsets.tolist(),
        length_by_offset_m=continuous, first_deviation_by_offset_m=sections,
        tolerance_m=.008, longitudinal_grade_deg=float(np.degrees(np.arctan(fit[0]))),
        cross_grade_deg=float(np.degrees(np.arctan(fit[1]))),
        corridor_outer_center_world_xy_m=[float(v) for v in route_coordinate(route, q0-min(continuous))])


def measure_route(rays, candidate):
    route = dict(candidate)
    approx = route['coarse_edge_longitudinal_m']
    # A approaches over a long highland deck. Fit away from its 1 mm paint layer at the face.
    approach_start, approach_end = (.92,.27) if route['axis']==0 else (.23,.065)
    lower = fit_tread(rays, route, approx[0]-approach_start, approx[0]-approach_end)
    first = fit_tread(rays, route, approx[0]+.065, approx[1]-.065)
    second = fit_tread(rays, route, approx[1]+.065, approx[2]-.065)
    top = fit_tread(rays, route, approx[2]+.085, approx[2]+.26)
    levels = (lower, first, second, top)
    faces_with_data = [face_measurement(rays, route, edge, lo, hi)
                       for edge, lo, hi in zip(approx, levels, levels[1:])]
    boundaries = [face['longitudinal_m'] for face, _ in faces_with_data]
    q0 = boundaries[0]
    sample_s = np.arange(-.65, 3.25, SECTION_SPACING)
    profile_z = route_line(rays, route, q0+sample_s)
    top_error = profile_z-plane_value(top, q0+sample_s)
    top_valid = abs(top_error) <= .008
    # 2 mm 网格下允许单格或双格窄缝，仍在原始数据记录缝深。
    search_top = sample_s >= boundaries[2]-q0+.012
    top_end = next(band for band in runs(search_top & (top_error > .008)) if len(band) >= 4)
    edge_rough = q0 + float(sample_s[top_end[0]])
    refine = np.arange(edge_rough-.006, edge_rough+.006 + .00005, FINE_SPACING)
    crossing = route_line(rays, route, refine) - plane_value(top, refine)
    limit = float(refine[np.flatnonzero(abs(crossing) > .008)[0]] - .00005)
    inside_top = search_top & (q0+sample_s < limit-.006)
    openings = [dict(from_third_riser_m=float(q0+sample_s[part[0]]-boundaries[2]-.001),
                     longitudinal_width_m=len(part)*SECTION_SPACING,
                     drop_from_summit_m=float(np.max(-top_error[part])))
                for part in runs(inside_top & ~top_valid & (top_error < -.008))]
    continuous_depth = next((gap['from_third_riser_m'] for gap in openings
                             if gap['longitudinal_width_m'] >= .008), limit-boundaries[2])
    boundaries.append(limit)
    steps = []
    for i, ((face, _), fit, start, end) in enumerate(zip(faces_with_data, levels[1:], boundaries, boundaries[1:]), 1):
        if i < 3:
            locations = start + (end-start)*np.array([.2, .5, .8])
        else:
            locations = np.array([start+.05, start+.20, (start+end)/2])
        span = 3.40 if i == 1 else 1.62
        bands = [width_at(rays, route, q, fit, span=span) for q in locations]
        mid = 1 if i < 3 else 2
        opening = riser_opening(rays, route, start, levels[i-1], fit)
        side_faces = [face_measurement(rays, route, start, levels[i-1], fit, lateral=offset)[0]
                      for offset in (-.39, .39)]
        face.update(level=i, depth_m=end-start, world_z_at_tread_mid_m=float(plane_value(fit, (start+end)/2)),
            height_above_approach_plane_m=float(plane_value(fit, start) - plane_value(lower, start)),
            tread_longitudinal_grade_deg=float(np.degrees(np.arctan(fit[0]))),
            riser_opening_right_left_m=opening, riser_clear_width_m=opening[1]-opening[0],
            width_sections=[dict(distance_from_riser_m=float(q-start), right_left_m=span, width_m=span[1]-span[0],
                                 reaches_scan_bound=max(map(abs, span)) >= (3.399 if i==1 else 1.619))
                            for q, span in zip(locations, bands)],
            center_tread_band_width_m=bands[mid][1]-bands[mid][0],
            effective_width_m=min(opening[1]-opening[0], *(b-a for a,b in (bands if i < 3 else bands[:2]))),
            riser_lateral_checks=[dict(lateral_m=offset, **probe) for offset, probe in zip((-.39,.39),side_faces)],
            side_profile=side_samples(rays, route, float(locations[mid]), fit,
                                      opening if i==1 else bands[mid if i<3 else 1]))
        steps.append(face)
    # Projection of the strictly measured two-tread footprint. The summit has its own separate bounds.
    points = np.array([route_coordinate(route, q, l)
                       for i in range(2) for q in boundaries[i:i+2]
                       for l in steps[i]['riser_opening_right_left_m']])
    # The wide apron at the first riser extends beyond the common staircase lane.
    right = max(step['riser_opening_right_left_m'][0] for step in steps)
    left = min(step['riser_opening_right_left_m'][1] for step in steps)
    lane = np.array([route_coordinate(route, q, l) for q in (boundaries[0],boundaries[2]) for l in (right,left)])
    route.update(heading_deg=int(round(np.degrees(np.arctan2(
        route['sign'] if route['axis'] == 1 else 0, route['sign'] if route['axis'] == 0 else 0)))) % 360,
        entrance_center_world_xy_m=[float(v) for v in route_coordinate(route, q0)],
        staircase_world_xy_bounds_m=[points.min(0).tolist(), points.max(0).tolist()],
        common_staircase_lane_world_xy_bounds_m=[lane.min(0).tolist(), lane.max(0).tolist()],
        common_staircase_lane_width_m=left-right,
        summit_far_end_world_xy_m=[float(v) for v in route_coordinate(route, limit)],
        summit_centerline_interruptions=openings, summit_centerline_continuous_depth_m=continuous_depth,
        approach_world_z_at_first_riser_m=float(plane_value(lower, q0)),
        approach=approach_clearance(rays, route, q0, lower),
        steps=steps, along_profile_s_m=sample_s, along_profile_z_m=profile_z,
        fine_profiles=[(q-q0, z) for _, (q,z) in faces_with_data])
    # Check for a feeder rise below the three official risers.
    feeder_near = q0 - route['approach']['center_length_m']
    if .20 < q0-feeder_near < .45:
        exterior = fit_tread(rays, route, feeder_near-.22, feeder_near-.05)
        delta = plane_value(lower, feeder_near) - plane_value(exterior, feeder_near)
        if delta > .10:
            feeder, _ = face_measurement(rays, route, feeder_near, exterior, lower)
            approach = approach_clearance(rays, route, feeder['longitudinal_m'], exterior)
            route['feeder_step'] = dict(**feeder, exterior_approach=approach)
    return route


def summit_map(rays, side, routes):
    from scipy.ndimage import binary_closing, binary_fill_holes, find_objects, label

    ax, ay = sorted(routes, key=lambda row: row['axis'])
    x_c, y_c = ay['cross_center_m'], ax['cross_center_m']
    x, y = np.meshgrid(x_c + np.linspace(-.36, .36, 17), y_c + np.linspace(-.36, .36, 17))
    z = rays.line(x.ravel(), y.ravel())
    matrix = np.column_stack((x.ravel()-x_c, y.ravel()-y_c, np.ones(x.size)))
    fit = np.linalg.lstsq(matrix, z, rcond=None)[0]
    good = abs(z - matrix @ fit) <= .003
    fit = np.linalg.lstsq(matrix[good], z[good], rcond=None)[0]

    entries = np.array([route_coordinate(r, r['steps'][0]['longitudinal_m']-.54) for r in routes])
    center = np.array([x_c, y_c])
    lo = np.minimum(center-1.49, entries.min(0)-.14)
    hi = np.maximum(center+1.49, entries.max(0)+.14)
    xs, ys = (np.arange(a, b+SECTION_SPACING/2, SECTION_SPACING) for a,b in zip(lo,hi))
    sky = scan_grid(rays, xs, ys)
    plane = (xs[None] - x_c)*fit[0] + (ys[:, None] - y_c)*fit[1] + fit[2]
    usable = abs(sky-plane) <= .008
    # Keep connected summit floor, spanning only brief narrow mesh gaps for connectivity.
    closed = binary_closing(usable, structure=np.ones((3, 3), bool)) | usable
    regions, _ = label(closed, structure=np.ones((3, 3), dtype=int))
    seed = regions[np.argmin(abs(ys-y_c)), np.argmin(abs(xs-x_c))]
    assert seed > 0
    region = (regions == seed) & usable
    y_indices, x_indices = np.where(region)
    margins = SECTION_SPACING / 2
    lo = np.array([xs[x_indices.min()]-margins, ys[y_indices.min()]-margins])
    hi = np.array([xs[x_indices.max()]+margins, ys[y_indices.max()]+margins])
    assert (hi-lo < 2.60).all() and (hi-lo > 1.7).all()
    elevations = sky[region]
    holes, _ = label(binary_fill_holes(region) & ~region & (sky < plane-.02))
    apertures = []
    for i, slices in enumerate(find_objects(holes), 1):
        if slices is None:
            continue
        yy, xx = slices
        if max(yy.stop-yy.start, xx.stop-xx.start) < 3:
            continue
        part = holes[yy, xx] == i
        apertures.append(dict(world_xy_bounds_m=[
            [float(xs[xx.start]-margins), float(ys[yy.start]-margins)],
            [float(xs[xx.stop-1]+margins), float(ys[yy.stop-1]+margins)]],
            area_m2=float(part.sum()*SECTION_SPACING**2),
            max_drop_below_summit_m=float((plane[yy,xx]-sky[yy,xx])[part].max())))
    guard = {}
    for axis, sign, name in ((0, -1, '-X'), (0, 1, '+X'), (1, -1, '-Y'), (1, 1, '+Y')):
        ray = dict(axis=axis, sign=sign, cross_center_m=(y_c if axis==0 else x_c))
        start = sign*(x_c if axis==0 else y_c)
        q = start + np.arange(.72, 1.447, SECTION_SPACING)
        gx, gy = route_coordinate(ray, q)
        h = rays.line(gx, gy) - ((gx-x_c)*fit[0] + (gy-y_c)*fit[1] + fit[2])
        rim = next((part for part in runs(h >= .05) if len(part)*SECTION_SPACING >= .04), None)
        guard[name] = (dict(type='raised rim', start_from_summit_center_m=float(q[rim[0]]-start),
            width_above_50mm_m=float(len(rim)*SECTION_SPACING),
            height_above_summit_m=float(np.max(h[rim]))) if rim is not None
            else dict(type='center opening onto stairs'))
    box = np.vstack((lo, hi, *[r['common_staircase_lane_world_xy_bounds_m'] for r in routes]))
    info = dict(side=side, world_center_xy_m=[x_c, y_c], world_xy_bounds_m=[box.min(0).tolist(), box.max(0).tolist()],
        summit=dict(world_xy_bounds_m=[lo.tolist(), hi.tolist()], plan_width_x_y_m=(hi-lo).tolist(),
            center_world_z_m=float(fit[2]), sampled_world_z_range_m=[float(elevations.min()), float(elevations.max())],
            floor_grade_x_y_deg=np.degrees(np.arctan(fit[:2])).tolist(),
            usable_area_m2=float(region.sum()*SECTION_SPACING**2), area_grid_step_m=SECTION_SPACING,
            floor_tolerance_m=.008, internal_apertures=apertures, guard_centerline=guard))
    return info, (xs, ys, sky, region)


def draw_overview(output, xs, ys, height, sites, routes):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(12.8, 7.3), layout='constrained')
    im = ax.imshow(height, origin='lower', extent=[xs[0], xs[-1], ys[0], ys[-1]],
        cmap='viridis', vmin=-.25, vmax=1.00, interpolation='nearest', aspect='equal')
    for site in sites:
        lo, hi = np.array(site['world_xy_bounds_m'])
        ax.add_patch(Rectangle(lo-.12, *(hi-lo+.24), fill=False, lw=2.0, edgecolor='#ff404b', zorder=3))
        position = lo[0]+.04, hi[1]+.33
        ax.text(*position, f"{site['side'].title()} highland", ha='left', fontsize=10, weight='bold',
            bbox=dict(facecolor='white', edgecolor='#ff404b', boxstyle='round,pad=.25'), zorder=5)
    for route in routes:
        q0 = route['steps'][0]['longitudinal_m']
        q2 = route['steps'][2]['longitudinal_m']
        tail = route_coordinate(route, q0-.64)
        tip = route_coordinate(route, q2+.21)
        ax.annotate('', xy=tip, xytext=tail, arrowprops=dict(arrowstyle='-|>', mutation_scale=19,
            facecolor='#ff404b', edgecolor='white', linewidth=1.65), zorder=4)
    ax.set(xlabel='World X (m)', ylabel='World Y (m)', title='RMUC 2027 original field · collision-height survey',
           xticks=np.arange(-14, 15, 2), yticks=np.arange(-8, 9, 2))
    ax.grid(color='white', lw=.5, alpha=.18)
    bar = fig.colorbar(im, ax=ax, label='Top collision surface, world Z (m)', shrink=.85, extend='max')
    bar.ax.tick_params(labelsize=9)
    fig.savefig(output / 'arena_overview.png', dpi=225, facecolor='white')
    plt.close(fig)


def draw_profile(output, sites, local_grids, routes):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(14.0, 10.1), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=(.46, 1.))
    red_color, blue_color = '#af243b', '#1a588e'
    route_colors = {'A': '#ff5d38', 'B': '#f7d046'}
    for k, entry in enumerate(('A', 'B')):
        ax = fig.add_subplot(grid[0, k])
        for side, color, style in (('red', red_color, '-'), ('blue', blue_color, '--')):
            route = next(r for r in routes if r['side']==side and r['entry']==entry)
            s, z = route['along_profile_s_m'], route['along_profile_z_m']
            ax.plot(s, z, color=color, linewidth=1.45, linestyle=style, alpha=.95)
        route = next(r for r in routes if r['side']=='red' and r['entry']==entry)
        q0 = route['steps'][0]['longitudinal_m']
        for step in route['steps']:
            start = step['longitudinal_m'] - q0
            end = start + step['depth_m']
            h = step['centerline_world_z_m']
            ax.vlines(start, h-.05, h+.13, color='#677580', linewidth=.65, linestyle=':')
            if step['level'] < 3:
                ax.text(start+.008, h+.055, f"{step['depth_m']*1000:.0f} mm", fontsize=8, color='#233946')
            else:
                ax.annotate('', xy=(end, h+.125), xytext=(start, h+.125),
                            arrowprops=dict(arrowstyle='<->', color='#263943', lw=.9))
                ax.text((start+end)/2, h+.145, f"Summit {step['depth_m']:.3f} m",
                        ha='center', fontsize=9, color='#263943')
            ax.text(start+.025, h-.085, f"+{step['riser_height_m']*1000:.0f} mm", fontsize=8.5,
                    color='#233946', bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1))
        if 'feeder_step' in route:
            feeder = route['feeder_step']['longitudinal_m'] - q0
            ax.annotate('Feeder step', xy=(feeder, .05), xytext=(-.52, .23),
                        fontsize=8, ha='left', arrowprops=dict(arrowstyle='-', lw=.7, color='#677580'))
        affected_side = 'blue' if entry == 'A' else 'red'
        affected = next(r for r in routes if r['side']==affected_side and r['entry']==entry)
        if affected['summit_centerline_interruptions']:
            gap = affected['summit_centerline_interruptions'][0]
            along = route['steps'][2]['longitudinal_m'] - q0 + gap['from_third_riser_m']
            ax.annotate(f'{affected_side.title()} mesh slot', xy=(along, .38), xytext=(along+.15, .40),
                        ha='left', fontsize=8, arrowprops=dict(arrowstyle='-', lw=.7, color='#677580'))
        app = route['approach']['length_over_full_corridor_m']
        ax.set(title=f"{entry}–{entry} · 1:1 side section  |  approach {app:.3f} m",
            xlabel='Distance from first riser (m)', ylabel='World Z (m)', aspect='equal',
            xlim=(-.59, 3.18), ylim=(-.15, 1.07))
        ax.set_yticks(np.arange(-.1, 1.01, .2))
        ax.grid(alpha=.19)
        ax.legend(handles=[Line2D([0],[0], color=red_color, label='Red'),
            Line2D([0],[0], color=blue_color, linestyle='--', label='Blue')], loc='lower right',
            framealpha=.93, fontsize=8, ncol=2)
    for k, (site, local) in enumerate(zip(sites, local_grids)):
        ax = fig.add_subplot(grid[1, k])
        xs, ys, roof, region = local
        im = ax.imshow(roof, origin='lower', extent=[xs[0], xs[-1], ys[0], ys[-1]],
            cmap='viridis', vmin=-.13, vmax=1.00, interpolation='nearest')
        floor = site['summit']
        # White outline traces the measured collision floor inside the rim.
        ax.contour(xs, ys, region, levels=[.5], colors=['white'], linewidths=.6, alpha=.83)
        for route in (r for r in routes if r['side']==site['side']):
            entry = route['entry']
            color = route_colors[entry]
            risers = route['steps']
            q0, q2 = (risers[i]['longitudinal_m'] for i in (0, 2))
            for step in risers:
                q = step['longitudinal_m']
                limits = step['riser_opening_right_left_m']
                ax.plot(*route_coordinate(route, q, np.asarray(limits)), color=color, lw=1.20, alpha=.92)
            t0 = max(q0-.38, route['sign']*((xs if route['axis']==0 else ys)[0 if route['sign']>0 else -1])+.045)
            ax.annotate('', xy=route_coordinate(route, q2+.25), xytext=route_coordinate(route, t0),
                arrowprops=dict(arrowstyle='-|>', lw=2.0, mutation_scale=15, color=color))
            label_xy = route_coordinate(route, t0+.10, .43)
            ax.text(*label_xy, entry, fontsize=10, weight='bold', color='#233946',
                ha='center', va='center', bbox=dict(facecolor=color, edgecolor='none', boxstyle='round,pad=.18'))
        cx, cy = site['world_center_xy_m']
        ax.text(cx, cy, f"{floor['usable_area_m2']:.2f} m²\n"
            f"{floor['plan_width_x_y_m'][0]:.3f} × {floor['plan_width_x_y_m'][1]:.3f} m", ha='center', va='center',
            fontsize=9, color='#172631', bbox=dict(facecolor='white', edgecolor='none', alpha=.93, boxstyle='round,pad=.3'))
        ax.set(title=f"{site['side'].title()} · 2 mm local plan", xlabel='World X (m)', ylabel='World Y (m)',
               aspect='equal', xlim=(xs[0],xs[-1]), ylim=(ys[0],ys[-1]))
        handles = []
        for route in sorted((r for r in routes if r['side']==site['side']), key=lambda r: r['entry']):
            entry = route['entry']
            widths = ' / '.join(f"{step['effective_width_m']*1000:.0f}" for step in route['steps'])
            handles.append(Line2D([0],[0], color=route_colors[entry], lw=3,
                                  label=f'{entry} · {widths} mm'))
        ax.legend(handles=handles, title='Clear widths, levels 1–3', fontsize=8, title_fontsize=8,
                  loc='upper left' if site['side']=='blue' else 'lower right', framealpha=.93)
        fig.colorbar(im, ax=ax, label='World Z (m)', shrink=.76, extend='max')
    fig.suptitle('RMUC 2027 highland · the two approaches to each summit', fontsize=18, weight='bold')
    fig.savefig(output / 'profile_3step.png', dpi=210, facecolor='white')
    plt.close(fig)


def check_reference_rays(rays, routes, x_bounds, y_bounds):
    rng = np.random.default_rng(20261210)
    scene = rng.uniform((x_bounds[0], y_bounds[0]), (x_bounds[1], y_bounds[1]), (1800, 2))
    local = np.concatenate([np.array(route_coordinate(route,
        route['steps'][0]['longitudinal_m'] + rng.uniform(-.35, 2.85, 220), rng.uniform(-.72, .72, 220))).T
        for route in routes])
    points = np.vstack((scene, local))
    benchmark = np.array([[rays.cast(x,y)[0], rays.reference(x,y)[0]] for x,y in points])
    np.testing.assert_allclose(benchmark[:,0], benchmark[:,1], atol=1e-7, rtol=0., equal_nan=True)
    return dict(direct_mj_ray_crosschecks=len(points),
                maximum_world_z_discrepancy_m=float(np.nanmax(abs(benchmark[:,0]-benchmark[:,1]))))


def write_report(output, cache, rays, xs, ys, height):
    candidates, narrow = scan_stair_candidates(xs, ys, height)
    routes = [measure_route(rays, candidate) for candidate in candidates]
    sites, local_grids = [], []
    for side, axis_sign in (('red', (-1, 1)), ('blue', (1, -1))):
        members = [r for r in routes if r['sign']==axis_sign[r['axis']]
                   and (r['steps'][0]['world_xy_m'][0] < 0) == (side=='red')]
        if len(members)!=2 or {r['axis'] for r in members}!={0, 1}:
            raise ValueError(f'Unexpected {side} highland routes: {members}')
        for route in members:
            route.update(side=side, entry='A' if route['axis']==0 else 'B')
        site, local = summit_map(rays, side, members)
        sites.append(site)
        local_grids.append(local)
    assert len(routes) == sum(len([r for r in routes if r.get('side') == site['side']]) for site in sites)
    ray_audit = check_reference_rays(rays, routes, X_BOUNDS, Y_BOUNDS)
    grids = dict(field_x_m=xs, field_y_m=ys, field_world_z_m=height.astype(np.float32))
    for site, local in zip(sites, local_grids):
        for name, array in zip(('x_m', 'y_m', 'world_z_m', 'usable_summit'), local):
            grids[f"{site['side']}_{name}"] = array.astype(np.float32) if name == 'world_z_m' else array
    draw_overview(output, xs, ys, height, sites, routes)
    draw_profile(output, sites, local_grids, routes)
    for route in routes:
        prefix = f"{route['side']}_{route['entry']}"
        grids[f'{prefix}_distance_m'] = route.pop('along_profile_s_m')
        grids[f'{prefix}_world_z_m'] = route.pop('along_profile_z_m')
        for i, (local_s, local_z) in enumerate(route.pop('fine_profiles'), 1):
            grids[f'{prefix}_level{i}_fine_distance_m'] = local_s
            grids[f'{prefix}_level{i}_fine_world_z_m'] = local_z
    np.savez_compressed(output/'height_grids.npz', **grids)
    result = dict(kind='rmuc2027_original_highland_3step_measurement',
        arena_revision=REVISION, original_cache=str(cache.relative_to(ROOT) if cache.is_relative_to(ROOT) else cache),
        collision_cache_sha256=sha(cache), arena_xml_sha256=sha(ARENA), script_sha256=sha(Path(__file__)),
        method=dict(physics_steps=0, collision_geom_group=3, collision_geom_count=len(rays.ids),
            global_x_y_bounds_m=[list(X_BOUNDS), list(Y_BOUNDS)], global_grid_shape=list(height.shape),
            global_grid_spacing_m=GRID_SPACING, global_grid_rays=height.size, height_valid_rays=int(np.isfinite(height).sum()),
            section_spacing_m=SECTION_SPACING, edge_spacing_m=FINE_SPACING,
            minimum_slot_length_for_continuous_depth_m=.008,
            candidate_riser_height_m=[.115,.290], candidate_tread_depth_m=[.14,.85],
            candidate_minimum_lateral_span_m=.35, candidate_summit_scan_start_end_after_riser_m=[.08,.75],
            **ray_audit),
        notes=[
            'A and B follow rulebook Fig. 4-17 labels. World heading is CCW from +X.',
            'World Z at each edge is the upper tread plane extrapolated to the face center.',
            'Rise is the difference between adjoining tread planes evaluated at the same face.',
            'Tread and guard dimensions describe the collision surface; summit area is projected floor area with holes excluded.',
            'B has a feeder rise from the lower field to the short approach tread of the official three steps.',
        ],
        sites=sites, routes=sorted(routes, key=lambda r: (r['side']!='red', r['entry'])),
        narrow_candidates_screened_out=narrow)
    with (output/'measurement.json').open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return result


def main():
    import matplotlib
    matplotlib.use('Agg')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path, default=REPORT_ROOT)
    args = parser.parse_args()
    cache, output = args.cache.resolve(), args.output.resolve()
    if sha(cache) != CACHE_SHA:
        raise ValueError('Input does not match the pinned original field collision cache')
    output.mkdir(parents=True, exist_ok=True)
    for name in ('measurement.json', 'arena_overview.png', 'profile_3step.png', 'height_grids.npz'):
        if (output/name).exists():
            raise FileExistsError(output/name)
    rays = CollisionRays(cache)
    xs = np.linspace(*X_BOUNDS, round(np.ptp(X_BOUNDS)/GRID_SPACING) + 1)
    ys = np.linspace(*Y_BOUNDS, round(np.ptp(Y_BOUNDS)/GRID_SPACING) + 1)
    height = scan_grid(rays, xs, ys)
    print(f'Full-field grid: {height.shape[1]} x {height.shape[0]} ({height.size:,} static rays)', flush=True)
    result = write_report(output, cache, rays, xs, ys, height)
    print(f"Measured {len(result['sites'])} highlands, {len(result['routes'])} entrances", flush=True)


if __name__ == '__main__':
    main()
