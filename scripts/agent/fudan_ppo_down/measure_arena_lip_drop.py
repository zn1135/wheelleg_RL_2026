"""Measure Fig. 4-27 A-A and the adjacent full-height curb in the original collision cache."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FIELD = ROOT / 'artifacts/rmuc2027'
REVISION = 'ffd1eb7d1d1a2d1654125d8f316fdb0fdac6d001'
ARENA = FIELD / f'upstream-{REVISION}/rmuc2027_mjarena/arena_mjcf/model.xml'
CACHE = FIELD / 'cache/a8361078526604a12de391a035c412fac2ef0a35437307aca0c07e80a643c231.mjb'
STEP = .002
NOMINAL = (200, 300, 350, 360, 400)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def runs(mask):
    hits = np.flatnonzero(mask)
    return [part for part in np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1) if len(part)]


def surface(profile, start, lo, hi):
    selected = (profile[:, 0] >= lo) & (profile[:, 0] <= hi)
    return float(np.median(profile[selected, 1]) - start)


def profile_record(cast, model, sign, y, x):
    cast_values = [cast(sign * v, sign * y) for v in x]
    height = np.array([row[0] for row in cast_values])
    if not np.isfinite(height).all():
        raise ValueError(f'Ray missed on transect {sign=}, {y=}')
    profile = np.column_stack((x, height))
    ground = surface(profile, 0., 4.92, 5.1)
    deck = surface(profile, ground, 2.2, 3.82)
    lip = surface(profile, ground, 3.9, 4.0)
    apron = surface(profile, ground, 4.034, 4.052)
    heights = height - ground

    def interval(level, sample):
        good = abs(heights - level) < .006
        part = next(part for part in runs(good) if sample in part)
        bounds = []
        for index, offset in ((part[0], -1), (part[-1], 1)):
            inside = x[index]
            if index + offset < 0 or index + offset >= len(x):
                bounds.append(float(inside))
                continue
            outside = x[index + offset]
            while abs(outside - inside) > .00005:
                mid = (inside + outside) / 2.
                if abs(cast(sign * mid, sign * y)[0] - ground - level) < .006:
                    inside = mid
                else:
                    outside = mid
            bounds.append(float((inside + outside) / 2.))
        return bounds

    indices = [int(np.argmin(abs(x - v))) for v in (3.65, 3.95, 4.044)]
    deck_range, lip_range, apron_range = [
        interval(level, index) for level, index in zip((deck, lip, apron), indices)
    ]
    approach = (x >= 2.2) & (x < lip_range[0] - .005)
    # A candidate strip has to protrude from the deck; paint/mesh seams are kept in the
    # height range, and the entry ramp into the central assembly is outside this cut.
    strips = runs(approach & (heights > deck + .02))
    strips = [part for part in strips if len(part) >= 2]
    bars = [dict(start_m=float(x[part[0]]), width_m=len(part) * STEP,
                 height_m=float(heights[part].max())) for part in strips]
    for previous, current in zip(bars, bars[1:]):
        current['pitch_from_previous_m'] = current['start_m'] - previous['start_m']
        current['groove_from_previous_m'] = current['pitch_from_previous_m'] - previous['width_m']
    measured = [apron, deck, None, None, lip]
    approach_height = heights[approach]
    return dict(world_y_m=sign * y, travel_direction_world_x=sign,
        local_G_world_z_m=ground, scan_world_x_m=[sign * x[0], sign * x[-1]],
        deck_world_x_m=[sign * q for q in deck_range],
        lip_world_x_m=[sign * q for q in lip_range],
        low_platform_world_x_m=[sign * q for q in apron_range],
        approach_length_m=deck_range[1] - deck_range[0],
        lip_thickness_m=lip_range[1] - lip_range[0],
        lip_rise_m=lip - deck, drop_m=lip - apron,
        landing_depth_m=apron_range[1] - apron_range[0],
        outline_gap_m=apron_range[0] - lip_range[1],
        approach_height_range_m=[float(approach_height.min()), float(approach_height.max())],
        bars=bars, band_interpretation='field collision samples; paint and sub-2 mm seams are not bars',
        comparison=[dict(drawing_mm=target, measured_mm=None if actual is None else 1000 * actual,
                         error_mm=None if actual is None else 1000 * actual - target,
                         within_10_mm=actual is not None and abs(1000 * actual - target) <= 10)
                    for target, actual in zip(NOMINAL, measured)],
        surface_geom=[model.geom(cast_values[i][1]).name for i in indices])


def measure_center(cast, model, reference):
    previous = json.loads(reference.read_text())
    sections = {}
    for side, sign in (('positive_x', 1), ('negative_x', -1)):
        transects = []
        for y in (0., -.5, .5):
            xs = np.linspace(4.60, 6.50, 951)
            zs = np.array([cast(sign*x, y)[0] for x in xs])
            if not np.isfinite(zs).all():
                raise ValueError(f'Missing outside floor ray on {side}, Y={y}')
            upper = float(np.median(zs[xs < 4.78]))
            ground = float(np.median(zs[(xs > 4.92) & (xs < 6.15)]))

            def threshold_edge(fraction):
                threshold = ground + (upper-ground)*fraction
                end = np.flatnonzero(zs[xs < 4.9] <= threshold)[0]
                a, b = xs[end-1:end+1]
                while b-a > .00005:
                    mid = (a+b)/2
                    if cast(sign*mid, y)[0] > threshold:
                        a = mid
                    else:
                        b = mid
                return float((a+b)/2)

            start, edge, end = [threshold_edge(fraction) for fraction in (.9, .5, .1)]
            if end-start > .004:
                raise ValueError(f'Outer face in {side} Y={y} is wider than a vertical edge')
            before, after = cast(sign*(edge-.001), y), cast(sign*(edge+.001), y)
            # The next raised structure at Y=0 is separate from the outer face.
            flat = abs(zs-ground) <= .003
            flat_run = next(band for band in runs(flat) if xs[band[0]] <= 5.0 <= xs[band[-1]])
            flat_last = float(xs[flat_run[-1]])
            next_slope = None
            if flat_last < xs[-1]-.002:
                rising = (xs > flat_last) & (zs > ground+.006)
                gradient, bias = np.polyfit(xs[rising], zs[rising], 1)
                next_slope = dict(start_world_x_m=sign*float((ground-bias)/gradient),
                                  slope_deg=float(np.degrees(np.arctan(gradient))),
                                  world_z_at_scan_end_m=float(zs[-1]))
            transects.append(dict(y_m=y, outer_edge_world_x_m=sign*edge, jump_10_to_90_width_m=end-start,
                type='vertical_drop', local_ground_world_z_m=ground, apron_world_z_m=upper,
                drop_m=upper-ground, lip_at_face_world_z_m=before[0], floor_at_face_world_z_m=after[0],
                lip_at_face_geom=model.geom(before[1]).name, floor_at_face_geom=model.geom(after[1]).name,
                flat_scan_world_x_m=[sign*float(xs[flat_run[0]]), sign*flat_last],
                flat_max_deviation_m=float(abs(zs[flat_run]-ground).max()),
                verified_flat_length_m=flat_last-edge, next_rise=next_slope,
                scan_end_world_x_m=sign*float(xs[-1])))
        sections[side] = dict(previous_center=previous['sections'][side]['transects']['center'],
                              transects=transects)
    # Survey lateral outline on the positive-X side, independent of the side wing.
    apron_outline = []
    ys = np.linspace(-1.502, 1.502, 1503)
    edge = abs(sections['positive_x']['transects'][0]['outer_edge_world_x_m'])
    for x in (4.34, 4.42, 4.62, 4.76, edge-.003):
        heights = np.array([cast(x, y)[0] for y in ys])
        ground = np.array([cast(5.0, y)[0] for y in ys])
        band = next(part for part in runs(abs(heights-ground-.2) < .008) if len(ys)//2 in part)
        apron_outline.append(dict(x_m=x, y_m=[float(ys[band[0]]), float(ys[band[-1]])]))
    return dict(kind='rmuc2027_collision_center_opening', arena_revision=REVISION,
        previous_measurement=dict(path=str(reference), sha256=sha(reference)),
        method=dict(longitudinal_spacing_m=.002, transverse_spacing_m=.002,
                    edge_bisection_m=.00005, flat_tolerance_m=.003, physics_steps=0),
        sections=sections, positive_x_apron_outline=apron_outline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--rules', type=Path, required=True)
    parser.add_argument('--center-reference', type=Path, help='Measure the outside of the central transects from the previous JSON')
    args = parser.parse_args()

    model = mujoco.MjModel.from_binary_path(str(args.cache))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    collision = [i for i in range(model.ngeom) if model.geom(i).name.startswith('arena/')
                 and model.geom_group[i] == 3 and (model.geom_contype[i] or model.geom_conaffinity[i])]
    model.geom_rgba[:, 3] = 0.
    model.geom_rgba[collision, 3] = 1.
    collision_groups = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
    origin = np.array([0., 0., 3.])
    direction = np.array([0., 0., -1.])
    geomid = np.empty(1, np.int32)

    def cast(x, y):
        origin[:2] = (x, y)
        depth = mujoco.mj_ray(model, data, origin, direction, collision_groups, True, -1, geomid)
        return (float(origin[2] - depth) if depth >= 0 else float('nan'), int(geomid[0]))

    if args.center_reference:
        answer = measure_center(cast, model, args.center_reference)
        answer['source_files'] = {str(path): sha(path) for path in (ARENA, args.cache, args.rules)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(answer, stream, indent=2)
            stream.write('\n')
        return

    xs = np.linspace(2.15, 5.1, 1476)
    ys = np.linspace(-2.5, 2.5, 2501)
    sections = {}
    for side, sign in (('negative_x', -1), ('positive_x', 1)):
        scans = np.array([[cast(sign * x, sign * y)[0] for x in (5.05, 3.65, 3.95, 4.045, 2.2)]
                          for y in ys])
        datum = scans[:, :1]
        relative = scans[:, 1:] - datum
        proper_surfaces = (abs(relative[:, 0] - .3) <= .008) & (abs(relative[:, 2] - .2) <= .008)
        high = proper_surfaces & (abs(relative[:, 1] - .4) <= .008)
        center = proper_surfaces & (abs(relative[:, 1] - .35) <= .008)
        groups = [band for band in runs(high) if len(band) > 20]
        pair = {}
        for name, y in (('center', 0.), ('deep_flank', 1.76), ('shallow_flank', -1.74)):
            result = profile_record(cast, model, sign, y, xs)
            # Report the approach width independently of the narrower full-height curb.
            deck_match = (abs(relative[:, 0] - .3) <= .008) & (abs(relative[:, 3] - .3) <= .008)
            approach_band = next(part for part in runs(deck_match) if int(np.argmin(abs(ys-y))) in part)
            result["approach_transverse_scan_world_y_m"] = sorted(sign * float(v) for v in
                (ys[approach_band[0]]-STEP/2, ys[approach_band[-1]]+STEP/2))
            use = center if name == 'center' else high
            nearest = int(np.argmin(abs(ys - y)))
            band = next(part for part in runs(use) if nearest in part)
            bounds = [float(ys[band[0]] - STEP/2), float(ys[band[-1]] + STEP/2)]
            result.update(transverse_world_y_m=sorted(sign * q for q in bounds),
                effective_curb_width_m=bounds[1] - bounds[0],
                distance_to_cross_section_change_m=[y - bounds[0], bounds[1] - y])
            # Look for actual raised obstacles and the usable support interval along the apron.
            local_y = ys[band]
            perimeter = {}
            for distance in (.025, .1, .2, .3, .4, .6, .75):
                world_x = abs(result['lip_world_x_m'][1]) + distance
                values = np.array([cast(sign * world_x, sign * p)[0] for p in local_y])
                local_ground = scans[band, 0]
                supported = runs(abs(values - local_ground - .2) < .008)
                perimeter[str(distance)] = [sorted(sign * float(v) for v in
                    (local_y[part[0]] - STEP/2, local_y[part[-1]] + STEP/2)) for part in supported]
            result['landing_support_world_y_by_distance_from_edge_m'] = perimeter
            obstacles = np.where(scans[:, 2] - datum[:, 0] > .45)[0]
            result['screened_curb_route_has_obstacle_above_450mm'] = bool(np.isin(band, obstacles).any())
            result['nearest_curb_line_obstacle_transverse_m'] = [
                min((y - ys[i] for i in obstacles if ys[i] < y), default=None),
                min((ys[i] - y for i in obstacles if ys[i] > y), default=None)]
            pair[name] = result
        sections[side] = dict(transects=pair,
            high_curb_bands_world_y_m=[sorted(sign * float(v) for v in (ys[b[0]]-STEP/2, ys[b[-1]]+STEP/2))
                                       for b in groups],
            transverse_scan_world_y_m=[-2.5, 2.5])

    ripple = {}
    for i in collision:
        name = model.geom(i).name
        if 'ripple_' not in name:
            continue
        half = model.hfield_size[model.geom_dataid[i], :2]
        center = data.geom_xpos[i, :2]
        ripple[name] = np.stack((center - half, center + half), axis=1).tolist()

    answer = dict(kind='rmuc2027_collision_lip_drop_measurement', arena_revision=REVISION,
        source_files={str(path): sha(path) for path in (
            ARENA, ARENA.with_name('provenance.json'), ARENA.with_name('closure_geoms.xml'),
            args.cache, args.rules)},
        rules_figure='printed page 50, Fig. 4-27 A-A',
        method=dict(longitudinal_spacing_m=STEP, transverse_spacing_m=STEP,
                    edge_bisection_m=.00005, plateau_tolerance_m=.006,
                    datum='local field surface at |x|=4.92–5.10 on the same transect',
                    terrain_physics_steps=0, selected_geom_group=3),
        sections=sections, ripple_hfield_xy_bounds_m=ripple,
        discrepancy_notes=[
            'The mirrored central openings have 150 mm actual drop. The full-height curb on their flanks has 200 mm actual drop.',
            'No repeated 350/360 mm ridge crests were measured on the approximately 300 mm approach. The 350 mm reading near the center opening is a curb, not an approach ridge.',
            'The named ripple heightfields belong to the roads and do not overlap the Fig. 4-27 transects.',
            'Fig. 4-27 does not document a repeated obstacle pitch. The intended exact structure cannot be inferred from the schematic or from paint/seams; field confirmation is required.',
            'The full-height bands have tapering outer aprons. Geometry outside each measured profile cannot be inferred by extruding its centerline.'
        ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(answer, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
