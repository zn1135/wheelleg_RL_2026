"""urdf / geometry checks. Run with python -m scripts.agent urdf <action>."""
import argparse
import json
from pathlib import Path


def check_001_knee_stops():
    """Check only the 001 CAD thigh-stop/calf-plate pairs across knee rotation.

The component face counts identify the exact source meshes used for this 001
export. This is a static local stop check, not a whole-robot collision check.
"""
    from xml.etree import ElementTree as ET

    import numpy as np
    from scipy.spatial.transform import Rotation
    import trimesh

    DIRECTORY = Path("artifacts/urdf-align/20261126-001-closed")
    OUTPUT = Path("artifacts/urdf-align/20261126-001-limit-review")


    def pose(element):
        result = np.eye(4)
        result[:3, 3] = np.fromstring(element.get("pos", "0 0 0"), sep=" ")
        result[:3, :3] = Rotation.from_quat(
            np.fromstring(element.get("quat", "1 0 0 0"), sep=" "),
            scalar_first=True,
        ).as_matrix()
        return result


    def main():
        parser = argparse.ArgumentParser(description=check_001_knee_stops.__doc__)
        parser.add_argument("--model", type=Path, default=DIRECTORY / "robot_001_closed_mouse_drag.xml")
        parser.add_argument("--output", type=Path, default=OUTPUT / "knee_stops.json")
        args = parser.parse_args()
        root = ET.parse(args.model).getroot()
        results = {}
        for prefix, sizes in (("lf", (236, 1636)), ("rf", (404, 1634))):
            parts = []
            transforms = []
            for name, count in zip((prefix + "0", prefix + "1"), sizes, strict=True):
                body = root.find(f".//body[@name='{name}']")
                geom = body.find("geom")
                mesh = trimesh.load_mesh(DIRECTORY / "meshes" / f"{name}.STL")
                candidates = [part for part in mesh.split(only_watertight=False)
                              if len(part.faces) == count]
                assert len(candidates) == 1 and candidates[0].is_watertight
                parts.append(candidates[0])
                transforms.append(pose(geom))

            knee = root.find(f".//body[@name='{prefix}1']")
            joint = knee.find("joint")
            origin = pose(knee)
            axis = np.fromstring(joint.get("axis"), sep=" ")
            manager = trimesh.collision.CollisionManager()
            manager.add_object("thigh_stop", parts[0], transforms[0])

            def collides(angle):
                hinge = np.eye(4)
                hinge[:3, :3] = Rotation.from_rotvec(angle * axis).as_matrix()
                return manager.in_collision_single(parts[1], origin @ hinge @ transforms[1])

            angles = np.linspace(-np.pi, np.pi, 3001)
            hits = np.array([collides(q) for q in angles])
            transitions = []
            for i in np.flatnonzero(np.diff(hits)):
                left, right = angles[i:i + 2]
                left_hit = hits[i]
                for _ in range(30):
                    middle = (left + right) / 2
                    if collides(middle) == left_hit:
                        left = middle
                    else:
                        right = middle
                transitions.append(float((left + right) / 2))
            ranges = np.fromstring(joint.get("range"), sep=" ")
            sample = np.linspace(*ranges, 1001)
            result = dict(
                scope="001 CAD thigh stop versus calf plate only",
                configured_range_rad=ranges.tolist(),
                local_contact_boundaries_rad=transitions,
                collide_at_configured_ends=[bool(collides(q)) for q in ranges],
                configured_range_collision_samples=int(sum(collides(q) for q in sample)),
                sample_count=1001,
            )
            print(prefix, result, flush=True)
            results[prefix] = result
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")

    main()


def check_001_rest_limits():
    """GPU comparison of the 001 exported hip limits at rest with passive hips.

The candidate only removes the four exported full-turn hip bounds in memory.
It is a diagnosis of the current bench model, not hardware travel calibration.
"""

    import mujoco as mj
    import mujoco_warp as mw
    import numpy as np
    import torch
    import warp as wp

    SOURCE = Path("artifacts/urdf-align/20261126-001-closed/robot_001_closed_mouse_free_passive.xml")
    OUTPUT = Path("artifacts/urdf-align/20261126-001-limit-review/hip_rest_comparison.json")
    HIPS = ("lf0", "lf00", "rf0", "rf00")
    JOINTS = HIPS + ("lf1", "rf1")


    def run_case(label, unlimited):
        spec = mj.MjSpec.from_file(str(SOURCE))
        for name in ("lfwheel_motor", "rfwheel_motor"):
            spec.actuator(name).gaintype = mj.mjtGain.mjGAIN_FIXED
        if unlimited:
            for name in HIPS:
                spec.joint(name).limited = False
        model = spec.compile()
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, model.key("manual_center").id)
        mj.mj_forward(model, data)
        gpu_model = mw.put_model(model)
        gpu = mw.put_data(model, data, nworld=1, nconmax=32, njmax=128)
        ctrl = wp.to_torch(gpu.ctrl)
        ctrl[:, 2:] = 400
        for _ in range(1500):
            mw.step(gpu_model, gpu)
        wp.synchronize()
        data.qpos[:] = gpu.qpos.numpy()[0]
        data.qvel[:] = gpu.qvel.numpy()[0]
        data.ctrl[2:] = 400
        mj.mj_forward(model, data)
        records = {}
        for name in JOINTS:
            joint = model.joint(name)
            q = float(data.qpos[joint.qposadr[0]])
            velocity = float(data.qvel[joint.dofadr[0]])
            records[name] = dict(
                angle_rad=q, speed_rad_s=velocity,
                limited=bool(joint.limited[0]), range_rad=joint.range.tolist(),
            )
        active_limits = []
        for row in np.flatnonzero(data.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT):
            jid = data.efc_id[row]
            active_limits.append(dict(joint=model.joint(jid).name,
                                      constraint_force=float(data.efc_force[row]),
                                      violation_m_or_rad=float(data.efc_pos[row])))
        wheels = {}
        for name in ("lfwheel", "rfwheel"):
            wheels[name] = (data.body(name).xpos - data.body("base_link").xpos).tolist()
        result = dict(case=label, time_s=float(gpu.time.numpy()[0]),
                      joints=records, active_limits=active_limits, wheel_body_positions_m=wheels)
        assert np.isfinite(data.qpos).all()
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return result

    wp.init()
    torch.empty(1, device="cuda")
    with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        results = [run_case("current hip limits", False),
                   run_case("diagnostic hip limits removed", True)]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n")


def check_777():
    """Audit 777 CAD parameters and the two knee stop/plate mesh pairs.

Run with the mjlab interpreter, numpy, trimesh and python-fcl. Face counts
identify the inspected CAD components in this particular export. The sweep
checks local stop/plate contact only, not bearings, other links or dynamics.
"""

    from io import BytesIO
    from zipfile import ZipFile
    import xml.etree.ElementTree as ET

    import numpy as np
    import trimesh

    parser = argparse.ArgumentParser(description=check_777.__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    report = {'mass_kg': {}, 'invalid_inertias': [], 'invalid_limits': []}
    with ZipFile(args.archive) as archive:
        assert archive.testzip() is None
        root = ET.fromstring(archive.read(next(
            name for name in archive.namelist() if name.endswith('.urdf'))))
        for link in root.findall('link'):
            inertial = link.find('inertial')
            mass = float(inertial.find('mass').get('value'))
            report['mass_kg'][link.get('name')] = mass
            values = {key: float(value) for key, value in
                      inertial.find('inertia').attrib.items()}
            matrix = np.array([
                [values['ixx'], values['ixy'], values['ixz']],
                [values['ixy'], values['iyy'], values['iyz']],
                [values['ixz'], values['iyz'], values['izz']]])
            eigenvalues = np.linalg.eigvalsh(matrix)
            if mass <= 0 or eigenvalues[0] <= 0 or sum(eigenvalues[:2]) < eigenvalues[2]:
                report['invalid_inertias'].append(link.get('name'))
            if link.get('name') == 'imu-link':
                report['imu_inertia_kg_m2'] = values
        for joint in root.findall('joint'):
            limit = joint.find('limit')
            if limit is not None and float(limit.get('lower')) > float(limit.get('upper')):
                report['invalid_limits'].append(dict(
                    joint=joint.get('name'), **limit.attrib))
        report['total_mass_kg'] = sum(report['mass_kg'].values())
        report['extensions'] = [node.tag for node in root
                                if node.tag not in ('link', 'joint')]
        report['knees'] = {}
        for name, parent_faces, child_faces in (
                ('lefr-front-01', 236, 1636),
                ('right-front-01', 404, 1634)):
            joint = root.find(f"joint[@name='{name}']")
            parts = []
            for relation, face_count in (('parent', parent_faces), ('child', child_faces)):
                link_name = joint.find(relation).get('link')
                link = root.find(f"link[@name='{link_name}']")
                visual = link.find('visual')
                assert visual.find('origin').get('xyz') == '0 0 0'
                assert visual.find('origin').get('rpy') == '0 0 0'
                mesh_node = visual.find('geometry/mesh')
                assert mesh_node.get('scale', '1 1 1') == '1 1 1'
                filename = Path(mesh_node.get('filename')).name
                mesh_bytes = archive.read(next(
                    item for item in archive.namelist() if item.endswith('/' + filename)))
                mesh = trimesh.load(BytesIO(mesh_bytes), file_type='stl')
                candidates = [part for part in mesh.split(only_watertight=False)
                              if len(part.faces) == face_count]
                assert len(candidates) == 1, 'Inspected CAD component changed'
                assert candidates[0].is_watertight
                parts.append(candidates[0])
            origin = joint.find('origin')
            transform = trimesh.transformations.euler_matrix(
                *map(float, origin.get('rpy').split()))
            transform[:3, 3] = list(map(float, origin.get('xyz').split()))
            axis = list(map(float, joint.find('axis').get('xyz').split()))
            manager = trimesh.collision.CollisionManager()
            manager.add_object('thigh_stop', parts[0])
            lower = float(joint.find('limit').get('lower'))
            upper = float(joint.find('limit').get('upper'))
            angles = np.linspace(lower, upper, 1001)
            hits = []
            for angle in angles:
                pose = transform @ trimesh.transformations.rotation_matrix(angle, axis)
                hits.append(manager.in_collision_single(parts[1], pose))
            endpoint_distances = []
            for angle in (lower, upper):
                pose = transform @ trimesh.transformations.rotation_matrix(angle, axis)
                endpoint_distances.append(manager.min_distance_single(parts[1], pose))
            transitions = []
            for index in np.flatnonzero(np.diff(hits)):
                left, right = angles[index:index + 2]
                left_hit = hits[index]
                for _ in range(30):
                    middle = (left + right) / 2
                    pose = transform @ trimesh.transformations.rotation_matrix(middle, axis)
                    if manager.in_collision_single(parts[1], pose) == left_hit:
                        left = middle
                    else:
                        right = middle
                transitions.append(float((left + right) / 2))
            report['knees'][name] = dict(
                scope='thigh stop versus calf plate only',
                limits_rad=[lower, upper], sample_count=len(angles),
                collision_count=sum(hits),
                colliding_angles_rad=[float(q) for q, hit in zip(angles, hits) if hit],
                endpoint_clearance_m=endpoint_distances,
                contact_transition_angles_rad=transitions)
    print(json.dumps(report, indent=2))


def check_base_inertia():
    """Read-only base_link mass/inertia scale comparison for a CAD URDF ZIP.

Valid inertia inequalities do not establish hardware accuracy. The mesh's
outer bounds describe occupied geometry, not its mass distribution.
"""
    from io import BytesIO
    from xml.etree import ElementTree as ET
    from zipfile import ZipFile

    import numpy as np
    import trimesh


    def values(root):
        inertial = root.find("link[@name='base_link']/inertial")
        mass = float(inertial.find("mass").get("value"))
        inertia = {k: float(v) for k, v in inertial.find("inertia").attrib.items()}
        matrix = np.array([[inertia["ixx"], inertia["ixy"], inertia["ixz"]],
                           [inertia["ixy"], inertia["iyy"], inertia["iyz"]],
                           [inertia["ixz"], inertia["iyz"], inertia["izz"]]])
        eigenvalues = np.linalg.eigvalsh(matrix)
        return dict(
            mass_kg=mass, inertia_kg_m2=inertia,
            com_m=np.fromstring(inertial.find("origin").get("xyz"), sep=" ").tolist(),
            principal_inertia_kg_m2=eigenvalues.tolist(),
            principal_gyration_radius_mm=(np.sqrt(eigenvalues / mass) * 1000).tolist(),
            valid_inertia_conditions=bool(mass > 0 and eigenvalues[0] > 0
                                          and eigenvalues[2] <= eigenvalues[:2].sum() + 1e-12),
        )


    def main():
        parser = argparse.ArgumentParser(description=check_base_inertia.__doc__)
        parser.add_argument("--archive", type=Path, required=True)
        parser.add_argument("--reference", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        with ZipFile(args.archive) as archive:
            assert archive.testzip() is None
            names = [name for name in archive.namelist() if name.endswith(".urdf")]
            assert len(names) == 1
            root = ET.fromstring(archive.read(names[0]))
            base = root.find("link[@name='base_link']")
            filename = Path(base.find("visual/geometry/mesh").get("filename")).name
            candidates = [name for name in archive.namelist() if name.endswith("/meshes/" + filename)]
            assert len(candidates) == 1
            mesh = trimesh.load(BytesIO(archive.read(candidates[0])), file_type="stl", process=False)
        current = values(root)
        current.update(mesh_bounds_m=mesh.bounds.tolist(), mesh_extents_mm=(mesh.extents * 1000).tolist(),
                       mesh_faces=len(mesh.faces))
        reference = values(ET.parse(args.reference).getroot())
        result = dict(
            input_archive=str(args.archive), reference_urdf=str(args.reference),
            archive_base_link=current, reference_base_link=reference,
            scope="Static parameter/mesh bounds comparison. CAD materials and measured mass distribution remain unverified.",
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))

    main()


def check_lefr_front_clearance():
    """Static mesh check for the supplied CAD's thigh stop and calf plate.

Uses trimesh and python-fcl. This checks one identified contact pair, including
both joint endpoints and sampled interior poses. It is not a dynamics or
whole-robot collision acceptance check. Component face counts identify the
two inspected CAD parts, so this checker applies to this mesh revision only.
"""

    from io import BytesIO
    from zipfile import ZipFile
    import xml.etree.ElementTree as ET

    import numpy as np
    import trimesh

    parser = argparse.ArgumentParser(description=check_lefr_front_clearance.__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        root = ET.fromstring(archive.read(next(
            name for name in archive.namelist() if name.endswith('.urdf'))))
        joint = root.find("joint[@name='lefr-front-01']")
        meshes = []
        for relation, face_count in (('parent', 236), ('child', 1636)):
            link_name = joint.find(relation).get('link')
            link = root.find(f"link[@name='{link_name}']")
            geometry = link.find('visual')
            assert geometry.find('origin').get('xyz') == '0 0 0'
            assert geometry.find('origin').get('rpy') == '0 0 0'
            mesh_node = geometry.find('geometry/mesh')
            assert mesh_node.get('scale', '1 1 1') == '1 1 1'
            filename = Path(mesh_node.get('filename')).name
            mesh_bytes = archive.read(next(
                name for name in archive.namelist()
                if name.endswith('/' + filename)))
            mesh = trimesh.load(BytesIO(mesh_bytes), file_type='stl')
            candidates = [part for part in mesh.split(only_watertight=False)
                          if len(part.faces) == face_count]
            assert len(candidates) == 1, 'CAD component identification changed'
            assert candidates[0].is_watertight
            meshes.append(candidates[0])

    origin = joint.find('origin')
    transform = trimesh.transformations.euler_matrix(
        *map(float, origin.get('rpy').split()))
    transform[:3, 3] = list(map(float, origin.get('xyz').split()))
    axis = list(map(float, joint.find('axis').get('xyz').split()))
    manager = trimesh.collision.CollisionManager()
    manager.add_object('thigh_stop', meshes[0])

    def pose(angle):
        return transform @ trimesh.transformations.rotation_matrix(angle, axis)

    def collides(angle):
        return manager.in_collision_single(meshes[1], pose(angle))

    def boundary(clear_angle, colliding_angle):
        assert not collides(clear_angle)
        assert collides(colliding_angle)
        for _ in range(35):
            middle = (clear_angle + colliding_angle) / 2
            if collides(middle):
                colliding_angle = middle
            else:
                clear_angle = middle
        return clear_angle

    lower_boundary = boundary(-0.2, -0.6)
    upper_boundary = boundary(-0.2, 0.2)
    limit = joint.find('limit')
    lower, upper = float(limit.get('lower')), float(limit.get('upper'))
    angles = np.linspace(lower, upper, 1001)
    collisions = [float(angle) for angle in angles if collides(angle)]
    clearances = [manager.min_distance_single(meshes[1], pose(angle))
                  for angle in (lower, upper)]
    print(json.dumps(dict(
        scope='lefr-front-00 stop versus lefr-front-01 plate only',
        measured_boundaries_rad=[lower_boundary, upper_boundary],
        configured_limits_rad=[lower, upper],
        endpoint_clearance_m=clearances,
        sample_count=len(angles), collision_count=len(collisions),
        limits_within_boundaries=(lower >= lower_boundary and
                                  upper <= upper_boundary),
    ), indent=2))
