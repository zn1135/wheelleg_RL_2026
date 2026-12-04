"""Measured leg-length lookup with gravity correction and CAD transmission."""
import hashlib
import json
from pathlib import Path

import torch

TABLE_PATH = Path(__file__).resolve().parents[5] / "resources/robots/2027_wheelleg/mjlab/gas_spring_lookup.json"
EXTENSION_TABLE_PATHS = {side: TABLE_PATH.with_name(f"{side}_extension_assist.json") for side in ("left", "right")}
PROFILE = "2027-measured-radial-assist-lookup-v1"
# Internal slider-channel capacity, distinct from the manufacturer's nominal thrust.
FORCE_LIMIT_N = 2000.


def parameter_record():
    return dict(profile=PROFILE, table_sha256=hashlib.sha256(TABLE_PATH.read_bytes()).hexdigest(),
                internal_slider_limit_N=FORCE_LIMIT_N)


def extension_parameter_record():
    records = {}
    for side, path in EXTENSION_TABLE_PATHS.items():
        raw = path.read_bytes()
        records[side] = dict(profile=json.loads(raw)["profile"], table_sha256=hashlib.sha256(raw).hexdigest())
    return records


class GasSpringLookup:
    def __init__(self, model, device, prefix="robot/", *, with_extensions=False):
        table = json.loads(TABLE_PATH.read_text())
        self.tables = [torch.tensor(table["sides"][side]["rows"], dtype=torch.float32, device=device)
                       for side in ("left", "right")]
        tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device=device)
        self.extension_tables = None
        if with_extensions:
            self.extension_tables = [tensor(json.loads(path.read_text())["rows"])
                                     for path in EXTENSION_TABLE_PATHS.values()]
        self.knee_addresses = [int(model.joint(prefix + p + "1").qposadr[0]) for p in ("lf", "rf")]
        self.sign = tensor([1., -1.])
        self.upper = tensor([model.body(prefix + p + "1").pos[[0, 2]].tolist() for p in ("lf", "rf")])
        self.lower = tensor([model.body(prefix + p + "wheel").pos[[0, 2]].tolist() for p in ("lf", "rf")])
        self.mount_upper = tensor([model.site(prefix + s + "_gas_spring_upper").pos[[0, 2]].tolist() for s in ("left", "right")])
        self.mount_lower = tensor([model.site(prefix + s + "_gas_spring_lower").pos[[0, 2]].tolist() for s in ("left", "right")])

    def geometry(self, knee):
        angle = knee * self.sign
        cosine, sine = angle.cos(), angle.sin()
        wx = cosine * self.lower[:, 0] + sine * self.lower[:, 1]
        wz = -sine * self.lower[:, 0] + cosine * self.lower[:, 1]
        rx, rz = self.upper[:, 0] + wx, self.upper[:, 1] + wz
        length = (rx.square() + rz.square()).sqrt()
        length_derivative = (rx * wz - rz * wx) / length
        px = cosine * self.mount_lower[:, 0] + sine * self.mount_lower[:, 1]
        pz = -sine * self.mount_lower[:, 0] + cosine * self.mount_lower[:, 1]
        dx = self.upper[:, 0] + px - self.mount_upper[:, 0]
        dz = self.upper[:, 1] + pz - self.mount_upper[:, 1]
        # Eye-hole lateral offset is constant; the slider extends along the XZ projection.
        slide_derivative = (dx * pz - dz * px) / (dx.square() + dz.square()).sqrt()
        return length, length_derivative, slide_derivative

    @staticmethod
    def _interpolate(table, length):
        x = length.contiguous().clamp(table[0, 0], table[-1, 0])
        high = torch.searchsorted(table[:, 0].contiguous(), x).clamp(1, len(table) - 1)
        low = high - 1
        fraction = (x - table[low, 0]) / (table[high, 0] - table[low, 0])
        return torch.lerp(table[low, 1], table[high, 1], fraction)

    def radial_force(self, length, extending=None):
        forces = [self._interpolate(table, length[:, side]) for side, table in enumerate(self.tables)]
        if extending is not None:
            for side, table in enumerate(self.extension_tables):
                extension = self._interpolate(table, length[:, side])
                forces[side] = torch.where(extending[:, side], extension, forces[side])
        return torch.stack(forces, dim=-1)

    def force(self, knee, extending=None):
        length, dlength, dslide = self.geometry(knee)
        # Equal virtual work F_slide*ds = F_leg*dL preserves the measured radial assist.
        return (self.radial_force(length, extending) * dlength / dslide.clamp_min(1e-6)).clamp(0., FORCE_LIMIT_N)
