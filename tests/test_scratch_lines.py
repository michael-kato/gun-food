"""Unit tests for Z-indexed scratch_lines equivalence and edge cases.

Runs without Blender under pytest, or directly: ``python tests/test_scratch_lines.py``.
"""

from __future__ import annotations

import importlib
import math
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cartridges import profiles, specs, variation  # noqa: E402


def _import_mesh_module():
    """Import cartridges.blender.mesh, stubbing Blender modules when Blender is absent."""
    if "cartridges.blender.mesh" in sys.modules:
        return sys.modules["cartridges.blender.mesh"]

    stubbed = []
    for name in ("bmesh", "bpy", "mathutils", "mathutils.bvhtree"):
        if name not in sys.modules:
            try:
                importlib.import_module(name)
            except ModuleNotFoundError:
                mod = types.ModuleType(name)
                if name == "bpy":
                    mod.types = types.SimpleNamespace(Mesh=object, Object=object)
                elif name == "mathutils":
                    mod.Matrix = object
                elif name == "mathutils.bvhtree":
                    mod.BVHTree = object
                sys.modules[name] = mod
                stubbed.append(name)

    try:
        return importlib.import_module("cartridges.blender.mesh")
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)


mesh_mod = _import_mesh_module()
MM = mesh_mod.MM
scratch_lines = mesh_mod.scratch_lines


class _FakeVertices:
    def __init__(self, co_m: np.ndarray):
        self._co = co_m.astype(np.float32, copy=True)

    def __len__(self) -> int:
        return len(self._co)

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        assert attr == "co"
        out[:] = self._co.ravel()

    def foreach_set(self, attr: str, values: np.ndarray) -> None:
        assert attr == "co"
        self._co = np.asarray(values, dtype=np.float32).reshape(-1, 3).copy()


class _FakeNormals:
    def __init__(self, nor: np.ndarray):
        self._nor = nor.astype(np.float32, copy=True)

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        assert attr == "vector"
        out[:] = self._nor.ravel()


class _FakeMesh:
    def __init__(self, co_mm: np.ndarray, nor: np.ndarray):
        self.vertices = _FakeVertices(co_mm * MM)
        self.vertex_normals = _FakeNormals(nor)
        self.update_calls = 0

    @property
    def co_mm(self) -> np.ndarray:
        return self.vertices._co.astype(np.float64) / MM

    def update(self) -> None:
        self.update_calls += 1


def _scratch_lines_linear(me: _FakeMesh, scratches) -> None:
    """Reference linear-scan implementation matching the pre-indexed algorithm."""
    if not scratches:
        return
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) / MM
    nor = np.empty(n * 3)
    me.vertex_normals.foreach_get("vector", nor)
    nor = nor.reshape(-1, 3)
    r = np.hypot(co[:, 0], co[:, 1])
    th = np.arctan2(co[:, 1], co[:, 0])
    z = co[:, 2]
    outside = nor[:, 0] * np.cos(th) + nor[:, 1] * np.sin(th) > 0.2
    disp = np.zeros(n)
    for s in scratches:
        reach = s.length / 2 + s.width + abs(s.bend)
        idx = np.nonzero(outside & (np.abs(z - s.z) < reach))[0]
        if not len(idx):
            continue
        dz = z[idx] - s.z
        dt = ((th[idx] - s.theta + np.pi) % (2 * np.pi) - np.pi) * r[idx]
        ca, sa = math.cos(s.angle), math.sin(s.angle)
        x = (dz * ca + dt * sa) / (s.length / 2)
        across = (dt * ca - dz * sa) - s.bend * (1 - x * x)
        groove = np.clip(1 - np.abs(across) / s.width, 0.0, 1.0) ** 1.5 * np.sqrt(np.clip(1 - x * x, 0.0, 1.0))
        disp[idx] = np.maximum(disp[idx], s.depth * groove)
    co -= nor * disp[:, None]
    me.vertices.foreach_set("co", (co * MM).ravel())
    me.update()


def _synthetic_cylinder_mesh(
    z_rings: int = 80,
    segs: int = 64,
    r_out: float = 5.0,
    r_in: float = 4.2,
    length: float = 20.0,
    shuffle_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic cylinder with both outer and inner walls in shuffled vertex order."""
    zs = np.linspace(0.0, length, z_rings)
    thetas = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    zz, tt = np.meshgrid(zs, thetas, indexing="ij")
    zz = zz.ravel()
    tt = tt.ravel()
    cs, sn = np.cos(tt), np.sin(tt)

    co_out = np.column_stack([r_out * cs, r_out * sn, zz])
    nor_out = np.column_stack([cs, sn, np.zeros_like(cs)])

    co_in = np.column_stack([r_in * cs, r_in * sn, zz])
    nor_in = np.column_stack([-cs, -sn, np.zeros_like(cs)])

    co = np.vstack([co_out, co_in])
    nor = np.vstack([nor_out, nor_in])

    rng = np.random.default_rng(shuffle_seed)
    perm = rng.permutation(len(co))
    return co[perm], nor[perm]


def test_indexed_matches_linear_on_synthetic_overlapping_scratches():
    co, nor = _synthetic_cylinder_mesh()
    scratches = [
        # Crossing scratches at the same location (must not stack)
        variation.Scratch(z=10.0, theta=0.4, angle=0.2, length=3.0, width=0.25, depth=0.04, bend=0.15),
        variation.Scratch(z=10.0, theta=0.4, angle=1.1, length=2.8, width=0.22, depth=0.03, bend=-0.12),
        # Seam-crossing scratch near theta = +-pi
        variation.Scratch(z=5.5, theta=math.pi - 0.02, angle=math.pi / 2, length=4.0, width=0.3, depth=0.05, bend=0.2),
        # Axial and circumferential scratches near ends
        variation.Scratch(z=0.5, theta=-math.pi + 0.01, angle=0.0, length=2.0, width=0.2, depth=0.03, bend=0.0),
        variation.Scratch(z=19.2, theta=2.1, angle=math.pi / 3, length=3.5, width=0.18, depth=0.025, bend=-0.1),
        # Out-of-range scratch (empty slice)
        variation.Scratch(z=35.0, theta=0.0, angle=0.0, length=1.0, width=0.1, depth=0.02, bend=0.0),
    ]

    me_ref = _FakeMesh(co, nor)
    me_opt = _FakeMesh(co, nor)
    _scratch_lines_linear(me_ref, scratches)
    scratch_lines(me_opt, scratches)

    np.testing.assert_allclose(me_opt.co_mm, me_ref.co_mm, rtol=0.0, atol=1e-15)
    assert me_opt.update_calls == 1
    # Verify scratches actually moved outer vertices and left inner vertices untouched
    co_init = _FakeMesh(co, nor).co_mm
    delta = np.linalg.norm(me_opt.co_mm - co_init, axis=1)
    r_orig = np.hypot(co_init[:, 0], co_init[:, 1])
    assert delta[r_orig > 4.5].max() > 1e-3
    assert delta[r_orig < 4.5].max() < 1e-12


def test_edge_cases_empty_and_zero_outer_and_nonpositive_reach():
    co, nor = _synthetic_cylinder_mesh(z_rings=10, segs=16)

    # Empty scratches: no-op
    me = _FakeMesh(co, nor)
    co_init = me.co_mm.copy()
    scratch_lines(me, [])
    np.testing.assert_array_equal(me.co_mm, co_init)
    assert me.update_calls == 0

    # Zero outer vertices (all normals inward): early return, no-op
    th = np.arctan2(co[:, 1], co[:, 0])
    inward_nor = np.column_stack([-np.cos(th), -np.sin(th), np.zeros_like(th)])
    me_in = _FakeMesh(co, inward_nor)
    scratch_lines(me_in, [variation.Scratch(z=10.0, theta=0.0, angle=0.0, length=2.0, width=0.2, depth=0.05)])
    np.testing.assert_array_equal(me_in.co_mm, co_init)
    assert me_in.update_calls == 0

    # Empty mesh (0 vertices): early return, no-op
    me_empty = _FakeMesh(np.zeros((0, 3)), np.zeros((0, 3)))
    scratch_lines(me_empty, [variation.Scratch(z=0.0, theta=0.0, angle=0.0, length=1.0, width=0.1, depth=0.02)])
    assert len(me_empty.vertices) == 0
    assert me_empty.update_calls == 0

    # Scratch with reach <= 0: skipped cleanly
    me_zero = _FakeMesh(co, nor)
    scratch_lines(me_zero, [variation.Scratch(z=10.0, theta=0.0, angle=0.0, length=0.0, width=0.0, depth=0.05, bend=0.0)])
    np.testing.assert_array_equal(me_zero.co_mm, co_init)
    assert me_zero.update_calls == 1


def test_boundary_z_equals_reach():
    """Vertices at |z - s.z| == reach must produce identical zero displacement."""
    s = variation.Scratch(z=10.0, theta=0.0, angle=0.3, length=2.0, width=0.2, depth=0.05, bend=0.1)
    reach = s.length / 2 + s.width + abs(s.bend)
    zs = np.array([s.z - reach, s.z - reach + 1e-5, s.z, s.z + reach - 1e-5, s.z + reach])
    co = np.column_stack([np.full_like(zs, 5.0), np.zeros_like(zs), zs])
    nor = np.column_stack([np.ones_like(zs), np.zeros_like(zs), np.zeros_like(zs)])

    me_ref = _FakeMesh(co, nor)
    me_opt = _FakeMesh(co, nor)
    _scratch_lines_linear(me_ref, [s])
    scratch_lines(me_opt, [s])

    np.testing.assert_allclose(me_opt.co_mm, me_ref.co_mm, rtol=0.0, atol=1e-15)


def test_indexed_matches_linear_on_realized_308_fired_case():
    """Verify exact equivalence on a realized 308 fired case copy."""
    cart = next(c for c in specs.load_all() if c.key == "308")
    cp = variation.realize(cart, variation.copy_seed(1, "308", "fired", 3), "fired")
    assert len(cp.case_scratches) > 0

    prof = profiles.refine(profiles.case_profile(cp.case, cp.crimp), mesh_mod.FINE_STEP, outside_only=True)
    segs = max(mesh_mod.CASE_SEGMENTS, 8 * math.ceil(2 * math.pi * max(cp.case.rim_dia, cp.case.base_dia) / 2 / mesh_mod.FINE_STEP / 8))
    # Build vertices + outward/inward normals approximating the lathed case
    th = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    cs, sn = np.cos(th), np.sin(th)
    pts = np.asarray([(r, z) for r, z, _ in prof], dtype=np.float64)
    # Approximate profile normals via finite differences along the closed loop
    nxt = np.roll(pts, -1, axis=0)
    prv = np.roll(pts, 1, axis=0)
    tang = nxt - prv
    # Outward normal in (r, z) for counter-clockwise profile: (dz, -dr)
    n_rz = np.column_stack([tang[:, 1], -tang[:, 0]])
    n_len = np.maximum(np.linalg.norm(n_rz, axis=1, keepdims=True), 1e-12)
    n_rz /= n_len

    co_list = []
    nor_list = []
    for (r, z), (nr, nz) in zip(pts, n_rz):
        if r < 1e-6:
            co_list.append(np.array([[0.0, 0.0, z]]))
            nor_list.append(np.array([[0.0, 0.0, np.sign(nz) or 1.0]]))
        else:
            co_list.append(np.column_stack([r * cs, r * sn, np.full(segs, z)]))
            nor_list.append(np.column_stack([nr * cs, nr * sn, np.full(segs, nz)]))
    co = np.vstack(co_list)
    nor = np.vstack(nor_list)

    me_ref = _FakeMesh(co, nor)
    me_opt = _FakeMesh(co, nor)
    _scratch_lines_linear(me_ref, cp.case_scratches)
    scratch_lines(me_opt, cp.case_scratches)

    np.testing.assert_allclose(me_opt.co_mm, me_ref.co_mm, rtol=0.0, atol=1e-15)
    assert np.any(me_opt.co_mm != co)


def test_theta_seam_wrap_around():
    """Verify exact equivalence for scratches crossing both 0/2*pi and +-pi seams."""
    co, nor = _synthetic_cylinder_mesh(z_rings=40, segs=96, r_out=4.5, r_in=3.8, length=16.0, shuffle_seed=7)
    # Add vertices directly on and just below/above the 0 / 2*pi and +-pi seams (resolvable in float32)
    seam_thetas = np.array([0.0, -1e-6, -1e-5, 1e-5, math.pi, -math.pi + 1e-5, math.pi - 1e-5])
    seam_zs = np.linspace(2.0, 14.0, len(seam_thetas))
    seam_cs, seam_sn = np.cos(seam_thetas), np.sin(seam_thetas)
    co_extra = np.column_stack([4.5 * seam_cs, 4.5 * seam_sn, seam_zs])
    nor_extra = np.column_stack([seam_cs, seam_sn, np.zeros_like(seam_cs)])
    co = np.vstack([co, co_extra])
    nor = np.vstack([nor, nor_extra])

    scratches = [
        # Crossing 0 / 2*pi from just below 2*pi
        variation.Scratch(z=4.0, theta=2.0 * math.pi - 0.02, angle=math.pi / 2, length=3.0, width=0.25, depth=0.05, bend=0.15),
        # Crossing 0 / 2*pi from just above 0
        variation.Scratch(z=6.0, theta=0.015, angle=math.pi / 2 - 0.1, length=2.8, width=0.22, depth=0.04, bend=-0.12),
        # Negative theta and > 2*pi theta crossing seams
        variation.Scratch(z=8.0, theta=-0.01, angle=1.2, length=3.2, width=0.2, depth=0.035, bend=0.1),
        variation.Scratch(z=10.0, theta=4.0 * math.pi + 0.01, angle=math.pi / 2, length=2.5, width=0.2, depth=0.04, bend=0.0),
        # Crossing +-pi seam from both sides
        variation.Scratch(z=12.0, theta=math.pi - 0.01, angle=math.pi / 2, length=3.5, width=0.28, depth=0.05, bend=0.2),
        variation.Scratch(z=12.2, theta=-math.pi + 0.01, angle=-math.pi / 2 + 0.2, length=3.0, width=0.24, depth=0.045, bend=-0.15),
    ]

    me_ref = _FakeMesh(co, nor)
    me_opt = _FakeMesh(co, nor)
    _scratch_lines_linear(me_ref, scratches)
    scratch_lines(me_opt, scratches)

    np.testing.assert_allclose(me_opt.co_mm, me_ref.co_mm, rtol=0.0, atol=1e-15)
    assert np.any(me_opt.co_mm != co)


def test_small_and_zero_radius_tapered_tip():
    """Verify full-ring fallback and exact equivalence near tapered bullet tips and r == 0 poles."""
    segs = 64
    th = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    cs, sn = np.cos(th), np.sin(th)
    co_list = []
    nor_list = []
    # Tapered cone from r=4.0 at z=0 down to r=0.05 at z=10, plus a pole vertex at r=0.0
    for r, z in zip(np.linspace(4.0, 0.05, 40), np.linspace(0.0, 10.0, 40)):
        co_list.append(np.column_stack([r * cs, r * sn, np.full(segs, z)]))
        nor_list.append(np.column_stack([cs, sn, np.full(segs, 0.35)]))
    # Add an outer-facing vertex right at r == 0 (e.g. slightly tilted normal so outside > 0.2)
    co_list.append(np.array([[0.0, 0.0, 10.1]]))
    nor_list.append(np.array([[0.5, 0.0, 0.866]]))
    co = np.vstack(co_list)
    nor = np.vstack(nor_list)

    scratches = [
        # Near the very tip where r_min == 0.0 triggers full-ring fallback
        variation.Scratch(z=10.0, theta=0.5, angle=math.pi / 2, length=2.0, width=0.25, depth=0.04, bend=0.1),
        # On the narrow taper where dt_reach / r_min >= pi triggers full-ring fallback
        variation.Scratch(z=9.2, theta=2.1, angle=1.3, length=3.0, width=0.3, depth=0.05, bend=-0.15),
        # Mid-taper where r_min varies across the z_bin
        variation.Scratch(z=5.0, theta=-1.0, angle=0.6, length=2.5, width=0.2, depth=0.03, bend=0.08),
    ]

    me_ref = _FakeMesh(co, nor)
    me_opt = _FakeMesh(co, nor)
    _scratch_lines_linear(me_ref, scratches)
    scratch_lines(me_opt, scratches)

    np.testing.assert_allclose(me_opt.co_mm, me_ref.co_mm, rtol=0.0, atol=1e-15)
    assert np.any(me_opt.co_mm != co)


def test_dense_overlapping_scratches_and_nonpositive_params():
    """Verify exact np.maximum non-stacking semantics on dense overlapping scratches and skipped invalid scratches."""
    co, nor = _synthetic_cylinder_mesh(z_rings=60, segs=72, r_out=5.0, r_in=4.0, length=18.0, shuffle_seed=99)
    rng = np.random.default_rng(12345)
    scratches = [
        variation.Scratch(
            z=float(rng.uniform(4.0, 14.0)),
            theta=float(rng.uniform(-math.pi, 3.0 * math.pi)),
            angle=float(rng.uniform(0.0, math.pi)),
            length=float(rng.uniform(0.5, 4.0)),
            width=float(rng.uniform(0.1, 0.35)),
            depth=float(rng.uniform(0.01, 0.06)),
            bend=float(rng.uniform(-0.3, 0.3)),
        )
        for _ in range(250)
    ]
    # Add non-positive length, width, and depth scratches (must be skipped cleanly)
    extra_skipped = [
        variation.Scratch(z=9.0, theta=0.0, angle=0.0, length=0.0, width=0.2, depth=0.05, bend=0.1),
        variation.Scratch(z=9.0, theta=0.0, angle=0.0, length=-1.0, width=0.2, depth=0.05, bend=0.1),
        variation.Scratch(z=9.0, theta=0.0, angle=0.0, length=2.0, width=0.0, depth=0.05, bend=0.1),
        variation.Scratch(z=9.0, theta=0.0, angle=0.0, length=2.0, width=-0.2, depth=0.05, bend=0.1),
        variation.Scratch(z=9.0, theta=0.0, angle=0.0, length=2.0, width=0.2, depth=0.0, bend=0.1),
        variation.Scratch(z=9.0, theta=0.0, angle=0.0, length=2.0, width=0.2, depth=-0.05, bend=0.1),
    ]

    me_ref = _FakeMesh(co, nor)
    me_opt = _FakeMesh(co, nor)
    _scratch_lines_linear(me_ref, scratches)
    scratch_lines(me_opt, scratches + extra_skipped)

    np.testing.assert_allclose(me_opt.co_mm, me_ref.co_mm, rtol=0.0, atol=1e-15)
    assert np.any(me_opt.co_mm != co)


def test_single_z_planar_ring():
    """Verify z_span == 0 edge case (all outer vertices at the same z)."""
    segs = 64
    th = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    cs, sn = np.cos(th), np.sin(th)
    co = np.column_stack([5.0 * cs, 5.0 * sn, np.full(segs, 7.5)])
    nor = np.column_stack([cs, sn, np.zeros(segs)])
    scratches = [
        variation.Scratch(z=7.5, theta=0.0, angle=math.pi / 2, length=3.0, width=0.25, depth=0.04, bend=0.1),
        variation.Scratch(z=7.5, theta=math.pi, angle=0.3, length=2.0, width=0.2, depth=0.03, bend=-0.05),
        variation.Scratch(z=20.0, theta=0.0, angle=0.0, length=1.0, width=0.2, depth=0.03, bend=0.0),
    ]

    me_ref = _FakeMesh(co, nor)
    me_opt = _FakeMesh(co, nor)
    _scratch_lines_linear(me_ref, scratches)
    scratch_lines(me_opt, scratches)

    np.testing.assert_allclose(me_opt.co_mm, me_ref.co_mm, rtol=0.0, atol=1e-15)
    assert np.any(me_opt.co_mm != co)


if __name__ == "__main__":
    test_indexed_matches_linear_on_synthetic_overlapping_scratches()
    test_edge_cases_empty_and_zero_outer_and_nonpositive_reach()
    test_boundary_z_equals_reach()
    test_indexed_matches_linear_on_realized_308_fired_case()
    test_theta_seam_wrap_around()
    test_small_and_zero_radius_tapered_tip()
    test_dense_overlapping_scratches_and_nonpositive_params()
    test_single_z_planar_ring()
    print("all passed")
