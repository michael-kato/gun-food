"""Unit tests and benchmarks for vectorized edge_attr and vertex buffer reuse.

Runs without Blender under pytest, or directly: ``python tests/test_edge_attr.py``.
"""

from __future__ import annotations

import importlib
import math
import sys
import time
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
bullet_cavity = mesh_mod.bullet_cavity
case_cavity = mesh_mod.case_cavity
edge_attr = mesh_mod.edge_attr
primer_attrs = mesh_mod.primer_attrs


class _FakeVertices:
    def __init__(self, co_m: np.ndarray):
        self._co = np.asarray(co_m, dtype=np.float32).reshape(-1, 3).copy()
        self.get_calls = 0

    def __len__(self) -> int:
        return len(self._co)

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        assert attr == "co"
        self.get_calls += 1
        out[:] = self._co.ravel()


class _FakeNormals:
    def __init__(self, nor: np.ndarray):
        self._nor = np.asarray(nor, dtype=np.float32).reshape(-1, 3).copy()
        self.get_calls = 0

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        assert attr == "vector"
        self.get_calls += 1
        out[:] = self._nor.ravel()


class _FakeEdges:
    def __init__(self, ev: np.ndarray):
        self._ev = np.asarray(ev, dtype=np.int32).reshape(-1, 2).copy()
        self.get_calls = 0

    def __len__(self) -> int:
        return len(self._ev)

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        assert attr == "vertices"
        self.get_calls += 1
        out[:] = self._ev.ravel()


class _FakeAttrData:
    def __init__(self, n: int):
        self.values = np.zeros(n, dtype=np.float32)

    def foreach_set(self, attr: str, values: np.ndarray) -> None:
        assert attr == "value"
        self.values = np.asarray(values, dtype=np.float32).copy()


class _FakeAttr:
    def __init__(self, name: str, data_type: str, domain: str, n: int):
        self.name = name
        self.data_type = data_type
        self.domain = domain
        self.data = _FakeAttrData(n)


class _FakeAttributes:
    def __init__(self, n_verts: int):
        self._n_verts = n_verts
        self._store: dict[str, _FakeAttr] = {}

    def get(self, name: str) -> _FakeAttr | None:
        return self._store.get(name)

    def new(self, name: str, data_type: str, domain: str) -> _FakeAttr:
        attr = _FakeAttr(name, data_type, domain, self._n_verts)
        self._store[name] = attr
        return attr


class _FakeMesh:
    def __init__(self, co_m: np.ndarray, nor: np.ndarray, ev: np.ndarray):
        self.vertices = _FakeVertices(co_m)
        self.vertex_normals = _FakeNormals(nor)
        self.edges = _FakeEdges(ev)
        self.attributes = _FakeAttributes(len(self.vertices))

    def attr_values(self, name: str) -> np.ndarray:
        attr = self.attributes.get(name)
        assert attr is not None, f"attribute {name!r} was not written"
        return attr.data.values


def _edge_attr_baseline(me: _FakeMesh, lo: float = 0.08, hi: float = 0.30) -> None:
    """Reference pre-optimization edge_attr implementation."""
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    nor = np.empty(n * 3)
    me.vertex_normals.foreach_get("vector", nor)
    nor = nor.reshape(-1, 3)
    ev = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)
    d = co[ev[:, 1]] - co[ev[:, 0]]
    ln = np.linalg.norm(d, axis=1)
    u = d / np.maximum(ln, 1e-12)[:, None]
    ok = ln > 1e-12
    conv = np.zeros(n)
    np.maximum.at(conv, ev[:, 0], np.where(ok, -(nor[ev[:, 0]] * u).sum(1), 0.0))
    np.maximum.at(conv, ev[:, 1], np.where(ok, (nor[ev[:, 1]] * u).sum(1), 0.0))
    e = np.clip((conv - lo) / (hi - lo), 0.0, 1.0)
    acc, cnt = e.copy(), np.ones(n)
    np.add.at(acc, ev[:, 0], e[ev[:, 1]])
    np.add.at(acc, ev[:, 1], e[ev[:, 0]])
    np.add.at(cnt, ev[:, 0], 1.0)
    np.add.at(cnt, ev[:, 1], 1.0)
    mesh_mod._store(me, np.maximum(e, acc / cnt), "edge")


def _build_lathe_mesh(prof, segs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build meter-space (co, nor, edges) for a revolved profile."""
    pts = np.asarray([(r, z) for r, z, _ in prof], dtype=np.float64)
    nxt = np.roll(pts, -1, axis=0)
    prv = np.roll(pts, 1, axis=0)
    tang = nxt - prv
    n_rz = np.column_stack([tang[:, 1], -tang[:, 0]])
    n_rz /= np.maximum(np.linalg.norm(n_rz, axis=1, keepdims=True), 1e-12)

    th = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    cs, sn = np.cos(th), np.sin(th)
    s_idx = np.arange(segs, dtype=np.int64)
    s_nxt = (s_idx + 1) % segs

    co_parts = []
    nor_parts = []
    rings: list[np.ndarray] = []
    cursor = 0
    for (r, z), (nr, nz) in zip(pts, n_rz):
        if r < 1e-6:
            co_parts.append(np.array([[0.0, 0.0, z * MM]]))
            nor_parts.append(np.array([[0.0, 0.0, 1.0 if nz >= 0 else -1.0]]))
            rings.append(np.array([cursor], dtype=np.int64))
            cursor += 1
        else:
            co_parts.append(np.column_stack([r * cs * MM, r * sn * MM, np.full(segs, z * MM)]))
            nor_parts.append(np.column_stack([nr * cs, nr * sn, np.full(segs, nz)]))
            rings.append(cursor + s_idx)
            cursor += segs

    edge_parts = []
    for ring in rings:
        if len(ring) > 1:
            edge_parts.append(np.column_stack([ring, ring[s_nxt]]))
    for i in range(len(rings)):
        a, b = rings[i], rings[(i + 1) % len(rings)]
        if len(a) == len(b):
            edge_parts.append(np.column_stack([a, b]))
        elif len(a) == 1:
            edge_parts.append(np.column_stack([np.full(len(b), a[0], dtype=np.int64), b]))
        else:
            edge_parts.append(np.column_stack([a, np.full(len(a), b[0], dtype=np.int64)]))

    return np.vstack(co_parts), np.vstack(nor_parts), np.vstack(edge_parts)


def _build_fixed_edge_lathe(target_edges: int = 215_552, segs: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a closed cylindrical/stepped lathe mesh with an exact edge count (default 215,552)."""
    assert target_edges % (2 * segs) == 0
    n_rings = target_edges // (2 * segs)
    zs = np.linspace(0.0, 51.0, n_rings)
    # Alternate smooth body, sharp convex shoulders, and concave grooves
    radii = np.full(n_rings, 5.9, dtype=np.float64)
    radii[: n_rings // 10] = 6.0
    radii[n_rings // 10 : n_rings // 8] = 5.1
    radii[3 * n_rings // 4 :] = 4.3
    prof = [(float(r), float(z), False) for r, z in zip(radii, zs)]
    return _build_lathe_mesh(prof, segs)


def test_synthetic_convex_concave_smooth_and_isolated():
    """Verify exact float32 parity on convex, concave, smooth, and isolated vertices."""
    # Vertices in meters:
    # 0-1-2: convex corner at 1 (normal +z, neighbours drop in -z)
    # 3-4-5: concave corner at 4 (normal +z, neighbours rise in +z)
    # 6-7-8: smooth flat strip (normal +z, coplanar)
    # 9: isolated vertex (no edges)
    co = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.005, 0.0, 0.004],
            [0.010, 0.0, 0.0],
            [0.020, 0.0, 0.004],
            [0.025, 0.0, 0.0],
            [0.030, 0.0, 0.004],
            [0.040, 0.0, 0.0],
            [0.045, 0.0, 0.0],
            [0.050, 0.0, 0.0],
            [0.060, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    nor = np.tile(np.array([0.0, 0.0, 1.0]), (len(co), 1))
    # Align normals of 3 and 5 perpendicular to the valley walls so 3-4-5 has no convex corners
    w34 = np.array([0.004, 0.0, 0.005])
    w34 /= np.linalg.norm(w34)
    w54 = np.array([-0.004, 0.0, 0.005])
    w54 /= np.linalg.norm(w54)
    nor[3] = w34
    nor[5] = w54
    ev = np.array([[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8]], dtype=np.int64)

    me_ref = _FakeMesh(co, nor, ev)
    me_opt = _FakeMesh(co, nor, ev)
    me_reuse = _FakeMesh(co, nor, ev)

    _edge_attr_baseline(me_ref)
    edge_attr(me_opt)
    edge_attr(
        me_reuse,
        co=me_reuse.vertices._co.astype(np.float64),
        nor=me_reuse.vertex_normals._nor.astype(np.float64),
    )

    ref = me_ref.attr_values("edge")
    np.testing.assert_array_equal(me_opt.attr_values("edge"), ref)
    np.testing.assert_array_equal(me_reuse.attr_values("edge"), ref)

    # Convex peak and its one-ring neighbours should be lit; concave, smooth, isolated stay 0
    assert ref[1] == 1.0
    assert ref[0] > 0.0 and ref[2] > 0.0
    assert np.all(ref[3:] == 0.0)
    assert me_reuse.vertices.get_calls == 0
    assert me_reuse.vertex_normals.get_calls == 0


def test_negative_lo_matches_baseline():
    """Verify max(lo, 0.0) filtering matches baseline when lo <= 0."""
    rng = np.random.default_rng(7)
    n = 128
    co = rng.normal(scale=0.01, size=(n, 3))
    nor = rng.normal(size=(n, 3))
    nor /= np.linalg.norm(nor, axis=1, keepdims=True)
    ev = np.column_stack([rng.integers(0, n, size=300), rng.integers(0, n, size=300)])

    for lo, hi in [(-0.15, 0.30), (-0.01, 0.25), (0.0, 0.30), (0.08, 0.30)]:
        me_ref = _FakeMesh(co, nor, ev)
        me_opt = _FakeMesh(co, nor, ev)
        _edge_attr_baseline(me_ref, lo=lo, hi=hi)
        edge_attr(me_opt, lo=lo, hi=hi)
        np.testing.assert_array_equal(me_opt.attr_values("edge"), me_ref.attr_values("edge"))


def test_empty_and_zero_edge_meshes():
    """Empty (0 vertices) and zero-edge meshes must match baseline without errors."""
    # Empty mesh
    me_empty_ref = _FakeMesh(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2), dtype=np.int64))
    me_empty_opt = _FakeMesh(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2), dtype=np.int64))
    _edge_attr_baseline(me_empty_ref)
    edge_attr(me_empty_opt)
    np.testing.assert_array_equal(me_empty_opt.attr_values("edge"), me_empty_ref.attr_values("edge"))
    assert len(me_empty_opt.attr_values("edge")) == 0

    # Zero-edge mesh with vertices
    co = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.0, 0.001, 0.0]])
    nor = np.tile(np.array([0.0, 0.0, 1.0]), (3, 1))
    ev = np.zeros((0, 2), dtype=np.int64)
    me_ze_ref = _FakeMesh(co, nor, ev)
    me_ze_opt = _FakeMesh(co, nor, ev)
    _edge_attr_baseline(me_ze_ref)
    edge_attr(me_ze_opt, co=co, nor=nor)
    np.testing.assert_array_equal(me_ze_opt.attr_values("edge"), me_ze_ref.attr_values("edge"))


def test_degenerate_edges_threshold_in_meters():
    """Edges with meter-space length <= 1e-12 must be ignored, matching baseline."""
    co = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],  # zero-length edge (0, 1)
            [0.0, 0.0, -5e-13],  # sub-threshold edge (0, 2)
            [0.0, 0.0, -2e-12],  # just above 1e-12 m threshold (0, 3)
            [0.001, 0.0, -0.001],  # normal convex edge (0, 4)
        ],
        dtype=np.float64,
    )
    nor = np.tile(np.array([0.0, 0.0, 1.0]), (len(co), 1))
    ev = np.array([[0, 1], [0, 2], [0, 3], [0, 4]], dtype=np.int64)

    me_ref = _FakeMesh(co, nor, ev)
    me_opt = _FakeMesh(co, nor, ev)
    _edge_attr_baseline(me_ref)
    edge_attr(me_opt, co=co, nor=nor)
    np.testing.assert_array_equal(me_opt.attr_values("edge"), me_ref.attr_values("edge"))


def test_full_scale_308_case_parity_and_single_foreach_get():
    """Verify float32 parity and single foreach_get read on a realized 308 case mesh."""
    cart = next(c for c in specs.load_all() if c.key == "308")
    cp = variation.realize(cart, variation.copy_seed(1, "308", "loaded", 4), "loaded")
    prof = profiles.refine(profiles.case_profile(cp.case, cp.crimp), mesh_mod.FINE_STEP, outside_only=True)
    segs = max(
        mesh_mod.CASE_SEGMENTS,
        8 * math.ceil(2 * math.pi * max(cp.case.rim_dia, cp.case.base_dia) / 2 / mesh_mod.FINE_STEP / 8),
    )
    co, nor, ev = _build_lathe_mesh(prof, segs)

    me_ref = _FakeMesh(co, nor, ev)
    me_opt = _FakeMesh(co, nor, ev)

    _edge_attr_baseline(me_ref)
    co_buf, nor_buf = case_cavity(me_opt, cp.case, None)
    edge_attr(me_opt, co=co_buf, nor=nor_buf)

    np.testing.assert_array_equal(me_opt.attr_values("edge"), me_ref.attr_values("edge"))
    assert me_opt.vertices.get_calls == 1
    assert me_opt.vertex_normals.get_calls == 1
    assert me_opt.edges.get_calls == 1


def test_bullet_and_primer_buffer_reuse():
    """Verify bullet_cavity and primer_attrs return meter-space (co, nor) and avoid duplicate reads."""
    cart = next(c for c in specs.load_all() if c.key == "308")
    cp = variation.realize(cart, variation.copy_seed(1, "308", "loaded", 1), "loaded")

    # Bullet mesh
    b_prof = profiles.refine(profiles.bullet_profile(cp.bullet), mesh_mod.FINE_STEP, outside_only=True)
    b_co, b_nor, b_ev = _build_lathe_mesh(b_prof, mesh_mod.BULLET_SEGMENTS)
    b_ref = _FakeMesh(b_co, b_nor, b_ev)
    b_opt = _FakeMesh(b_co, b_nor, b_ev)
    _edge_attr_baseline(b_ref)
    co_buf, nor_buf = bullet_cavity(b_opt, cp.bullet)
    edge_attr(b_opt, co=co_buf, nor=nor_buf)
    np.testing.assert_array_equal(b_opt.attr_values("edge"), b_ref.attr_values("edge"))
    assert b_opt.vertices.get_calls == 1
    assert b_opt.vertex_normals.get_calls == 1

    # Primer mesh
    p_prof = profiles.primer_profile(cart.case)
    p_co, p_nor, p_ev = _build_lathe_mesh(p_prof, mesh_mod.PRIMER_SEGMENTS)
    p_ref = _FakeMesh(p_co, p_nor, p_ev)
    p_opt = _FakeMesh(p_co, p_nor, p_ev)
    _edge_attr_baseline(p_ref)
    co_buf, nor_buf = primer_attrs(p_opt, cart.case)
    edge_attr(p_opt, co=co_buf, nor=nor_buf)
    np.testing.assert_array_equal(p_opt.attr_values("edge"), p_ref.attr_values("edge"))
    assert p_opt.vertices.get_calls == 1
    assert p_opt.vertex_normals.get_calls == 1


def benchmark_215552_edge_mesh(repeats: int = 5) -> dict[str, float]:
    """Benchmark baseline vs optimized edge_attr on a 215,552-edge lathe mesh."""
    co, nor, ev = _build_fixed_edge_lathe(215_552, segs=256)
    assert len(ev) == 215_552
    me_ref = _FakeMesh(co, nor, ev)
    me_opt = _FakeMesh(co, nor, ev)

    # Warmup and parity check
    _edge_attr_baseline(me_ref)
    co_reuse = me_opt.vertices._co.astype(np.float64)
    nor_reuse = me_opt.vertex_normals._nor.astype(np.float64)
    edge_attr(me_opt, co=co_reuse, nor=nor_reuse)
    np.testing.assert_array_equal(me_opt.attr_values("edge"), me_ref.attr_values("edge"))

    t_base = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _edge_attr_baseline(me_ref)
        t_base.append(time.perf_counter() - t0)

    t_opt = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        edge_attr(me_opt, co=co_reuse, nor=nor_reuse)
        t_opt.append(time.perf_counter() - t0)

    t_opt_standalone = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        edge_attr(me_opt)
        t_opt_standalone.append(time.perf_counter() - t0)

    base_ms = min(t_base) * 1000.0
    opt_ms = min(t_opt) * 1000.0
    standalone_ms = min(t_opt_standalone) * 1000.0
    return {
        "edges": float(len(ev)),
        "vertices": float(len(co)),
        "baseline_ms": base_ms,
        "optimized_reuse_ms": opt_ms,
        "optimized_standalone_ms": standalone_ms,
        "speedup_reuse": base_ms / opt_ms,
        "speedup_standalone": base_ms / standalone_ms,
    }


if __name__ == "__main__":
    test_synthetic_convex_concave_smooth_and_isolated()
    test_negative_lo_matches_baseline()
    test_empty_and_zero_edge_meshes()
    test_degenerate_edges_threshold_in_meters()
    test_full_scale_308_case_parity_and_single_foreach_get()
    test_bullet_and_primer_buffer_reuse()
    stats = benchmark_215552_edge_mesh()
    print(
        f"215,552-edge benchmark ({int(stats['vertices'])} verts, {int(stats['edges'])} edges): "
        f"baseline={stats['baseline_ms']:.2f} ms, "
        f"optimized(reuse)={stats['optimized_reuse_ms']:.2f} ms ({stats['speedup_reuse']:.2f}x), "
        f"optimized(standalone)={stats['optimized_standalone_ms']:.2f} ms ({stats['speedup_standalone']:.2f}x)"
    )
    print("all passed")
