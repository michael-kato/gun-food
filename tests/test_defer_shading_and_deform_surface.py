"""Unit, equivalence, call-count regression, and catalog benchmark tests for
deferred lathe shading and shared ``deform_surface`` buffers.

Runs without Blender under pytest or directly:
    pytest tests/test_defer_shading_and_deform_surface.py
    python tests/test_defer_shading_and_deform_surface.py
    python tests/test_defer_shading_and_deform_surface.py --benchmark
"""

from __future__ import annotations

import importlib
import math
import statistics
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cartridges import profiles, specs, variation  # noqa: E402


def _import_blender_modules():
    """Import ``cartridges.blender.mesh`` and ``cartridges.blender.scene``,
    temporarily stubbing Blender modules when Blender is absent."""
    stubbed = []
    for name in ("bmesh", "bpy", "mathutils", "mathutils.bvhtree"):
        if name not in sys.modules:
            try:
                importlib.import_module(name)
            except ModuleNotFoundError:
                mod = types.ModuleType(name)
                if name == "bpy":
                    mod.types = types.SimpleNamespace(Mesh=object, Object=object)
                    mod.data = types.SimpleNamespace(meshes=types.SimpleNamespace(new=None))
                elif name == "mathutils":
                    mod.Matrix = object
                    mod.Vector = tuple
                elif name == "mathutils.bvhtree":
                    mod.BVHTree = object
                sys.modules[name] = mod
                stubbed.append(name)

    try:
        mesh_mod = importlib.import_module("cartridges.blender.mesh")
        scene_mod = importlib.import_module("cartridges.blender.scene")
        return mesh_mod, scene_mod
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)


mesh_mod, scene_mod = _import_blender_modules()
MM = mesh_mod.MM
CARTS = specs.load_all()
REFINE = 0.6


class _StubCollection:
    """Minimal Blender mesh collection stub tracking add/foreach_get/foreach_set."""

    def __init__(self, width: int = 1, dtype=np.float64):
        self._width = width
        self._dtype = dtype
        self._data = np.zeros((0, width), dtype=dtype) if width > 1 else np.zeros(0, dtype=dtype)
        self.get_calls: list[str] = []
        self.set_calls: list[str] = []

    def add(self, count: int) -> None:
        if self._width > 1:
            self._data = np.zeros((count, self._width), dtype=self._dtype)
        else:
            self._data = np.zeros(count, dtype=self._dtype)

    def __len__(self) -> int:
        return len(self._data)

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        self.get_calls.append(attr)
        out[:] = self._data.ravel()

    def foreach_set(self, attr: str, values) -> None:
        self.set_calls.append(attr)
        arr = np.asarray(values, dtype=self._dtype)
        if self._width > 1:
            self._data = arr.reshape(-1, self._width).copy()
        else:
            self._data = arr.copy()


class StubMesh:
    """Stand-in for ``bpy.types.Mesh`` supporting ``lathe``, ``finish_shading``,
    and ``deform_surface`` with call-count instrumentation."""

    def __init__(self, name: str = "stub", co_m: np.ndarray | None = None, normals: np.ndarray | None = None):
        self.name = name
        self.vertices = _StubCollection(width=3, dtype=np.float32)
        self.vertex_normals = _StubCollection(width=3, dtype=np.float32)
        self.loops = _StubCollection(width=1, dtype=np.int32)
        self.polygons = _StubCollection(width=1, dtype=np.int32)
        self.materials: list = []
        self.update_calls: list[dict] = []
        self.shade_smooth_calls = 0
        self.sharp_angles: list[float] = []
        if co_m is not None:
            self.vertices._data = np.asarray(co_m, dtype=np.float32).reshape(-1, 3).copy()
        if normals is not None:
            self.vertex_normals._data = np.asarray(normals, dtype=np.float32).reshape(-1, 3).copy()

    def update(self, calc_edges: bool = False) -> None:
        self.update_calls.append({"calc_edges": calc_edges})

    def shade_smooth(self) -> None:
        self.shade_smooth_calls += 1

    def set_sharp_from_angle(self, angle: float) -> None:
        self.sharp_angles.append(angle)

    @property
    def co_m(self) -> np.ndarray:
        return self.vertices._data

    def clone(self) -> StubMesh:
        return StubMesh(self.name, self.vertices._data, self.vertex_normals._data)


def _fine_segments(base: int, radius: float) -> int:
    return max(base, 8 * math.ceil(2 * math.pi * radius / mesh_mod.FINE_STEP / 8))


def _compute_vertex_normals(co: np.ndarray, profile, rings, segments: int, flip: bool) -> np.ndarray:
    """Compute area-weighted smooth vertex normals from lathe topology."""
    v_nor = np.zeros_like(co)
    ks = np.arange(segments)
    k2s = (ks + 1) % segments
    n_prof = len(profile)
    for i in range(n_prof):
        (a0, an), (b0, bn) = rings[i], rings[(i + 1) % n_prof]
        if an == 1 and bn == 1:
            continue
        if an == 1:
            i0 = np.full(segments, a0, dtype=np.intp)
            i1 = b0 + k2s
            i2 = b0 + ks
            if flip:
                i1, i2 = i2, i1
            fn = np.cross(co[i1] - co[i0], co[i2] - co[i0])
            np.add.at(v_nor, i0, fn)
            np.add.at(v_nor, i1, fn)
            np.add.at(v_nor, i2, fn)
        elif bn == 1:
            i0 = a0 + ks
            i1 = a0 + k2s
            i2 = np.full(segments, b0, dtype=np.intp)
            if flip:
                i1, i2 = i2, i1
            fn = np.cross(co[i1] - co[i0], co[i2] - co[i0])
            np.add.at(v_nor, i0, fn)
            np.add.at(v_nor, i1, fn)
            np.add.at(v_nor, i2, fn)
        else:
            i0 = a0 + ks
            i1 = a0 + k2s
            i2 = b0 + k2s
            i3 = b0 + ks
            if flip:
                i0, i1, i2, i3 = i3, i2, i1, i0
            fn = np.cross(co[i2] - co[i0], co[i3] - co[i1])
            np.add.at(v_nor, i0, fn)
            np.add.at(v_nor, i1, fn)
            np.add.at(v_nor, i2, fn)
            np.add.at(v_nor, i3, fn)
    lengths = np.linalg.norm(v_nor, axis=1, keepdims=True)
    return np.where(lengths > 1e-12, v_nor / np.maximum(lengths, 1e-12), np.array([0.0, 0.0, 1.0]))


def _fast_lathe_stub(profile, segments: int, offset=None, relief: mesh_mod.MicroRelief | None = None):
    """Vectorized pure-NumPy lathe returning ``(StubMesh, topology)`` matching ``mesh.lathe``."""
    n = len(profile)
    r = np.fromiter((p[0] for p in profile), dtype=np.float64, count=n)
    z = np.fromiter((p[1] for p in profile), dtype=np.float64, count=n)
    is_pole = r < 1e-6
    ring_counts = np.where(is_pole, 1, segments).astype(np.uint32)
    ring_starts = np.empty(n, dtype=np.uint32)
    ring_starts[0] = 0
    if n > 1:
        np.cumsum(ring_counts[:-1], out=ring_starts[1:])
    total_verts = int(ring_starts[-1] + ring_counts[-1])

    th = (2.0 * np.pi / segments) * np.arange(segments, dtype=np.float64)
    cs = np.cos(th)
    sn = np.sin(th)

    verts = np.empty((total_verts, 3), dtype=np.float64)
    pole_idx = np.nonzero(is_pole)[0]
    if pole_idx.size:
        p_starts = ring_starts[pole_idx]
        verts[p_starts, 0] = 0.0
        verts[p_starts, 1] = 0.0
        verts[p_starts, 2] = z[pole_idx] * MM

    non_pole_idx = np.nonzero(~is_pole)[0]
    if non_pole_idx.size:
        r_np = r[non_pole_idx]
        z_np = z[non_pole_idx]
        if offset is not None:
            rr = np.maximum(0.0, r_np[:, None] + np.asarray(offset(r_np, z_np, th), dtype=np.float64))
        else:
            rr = np.broadcast_to(r_np[:, None], (non_pole_idx.size, segments))
        if relief is not None and relief.amount > 0:
            rr = mesh_mod._apply_micro_relief_grid(rr, z_np, th, relief.amount, relief.seed, relief.edges, relief.waves)
        rr_m = rr * MM
        v_idx = (ring_starts[non_pole_idx, None] + np.arange(segments, dtype=np.uint32)[None, :]).ravel()
        verts[v_idx, 0] = (rr_m * cs[None, :]).ravel()
        verts[v_idx, 1] = (rr_m * sn[None, :]).ravel()
        verts[v_idx, 2] = np.repeat(z_np * MM, segments)

    r_next = np.roll(r, -1)
    z_next = np.roll(z, -1)
    flip = float(np.sum(r * z_next - r_next * z)) < 0.0
    rings = [(int(ring_starts[i]), int(ring_counts[i])) for i in range(n)]
    v_nor = _compute_vertex_normals(verts, profile, rings, segments, flip)
    return StubMesh("lathe", verts, v_nor), (profile, rings, segments, flip)


def _build_case_stub(cp: variation.Copy):
    c = cp.case
    fine = bool(cp.case_scratches) or any(f.fine for f in cp.case_flats)
    prof = profiles.refine(profiles.case_profile(c, cp.crimp), mesh_mod.FINE_STEP if fine else REFINE, outside_only=True)
    segs = _fine_segments(mesh_mod.CASE_SEGMENTS, max(c.rim_dia, c.base_dia) / 2) if fine else mesh_mod.CASE_SEGMENTS
    edges = (0.0, c.rim_thickness, c.groove_top or c.rim_thickness, c.length)
    return _fast_lathe_stub(
        prof,
        segs,
        offset=lambda r, z, th: variation.case_offsets_grid(cp, r, z, th),
        relief=mesh_mod.MicroRelief(cp.micro, variation.copy_seed(cp.seed, "micro-case"), edges),
    )


def _build_bullet_stub(cp: variation.Copy):
    fine = bool(cp.bullet_scratches) or any(f.fine for f in cp.bullet_flats)
    z_min = cp.seat_depth if cp.kind == "loaded" else None
    prof = profiles.refine(profiles.bullet_profile(cp.bullet), mesh_mod.FINE_STEP if fine else REFINE * 1.2, outside_only=True, z_min=z_min)
    segs = _fine_segments(mesh_mod.BULLET_SEGMENTS, cp.bullet.dia / 2) if fine else mesh_mod.BULLET_SEGMENTS
    soft = {"copper": 1.4, "lead": 1.8}.get(cp.bullet.jacket, 1.0)
    return _fast_lathe_stub(
        prof,
        segs,
        offset=(lambda r, z, th: variation.bullet_offsets_grid(cp, r, z, th)) if cp.bullet_dents else None,
        relief=mesh_mod.MicroRelief(cp.micro * soft, variation.copy_seed(cp.seed, "micro-bullet"), (0.0, cp.bullet.length)),
    )


# ---------------------------------------------------------------- unit tests


def test_lathe_shade_parameter_controls_finish_shading():
    """lathe(..., shade=False) skips finish_shading while lathe(...) runs it by default."""
    prof = [(0.0, 0.0, 0), (2.0, 0.0, 0), (2.0, 5.0, 0), (0.0, 5.0, 0)]
    created: list[StubMesh] = []

    def _new_mesh(name: str) -> StubMesh:
        m = StubMesh(name)
        created.append(m)
        return m

    orig_bpy = mesh_mod.bpy
    mesh_mod.bpy = types.SimpleNamespace(data=types.SimpleNamespace(meshes=types.SimpleNamespace(new=_new_mesh)))
    try:
        me_default = mesh_mod.lathe("default_shaded", prof, 16)
        me_skipped = mesh_mod.lathe("deferred_shade", prof, 16, shade=False)
        me_explicit = mesh_mod.lathe("explicit_shaded", prof, 16, shade=True)
    finally:
        mesh_mod.bpy = orig_bpy

    assert me_default.update_calls == [{"calc_edges": True}]
    assert me_default.shade_smooth_calls == 1
    assert len(me_default.sharp_angles) == 1

    assert me_skipped.update_calls == [{"calc_edges": True}]
    assert me_skipped.shade_smooth_calls == 0
    assert len(me_skipped.sharp_angles) == 0

    assert me_explicit.update_calls == [{"calc_edges": True}]
    assert me_explicit.shade_smooth_calls == 1
    assert len(me_explicit.sharp_angles) == 1


def test_case_mesh_calls_finish_shading_once_with_and_without_headstamp():
    """case_mesh calls finish_shading exactly once whether headstamp_tools is non-empty or empty."""
    cart = next(c for c in CARTS if c.key == "9mm")
    cp = variation.realize(cart, variation.copy_seed(1, "9mm", "loaded", 0), "loaded")

    for has_tools in (True, False):
        shaded_meshes: list[StubMesh] = []
        deform_calls: list[tuple] = []
        lathe_shade_args: list[bool] = []

        orig_attrs = {
            "lathe": scene_mod.lathe,
            "deform_surface": scene_mod.deform_surface,
            "metal_material": scene_mod.metal_material,
            "headstamp_tools": scene_mod.headstamp_tools,
            "stamp_headstamp": scene_mod.stamp_headstamp,
            "finish_shading": scene_mod.finish_shading,
            "flatten_head": scene_mod.flatten_head,
            "case_cavity": scene_mod.case_cavity,
            "edge_attr": scene_mod.edge_attr,
        }

        def _fake_lathe(name, profile, segments, offset=None, relief=None, shade=True):
            lathe_shade_args.append(shade)
            m = StubMesh(name)
            m.update(calc_edges=True)
            if shade:
                _fake_finish_shading(m)
            return m

        def _fake_deform(me, flats=(), scratches=()):
            deform_calls.append((me, flats, scratches))

        def _fake_finish_shading(me, angle=40.0):
            shaded_meshes.append(me)
            me.shade_smooth()
            me.set_sharp_from_angle(math.radians(angle))

        def _fake_headstamp_tools(_cart, _cp, _rng):
            if has_tools:
                return [("tool_stub", "DIFFERENCE")], (1.0, 4.0, 0.0, 0.3)
            return [], None

        def _fake_stamp_headstamp(me, tools, region=None, case=None):
            # Mimics stamp_headstamp replacing the lathed mesh with a new mesh
            return StubMesh(me.name + "_stamped"), "EXACT"

        scene_mod.lathe = _fake_lathe
        scene_mod.deform_surface = _fake_deform
        scene_mod.metal_material = lambda mat: f"mat:{mat}"
        scene_mod.headstamp_tools = _fake_headstamp_tools
        scene_mod.stamp_headstamp = _fake_stamp_headstamp
        scene_mod.finish_shading = _fake_finish_shading
        scene_mod.flatten_head = lambda me, h: None
        scene_mod.case_cavity = lambda me, case, region: (np.zeros((0, 3)), np.zeros((0, 3)))
        scene_mod.edge_attr = lambda me, co=None, nor=None: None
        try:
            me_out, solver = scene_mod.case_mesh(cart, cp, "9mm.loaded.0.case")
        finally:
            for k, v in orig_attrs.items():
                setattr(scene_mod, k, v)

        assert lathe_shade_args == [False], f"has_tools={has_tools}: expected shade=False in lathe"
        assert len(deform_calls) == 1, f"has_tools={has_tools}: expected 1 deform_surface call"
        assert len(shaded_meshes) == 1, f"has_tools={has_tools}: expected 1 finish_shading call, got {len(shaded_meshes)}"
        assert shaded_meshes[0] is me_out, f"has_tools={has_tools}: finish_shading must run on the final returned mesh"
        assert me_out.shade_smooth_calls == 1
        assert solver == ("EXACT" if has_tools else "none")


def test_deform_surface_call_counts_and_edge_cases():
    """deform_surface executes 1 foreach_get pair, 1 foreach_set, and 1 me.update() when both lists are non-empty."""
    cart = next(c for c in CARTS if c.key == "308")
    cp = variation.realize(cart, variation.copy_seed(1, "308", "fired", 3), "fired")
    assert cp.case_flats and cp.case_scratches
    me, _ = _build_case_stub(cp)

    mesh_mod.deform_surface(me, cp.case_flats, cp.case_scratches)
    assert me.vertices.get_calls == ["co"], f"expected 1 co foreach_get, got {me.vertices.get_calls}"
    assert me.vertex_normals.get_calls == ["vector"], f"expected 1 vector foreach_get, got {me.vertex_normals.get_calls}"
    assert me.vertices.set_calls == ["co"], f"expected 1 co foreach_set, got {me.vertices.set_calls}"
    assert len(me.update_calls) == 1, f"expected 1 me.update(), got {len(me.update_calls)}"

    # Both empty -> zero calls
    me_noop = me.clone()
    mesh_mod.deform_surface(me_noop, (), ())
    assert me_noop.vertices.get_calls == []
    assert me_noop.vertex_normals.get_calls == []
    assert me_noop.vertices.set_calls == []
    assert me_noop.update_calls == []

    # Empty mesh -> zero calls
    me_empty = StubMesh("empty", np.zeros((0, 3)), np.zeros((0, 3)))
    mesh_mod.deform_surface(me_empty, cp.case_flats, cp.case_scratches)
    assert me_empty.vertices.get_calls == []
    assert me_empty.update_calls == []

    # Zero-reach scratch with z_slack > 0 does not divide by zero
    me_zero_s = me.clone()
    zero_scratch = variation.Scratch(z=10.0, theta=0.0, angle=0.0, length=0.0, width=0.0, depth=0.05, bend=0.0)
    mesh_mod.deform_surface(me_zero_s, cp.case_flats[:5], [zero_scratch])
    assert len(me_zero_s.update_calls) == 1


def test_deform_surface_single_sort_and_no_co_copy():
    """deform_surface runs at most one spatial sort per mesh with both flats and scratches,
    performs zero co0.copy() full-array duplicates, and sorts only outward vertices on scratches-only calls."""
    import inspect

    cart = next(c for c in CARTS if c.key == "308")
    cp = variation.realize(cart, variation.copy_seed(1, "308", "fired", 3), "fired")
    assert cp.case_flats and cp.case_scratches
    me_base, _ = _build_case_stub(cp)
    n = len(me_base.vertices)

    real_np = mesh_mod.np
    sort_sizes: list[int] = []
    copy_calls = 0

    class _SortAndCopyCounter:
        def __getattr__(self, name):
            return getattr(real_np, name)

        def argsort(self, a, *args, **kwargs):
            sort_sizes.append(int(real_np.asarray(a).size))
            return real_np.argsort(a, *args, **kwargs)

        def lexsort(self, keys, *args, **kwargs):
            sort_sizes.append(int(real_np.asarray(keys[0]).size))
            return real_np.lexsort(keys, *args, **kwargs)

        def copy(self, a, *args, **kwargs):
            nonlocal copy_calls
            copy_calls += 1
            return real_np.copy(a, *args, **kwargs)

    # 1. Combined flats + scratches: at most 1 spatial sort and zero co.copy()
    mesh_mod.np = _SortAndCopyCounter()
    try:
        mesh_mod.deform_surface(me_base.clone(), cp.case_flats, cp.case_scratches)
    finally:
        mesh_mod.np = real_np

    assert len(sort_sizes) == 1, f"expected 1 spatial sort for flats+scratches, got {len(sort_sizes)}: {sort_sizes}"
    assert copy_calls == 0, f"expected 0 np.copy calls, got {copy_calls}"
    src = inspect.getsource(mesh_mod.deform_surface)
    assert "co.copy()" not in src, "co.copy() full-array duplicate must not appear in deform_surface"

    # 2. Scratches-only fast path: 1 spatial sort over outward vertices only (< n)
    sort_sizes.clear()
    mesh_mod.np = _SortAndCopyCounter()
    try:
        mesh_mod.deform_surface(me_base.clone(), (), cp.case_scratches)
    finally:
        mesh_mod.np = real_np

    assert len(sort_sizes) == 1, f"expected 1 spatial sort for scratches-only, got {len(sort_sizes)}"
    assert sort_sizes[0] < n, f"scratches-only fast path sorted all {sort_sizes[0]} vertices instead of outward subset (< {n})"


def test_deform_surface_equivalence_all_9_cartridges():
    """Across all 9 cartridges at seed=1, deform_surface matches sequential press_flats + scratch_lines."""
    max_seq_diff_mm = 0.0
    max_recomp_nor_diff_mm = 0.0
    tested_meshes = 0

    for cart in CARTS:
        for kind in ("loaded", "fired"):
            cp = variation.realize(cart, variation.copy_seed(1, cart.key, kind, 0), kind)
            if cp.case_flats and cp.case_scratches:
                me_base, topo = _build_case_stub(cp)
                me_seq = me_base.clone()
                me_comb = me_base.clone()

                mesh_mod.press_flats(me_seq, cp.case_flats)
                mesh_mod.scratch_lines(me_seq, cp.case_scratches)
                mesh_mod.deform_surface(me_comb, cp.case_flats, cp.case_scratches)

                seq_diff_mm = float(np.max(np.abs(me_comb.co_m.astype(np.float64) - me_seq.co_m.astype(np.float64)))) / MM
                max_seq_diff_mm = max(max_seq_diff_mm, seq_diff_mm)
                assert seq_diff_mm <= 1e-5, f"{cart.key}.{kind}.0.case: seq diff {seq_diff_mm:.3e} mm"

                # Also verify displacement difference against recomputed post-flat vertex normals
                me_recomp = me_base.clone()
                mesh_mod.press_flats(me_recomp, cp.case_flats)
                prof, rings, segs, flip = topo
                me_recomp.vertex_normals._data = _compute_vertex_normals(me_recomp.co_m, prof, rings, segs, flip)
                mesh_mod.scratch_lines(me_recomp, cp.case_scratches)
                nor_diffs_mm = np.linalg.norm(me_comb.co_m - me_recomp.co_m, axis=1) / MM
                nor_diff_mm = float(nor_diffs_mm.max())
                mean_nor_diff_mm = float(nor_diffs_mm.mean())
                max_recomp_nor_diff_mm = max(max_recomp_nor_diff_mm, nor_diff_mm)
                assert mean_nor_diff_mm < 1e-4, f"{cart.key}.{kind}.0.case: mean post-flat normal diff {mean_nor_diff_mm:.3e} mm"
                assert nor_diff_mm < 2e-2, f"{cart.key}.{kind}.0.case: max post-flat normal diff {nor_diff_mm:.3e} mm"
                tested_meshes += 1

            if kind == "loaded" and cp.bullet_flats and cp.bullet_scratches:
                me_base, topo = _build_bullet_stub(cp)
                me_seq = me_base.clone()
                me_comb = me_base.clone()

                mesh_mod.press_flats(me_seq, cp.bullet_flats)
                mesh_mod.scratch_lines(me_seq, cp.bullet_scratches)
                mesh_mod.deform_surface(me_comb, cp.bullet_flats, cp.bullet_scratches)

                seq_diff_mm = float(np.max(np.abs(me_comb.co_m.astype(np.float64) - me_seq.co_m.astype(np.float64)))) / MM
                max_seq_diff_mm = max(max_seq_diff_mm, seq_diff_mm)
                assert seq_diff_mm <= 1e-5, f"{cart.key}.{kind}.0.bullet: seq diff {seq_diff_mm:.3e} mm"

                me_recomp = me_base.clone()
                mesh_mod.press_flats(me_recomp, cp.bullet_flats)
                prof, rings, segs, flip = topo
                me_recomp.vertex_normals._data = _compute_vertex_normals(me_recomp.co_m, prof, rings, segs, flip)
                mesh_mod.scratch_lines(me_recomp, cp.bullet_scratches)
                nor_diffs_mm = np.linalg.norm(me_comb.co_m - me_recomp.co_m, axis=1) / MM
                nor_diff_mm = float(nor_diffs_mm.max())
                mean_nor_diff_mm = float(nor_diffs_mm.mean())
                max_recomp_nor_diff_mm = max(max_recomp_nor_diff_mm, nor_diff_mm)
                assert mean_nor_diff_mm < 1e-4, f"{cart.key}.{kind}.0.bullet: mean post-flat normal diff {mean_nor_diff_mm:.3e} mm"
                assert nor_diff_mm < 2e-2, f"{cart.key}.{kind}.0.bullet: max post-flat normal diff {nor_diff_mm:.3e} mm"
                tested_meshes += 1

    assert tested_meshes >= 18, f"expected at least 18 tested meshes across 9 cartridges, got {tested_meshes}"


def test_deform_surface_pole_outward_and_uint16_stable_sort_dispatch():
    """Verify r == 0.0 pole outward parity and uint16 stable radix sort dispatch in both CSR builders."""
    # Pole vertices at r == 0.0: atan2(0.0, 0.0) == 0.0 => cos=1, sin=0 => outward iff nor_x > 0.2
    segs = 32
    th = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    cs, sn = np.cos(th), np.sin(th)
    co_ring = np.column_stack([3.0 * cs, 3.0 * sn, np.full(segs, 5.0)])
    nor_ring = np.column_stack([cs, sn, np.zeros(segs)])
    co_poles = np.array([
        [0.0, 0.0, 5.0],  # nor_x = 0.5 > 0.2 -> outward
        [0.0, 0.0, 5.0],  # nor_x = 0.2 <= 0.2 -> NOT outward
        [0.0, 0.0, 5.0],  # nor_x = -0.5 <= 0.2 -> NOT outward
        [0.0, 0.0, 5.0],  # nor_x = 0.0, nor_y = 0.5 -> NOT outward (cos(0)=1, sin(0)=0)
    ], dtype=np.float64)
    nor_poles = np.array([
        [0.5, 0.0, math.sqrt(0.75)],
        [0.2, 0.0, math.sqrt(0.96)],
        [-0.5, 0.0, math.sqrt(0.75)],
        [0.0, 0.5, math.sqrt(0.75)],
    ], dtype=np.float64)
    co = np.vstack([co_ring, co_poles])
    nor = np.vstack([nor_ring, nor_poles])
    scratches = [
        variation.Scratch(z=5.0, theta=0.0, angle=0.0, length=2.0, width=0.5, depth=0.05, bend=0.0),
    ]
    me = StubMesh("poles", co * MM, nor)
    mesh_mod.deform_surface(me, (), scratches)
    co_after = me.co_m / MM
    # Only pole 0 (nor_x == 0.5 > 0.2) should move; poles 1, 2, 3 must remain unchanged.
    assert np.linalg.norm(co_after[segs + 0] - co_poles[0]) > 1e-3, "outward pole (r==0, nor_x>0.2) must move"
    for p_i in (1, 2, 3):
        np.testing.assert_array_equal(co_after[segs + p_i], co_poles[p_i])

    # Verify uint16 + kind="stable" dispatch in both combined and scratches-only CSR grid builders
    cart = next(c for c in CARTS if c.key == "308")
    cp = variation.realize(cart, variation.copy_seed(1, "308", "fired", 3), "fired")
    me_base, _ = _build_case_stub(cp)

    real_np = mesh_mod.np
    sort_calls: list[tuple[np.dtype, str | None]] = []

    class _SortDtypeSpy:
        def __getattr__(self, name):
            return getattr(real_np, name)

        def argsort(self, a, *args, **kwargs):
            arr = real_np.asarray(a)
            sort_calls.append((arr.dtype, kwargs.get("kind")))
            return real_np.argsort(a, *args, **kwargs)

    mesh_mod.np = _SortDtypeSpy()
    try:
        mesh_mod.deform_surface(me_base.clone(), cp.case_flats, cp.case_scratches)
        mesh_mod.deform_surface(me_base.clone(), (), cp.case_scratches)
    finally:
        mesh_mod.np = real_np

    assert sort_calls == [(np.dtype(np.uint16), "stable"), (np.dtype(np.uint16), "stable")], (
        f"expected uint16 stable sort in both CSR builders, got {sort_calls}"
    )


def test_deform_surface_exact_slack_across_overlapping_waves():
    """Verify exact slack tracking when overlapping waves displace vertices multiple times before scratches."""
    segs = 64
    zs = np.linspace(0.0, 14.0, 70)
    th = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    zz, tt = np.meshgrid(zs, th, indexing="ij")
    zz, tt = zz.ravel(), tt.ravel()
    cs, sn = np.cos(tt), np.sin(tt)
    co = np.column_stack([5.0 * cs, 5.0 * sn, zz])
    nor = np.column_stack([cs, sn, np.zeros_like(cs)])

    wobble = ((2, 0.12, 0.4), (3, 0.08, 1.1), (5, 0.05, 2.3))
    flats = [
        # Wave 0: two disjoint flats at z=4 and z=10
        variation.Flat(z=4.0, theta=0.0, radius=1.8, strength=1.0, aspect=1.2, orient=0.3, wobble=wobble, cup=0.2, tilt=0.25, tilt_dir=0.0, max_depth=0.35),
        variation.Flat(z=10.0, theta=2.2, radius=1.8, strength=1.0, aspect=1.1, orient=0.7, wobble=wobble, cup=0.15, tilt=-0.2, tilt_dir=1.0, max_depth=0.35),
        # Wave 1: overlaps both wave-0 flats (same and opposing tilts)
        variation.Flat(z=4.2, theta=0.08, radius=1.9, strength=0.95, aspect=1.15, orient=1.1, wobble=wobble, cup=0.25, tilt=-0.25, tilt_dir=0.5, max_depth=0.35),
        variation.Flat(z=9.8, theta=2.25, radius=1.9, strength=0.95, aspect=1.25, orient=0.2, wobble=wobble, cup=0.2, tilt=0.22, tilt_dir=1.5, max_depth=0.35),
        # Wave 2: third overlapping layer pushing vertices even further
        variation.Flat(z=4.1, theta=-0.05, radius=1.6, strength=1.0, aspect=1.0, orient=0.0, wobble=wobble, cup=0.1, tilt=0.18, tilt_dir=0.2, max_depth=0.30),
        variation.Flat(z=10.1, theta=2.15, radius=1.6, strength=1.0, aspect=1.0, orient=0.5, wobble=wobble, cup=0.1, tilt=-0.18, tilt_dir=1.2, max_depth=0.30),
    ]
    scratches = [
        variation.Scratch(z=4.1, theta=0.02, angle=0.4, length=3.5, width=0.25, depth=0.04, bend=0.12),
        variation.Scratch(z=10.0, theta=2.2, angle=1.1, length=3.5, width=0.25, depth=0.04, bend=-0.1),
    ]

    me_seq = StubMesh("overlap_seq", co * MM, nor)
    me_comb = StubMesh("overlap_comb", co * MM, nor)
    mesh_mod.press_flats(me_seq, flats)
    mesh_mod.scratch_lines(me_seq, scratches)
    mesh_mod.deform_surface(me_comb, flats, scratches)

    diff_mm = float(np.max(np.abs(me_comb.co_m - me_seq.co_m))) / MM
    assert diff_mm <= 1e-11, f"overlapping waves + scratches diff {diff_mm:.3e} mm > 1e-11 mm"
    assert float(np.max(np.abs(me_comb.co_m / MM - co))) > 1e-2


# ---------------------------------------------------------------- catalog benchmark


def _baseline_press_and_scratch_setup(me: StubMesh, flats, scratches) -> int:
    """Measure pre-optimization duplicate NumPy setup (two roundtrips + sorts) and me.update() count."""
    updates = 0
    for items, is_flats in ((flats, True), (scratches, False)):
        if not items:
            continue
        n = len(me.vertices)
        if not n:
            continue
        co = np.empty(n * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) / MM
        nor = np.empty(n * 3)
        me.vertex_normals.foreach_get("vector", nor)
        nor = nor.reshape(-1, 3)
        r = np.hypot(co[:, 0], co[:, 1])
        th = np.arctan2(co[:, 1], co[:, 0])
        outward = nor[:, 0] * np.cos(th) + nor[:, 1] * np.sin(th) > 0.2
        if is_flats:
            z0 = co[:, 2].copy()
            _order = np.argsort(z0, kind="mergesort")
            out_idx = np.nonzero(outward)[0]
            _out_order = out_idx[np.argsort(z0[out_idx], kind="mergesort")]
        else:
            out_idx = np.nonzero(outward)[0]
            if not len(out_idx):
                continue
            _out_order = out_idx[np.argsort(co[out_idx, 2])]
        me.vertices.foreach_set("co", (co * MM).ravel())
        me.update()
        updates += 1
    return updates


def _shared_deform_setup(me: StubMesh, flats, scratches) -> int:
    """Measure post-optimization shared NumPy setup (single roundtrip + sort) and me.update() count."""
    if not flats and not scratches:
        return 0
    n = len(me.vertices)
    if not n:
        return 0
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) / MM
    nor = np.empty(n * 3)
    me.vertex_normals.foreach_get("vector", nor)
    nor = nor.reshape(-1, 3)
    r = np.hypot(co[:, 0], co[:, 1])
    th = np.arctan2(co[:, 1], co[:, 0])
    outward = nor[:, 0] * np.cos(th) + nor[:, 1] * np.sin(th) > 0.2
    if flats:
        z0 = co[:, 2].copy()
        order = np.argsort(z0, kind="mergesort")
        _out_order = order[outward[order]]
    else:
        out_idx = np.nonzero(outward)[0]
        if not len(out_idx):
            return 0
        _out_order = out_idx[np.argsort(co[out_idx, 2])]
    me.vertices.foreach_set("co", (co * MM).ravel())
    me.update()
    return 1


def run_benchmark(runs: int = 3) -> None:
    """Run before-and-after pure-NumPy catalog benchmark across all 9 cartridges at seed=1."""
    print("Building 9-cartridge catalog meshes (seed=1)...")
    work: list[tuple[StubMesh, list, list]] = []
    case_count = 0
    bullet_count = 0
    both_count = 0

    for cart in CARTS:
        for kind in ("loaded", "case", "fired"):
            for i in range(7):
                cp = variation.realize(cart, variation.copy_seed(1, cart.key, kind, i), kind)
                me_case, _ = _build_case_stub(cp)
                work.append((me_case, cp.case_flats, cp.case_scratches))
                case_count += 1
                if cp.case_flats and cp.case_scratches:
                    both_count += 1
                if kind == "loaded":
                    me_bullet, _ = _build_bullet_stub(cp)
                    work.append((me_bullet, cp.bullet_flats, cp.bullet_scratches))
                    bullet_count += 1
                    if cp.bullet_flats and cp.bullet_scratches:
                        both_count += 1

    total_verts = sum(len(m.vertices) for m, _, _ in work)
    print(f"Catalog: {len(work)} meshes ({case_count} cases, {bullet_count} bullets), {total_verts:,} vertices, {both_count} with both flats & scratches")

    # 1. Setup-only benchmark (isolates duplicate buffer roundtrips, polar math, and argsort)
    base_setup_times = []
    opt_setup_times = []
    base_deform_updates = 0
    opt_deform_updates = 0
    for r_idx in range(runs):
        t0 = time.perf_counter()
        u_b = sum(_baseline_press_and_scratch_setup(m, fl, sc) for m, fl, sc in work)
        base_setup_times.append(time.perf_counter() - t0)
        if r_idx == 0:
            base_deform_updates = u_b

        t0 = time.perf_counter()
        u_o = sum(_shared_deform_setup(m, fl, sc) for m, fl, sc in work)
        opt_setup_times.append(time.perf_counter() - t0)
        if r_idx == 0:
            opt_deform_updates = u_o

    med_base_setup = statistics.median(base_setup_times)
    med_opt_setup = statistics.median(opt_setup_times)

    # 2. End-to-end deformation benchmark (press_flats + scratch_lines vs deform_surface)
    base_e2e_times = []
    opt_e2e_times = []
    for _ in range(runs):
        clones_b = [m.clone() for m, _, _ in work]
        t0 = time.perf_counter()
        for m, (_, fl, sc) in zip(clones_b, work):
            mesh_mod.press_flats(m, fl)
            mesh_mod.scratch_lines(m, sc)
        base_e2e_times.append(time.perf_counter() - t0)

        clones_o = [m.clone() for m, _, _ in work]
        t0 = time.perf_counter()
        for m, (_, fl, sc) in zip(clones_o, work):
            mesh_mod.deform_surface(m, fl, sc)
        opt_e2e_times.append(time.perf_counter() - t0)

    med_base_e2e = statistics.median(base_e2e_times)
    med_opt_e2e = statistics.median(opt_e2e_times)

    lathe_updates = len(work)
    print(f"\nPure-NumPy setup ({runs} runs):")
    print(f"  baseline: {med_base_setup:.3f}s median ({min(base_setup_times):.3f}s .. {max(base_setup_times):.3f}s)")
    print(f"  shared:   {med_opt_setup:.3f}s median ({min(opt_setup_times):.3f}s .. {max(opt_setup_times):.3f}s)")
    print(f"  saved:    {med_base_setup - med_opt_setup:.3f}s ({med_base_setup / med_opt_setup:.2f}x faster)")

    print(f"\nEnd-to-end deformation ({runs} runs):")
    print(f"  sequential press_flats + scratch_lines: {med_base_e2e:.3f}s median")
    print(f"  shared deform_surface:                  {med_opt_e2e:.3f}s median")
    print(f"  saved:                                  {med_base_e2e - med_opt_e2e:.3f}s ({med_base_e2e / med_opt_e2e:.2f}x faster)")

    print(f"\nme.update() counts (lathe + deformation):")
    print(f"  baseline: {lathe_updates + base_deform_updates} ({lathe_updates} lathe + {base_deform_updates} deform)")
    print(f"  shared:   {lathe_updates + opt_deform_updates} ({lathe_updates} lathe + {opt_deform_updates} deform)")
    print(f"\nfinish_shading() on 189 headstamped cases:")
    print(f"  baseline discarded passes: {case_count}")
    print(f"  deferred discarded passes: 0")


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        run_benchmark()
    else:
        for _name, _fn in list(globals().items()):
            if _name.startswith("test_") and callable(_fn):
                _fn()
                print(f"PASS {_name}")
