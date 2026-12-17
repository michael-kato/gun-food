"""Equivalence, scaling regression tests, and catalog benchmark for fused micro relief in ``lathe``.

Runs inside Blender (or with standalone ``bpy`` + ``numpy``):

    blender --background --factory-startup --python tests/test_fused_micro_relief.py
    pytest tests/test_fused_micro_relief.py
    python tests/test_fused_micro_relief.py --benchmark
"""

from __future__ import annotations

import sys
import time
import types
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import bpy  # type: ignore[import-not-found]

    HAS_BPY = True
except ModuleNotFoundError:
    HAS_BPY = False
    bpy_mod = types.ModuleType("bpy")
    bpy_types = types.ModuleType("bpy.types")
    bpy_types.Mesh = object
    bpy_mod.types = bpy_types
    bmesh_mod = types.ModuleType("bmesh")
    mathutils_mod = types.ModuleType("mathutils")
    mathutils_mod.Matrix = object
    bvhtree_mod = types.ModuleType("mathutils.bvhtree")
    bvhtree_mod.BVHTree = object
    mathutils_mod.bvhtree = bvhtree_mod
    sys.modules["bpy"] = bpy_mod
    sys.modules["bpy.types"] = bpy_types
    sys.modules["bmesh"] = bmesh_mod
    sys.modules["mathutils"] = mathutils_mod
    sys.modules["mathutils.bvhtree"] = bvhtree_mod

from cartridges import profiles, specs, variation  # noqa: E402
from cartridges.blender import mesh  # noqa: E402

if HAS_BPY:
    from cartridges.blender import scene  # noqa: E402

CARTS = specs.load_all()
REFINE = 0.6
COORD_TOL_M = 1e-7


def _legacy_micro_relief_grid(rr: np.ndarray, z_np: np.ndarray, th: np.ndarray, amount: float, seed: int, edges=(), waves: int = 16) -> np.ndarray:
    """Reference legacy per-vertex micro_relief evaluated on the flattened (num_rings, segments) grid."""
    if amount <= 0 or rr.size == 0:
        return rr
    num_rings, segments = rr.shape
    n = num_rings * segments
    r = rr.ravel()
    th_flat = np.tile(th, num_rings)
    z_flat = np.repeat(z_np, segments)
    rng = np.random.default_rng(seed)
    m = rng.integers(2, 18, waves) * rng.choice((-1, 1), waves)
    kz = 2 * np.pi / rng.uniform(1.5, 6.0, waves) * rng.choice((-1, 1), waves)
    ph = rng.uniform(0, 2 * np.pi, waves)
    a = rng.uniform(0.4, 1.0, waves)
    h = np.sin(np.outer(th_flat, m) + np.outer(z_flat, kz) + ph) @ a / np.sqrt((a * a).sum() / 2)
    h = 0.5 + 0.5 * np.tanh(0.8 * h)
    boost = np.zeros(n)
    for e in edges:
        boost = np.maximum(boost, np.exp(-np.abs(z_flat - e) / mesh.MICRO_FALLOFF))
    off = -mesh.MICRO_AMP * amount * (1 + (mesh.MICRO_EDGE - 1) * boost) * h
    off *= np.clip(r / 0.6, 0.0, 1.0)
    out = np.where(r > 1e-6, r + off, r)
    return out.reshape(num_rings, segments)


def test_separable_grid_matches_legacy_all_cartridges():
    """Pure-NumPy _apply_micro_relief_grid matches legacy per-vertex math across all 9 cartridges."""
    for cart in CARTS:
        # Case with dents and ovality
        cp = variation.realize(cart, variation.copy_seed(1, cart.key, "fired", 0), "fired")
        c = cp.case
        prof = profiles.refine(profiles.case_profile(c, cp.crimp), REFINE, outside_only=True)
        r_np = np.array([p[0] for p in prof if p[0] >= 1e-6], dtype=np.float64)
        z_np = np.array([p[1] for p in prof if p[0] >= 1e-6], dtype=np.float64)
        th = (2.0 * np.pi / mesh.CASE_SEGMENTS) * np.arange(mesh.CASE_SEGMENTS, dtype=np.float64)
        rr = np.maximum(0.0, r_np[:, None] + variation.case_offsets_grid(cp, r_np, z_np, th))
        edges = (0.0, c.rim_thickness, c.groove_top or c.rim_thickness, c.length)
        seed = variation.copy_seed(cp.seed, "micro-case")

        got = mesh._apply_micro_relief_grid(rr, z_np, th, cp.micro, seed, edges)
        exp = _legacy_micro_relief_grid(rr, z_np, th, cp.micro, seed, edges)
        max_err_mm = float(np.max(np.abs(got - exp)))
        assert max_err_mm <= 1e-12, f"{cart.key} case grid max_err={max_err_mm} mm"

        # Bullet (including read-only broadcast rr when offset is None)
        cp_l = variation.realize(cart, variation.copy_seed(1, cart.key, "loaded", 0), "loaded")
        b = cp_l.bullet
        bprof = profiles.refine(profiles.bullet_profile(b), REFINE * 1.2, outside_only=True)
        rb = np.array([p[0] for p in bprof if p[0] >= 1e-6], dtype=np.float64)
        zb = np.array([p[1] for p in bprof if p[0] >= 1e-6], dtype=np.float64)
        th_b = (2.0 * np.pi / mesh.BULLET_SEGMENTS) * np.arange(mesh.BULLET_SEGMENTS, dtype=np.float64)
        rr_b = np.broadcast_to(rb[:, None], (rb.size, mesh.BULLET_SEGMENTS))
        soft = {"copper": 1.4, "lead": 1.8}.get(b.jacket, 1.0)
        b_seed = variation.copy_seed(cp_l.seed, "micro-bullet")

        got_b = mesh._apply_micro_relief_grid(rr_b, zb, th_b, cp_l.micro * soft, b_seed, (0.0, b.length))
        exp_b = _legacy_micro_relief_grid(rr_b, zb, th_b, cp_l.micro * soft, b_seed, (0.0, b.length))
        max_err_b_mm = float(np.max(np.abs(got_b - exp_b)))
        assert max_err_b_mm <= 1e-12, f"{cart.key} bullet grid max_err={max_err_b_mm} mm"


def test_trig_and_exp_counts_scale_separably():
    """Trig and exp element counts scale with (num_rings + segments), not (num_rings * segments)."""
    cart = next(c for c in CARTS if c.key == "308")
    cp = variation.realize(cart, variation.copy_seed(1, "308", "loaded", 4), "loaded")
    c = cp.case
    prof = profiles.refine(profiles.case_profile(c, cp.crimp), mesh.FINE_STEP, outside_only=True)
    r_np = np.array([p[0] for p in prof if p[0] >= 1e-6], dtype=np.float64)
    z_np = np.array([p[1] for p in prof if p[0] >= 1e-6], dtype=np.float64)
    segs = max(mesh.CASE_SEGMENTS, 8 * int(np.ceil(2 * np.pi * (max(c.rim_dia, c.base_dia) / 2) / mesh.FINE_STEP / 8)))
    th = (2.0 * np.pi / segs) * np.arange(segs, dtype=np.float64)
    rr = np.maximum(0.0, r_np[:, None] + variation.case_offsets_grid(cp, r_np, z_np, th))
    edges = (0.0, c.rim_thickness, c.groove_top or c.rim_thickness, c.length)
    waves = 16

    sin_elems = 0
    cos_elems = 0
    exp_elems = 0
    real_np = mesh.np

    class _CountingNP:
        def __getattr__(self, name):
            return getattr(real_np, name)

        def sin(self, x, *args, **kwargs):
            nonlocal sin_elems
            sin_elems += int(np.asarray(x).size)
            return real_np.sin(x, *args, **kwargs)

        def cos(self, x, *args, **kwargs):
            nonlocal cos_elems
            cos_elems += int(np.asarray(x).size)
            return real_np.cos(x, *args, **kwargs)

        def exp(self, x, *args, **kwargs):
            nonlocal exp_elems
            exp_elems += int(np.asarray(x).size)
            return real_np.exp(x, *args, **kwargs)

    mesh.np = _CountingNP()
    try:
        mesh._apply_micro_relief_grid(rr, z_np, th, cp.micro, variation.copy_seed(cp.seed, "micro-case"), edges, waves=waves)
    finally:
        mesh.np = real_np

    num_rings = r_np.size
    expected_trig = 2 * (num_rings + segs) * waves
    legacy_trig = num_rings * segs * waves
    expected_exp = len(edges) * num_rings
    legacy_exp = len(edges) * num_rings * segs

    assert sin_elems + cos_elems == expected_trig, f"trig elems {sin_elems + cos_elems} != {expected_trig}"
    assert exp_elems == expected_exp, f"exp elems {exp_elems} != {expected_exp}"
    assert (sin_elems + cos_elems) < legacy_trig / 20, "trig calls did not scale separably"
    assert exp_elems == legacy_exp // segs, "exp calls did not scale with num_rings"


def test_lathe_fused_relief_matches_legacy_blender_meshes():
    """Fused lathe(..., relief=...) matches lathe() + micro_relief() within 1e-7 m and stays manifold."""
    if not HAS_BPY:
        return

    for cart in CARTS:
        # Fired case (dents + ovality + rim edges)
        cp = variation.realize(cart, variation.copy_seed(1, cart.key, "fired", 0), "fired")
        c = cp.case
        prof = profiles.refine(profiles.case_profile(c, cp.crimp), REFINE, outside_only=True)
        edges = (0.0, c.rim_thickness, c.groove_top or c.rim_thickness, c.length)
        seed = variation.copy_seed(cp.seed, "micro-case")

        me_fused = mesh.lathe(
            "_fused_case",
            prof,
            mesh.CASE_SEGMENTS,
            offset=lambda r, z, th: variation.case_offsets_grid(cp, r, z, th),
            relief=mesh.MicroRelief(cp.micro, seed, edges),
        )
        me_legacy = mesh.lathe(
            "_legacy_case",
            prof,
            mesh.CASE_SEGMENTS,
            offset=lambda r, z, th: variation.case_offsets_grid(cp, r, z, th),
        )
        mesh.micro_relief(me_legacy, cp.micro, seed, edges)

        nv = len(me_fused.vertices)
        assert nv == len(me_legacy.vertices)
        co_f = np.empty(nv * 3, dtype=np.float32)
        co_l = np.empty(nv * 3, dtype=np.float32)
        me_fused.vertices.foreach_get("co", co_f)
        me_legacy.vertices.foreach_get("co", co_l)
        max_diff = float(np.max(np.abs(co_f - co_l)))
        assert max_diff <= COORD_TOL_M, f"{cart.key} case max_diff={max_diff:.3e} m > {COORD_TOL_M}"
        assert not me_fused.validate(verbose=False), f"{cart.key} case failed validate()"
        assert mesh._is_manifold(me_fused), f"{cart.key} case is not manifold"
        bpy.data.meshes.remove(me_fused)
        bpy.data.meshes.remove(me_legacy)

        # Loaded bullet (with dents)
        cp_l = variation.realize(cart, variation.copy_seed(1, cart.key, "loaded", 0), "loaded")
        cp_l = replace(
            cp_l,
            bullet_dents=list(cp_l.bullet_dents)
            + [variation.Dent(z=0.6 * cp_l.bullet.length, theta=1.0, radius=1.0, depth=0.04, sharp=True)],
        )
        b = cp_l.bullet
        bprof = profiles.refine(profiles.bullet_profile(b), REFINE * 1.2, outside_only=True)
        soft = {"copper": 1.4, "lead": 1.8}.get(b.jacket, 1.0)
        b_seed = variation.copy_seed(cp_l.seed, "micro-bullet")

        me_fused_b = mesh.lathe(
            "_fused_bullet",
            bprof,
            mesh.BULLET_SEGMENTS,
            offset=lambda r, z, th: variation.bullet_offsets_grid(cp_l, r, z, th),
            relief=mesh.MicroRelief(cp_l.micro * soft, b_seed, (0.0, b.length)),
        )
        me_legacy_b = mesh.lathe(
            "_legacy_bullet",
            bprof,
            mesh.BULLET_SEGMENTS,
            offset=lambda r, z, th: variation.bullet_offsets_grid(cp_l, r, z, th),
        )
        mesh.micro_relief(me_legacy_b, cp_l.micro * soft, b_seed, (0.0, b.length))

        nvb = len(me_fused_b.vertices)
        assert nvb == len(me_legacy_b.vertices)
        co_fb = np.empty(nvb * 3, dtype=np.float32)
        co_lb = np.empty(nvb * 3, dtype=np.float32)
        me_fused_b.vertices.foreach_get("co", co_fb)
        me_legacy_b.vertices.foreach_get("co", co_lb)
        max_diff_b = float(np.max(np.abs(co_fb - co_lb)))
        assert max_diff_b <= COORD_TOL_M, f"{cart.key} bullet max_diff={max_diff_b:.3e} m > {COORD_TOL_M}"
        assert not me_fused_b.validate(verbose=False), f"{cart.key} bullet failed validate()"
        assert mesh._is_manifold(me_fused_b), f"{cart.key} bullet is not manifold"
        bpy.data.meshes.remove(me_fused_b)
        bpy.data.meshes.remove(me_legacy_b)

    # Clamped-to-zero radius vertices (rr <= 1e-6) are skipped identically
    clamp_profile = [(0.0, 0.0, 0), (1.0, 0.0, 0), (1.0, 2.0, 0), (0.0, 2.0, 0)]
    me_fc = mesh.lathe(
        "_fused_clamp",
        clamp_profile,
        16,
        offset=lambda r, z, th: np.full((len(r), len(th)), -5.0),
        relief=mesh.MicroRelief(1.0, 42, (0.0, 2.0)),
    )
    me_lc = mesh.lathe(
        "_legacy_clamp",
        clamp_profile,
        16,
        offset=lambda r, z, th: np.full((len(r), len(th)), -5.0),
    )
    mesh.micro_relief(me_lc, 1.0, 42, (0.0, 2.0))
    co_fc = np.empty(len(me_fc.vertices) * 3, dtype=np.float32)
    co_lc = np.empty(len(me_lc.vertices) * 3, dtype=np.float32)
    me_fc.vertices.foreach_get("co", co_fc)
    me_lc.vertices.foreach_get("co", co_lc)
    assert float(np.max(np.abs(co_fc - co_lc))) <= COORD_TOL_M
    bpy.data.meshes.remove(me_fc)
    bpy.data.meshes.remove(me_lc)


def test_lathe_zero_or_none_relief_does_no_relief_math():
    """lathe with relief=None or amount<=0 performs zero relief math and matches baseline."""
    if not HAS_BPY:
        return

    cart = CARTS[0]
    cp = variation.realize(cart, 1, "case")
    prof = profiles.refine(profiles.case_profile(cp.case, cp.crimp), REFINE, outside_only=True)

    calls = 0
    real_apply = mesh._apply_micro_relief_grid

    def spy_apply(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_apply(*args, **kwargs)

    mesh._apply_micro_relief_grid = spy_apply
    try:
        me_base = mesh.lathe("_base", prof, mesh.CASE_SEGMENTS)
        me_none = mesh.lathe("_none", prof, mesh.CASE_SEGMENTS, relief=None)
        me_zero = mesh.lathe("_zero", prof, mesh.CASE_SEGMENTS, relief=mesh.MicroRelief(0.0, 123, (0.0, 10.0)))
        me_neg = mesh.lathe("_neg", prof, mesh.CASE_SEGMENTS, relief=mesh.MicroRelief(-0.5, 123, (0.0, 10.0)))
    finally:
        mesh._apply_micro_relief_grid = real_apply

    assert calls == 0, f"expected 0 relief calls, got {calls}"
    nv = len(me_base.vertices)
    co_base = np.empty(nv * 3, dtype=np.float32)
    me_base.vertices.foreach_get("co", co_base)
    for me in (me_none, me_zero, me_neg):
        co = np.empty(nv * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        assert np.array_equal(co, co_base)
        bpy.data.meshes.remove(me)
    bpy.data.meshes.remove(me_base)


def test_case_and_bullet_mesh_fuse_relief_without_standalone_pass():
    """case_mesh and bullet_mesh pass relief to lathe and never invoke standalone micro_relief."""
    if not HAS_BPY:
        return

    scene.reset_scene()
    cart = next(c for c in CARTS if c.key == "9mm")
    cp = variation.realize(cart, variation.copy_seed(1, "9mm", "loaded", 0), "loaded")
    # Strip flats/scratches/lot so only lathe runs on vertex coordinates
    cp_clean = replace(cp, case_flats=[], case_scratches=[], bullet_flats=[], bullet_scratches=[], lot=None)

    standalone_calls = 0
    lathe_reliefs: list[mesh.MicroRelief | None] = []
    real_micro_relief = mesh.micro_relief
    real_lathe = scene.lathe

    def spy_micro_relief(*args, **kwargs):
        nonlocal standalone_calls
        standalone_calls += 1
        return real_micro_relief(*args, **kwargs)

    def spy_lathe(*args, **kwargs):
        lathe_reliefs.append(kwargs.get("relief"))
        return real_lathe(*args, **kwargs)

    mesh.micro_relief = spy_micro_relief
    scene.lathe = spy_lathe
    try:
        me_case, _ = scene.case_mesh(cart, cp_clean, "_test_case")
        me_bullet = scene.bullet_mesh(cp_clean, "_test_bullet")
    finally:
        mesh.micro_relief = real_micro_relief
        scene.lathe = real_lathe

    assert standalone_calls == 0, f"standalone micro_relief was called {standalone_calls} times"
    assert len(lathe_reliefs) == 2
    assert all(isinstance(r, mesh.MicroRelief) and r.amount > 0 for r in lathe_reliefs)
    bpy.data.meshes.remove(me_case)
    bpy.data.meshes.remove(me_bullet)


def run_benchmark() -> None:
    """Measure before-and-after NumPy relief runtime and temporary allocations across all 252 build_layout meshes."""
    import math
    import tracemalloc

    def _fine_segments(base: int, radius: float) -> int:
        return max(base, 8 * math.ceil(2 * math.pi * radius / mesh.FINE_STEP / 8))

    work = []
    for cart in CARTS:
        for kind in ("loaded", "case", "fired"):
            for i in range(7):
                cp = variation.realize(cart, variation.copy_seed(1, cart.key, kind, i), kind)
                c = cp.case
                fine = bool(cp.case_scratches) or any(f.fine for f in cp.case_flats)
                prof = profiles.refine(profiles.case_profile(c, cp.crimp), mesh.FINE_STEP if fine else REFINE, outside_only=True)
                segs = _fine_segments(mesh.CASE_SEGMENTS, max(c.rim_dia, c.base_dia) / 2) if fine else mesh.CASE_SEGMENTS
                r_np = np.array([p[0] for p in prof if p[0] >= 1e-6], dtype=np.float64)
                z_np = np.array([p[1] for p in prof if p[0] >= 1e-6], dtype=np.float64)
                th = (2.0 * np.pi / segs) * np.arange(segs, dtype=np.float64)
                rr = np.maximum(0.0, r_np[:, None] + variation.case_offsets_grid(cp, r_np, z_np, th))
                edges = (0.0, c.rim_thickness, c.groove_top or c.rim_thickness, c.length)
                work.append((f"{cart.key}.{kind}.{i}.case", rr, z_np, th, cp.micro, variation.copy_seed(cp.seed, "micro-case"), edges))

                if kind == "loaded":
                    bfine = bool(cp.bullet_scratches) or any(f.fine for f in cp.bullet_flats)
                    bprof = profiles.refine(
                        profiles.bullet_profile(cp.bullet),
                        mesh.FINE_STEP if bfine else REFINE * 1.2,
                        outside_only=True,
                        z_min=cp.seat_depth,
                    )
                    bsegs = _fine_segments(mesh.BULLET_SEGMENTS, cp.bullet.dia / 2) if bfine else mesh.BULLET_SEGMENTS
                    rb = np.array([p[0] for p in bprof if p[0] >= 1e-6], dtype=np.float64)
                    zb = np.array([p[1] for p in bprof if p[0] >= 1e-6], dtype=np.float64)
                    th_b = (2.0 * np.pi / bsegs) * np.arange(bsegs, dtype=np.float64)
                    if cp.bullet_dents:
                        rr_b = np.maximum(0.0, rb[:, None] + variation.bullet_offsets_grid(cp, rb, zb, th_b))
                    else:
                        rr_b = np.broadcast_to(rb[:, None], (rb.size, bsegs))
                    soft = {"copper": 1.4, "lead": 1.8}.get(cp.bullet.jacket, 1.0)
                    work.append(
                        (
                            f"{cart.key}.{kind}.{i}.bullet",
                            rr_b,
                            zb,
                            th_b,
                            cp.micro * soft,
                            variation.copy_seed(cp.seed, "micro-bullet"),
                            (0.0, cp.bullet.length),
                        )
                    )

    total_verts = sum(item[1].size for item in work)
    print(f"Catalog workload: {len(work)} meshes, {total_verts:,} non-pole vertices")

    t0 = time.perf_counter()
    for _, rr, z_np, th, amount, seed, edges in work:
        _legacy_micro_relief_grid(rr, z_np, th, amount, seed, edges)
    t_legacy = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _, rr, z_np, th, amount, seed, edges in work:
        mesh._apply_micro_relief_grid(rr, z_np, th, amount, seed, edges)
    t_fused = time.perf_counter() - t0

    print(f"Relief runtime: legacy={t_legacy:.3f}s  fused={t_fused:.3f}s  speedup={t_legacy / t_fused:.2f}x")

    # Peak temporary allocation on 308.loaded.4.case
    peak_item = next(item for item in work if item[0] == "308.loaded.4.case")
    _, rr, z_np, th, amount, seed, edges = peak_item
    tracemalloc.start()
    _legacy_micro_relief_grid(rr, z_np, th, amount, seed, edges)
    _, peak_legacy = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    mesh._apply_micro_relief_grid(rr, z_np, th, amount, seed, edges)
    _, peak_fused = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(
        f"Peak alloc on 308.loaded.4.case ({rr.shape[0]}x{rr.shape[1]}={rr.size:,} verts): "
        f"legacy={peak_legacy / 1e6:.2f} MB  fused={peak_fused / 1e6:.2f} MB  "
        f"reduction={(1.0 - peak_fused / peak_legacy) * 100:.1f}%"
    )


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        run_benchmark()
    else:
        failed = 0
        for _name, _fn in list(globals().items()):
            if _name.startswith("test_") and callable(_fn):
                try:
                    _fn()
                    print(f"PASS {_name}")
                except AssertionError as e:
                    failed += 1
                    print(f"FAIL {_name}: {e}")
        sys.exit(1 if failed else 0)
