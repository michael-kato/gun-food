"""Equivalence tests, scan-count regression checks, and benchmarks for ``press_flats``.

Runs without Blender under pytest or directly:
    pytest tests/test_press_flats.py
    python tests/test_press_flats.py
    python tests/test_press_flats.py --benchmark
"""

from __future__ import annotations

import math
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _ensure_blender_stubs() -> None:
    """Install minimal stubs for Blender modules when running outside Blender."""
    if "bpy" in sys.modules:
        return
    try:
        import bpy  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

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


_ensure_blender_stubs()

from cartridges import profiles, specs, variation  # noqa: E402
from cartridges.blender import mesh  # noqa: E402

REFINE = 0.6


class _ArrayProp:
    def __init__(self, data: np.ndarray):
        self._data = data

    def __len__(self) -> int:
        return len(self._data)

    def foreach_get(self, _attr: str, seq: np.ndarray) -> None:
        seq[:] = self._data.ravel()

    def foreach_set(self, _attr: str, seq: np.ndarray) -> None:
        self._data[:] = np.asarray(seq, dtype=np.float64).reshape(-1, 3)


class FakeMesh:
    """Minimal stand-in for ``bpy.types.Mesh`` supporting ``press_flats`` and ``micro_relief``."""

    def __init__(self, co_m: np.ndarray, normals: np.ndarray):
        self._co = np.asarray(co_m, dtype=np.float64).copy()
        self._nor = np.asarray(normals, dtype=np.float64).copy()
        self.vertices = _ArrayProp(self._co)
        self.vertex_normals = _ArrayProp(self._nor)
        self.updated = 0

    def update(self) -> None:
        self.updated += 1

    def clone(self) -> FakeMesh:
        return FakeMesh(self._co, self._nor)


def _fine_segments(base: int, radius: float) -> int:
    return max(base, 8 * math.ceil(2 * math.pi * radius / mesh.FINE_STEP / 8))


def _lathe_fake(profile, segments: int, offset=None) -> FakeMesh:
    """Pure-NumPy lathe matching ``cartridges.blender.mesh.lathe`` vertex order and smooth normals."""
    th = np.array([2 * math.pi * k / segments for k in range(segments)], dtype=np.float64)
    cs, sn = np.cos(th), np.sin(th)
    verts = []
    rings = []
    for r, z, _ in profile:
        start = len(verts)
        if r < 1e-6:
            verts.append((0.0, 0.0, z * mesh.MM))
            rings.append((start, 1))
            continue
        if offset is not None:
            for k in range(segments):
                rr = max(0.0, r + offset(r, z, float(th[k])))
                verts.append((rr * mesh.MM * cs[k], rr * mesh.MM * sn[k], z * mesh.MM))
        else:
            rr = r * mesh.MM
            for k in range(segments):
                verts.append((rr * cs[k], rr * sn[k], z * mesh.MM))
        rings.append((start, segments))

    co = np.array(verts, dtype=np.float64)
    n_prof = len(profile)
    area = sum(
        profile[i][0] * profile[(i + 1) % n_prof][1] - profile[(i + 1) % n_prof][0] * profile[i][1]
        for i in range(n_prof)
    )
    flip = area < 0

    # Accumulate area-weighted face normals onto vertices
    v_nor = np.zeros_like(co)
    ks = np.arange(segments)
    k2s = (ks + 1) % segments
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
    v_nor = np.where(lengths > 1e-12, v_nor / np.maximum(lengths, 1e-12), np.array([0.0, 0.0, 1.0]))
    return FakeMesh(co, v_nor)


def _build_case_mesh(cp: variation.Copy) -> FakeMesh:
    c = cp.case
    fine = bool(cp.case_scratches) or any(f.fine for f in cp.case_flats)
    prof = profiles.refine(profiles.case_profile(cp.case, cp.crimp), mesh.FINE_STEP if fine else REFINE, outside_only=True)
    segs = _fine_segments(mesh.CASE_SEGMENTS, max(c.rim_dia, c.base_dia) / 2) if fine else mesh.CASE_SEGMENTS
    me = _lathe_fake(prof, segs, offset=lambda r, z, t: variation.case_offset(cp, r, z, t))
    edges = (0.0, c.rim_thickness, c.groove_top or c.rim_thickness, c.length)
    mesh.micro_relief(me, cp.micro, variation.copy_seed(cp.seed, "micro-case"), edges)
    return me


def _build_bullet_mesh(cp: variation.Copy) -> FakeMesh:
    fine = bool(cp.bullet_scratches) or any(f.fine for f in cp.bullet_flats)
    prof = profiles.refine(profiles.bullet_profile(cp.bullet), mesh.FINE_STEP if fine else REFINE * 1.2, outside_only=True)
    segs = _fine_segments(mesh.BULLET_SEGMENTS, cp.bullet.dia / 2) if fine else mesh.BULLET_SEGMENTS
    me = _lathe_fake(
        prof,
        segs,
        offset=(lambda r, z, t: variation.bullet_offset(cp, r, z, t)) if cp.bullet_dents else None,
    )
    soft = {"copper": 1.4, "lead": 1.8}.get(cp.bullet.jacket, 1.0)
    mesh.micro_relief(me, cp.micro * soft, variation.copy_seed(cp.seed, "micro-bullet"), (0.0, cp.bullet.length))
    return me


def _press_flats_baseline(me: FakeMesh, flats) -> None:
    """Reference baseline implementation of ``press_flats`` (original full-mesh scan)."""
    if not flats:
        return
    n = len(me.vertices)
    if not n:
        return
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) / mesh.MM
    nor = np.empty(n * 3)
    me.vertex_normals.foreach_get("vector", nor)
    nor = nor.reshape(-1, 3)
    r = np.hypot(co[:, 0], co[:, 1])
    th = np.arctan2(co[:, 1], co[:, 0])
    outward = nor[:, 0] * np.cos(th) + nor[:, 1] * np.sin(th) > 0.2
    ztop = co[:, 2].max()
    for f in flats:
        if f.z >= ztop - 0.05:
            i = int(np.argmax(co[:, 2]))
        else:
            arc = np.abs((th - f.theta + np.pi) % (2 * np.pi) - np.pi) * np.maximum(r, 0.5)
            i = int(np.argmax(np.where(outward, r - 5.0 * (np.abs(co[:, 2] - f.z) + arc), -np.inf)))
        c, n0 = co[i].copy(), nor[i] / max(np.linalg.norm(nor[i]), 1e-9)
        side = np.array([math.cos(f.tilt_dir), math.sin(f.tilt_dir), 0.0])
        t = np.cross(n0, side if abs(n0 @ side) < 0.9 else np.array([0.0, 0.0, 1.0]))
        t /= max(np.linalg.norm(t), 1e-9)
        nrm = math.cos(f.tilt) * n0 + math.sin(f.tilt) * t
        e1 = np.array([0.0, 0.0, 1.0]) - nrm[2] * nrm
        if np.linalg.norm(e1) < 0.1:
            e1 = np.cross(nrm, np.array([1.0, 0.0, 0.0]))
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(nrm, e1)
        rel = co - c
        cand = np.nonzero((np.einsum("ij,ij->i", rel, rel) < (1.25 * f.radius) ** 2) & (nor @ nrm > 0.6))[0]
        if not len(cand):
            continue
        rel = rel[cand]
        along = rel @ nrm
        x, y = rel @ e1, rel @ e2
        co_, so_ = math.cos(f.orient), math.sin(f.orient)
        xr, yr = x * co_ + y * so_, (y * co_ - x * so_) * f.aspect
        psi = np.arctan2(yr, xr)
        outline = 1.0 + sum(a * np.cos(k * psi + ph) for k, a, ph in f.wobble)
        s = np.hypot(xr, yr) / f.radius / np.maximum(outline, 0.4)
        inside = s < 1.0
        if not inside.any():
            continue
        cap = min(f.max_depth, mesh.FLAT_DEPTH * f.radius) / max(f.strength, 1e-3)
        h = np.maximum(along - max(along[inside].min(), -cap), 0.0)
        dish = f.cup * h[inside].max() * np.clip(1 - s * s, 0.0, 1.0)
        u = np.clip((1.0 - s) / 0.35, 0.0, 1.0)
        disp = f.strength * (h + dish) * u * u * (3 - 2 * u)
        co[cand] -= np.outer(disp, nrm)
    me.vertices.foreach_set("co", (co * mesh.MM).ravel())
    me.update()


def _assert_equivalent(me: FakeMesh, flats, label: str, atol: float = 1e-12) -> float:
    base = me.clone()
    opt = me.clone()
    _press_flats_baseline(base, flats)
    mesh.press_flats(opt, flats)
    max_diff = float(np.max(np.abs(base._co - opt._co))) if len(base._co) else 0.0
    assert max_diff <= atol, f"{label}: max coordinate diff {max_diff:.3e} > {atol:.3e}"
    return max_diff


def _make_flat(**overrides) -> variation.Flat:
    defaults = dict(
        z=5.0,
        theta=0.4,
        radius=0.8,
        aspect=1.2,
        orient=0.3,
        tilt=0.05,
        tilt_dir=1.0,
        strength=0.9,
        cup=0.1,
        max_depth=0.05,
        wobble=((2, 0.08, 0.5), (3, 0.05, 1.2)),
        fine=True,
    )
    defaults.update(overrides)
    return variation.Flat(**defaults)


def _catalog_carts() -> dict[str, specs.Cartridge]:
    return {c.key: c for c in specs.load_all()}


def test_308_fired_3_case_equivalence():
    cart = _catalog_carts()["308"]
    cp = variation.realize(cart, variation.copy_seed(1, "308", "fired", 3), "fired")
    me = _build_case_mesh(cp)
    assert len(me.vertices) == 107008, f"expected 107008 verts, got {len(me.vertices)}"
    assert len(cp.case_flats) == 265, f"expected 265 flats, got {len(cp.case_flats)}"
    _assert_equivalent(me, cp.case_flats, "308.fired.3.case")


def test_flattened_tip_bullet_equivalence():
    cart = _catalog_carts()["9mm"]
    tip_cp = None
    for s in range(200):
        cp = variation.realize(cart, s, "loaded")
        if any(f.z >= cp.bullet.length for f in cp.bullet_flats):
            tip_cp = cp
            break
    assert tip_cp is not None, "could not find a seeded 9mm bullet with a flattened tip"
    me = _build_bullet_mesh(tip_cp)
    _assert_equivalent(me, tip_cp.bullet_flats, f"9mm.bullet.tip(seed={tip_cp.seed})")

    # Also stack multiple tip flats to exercise z_slack > 0 on tip lookups
    extra_tips = list(tip_cp.bullet_flats) + [
        _make_flat(z=tip_cp.bullet.length, radius=1.2, max_depth=0.08, strength=1.0),
        _make_flat(z=tip_cp.bullet.length, radius=1.5, max_depth=0.10, strength=1.0, tilt=0.12),
    ]
    _assert_equivalent(me, extra_tips, "9mm.bullet.stacked_tips")


def test_representative_catalog_subset_equivalence():
    by_key = _catalog_carts()
    cases = [
        ("9mm", "loaded", 0),
        ("223", "fired", 1),
        ("45ACP", "case", 2),
        ("22LR", "loaded", 0),
        ("308", "loaded", 0),
    ]
    for key, kind, idx in cases:
        cart = by_key[key]
        cp = variation.realize(cart, variation.copy_seed(1, key, kind, idx), kind)
        if cp.case_flats:
            _assert_equivalent(_build_case_mesh(cp), cp.case_flats, f"{key}.{kind}.{idx}.case")
        if kind == "loaded" and cp.bullet_flats:
            _assert_equivalent(_build_bullet_mesh(cp), cp.bullet_flats, f"{key}.{kind}.{idx}.bullet")


def test_all_inward_normals_edge_case():
    # Cylinder where every normal points inward -> outward is all False
    th = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    zs = np.linspace(0.0, 10.0, 20)
    co = np.array([[5.0 * math.cos(t), 5.0 * math.sin(t), z] for z in zs for t in th]) * mesh.MM
    nor = np.array([[-math.cos(t), -math.sin(t), 0.0] for _ in zs for t in th])
    me = FakeMesh(co, nor)
    flats = [_make_flat(z=3.0, theta=0.5, radius=1.0), _make_flat(z=7.0, theta=2.1, radius=0.6)]
    _assert_equivalent(me, flats, "all_inward_normals")


def test_tie_breaking_lowest_original_index():
    # Duplicate vertices at identical (r, th, z) in shuffled original-index order so
    # multiple vertices tie for the exact maximum score in both tip and body lookups.
    rng = np.random.default_rng(42)
    pts = []
    nors = []
    # Two identical tip vertices and two identical body vertices at different original indices
    base_pts = [
        (0.0, 0.0, 10.0),
        (0.0, 0.0, 10.0),
        (5.0, 0.0, 4.0),
        (5.0, 0.0, 4.0),
        (5.0, 0.0, 4.0),
        (5.0, 0.0, 4.0),
    ]
    base_nors = [
        (0.1, 0.0, 0.995),
        (-0.1, 0.0, 0.995),
        (1.0, 0.0, 0.0),
        (0.95, 0.31, 0.0),
        (0.95, -0.31, 0.0),
        (0.98, 0.0, 0.2),
    ]
    # Add surrounding cylinder vertices
    for z in np.linspace(0.0, 9.5, 25):
        for k in range(24):
            t = 2 * math.pi * k / 24
            pts.append((5.0 * math.cos(t), 5.0 * math.sin(t), float(z)))
            nors.append((math.cos(t), math.sin(t), 0.0))
    pts.extend(base_pts)
    nors.extend(base_nors)
    perm = rng.permutation(len(pts))
    co = np.array(pts, dtype=np.float64)[perm] * mesh.MM
    nor = np.array(nors, dtype=np.float64)[perm]
    me = FakeMesh(co, nor)
    flats = [
        _make_flat(z=4.0, theta=0.0, radius=1.2, tilt=0.1),
        _make_flat(z=10.0, theta=0.0, radius=1.2, tilt=0.1),
    ]
    _assert_equivalent(me, flats, "tie_breaking_lowest_original_index")


def test_empty_initial_band_and_widening():
    # Two separated Z clusters (z in [0, 1] and z in [10, 12]) with larger radius on the upper cluster:
    # - A flat at z=5.0 has an empty initial band [4.5, 5.5] -> full out_order fallback.
    # - A flat at z=1.0 with theta opposite to vertices in [0, 1] and much larger r_max in [10, 12]
    #   forces req_w > w widening.
    pts = []
    nors = []
    for z in np.linspace(0.0, 1.0, 6):
        for k in range(16):
            t = 2 * math.pi * k / 16
            pts.append((1.0 * math.cos(t), 1.0 * math.sin(t), float(z)))
            nors.append((math.cos(t), math.sin(t), 0.0))
    for z in np.linspace(10.0, 12.0, 6):
        for k in range(16):
            t = 2 * math.pi * k / 16
            pts.append((8.0 * math.cos(t), 8.0 * math.sin(t), float(z)))
            nors.append((math.cos(t), math.sin(t), 0.0))
    co = np.array(pts, dtype=np.float64) * mesh.MM
    nor = np.array(nors, dtype=np.float64)
    me = FakeMesh(co, nor)
    flats = [
        _make_flat(z=5.0, theta=0.0, radius=1.5),  # empty initial band
        _make_flat(z=1.0, theta=0.0, radius=1.5),  # widening required (r_max=8 vs r=1)
    ]
    _assert_equivalent(me, flats, "empty_initial_band_and_widening")


def test_stacked_flats_z_slack_drift():
    # Apply deep tilted flats on a cone so vertices drift substantially in Z, then apply
    # additional flats nearby and at the tip.
    pts = []
    nors = []
    for z in np.linspace(0.0, 10.0, 80):
        r = 5.0 * (1.0 - 0.08 * z)
        for k in range(48):
            t = 2 * math.pi * k / 48
            nx, ny, nz = math.cos(t), math.sin(t), 0.4
            inv = 1.0 / math.hypot(1.0, 0.4)
            pts.append((r * math.cos(t), r * math.sin(t), float(z)))
            nors.append((nx * inv, ny * inv, nz * inv))
    co = np.array(pts, dtype=np.float64) * mesh.MM
    nor = np.array(nors, dtype=np.float64)
    me = FakeMesh(co, nor)
    flats = [
        _make_flat(z=5.0, theta=0.0, radius=2.5, max_depth=0.4, strength=1.0, tilt=0.25),
        _make_flat(z=5.1, theta=0.05, radius=2.5, max_depth=0.4, strength=1.0, tilt=-0.2),
        _make_flat(z=4.9, theta=-0.05, radius=2.0, max_depth=0.3, strength=1.0, tilt=0.15),
        _make_flat(z=10.0, theta=0.0, radius=1.8, max_depth=0.35, strength=1.0, tilt=0.1),
        _make_flat(z=10.0, theta=1.0, radius=1.8, max_depth=0.35, strength=1.0, tilt=-0.1),
    ]
    _assert_equivalent(me, flats, "stacked_flats_z_slack_drift")


def test_empty_flats_and_empty_mesh():
    empty = FakeMesh(np.zeros((0, 3)), np.zeros((0, 3)))
    mesh.press_flats(empty, [_make_flat()])
    assert empty.updated == 0

    me = FakeMesh(np.array([[1.0, 0.0, 0.0]]) * mesh.MM, np.array([[1.0, 0.0, 0.0]]))
    mesh.press_flats(me, [])
    assert me.updated == 0


def test_regression_no_full_mesh_scan():
    """Verify wave-batched CSR pruning keeps scanned vertex budget well below full-mesh scans."""
    cart = _catalog_carts()["308"]
    cp = variation.realize(cart, variation.copy_seed(1, "308", "fired", 3), "fired")
    me = _build_case_mesh(cp)
    n = len(me.vertices)
    n_flats = len(cp.case_flats)

    einsum_calls = 0
    arange_counts: list[int] = []
    abs_counts: list[int] = []
    full_argmax_or_where: list[int] = []
    cross_calls = 0
    norm_calls = 0

    real_np = mesh.np

    class _CountingLinalg:
        def __getattr__(self, name):
            return getattr(real_np.linalg, name)

        def norm(self, *args, **kwargs):
            nonlocal norm_calls
            norm_calls += 1
            return real_np.linalg.norm(*args, **kwargs)

    class _CountingNP:
        linalg = _CountingLinalg()

        def __getattr__(self, name):
            return getattr(real_np, name)

        def cross(self, *args, **kwargs):
            nonlocal cross_calls
            cross_calls += 1
            return real_np.cross(*args, **kwargs)

        def einsum(self, subscripts, *operands, **kwargs):
            nonlocal einsum_calls
            einsum_calls += 1
            return real_np.einsum(subscripts, *operands, **kwargs)

        def arange(self, *args, **kwargs):
            out = real_np.arange(*args, **kwargs)
            arange_counts.append(int(out.size))
            return out

        def abs(self, x, *args, **kwargs):
            if isinstance(x, real_np.ndarray) and x.ndim == 1:
                abs_counts.append(int(x.shape[0]))
            return real_np.abs(x, *args, **kwargs)

        def argmax(self, a, *args, **kwargs):
            if isinstance(a, real_np.ndarray) and a.size >= n:
                full_argmax_or_where.append(int(a.size))
            return real_np.argmax(a, *args, **kwargs)

        def where(self, cond, *args, **kwargs):
            if isinstance(cond, real_np.ndarray) and cond.size >= n:
                full_argmax_or_where.append(int(cond.size))
            return real_np.where(cond, *args, **kwargs)

    mesh.np = _CountingNP()
    try:
        mesh.press_flats(me, cp.case_flats)
    finally:
        mesh.np = real_np

    assert not full_argmax_or_where, f"full-mesh argmax/where detected: {full_argmax_or_where[:5]}"
    assert cross_calls == 0, f"per-flat np.cross calls returned: {cross_calls}"
    assert norm_calls == 0, f"per-flat np.linalg.norm calls returned: {norm_calls}"
    assert einsum_calls == 0, f"per-flat np.einsum calls returned: {einsum_calls}"
    assert arange_counts, "expected wave-batched CSR span expansion"
    avg_scanned = sum(arange_counts) / n_flats
    avg_abs = sum(abs_counts) / n_flats
    # Unified 2D CSR pruning must keep total scanned vertices per flat well below a full-mesh scan.
    assert avg_scanned < 0.025 * n, f"CSR span pruning regressed: avg {avg_scanned:.1f} / {n} ({100 * avg_scanned / n:.2f}%)"
    assert avg_abs < 0.02 * n, f"Stage 1 anchor pruning regressed: avg {avg_abs:.1f} / {n} ({100 * avg_abs / n:.2f}%)"


def test_mixed_wobble_harmonics_and_collision_fallback():
    """Verify arbitrary wobble harmonic counts in one wave and intra-wave collision fallback."""
    pts = []
    nors = []
    for z in np.linspace(0.0, 20.0, 80):
        for k in range(64):
            t = 2 * math.pi * k / 64
            pts.append((5.0 * math.cos(t), 5.0 * math.sin(t), float(z)))
            nors.append((math.cos(t), math.sin(t), 0.0))
    co = np.array(pts, dtype=np.float64) * mesh.MM
    nor = np.array(nors, dtype=np.float64)
    me = FakeMesh(co, nor)

    # Disjoint flats with 0, 1, 2, and 4 wobble harmonics (batched in the same wave)
    mixed_wobble = [
        _make_flat(z=3.0, theta=0.0, radius=0.8, wobble=()),
        _make_flat(z=7.0, theta=1.5, radius=0.8, wobble=((2, 0.1, 0.3),)),
        _make_flat(z=11.0, theta=3.0, radius=0.8, wobble=((2, 0.08, 0.5), (3, 0.05, 1.2))),
        _make_flat(z=15.0, theta=4.5, radius=0.8, wobble=((2, 0.07, 0.1), (3, 0.05, 0.8), (4, 0.04, 1.7), (5, 0.03, 2.4))),
    ]
    _assert_equivalent(me, mixed_wobble, "mixed_wobble_harmonics")

    # Tapered cylinder with an overhanging flange so r_est > local r forces an intra-wave collision fallback
    pts_c = []
    nors_c = []
    for z in np.linspace(0.0, 10.0, 50):
        r = 1.0 if z < 9.5 else 8.0
        for k in range(48):
            t = 2 * math.pi * k / 48
            pts_c.append((r * math.cos(t), r * math.sin(t), float(z)))
            nors_c.append((math.cos(t), math.sin(t), 0.0))
    # Add outer ring at z=5 with r=8 so row_r_max is 8 while another cluster at z=5 has r=1
    for k in range(48):
        t = 2 * math.pi * k / 48
        pts_c.append((8.0 * math.cos(t), 8.0 * math.sin(t), 5.0))
        nors_c.append((math.cos(t), math.sin(t), 0.0))
    me_c = FakeMesh(np.array(pts_c, dtype=np.float64) * mesh.MM, np.array(nors_c, dtype=np.float64))
    colliding = [
        _make_flat(z=5.0, theta=0.0, radius=1.2, max_depth=0.2, strength=1.0),
        _make_flat(z=5.0, theta=0.5, radius=1.2, max_depth=0.2, strength=1.0),
    ]
    _assert_equivalent(me_c, colliding, "intra_wave_collision_fallback")


def test_angular_wraparound_equivalence():
    """Verify exact equivalence for flats at and across the theta = +-pi seam."""
    pts = []
    nors = []
    for z in np.linspace(0.0, 12.0, 60):
        for k in range(64):
            t = -math.pi + 2.0 * math.pi * k / 64
            pts.append((5.0 * math.cos(t), 5.0 * math.sin(t), float(z)))
            nors.append((math.cos(t), math.sin(t), 0.0))
        # Explicit vertices on both sides of the +-pi branch cut
        pts.append((-5.0, 0.0, float(z)))
        nors.append((-1.0, 0.0, 0.0))
        pts.append((-5.0, -1e-12, float(z)))
        nors.append((-1.0, 0.0, 0.0))
    co = np.array(pts, dtype=np.float64) * mesh.MM
    nor = np.array(nors, dtype=np.float64)
    me = FakeMesh(co, nor)
    flats = [
        _make_flat(z=4.0, theta=math.pi, radius=1.5, max_depth=0.25, strength=1.0, tilt=0.15),
        _make_flat(z=4.2, theta=-math.pi, radius=1.5, max_depth=0.25, strength=1.0, tilt=-0.12),
        _make_flat(z=6.0, theta=math.pi - 1e-4, radius=1.2, max_depth=0.2, strength=1.0),
        _make_flat(z=6.1, theta=-math.pi + 1e-4, radius=1.2, max_depth=0.2, strength=1.0),
        _make_flat(z=8.0, theta=3.0 * math.pi - 0.02, radius=1.4, max_depth=0.2, strength=0.95),
        _make_flat(z=8.1, theta=-3.0 * math.pi + 0.02, radius=1.4, max_depth=0.2, strength=0.95),
    ]
    _assert_equivalent(me, flats, "angular_wraparound_pi_seam")


def test_float32_storage_parity():
    """Verify parity when vertex coordinates and normals use float32 storage like Blender."""

    class _Float32Prop:
        def __init__(self, data: np.ndarray):
            self._data = np.asarray(data, dtype=np.float32).copy()

        def __len__(self) -> int:
            return len(self._data)

        def foreach_get(self, _attr: str, seq: np.ndarray) -> None:
            seq[:] = self._data.ravel()

        def foreach_set(self, _attr: str, seq: np.ndarray) -> None:
            self._data[:] = np.asarray(seq, dtype=np.float32).reshape(-1, 3)

    class _Float32Mesh:
        def __init__(self, co_m: np.ndarray, normals: np.ndarray):
            self.vertices = _Float32Prop(co_m)
            self.vertex_normals = _Float32Prop(normals)
            self._co = self.vertices._data
            self._nor = self.vertex_normals._data
            self.updated = 0

        def update(self) -> None:
            self.updated += 1

        def clone(self) -> _Float32Mesh:
            return _Float32Mesh(self._co, self._nor)

    by_key = _catalog_carts()
    for key, kind, idx in (("308", "fired", 3), ("9mm", "loaded", 0)):
        cart = by_key[key]
        cp = variation.realize(cart, variation.copy_seed(1, key, kind, idx), kind)
        src = _build_case_mesh(cp)
        f32_me = _Float32Mesh(src._co, src._nor)
        _assert_equivalent(f32_me, cp.case_flats, f"float32.{key}.{kind}.{idx}.case", atol=1e-12)
        if kind == "loaded" and cp.bullet_flats:
            bsrc = _build_bullet_mesh(cp)
            f32_bme = _Float32Mesh(bsrc._co, bsrc._nor)
            _assert_equivalent(f32_bme, cp.bullet_flats, f"float32.{key}.{kind}.{idx}.bullet", atol=1e-12)


def test_chebyshev_235_wobble_parity_and_zero_dist_center():
    """Verify Chebyshev (2, 3, 5) fast path matches general trig including dist == 0.0 at flat centers."""
    pts = []
    nors = []
    for z in np.linspace(0.0, 20.0, 81):
        for k in range(64):
            t = 2.0 * math.pi * k / 64
            pts.append((5.0 * math.cos(t), 5.0 * math.sin(t), float(z)))
            nors.append((math.cos(t), math.sin(t), 0.0))
    co = np.array(pts, dtype=np.float64) * mesh.MM
    nor = np.array(nors, dtype=np.float64)
    me = FakeMesh(co, nor)

    # Disjoint flats aligned to exact grid vertices (so anchor vertex has xr=0, yr=0, dist=0.0)
    cheb_flats = [
        _make_flat(z=4.0, theta=0.0, radius=1.2, wobble=((2, 0.18, 0.4), (3, 0.14, 1.3), (5, 0.11, 2.7))),
        _make_flat(z=10.0, theta=math.pi / 2, radius=1.1, wobble=((2, 0.15, 1.1), (3, 0.12, 0.2), (5, 0.09, 4.5))),
        _make_flat(z=16.0, theta=math.pi, radius=1.0, wobble=((2, 0.10, 0.8), (5, 0.13, 3.1))),
    ]
    # Verify zero RuntimeWarnings (e.g. divide-by-zero at dist == 0.0) and exact parity with baseline
    with np.errstate(divide="raise", invalid="raise"):
        _assert_equivalent(me, cheb_flats, "chebyshev_235_zero_dist", atol=1e-12)

    # Verify Chebyshev path avoids np.arctan2 inside Stage 2 wave wobble (only 1 setup arctan2 call)
    real_np = mesh.np
    arctan2_calls = 0

    class _Arctan2Counter:
        def __getattr__(self, name):
            return getattr(real_np, name)

        def arctan2(self, *args, **kwargs):
            nonlocal arctan2_calls
            arctan2_calls += 1
            return real_np.arctan2(*args, **kwargs)

    mesh.np = _Arctan2Counter()
    try:
        mesh.press_flats(me.clone(), cheb_flats)
    finally:
        mesh.np = real_np
    assert arctan2_calls == 1, f"expected only 1 setup arctan2 call for Chebyshev (2,3,5) wave, got {arctan2_calls}"

    # Verify non-(2, 3, 5) harmonics fall back cleanly on prefiltered candidates
    fallback_flats = [
        _make_flat(z=4.0, theta=0.0, radius=1.2, wobble=((2, 0.12, 0.4), (4, 0.10, 1.5), (7, 0.08, 2.1))),
        _make_flat(z=12.0, theta=2.0, radius=1.2, wobble=((1, 0.09, 0.2), (3, 0.11, 1.0))),
    ]
    with np.errstate(divide="raise", invalid="raise"):
        _assert_equivalent(me, fallback_flats, "non_235_general_fallback", atol=1e-12)


def run_benchmark() -> None:
    """Measure before-and-after wall-clock runtime on 308.fired.3.case and a multi-copy catalog subset."""
    by_key = _catalog_carts()

    # 1. Peak single mesh: 308.fired.3.case (265 flats on 107,008 vertices)
    cart_308 = by_key["308"]
    cp_308 = variation.realize(cart_308, variation.copy_seed(1, "308", "fired", 3), "fired")
    me_308 = _build_case_mesh(cp_308)

    t0 = time.perf_counter()
    _press_flats_baseline(me_308.clone(), cp_308.case_flats)
    t_base_308 = time.perf_counter() - t0

    t0 = time.perf_counter()
    mesh.press_flats(me_308.clone(), cp_308.case_flats)
    t_opt_308 = time.perf_counter() - t0

    print(
        f"308.fired.3.case ({len(me_308.vertices)} verts, {len(cp_308.case_flats)} flats): "
        f"baseline={t_base_308:.3f}s  indexed={t_opt_308:.3f}s  speedup={t_base_308 / t_opt_308:.2f}x"
    )

    # 2. Multi-copy catalog subset (one loaded + one fired copy across 5 cartridges)
    subset_specs = [
        ("9mm", "loaded", 0),
        ("9mm", "fired", 0),
        ("223", "loaded", 0),
        ("223", "fired", 0),
        ("45ACP", "loaded", 0),
        ("45ACP", "fired", 0),
        ("308", "loaded", 0),
        ("308", "fired", 3),
        ("22LR", "loaded", 0),
        ("22LR", "fired", 0),
    ]
    meshes = []
    total_flats = 0
    total_pairs = 0
    for key, kind, idx in subset_specs:
        cart = by_key[key]
        cp = variation.realize(cart, variation.copy_seed(1, key, kind, idx), kind)
        if cp.case_flats:
            m = _build_case_mesh(cp)
            meshes.append((m, cp.case_flats))
            total_flats += len(cp.case_flats)
            total_pairs += len(m.vertices) * len(cp.case_flats)
        if kind == "loaded" and cp.bullet_flats:
            m = _build_bullet_mesh(cp)
            meshes.append((m, cp.bullet_flats))
            total_flats += len(cp.bullet_flats)
            total_pairs += len(m.vertices) * len(cp.bullet_flats)

    t0 = time.perf_counter()
    for m, fl in meshes:
        _press_flats_baseline(m.clone(), fl)
    t_base_sub = time.perf_counter() - t0

    t0 = time.perf_counter()
    for m, fl in meshes:
        mesh.press_flats(m.clone(), fl)
    t_opt_sub = time.perf_counter() - t0

    print(
        f"Catalog subset ({len(meshes)} parts, {total_flats} flats, {total_pairs:,} flat*vert pairs): "
        f"baseline={t_base_sub:.3f}s  indexed={t_opt_sub:.3f}s  speedup={t_base_sub / t_opt_sub:.2f}x"
    )


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        run_benchmark()
    else:
        for _name, _fn in list(globals().items()):
            if _name.startswith("test_") and callable(_fn):
                _fn()
                print(f"PASS {_name}")
