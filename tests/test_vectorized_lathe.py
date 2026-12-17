"""Equivalence and regression tests for vectorized lathe offsets and Blender mesh loading.

Runs inside Blender (or with standalone ``bpy`` + ``numpy``):

    blender --background --factory-startup --python tests/test_vectorized_lathe.py

Can also be run under pytest when ``bpy`` is installed.
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from cartridges import profiles, specs, variation  # noqa: E402
from cartridges.blender import mesh, scene  # noqa: E402

CARTS = specs.load_all()
OFFSET_TOL_MM = 1e-12


def _legacy_lathe(name: str, profile, segments: int, scalar_offset=None) -> bpy.types.Mesh:
    """Reference legacy lathe using per-vertex Python loops and ``from_pydata``."""
    th = [2 * math.pi * k / segments for k in range(segments)]
    cs, sn = [math.cos(t) for t in th], [math.sin(t) for t in th]
    verts, rings = [], []
    for r, z, _ in profile:
        start = len(verts)
        if r < 1e-6:
            verts.append((0.0, 0.0, z * mesh.MM))
            rings.append((start, 1))
            continue
        for k in range(segments):
            rr = max(0.0, r + scalar_offset(r, z, th[k])) if scalar_offset else r
            verts.append((rr * mesh.MM * cs[k], rr * mesh.MM * sn[k], z * mesh.MM))
        rings.append((start, segments))

    n = len(profile)
    area = sum(profile[i][0] * profile[(i + 1) % n][1] - profile[(i + 1) % n][0] * profile[i][1] for i in range(n))
    flip = area < 0
    faces, mats = [], []
    for i in range(n):
        (a0, an), (b0, bn), mat = rings[i], rings[(i + 1) % n], profile[i][2]
        if an == 1 and bn == 1:
            continue
        for k in range(segments):
            k2 = (k + 1) % segments
            if an == 1:
                f = (a0, b0 + k2, b0 + k)
            elif bn == 1:
                f = (a0 + k, a0 + k2, b0)
            else:
                f = (a0 + k, a0 + k2, b0 + k2, b0 + k)
            faces.append(f[::-1] if flip else f)
            mats.append(mat)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.polygons.foreach_set("material_index", mats)
    me.update()
    mesh.finish_shading(me)
    return me


def _assert_meshes_equal(actual: bpy.types.Mesh, expected: bpy.types.Mesh, label: str, check_manifold: bool = True) -> None:
    assert len(actual.vertices) == len(expected.vertices), f"{label}: vertex count {len(actual.vertices)} != {len(expected.vertices)}"
    assert len(actual.polygons) == len(expected.polygons), f"{label}: polygon count {len(actual.polygons)} != {len(expected.polygons)}"
    assert len(actual.loops) == len(expected.loops), f"{label}: loop count {len(actual.loops)} != {len(expected.loops)}"
    assert len(actual.edges) == len(expected.edges), f"{label}: edge count {len(actual.edges)} != {len(expected.edges)}"

    nv = len(actual.vertices)
    co_a = np.empty(nv * 3, dtype=np.float32)
    co_e = np.empty(nv * 3, dtype=np.float32)
    actual.vertices.foreach_get("co", co_a)
    expected.vertices.foreach_get("co", co_e)
    max_diff = float(np.max(np.abs(co_a - co_e))) if nv else 0.0
    assert max_diff <= 1e-7, f"{label}: max vertex coord diff {max_diff} m"

    nl = len(actual.loops)
    vi_a = np.empty(nl, dtype=np.int32)
    vi_e = np.empty(nl, dtype=np.int32)
    actual.loops.foreach_get("vertex_index", vi_a)
    expected.loops.foreach_get("vertex_index", vi_e)
    assert np.array_equal(vi_a, vi_e), f"{label}: loop vertex indices differ"

    np_ = len(actual.polygons)
    ls_a, ls_e = np.empty(np_, dtype=np.int32), np.empty(np_, dtype=np.int32)
    lt_a, lt_e = np.empty(np_, dtype=np.int32), np.empty(np_, dtype=np.int32)
    mi_a, mi_e = np.empty(np_, dtype=np.int32), np.empty(np_, dtype=np.int32)
    actual.polygons.foreach_get("loop_start", ls_a)
    expected.polygons.foreach_get("loop_start", ls_e)
    actual.polygons.foreach_get("loop_total", lt_a)
    expected.polygons.foreach_get("loop_total", lt_e)
    actual.polygons.foreach_get("material_index", mi_a)
    expected.polygons.foreach_get("material_index", mi_e)
    assert np.array_equal(ls_a, ls_e), f"{label}: loop_start differs"
    assert np.array_equal(lt_a, lt_e), f"{label}: loop_total differs"
    assert np.array_equal(mi_a, mi_e), f"{label}: material_index differs"

    assert not actual.validate(verbose=False), f"{label}: mesh failed Blender validate()"
    if check_manifold:
        assert mesh._is_manifold(actual), f"{label}: mesh is not manifold"


def test_case_and_bullet_offsets_grid_match_scalar():
    """Vectorized case_offsets_grid and bullet_offsets_grid match scalar offsets within 1e-12 mm."""
    segs = 64
    th = (2.0 * np.pi / segs) * np.arange(segs, dtype=np.float64)
    th_list = [2 * math.pi * k / segs for k in range(segs)]

    for cart in CARTS:
        for kind in ("loaded", "case", "fired"):
            cp = variation.realize(cart, variation.copy_seed(1, cart.key, kind, 0), kind)
            # Ensure every cartridge exercises rim dents, sharp dings, smooth dents, and ovality
            c = cp.case
            extra_rim = variation.Dent(z=0.5 * c.rim_thickness, theta=1.1, radius=0.6, depth=0.05, sharp=True)
            extra_body_sharp = variation.Dent(z=0.5 * c.length, theta=2.3, radius=0.9, depth=0.04, sharp=True)
            extra_body_smooth = variation.Dent(z=0.7 * c.length, theta=4.2, radius=1.8, depth=0.06, sharp=False)
            cp_case = replace(
                cp,
                rim_dents=list(cp.rim_dents) + [extra_rim],
                case_dents=list(cp.case_dents) + [extra_body_sharp, extra_body_smooth],
            )
            prof = profiles.refine(profiles.case_profile(cp_case.case, cp_case.crimp), scene.REFINE, outside_only=True)
            non_pole = [(r, z) for r, z, _ in prof if r >= 1e-6]
            r_arr = np.array([p[0] for p in non_pole], dtype=np.float64)
            z_arr = np.array([p[1] for p in non_pole], dtype=np.float64)

            got = variation.case_offsets_grid(cp_case, r_arr, z_arr, th)
            expected = np.array(
                [[variation.case_offset(cp_case, r, z, t) for t in th_list] for r, z in non_pole],
                dtype=np.float64,
            )
            max_err = float(np.max(np.abs(got - expected)))
            assert max_err <= OFFSET_TOL_MM, f"{cart.key} {kind} case_offsets_grid max_err={max_err}"

        # Bullet offsets (with both sharp and smooth dents, including rings near r < 0.05)
        cp_b = variation.realize(cart, variation.copy_seed(1, cart.key, "loaded", 0), "loaded")
        b = cp_b.bullet
        cp_b = replace(
            cp_b,
            bullet_dents=list(cp_b.bullet_dents)
            + [
                variation.Dent(z=0.5 * b.length, theta=0.7, radius=0.8, depth=0.03, sharp=True),
                variation.Dent(z=0.75 * b.length, theta=3.5, radius=1.4, depth=0.04, sharp=False),
            ],
        )
        bprof = profiles.refine(profiles.bullet_profile(b), scene.REFINE, outside_only=True)
        b_non_pole = [(r, z) for r, z, _ in bprof if r >= 1e-6]
        r_b = np.array([p[0] for p in b_non_pole], dtype=np.float64)
        z_b = np.array([p[1] for p in b_non_pole], dtype=np.float64)

        got_b = variation.bullet_offsets_grid(cp_b, r_b, z_b, th)
        exp_b = np.array(
            [[variation.bullet_offset(cp_b, r, z, t) for t in th_list] for r, z in b_non_pole],
            dtype=np.float64,
        )
        max_err_b = float(np.max(np.abs(got_b - exp_b)))
        assert max_err_b <= OFFSET_TOL_MM, f"{cart.key} bullet_offsets_grid max_err={max_err_b}"

    # Empty inputs
    empty = np.array([], dtype=np.float64)
    cp0 = variation.realize(CARTS[0], 1, "case")
    assert variation.case_offsets_grid(cp0, empty, empty, th).shape == (0, segs)
    assert variation.bullet_offsets_grid(cp0, empty, empty, th).shape == (0, segs)


def test_lathe_matches_legacy_from_pydata():
    """Vectorized lathe matches legacy from_pydata output across cases, bullets, primers, and flipped profiles."""
    for cart in CARTS:
        # Case mesh (fired has rim dents, body dents, ovality)
        cp = variation.realize(cart, variation.copy_seed(1, cart.key, "fired", 0), "fired")
        prof = profiles.refine(profiles.case_profile(cp.case, cp.crimp), scene.REFINE, outside_only=True)
        me_new = mesh.lathe("_new_case", prof, mesh.CASE_SEGMENTS, offset=lambda r, z, th: variation.case_offsets_grid(cp, r, z, th))
        me_old = _legacy_lathe("_old_case", prof, mesh.CASE_SEGMENTS, scalar_offset=lambda r, z, t: variation.case_offset(cp, r, z, t))
        _assert_meshes_equal(me_new, me_old, f"{cart.key} fired case")
        bpy.data.meshes.remove(me_new)
        bpy.data.meshes.remove(me_old)

        # Bullet mesh (with dents and multi-material jacket/core)
        cp_l = variation.realize(cart, variation.copy_seed(1, cart.key, "loaded", 0), "loaded")
        cp_l = replace(
            cp_l,
            bullet_dents=list(cp_l.bullet_dents) + [variation.Dent(z=0.6 * cp_l.bullet.length, theta=1.0, radius=1.0, depth=0.04, sharp=True)],
        )
        bprof = profiles.refine(profiles.bullet_profile(cp_l.bullet), scene.REFINE, outside_only=True)
        me_new = mesh.lathe("_new_bullet", bprof, mesh.BULLET_SEGMENTS, offset=lambda r, z, th: variation.bullet_offsets_grid(cp_l, r, z, th))
        me_old = _legacy_lathe("_old_bullet", bprof, mesh.BULLET_SEGMENTS, scalar_offset=lambda r, z, t: variation.bullet_offset(cp_l, r, z, t))
        _assert_meshes_equal(me_new, me_old, f"{cart.key} bullet")
        bpy.data.meshes.remove(me_new)
        bpy.data.meshes.remove(me_old)

        # Primer mesh (offset=None)
        if not cart.case.rimfire:
            pprof = profiles.primer_profile(cart.case, strike=cp.primer_strike)
            me_new = mesh.lathe("_new_primer", pprof, mesh.PRIMER_SEGMENTS)
            me_old = _legacy_lathe("_old_primer", pprof, mesh.PRIMER_SEGMENTS)
            _assert_meshes_equal(me_new, me_old, f"{cart.key} primer")
            bpy.data.meshes.remove(me_new)
            bpy.data.meshes.remove(me_old)

    # Reversed (clockwise, flip=True) profile with poles and consecutive poles
    cw_profile = [
        (0.0, 0.0, 0),
        (0.0, 2.0, 0),
        (2.0, 2.0, 1),
        (2.0, 0.0, 0),
    ]
    me_new = mesh.lathe("_new_cw", cw_profile, 16)
    me_old = _legacy_lathe("_old_cw", cw_profile, 16)
    _assert_meshes_equal(me_new, me_old, "clockwise flip=True profile")
    bpy.data.meshes.remove(me_new)
    bpy.data.meshes.remove(me_old)

    # Clamping at rr >= 0.0 when offset < -r
    clamp_profile = [(0.0, 0.0, 0), (1.0, 0.0, 0), (1.0, 2.0, 0), (0.0, 2.0, 0)]
    me_new = mesh.lathe("_new_clamp", clamp_profile, 16, offset=lambda r, z, th: np.full((len(r), len(th)), -5.0))
    me_old = _legacy_lathe("_old_clamp", clamp_profile, 16, scalar_offset=lambda r, z, t: -5.0)
    _assert_meshes_equal(me_new, me_old, "negative radius clamp", check_manifold=False)
    bpy.data.meshes.remove(me_new)
    bpy.data.meshes.remove(me_old)


def test_lathe_calls_offset_once_not_per_vertex():
    """Regression test: lathe must invoke offset in batch (once), never per vertex."""
    cart = CARTS[0]
    cp = variation.realize(cart, 1, "case")
    prof = profiles.refine(profiles.case_profile(cp.case, cp.crimp), scene.REFINE, outside_only=True)
    calls = 0

    def spy_offset(r, z, th):
        nonlocal calls
        calls += 1
        assert isinstance(r, np.ndarray) and r.ndim == 1
        assert isinstance(z, np.ndarray) and z.ndim == 1
        assert isinstance(th, np.ndarray) and th.ndim == 1
        return variation.case_offsets_grid(cp, r, z, th)

    me = mesh.lathe("_spy", prof, mesh.CASE_SEGMENTS, offset=spy_offset)
    bpy.data.meshes.remove(me)
    assert calls == 1, f"expected 1 batched offset call, got {calls}"


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    sys.exit(1 if failed else 0)
