"""Unit, equivalence, edge-case, and benchmark tests for ``dimension_report``.

Runs without Blender under pytest or directly:
    pytest tests/test_dimension_report.py
    python tests/test_dimension_report.py
    python tests/test_dimension_report.py --benchmark

Also runs inside Blender:
    blender --background --factory-startup --python tests/test_dimension_report.py
"""

from __future__ import annotations

import importlib
import math
import statistics
import sys
import time
import tracemalloc
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cartridges import profiles, specs, variation  # noqa: E402


def _import_scene_module():
    """Import ``cartridges.blender.scene``, temporarily stubbing Blender modules when absent."""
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


mesh_mod, scene_mod = _import_scene_module()
MM = mesh_mod.MM
CARTS = specs.load_all()
HAS_BPY = "bpy" in sys.modules and hasattr(sys.modules["bpy"], "context")


class _StubVertices:
    """Minimal Blender ``Mesh.vertices`` stand-in storing float32 coordinates in meters."""

    def __init__(self, co_m: np.ndarray):
        self._co = np.ascontiguousarray(co_m, dtype=np.float32).reshape(-1, 3)
        self.get_dtypes: list[np.dtype] = []
        self.get_buf_ids: list[int] = []

    def __len__(self) -> int:
        return len(self._co)

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        assert attr == "co"
        self.get_dtypes.append(out.dtype)
        self.get_buf_ids.append(id(out.base if out.base is not None else out))
        out[:] = self._co.ravel()


class _StubMesh:
    def __init__(self, co_m: np.ndarray):
        self.vertices = _StubVertices(co_m)


class _StubLocation:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


class _StubObject:
    def __init__(self, name: str, data=None, location_z_m: float = 0.0, children=()):
        self.name = name
        self.data = data
        self.location = _StubLocation(z=location_z_m)
        self.children = list(children)


def _lathe_coords_m(profile_mm, segments: int) -> np.ndarray:
    """Generate 3D revolved coordinates (meters, float32) from an (r, z) mm profile."""
    pts = np.asarray(profile_mm, dtype=np.float64)
    r = pts[:, 0] * MM
    z = pts[:, 1] * MM
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    x = np.outer(r, cos_a).ravel()
    y = np.outer(r, sin_a).ravel()
    zz = np.repeat(z, segments)
    return np.column_stack((x, y, zz)).astype(np.float32)


def _baseline_rz(me):
    """Exact pre-optimization ``_rz`` implementation for equivalence and benchmarking."""
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) / MM
    return np.hypot(co[:, 0], co[:, 1]), co[:, 2]


def _baseline_dimension_report(carts, stats) -> str:
    """Exact pre-optimization ``dimension_report`` implementation."""
    rows = [
        "| Cartridge | Copies | Case length (band) | Rim dia (band) | Overall length (SAAMI) | Bullet dia (band) | Out of band | Headstamp |",
        "|---|---|---|---|---|---|---|---|",
    ]
    total_bad = 0
    for cart in carts:
        k = cart.case
        lens, rims, oals, bdias = [], [], [], []
        bad = 0
        n = 0
        for c2, cp, root in stats.get("copies", []):
            if c2.key != cart.key or cp.kind == "fired":
                continue
            n += 1
            parts = {ob.name.rsplit(".", 1)[1]: ob for ob in root.children}
            if "case" in parts:
                r, z = _baseline_rz(parts["case"].data)
                length = float(z.max())
                rim = 2 * float(r[z < cp.case.rim_thickness].max())
                lens.append(length)
                rims.append(rim)
                bad += not (k.length - cart.tol("length_tol") - 1e-3 <= length <= k.length + 1e-3)
                bad += not (k.rim_dia - cart.tol("rim_dia_tol") - 1e-3 <= rim <= k.rim_dia + 1e-3)
            if "bullet" in parts:
                r, z = _baseline_rz(parts["bullet"].data)
                bdia = 2 * float(r.max())
                bdias.append(bdia)
                bad += not (cart.bullet.dia - cart.bullet.dia_tol - 1e-3 <= bdia <= cart.bullet.dia + 1e-3)
                if cp.kind == "loaded":
                    oal = parts["bullet"].location.z / MM + float(z.max())
                    oals.append(oal)
                    bad += not (cart.oal_min - 1e-3 <= oal <= cart.oal_max + 1e-3)
        total_bad += bad

        def span(vals, lo, hi):
            return f"{min(vals):.3f}–{max(vals):.3f} ({lo:.2f}–{hi:.2f})" if vals else "—"

        rows.append(
            f"| {cart.name} | {n} | {span(lens, k.length - cart.tol('length_tol'), k.length)} "
            f"| {span(rims, k.rim_dia - cart.tol('rim_dia_tol'), k.rim_dia)} | {span(oals, cart.oal_min, cart.oal_max)} "
            f"| {span(bdias, cart.bullet.dia - cart.bullet.dia_tol, cart.bullet.dia)} | {bad} "
            f"| {', '.join(sorted(stats.get('headstamp', {}).get(cart.key, {'none'})))} |"
        )
    rows += ["", f"Measured from the generated meshes, mm. Copies outside their band: {total_bad}."]
    return "\n".join(rows)


def _make_stub_copy(cart, cp, name: str, case_co: np.ndarray | None = None, bullet_co: np.ndarray | None = None, bullet_z_mm: float | None = None):
    children = []
    if case_co is not None:
        children.append(_StubObject(f"{name}.case", data=_StubMesh(case_co)))
    if bullet_co is not None:
        z_mm = (cp.case.length - cp.seat_depth) if bullet_z_mm is None else bullet_z_mm
        children.append(_StubObject(f"{name}.bullet", data=_StubMesh(bullet_co), location_z_m=z_mm * MM))
    return _StubObject(name, children=children)


def _build_synthetic_catalog_stats(carts, copies_per_kind: int = 3, segments: int = 64):
    """Build stub scene stats covering loaded, case, and fired copies for all cartridges."""
    stats: dict = {"copies": [], "headstamp": {}}
    for cart in carts:
        stats["headstamp"][cart.key] = {cart.key.upper()}
        for kind in ("loaded", "case", "fired"):
            for i in range(copies_per_kind):
                cp = variation.realize(cart, variation.copy_seed(1, cart.key, kind, i), kind)
                case_prof = profiles.refine(profiles.case_profile(cp.case), 0.6)
                case_co = _lathe_coords_m(case_prof, segments)
                bullet_co = None
                if kind == "loaded":
                    bul_prof = profiles.refine(profiles.bullet_profile(cp.bullet), 0.6)
                    bullet_co = _lathe_coords_m(bul_prof, segments)
                root = _make_stub_copy(cart, cp, f"{cart.key}.{kind}.{i}", case_co=case_co, bullet_co=bullet_co)
                stats["copies"].append((cart, cp, root))
    return stats


def test_case_length_rim_bullet_and_oal_in_band():
    """Verify exact measurement of case length, rim dia, bullet dia, and loaded OAL."""
    cart = next(c for c in CARTS if c.key == "9mm")
    cp = variation.realize(cart, variation.copy_seed(1, cart.key, "loaded", 0), "loaded")

    # Known exact dimensions inside SAAMI band.
    case_len = cart.case.length - 0.05
    rim_dia = cart.case.rim_dia - 0.05
    body_dia = rim_dia + 2.0  # larger radius ABOVE rim_thickness; must be ignored for rim measurement
    bul_dia = cart.bullet.dia - 0.01
    bul_len = 14.0
    bullet_z = cart.oal_min + 0.5 - bul_len
    expected_oal = bullet_z + bul_len

    case_co = np.array(
        [
            [rim_dia / 2, 0.0, 0.1],
            [0.0, rim_dia / 2 * 0.9, cp.case.rim_thickness - 0.01],
            [body_dia / 2, 0.0, cp.case.rim_thickness + 0.05],  # z >= rim_thickness, excluded from rim
            [0.0, 0.0, case_len],
        ],
        dtype=np.float32,
    ) * MM

    # Put max bullet radius at a diagonal angle to exercise x*x + y*y + sqrt.
    r_bul = bul_dia / 2
    bullet_co = np.array(
        [
            [r_bul * math.cos(0.7), r_bul * math.sin(0.7), 1.0],
            [r_bul * 0.5, 0.0, 0.0],
            [0.0, 0.0, bul_len],
        ],
        dtype=np.float32,
    ) * MM

    root = _make_stub_copy(cart, cp, "9mm.loaded.0", case_co=case_co, bullet_co=bullet_co, bullet_z_mm=bullet_z)
    stats = {"copies": [(cart, cp, root)], "headstamp": {"9mm": {"WIN 9MM"}}}

    got = scene_mod.dimension_report([cart], stats)
    expected = _baseline_dimension_report([cart], stats)
    assert got == expected
    assert f"{case_len:.3f}–{case_len:.3f}" in got
    assert f"{rim_dia:.3f}–{rim_dia:.3f}" in got
    assert f"{expected_oal:.3f}–{expected_oal:.3f}" in got
    assert f"{bul_dia:.3f}–{bul_dia:.3f}" in got
    assert "Copies outside their band: 0." in got


def test_out_of_band_and_copy_kinds():
    """Verify out-of-band counting, fired skipping, bullet-only OAL omission, and case-only omission."""
    cart = next(c for c in CARTS if c.key == "308")
    cp_loaded = variation.realize(cart, 10, "loaded")
    cp_case = variation.realize(cart, 11, "case")
    cp_fired = variation.realize(cart, 12, "fired")
    cp_bullet = variation.realize(cart, 13, "bullet")

    # Loaded copy with every single dimension out of band (4 bad checks).
    bad_case_co = np.array(
        [
            [(cart.case.rim_dia + 0.5) / 2, 0.0, 0.1],
            [0.0, 0.0, cart.case.length + 0.5],
        ],
        dtype=np.float32,
    ) * MM
    bad_bullet_co = np.array(
        [
            [(cart.bullet.dia + 0.5) / 2, 0.0, 1.0],
            [0.0, 0.0, 20.0],
        ],
        dtype=np.float32,
    ) * MM
    root_loaded = _make_stub_copy(
        cart, cp_loaded, "308.loaded.0", case_co=bad_case_co, bullet_co=bad_bullet_co, bullet_z_mm=cart.oal_max + 2.0 - 20.0
    )

    # Fired copy with wildly out-of-band dimensions — must be completely ignored.
    fired_case_co = np.array([[99.0, 0.0, 0.1], [0.0, 0.0, 99.0]], dtype=np.float32) * MM
    root_fired = _make_stub_copy(cart, cp_fired, "308.fired.0", case_co=fired_case_co)

    # Bullet-only copy — bullet dia measured (in-band), OAL must NOT be measured.
    good_bullet_co = np.array([[cart.bullet.dia / 2, 0.0, 1.0], [0.0, 0.0, 999.0]], dtype=np.float32) * MM
    root_bullet = _make_stub_copy(cart, cp_bullet, "308.bullet.0", bullet_co=good_bullet_co, bullet_z_mm=0.0)

    # Case-only copy — case measured (in-band), no bullet.
    good_case_co = np.array([[cart.case.rim_dia / 2, 0.0, 0.1], [0.0, 0.0, cart.case.length]], dtype=np.float32) * MM
    root_case = _make_stub_copy(cart, cp_case, "308.case.0", case_co=good_case_co)

    stats = {
        "copies": [
            (cart, cp_fired, root_fired),
            (cart, cp_loaded, root_loaded),
            (cart, cp_bullet, root_bullet),
            (cart, cp_case, root_case),
        ]
    }
    got = scene_mod.dimension_report([cart], stats)
    expected = _baseline_dimension_report([cart], stats)
    assert got == expected
    # 3 non-fired copies counted, 4 out-of-band measurements from loaded copy only.
    assert f"| {cart.name} | 3 |" in got
    assert "| 4 | none |" in got
    assert "Copies outside their band: 4." in got


def test_empty_rim_mask_raises_value_error():
    """When no case vertex has z < cp.case.rim_thickness * MM, ValueError is raised like baseline."""
    cart = CARTS[0]
    cp = variation.realize(cart, 42, "case")
    # All vertices strictly above rim_thickness.
    case_co = np.array(
        [
            [cart.case.rim_dia / 2, 0.0, cp.case.rim_thickness + 0.5],
            [0.0, 0.0, cart.case.length],
        ],
        dtype=np.float32,
    ) * MM
    root = _make_stub_copy(cart, cp, f"{cart.key}.case.0", case_co=case_co)
    stats = {"copies": [(cart, cp, root)]}

    for fn in (_baseline_dimension_report, scene_mod.dimension_report):
        try:
            fn([cart], stats)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{fn.__name__} did not raise ValueError on empty rim mask")


def test_empty_stats_and_multi_cartridge_grouping():
    """Verify empty stats and out-of-order multi-cartridge copy grouping."""
    got_empty = scene_mod.dimension_report(CARTS[:2], {})
    assert got_empty == _baseline_dimension_report(CARTS[:2], {})
    assert "Copies outside their band: 0." in got_empty

    stats = _build_synthetic_catalog_stats(CARTS[:3], copies_per_kind=2, segments=32)
    # Reverse copy order to verify grouping does not depend on input ordering.
    stats["copies"] = list(reversed(stats["copies"]))
    got = scene_mod.dimension_report(CARTS[:3], stats)
    expected = _baseline_dimension_report(CARTS[:3], stats)
    assert got == expected


def test_float32_buffer_reuse_and_no_float64_reads():
    """Verify foreach_get always receives float32 views and reuses the allocated buffer."""
    stats = _build_synthetic_catalog_stats(CARTS[:3], copies_per_kind=2, segments=32)
    scene_mod.dimension_report(CARTS[:3], stats)

    dtypes = []
    buf_ids = []
    for _c2, cp, root in stats["copies"]:
        if cp.kind == "fired":
            continue
        for child in root.children:
            dtypes.extend(child.data.vertices.get_dtypes)
            buf_ids.extend(child.data.vertices.get_buf_ids)

    assert len(dtypes) > 10
    assert all(dt == np.float32 for dt in dtypes), f"Expected all float32 reads, got {set(dtypes)}"
    # Buffer only grows when a larger mesh is encountered, so unique backing buffers << total reads.
    assert len(set(buf_ids)) < len(buf_ids) / 2, f"Buffer was not reused: {len(set(buf_ids))} unique for {len(buf_ids)} reads"


def test_full_catalog_equivalence_and_precision():
    """Verify exact report match and sub-micrometer numerical equivalence across all 9 cartridges."""
    stats = _build_synthetic_catalog_stats(CARTS, copies_per_kind=2, segments=64)
    got = scene_mod.dimension_report(CARTS, stats)
    expected = _baseline_dimension_report(CARTS, stats)
    assert got == expected

    # Measure max absolute difference in mm between baseline _rz and optimized math.
    max_diff_mm = 0.0
    co_buf = None
    for _cart, cp, root in stats["copies"]:
        if cp.kind == "fired":
            continue
        parts = {ob.name.rsplit(".", 1)[1]: ob for ob in root.children}
        if "case" in parts:
            r_b, z_b = _baseline_rz(parts["case"].data)
            len_b = float(z_b.max())
            rim_b = 2 * float(r_b[z_b < cp.case.rim_thickness].max())

            co, co_buf = scene_mod._verts_co_f32(parts["case"].data, co_buf)
            z = co[:, 2]
            len_o = float(z.max()) / MM
            rim_xy = co[z < np.float32(cp.case.rim_thickness * MM), :2]
            rim_o = 2.0 * math.sqrt(float((rim_xy[:, 0] ** 2 + rim_xy[:, 1] ** 2).max())) / MM

            max_diff_mm = max(max_diff_mm, abs(len_b - len_o), abs(rim_b - rim_o))
        if "bullet" in parts:
            r_b, z_b = _baseline_rz(parts["bullet"].data)
            bdia_b = 2 * float(r_b.max())
            zmax_b = float(z_b.max())

            co, co_buf = scene_mod._verts_co_f32(parts["bullet"].data, co_buf)
            bdia_o = 2.0 * math.sqrt(float((co[:, 0] ** 2 + co[:, 1] ** 2).max())) / MM
            zmax_o = float(co[:, 2].max()) / MM

            max_diff_mm = max(max_diff_mm, abs(bdia_b - bdia_o), abs(zmax_b - zmax_o))

    assert max_diff_mm < 1e-5, f"Max numerical difference {max_diff_mm:.3e} mm exceeded 1e-5 mm"


def test_real_blender_mesh_foreach_get():
    """When running inside Blender, verify _verts_co_f32 and dimension_report on real bpy meshes."""
    if not HAS_BPY:
        return
    import bpy

    cart = next(c for c in CARTS if c.key == "9mm")
    cp = variation.realize(cart, variation.copy_seed(1, cart.key, "loaded", 0), "loaded")
    me_case = mesh_mod.lathe("test_case", profiles.refine(profiles.case_profile(cp.case), 0.6), 64)
    me_bul = mesh_mod.lathe("test_bullet", profiles.refine(profiles.bullet_profile(cp.bullet), 0.6), 64)
    ob_case = bpy.data.objects.new("9mm.loaded.0.case", me_case)
    ob_bul = bpy.data.objects.new("9mm.loaded.0.bullet", me_bul)
    ob_bul.location.z = (cp.case.length - cp.seat_depth) * MM
    root = _StubObject("9mm.loaded.0", children=[ob_case, ob_bul])
    stats = {"copies": [(cart, cp, root)], "headstamp": {"9mm": {"TEST"}}}

    try:
        got = scene_mod.dimension_report([cart], stats)
        expected = _baseline_dimension_report([cart], stats)
        assert got == expected
        assert "Copies outside their band: 0." in got
    finally:
        bpy.data.objects.remove(ob_case)
        bpy.data.objects.remove(ob_bul)
        bpy.data.meshes.remove(me_case)
        bpy.data.meshes.remove(me_bul)


def run_benchmark(copies_per_kind: int = 7, segments: int = 128, repeats: int = 5):
    """Benchmark runtime and peak traced memory against the baseline implementation."""
    stats = _build_synthetic_catalog_stats(CARTS, copies_per_kind=copies_per_kind, segments=segments)
    total_verts = sum(
        len(ch.data.vertices)
        for _c, cp, root in stats["copies"]
        if cp.kind != "fired"
        for ch in root.children
    )

    # Warmup & correctness check
    rep_base = _baseline_dimension_report(CARTS, stats)
    rep_opt = scene_mod.dimension_report(CARTS, stats)
    assert rep_opt == rep_base

    base_times, opt_times = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _baseline_dimension_report(CARTS, stats)
        base_times.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        scene_mod.dimension_report(CARTS, stats)
        opt_times.append((time.perf_counter() - t0) * 1000.0)

    tracemalloc.start()
    _baseline_dimension_report(CARTS, stats)
    _, base_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    scene_mod.dimension_report(CARTS, stats)
    _, opt_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    med_base = statistics.median(base_times)
    med_opt = statistics.median(opt_times)
    speedup = med_base / med_opt if med_opt > 0 else float("inf")
    print(
        f"Benchmark ({len(CARTS)} cartridges, {total_verts:,} non-fired vertices):\n"
        f"  Baseline : {med_base:7.2f} ms median | peak tracemalloc {base_peak / (1024 * 1024):6.2f} MiB\n"
        f"  Optimized: {med_opt:7.2f} ms median | peak tracemalloc {opt_peak / (1024 * 1024):6.2f} MiB\n"
        f"  Speedup  : {speedup:6.2f}x"
    )
    assert med_opt < med_base, f"Expected speedup, got opt={med_opt:.2f}ms >= base={med_base:.2f}ms"


if __name__ == "__main__":
    tests = [
        test_case_length_rim_bullet_and_oal_in_band,
        test_out_of_band_and_copy_kinds,
        test_empty_rim_mask_raises_value_error,
        test_empty_stats_and_multi_cartridge_grouping,
        test_float32_buffer_reuse_and_no_float64_reads,
        test_full_catalog_equivalence_and_precision,
        test_real_blender_mesh_foreach_get,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    if "--benchmark" in sys.argv:
        run_benchmark()
    print(f"All {len(tests)} tests passed.")
