"""Regression tests for cached 2D glyph outlines and BMesh extrusion. Runs inside Blender:

    blender --background --factory-startup --python tests/test_glyph_cache.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix  # noqa: E402

from cartridges import specs, variation  # noqa: E402
from cartridges.blender import mesh, scene  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def clear_glyph_caches():
    mesh._glyph_2d_cache.clear()
    mesh._glyph_resolved_cache.clear()
    mesh._glyph_width_cache.clear()


class _BpyProxy:
    """Proxy around ``bpy`` that counts scene depsgraph rebuilds and scene collection links."""

    def __init__(self, real_bpy):
        self._real = real_bpy
        self.depsgraph_calls = 0
        self.scene_links = 0

    def __getattr__(self, name):
        if name == "context":
            return _ContextProxy(self._real.context, self)
        return getattr(self._real, name)


class _ContextProxy:
    def __init__(self, real_ctx, root):
        self._real = real_ctx
        self._root = root

    def evaluated_depsgraph_get(self):
        self._root.depsgraph_calls += 1
        return self._real.evaluated_depsgraph_get()

    @property
    def scene(self):
        return _SceneProxy(self._real.scene, self._root)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _SceneProxy:
    def __init__(self, real_scene, root):
        self._real = real_scene
        self._root = root

    @property
    def collection(self):
        return _CollectionProxy(self._real.collection, self._root)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _CollectionProxy:
    def __init__(self, real_coll, root):
        self._real = real_coll
        self._root = root

    @property
    def objects(self):
        return _CollectionObjectsProxy(self._real.objects, self._root)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _CollectionObjectsProxy:
    def __init__(self, real_objs, root):
        self._real = real_objs
        self._root = root

    def link(self, ob):
        self._root.scene_links += 1
        return self._real.link(ob)

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_zero_depsgraph_and_no_orphans():
    clear_glyph_caches()
    proxy = _BpyProxy(bpy)
    orig_bpy = mesh.bpy
    curves_before = len(bpy.data.curves)
    objects_before = len(bpy.data.objects)
    scenes_before = len(bpy.data.scenes)
    scene_objs_before = list(bpy.context.scene.collection.objects)

    mesh.bpy = proxy
    try:
        # Direct _glyph call
        me = mesh._glyph("A", 1.2, 0.3, 0.02)
        check(mesh._is_manifold(me) and mesh.crossings(me) == 0, "_glyph produces manifold solid with 0 crossings")
        bpy.data.meshes.remove(me)

        # Full headstamp_tools across all cartridges (centerfire + rimfire)
        for cart in specs.load_all():
            cp = variation.realize(cart, variation.copy_seed(1, cart.key, "case", 0), "case")
            tools, _ = mesh.headstamp_tools(cart, cp, random.Random(cp.headstamp_seed))
            for tool, _ in tools:
                check(mesh._is_manifold(tool) and mesh.crossings(tool) == 0, f"{cart.key} {tool.name} manifold & 0 crossings")
                bpy.data.meshes.remove(tool)
    finally:
        mesh.bpy = orig_bpy

    check(proxy.depsgraph_calls == 0, f"zero evaluated_depsgraph_get() calls (got {proxy.depsgraph_calls})")
    check(proxy.scene_links == 0, f"zero bpy.context.scene.collection.objects.link() calls (got {proxy.scene_links})")
    check(list(bpy.context.scene.collection.objects) == scene_objs_before, "scene collection objects unchanged")
    check(len(bpy.data.curves) == curves_before, f"no orphan curves ({curves_before} -> {len(bpy.data.curves)})")
    check(len(bpy.data.objects) == objects_before, f"no orphan objects ({objects_before} -> {len(bpy.data.objects)})")
    check(len(bpy.data.scenes) == scenes_before, f"no orphan scenes ({scenes_before} -> {len(bpy.data.scenes)})")


def test_cache_hits_under_depth_jitter():
    clear_glyph_caches()
    orig_convert = mesh._convert_glyph_2d
    calls = []

    def tracked_convert(ch, offset_ratio=0.0, font=mesh._DEFAULT_FONT):
        calls.append((font, ch, offset_ratio))
        return orig_convert(ch, offset_ratio, font)

    mesh._convert_glyph_2d = tracked_convert
    try:
        cap = 1.25
        offset = 0.02 * cap
        # First pass populates cache for ("9", 0.0), ("9", 0.02), ("M", 0.0), ("M", 0.02)
        placed_a = [("9", Matrix.Translation((-1.0, 0.0, 0.0)), -0.028), ("M", Matrix.Translation((1.0, 0.0, 0.0)), 0.017)]
        me_a = mesh._layer(placed_a, cap, 0.30, offset, 0.16, "_jitter_a")
        first_calls = len(calls)
        check(first_calls == 4, f"initial 2 chars with non-zero offset convert 4 keys (plain+offset each), got {first_calls}")

        # Varying extra depth jitter on the same characters & offset_ratio must produce 0 additional conversions
        z_spans = []
        for idx, extra in enumerate((-0.035, -0.012, 0.0, 0.019, 0.033)):
            placed = [("9", Matrix.Identity(4), extra)]
            me = mesh._layer(placed, cap, 0.30, offset, 0.16, f"_jitter_{idx}")
            zs = [v.co.z / mesh.MM for v in me.vertices]
            z_spans.append(max(zs) - min(zs))
            check(mesh._is_manifold(me) and mesh.crossings(me) == 0, f"jitter extra={extra:+.3f} manifold & 0 crossings")
            bpy.data.meshes.remove(me)
        bpy.data.meshes.remove(me_a)

        check(len(calls) == first_calls, f"varying extra depth jitter caused 0 extra conversions ({len(calls) - first_calls})")
        expected_spans = [0.30 + 2 * abs(e) for e in (-0.035, -0.012, 0.0, 0.019, 0.033)]
        check(all(abs(a - b) < 1e-5 for a, b in zip(z_spans, expected_spans)), f"continuous depth jitter preserved ({[round(z, 4) for z in z_spans]})")

        # Multi-character rimfire string caches under the same normalized key
        me_rf1 = mesh._layer([("GF", Matrix.Identity(4), 0.0)], 2.2, 0.34, 0.02 * 2.2, 0.20, "_rf1")
        rf_calls = len(calls)
        me_rf2 = mesh._layer([("GF", Matrix.Identity(4), 0.015)], 1.8, 0.42, 0.02 * 1.8, 0.20, "_rf2")
        check(len(calls) == rf_calls, "rimfire multi-char text hits normalized cache across different cap/depth/extra")
        check(mesh._is_manifold(me_rf1) and mesh._is_manifold(me_rf2), "rimfire tools are manifold")
        bpy.data.meshes.remove(me_rf1)
        bpy.data.meshes.remove(me_rf2)
    finally:
        mesh._convert_glyph_2d = orig_convert


def test_offset_validation_and_fallback():
    clear_glyph_caches()
    plain = mesh._get_glyph_2d("A", 0.0)
    bold = mesh._get_glyph_2d("A", 0.02)
    check(bold.area > plain.area * 1.02, f"positive offset grows 2D area ({plain.area:.4f} -> {bold.area:.4f})")

    # Extreme negative offset thins glyph away -> must fall back to plain
    bad = mesh._get_glyph_2d("A", -0.5)
    check(bad is plain, "invalid extreme negative offset falls back to plain outline")


def test_reset_scene_safety():
    # Populate cache, wipe all Blender datablocks via reset_scene, then reuse cache
    carts = specs.load_all(keys=["9mm", "22LR"])
    for cart in carts:
        cp = variation.realize(cart, variation.copy_seed(1, cart.key, "case", 0), "case")
        tools, _ = mesh.headstamp_tools(cart, cp, random.Random(cp.headstamp_seed))
        for tool, _ in tools:
            bpy.data.meshes.remove(tool)

    scene.reset_scene()

    orig_convert = mesh._convert_glyph_2d
    extra_converts = 0

    def counted_convert(*a, **kw):
        nonlocal extra_converts
        extra_converts += 1
        return orig_convert(*a, **kw)

    mesh._convert_glyph_2d = counted_convert
    try:
        for cart in carts:
            cp = variation.realize(cart, variation.copy_seed(1, cart.key, "case", 0), "case")
            tools, _ = mesh.headstamp_tools(cart, cp, random.Random(cp.headstamp_seed))
            for tool, _ in tools:
                check(mesh._is_manifold(tool) and mesh.crossings(tool) == 0, f"post-reset_scene {cart.key} {tool.name} valid")
                bpy.data.meshes.remove(tool)
    finally:
        mesh._convert_glyph_2d = orig_convert

    check(extra_converts == 0, f"cache survives reset_scene with 0 reconversions (got {extra_converts})")


def _raw_signed_volume(me) -> float:
    """Signed volume directly from mesh winding without recalc_face_normals."""
    import bmesh

    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        return bm.calc_volume(signed=True)
    finally:
        bm.free()


def test_vectorized_layer_no_bmesh_and_no_temp_shapes():
    import bmesh

    # 1. Warm the glyph cache across all cartridges and makers.
    makers = specs.default_makers()
    cases = []
    for cart in specs.load_all():
        for maker in makers.for_cartridge(cart):
            cp = variation.realize(cart, variation.copy_seed(0, cart.key, maker), "case", maker=maker)
            cases.append((cart, maker, cp))
            tools, _ = mesh.headstamp_tools(cart, cp, random.Random(cp.headstamp_seed))
            for t, _ in tools:
                bpy.data.meshes.remove(t)

    # 2. With warm cache, headstamp_tools / _layer must make 0 bmesh.new calls and 0 temporary _shape datablocks.
    bmesh_new_calls = 0
    created_mesh_names: list[str] = []

    orig_bmesh = mesh.bmesh
    orig_bpy = mesh.bpy

    class _BmeshCounter:
        def new(self, *a, **kw):
            nonlocal bmesh_new_calls
            bmesh_new_calls += 1
            return orig_bmesh.new(*a, **kw)

        def __getattr__(self, name):
            return getattr(orig_bmesh, name)

    class _MeshesTracker:
        def __init__(self, real):
            self._real = real

        def new(self, name):
            created_mesh_names.append(name)
            return self._real.new(name)

        def __getattr__(self, name):
            return getattr(self._real, name)

    class _DataTracker:
        def __init__(self, real):
            self._real = real

        @property
        def meshes(self):
            return _MeshesTracker(self._real.meshes)

        def __getattr__(self, name):
            return getattr(self._real, name)

    class _BpyTracker:
        def __init__(self, real):
            self._real = real

        @property
        def data(self):
            return _DataTracker(self._real.data)

        def __getattr__(self, name):
            return getattr(self._real, name)

    bad_tools = []
    mesh.bmesh = _BmeshCounter()
    mesh.bpy = _BpyTracker(orig_bpy)
    try:
        for cart, maker, cp in cases:
            tools, _ = mesh.headstamp_tools(cart, cp, random.Random(cp.headstamp_seed))
            for tool, _ in tools:
                # Pause counter while running test assertions (_is_manifold/crossings use bmesh.new).
                mesh.bmesh = orig_bmesh
                ok = mesh._is_manifold(tool) and mesh.crossings(tool) == 0 and _raw_signed_volume(tool) > 0.0
                mesh.bmesh = _BmeshCounter()
                if not ok:
                    bad_tools.append(f"{cart.key}/{maker}/{tool.name}")
                orig_bpy.data.meshes.remove(tool)

        # Empty layer and thinned-away shapes return empty meshes cleanly without bmesh.new.
        me_empty = mesh._layer([], 1.2, 0.3, 0.0, 0.15, "_empty_layer")
        check(len(me_empty.vertices) == 0 and len(me_empty.polygons) == 0, "empty placed returns empty mesh")
        orig_bpy.data.meshes.remove(me_empty)

        thinned = [
            (("disc", 0.05), Matrix.Identity(4), 0.0),
            (("annulus", 0.10, 0.14), Matrix.Identity(4), 0.0),
            (("plus", 0.05, 0.02), Matrix.Identity(4), 0.0),
        ]
        me_thinned = mesh._layer(thinned, 1.2, 0.3, -0.04, 0.15, "_thinned_layer")
        check(len(me_thinned.vertices) == 0 and len(me_thinned.polygons) == 0, "all-thinned layer returns empty mesh")
        orig_bpy.data.meshes.remove(me_thinned)

        # Direct _glyph and _shape_mesh use _mesh_from_arrays with 0 bmesh.new calls.
        for label, m in [
            ("glyph", mesh._glyph("A", 1.2, 0.3, 0.0)),
            ("annulus", mesh._shape_mesh(("annulus", 0.40, 0.55), 1.0, 0.3, 0.0)),
            ("disc", mesh._shape_mesh(("disc", 0.16), 1.0, 0.3, 0.0)),
            ("plus", mesh._shape_mesh(("plus", 0.27, 0.075), 1.0, 0.3, 0.0)),
        ]:
            mesh.bmesh = orig_bmesh
            ok_s = m is not None and mesh._is_manifold(m) and mesh.crossings(m) == 0 and _raw_signed_volume(m) > 0.0
            mesh.bmesh = _BmeshCounter()
            check(ok_s, f"direct {label} is manifold, 0 crossings, outward winding")
            if m is not None:
                orig_bpy.data.meshes.remove(m)

        # Negative-determinant custom transform preserves outward normals (positive signed volume).
        mirror_x = Matrix.Diagonal((-1.0, 1.0, 1.0, 1.0))
        mirrored_placed = [
            ("A", Matrix.Translation((-2.0, 0.0, 0.0)) @ mirror_x, 0.0),
            (("annulus", 0.40, 0.55), Matrix.Translation((0.0, 0.0, 0.0)) @ mirror_x, 0.0),
            (("disc", 0.16), Matrix.Translation((2.0, 0.0, 0.0)) @ mirror_x, 0.0),
            (("plus", 0.27, 0.075), Matrix.Translation((4.0, 0.0, 0.0)) @ mirror_x, 0.0),
        ]
        me_mir = mesh._layer(mirrored_placed, 1.2, 0.3, 0.0, 0.15, "_mirrored_layer")
        mesh.bmesh = orig_bmesh
        mir_ok = mesh._is_manifold(me_mir) and mesh.crossings(me_mir) == 0 and _raw_signed_volume(me_mir) > 0.0
        mesh.bmesh = _BmeshCounter()
        check(mir_ok, "negative-determinant transform in _layer keeps outward winding, manifold, 0 crossings")
        orig_bpy.data.meshes.remove(me_mir)
    finally:
        mesh.bmesh = orig_bmesh
        mesh.bpy = orig_bpy

    temp_shapes = [n for n in created_mesh_names if n == "_shape"]
    # Note: 3 direct _shape_mesh calls above legitimately create "_shape" meshes; check headstamp_tools created 0.
    layer_temp_shapes = [n for n in created_mesh_names[: len(cases) * 2] if n == "_shape"]
    check(bmesh_new_calls == 0, f"zero bmesh.new calls in vectorized _layer/_glyph/_shape_mesh (got {bmesh_new_calls})")
    check(len(layer_temp_shapes) == 0, f"zero temporary _shape datablocks in headstamp_tools (got {layer_temp_shapes})")
    check(len(temp_shapes) == 3, f"only direct _shape_mesh calls created _shape datablocks (got {len(temp_shapes)})")
    check(not bad_tools, f"all {len(cases)} cartridge/maker tool sets manifold, 0 crossings, positive volume (bad={bad_tools})")


def main():
    test_zero_depsgraph_and_no_orphans()
    test_cache_hits_under_depth_jitter()
    test_offset_validation_and_fallback()
    test_reset_scene_safety()
    test_vectorized_layer_no_bmesh_and_no_temp_shapes()
    print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
    sys.exit(1 if FAILS else 0)


main()
