"""Regression tests for scratch-scene boolean isolation and head-submesh slicing. Runs inside Blender:

    blender --background --factory-startup --python tests/test_headstamp_isolation.py

Verifies:
* Headstamp stamping never links temporary objects into ``bpy.context.scene.collection``
  and never triggers ``bpy.context.evaluated_depsgraph_get()`` on the active scene.
* Boolean input polygon count drops by more than 85% compared to full-mesh evaluation
  (fails if full-mesh active-scene boolean evaluation returns).
* Every stamped case (centerfire and rimfire) is watertight manifold and preserves
  untouched upper-body vertex coordinates bit-for-bit.
* Automatic fallback to full-mesh stamping still runs inside the private scratch scene
  with zero active-scene touches and zero orphan datablocks.
* ``build_layout`` and ``GUNFOOD_OT_add`` never link temporary ``_case`` or ``_tool``
  objects into ``bpy.context.scene.collection`` and leave zero orphan scenes or meshes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

import cartridges  # noqa: E402
from cartridges import specs, variation  # noqa: E402
from cartridges.blender import mesh, scene  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


class _BpyProxy:
    """Proxy around ``bpy`` that tracks active-scene depsgraph rebuilds and collection links."""

    def __init__(self, real_bpy):
        self._real = real_bpy
        self.depsgraph_calls = 0
        self.scene_links: list[str] = []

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
        self._root.scene_links.append(ob.name)
        return self._real.link(ob)

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_case_mesh_isolation_and_polygon_reduction():
    proxy = _BpyProxy(bpy)
    orig_mesh_bpy = mesh.bpy
    orig_scene_bpy = scene.bpy
    orig_apply = mesh.apply_boolean

    total_full_polys = 0
    total_bool_in_polys = 0
    bool_passes = 0

    def tracked_apply(obj, tool_me, operation, **kw):
        nonlocal total_bool_in_polys, bool_passes
        bool_passes += 1
        total_bool_in_polys += len(obj.data.polygons)
        return orig_apply(obj, tool_me, operation, **kw)

    scenes_before = len(bpy.data.scenes)
    objects_before = len(bpy.data.objects)
    meshes_before = len(bpy.data.meshes)
    scene_objs_before = list(bpy.context.scene.collection.objects)

    mesh.bpy = proxy
    scene.bpy = proxy
    mesh.apply_boolean = tracked_apply
    try:
        for cart in specs.load_all():
            cp = variation.realize(cart, variation.copy_seed(1, cart.key, "loaded", 0), "loaded")
            me, solver = scene.case_mesh(cart, cp, f"_iso_{cart.key}")
            total_full_polys += 2 * len(me.polygons)
            check(solver in ("MANIFOLD", "EXACT", "EXACT/MANIFOLD"), f"{cart.key} stamped cleanly (solver={solver})")
            check(mesh._is_manifold(me), f"{cart.key} stitched case mesh is watertight manifold")
            bpy.data.meshes.remove(me)
    finally:
        mesh.bpy = orig_mesh_bpy
        scene.bpy = orig_scene_bpy
        mesh.apply_boolean = orig_apply

    reduction = 100.0 * (1.0 - total_bool_in_polys / max(total_full_polys, 1))
    check(bool_passes == len(specs.load_all()) * 2, f"all {len(specs.load_all()) * 2} boolean passes ran (got {bool_passes})")
    check(reduction > 85.0, f"boolean input polygon count dropped by >85% ({total_bool_in_polys:,} vs {total_full_polys:,}, -{reduction:.2f}%)")
    check(proxy.depsgraph_calls == 0, f"zero active-scene evaluated_depsgraph_get() calls (got {proxy.depsgraph_calls})")
    check(len(proxy.scene_links) == 0, f"zero bpy.context.scene.collection.objects.link() calls (got {proxy.scene_links})")
    check(list(bpy.context.scene.collection.objects) == scene_objs_before, "active scene collection objects unchanged")
    check(len(bpy.data.scenes) == scenes_before, f"zero orphan scenes ({scenes_before} -> {len(bpy.data.scenes)})")
    check(len(bpy.data.objects) == objects_before, f"zero orphan objects ({objects_before} -> {len(bpy.data.objects)})")
    check(len(bpy.data.meshes) == meshes_before, f"zero orphan meshes ({meshes_before} -> {len(bpy.data.meshes)})")


def test_upper_body_vertices_untouched():
    orig_stamp = mesh.stamp_headstamp
    for key in ("9mm", "308", "22LR"):
        cart = specs.load_all(keys=[key])[0]
        cp = variation.realize(cart, variation.copy_seed(1, key, "loaded", 0), "loaded")
        before_upper = None
        after_upper = None

        def spy_stamp(me, tools, region=None, case=None):
            nonlocal before_upper, after_upper
            co = np.empty(len(me.vertices) * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            # Threshold well above cut height so every vertex here belongs strictly to the untouched body.
            z_thr = np.float32(1.0 * mesh.MM)
            before_upper = co[co[:, 2] > z_thr].copy()
            res, solver = orig_stamp(me, tools, region=region, case=case)
            co2 = np.empty(len(res.vertices) * 3, dtype=np.float32)
            res.vertices.foreach_get("co", co2)
            co2 = co2.reshape(-1, 3)
            after_upper = co2[co2[:, 2] > z_thr].copy()
            return res, solver

        mesh.stamp_headstamp = spy_stamp
        scene.stamp_headstamp = spy_stamp
        try:
            me, _ = scene.case_mesh(cart, cp, f"_body_{key}")
            bpy.data.meshes.remove(me)
        finally:
            mesh.stamp_headstamp = orig_stamp
            scene.stamp_headstamp = orig_stamp

        check(
            before_upper is not None
            and after_upper is not None
            and before_upper.shape == after_upper.shape
            and np.array_equal(before_upper, after_upper),
            f"{key} upper-body vertex coordinates are bit-for-bit identical after stamping",
        )


def test_full_mesh_fallback_stays_isolated():
    proxy = _BpyProxy(bpy)
    orig_mesh_bpy = mesh.bpy
    orig_scene_bpy = scene.bpy
    orig_slice = mesh._slice_and_cap_head

    scenes_before = len(bpy.data.scenes)
    objects_before = len(bpy.data.objects)
    meshes_before = len(bpy.data.meshes)

    mesh.bpy = proxy
    scene.bpy = proxy
    mesh._slice_and_cap_head = lambda *a, **kw: None
    try:
        for key in ("9mm", "22LR"):
            cart = specs.load_all(keys=[key])[0]
            cp = variation.realize(cart, variation.copy_seed(1, key, "case", 0), "case")
            me, solver = scene.case_mesh(cart, cp, f"_fb_{key}")
            check(solver in ("MANIFOLD", "EXACT", "EXACT/MANIFOLD"), f"fallback {key} stamped cleanly (solver={solver})")
            check(mesh._is_manifold(me), f"fallback {key} mesh is watertight manifold")
            bpy.data.meshes.remove(me)
    finally:
        mesh.bpy = orig_mesh_bpy
        scene.bpy = orig_scene_bpy
        mesh._slice_and_cap_head = orig_slice

    check(proxy.depsgraph_calls == 0, f"fallback: zero active-scene depsgraph calls (got {proxy.depsgraph_calls})")
    check(len(proxy.scene_links) == 0, f"fallback: zero active-scene collection links (got {proxy.scene_links})")
    check(len(bpy.data.scenes) == scenes_before, f"fallback: zero orphan scenes ({scenes_before} -> {len(bpy.data.scenes)})")
    check(len(bpy.data.objects) == objects_before, f"fallback: zero orphan objects ({objects_before} -> {len(bpy.data.objects)})")
    check(len(bpy.data.meshes) == meshes_before, f"fallback: zero orphan meshes ({meshes_before} -> {len(bpy.data.meshes)})")


def test_addon_and_layout_no_temp_scene_links():
    proxy = _BpyProxy(bpy)
    orig_mesh_bpy = mesh.bpy
    orig_scene_bpy = scene.bpy
    scenes_before = len(bpy.data.scenes)

    cartridges.register()
    mesh.bpy = proxy
    scene.bpy = proxy
    try:
        s = bpy.context.scene.gun_food
        s.use_overrides = False
        s.random_seed = False
        s.seed = 3
        s.cartridge = "9mm"
        s.kind = "case"
        s.count = 2
        res = bpy.ops.gunfood.add_cartridges()
        check(res == {"FINISHED"}, "GUNFOOD_OT_add succeeded with scratch-scene stamping")

        carts = specs.load_all(keys=["22LR"])
        scene.build_layout(carts, seed=1)
    finally:
        mesh.bpy = orig_mesh_bpy
        scene.bpy = orig_scene_bpy
        cartridges.unregister()

    temp_links = [n for n in proxy.scene_links if n.startswith("_case") or n.startswith("_tool")]
    check(len(temp_links) == 0, f"no temporary _case/_tool objects linked into active scene (got {temp_links})")
    check(proxy.depsgraph_calls == 0, f"zero active-scene depsgraph calls from stamping (got {proxy.depsgraph_calls})")
    check(len(bpy.data.scenes) == scenes_before, f"zero orphan scenes after add-on + build_layout ({scenes_before} -> {len(bpy.data.scenes)})")


def main():
    test_case_mesh_isolation_and_polygon_reduction()
    test_upper_body_vertices_untouched()
    test_full_mesh_fallback_stays_isolated()
    test_addon_and_layout_no_temp_scene_links()
    print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
    sys.exit(1 if FAILS else 0)


main()
