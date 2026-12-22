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
        self.scenes_created: list[str] = []

    def __getattr__(self, name):
        if name == "context":
            return _ContextProxy(self._real.context, self)
        if name == "data":
            return _DataProxy(self._real.data, self)
        return getattr(self._real, name)


class _DataProxy:
    def __init__(self, real_data, root):
        self._real = real_data
        self._root = root

    @property
    def scenes(self):
        return _ScenesProxy(self._real.scenes, self._root)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _ScenesProxy:
    def __init__(self, real_scenes, root):
        self._real = real_scenes
        self._root = root

    def new(self, name):
        self._root.scenes_created.append(name)
        return self._real.new(name)

    def __contains__(self, item):
        return item in self._real

    def __iter__(self):
        return iter(self._real)

    def __len__(self):
        return len(self._real)

    def __getattr__(self, name):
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

    def __setattr__(self, name, value):
        if name in ("_real", "_root"):
            super().__setattr__(name, value)
        else:
            setattr(self._real, name, value)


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


def test_seam_matching_boundary_bins_and_collisions():
    rng = np.random.default_rng(42)
    n = 512
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    r = 0.005
    b_co = np.column_stack((r * np.cos(angles), r * np.sin(angles), np.full(n, 0.0004)))
    perm = rng.permutation(n)
    h_co = b_co[perm].copy()

    # Exact permutation match (fast quantized path).
    matched = mesh._match_seam_vertices(h_co, b_co)
    check(matched is not None and np.array_equal(matched, perm), "seam matching: exact 512-vertex permutation matches")

    # Vertices straddling 1e-5 m quantization bin boundaries within 1e-6 m tolerance.
    b_edge = np.array(
        [
            [0.46e-5, 0.0, 0.0004],
            [1.47e-5, 0.48e-5, 0.0004],
            [-0.46e-5, -1.49e-5, 0.0004],
            [0.004, 0.002, 0.0004],
        ],
        dtype=np.float64,
    )
    h_edge = np.array(
        [
            [0.54e-5, 0.0, 0.0004],  # crosses +0.5e-5 bin boundary, dist = 0.8e-6 <= 1e-6
            [1.52e-5, 0.52e-5, 0.0004],  # crosses x and y bin boundaries, dist = ~0.64e-6 <= 1e-6
            [-0.53e-5, -1.52e-5, 0.0004],  # crosses negative bin boundaries, dist = ~0.76e-6 <= 1e-6
            [0.004, 0.002, 0.0004],
        ],
        dtype=np.float64,
    )
    perm_e = np.array([2, 0, 3, 1])
    matched_e = mesh._match_seam_vertices(h_edge[perm_e], b_edge)
    check(
        matched_e is not None and np.array_equal(matched_e, perm_e),
        "seam matching: vertices straddling 1e-5 m bin boundaries within 1e-6 m match via exact fallback",
    )

    # Same-bin collisions (two body vertices in the same 1e-5 m bin, 3e-6 m apart) with 5e-7 m jitter.
    b_col = np.array(
        [
            [0.001000, 0.002000, 0.0004],
            [0.001003, 0.002000, 0.0004],
            [0.003000, 0.002000, 0.0004],
        ],
        dtype=np.float64,
    )
    h_col = np.array(
        [
            [0.0010034, 0.0020001, 0.0004],  # matches b_col[1]
            [0.0030000, 0.0020000, 0.0004],  # matches b_col[2]
            [0.0010002, 0.0019998, 0.0004],  # matches b_col[0]
        ],
        dtype=np.float64,
    )
    matched_c = mesh._match_seam_vertices(h_col, b_col)
    check(
        matched_c is not None and np.array_equal(matched_c, np.array([1, 2, 0])),
        "seam matching: same-bin colliding vertices match accurately via exact fallback",
    )

    # Out-of-tolerance (> 1e-6 m) rejected.
    h_bad = b_edge.copy()
    h_bad[0, 0] += 1.2e-6
    check(mesh._match_seam_vertices(h_bad, b_edge) is None, "seam matching: rejects > 1e-6 m displacement")

    # Non-bijective (duplicate head vertex) rejected.
    h_dup = b_edge.copy()
    h_dup[1] = b_edge[0]
    check(mesh._match_seam_vertices(h_dup, b_edge) is None, "seam matching: rejects non-bijective duplicate")

    # Large coordinates (> 10.5 m) exercise structured-key fallback.
    b_far = b_edge + 25.0
    h_far = h_edge[perm_e] + 25.0
    matched_far = mesh._match_seam_vertices(h_far, b_far)
    check(
        matched_far is not None and np.array_equal(matched_far, perm_e),
        "seam matching: large-coordinate structured-key path matches",
    )


def _ref_boundary_half_edges(lv: np.ndarray, ls: np.ndarray, lt: np.ndarray, seam_mask: np.ndarray) -> set[tuple[int, int]]:
    if not ls.size:
        return set()
    poly_seam = np.add.reduceat(seam_mask[lv].astype(np.int32), ls) >= 2
    cand: set[tuple[int, int]] = set()
    for p in np.nonzero(poly_seam)[0]:
        s = int(ls[p])
        t = int(lt[p])
        ring = lv[s : s + t]
        for i in range(t):
            u = int(ring[i])
            v = int(ring[(i + 1) % t])
            if seam_mask[u] and seam_mask[v]:
                cand.add((u, v))
    return {e for e in cand if (e[1], e[0]) not in cand}


def test_vectorized_boundary_half_edges_equivalence():
    # Empty input.
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_mask = np.empty(0, dtype=bool)
    check(
        mesh._boundary_half_edges(empty_i32, empty_i32, empty_i32, empty_mask) == set(),
        "_boundary_half_edges: empty input returns empty set",
    )

    # Synthetic mixed tri + quad mesh with interior shared seam edges and open boundary seam edges.
    lv = np.array([0, 1, 2, 3, 1, 4, 5, 2, 2, 5, 6], dtype=np.int32)
    ls = np.array([0, 4, 8], dtype=np.int32)
    lt = np.array([4, 4, 3], dtype=np.int32)
    seam_mask = np.array([False, True, True, False, True, True, False], dtype=bool)
    got = mesh._boundary_half_edges(lv, ls, lt, seam_mask)
    ref = _ref_boundary_half_edges(lv, ls, lt, seam_mask)
    check(got == ref and len(got) > 0, f"_boundary_half_edges: synthetic tri/quad matches reference ({got})")

    # Real sliced cartridge body submeshes (centerfire 9mm + rimfire 22LR) with open seam boundary loops.
    for key in ("9mm", "22LR"):
        cart = specs.load_all(keys=[key])[0]
        cp = variation.realize(cart, variation.copy_seed(1, key, "loaded", 0), "loaded")
        c = cp.case
        prof = scene.profiles.refine(scene.profiles.case_profile(c, cp.crimp), mesh.FINE_STEP, outside_only=True)
        segs = scene._fine_segments(mesh.CASE_SEGMENTS, max(c.rim_dia, c.base_dia) / 2)
        me = mesh.lathe(f"_bhe_{key}", prof, segs)
        try:
            co, mlv, mls, mlt, _ = mesh._mesh_arrays(me)
            z_cut = np.float32(0.4 * mesh.MM)
            v_low = co[:, 2] <= z_cut
            head_mask = np.add.reduceat(v_low[mlv].astype(np.int32), mls) > 0
            body_idx = np.nonzero(~head_mask)[0]
            b_lt = mlt[body_idx]
            b_ls = np.empty(body_idx.size, dtype=np.int32)
            b_ls[0] = 0
            np.cumsum(b_lt[:-1], out=b_ls[1:])
            total_l = int(b_ls[-1] + b_lt[-1])
            l_ids = np.repeat(mls[body_idx], b_lt) + (np.arange(total_l, dtype=np.int32) - np.repeat(b_ls, b_lt))
            b_lv = mlv[l_ids]
            h_idx = np.nonzero(head_mask)[0]
            h_lt = mlt[h_idx]
            h_ls = np.empty(h_idx.size, dtype=np.int32)
            h_ls[0] = 0
            np.cumsum(h_lt[:-1], out=h_ls[1:])
            h_total = int(h_ls[-1] + h_lt[-1])
            h_lids = np.repeat(mls[h_idx], h_lt) + (np.arange(h_total, dtype=np.int32) - np.repeat(h_ls, h_lt))
            b_used = np.zeros(len(co), dtype=bool)
            b_used[b_lv] = True
            h_used = np.zeros(len(co), dtype=bool)
            h_used[mlv[h_lids]] = True
            smask = b_used & h_used
            got_m = mesh._boundary_half_edges(b_lv, b_ls, b_lt, smask)
            ref_m = _ref_boundary_half_edges(b_lv, b_ls, b_lt, smask)
            check(
                got_m == ref_m and len(got_m) > 0,
                f"_boundary_half_edges: {key} open seam matches pure-Python reference ({len(got_m)} edges)",
            )
        finally:
            bpy.data.meshes.remove(me)


def test_scoped_scratch_scene_reuse_and_cleanup():
    proxy = _BpyProxy(bpy)
    orig_mesh_bpy = mesh.bpy
    orig_scene_bpy = scene.bpy
    scenes_before = len(bpy.data.scenes)
    objects_before = len(bpy.data.objects)
    meshes_before = len(bpy.data.meshes)

    mesh.bpy = proxy
    scene.bpy = proxy
    try:
        # 1. Re-entrant context manager creates one scene and removes it on outer exit.
        with mesh.headstamp_scratch_scene() as sc_outer:
            with mesh.headstamp_scratch_scene() as sc_inner:
                check(sc_outer is sc_inner, "headstamp_scratch_scene: nested entry reuses same scene")
                check(len(proxy.scenes_created) == 1, f"headstamp_scratch_scene: 1 scene created on nested entry (got {len(proxy.scenes_created)})")
            check(sc_outer.name in bpy.data.scenes, "headstamp_scratch_scene: scene stays alive after inner exit")
        check(len(bpy.data.scenes) == scenes_before, "headstamp_scratch_scene: scene removed on outer exit")

        # 2. build_layout creates only a single _headstamp_scratch scene across 21 cases.
        proxy.scenes_created.clear()
        carts = specs.load_all(keys=["22LR"])
        scene.build_layout(carts, seed=1)
        scratch_creations = [n for n in proxy.scenes_created if n == "_headstamp_scratch"]
        check(
            len(scratch_creations) == 1,
            f"build_layout creates exactly 1 _headstamp_scratch scene across 21 cases (got {len(scratch_creations)})",
        )
        check(len(bpy.data.scenes) == scenes_before, "build_layout leaves zero orphan scenes")

        # 3. Exception inside headstamp_scratch_scene + stamp_headstamp cleans up everything.
        proxy.scenes_created.clear()
        orig_apply = mesh.apply_boolean
        objs_pre_err = len(bpy.data.objects)
        meshes_pre_err = len(bpy.data.meshes)
        cart9 = specs.load_all(keys=["9mm"])[0]
        cp9 = variation.realize(cart9, variation.copy_seed(1, "9mm", "case", 0), "case")
        prof = scene.profiles.refine(scene.profiles.case_profile(cp9.case, cp9.crimp), scene.REFINE, outside_only=True)
        me_err = mesh.lathe("_err_case", prof, mesh.CASE_SEGMENTS)
        tools_err, region_err = mesh.headstamp_tools(cart9, cp9, scene.random.Random(cp9.headstamp_seed))

        def boom(*a, **kw):
            raise RuntimeError("injected boolean failure")

        mesh.apply_boolean = boom
        raised = False
        try:
            with mesh.headstamp_scratch_scene():
                mesh.stamp_headstamp(me_err, tools_err, region=region_err, case=cp9.case)
        except RuntimeError:
            raised = True
        finally:
            mesh.apply_boolean = orig_apply
            if me_err.name in bpy.data.meshes:
                bpy.data.meshes.remove(me_err)

        check(raised, "exception inside stamp_headstamp propagated cleanly")
        check(len(bpy.data.scenes) == scenes_before, "exception cleanup: zero orphan scenes")
        check(len(bpy.data.objects) == objs_pre_err, f"exception cleanup: zero orphan objects ({objs_pre_err} -> {len(bpy.data.objects)})")
        check(len(bpy.data.meshes) == meshes_pre_err, f"exception cleanup: zero orphan meshes ({meshes_pre_err} -> {len(bpy.data.meshes)})")
        check(mesh._active_scratch_scene is None and mesh._scratch_scene_depth == 0, "exception cleanup: scratch scene state reset")
    finally:
        mesh.bpy = orig_mesh_bpy
        scene.bpy = orig_scene_bpy


def test_render_details_scratch_primers_and_cleanup():
    scene.reset_scene("eevee")
    main = bpy.data.collections.new("Cartridges")
    bpy.context.scene.collection.children.link(main)
    # Sentinel object/mesh in Cartridges to ensure render_details never frees layout data.
    sentinel_me = bpy.data.meshes.new("_sentinel_layout_mesh")
    sentinel_ob = bpy.data.objects.new("_sentinel_layout_ob", sentinel_me)
    main.objects.link(sentinel_ob)
    cam_data = bpy.data.cameras.new("Cam_Overview")
    cam_ob = bpy.data.objects.new("Cam_Overview", cam_data)
    bpy.context.scene.collection.objects.link(cam_ob)
    bpy.context.scene.camera = cam_ob
    bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = 1280, 720
    main.hide_render = False

    carts = specs.load_all()
    seed = 1
    expected_unfired_keys = set()
    for cart in carts:
        if cart.case.rimfire:
            continue
        cp_l = variation.realize(cart, variation.copy_seed(seed, cart.key, "lineup"), "loaded")
        cp_h = variation.realize(cart, variation.copy_seed(seed, cart.key, "head"), "case")
        expected_unfired_keys.add((cart.key, cp_l.case.primer_cup))
        expected_unfired_keys.add((cart.key, cp_h.case.primer_cup))

    proxy = _BpyProxy(bpy)
    orig_mesh_bpy = mesh.bpy
    orig_scene_bpy = scene.bpy
    orig_render = scene.render
    orig_primer = scene.primer_mesh

    scenes_before = len(bpy.data.scenes)
    objects_before = len(bpy.data.objects)
    meshes_before = len(bpy.data.meshes)
    lights_before = len(bpy.data.lights)
    cameras_before = len(bpy.data.cameras)
    colls_before = len(bpy.data.collections)

    unfired_builds = 0
    fired_builds = 0
    rendered_files: list[str] = []

    def tracked_primer(cart, cp=None, name=None, metal=None):
        nonlocal unfired_builds, fired_builds
        res = orig_primer(cart, cp=cp, name=name, metal=metal)
        if res is not None:
            if cp is None:
                unfired_builds += 1
            else:
                fired_builds += 1
        return res

    def fake_render(path, samples=None):
        rendered_files.append(Path(path).name)

    mesh.bpy = proxy
    scene.bpy = proxy
    scene.render = fake_render
    scene.primer_mesh = tracked_primer
    try:
        scene.render_details(carts, Path("/tmp/_test_render_details"), seed=seed)

        scratch_creations = [n for n in proxy.scenes_created if n == "_headstamp_scratch"]
        check(
            len(scratch_creations) == 1,
            f"render_details creates exactly 1 _headstamp_scratch scene across 27 copies (got {len(scratch_creations)})",
        )
        check(rendered_files == ["lineup.jpg", "headstamps.jpg", "fired.jpg"], f"render_details ran all 3 passes ({rendered_files})")
        check(
            unfired_builds == len(expected_unfired_keys) and unfired_builds < 16,
            f"render_details caches unfired primers across lineup & headstamps (built {unfired_builds}, expected {len(expected_unfired_keys)}, vs 16 uncached)",
        )
        check(fired_builds == 8, f"render_details builds 8 struck fired primers (got {fired_builds})")
        check(proxy.depsgraph_calls == 0, f"render_details: zero active-scene depsgraph calls (got {proxy.depsgraph_calls})")
        temp_links = [n for n in proxy.scene_links if n.startswith("_case") or n.startswith("_tool")]
        check(len(temp_links) == 0, f"render_details: zero temporary _case/_tool scene links (got {temp_links})")
        check("_detail" not in bpy.data.collections, "render_details: _detail collection removed on exit")
        check(len(bpy.data.scenes) == scenes_before, f"render_details: zero orphan scenes ({scenes_before} -> {len(bpy.data.scenes)})")
        check(len(bpy.data.objects) == objects_before, f"render_details: zero orphan objects ({objects_before} -> {len(bpy.data.objects)})")
        check(len(bpy.data.meshes) == meshes_before, f"render_details: zero orphan meshes ({meshes_before} -> {len(bpy.data.meshes)})")
        check(len(bpy.data.lights) == lights_before, f"render_details: zero orphan lights ({lights_before} -> {len(bpy.data.lights)})")
        check(len(bpy.data.cameras) == cameras_before, f"render_details: zero orphan cameras ({cameras_before} -> {len(bpy.data.cameras)})")
        check(len(bpy.data.collections) == colls_before, f"render_details: zero orphan collections ({colls_before} -> {len(bpy.data.collections)})")
        check(sentinel_me.name in bpy.data.meshes and sentinel_ob.name in bpy.data.objects, "render_details: Cartridges sentinel preserved")
        check(main.hide_render is False, "render_details: main.hide_render restored")
        check(bpy.context.scene.camera == cam_ob, "render_details: active camera restored")
        check(
            (bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y) == (1280, 720),
            "render_details: render resolution restored",
        )

        # Verify full cache reuse (at most 8 unfired centerfire primers for 9 cartridges) when
        # lineup and headstamps share identical primer metals.
        orig_realize = scene.variation.realize
        unfired_builds = 0
        proxy.scenes_created.clear()

        def uniform_primer_realize(cart, copy_seed, kind="loaded", condition=None):
            cp = orig_realize(cart, copy_seed, kind, condition)
            cp.case.primer_cup = "brass"
            return cp

        scene.variation.realize = uniform_primer_realize
        try:
            scene.render_details(carts, Path("/tmp/_test_render_details_uniform"), seed=seed)
        finally:
            scene.variation.realize = orig_realize

        check(
            unfired_builds == 8,
            f"render_details builds exactly 8 unfired centerfire primers when metals match across passes (got {unfired_builds})",
        )
        check(len(bpy.data.meshes) == meshes_before, f"render_details uniform pass: zero orphan meshes ({meshes_before} -> {len(bpy.data.meshes)})")

        # Verify exception during render still cleans up _detail, cached primers, scratch scene, and restores state.
        for fail_on in ("lineup.jpg", "headstamps.jpg"):
            proxy.scenes_created.clear()

            def boom_render(path, samples=None):
                if Path(path).name == fail_on:
                    raise RuntimeError(f"injected render failure on {fail_on}")

            scene.render = boom_render
            raised = False
            try:
                scene.render_details(carts[:3], Path("/tmp/_test_render_details_err"), seed=seed)
            except RuntimeError:
                raised = True
            check(raised, f"render_details exception on {fail_on} propagated cleanly")
            check("_detail" not in bpy.data.collections, f"render_details error ({fail_on}): _detail collection removed")
            check(len(bpy.data.scenes) == scenes_before, f"render_details error ({fail_on}): zero orphan scenes")
            check(len(bpy.data.objects) == objects_before, f"render_details error ({fail_on}): zero orphan objects")
            check(len(bpy.data.meshes) == meshes_before, f"render_details error ({fail_on}): zero orphan meshes")
            check(len(bpy.data.lights) == lights_before, f"render_details error ({fail_on}): zero orphan lights")
            check(len(bpy.data.cameras) == cameras_before, f"render_details error ({fail_on}): zero orphan cameras")
            check(len(bpy.data.collections) == colls_before, f"render_details error ({fail_on}): zero orphan collections")
            check(
                mesh._active_scratch_scene is None and mesh._scratch_scene_depth == 0,
                f"render_details error ({fail_on}): scratch scene state reset",
            )
            check(main.hide_render is False, f"render_details error ({fail_on}): main.hide_render restored")
            check(bpy.context.scene.camera == cam_ob, f"render_details error ({fail_on}): active camera restored")
            check(
                (bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y) == (1280, 720),
                f"render_details error ({fail_on}): render resolution restored",
            )
    finally:
        mesh.bpy = orig_mesh_bpy
        scene.bpy = orig_scene_bpy
        scene.render = orig_render
        scene.primer_mesh = orig_primer


def test_slice_and_cap_head_foreach_set_and_early_return_cleanup():
    orig_bmesh = mesh.bmesh

    class _VertsProxy:
        def __init__(self, real_verts, counts):
            self._real = real_verts
            self._counts = counts

        def new(self, *a, **kw):
            self._counts["verts_new"] += 1
            return self._real.new(*a, **kw)

        def __getattr__(self, name):
            return getattr(self._real, name)

        def __getitem__(self, item):
            return self._real[item]

        def __iter__(self):
            return iter(self._real)

        def __len__(self):
            return len(self._real)

    class _FacesProxy:
        def __init__(self, real_faces, counts):
            self._real = real_faces
            self._counts = counts

        def new(self, *a, **kw):
            self._counts["faces_new"] += 1
            return self._real.new(*a, **kw)

        def __getattr__(self, name):
            return getattr(self._real, name)

        def __getitem__(self, item):
            return self._real[item]

        def __iter__(self):
            return iter(self._real)

        def __len__(self):
            return len(self._real)

    class _BMeshProxy:
        def __init__(self, real_bm, counts):
            self._real = real_bm
            self._counts = counts

        @property
        def verts(self):
            return _VertsProxy(self._real.verts, self._counts)

        @property
        def faces(self):
            return _FacesProxy(self._real.faces, self._counts)

        def from_mesh(self, *a, **kw):
            self._counts["from_mesh"] += 1
            return self._real.from_mesh(*a, **kw)

        def __getattr__(self, name):
            return getattr(self._real, name)

    class _OpsProxy:
        def __init__(self, real_ops, fail_bridge=False):
            self._real = real_ops
            self._fail_bridge = fail_bridge

        def bridge_loops(self, bm, *a, **kw):
            if self._fail_bridge:
                raise RuntimeError("injected bridge_loops failure")
            raw = bm._real if isinstance(bm, _BMeshProxy) else bm
            return self._real.bridge_loops(raw, *a, **kw)

        def recalc_face_normals(self, bm, *a, **kw):
            raw = bm._real if isinstance(bm, _BMeshProxy) else bm
            return self._real.recalc_face_normals(raw, *a, **kw)

        def __getattr__(self, name):
            return getattr(self._real, name)

    class _BmeshModuleProxy:
        def __init__(self, real_mod, counts, fail_bridge=False):
            self._real = real_mod
            self._counts = counts
            self.ops = _OpsProxy(real_mod.ops, fail_bridge=fail_bridge)

        def new(self, *a, **kw):
            return _BMeshProxy(self._real.new(*a, **kw), self._counts)

        def __getattr__(self, name):
            return getattr(self._real, name)

    for key, max_verts_new in (("9mm", 0), ("308", 0), ("22LR", 1)):
        cart = specs.load_all(keys=[key])[0]
        cp = variation.realize(cart, variation.copy_seed(1, key, "loaded", 0), "loaded")
        c = cp.case
        prof = scene.profiles.refine(scene.profiles.case_profile(c, cp.crimp), scene.REFINE, outside_only=True)
        segs = scene._fine_segments(mesh.CASE_SEGMENTS, max(c.rim_dia, c.base_dia) / 2)
        me = mesh.lathe(f"_sl_{key}", prof, segs)
        meshes_before = len(bpy.data.meshes)
        counts = {"from_mesh": 0, "verts_new": 0, "faces_new": 0}
        mesh.bmesh = _BmeshModuleProxy(orig_bmesh, counts)
        try:
            res = mesh._slice_and_cap_head(me, 0.45, 0.25)
            check(res is not None, f"_slice_and_cap_head {key} succeeded")
            check(counts["from_mesh"] == 1, f"_slice_and_cap_head {key} loaded via bm.from_mesh (got {counts['from_mesh']})")
            check(
                counts["verts_new"] <= max_verts_new,
                f"_slice_and_cap_head {key} verts.new <= {max_verts_new} (got {counts['verts_new']})",
            )
            if res is not None:
                head_me, _ = res
                bpy.data.meshes.remove(head_me)
            check(len(bpy.data.meshes) == meshes_before, f"_slice_and_cap_head {key} zero orphan meshes on normal path")

            # Early None return (boundary below tool_max_z_mm) must remove _head_sub.
            early = mesh._slice_and_cap_head(me, 0.45, 10.0)
            check(early is None, f"_slice_and_cap_head {key} early None return triggered")
            check(len(bpy.data.meshes) == meshes_before, f"_slice_and_cap_head {key} zero orphan meshes on early None return")

            # Exception inside capping must also remove _head_sub.
            if key == "9mm":
                mesh.bmesh = _BmeshModuleProxy(orig_bmesh, counts, fail_bridge=True)
                raised = False
                try:
                    mesh._slice_and_cap_head(me, 0.45, 0.25)
                except RuntimeError:
                    raised = True
                check(raised, "_slice_and_cap_head exception propagated cleanly")
                check(len(bpy.data.meshes) == meshes_before, "_slice_and_cap_head zero orphan meshes on exception")
        finally:
            mesh.bmesh = orig_bmesh
            bpy.data.meshes.remove(me)


def main():
    test_case_mesh_isolation_and_polygon_reduction()
    test_upper_body_vertices_untouched()
    test_full_mesh_fallback_stays_isolated()
    test_addon_and_layout_no_temp_scene_links()
    test_seam_matching_boundary_bins_and_collisions()
    test_vectorized_boundary_half_edges_equivalence()
    test_scoped_scratch_scene_reuse_and_cleanup()
    test_slice_and_cap_head_foreach_set_and_early_return_cleanup()
    test_render_details_scratch_primers_and_cleanup()
    print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
    sys.exit(1 if FAILS else 0)


main()
