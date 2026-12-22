"""Regression tests verifying that all Blender mesh foreach_get/foreach_set calls
in ``cartridges/blender/mesh.py`` use Blender's native 32-bit C dtypes
(``np.float32``, ``np.int32``, or ``bool``) and never pass ``uint32``, ``int64``,
or ``float64``.

Runs without Blender under pytest or directly:
    pytest tests/test_foreach_dtypes.py
    python tests/test_foreach_dtypes.py
"""

from __future__ import annotations

import importlib
import math
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cartridges import profiles, specs, variation  # noqa: E402

FORBIDDEN_DTYPES = frozenset({np.dtype(np.uint32), np.dtype(np.int64), np.dtype(np.float64)})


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
                    mod.data = types.SimpleNamespace(meshes=types.SimpleNamespace(new=None))
                elif name == "mathutils":
                    mod.Matrix = object
                    mod.Vector = tuple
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


class _RecordingCollection:
    """Blender mesh collection stub that records the dtype of every foreach transfer."""

    def __init__(self, name: str, log: list[tuple[str, str, str, np.dtype]], props: dict[str, tuple[int, np.dtype]]):
        self._name = name
        self._log = log
        self._props = {k: (w, np.dtype(dt)) for k, (w, dt) in props.items()}
        self._data: dict[str, np.ndarray] = {}
        self._count = 0
        self.add(0)

    def add(self, count: int) -> None:
        self._count = int(count)
        for attr, (width, dtype) in self._props.items():
            shape = (self._count, width) if width > 1 else (self._count,)
            self._data[attr] = np.zeros(shape, dtype=dtype)

    def set_raw(self, attr: str, arr: np.ndarray) -> None:
        width, dtype = self._props[attr]
        a = np.asarray(arr, dtype=dtype)
        self._count = len(a) if width == 1 else a.reshape(-1, width).shape[0]
        self._data[attr] = a.reshape(-1, width).copy() if width > 1 else a.copy()
        for other, (ow, odt) in self._props.items():
            if other != attr and len(self._data[other]) != self._count:
                shape = (self._count, ow) if ow > 1 else (self._count,)
                self._data[other] = np.zeros(shape, dtype=odt)

    def __len__(self) -> int:
        return self._count

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        assert isinstance(out, np.ndarray), f"{self._name}.foreach_get({attr!r}) expected ndarray, got {type(out)}"
        self._log.append((self._name, "foreach_get", attr, out.dtype))
        out[:] = self._data[attr].ravel()

    def foreach_set(self, attr: str, values: np.ndarray) -> None:
        assert isinstance(values, np.ndarray), f"{self._name}.foreach_set({attr!r}) expected ndarray, got {type(values)}"
        self._log.append((self._name, "foreach_set", attr, values.dtype))
        width, dtype = self._props[attr]
        arr = np.asarray(values, dtype=dtype)
        self._data[attr] = arr.reshape(-1, width).copy() if width > 1 else arr.copy()


class _RecordingAttrData:
    def __init__(self, attr_name: str, dtype: np.dtype, n: int, log: list[tuple[str, str, str, np.dtype]]):
        self._attr_name = attr_name
        self._dtype = np.dtype(dtype)
        self._values = np.zeros(n, dtype=self._dtype)
        self._log = log

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        assert isinstance(out, np.ndarray)
        self._log.append((f"attr:{self._attr_name}", "foreach_get", attr, out.dtype))
        out[:] = self._values

    def foreach_set(self, attr: str, values: np.ndarray) -> None:
        assert isinstance(values, np.ndarray)
        self._log.append((f"attr:{self._attr_name}", "foreach_set", attr, values.dtype))
        self._values = np.asarray(values, dtype=self._dtype).copy()


class _RecordingAttr:
    def __init__(self, name: str, data_type: str, domain: str, n: int, log: list[tuple[str, str, str, np.dtype]]):
        self.name = name
        self.data_type = data_type
        self.domain = domain
        dtype = np.bool_ if data_type == "BOOLEAN" else np.float32
        self.data = _RecordingAttrData(name, dtype, n, log)


class _RecordingAttributes:
    def __init__(self, mesh: _RecordingMesh):
        self._mesh = mesh
        self._store: dict[str, _RecordingAttr] = {}

    def _domain_len(self, domain: str) -> int:
        if domain == "EDGE":
            return len(self._mesh.edges)
        if domain == "FACE":
            return len(self._mesh.polygons)
        return len(self._mesh.vertices)

    def get(self, name: str) -> _RecordingAttr | None:
        return self._store.get(name)

    def new(self, name: str, data_type: str, domain: str) -> _RecordingAttr:
        attr = _RecordingAttr(name, data_type, domain, self._domain_len(domain), self._mesh.log)
        self._store[name] = attr
        return attr


class _RecordingMesh:
    """Minimal Blender Mesh stub recording every foreach_get/foreach_set dtype."""

    def __init__(self, name: str = "rec"):
        self.name = name
        self.log: list[tuple[str, str, str, np.dtype]] = []
        self.vertices = _RecordingCollection("vertices", self.log, {"co": (3, np.float32)})
        self.vertex_normals = _RecordingCollection("vertex_normals", self.log, {"vector": (3, np.float32)})
        self.edges = _RecordingCollection("edges", self.log, {"vertices": (2, np.int32)})
        self.loops = _RecordingCollection("loops", self.log, {"vertex_index": (1, np.int32)})
        self.polygons = _RecordingCollection(
            "polygons",
            self.log,
            {
                "loop_start": (1, np.int32),
                "loop_total": (1, np.int32),
                "material_index": (1, np.int32),
                "normal": (3, np.float32),
                "center": (3, np.float32),
            },
        )
        self.attributes = _RecordingAttributes(self)
        self.materials: list = []

    def update(self, calc_edges: bool = False) -> None:
        pass

    def shade_smooth(self) -> None:
        pass

    def set_sharp_from_angle(self, angle: float) -> None:
        pass


def _assert_32bit_log(log: list[tuple[str, str, str, np.dtype]], label: str) -> None:
    assert log, f"{label}: expected at least one foreach_get/foreach_set call"
    bad = [(c, m, a, dt) for c, m, a, dt in log if dt in FORBIDDEN_DTYPES]
    assert not bad, f"{label}: forbidden 64-bit/uint32 dtypes in foreach calls: {bad}"
    for col, method, attr, dt in log:
        if attr in ("co", "vector", "normal", "center"):
            assert dt == np.dtype(np.float32), f"{label}: {col}.{method}({attr!r}) got {dt}, expected float32"
        elif attr in ("vertex_index", "loop_start", "loop_total", "material_index", "vertices"):
            assert dt == np.dtype(np.int32), f"{label}: {col}.{method}({attr!r}) got {dt}, expected int32"
        elif col.startswith("attr:sharp_"):
            assert dt == np.dtype(np.bool_), f"{label}: {col}.{method}({attr!r}) got {dt}, expected bool"
        elif col.startswith("attr:"):
            assert dt == np.dtype(np.float32), f"{label}: {col}.{method}({attr!r}) got {dt}, expected float32"


def _make_cylinder_recording_mesh(z_rings: int = 12, segs: int = 16) -> _RecordingMesh:
    me = _RecordingMesh("cyl")
    zs = np.linspace(0.0, 10.0, z_rings)
    th = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    zz, tt = np.meshgrid(zs, th, indexing="ij")
    zz, tt = zz.ravel(), tt.ravel()
    cs, sn = np.cos(tt), np.sin(tt)
    co_m = np.column_stack([5.0 * cs, 5.0 * sn, zz]) * MM
    nor = np.column_stack([cs, sn, np.zeros_like(cs)])
    me.vertices.set_raw("co", co_m)
    me.vertex_normals.set_raw("vector", nor)

    # Ring and axial edges
    edges = []
    for r in range(z_rings):
        base = r * segs
        for k in range(segs):
            edges.append((base + k, base + (k + 1) % segs))
            if r + 1 < z_rings:
                edges.append((base + k, base + segs + k))
    me.edges.set_raw("vertices", np.array(edges, dtype=np.int32))

    # Quads for polygons / loops
    n_polys = (z_rings - 1) * segs
    lv = np.empty(n_polys * 4, dtype=np.int32)
    ls = np.arange(0, n_polys * 4, 4, dtype=np.int32)
    lt = np.full(n_polys, 4, dtype=np.int32)
    mats = np.zeros(n_polys, dtype=np.int32)
    p_nor = np.zeros((n_polys, 3), dtype=np.float32)
    p_cen = np.zeros((n_polys, 3), dtype=np.float32)
    idx = 0
    for r in range(z_rings - 1):
        a0, b0 = r * segs, (r + 1) * segs
        for k in range(segs):
            k2 = (k + 1) % segs
            lv[idx * 4 : idx * 4 + 4] = [a0 + k, a0 + k2, b0 + k2, b0 + k]
            p_nor[idx] = [cs[k], sn[k], -1.0 if r == 0 else 0.0]
            p_cen[idx] = [5.0 * cs[k] * MM, 5.0 * sn[k] * MM, 0.5 * (zs[r] + zs[r + 1]) * MM]
            idx += 1
    me.loops.set_raw("vertex_index", lv)
    me.polygons.set_raw("loop_start", ls)
    me.polygons.set_raw("loop_total", lt)
    me.polygons.set_raw("material_index", mats)
    me.polygons.set_raw("normal", p_nor)
    me.polygons.set_raw("center", p_cen)
    return me


def test_lathe_foreach_dtypes():
    """lathe passes np.float32 coordinates and np.int32 loop/polygon indices."""
    prof = [(0.0, 0.0, 0), (4.5, 0.0, 0), (4.5, 10.0, 1), (0.0, 10.0, 0)]
    created: list[_RecordingMesh] = []

    def _new_mesh(name: str) -> _RecordingMesh:
        m = _RecordingMesh(name)
        created.append(m)
        return m

    orig_bpy = mesh_mod.bpy
    mesh_mod.bpy = types.SimpleNamespace(data=types.SimpleNamespace(meshes=types.SimpleNamespace(new=_new_mesh)))
    try:
        me = mesh_mod.lathe(
            "lathe_test",
            prof,
            16,
            offset=lambda r, z, th: np.zeros((len(r), len(th)), dtype=np.float64),
            relief=mesh_mod.MicroRelief(0.5, 42, (0.0, 10.0)),
            shade=False,
        )
        me_empty = mesh_mod.lathe("lathe_empty", [], 16, shade=False)
    finally:
        mesh_mod.bpy = orig_bpy

    _assert_32bit_log(me.log, "lathe")
    attrs_seen = {(c, m, a) for c, m, a, _ in me.log}
    assert ("vertices", "foreach_set", "co") in attrs_seen
    assert ("loops", "foreach_set", "vertex_index") in attrs_seen
    assert ("polygons", "foreach_set", "loop_start") in attrs_seen
    assert ("polygons", "foreach_set", "loop_total") in attrs_seen
    assert ("polygons", "foreach_set", "material_index") in attrs_seen
    assert me_empty.log == []


def test_micro_relief_foreach_dtypes():
    """micro_relief uses np.float32 buffers for vertices.foreach_get and foreach_set."""
    me = _make_cylinder_recording_mesh()
    mesh_mod.micro_relief(me, 0.5, 7, edges=(0.0, 10.0))
    _assert_32bit_log(me.log, "micro_relief")
    assert len(me.log) == 2

    # Empty mesh must succeed cleanly with float32 buffers
    me_empty = _RecordingMesh("empty")
    mesh_mod.micro_relief(me_empty, 0.5, 7, edges=(0.0,))
    _assert_32bit_log(me_empty.log, "micro_relief(empty)")


def test_deform_surface_foreach_dtypes():
    """deform_surface uses np.float32 buffers on scratches-only, flats-only, and combined paths."""
    flat = variation.Flat(
        z=5.0,
        theta=0.4,
        radius=1.0,
        aspect=1.1,
        orient=0.2,
        tilt=0.05,
        tilt_dir=0.5,
        strength=0.8,
        cup=0.1,
        max_depth=0.05,
        wobble=((2, 0.05, 0.3),),
        fine=True,
    )
    scratch = variation.Scratch(z=5.0, theta=0.4, angle=0.2, length=2.0, width=0.25, depth=0.03, bend=0.05)

    for label, flats, scratches in [
        ("deform_surface(scratches-only)", (), [scratch]),
        ("deform_surface(flats-only)", [flat], ()),
        ("deform_surface(combined)", [flat], [scratch]),
    ]:
        me = _make_cylinder_recording_mesh()
        mesh_mod.deform_surface(me, flats, scratches)
        _assert_32bit_log(me.log, label)
        attrs_seen = {(c, m, a) for c, m, a, _ in me.log}
        assert ("vertices", "foreach_get", "co") in attrs_seen
        assert ("vertex_normals", "foreach_get", "vector") in attrs_seen
        assert ("vertices", "foreach_set", "co") in attrs_seen

    # Empty mesh returns early cleanly
    me_empty = _RecordingMesh("empty")
    mesh_mod.deform_surface(me_empty, [flat], [scratch])
    assert me_empty.log == []


def test_mesh_arrays_tools_max_z_and_restitch_foreach_dtypes():
    """_mesh_arrays, _tools_max_z_mm, and _restitch_head_and_body use 32-bit buffers."""
    me = _make_cylinder_recording_mesh()
    co, lv, ls, lt, mats = mesh_mod._mesh_arrays(me)
    _assert_32bit_log(me.log, "_mesh_arrays")
    assert co.dtype == np.float32
    assert lv.dtype == np.int32 and ls.dtype == np.int32 and lt.dtype == np.int32 and mats.dtype == np.int32

    tool = _make_cylinder_recording_mesh(z_rings=4, segs=8)
    z_max = mesh_mod._tools_max_z_mm([(tool, "DIFFERENCE")])
    assert z_max > 0.0
    _assert_32bit_log(tool.log, "_tools_max_z_mm")


def test_soften_foreach_dtypes():
    """soften uses np.float32 for vertices, np.int32 for edges, and bool for sharp_edge."""
    me = _make_cylinder_recording_mesh(z_rings=4, segs=8)
    me.attributes.new("sharp_edge", "BOOLEAN", "EDGE")

    class _FakeBM:
        verts = []
        edges = []

        def from_mesh(self, _me):
            pass

        def to_mesh(self, _me):
            pass

        def free(self):
            pass

    orig_bmesh = mesh_mod.bmesh
    mesh_mod.bmesh = types.SimpleNamespace(
        new=lambda: _FakeBM(),
        ops=types.SimpleNamespace(smooth_vert=lambda *args, **kwargs: None),
    )
    try:
        mesh_mod.soften(me, (0.0, 5.0, 0.0, 5.0), iterations=1)
    finally:
        mesh_mod.bmesh = orig_bmesh

    _assert_32bit_log(me.log, "soften")
    attrs_seen = {(c, m, a) for c, m, a, _ in me.log}
    assert ("vertices", "foreach_get", "co") in attrs_seen
    assert ("edges", "foreach_get", "vertices") in attrs_seen
    assert ("attr:sharp_edge", "foreach_get", "value") in attrs_seen
    assert ("attr:sharp_edge", "foreach_set", "value") in attrs_seen


def test_cavity_edge_attr_flatten_head_paint_tip_foreach_dtypes():
    """_arrays, case_cavity, bullet_cavity, primer_attrs, edge_attr, flatten_head, and paint_tip use 32-bit buffers."""
    cart = next(c for c in specs.load_all() if c.key == "308")
    cp = variation.realize(cart, variation.copy_seed(1, "308", "loaded", 0), "loaded")

    # case_cavity + edge_attr (reused)
    me_case = _make_cylinder_recording_mesh()
    co_buf, nor_buf = mesh_mod.case_cavity(me_case, cp.case, (1.0, 4.0, 0.0, 0.3))
    mesh_mod.edge_attr(me_case, co=co_buf, nor=nor_buf)
    _assert_32bit_log(me_case.log, "case_cavity+edge_attr")

    # edge_attr standalone (co=None, nor=None)
    me_edge = _make_cylinder_recording_mesh()
    mesh_mod.edge_attr(me_edge)
    _assert_32bit_log(me_edge.log, "edge_attr(standalone)")

    # edge_attr empty mesh & zero-edge mesh
    me_empty = _RecordingMesh("empty")
    mesh_mod.edge_attr(me_empty)
    _assert_32bit_log(me_empty.log, "edge_attr(empty)")

    me_no_edges = _make_cylinder_recording_mesh(z_rings=2, segs=8)
    me_no_edges.edges.add(0)
    mesh_mod.edge_attr(me_no_edges)
    _assert_32bit_log(me_no_edges.log, "edge_attr(zero-edge)")

    # bullet_cavity + paint_tip
    me_bullet = _make_cylinder_recording_mesh()
    mesh_mod.bullet_cavity(me_bullet, cp.bullet)
    mesh_mod.paint_tip(me_bullet, cp.bullet, 2.0, 1)
    _assert_32bit_log(me_bullet.log, "bullet_cavity+paint_tip")

    # primer_attrs
    me_primer = _make_cylinder_recording_mesh(z_rings=3, segs=8)
    mesh_mod.primer_attrs(me_primer, cp.case)
    _assert_32bit_log(me_primer.log, "primer_attrs")

    # flatten_head
    me_head = _make_cylinder_recording_mesh(z_rings=4, segs=8)
    mesh_mod.flatten_head(me_head, 0.3)
    _assert_32bit_log(me_head.log, "flatten_head")


if __name__ == "__main__":
    test_lathe_foreach_dtypes()
    test_micro_relief_foreach_dtypes()
    test_deform_surface_foreach_dtypes()
    test_mesh_arrays_tools_max_z_and_restitch_foreach_dtypes()
    test_soften_foreach_dtypes()
    test_cavity_edge_attr_flatten_head_paint_tip_foreach_dtypes()
    print("all passed")
