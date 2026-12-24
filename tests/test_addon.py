"""Smoke test for the Blender add-on. Runs inside Blender:

    blender --background --factory-startup --python tests/test_addon.py
    blender --background --python tests/test_addon.py -- --installed   # an installed, enabled extension

Exercises every operator (add, overrides, a bad override, re-roll, duplicate, catalog,
EEVEE tuning) and checks the copies, collections and leftover data. ~40 s, most of it the catalog.
"""

import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import bpy

ARGS = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
INSTALLED = "--installed" in ARGS
FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


if INSTALLED:
    pkg = next((m for name, m in sys.modules.items() if name.endswith(".gun_food") and name.startswith("bl_ext.")), None)
    check(pkg is not None, "extension is installed and enabled")
    if pkg is None:
        sys.exit(1)
    specs = sys.modules[pkg.__name__ + ".specs"]
    addon = sys.modules[pkg.__name__ + ".blender.addon"]
    check(Path(specs.SPEC_DIR).parent.name == "data", f"specs load from the bundled data ({specs.SPEC_DIR})")
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import cartridges
    from cartridges import specs
    from cartridges.blender import addon

    cartridges.register()

scene = bpy.context.scene
s = scene.gun_food
ops = bpy.ops.gunfood


def roots():
    return [o for o in bpy.data.objects if o.get("cartridge") and o.parent is None]


# add: default cartridge, overrides never touched (they must not leak into the spec)
s.use_overrides = False
s.random_seed = False
s.seed = 7
s.cartridge = "9mm"
check(ops.add_cartridges() == {"FINISHED"}, "add 7 loaded 9mm")
check(len(roots()) == 7, f"7 copies (got {len(roots())})")
check(len({r["seed"] for r in roots()}) == 7, "every copy has its own seed")
coll = bpy.data.collections.get("Gun Food 9mm")
check(coll is not None and len(coll.objects) == 7 * 4, "copies land in 'Gun Food 9mm' (root, case, primer, bullet each)")
primers = {o.data.name for o in bpy.data.objects if o.name.endswith(".primer")}
metals = {r["primer_metal"] for r in roots()}
check(len(primers) == len(metals), f"one shared primer mesh per primer metal ({len(primers)} meshes, metals {sorted(metals)})")
check(all(r["maker"] and r["headstamp"] for r in roots()), "copies carry their maker and headstamp")

# fired and empty cases, a row
s.cartridge, s.kind, s.count, s.arrangement = "308", "fired", 5, "ROW"
check(ops.add_cartridges() == {"FINISHED"}, "add 5 fired 308 in a row")
fired = [r for r in roots() if r["cartridge"] == "308"]
check(len(fired) == 5 and all(r["kind"] == "fired" and r["soot_in"] > 0 for r in fired), "fired copies carry soot")
s.cartridge, s.kind, s.count, s.arrangement = "22LR", "case", 3, "HEX"
check(ops.add_cartridges() == {"FINISHED"}, "add 3 empty 22LR cases")

# overrides: ticking the box loads the spec; a longer case gives longer copies
s.cartridge, s.kind, s.count = "45ACP", "loaded", 7
s.ov_key = ""
s.use_overrides = True
base = specs.load_all()
spec45 = next(c for c in base if c.key == "45ACP")
check(abs(s.ov_length - spec45.case.length) < 1e-4, "enabling overrides loads the spec values")
s.ov_length = spec45.case.length + 2.0
s.ov_oal = spec45.nominal_oal + 2.0
check(ops.add_cartridges() == {"FINISHED"}, "add with a 2 mm longer case")
long45 = [r for r in roots() if r["cartridge"] == "45ACP"]
check(all(r["case_length"] > spec45.case.length + 1.0 for r in long45), "override reaches the copies")
check(all(r["oal"] > spec45.oal_max for r in long45), "loaded length follows the override past SAAMI's max")

# a bad override is refused, nothing is added
s.cartridge = "223"
s.use_overrides = False
s.use_overrides = True
n = len(roots())
s.ov_mouth_dia = 12.0  # wider than the shoulder
try:  # an operator's error report raises when it's called from a script
    refused = ops.add_cartridges() == {"CANCELLED"}
except RuntimeError as e:
    refused = "not buildable" in str(e)
check(refused, "unbuildable override is refused")
check(len(roots()) == n, "and adds nothing")
s.use_overrides = False

# re-roll keeps placement and collections, swaps the seeds, leaves no orphan meshes
for o in bpy.context.selected_objects:
    o.select_set(False)
sel = [r for r in roots() if r["cartridge"] == "9mm"]
for r in sel:
    r.select_set(True)
before = {round(r.location.x, 6): r["seed"] for r in sel}
meshes = len(bpy.data.meshes)
s.random_seed = True
check(ops.reroll() == {"FINISHED"}, "re-roll the 9mm copies")
after = {round(r.location.x, 6): r["seed"] for r in roots() if r["cartridge"] == "9mm"}
check(sorted(before) == sorted(after), "same positions")
check(all(before[x] != after[x] for x in before), "new seeds")
check(len(coll.objects) == 7 * 4, "still in their collection")
check(len(bpy.data.meshes) <= meshes, f"no orphan meshes ({meshes} -> {len(bpy.data.meshes)})")

# duplicate as a new variation
n = len(roots())
check(ops.duplicate_variation() == {"FINISHED"}, "duplicate the selection")
check(len(roots()) == n + 7, "7 new copies")

# catalog and EEVEE
n = len(roots())
check(ops.build_catalog() == {"FINISHED"}, "add the catalog")
check(len(roots()) - n == len(base) * 21, f"catalog adds {len(base) * 21} copies (got {len(roots()) - n})")
check(ops.tune_eevee() == {"FINISHED"}, "tune EEVEE")
rto = getattr(scene.eevee, "ray_tracing_options", None)
check(rto is None or abs(rto.screen_trace_thickness - 0.002) < 1e-6, "trace thickness 2 mm")

# panels: draw into a stand-in layout that checks every property, operator and icon name
ICONS = set(bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items.keys())
bad = []


class Layout:
    enabled = True

    def __getattr__(self, name):  # column, row, box, separator, ...
        return lambda *a, **k: self

    def prop(self, data, name, **k):
        if name not in data.bl_rna.properties:
            bad.append(f"property {name}")
        self._icon(k)

    def operator(self, idname, **k):
        mod, op = idname.split(".")
        if not hasattr(getattr(bpy.ops, mod), op):
            bad.append(f"operator {idname}")
        self._icon(k)

    def label(self, **k):
        self._icon(k)

    def _icon(self, k):
        if k.get("icon") and k["icon"] not in ICONS:
            bad.append(f"icon {k['icon']}")


panels = [c for c in bpy.types.Panel.__subclasses__() if c.__name__.startswith("GUNFOOD_PT")]
for use in (False, True):
    s.use_overrides = use
    for p in panels:
        stub = type("P", (), {"layout": Layout()})()
        for fn in ("draw_header", "draw"):
            if hasattr(p, fn):
                getattr(p, fn)(stub, bpy.context)
check(len(panels) == 2 and not bad, f"panels draw ({len(panels)} panels; bad names: {bad or 'none'})")

# _roots and operator poll: empty, non-cartridge, mixed child/root order, short-circuit, and linear scaling
empty_ctx = SimpleNamespace(selected_objects=[])
check(addon._roots(empty_ctx) == [], "_roots returns [] on empty selection")
check(
    not addon._has_root(empty_ctx)
    and not addon.GUNFOOD_OT_reroll.poll(empty_ctx)
    and not addon.GUNFOOD_OT_duplicate.poll(empty_ctx),
    "poll returns False on empty selection",
)

temp_objs = []
try:
    plain_parent = bpy.data.objects.new("gf_test_plain_parent", None)
    plain_child = bpy.data.objects.new("gf_test_plain_child", None)
    plain_child.parent = plain_parent
    temp_objs.extend((plain_parent, plain_child))

    plain_ctx = SimpleNamespace(selected_objects=[plain_parent, plain_child])
    check(addon._roots(plain_ctx) == [], "_roots returns [] on non-cartridge selection")
    check(
        not addon._has_root(plain_ctx)
        and not addon.GUNFOOD_OT_reroll.poll(plain_ctx)
        and not addon.GUNFOOD_OT_duplicate.poll(plain_ctx),
        "poll returns False on non-cartridge selection",
    )

    test_roots = []
    test_children = []
    for i in range(3):
        r = bpy.data.objects.new(f"gf_test_root_{i}", None)
        r["cartridge"] = "9mm"
        test_roots.append(r)
        temp_objs.append(r)
        parts = []
        for part in ("case", "primer", "bullet"):
            ch = bpy.data.objects.new(f"gf_test_root_{i}.{part}", None)
            ch.parent = r
            parts.append(ch)
            temp_objs.append(ch)
        test_children.append(parts)

    mixed = [
        plain_parent,
        test_children[2][0],  # first-seen: root 2 via child
        test_children[0][1],  # first-seen: root 0 via child
        test_roots[2],  # duplicate root 2
        test_children[0][2],  # duplicate root 0 via another child
        test_roots[0],  # duplicate root 0
        plain_child,
        test_roots[1],  # first-seen: root 1 via root
        test_children[1][0],  # duplicate root 1 via child
        test_children[2][2],  # duplicate root 2 via child
    ]
    mixed_ctx = SimpleNamespace(selected_objects=mixed)
    check(
        addon._roots(mixed_ctx) == [test_roots[2], test_roots[0], test_roots[1]],
        "_roots deduplicates mixed child/root selections in first-seen order",
    )
    check(
        addon._has_root(mixed_ctx)
        and addon.GUNFOOD_OT_reroll.poll(mixed_ctx)
        and addon.GUNFOOD_OT_duplicate.poll(mixed_ctx),
        "poll returns True on mixed cartridge selection",
    )

    # real bpy.context check: deselect all -> False; select one child -> True with parent root
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    check(not ops.reroll.poll() and not ops.duplicate_variation.poll(), "real context poll is False with no selection")
    sample_root = roots()[0]
    sample_child = sample_root.children[0]
    sample_child.select_set(True)
    check(
        ops.reroll.poll() and ops.duplicate_variation.poll() and addon._roots(bpy.context) == [sample_root],
        "real context child selection resolves to parent root",
    )
    sample_child.select_set(False)

    # short-circuit check: poll must stop on the first matching object
    class CountingSelection:
        def __init__(self, items):
            self._items = items
            self.visited = 0

        def __iter__(self):
            for item in self._items:
                self.visited += 1
                yield item

    filler = [plain_parent] * 1000
    for idx, seq in (
        (0, [test_roots[0], *filler]),
        (2, [plain_parent, plain_child, test_children[1][0], *filler]),
    ):
        for op_cls in (addon.GUNFOOD_OT_reroll, addon.GUNFOOD_OT_duplicate):
            counting = CountingSelection(seq)
            ok = op_cls.poll(SimpleNamespace(selected_objects=counting))
            check(
                ok and counting.visited == idx + 1,
                f"{op_cls.__name__}.poll short-circuits at match index {idx} (visited {counting.visited})",
            )

    # scaling check: _roots scales linearly on 500 and 1,000 copies and 2x poll stays sub-millisecond
    def _bench_copies(n):
        objs = []
        expected = []
        try:
            for i in range(n):
                r = bpy.data.objects.new(f"gf_bench_{n}_{i}", None)
                r["cartridge"] = "9mm"
                expected.append(r)
                objs.append(r)
                for part in ("case", "primer", "bullet"):
                    ch = bpy.data.objects.new(f"gf_bench_{n}_{i}.{part}", None)
                    ch.parent = r
                    objs.append(ch)
            ctx = SimpleNamespace(selected_objects=objs)
            got = addon._roots(ctx)
            check(got == expected, f"_roots returns all {n} unique roots in order")
            roots_ms = []
            polls_ms = []
            for _ in range(5):
                t0 = time.perf_counter()
                addon._roots(ctx)
                roots_ms.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                p1 = addon.GUNFOOD_OT_reroll.poll(ctx)
                p2 = addon.GUNFOOD_OT_duplicate.poll(ctx)
                polls_ms.append((time.perf_counter() - t0) * 1000.0)
                if not (p1 and p2):
                    check(False, f"poll returned False for {n} copies")
            return statistics.median(roots_ms), statistics.median(polls_ms)
        finally:
            for o in objs:
                bpy.data.objects.remove(o)

    roots_500, polls_500 = _bench_copies(500)
    roots_1000, polls_1000 = _bench_copies(1000)
    ratio = roots_1000 / max(roots_500, 1e-9)
    check(
        ratio < 3.0,
        f"_roots scales linearly ({roots_500:.3f} ms @ 500 -> {roots_1000:.3f} ms @ 1000, ratio {ratio:.2f}x)",
    )
    check(
        polls_500 < 1.0 and polls_1000 < 1.0,
        f"2x poll short-circuits fast ({polls_500:.4f} ms @ 500, {polls_1000:.4f} ms @ 1000)",
    )
finally:
    for o in temp_objs:
        bpy.data.objects.remove(o)

if not INSTALLED:
    cartridges.unregister()
    check(not hasattr(bpy.types.Scene, "gun_food"), "unregister cleans up")

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
