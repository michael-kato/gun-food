"""Checks that run without Blender: specs load, profiles are valid, sampled copies stay in tolerance.

Runs under pytest, or directly: ``python tests/test_specs_and_profiles.py``.
"""

import hashlib
import math
import struct
import sys
import tempfile
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cartridges import profiles, specs, variation  # noqa: E402

CARTS = specs.load_all()
TOL = 1e-6
COPIES = 40  # sampled copies per cartridge and kind


def _close(a, b, tol=TOL):
    return abs(a - b) <= tol


def _segments_cross(p1, p2, p3, p4):
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return (d1 * d2 < -1e-12) and (d3 * d4 < -1e-12)


def _assert_simple_loop(pts, what):
    n = len(pts)
    segs = [((pts[i][0], pts[i][1]), (pts[(i + 1) % n][0], pts[(i + 1) % n][1])) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            assert not _segments_cross(*segs[i], *segs[j]), f"{what}: profile crosses itself at segments {i}, {j}"
    assert all(p[0] >= 0 for p in pts), f"{what}: negative radius"


def _copies(cart, kind):
    return [variation.realize(cart, variation.copy_seed(1, cart.key, kind, i), kind) for i in range(COPIES)]


def test_all_requested_cartridges_present():
    wanted = {"9mm", "223", "45ACP", "40CAL", "380ACP", "762x39", "308", "300blackout", "22LR"}
    assert wanted <= {c.key for c in CARTS}


def test_308_and_300blk_share_bullet_diameter_and_library():
    by = {c.key: c for c in CARTS}
    assert by["308"].bullet.dia == by["300blackout"].bullet.dia
    bullets = specs.load_bullets()
    assert {by["308"].bullet.key, by["300blackout"].bullet.key} <= set(bullets)


def test_nominal_case_profiles_match_specs():
    for cart in CARTS:
        pts = profiles.case_profile(cart.case)
        _assert_simple_loop(pts, cart.key)
        assert _close(max(p[1] for p in pts), cart.case.length), cart.key
        assert _close(2 * max(p[0] for p in pts), max(cart.case.rim_dia, cart.case.base_dia)), cart.key
        if cart.case.bottleneck:
            neck = [p for p in pts if cart.case.neck_start + cart.case.neck_radius < p[1] < cart.case.length]
            assert _close(2 * max(p[0] for p in neck), cart.case.mouth_dia), cart.key


def test_nominal_bullet_profiles_match_specs():
    for cart in CARTS:
        pts = profiles.bullet_profile(cart.bullet)
        _assert_simple_loop(pts, cart.key)
        assert _close(max(p[1] for p in pts), cart.bullet.length), cart.key
        assert _close(2 * max(p[0] for p in pts), cart.bullet.dia), cart.key


def test_refine_z_min_edge_cases():
    # z_min=None matches default behaviour
    prof = profiles.bullet_profile(CARTS[0].bullet)
    assert profiles.refine(prof, 0.25, outside_only=True, z_min=None) == profiles.refine(prof, 0.25, outside_only=True)
    assert profiles.refine(prof, 0.25, outside_only=False, z_min=None) == profiles.refine(prof, 0.25, outside_only=False)

    # segments wholly at or below z_min are left unsubdivided while keeping original vertices
    box = [(0.0, 0.0, 0), (4.0, 0.0, 0), (4.0, 5.0, 0), (0.0, 5.0, 0)]
    assert profiles.refine(box, 0.5, outside_only=False, z_min=5.0) == box
    assert profiles.refine(box, 0.5, outside_only=True, z_min=10.0) == box

    # sloped ascending segment crossing z_min: single boundary vertex at z_min, subdivide only above
    cone = [(0.0, 0.0, 0), (2.0, 0.0, 0), (4.0, 10.0, 1), (0.0, 10.0, 0)]
    ref = profiles.refine(cone, 1.0, outside_only=True, z_min=5.0)
    _assert_simple_loop(ref, "ascending crossing")
    for orig in cone:
        assert orig in ref
    between_below = [p for p in ref if 0.0 < p[1] < 5.0 - 1e-7]
    assert not between_below, f"unexpected vertices below z_min: {between_below}"
    at_split = [p for p in ref if _close(p[1], 5.0, 1e-9)]
    assert len(at_split) == 1 and _close(at_split[0][0], 3.0, 1e-9) and at_split[0][2] == 0
    above = [p for p in ref if p[1] >= 5.0 - 1e-9 and p[0] > 0.0]
    assert all(math.hypot(b[0] - a[0], b[1] - a[1]) <= 1.0 + 1e-9 for a, b in zip(above, above[1:]))

    # descending segment crossing z_min when outside_only=False: subdivide only above z_min
    ring = [(2.0, 2.0, 0), (4.0, 2.0, 0), (4.0, 10.0, 0), (2.0, 10.0, 1)]
    ref_desc = profiles.refine(ring, 1.0, outside_only=False, z_min=6.0)
    _assert_simple_loop(ref_desc, "descending crossing")
    for orig in ring:
        assert orig in ref_desc
    i_top = ref_desc.index((2.0, 10.0, 1))
    desc_seg = ref_desc[i_top:] + [ref_desc[0]]
    assert all(a[1] > b[1] for a, b in zip(desc_seg, desc_seg[1:])), "descending z must be strictly decreasing"
    desc_split = [p for p in desc_seg if _close(p[1], 6.0, 1e-9)]
    assert len(desc_split) == 1 and _close(desc_split[0][0], 2.0, 1e-9) and desc_split[0][2] == 1
    assert not [p for p in desc_seg if 2.0 + 1e-7 < p[1] < 6.0 - 1e-7]
    desc_above = [p for p in desc_seg if p[1] >= 6.0 - 1e-9]
    assert all(math.hypot(b[0] - a[0], b[1] - a[1]) <= 1.0 + 1e-9 for a, b in zip(desc_above, desc_above[1:]))

    # duplicate-vertex avoidance when z_min is within 1e-7 mm of either endpoint
    for z_min in (2.0 + 5e-8, 2.0 - 5e-8, 10.0 - 5e-8, 10.0 + 5e-8):
        for outside_only in (True, False):
            pts = profiles.refine(ring, 0.5, outside_only=outside_only, z_min=z_min)
            _assert_simple_loop(pts, f"near-endpoint z_min={z_min}")
            for a, b in zip(pts, pts[1:] + pts[:1]):
                assert math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-7, f"degenerate segment near z_min={z_min}: {a} -> {b}"


def test_refine_bullet_above_seat_depth():
    total_before = 0
    total_after = 0
    for cart in CARTS:
        cp = variation.realize(cart, variation.copy_seed(1, cart.key, "loaded", 0), "loaded")
        base = profiles.bullet_profile(cp.bullet)
        full = profiles.refine(base, 0.15, outside_only=True)
        clipped = profiles.refine(base, 0.15, outside_only=True, z_min=cp.seat_depth)

        _assert_simple_loop(clipped, f"{cart.key} refined bullet")
        assert _close(max(p[1] for p in clipped), cp.bullet.length), cart.key
        assert _close(min(p[1] for p in clipped), 0.0), cart.key
        assert _close(2 * max(p[0] for p in clipped), cp.bullet.dia), cart.key
        for a, b in zip(clipped, clipped[1:] + clipped[:1]):
            assert math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-7, f"{cart.key}: degenerate ring {a} -> {b}"
        for orig in base:
            assert orig in clipped, f"{cart.key}: missing original vertex {orig}"

        seated_before = sum(1 for p in full if p[1] < cp.seat_depth)
        seated_after = sum(1 for p in clipped if p[1] < cp.seat_depth)
        total_before += seated_before
        total_after += seated_after
        assert seated_after < seated_before * 0.35, f"{cart.key}: seated vertices {seated_before} -> {seated_after}"
    assert 1.0 - total_after / total_before > 0.75, f"overall seated vertex reduction {1.0 - total_after / total_before:.1%} <= 75%"


def test_round_tips_are_round():
    for b in specs.load_bullets().values():
        if b.tip != "round":
            continue
        r, rt = b.dia / 2, b.tip_dia / 2
        rho, (pr, pz), zc = profiles.ogive_round(r, rt, b.length - b.nose_length, b.nose_length)
        assert rho > r, b.key
        assert _close(math.hypot(pr, pz - zc), rt, 1e-9), b.key  # tangent point lies on the tip sphere
        pts = profiles.bullet_profile(b)
        apex = [p for p in pts if p[1] > b.length - rt * 0.2]
        assert all(p[0] < rt for p in apex), f"{b.key}: tip is not rounded off"


def test_elliptic_noses_close_gradually():
    noses = [b for b in specs.load_bullets().values() if b.tip == "elliptic"]
    assert {"355-115-fmj-rn", "452-230-fmj-rn"} <= {b.key for b in noses}
    for b in noses:
        pts = profiles.nose_elliptic(b.dia / 2, 0.0, b.nose_length, b.nose_power, 64)
        rs = [b.dia / 2] + [p[0] for p in pts]
        assert all(a >= c for a, c in zip(rs, rs[1:])), f"{b.key}: nose must narrow steadily"
        assert pts[-1] == (0.0, b.nose_length), b.key
        # blunt: halfway up the nose it's still most of the way out, and near the tip it's round
        half = min(pts, key=lambda p: abs(p[1] - b.nose_length / 2))
        assert half[0] > 0.8 * b.dia / 2, (b.key, half)
        top = [p for p in pts if p[1] > b.nose_length - 0.25]
        assert max(p[0] for p in top) > 0.8, f"{b.key}: tip comes to a point"


def test_dings_are_small_and_sharp():
    cart = CARTS[0]
    ding = variation.Dent(z=10.0, theta=0.0, radius=0.8, depth=0.04, sharp=True)
    dent = variation.Dent(z=10.0, theta=0.0, radius=0.8, depth=0.04)
    r = cart.case.base_dia / 2
    off = lambda d, dz: variation._dent_offset([d], r, 10.0 + dz, 0.0)  # noqa: E731
    assert _close(off(ding, 0.0), -0.04) and _close(off(dent, 0.0), -0.04)
    assert abs(off(ding, 0.4)) < abs(off(dent, 0.4)), "a ding is narrower at the bottom than a dent"
    copies = [variation.realize(cart, s, "case") for s in range(200)]
    counts = [sum(d.sharp for d in cp.case_dents) for cp in copies]
    assert 0.4 < sum(counts) / len(counts) < 1.1, "about one ding per new case or two"
    nicks = [d for cp in copies for d in cp.rim_dents]
    assert nicks and all(d.sharp and d.z < cart.case.rim_thickness for d in nicks), "rim nicks sit in the rim"
    cp = replace(copies[0], rim_dents=[variation.Dent(z=0.6, theta=0.0, radius=0.4, depth=0.04, sharp=True)])
    assert _close(variation.case_offset(cp, cart.case.rim_dia / 2, 0.6, 0.0), -0.04), "a rim nick cuts into the rim"


def test_flat_spots_and_scratches():
    by_key = {c.key: c for c in CARTS}
    for cart in CARTS:
        cps = [variation.realize(cart, s, "loaded") for s in range(60)]
        flats = [f for cp in cps for f in cp.case_flats + cp.bullet_flats]
        scratches = [s for cp in cps for s in cp.case_scratches + cp.bullet_scratches]
        # counts follow the part's size: about as many per mm^2 as on the 9mm they were tuned on
        per_mm2 = sum(len(cp.bullet_flats) for cp in cps) / sum(variation._nose_area(cp) for cp in cps)
        assert 0.15 < per_mm2 < 0.8, (cart.key, per_mm2)
        per_mm2 = sum(len(cp.case_scratches) for cp in cps) / sum(variation._body_area(cp.case) for cp in cps)
        assert 0.03 < per_mm2 < 0.3, (cart.key, per_mm2)
        lengths = sorted(s.length for s in scratches)
        assert lengths[len(lengths) // 2] < 1.0 and all(0.0 < s.depth < 0.08 for s in scratches), (cart.key, "mostly short and shallow")
        radii = sorted(f.radius for f in flats)
        assert radii[len(radii) // 2] < 0.5 and radii[-1] > 0.9, (cart.key, "mostly tiny, the odd medium one")
        for cp in cps:
            c = cp.case
            assert all((c.groove_top or c.rim_thickness) < s.z < c.length for s in cp.case_scratches), (cart.key, "scratches on the case body")
            assert all(cp.seat_depth < s.z < cp.bullet.length for s in cp.bullet_scratches), (cart.key, "and on the exposed bullet")
            # small flats on the rim, broad shallow ones on the body
            assert all(f.z < c.rim_thickness or (not f.fine and f.max_depth < 0.03 and f.z > (c.groove_top or c.rim_thickness)) for f in cp.case_flats), (cart.key, cp.seed)
            for f in cp.bullet_flats:
                assert cp.seat_depth < f.z <= cp.bullet.length, (cart.key, "on the exposed nose")
                if f.z >= cp.bullet.length:  # a flattened tip keeps the round inside SAAMI
                    assert cp.oal - f.max_depth >= cart.oal_min - TOL, (cart.key, cp.seed)
    cart = by_key["9mm"]
    cps = [variation.realize(cart, s, "loaded") for s in range(120)]
    tips = sum(any(f.z >= cp.bullet.length for f in cp.bullet_flats) for cp in cps)
    assert 0.03 * len(cps) < tips < 0.4 * len(cps), "some flattened tips"
    pristine = [variation.realize(cart, s, "loaded", maker="gunfood") for s in range(120)]
    rough = [variation.realize(cart, s, "loaded", maker="surplus") for s in range(120)]
    count = lambda cps: sum(len(cp.case_flats) + len(cp.bullet_flats) + len(cp.case_scratches) for cp in cps)  # noqa: E731
    assert count(pristine) < 0.3 * count(rough), "handled ammo carries more flats and scratches than a pristine lot"
    fired = [variation.realize(cart, s, "fired") for s in range(60)]
    assert sum(len(cp.case_flats) for cp in fired) > 2 * sum(len(cp.case_flats) for cp in cps[:60]), "fired rims take more knocks"


def test_copies_stay_inside_tolerance():
    for cart in CARTS:
        k = cart.case
        for cp in _copies(cart, "loaded"):
            c = cp.case
            assert k.length - cart.tol("length_tol") - TOL <= c.length <= k.length + TOL, cart.key
            assert k.rim_dia - cart.tol("rim_dia_tol") - TOL <= c.rim_dia <= k.rim_dia + TOL, cart.key
            assert k.rim_thickness - cart.tol("rim_thickness_tol") - TOL <= c.rim_thickness <= k.rim_thickness + TOL, cart.key
            for name in ("base_dia", "mouth_dia", "shoulder_dia"):
                if getattr(k, name) is not None:
                    assert getattr(k, name) - cart.tol("body_dia_tol") - TOL <= getattr(c, name) <= getattr(k, name) + TOL, (cart.key, name)
            b = cart.bullet
            assert b.dia - b.dia_tol - TOL <= cp.bullet.dia <= b.dia + TOL, cart.key
            assert cart.oal_min - TOL <= cp.oal <= cart.oal_max + TOL, (cart.key, cp.oal)
            assert 0.5 < cp.seat_depth < c.length - 2, (cart.key, cp.seat_depth)


def test_copies_are_seeded_and_differ():
    cart = CARTS[0]
    a = variation.realize(cart, 123)
    b = variation.realize(cart, 123)
    c = variation.realize(cart, 124)
    assert a.labels() == b.labels()
    assert a.labels() != c.labels()


def test_sampled_profiles_are_valid():
    for cart in CARTS:
        for kind in ("loaded", "case", "bullet"):
            for cp in _copies(cart, kind)[:10]:
                _assert_simple_loop(profiles.case_profile(cp.case, cp.crimp), f"{cart.key} {kind} case")
                _assert_simple_loop(profiles.bullet_profile(cp.bullet), f"{cart.key} {kind} bullet")


def test_crimp_narrows_the_mouth():
    for cart in CARTS:
        if cart.crimp == "none":
            continue
        crimp = profiles.Crimp(cart.crimp, cart.crimp_amount, cart.crimp_length)
        top = lambda pts: max(p[0] for p in pts if p[1] > cart.case.length - 0.2)  # noqa: E731
        assert top(profiles.case_profile(cart.case, crimp)) < top(profiles.case_profile(cart.case)) - cart.crimp_amount / 2 * 0.8, cart.key


def test_dents_push_inward_on_the_body_only():
    cart = CARTS[0]
    cp = variation.realize(cart, 5, "case")
    cp = replace(cp, case_dents=[variation.Dent(z=10.0, theta=0.0, radius=1.5, depth=0.05)], ovality=(0.0, 0.0))
    r = cart.case.base_dia / 2
    assert _close(variation.case_offset(cp, r, 10.0, 0.0), -0.05)
    assert variation.case_offset(cp, r, 10.0, math.pi) == 0.0
    assert variation.case_offset(cp, r, 0.5, 0.0) == 0.0  # head untouched


def test_fired_cases():
    for cart in CARTS:
        soot = [variation.realize(cart, variation.copy_seed(9, cart.key, i), "fired").soot_in for i in range(200)]
        clean = sum(s < 0.2 for s in soot) / len(soot)
        assert 0.1 < clean < 0.3 and max(soot) > 0.8, (cart.key, "about one lot in five burns clean", clean)
        for i in range(10):
            cp = variation.realize(cart, variation.copy_seed(1, cart.key, "fired", i), "fired")
            new = variation.realize(cart, variation.copy_seed(1, cart.key, "fired", i), "case")
            assert cp.condition == "fired" and cp.crimp is None, cart.key
            assert cp.case.base_dia > new.case.base_dia, (cart.key, "fired brass grows to the chamber")
            assert cp.soot_in > 0 and cp.dirt >= 0.15, cart.key
            assert cp.age >= 0.65 and cp.wear >= 0.45 and cp.lot == new.lot, (cart.key, "range brass is tarnished and scuffed")
            if cart.case.rimfire:
                assert cp.primer_strike is None and cp.rim_dents, cart.key  # firing pin crushes the rim
            else:
                assert cp.primer_strike is not None, cart.key
                pts = profiles.primer_profile(cp.case, strike=cp.primer_strike)
                _assert_simple_loop(pts, f"{cart.key} struck primer")
                assert max(p[1] for p in pts if p[0] < 0.05) > 0.08 + 0.1, cart.key  # crater below the face
            _assert_simple_loop(profiles.case_profile(cp.case), f"{cart.key} fired case")


def test_makers():
    makers = specs.default_makers()
    for cart in CARTS:
        assert makers.for_cartridge(cart), f"{cart.key}: no maker"
        seen = set()
        for i in range(60):
            for kind in ("loaded", "case", "fired"):
                cp = variation.realize(cart, variation.copy_seed(3, cart.key, kind, i), kind)
                lot = cp.lot
                seen.add(lot.maker)
                assert lot.maker in makers.for_cartridge(cart), (cart.key, lot.maker)
                assert cp.case.material == lot.case_metal and cp.bullet.jacket == lot.jacket
                assert cp.labels()["maker"] == lot.maker and cp.labels()["headstamp"], cart.key
                assert all(k in ("text", "symbol") for k, _, _ in lot.marks)
                assert "{" not in lot.headstamp_text, lot.headstamp_text
                if kind != "loaded":
                    assert lot.tip == "none" and cp.tip_length == 0.0
                if lot.case_metal != "brass" or not cart.case.bottleneck:
                    assert lot.anneal == 0.0, (cart.key, "only brass bottleneck cases show annealing")
                if cart.case.rimfire:
                    assert [at for _, _, at in lot.marks] == [0], "rimfire: one centre mark"
        assert len(seen) > 1, f"{cart.key}: every copy from one maker"
    a = variation.realize(CARTS[0], 99, "loaded")
    b = variation.realize(CARTS[0], 99, "loaded")
    assert a.lot == b.lot, "the maker draw is seeded"
    c = variation.realize(CARTS[0], 99, "loaded", maker="kva")
    assert c.lot.maker == "kva" and c.case.length == a.case.length, "naming a maker keeps the dimensions"
    lc = next(c for c in CARTS if c.key == "223")
    mil = variation.realize(lc, 5, "loaded", maker="lc-m855").lot
    assert ("symbol", "nato", 3) in mil.marks and mil.primer_crimp == "ring" and mil.sealant != "none"


def test_finishes():
    makers = specs.default_makers()
    for cart in CARTS:
        table = makers.for_cartridge(cart)
        pristine = [k for k in table if makers.makers[k].pristine]
        assert len(pristine) == 1, (cart.key, "one showroom-clean maker per cartridge", pristine)
        clean = variation.realize(cart, 7, "loaded", maker=pristine[0])
        assert clean.age == 0.0 and clean.bullet_age == 0.0 and clean.grime == 0.0, (cart.key, "pristine stays clean")
        assert variation.realize(cart, 8, "fired").grime >= 0.3, (cart.key, "range brass is grimy")
        assert variation.realize(cart, 7, "fired", maker=pristine[0]).age >= 0.65, (cart.key, "fired brass ages regardless")
        for i in range(40):
            cp = variation.realize(cart, variation.copy_seed(5, cart.key, i), "loaded")
            assert 0.0 < cp.micro <= 1.0, (cart.key, cp.micro)
            if not cp.lot.pristine:
                assert cp.age >= 0.15, (cart.key, "factory-new ammo carries some tarnish")
                lo, hi = variation.JACKET_AGE.get(cp.bullet.jacket, (0.05, 0.4))
                assert lo <= cp.bullet_age <= min(1.0, hi + 0.4 * cp.lot.age) + 1e-9, (cart.key, cp.bullet.jacket, cp.bullet_age)
        if cart.key == "9mm":
            old = variation.realize(cart, 3, "loaded", maker="surplus")
            assert old.grime >= 0.65 and old.age >= 0.55 and old.lot.sealant == "none", "surplus: rough, no paint"
        if cart.cls == "pistol":
            jackets = {variation.realize(cart, s, "loaded").bullet.jacket for s in range(400)}
            assert {"gilding-metal", "brass", "copper"} <= jackets, (cart.key, jackets)


def test_bad_makers_are_rejected():
    good = specs.MAKERS_PATH.read_text(encoding="utf-8")
    for old, new, msg in (
        ('case = { brass = 1 }', 'case = { unobtainium = 1 }', "unknown metal"),
        ('{ text = "CMX", at = 12 }', '{ text = "{maker}", at = 12 }', "placeholder"),
        ('weights = { 223 = 3, 308 = 2 }', 'weights = { 233 = 3 }', "unknown cartridges"),
        ('symbol = "nato"', 'symbol = "star"', "unknown symbol"),
        ('anneal_colour = { plain = 2, rainbow = 1 }', 'anneal_colour = { plain = 2, neon = 1 }', "anneal_colour"),
    ):
        assert old in good, old
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "makers.toml"
            p.write_text(good.replace(old, new, 1), encoding="utf-8")
            try:
                specs.load_makers(p, {c.key for c in CARTS})
            except specs.SpecError as e:
                assert msg in str(e), (msg, str(e))
            else:
                raise AssertionError(f"accepted a makers.toml with {new}")


def test_bad_spec_is_rejected():
    bad = (specs.SPEC_DIR / "9mm.toml").read_text(encoding="utf-8").replace("oal = 29.21", "oal = 40.0")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bad.toml"
        p.write_text(bad, encoding="utf-8")
        try:
            specs.load(p)
        except specs.SpecError as e:
            assert "seat depth" in str(e) or "loaded length" in str(e)
        else:
            raise AssertionError("bad spec was accepted")


def test_specs_md_is_current():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import gen_specs_md

    current = gen_specs_md.OUT.read_text(encoding="utf-8")
    assert current == gen_specs_md.generate(), "SPECS.md is out of date: run python tools/gen_specs_md.py"


def test_radius_lookup_matches_radius_at():
    for b in specs.load_bullets().values():
        prof = profiles.bullet_profile(b)
        lookup = variation._make_radius_lookup(prof)
        zs = sorted({p[1] for p in prof})
        midpoints = [(a + c) / 2 for a, c in zip(zs, zs[1:])]
        queries = [-1.0, -1e-6] + zs + midpoints + [b.length + 1e-6, b.length + 5.0]
        for z in queries:
            assert lookup(z) == variation._radius_at(prof, z), (b.key, z)

    # Empty profile
    assert variation._make_radius_lookup([])(0.0) == 0.0 == variation._radius_at([], 0.0)

    # Monotonic profile with a horizontal radius step at z=5.0
    stepped = [(0.0, 0.0, 0), (4.0, 0.0, 0), (4.0, 5.0, 0), (3.0, 5.0, 0), (3.0, 10.0, 0), (0.0, 10.0, 0)]
    lookup = variation._make_radius_lookup(stepped)
    for z in (-1.0, 0.0, 2.5, 5.0, 7.5, 10.0, 11.0):
        assert lookup(z) == variation._radius_at(stepped, z), ("stepped", z)
    assert lookup(5.0) == 4.0

    # Monotonic profile with a z-gap between outer segments
    gapped = [(0.0, 0.0, 0), (2.0, 0.0, 0), (2.0, 3.0, 0), (0.0, 3.0, 0), (0.0, 6.0, 0), (2.0, 6.0, 0), (2.0, 9.0, 0), (0.0, 9.0, 0)]
    lookup = variation._make_radius_lookup(gapped)
    for z in (-1.0, 0.0, 1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.0):
        assert lookup(z) == variation._radius_at(gapped, z), ("gapped", z)
    assert lookup(4.5) == 0.0

    # Non-monotonic profile exercising the pre-extracted segment fallback
    non_monotonic = [(0.0, 0.0, 0), (3.0, 0.0, 0), (4.0, 5.0, 0), (2.5, 3.0, 0), (5.0, 8.0, 0), (0.0, 8.0, 0)]
    lookup = variation._make_radius_lookup(non_monotonic)
    for z in (-0.5, 0.0, 1.5, 3.0, 4.0, 5.0, 6.5, 8.0, 9.0):
        assert lookup(z) == variation._radius_at(non_monotonic, z), ("non_monotonic", z)


def _digest_obj(obj, h):
    if isinstance(obj, float):
        # Round to 12 significant digits so libm 1-ULP differences (glibc vs ucrt) stay portable.
        h.update(f"f{obj:.12g};".encode())
    elif isinstance(obj, bool):
        h.update(b"b1" if obj else b"b0")
    elif isinstance(obj, int):
        h.update(f"i{obj};".encode())
    elif isinstance(obj, str):
        b = obj.encode("utf-8")
        h.update(f"s{len(b)}:".encode() + b)
    elif isinstance(obj, Path):
        _digest_obj(obj.name, h)
    elif obj is None:
        h.update(b"N")
    elif isinstance(obj, (list, tuple)):
        h.update(f"L{len(obj)}:".encode())
        for item in obj:
            _digest_obj(item, h)
    elif isinstance(obj, (set, frozenset)):
        h.update(f"S{len(obj)}:".encode())
        for item in sorted(obj):
            _digest_obj(item, h)
    elif isinstance(obj, dict):
        h.update(f"M{len(obj)}:".encode())
        for k, v in sorted(obj.items()):
            _digest_obj(k, h)
            _digest_obj(v, h)
    elif is_dataclass(obj):
        h.update(f"D{type(obj).__name__}:".encode())
        for f in fields(obj):
            _digest_obj(getattr(obj, f.name), h)
    else:
        raise TypeError(type(obj))


def test_realize_determinism_and_flats_snapshot():
    expected = {
        "223": "e0a6971c6b69967e",
        "22LR": "050865ce08c6d6a8",
        "300blackout": "7149de3c84066123",
        "308": "41cf7d864c304ea9",
        "380ACP": "56c4fafe7813bb1a",
        "40CAL": "3575d2fa33a2d15a",
        "45ACP": "b1fb5b242bb639c7",
        "762x39": "0adc0a1e64b7d661",
        "9mm": "e309c710574b20ea",
    }
    for cart in CARTS:
        h = hashlib.sha256()
        for kind in ("loaded", "case", "fired", "bullet"):
            for s in (0, 7, 42):
                seed = variation.copy_seed(s, cart.key, kind)
                cp1 = variation.realize(cart, seed, kind)
                cp2 = variation.realize(cart, seed, kind)
                assert cp1 == cp2, (cart.key, kind, s)
                assert cp1.case_flats == cp2.case_flats and cp1.bullet_flats == cp2.bullet_flats
                _digest_obj(cp1, h)
        assert h.hexdigest()[:16] == expected[cart.key], (cart.key, h.hexdigest()[:16])


def test_refine_horizontal_noise_tolerance():
    # Horizontal segments with trigonometric rounding noise up to 1e-9 mm must not subdivide.
    noisy_box = [
        (0.0, 0.0, 0),
        (1.0, 0.0, 0),
        (5.0, 1e-15, 0),
        (5.0, 4.0, 0),
        (2.0, 4.0 + 1e-15, 0),
        (0.0, 4.0 + 5e-10, 0),
    ]
    ref = profiles.refine(noisy_box, 0.15, outside_only=True)
    # Only the ascending wall (5.0, 1e-15) -> (5.0, 4.0) should be subdivided.
    bottom = [p for p in ref if p[1] < 1e-6]
    top = [p for p in ref if p[1] > 4.0 - 1e-6]
    assert bottom == [(0.0, 0.0, 0), (1.0, 0.0, 0), (5.0, 1e-15, 0)], bottom
    assert top == [(5.0, 4.0, 0), (2.0, 4.0 + 1e-15, 0), (0.0, 4.0 + 5e-10, 0)], top

    # Purely horizontal/descending loop (with axis closure) and +1e-15 mm noise adds zero vertices.
    flat_loop = [
        (0.0, 0.0, 0),
        (5.0, 1e-15, 0),
        (5.0, -2.0, 0),
        (0.0, -2.0 + 1e-15, 0),
    ]
    assert profiles.refine(flat_loop, 0.15, outside_only=True) == flat_loop

    # Genuine ascending segment above the 1e-9 mm tolerance still subdivides.
    sloped = [(0.0, 0.0, 0), (5.0, 1e-6, 0), (5.0, -2.0, 0), (0.0, -2.0, 0)]
    ref_sloped = profiles.refine(sloped, 0.5, outside_only=True)
    assert len(ref_sloped) > len(sloped)

    # Guard-ring branches for wide (> 0.70 mm), narrow (0.35..0.70 mm), and tiny (<= 0.35 mm) head faces.
    base_case = next(c.case for c in CARTS if not c.case.rimfire)
    rp = base_case.primer_cup_dia / 2 + 0.02
    hc = min(base_case.head_chamfer, 0.3 * base_case.rim_thickness)
    r_in = rp + 0.15
    for span, expected_guards in ((1.20, 4), (0.50, 2), (0.25, 0)):
        narrow = replace(base_case, rim_dia=2 * (r_in + span + hc))
        prof = profiles.case_profile(narrow)
        _assert_simple_loop(prof, f"guard span={span}")
        ref_prof = profiles.refine(prof, 0.15, outside_only=True)
        r_out = narrow.rim_dia / 2 - hc
        z0_guards = [p for p in ref_prof if abs(p[1]) < 1e-6 and r_in + 0.05 < p[0] < r_out - 0.05]
        assert len(z0_guards) == expected_guards, (span, len(z0_guards), z0_guards)


def _meridian_edge_attr(prof, segs: int = 96, lo: float = 0.08, hi: float = 0.30):
    """Pure-Python equivalent of mesh.edge_attr along one meridian of a revolved profile."""
    n = len(prof)
    # Unit outward face normals in (r, z) for each segment i -> i+1
    seg_nor = []
    for i in range(n):
        r0, z0, _ = prof[i]
        r1, z1, _ = prof[(i + 1) % n]
        dr, dz = r1 - r0, z1 - z0
        ln = math.hypot(dr, dz)
        seg_nor.append((dz / ln, -dr / ln) if ln > 1e-12 else (0.0, 0.0))

    # Smooth vertex normals in (r, z) (average of adjacent segment normals)
    vnor = []
    for i in range(n):
        n0 = seg_nor[i - 1]
        n1 = seg_nor[i]
        nr, nz = n0[0] + n1[0], n0[1] + n1[1]
        ln = math.hypot(nr, nz)
        vnor.append((nr / ln, nz / ln) if ln > 1e-12 else (0.0, 0.0))

    dth = 2.0 * math.pi / segs
    c_th, s_th = math.cos(dth), math.sin(dth)
    e = []
    for i in range(n):
        r, z, _ = prof[i]
        nr, nz = vnor[i]
        conv = 0.0
        # Meridian neighbours (i-1, i+1)
        for j in ((i - 1) % n, (i + 1) % n):
            dr, dz = prof[j][0] - r, prof[j][1] - z
            ln = math.hypot(dr, dz)
            if ln > 1e-9:
                c = -(nr * dr + nz * dz) / ln
                if c > conv:
                    conv = c
        # Circumferential neighbours at +/- dth on the same ring
        if r >= 1e-6:
            dx, dy = r * (c_th - 1.0), r * s_th
            ln = math.hypot(dx, dy)
            if ln > 1e-9:
                c = -(nr * dx) / ln
                if c > conv:
                    conv = c
        val = max(0.0, min(1.0, (conv - lo) / (hi - lo)))
        e.append(val)

    # Spread one ring (same formula as cartridges/blender/mesh.py:edge_attr)
    out = []
    for i in range(n):
        r = prof[i][0]
        if r < 1e-6:
            acc = e[i] + segs * e[(i - 1) % n] + segs * e[(i + 1) % n]
            cnt = 1.0 + 2.0 * segs
        else:
            # self + 2 circumferential neighbours (same e[i]) + prev + next
            acc = 3.0 * e[i] + e[(i - 1) % n] + e[(i + 1) % n]
            cnt = 5.0
        out.append(max(e[i], acc / cnt))
    return out


def test_centerfire_head_guard_rings_and_no_floor_subdivision():
    for cart in CARTS:
        for kind in ("loaded", "case", "fired"):
            for i in range(7):
                cp = variation.realize(cart, variation.copy_seed(1, cart.key, kind, i), kind)
                c = cp.case
                base = profiles.case_profile(c, cp.crimp)
                ref = profiles.refine(base, 0.15, outside_only=True)
                _assert_simple_loop(ref, f"{cart.key} {kind} {i}")

                if c.rimfire:
                    z0_base = [p for p in base if abs(p[1]) < 1e-6]
                    z0_ref = [p for p in ref if abs(p[1]) < 1e-6]
                    assert len(z0_ref) == len(z0_base), (cart.key, kind, i)
                    continue

                # Zero interior-floor subdivision
                floor = c.pocket_depth + c.web
                fl_base = [p for p in base if abs(p[1] - floor) < 1e-6]
                fl_ref = [p for p in ref if abs(p[1] - floor) < 1e-6]
                assert len(fl_ref) == len(fl_base), (cart.key, kind, i, len(fl_base), len(fl_ref))

                # Four z = 0 guard rings between chamfer corners, and zero refine subdivision on z = 0
                rp = c.primer_cup_dia / 2 + 0.02
                hc = min(c.head_chamfer, 0.3 * c.rim_thickness)
                r_in, r_out = rp + 0.15, c.rim_dia / 2 - hc
                z0_base = [p for p in base if abs(p[1]) < 1e-6 and r_in - 0.05 < p[0] < r_out + 0.05]
                z0_ref = [p for p in ref if abs(p[1]) < 1e-6 and r_in - 0.05 < p[0] < r_out + 0.05]
                assert len(z0_ref) == len(z0_base) == 6, (cart.key, kind, i, len(z0_base), len(z0_ref))

                expected_guards = (r_in + 0.15, r_in + 0.30, r_out - 0.30, r_out - 0.15)
                for pt, exp_r in zip(z0_ref[1:5], expected_guards):
                    assert _close(pt[0], exp_r, 1e-9), (cart.key, pt, exp_r)

                # Exact edge_attr decay across the z = 0 head face: ~0.5231 -> ~0.1046 -> 0.0 <- ~0.1046 <- ~0.5231
                if i == 0 and kind == "loaded":
                    edges = _meridian_edge_attr(ref)
                    z0_idx = [idx for idx, p in enumerate(ref) if abs(p[1]) < 1e-6 and r_in - 0.05 < p[0] < r_out + 0.05]
                    vals = [edges[idx] for idx in z0_idx]
                    assert len(vals) == 6, (cart.key, vals)
                    assert _close(vals[0], 0.5231, 5e-4) and _close(vals[5], 0.5231, 5e-4), (cart.key, vals)
                    assert _close(vals[1], 0.1046, 5e-4) and _close(vals[4], 0.1046, 5e-4), (cart.key, vals)
                    assert vals[2] == 0.0 and vals[3] == 0.0, (cart.key, vals)


def test_flat_and_scratch_use_slots():
    assert "__slots__" in variation.Flat.__dict__
    assert "__slots__" in variation.Scratch.__dict__
    f = variation.Flat(1.0, 0.0, 0.2)
    s = variation.Scratch(1.0, 0.0, 0.1, 1.0, 0.12, 0.04)
    assert not hasattr(f, "__dict__")
    assert not hasattr(s, "__dict__")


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
