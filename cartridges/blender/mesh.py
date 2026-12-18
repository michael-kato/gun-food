"""Mesh construction in Blender: lathe-revolved parts, stamped headstamps, cavity attribute."""

from __future__ import annotations

import contextlib
import math
import random
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

MM = 0.001  # Blender units are metres; specs are millimetres

CASE_SEGMENTS = 64
BULLET_SEGMENTS = 48
PRIMER_SEGMENTS = 32
STAMP_DEPTH = 0.16  # mm, how deep headstamp letter cores are pressed in
MICRO_AMP = 0.008  # mm, micro relief on smooth surfaces (scaled per copy, see variation.Copy.micro)
MICRO_EDGE = 3.0  # times as much right at an edge (mouth, rim, bullet tip and base)
MICRO_FALLOFF = 0.8  # mm, how fast the edge boost fades
FINE_STEP = 0.15  # mm, mesh spacing on parts with flat spots or fine scratches
FLAT_DEPTH = 0.045  # a flat spot's plane sits at most this times its size below the surface


@dataclass(frozen=True)
class MicroRelief:
    """Parameters for separable micro relief fused into ``lathe``."""

    amount: float
    seed: int
    edges: tuple[float, ...] = ()
    waves: int = 16


def _micro_relief_waves(seed: int, waves: int = 16):
    """Sample wave parameters ``(m, kz, ph, a)`` in the exact RNG draw order of ``micro_relief``."""
    rng = np.random.default_rng(seed)
    m = rng.integers(2, 18, waves) * rng.choice((-1, 1), waves)  # whole waves around the part
    kz = 2 * np.pi / rng.uniform(1.5, 6.0, waves) * rng.choice((-1, 1), waves)
    ph = rng.uniform(0, 2 * np.pi, waves)
    a = rng.uniform(0.4, 1.0, waves)
    return m, kz, ph, a


def _apply_micro_relief_grid(
    rr: np.ndarray,
    z_np: np.ndarray,
    th: np.ndarray,
    amount: float,
    seed: int,
    edges=(),
    waves: int = 16,
) -> np.ndarray:
    """Apply separable micro relief to post-offset radii ``rr`` of shape ``(num_rings, segments)`` (mm)."""
    if amount <= 0 or rr.size == 0:
        return rr
    m, kz, ph, a = _micro_relief_waves(seed, waves)
    a_norm = a / np.sqrt((a * a).sum() / 2)
    z_phase = np.outer(z_np, kz) + ph
    th_m = np.outer(m, th)
    sin_th = np.sin(th_m) * a_norm[:, None]
    cos_th = np.cos(th_m) * a_norm[:, None]
    h = np.cos(z_phase) @ sin_th
    h += np.sin(z_phase) @ cos_th
    h *= 0.8
    np.tanh(h, out=h)
    h *= 0.5
    h += 0.5
    boost = np.zeros(z_np.shape[0], dtype=np.float64)
    for e in edges:
        np.maximum(boost, np.exp(-np.abs(z_np - e) / MICRO_FALLOFF), out=boost)
    ring_scale = -MICRO_AMP * amount * (1.0 + (MICRO_EDGE - 1.0) * boost)
    h *= ring_scale[:, None]
    fade = rr / 0.6
    np.clip(fade, 0.0, 1.0, out=fade)
    h *= fade
    h[rr <= 1e-6] = 0.0
    h += rr
    return h


def lathe(name: str, profile, segments: int, offset=None, relief: MicroRelief | None = None, shade: bool = True) -> bpy.types.Mesh:
    """Revolve a closed ``(r, z, mat)`` profile (mm) around Z into a watertight mesh (m).

    ``offset(r, z, theta) -> (num_rings, segments) mm`` moves non-pole ring vertices radially
    (dents, out-of-round). When ``relief`` is given with ``relief.amount > 0``, separable
    micro relief is applied to the post-offset radii on the ``(num_rings, segments)`` grid.
    """
    n = len(profile)
    r = np.fromiter((p[0] for p in profile), dtype=np.float64, count=n)
    z = np.fromiter((p[1] for p in profile), dtype=np.float64, count=n)
    mat_arr = np.fromiter((p[2] for p in profile), dtype=np.uint32, count=n)

    is_pole = r < 1e-6
    ring_counts = np.where(is_pole, 1, segments).astype(np.uint32)
    ring_starts = np.empty(n, dtype=np.uint32)
    if n > 0:
        ring_starts[0] = 0
        if n > 1:
            np.cumsum(ring_counts[:-1], out=ring_starts[1:])
        total_verts = int(ring_starts[-1] + ring_counts[-1])
    else:
        total_verts = 0

    th = (2.0 * np.pi / segments) * np.arange(segments, dtype=np.float64)
    cs = np.cos(th)
    sn = np.sin(th)

    verts = np.empty((total_verts, 3), dtype=np.float64)
    pole_idx = np.nonzero(is_pole)[0]
    if pole_idx.size:
        p_starts = ring_starts[pole_idx]
        verts[p_starts, 0] = 0.0
        verts[p_starts, 1] = 0.0
        verts[p_starts, 2] = z[pole_idx] * MM

    non_pole_idx = np.nonzero(~is_pole)[0]
    if non_pole_idx.size:
        r_np = r[non_pole_idx]
        z_np = z[non_pole_idx]
        if offset is not None:
            off = np.asarray(offset(r_np, z_np, th), dtype=np.float64)
            rr = np.maximum(0.0, r_np[:, None] + off)
        else:
            rr = np.broadcast_to(r_np[:, None], (non_pole_idx.size, segments))
        if relief is not None and relief.amount > 0:
            rr = _apply_micro_relief_grid(rr, z_np, th, relief.amount, relief.seed, relief.edges, relief.waves)
        rr_m = rr * MM
        v_idx = (ring_starts[non_pole_idx, None] + np.arange(segments, dtype=np.uint32)[None, :]).ravel()
        verts[v_idx, 0] = (rr_m * cs[None, :]).ravel()
        verts[v_idx, 1] = (rr_m * sn[None, :]).ravel()
        verts[v_idx, 2] = np.repeat(z_np * MM, segments)

    # counter-clockwise profiles (in r-z) give outward normals with this winding
    if n > 0:
        r_next = np.roll(r, -1)
        z_next = np.roll(z, -1)
        flip = float(np.sum(r * z_next - r_next * z)) < 0.0

        a0_arr = ring_starts
        b0_arr = np.roll(ring_starts, -1)
        an_arr = ring_counts
        bn_arr = np.roll(ring_counts, -1)
        valid = ~((an_arr == 1) & (bn_arr == 1))

        a0_v = a0_arr[valid]
        b0_v = b0_arr[valid]
        an_v = an_arr[valid]
        bn_v = bn_arr[valid]
        mat_v = mat_arr[valid]
        num_bands = a0_v.size
    else:
        flip = False
        num_bands = 0

    num_polys = num_bands * segments
    if num_polys > 0:
        band_poly_len = np.where((an_v == 1) | (bn_v == 1), 3, 4).astype(np.uint32)
        loop_total = np.repeat(band_poly_len, segments)
        material_index = np.repeat(mat_v, segments)
        loop_start = np.empty(num_polys, dtype=np.uint32)
        loop_start[0] = 0
        if num_polys > 1:
            np.cumsum(loop_total[:-1], out=loop_start[1:])
        total_loops = int(loop_start[-1] + loop_total[-1])

        band_loop_counts = band_poly_len * segments
        band_loop_starts = np.empty(num_bands, dtype=np.uint32)
        band_loop_starts[0] = 0
        if num_bands > 1:
            np.cumsum(band_loop_counts[:-1], out=band_loop_starts[1:])

        k = np.arange(segments, dtype=np.uint32)
        k2 = (k + 1) % segments
        vertex_index = np.empty(total_loops, dtype=np.uint32)

        q_idx = np.nonzero((an_v > 1) & (bn_v > 1))[0]
        if q_idx.size:
            qa = a0_v[q_idx, None]
            qb = b0_v[q_idx, None]
            quads = np.empty((q_idx.size, segments, 4), dtype=np.uint32)
            if not flip:
                quads[:, :, 0] = qa + k
                quads[:, :, 1] = qa + k2
                quads[:, :, 2] = qb + k2
                quads[:, :, 3] = qb + k
            else:
                quads[:, :, 0] = qb + k
                quads[:, :, 1] = qb + k2
                quads[:, :, 2] = qa + k2
                quads[:, :, 3] = qa + k
            q_loop_idx = (band_loop_starts[q_idx, None] + np.arange(segments * 4, dtype=np.uint32)[None, :]).ravel()
            vertex_index[q_loop_idx] = quads.ravel()

        ta_idx = np.nonzero(an_v == 1)[0]
        if ta_idx.size:
            ta_a = a0_v[ta_idx, None]
            ta_b = b0_v[ta_idx, None]
            tris = np.empty((ta_idx.size, segments, 3), dtype=np.uint32)
            if not flip:
                tris[:, :, 0] = ta_a
                tris[:, :, 1] = ta_b + k2
                tris[:, :, 2] = ta_b + k
            else:
                tris[:, :, 0] = ta_b + k
                tris[:, :, 1] = ta_b + k2
                tris[:, :, 2] = ta_a
            ta_loop_idx = (band_loop_starts[ta_idx, None] + np.arange(segments * 3, dtype=np.uint32)[None, :]).ravel()
            vertex_index[ta_loop_idx] = tris.ravel()

        tb_idx = np.nonzero(bn_v == 1)[0]
        if tb_idx.size:
            tb_a = a0_v[tb_idx, None]
            tb_b = b0_v[tb_idx, None]
            tris = np.empty((tb_idx.size, segments, 3), dtype=np.uint32)
            if not flip:
                tris[:, :, 0] = tb_a + k
                tris[:, :, 1] = tb_a + k2
                tris[:, :, 2] = tb_b
            else:
                tris[:, :, 0] = tb_b
                tris[:, :, 1] = tb_a + k2
                tris[:, :, 2] = tb_a + k
            tb_loop_idx = (band_loop_starts[tb_idx, None] + np.arange(segments * 3, dtype=np.uint32)[None, :]).ravel()
            vertex_index[tb_loop_idx] = tris.ravel()

    me = bpy.data.meshes.new(name)
    if total_verts:
        me.vertices.add(total_verts)
        me.vertices.foreach_set("co", verts.astype(np.float32, copy=False).ravel())
    if num_polys:
        me.loops.add(total_loops)
        me.loops.foreach_set("vertex_index", vertex_index)
        me.polygons.add(num_polys)
        me.polygons.foreach_set("loop_start", loop_start)
        me.polygons.foreach_set("loop_total", loop_total)
        me.polygons.foreach_set("material_index", material_index)
    me.update(calc_edges=True)
    if shade:
        finish_shading(me)
    return me


def micro_relief(me: bpy.types.Mesh, amount: float, seed: int, edges=(), waves: int = 16) -> None:
    """Press a few microns of smooth waviness into a lathed part, so reflections wobble a little
    instead of looking machined-perfect. Stronger within ~1 mm of the heights in ``edges``
    (mm), where real parts take their knocks.

    The relief only ever goes inward (radially), so measured diameters stay inside their
    tolerance bands; inner and outer walls move together, so wall thickness holds. Wavelengths
    stay above ~1.5 mm, which the lathe's vertex spacing can carry without aliasing.
    """
    if amount <= 0:
        return
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) / MM
    r = np.hypot(co[:, 0], co[:, 1])
    th = np.arctan2(co[:, 1], co[:, 0])
    z = co[:, 2]
    m, kz, ph, a = _micro_relief_waves(seed, waves)
    h = np.sin(np.outer(th, m) + np.outer(z, kz) + ph) @ a / np.sqrt((a * a).sum() / 2)
    h = 0.5 + 0.5 * np.tanh(0.8 * h)  # 0-1, pressed in
    boost = np.zeros(n)
    for e in edges:
        boost = np.maximum(boost, np.exp(-np.abs(z - e) / MICRO_FALLOFF))
    off = -MICRO_AMP * amount * (1 + (MICRO_EDGE - 1) * boost) * h
    off *= np.clip(r / 0.6, 0.0, 1.0)  # fade out toward the axis (bullet tips, head centre)
    scale = np.where(r > 1e-6, (r + off) / np.maximum(r, 1e-6), 1.0)
    co[:, 0] *= scale
    co[:, 1] *= scale
    me.vertices.foreach_set("co", (co * MM).ravel())
    me.update()


def deform_surface(me: bpy.types.Mesh, flats=(), scratches=()) -> None:
    """Apply ``flats`` and ``scratches`` in one buffer roundtrip and one ``me.update()``.

    Reads vertex coordinates and normals once, computes polar coordinates and the outward
    normal mask once, runs ``flats`` before ``scratches`` (recomputing ``r`` and ``th`` only
    for vertices displaced by flats and widening the scratch Z-search window by ``z_slack``),
    then writes coordinates back once.
    """
    if not flats and not scratches:
        return
    n = len(me.vertices)
    if not n:
        return
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) / MM
    nor = np.empty(n * 3)
    me.vertex_normals.foreach_get("vector", nor)
    nor = nor.reshape(-1, 3)
    r = np.hypot(co[:, 0], co[:, 1])
    th = np.arctan2(co[:, 1], co[:, 0])
    outward = nor[:, 0] * np.cos(th) + nor[:, 1] * np.sin(th) > 0.2
    z_slack = 0.0

    if flats:
        ztop = co[:, 2].max()
        co0 = co.copy()
        z0 = co0[:, 2]

        # Partition vertices into M uniform angular sectors over [-pi, pi], sorted by z0 within each sector.
        n_sec = 32
        two_pi = 2.0 * math.pi
        sector_w = two_pi / n_sec
        half_w = 0.5 * sector_w
        inv_sector_w = n_sec / two_pi
        sec_centers = tuple(-math.pi + (s + 0.5) * sector_w for s in range(n_sec))

        sec = np.clip(np.floor((th + np.pi) * inv_sector_w).astype(np.intp), 0, n_sec - 1)
        order = np.lexsort((z0, sec))
        z_sec = z0[order]
        nor_sec = nor[order]
        sec_offsets = np.empty(n_sec + 1, dtype=np.intp)
        sec_offsets[0] = 0
        np.cumsum(np.bincount(sec, minlength=n_sec), out=sec_offsets[1:])
        all_idx = [order[sec_offsets[s] : sec_offsets[s + 1]] for s in range(n_sec)]
        all_z = [z_sec[sec_offsets[s] : sec_offsets[s + 1]] for s in range(n_sec)]
        all_nor = [nor_sec[sec_offsets[s] : sec_offsets[s + 1]] for s in range(n_sec)]

        out_mask = outward[order]
        out_order = order[out_mask]
        if len(out_order):
            z_out = z_sec[out_mask]
            r_out = r[out_order]
            r_clip_out = np.maximum(r_out, 0.5)
            th_out = th[out_order]
            out_offsets = np.empty(n_sec + 1, dtype=np.intp)
            out_offsets[0] = 0
            np.cumsum(np.bincount(sec[out_order], minlength=n_sec), out=out_offsets[1:])
            out_s_idx = [out_order[out_offsets[s] : out_offsets[s + 1]] for s in range(n_sec)]
            out_s_z = [z_out[out_offsets[s] : out_offsets[s + 1]] for s in range(n_sec)]
            out_s_r = [r_out[out_offsets[s] : out_offsets[s + 1]] for s in range(n_sec)]
            out_s_rclip = [r_clip_out[out_offsets[s] : out_offsets[s + 1]] for s in range(n_sec)]
            out_s_th = [th_out[out_offsets[s] : out_offsets[s + 1]] for s in range(n_sec)]
            out_r_max = [float(a.max()) if len(a) else -math.inf for a in out_s_r]
            out_r_min_clip = [float(a.min()) if len(a) else 0.5 for a in out_s_rclip]
            r_max = float(r_out.max())
        else:
            out_s_idx = out_s_z = out_s_r = out_s_rclip = out_s_th = ()
            out_r_max = out_r_min_clip = ()
            r_max = 0.0

        track_moved = bool(scratches) and bool(len(out_order))
        moved = np.zeros(n, dtype=bool) if track_moved else None
        xy_slack = 0.0
        xy_slack_sq = 0.0
        half_sec = n_sec // 2
        for f in flats:
            if f.z >= ztop - 0.05:  # a flattened tip
                z_thresh = ztop - 2.0 * z_slack - 1e-6
                best_z = -math.inf
                best_i = -1
                for s in range(n_sec):
                    zs_sec = all_z[s]
                    if not len(zs_sec):
                        continue
                    lo = int(zs_sec.searchsorted(z_thresh, side="left"))
                    if lo >= len(zs_sec):
                        continue
                    sub = all_idx[s][lo:]
                    zs = co[sub, 2]
                    z_cur = float(zs.max())
                    if best_i < 0 or z_cur > best_z:
                        best_z = z_cur
                        best_i = int(sub[zs == z_cur].min())
                    elif z_cur == best_z:
                        cand_i = int(sub[zs == z_cur].min())
                        if cand_i < best_i:
                            best_i = cand_i
                i = best_i
            elif not len(out_order):
                i = 0
            else:  # the outside vertex nearest (z, theta)
                ft = ((f.theta + math.pi) % two_pi) - math.pi
                s0 = int((ft + math.pi) * inv_sector_w) % n_sec
                best_score = -math.inf
                best_i = -1
                w = 0.5 + z_slack
                z_s0 = out_s_z[s0]
                if len(z_s0):
                    lo = int(z_s0.searchsorted(f.z - w, side="left"))
                    hi = int(z_s0.searchsorted(f.z + w, side="right"))
                    if lo == hi:
                        lo, hi = 0, len(z_s0)
                        sub = out_s_idx[s0]
                        arc = np.abs((out_s_th[s0] - f.theta + np.pi) % two_pi - np.pi) * out_s_rclip[s0]
                        scores = out_s_r[s0] - 5.0 * (np.abs(co[sub, 2] - f.z) + arc)
                        best_score = float(scores.max())
                        best_i = int(sub[scores == best_score].min())
                    else:
                        sub = out_s_idx[s0][lo:hi]
                        arc = np.abs((out_s_th[s0][lo:hi] - f.theta + np.pi) % two_pi - np.pi) * out_s_rclip[s0][lo:hi]
                        scores = out_s_r[s0][lo:hi] - 5.0 * (np.abs(co[sub, 2] - f.z) + arc)
                        best_score = float(scores.max())
                        best_i = int(sub[scores == best_score].min())
                        req_w = z_slack + max(0.0, (out_r_max[s0] - best_score) / 5.0) + 1e-6
                        if req_w > w:
                            lo = int(z_s0.searchsorted(f.z - req_w, side="left"))
                            hi = int(z_s0.searchsorted(f.z + req_w, side="right"))
                            sub = out_s_idx[s0][lo:hi]
                            arc = np.abs((out_s_th[s0][lo:hi] - f.theta + np.pi) % two_pi - np.pi) * out_s_rclip[s0][lo:hi]
                            scores = out_s_r[s0][lo:hi] - 5.0 * (np.abs(co[sub, 2] - f.z) + arc)
                            best_score = float(scores.max())
                            best_i = int(sub[scores == best_score].min())
                for d in range(1, half_sec + 1):
                    if best_i >= 0 and r_max - 2.5 * (d - 1) * sector_w < best_score - 1e-9:
                        break
                    s_pair = ((s0 + d) % n_sec,) if d == half_sec else ((s0 + d) % n_sec, (s0 - d) % n_sec)
                    for s in s_pair:
                        z_s = out_s_z[s]
                        if not len(z_s):
                            continue
                        d_center = abs(((sec_centers[s] - ft + math.pi) % two_pi) - math.pi)
                        dth_min = max(0.0, d_center - half_w - 1e-9)
                        sec_ub = out_r_max[s] - 5.0 * dth_min * out_r_min_clip[s]
                        if best_i >= 0 and sec_ub < best_score - 1e-9:
                            continue
                        if best_i >= 0:
                            req_w = z_slack + max(0.0, (sec_ub - best_score) / 5.0) + 1e-6
                            lo = int(z_s.searchsorted(f.z - req_w, side="left"))
                            hi = int(z_s.searchsorted(f.z + req_w, side="right"))
                        else:
                            lo, hi = 0, len(z_s)
                        if lo >= hi:
                            continue
                        sub = out_s_idx[s][lo:hi]
                        arc = np.abs((out_s_th[s][lo:hi] - f.theta + np.pi) % two_pi - np.pi) * out_s_rclip[s][lo:hi]
                        scores = out_s_r[s][lo:hi] - 5.0 * (np.abs(co[sub, 2] - f.z) + arc)
                        s_best = float(scores.max())
                        if best_i < 0 or s_best > best_score:
                            best_score = s_best
                            best_i = int(sub[scores == s_best].min())
                        elif s_best == best_score:
                            cand_i = int(sub[scores == s_best].min())
                            if cand_i < best_i:
                                best_i = cand_i
                i = best_i
            # Inline 3D tangent-frame math (avoids per-flat 3-element np.cross / np.linalg.norm overhead)
            cx, cy, cz = float(co[i, 0]), float(co[i, 1]), float(co[i, 2])
            c = np.array((cx, cy, cz))
            nx, ny, nz = float(nor[i, 0]), float(nor[i, 1]), float(nor[i, 2])
            n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
            inv_n = 1.0 / (n_len if n_len > 1e-9 else 1e-9)
            n0x, n0y, n0z = nx * inv_n, ny * inv_n, nz * inv_n
            sx, sy = math.cos(f.tilt_dir), math.sin(f.tilt_dir)
            if abs(n0x * sx + n0y * sy) < 0.9:
                tx, ty, tz = -n0z * sy, n0z * sx, n0x * sy - n0y * sx
            else:
                tx, ty, tz = n0y, -n0x, 0.0
            t_len = math.sqrt(tx * tx + ty * ty + tz * tz)
            inv_t = 1.0 / (t_len if t_len > 1e-9 else 1e-9)
            tx, ty, tz = tx * inv_t, ty * inv_t, tz * inv_t
            ct, st = math.cos(f.tilt), math.sin(f.tilt)
            nrmx = ct * n0x + st * tx
            nrmy = ct * n0y + st * ty
            nrmz = ct * n0z + st * tz
            e1x, e1y, e1z = -nrmz * nrmx, -nrmz * nrmy, 1.0 - nrmz * nrmz  # footprint axes: along the part, around it
            e1_len = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
            if e1_len < 0.1:
                e1x, e1y, e1z = 0.0, nrmz, -nrmy
                e1_len = math.sqrt(e1y * e1y + e1z * e1z)
            inv_e1 = 1.0 / e1_len
            e1x, e1y, e1z = e1x * inv_e1, e1y * inv_e1, e1z * inv_e1
            e2x = nrmy * e1z - nrmz * e1y
            e2y = nrmz * e1x - nrmx * e1z
            e2z = nrmx * e1y - nrmy * e1x
            nrm = np.array((nrmx, nrmy, nrmz))
            e1 = np.array((e1x, e1y, e1z))
            e2 = np.array((e2x, e2y, e2z))

            r_bound = 1.25 * f.radius
            half_z = r_bound + z_slack + 1e-6
            z_lo = cz - half_z
            z_hi = cz + half_z
            r_c = math.hypot(cx, cy)
            r_xy = r_bound + xy_slack + 1e-6
            if r_c > r_xy:
                th_c = math.atan2(cy, cx)
                dth = math.asin(r_xy / r_c)
                s_lo = math.floor((th_c - dth + math.pi) * inv_sector_w)
                s_hi = math.floor((th_c + dth + math.pi) * inv_sector_w)
                if s_hi - s_lo + 1 >= n_sec:
                    sectors = range(n_sec)
                else:
                    sectors = [s % n_sec for s in range(s_lo, s_hi + 1)]
            else:
                sectors = range(n_sec)

            idx_parts = []
            nor_parts = []
            for s in sectors:
                z_s = all_z[s]
                if not len(z_s):
                    continue
                lo = int(z_s.searchsorted(z_lo, side="left"))
                hi = int(z_s.searchsorted(z_hi, side="right"))
                if lo < hi:
                    idx_parts.append(all_idx[s][lo:hi])
                    nor_parts.append(all_nor[s][lo:hi])
            if not idx_parts:
                continue
            if len(idx_parts) == 1:
                band = idx_parts[0]
                nor_band = nor_parts[0]
            else:
                band = np.concatenate(idx_parts)
                nor_band = np.concatenate(nor_parts)
            rel_band = co[band] - c
            mask = (np.einsum("ij,ij->i", rel_band, rel_band) < r_bound * r_bound) & (nor_band @ nrm > 0.6)
            if not mask.any():
                continue
            cand = band[mask]
            rel = rel_band[mask]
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
            cap = min(f.max_depth, FLAT_DEPTH * f.radius) / max(f.strength, 1e-3)
            h = np.maximum(along - max(along[inside].min(), -cap), 0.0)  # height above the plane
            dish = f.cup * h[inside].max() * np.clip(1 - s * s, 0.0, 1.0)
            u = np.clip((1.0 - s) / 0.35, 0.0, 1.0)
            disp = f.strength * (h + dish) * u * u * (3 - 2 * u)
            co[cand] -= disp[:, None] * nrm
            delta = co[cand] - co0[cand]
            dxy_sq = float((delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]).max())
            if dxy_sq > xy_slack_sq:
                xy_slack_sq = dxy_sq
                xy_slack = math.sqrt(dxy_sq)
            dz = float(np.abs(delta[:, 2]).max())
            if dz > z_slack:
                z_slack = dz
            if track_moved:
                moved[cand[inside]] = True
        if track_moved:
            moved_idx = np.nonzero(moved)[0]
            if moved_idx.size:
                r[moved_idx] = np.hypot(co[moved_idx, 0], co[moved_idx, 1])
                th[moved_idx] = np.arctan2(co[moved_idx, 1], co[moved_idx, 0])
                r_out = r[out_order]
                th_out = th[out_order]
    else:
        out_order = np.nonzero(outward)[0]
        if not len(out_order):
            return
        z_out = co[out_order, 2]
        r_out = r[out_order]
        th_out = th[out_order]

    if scratches and len(out_order):
        z_raw = co[out_order, 2] if z_slack > 0.0 else z_out
        r_raw = r_out
        th_raw = th_out

        two_pi = 2.0 * math.pi
        pi = math.pi
        z_min = float(z_raw.min())
        z_max = float(z_raw.max())
        z_span = z_max - z_min
        if z_span > 0.0:
            nz = max(1, min(128, int(math.ceil(z_span / 0.75))))
            inv_dz = nz / z_span
            z_bin = ((z_raw - z_min) * inv_dz).astype(np.int32)
            np.clip(z_bin, 0, nz - 1, out=z_bin)
        else:
            nz = 1
            inv_dz = 0.0
            z_bin = np.zeros(len(out_order), dtype=np.int32)

        n_th = 64
        inv_dth = n_th / two_pi
        th_pos = np.where(th_raw < 0.0, th_raw + two_pi, th_raw)
        th_bin = (th_pos * inv_dth).astype(np.int32)
        th_bin[th_bin >= n_th] = 0

        r_min = np.full(nz, np.inf)
        np.minimum.at(r_min, z_bin, r_raw)
        r_min_list = r_min.tolist()

        cell = z_bin * n_th + th_bin
        cell_order = np.argsort(cell, kind="stable")
        counts = np.bincount(cell, minlength=nz * n_th)
        offsets = np.empty(nz * n_th + 1, dtype=np.intp)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        offsets_list = offsets.tolist()

        grid_idx = out_order[cell_order]
        z_grid = z_raw[cell_order]
        r_grid = r_raw[cell_order]
        th_grid = th_raw[cell_order]
        disp_out = np.zeros(len(grid_idx))

        starts: list[int] = []
        lengths: list[int] = []
        s_indices: list[int] = []
        s_params: list[tuple[float, ...]] = []
        batch_total = 0
        chunk_cap = 262_144

        def _flush() -> None:
            nonlocal batch_total
            if not starts:
                return
            st = np.asarray(starts, dtype=np.intp)
            ln = np.asarray(lengths, dtype=np.intp)
            si = np.asarray(s_indices, dtype=np.intp)
            vidx = np.arange(batch_total, dtype=np.intp)
            cum = np.cumsum(ln)
            vidx += np.repeat(st - (cum - ln), ln)
            sidx = np.repeat(si, ln)

            params = np.asarray(s_params, dtype=np.float64)
            dz = z_grid[vidx] - params[sidx, 0]
            dt = ((th_grid[vidx] - params[sidx, 1] + pi) % two_pi - pi) * r_grid[vidx]
            mask = (np.abs(dz) < params[sidx, 2]) & (np.abs(dt) < params[sidx, 3])
            if mask.any():
                v_m = vidx[mask]
                s_m = sidx[mask]
                dz_m = dz[mask]
                dt_m = dt[mask]
                ca_m = params[s_m, 4]
                sa_m = params[s_m, 5]
                hl_m = params[s_m, 6]
                w_m = params[s_m, 7]
                d_m = params[s_m, 8]
                b_m = params[s_m, 9]
                x = (dz_m * ca_m + dt_m * sa_m) / hl_m  # -1..1 along
                one_m_x2 = 1.0 - x * x
                across = (dt_m * ca_m - dz_m * sa_m) - b_m * one_m_x2
                groove = (np.maximum(0.0, 1.0 - np.abs(across) / w_m) ** 1.5) * np.sqrt(np.maximum(0.0, one_m_x2))
                pos = groove > 0.0
                if pos.any():
                    np.maximum.at(disp_out, v_m[pos], d_m[pos] * groove[pos])

            starts.clear()
            lengths.clear()
            s_indices.clear()
            s_params.clear()
            batch_total = 0

        for s in scratches:
            length = s.length
            width = s.width
            depth = s.depth
            if length <= 0.0 or width <= 0.0 or depth <= 0.0:
                continue
            half_len = length / 2
            bend = s.bend
            cross_lim = width + abs(bend)
            ca, sa = math.cos(s.angle), math.sin(s.angle)
            z_reach = half_len * abs(ca) + cross_lim * abs(sa) + 1e-9
            dt_reach = half_len * abs(sa) + cross_lim * abs(ca) + 1e-9
            sz = s.z
            if sz + z_reach < z_min or sz - z_reach > z_max:
                continue
            if nz == 1:
                iz0 = 0
                iz1 = 0
            else:
                iz0 = int(math.floor((sz - z_reach - z_min) * inv_dz))
                iz1 = int(math.floor((sz + z_reach - z_min) * inv_dz))
                if iz0 < 0:
                    iz0 = 0
                if iz1 >= nz:
                    iz1 = nz - 1
                if iz0 > iz1:
                    continue
            s_theta = s.theta
            s_th = s_theta % two_pi
            p_idx = len(s_params)
            added = False

            for iz in range(iz0, iz1 + 1):
                row_start = iz * n_th
                row_end = row_start + n_th
                a_all = offsets_list[row_start]
                b_all = offsets_list[row_end]
                if a_all == b_all:
                    continue
                rm = r_min_list[iz]
                if rm <= 0.0:
                    a0, b0_off, a1, b1_off = a_all, b_all, 0, 0
                else:
                    dth_reach = dt_reach / rm + 1e-12
                    if dth_reach >= pi:
                        a0, b0_off, a1, b1_off = a_all, b_all, 0, 0
                    else:
                        b0 = int(math.floor((s_th - dth_reach) * inv_dth))
                        b1 = int(math.floor((s_th + dth_reach) * inv_dth))
                        if b1 - b0 + 1 >= n_th:
                            a0, b0_off, a1, b1_off = a_all, b_all, 0, 0
                        else:
                            it0 = b0 % n_th
                            it1 = b1 % n_th
                            if it0 <= it1:
                                a0 = offsets_list[row_start + it0]
                                b0_off = offsets_list[row_start + it1 + 1]
                                a1 = b1_off = 0
                            else:
                                a0 = offsets_list[row_start + it0]
                                b0_off = b_all
                                a1 = a_all
                                b1_off = offsets_list[row_start + it1 + 1]
                if b0_off > a0:
                    starts.append(a0)
                    ln0 = b0_off - a0
                    lengths.append(ln0)
                    s_indices.append(p_idx)
                    batch_total += ln0
                    added = True
                if b1_off > a1:
                    starts.append(a1)
                    ln1 = b1_off - a1
                    lengths.append(ln1)
                    s_indices.append(p_idx)
                    batch_total += ln1
                    added = True
            if added:
                s_params.append((sz, s_theta, z_reach, dt_reach, ca, sa, half_len, width, depth, bend))
                if batch_total >= chunk_cap:
                    _flush()
        _flush()

        moved_s = np.nonzero(disp_out > 0.0)[0]
        if len(moved_s):
            m_idx = grid_idx[moved_s]
            co[m_idx] -= nor[m_idx] * disp_out[moved_s, None]
    me.vertices.foreach_set("co", (co * MM).ravel())
    me.update()


def press_flats(me: bpy.types.Mesh, flats) -> None:
    """Press flat spots (``variation.Flat``) into a lathed part. Inside each footprint (an
    ellipse ``radius`` along its long half-axis, with a wobbly outline) the surface is pushed
    toward the plane through the footprint's lowest point, by ``strength`` (1: dead flat),
    dished by ``cup``; the outer third blends back into the surface. The plane never sits
    deeper than FLAT_DEPTH times the footprint (or ``max_depth``), so a footprint reaching
    over a corner or the tip's dome flattens rather than crushes it. Vertices move along the plane's normal, so a flat can sit anywhere, the very tip
    of a bullet included; only the outside moves (inner walls face away from the plane)."""
    deform_surface(me, flats, ())


def scratch_lines(me: bpy.types.Mesh, scratches) -> None:
    """Press tiny scratches (``variation.Scratch``) into a lathed part: each a shallow V-ish
    groove (sharp in the middle, so it catches a thin line of light) tapering out at both ends, along a short, slightly bent path measured
    on the surface (z along the axis, arc length around it). Vertices sink along their
    normals; crossing scratches don't stack; only the outside moves."""
    deform_surface(me, (), scratches)


def finish_shading(me: bpy.types.Mesh, angle: float = 40.0) -> None:
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(angle))


# ---------------------------------------------------------------- headstamps
#
# A headstamp is a list of placed shapes: ``(shape, matrix, extra_depth)``. The matrix
# places the shape in the head's plane (mm, reading from +Z); a shape is a character or
# a tuple centred on the origin: ("annulus", r_in, r_out), ("disc", r) or
# ("plus", arm, half_width). Stroke offsets grow (+) or thin (-) every kind alike.

# symbols, in units of the letter height
SYMBOL_SHAPES = {
    "nato": (("annulus", 0.40, 0.55), ("plus", 0.27, 0.075)),  # circled cross
    "ring": (("annulus", 0.36, 0.50), ("disc", 0.13)),  # a maker's roundel
    "dot": (("disc", 0.16),),
}


@dataclass(frozen=True)
class _Glyph2D:
    """Normalized 2D glyph outline at cap=1.0 in the z=0 plane (pure Python/NumPy, safe across reset_scene)."""

    verts_xy: np.ndarray  # shape (N, 2), float64
    faces: tuple[tuple[int, ...], ...]  # CCW (+Z normal) vertex index tuples
    boundary_edges: tuple[tuple[int, int], ...]  # directed boundary edges (u, v) with interior on the left
    area: float
    width: float


_EMPTY_GLYPH_2D = _Glyph2D(np.empty((0, 2), dtype=np.float64), (), (), 0.0, 0.0)
_DEFAULT_FONT = "default"
_glyph_2d_cache: dict[tuple[str, str, float], _Glyph2D | None] = {}
_glyph_resolved_cache: dict[tuple[str, str, float], _Glyph2D] = {}
_glyph_width_cache: dict[tuple[str, str], float] = {}


def _norm_offset_ratio(offset_ratio: float) -> float:
    return 0.0 if abs(offset_ratio) < 1e-9 else round(float(offset_ratio), 6)


def _extract_and_validate_2d(me: bpy.types.Mesh) -> _Glyph2D | None:
    """Extract a validated normalized 2D outline from a flat font mesh, or None if invalid/self-intersecting."""
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-7)
        if not bm.faces:
            return None
        bm.normal_update()
        # Clean 2D outline: positive area, consistent +Z orientation, no wire/non-manifold edges, no pinched boundary verts.
        area = 0.0
        for f in bm.faces:
            a = f.calc_area()
            if a <= 1e-12 or f.normal.z <= 0.5:
                return None
            area += a
        for e in bm.edges:
            if len(e.link_faces) not in (1, 2):
                return None
        for v in bm.verts:
            bdeg = sum(1 for e in v.link_edges if len(e.link_faces) == 1)
            if bdeg not in (0, 2):
                return None
        # Zero 2D self-intersections: check triangulated faces with a BVH.
        bm_tri = bm.copy()
        try:
            bmesh.ops.triangulate(bm_tri, faces=bm_tri.faces[:])
            bm_tri.faces.ensure_lookup_table()
            tree = BVHTree.FromBMesh(bm_tri)
            for a, b in tree.overlap(tree):
                if a < b and not ({v.index for v in bm_tri.faces[a].verts} & {v.index for v in bm_tri.faces[b].verts}):
                    return None
        finally:
            bm_tri.free()
        bm.verts.index_update()
        verts_xy = np.array([(v.co.x, v.co.y) for v in bm.verts], dtype=np.float64)
        faces = tuple(tuple(v.index for v in f.verts) for f in bm.faces)
        boundary_edges = tuple(
            (loop.vert.index, loop.link_loop_next.vert.index)
            for f in bm.faces
            for loop in f.loops
            if len(loop.edge.link_faces) == 1
        )
        width = float(verts_xy[:, 0].max() - verts_xy[:, 0].min()) if len(verts_xy) else 0.0
        return _Glyph2D(verts_xy=verts_xy, faces=faces, boundary_edges=boundary_edges, area=area, width=width)
    finally:
        bm.free()


def _convert_glyph_2d(ch: str, offset_ratio: float = 0.0, font: str = _DEFAULT_FONT) -> _Glyph2D | None:
    """Convert one ``(font, ch, offset_ratio)`` into a normalized unit-cap 2D outline without scene depsgraph rebuilds."""
    cu = bpy.data.curves.new("_glyph", type="FONT")
    ob = None
    me = None
    try:
        cu.body = ch
        cu.size = 1.0 / 0.72  # font size is the em; capitals are ~72% of it
        cu.extrude = 0.0
        cu.offset = offset_ratio
        cu.align_x = "CENTER"
        cu.align_y = "CENTER"
        ob = bpy.data.objects.new("_glyph", cu)
        me = bpy.data.meshes.new_from_object(ob)
        return _extract_and_validate_2d(me)
    finally:
        if me is not None:
            bpy.data.meshes.remove(me)
        if ob is not None:
            bpy.data.objects.remove(ob)
        bpy.data.curves.remove(cu)


def _get_glyph_2d(ch: str, offset_ratio: float = 0.0, font: str = _DEFAULT_FONT) -> _Glyph2D:
    """Cached, validated normalized 2D outline for ``(font, ch, offset_ratio)``, falling back to plain when offset fails."""
    ratio = _norm_offset_ratio(offset_ratio)
    key = (font, ch, ratio)
    cached = _glyph_resolved_cache.get(key)
    if cached is not None:
        return cached

    plain_key = (font, ch, 0.0)
    if plain_key not in _glyph_2d_cache:
        _glyph_2d_cache[plain_key] = _convert_glyph_2d(ch, 0.0, font)
    plain = _glyph_2d_cache[plain_key] or _EMPTY_GLYPH_2D
    _glyph_resolved_cache[plain_key] = plain
    _glyph_width_cache[(font, ch)] = plain.width
    if ratio == 0.0:
        return plain

    if key not in _glyph_2d_cache:
        _glyph_2d_cache[key] = _convert_glyph_2d(ch, ratio, font)
    cand = _glyph_2d_cache[key]
    if cand is not None and plain.area > 0.0:
        grew_right = (cand.area > plain.area * 1.02) if ratio > 0 else (0.15 * plain.area < cand.area < plain.area * 0.98)
        if grew_right:
            _glyph_resolved_cache[key] = cand
            return cand
    _glyph_resolved_cache[key] = plain
    return plain


def _glyph_width(ch: str, font: str = _DEFAULT_FONT) -> float:
    """Cached normalized X advance width at cap=1.0 for ``(font, ch)``."""
    w = _glyph_width_cache.get((font, ch))
    if w is None:
        w = _get_glyph_2d(ch, 0.0, font).width
    return w


def _append_glyph_bmesh(bm: bmesh.types.BMesh, glyph: _Glyph2D, cap: float, depth: float, xf: Matrix | None = None) -> None:
    """Extrude a cached normalized 2D glyph to ``[-depth/2, +depth/2]`` (scaled by ``cap``) directly into ``bm``."""
    if not glyph.faces or depth <= 0.0 or cap <= 0.0:
        return
    xy = glyph.verts_xy * cap
    h = depth / 2.0
    if xf is None:
        z_col = np.full((len(xy), 1), h, dtype=np.float64)
        top_pts = np.hstack((xy, z_col))
        bot_pts = np.hstack((xy, -z_col))
    else:
        m = np.asarray(xf, dtype=np.float64)
        base = xy @ m[:3, :2].T + m[:3, 3]
        dz = m[:3, 2] * h
        top_pts = base + dz
        bot_pts = base - dz
    vtop = [bm.verts.new(p) for p in top_pts.tolist()]
    vbot = [bm.verts.new(p) for p in bot_pts.tolist()]
    for f in glyph.faces:
        bm.faces.new([vtop[i] for i in f])
        bm.faces.new([vbot[i] for i in reversed(f)])
    for u, v in glyph.boundary_edges:
        bm.faces.new((vbot[u], vbot[v], vtop[v], vtop[u]))


def _glyph(ch: str, cap: float, depth: float, offset: float = 0.0) -> bpy.types.Mesh:
    """Extruded text, centred on its advance box. ``offset`` grows (+) or thins (-) the strokes."""
    ratio = offset / cap if cap else 0.0
    glyph = _get_glyph_2d(ch, ratio)
    bm = bmesh.new()
    try:
        _append_glyph_bmesh(bm, glyph, cap, depth)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        me = bpy.data.meshes.new("_glyph")
        bm.to_mesh(me)
        return me
    finally:
        bm.free()


def _circle(r, n):
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def _shape_mesh(shape, cap: float, depth: float, offset: float) -> bpy.types.Mesh | None:
    """Mesh for one shape, extruded to +-depth/2 (None if the offset thins it away)."""
    if isinstance(shape, str):
        return _glyph(shape, cap, depth, offset)
    kind, h = shape[0], depth / 2
    verts, faces = [], []

    def loop(pts, z):
        start = len(verts)
        verts.extend((x, y, z) for x, y in pts)
        return list(range(start, start + len(pts)))

    if kind == "annulus":
        ri, ro = shape[1] - offset, shape[2] + offset
        if ri < 0.02 or ro - ri < 0.03:
            return None
        n = max(24, int(ro * 24))
        ot, ob, it, ib = loop(_circle(ro, n), h), loop(_circle(ro, n), -h), loop(_circle(ri, n), h), loop(_circle(ri, n), -h)
        for k in range(n):
            k2 = (k + 1) % n
            faces += [(ot[k], ot[k2], it[k2], it[k]), (ob[k2], ob[k], ib[k], ib[k2]), (ob[k], ob[k2], ot[k2], ot[k]), (it[k], it[k2], ib[k2], ib[k])]
    else:
        if kind == "disc":
            r = shape[1] + offset
            if r < 0.03:
                return None
            pts = _circle(r, 20)
        else:  # plus
            a, w = shape[1] + offset, shape[2] + offset
            if w < 0.015 or a <= w:
                return None
            pts = [(w, -w), (a, -w), (a, w), (w, w), (w, a), (-w, a), (-w, w), (-a, w), (-a, -w), (-w, -w), (-w, -a), (w, -a)]
        top, bot = loop(pts, h), loop(pts, -h)
        n = len(pts)
        faces += [top, bot[::-1]]
        faces += [(bot[k], bot[(k + 1) % n], top[(k + 1) % n], top[k]) for k in range(n)]
    me = bpy.data.meshes.new("_shape")
    me.from_pydata(verts, [], faces)
    me.update()
    return me


EXTRA_DEPTH = 0.035  # mm, most a mark is struck deeper or shallower than the rest


def _extra(rng: random.Random) -> float:
    return max(-EXTRA_DEPTH, min(EXTRA_DEPTH, rng.gauss(0, 0.015)))


def _clock(at: float) -> float:
    """Angle (radians, from +X) of a clock position on the head, 12 o'clock = +Y."""
    return math.radians(90.0 - 30.0 * at)


def _arc_layout(text, radius, cap, at, rng: random.Random, width=1.0, grow=0.0, max_span=150.0):
    """Characters of ``text`` along an arc centred at clock position ``at``.

    Returns ``([(char, matrix_mm, extra_depth)], span_radians)``. Text in the top half reads
    clockwise with letter bottoms toward the centre; in the bottom half it reads
    counter-clockwise, upright. Text too long for ``max_span`` degrees is scaled down.
    Letters are spaced at their inner edge, where neighbours on a small arc crowd closest
    (overlapping letters break the boolean); ``grow`` is the bold outline's growth per side.
    """
    widths = []
    for ch in text:
        if ch == " ":
            widths.append(0.45 * cap * width)
            continue
        widths.append(max(_glyph_width(ch) * cap, 0.3 * cap) * width + 2 * grow)
    gap = 0.16 * cap * width
    total = sum(widths) + gap * (len(widths) - 1)
    r_in = max(radius - 0.55 * cap, 0.5 * radius)
    k = min(1.0, math.radians(max_span) * r_in / max(total, 1e-6))
    widths, gap, total = [w * k for w in widths], gap * k, total * k
    span = total / r_in
    phi = _clock(at)
    top = math.sin(phi) > -1e-6
    placed, s = [], 0.0
    for ch, w in zip(text, widths):
        centre = s + w / 2 + rng.gauss(0, 0.025)  # hand-set type: letters wander a little
        s += w + gap
        if ch == " ":
            continue
        rad = radius + rng.gauss(0, 0.035)
        if top:
            alpha = phi + span / 2 - centre / r_in
            psi = alpha - math.pi / 2
        else:
            alpha = phi - span / 2 + centre / r_in
            psi = alpha + math.pi / 2
        psi += math.radians(rng.gauss(0, 2.0))
        sc = k * (1 + rng.gauss(0, 0.04))
        m = Matrix.Translation((rad * math.cos(alpha), rad * math.sin(alpha), 0)) @ Matrix.Rotation(psi, 4, "Z") @ Matrix.Diagonal((sc * width, sc, 1.0, 1.0))
        placed.append((ch, m, _extra(rng)))  # some letters struck deeper than others
    return placed, span


def _symbol(name, radius, cap, phi, rng: random.Random):
    m = (
        Matrix.Translation((radius * math.cos(phi), radius * math.sin(phi), 0))
        @ Matrix.Rotation(phi - math.pi / 2 + math.radians(rng.gauss(0, 3)), 4, "Z")
        @ Matrix.Scale(1 + rng.gauss(0, 0.04), 4)
    )
    extra = _extra(rng)
    return [((s[0], *(v * cap for v in s[1:])), m, extra) for s in SYMBOL_SHAPES[name]]


def _is_manifold(me) -> bool:
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-7)
    ok = len(bm.edges) > 0 and all(e.is_manifold for e in bm.edges)
    bm.free()
    return ok


def crossings(me) -> int:
    """Pairs of faces that intersect without sharing a vertex (0 for a clean solid)."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-7)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm)
    hits = sum(1 for a, b in tree.overlap(tree) if a < b and not ({v.index for v in bm.faces[a].verts} & {v.index for v in bm.faces[b].verts}))
    bm.free()
    return hits


def _volume(me) -> float:
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    v = bm.calc_volume(signed=True)
    bm.free()
    return v


def _offset_glyph(ch, cap, depth, offset):
    """``ch`` with its outline grown/thinned by ``offset``, or its plain outline when the
    offset one isn't a clean solid. Offset font outlines fold over themselves at tight
    corners (2, 3, 8, G, M, R, S, ...) and a folded tool silently eats or refills letters
    in the boolean, so each normalized 2D outline is checked once at cache population."""
    return _glyph(ch, cap, depth, offset)


def _layer(placed, cap, depth, offset, inside, name):
    """Build one cutting/raising layer from placed shapes.

    The layer spans ``depth`` mm through the head face, ``inside`` of it on the case side.
    """
    bm = bmesh.new()
    offset_ratio = offset / cap if cap else 0.0
    for shape, m, extra in placed:
        d = depth + 2 * abs(extra)
        if isinstance(shape, str):
            glyph = _get_glyph_2d(shape, offset_ratio)
            _append_glyph_bmesh(bm, glyph, cap, d, Matrix.Translation((0, 0, -extra)) @ m)
            continue
        me = _shape_mesh(shape, cap, d, offset)
        if me is None:
            continue
        me.transform(Matrix.Translation((0, 0, -extra)) @ m)
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
    # Built reading correctly from +Z; the head faces -Z, so turn it over (a rotation, not a
    # mirror) and move it so it cuts into / rises from the head face. Then mm -> metres.
    xf = Matrix.Scale(MM, 4) @ Matrix.Translation((0, 0, inside - depth / 2)) @ Matrix.Rotation(math.pi, 4, "Y")
    bmesh.ops.transform(bm, matrix=xf, verts=bm.verts[:])
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-7)  # weld any coincident vertices
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def _free_angle(phi, taken, step=math.radians(12), tries=8):
    """``phi`` or the nearest angle (in ``step``s) outside every ``(centre, half_width)`` in ``taken``."""
    for i in range(tries):
        for cand in ((phi,) if i == 0 else (phi + i * step, phi - i * step)):
            if all(abs((cand - c + math.pi) % (2 * math.pi) - math.pi) > hw for c, hw in taken):
                return cand
    return None


def headstamp_tools(cart, cp, rng: random.Random):
    """Headstamp as boolean tools: ``([(mesh, operation), ...], region)``.

    The marks, symbols, dots and primer crimp come from the copy's maker (``cp.lot``).
    Real headstamps are pressed by a worn bunter: bold letters with rounded walls and soft
    bottoms. Each mark is made of two layers, a shallow full-width letter and a deeper,
    thinner core, which gives a sloped wall without the slow solver that bevelled text
    would need. ``region`` is the (r0, r1, z0, z1) box in mm around the stamp.
    Centerfire marks are pressed in (DIFFERENCE); rimfire marks are raised (UNION).
    """
    case, lot, hs = cp.case, cp.lot, cart.headstamp
    if lot is None or not lot.marks:
        return [], None
    st = lot.style
    if case.rimfire:
        text = next((v for k, v, _ in lot.marks if k == "text"), "")
        if not text:
            return [], None
        cap = (hs.size or case.base_dia * 0.42) * st.size
        placed = [(text, Matrix.Rotation(math.radians(rng.gauss(0, 3)), 4, "Z") @ Matrix.Diagonal((st.width, 1.0, 1.0, 1.0)), 0.0)]
        tools = [
            (_layer(placed, cap, 0.34, st.weight * cap, 0.20, "_hs_outer"), "UNION"),  # rises 0.14
            (_layer(placed, cap, 0.42, (st.weight - 0.03) * cap, 0.20, "_hs_core"), "UNION"),  # rises 0.22
        ]
        return _nonempty(tools), (0.0, cap * 0.75, -0.16, 0.03)

    pocket = case.primer_cup_dia / 2 + 0.02
    crimp = lot.primer_crimp
    inner = pocket + {"ring": 0.62, "stakes": 0.72}.get(crimp, 0.35)
    outer = case.rim_dia / 2 - case.head_chamfer - 0.30
    radius = (inner + outer) / 2
    cap = (hs.size or min(1.6, (outer - inner) * 0.72)) * st.size
    placed, taken = [], []
    for kind, value, at in lot.marks:
        phi = _clock(at or 12)
        if kind == "text":
            p, span = _arc_layout(value, radius, cap, at or 12, rng, st.width, max(st.weight, 0.0) * cap)
            placed += p
            taken.append((phi, span / 2 + 0.6 * cap / radius))
        else:
            placed += _symbol(value, radius, cap, phi, rng)
            taken.append((phi, 0.9 * cap / radius))
    for at in lot.dots:  # lot marks squeeze in wherever there's room
        phi = _free_angle(_clock(at), taken)
        if phi is not None:
            placed += _symbol("dot", radius, cap, phi, rng)
            taken.append((phi, 0.4 * cap / radius))
    if crimp == "ring":  # military primers are staked in with a ring around the pocket
        placed.append((("annulus", pocket + 0.12, pocket + 0.42), Matrix.Identity(4), abs(rng.gauss(0.0, 0.01))))
    elif crimp == "stakes":  # or with three stab marks
        a0 = rng.uniform(0, 2 * math.pi)
        for i in range(3):
            a = a0 + i * 2 * math.pi / 3 + math.radians(rng.gauss(0, 3))
            m = Matrix.Translation(((pocket + 0.40) * math.cos(a), (pocket + 0.40) * math.sin(a), 0)) @ Matrix.Rotation(a, 4, "Z") @ Matrix.Diagonal((1.0, 0.55, 1.0, 1.0))
            placed.append((("disc", 0.30), m, rng.gauss(0.0, 0.01)))
    depth = STAMP_DEPTH * st.depth
    tools = [
        (_layer(placed, cap, 0.30, st.weight * cap, depth * 0.55, "_hs_outer"), "DIFFERENCE"),
        (_layer(placed, cap, 0.40, (st.weight - 0.025) * cap, depth, "_hs_core"), "DIFFERENCE"),
    ]
    r0 = pocket + 0.05 if crimp != "none" else inner - 0.25
    return _nonempty(tools), (r0, outer + 0.25, -0.01, depth + 2 * EXTRA_DEPTH + 0.03)


def _nonempty(tools):
    kept = []
    for me, op in tools:
        if len(me.vertices):
            kept.append((me, op))
        else:
            bpy.data.meshes.remove(me)
    return kept


def _eval_in_scene(obj: bpy.types.Object, scene: bpy.types.Scene) -> bpy.types.Mesh:
    """Evaluate ``obj``'s modifiers inside ``scene`` without touching ``bpy.context.scene``."""
    vl = scene.view_layers[0]
    vl.update()
    dg = vl.depsgraph
    if dg is None:
        with bpy.context.temp_override(scene=scene, view_layer=vl):
            dg = bpy.context.evaluated_depsgraph_get()
    return bpy.data.meshes.new_from_object(obj.evaluated_get(dg))


def apply_boolean(
    obj: bpy.types.Object,
    tool_me: bpy.types.Mesh,
    operation: str,
    *,
    scene: bpy.types.Scene | None = None,
    remove_tool: bool = True,
) -> str:
    """Bake a boolean into obj's mesh inside an isolated scratch scene.

    Tries the fast Manifold solver and falls back to Exact. Never links temporary
    objects into ``bpy.context.scene.collection``.
    """
    owns_scene = scene is None
    if owns_scene:
        scene = bpy.data.scenes.new("_bool_scratch")
    linked_obj = False
    tool = bpy.data.objects.new("_tool", tool_me)
    try:
        if obj.name not in scene.collection.objects:
            scene.collection.objects.link(obj)
            linked_obj = True
        scene.collection.objects.link(tool)
        before = len(obj.data.polygons)
        used = "failed"
        for solver in ("MANIFOLD", "EXACT"):
            mod = obj.modifiers.new("headstamp", "BOOLEAN")
            mod.operation = operation
            mod.object = tool
            mod.solver = solver
            if solver == "EXACT":
                mod.use_self = True
                mod.use_hole_tolerant = True
            new_me = _eval_in_scene(obj, scene)
            obj.modifiers.remove(mod)
            if len(new_me.polygons) > before:
                old = obj.data
                new_me.name = old.name
                for i, m in enumerate(old.materials):
                    if i >= len(new_me.materials):
                        new_me.materials.append(m)
                obj.data = new_me
                bpy.data.meshes.remove(old)
                used = solver
                break
            bpy.data.meshes.remove(new_me)
        return used
    finally:
        if linked_obj and obj.name in scene.collection.objects:
            scene.collection.objects.unlink(obj)
        bpy.data.objects.remove(tool)
        if remove_tool:
            bpy.data.meshes.remove(tool_me)
        if owns_scene:
            bpy.data.scenes.remove(scene)


def _mesh_arrays(me: bpy.types.Mesh):
    """Extract vertex coordinates and polygon loop arrays from ``me`` via fast bulk reads."""
    nv, nl, npoly = len(me.vertices), len(me.loops), len(me.polygons)
    co = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lv = np.empty(nl, dtype=np.int32)
    me.loops.foreach_get("vertex_index", lv)
    ls = np.empty(npoly, dtype=np.int32)
    lt = np.empty(npoly, dtype=np.int32)
    mats = np.empty(npoly, dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    me.polygons.foreach_get("material_index", mats)
    return co, lv, ls, lt, mats


def _tools_max_z_mm(tools) -> float:
    """Highest vertex Z (mm) across all headstamp tool meshes."""
    z_max = 0.0
    for tool_me, _ in tools:
        nv = len(tool_me.vertices)
        if not nv:
            continue
        co = np.empty(nv * 3, dtype=np.float32)
        tool_me.vertices.foreach_get("co", co)
        z_max = max(z_max, float(co[2::3].max()) / MM)
    return z_max


def _head_cut_height_mm(tools, region, case) -> tuple[float, float]:
    """Return ``(z_cut_mm, tool_max_z_mm)`` safely above tool bounds and below profile transitions."""
    tool_max_z = _tools_max_z_mm(tools)
    reg_z1 = region[3] if region else 0.0
    if case is not None and case.rimfire:
        # Stay above the rimfire tool's inside offset (0.20 mm) and below the inner web floor (0.35 mm)
        # so the head submesh has a single clean outer boundary loop.
        lo = tool_max_z + 0.06
        hi = case.web - 0.03
        z_cut = min(tool_max_z + 0.08, hi) if hi > lo else max(lo, reg_z1 + 0.08)
        return z_cut, tool_max_z
    z_cut = max(tool_max_z, reg_z1) + 0.08
    if case is not None and case.rim_thickness > 0:
        hi = case.rim_thickness - 0.10
        if hi > tool_max_z + 0.05:
            z_cut = min(z_cut, hi)
    return z_cut, tool_max_z


def _boundary_half_edges(lv: np.ndarray, ls: np.ndarray, lt: np.ndarray, seam_mask: np.ndarray) -> set[tuple[int, int]]:
    """Directed open-boundary half-edges ``(u, v)`` whose endpoints both lie in ``seam_mask``."""
    if not ls.size:
        return set()
    # Only polygons that have at least two vertices in seam_mask can contribute a seam edge.
    seam_loops = np.nonzero(seam_mask[lv])[0]
    if seam_loops.size < 2:
        return set()
    p_ids = np.searchsorted(ls, seam_loops, side="right") - 1
    dup = p_ids[1:] == p_ids[:-1]
    if not dup.any():
        return set()
    p_idx = np.unique(p_ids[:-1][dup])

    p_lt = lt[p_idx]
    p_ls = np.empty(p_idx.size, dtype=np.int32)
    p_ls[0] = 0
    if p_idx.size > 1:
        np.cumsum(p_lt[:-1], out=p_ls[1:])
    total_l = int(p_ls[-1] + p_lt[-1])

    rep_starts = np.repeat(ls[p_idx], p_lt)
    rep_lt = np.repeat(p_lt, p_lt)
    local_idx = np.arange(total_l, dtype=np.int32) - np.repeat(p_ls, p_lt)
    next_local = local_idx + 1
    next_local = np.where(next_local == rep_lt, 0, next_local)

    u = lv[rep_starts + local_idx]
    v = lv[rep_starts + next_local]
    both = seam_mask[u] & seam_mask[v]
    if not both.any():
        return set()

    u64 = u[both].astype(np.int64, copy=False)
    v64 = v[both].astype(np.int64, copy=False)
    fwd = (u64 << 32) | v64
    uniq_fwd = np.unique(fwd)
    uu = uniq_fwd >> 32
    vv = uniq_fwd & 0xFFFFFFFF
    rev_uniq = (vv << 32) | uu
    open_mask = ~np.isin(rev_uniq, uniq_fwd, assume_unique=True)
    return set(zip(uu[open_mask].tolist(), vv[open_mask].tolist()))


def _slice_and_cap_head(me: bpy.types.Mesh, z_cut_mm: float, tool_max_z_mm: float):
    """Partition ``me`` into a capped manifold head submesh and untouched NumPy upper-body arrays.

    Returns ``(head_me, slice_info)`` or ``None`` if the cut does not yield a clean manifold cap.
    """
    npoly = len(me.polygons)
    if npoly < 64:
        return None
    co, lv, ls, lt, mats = _mesh_arrays(me)
    v_low = co[:, 2] <= np.float32(z_cut_mm * MM)
    if not v_low.any():
        return None
    head_mask = np.add.reduceat(v_low[lv].astype(np.int32), ls) > 0
    head_idx = np.nonzero(head_mask)[0]
    body_idx = np.nonzero(~head_mask)[0]
    # Require a meaningful reduction so tiny/edge-case meshes just run full-mesh.
    if not head_idx.size or not body_idx.size or head_idx.size >= int(npoly * 0.6):
        return None

    # Gather loop slices for head and body polygons.
    def _gather(p_idx):
        p_lt = lt[p_idx]
        p_ls = np.empty(p_idx.size, dtype=np.int32)
        p_ls[0] = 0
        if p_idx.size > 1:
            np.cumsum(p_lt[:-1], out=p_ls[1:])
        total_l = int(p_ls[-1] + p_lt[-1])
        # Vectorized loop index gather
        orig_starts = ls[p_idx]
        l_ids = np.repeat(orig_starts, p_lt) + (np.arange(total_l, dtype=np.int32) - np.repeat(p_ls, p_lt))
        return lv[l_ids], p_ls, p_lt, mats[p_idx]

    h_lv_orig, h_ls, h_lt, _ = _gather(head_idx)
    b_lv_orig, b_ls, b_lt, b_mats = _gather(body_idx)

    # Compact body vertices (preserving exact float32 coordinates).
    b_used = np.zeros(len(co), dtype=bool)
    b_used[b_lv_orig] = True
    h_used = np.zeros(len(co), dtype=bool)
    h_used[h_lv_orig] = True
    shared_orig = np.nonzero(b_used & h_used)[0]
    if not shared_orig.size:
        return None

    b_orig_verts = np.nonzero(b_used)[0]
    b_remap = np.full(len(co), -1, dtype=np.int32)
    b_remap[b_orig_verts] = np.arange(b_orig_verts.size, dtype=np.int32)
    b_co = co[b_orig_verts].copy()
    b_lv = b_remap[b_lv_orig]
    b_seam_indices = b_remap[shared_orig]
    b_seam_mask = np.zeros(len(b_co), dtype=bool)
    b_seam_mask[b_seam_indices] = True
    body_b_edges = _boundary_half_edges(b_lv, b_ls, b_lt, b_seam_mask)
    if not body_b_edges:
        return None

    # Build a small BMesh for ONLY the head polygons, validate boundary loops, and cap.
    h_orig_verts = np.nonzero(h_used)[0]
    h_remap = np.full(len(co), -1, dtype=np.int32)
    h_remap[h_orig_verts] = np.arange(h_orig_verts.size, dtype=np.int32)
    h_lv = h_remap[h_lv_orig]
    h_co = co[h_orig_verts]

    bm = bmesh.new()
    try:
        bm_verts = [bm.verts.new(p) for p in h_co.tolist()]
        for i in range(head_idx.size):
            s = int(h_ls[i])
            t = int(h_lt[i])
            bm.faces.new([bm_verts[int(h_lv[s + j])] for j in range(t)])
        bm.edges.ensure_lookup_table()

        b_edges = []
        for e in bm.edges:
            nf = len(e.link_faces)
            if nf == 1:
                b_edges.append(e)
            elif nf != 2:
                return None
        if not b_edges:
            return None

        # Every boundary vertex must have boundary degree 2 (no pinched/bowtie vertices).
        b_vert_edges: dict = {}
        for e in b_edges:
            for v in e.verts:
                b_vert_edges.setdefault(v, []).append(e)
        if any(len(es) != 2 for es in b_vert_edges.values()):
            return None

        # Trace boundary loops and verify all boundary vertices sit safely above the tools.
        min_safe_z = (tool_max_z_mm + 0.02) * MM
        visited_e: set = set()
        loops = []
        for start_e in b_edges:
            if start_e in visited_e:
                continue
            loop_edges = []
            cur_e = start_e
            cur_v = start_e.verts[0]
            while cur_e not in visited_e:
                visited_e.add(cur_e)
                loop_edges.append(cur_e)
                nxt_v = cur_e.other_vert(cur_v)
                if nxt_v.co.z <= min_safe_z:
                    return None
                es = b_vert_edges[nxt_v]
                cur_e = es[0] if es[1] == cur_e else es[1]
                cur_v = nxt_v
            loops.append(loop_edges)

        cap_faces = []
        if len(loops) == 1:
            # Rimfire: single outer boundary loop -> triangle fan to centroid.
            loop_edges = loops[0]
            loop_verts = list({v for e in loop_edges for v in e.verts})
            cx = sum(v.co.x for v in loop_verts) / len(loop_verts)
            cy = sum(v.co.y for v in loop_verts) / len(loop_verts)
            cz = sum(v.co.z for v in loop_verts) / len(loop_verts)
            vc = bm.verts.new((cx, cy, cz))
            for e in loop_edges:
                f_adj = e.link_faces[0]
                lp = next(l for l in f_adj.loops if l.edge == e)
                u, v = lp.vert, lp.link_loop_next.vert
                f_cap = bm.faces.new((v, u, vc))
                f_cap.material_index = 1
                cap_faces.append(f_cap)
        elif len(loops) == 2:
            # Centerfire: outer rim loop + inner primer pocket loop -> bridge edge loops.
            res = bmesh.ops.bridge_loops(bm, edges=b_edges)
            cap_faces = res.get("faces", [])
            if not cap_faces:
                return None
            for f_cap in cap_faces:
                f_cap.material_index = 1
        else:
            return None

        bm.edges.ensure_lookup_table()
        if not all(e.is_manifold for e in bm.edges):
            return None
        if bm.calc_volume(signed=True) <= 0.0:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            if bm.calc_volume(signed=True) <= 0.0:
                return None

        head_me = bpy.data.meshes.new("_head_sub")
        bm.to_mesh(head_me)
        # Two slots so material_index == 1 on cap faces survives MANIFOLD and EXACT booleans.
        mat0 = me.materials[0] if len(me.materials) else None
        head_me.materials.append(mat0)
        head_me.materials.append(mat0)
    finally:
        bm.free()

    slice_info = {
        "b_co": b_co,
        "b_lv": b_lv,
        "b_ls": b_ls,
        "b_lt": b_lt,
        "b_mats": b_mats,
        "b_seam_indices": b_seam_indices,
        "b_seam_co": b_co[b_seam_indices],
        "body_b_edges": body_b_edges,
    }
    return head_me, slice_info


_SEAM_GRID_M = 1e-5  # quantization bin width (m) for O(S log S) seam matching
_SEAM_TOL_M = 1e-6  # exact maximum Euclidean distance (m) for matched seam vertices
_SEAM_KEY_BIAS = 1 << 20
_SEAM_KEY_LIMIT = (1 << 20) - 1
_SEAM_STRUCT_DTYPE = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])


def _quantize_seam_keys(hq: np.ndarray, bq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack 3D quantized integer coordinates into 1D sortable keys."""
    max_abs = max(int(np.abs(hq).max()), int(np.abs(bq).max()))
    if max_abs <= _SEAM_KEY_LIMIT:
        h_keys = ((hq[:, 0] + _SEAM_KEY_BIAS) << 42) | ((hq[:, 1] + _SEAM_KEY_BIAS) << 21) | (hq[:, 2] + _SEAM_KEY_BIAS)
        b_keys = ((bq[:, 0] + _SEAM_KEY_BIAS) << 42) | ((bq[:, 1] + _SEAM_KEY_BIAS) << 21) | (bq[:, 2] + _SEAM_KEY_BIAS)
        return h_keys, b_keys
    return (
        np.ascontiguousarray(hq, dtype=np.int64).view(_SEAM_STRUCT_DTYPE).ravel(),
        np.ascontiguousarray(bq, dtype=np.int64).view(_SEAM_STRUCT_DTYPE).ravel(),
    )


def _match_seam_vertices(h_seam_co: np.ndarray, b_seam_co: np.ndarray, tol: float = _SEAM_TOL_M) -> np.ndarray | None:
    """Match each head seam vertex 1-to-1 to a body seam vertex within ``tol`` metres.

    Uses ``1e-5 m`` grid quantization with sorted NumPy lookups for O(S log S) time and O(S)
    memory, falling back to exact pairwise squared-distance matching only for vertices that
    straddle a bin boundary or collide in a bin. Returns index array ``best_j`` or ``None``.
    """
    n = len(h_seam_co)
    if n != len(b_seam_co):
        return None
    if n == 0:
        return np.empty(0, dtype=np.intp)

    h64 = np.asarray(h_seam_co, dtype=np.float64)
    b64 = np.asarray(b_seam_co, dtype=np.float64)
    tol2 = tol * tol
    inv_grid = 1.0 / _SEAM_GRID_M

    hq = np.rint(h64 * inv_grid).astype(np.int64)
    bq = np.rint(b64 * inv_grid).astype(np.int64)
    h_keys, b_keys = _quantize_seam_keys(hq, bq)

    b_order = np.argsort(b_keys)
    b_sorted = b_keys[b_order]
    b_dup = np.zeros(n, dtype=bool)
    if n > 1:
        same = b_sorted[1:] == b_sorted[:-1]
        b_dup[:-1] |= same
        b_dup[1:] |= same

    pos = np.searchsorted(b_sorted, h_keys)
    in_bounds = pos < n
    pos_clamped = np.minimum(pos, n - 1)
    key_hit = in_bounds & (b_sorted[pos_clamped] == h_keys) & (~b_dup[pos_clamped])

    best_j = np.full(n, -1, dtype=np.intp)
    b_matched = np.zeros(n, dtype=bool)

    if key_hit.any():
        hit_h = np.nonzero(key_hit)[0]
        cand_j = b_order[pos_clamped[hit_h]]
        diff_hit = h64[hit_h] - b64[cand_j]
        d2_hit = np.einsum("ij,ij->i", diff_hit, diff_hit)
        ok = d2_hit <= tol2
        if ok.any():
            ok_h = hit_h[ok]
            ok_j = cand_j[ok]
            counts = np.bincount(ok_j, minlength=n)
            unique_ok = counts[ok_j] == 1
            if unique_ok.any():
                matched_h = ok_h[unique_ok]
                matched_j = ok_j[unique_ok]
                best_j[matched_h] = matched_j
                b_matched[matched_j] = True

    unmatched_h = np.nonzero(best_j < 0)[0]
    if unmatched_h.size:
        unmatched_b = np.nonzero(~b_matched)[0]
        if unmatched_b.size != unmatched_h.size:
            return None
        diff = h64[unmatched_h][:, None, :] - b64[unmatched_b][None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        sub_best = np.argmin(d2, axis=1)
        sub_d2 = d2[np.arange(unmatched_h.size), sub_best]
        if float(sub_d2.max()) > tol2:
            return None
        best_j[unmatched_h] = unmatched_b[sub_best]

    if (best_j < 0).any():
        return None
    final_diff = h64 - b64[best_j]
    if float(np.einsum("ij,ij->i", final_diff, final_diff).max()) > tol2:
        return None
    # Must be a bijection (every body seam vertex matched exactly once).
    if np.unique(best_j).size != n:
        return None
    return best_j


def _restitch_head_and_body(head_stamped: bpy.types.Mesh, slice_info: dict, name: str, materials) -> bpy.types.Mesh | None:
    """Remove temporary cap faces from ``head_stamped``, weld seam vertices onto the untouched upper body,
    and verify a watertight, consistently oriented seam. Returns ``None`` on any mismatch.
    """
    h_co, h_lv, h_ls, h_lt, h_mats = _mesh_arrays(head_stamped)
    if not len(h_mats):
        return None
    keep_mask = h_mats != 1
    cap_mask = ~keep_mask
    if not keep_mask.any() or not cap_mask.any():
        return None

    # Gather kept head polygons and cap polygons' vertex sets to identify seam vertices.
    keep_idx = np.nonzero(keep_mask)[0]
    cap_idx = np.nonzero(cap_mask)[0]

    def _gather(p_idx):
        p_lt = h_lt[p_idx]
        p_ls = np.empty(p_idx.size, dtype=np.int32)
        p_ls[0] = 0
        if p_idx.size > 1:
            np.cumsum(p_lt[:-1], out=p_ls[1:])
        total_l = int(p_ls[-1] + p_lt[-1])
        orig_starts = h_ls[p_idx]
        l_ids = np.repeat(orig_starts, p_lt) + (np.arange(total_l, dtype=np.int32) - np.repeat(p_ls, p_lt))
        return h_lv[l_ids], p_ls, p_lt

    hk_lv_orig, hk_ls, hk_lt = _gather(keep_idx)
    hc_lv_orig, _, _ = _gather(cap_idx)

    k_used = np.zeros(len(h_co), dtype=bool)
    k_used[hk_lv_orig] = True
    c_used = np.zeros(len(h_co), dtype=bool)
    c_used[hc_lv_orig] = True
    h_seam_orig = np.nonzero(k_used & c_used)[0]

    b_seam_indices = slice_info["b_seam_indices"]
    b_seam_co = slice_info["b_seam_co"]
    if h_seam_orig.size != b_seam_indices.size:
        return None

    # Match each stamped head seam vertex 1-to-1 to its untouched body seam vertex within 1e-6 m.
    best_j = _match_seam_vertices(h_co[h_seam_orig], b_seam_co, tol=_SEAM_TOL_M)
    if best_j is None:
        return None

    # Build combined vertex table: [all body verts (untouched), non-seam kept head verts].
    b_co = slice_info["b_co"]
    nb_v = len(b_co)
    h_interior_orig = np.nonzero(k_used & ~c_used)[0]
    h_to_comb = np.full(len(h_co), -1, dtype=np.int32)
    h_to_comb[h_seam_orig] = b_seam_indices[best_j]
    h_to_comb[h_interior_orig] = nb_v + np.arange(h_interior_orig.size, dtype=np.int32)

    hk_lv = h_to_comb[hk_lv_orig]
    if (hk_lv < 0).any():
        return None

    # Verify watertight, consistently oriented seam: every body boundary half-edge (u, v)
    # must have its exact reverse half-edge (v, u) on the kept head submesh.
    comb_nv = nb_v + h_interior_orig.size
    comb_seam_mask = np.zeros(comb_nv, dtype=bool)
    comb_seam_mask[b_seam_indices] = True
    head_b_edges = _boundary_half_edges(hk_lv, hk_ls, hk_lt, comb_seam_mask)
    if slice_info["body_b_edges"] != {(v, u) for u, v in head_b_edges}:
        return None

    # Concatenate untouched body + stamped head into the final Blender mesh.
    b_lv = slice_info["b_lv"]
    b_ls = slice_info["b_ls"]
    b_lt = slice_info["b_lt"]
    b_mats = slice_info["b_mats"]

    comb_co = np.vstack((b_co, h_co[h_interior_orig]))
    comb_lv = np.concatenate((b_lv, hk_lv))
    comb_lt = np.concatenate((b_lt, hk_lt))
    comb_ls = np.concatenate((b_ls, hk_ls + np.int32(b_lv.size)))
    comb_mats = np.concatenate((b_mats, np.zeros(hk_lt.size, dtype=np.int32)))

    out = bpy.data.meshes.new(name)
    out.vertices.add(comb_nv)
    out.vertices.foreach_set("co", comb_co.astype(np.float32, copy=False).ravel())
    out.loops.add(int(comb_lv.size))
    out.loops.foreach_set("vertex_index", comb_lv)
    out.polygons.add(int(comb_lt.size))
    out.polygons.foreach_set("loop_start", comb_ls)
    out.polygons.foreach_set("loop_total", comb_lt)
    out.polygons.foreach_set("material_index", comb_mats)
    for m in materials:
        out.materials.append(m)
    out.update(calc_edges=True)
    return out


_active_scratch_scene: bpy.types.Scene | None = None
_scratch_scene_depth: int = 0


@contextlib.contextmanager
def headstamp_scratch_scene():
    """Reuse a single private ``_headstamp_scratch`` scene across batched headstamp calls.

    Re-entrant: only the outermost entry creates the scratch scene and removes it on exit.
    """
    global _active_scratch_scene, _scratch_scene_depth
    if _scratch_scene_depth == 0:
        _active_scratch_scene = bpy.data.scenes.new("_headstamp_scratch")
    _scratch_scene_depth += 1
    try:
        yield _active_scratch_scene
    finally:
        _scratch_scene_depth -= 1
        if _scratch_scene_depth == 0:
            sc = _active_scratch_scene
            _active_scratch_scene = None
            if sc is not None:
                try:
                    if sc.name in bpy.data.scenes:
                        bpy.data.scenes.remove(sc)
                except ReferenceError:
                    pass


def stamp_headstamp(me: bpy.types.Mesh, tools, region=None, case=None) -> tuple[bpy.types.Mesh, str]:
    """Apply headstamp boolean ``tools`` to ``me`` inside a private scratch scene.

    Slices and caps the lower head submesh so only polygons near the head enter boolean
    evaluation, then removes the cap and welds the stamped head back onto the untouched
    upper body. Automatically falls back to evaluating the full case mesh inside the
    scratch scene if slicing, capping, boolean evaluation, or re-stitching fails.
    """
    if not tools:
        return me, "none"

    owns_scratch = _active_scratch_scene is None
    scratch = bpy.data.scenes.new("_headstamp_scratch") if owns_scratch else _active_scratch_scene
    temp_objs: list[bpy.types.Object] = []
    temp_meshes: list[bpy.types.Mesh] = []
    base_name = me.name
    materials = list(me.materials)

    def _run_on_mesh(target_me: bpy.types.Mesh) -> tuple[bpy.types.Mesh, str]:
        ob = bpy.data.objects.new("_case", target_me)
        scratch.collection.objects.link(ob)
        temp_objs.append(ob)
        solvers = set()
        for tool_me, op in tools:
            solvers.add(apply_boolean(ob, tool_me, op, scene=scratch, remove_tool=False))
        res_me = ob.data
        temp_objs.remove(ob)
        bpy.data.objects.remove(ob)
        return res_me, "/".join(sorted(solvers))

    try:
        z_cut_mm, tool_max_z_mm = _head_cut_height_mm(tools, region, case)
        sliced = _slice_and_cap_head(me, z_cut_mm, tool_max_z_mm)
        if sliced is not None:
            head_me, slice_info = sliced
            temp_meshes.append(head_me)
            stamped_head, solver = _run_on_mesh(head_me)
            # _run_on_mesh may have replaced head_me with a new mesh; track the live one for cleanup.
            if stamped_head is not head_me:
                if head_me in temp_meshes:
                    temp_meshes.remove(head_me)
                temp_meshes.append(stamped_head)
            if "failed" not in solver.split("/"):
                stitched = _restitch_head_and_body(stamped_head, slice_info, base_name, materials)
                if stitched is not None:
                    bpy.data.meshes.remove(me)
                    stitched.name = base_name
                    return stitched, solver

        # Fallback: run the boolean on the full case mesh inside the scratch scene.
        res_me, solver = _run_on_mesh(me)
        res_me.name = base_name
        return res_me, solver
    finally:
        for ob in list(temp_objs):
            if ob.name in bpy.data.objects:
                bpy.data.objects.remove(ob)
        for tm in list(temp_meshes):
            if tm.name in bpy.data.meshes:
                bpy.data.meshes.remove(tm)
        for tool_me, _ in tools:
            if tool_me.name in bpy.data.meshes:
                bpy.data.meshes.remove(tool_me)
        if owns_scratch and scratch.name in bpy.data.scenes:
            bpy.data.scenes.remove(scratch)


def soften(me: bpy.types.Mesh, region, iterations: int = 5, factor: float = 0.5) -> None:
    """Relax vertices in the stamp region: real headstamps are rounded and imprecise."""
    r0, r1, z0, z1 = (v * MM for v in region)
    bm = bmesh.new()
    bm.from_mesh(me)
    sel = [v for v in bm.verts if z0 <= v.co.z <= z1 and r0 <= math.hypot(v.co.x, v.co.y) <= r1]
    for _ in range(iterations):
        bmesh.ops.smooth_vert(bm, verts=sel, factor=factor, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    for e in bm.edges:  # letter walls shade smoothly instead of as crisp machined edges
        if e.verts[0] in sel or e.verts[1] in sel:
            e.smooth = True
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(40))
    attr = me.attributes.get("sharp_edge")
    if attr is not None:  # keep letters soft even where the angle test marks them sharp
        rr = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", rr)
        rr = rr.reshape(-1, 3)
        inside = (rr[:, 2] >= z0) & (rr[:, 2] <= z1) & (np.hypot(rr[:, 0], rr[:, 1]) >= r0) & (np.hypot(rr[:, 0], rr[:, 1]) <= r1)
        ev = np.empty(len(me.edges) * 2, dtype=np.int32)
        me.edges.foreach_get("vertices", ev)
        ev = ev.reshape(-1, 2)
        sharp = np.empty(len(me.edges), dtype=bool)
        attr.data.foreach_get("value", sharp)
        sharp &= ~(inside[ev[:, 0]] | inside[ev[:, 1]])
        attr.data.foreach_set("value", sharp)


# ---------------------------------------------------------------- cavity attribute


def _arrays(me):
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    nor = np.empty(n * 3)
    me.vertex_normals.foreach_get("vector", nor)
    co_m, nor = co.reshape(-1, 3), nor.reshape(-1, 3)
    co_mm = co_m / MM
    r = np.hypot(co_mm[:, 0], co_mm[:, 1])
    radial = (co_mm[:, 0] * nor[:, 0] + co_mm[:, 1] * nor[:, 1]) / np.maximum(r, 1e-6)
    return r, co_mm[:, 2], radial, nor[:, 2], co_m, nor


def _store(me, values, name="cavity"):
    attr = me.attributes.get(name) or me.attributes.new(name, "FLOAT", "POINT")
    attr.data.foreach_set("value", values.astype(np.float32))


def case_cavity(me, case, region) -> tuple[np.ndarray, np.ndarray]:
    """Bake vertex attributes for the shader.

    ``cavity``: where grime and shadow collect (stamp letters, primer gap, groove, inside).
    ``interior``: 1 on the inside walls and floor, where a fired case carries soot.
    ``zn``: height along the case, 0 at the head and 1 at the mouth (soot gradients).
    ``anneal``: the band on rifle necks and shoulders that shows annealing colour.
    """
    r, z, radial, nz, co, nor = _arrays(me)
    floor = case.web if case.rimfire else case.pocket_depth + case.web
    inside = (z > floor - 0.2) & ((radial < -0.3) | ((nz > 0.5) & (z < case.length - 1.0) & (r < case.base_dia / 2 - 0.3)))
    _store(me, inside.astype(np.float32), "interior")
    _store(me, np.clip(z / case.length, 0.0, 1.0), "zn")
    if case.bottleneck:  # shoulder and neck up to the mouth, fading out down into the body
        t = np.clip((z - (case.shoulder_start - 6.0)) / 4.5, 0.0, 1.0)
        _store(me, t * t * (3 - 2 * t), "anneal")
    cav = np.zeros(len(r))
    cav = np.where((radial < -0.5) & (z > case.pocket_depth + 0.1), 0.5, cav)  # inside the case
    if not case.rimfire:
        cup, pocket = case.primer_cup_dia / 2, case.primer_cup_dia / 2 + 0.02
        cav = np.where((r > cup - 0.08) & (r < pocket + 0.1) & (z < 0.35), 0.8, cav)
        if region:
            r0, r1, _, z1 = region
            cav = np.where((z > 0.015) & (z < z1) & (r > r0) & (r < r1), 1.0, cav)
    if case.groove_dia:
        g = case.groove_dia / 2
        cav = np.where((r > g - 0.3) & (r < g + 0.08) & (z > case.rim_thickness) & (z < case.groove_top), np.maximum(cav, 0.35), cav)
    _store(me, cav)
    return co, nor


def edge_attr(me, lo: float = 0.08, hi: float = 0.30, co: np.ndarray | None = None, nor: np.ndarray | None = None) -> None:
    """``edge``: 1 on convex edges (rims, mouths, headstamp lips, bullet bases), 0 on smooth
    or concave surfaces. Measured per vertex as how far its neighbours drop below its tangent
    plane, then spread one ring so the wear has some width. Handled edges rub bright, lose
    their dirt and collect the most dings (see materials.py)."""
    n = len(me.vertices)
    if co is None:
        co = np.empty(n * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
    if nor is None:
        nor = np.empty(n * 3)
        me.vertex_normals.foreach_get("vector", nor)
        nor = nor.reshape(-1, 3)
    ev = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)
    v0, v1 = ev[:, 0], ev[:, 1]
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    dx = x[v1] - x[v0]
    dy = y[v1] - y[v0]
    dz = z[v1] - z[v0]
    ln = np.sqrt(dx * dx + dy * dy + dz * dz)
    denom = np.maximum(ln, 1e-12)
    ok = ln > 1e-12
    thresh = max(lo, 0.0)
    conv = np.zeros(n)
    nx, ny, nz = nor[:, 0], nor[:, 1], nor[:, 2]
    c0 = -(nx[v0] * dx + ny[v0] * dy + nz[v0] * dz) / denom
    m0 = ok & (c0 > thresh)
    if m0.any():
        np.maximum.at(conv, v0[m0], c0[m0])
    c1 = (nx[v1] * dx + ny[v1] * dy + nz[v1] * dz) / denom
    m1 = ok & (c1 > thresh)
    if m1.any():
        np.maximum.at(conv, v1[m1], c1[m1])
    e = np.clip((conv - lo) / (hi - lo), 0.0, 1.0)
    acc = e + np.bincount(v0, weights=e[v1], minlength=n) + np.bincount(v1, weights=e[v0], minlength=n)
    cnt = 1.0 + np.bincount(v0, minlength=n) + np.bincount(v1, minlength=n)
    _store(me, np.maximum(e, acc / cnt), "edge")


def flatten_head(me, depth: float) -> None:
    """Flat-shade the faces that look out of the head (the face, letter floors, raised tops).

    The boolean leaves long sliver triangles across the head; smooth-shaded, their
    interpolated normals streak out from every letter and can wash whole letters out.
    Letter walls stay smooth so the strokes still read as soft.
    """
    n = len(me.polygons)
    nor = np.empty(n * 3)
    me.polygons.foreach_get("normal", nor)
    cen = np.empty(n * 3)
    me.polygons.foreach_get("center", cen)
    nz, z = nor.reshape(-1, 3)[:, 2], cen.reshape(-1, 3)[:, 2] / MM
    flat = (nz < -0.98) & (z > -0.4) & (z < depth + 0.1)
    attr = me.attributes.get("sharp_face") or me.attributes.new("sharp_face", "BOOLEAN", "FACE")
    cur = np.empty(n, dtype=bool)
    attr.data.foreach_get("value", cur)
    attr.data.foreach_set("value", cur | flat)


def primer_attrs(me, case) -> tuple[np.ndarray, np.ndarray]:
    """``rn``: radius over the cup radius, so the shader can find the sealant ring at the rim."""
    r, _, _, _, co, nor = _arrays(me)
    _store(me, np.clip(r / (case.primer_cup_dia / 2), 0.0, 1.0), "rn")
    return co, nor


def paint_tip(me, bullet, length: float, slot: int) -> None:
    """Put material ``slot`` on the jacket faces within ``length`` mm of the bullet's tip."""
    n = len(me.polygons)
    centres = np.empty(n * 3)
    me.polygons.foreach_get("center", centres)
    z = centres.reshape(-1, 3)[:, 2] / MM
    mats = np.empty(n, dtype=np.int32)
    me.polygons.foreach_get("material_index", mats)
    mats = np.where((z > bullet.length - length) & (mats == 0), slot, mats).astype(np.int32)
    me.polygons.foreach_set("material_index", mats)


def bullet_cavity(me, bullet) -> tuple[np.ndarray, np.ndarray]:
    r, z, radial, nz, co, nor = _arrays(me)
    cav = np.zeros(len(r))
    if bullet.cannelure_z is not None:
        w = bullet.cannelure_width / 2
        cav = np.where((np.abs(z - bullet.cannelure_z) < w) & (r < bullet.dia / 2 - 0.03), 0.6, cav)
    _store(me, cav)
    return co, nor
