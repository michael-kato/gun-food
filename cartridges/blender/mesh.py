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
    mat_arr = np.fromiter((p[2] for p in profile), dtype=np.int32, count=n)

    is_pole = r < 1e-6
    ring_counts = np.where(is_pole, 1, segments).astype(np.int32)
    ring_starts = np.empty(n, dtype=np.int32)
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
        v_idx = (ring_starts[non_pole_idx, None] + np.arange(segments, dtype=np.int32)[None, :]).ravel()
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
        band_poly_len = np.where((an_v == 1) | (bn_v == 1), 3, 4).astype(np.int32)
        loop_total = np.repeat(band_poly_len, segments)
        material_index = np.repeat(mat_v, segments)
        loop_start = np.empty(num_polys, dtype=np.int32)
        loop_start[0] = 0
        if num_polys > 1:
            np.cumsum(loop_total[:-1], out=loop_start[1:])
        total_loops = int(loop_start[-1] + loop_total[-1])

        band_loop_counts = band_poly_len * segments
        band_loop_starts = np.empty(num_bands, dtype=np.int32)
        band_loop_starts[0] = 0
        if num_bands > 1:
            np.cumsum(band_loop_counts[:-1], out=band_loop_starts[1:])

        k = np.arange(segments, dtype=np.int32)
        k2 = (k + 1) % segments
        vertex_index = np.empty(total_loops, dtype=np.int32)

        q_idx = np.nonzero((an_v > 1) & (bn_v > 1))[0]
        if q_idx.size:
            qa = a0_v[q_idx, None]
            qb = b0_v[q_idx, None]
            quads = np.empty((q_idx.size, segments, 4), dtype=np.int32)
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
            q_loop_idx = (band_loop_starts[q_idx, None] + np.arange(segments * 4, dtype=np.int32)[None, :]).ravel()
            vertex_index[q_loop_idx] = quads.ravel()

        ta_idx = np.nonzero(an_v == 1)[0]
        if ta_idx.size:
            ta_a = a0_v[ta_idx, None]
            ta_b = b0_v[ta_idx, None]
            tris = np.empty((ta_idx.size, segments, 3), dtype=np.int32)
            if not flip:
                tris[:, :, 0] = ta_a
                tris[:, :, 1] = ta_b + k2
                tris[:, :, 2] = ta_b + k
            else:
                tris[:, :, 0] = ta_b + k
                tris[:, :, 1] = ta_b + k2
                tris[:, :, 2] = ta_a
            ta_loop_idx = (band_loop_starts[ta_idx, None] + np.arange(segments * 3, dtype=np.int32)[None, :]).ravel()
            vertex_index[ta_loop_idx] = tris.ravel()

        tb_idx = np.nonzero(bn_v == 1)[0]
        if tb_idx.size:
            tb_a = a0_v[tb_idx, None]
            tb_b = b0_v[tb_idx, None]
            tris = np.empty((tb_idx.size, segments, 3), dtype=np.int32)
            if not flip:
                tris[:, :, 0] = tb_a + k
                tris[:, :, 1] = tb_a + k2
                tris[:, :, 2] = tb_b
            else:
                tris[:, :, 0] = tb_b
                tris[:, :, 1] = tb_a + k2
                tris[:, :, 2] = tb_a + k
            tb_loop_idx = (band_loop_starts[tb_idx, None] + np.arange(segments * 3, dtype=np.int32)[None, :]).ravel()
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
    co_buf = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co_buf)
    co = co_buf.astype(np.float64).reshape(-1, 3) / MM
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
    me.vertices.foreach_set("co", (co * MM).astype(np.float32).ravel())
    me.update()


def _run_scratches_on_csr(
    scratches,
    z_grid: np.ndarray,
    r_grid: np.ndarray,
    th_grid: np.ndarray,
    offsets_list: list[int],
    r_min_list: list[float],
    z_min: float,
    z_max: float,
    nz: int,
    inv_dz: float,
    n_th: int,
    z_slack: float = 0.0,
    xy_slack: float = 0.0,
) -> np.ndarray:
    """Evaluate all ``scratches`` on a 2D ``(z_bin, th_bin)`` outward CSR grid."""
    two_pi = 2.0 * math.pi
    pi = math.pi
    inv_dth = n_th / two_pi
    disp_out = np.zeros(len(z_grid))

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
            g = np.maximum(0.0, 1.0 - np.abs(across) / w_m)
            groove = g * np.sqrt(g) * np.sqrt(np.maximum(0.0, one_m_x2))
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
        z_search = z_reach + z_slack
        sz = s.z
        if sz + z_search < z_min or sz - z_search > z_max:
            continue
        if nz == 1:
            iz0 = 0
            iz1 = 0
        else:
            iz0 = int(math.floor((sz - z_search - z_min) * inv_dz))
            iz1 = int(math.floor((sz + z_search - z_min) * inv_dz))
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
            if rm <= 0.0 or (xy_slack > 0.0 and rm <= xy_slack):
                a0, b0_off, a1, b1_off = a_all, b_all, 0, 0
            else:
                dth_reach = dt_reach / rm + (math.asin(xy_slack / rm) if xy_slack > 0.0 else 0.0) + 1e-12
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
    return disp_out


def deform_surface(me: bpy.types.Mesh, flats=(), scratches=()) -> None:
    """Apply ``flats`` and ``scratches`` in one buffer roundtrip and one ``me.update()``.

    Reads vertex coordinates and normals once, builds one shared 2D ``(z, theta)`` CSR spatial
    grid (or an outward-only CSR grid when only ``scratches`` are given), batches non-overlapping
    ``flats`` into order-preserving waves over contiguous SoA buffers, refreshes moved outward
    vertices before reusing the outward CSR sub-index for ``scratches``, then scatters back once.
    """
    if not flats and not scratches:
        return
    n = len(me.vertices)
    if not n:
        return
    co_buf = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co_buf)
    co = co_buf.astype(np.float64).reshape(-1, 3) / MM
    nor_buf = np.empty(n * 3, dtype=np.float32)
    me.vertex_normals.foreach_get("vector", nor_buf)
    nor = nor_buf.astype(np.float64).reshape(-1, 3)
    r = np.hypot(co[:, 0], co[:, 1])
    th = np.arctan2(co[:, 1], co[:, 0])
    outward = (nor[:, 0] * co[:, 0] + nor[:, 1] * co[:, 1] > 0.2 * r) | ((r == 0.0) & (nor[:, 0] > 0.2))

    two_pi = 2.0 * math.pi
    pi = math.pi
    n_th = 64
    inv_dth = n_th / two_pi
    dth_cell = two_pi / n_th

    if not flats:
        out_order = np.nonzero(outward)[0]
        if not len(out_order):
            return
        z_raw = co[out_order, 2]
        r_raw = r[out_order]
        th_raw = th[out_order]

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

        th_pos = th_raw % two_pi
        th_bin = (th_pos * inv_dth).astype(np.int32)
        th_bin[th_bin >= n_th] = 0

        r_min = np.full(nz, np.inf)
        np.minimum.at(r_min, z_bin, r_raw)
        r_min_list = r_min.tolist()

        n_cells = nz * n_th
        cell = z_bin * n_th + th_bin
        if n_cells <= 65536:
            cell = cell.astype(np.uint16, copy=False)
            cell_order = np.argsort(cell, kind="stable")
        else:
            cell_order = np.argsort(cell)
        counts = np.bincount(cell, minlength=n_cells)
        offsets = np.empty(n_cells + 1, dtype=np.intp)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        offsets_list = offsets.tolist()

        grid_idx = out_order[cell_order]
        disp_out = _run_scratches_on_csr(
            scratches,
            z_raw[cell_order],
            r_raw[cell_order],
            th_raw[cell_order],
            offsets_list,
            r_min_list,
            z_min,
            z_max,
            nz,
            inv_dz,
            n_th,
        )
        moved_s = np.nonzero(disp_out > 0.0)[0]
        if len(moved_s):
            m_idx = grid_idx[moved_s]
            co[m_idx] -= nor[m_idx] * disp_out[moved_s, None]
        me.vertices.foreach_set("co", (co * MM).astype(np.float32).ravel())
        me.update()
        return

    # Build one shared 2D (z_bin, th_bin) CSR spatial grid over all vertices.
    z0 = co[:, 2]
    z_min = float(z0.min())
    z_max = float(z0.max())
    ztop = z_max
    z_span = z_max - z_min
    if z_span > 0.0:
        nz = max(1, min(128, int(math.ceil(z_span / 0.5))))
        inv_dz = nz / z_span
        dz_cell = z_span / nz
        z_bin = ((z0 - z_min) * inv_dz).astype(np.int32)
        np.clip(z_bin, 0, nz - 1, out=z_bin)
    else:
        nz = 1
        inv_dz = 0.0
        dz_cell = 0.0
        z_bin = np.zeros(n, dtype=np.int32)

    th_pos = th % two_pi
    th_bin = (th_pos * inv_dth).astype(np.int32)
    th_bin[th_bin >= n_th] = 0

    n_cells = nz * n_th
    cell = z_bin * n_th + th_bin
    if n_cells <= 65536:
        cell = cell.astype(np.uint16, copy=False)
        order = np.argsort(cell, kind="stable")
    else:
        order = np.argsort(cell)
    counts = np.bincount(cell, minlength=n_cells)
    offsets = np.empty(n_cells + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    offsets_list = offsets.tolist()

    # Contiguous 1D SoA buffers in grid order; keep ``co`` unmodified until final scatter.
    co_x = co[order, 0]
    co_y = co[order, 1]
    co_z = co[order, 2]
    nor_x = nor[order, 0]
    nor_y = nor[order, 1]
    nor_z = nor[order, 2]

    # Derive outward-vertex CSR sub-index directly from grid order without a second sort.
    out_mask = outward[order]
    out_grid_pos = np.nonzero(out_mask)[0]
    n_out = len(out_grid_pos)
    if n_out:
        out_orig_idx = order[out_grid_pos]
        out_r = r[out_orig_idx]
        out_rclip = np.maximum(out_r, 0.5)
        out_th = th[out_orig_idx]
        out_counts = np.bincount(cell[out_orig_idx], minlength=n_cells)
        out_offsets = np.empty(n_cells + 1, dtype=np.intp)
        out_offsets[0] = 0
        np.cumsum(out_counts, out=out_offsets[1:])
        out_offsets_list = out_offsets.tolist()

        row_r_min = [math.inf] * nz
        row_r_max = [-math.inf] * nz
        row_rclip_min = [0.5] * nz
        for iz in range(nz):
            a = out_offsets_list[iz * n_th]
            b = out_offsets_list[(iz + 1) * n_th]
            if a < b:
                seg_r = out_r[a:b]
                rmin_v = float(seg_r.min())
                row_r_min[iz] = rmin_v
                row_r_max[iz] = float(seg_r.max())
                row_rclip_min[iz] = rmin_v if rmin_v > 0.5 else 0.5
        r_max = max(row_r_max)
        v0_gpos = -1
    else:
        out_orig_idx = np.empty(0, dtype=np.intp)
        out_r = out_rclip = out_th = np.empty(0, dtype=np.float64)
        out_offsets_list = [0] * (n_cells + 1)
        row_r_min = [math.inf] * nz
        row_r_max = [-math.inf] * nz
        row_rclip_min = [0.5] * nz
        r_max = 0.0
        v0_gpos = int(np.nonzero(order == 0)[0][0])

    # Partition flats into order-preserving DAG waves with disjoint (z, theta) boxes.
    # For any pair of overlapping flats (i < j), wave(i) < wave(j) strictly.
    waves: list[tuple[bool, list]] = []
    wave_boxes: list[list[tuple[float, float, float, float]]] = []

    for f in flats:
        if f.z >= ztop - 0.05 or not n_out:
            waves.append((f.z >= ztop - 0.05, [f]))
            wave_boxes.append([])
            continue
        r_bound = 1.25 * f.radius
        z_pad = r_bound + 0.15
        fz_lo = f.z - z_pad
        fz_hi = f.z + z_pad
        if nz == 1:
            iz0 = 0
        else:
            iz0 = int(math.floor((f.z - z_min) * inv_dz))
            if iz0 < 0:
                iz0 = 0
            elif iz0 >= nz:
                iz0 = nz - 1
        r_est = row_r_max[iz0]
        xy_pad = r_bound + 0.15
        if r_est <= xy_pad or not math.isfinite(r_est):
            f_dth = pi
        else:
            f_dth = math.asin(xy_pad / r_est) + 0.05
            if f_dth > pi:
                f_dth = pi
        f_th = ((f.theta + pi) % two_pi) - pi

        min_w = 0
        for wi in range(len(waves) - 1, -1, -1):
            if waves[wi][0] or not wave_boxes[wi]:
                min_w = wi + 1
                break
            hit = False
            for bz_lo, bz_hi, b_th, b_dth in wave_boxes[wi]:
                if fz_lo <= bz_hi and bz_lo <= fz_hi:
                    if f_dth + b_dth >= pi:
                        hit = True
                        break
                    dt = abs(((f_th - b_th + pi) % two_pi) - pi)
                    if dt <= f_dth + b_dth:
                        hit = True
                        break
            if hit:
                min_w = wi + 1
                break
        if min_w == len(waves):
            waves.append((False, [f]))
            wave_boxes.append([(fz_lo, fz_hi, f_th, f_dth)])
        else:
            waves[min_w][1].append(f)
            wave_boxes[min_w].append((fz_lo, fz_hi, f_th, f_dth))

    moved = np.zeros(n, dtype=bool)
    wave_owner = np.empty(n, dtype=np.int32)
    z_slack = 0.0
    xy_slack = 0.0
    xy_slack_sq = 0.0

    def _widen_body_anchor(f, best_score: float, best_orig: int, best_gpos: int) -> int:
        ft_pos = f.theta % two_pi
        if ft_pos >= two_pi:
            ft_pos = 0.0
        for iz in range(nz):
            row_start = iz * n_th
            row_end = row_start + n_th
            a_all = out_offsets_list[row_start]
            b_all = out_offsets_list[row_end]
            if a_all == b_all:
                continue
            r_z_lo = z_min + iz * dz_cell
            r_z_hi = z_max if iz == nz - 1 else z_min + (iz + 1) * dz_cell
            if f.z < r_z_lo:
                dz_row = r_z_lo - f.z - z_slack
                if dz_row < 0.0:
                    dz_row = 0.0
            elif f.z > r_z_hi:
                dz_row = f.z - r_z_hi - z_slack
                if dz_row < 0.0:
                    dz_row = 0.0
            else:
                dz_row = 0.0
            row_ub = row_r_max[iz] - 5.0 * dz_row
            if best_gpos >= 0 and row_ub < best_score - 1e-9:
                continue
            if best_gpos >= 0:
                req_arc = max(0.0, (row_ub - best_score) / 5.0) + 1e-6
                req_dth = req_arc / row_rclip_min[iz] + 1e-9
            else:
                req_dth = pi
            if req_dth >= pi:
                spans = ((a_all, b_all),)
            else:
                b0 = int(math.floor((ft_pos - req_dth) * inv_dth))
                b1 = int(math.floor((ft_pos + req_dth) * inv_dth))
                if b1 - b0 + 1 >= n_th:
                    spans = ((a_all, b_all),)
                else:
                    it0 = b0 % n_th
                    it1 = b1 % n_th
                    if it0 <= it1:
                        spans = ((out_offsets_list[row_start + it0], out_offsets_list[row_start + it1 + 1]),)
                    else:
                        spans = (
                            (out_offsets_list[row_start + it0], b_all),
                            (a_all, out_offsets_list[row_start + it1 + 1]),
                        )
            for a, b in spans:
                if a >= b:
                    continue
                gpos = out_grid_pos[a:b]
                arc = np.abs((out_th[a:b] - f.theta + pi) % two_pi - pi) * out_rclip[a:b]
                scores = out_r[a:b] - 5.0 * (np.abs(co_z[gpos] - f.z) + arc)
                s_best = float(scores.max())
                if best_gpos < 0 or s_best > best_score:
                    best_score = s_best
                    ties = np.nonzero(scores == s_best)[0]
                    t_orig = out_orig_idx[a + ties]
                    k = int(np.argmin(t_orig))
                    best_orig = int(t_orig[k])
                    best_gpos = int(gpos[ties[k]])
                elif s_best == best_score:
                    ties = np.nonzero(scores == s_best)[0]
                    t_orig = out_orig_idx[a + ties]
                    k = int(np.argmin(t_orig))
                    cand_orig = int(t_orig[k])
                    if cand_orig < best_orig:
                        best_orig = cand_orig
                        best_gpos = int(gpos[ties[k]])
        return best_gpos

    def _compute_frame(gi: int, f):
        cx = float(co_x[gi])
        cy = float(co_y[gi])
        cz = float(co_z[gi])
        nx = float(nor_x[gi])
        ny = float(nor_y[gi])
        nz_n = float(nor_z[gi])
        n_len = math.sqrt(nx * nx + ny * ny + nz_n * nz_n)
        inv_n = 1.0 / (n_len if n_len > 1e-9 else 1e-9)
        n0x, n0y, n0z = nx * inv_n, ny * inv_n, nz_n * inv_n
        sx, sy = math.cos(f.tilt_dir), math.sin(f.tilt_dir)
        if abs(n0x * sx + n0y * sy) < 0.9:
            tx, ty, tz = -n0z * sy, n0z * sx, n0x * sy - n0y * sx
        else:
            tx, ty, tz = n0y, -n0x, 0.0
        t_len = math.sqrt(tx * tx + ty * ty + tz * tz)
        inv_t = 1.0 / (t_len if t_len > 1e-9 else 1e-9)
        tx, ty, tz = tx * inv_t, ty * inv_t, tz * inv_t
        ct, st_t = math.cos(f.tilt), math.sin(f.tilt)
        nrmx = ct * n0x + st_t * tx
        nrmy = ct * n0y + st_t * ty
        nrmz = ct * n0z + st_t * tz
        e1x, e1y, e1z = -nrmz * nrmx, -nrmz * nrmy, 1.0 - nrmz * nrmz
        e1_len = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
        if e1_len < 0.1:
            e1x, e1y, e1z = 0.0, nrmz, -nrmy
            e1_len = math.sqrt(e1y * e1y + e1z * e1z)
        inv_e1 = 1.0 / e1_len
        e1x, e1y, e1z = e1x * inv_e1, e1y * inv_e1, e1z * inv_e1
        e2x = nrmy * e1z - nrmz * e1y
        e2y = nrmz * e1x - nrmx * e1z
        e2z = nrmx * e1y - nrmy * e1x
        return cx, cy, cz, nrmx, nrmy, nrmz, e1x, e1y, e1z, e2x, e2y, e2z

    def _check_widen_needed(f, iz0: int, it0: int, ft_pos: float, bs: float, bg: int) -> bool:
        if bg < 0:
            return True
        # Fast O(1) Z-row bound using global r_max; refine per-row only if global bound fails.
        dz_below = max(0.0, f.z - (z_min + (iz0 - 1) * dz_cell) - z_slack) if iz0 >= 2 else math.inf
        dz_above = max(0.0, (z_min + (iz0 + 2) * dz_cell) - f.z - z_slack) if iz0 <= nz - 3 else math.inf
        dz_out = dz_below if dz_below < dz_above else dz_above
        if dz_out < math.inf and r_max - 5.0 * dz_out >= bs - 1e-9:
            for iz in range(nz):
                if iz0 - 1 <= iz <= iz0 + 1:
                    continue
                rmax_row = row_r_max[iz]
                if rmax_row == -math.inf:
                    continue
                r_z_lo = z_min + iz * dz_cell
                r_z_hi = z_max if iz == nz - 1 else z_min + (iz + 1) * dz_cell
                if f.z < r_z_lo:
                    dz_row = max(0.0, r_z_lo - f.z - z_slack)
                elif f.z > r_z_hi:
                    dz_row = max(0.0, f.z - r_z_hi - z_slack)
                else:
                    dz_row = 0.0
                if rmax_row - 5.0 * dz_row >= bs - 1e-9:
                    return True

        dth_l = ft_pos - (it0 - 1) * dth_cell
        dth_r = (it0 + 2) * dth_cell - ft_pos
        dth_out = (dth_l if dth_l < dth_r else dth_r) - 1e-9
        if dth_out < 0.0:
            dth_out = 0.0
        rz_a = iz0 - 1 if iz0 > 0 else 0
        rz_b = iz0 + 1 if iz0 + 1 < nz else nz - 1
        for iz in range(rz_a, rz_b + 1):
            rmax_row = row_r_max[iz]
            if rmax_row == -math.inf:
                continue
            r_z_lo = z_min + iz * dz_cell
            r_z_hi = z_max if iz == nz - 1 else z_min + (iz + 1) * dz_cell
            if f.z < r_z_lo:
                dz_row = max(0.0, r_z_lo - f.z - z_slack)
            elif f.z > r_z_hi:
                dz_row = max(0.0, f.z - r_z_hi - z_slack)
            else:
                dz_row = 0.0
            if rmax_row - 5.0 * (dz_row + dth_out * row_rclip_min[iz]) >= bs - 1e-9:
                return True
        return False

    def _apply_single_flat(is_tip: bool, f) -> None:
        nonlocal z_slack, xy_slack, xy_slack_sq
        if is_tip:
            z_thresh = ztop - 2.0 * z_slack - 1e-6
            if nz == 1 or z_thresh <= z_min:
                a = 0
            else:
                iz_lo = int(math.floor((z_thresh - z_min) * inv_dz))
                if iz_lo < 0:
                    iz_lo = 0
                elif iz_lo >= nz:
                    iz_lo = nz - 1
                a = offsets_list[iz_lo * n_th]
            zs = co_z[a:n]
            best_z = float(zs.max())
            ties = np.nonzero(zs == best_z)[0]
            t_orig = order[a + ties]
            gi = a + int(ties[int(np.argmin(t_orig))])
        elif not n_out:
            gi = v0_gpos
        else:
            if nz == 1:
                iz0 = 0
            else:
                iz0 = int(math.floor((f.z - z_min) * inv_dz))
                if iz0 < 0:
                    iz0 = 0
                elif iz0 >= nz:
                    iz0 = nz - 1
            ft_pos = f.theta % two_pi
            it0 = int(ft_pos * inv_dth)
            if it0 >= n_th:
                it0 = 0
                ft_pos = 0.0
            rz_a = iz0 - 1 if iz0 > 0 else 0
            rz_b = iz0 + 1 if iz0 + 1 < nz else nz - 1
            bs = -math.inf
            bo = n
            bg = -1
            for iz in range(rz_a, rz_b + 1):
                row_start = iz * n_th
                if it0 == 0:
                    spans = (
                        (out_offsets_list[row_start + n_th - 1], out_offsets_list[row_start + n_th]),
                        (out_offsets_list[row_start], out_offsets_list[row_start + 2]),
                    )
                elif it0 == n_th - 1:
                    spans = (
                        (out_offsets_list[row_start + n_th - 2], out_offsets_list[row_start + n_th]),
                        (out_offsets_list[row_start], out_offsets_list[row_start + 1]),
                    )
                else:
                    spans = ((out_offsets_list[row_start + it0 - 1], out_offsets_list[row_start + it0 + 2]),)
                for a, b in spans:
                    if a >= b:
                        continue
                    gpos = out_grid_pos[a:b]
                    arc = np.abs((out_th[a:b] - f.theta + pi) % two_pi - pi) * out_rclip[a:b]
                    scores = out_r[a:b] - 5.0 * (np.abs(co_z[gpos] - f.z) + arc)
                    s_best = float(scores.max())
                    if bg < 0 or s_best > bs:
                        bs = s_best
                        ties = np.nonzero(scores == s_best)[0]
                        t_orig = out_orig_idx[a + ties]
                        k = int(np.argmin(t_orig))
                        bo = int(t_orig[k])
                        bg = int(gpos[ties[k]])
                    elif s_best == bs:
                        ties = np.nonzero(scores == s_best)[0]
                        t_orig = out_orig_idx[a + ties]
                        k = int(np.argmin(t_orig))
                        cand_orig = int(t_orig[k])
                        if cand_orig < bo:
                            bo = cand_orig
                            bg = int(gpos[ties[k]])
            if _check_widen_needed(f, iz0, it0, ft_pos, bs, bg):
                gi = _widen_body_anchor(f, bs, bo, bg)
            else:
                gi = bg

        cx, cy, cz, nrmx, nrmy, nrmz, e1x, e1y, e1z, e2x, e2y, e2z = _compute_frame(gi, f)
        r_bound = 1.25 * f.radius
        half_z = r_bound + z_slack + 1e-6
        z_lo = cz - half_z
        z_hi = cz + half_z
        if nz == 1:
            iz0 = iz1 = 0
        else:
            iz0 = int(math.floor((z_lo - z_min) * inv_dz))
            iz1 = int(math.floor((z_hi - z_min) * inv_dz))
            if iz0 < 0:
                iz0 = 0
            if iz1 >= nz:
                iz1 = nz - 1
            if iz0 > iz1:
                return

        r_c = math.hypot(cx, cy)
        r_xy = r_bound + xy_slack + 1e-6
        full_ring = True
        it0 = it1 = 0
        if r_c > r_xy:
            th_c = math.atan2(cy, cx) % two_pi
            dth = math.asin(r_xy / r_c) + 1e-9
            if dth < pi:
                b0 = int(math.floor((th_c - dth) * inv_dth))
                b1 = int(math.floor((th_c + dth) * inv_dth))
                if b1 - b0 + 1 < n_th:
                    full_ring = False
                    it0 = b0 % n_th
                    it1 = b1 % n_th

        b_starts: list[int] = []
        b_lengths: list[int] = []
        b_total = 0
        for iz in range(iz0, iz1 + 1):
            row_start = iz * n_th
            row_end = row_start + n_th
            a_all = offsets_list[row_start]
            b_all = offsets_list[row_end]
            if a_all == b_all:
                continue
            if full_ring:
                a0, b0_off, a1, b1_off = a_all, b_all, 0, 0
            elif it0 <= it1:
                a0 = offsets_list[row_start + it0]
                b0_off = offsets_list[row_start + it1 + 1]
                a1 = b1_off = 0
            else:
                a0 = offsets_list[row_start + it0]
                b0_off = b_all
                a1 = a_all
                b1_off = offsets_list[row_start + it1 + 1]
            if b0_off > a0:
                b_starts.append(a0)
                ln0 = b0_off - a0
                b_lengths.append(ln0)
                b_total += ln0
            if b1_off > a1:
                b_starts.append(a1)
                ln1 = b1_off - a1
                b_lengths.append(ln1)
                b_total += ln1

        if b_total == 0:
            return
        if len(b_starts) == 1:
            vidx = np.arange(b_starts[0], b_starts[0] + b_lengths[0], dtype=np.intp)
        else:
            st = np.asarray(b_starts, dtype=np.intp)
            ln = np.asarray(b_lengths, dtype=np.intp)
            vidx = np.arange(b_total, dtype=np.intp)
            cum = np.cumsum(ln)
            vidx += np.repeat(st - (cum - ln), ln)

        dx = co_x[vidx] - cx
        dy = co_y[vidx] - cy
        dz = co_z[vidx] - cz
        mask = (dx * dx + dy * dy + dz * dz < r_bound * r_bound) & (
            nor_x[vidx] * nrmx + nor_y[vidx] * nrmy + nor_z[vidx] * nrmz > 0.6
        )
        if not mask.any():
            return
        vm = vidx[mask]
        dx_m = dx[mask]
        dy_m = dy[mask]
        dz_m = dz[mask]
        along = dx_m * nrmx + dy_m * nrmy + dz_m * nrmz
        x = dx_m * e1x + dy_m * e1y + dz_m * e1z
        y = dx_m * e2x + dy_m * e2y + dz_m * e2z
        co_, so_ = math.cos(f.orient), math.sin(f.orient)
        xr = x * co_ + y * so_
        yr = (y * co_ - x * so_) * f.aspect
        dist = np.hypot(xr, yr)
        if not f.wobble:
            s = dist / f.radius
            inside = s < 1.0
            if not inside.any():
                return
            vm_in = vm[inside]
            along_in = along[inside]
            s_in = s[inside]
        else:
            max_outline = max(0.4, 1.0 + sum(abs(ha) for _, ha, _ in f.wobble)) * (1.0 + 1e-12)
            cand = dist < f.radius * max_outline
            if not cand.any():
                return
            xr_c = xr[cand]
            yr_c = yr[cand]
            dist_c = dist[cand]
            psi = np.arctan2(yr_c, xr_c)
            outline = 1.0 + sum(ha * np.cos(hk * psi + hph) for hk, ha, hph in f.wobble)
            s_c = dist_c / f.radius / np.maximum(outline, 0.4)
            inside = s_c < 1.0
            if not inside.any():
                return
            vm_in = vm[cand][inside]
            along_in = along[cand][inside]
            s_in = s_c[inside]
        cap_f = min(f.max_depth, FLAT_DEPTH * f.radius) / max(f.strength, 1e-3)
        h_in = np.maximum(along_in - max(float(along_in.min()), -cap_f), 0.0)
        dish = f.cup * float(h_in.max()) * (1.0 - s_in * s_in)
        u = np.minimum((1.0 - s_in) / 0.35, 1.0)
        disp = f.strength * (h_in + dish) * u * u * (3.0 - 2.0 * u)

        dx_step = disp * nrmx
        dy_step = disp * nrmy
        dz_step = disp * nrmz
        co_x[vm_in] -= dx_step
        co_y[vm_in] -= dy_step
        co_z[vm_in] -= dz_step

        already = moved[vm_in]
        if already.any():
            vm_old = vm_in[already]
            orig_old = order[vm_old]
            ddx = co_x[vm_old] - co[orig_old, 0]
            ddy = co_y[vm_old] - co[orig_old, 1]
            ddz = co_z[vm_old] - co[orig_old, 2]
            dxy_sq = float((ddx * ddx + ddy * ddy).max())
            dz_max = float(np.abs(ddz).max())
            if not already.all():
                fresh = ~already
                dxy_sq_new = float((dx_step[fresh] * dx_step[fresh] + dy_step[fresh] * dy_step[fresh]).max())
                if dxy_sq_new > dxy_sq:
                    dxy_sq = dxy_sq_new
                dz_max_new = float(np.abs(dz_step[fresh]).max())
                if dz_max_new > dz_max:
                    dz_max = dz_max_new
        else:
            dxy_sq = float((dx_step * dx_step + dy_step * dy_step).max())
            dz_max = float(np.abs(dz_step).max())
        if dxy_sq > xy_slack_sq:
            xy_slack_sq = dxy_sq
            xy_slack = math.sqrt(dxy_sq)
        if dz_max > z_slack:
            z_slack = dz_max
        moved[vm_in] = True

    def _apply_wave(is_tip: bool, wave: list) -> None:
        nonlocal z_slack, xy_slack, xy_slack_sq
        w_len = len(wave)
        if w_len == 1:
            _apply_single_flat(is_tip, wave[0])
            return

        # Stage 1: Batched 3x3 cell anchor lookup across all body flats in the wave.
        a_starts: list[int] = []
        a_lengths: list[int] = []
        a_fidx: list[int] = []
        a_total = 0
        f_iz0: list[int] = []
        f_it0: list[int] = []
        f_th_pos: list[float] = []
        f_z_arr = np.empty(w_len, dtype=np.float64)
        f_th_arr = np.empty(w_len, dtype=np.float64)

        for j, f in enumerate(wave):
            f_z_arr[j] = f.z
            f_th_arr[j] = f.theta
            if nz == 1:
                iz0 = 0
            else:
                iz0 = int(math.floor((f.z - z_min) * inv_dz))
                if iz0 < 0:
                    iz0 = 0
                elif iz0 >= nz:
                    iz0 = nz - 1
            ft_pos = f.theta % two_pi
            it0 = int(ft_pos * inv_dth)
            if it0 >= n_th:
                it0 = 0
                ft_pos = 0.0
            f_iz0.append(iz0)
            f_it0.append(it0)
            f_th_pos.append(ft_pos)

            rz_a = iz0 - 1 if iz0 > 0 else 0
            rz_b = iz0 + 1 if iz0 + 1 < nz else nz - 1
            for iz in range(rz_a, rz_b + 1):
                row_start = iz * n_th
                if it0 == 0:
                    s0, e0 = out_offsets_list[row_start + n_th - 1], out_offsets_list[row_start + n_th]
                    s1, e1 = out_offsets_list[row_start], out_offsets_list[row_start + 2]
                elif it0 == n_th - 1:
                    s0, e0 = out_offsets_list[row_start + n_th - 2], out_offsets_list[row_start + n_th]
                    s1, e1 = out_offsets_list[row_start], out_offsets_list[row_start + 1]
                else:
                    s0, e0 = out_offsets_list[row_start + it0 - 1], out_offsets_list[row_start + it0 + 2]
                    s1 = e1 = 0
                if e0 > s0:
                    a_starts.append(s0)
                    ln0 = e0 - s0
                    a_lengths.append(ln0)
                    a_fidx.append(j)
                    a_total += ln0
                if e1 > s1:
                    a_starts.append(s1)
                    ln1 = e1 - s1
                    a_lengths.append(ln1)
                    a_fidx.append(j)
                    a_total += ln1

        best_scores = np.full(w_len, -math.inf, dtype=np.float64)
        best_orig = np.full(w_len, n, dtype=np.intp)
        best_gpos = np.full(w_len, -1, dtype=np.intp)

        if a_total > 0:
            st = np.asarray(a_starts, dtype=np.intp)
            ln = np.asarray(a_lengths, dtype=np.intp)
            fi = np.asarray(a_fidx, dtype=np.intp)
            oidx = np.arange(a_total, dtype=np.intp)
            cum = np.cumsum(ln)
            oidx += np.repeat(st - (cum - ln), ln)
            fidx_a = np.repeat(fi, ln)

            gpos_a = out_grid_pos[oidx]
            arc = np.abs((out_th[oidx] - f_th_arr[fidx_a] + pi) % two_pi - pi) * out_rclip[oidx]
            scores = out_r[oidx] - 5.0 * (np.abs(co_z[gpos_a] - f_z_arr[fidx_a]) + arc)

            np.maximum.at(best_scores, fidx_a, scores)
            is_best = scores == best_scores[fidx_a]
            b_f = fidx_a[is_best]
            b_o = oidx[is_best]
            b_orig = out_orig_idx[b_o]
            np.minimum.at(best_orig, b_f, b_orig)
            win = b_orig == best_orig[b_f]
            best_gpos[b_f[win]] = out_grid_pos[b_o[win]]

        # Exact upper-bound check; widen only flats that could be beaten outside 3x3.
        anchor_gpos = best_gpos.tolist()
        for j, f in enumerate(wave):
            bs = float(best_scores[j])
            bg = anchor_gpos[j]
            if _check_widen_needed(f, f_iz0[j], f_it0[j], f_th_pos[j], bs, bg):
                new_gi = _widen_body_anchor(f, bs, int(best_orig[j]), bg)
                if new_gi != bg:
                    # Anchor landed outside 3x3 neighborhood; fall back to sequential for safety.
                    for f_single in wave:
                        _apply_single_flat(False, f_single)
                    return
                anchor_gpos[j] = new_gi

        # Stage 2: Build tangent frames and gather CSR spans across all flats in the wave.
        p = np.empty((19, w_len), dtype=np.float64)
        c_x, c_y, c_z = p[0], p[1], p[2]
        nrm_x, nrm_y, nrm_z = p[3], p[4], p[5]
        e1_x, e1_y, e1_z = p[6], p[7], p[8]
        e2_x, e2_y, e2_z = p[9], p[10], p[11]
        r_bound_sq, cos_o, sin_o, aspect, radius, strength, cup = (
            p[12], p[13], p[14], p[15], p[16], p[17], p[18],
        )
        cap = np.empty(w_len, dtype=np.float64)

        max_h = 0
        use_cheb235 = True
        for f in wave:
            nh = len(f.wobble)
            if nh > max_h:
                max_h = nh
            if use_cheb235:
                for hk, _, _ in f.wobble:
                    if hk != 2 and hk != 3 and hk != 5:
                        use_cheb235 = False
                        break
        if max_h:
            max_rad = np.empty(w_len, dtype=np.float64)
            if use_cheb235:
                wc = np.zeros((6, w_len), dtype=np.float64)
                wc2, ws2, wc3, ws3, wc5, ws5 = wc[0], wc[1], wc[2], wc[3], wc[4], wc[5]
            else:
                wk = np.zeros((w_len, max_h), dtype=np.float64)
                wa = np.zeros((w_len, max_h), dtype=np.float64)
                wph = np.zeros((w_len, max_h), dtype=np.float64)

        b_starts: list[int] = []
        b_lengths: list[int] = []
        b_fidx: list[int] = []
        b_total = 0

        for j, f in enumerate(wave):
            cx, cy, cz, nrmx, nrmy, nrmz, e1x, e1y, e1z, e2x, e2y, e2z = _compute_frame(anchor_gpos[j], f)
            c_x[j], c_y[j], c_z[j] = cx, cy, cz
            nrm_x[j], nrm_y[j], nrm_z[j] = nrmx, nrmy, nrmz
            e1_x[j], e1_y[j], e1_z[j] = e1x, e1y, e1z
            e2_x[j], e2_y[j], e2_z[j] = e2x, e2y, e2z
            r_bound = 1.25 * f.radius
            r_bound_sq[j] = r_bound * r_bound
            cos_o[j] = math.cos(f.orient)
            sin_o[j] = math.sin(f.orient)
            aspect[j] = f.aspect
            radius[j] = f.radius
            strength[j] = f.strength
            cup[j] = f.cup
            cap[j] = min(f.max_depth, FLAT_DEPTH * f.radius) / max(f.strength, 1e-3)
            if max_h:
                sum_abs_ha = 0.0
                if use_cheb235:
                    for hk, ha, hph in f.wobble:
                        sum_abs_ha += abs(ha)
                        c_ph = ha * math.cos(hph)
                        s_ph = ha * math.sin(hph)
                        if hk == 2:
                            wc2[j] += c_ph
                            ws2[j] += s_ph
                        elif hk == 3:
                            wc3[j] += c_ph
                            ws3[j] += s_ph
                        else:
                            wc5[j] += c_ph
                            ws5[j] += s_ph
                else:
                    for h_i, (hk, ha, hph) in enumerate(f.wobble):
                        sum_abs_ha += abs(ha)
                        wk[j, h_i] = hk
                        wa[j, h_i] = ha
                        wph[j, h_i] = hph
                max_rad[j] = f.radius * max(0.4, 1.0 + sum_abs_ha) * (1.0 + 1e-12)

            half_z = r_bound + z_slack + 1e-6
            z_lo = cz - half_z
            z_hi = cz + half_z
            if nz == 1:
                iz0 = iz1 = 0
            else:
                iz0 = int(math.floor((z_lo - z_min) * inv_dz))
                iz1 = int(math.floor((z_hi - z_min) * inv_dz))
                if iz0 < 0:
                    iz0 = 0
                if iz1 >= nz:
                    iz1 = nz - 1
                if iz0 > iz1:
                    continue

            r_c = math.hypot(cx, cy)
            r_xy = r_bound + xy_slack + 1e-6
            full_ring = True
            it0 = it1 = 0
            if r_c > r_xy:
                th_c = math.atan2(cy, cx) % two_pi
                dth = math.asin(r_xy / r_c) + 1e-9
                if dth < pi:
                    b0 = int(math.floor((th_c - dth) * inv_dth))
                    b1 = int(math.floor((th_c + dth) * inv_dth))
                    if b1 - b0 + 1 < n_th:
                        full_ring = False
                        it0 = b0 % n_th
                        it1 = b1 % n_th

            for iz in range(iz0, iz1 + 1):
                row_start = iz * n_th
                row_end = row_start + n_th
                a_all = offsets_list[row_start]
                b_all = offsets_list[row_end]
                if a_all == b_all:
                    continue
                if full_ring:
                    a0, b0_off, a1, b1_off = a_all, b_all, 0, 0
                elif it0 <= it1:
                    a0 = offsets_list[row_start + it0]
                    b0_off = offsets_list[row_start + it1 + 1]
                    a1 = b1_off = 0
                else:
                    a0 = offsets_list[row_start + it0]
                    b0_off = b_all
                    a1 = a_all
                    b1_off = offsets_list[row_start + it1 + 1]
                if b0_off > a0:
                    b_starts.append(a0)
                    ln0 = b0_off - a0
                    b_lengths.append(ln0)
                    b_fidx.append(j)
                    b_total += ln0
                if b1_off > a1:
                    b_starts.append(a1)
                    ln1 = b1_off - a1
                    b_lengths.append(ln1)
                    b_fidx.append(j)
                    b_total += ln1

        if b_total == 0:
            return

        st = np.asarray(b_starts, dtype=np.intp)
        ln = np.asarray(b_lengths, dtype=np.intp)
        fi = np.asarray(b_fidx, dtype=np.intp)
        vidx = np.arange(b_total, dtype=np.intp)
        cum = np.cumsum(ln)
        vidx += np.repeat(st - (cum - ln), ln)
        fidx = np.repeat(fi, ln)

        dx = co_x[vidx] - c_x[fidx]
        dy = co_y[vidx] - c_y[fidx]
        dz = co_z[vidx] - c_z[fidx]
        dist_sq = dx * dx + dy * dy + dz * dz
        ndot = nor_x[vidx] * nrm_x[fidx] + nor_y[vidx] * nrm_y[fidx] + nor_z[vidx] * nrm_z[fidx]
        mask = (dist_sq < r_bound_sq[fidx]) & (ndot > 0.6)
        if not mask.any():
            return

        vm = vidx[mask]
        fm = fidx[mask]

        # Detect any unexpected intra-wave vertex collision and fall back to sequential execution.
        wave_owner[vm] = fm
        if np.any(wave_owner[vm] != fm):
            for f_single in wave:
                _apply_single_flat(False, f_single)
            return

        dx_m = dx[mask]
        dy_m = dy[mask]
        dz_m = dz[mask]
        along = dx_m * nrm_x[fm] + dy_m * nrm_y[fm] + dz_m * nrm_z[fm]
        x = dx_m * e1_x[fm] + dy_m * e1_y[fm] + dz_m * e1_z[fm]
        y = dx_m * e2_x[fm] + dy_m * e2_y[fm] + dz_m * e2_z[fm]
        co_m = cos_o[fm]
        so_m = sin_o[fm]
        xr = x * co_m + y * so_m
        yr = (y * co_m - x * so_m) * aspect[fm]
        dist = np.hypot(xr, yr)
        if max_h == 0:
            s = dist / radius[fm]
            inside = s < 1.0
            if not inside.any():
                return
            vm_in = vm[inside]
            fm_in = fm[inside]
            along_in = along[inside]
            s_in = s[inside]
        else:
            cand = dist < max_rad[fm]
            if not cand.any():
                return
            xr_c = xr[cand]
            yr_c = yr[cand]
            dist_c = dist[cand]
            fm_c = fm[cand]
            if use_cheb235:
                zero_d = dist_c == 0.0
                if zero_d.any():
                    inv_d = np.zeros_like(dist_c)
                    nz_d = ~zero_d
                    inv_d[nz_d] = 1.0 / dist_c[nz_d]
                    c1 = xr_c * inv_d
                    s1 = yr_c * inv_d
                    c1[zero_d] = 1.0
                    s1[zero_d] = 0.0
                else:
                    inv_d = 1.0 / dist_c
                    c1 = xr_c * inv_d
                    s1 = yr_c * inv_d
                c2 = c1 * c1 - s1 * s1
                s2 = 2.0 * s1 * c1
                c3 = c2 * c1 - s2 * s1
                s3 = s2 * c1 + c2 * s1
                c5 = c2 * c3 - s2 * s3
                s5 = s2 * c3 + c2 * s3
                outline = (
                    1.0
                    + wc2[fm_c] * c2 - ws2[fm_c] * s2
                    + wc3[fm_c] * c3 - ws3[fm_c] * s3
                    + wc5[fm_c] * c5 - ws5[fm_c] * s5
                )
            else:
                psi = np.arctan2(yr_c, xr_c)
                w_sum = wa[fm_c, 0] * np.cos(wk[fm_c, 0] * psi + wph[fm_c, 0])
                for h_i in range(1, max_h):
                    w_sum += wa[fm_c, h_i] * np.cos(wk[fm_c, h_i] * psi + wph[fm_c, h_i])
                outline = 1.0 + w_sum
            s_c = dist_c / radius[fm_c] / np.maximum(outline, 0.4)
            inside = s_c < 1.0
            if not inside.any():
                return
            vm_in = vm[cand][inside]
            fm_in = fm_c[inside]
            along_in = along[cand][inside]
            s_in = s_c[inside]

        along_min = np.full(w_len, math.inf, dtype=np.float64)
        np.minimum.at(along_min, fm_in, along_in)
        plane = np.maximum(along_min, -cap)
        h_in = np.maximum(along_in - plane[fm_in], 0.0)
        h_max = np.zeros(w_len, dtype=np.float64)
        np.maximum.at(h_max, fm_in, h_in)
        dish = cup[fm_in] * h_max[fm_in] * (1.0 - s_in * s_in)
        u = np.minimum((1.0 - s_in) / 0.35, 1.0)
        disp = strength[fm_in] * (h_in + dish) * u * u * (3.0 - 2.0 * u)

        dx_step = disp * nrm_x[fm_in]
        dy_step = disp * nrm_y[fm_in]
        dz_step = disp * nrm_z[fm_in]
        co_x[vm_in] -= dx_step
        co_y[vm_in] -= dy_step
        co_z[vm_in] -= dz_step

        already = moved[vm_in]
        if already.any():
            vm_old = vm_in[already]
            orig_old = order[vm_old]
            ddx = co_x[vm_old] - co[orig_old, 0]
            ddy = co_y[vm_old] - co[orig_old, 1]
            ddz = co_z[vm_old] - co[orig_old, 2]
            dxy_sq = float((ddx * ddx + ddy * ddy).max())
            dz_max = float(np.abs(ddz).max())
            if not already.all():
                fresh = ~already
                dxy_sq_new = float((dx_step[fresh] * dx_step[fresh] + dy_step[fresh] * dy_step[fresh]).max())
                if dxy_sq_new > dxy_sq:
                    dxy_sq = dxy_sq_new
                dz_max_new = float(np.abs(dz_step[fresh]).max())
                if dz_max_new > dz_max:
                    dz_max = dz_max_new
        else:
            dxy_sq = float((dx_step * dx_step + dy_step * dy_step).max())
            dz_max = float(np.abs(dz_step).max())
        if dxy_sq > xy_slack_sq:
            xy_slack_sq = dxy_sq
            xy_slack = math.sqrt(dxy_sq)
        if dz_max > z_slack:
            z_slack = dz_max
        moved[vm_in] = True

    for is_tip, wave in waves:
        _apply_wave(is_tip, wave)

    if scratches and n_out:
        mo = np.nonzero(moved[out_grid_pos])[0]
        if mo.size:
            mg = out_grid_pos[mo]
            new_r = np.hypot(co_x[mg], co_y[mg])
            out_r[mo] = new_r
            out_th[mo] = np.arctan2(co_y[mg], co_x[mg])
            row_r_min_arr = np.asarray(row_r_min, dtype=np.float64)
            np.minimum.at(row_r_min_arr, z_bin[out_orig_idx[mo]], new_r)
            row_r_min = row_r_min_arr.tolist()
        disp_out = _run_scratches_on_csr(
            scratches,
            co_z[out_grid_pos],
            out_r,
            out_th,
            out_offsets_list,
            row_r_min,
            z_min,
            z_max,
            nz,
            inv_dz,
            n_th,
            z_slack=z_slack,
            xy_slack=xy_slack,
        )
        moved_s = np.nonzero(disp_out > 0.0)[0]
        if len(moved_s):
            mg = out_grid_pos[moved_s]
            ds = disp_out[moved_s]
            co_x[mg] -= nor_x[mg] * ds
            co_y[mg] -= nor_y[mg] * ds
            co_z[mg] -= nor_z[mg] * ds

    co[order, 0] = co_x
    co[order, 1] = co_y
    co[order, 2] = co_z
    me.vertices.foreach_set("co", (co * MM).astype(np.float32).ravel())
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


def _mesh_from_arrays(
    name: str,
    co: np.ndarray,
    lv: np.ndarray,
    ls: np.ndarray,
    lt: np.ndarray,
    mats: np.ndarray | None = None,
) -> bpy.types.Mesh:
    """Populate a new ``bpy.types.Mesh`` in bulk via ``foreach_set`` from contiguous NumPy arrays."""
    me = bpy.data.meshes.new(name)
    nv = len(co)
    if nv == 0:
        return me
    co32 = np.ascontiguousarray(co, dtype=np.float32)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", co32.ravel())
    if lv.size and lt.size:
        lv32 = np.ascontiguousarray(lv, dtype=np.int32)
        ls32 = np.ascontiguousarray(ls, dtype=np.int32)
        lt32 = np.ascontiguousarray(lt, dtype=np.int32)
        me.loops.add(int(lv32.size))
        me.loops.foreach_set("vertex_index", lv32)
        me.polygons.add(int(lt32.size))
        me.polygons.foreach_set("loop_start", ls32)
        me.polygons.foreach_set("loop_total", lt32)
        if mats is not None:
            mats32 = np.ascontiguousarray(mats, dtype=np.int32)
            me.polygons.foreach_set("material_index", mats32)
    me.update(calc_edges=True)
    return me


def _precompute_extruded_loops(
    n_verts: int,
    faces: tuple[tuple[int, ...], ...],
    boundary_edges: tuple[tuple[int, int], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute flat int32 extruded loop arrays for top (0..N-1), bottom (N..2N-1), and outward side quads."""
    if not faces:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty
    lv_list: list[int] = []
    lt_list: list[int] = []
    for f in faces:
        lv_list.extend(f)
        lt_list.append(len(f))
    for f in faces:
        lv_list.extend(n_verts + i for i in reversed(f))
        lt_list.append(len(f))
    for u, v in boundary_edges:
        lv_list.extend((n_verts + u, n_verts + v, v, u))
        lt_list.append(4)
    lv = np.array(lv_list, dtype=np.int32)
    lt = np.array(lt_list, dtype=np.int32)
    ls = np.empty(lt.size, dtype=np.int32)
    ls[0] = 0
    if lt.size > 1:
        np.cumsum(lt[:-1], out=ls[1:])
    return lv, ls, lt


@dataclass(frozen=True)
class _Glyph2D:
    """Normalized 2D glyph outline at cap=1.0 in the z=0 plane (pure Python/NumPy, safe across reset_scene)."""

    verts_xy: np.ndarray  # shape (N, 2), float64
    faces: tuple[tuple[int, ...], ...]  # CCW (+Z normal) vertex index tuples
    boundary_edges: tuple[tuple[int, int], ...]  # directed boundary edges (u, v) with interior on the left
    area: float
    width: float
    extruded_lv: np.ndarray  # flat int32 loop vertex indices for extruded [top(0..N-1), bot(N..2N-1)]
    extruded_ls: np.ndarray  # int32 polygon loop_start
    extruded_lt: np.ndarray  # int32 polygon loop_total


_EMPTY_I32 = np.empty(0, dtype=np.int32)
_EMPTY_GLYPH_2D = _Glyph2D(np.empty((0, 2), dtype=np.float64), (), (), 0.0, 0.0, _EMPTY_I32, _EMPTY_I32, _EMPTY_I32)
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
        extruded_lv, extruded_ls, extruded_lt = _precompute_extruded_loops(len(verts_xy), faces, boundary_edges)
        return _Glyph2D(
            verts_xy=verts_xy,
            faces=faces,
            boundary_edges=boundary_edges,
            area=area,
            width=width,
            extruded_lv=extruded_lv,
            extruded_ls=extruded_ls,
            extruded_lt=extruded_lt,
        )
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


def _reverse_loops(lv: np.ndarray, ls: np.ndarray, lt: np.ndarray) -> np.ndarray:
    """Reverse vertex order within every polygon in flat ``(lv, ls, lt)`` arrays."""
    if not lv.size:
        return lv
    rep_end = np.repeat(2 * ls + lt - 1, lt)
    return lv[rep_end - np.arange(lv.size, dtype=np.int32)]


def _glyph(ch: str, cap: float, depth: float, offset: float = 0.0) -> bpy.types.Mesh:
    """Extruded text, centred on its advance box. ``offset`` grows (+) or thins (-) the strokes."""
    ratio = offset / cap if cap else 0.0
    glyph = _get_glyph_2d(ch, ratio)
    if not glyph.extruded_lt.size or depth <= 0.0 or cap <= 0.0:
        return bpy.data.meshes.new("_glyph")
    xy = glyph.verts_xy * cap
    h = depth / 2.0
    n = len(xy)
    co = np.empty((2 * n, 3), dtype=np.float64)
    co[:n, :2] = xy
    co[:n, 2] = h
    co[n:, :2] = xy
    co[n:, 2] = -h
    return _mesh_from_arrays("_glyph", co, glyph.extruded_lv, glyph.extruded_ls, glyph.extruded_lt)


def _extrude_polygon_2d(xy: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extrude a CCW 2D polygon ``xy`` to ``[-h, +h]`` with outward-pointing winding."""
    n = len(xy)
    co = np.empty((2 * n, 3), dtype=np.float64)
    co[:n, :2] = xy
    co[:n, 2] = h
    co[n:, :2] = xy
    co[n:, 2] = -h
    k = np.arange(n, dtype=np.int32)
    k2 = (k + 1) % n
    side = np.empty((n, 4), dtype=np.int32)
    side[:, 0] = n + k
    side[:, 1] = n + k2
    side[:, 2] = k2
    side[:, 3] = k
    lv = np.concatenate((k, (2 * n - 1) - k, side.ravel()))
    lt = np.empty(2 + n, dtype=np.int32)
    lt[0] = n
    lt[1] = n
    lt[2:] = 4
    ls = np.empty(2 + n, dtype=np.int32)
    ls[0] = 0
    ls[1] = n
    ls[2:] = 2 * n + np.arange(0, 4 * n, 4, dtype=np.int32)
    return co, lv, ls, lt


def _shape_arrays(shape, depth: float, offset: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """NumPy ``(co, lv, ls, lt)`` for a procedural shape extruded to +-depth/2 (None if thinned away)."""
    if depth <= 0.0:
        return None
    kind, h = shape[0], depth / 2.0
    if kind == "annulus":
        ri, ro = shape[1] - offset, shape[2] + offset
        if ri < 0.02 or ro - ri < 0.03:
            return None
        n = max(24, int(ro * 24))
        angles = np.arange(n, dtype=np.float64) * (2.0 * math.pi / n)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        co = np.empty((4 * n, 3), dtype=np.float64)
        co[:n, 0] = ro * cos_a
        co[:n, 1] = ro * sin_a
        co[:n, 2] = h
        co[n : 2 * n, 0] = ro * cos_a
        co[n : 2 * n, 1] = ro * sin_a
        co[n : 2 * n, 2] = -h
        co[2 * n : 3 * n, 0] = ri * cos_a
        co[2 * n : 3 * n, 1] = ri * sin_a
        co[2 * n : 3 * n, 2] = h
        co[3 * n :, 0] = ri * cos_a
        co[3 * n :, 1] = ri * sin_a
        co[3 * n :, 2] = -h
        k = np.arange(n, dtype=np.int32)
        k2 = (k + 1) % n
        ot, ob, it, ib = k, n + k, 2 * n + k, 3 * n + k
        ot2, ob2, it2, ib2 = k2, n + k2, 2 * n + k2, 3 * n + k2
        quads = np.empty((4 * n, 4), dtype=np.int32)
        quads[:n, 0], quads[:n, 1], quads[:n, 2], quads[:n, 3] = ot, ot2, it2, it
        quads[n : 2 * n, 0], quads[n : 2 * n, 1], quads[n : 2 * n, 2], quads[n : 2 * n, 3] = ob2, ob, ib, ib2
        quads[2 * n : 3 * n, 0], quads[2 * n : 3 * n, 1], quads[2 * n : 3 * n, 2], quads[2 * n : 3 * n, 3] = ob, ob2, ot2, ot
        quads[3 * n :, 0], quads[3 * n :, 1], quads[3 * n :, 2], quads[3 * n :, 3] = it, it2, ib2, ib
        lv = quads.ravel()
        lt = np.full(4 * n, 4, dtype=np.int32)
        ls = np.arange(0, 16 * n, 4, dtype=np.int32)
        return co, lv, ls, lt
    if kind == "disc":
        r = shape[1] + offset
        if r < 0.03:
            return None
        angles = np.arange(20, dtype=np.float64) * (2.0 * math.pi / 20)
        xy = np.column_stack((r * np.cos(angles), r * np.sin(angles)))
        return _extrude_polygon_2d(xy, h)
    # plus
    a, w = shape[1] + offset, shape[2] + offset
    if w < 0.015 or a <= w:
        return None
    xy = np.array(
        [(w, -w), (a, -w), (a, w), (w, w), (w, a), (-w, a), (-w, w), (-a, w), (-a, -w), (-w, -w), (-w, -a), (w, -a)],
        dtype=np.float64,
    )
    return _extrude_polygon_2d(xy, h)


def _shape_mesh(shape, cap: float, depth: float, offset: float) -> bpy.types.Mesh | None:
    """Mesh for one shape, extruded to +-depth/2 (None if the offset thins it away)."""
    if isinstance(shape, str):
        return _glyph(shape, cap, depth, offset)
    res = _shape_arrays(shape, depth, offset)
    if res is None:
        return None
    co, lv, ls, lt = res
    return _mesh_from_arrays("_shape", co, lv, ls, lt)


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
    # Built reading correctly from +Z; the head faces -Z, so turn it over (a rotation, not a
    # mirror) and move it so it cuts into / rises from the head face. Then mm -> metres.
    layer_xf = Matrix.Scale(MM, 4) @ Matrix.Translation((0, 0, inside - depth / 2)) @ Matrix.Rotation(math.pi, 4, "Y")
    layer_m = np.asarray(layer_xf, dtype=np.float64)
    offset_ratio = offset / cap if cap else 0.0

    co_parts: list[np.ndarray] = []
    lv_parts: list[np.ndarray] = []
    lt_parts: list[np.ndarray] = []
    vert_offset = 0

    for shape, m, extra in placed:
        d = depth + 2 * abs(extra)
        if d <= 0.0:
            continue
        shape_m = np.array(m, dtype=np.float64, copy=True)
        shape_m[2, 3] -= extra
        t_m = layer_m @ shape_m
        flip = float(np.linalg.det(t_m[:3, :3])) < 0.0
        if isinstance(shape, str):
            if cap <= 0.0:
                continue
            glyph = _get_glyph_2d(shape, offset_ratio)
            if not glyph.extruded_lt.size:
                continue
            xy = glyph.verts_xy * cap
            base = xy @ t_m[:3, :2].T + t_m[:3, 3]
            dz = t_m[:3, 2] * (d / 2.0)
            pts = np.vstack((base + dz, base - dz))
            lv = _reverse_loops(glyph.extruded_lv, glyph.extruded_ls, glyph.extruded_lt) if flip else glyph.extruded_lv
            lt = glyph.extruded_lt
        else:
            res = _shape_arrays(shape, d, offset)
            if res is None:
                continue
            s_co, s_lv, s_ls, s_lt = res
            pts = s_co @ t_m[:3, :3].T + t_m[:3, 3]
            lv = _reverse_loops(s_lv, s_ls, s_lt) if flip else s_lv
            lt = s_lt
        co_parts.append(pts)
        lv_parts.append(lv + np.int32(vert_offset) if vert_offset else lv)
        lt_parts.append(lt)
        vert_offset += len(pts)

    if not co_parts:
        return bpy.data.meshes.new(name)

    all_co = co_parts[0] if len(co_parts) == 1 else np.vstack(co_parts)
    all_lv = lv_parts[0] if len(lv_parts) == 1 else np.concatenate(lv_parts)
    all_lt = lt_parts[0] if len(lt_parts) == 1 else np.concatenate(lt_parts)
    all_ls = np.empty(all_lt.size, dtype=np.int32)
    all_ls[0] = 0
    if all_lt.size > 1:
        np.cumsum(all_lt[:-1], out=all_ls[1:])
    return _mesh_from_arrays(name, all_co, all_lv, all_ls, all_lt)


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

    head_me = _mesh_from_arrays("_head_sub", h_co, h_lv, h_ls, h_lt)
    bm = bmesh.new()
    ok = False
    try:
        bm.from_mesh(head_me)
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

        bm.to_mesh(head_me)
        # Two slots so material_index == 1 on cap faces survives MANIFOLD and EXACT booleans.
        mat0 = me.materials[0] if len(me.materials) else None
        head_me.materials.append(mat0)
        head_me.materials.append(mat0)
        ok = True
    finally:
        bm.free()
        if not ok:
            bpy.data.meshes.remove(head_me)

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
        rr = np.empty(len(me.vertices) * 3, dtype=np.float32)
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
    co_buf = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co_buf)
    nor_buf = np.empty(n * 3, dtype=np.float32)
    me.vertex_normals.foreach_get("vector", nor_buf)
    co_m = co_buf.astype(np.float64).reshape(-1, 3)
    nor = nor_buf.astype(np.float64).reshape(-1, 3)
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
        co_buf = np.empty(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co_buf)
        co = co_buf.astype(np.float64).reshape(-1, 3)
    if nor is None:
        nor_buf = np.empty(n * 3, dtype=np.float32)
        me.vertex_normals.foreach_get("vector", nor_buf)
        nor = nor_buf.astype(np.float64).reshape(-1, 3)
    ev = np.empty(len(me.edges) * 2, dtype=np.int32)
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
    nor = np.empty(n * 3, dtype=np.float32)
    me.polygons.foreach_get("normal", nor)
    cen = np.empty(n * 3, dtype=np.float32)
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
    centres = np.empty(n * 3, dtype=np.float32)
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
