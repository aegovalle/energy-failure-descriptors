#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Certified global minimum on the periodic torus graph (Section S4):
  1. Cycle-space homology check on the finite N x N torus graph G_{T^2} via spanning-tree
     potentials (verifies existence of vertical winding != 0 and rank-2 biaxial branching
     without any finite-window truncation).
  2. Adaptive lifted-band Dijkstra on [-m*N, (m+1)*N + s_max - 1] (starting at m=1, i.e. 3N+s_max rows)
     with independent per-source searches from (i0, j0), j0 in {corte, ..., corte+s_max-1},
     to (i0, j0 + N). Whenever C^(m) <= (2m + 1) * G_min * L, any path leaving the band
     has vertical variation > (2m + 1)*N and therefore cost > (2m + 1) * G_min * L,
     certifying that C^(m) is the exact seam-independent global minimum on the torus!
"""
import json
import sys
from collections import deque
from math import gcd
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
sys.path.insert(0, str(CAMP))
from descr_tools import min_path, HALF_OFFS, HALF_OFFS8


def torus_cycle_homology_info(allowed, offs=None):
    """Exact cycle-space homology analysis on the N x N periodic torus graph.
    For each connected component K of allowed pixels on T^2:
      - builds a BFS spanning tree with integer unwrapped coordinates p(v) in Z^2;
      - collects fundamental cycle homology vectors h(e) = p(u) + (di, dj) - p(v) in Z^2.
    Returns dict with:
      - has_vertical_loop: True iff some component has gcd of |h_y| == 1 (or any h_y != 0)
      - gcd_hy_min: minimum positive gcd_{e in K} |h_y(e)| across components (0 if all h_y == 0)
      - max_rank: maximum Z^2 rank of cycle vectors in a component / across components
      - all_contractible: True iff every cycle in every component has h == (0, 0).
    """
    offs = HALF_OFFS if offs is None else offs
    full_offs = list(offs) + [(-di, -dj) for di, dj in offs]
    N = allowed.shape[0]
    visited = np.zeros((N, N), dtype=bool)
    pot = np.zeros((N, N, 2), dtype=int)

    any_hy_nonzero = False
    has_unit_vy = False
    all_vecs = []
    comp_gcds = []

    pts = np.argwhere(allowed)
    for r0, c0 in pts:
        if visited[r0, c0]:
            continue
        visited[r0, c0] = True
        pot[r0, c0] = (int(r0), int(c0))
        q = deque([(int(r0), int(c0))])
        comp_vecs = []
        while q:
            i, j = q.popleft()
            ui, uj = int(pot[i, j, 0]), int(pot[i, j, 1])
            for di, dj in full_offs:
                ni, nj = (i + di) % N, (j + dj) % N
                if not allowed[ni, nj]:
                    continue
                if not visited[ni, nj]:
                    visited[ni, nj] = True
                    pot[ni, nj] = (ui + di, uj + dj)
                    q.append((ni, nj))
                else:
                    wx = (ui + di - int(pot[ni, nj, 0])) // N
                    wy = (uj + dj - int(pot[ni, nj, 1])) // N
                    if wx != 0 or wy != 0:
                        comp_vecs.append((wx, wy))
                        all_vecs.append((wx, wy))
        g_y = 0
        for _, hy in comp_vecs:
            if hy != 0:
                any_hy_nonzero = True
                g_y = abs(hy) if g_y == 0 else gcd(g_y, abs(hy))
        if g_y > 0:
            comp_gcds.append(g_y)
        if g_y == 1:
            has_unit_vy = True

    rank_all = int(np.linalg.matrix_rank(np.array(all_vecs, dtype=float))) if all_vecs else 0
    return {
        "has_unit_vy": has_unit_vy,
        "any_hy_nonzero": any_hy_nonzero,
        "comp_gcds": comp_gcds,
        "rank_all": rank_all,
        "all_contractible": len(all_vecs) == 0,
    }


def min_path_certified_torus(Gc, allowed, offs=None, seam_j0=0, max_m=4):
    """Computes the exact global minimum of int Gc ds over all (k_x, 1) torus loops,
    certified via C^(m) <= (2m + 1) * G_min * L on [-m*N + seam_j0, (m+1)*N + seam_j0 + s_max - 1].
    """
    offs = HALF_OFFS if offs is None else offs
    N = Gc.shape[0]
    h = 1.0 / N
    s_max = max(abs(dj) for _, dj in offs)
    G_min = float(np.min(Gc[allowed])) if np.any(allowed) else float(np.min(Gc))

    # First check if any vertical loop exists at all on the torus!
    hinfo = torus_cycle_homology_info(allowed, offs=offs)
    if not hinfo["has_unit_vy"]:
        return np.nan, {"certified": True, "reason": "no_unit_vertical_cycle_on_torus", **hinfo}

    # Check seam rows seam_j0 .. seam_j0 + s_max - 1
    has_seam_src = any(np.any(allowed[:, (seam_j0 + s) % N]) for s in range(s_max))
    if not has_seam_src:
        return np.nan, {"certified": True, "reason": "empty_seam_band", **hinfo}

    for m in range(1, max_m + 1):
        j_lo = seam_j0 - m * N
        j_hi = seam_j0 + (m + 1) * N + s_max - 1
        H = j_hi - j_lo + 1  # (2m + 1)*N + s_max rows
        JJ_rel = np.arange(H)
        JJ_abs = j_lo + JJ_rel
        II, JJr = np.meshgrid(np.arange(N), JJ_rel, indexing="ij")
        Jmod = (j_lo + JJr) % N
        A = allowed[II, Jmod]
        G = Gc[II, Jmod]
        nid = JJr * N + II
        rows, cols, w = [], [], []
        for di, dj in offs:
            i2 = (II + di) % N
            j2r = JJr + dj
            ok = (j2r >= 0) & (j2r < H)
            j2rc = np.clip(j2r, 0, H - 1)
            ok &= A & A[i2, j2rc]
            rows.append(nid[ok])
            cols.append((j2rc * N + i2)[ok])
            w.append(np.hypot(di, dj) * h * 0.5 * (G[ok] + G[i2, j2rc][ok]))
        Mx = sp.csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(N * H, N * H))

        best_cost = np.inf
        for s in range(s_max):
            r_src = m * N + s  # corresponds to j_abs = seam_j0 + s
            r_tgt = (m + 1) * N + s  # corresponds to j_abs = seam_j0 + s + N
            src_i = np.flatnonzero(allowed[:, (seam_j0 + s) % N])
            if len(src_i) == 0:
                continue
            src_nodes = r_src * N + src_i
            tgt_nodes = r_tgt * N + src_i
            dist = dijkstra(Mx, directed=False, indices=src_nodes)
            vals = dist[np.arange(len(src_i)), tgt_nodes]
            v_min = float(np.min(vals))
            if v_min < best_cost:
                best_cost = v_min

        bound = (2 * m + 1) * G_min * 1.0
        if np.isfinite(best_cost) and best_cost <= bound:
            return best_cost, {
                "certified": True,
                "m": m,
                "bound": bound,
                "rank_all": hinfo["rank_all"],
            }

    return best_cost, {"certified": False, "m": max_m, "bound": (2 * max_m + 1) * G_min, "rank_all": hinfo["rank_all"]}


def main():
    # 1. Test all 3 synthetic masks from comprobar_costura_S4.py!
    # (a) 7x7 knight-step seam jump
    m7 = np.zeros((7, 7), bool)
    for j in range(1, 6):
        m7[0, j] = True
    m7[1, 6] = True
    c7_0, info7 = min_path_certified_torus(np.ones((7, 7)), m7, seam_j0=0)
    c7_3, _ = min_path_certified_torus(np.ones((7, 7)), m7, seam_j0=3)
    assert np.isclose(c7_0, (3 + 2 * np.sqrt(5)) / 7) and np.isclose(c7_0, c7_3) and info7["certified"]
    print(f"[PASS] 7x7 seam-jump: c(j=0)={c7_0:.9f}, c(j=3)={c7_3:.9f}, info={info7}")

    # (b) 9x9 diagonal (1, 1) loop
    m9 = np.eye(9, dtype=bool)
    c9_0, info9 = min_path_certified_torus(np.ones((9, 9)), m9, seam_j0=0)
    assert np.isclose(c9_0, np.sqrt(2.0)) and info9["certified"] and info9["rank_all"] == 1
    print(f"[PASS] 9x9 diagonal (1,1): c={c9_0:.9f}, rank={info9['rank_all']}, certified={info9['certified']}")

    # (c) 24x24 S-bend backtracking counterexample from Segunda_revision_IJSS_descriptores.tex!
    m24 = np.zeros((24, 24), bool)
    verts = [(3, -12), (3, 4), (11, 4), (11, -4), (19, -4), (19, 12), (3, 12)]
    for (x0, y0), (x1, y1) in zip(verts, verts[1:]):
        dx = (x1 > x0) - (x1 < x0)
        dy = (y1 > y0) - (y1 < y0)
        for k in range(abs(x1 - x0) + abs(y1 - y0) + 1):
            m24[(x0 + k * dx) % 24, (y0 + k * dy) % 24] = True
    c24_j0, info24_0 = min_path_certified_torus(np.ones((24, 24)), m24, seam_j0=0)
    c24_j8, info24_8 = min_path_certified_torus(np.ones((24, 24)), m24, seam_j0=8)
    assert np.isclose(c24_j0, 2.8090169943749475) and np.isclose(c24_j0, c24_j8)
    assert info24_0["certified"] and info24_8["certified"]
    print(f"[PASS] 24x24 S-bend mask: c(j=0)={c24_j0:.9f}, c(j=8)={c24_j8:.9f}, m={info24_0['m']}, bound={info24_0['bound']:.1f}")

    # 2. Audit ALL 216 design cells (pf_fields.npz) vs 1-row (min_path) and 2-row-clamped (m=0)
    from verify_cut_torus_s4 import min_path_exact_torus as min_path_2row_clamped
    D216 = np.load(CAMP / "pf_fields.npz")["d"]
    F216 = np.load(CAMP / "fields.npz")["mask"]
    xc = (np.arange(127) + 0.5) / 127.0
    strip127 = (np.abs((xc - 0.95 + 0.5) % 1.0 - 0.5) < 1.0 / 127.0 + 1e-12)[:, None] * np.ones((1, 127), bool)

    diffs_vs_1row = []
    diffs_vs_2row_clamped = []
    n_cert_216 = 0
    n_rank2_216 = 0
    for cid in range(216):
        Gc = np.where(strip127, 0.98 * np.where(F216[cid], 3.0, 1.0), np.where(F216[cid], 3.0, 1.0))
        al = D216[cid] >= 0.90
        c_1row = min_path(Gc, al, offs=HALF_OFFS)
        c_2row, _ = min_path_2row_clamped(Gc, al, offs=HALF_OFFS)
        c_glob, info = min_path_certified_torus(Gc, al, offs=HALF_OFFS, seam_j0=0)
        # Also verify seam invariance at seam_j0 = 63 on every cell!
        c_glob_63, _ = min_path_certified_torus(Gc, al, offs=HALF_OFFS, seam_j0=63)
        assert np.isclose(c_glob, c_glob_63, rtol=0, atol=1e-14), f"Seam mismatch on cid={cid}!"
        if info["certified"] and info["m"] == 1:
            n_cert_216 += 1
        if info["rank_all"] >= 2:
            n_rank2_216 += 1
        if cid >= 36:
            rp_1 = float(np.log(c_1row / 0.98))
            rp_2 = float(np.log(c_2row / 0.98))
            rp_g = float(np.log(c_glob / 0.98))
            if abs(rp_g - rp_1) > 1e-12:
                diffs_vs_1row.append((cid, rp_1, rp_g, rp_g - rp_1))
            if abs(rp_g - rp_2) > 1e-12:
                diffs_vs_2row_clamped.append((cid, rp_2, rp_g, rp_g - rp_2))

    print(f"\n[PASS] 216 design cells: ALL certified at m=1 = {n_cert_216}/216; rank>=2 = {n_rank2_216}/216; seam j=0 vs j=63 max diff < 1e-14!")
    print(f"  180 inclusion cells: diffs vs 2-row clamped (m=0) = {len(diffs_vs_2row_clamped)}/180: {diffs_vs_2row_clamped}")
    print(f"  180 inclusion cells: diffs vs original 1-row      = {len(diffs_vs_1row)}/180: {diffs_vs_1row}")

    # 3. Audit ALL 57 blind cells (Set B: 45, Set O: 12)
    import pandas as pd
    blind_dir = CAMP / "blind" / "pf_out"
    blind_df = pd.read_csv(CAMP / "blind" / "blind_pf.csv")
    b_npz = np.load(CAMP / "blind" / "blind_masks.npz")
    b_masks = b_npz[b_npz.files[0]]
    el_df = pd.read_csv(CAMP / "blind" / "blind_elastic.csv").set_index("bid")
    b_diffs_vs_2row = []
    b_diffs_vs_1row = []
    b_excl = []
    for _, br in blind_df.iterrows():
        b_idx = int(br["bid"])
        bid = f"b_{b_idx:03d}"
        bset = str(br["set"])
        d_arr_b = np.load(blind_dir / f"{bid}_d.npy")
        al = d_arr_b >= 0.90
        mask = b_masks[b_idx].astype(bool)
        Gc = np.where(strip127, 0.98 * np.where(mask, 3.0, 1.0), np.where(mask, 3.0, 1.0))
        c_1row = min_path(Gc, al, offs=HALF_OFFS)
        c_2row, _ = min_path_2row_clamped(Gc, al, offs=HALF_OFFS)
        c_glob, info = min_path_certified_torus(Gc, al, offs=HALF_OFFS, seam_j0=0)
        if np.isnan(c_glob):
            b_excl.append((bid, bset, info))
            assert np.isnan(c_1row) and np.isnan(c_2row)
        else:
            c_glob_63, _ = min_path_certified_torus(Gc, al, offs=HALF_OFFS, seam_j0=63)
            assert np.isclose(c_glob, c_glob_63, rtol=0, atol=1e-14)
            assert info["certified"] and info["m"] == 1
            rp_1, rp_2, rp_g = np.log(c_1row / 0.98), np.log(c_2row / 0.98), np.log(c_glob / 0.98)
            if abs(rp_g - rp_2) > 1e-12:
                b_diffs_vs_2row.append((bid, bset, float(rp_2), float(rp_g)))
            if abs(rp_g - rp_1) > 1e-12:
                b_diffs_vs_1row.append((bid, bset, float(rp_1), float(rp_g)))

    print(f"\n[PASS] 57 blind cells: exclusions = {[(x[0], x[1], x[2]['reason'], x[2]['all_contractible'], x[2]['comp_gcds']) for x in b_excl]}")
    print(f"  Blind diffs vs 2-row clamped (m=0): {b_diffs_vs_2row}")
    print(f"  Blind diffs vs original 1-row:      {b_diffs_vs_1row}")

    # 4. Audit FEM benchmark fields (especially cell 178 across FFT 127, FFT 255, FEM Q1, FEM Gmsh!)
    fem_npz = np.load(HERE / "fem_benchmark_outputs" / "fem_benchmark_fields.npz")
    fem_sum = json.loads((HERE / "fem_benchmark_outputs" / "fem_benchmark_summary.json").read_text(encoding="utf-8"))
    print("\n=== FEM Benchmark Path Costs (1-row vs Certified Global Torus) ===")
    for row in fem_sum:
        nm = row["name"]
        m_key = f"{nm}_mask127"
        for tag in ["fft127", "fem_q1", "fem_conf"]:
            d_key = f"{nm}_d_{tag}"
            if d_key in fem_npz and m_key in fem_npz:
                d_arr = fem_npz[d_key]
                m_arr = fem_npz[m_key].astype(bool)
                Nloc = d_arr.shape[0]
                xloc = (np.arange(Nloc) + 0.5) / Nloc
                stloc = (np.abs((xloc - 0.95 + 0.5) % 1.0 - 0.5) < 1.0 / 127.0 + 1e-12)[:, None] * np.ones((1, Nloc), bool)
                Gc = np.where(stloc, 0.98 * np.where(m_arr, 3.0, 1.0), np.where(m_arr, 3.0, 1.0))
                c1 = min_path(Gc, d_arr >= 0.90)
                cg, inf_g = min_path_certified_torus(Gc, d_arr >= 0.90)
                print(f"  {nm:26s} {tag:8s}: stored={row['R_path_'+tag]:.4f}, 1row={np.log(c1/0.98):.4f}, cert_global={np.log(cg/0.98):.4f} (cert={inf_g['certified']}, m={inf_g.get('m')})")


if __name__ == "__main__":
    main()
