#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Block 2 — Fast Stage-Checkpointed Parallel FFT Phase-Field Campaigns (IJSS-D-26-02552):
  Stage 1 (2C): Artificial weak-strip removal & shifts on 24 multi-inclusion cells (N=127), reusing stored baseline N=127.
  Stage 2 (2A-reg): Residual stiffness k_r in {1e-4, 1e-3, 1e-2} & load step dE/e0 in {0.01, 0.005, 0.0025} on 18 key cells.
  Stage 3 (2A-res): Grid convergence N=127 & N=255 on 24 cells (20 from pf_res + 4 additional highest-curvature cells)
                    + N=375 (5-smooth odd grid 3*5^3, h/ell=0.1067) on 14 key cells (all 6 highest-curvature / tortuous paths,
                    all 4 counterexamples, 2 high-leverage TCD cells, parallel & series laminates).
  Stage 4 (2B-ell): Process-zone scaling across 4 regularization lengths ell/L in {0.0175, 0.025, 0.035, 0.050}
                    on 45 stratified multi-inclusion cells on 5-smooth odd grids N in {243, 189, 135, 125} (h/ell in [0.16, 0.235]).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
sys.path.insert(0, str(CAMP))
sys.path.insert(0, str(HERE))

from fft_rve import FFTElastic2D, lame, rasterize
from pf_fft import PhaseFieldRVE
from descr_tools import min_path, HALF_OFFS


def _downsample_d_to_127(d):
    N = d.shape[0]
    if N == 127:
        return d
    from scipy.ndimage import zoom
    return zoom(d, 127.0 / N, order=1)


def _check_double_winding(allowed):
    N = allowed.shape[0]
    Gc_one = np.ones((N, N))
    wrap_y = np.isfinite(min_path(Gc_one, allowed, offs=HALF_OFFS))
    wrap_x = np.isfinite(min_path(Gc_one, allowed.T, offs=HALF_OFFS))
    return bool(wrap_y), bool(wrap_x)


def _compute_elastic_and_jr(mask, ell=0.025):
    N = mask.shape[0]
    lam_m, mu_m = lame(1.0, 0.3)
    lam_i, mu_i = lame(10.0, 0.3)
    M_m = lam_m + 2.0 * mu_m
    Wref = 0.5 * M_m
    lam = np.where(mask, lam_i, lam_m)
    mu = np.where(mask, mu_i, mu_m)
    sol = FFTElastic2D(N)
    (e11, e22, e12), (s11, s22, s12), _, _ = sol.solve(lam, mu, (1.0, 0.0, 0.0), tol=1e-7, maxit=4000)
    w = 0.5 * (s11 * e11 + s22 * e22 + 2.0 * s12 * e12)
    f = float(mask.mean())
    mat = ~mask
    inc = mask

    def W_of(lm, mm, a11, a22, a12):
        tr = a11 + a22
        return 0.5 * (lm * tr ** 2 + 2 * mm * (a11 ** 2 + a22 ** 2 + 2 * a12 ** 2))

    if mat.any():
        e11_m, e22_m, e12_m = float(e11[mat].mean()), float(e22[mat].mean()), float(e12[mat].mean())
        Jgap_m = float((w[mat].mean() - W_of(lam_m, mu_m, e11_m, e22_m, e12_m)) / Wref)
    else:
        e11_m = e22_m = e12_m = Jgap_m = 0.0
    if inc.any():
        a11, a22, a12 = float(e11[inc].mean()), float(e22[inc].mean()), float(e12[inc].mean())
        Jgap_i = float((w[inc].mean() - W_of(lam_i, mu_i, a11, a22, a12)) / Wref)
    else:
        Jgap_i = 0.0

    Gc_true = np.where(mask, 3.0, 1.0)
    psic_unstripped = 3.0 * Gc_true / (16.0 * ell)
    K_bulk = lam + 2.0 * mu / 3.0
    tr = e11 + e22
    dev2 = e11 ** 2 + e22 ** 2 + 2 * e12 ** 2 - tr ** 2 / 3.0
    psi_p = 0.5 * K_bulk * np.maximum(tr, 0.0) ** 2 + mu * dev2
    rat = psi_p / psic_unstripped
    H0 = 0.5 * float(np.log(0.5 * M_m / (3.0 / (16.0 * ell))))

    xg = (np.arange(N) + 0.5) / N
    X1, X2 = np.meshgrid(xg, xg, indexing="ij")
    d1 = (X1 - 0.5 / N + 0.5) % 1.0 - 0.5
    d2 = (X2 - 0.5 / N + 0.5) % 1.0 - 0.5
    f_rat = np.fft.fft2(rat)
    jr_rel = {}
    for a in (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0):
        if a == 0.0:
            jr_rel["0"] = 0.5 * float(np.log(rat.max())) - H0
        else:
            K = ((d1 ** 2 + d2 ** 2) <= (a * ell) ** 2).astype(float)
            K /= K.sum()
            val = np.real(np.fft.ifft2(f_rat * np.fft.fft2(K))).max()
            jr_rel[f"{a:g}"] = 0.5 * float(np.log(val)) - H0
    return f, e11_m, e22_m, e12_m, Jgap_m, Jgap_i, jr_rel


def _patch_fast_pf(pf):
    """Compliance-preconditioned Galerkin FFT CG + Jacobi-PCG PDAS."""
    def solve_elastic_pcg(d, Ebar, x0=None, tol=1e-6, maxit=1200):
        g = (1.0 - d) ** 2 + pf.kres
        use_pcg = float(d.max()) > 0.50
        E = (np.full((pf.N,) * 2, Ebar), np.zeros((pf.N,) * 2), np.zeros((pf.N,) * 2))
        b = tuple(-c for c in pf._P(pf._C(g, E)))
        if x0 is None:
            x = tuple(np.zeros_like(c) for c in b)
            r = b
        else:
            x = x0
            Ax = pf._P(pf._C(g, x))
            r = tuple(bb - aa for bb, aa in zip(b, Ax))
        bn = np.sqrt(max(pf._dot(b, b), 1e-300))
        rr = pf._dot(r, r)
        if np.sqrt(rr) <= tol * bn:
            eps = (E[0] + x[0], x[1], x[2])
            return x, eps, pf._C(g, eps)

        if not use_pcg:
            p = r; it = 0
            while np.sqrt(rr) > tol * bn and it < maxit:
                Ap = pf._P(pf._C(g, p))
                alpha = rr / pf._dot(p, Ap)
                x = tuple(xx + alpha * pp for xx, pp in zip(x, p))
                r = tuple(rv - alpha * ap for rv, ap in zip(r, Ap))
                rr_new = pf._dot(r, r)
                p = tuple(rv + (rr_new / rr) * pp for rv, pp in zip(r, p))
                rr = rr_new; it += 1
            pf.stats["cg_el"] += it
            eps = (E[0] + x[0], x[1], x[2])
            return x, eps, pf._C(g, eps)

        lam_g = g * pf.lam; mu_g = g * pf.mu
        det = 4.0 * mu_g * (lam_g + mu_g)
        inv_diag = (lam_g + 2.0 * mu_g) / det; inv_off = -lam_g / det; inv_sh = 1.0 / (4.0 * mu_g)
        def apply_Minv(rv):
            return pf._P((inv_diag * rv[0] + inv_off * rv[1], inv_off * rv[0] + inv_diag * rv[1], inv_sh * rv[2]))
        z = apply_Minv(r); rz = pf._dot(r, z); p = z; it = 0
        eff_max = 200 if float(d.max()) > 0.99 else 550
        while np.sqrt(rr) > tol * bn and it < eff_max:
            Ap = pf._P(pf._C(g, p))
            alpha = rz / pf._dot(p, Ap)
            x = tuple(xx + alpha * pp for xx, pp in zip(x, p))
            r = tuple(rv - alpha * ap for rv, ap in zip(r, Ap))
            rr = pf._dot(r, r); it += 1
            if np.sqrt(rr) <= tol * bn or it >= eff_max:
                break
            z = apply_Minv(r); rz_new = pf._dot(r, z)
            p = tuple(zv + (rz_new / rz) * pp for zv, pp in zip(z, p)); rz = rz_new
        pf.stats["cg_el"] += it
        eps = (E[0] + x[0], x[1], x[2])
        return x, eps, pf._C(g, eps)

    def fast_sd(H, lo, d0, maxit=50):
        n = pf.N * pf.N
        A = (pf._L + sp.diags(2.0 * H.ravel())).tocsr()
        b = (2.0 * H - 3.0 * pf.Gc / (8.0 * pf.ell)).ravel()
        lo_r = lo.ravel()
        hi_r = np.ones(n)
        d = np.clip(d0.ravel().copy(), lo_r, hi_r)
        diag = A.diagonal()
        act_lo = act_hi = None
        for it in range(maxit):
            mu = b - A @ d
            t = d + mu / diag
            new_lo = t <= lo_r
            new_hi = t >= hi_r
            if act_lo is not None and np.array_equal(new_lo, act_lo) and np.array_equal(new_hi, act_hi):
                break
            act_lo, act_hi = new_lo, new_hi
            free = ~(act_lo | act_hi)
            d = np.where(act_lo, lo_r, np.where(act_hi, hi_r, d))
            if free.any():
                Ff = np.flatnonzero(free)
                dB = np.where(free, 0.0, d)
                rhs = b[Ff] - (A @ dB)[Ff]
                Aff = A[Ff][:, Ff]
                if Ff.size > 4000:
                    Minv = sp.diags(1.0 / Aff.diagonal())
                    sol, info = spla.cg(Aff, rhs, x0=d[Ff], M=Minv, rtol=1e-10, atol=1e-12, maxiter=800)
                    d[Ff] = sol if info == 0 else spla.spsolve(Aff.tocsc(), rhs)
                else:
                    d[Ff] = spla.spsolve(Aff.tocsc(), rhs)
        pf.stats["pdas"] += it + 1
        return np.clip(d, lo_r, hi_r).reshape(pf.N, pf.N)

    pf.solve_elastic = solve_elastic_pcg
    pf.solve_damage = fast_sd
    return pf


def _worker_pf_job(job):
    t0 = time.perf_counter()
    geom = job["geom"]
    N = job["N"]
    ell = job.get("ell", 0.025)
    kres = job.get("kres", 1e-3)
    strip_x = job.get("strip_x", 0.95)
    strip_w = job.get("strip_w", 2.0 / 127.0)
    strip_fac = job.get("strip_fac", 0.98)
    dE_rel = job.get("dE_rel", 0.01)
    stop_frac = job.get("stop_frac", 0.10)
    peak_only = job.get("peak_only", False)

    mask = np.zeros((N, N), bool) if geom is None else rasterize(geom, N)
    pf = _patch_fast_pf(PhaseFieldRVE(mask, Em=1.0, Ei=10.0, nu=0.3, Gm=1.0, Gi=3.0,
                                      ell=ell, kres=kres, strip_x=strip_x, strip_w=strip_w, strip_fac=strip_fac))
    max_steps = int(round(6.5 / dE_rel)) + 60
    res, hist, d = pf.run(dE_rel=dE_rel, max_steps=max_steps, max_stag=85, stop_frac=stop_frac)

    if peak_only:
        cpath_eff = cpath_true = x_mean = np.nan
        wrap_y = wrap_x = False
        d127_bits = []
    else:
        Gc_eff = pf.Gc
        Gc_true = np.where(mask, 3.0, 1.0)
        allowed = d >= 0.90
        cpath_eff = min_path(Gc_eff, allowed, offs=HALF_OFFS)
        cpath_true = min_path(Gc_true, allowed, offs=HALF_OFFS)
        wrap_y, wrap_x = _check_double_winding(allowed)
        if allowed.any():
            x_idx = np.where(allowed)[0]
            ang = 2.0 * np.pi * (x_idx + 0.5) / N
            x_mean = float((np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2.0 * np.pi)) % 1.0)
        else:
            x_mean = np.nan
        d127_bits = np.packbits((_downsample_d_to_127(d) >= 0.90).ravel()).tolist()

    f, e11_m, e22_m, e12_m, Jgap_m, Jgap_i, jr_rel = _compute_elastic_and_jr(mask, ell=ell)
    return {
        "tag": job["tag"],
        "id": job["id"],
        "N": N,
        "ell": ell,
        "kres": kres,
        "strip_x": strip_x,
        "strip_fac": strip_fac,
        "dE_rel": dE_rel,
        "f": f,
        "e11_m": e11_m,
        "e22_m": e22_m,
        "e12_m": e12_m,
        "Jgap_m": Jgap_m,
        "Jgap_i": Jgap_i,
        "sigma_peak": float(res["sigma_peak"]),
        "eps_peak": float(res["eps_peak"]),
        "e0": float(res["e0"]),
        "eps_peak_over_e0": float(res["eps_peak"] / res["e0"]),
        "Gamma_diss": float(res["Gamma"]),
        "cpath_eff": float(cpath_eff) if np.isfinite(cpath_eff) else np.nan,
        "cpath_true": float(cpath_true) if np.isfinite(cpath_true) else np.nan,
        "wrap_y": wrap_y,
        "wrap_x": wrap_x,
        "crack_x1_mean": x_mean,
        "n_steps": int(res["n_steps"]),
        "stag_max": int(res["stag_max"]),
        "separated": bool(res["separated"]),
        "wall_s": float(time.perf_counter() - t0),
        "jr_rel": jr_rel,
        "d127_mask90": d127_bits,
    }


def _load_cached_n127(ids, geoms):
    """Load exact baseline N=127 results directly from pf_results.csv + pf_fields.npz + pf_hom.json!"""
    pfr = pd.read_csv(CAMP / "pf_results.csv").set_index("id")
    D_all = np.load(CAMP / "pf_fields.npz")["d"]
    hom = json.loads((CAMP / "pf_hom.json").read_text(encoding="utf-8"))
    out = []
    # Hom N=127
    d_hom = np.zeros((127, 127))
    xh = (np.arange(127) + 0.5) / 127.0
    d_hom[np.abs((xh - 0.95 + 0.5) % 1.0 - 0.5) < 1.0 / 127.0 + 1e-12, :] = 1.0
    out.append({
        "tag": "hom_N127", "id": -1, "N": 127, "ell": 0.025, "kres": 1e-3, "strip_x": 0.95, "strip_fac": 0.98, "dE_rel": 0.01,
        "f": 0.0, "e11_m": 1.0, "e22_m": 0.0, "e12_m": 0.0, "Jgap_m": 0.0, "Jgap_i": 0.0,
        "sigma_peak": float(hom["sigma_peak"]), "eps_peak": float(hom["eps_peak"]), "e0": float(hom["e0"]),
        "eps_peak_over_e0": 1.0, "Gamma_diss": float(hom["Gamma"]), "cpath_eff": 0.98, "cpath_true": 1.0,
        "wrap_y": True, "wrap_x": False, "crack_x1_mean": 0.95, "n_steps": int(hom["n_steps"]),
        "stag_max": int(hom["stag_max"]), "separated": True, "wall_s": 0.0, "jr_rel": {str(k): 0.0 for k in (0, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4)},
        "d127_mask90": np.packbits((d_hom >= 0.90).ravel()).tolist(),
    })
    for cid in ids:
        mask = rasterize(geoms[cid], 127)
        d = D_all[cid].astype(float)
        Gc_true = np.where(mask, 3.0, 1.0)
        xc = (np.arange(127) + 0.5) / 127.0
        strip = (np.abs((xc - 0.95 + 0.5) % 1.0 - 0.5) < 1.0 / 127.0 + 1e-12)[:, None] * np.ones((1, 127), bool)
        Gc_eff = np.where(strip, 0.98 * Gc_true, Gc_true)
        allowed = d >= 0.90
        cpath_eff = float(min_path(Gc_eff, allowed, offs=HALF_OFFS))
        cpath_true = float(min_path(Gc_true, allowed, offs=HALF_OFFS))
        wrap_y, wrap_x = _check_double_winding(allowed)
        x_idx = np.where(allowed)[0]
        ang = 2.0 * np.pi * (x_idx + 0.5) / 127.0
        x_mean = float((np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2.0 * np.pi)) % 1.0)
        f, e11_m, e22_m, e12_m, Jgap_m, Jgap_i, jr_rel = _compute_elastic_and_jr(mask, ell=0.025)
        rw = pfr.loc[cid]
        out.append({
            "tag": "res_N127", "id": cid, "N": 127, "ell": 0.025, "kres": 1e-3, "strip_x": 0.95, "strip_fac": 0.98, "dE_rel": 0.01,
            "f": f, "e11_m": e11_m, "e22_m": e22_m, "e12_m": e12_m, "Jgap_m": Jgap_m, "Jgap_i": Jgap_i,
            "sigma_peak": float(rw["sigma_peak"]), "eps_peak": float(rw["eps_peak"]), "e0": float(rw["e0"]),
            "eps_peak_over_e0": float(rw["eps_peak"] / rw["e0"]), "Gamma_diss": float(rw["Gamma"]),
            "cpath_eff": cpath_eff, "cpath_true": cpath_true, "wrap_y": wrap_y, "wrap_x": wrap_x,
            "crack_x1_mean": x_mean, "n_steps": int(rw["n_steps"]), "stag_max": int(rw["stag_max"]),
            "separated": True, "wall_s": float(rw["time_s"]), "jr_rel": jr_rel,
            "d127_mask90": np.packbits(allowed.ravel()).tolist(),
        })
    return out


def _load_cached_n255(geoms):
    """Load the 20 cells + hom already solved at N=255 in campaign/pf_res/*.npy + pf_resolution_255*.csv!"""
    r255a = pd.read_csv(CAMP / "pf_resolution_255.csv")
    r255b = pd.read_csv(CAMP / "pf_resolution_255_b.csv")
    r255 = pd.concat([r255a, r255b], ignore_index=True).drop_duplicates(subset=["key"]).set_index("key")
    out = []
    d_hom = np.load(CAMP / "pf_res" / "hom_d.npy")
    rh = r255.loc["hom"]
    out.append({
        "tag": "hom_N255", "id": -1, "N": 255, "ell": 0.025, "kres": 1e-3, "strip_x": 0.95, "strip_fac": 0.98, "dE_rel": 0.01,
        "f": 0.0, "e11_m": 1.0, "e22_m": 0.0, "e12_m": 0.0, "Jgap_m": 0.0, "Jgap_i": 0.0,
        "sigma_peak": float(rh["sigma_peak"]), "eps_peak": float(rh["eps_peak"]), "e0": float(rh["e0"]),
        "eps_peak_over_e0": 1.0, "Gamma_diss": float(rh["Gamma"]), "cpath_eff": 0.98, "cpath_true": 1.0,
        "wrap_y": True, "wrap_x": False, "crack_x1_mean": 0.95, "n_steps": int(rh["n_steps"]),
        "stag_max": int(rh["stag_max"]), "separated": True, "wall_s": float(rh["time_s"]),
        "jr_rel": {}, "d127_mask90": np.packbits((_downsample_d_to_127(d_hom) >= 0.90).ravel()).tolist(),
    })
    cached_ids = []
    for key in r255.index:
        if not key.startswith("rve_"):
            continue
        cid = int(key.replace("rve_", ""))
        dpath = CAMP / "pf_res" / f"rve_{cid:03d}_d.npy"
        if not dpath.exists():
            continue
        cached_ids.append(cid)
        d = np.load(dpath).astype(float)
        mask = rasterize(geoms[cid], 255)
        Gc_true = np.where(mask, 3.0, 1.0)
        xc = (np.arange(255) + 0.5) / 255.0
        strip = (np.abs((xc - 0.95 + 0.5) % 1.0 - 0.5) < 1.0 / 127.0 + 1e-12)[:, None] * np.ones((1, 255), bool)
        Gc_eff = np.where(strip, 0.98 * Gc_true, Gc_true)
        allowed = d >= 0.90
        cpath_eff = float(min_path(Gc_eff, allowed, offs=HALF_OFFS))
        cpath_true = float(min_path(Gc_true, allowed, offs=HALF_OFFS))
        f, e11_m, e22_m, e12_m, Jgap_m, Jgap_i, jr_rel = _compute_elastic_and_jr(mask, ell=0.025)
        rw = r255.loc[key]
        out.append({
            "tag": "res_N255", "id": cid, "N": 255, "ell": 0.025, "kres": 1e-3, "strip_x": 0.95, "strip_fac": 0.98, "dE_rel": 0.01,
            "f": f, "e11_m": e11_m, "e22_m": e22_m, "e12_m": e12_m, "Jgap_m": Jgap_m, "Jgap_i": Jgap_i,
            "sigma_peak": float(rw["sigma_peak"]), "eps_peak": float(rw["eps_peak"]), "e0": float(rw["e0"]),
            "eps_peak_over_e0": float(rw["eps_peak"] / rw["e0"]), "Gamma_diss": float(rw["Gamma"]),
            "cpath_eff": cpath_eff, "cpath_true": cpath_true, "wrap_y": True, "wrap_x": False,
            "crack_x1_mean": np.nan, "n_steps": int(rw["n_steps"]), "stag_max": int(rw["stag_max"]),
            "separated": True, "wall_s": float(rw["time_s"]), "jr_rel": jr_rel,
            "d127_mask90": np.packbits((_downsample_d_to_127(d) >= 0.90).ravel()).tolist(),
        })
    return out, sorted(cached_ids)


def run_stage(stage_file, jobs, n_workers=16, desc=""):
    if stage_file.exists():
        print(f"Loaded checkpoint {stage_file.name}", flush=True)
        return json.loads(stage_file.read_text(encoding="utf-8"))
    if len(jobs) == 0:
        stage_file.write_text("[]", encoding="utf-8")
        return []
    print(f"Running {len(jobs)} jobs for [{desc}] on {n_workers} workers...", flush=True)
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_worker_pf_job, jb) for jb in jobs]
        done = 0
        for fut in as_completed(futs):
            out.append(fut.result())
            done += 1
            if done % max(1, len(jobs) // 6) == 0 or done == len(jobs):
                print(f"  [{desc}] {done}/{len(jobs)} done ({time.time() - t0:.1f} s)", flush=True)
    stage_file.write_text(json.dumps(out), encoding="utf-8")
    return out


def unpack_jaccard(bits_a, bits_b):
    a = np.unpackbits(np.array(bits_a, dtype=np.uint8))[: 127 * 127].astype(bool)
    b = np.unpackbits(np.array(bits_b, dtype=np.uint8))[: 127 * 127].astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 1.0


def main():
    geoms = json.loads((HERE / "geoms_216.json").read_text(encoding="utf-8"))
    meta = json.loads((HERE / "subsets_meta.json").read_text(encoding="utf-8"))

    cached_255_rows, cached_255_ids = _load_cached_n255(geoms)
    # 24-cell resolution set S1_res: 20 cells already in pf_res + 4 additional highest-curvature cells [178, 105, 135, 130]!
    extra_curv4 = [178, 105, 135, 130]
    S1_res = sorted(set(cached_255_ids + extra_curv4))  # 24 cells!
    top6_curv_tortuous = [178, 105, 135, 130, 137, 207]  # 6 highest-curvature / most tortuous paths
    # 14 key cells at N=375 (5-smooth odd grid 3*5^3, h/ell=0.1067):
    S1_375 = sorted(set(top6_curv_tortuous + [49, 73, 54, 59, 96, 187, 13, 16]))  # 14 cells!

    S_strip = meta["S_strip_24"]  # 24 multi-inclusion cells
    S_reg = sorted(set(top6_curv_tortuous + [49, 73, 54, 59, 96, 187, 13, 16, 57, 157, 167, 177]))  # 18 key cells
    S_ell = meta["S_ell_45"]  # 45 stratified multi-inclusion cells (3 per nominal cell x 15 nominal cells)

    all_n127_needed = sorted(set(S1_res + S_strip + S_reg))
    print(f"Loading {len(all_n127_needed)} cached N=127 baseline cells and {len(cached_255_ids)} cached N=255 cells...", flush=True)
    cached_127_rows = _load_cached_n127(all_n127_needed, geoms)

    # Stage 1: Weak-strip removal & shifts (72 jobs at N=127)
    jobs_s1 = []
    for cid in S_strip:
        jobs_s1.append({"tag": "strip_none", "id": cid, "geom": geoms[cid], "N": 127, "strip_fac": 1.0})
        jobs_s1.append({"tag": "strip_x025", "id": cid, "geom": geoms[cid], "N": 127, "strip_x": 0.25, "strip_fac": 0.98})
        jobs_s1.append({"tag": "strip_x050", "id": cid, "geom": geoms[cid], "N": 127, "strip_x": 0.50, "strip_fac": 0.98})
    res_s1 = run_stage(HERE / "ckpt_stage1_strip.json", jobs_s1, n_workers=16, desc="Stage1_WeakStrip_72")

    # Stage 2: Residual stiffness kr in {1e-4, 1e-2} & load step dE in {0.005, 0.0025} on 18 key cells
    jobs_s2 = []
    for kr in (1e-4, 1e-2):
        jobs_s2.append({"tag": f"hom_kr{kr}", "id": -1, "geom": None, "N": 127, "kres": kr})
        for cid in S_reg:
            jobs_s2.append({"tag": f"kr_{kr}", "id": cid, "geom": geoms[cid], "N": 127, "kres": kr})
    for dE in (0.005, 0.0025):
        jobs_s2.append({"tag": f"hom_dE{dE}", "id": -1, "geom": None, "N": 127, "dE_rel": dE})
        for cid in S_reg:
            jobs_s2.append({"tag": f"dE_{dE}", "id": cid, "geom": geoms[cid], "N": 127, "dE_rel": dE})
    res_s2 = run_stage(HERE / "ckpt_stage2_kr_dE.json", jobs_s2, n_workers=16, desc="Stage2_kres_and_loadstep")

    # Stage 3: Grid convergence N=255 (only the 4 uncached top-curvature cells!) & N=375 (14 key cells + hom)
    jobs_s3 = [{"tag": "hom_N375", "id": -1, "geom": None, "N": 375}]
    for cid in extra_curv4:
        jobs_s3.append({"tag": "res_N255", "id": cid, "geom": geoms[cid], "N": 255})
    for cid in S1_375:
        jobs_s3.append({"tag": "res_N375", "id": cid, "geom": geoms[cid], "N": 375})
    res_s3 = run_stage(HERE / "ckpt_stage3_res255_375.json", jobs_s3, n_workers=16, desc="Stage3_Resolution_255_375")

    # Stage 4: Process-zone scaling across 4 values of ell/L in {0.0175, 0.025, 0.035, 0.050} on 45 multi-inclusion cells
    # Using 5-smooth odd grids N in {243, 189, 135, 125} (h/ell in [0.16, 0.235]) and stop_frac=0.45 (post-peak strength exact!)
    ell_grid_map = [(0.0175, 243), (0.025, 189), (0.035, 135), (0.050, 125)]
    jobs_s4 = []
    for ell, Ng in ell_grid_map:
        jobs_s4.append({"tag": f"hom_ell_{ell}", "id": -1, "geom": None, "N": Ng, "ell": ell, "stop_frac": 0.45, "peak_only": True})
        for cid in S_ell:
            jobs_s4.append({"tag": f"ell_{ell}", "id": cid, "geom": geoms[cid], "N": Ng, "ell": ell, "stop_frac": 0.45, "peak_only": True})
    res_s4 = run_stage(HERE / "ckpt_stage4_ell_scaling.json", jobs_s4, n_workers=16, desc="Stage4_EllScaling_4levels")

    # ------------------------------------------------------------------
    # Postprocess all stages into final CSVs and pf_campaigns_summary.json
    # ------------------------------------------------------------------
    Xmeta = pd.read_csv(CAMP / "pf_descriptors.csv")[["id", "family", "f_nom", "n", "cell"]].set_index("id")
    by_key = {(r["tag"], r["id"]): r for r in (cached_127_rows + cached_255_rows + res_s1 + res_s2 + res_s3)}

    hom_sig = {127: by_key[("hom_N127", -1)]["sigma_peak"],
               255: by_key[("hom_N255", -1)]["sigma_peak"],
               375: by_key[("hom_N375", -1)]["sigma_peak"]}
    hom_cp = {127: by_key[("hom_N127", -1)]["cpath_eff"],
              255: by_key[("hom_N255", -1)]["cpath_eff"],
              375: by_key[("hom_N375", -1)]["cpath_eff"]}

    res_rows = []
    for cid in S1_res:
        r127 = by_key[("res_N127", cid)]
        r255 = by_key[("res_N255", cid)]
        rs127 = float(np.log(r127["sigma_peak"] / hom_sig[127]))
        rs255 = float(np.log(r255["sigma_peak"] / hom_sig[255]))
        rp127 = float(np.log(r127["cpath_eff"] / hom_cp[127]))
        rp255 = float(np.log(r255["cpath_eff"] / hom_cp[255]))
        has375 = ("res_N375", cid) in by_key
        if has375:
            r375 = by_key[("res_N375", cid)]
            rs375 = float(np.log(r375["sigma_peak"] / hom_sig[375]))
            rp375 = float(np.log(r375["cpath_eff"] / hom_cp[375]))
            drs_127_381 = abs(rs375 - rs127)
            drs_255_381 = abs(rs375 - rs255)
            drp_127_381 = abs(rp375 - rp127)
            drp_255_381 = abs(rp375 - rp255)
            j0_381 = float(r375["jr_rel"]["0"])
            j15_381 = float(r375["jr_rel"]["1.5"])
            jac_127_381 = unpack_jaccard(r127["d127_mask90"], r375["d127_mask90"])
            jac_255_381 = unpack_jaccard(r255["d127_mask90"], r375["d127_mask90"])
        else:
            rs375 = rp375 = drs_127_381 = drs_255_381 = drp_127_381 = drp_255_381 = j0_381 = j15_381 = jac_127_381 = jac_255_381 = np.nan

        res_rows.append({
            "id": cid,
            "family": Xmeta.loc[cid, "family"],
            "f_nom": float(Xmeta.loc[cid, "f_nom"]),
            "n": int(Xmeta.loc[cid, "n"]),
            "is_top6_curv": cid in top6_curv_tortuous,
            "has_381": has375,
            "R_sigma_127": rs127,
            "R_sigma_255": rs255,
            "R_sigma_381": rs375,
            "abs_dRs_127_255": abs(rs255 - rs127),
            "abs_dRs_127_381": drs_127_381,
            "abs_dRs_255_381": drs_255_381,
            "R_path_127": rp127,
            "R_path_255": rp255,
            "R_path_381": rp375,
            "abs_dRp_127_255": abs(rp255 - rp127),
            "abs_dRp_127_381": drp_127_381,
            "abs_dRp_255_381": drp_255_381,
            "J0_127": float(r127["jr_rel"]["0"]),
            "J0_255": float(r255["jr_rel"]["0"]),
            "J0_381": j0_381,
            "J15_127": float(r127["jr_rel"]["1.5"]),
            "J15_255": float(r255["jr_rel"]["1.5"]),
            "J15_381": j15_381,
            "jaccard_127_255": unpack_jaccard(r127["d127_mask90"], r255["d127_mask90"]),
            "jaccard_127_381": jac_127_381,
            "jaccard_255_381": jac_255_381,
        })
    df_res = pd.DataFrame(res_rows)
    df_res.to_csv(HERE / "resolution_127_255_381.csv", index=False)

    # kr & dE summary
    hom_kr = {1e-4: by_key[("hom_kr0.0001", -1)], 1e-3: by_key[("hom_N127", -1)], 1e-2: by_key[("hom_kr0.01", -1)]}
    hom_dE = {0.01: by_key[("hom_N127", -1)], 0.005: by_key[("hom_dE0.005", -1)], 0.0025: by_key[("hom_dE0.0025", -1)]}
    kr_dE_summary = {
        "n_cells": len(S_reg),
        "homogeneous_cell": {
            "analytic_AT1_strip098_no_kres": float(np.sqrt(3.0 * 0.98 * (lame(1.0, 0.3)[0] + 2 * lame(1.0, 0.3)[1]) / (8.0 * 0.025))),
            "sigma_peak_by_kres": {str(k): hom_kr[k]["sigma_peak"] for k in (1e-4, 1e-3, 1e-2)},
            "Gamma_diss_by_kres": {str(k): hom_kr[k]["Gamma_diss"] for k in (1e-4, 1e-3, 1e-2)},
        },
        "S_reg_kres_vs_1e3": {},
        "S_reg_dE_vs_0.01": {},
    }
    for kr in (1e-4, 1e-2):
        drs, drp, dgam = [], [], []
        for cid in S_reg:
            r0 = by_key[("res_N127", cid)]
            rk = by_key[(f"kr_{kr}", cid)]
            rs0 = np.log(r0["sigma_peak"] / hom_kr[1e-3]["sigma_peak"])
            rsk = np.log(rk["sigma_peak"] / hom_kr[kr]["sigma_peak"])
            rp0 = np.log(r0["cpath_eff"] / hom_kr[1e-3]["cpath_eff"])
            rpk = np.log(rk["cpath_eff"] / hom_kr[kr]["cpath_eff"])
            drs.append(abs(rsk - rs0))
            if np.isfinite(rp0) and np.isfinite(rpk):
                drp.append(abs(rpk - rp0))
            dgam.append(rk["Gamma_diss"] - r0["Gamma_diss"])
        kr_dE_summary["S_reg_kres_vs_1e3"][str(kr)] = {
            "mean_abs_dR_sigma": float(np.mean(drs)),
            "max_abs_dR_sigma": float(np.max(drs)),
            "mean_abs_dR_path": float(np.mean(drp)),
            "max_abs_dR_path": float(np.max(drp)),
            "mean_dGamma_diss": float(np.mean(dgam)),
        }
    for dE in (0.005, 0.0025):
        drs, drp = [], []
        for cid in S_reg:
            r0 = by_key[("res_N127", cid)]
            rd = by_key[(f"dE_{dE}", cid)]
            rs0 = np.log(r0["sigma_peak"] / hom_dE[0.01]["sigma_peak"])
            rsd = np.log(rd["sigma_peak"] / hom_dE[dE]["sigma_peak"])
            rp0 = np.log(r0["cpath_eff"] / hom_dE[0.01]["cpath_eff"])
            rpd = np.log(rd["cpath_eff"] / hom_dE[dE]["cpath_eff"])
            drs.append(abs(rsd - rs0))
            if np.isfinite(rp0) and np.isfinite(rpd):
                drp.append(abs(rpd - rp0))
        kr_dE_summary["S_reg_dE_vs_0.01"][str(dE)] = {
            "mean_abs_dR_sigma": float(np.mean(drs)),
            "max_abs_dR_sigma": float(np.max(drs)),
            "mean_abs_dR_path": float(np.mean(drp)),
            "max_abs_dR_path": float(np.max(drp)),
        }

    # Weak strip summary
    strip_rows = []
    for cid in S_strip:
        r_base = by_key[("res_N127", cid)]
        r_none = by_key[("strip_none", cid)]
        r_025 = by_key[("strip_x025", cid)]
        r_050 = by_key[("strip_x050", cid)]
        strip_rows.append({
            "id": cid,
            "family": Xmeta.loc[cid, "family"],
            "f_nom": float(Xmeta.loc[cid, "f_nom"]),
            "n": int(Xmeta.loc[cid, "n"]),
            "sig_peak_base095": r_base["sigma_peak"],
            "sig_peak_nostrip": r_none["sigma_peak"],
            "sig_peak_x025": r_025["sigma_peak"],
            "sig_peak_x050": r_050["sigma_peak"],
            "max_rel_dsig_peak": float(np.max(np.abs([r_none["sigma_peak"], r_025["sigma_peak"], r_050["sigma_peak"]] - np.array(r_base["sigma_peak"]))) / r_base["sigma_peak"]),
            "ln_cpath_true_base095": float(np.log(r_base["cpath_true"])),
            "ln_cpath_true_nostrip": float(np.log(r_none["cpath_true"])),
            "ln_cpath_true_x025": float(np.log(r_025["cpath_true"])),
            "ln_cpath_true_x050": float(np.log(r_050["cpath_true"])),
            "max_abs_dln_cpath_true": float(np.max(np.abs(np.log([r_none["cpath_true"], r_025["cpath_true"], r_050["cpath_true"]]) - np.log(r_base["cpath_true"])))),
            "R_path_eff_base095": float(np.log(r_base["cpath_eff"] / 0.98)),
            "R_path_eff_nostrip": float(np.log(r_none["cpath_eff"] / 1.00)),
            "x1_base095": r_base["crack_x1_mean"],
            "x1_nostrip": r_none["crack_x1_mean"],
            "x1_x025": r_025["crack_x1_mean"],
            "x1_x050": r_050["crack_x1_mean"],
            "jaccard_base_vs_nostrip": unpack_jaccard(r_base["d127_mask90"], r_none["d127_mask90"]),
            "double_winding_any": any(rr["wrap_x"] for rr in (r_base, r_none, r_025, r_050)),
        })
    df_strip = pd.DataFrame(strip_rows)
    df_strip.to_csv(HERE / "weak_strip_study_24.csv", index=False)

    # Ell scaling summary
    by_s4 = {(r["tag"], r["id"]): r for r in res_s4}
    radii_rel = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0]
    ell_scaling = {}
    rng = np.random.default_rng(20261202)
    for ell, Ng in ell_grid_map:
        hom = by_s4[(f"hom_ell_{ell}", -1)]
        rows_e = []
        for cid in S_ell:
            rc = by_s4[(f"ell_{ell}", cid)]
            row = {
                "id": cid,
                "cell": Xmeta.loc[cid, "cell"],
                "f": rc["f"],
                "e11_m": rc["e11_m"],
                "e22_m": rc["e22_m"],
                "e12_m": rc["e12_m"],
                "Jgap_m": rc["Jgap_m"],
                "Jgap_i": rc["Jgap_i"],
                "R_sigma": float(np.log(rc["sigma_peak"] / hom["sigma_peak"])),
                "eps_peak_over_e0": rc["eps_peak_over_e0"],
            }
            for a in radii_rel:
                row[f"J_{a:g}"] = rc["jr_rel"][f"{a:g}"]
            rows_e.append(row)
        dfe = pd.DataFrame(rows_e)
        E1 = ["f", "e11_m", "e22_m", "e12_m", "Jgap_m", "Jgap_i"]
        y_e = dfe["R_sigma"].values
        g_e = dfe["cell"].values
        folds = [np.flatnonzero(g_e == u) for u in np.unique(g_e)]

        def curve_loco(base_cols):
            crv = {}
            for a in radii_rel:
                Xmat = dfe[base_cols + [f"J_{a:g}"]].values
                pr = np.zeros(len(y_e))
                for fo in folds:
                    tr = np.setdiff1d(np.arange(len(y_e)), fo)
                    mu, sd = Xmat[tr].mean(0), np.where(Xmat[tr].std(0) > 1e-12, Xmat[tr].std(0), 1.0)
                    Atr = np.column_stack([np.ones(len(tr)), (Xmat[tr] - mu) / sd])
                    Afo = np.column_stack([np.ones(len(fo)), (Xmat[fo] - mu) / sd])
                    c = np.linalg.solve(Atr.T @ Atr + 1e-3 * np.eye(Atr.shape[1]), Atr.T @ y_e[tr])
                    pr[fo] = Afo @ c
                crv[f"{a:g}"] = float(1.0 - np.sum((y_e - pr) ** 2) / np.sum((y_e - y_e.mean()) ** 2))
            return crv

        crv_E1 = curve_loco(E1)
        crv_f = curve_loco(["f"])
        ropt_E1 = float(max(radii_rel, key=lambda a: crv_E1[f"{a:g}"]))
        ropt_f = float(max(radii_rel, key=lambda a: crv_f[f"{a:g}"]))

        ucells = np.unique(g_e)
        b_ropt_E1, b_ropt_f = [], []
        for _ in range(300):
            picked = rng.choice(ucells, size=len(ucells), replace=True)
            idx_boot = np.concatenate([np.flatnonzero(g_e == uc) for uc in picked])
            g_boot = np.repeat(np.arange(len(picked)), 3)
            yb = y_e[idx_boot]
            if np.ptp(yb) < 1e-9:
                continue
            best_a1, best_s1 = 0.0, -1e9
            best_af, best_sf = 0.0, -1e9
            for a in radii_rel:
                for bcols, is_e1 in [(E1, True), (["f"], False)]:
                    Xb = dfe[bcols + [f"J_{a:g}"]].values[idx_boot]
                    prb = np.zeros(len(yb))
                    valid_m = np.ones(len(yb), bool)
                    for kcl, uc in enumerate(picked):
                        fo = np.flatnonzero(g_boot == kcl)
                        tr = np.flatnonzero(g_e[idx_boot] != uc)
                        if len(tr) < 10:
                            valid_m[fo] = False
                            continue
                        mu, sd = Xb[tr].mean(0), np.where(Xb[tr].std(0) > 1e-12, Xb[tr].std(0), 1.0)
                        Atr = np.column_stack([np.ones(len(tr)), (Xb[tr] - mu) / sd])
                        Afo = np.column_stack([np.ones(len(fo)), (Xb[fo] - mu) / sd])
                        c = np.linalg.solve(Atr.T @ Atr + 1e-3 * np.eye(Atr.shape[1]), Atr.T @ yb[tr])
                        prb[fo] = Afo @ c
                    if valid_m.sum() > 10:
                        sc = 1.0 - np.sum((yb[valid_m] - prb[valid_m]) ** 2) / np.sum((yb[valid_m] - yb[valid_m].mean()) ** 2)
                        if is_e1 and sc > best_s1:
                            best_s1, best_a1 = sc, a
                        elif (not is_e1) and sc > best_sf:
                            best_sf, best_af = sc, a
            b_ropt_E1.append(best_a1)
            b_ropt_f.append(best_af)

        ell_scaling[str(ell)] = {
            "ell_over_L": ell,
            "N_grid": Ng,
            "h_over_ell": float(1.0 / (Ng * ell)),
            "mean_eps_peak_over_e0": float(dfe["eps_peak_over_e0"].mean()),
            "E1_plus_Jr": {
                "r_opt_over_ell": ropt_E1,
                "r_opt_over_L": float(ropt_E1 * ell),
                "r_opt_over_ell_ci90": np.quantile(b_ropt_E1, [0.05, 0.95]).tolist(),
                "max_R2_LOCO": crv_E1[f"{ropt_E1:g}"],
                "R2_at_1.5ell": crv_E1["1.5"],
                "R2_at_2.0ell": crv_E1["2"],
                "curve": crv_E1,
            },
            "f_plus_Jr": {
                "r_opt_over_ell": ropt_f,
                "r_opt_over_L": float(ropt_f * ell),
                "r_opt_over_ell_ci90": np.quantile(b_ropt_f, [0.05, 0.95]).tolist(),
                "max_R2_LOCO": crv_f[f"{ropt_f:g}"],
                "curve": crv_f,
            },
        }

    df375 = df_res[df_res["has_381"]].copy()
    inc375 = df375["family"] != "laminate"
    curv375 = df375["is_top6_curv"]
    summary_all = {
        "resolution_summary": {
            "fine_grid_N": 375,
            "fine_grid_h_over_ell": float(1.0 / (375 * 0.025)),
            "n_cells_255": int(len(df_res)),
            "n_cells_375": int(len(df375)),
            "all_127_vs_255": {
                "max_abs_dRs": float(df_res["abs_dRs_127_255"].max()),
                "mean_abs_dRs": float(df_res["abs_dRs_127_255"].mean()),
                "max_abs_dRp": float(df_res["abs_dRp_127_255"].max()),
                "median_jaccard_127_255": float(df_res["jaccard_127_255"].median()),
            },
            "subset14_with_375": {
                "max_abs_dRs_127_375": float(df375["abs_dRs_127_381"].max()),
                "mean_abs_dRs_127_375": float(df375["abs_dRs_127_381"].mean()),
                "max_abs_dRs_255_375": float(df375["abs_dRs_255_381"].max()),
                "mean_abs_dRs_255_375": float(df375["abs_dRs_255_381"].mean()),
                "max_abs_dRp_127_375": float(df375["abs_dRp_127_381"].max()),
                "max_abs_dRp_255_375": float(df375["abs_dRp_255_381"].max()),
                "spearman_Rs_127_375_inclusions": float(spearmanr(df375.loc[inc375, "R_sigma_127"], df375.loc[inc375, "R_sigma_381"]).statistic),
                "spearman_Rp_127_375_inclusions": float(spearmanr(df375.loc[inc375, "R_path_127"], df375.loc[inc375, "R_path_381"]).statistic),
                "median_jaccard_255_375": float(df375["jaccard_255_381"].median()),
            },
            "top6_highest_curvature": {
                "max_abs_dRs_255_375": float(df375.loc[curv375, "abs_dRs_255_381"].max()),
                "max_abs_dRp_127_375": float(df375.loc[curv375, "abs_dRp_127_381"].max()),
                "max_abs_dRp_255_375": float(df375.loc[curv375, "abs_dRp_255_381"].max()),
                "median_jaccard_255_375": float(df375.loc[curv375, "jaccard_255_381"].median()),
            },
            "strength_counterexample_49_73": {
                "dRs_127": float(df375.loc[df375.id == 49, "R_sigma_127"].values[0] - df375.loc[df375.id == 73, "R_sigma_127"].values[0]),
                "dRs_255": float(df375.loc[df375.id == 49, "R_sigma_255"].values[0] - df375.loc[df375.id == 73, "R_sigma_255"].values[0]),
                "dRs_375": float(df375.loc[df375.id == 49, "R_sigma_381"].values[0] - df375.loc[df375.id == 73, "R_sigma_381"].values[0]),
            },
        },
        "kres_and_loadstep_summary": kr_dE_summary,
        "weak_strip_summary_24_multi_inc": {
            "max_rel_diff_sigma_peak_across_strips": float(df_strip["max_rel_dsig_peak"].max()),
            "median_rel_diff_sigma_peak_across_strips": float(df_strip["max_rel_dsig_peak"].median()),
            "max_abs_diff_ln_cpath_true_across_strips": float(df_strip["max_abs_dln_cpath_true"].max()),
            "median_abs_diff_ln_cpath_true_across_strips": float(df_strip["max_abs_dln_cpath_true"].median()),
            "median_jaccard_base_vs_nostrip": float(df_strip["jaccard_base_vs_nostrip"].median()),
            "n_cells_crack_shifted_more_than_0.05L": int((np.abs(((df_strip["x1_base095"] - df_strip["x1_nostrip"] + 0.5) % 1.0) - 0.5) > 0.05).sum()),
            "n_double_winding": int(df_strip["double_winding_any"].sum()),
        },
        "ell_scaling_4levels_45cells": ell_scaling,
    }
    (HERE / "pf_campaigns_summary.json").write_text(json.dumps(summary_all, indent=2), encoding="utf-8")
    print("Block 2 summary saved to pf_campaigns_summary.json!", flush=True)


if __name__ == "__main__":
    main()
