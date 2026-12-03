#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Block 1 — Complete Statistical, Comparator, Laminate, Jackknife, Nonlinear-Surrogate,
Conditional-Test Sensitivity, 200-Rep Power, and Complexity/Timing Reanalyses
for Revision of IJSS-D-26-02552.

Runs directly on the exact submitted campaign data in `campaign/` without modifying
any original file, writing all outputs into `campaign/rev_ijss/`.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import json
import time
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, cdist, squareform
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
sys.path.insert(0, str(CAMP))
sys.path.insert(0, str(HERE))

from fft_rve import FFTElastic2D, lame, rasterize, gen_inclusions, analyze_state, interface_density
from pf_fft import PhaseFieldRVE
from descr_tools import (ligament, ligament_amp, min_path, HALF_OFFS, HALF_OFFS8,
                         surrogate_cv, standardize)
from campaign_run import gen_laminate_rows
from v09_stats import zscore, pair_index, omega_sel, holm


# ============================================================================
# 0. Reconstruct and cache exact 216 analytical geometries
# ============================================================================
def build_or_load_geoms():
    gpath = HERE / "geoms_216.json"
    if gpath.exists():
        return json.loads(gpath.read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261008)
    geoms = []
    for nrow in (16, 24, 32, 40, 48, 64):
        for orient in ("h", "v"):
            for nl in (1, 2, 4):
                g = gen_laminate_rows(nrow, nl, orient, Ngrid=127)
                g["layers"] = [(float(a), float(t)) for a, t in g["layers"]]
                geoms.append(g)
    for fam, ar, ns in (("disks", 1.0, (1, 4, 9, 16)), ("ellipses", 3.0, (4, 9))):
        for f in (0.1, 0.2, 0.3):
            for n in ns:
                for _r in range(10):
                    g = gen_inclusions(f, n, rng, ar=ar)
                    g["objs"] = [[float(v) for v in obj] for obj in g["objs"]]
                    geoms.append(g)
    M = np.load(CAMP / "fields.npz")["mask"]
    assert all(np.array_equal(rasterize(geoms[i], 127), M[i]) for i in range(len(M)))
    gpath.write_text(json.dumps(geoms, indent=1), encoding="utf-8")
    return geoms


# ============================================================================
# 1. Nominal families and effective configurations (R1.6) & Fig. 9 check (R2.F4)
# ============================================================================
def run_r1_6_and_r2_f4():
    X = pd.read_csv(CAMP / "pf_descriptors.csv").sort_values("id").reset_index(drop=True)
    D = pd.read_csv(CAMP / "v09_strength_decomp.csv").sort_values("id").reset_index(drop=True)
    BA = pd.read_csv(CAMP / "blind" / "blind_elastic.csv") if (CAMP / "blind" / "blind_elastic.csv").exists() else None
    BP = pd.read_csv(CAMP / "blind" / "blind_pf.csv")
    TC = pd.read_csv(CAMP / "tcd_frozen" / "tcd_pf.csv")

    inc180 = X.family != "laminate"
    inc150 = (X.family != "laminate") & (X.n > 1)

    r_180 = float(np.corrcoef(X.lnVeff[inc180], D.lnGamma[inc180])[0, 1])
    r_150 = float(np.corrcoef(X.lnVeff[inc150], D.lnGamma[inc150])[0, 1])
    by_f_150 = {}
    for fval in (0.1, 0.2, 0.3):
        sub = inc150 & (np.isclose(X.f_nom, fval))
        by_f_150[str(fval)] = float(np.corrcoef(X.lnVeff[sub], D.lnGamma[sub])[0, 1])

    # Partial correlation of lnGamma vs lnVeff controlling for onset_part = ln R_E - J_psi on 150 cells
    x1 = X.lnVeff[inc150].values
    y1 = D.lnGamma[inc150].values
    z1 = D.onset_part[inc150].values
    rx = x1 - np.poly1d(np.polyfit(z1, x1, 1))(z1)
    ry = y1 - np.poly1d(np.polyfit(z1, y1, 1))(z1)
    partial_150 = float(np.corrcoef(rx, ry)[0, 1])

    counts = {
        "design_all": {
            "n_states": int(len(X)),
            "n_families": int(X.family.nunique()),
            "n_nominal_cells": int(X.cell.nunique()),
            "laminates": {"states": 36, "nominal_cells": 12, "realizations_per_nominal_layercount": 3},
            "disks_n1": {"states": 30, "nominal_cells": 3, "note": "translation copies within each f"},
            "multi_inclusion_n_gt_1": {
                "states": int(inc150.sum()),
                "nominal_cells": int(X.loc[inc150, "cell"].nunique()),
                "disks_nominal_cells": 9,
                "ellipses_nominal_cells": 6,
                "realizations_per_nominal_cell": 10,
            },
        },
        "blind_set_A_B": {
            "set_A_elastic_states": 90,
            "set_B_pf_states": int((BP["set"] == "A").sum()),
            "nominal_cells": int(BP.loc[BP["set"] == "A", "cell"].nunique()),
            "note": "same 15 multi-inclusion nominal cells, new RNG seed",
        },
        "blind_set_O": {
            "elastic_states": 30,
            "pf_states": int((BP["set"] == "O").sum()),
            "nominal_cells": int(BP.loc[BP["set"] == "O", "cell"].nunique()),
            "note": "new morphological regime: ellipses with aspect ratio 6 (n=4,9,16; f=0.1,0.2)",
        },
        "prospective_tcd_C1_C2": {
            "C1_states": int((TC["set"] == "C1").sum()),
            "C1_nominal_cells": int(TC.loc[TC["set"] == "C1", "cell"].nunique()),
            "C2_states": int((TC["set"] == "C2").sum()),
            "C2_nominal_cells": int(TC.loc[TC["set"] == "C2", "cell"].nunique()),
            "note": "C2 extrapolates inclusion multiplicity: disks n=25, ellipses AR=3 n=16",
        },
        "fig9_correlation": {
            "corr_180_inclusions_including_n1": r_180,
            "corr_150_multi_inclusion_n_gt_1": r_150,
            "corr_150_by_f": by_f_150,
            "partial_corr_150_given_onset": partial_150,
        },
    }
    (HERE / "r1_6_and_fig9.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts


# ============================================================================
# 2. Closed-form asymptotic homogenization vs FFT vs Q1 FEM on laminates (R1.10 & R2.S5)
# ============================================================================
def closed_form_laminate(f, c=10.0, nu=0.3, beta=20.0, orient="h", ell=0.025, strip_fac=0.98, kres=0.0):
    """Exact asymptotic homogenization in 2D plane strain under Ebar = eps11 e1 (x) e1."""
    lam_m, mu_m = lame(1.0, nu)
    lam_i, mu_i = c * lam_m, c * mu_m
    M_m = lam_m + 2.0 * mu_m
    M_i = lam_i + 2.0 * mu_i
    LoM = nu / (1.0 - nu)  # lam / (lam + 2 mu)
    if orient == "h":  # layers parallel to load e1 (normal e2): eps11 = 1 in both phases
        # Continuity of sigma22: M_m*e22_m + lam_m*1 = M_i*e22_i + lam_i*1, with (1-f)*e22_m + f*e22_i = 0
        e22_i = (1.0 - c) * LoM / (c + f / (1.0 - f))
        e22_m = -f / (1.0 - f) * e22_i
        sig11_m = (M_m + lam_m * e22_m) * (1.0 + kres)
        sig11_i = (M_i + lam_i * e22_i) * (1.0 + kres)
        C11_eff = (1.0 - f) * sig11_m + f * sig11_i
        s = sig11_m / M_m
        R_E = C11_eff / M_m
        R_H = float(np.log(1.0 - f) + beta * np.log(s))
        # Sharp crack path cost: crosses tough layers of fraction f with Gc_i/Gc_m = 3
        C_path_over_hom = (1.0 - f) * 1.0 + f * 3.0  # both numerator & denominator carry strip_fac in strip
        R_path = float(np.log(C_path_over_hom))
    else:  # orient == "v": layers in series (normal e1): e22 = 0 everywhere, sig11 continuous
        # (1-f)/M_m + f/M_i = 1/C11_eff_0
        C11_0 = 1.0 / ((1.0 - f) / M_m + f / M_i)
        C11_eff = C11_0 * (1.0 + kres)
        s = C11_eff / M_m
        R_E = C11_eff / M_m
        R_H = float(np.log(1.0 - f) + beta * np.log(s))
        # Crack runs entirely in a matrix layer (at the strip): R_sigma = 0, C_path = strip_fac => R_path = 0 if normalized by strip hom, or ln(1/0.98) if outside strip
        R_path = 0.0
    return {
        "f": float(f),
        "orient": orient,
        "C11_eff_over_Mm": float(C11_eff / M_m),
        "s_matrix": float(s),
        "R_E": float(R_E),
        "R_H_beta20": float(R_H),
        "R_H_naive_s1": float(np.log(1.0 - f)),
        "R_path_sharp": float(R_path),
    }


def run_laminate_benchmark(geoms):
    from at1_q1_periodico import AT1Periodico, Parametros
    X = pd.read_csv(CAMP / "pf_descriptors.csv").sort_values("id").reset_index(drop=True)
    rows = []
    # Check nrow = 16 (f = 16/127, Fig. 2!) and nrow = 32 (f = 32/127) in both orientations (nl=2)
    for nrow in (16, 32):
        for orient in ("h", "v"):
            sub = X[(X.family == "laminate") & (np.isclose(X.f, nrow / 127.0, atol=1e-4)) & (X.orient == orient) & (X.n == 2)].iloc[0]
            cid = int(sub.id)
            mask = rasterize(geoms[cid], 127)
            cf0 = closed_form_laminate(nrow / 127.0, orient=orient, kres=0.0)
            cfk = closed_form_laminate(nrow / 127.0, orient=orient, kres=1e-3)

            # Q1 FEM on exact 127x127 pixel grid (undamaged k_res=0 elastic + full AT1 k_res=1e-3!)
            sol_el = AT1Periodico(mask.astype(float), Parametros(ell=0.025, k_res=0.0, franja_ancho=2.0 / 127.0))
            _, eps_q1, sig_q1 = sol_el.resolver_elasticidad(np.zeros(sol_el.m.n_nodos), 1.0)
            M_m = sol_el.lam1 + 2.0 * sol_el.mu1
            mat_el = sol_el.chi == 0
            s_q1 = float(sig_q1[mat_el][..., 0].mean() / M_m)
            RE_q1 = float(sig_q1[..., 0].mean() / M_m)
            RH_q1 = float(np.log(1.0 - mask.mean()) + 20.0 * np.log(s_q1))

            # Full AT1 Q1 FEM run on 127x127
            sol_pf = AT1Periodico(mask.astype(float), Parametros(ell=0.025, k_res=1e-3, franja_ancho=2.0 / 127.0))
            res_pf = sol_pf.ejecutar(verbose=False)
            # Homogeneous Q1 FEM reference at N=127
            if nrow == 16 and orient == "h":
                sol_hom = AT1Periodico(np.zeros((127, 127)), Parametros(ell=0.025, k_res=1e-3, franja_ancho=2.0 / 127.0))
                res_hom = sol_hom.ejecutar(verbose=False)
                sig_hom_q1 = res_hom["Sigma_pico"]
                Gc_hom = np.ones((127, 127))
                xh = (np.arange(127) + 0.5) / 127.0
                dxh = (xh - 0.95 + 0.5) % 1.0 - 0.5
                Gc_hom[np.abs(dxh) < 1.0 / 127.0 + 1e-12, :] *= 0.98
                cpath_hom_q1 = min_path(Gc_hom, res_hom["d_pix"] >= 0.9)
            Gc_cell = np.where(mask, 3.0, 1.0)
            xc = (np.arange(127) + 0.5) / 127.0
            dxc = (xc - 0.95 + 0.5) % 1.0 - 0.5
            Gc_cell[np.abs(dxc) < 1.0 / 127.0 + 1e-12, :] *= 0.98
            cpath_q1 = min_path(Gc_cell, res_pf["d_pix"] >= 0.9)

            rows.append({
                "id": cid,
                "nrow": nrow,
                "f": float(mask.mean()),
                "orient": orient,
                "s_closed": cf0["s_matrix"],
                "s_Q1_FEM": s_q1,
                "R_E_closed": cf0["R_E"],
                "R_E_FFT": float(sub.W_hom),
                "R_E_Q1_FEM": RE_q1,
                "R_H_closed": cf0["R_H_beta20"],
                "R_H_FFT": float(sub.lnB),
                "R_H_Q1_FEM": RH_q1,
                "R_H_naive_s1": cf0["R_H_naive_s1"],
                "R_sigma_FFT": float(sub.R_sigma),
                "R_sigma_Q1_FEM": float(np.log(res_pf["Sigma_pico"] / sig_hom_q1)),
                "R_path_sharp": cf0["R_path_sharp"],
                "R_path_FFT": float(sub.R_Gpath),
                "R_path_Q1_FEM": float(np.log(cpath_q1 / cpath_hom_q1)),
            })
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "laminate_benchmark.csv", index=False)
    return rows


# ============================================================================
# 3. Critical-distance nested LOCO, comparators, and Arm-B inclusion-size scaling (R1.7, R2.S3)
# ============================================================================
def run_tcd_nested_and_comparators():
    X = pd.read_csv(CAMP / "pf_descriptors.csv").sort_values("id").reset_index(drop=True)
    M = np.load(CAMP / "fields.npz")["mask"]
    Dn = X[(X.family != "laminate") & (X.n > 1)].reset_index(drop=True)

    N = 127
    ELL = 0.025
    FAC = [0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
    lam_m, mu_m = lame(1.0, 0.3)
    lam_i, mu_i = lame(10.0, 0.3)
    M_m = lam_m + 2.0 * mu_m
    sol = FFTElastic2D(N)
    x = (np.arange(N) + 0.5) / N
    X1, X2 = np.meshgrid(x, x, indexing="ij")
    d1 = (X1 - 0.5 / N + 0.5) % 1.0 - 0.5
    d2 = (X2 - 0.5 / N + 0.5) % 1.0 - 0.5
    Khats = {}
    for a in FAC:
        if a > 0:
            K = ((d1 ** 2 + d2 ** 2) <= (a * ELL) ** 2).astype(float)
            K /= K.sum()
            Khats[a] = np.fft.fft2(K)

    pf0 = PhaseFieldRVE(np.zeros((N, N), bool))
    psi0 = pf0.psi_plus((np.ones((N, N)), np.zeros((N, N)), np.zeros((N, N))))
    H0 = 0.5 * float(np.log((psi0 / pf0.psic).max()))
    H0_psi = 0.5 * float(np.log(psi0.max()))

    rows_both, rows_mat, rows_psi_unw, rows_sig = [], [], [], []
    for idx in Dn.id.values:
        mask = M[int(idx)]
        mat = ~mask
        lam = np.where(mask, lam_i, lam_m)
        mu = np.where(mask, mu_i, mu_m)
        (e11, e22, e12), (s11, s22, s12), _, _ = sol.solve(lam, mu, (1.0, 0.0, 0.0), tol=1e-7, maxit=4000)
        pf = PhaseFieldRVE(mask)
        psip = pf.psi_plus((e11, e22, e12))
        rat = psip / pf.psic
        s1 = np.maximum(0.5 * (s11 + s22) + np.sqrt((0.5 * (s11 - s22)) ** 2 + s12 ** 2), 0.0) / M_m
        f_rat = np.fft.fft2(rat)
        f_ratm = np.fft.fft2(rat * mat)
        f_psip = np.fft.fft2(psip)
        f_s1m = np.fft.fft2(s1 * mat)
        f_mat = np.fft.fft2(mat.astype(float))
        rb, rm, ru, rs = {}, {}, {}, {}
        for a in FAC:
            if a == 0.0:
                rb[a] = 0.5 * float(np.log(rat.max())) - H0
                rm[a] = 0.5 * float(np.log(rat[mat].max())) - H0
                ru[a] = 0.5 * float(np.log(psip.max())) - H0_psi
                rs[a] = float(np.log(s1[mat].max()))
            else:
                KH = Khats[a]
                rb[a] = 0.5 * float(np.log(np.real(np.fft.ifft2(f_rat * KH)).max())) - H0
                ru[a] = 0.5 * float(np.log(np.real(np.fft.ifft2(f_psip * KH)).max())) - H0_psi
                den = np.real(np.fft.ifft2(f_mat * KH))
                rm_fld = np.where(mat & (den > 1e-12), np.real(np.fft.ifft2(f_ratm * KH)) / np.maximum(den, 1e-12), 0.0)
                rs_fld = np.where(mat & (den > 1e-12), np.real(np.fft.ifft2(f_s1m * KH)) / np.maximum(den, 1e-12), 0.0)
                rm[a] = 0.5 * float(np.log(rm_fld[mat].max())) - H0
                rs[a] = float(np.log(rs_fld[mat].max()))
        rows_both.append(rb); rows_mat.append(rm); rows_psi_unw.append(ru); rows_sig.append(rs)

    JB = pd.DataFrame(rows_both)
    JM = pd.DataFrame(rows_mat)
    JU = pd.DataFrame(rows_psi_unw)
    JS = pd.DataFrame(rows_sig)
    E1 = ["f", "e11_m", "e22_m", "e12_m", "Jgap_m", "Jgap_i"]
    XE1 = Dn[E1].values
    y = Dn["R_sigma"].values
    g = Dn["cell"].values
    folds = [np.flatnonzero(g == u) for u in np.unique(g)]

    def eval_family(JDF):
        # Curve R2_LOCO(r) with strict fold-internal standardization
        curve = {}
        preds_by_a = {}
        for a in FAC:
            Xfull = np.column_stack([XE1, JDF[a].values])
            pr = np.zeros(len(y))
            for fo in folds:
                tr = np.setdiff1d(np.arange(len(y)), fo)
                mu, sd = Xfull[tr].mean(0), Xfull[tr].std(0)
                Atr = np.column_stack([np.ones(len(tr)), (Xfull[tr] - mu) / sd])
                Afo = np.column_stack([np.ones(len(fo)), (Xfull[fo] - mu) / sd])
                c = np.linalg.solve(Atr.T @ Atr + 1e-3 * np.eye(Atr.shape[1]), Atr.T @ y[tr])
                pr[fo] = Afo @ c
            curve[str(a)] = float(1.0 - np.sum((y - pr) ** 2) / np.sum((y - y.mean()) ** 2))
            preds_by_a[a] = pr

        # Also standard surrogate_cv (paper's global z-score convention) for exact comparison
        curve_paper = {str(a): float(surrogate_cv(np.column_stack([XE1, JDF[a].values]), y, groups=g, ridge=1e-3)[0]["R2"]) for a in FAC}

        # Strict nested LOCO: inner LOCO over remaining 14 nominal cells chooses radius
        pred_nest = np.zeros(len(y))
        chosen = []
        for fo in folds:
            tr = np.setdiff1d(np.arange(len(y)), fo)
            inner_folds = [np.flatnonzero(g[tr] == u) for u in np.unique(g[tr])]
            best_a, best_sc = None, -1e9
            for a in FAC:
                Xtr = np.column_stack([XE1[tr], JDF[a].values[tr]])
                pri = np.zeros(len(tr))
                for ifo in inner_folds:
                    itr = np.setdiff1d(np.arange(len(tr)), ifo)
                    mu, sd = Xtr[itr].mean(0), Xtr[itr].std(0)
                    Ai = np.column_stack([np.ones(len(itr)), (Xtr[itr] - mu) / sd])
                    Ao = np.column_stack([np.ones(len(ifo)), (Xtr[ifo] - mu) / sd])
                    ci = np.linalg.solve(Ai.T @ Ai + 1e-3 * np.eye(Ai.shape[1]), Ai.T @ y[tr][itr])
                    pri[ifo] = Ao @ ci
                sc = 1.0 - np.sum((y[tr] - pri) ** 2) / np.sum((y[tr] - y[tr].mean()) ** 2)
                if sc > best_sc:
                    best_sc, best_a = sc, a
            chosen.append(best_a)
            Xfull = np.column_stack([XE1, JDF[best_a].values])
            mu, sd = Xfull[tr].mean(0), Xfull[tr].std(0)
            Atr = np.column_stack([np.ones(len(tr)), (Xfull[tr] - mu) / sd])
            Afo = np.column_stack([np.ones(len(fo)), (Xfull[fo] - mu) / sd])
            c = np.linalg.solve(Atr.T @ Atr + 1e-3 * np.eye(Atr.shape[1]), Atr.T @ y[tr])
            pred_nest[fo] = Afo @ c

        r2_nest = float(1.0 - np.sum((y - pred_nest) ** 2) / np.sum((y - y.mean()) ** 2))
        # Equal-coverage ratio at r = 1.5 ell
        rng = np.random.default_rng(0)
        om_15 = omega_sel(zscore(np.column_stack([XE1, JDF[1.5].values])), y, 0.01, nperm=2000, rng=rng)
        return {
            "curve_fold_std": curve,
            "curve_paper_std": curve_paper,
            "r2_nested_loco": r2_nest,
            "chosen_radii_counts": {str(k): int(v) for k, v in pd.Series(chosen).value_counts().items()},
            "ratio_at_1.5ell": float(om_15["ratio"]),
        }

    comp_res = {
        "J_r_both_phases_psic": eval_family(JB),
        "J_r_matrix_only_psic": eval_family(JM),
        "J_r_both_phases_unweighted_psi": eval_family(JU),
        "S_r_taylor_matrix_stress": eval_family(JS),
    }

    # Arm B: Inclusion-size scaling across n in {4, 9, 16} at fixed ell = 0.025 (f-stratified 5-fold CV over realizations 0..9)
    arm_b = {}
    rng_b = np.random.default_rng(20261202)
    for n_inc in (4, 9, 16):
        # Test both all families at n_inc AND disks-only at n_inc (so shape is purely circular disks!)
        for tag, mask_sub in [(f"disks_n{n_inc}", (Dn.family == "disks") & (Dn.n == n_inc)),
                              (f"all_n{n_inc}", Dn.n == n_inc)]:
            sub_idx = np.flatnonzero(mask_sub.values)
            if len(sub_idx) == 0:
                continue
            ys = y[sub_idx]
            reals = Dn.real.values[sub_idx]
            # 5 folds: pairs of realization numbers (0,1), (2,3), (4,5), (6,7), (8,9) -> balanced across all f!
            r_scores = {}
            for a in FAC:
                Xs = np.column_stack([XE1[sub_idx], JB[a].values[sub_idx]])
                pr = np.zeros(len(ys))
                for kfold in range(5):
                    fo = np.flatnonzero((reals == 2 * kfold) | (reals == 2 * kfold + 1))
                    tr = np.setdiff1d(np.arange(len(ys)), fo)
                    mu, sd = Xs[tr].mean(0), Xs[tr].std(0)
                    sd = np.where(sd > 1e-12, sd, 1.0)
                    Atr = np.column_stack([np.ones(len(tr)), (Xs[tr] - mu) / sd])
                    Afo = np.column_stack([np.ones(len(fo)), (Xs[fo] - mu) / sd])
                    c = np.linalg.solve(Atr.T @ Atr + 1e-3 * np.eye(Atr.shape[1]), Atr.T @ ys[tr])
                    pr[fo] = Afo @ c
                r_scores[str(a)] = float(1.0 - np.sum((ys - pr) ** 2) / np.sum((ys - ys.mean()) ** 2))
            best_r = float(max(FAC, key=lambda a: r_scores[str(a)]))
            # Bootstrap r_opt across nominal realizations
            boot_ropt = []
            for _ in range(500):
                b_reals = rng_b.integers(0, 10, 10)
                # resample within each nominal cell
                b_rows = []
                for ucell in np.unique(g[sub_idx]):
                    c_rows = sub_idx[g[sub_idx] == ucell]
                    # order by real 0..9
                    c_rows = c_rows[np.argsort(Dn.real.values[c_rows])]
                    b_rows.extend(c_rows[b_reals])
                b_rows = np.array(b_rows)
                # evaluate leave-one-draw-position-out to pick r_opt
                yb = y[b_rows]
                pos = np.tile(np.arange(10), len(np.unique(g[sub_idx])))
                best_ab, best_vb = 0.0, -1e9
                for a in FAC:
                    Xb = np.column_stack([XE1[b_rows], JB[a].values[b_rows]])
                    # simple 5-fold by pos
                    prb = np.zeros(len(yb))
                    for kf in range(5):
                        fo = np.flatnonzero((pos == 2 * kf) | (pos == 2 * kf + 1))
                        tr = np.setdiff1d(np.arange(len(yb)), fo)
                        # avoid duplicate leak by excluding same state id from tr
                        tr_ids = Dn.id.values[b_rows[tr]]
                        fo_ids = set(Dn.id.values[b_rows[fo]])
                        keep_tr = np.array([tid not in fo_ids for tid in tr_ids])
                        if keep_tr.sum() < 8:
                            continue
                        tr = tr[keep_tr]
                        mu, sd = Xb[tr].mean(0), np.where(Xb[tr].std(0) > 1e-12, Xb[tr].std(0), 1.0)
                        Atr = np.column_stack([np.ones(len(tr)), (Xb[tr] - mu) / sd])
                        Afo = np.column_stack([np.ones(len(fo)), (Xb[fo] - mu) / sd])
                        c = np.linalg.solve(Atr.T @ Atr + 1e-3 * np.eye(Atr.shape[1]), Atr.T @ yb[tr])
                        prb[fo] = Afo @ c
                    vb = 1.0 - np.sum((yb - prb) ** 2) / max(np.sum((yb - yb.mean()) ** 2), 1e-12)
                    if vb > best_vb:
                        best_vb, best_ab = vb, a
                boot_ropt.append(best_ab)
            ci90 = np.quantile(boot_ropt, [0.05, 0.95]).tolist()
            # Mean inclusion radius a/L and a/ell at f=0.2
            a_mean = float(np.sqrt(0.2 / (n_inc * np.pi)))
            arm_b[tag] = {
                "n_states": int(len(sub_idx)),
                "inclusion_radius_at_f02": a_mean,
                "inclusion_radius_over_ell_at_f02": a_mean / ELL,
                "r_opt_over_ell": best_r,
                "r_opt_over_ell_ci90": ci90,
                "r2_curve_f_stratified": r_scores,
            }

    comp_res["arm_b_inclusion_size_at_fixed_ell"] = arm_b
    # Save per-cell table of comparators as well
    out_df = Dn[["id", "family", "f_nom", "n", "cell", "R_sigma"]].copy()
    for a in FAC:
        out_df[f"J_both_{a:g}"] = JB[a].values
        out_df[f"J_mat_{a:g}"] = JM[a].values
        out_df[f"S_tay_{a:g}"] = JS[a].values
    out_df.to_csv(HERE / "tcd_comparators_150.csv", index=False)
    (HERE / "tcd_nested_and_comparators.json").write_text(json.dumps(comp_res, indent=2), encoding="utf-8")
    return comp_res


# ============================================================================
# 4. C1 and C2 bootstrap intervals, bias, RMSE, and residuals (R1.8)
# ============================================================================
def run_c1_c2_analysis():
    TR = pd.read_csv(CAMP / "pf_descriptors.csv").sort_values("id").reset_index(drop=True)
    J15_tr = pd.read_csv(CAMP / "v09_J15.csv")
    TR_inc = TR[TR.family != "laminate"].merge(J15_tr, on="id").reset_index(drop=True)
    E1 = ["f", "e11_m", "e22_m", "e12_m", "Jgap_m", "Jgap_i"]
    cols_tr = E1 + ["J15"]
    cols_te = E1 + ["J_1.5"]
    mu_ = TR_inc[cols_tr].mean(axis=0).values
    sd_ = TR_inc[cols_tr].std(axis=0).values
    Atr = np.column_stack([np.ones(len(TR_inc)), (TR_inc[cols_tr].values - mu_) / sd_])
    c = np.linalg.solve(Atr.T @ Atr + 1e-3 * np.eye(Atr.shape[1]), Atr.T @ TR_inc.R_sigma.values)

    TE = pd.read_csv(CAMP / "tcd_frozen" / "tcd_pf.csv")
    TE = TE[TE.separated].reset_index(drop=True)
    Xte = np.column_stack([np.ones(len(TE)), (TE[cols_te].values - mu_) / sd_])
    TE["pred"] = Xte @ c
    TE["resid_pred_minus_obs"] = TE["pred"] - TE["R_sigma"]
    TE[["cid", "set", "family", "f_nom", "n", "real", "R_sigma", "pred", "resid_pred_minus_obs", "J_1.5"]].to_csv(
        HERE / "c1_c2_residuals.csv", index=False
    )

    rng = np.random.default_rng(20261202)
    out = {}
    for st in ("C1", "C2"):
        sub = TE[TE["set"] == st].reset_index(drop=True)
        y, yh = sub["R_sigma"].values, sub["pred"].values
        r2_obs = float(1.0 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
        b_r2, b_bias, b_rmse = [], [], []
        for _ in range(10000):
            idx = rng.integers(0, len(y), len(y))
            if np.ptp(y[idx]) > 1e-9:
                b_r2.append(1.0 - np.sum((y[idx] - yh[idx]) ** 2) / np.sum((y[idx] - y[idx].mean()) ** 2))
            b_bias.append(np.mean(yh[idx] - y[idx]))
            b_rmse.append(np.sqrt(np.mean((yh[idx] - y[idx]) ** 2)))
        out[st] = {
            "n_cells": int(len(y)),
            "r2_oos": r2_obs,
            "r2_ci90": np.quantile(b_r2, [0.05, 0.95]).tolist(),
            "r2_ci95": np.quantile(b_r2, [0.025, 0.975]).tolist(),
            "bias_pred_minus_obs": float(np.mean(yh - y)),
            "bias_ci90": np.quantile(b_bias, [0.05, 0.95]).tolist(),
            "rmse": float(np.sqrt(np.mean((yh - y) ** 2))),
            "rmse_ci90": np.quantile(b_rmse, [0.05, 0.95]).tolist(),
            "mae": float(np.mean(np.abs(yh - y))),
            "max_abs_resid": float(np.max(np.abs(yh - y))),
            "std_R_sigma": float(np.std(y)),
            "r2_after_mean_bias_correction": float(1.0 - np.sum((y - (yh - np.mean(yh - y))) ** 2) / np.sum((y - y.mean()) ** 2)),
            "by_family_bias": {fam: float(g["resid_pred_minus_obs"].mean()) for fam, g in sub.groupby("family")},
        }
    (HERE / "c1_c2_extrapolation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ============================================================================
# 5. Conditional permutation sensitivity (R1.5) & 200-rep power + H3/H4b bounds (R2.S2)
# ============================================================================
def _mahalanobis_coords(X):
    Z = zscore(X)
    if Z.shape[1] == 0:
        return Z
    U, s, _Vt = np.linalg.svd(Z, full_matrices=False)
    keep = s > 1e-8 * s.max()
    return U[:, keep] * np.sqrt(len(Z))


def _rank_coords(X):
    X = np.atleast_2d(np.asarray(X, float))
    if X.shape[0] == 1:
        X = X.T
    R = np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])])
    return zscore(R)


def _transform_metric(X, metric):
    if metric == "euclidean":
        return zscore(X)
    elif metric == "mahalanobis":
        return _mahalanobis_coords(X)
    elif metric == "rank":
        return _rank_coords(X)
    raise ValueError(metric)


def _greedy_knn_block_swap(eta, Dk, k_nn, rng):
    n = len(eta)
    perm = np.arange(n)
    free = set(range(n))
    for i in rng.permutation(n):
        if i not in free:
            continue
        nbrs = [j for j in np.argsort(Dk[i], kind="stable") if j in free and j != i][: max(1, k_nn - 1)]
        blk = np.array([i] + nbrs, dtype=int)
        for j in blk:
            free.discard(int(j))
        if len(blk) > 1:
            perm[blk] = blk[rng.permutation(len(blk))]
    return eta[perm]


def _local_pair_swap(eta, Dk, k_nn, rng):
    n = len(eta)
    nbrs = []
    for i in range(n):
        order = np.argsort(Dk[i], kind="stable")
        ties = np.flatnonzero(Dk[i] <= 1e-12)
        nbrs.append(np.unique(np.r_[ties, order[:k_nn]]))
    perm = np.arange(n)
    free = np.ones(n, bool)
    for i in rng.permutation(n):
        if not free[i]:
            continue
        cand = [j for j in nbrs[i] if free[j] and j != i]
        if not cand:
            continue
        j = cand[rng.integers(len(cand))]
        free[i] = free[j] = False
        if rng.random() < 0.5:
            perm[i], perm[j] = j, i
    return eta[perm]


def cond_perm_general(Xk, eta_raw, R, q=0.01, k_nn=5, rule="pair_swap", metric="euclidean", B=1000, rng=None):
    rng = np.random.default_rng(rng)
    Zk_dist = _transform_metric(Xk, metric)
    Dk = squareform(pdist(Zk_dist))
    np.fill_diagonal(Dk, np.inf)
    II, JJ = pair_index(len(R))
    dR = np.abs(R[II] - R[JJ])

    def eval_stat(eta_cur):
        Zfull = _transform_metric(np.column_stack([Xk, eta_cur]), metric)
        d = pdist(Zfull)
        nq = int(np.ceil(q * len(d) - 1e-9))
        dcut = np.partition(d, nq - 1)[nq - 1]
        sel = d <= dcut + 1e-12
        return float(dR[sel].max()), float(dR[sel].mean())

    eta_arr = np.atleast_2d(np.asarray(eta_raw, float))
    if eta_arr.shape[0] != len(R):
        eta_arr = eta_arr.T
    obs_max, obs_mean = eval_stat(eta_arr)
    null_max = np.empty(B)
    null_mean = np.empty(B)
    for b in range(B):
        ep = _local_pair_swap(eta_arr, Dk, k_nn, rng) if rule == "pair_swap" else _greedy_knn_block_swap(eta_arr, Dk, k_nn, rng)
        null_max[b], null_mean[b] = eval_stat(ep)
    return {
        "rho_c_max": float(obs_max / null_max.mean()),
        "p_c_max": float((1 + np.sum(null_max <= obs_max)) / (1 + B)),
        "rho_c_mean": float(obs_mean / null_mean.mean()),
        "p_c_mean": float((1 + np.sum(null_mean <= obs_mean)) / (1 + B)),
    }


def run_cond_sensitivity_and_power():
    X = (pd.read_csv(CAMP / "v06_desc.csv")[["id", "A_lig"]]
         .merge(pd.read_csv(CAMP / "pf_descriptors.csv"), on="id")
         .merge(pd.read_csv(CAMP / "v09_fields.csv"), on="id")
         .merge(pd.read_csv(CAMP / "v09_J15.csv"), on="id")
         .sort_values("id").reset_index(drop=True))
    Dn = X[(X.family != "laminate") & (X.n > 1)].reset_index(drop=True)

    E0 = ["f", "e11_m", "e22_m", "e12_m"]
    GAPS = ["Jgap_m", "Jgap_i"]
    E1 = E0 + GAPS
    COV = [f"{c}_{t}" for t in ("m", "i") for c in ("c11", "c22", "c12", "c1122", "c1112", "c2212")]
    G1 = ["f", "rhoI"]

    steps = [
        ("P1_gaps_hazard", Dn[E0].values, Dn[GAPS].values, Dn["lnB"].values),
        ("P2_cov_hazard", Dn[E0].values, Dn[COV].values, Dn["lnB"].values),
        ("P3_gaps_strength", Dn[E0].values, Dn[GAPS].values, Dn["R_sigma"].values),
        ("P4_hazard_strength", Dn[E1].values, Dn[["lnB"]].values, Dn["R_sigma"].values),
        ("P5_ligament_hazard", Dn[G1].values, Dn[["A_lig"]].values, Dn["lnB"].values),
        ("X1_posctrl_matrixE", Dn[E0].values, Dn[GAPS].values, Dn["Wph_m"].values),
        ("TCD_J15_strength", Dn[E1].values, Dn[["J15"]].values, Dn["R_sigma"].values),
    ]

    # Grid: vary one factor at a time around baseline (k=5, pair_swap, q=0.01, euclidean) PLUS full corners!
    configs = [
        ("baseline_k5_swap_q1_euc", 5, "pair_swap", 0.01, "euclidean"),
        ("k3_swap_q1_euc", 3, "pair_swap", 0.01, "euclidean"),
        ("k10_swap_q1_euc", 10, "pair_swap", 0.01, "euclidean"),
        ("k20_swap_q1_euc", 20, "pair_swap", 0.01, "euclidean"),
        ("k5_block_q1_euc", 5, "block_knn", 0.01, "euclidean"),
        ("k10_block_q1_euc", 10, "block_knn", 0.01, "euclidean"),
        ("k5_swap_q2_euc", 5, "pair_swap", 0.02, "euclidean"),
        ("k5_swap_q5_euc", 5, "pair_swap", 0.05, "euclidean"),
        ("k5_swap_q1_mahal", 5, "pair_swap", 0.01, "mahalanobis"),
        ("k5_swap_q1_rank", 5, "pair_swap", 0.01, "rank"),
        ("k10_block_q2_mahal", 10, "block_knn", 0.02, "mahalanobis"),
    ]

    sens_rows = []
    rng = np.random.default_rng(20261202)
    for cfg_name, knn, rule, qval, met in configs:
        p_prim = []
        tmp = []
        for sname, Xk, eta, R in steps:
            res = cond_perm_general(Xk, eta, R, q=qval, k_nn=knn, rule=rule, metric=met, B=1000, rng=rng.integers(1 << 31))
            row = {"config": cfg_name, "k_nn": knn, "rule": rule, "q": qval, "metric": met, "step": sname, **res}
            tmp.append(row)
            if sname.startswith("P"):
                p_prim.append(res["p_c_max"])
        adj = holm(p_prim)
        ip = 0
        for row in tmp:
            if row["step"].startswith("P"):
                row["p_Holm_primary5"] = float(adj[ip])
                ip += 1
            else:
                row["p_Holm_primary5"] = np.nan
            sens_rows.append(row)

    pd.DataFrame(sens_rows).to_csv(HERE / "cond_sensitivity.csv", index=False)

    # Graduated power calibration with 200 repetitions (exact design of v09_r3_power.py!)
    pow_setups = [
        ("gaps_to_hazard", Dn[E0].values, Dn[GAPS].values, Dn["lnB"].values, [0.08, 0.15, 0.50]),
        ("cov_to_hazard", Dn[E0].values, Dn[COV].values, Dn["lnB"].values, [0.15, 0.50]),
        ("gaps_to_strength", Dn[E0].values, Dn[GAPS].values, Dn["R_sigma"].values, [0.01]),
    ]
    lambdas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.2]
    pow_rows = []
    for sname, Xk, eta, R_real, noises in pow_setups:
        Zk = zscore(Xk)
        A0 = np.column_stack([np.ones(len(R_real)), Zk])
        f_base = A0 @ np.linalg.lstsq(A0, R_real, rcond=None)[0]
        # Orthogonalize eta wrt Zk and take first canonical direction (or equal norm sum)
        Zeta = zscore(eta)
        res_eta = Zeta - A0 @ np.linalg.lstsq(A0, Zeta, rcond=None)[0]
        u_sig = zscore(res_eta).mean(axis=1)
        u_sig = (u_sig - u_sig.mean()) / u_sig.std()
        sd_R = float(R_real.std())

        Dk = squareform(pdist(Zk))
        np.fill_diagonal(Dk, np.inf)
        II, JJ = pair_index(len(R_real))
        # Precompute fixed pair selections for B=200 null draws inside each of 200 reps -> fast!
        for sigma_eps in noises:
            for lam in lambdas:
                sig_part = f_base + (lam * sd_R) * u_sig
                var_share = float(((lam * sd_R) ** 2) / (np.var(sig_part) + sigma_eps ** 2)) if lam > 0 else 0.0
                rej_max, rej_mean = 0, 0
                n_rep = 200
                B_in = 199
                for _rep in range(n_rep):
                    y_syn = sig_part + rng.normal(0.0, sigma_eps, size=len(R_real))
                    res = cond_perm_general(Xk, eta, y_syn, q=0.01, k_nn=5, rule="pair_swap",
                                            metric="euclidean", B=B_in, rng=rng.integers(1 << 31))
                    rej_max += (res["p_c_max"] <= 0.05)
                    rej_mean += (res["p_c_mean"] <= 0.05)
                pow_rows.append({
                    "step": sname,
                    "noise": sigma_eps,
                    "lambda": lam,
                    "var_share_of_total_y": var_share,
                    "power_worst_case_200rep": rej_max / n_rep,
                    "power_mean_stat_200rep": rej_mean / n_rep,
                })
    df_pow = pd.DataFrame(pow_rows)
    df_pow.to_csv(HERE / "power_200rep.csv", index=False)

    # Compute interpolated 80%-power threshold for each (step, noise)
    thresh80 = {}
    for (sname, nz), grp in df_pow.groupby(["step", "noise"]):
        grp = grp.sort_values("var_share_of_total_y")
        out_t = {}
        for col, lbl in [("power_worst_case_200rep", "worst_case"), ("power_mean_stat_200rep", "mean_stat")]:
            v = grp["var_share_of_total_y"].values
            p = grp[col].values
            idx = np.flatnonzero(p >= 0.80)
            if len(idx) == 0:
                out_t[lbl] = f">{v[-1]:.3f} (max power {p.max():.2f})"
            else:
                k = idx[0]
                if k == 0:
                    out_t[lbl] = float(v[0])
                else:
                    # linear interpolation
                    frac = (0.80 - p[k - 1]) / max(p[k] - p[k - 1], 1e-9)
                    out_t[lbl] = float(v[k - 1] + frac * (v[k] - v[k - 1]))
        thresh80[f"{sname}_noise_{nz}"] = out_t

    # Upper 90% bootstrap bounds on Set B for H3 (GL on R_sigma) and H4b (G2 on R_path)
    BP = pd.read_csv(CAMP / "blind" / "blind_pf.csv")
    TR = pd.read_csv(CAMP / "pf_descriptors.csv").merge(pd.read_csv(CAMP / "v06_desc.csv")[["id", "A_lig"]], on="id")
    TR_inc = TR[TR.family != "laminate"].reset_index(drop=True)
    TR_inc["lnPmin"] = np.log(TR_inc["P_min"] / 0.98)

    BP_B = BP[(BP["set"] == "A") & (BP["separated"])].reset_index(drop=True)

    def fit_and_boot_oos(cols_tr, cols_te, target_tr, df_te, target_te):
        mu, sd = TR_inc[cols_tr].mean(0).values, TR_inc[cols_tr].std(0).values
        Atr = np.column_stack([np.ones(len(TR_inc)), (TR_inc[cols_tr].values - mu) / sd])
        c = np.linalg.solve(Atr.T @ Atr + 1e-3 * np.eye(Atr.shape[1]), Atr.T @ TR_inc[target_tr].values)
        sub = df_te[df_te[target_te].notna()].reset_index(drop=True)
        yh = np.column_stack([np.ones(len(sub)), (sub[cols_te].values - mu) / sd]) @ c
        y = sub[target_te].values
        r2_obs = float(1.0 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
        b_r2 = []
        for _ in range(5000):
            ii = rng.integers(0, len(y), len(y))
            if np.ptp(y[ii]) > 1e-9:
                b_r2.append(1.0 - np.sum((y[ii] - yh[ii]) ** 2) / np.sum((y[ii] - y[ii].mean()) ** 2))
        # Also delta R2 vs G1
        mu0, sd0 = TR_inc[["f", "rhoI"]].mean(0).values, TR_inc[["f", "rhoI"]].std(0).values
        A0 = np.column_stack([np.ones(len(TR_inc)), (TR_inc[["f", "rhoI"]].values - mu0) / sd0])
        c0 = np.linalg.solve(A0.T @ A0 + 1e-3 * np.eye(A0.shape[1]), A0.T @ TR_inc[target_tr].values)
        yh0 = np.column_stack([np.ones(len(sub)), (sub[["f", "rhoI"]].values - mu0) / sd0]) @ c0
        b_dr2 = []
        for _ in range(5000):
            ii = rng.integers(0, len(y), len(y))
            if np.ptp(y[ii]) > 1e-9:
                ss = np.sum((y[ii] - y[ii].mean()) ** 2)
                b_dr2.append((np.sum((y[ii] - yh0[ii]) ** 2) - np.sum((y[ii] - yh[ii]) ** 2)) / ss)
        return {
            "n": int(len(y)),
            "r2_oos": r2_obs,
            "r2_oos_ci90": np.quantile(b_r2, [0.05, 0.95]).tolist(),
            "delta_r2_vs_G1": float(r2_obs - (1.0 - np.sum((y - yh0) ** 2) / np.sum((y - y.mean()) ** 2))),
            "delta_r2_vs_G1_ci90": np.quantile(b_dr2, [0.05, 0.95]).tolist(),
        }

    noeff = {
        "power_80pct_thresholds": thresh80,
        "H3_SetB_GL_on_R_sigma": fit_and_boot_oos(["f", "rhoI", "A_lig"], ["f", "rhoI", "A_lig"], "R_sigma", BP_B, "R_sigma"),
        "H4b_SetB_G2_on_R_path": fit_and_boot_oos(["f", "rhoI", "lnPmin"], ["f", "rhoI", "lnPmin"], "R_Gpath", BP_B, "R_path"),
    }
    (HERE / "power_and_noeffect_bounds.json").write_text(json.dumps(noeff, indent=2), encoding="utf-8")
    return noeff


# ============================================================================
# 6. Crack-path cost reanalysis: nonlinear surrogates, jackknife, extraction stencils (R2.S4)
# ============================================================================
def _fit_predict_depth2_gbm(Xtr, ytr, Xte, n_trees=100, lr=0.05, min_leaf=5):
    """Pure NumPy gradient-boosted depth-2 regression trees (deterministic, zero dependencies)."""
    pred_tr = np.full(len(ytr), ytr.mean())
    pred_te = np.full(len(Xte), ytr.mean())

    def best_stump(X, r, mask):
        idx = np.flatnonzero(mask)
        if len(idx) < 2 * min_leaf:
            return None
        best_gain = 0.0
        best_feat, best_thr = -1, 0.0
        r_sub = r[idx]
        s_tot = r_sub.sum()
        n_tot = len(idx)
        base_score = (s_tot ** 2) / n_tot
        nL = np.arange(min_leaf, n_tot - min_leaf + 1, dtype=float)
        nR = n_tot - nL
        for j in range(X.shape[1]):
            xj = X[idx, j]
            o = np.argsort(xj, kind="stable")
            xs = xj[o]
            rs = r_sub[o]
            csum = np.cumsum(rs)
            sL = csum[min_leaf - 1 : n_tot - min_leaf]
            sR = s_tot - sL
            valid = xs[min_leaf - 1 : n_tot - min_leaf] != xs[min_leaf : n_tot - min_leaf + 1]
            if not np.any(valid):
                continue
            gains = np.where(valid, (sL ** 2) / nL + (sR ** 2) / nR - base_score, -1.0)
            km = int(np.argmax(gains))
            if gains[km] > best_gain:
                best_gain = float(gains[km])
                best_feat = j
                k_abs = min_leaf - 1 + km
                best_thr = float(0.5 * (xs[k_abs] + xs[k_abs + 1]))
        if best_feat < 0:
            return None
        return best_feat, best_thr

    for _ in range(n_trees):
        res = ytr - pred_tr
        sp0 = best_stump(Xtr, res, np.ones(len(ytr), bool))
        if sp0 is None:
            break
        f0, t0 = sp0
        mL = Xtr[:, f0] <= t0
        mR = ~mL
        tL = Xte[:, f0] <= t0
        tR = ~tL
        for m_tr, m_te in [(mL, tL), (mR, tR)]:
            sp1 = best_stump(Xtr, res, m_tr)
            if sp1 is None:
                val = res[m_tr].mean() if m_tr.any() else 0.0
                pred_tr[m_tr] += lr * val
                pred_te[m_te] += lr * val
            else:
                f1, t1 = sp1
                mLL = m_tr & (Xtr[:, f1] <= t1)
                mLR = m_tr & (Xtr[:, f1] > t1)
                tLL = m_te & (Xte[:, f1] <= t1)
                tLR = m_te & (Xte[:, f1] > t1)
                vLL = res[mLL].mean() if mLL.any() else 0.0
                vLR = res[mLR].mean() if mLR.any() else 0.0
                pred_tr[mLL] += lr * vLL
                pred_tr[mLR] += lr * vLR
                pred_te[tLL] += lr * vLL
                pred_te[tLR] += lr * vLR
    return pred_te


def run_rpath_reanalysis():
    X = (pd.read_csv(CAMP / "v06_desc.csv")[["id", "A_lig"]]
         .merge(pd.read_csv(CAMP / "pf_descriptors.csv"), on="id")
         .merge(pd.read_csv(CAMP / "v09_fields.csv"), on="id")
         .merge(pd.read_csv(CAMP / "v09_J15.csv"), on="id")
         .sort_values("id").reset_index(drop=True))
    X["lnPmin"] = np.log(X["P_min"] / 0.98)
    Dn = X[(X.family != "laminate") & (X.n > 1)].reset_index(drop=True)

    E0 = ["f", "e11_m", "e22_m", "e12_m"]
    E1 = E0 + ["Jgap_m", "Jgap_i"]
    COV = E0 + [f"{c}_{t}" for t in ("m", "i") for c in ("c11", "c22", "c12", "c1122", "c1112", "c2212")]
    G2 = ["f", "rhoI", "lnPmin"]
    ALL_PRE = E1 + ["A_lig", "lnPmin", "lnPpsi", "lnB", "J15"]

    y = Dn["R_Gpath"].values
    g = Dn["cell"].values
    folds = [np.flatnonzero(g == u) for u in np.unique(g)]

    surr_table = {}
    for lv_name, cols in [("G2", G2), ("E0", E0), ("E1", E1), ("E0+cov", COV), ("All_precritical_11D", ALL_PRE)]:
        Xlv = Dn[cols].values
        pred_ridge, pred_knn, pred_gp, pred_gbm = (np.zeros(len(y)) for _ in range(4))
        for fo in folds:
            tr = np.setdiff1d(np.arange(len(y)), fo)
            inner_folds = [np.flatnonzero(g[tr] == u) for u in np.unique(g[tr])]
            mu, sd = Xlv[tr].mean(0), np.where(Xlv[tr].std(0) > 1e-12, Xlv[tr].std(0), 1.0)
            Ztr, Zfo = (Xlv[tr] - mu) / sd, (Xlv[fo] - mu) / sd

            # 1) Nested Ridge
            best_a, best_s = 1.0, -1e9
            for alp in (1e-3, 0.1, 1.0, 10.0, 100.0):
                pri = np.zeros(len(tr))
                for ifo in inner_folds:
                    itr = np.setdiff1d(np.arange(len(tr)), ifo)
                    Ai = np.column_stack([np.ones(len(itr)), Ztr[itr]])
                    Ao = np.column_stack([np.ones(len(ifo)), Ztr[ifo]])
                    c = np.linalg.solve(Ai.T @ Ai + alp * np.eye(Ai.shape[1]), Ai.T @ y[tr][itr])
                    pri[ifo] = Ao @ c
                sc = 1.0 - np.sum((y[tr] - pri) ** 2) / np.sum((y[tr] - y[tr].mean()) ** 2)
                if sc > best_s:
                    best_s, best_a = sc, alp
            Atr = np.column_stack([np.ones(len(tr)), Ztr])
            Afo = np.column_stack([np.ones(len(fo)), Zfo])
            pred_ridge[fo] = Afo @ np.linalg.solve(Atr.T @ Atr + best_a * np.eye(Atr.shape[1]), Atr.T @ y[tr])

            # 2) Nested distance-weighted kNN
            best_k, best_s = 10, -1e9
            for k in (3, 5, 10, 20):
                pri = np.zeros(len(tr))
                for ifo in inner_folds:
                    itr = np.setdiff1d(np.arange(len(tr)), ifo)
                    Dm = cdist(Ztr[ifo], Ztr[itr])
                    nn = np.argsort(Dm, axis=1)[:, :k]
                    w = 1.0 / np.maximum(np.take_along_axis(Dm, nn, axis=1), 1e-6)
                    pri[ifo] = (w * y[tr][itr][nn]).sum(1) / w.sum(1)
                sc = 1.0 - np.sum((y[tr] - pri) ** 2) / np.sum((y[tr] - y[tr].mean()) ** 2)
                if sc > best_s:
                    best_s, best_k = sc, k
            Dm = cdist(Zfo, Ztr)
            nn = np.argsort(Dm, axis=1)[:, :best_k]
            w = 1.0 / np.maximum(np.take_along_axis(Dm, nn, axis=1), 1e-6)
            pred_knn[fo] = (w * y[tr][nn]).sum(1) / w.sum(1)

            # 3) Nested GP / RBF Kernel Ridge (centered y)
            ym = y[tr].mean()
            yc = y[tr] - ym
            best_gp, best_s = (0.2, 0.5), -1e9
            for gam in (0.05, 0.2, 0.5, 1.5):
                Kall = np.exp(-gam * cdist(Ztr, Ztr, "sqeuclidean"))
                for sn2 in (0.05, 0.2, 1.0, 5.0):
                    pri = np.zeros(len(tr))
                    for ifo in inner_folds:
                        itr = np.setdiff1d(np.arange(len(tr)), ifo)
                        Kii = Kall[np.ix_(itr, itr)] + sn2 * np.eye(len(itr))
                        Koi = Kall[np.ix_(ifo, itr)]
                        pri[ifo] = ym + Koi @ np.linalg.solve(Kii, yc[itr])
                    sc = 1.0 - np.sum((y[tr] - pri) ** 2) / np.sum((y[tr] - y[tr].mean()) ** 2)
                    if sc > best_s:
                        best_s, best_gp = sc, (gam, sn2)
            gam, sn2 = best_gp
            Ktr = np.exp(-gam * cdist(Ztr, Ztr, "sqeuclidean")) + sn2 * np.eye(len(tr))
            Kfo = np.exp(-gam * cdist(Zfo, Ztr, "sqeuclidean"))
            pred_gp[fo] = ym + Kfo @ np.linalg.solve(Ktr, yc)

            # 4) Nested Gradient-Boosted Depth-2 Trees
            best_nt, best_s = 50, -1e9
            for nt in (30, 80, 150):
                pri = np.zeros(len(tr))
                for ifo in inner_folds:
                    itr = np.setdiff1d(np.arange(len(tr)), ifo)
                    pri[ifo] = _fit_predict_depth2_gbm(Ztr[itr], y[tr][itr], Ztr[ifo], n_trees=nt, lr=0.04, min_leaf=6)
                sc = 1.0 - np.sum((y[tr] - pri) ** 2) / np.sum((y[tr] - y[tr].mean()) ** 2)
                if sc > best_s:
                    best_s, best_nt = sc, nt
            pred_gbm[fo] = _fit_predict_depth2_gbm(Ztr, y[tr], Zfo, n_trees=best_nt, lr=0.04, min_leaf=6)

        r2_fn = lambda yh: float(1.0 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
        surr_table[lv_name] = {
            "linear_ridge_fixed_1e3": float(surrogate_cv(Xlv, y, groups=g, ridge=1e-3)[0]["R2"]),
            "nested_ridge": r2_fn(pred_ridge),
            "nested_kNN": r2_fn(pred_knn),
            "nested_GP_RBF": r2_fn(pred_gp),
            "nested_GBM_depth2": r2_fn(pred_gbm),
        }

    # Jackknife of Omega ratio on 150 design cells and on Set B (44 cells)
    rng = np.random.default_rng(20261202)
    imx_des = int(Dn["R_Gpath"].idxmax())
    jack_des = {}
    for lv_name, cols in [("G1", ["f", "rhoI"]), ("G2", G2), ("E0", E0), ("E1", E1)]:
        Xlv = Dn[cols].values
        base = omega_sel(zscore(Xlv), y, 0.01, nperm=2000, rng=rng)["ratio"]
        jk = [omega_sel(zscore(np.delete(Xlv, i, axis=0)), np.delete(y, i), 0.01, nperm=500, rng=np.random.default_rng(i))["ratio"]
              for i in range(len(y))]
        jack_des[lv_name] = {
            "base_ratio": float(base),
            "jackknife_min": float(min(jk)),
            "jackknife_max": float(max(jk)),
            "without_max_Rpath_id178": float(jk[imx_des]),
        }

    BP = pd.read_csv(CAMP / "blind" / "blind_pf.csv")
    BP_B = BP[(BP["set"] == "A") & (BP["R_path"].notna())].reset_index(drop=True)
    imx_b = int(BP_B["R_path"].idxmax())
    yb = BP_B["R_path"].values
    Xb_g2 = BP_B[["f", "rhoI", "lnPmin"]].values
    base_b = omega_sel(zscore(Xb_g2), yb, 0.05, nperm=2000, rng=rng)["ratio"]
    jk_b = [omega_sel(zscore(np.delete(Xb_g2, i, axis=0)), np.delete(yb, i), 0.05, nperm=500, rng=np.random.default_rng(i))["ratio"]
            for i in range(len(yb))]

    # Six extraction combinations (dc in {0.85, 0.90, 0.95} x {16-neigh, 8-neigh}) on stored pf_fields.npz!
    PFF = np.load(CAMP / "pf_fields.npz")
    M = np.load(CAMP / "fields.npz")["mask"]
    d_all = PFF["d"] if "d" in PFF else None
    extr_sens = {}
    if d_all is not None:
        # Homogeneous reference path cost for each stencil
        xh = (np.arange(127) + 0.5) / 127.0
        dxh = (xh - 0.95 + 0.5) % 1.0 - 0.5
        strip_mask = (np.abs(dxh) < 1.0 / 127.0 + 1e-12)[:, None] * np.ones((1, 127), bool)
        for st_name, offs in [("16_neigh", HALF_OFFS), ("8_neigh", HALF_OFFS8)]:
            for dc in (0.85, 0.90, 0.95):
                rpaths = []
                pmins = []
                for idx in Dn.id.values:
                    Gc = np.where(M[int(idx)], 3.0, 1.0)
                    Gc = np.where(strip_mask, 0.98 * Gc, Gc)
                    cp = min_path(Gc, d_all[int(idx)] >= dc, offs=offs)
                    pm = min_path(Gc, np.ones((127, 127), bool), offs=offs)
                    rpaths.append(np.log(cp / 0.98))
                    pmins.append(np.log(pm / 0.98))
                rp = np.array(rpaths)
                pm = np.array(pmins)
                valid = np.isfinite(rp)
                om_e0 = omega_sel(zscore(Dn[E0].values[valid]), rp[valid], 0.01, nperm=1000, rng=np.random.default_rng(10))["ratio"]
                om_g2 = omega_sel(zscore(np.column_stack([Dn[["f", "rhoI"]].values[valid], pm[valid]])), rp[valid], 0.01, nperm=1000, rng=np.random.default_rng(11))["ratio"]
                r2_g2 = surrogate_cv(np.column_stack([Dn[["f", "rhoI"]].values[valid], pm[valid]]), rp[valid], groups=g[valid], ridge=1e-3)[0]["R2"]
                r2_e0 = surrogate_cv(Dn[E0].values[valid], rp[valid], groups=g[valid], ridge=1e-3)[0]["R2"]
                extr_sens[f"{st_name}_dc_{dc:.2f}"] = {
                    "n_defined": int(valid.sum()),
                    "max_abs_diff_vs_baseline": float(np.max(np.abs(rp[valid] - y[valid]))),
                    "spearman_vs_baseline": float(spearmanr(rp[valid], y[valid]).statistic),
                    "ratio_E0": float(om_e0),
                    "ratio_G2": float(om_g2),
                    "R2_LOCO_E0": float(r2_e0),
                    "R2_LOCO_G2": float(r2_g2),
                }

    out = {
        "nonlinear_surrogates_150": surr_table,
        "jackknife_150_design": {
            "max_Rpath_cell": {"id": int(Dn.loc[imx_des, "id"]), "family": str(Dn.loc[imx_des, "family"]),
                               "f_nom": float(Dn.loc[imx_des, "f_nom"]), "n": int(Dn.loc[imx_des, "n"]),
                               "R_path": float(Dn.loc[imx_des, "R_Gpath"])},
            "levels": jack_des,
        },
        "jackknife_SetB_G2_q5pct": {
            "n_cells": int(len(yb)),
            "max_Rpath_cell": {"bid": int(BP_B.loc[imx_b, "bid"]), "family": str(BP_B.loc[imx_b, "family"]),
                               "R_path": float(BP_B.loc[imx_b, "R_path"])},
            "base_ratio": float(base_b),
            "without_max_Rpath_bid67": float(jk_b[imx_b]),
            "jackknife_min": float(min(jk_b)),
            "jackknife_max": float(max(jk_b)),
        },
        "extraction_sensitivity_6combos": extr_sens,
    }
    (HERE / "rpath_reanalysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ============================================================================
# 7. Single-core wall-clock timings & algorithmic complexity (R1.11)
# ============================================================================
def run_timings(geoms):
    # Measure median wall-clock time over 5 single-core runs on representative multi-inclusion cell id=73 (16 disks) & id=190 (9 ellipses) at N=127 and N=255
    lam_m, mu_m = lame(1.0, 0.3)
    lam_i, mu_i = lame(10.0, 0.3)
    MATS = (lam_m, mu_m, lam_i, mu_i)
    rows = []

    for N in (127, 255):
        mask = rasterize(geoms[73], N)
        Gc = np.where(mask, 3.0, 1.0)
        sol_el = FFTElastic2D(N)
        lam = np.where(mask, lam_i, lam_m)
        mu = np.where(mask, mu_i, mu_m)
        x = (np.arange(N) + 0.5) / N
        X1, X2 = np.meshgrid(x, x, indexing="ij")
        d1 = (X1 - 0.5 / N + 0.5) % 1.0 - 0.5
        d2 = (X2 - 0.5 / N + 0.5) % 1.0 - 0.5
        K = ((d1 ** 2 + d2 ** 2) <= (1.5 * 0.025) ** 2).astype(float); K /= K.sum(); KH = np.fft.fft2(K)

        def bench(fn, reps=5):
            fn()  # warm-up
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            return float(np.median(ts))

        t_g1 = bench(lambda: (mask.mean(), interface_density(mask)), reps=15)
        t_gl = bench(lambda: (mask.mean(), interface_density(mask), ligament_amp(mask, 10.0, 0.025)[0]), reps=9)
        t_g2 = bench(lambda: min_path(Gc, np.ones((N, N), bool), offs=HALF_OFFS), reps=5)
        t_mks = bench(lambda: np.real(np.fft.ifft2(np.abs(np.fft.fft2(mask.astype(float) - mask.mean())) ** 2)), reps=15)

        st_el, ss_el, it_el, _ = sol_el.solve(lam, mu, (1.0, 0.0, 0.0), tol=1e-7, maxit=4000)
        t_fft_el = bench(lambda: sol_el.solve(lam, mu, (1.0, 0.0, 0.0), tol=1e-7, maxit=4000), reps=5)
        t_e1_rh = bench(lambda: analyze_state(mask, st_el, ss_el, MATS, (1.0, 0.0, 0.0), m=20, ell=0.025), reps=9)

        pf = PhaseFieldRVE(mask)
        t_j15_agg = bench(lambda: 0.5 * np.log(np.real(np.fft.ifft2(np.fft.fft2(pf.psi_plus(st_el) / pf.psic) * KH)).max()), reps=9)

        # Single full AT1 run on cell 73 at N=127 (and N=255 once)
        t0 = time.perf_counter()
        pf_run = PhaseFieldRVE(mask)
        res_pf, _, _ = pf_run.run()
        t_pf = float(time.perf_counter() - t0)

        rows.append({
            "N": N,
            "G1_ms": 1e3 * t_g1,
            "GL_ms": 1e3 * t_gl,
            "P_min_Dijkstra_ms": 1e3 * t_g2,
            "MKS_autocorr_ms": 1e3 * t_mks,
            "FFT_elastic_solve_ms": 1e3 * t_fft_el,
            "FFT_elastic_iters": int(it_el),
            "E1_and_RH_agg_ms": 1e3 * t_e1_rh,
            "J15_agg_ms": 1e3 * t_j15_agg,
            "Total_E1_plus_J15_ms": 1e3 * (t_fft_el + t_e1_rh + t_j15_agg),
            "AT1_phase_field_s": t_pf,
            "AT1_steps": int(res_pf["n_steps"]),
            "AT1_total_stag_iters": int(pf_run.stats["stag"]),
            "speedup_GL_vs_AT1": t_pf / t_gl,
            "speedup_E1_J15_vs_AT1": t_pf / (t_fft_el + t_e1_rh + t_j15_agg),
        })

    pd.DataFrame(rows).to_csv(HERE / "timings_complexity.csv", index=False)
    return rows


def main():
    t0 = time.time()
    print("[1/6] Reconstructing and verifying 216 analytical geometries...", flush=True)
    geoms = build_or_load_geoms()
    print("[2/6] Running R1.6 family counts & R2.F4 Fig. 9 verification...", flush=True)
    c16 = run_r1_6_and_r2_f4()
    print("      Fig.9 corr (180 vs 150):", c16["fig9_correlation"]["corr_180_inclusions_including_n1"],
          c16["fig9_correlation"]["corr_150_multi_inclusion_n_gt_1"], flush=True)
    print("[3/6] Running R1.10 & R2.S5 laminate closed-form vs FFT vs Q1 FEM benchmark...", flush=True)
    lam = run_laminate_benchmark(geoms)
    print("      Laminate f=16/127 h: R_H closed/FFT/Q1 =", lam[0]["R_H_closed"], lam[0]["R_H_FFT"], lam[0]["R_H_Q1_FEM"], flush=True)
    print("[4/6] Running R1.7 & R2.S3 nested LOCO, comparators, and Arm-B inclusion-size scaling...", flush=True)
    tcd = run_tcd_nested_and_comparators()
    print("      Nested LOCO R2 (both/mat/Tay):",
          tcd["J_r_both_phases_psic"]["r2_nested_loco"],
          tcd["J_r_matrix_only_psic"]["r2_nested_loco"],
          tcd["S_r_taylor_matrix_stress"]["r2_nested_loco"], flush=True)
    print("[5/6] Running R1.8 C1/C2 bootstrap, R1.5/R2.S2 sensitivity & 200-rep power, and R2.S4 R_path...", flush=True)
    c12 = run_c1_c2_analysis()
    noeff = run_cond_sensitivity_and_power()
    rpath = run_rpath_reanalysis()
    print("      Power 80% thresholds:", noeff["power_80pct_thresholds"], flush=True)
    print("      R_path nonlinear surrogates (All 11D):", rpath["nonlinear_surrogates_150"]["All_precritical_11D"], flush=True)
    print("[6/6] Running R1.11 wall-clock timings & complexity benchmark...", flush=True)
    tim = run_timings(geoms)
    for r in tim:
        print(f"      N={r['N']}: GL={r['GL_ms']:.2f} ms, E1+J1.5={r['Total_E1_plus_J15_ms']:.1f} ms, AT1={r['AT1_phase_field_s']:.2f} s "
              f"(speedup {r['speedup_GL_vs_AT1']:.0f}x / {r['speedup_E1_J15_vs_AT1']:.0f}x)", flush=True)
    print(f"Block 1 complete in {time.time() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
