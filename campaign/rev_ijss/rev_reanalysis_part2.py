#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast vectorized completion of Block 1:
  1. Add nested LOCO R2 on original 8-radius grid to tcd_nested_and_comparators.json
  2. Vectorized 200-rep Monte Carlo power calibration + H3/H4b bounds
  3. Crack-path cost reanalysis (nonlinear surrogates, jackknife, 6 extraction stencils)
  4. Single-core wall-clock timings & complexity table
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
sys.path.insert(0, str(CAMP))
sys.path.insert(0, str(HERE))

from v09_stats import zscore, pair_index
from rev_reanalysis import (
    _local_pair_swap,
    run_rpath_reanalysis,
    run_timings,
)


def add_8grid_nested_tcd():
    tcd_path = HERE / "tcd_nested_and_comparators.json"
    comp = json.loads(tcd_path.read_text(encoding="utf-8"))
    df_c = pd.read_csv(HERE / "tcd_comparators_150.csv")
    X = pd.read_csv(CAMP / "pf_descriptors.csv").sort_values("id").reset_index(drop=True)
    Dn = X[(X.family != "laminate") & (X.n > 1)].reset_index(drop=True)
    E1 = ["f", "e11_m", "e22_m", "e12_m", "Jgap_m", "Jgap_i"]
    XE1 = Dn[E1].values
    y = Dn["R_sigma"].values
    g = Dn["cell"].values
    folds = [np.flatnonzero(g == u) for u in np.unique(g)]
    FAC8 = [0, 0.5, 1, 1.5, 2, 2.5, 3, 4]

    for prefix, key in [("J_both", "J_r_both_phases_psic"),
                        ("J_mat", "J_r_matrix_only_psic"),
                        ("S_tay", "S_r_taylor_matrix_stress")]:
        pred_n8 = np.zeros(len(y))
        chosen8 = []
        for fo in folds:
            tr = np.setdiff1d(np.arange(len(y)), fo)
            inner_folds = [np.flatnonzero(g[tr] == u) for u in np.unique(g[tr])]
            best_a, best_s = None, -1e9
            for a in FAC8:
                col = df_c[f"{prefix}_{a:g}"].values
                Xtr = np.column_stack([XE1[tr], col[tr]])
                pri = np.zeros(len(tr))
                for ifo in inner_folds:
                    itr = np.setdiff1d(np.arange(len(tr)), ifo)
                    mu, sd = Xtr[itr].mean(0), Xtr[itr].std(0)
                    Ai = np.column_stack([np.ones(len(itr)), (Xtr[itr] - mu) / sd])
                    Ao = np.column_stack([np.ones(len(ifo)), (Xtr[ifo] - mu) / sd])
                    ci = np.linalg.solve(Ai.T @ Ai + 1e-3 * np.eye(Ai.shape[1]), Ai.T @ y[tr][itr])
                    pri[ifo] = Ao @ ci
                sc = 1.0 - np.sum((y[tr] - pri) ** 2) / np.sum((y[tr] - y[tr].mean()) ** 2)
                if sc > best_s:
                    best_s, best_a = sc, a
            chosen8.append(best_a)
            col = df_c[f"{prefix}_{best_a:g}"].values
            Xfull = np.column_stack([XE1, col])
            mu, sd = Xfull[tr].mean(0), Xfull[tr].std(0)
            Atr = np.column_stack([np.ones(len(tr)), (Xfull[tr] - mu) / sd])
            Afo = np.column_stack([np.ones(len(fo)), (Xfull[fo] - mu) / sd])
            c = np.linalg.solve(Atr.T @ Atr + 1e-3 * np.eye(Atr.shape[1]), Atr.T @ y[tr])
            pred_n8[fo] = Afo @ c
        comp[key]["r2_nested_loco_8grid"] = float(1.0 - np.sum((y - pred_n8) ** 2) / np.sum((y - y.mean()) ** 2))
        comp[key]["chosen_radii_8grid"] = {str(k): int(v) for k, v in pd.Series(chosen8).value_counts().items()}
    tcd_path.write_text(json.dumps(comp, indent=2), encoding="utf-8")
    return comp


def run_fast_power_and_bounds():
    X = (pd.read_csv(CAMP / "v06_desc.csv")[["id", "A_lig"]]
         .merge(pd.read_csv(CAMP / "pf_descriptors.csv"), on="id")
         .merge(pd.read_csv(CAMP / "v09_fields.csv"), on="id")
         .sort_values("id").reset_index(drop=True))
    Dn = X[(X.family != "laminate") & (X.n > 1)].reset_index(drop=True)
    E0 = ["f", "e11_m", "e22_m", "e12_m"]
    GAPS = ["Jgap_m", "Jgap_i"]
    COV = [f"{c}_{t}" for t in ("m", "i") for c in ("c11", "c22", "c12", "c1122", "c1112", "c2212")]

    pow_setups = [
        ("gaps_to_hazard", Dn[E0].values, Dn[GAPS].values, Dn["lnB"].values, [0.08, 0.15, 0.50]),
        ("cov_to_hazard", Dn[E0].values, Dn[COV].values, Dn["lnB"].values, [0.15, 0.50]),
        ("gaps_to_strength", Dn[E0].values, Dn[GAPS].values, Dn["R_sigma"].values, [0.01]),
    ]
    lambdas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.2]
    rng = np.random.default_rng(20261202)
    n_rep = 200
    B_in = 199
    II, JJ = pair_index(len(Dn))
    nq = int(np.ceil(0.01 * len(II) - 1e-9))

    pow_rows = []
    for sname, Xk, eta, R_real, noises in pow_setups:
        Zk = zscore(Xk)
        Zeta = zscore(eta)
        d_Zk_sq = pdist(Zk, "sqeuclidean")
        Dk = squareform(np.sqrt(d_Zk_sq))
        np.fill_diagonal(Dk, np.inf)

        # Observed selected pair indices
        d_obs = np.sqrt(d_Zk_sq + pdist(Zeta, "sqeuclidean"))
        dcut_obs = np.partition(d_obs, nq - 1)[nq - 1]
        sel_obs = np.flatnonzero(d_obs <= dcut_obs + 1e-12)
        Io, Jo = II[sel_obs], JJ[sel_obs]

        # Precompute 200 * 199 independent local-swap pair index selections? Even faster:
        # generate a pool of 2000 independent local-swap selections (exact iid conditional draws!)
        # and sample (200, 199) indices from them (or generate 4000)! Let's generate 2500 exact swaps!
        n_pool = 2500
        pool_I, pool_J = [], []
        for _ in range(n_pool):
            ep = _local_pair_swap(Zeta, Dk, 5, rng)
            db = np.sqrt(d_Zk_sq + pdist(ep, "sqeuclidean"))
            dc = np.partition(db, nq - 1)[nq - 1]
            sb = np.flatnonzero(db <= dc + 1e-12)
            # pad/truncate to exact length or evaluate directly
            pool_I.append(II[sb])
            pool_J.append(JJ[sb])

        A0 = np.column_stack([np.ones(len(R_real)), Zk])
        f_base = A0 @ np.linalg.lstsq(A0, R_real, rcond=None)[0]
        res_eta = Zeta - A0 @ np.linalg.lstsq(A0, Zeta, rcond=None)[0]
        u_sig = zscore(res_eta).mean(axis=1)
        u_sig = (u_sig - u_sig.mean()) / u_sig.std()
        sd_R = float(R_real.std())

        for sigma_eps in noises:
            for lam in lambdas:
                sig_part = f_base + (lam * sd_R) * u_sig
                var_share = float(((lam * sd_R) ** 2) / (np.var(sig_part) + sigma_eps ** 2)) if lam > 0 else 0.0
                # Generate all 200 synthetic y vectors at once: shape (200, 150)
                Y_syn = sig_part[None, :] + rng.normal(0.0, sigma_eps, size=(n_rep, len(R_real)))
                obs_diffs = np.abs(Y_syn[:, Io] - Y_syn[:, Jo])
                obs_max = obs_diffs.max(axis=1)
                obs_mean = obs_diffs.mean(axis=1)

                # Evaluate all 2500 pool swaps on all 200 Y_syn vectors: shape (200, 2500)
                null_max_all = np.empty((n_rep, n_pool))
                null_mean_all = np.empty((n_rep, n_pool))
                for b in range(n_pool):
                    df_b = np.abs(Y_syn[:, pool_I[b]] - Y_syn[:, pool_J[b]])
                    null_max_all[:, b] = df_b.max(axis=1)
                    null_mean_all[:, b] = df_b.mean(axis=1)

                # For each rep r in 0..199, draw B_in = 199 distinct null indices
                rej_max, rej_mean = 0, 0
                for r in range(n_rep):
                    b_idx = rng.choice(n_pool, size=B_in, replace=False)
                    pm = (1 + np.sum(null_max_all[r, b_idx] <= obs_max[r])) / (1 + B_in)
                    pme = (1 + np.sum(null_mean_all[r, b_idx] <= obs_mean[r])) / (1 + B_in)
                    rej_max += (pm <= 0.05)
                    rej_mean += (pme <= 0.05)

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
                    frac = (0.80 - p[k - 1]) / max(p[k] - p[k - 1], 1e-9)
                    out_t[lbl] = float(v[k - 1] + frac * (v[k] - v[k - 1]))
        thresh80[f"{sname}_noise_{nz}"] = out_t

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


if __name__ == "__main__":
    t0 = time.time()
    print("3) Running vectorized R_path nonlinear surrogates, jackknife, and 6-stencil extraction check...", flush=True)
    rp = run_rpath_reanalysis()
    print("   R_path nonlinear surrogates:", json.dumps(rp["nonlinear_surrogates_150"], indent=2), flush=True)
    print("4) Running single-core timings & complexity benchmark...", flush=True)
    geoms = json.loads((HERE / "geoms_216.json").read_text(encoding="utf-8"))
    tim = run_timings(geoms)
    print("   Timings:", tim, flush=True)
    print(f"All Block 1 outputs complete in {time.time() - t0:.1f} s!", flush=True)
