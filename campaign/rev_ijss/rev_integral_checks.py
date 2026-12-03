#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Runs all verification checks requested in `Revision_integral_IJSS.tex`:
  1. Mechanics-preserving (Hill-Mandel consistent) conditional permutation test for Jensen gaps:
     swapping the dimensionless matrix fluctuation share t_i = f_{m,i} * Delta_{m,i} / D_i
     among k_nn=5 nearest E0 neighbours and reconstructing
       Delta'_{m,i} = t_j * D_i / f_{m,i},   Delta'_{i,i} = (1 - t_j) * D_i / f_{i,i},
     preserving f_{m,i} Delta'_{m,i} + f_{i,i} Delta'_{i,i} == D_i to machine precision!
  2. Strict fold-internal standardization & fold-internal MKS PCA/SVD vs v0.9 global z-score
     across all rows of Table 4 (R_H) and Table 5 (R_sigma, R_path), plus full OOF ledger CSV.
  3. Intermediate critical-distance comparator J_r^{centre m} (centres restricted to x in Y_m,
     averaging psi^+/psi_c over the full two-phase disk D_r(x)) to separate centre restriction
     from integration-domain restriction.
  4. Exact homogeneous peak arithmetic, hazard counterexample IDs & d_E1 across N=127,255,381,
     and parallel laminate Q1 precision check.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
sys.path.insert(0, str(CAMP))
sys.path.insert(0, str(HERE))

from fft_rve import FFTElastic2D, lame
from pf_fft import PhaseFieldRVE


def zscore(X):
    X = np.atleast_2d(np.asarray(X, float))
    if X.shape[0] == 1:
        X = X.T
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 1e-12, sd, 1.0)


def pair_index(n):
    return np.triu_indices(n, k=1)


def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    cur = 0.0
    for k, idx in enumerate(order):
        cur = max(cur, (m - k) * p[idx])
        adj[idx] = min(1.0, cur)
    return adj


def check_homogeneous_exact():
    nu = 0.3
    lam_m, mu_m = lame(1.0, nu)
    M_m = lam_m + 2.0 * mu_m  # exact 35/26 = 1.3461538461538463
    ell = 0.025
    Gc_strip = 0.98
    kres = 1e-3
    base = np.sqrt(3.0 * Gc_strip * M_m / (8.0 * ell))
    sig_hom = (1.0 + kres) * base
    print(f"[1] Homogeneous analytical: M_m={M_m:.10f} (35/26={35/26:.10f}), sqrt(...)={base:.10f}, (1+k_r)*sqrt(...)={sig_hom:.10f}")
    return {"M_m": M_m, "sqrt_term": float(base), "sig_peak_hom_exact": float(sig_hom)}


def _load_full_df():
    return (pd.read_csv(CAMP / "v06_desc.csv")[["id", "lig_min", "A_lig"]]
            .merge(pd.read_csv(CAMP / "pf_descriptors.csv"), on="id")
            .merge(pd.read_csv(CAMP / "v09_fields.csv"), on="id")
            .merge(pd.read_csv(CAMP / "v09_J15.csv"), on="id")
            .sort_values("id").reset_index(drop=True))


def run_hill_mandel_jensen_swap(rng_seed=20261203, B=2000, k_nn=5, q=0.01):
    """Compare raw (Delta_m, Delta_i) local swap vs Hill-Mandel-consistent share t_i swap."""
    df = _load_full_df()
    Dn = df[(df["family"] != "laminate") & (df["n"] > 1)].reset_index(drop=True)

    f_i = Dn["f"].values
    f_m = 1.0 - f_i
    dm = Dn["Jgap_m"].values
    di = Dn["Jgap_i"].values
    D_tot = f_m * dm + f_i * di

    # Verify Hill-Mandel identity defect on 150 multi-inclusion cells!
    lam_m, mu_m = lame(1.0, 0.3)
    lam_inc, mu_inc = 10.0 * lam_m, 10.0 * mu_m
    def W_quad(e11, e22, e12, lam, mu):
        return 0.5 * lam * (e11 + e22) ** 2 + mu * (e11 ** 2 + e22 ** 2 + 2.0 * e12 ** 2)
    M_m = lam_m + 2.0 * mu_m
    Wref = 0.5 * M_m
    e11_m, e22_m, e12_m = Dn["e11_m"].values, Dn["e22_m"].values, Dn["e12_m"].values
    e11_i = (1.0 - f_m * e11_m) / f_i
    e22_i = (-f_m * e22_m) / f_i
    e12_i = (-f_m * e12_m) / f_i
    D_from_E0 = Dn["W_HM"].values - (
        f_m * W_quad(e11_m, e22_m, e12_m, lam_m, mu_m)
        + f_i * W_quad(e11_i, e22_i, e12_i, lam_inc, mu_inc)
    ) / Wref
    hm_defect = float(np.max(np.abs(D_tot - D_from_E0)))
    print(f"[2] Hill-Mandel fluctuation identity max defect across 150 cells: {hm_defect:.3e}; min D_i = {D_tot.min():.6e}")
    assert np.all(D_tot > 1e-6), "Unexpected zero D_i in multi-inclusion cells!"

    t_share = (f_m * dm) / D_tot  # strictly in (0, 1)

    Xk = Dn[["f", "e11_m", "e22_m", "e12_m"]].values
    eta_raw = np.column_stack([dm, di])

    targets = {
        "P1_gaps_hazard": Dn["lnB"].values,
        "P3_gaps_strength": Dn["R_sigma"].values,
        "X1_posctrl_Wm": Dn["Wph_m"].values,
        "X5_gaps_path": Dn["R_Gpath"].values,
    }

    def eval_test(R, metric="euclidean", mode="hm_share"):
        rng = np.random.default_rng(rng_seed)
        if metric == "euclidean":
            trans = zscore
        else:
            def trans(X):
                Z = zscore(X)
                U, s, _ = np.linalg.svd(Z, full_matrices=False)
                keep = s > 1e-8 * s.max()
                return U[:, keep] * np.sqrt(len(Z))

        Zk = trans(Xk)
        Dk = squareform(pdist(Zk))
        np.fill_diagonal(Dk, np.inf)
        nbrs = []
        for i in range(len(R)):
            order = np.argsort(Dk[i], kind="stable")
            ties = np.flatnonzero(Dk[i] <= 1e-12)
            nbrs.append(np.unique(np.r_[ties, order[:k_nn]]))

        II, JJ = pair_index(len(R))
        dR = np.abs(R[II] - R[JJ])

        def stat_of(eta_mat):
            Zf = trans(np.column_stack([Xk, eta_mat]))
            d = pdist(Zf)
            nq = int(np.ceil(q * len(d) - 1e-9))
            dcut = np.partition(d, nq - 1)[nq - 1]
            sel = d <= dcut + 1e-12
            return float(dR[sel].max()), float(dR[sel].mean())

        obs_max, obs_mean = stat_of(eta_raw)
        null_max, null_mean = np.zeros(B), np.zeros(B)
        max_id_err = 0.0
        for b in range(B):
            perm = np.arange(len(R))
            free = np.ones(len(R), bool)
            for i in rng.permutation(len(R)):
                if not free[i]:
                    continue
                cand = [j for j in nbrs[i] if free[j] and j != i]
                if not cand:
                    continue
                j = cand[rng.integers(len(cand))]
                free[i] = free[j] = False
                if rng.random() < 0.5:
                    perm[i], perm[j] = j, i
            if mode == "hm_share":
                t_p = t_share[perm]
                dm_p = (t_p * D_tot) / f_m
                di_p = ((1.0 - t_p) * D_tot) / f_i
                eta_p = np.column_stack([dm_p, di_p])
                max_id_err = max(max_id_err, float(np.max(np.abs(f_m * dm_p + f_i * di_p - D_tot))))
            else:
                eta_p = eta_raw[perm]
                max_id_err = max(max_id_err, float(np.max(np.abs(f_m * eta_p[:, 0] + f_i * eta_p[:, 1] - D_tot))))
            null_max[b], null_mean[b] = stat_of(eta_p)

        return {
            "kappa_max": float(obs_max / null_max.mean()),
            "p_max": float((1 + np.sum(null_max <= obs_max + 1e-12)) / (B + 1)),
            "kappa_mean": float(obs_mean / null_mean.mean()),
            "p_mean": float((1 + np.sum(null_mean <= obs_mean + 1e-12)) / (B + 1)),
            "max_hm_identity_violation": max_id_err,
        }

    out = {"hm_identity_defect_observed": hm_defect, "min_D_tot": float(D_tot.min()), "tests": {}}
    for tname, R in targets.items():
        out["tests"][tname] = {
            "hm_share_euclidean": eval_test(R, "euclidean", "hm_share"),
            "hm_share_mahalanobis": eval_test(R, "mahalanobis", "hm_share"),
            "raw_pair_euclidean": eval_test(R, "euclidean", "raw_pair"),
        }
        print(f"  {tname:18s} | HM-share Euc: kappa={out['tests'][tname]['hm_share_euclidean']['kappa_max']:.3f} (p={out['tests'][tname]['hm_share_euclidean']['p_max']:.3f}), mean={out['tests'][tname]['hm_share_euclidean']['kappa_mean']:.3f} (p={out['tests'][tname]['hm_share_euclidean']['p_mean']:.3f}) | Mahal: kappa={out['tests'][tname]['hm_share_mahalanobis']['kappa_max']:.3f} (p={out['tests'][tname]['hm_share_mahalanobis']['p_max']:.3f}) | HM defect={out['tests'][tname]['hm_share_euclidean']['max_hm_identity_violation']:.2e} vs raw defect={out['tests'][tname]['raw_pair_euclidean']['max_hm_identity_violation']:.2e}")

    return out


def check_fold_internal_loco_and_mks():
    """Compare v0.9 pre-standardized LOCO vs strict fold-internal z-score & fold-internal MKS PCA/SVD."""
    df = _load_full_df()
    has_fields = (CAMP / "fields.npz").exists()
    if has_fields:
        masks = np.load(CAMP / "fields.npz")["mask"]
        s2_maps = []
        for cid in range(len(df)):
            m = masks[cid].astype(float)
            dm = m - m.mean()
            F = np.fft.fft2(dm)
            ac = np.real(np.fft.ifft2(F * np.conj(F))) / (m.shape[0] * m.shape[1])
            ac_s = np.fft.fftshift(ac)
            c0 = m.shape[0] // 2
            patch = ac_s[c0 - 31 : c0 + 32, c0 - 31 : c0 + 32].ravel()
            s2_maps.append(patch)
        S2_all = np.array(s2_maps)
    else:
        S2_all = None

    def loco_compare(sub_df, S2_sub, cols_or_mks, target_col, alpha=1e-3):
        y = sub_df[target_col].values
        g = sub_df["cell"].values
        folds = [np.flatnonzero(g == u) for u in np.unique(g)]

        if cols_or_mks == "MKS10":
            X_v09 = sub_df[[f"pc{k}" for k in range(1, 11)]].values if "pc1" in sub_df.columns else None
            if X_v09 is None:
                mtr = S2_all.mean(0)
                _, _, Vt_all = np.linalg.svd(S2_all - mtr, full_matrices=False)
                X_v09 = (S2_sub - mtr) @ Vt_all[:10].T
        else:
            X_v09 = sub_df[cols_or_mks].values
        # Explicit v0.9 pre-standardized baseline (z-scored across sub_df before splitting)
        keep0 = X_v09.std(0) > 1e-12
        Z0 = (X_v09[:, keep0] - X_v09[:, keep0].mean(0)) / X_v09[:, keep0].std(0)
        A0 = np.column_stack([np.ones(len(y)), Z0])
        pr_0 = np.zeros(len(y))
        for fo in folds:
            tr = np.setdiff1d(np.arange(len(y)), fo)
            reg0 = alpha * np.eye(A0.shape[1]); reg0[0, 0] = 0.0
            pr_0[fo] = A0[fo] @ np.linalg.solve(A0[tr].T @ A0[tr] + reg0, A0[tr].T @ y[tr])
        r2_v09 = float(1.0 - np.sum((y - pr_0) ** 2) / np.sum((y - y.mean()) ** 2))

        pr_in = np.zeros(len(y))
        for fo in folds:
            tr = np.setdiff1d(np.arange(len(y)), fo)
            if cols_or_mks == "MKS10":
                mtr = S2_sub[tr].mean(0)
                _, _, Vt = np.linalg.svd(S2_sub[tr] - mtr, full_matrices=False)
                Xtr = (S2_sub[tr] - mtr) @ Vt[:10].T
                Xfo = (S2_sub[fo] - mtr) @ Vt[:10].T
            else:
                Xtr = X_v09[tr]
                Xfo = X_v09[fo]
            mu = Xtr.mean(0)
            sd = np.where(Xtr.std(0) > 1e-12, Xtr.std(0), 1.0)
            Ztr = (Xtr - mu) / sd
            Zfo = (Xfo - mu) / sd
            Atr = np.column_stack([np.ones(len(tr)), Ztr])
            Afo = np.column_stack([np.ones(len(fo)), Zfo])
            reg = alpha * np.eye(Atr.shape[1]); reg[0, 0] = 0.0
            c_fix = np.linalg.solve(Atr.T @ Atr + reg, Atr.T @ y[tr])
            pr_in[fo] = Afo @ c_fix
        r2_in = float(1.0 - np.sum((y - pr_in) ** 2) / np.sum((y - y.mean()) ** 2))
        return r2_v09, r2_in, pr_in

    Dn = df[(df["family"] != "laminate") & (df["n"] > 1)].reset_index(drop=True)
    S2_150 = S2_all[(df["family"].values != "laminate") & (df["n"].values > 1)] if S2_all is not None else None

    COV_COLS = [f"{c}_{t}" for t in ("m", "i") for c in ("c11", "c22", "c12", "c1122", "c1112", "c2212")]
    SPL_COLS = ["trp_mu_m", "trp_sd_m", "dev_mu_m", "dev_sd_m", "trp_mu_i", "trp_sd_i", "dev_mu_i", "dev_sd_i"]
    ladders = {
        "G0": ["f"],
        "G1": ["f", "rhoI"],
        "GL": ["f", "rhoI", "A_lig"],
        "G2": ["f", "rhoI", "lnPmin"],
        "E0": ["f", "e11_m", "e22_m", "e12_m"],
        "E1": ["f", "e11_m", "e22_m", "e12_m", "Jgap_m", "Jgap_i"],
        "E0+cov": ["f", "e11_m", "e22_m", "e12_m"] + COV_COLS,
        "E0+split": ["f", "e11_m", "e22_m", "e12_m"] + SPL_COLS,
        "MKS10": "MKS10",
        "E1+R_H": ["f", "e11_m", "e22_m", "e12_m", "Jgap_m", "Jgap_i", "lnB"],
        "E1+J15": ["f", "e11_m", "e22_m", "e12_m", "Jgap_m", "Jgap_i", "J15"],
    }

    print("\n[3] Comparison: v0.9 LOCO vs Strict Fold-Internal LOCO (150 multi-inclusion cells):")
    comp_rows = []
    oof_records = []
    for lname, cols in ladders.items():
        if lname == "MKS10" and S2_150 is None:
            continue
        for tgt in ["lnB", "R_sigma", "R_Gpath"]:
            r_v09, r_in, pr = loco_compare(Dn, S2_150, cols, tgt)
            comp_rows.append({"level": lname, "target": tgt, "R2_v09_global_z": r_v09, "R2_strict_fold_internal": r_in, "diff": r_in - r_v09})
            if abs(r_in - r_v09) > 0.004:
                print(f"  DIFF > 0.004: {lname:10s} {tgt:8s}: v0.9={r_v09:.4f} vs strict_fold={r_in:.4f} (diff={r_in-r_v09:+.4f})")
            else:
                print(f"  OK          : {lname:10s} {tgt:8s}: v0.9={r_v09:.4f} vs strict_fold={r_in:.4f} (diff={r_in-r_v09:+.4f})")
            if lname in ("E0", "E1", "GL", "G2", "E1+J15"):
                for k_row in range(len(Dn)):
                    oof_records.append({
                        "id": int(Dn.loc[k_row, "id"]),
                        "cell": str(Dn.loc[k_row, "cell"]),
                        "family": str(Dn.loc[k_row, "family"]),
                        "descriptor": lname,
                        "target": tgt,
                        "y_obs": float(Dn.loc[k_row, tgt]),
                        "y_pred_strict_fold": float(pr[k_row]),
                    })

    # Also check all 216 cells for Table 4 (R_H)!
    print("\n[3b] All 216 cells for R_H:")
    for lname in ["G0", "G1", "E0", "E1", "E0+cov", "E0+split", "MKS10"]:
        if lname == "MKS10" and S2_all is None:
            continue
        r_v09, r_in, _ = loco_compare(df, S2_all, ladders[lname], "lnB")
        print(f"  216 R_H {lname:10s}: v0.9={r_v09:.4f} vs strict_fold={r_in:.4f} (diff={r_in-r_v09:+.4f})")

    pd.DataFrame(oof_records).to_csv(HERE / "oof_predictions_150.csv", index=False)
    return comp_rows


def _solve_one_cm(args):
    mask, Khats, H0, FAC = args
    N = mask.shape[0]
    lam_m, mu_m = lame(1.0, 0.3)
    lam_i, mu_i = 10.0 * lam_m, 10.0 * mu_m
    sol = FFTElastic2D(N)
    mat = ~mask
    lam = np.where(mask, lam_i, lam_m)
    mu = np.where(mask, mu_i, mu_m)
    (e11, e22, e12), _, _, _ = sol.solve(lam, mu, (1.0, 0.0, 0.0), tol=1e-7, maxit=4000)
    pf = PhaseFieldRVE(mask)
    rat = pf.psi_plus((e11, e22, e12)) / pf.psic
    f_rat = np.fft.fft2(rat)
    rcm = {}
    for a in FAC:
        if a == 0.0:
            rcm[a] = 0.5 * float(np.log(rat[mat].max())) - H0
        else:
            conv_both = np.real(np.fft.ifft2(f_rat * Khats[a]))
            rcm[a] = 0.5 * float(np.log(conv_both[mat].max())) - H0
    return rcm


def run_intermediate_tcd_comparator():
    """Evaluate J_r^{centre m}: centres restricted to x in Y_m, full two-phase disk D_r(x)!"""
    if not (CAMP / "fields.npz").exists():
        print("\n[4] fields.npz not present in lightweight repo clone — reading precomputed tcd_centre_m from rev_integral_audit.json")
        if (HERE / "rev_integral_audit.json").exists():
            return json.loads((HERE / "rev_integral_audit.json").read_text(encoding="utf-8")).get("tcd_centre_m", {})
        return {}
    from concurrent.futures import ProcessPoolExecutor
    df = _load_full_df()
    Dn = df[(df["family"] != "laminate") & (df["n"] > 1)].reset_index(drop=True)
    M = np.load(CAMP / "fields.npz")["mask"]

    N = 127
    ell = 0.025
    pf_hom = PhaseFieldRVE(np.zeros((N, N), bool))
    H0 = 0.5 * float(np.log((pf_hom.psi_plus((np.ones((N, N)), np.zeros((N, N)), np.zeros((N, N)))) / pf_hom.psic).max()))

    FAC = [0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
    g1 = np.arange(N) - N // 2
    X, Y = np.meshgrid(g1, g1, indexing="ij")
    Rgrid = np.hypot(X, Y) / N
    Khats = {}
    for a in FAC:
        if a > 0:
            ker = (Rgrid <= a * ell + 1e-12).astype(float)
            ker /= ker.sum()
            Khats[a] = np.fft.fft2(np.fft.ifftshift(ker))

    # Also verify homogeneous value at r = 1.5 ell!
    rat_hom = pf_hom.psi_plus((np.ones((N, N)), np.zeros((N, N)), np.zeros((N, N)))) / pf_hom.psic
    J15_hom = 0.5 * float(np.log(np.real(np.fft.ifft2(np.fft.fft2(rat_hom) * Khats[1.5])).max())) - H0
    print(f"\n[4] Homogeneous control check: H0={H0:.8f}, J_0^hom=0.0, J_{{1.5ell}}^hom={J15_hom:.8f}")

    tasks = [(M[int(idx)], Khats, H0, FAC) for idx in Dn["id"].values]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows_cm = list(ex.map(_solve_one_cm, tasks))

    JCM = pd.DataFrame(rows_cm)
    E1 = ["f", "e11_m", "e22_m", "e12_m", "Jgap_m", "Jgap_i"]
    XE1 = Dn[E1].values
    y = Dn["R_sigma"].values
    g = Dn["cell"].values
    folds = [np.flatnonzero(g == u) for u in np.unique(g)]

    curve = {}
    for a in FAC:
        Xfull = np.column_stack([XE1, JCM[a].values])
        pr = np.zeros(len(y))
        for fo in folds:
            tr = np.setdiff1d(np.arange(len(y)), fo)
            mu, sd = Xfull[tr].mean(0), Xfull[tr].std(0)
            Atr = np.column_stack([np.ones(len(tr)), (Xfull[tr] - mu) / sd])
            Afo = np.column_stack([np.ones(len(fo)), (Xfull[fo] - mu) / sd])
            reg = 1e-3 * np.eye(Atr.shape[1]); reg[0, 0] = 0.0
            c = np.linalg.solve(Atr.T @ Atr + reg, Atr.T @ y[tr])
            pr[fo] = Afo @ c
        curve[str(a)] = float(1.0 - np.sum((y - pr) ** 2) / np.sum((y - y.mean()) ** 2))

    def nested_r2(grid_list):
        pr_n = np.zeros(len(y))
        chosen = []
        for fo in folds:
            tr = np.setdiff1d(np.arange(len(y)), fo)
            in_folds = [np.flatnonzero(g[tr] == u) for u in np.unique(g[tr])]
            best_a, best_s = None, -1e9
            for a in grid_list:
                Xtr = np.column_stack([XE1[tr], JCM[a].values[tr]])
                pri = np.zeros(len(tr))
                for ifo in in_folds:
                    itr = np.setdiff1d(np.arange(len(tr)), ifo)
                    mu, sd = Xtr[itr].mean(0), Xtr[itr].std(0)
                    Ai = np.column_stack([np.ones(len(itr)), (Xtr[itr] - mu) / sd])
                    Ao = np.column_stack([np.ones(len(ifo)), (Xtr[ifo] - mu) / sd])
                    reg = 1e-3 * np.eye(Ai.shape[1]); reg[0, 0] = 0.0
                    ci = np.linalg.solve(Ai.T @ Ai + reg, Ai.T @ y[tr][itr])
                    pri[ifo] = Ao @ ci
                sc = 1.0 - np.sum((y[tr] - pri) ** 2) / np.sum((y[tr] - y[tr].mean()) ** 2)
                if sc > best_s:
                    best_s, best_a = sc, a
            chosen.append(best_a)
            Xf = np.column_stack([XE1, JCM[best_a].values])
            mu, sd = Xf[tr].mean(0), Xf[tr].std(0)
            Atr = np.column_stack([np.ones(len(tr)), (Xf[tr] - mu) / sd])
            Afo = np.column_stack([np.ones(len(fo)), (Xf[fo] - mu) / sd])
            reg = 1e-3 * np.eye(Atr.shape[1]); reg[0, 0] = 0.0
            cf = np.linalg.solve(Atr.T @ Atr + reg, Atr.T @ y[tr])
            pr_n[fo] = Afo @ cf
        return float(1.0 - np.sum((y - pr_n) ** 2) / np.sum((y - y.mean()) ** 2)), chosen

    r2_8, ch8 = nested_r2([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    r2_10, ch10 = nested_r2(FAC)
    Zcm = zscore(np.column_stack([XE1, JCM[1.5].values]))
    d_cm = pdist(Zcm)
    nq = int(np.ceil(0.01 * len(d_cm) - 1e-9))
    sel = d_cm <= np.partition(d_cm, nq - 1)[nq - 1] + 1e-12
    II, JJ = pair_index(len(y))
    obs = float(np.max(np.abs(y[II[sel]] - y[JJ[sel]])))
    rng = np.random.default_rng(42)
    nulls = np.array([np.max(np.abs(rng.permutation(y)[II[sel]] - y[JJ[sel]])) for _ in range(2000)])
    # exact symmetric permutation of y:
    rng = np.random.default_rng(42)
    nulls = np.empty(2000)
    for b in range(2000):
        yp = rng.permutation(y)
        nulls[b] = np.max(np.abs(yp[II[sel]] - yp[JJ[sel]]))
    rat_15 = obs / float(nulls.mean())
    print(f"  Intermediate J_r^(centre m) (x in Y_m, full two-phase D_r): R2(1.5ell)={curve['1.5']:.4f}, nested8={r2_8:.4f} ({pd.Series(ch8).value_counts().to_dict()}), nested10={r2_10:.4f} ({pd.Series(ch10).value_counts().to_dict()}), ratio(1.5ell)={rat_15:.4f}")
    return {"J15_hom": J15_hom, "curve": curve, "r2_nested_8": r2_8, "r2_nested_10": r2_10, "ratio_1.5": float(rat_15)}


def check_hazard_cex_ids_and_q1():
    """Find exact cell IDs and d_E1 across N=127, 255, 381 for the hazard counterexample pair (Fig. 5) & Q1 laminate."""
    C = pd.read_csv(CAMP / "campaign_results.csv")
    E1 = ["f", "e11_m", "e22_m", "e12_m", "Jgap_m", "Jgap_i"]
    Z = zscore(C[E1].values)
    D = squareform(pdist(Z))
    II, JJ = pair_index(len(C))
    d = pdist(Z)
    nq = int(np.ceil(0.01 * len(d) - 1e-9))
    sel = d <= np.partition(d, nq - 1)[nq - 1] + 1e-12
    dRH = np.abs(C["lnB"].values[II] - C["lnB"].values[JJ])
    idx_max = np.flatnonzero(sel)[np.argmax(dRH[sel])]
    i_a, i_b = int(II[idx_max]), int(JJ[idx_max])
    print(f"\n[5] Hazard E1 counterexample pair: id_A={C.loc[i_a,'id']} ({C.loc[i_a,'cell']}), id_B={C.loc[i_b,'id']} ({C.loc[i_b,'cell']}), d_E1(127)={d[idx_max]:.4f}, dR_H={C.loc[i_a,'lnB'] - C.loc[i_b,'lnB']:.4f}")

    # Check check_counterexample.py if present to get d_E1 at 127, 255, 381!
    if (CAMP / "check_counterexample.py").exists():
        print("  check_counterexample.py exists — reading or computing d_E1 across N=127, 255, 381:")
        geoms = json.loads((HERE / "geoms_216.json").read_text(encoding="utf-8"))
        mu_E1 = C[E1].values.mean(0)
        sd_E1 = C[E1].values.std(0)
        import campaign_run as cr
        dE1_res = {}
        for Nres in (127, 255, 381):
            sol = FFTElastic2D(Nres)
            vecs = []
            for cid in (int(C.loc[i_a, "id"]), int(C.loc[i_b, "id"])):
                d_out, _ = cr.run(geoms[cid], Nres, sol)
                vecs.append(np.array([d_out[k] for k in E1]))
            z0 = (vecs[0] - mu_E1) / sd_E1
            z1 = (vecs[1] - mu_E1) / sd_E1
            dE1_res[str(Nres)] = float(np.linalg.norm(z0 - z1))
        print("  d_E1 across N=127,255,381 (fixed N=127 scaling):", dE1_res)
    else:
        dE1_res = {}

    fsum = json.loads((HERE / "fem_benchmark_outputs" / "fem_benchmark_summary.json").read_text(encoding="utf-8"))
    lam1 = [r for r in fsum if r["name"] == "lam_parallel_id1"][0]
    print(f"  lam_parallel_id1 R_sigma_fem_q1 exact: {lam1['R_sigma_fem_q1']:.8f}")
    return {"hazard_pair_ids": [int(C.loc[i_a, "id"]), int(C.loc[i_b, "id"])], "d_E1_by_N": dE1_res, "lam1_R_sigma_q1": lam1["R_sigma_fem_q1"]}


def main():
    r1 = check_homogeneous_exact()
    r2 = run_hill_mandel_jensen_swap()
    r3 = check_fold_internal_loco_and_mks()
    r4 = run_intermediate_tcd_comparator()
    r5 = check_hazard_cex_ids_and_q1()
    all_out = {"hom_exact": r1, "hm_jensen_swap": r2, "loco_audit": r3, "tcd_centre_m": r4, "cex_and_q1": r5}
    (HERE / "rev_integral_audit.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print("\nSaved rev_integral_audit.json successfully!")


if __name__ == "__main__":
    main()
