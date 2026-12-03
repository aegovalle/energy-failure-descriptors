#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Master Figure Builder for Revised IJSS Manuscript (`revision_IJSS_v10`).
Fixes all formal figure issues raised by Reviewer #2 and builds the updated/new
benchmark, critical-distance scaling, residual, resolution, weak-strip, and power figures.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
ROOT = CAMP.parent
SUB_ORIG = ROOT / "submission_IJSS" / "01_manuscript"
OUT_MS = ROOT / "revision_IJSS_v10" / "01_manuscript"
OUT_PNG = ROOT / "revision_IJSS_v10" / "03b_figure_previews_png"

sys.path.insert(0, str(CAMP))
from fft_rve import FFTElastic2D, lame, analyze_state
from pf_fft import PhaseFieldRVE
from descr_tools import min_path, HALF_OFFS

plt.rcParams.update({"font.family": "serif", "font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 8})


def save_both(fig, stem):
    OUT_MS.mkdir(parents=True, exist_ok=True)
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_MS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT_PNG / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {stem}.pdf / .png", flush=True)


def shortest_path_coords(Gc, allowed):
    """Extract pixel coordinates (ix, iy) of the minimum-cost wrapping path for plotting."""
    from scipy.sparse.csgraph import dijkstra
    import scipy.sparse as sp
    Nn = Gc.shape[0]
    h = 1.0 / Nn
    II, JJ = np.meshgrid(np.arange(Nn), np.arange(Nn + 1), indexing="ij")
    A = allowed[II, JJ % Nn]
    G = Gc[II, JJ % Nn]
    nid = JJ * Nn + II
    rows, cols, w = [], [], []
    for di, dj in HALF_OFFS:
        i2 = (II + di) % Nn
        j2 = JJ + dj
        ok = (j2 >= 0) & (j2 <= Nn)
        j2c = np.clip(j2, 0, Nn)
        ok &= A & A[i2, j2c]
        rows.append(nid[ok]); cols.append((j2c * Nn + i2)[ok])
        w.append(np.hypot(di, dj) * h * 0.5 * (G[ok] + G[i2, j2c][ok]))
    Mx = sp.csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(Nn * (Nn + 1),) * 2)
    src = np.flatnonzero(A[:, 0])
    if len(src) == 0:
        return None
    dist, pred = dijkstra(Mx, directed=False, indices=src, return_predecessors=True)
    vals = dist[np.arange(len(src)), Nn * Nn + src]
    k = int(np.argmin(vals))
    if not np.isfinite(vals[k]):
        return None
    cur = int(Nn * Nn + src[k])
    start = int(src[k])
    pts = []
    while cur != start and cur >= 0:
        pts.append((cur % Nn, (cur // Nn) % Nn))
        cur = int(pred[k, cur])
    pts.append((start % Nn, 0))
    return np.array(pts)


def build_existing_fixed_figures():
    OUT_MS.mkdir(parents=True, exist_ok=True)
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    # Copy unchanged scatter figures Fig10, Fig11
    for unchanged in ("Fig10", "Fig11"):
        shutil.copy2(SUB_ORIG / f"{unchanged}.pdf", OUT_MS / f"{unchanged}.pdf")
        orig_png = ROOT / "submission_IJSS" / "03b_figure_previews_png" / f"{unchanged}.png"
        if orig_png.exists():
            shutil.copy2(orig_png, OUT_PNG / f"{unchanged}.png")

    # Regenerate Fig3 and Fig4 with unified serif math typography and exact notation (E1+R_H, $n>1$)
    from v09_stats import zscore, pair_index
    from scipy.spatial.distance import pdist
    Lv_df = pd.read_csv(CAMP / "v09_levels.csv")
    ms_list = [2, 5, 10, 20, 40]
    tmap = {2: "R_H m=2", 5: "R_H m=5", 10: "R_H m=10", 20: "R_H", 40: "R_H m=40"}
    lv_style = {"E0": ("$E0$: phase means", "#10324F", "o-"), "E1": ("$E1$: $+$ Jensen gaps", "#D9822B", "s--"),
                "E0+cov": ("$E0+$cov", "#7A5195", "^:"), "G1": (r"$G1$: $(f,\rho_I)$", "0.5", "v-"),
                "GL": (r"$GL$: $G1 + A_\ell$", "#A63D40", "D-")}
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.25))
    for lv, (lab, c, st) in lv_style.items():
        y = [Lv_df[(Lv_df.scope == "n>1") & (Lv_df.target == tmap[m]) & (Lv_df.level == lv)].ratio.values[0] for m in ms_list]
        ax[0].plot(ms_list, y, st, color=c, label=lab, ms=4.5, lw=1.4)
    ax[0].set_xscale("log"); ax[0].set_xticks(ms_list); ax[0].set_xticklabels(ms_list)
    ax[0].set_xlabel(r"hazard exponent $\beta$"); ax[0].set_ylabel(r"$\Omega/\Omega^{\rm null}$ at $q=1\%$")
    ax[0].set_title(r"worst-case insufficiency ($150$ cells, $n>1$)", fontsize=9.5)
    for lv, (lab, c, st) in lv_style.items():
        y = [Lv_df[(Lv_df.scope == "n>1") & (Lv_df.target == tmap[m]) & (Lv_df.level == lv)].R2_loco.values[0] for m in ms_list]
        ax[1].plot(ms_list, y, st, color=c, label=lab, ms=4.5, lw=1.4)
    ax[1].set_xscale("log"); ax[1].set_xticks(ms_list); ax[1].set_xticklabels(ms_list)
    ax[1].set_xlabel(r"hazard exponent $\beta$"); ax[1].set_ylabel(r"$R^2_{\rm LOCO}$ (linear)")
    ax[1].set_title("average prediction", fontsize=9.5); ax[1].legend(loc="lower left", fontsize=7.5)
    g1_v = np.array([Lv_df[(Lv_df.scope == "n>1") & (Lv_df.target == tmap[m]) & (Lv_df.level == "G1")].R2_loco.values[0] for m in ms_list])
    gl_v = np.array([Lv_df[(Lv_df.scope == "n>1") & (Lv_df.target == tmap[m]) & (Lv_df.level == "GL")].R2_loco.values[0] for m in ms_list])
    e0_v = np.array([Lv_df[(Lv_df.scope == "n>1") & (Lv_df.target == tmap[m]) & (Lv_df.level == "E0")].R2_loco.values[0] for m in ms_list])
    e1_v = np.array([Lv_df[(Lv_df.scope == "n>1") & (Lv_df.target == tmap[m]) & (Lv_df.level == "E1")].R2_loco.values[0] for m in ms_list])
    ax[2].plot(ms_list, gl_v - g1_v, "D-", color="#A63D40", ms=4.5, lw=1.4, label=r"$G1\to GL$ (ligament)")
    ax[2].plot(ms_list, e1_v - e0_v, "s--", color="#D9822B", ms=4.5, lw=1.4, label=r"$E0\to E1$ (Jensen gaps)")
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_xscale("log"); ax[2].set_xticks(ms_list); ax[2].set_xticklabels(ms_list)
    ax[2].set_xlabel(r"hazard exponent $\beta$"); ax[2].set_ylabel(r"$\Delta R^2_{\rm LOCO}$")
    ax[2].set_title("gain from added block", fontsize=9.5); ax[2].legend(fontsize=7.8)
    fig.tight_layout()
    save_both(fig, "Fig3")

    Xall = (pd.read_csv(CAMP / "v06_desc.csv")[["id", "A_lig"]].merge(pd.read_csv(CAMP / "pf_descriptors.csv"), on="id")
            .merge(pd.read_csv(CAMP / "v09_fields.csv"), on="id").rename(columns={"R_Gpath": "R_path"})
            .sort_values("id").reset_index(drop=True))
    E0_c = ["f", "e11_m", "e22_m", "e12_m"]; E1_c = E0_c + ["Jgap_m", "Jgap_i"]
    COV_c = [f"{c}_{t}" for t in ("m", "i") for c in ("c11", "c22", "c12", "c1122", "c1112", "c2212")]
    lev_m = {"$G1$": ["f", "rhoI"], "$GL$": ["f", "rhoI", "A_lig"], "$E0$": E0_c, "$E1$": E1_c, "$E0+$cov": E0_c + COV_c,
             "$E1+R_H$": E1_c + ["lnB"]}
    sty_m = {"$G1$": ("0.5", "-"), "$GL$": ("#A63D40", "-"), "$E0$": ("#10324F", "-"), "$E1$": ("#D9822B", "--"),
             "$E0+$cov": ("#7A5195", ":"), "$E1+R_H$": ("#4C8C4A", "-.")}
    Dn_m = Xall[(Xall.family != "laminate") & (Xall.n > 1)].reset_index(drop=True)
    Ls_m = np.r_[0, np.geomspace(0.01, 100, 120)]
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.35))
    for a_, (tn, col_m, noise_m) in zip(ax, (("R_H", "lnB", 0.5), ("R_sigma", "R_sigma", 0.01))):
        R_v = Dn_m[col_m].values
        II, JJ = pair_index(len(R_v))
        dR = np.abs(R_v[II] - R_v[JJ])
        for lv, cols in lev_m.items():
            if tn == "R_H" and lv == "$E1+R_H$":
                continue
            Z = zscore(Dn_m[cols].values)
            d_p = pdist(Z) / np.sqrt(Z.shape[1])
            e_v = [0.5 * np.max(np.maximum(dR - Lv * d_p, 0)) for Lv in Ls_m]
            c, st = sty_m[lv]
            a_.plot(Ls_m[1:], e_v[1:], st, color=c, lw=1.5, label=lv)
        a_.axhline(noise_m, color="k", lw=0.7, ls=":")
        a_.set_xscale("log"); a_.set_yscale("log")
        a_.set_xlabel(r"Lipschitz constant $\Lambda$ (per RMS standardized unit)")
        a_.set_ylabel(r"$e^*(\Lambda)$")
        a_.set_title((r"hazard $R_H$" if tn == "R_H" else r"strength $R_\sigma$") + r" ($150$ cells, $n>1$)", fontsize=9.5)
    ax[0].legend(fontsize=7.8, loc="lower left"); ax[1].legend(fontsize=7.8, loc="lower left")
    fig.tight_layout()
    save_both(fig, "Fig4")

    df = pd.read_csv(CAMP / "campaign_results.csv")
    FNPZ = np.load(CAMP / "fields.npz")
    MASK, SBAR = FNPZ["mask"], FNPZ["sbar"]

    # --- Fig1.pdf (PDF Fig. 2): Gallery with defined colorbar s = \bar\sigma / \sigma_ref ---
    ex = [df[(df.family == "laminate") & (df.orient == "h")].index[2],
          df[(df.family == "disks") & (df.n == 9) & (df.f_nom == 0.2)].index[0],
          df[(df.family == "ellipses") & (df.n == 9) & (df.f_nom == 0.2)].index[0]]
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.9))
    vmax = max(SBAR[i].max() for i in ex)
    for c, i in enumerate(ex):
        ax[0, c].imshow(MASK[i].T, origin="lower", cmap="Greys", interpolation="nearest")
        ax[0, c].set_title(f"{df.family[i]}  $f={df.f[i]:.2f}$", fontsize=9)
        im = ax[1, c].imshow(np.where(MASK[i], np.nan, SBAR[i]).T, origin="lower", cmap="inferno",
                             vmin=0, vmax=vmax, interpolation="nearest")
        ax[1, c].set_title(f"$R_H=\\ln B_\\ell={df.lnB[i]:.2f}$", fontsize=9)
    for a_ in ax.ravel():
        a_.set_xticks([]); a_.set_yticks([])
    fig.colorbar(im, ax=ax[1, :], shrink=0.82, label=r"$s = \bar\sigma/\sigma_{\rm ref}$ (matrix)")
    save_both(fig, "Fig1")

    # --- Fig2.pdf (PDF Fig. 3): Omega ladder with R_E = W_hom / W_m and \ln V_\vartheta ---
    LV = ["C_glob", "G0", "G1", "E0", "E1", "E1+G", "T1", "T2"]
    LABEL = {"C_glob": "global means\n(control)", "G0": "$f$", "G1": "$f,\\rho_I$",
             "E0": "phase means\n(E0)", "E1": "+Jensen gaps\n(E1)", "E1+G": "E1$+\\rho_I$",
             "T1": "E1$+I$", "T2": "E1$+I+\\ln V_\\vartheta$"}
    om = pd.read_csv(CAMP / "omega_table.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.9), sharey=True)
    for k, (tn, title) in enumerate((("R_E", r"$R_E=W_{\rm hom}/W_m(\bar\varepsilon)$ (energy)"),
                                     ("R_H", r"$R_H=\ln B_\ell$ (hazard, $\beta=20$)"))):
        s = om[(om.target == tn) & (om.q == 0.01)].set_index("level").loc[LV]
        x = np.arange(len(LV))
        ax[k].bar(x - 0.2, s.ratio, 0.4, color="#10324F", label=r"$\Omega(q)/\Omega^{\rm null}$")
        ax[k].bar(x + 0.2, s.ratio95, 0.4, color="#A63D40", label="95th-pct version")
        ax[k].set_xticks(x); ax[k].set_xticklabels([LABEL[l] for l in LV], rotation=60, ha="right", fontsize=8.5)
        ax[k].tick_params(axis="y", labelsize=9)
        ax[k].axhline(1, color="gray", ls=":", lw=1)
        ax[k].set_title(title, fontsize=9.5); ax[k].set_yscale("log")
    ax[0].set_ylabel(r"normalized insufficiency at $q=1\%$", fontsize=9.5)
    ax[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save_both(fig, "Fig2")

    # --- Fig5.pdf (PDF Fig. 6): Elastic counterexample with t = s / s_peak ---
    row = om[(om.target == "R_H") & (om.level == "E1") & (om.q == 0.01)].iloc[0]
    a, b = int(row.pair_i), int(row.pair_j)
    fig = plt.figure(figsize=(7.4, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35])
    vmax = max(SBAR[a].max(), SBAR[b].max())
    for c, i in enumerate((a, b)):
        axx = fig.add_subplot(gs[0, c])
        axx.imshow(np.where(MASK[i], np.nan, SBAR[i]).T, origin="lower", cmap="inferno",
                   vmin=0, vmax=vmax, interpolation="nearest")
        axx.contour(MASK[i].T.astype(float), levels=[0.5], colors="w", linewidths=0.4)
        axx.set_xticks([]); axx.set_yticks([])
        axx.set_title(f"id {int(df.id[i])}: {df.family[i]}, $n={df.n[i]}$\n$R_H={df.lnB[i]:.2f}$", fontsize=8.5)
    axs = fig.add_subplot(gs[0, 2])
    t = np.linspace(0.5, 1.0, 400)
    vartheta = 0.01 ** (1.0 / 20.0)
    for c, (i, colr) in enumerate(((a, "#10324F"), (b, "#A63D40"))):
        sm = SBAR[i][~MASK[i]]
        sp_val = sm.max()
        V = np.array([np.sum(sm >= tt * sp_val) for tt in t]) / (127.0 ** 2)
        with np.errstate(divide="ignore"):
            axs.plot(t, 20.0 * np.log(sp_val) + np.log(V), color=colr, lw=1.8, label=f"id {int(df.id[i])} ($n={df.n[i]}$)")
    axs.axvline(vartheta, color="gray", ls="--", lw=0.8, label=r"$\vartheta=0.01^{1/\beta}$")
    axs.set_xlabel(r"$t = s / s_{\rm peak}$")
    axs.set_ylabel(r"$I+\ln V(t)$")
    axs.legend(fontsize=7.8)
    axs.set_title(r"tail spectrum ($\beta=20$)", fontsize=8.5)
    fig.tight_layout()
    save_both(fig, "Fig5")

    # --- Fig6.pdf & Fig9.pdf: Update macroscopic stress symbol to \Sigma_{11} / \Sigma_{\rm peak}^{\rm hom} ---
    Xpf = pd.read_csv(CAMP / "pf_descriptors.csv").sort_values("id").reset_index(drop=True)
    D_pf = np.load(CAMP / "pf_fields.npz")["d"]
    HIST = np.load(CAMP / "pf_hist.npz")
    hom = json.loads((CAMP / "pf_hom.json").read_text(encoding="utf-8"))

    ex_pf = [int(Xpf[(Xpf.family == "laminate") & (Xpf.orient == "h") & (Xpf.n == 2)].index[2]),
             int(Xpf[(Xpf.family == "disks") & (Xpf.n == 9) & (Xpf.f_nom == 0.2)].index[0]),
             int(Xpf[(Xpf.family == "ellipses") & (Xpf.n == 9) & (Xpf.f_nom == 0.2)].index[0])]
    fig = plt.figure(figsize=(7.6, 2.55))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.35])
    xc = (np.arange(127) + 0.5) / 127.0
    strip_m = (np.abs((xc - 0.95 + 0.5) % 1.0 - 0.5) < 1.0 / 127.0 + 1e-12)[:, None] * np.ones((1, 127), bool)
    for c, i in enumerate(ex_pf):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(D_pf[i].T, origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax.contour(MASK[i].T.astype(float), levels=[0.5], colors="c", linewidths=0.5)
        Gc_i = np.where(MASK[i], 3.0, 1.0)
        Gc_i = np.where(strip_m, 0.98 * Gc_i, Gc_i)
        pth = shortest_path_coords(Gc_i, D_pf[i] >= 0.90)
        if pth is not None:
            ax.plot(pth[:, 0], pth[:, 1], ",", color="w", ms=0.6)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{Xpf.family[i]}, $f={Xpf.f[i]:.2f}$\n$R_\\sigma={Xpf.R_sigma[i]:.2f}$, "
                     f"$R_{{\\rm path}}={Xpf.R_Gpath[i]:.2f}$", fontsize=7.2)
    ax = fig.add_subplot(gs[0, 3])
    hh = HIST["hom"]
    ax.plot(np.r_[0, hh[:, 0]] / hom["e0"], np.r_[0, hh[:, 1]] / hom["sigma_peak"], "k-", lw=1.2, label="homogeneous")
    for i, colr in zip(ex_pf, ("#10324F", "#A63D40", "#4C8C4A")):
        hi_ = HIST[f"rve_{i:03d}"]
        ax.plot(np.r_[0, hi_[:, 0]] / hom["e0"], np.r_[0, hi_[:, 1]] / hom["sigma_peak"], color=colr, lw=1.2,
                label=Xpf.family[i])
    ax.set_xlabel(r"$\bar\varepsilon_{11}/\varepsilon_0^{\rm hom}$")
    ax.set_ylabel(r"$\Sigma_{11}/\Sigma_{\rm peak}^{\rm hom}$")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    save_both(fig, "Fig6")

    # Fig9.pdf (Strength counterexample pair 49, 73)
    a_s, b_s = 49, 73
    fig = plt.figure(figsize=(7.5, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35])
    for c, i in enumerate((a_s, b_s)):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(D_pf[i].T, origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax.contour(MASK[i].T.astype(float), levels=[0.5], colors="c", linewidths=0.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"id {i}: {Xpf.family[i]}, $n={Xpf.n[i]}$, $f={Xpf.f[i]:.3f}$\n"
                     f"$R_\\sigma={Xpf.R_sigma[i]:.3f}$, $J_\\psi={Xpf.J_psi[i]:.3f}$", fontsize=8.2)
    ax = fig.add_subplot(gs[0, 2])
    for i, colr in ((a_s, "#10324F"), (b_s, "#A63D40")):
        hi_ = HIST[f"rve_{i:03d}"]
        ax.plot(np.r_[0, hi_[:, 0]] / hom["e0"], np.r_[0, hi_[:, 1]] / hom["sigma_peak"], color=colr, lw=1.5,
                label=f"id {i} ($n={Xpf.n[i]}$)")
    ax.set_xlabel(r"$\bar\varepsilon_{11}/\varepsilon_0^{\rm hom}$")
    ax.set_ylabel(r"$\Sigma_{11}/\Sigma_{\rm peak}^{\rm hom}$")
    ax.legend(fontsize=8.2)
    fig.tight_layout()
    save_both(fig, "Fig9")

    # --- Fig8.pdf (PDF Fig. 10): Strength decomposition with exact n=150 (n>1) correlation -0.87 ---
    Decomp = pd.read_csv(CAMP / "v09_strength_decomp.csv").sort_values("id").reset_index(drop=True)
    fam = Decomp.family.values
    mk = {"laminate": ("s", "C0"), "disks": ("o", "C1"), "ellipses": ("^", "C2")}
    fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.4))
    for f_nm, (m_, c_) in mk.items():
        s_all = fam == f_nm
        ax[0].scatter(Decomp.onset_part[s_all], Decomp.R_sigma[s_all], marker=m_, s=12, color=c_, label=f_nm)
        if f_nm != "laminate":
            s_150 = s_all & (Xpf.n.values > 1)
            ax[1].scatter(Xpf.lnVeff[s_150], Decomp.lnGamma[s_150], marker=m_, s=12, color=c_, label=f_nm)
        ax[2].scatter(np.log(Xpf.P_min[s_all] / 0.98), Xpf.R_Gpath[s_all], marker=m_, s=12, color=c_, label=f_nm)
    lim = np.array([Decomp.onset_part.min(), Decomp.onset_part.max()])
    ax[0].plot(lim, lim, "k:", lw=1, label="failure at onset")
    ax[0].set_xlabel(r"onset part  $\ln R_E - J_\psi$"); ax[0].set_ylabel(r"$R_\sigma$")
    ax[0].legend(fontsize=8)
    ax[0].set_title(r"$R_\sigma=\ln R_E-J_\psi+\ln(\Gamma_\sigma/\Gamma_\sigma^{\rm hom})$", fontsize=9.5)
    inc150 = (fam != "laminate") & (Xpf.n.values > 1)
    r150 = np.corrcoef(Xpf.lnVeff[inc150], Decomp.lnGamma[inc150])[0, 1]
    ax[1].set_xlabel(r"tail width  $\ln V_{\rm eff}$ (elastic)"); ax[1].set_ylabel(r"growth term  $\ln(\Gamma_\sigma/\Gamma_\sigma^{\rm hom})$")
    ax[1].set_title(f"150 cells ($n>1$): $r = {r150:.2f}$", fontsize=9.5)
    ax[1].legend(fontsize=8)
    xp = np.log(Xpf.P_min / 0.98)
    ax[2].plot([0, xp.max()], [0, xp.max()], "k:", lw=1, label="identity (lower bound)")
    ax[2].set_xlabel(r"$\ln(P_{\min}/P_{\min}^{\rm hom})$"); ax[2].set_ylabel(r"$R_{\rm path}$")
    ax[2].legend(fontsize=8, loc="upper left")
    ins = ax[2].inset_axes([0.57, 0.09, 0.39, 0.38])
    for f_nm, (m_, c_) in mk.items():
        if f_nm != "laminate":
            s_150 = (fam == f_nm) & (Xpf.n.values > 1)
            ins.scatter(xp[s_150], Xpf.R_Gpath[s_150], marker=m_, s=6, color=c_)
    ins.plot([0, 0.06], [0, 0.06], "k:", lw=0.8)
    ins.set_title("150 cells ($n>1$)", fontsize=7); ins.tick_params(labelsize=6)
    fig.tight_layout()
    save_both(fig, "Fig8")

    # --- Fig12.pdf: Blind counterexample C & D with explicit s colorbar ---
    B_el = pd.read_csv(CAMP / "blind" / "blind_elastic.csv")
    BM = np.load(CAMP / "blind" / "blind_masks.npz")["mask"]
    lam_m, mu_m = lame(1.0, 0.3); lam_i, mu_i = lame(10.0, 0.3)
    MATS = (lam_m, mu_m, lam_i, mu_i)
    sol = FFTElastic2D(127)
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.9))
    for a_, i, nm in zip(ax, (37, 40), ("C", "D")):
        m = BM[i]
        lam = np.where(m, lam_i, lam_m); mu = np.where(m, mu_i, mu_m)
        st, ss, _, _ = sol.solve(lam, mu, (1.0, 0.0, 0.0), tol=1e-7, maxit=4000)
        o = analyze_state(m, st, ss, MATS, (1.0, 0.0, 0.0), m=20, ell=0.025, keep_field=True)
        s_fld = np.ma.masked_where(m, o["_sbar"])
        im = a_.imshow(s_fld.T, origin="lower", cmap="magma", extent=(0, 1, 0, 1), vmin=0, vmax=float(s_fld.max()))
        a_.contour(np.linspace(0, 1, 127), np.linspace(0, 1, 127), m.T.astype(float), [0.5], colors="c", linewidths=0.6)
        k_pk = np.unravel_index(np.argmax(np.where(m, -1, o["_sbar"])), m.shape)
        a_.plot((k_pk[0] + 0.5) / 127, (k_pk[1] + 0.5) / 127, "wx", ms=6)
        r = B_el.loc[i]
        a_.set_title(f"cell {nm}: $A_\\ell={r.A_lig:.2f}$, $R_H={r.lnB:.1f}$", fontsize=8.5)
        a_.set_xticks([]); a_.set_yticks([])
        cb = plt.colorbar(im, ax=a_, fraction=0.046, pad=0.03)
        cb.set_label(r"$s$", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    save_both(fig, "Fig12")


def build_updated_fig7_tcd():
    """Updated 4-panel Fig7.pdf:
       (a) Comparators J_r (both phases) vs J_r^m (matrix-only) vs S_r (Taylor stress) + nested LOCO R2
       (b) 4-level process-zone scaling ell/L in {0.0175, 0.025, 0.035, 0.050} at fixed geometry (N=255, 45 cells)
       (c) Retrospective held-out (Sets B, O) vs Frozen Prospective (Sets C1, C2) parity plot
       (d) Prospective C1 (n=30) vs C2 (n=12) residuals showing bias -0.023 and 90% CI
    """
    comp = json.loads((HERE / "tcd_nested_and_comparators.json").read_text(encoding="utf-8"))
    pfc = json.loads((HERE / "pf_campaigns_summary.json").read_text(encoding="utf-8"))
    c12_df = pd.read_csv(HERE / "c1_c2_residuals.csv")
    c12_js = json.loads((HERE / "c1_c2_extrapolation.json").read_text(encoding="utf-8"))

    # Also compute held-out Set B and Set O predictions for panel (c)
    TR = pd.read_csv(CAMP / "pf_descriptors.csv").sort_values("id").reset_index(drop=True)
    J15_tr = pd.read_csv(CAMP / "v09_J15.csv")
    TR_inc = TR[TR.family != "laminate"].merge(J15_tr, on="id").reset_index(drop=True)
    E1 = ["f", "e11_m", "e22_m", "e12_m", "Jgap_m", "Jgap_i"]
    cols_tr = E1 + ["J15"]
    mu_ = TR_inc[cols_tr].mean(0).values
    sd_ = TR_inc[cols_tr].std(0).values
    Atr = np.column_stack([np.ones(len(TR_inc)), (TR_inc[cols_tr].values - mu_) / sd_])
    coef = np.linalg.solve(Atr.T @ Atr + 1e-3 * np.eye(Atr.shape[1]), Atr.T @ TR_inc.R_sigma.values)

    BM = np.load(CAMP / "blind" / "blind_masks.npz")["mask"]
    BP = pd.read_csv(CAMP / "blind" / "blind_pf.csv")
    BP = BP[BP.separated].reset_index(drop=True)
    lam_m, mu_m = lame(1.0, 0.3); lam_i, mu_i = lame(10.0, 0.3)
    sol = FFTElastic2D(127)
    xg = (np.arange(127) + 0.5) / 127.0
    X1, X2 = np.meshgrid(xg, xg, indexing="ij")
    d1 = (X1 - 0.5 / 127.0 + 0.5) % 1.0 - 0.5; d2 = (X2 - 0.5 / 127.0 + 0.5) % 1.0 - 0.5
    K15 = ((d1 ** 2 + d2 ** 2) <= (1.5 * 0.025) ** 2).astype(float); K15 /= K15.sum(); KH15 = np.fft.fft2(K15)
    pf0 = PhaseFieldRVE(np.zeros((127, 127), bool))
    H0 = 0.5 * float(np.log((pf0.psi_plus((np.ones((127, 127)), np.zeros((127, 127)), np.zeros((127, 127)))) / pf0.psic).max()))
    j15_b = []
    for b in BP.bid:
        mk_b = BM[int(b)]
        (e11, e22, e12), _, _, _ = sol.solve(np.where(mk_b, lam_i, lam_m), np.where(mk_b, mu_i, mu_m), (1.0, 0.0, 0.0), tol=1e-7, maxit=4000)
        pf_b = PhaseFieldRVE(mk_b)
        j15_b.append(0.5 * float(np.log(np.real(np.fft.ifft2(np.fft.fft2(pf_b.psi_plus((e11, e22, e12)) / pf_b.psic) * KH15)).max())) - H0)
    BP["J15"] = j15_b
    BP["pred"] = np.column_stack([np.ones(len(BP)), (BP[E1 + ["J15"]].values - mu_) / sd_]) @ coef

    fig, ax = plt.subplots(2, 2, figsize=(8.8, 5.9))

    # Panel (a): Comparators
    radii = [float(k) for k in comp["J_r_both_phases_psic"]["curve_fold_std"].keys()]
    ax[0, 0].plot(radii, [comp["J_r_both_phases_psic"]["curve_fold_std"][str(r)] for r in radii],
                  "o-", color="#A63D40", lw=1.8, ms=4.5,
                  label=rf"$E1+J_r$ (both phases, $R^2={comp['J_r_both_phases_psic']['r2_nested_loco']:.2f}$)")
    ax[0, 0].plot(radii, [comp["J_r_matrix_only_psic"]["curve_fold_std"][str(r)] for r in radii],
                  "s--", color="#10324F", lw=1.4, ms=4,
                  label=rf"$E1+J_r^m$ (matrix $\psi^+$, $R^2={comp['J_r_matrix_only_psic']['r2_nested_loco']:.2f}$)")
    ax[0, 0].plot(radii, [comp["S_r_taylor_matrix_stress"]["curve_fold_std"][str(r)] for r in radii],
                  "^:", color="#4C8C4A", lw=1.4, ms=4,
                  label=rf"$E1+S_r$ (matrix $\sigma_1^+$, $R^2={comp['S_r_taylor_matrix_stress']['r2_nested_loco']:.2f}$)")
    ax[0, 0].axhline(0.50, color="gray", ls=":", lw=1.0, label=r"$E1+R_H$ ($0.50$)")
    ax[0, 0].set_xlabel(r"averaging radius $r/\ell$", fontsize=9.2)
    ax[0, 0].set_ylabel(r"$R^2_{\rm LOCO}$ for strength $R_\sigma$", fontsize=9.2)
    ax[0, 0].set_title(r"(a) Design set ($150$ cells, $n>1$): two-phase vs. matrix-only", fontsize=9.5)
    ax[0, 0].legend(fontsize=8.0, loc="lower right")

    # Panel (b): 4-level ell/L scaling at fixed geometry (45 cells)
    ell_d = pfc["ell_scaling_4levels_45cells"]
    cols_ell = ["#10324F", "#A63D40", "#4C8C4A", "#D9822B"]
    ekeys_sorted = sorted(ell_d.keys(), key=float)
    ells_sorted = [float(k) for k in ekeys_sorted]
    ropts_abs = []
    for c_e, ek, elv in zip(cols_ell, ekeys_sorted, ells_sorted):
        entry = ell_d[ek]["E1_plus_Jr"]
        rk_sorted = sorted(entry["curve"].keys(), key=float)
        r_grid = [float(k) for k in rk_sorted]
        vals = [entry["curve"][k] for k in rk_sorted]
        ax[0, 1].plot(r_grid, vals, "o-", color=c_e, lw=1.4, ms=3.8,
                      label=rf"$\ell={elv:.4g}L$ ($r_{{\rm opt}}={entry['r_opt_over_ell']:g}\ell$)")
        ropts_abs.append(entry["r_opt_over_L"])
    ax[0, 1].axvspan(1.5, 2.0, color="gray", alpha=0.14, label="1.5\u20132.0 $\\ell$ band")
    ax[0, 1].set_xlabel(r"normalized averaging radius $r/\ell$", fontsize=9.2)
    ax[0, 1].set_ylabel(r"$R^2_{\rm LOCO}$ ($E1+J_r$)", fontsize=9.2)
    ax[0, 1].set_title(r"(b) Scaling across $\ell/L$ at fixed geometry ($45$ cells)", fontsize=9.5)
    ax[0, 1].legend(fontsize=7.8, loc="lower right")
    ins = ax[0, 1].inset_axes([0.14, 0.66, 0.21, 0.28])
    ins.plot(ells_sorted, ropts_abs, "ko-", ms=3.5, lw=1.1)
    el_line = np.linspace(0.015, 0.052, 50)
    ins.plot(el_line, 1.75 * el_line, "r--", lw=0.9, label=r"$1.75\ell$")
    ins.set_xticks([0.02, 0.05]); ins.set_yticks([0.03, 0.06, 0.09])
    ins.set_xlabel(r"$\ell/L$", fontsize=7.4, labelpad=1); ins.set_ylabel(r"$r_{\rm opt}/L$", fontsize=7.4, labelpad=1)
    ins.tick_params(labelsize=6.8, pad=1.5); ins.legend(fontsize=6.8, loc="upper left", handlelength=1.4)

    # Panel (c): Retrospective held-out (Sets B, O) vs Frozen Prospective (Sets C1, C2)
    gB = BP[BP["set"] == "A"]
    gO = BP[BP["set"] == "O"]
    gC1 = c12_df[c12_df["set"] == "C1"]
    gC2 = c12_df[c12_df["set"] == "C2"]
    ax[1, 0].scatter(gB.R_sigma, gB.pred, marker="o", facecolors="none", edgecolors="0.45", s=22,
                     label=f"Set B (retrosp., $n=45$, $R^2=0.93$)")
    ax[1, 0].scatter(gO.R_sigma, gO.pred, marker="^", facecolors="none", edgecolors="#10324F", s=26,
                     label=f"Set O, AR$=6$ (retrosp., $n=12$, $R^2=0.94$)")
    ax[1, 0].scatter(gC1.R_sigma, gC1.pred, marker="o", color="#4C8C4A", s=24,
                     label=f"Set C1 (frozen, $n=30$, $R^2={c12_js['C1']['r2_oos']:.2f}$)")
    ax[1, 0].scatter(gC2.R_sigma, gC2.pred, marker="D", color="#A63D40", s=28,
                     label=f"Set C2, $n\\in\\{{16,25\\}}$ ($n=12$, $R^2={c12_js['C2']['r2_oos']:.2f}$)")
    all_v = np.concatenate([BP.R_sigma.values, BP.pred.values, c12_df.R_sigma.values, c12_df.pred.values])
    lims = [all_v.min() - 0.02, all_v.max() + 0.02]
    ax[1, 0].plot(lims, lims, "k:", lw=1.0)
    ax[1, 0].set_xlabel(r"AT1 phase-field strength $R_\sigma$", fontsize=9.2)
    ax[1, 0].set_ylabel(r"predicted $\hat R_\sigma$ ($E1+J_{1.5\ell}$)", fontsize=9.2)
    ax[1, 0].set_title(r"(c) Retrospective held-out vs. frozen prospective tests", fontsize=9.5)
    ax[1, 0].legend(fontsize=7.8, loc="upper left")

    # Panel (d): Residuals on prospective C1 and C2 (R1.8)
    for st_nm, col_s, mk_s, xoff in [("C1", "#4C8C4A", "o", 0.0), ("C2", "#A63D40", "D", 0.0)]:
        sub = c12_df[c12_df["set"] == st_nm]
        ax[1, 1].scatter(sub.R_sigma, sub.resid_pred_minus_obs, color=col_s, marker=mk_s, s=28,
                         label=rf"{st_nm} ($n={len(sub)}$): bias ${sub.resid_pred_minus_obs.mean():+.3f}$, RMSE ${c12_js[st_nm]['rmse']:.3f}$")
    ax[1, 1].axhline(0.0, color="k", lw=0.9, ls=":")
    ax[1, 1].axhline(c12_js["C2"]["bias_pred_minus_obs"], color="#A63D40", lw=1.1, ls="--",
                     label=rf"C2 bias ${c12_js['C2']['bias_pred_minus_obs']:+.3f}$ (90% CI $[{c12_js['C2']['r2_ci90'][0]:.2f},{c12_js['C2']['r2_ci90'][1]:.2f}]$)")
    ax[1, 1].set_xlabel(r"realized phase-field strength $R_\sigma$", fontsize=9.2)
    ax[1, 1].set_ylabel(r"prediction residual $\hat R_\sigma - R_\sigma$", fontsize=9.2)
    ax[1, 1].set_title(r"(d) Prospective residuals: C1 vs. high-multiplicity C2", fontsize=9.5)
    ax[1, 1].legend(fontsize=7.8, loc="lower left")

    fig.tight_layout()
    save_both(fig, "Fig7")


def build_new_fem_benchmark_figure():
    """New Fig_FEM_Benchmark.pdf (R1.2 & R1.10):
       Top row: (a) Stress-strain curves on Counterexample Pair 49 vs 73 (FFT 127/255, FEM Q1, Conforming Gmsh P1)
                (b) Stress-strain curves on Winding-Crack Ellipse Cell 178 & Parallel Laminate 1
                (c) Summary parity/comparison of R_sigma and R_path across all benchmarked cells
       Bottom row: Damage patterns d(x) + realized minimum-cost crack path comparing FFT vs Conforming Gmsh P1
                   on Counterexample State A (id=49) and Winding-Crack Ellipse Cell (id=178).
    """
    fdir = HERE / "fem_benchmark_outputs"
    summ = pd.DataFrame(json.loads((fdir / "fem_benchmark_summary.json").read_text(encoding="utf-8"))).set_index("name")
    curves = json.loads((fdir / "fem_benchmark_curves.json").read_text(encoding="utf-8"))
    flds = np.load(fdir / "fem_benchmark_fields.npz")

    hom_fft = summ.loc["hom", "sig_peak_fft127"]
    hom_q1 = summ.loc["hom", "sig_peak_fem_q1"]
    hom_conf = summ.loc["hom", "sig_peak_fem_conf"]
    e0_hom_fft = curves["hom_fft127"][0][0]
    e0_hom_q1 = curves["hom_fem_q1"][0][0]
    e0_hom_conf = curves["hom_fem_conf"][0][0]

    fig = plt.figure(figsize=(10.6, 6.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.12, 1.0], width_ratios=[1, 1, 1, 1])

    # (a) Counterexample Pair 49 & 73 stress-strain curves (spans cols 0..1 of top row? Let's make top row 3 panels using subgridspec!)
    plt.close(fig)
    fig = plt.figure(figsize=(8.8, 5.6))
    gs_top = fig.add_gridspec(1, 3, left=0.065, right=0.985, top=0.93, bottom=0.54, wspace=0.29)
    gs_bot = fig.add_gridspec(1, 4, left=0.045, right=0.985, top=0.43, bottom=0.04, wspace=0.14)

    ax_a = fig.add_subplot(gs_top[0, 0])
    for nm, lbl_p, col_base in [("cexA_disks4_id49", "id 49 ($n=4$)", "#10324F"),
                                ("cexB_disks16_id73", "id 73 ($n=16$)", "#A63D40")]:
        c_fft = np.array(curves[f"{nm}_fft127"])
        c_q1 = np.array(curves[f"{nm}_fem_q1"])
        c_cf = np.array(curves[f"{nm}_fem_conf"])
        ax_a.plot(np.r_[0, c_fft[:, 0]] / e0_hom_fft, np.r_[0, c_fft[:, 1]] / hom_fft, "-", color=col_base, lw=1.6,
                  label=lbl_p)
        ax_a.plot(np.r_[0, c_q1[:, 0]] / e0_hom_q1, np.r_[0, c_q1[:, 1]] / hom_q1, "--", color=col_base, lw=1.2)
        ax_a.plot(np.r_[0, c_cf[:, 0]] / e0_hom_conf, np.r_[0, c_cf[:, 1]] / hom_conf, ":", color=col_base, lw=1.8)
    ax_a.plot([], [], "k-", lw=1.4, label="FFT $127^2$")
    ax_a.plot([], [], "k--", lw=1.1, label="FEM $Q_1$")
    ax_a.plot([], [], "k:", lw=1.6, label="FEM Gmsh")
    ax_a.set_xlabel(r"$\bar\varepsilon_{11}/\varepsilon_0^{\rm hom}$", fontsize=8.8)
    ax_a.set_ylabel(r"$\Sigma_{11}/\Sigma_{\rm peak}^{\rm hom}$", fontsize=8.8)
    ax_a.set_title("(a) Counterexample pair (ids 49, 73)", fontsize=9.2)
    ax_a.legend(fontsize=7.6, loc="upper left", ncol=1, framealpha=0.9)

    ax_b = fig.add_subplot(gs_top[0, 1])
    for nm, lbl_p, col_base in [("winding_ellipses_id178", "id 178 (ellip.)", "#4C8C4A"),
                                ("lam_parallel_id1", "id 1 (lam. ||)", "#D9822B")]:
        c_fft = np.array(curves[f"{nm}_fft127"])
        c_fft2 = np.array(curves[f"{nm}_fft255"])
        c_cf = np.array(curves[f"{nm}_fem_conf"])
        ax_b.plot(np.r_[0, c_fft[:, 0]] / e0_hom_fft, np.r_[0, c_fft[:, 1]] / hom_fft, "-", color=col_base, lw=1.6,
                  label=lbl_p)
        ax_b.plot(np.r_[0, c_fft2[:, 0]] / curves["hom_fft255"][0][0], np.r_[0, c_fft2[:, 1]] / summ.loc["hom", "sig_peak_fft255"],
                  "-.", color=col_base, lw=1.1)
        ax_b.plot(np.r_[0, c_cf[:, 0]] / e0_hom_conf, np.r_[0, c_cf[:, 1]] / hom_conf, ":", color=col_base, lw=1.8)
    ax_b.plot([], [], "k-", lw=1.4, label="FFT $127^2$")
    ax_b.plot([], [], "k-.", lw=1.1, label="FFT $255^2$")
    ax_b.plot([], [], "k:", lw=1.6, label="FEM Gmsh")
    ax_b.set_xlim(-0.04, 1.92)
    ax_b.set_ylim(-0.04, 1.28)
    ax_b.set_xlabel(r"$\bar\varepsilon_{11}/\varepsilon_0^{\rm hom}$", fontsize=8.8)
    ax_b.set_ylabel(r"$\Sigma_{11}/\Sigma_{\rm peak}^{\rm hom}$", fontsize=8.8)
    ax_b.set_title("(b) Winding ellipses & laminate", fontsize=9.2)
    ax_b.legend(fontsize=7.6, loc="upper right", framealpha=0.9)

    ax_c = fig.add_subplot(gs_top[0, 2])
    non_hom = summ.drop(index="hom")
    short_lbls = ["lam ||", "lam ser.", "id 49", "id 73", "id 178"]
    x_pos = np.arange(len(non_hom))
    w = 0.22
    ax_c.bar(x_pos - 1.5 * w, non_hom["R_sigma_fft127"], w, color="#10324F", label=r"$R_\sigma$ FFT")
    ax_c.bar(x_pos - 0.5 * w, non_hom["R_sigma_fem_q1"], w, color="#5B84B1", label=r"$R_\sigma$ $Q_1$")
    ax_c.bar(x_pos + 0.5 * w, non_hom["R_sigma_fem_conf"], w, color="#A63D40", label=r"$R_\sigma$ Gmsh")
    ax_c.scatter(x_pos + 1.5 * w, non_hom["R_path_fft127"], marker="o", s=22, color="#4C8C4A", label=r"$R_{\rm path}$ FFT", zorder=4)
    ax_c.scatter(x_pos + 1.5 * w, non_hom["R_path_fem_conf"], marker="x", s=28, color="k", label=r"$R_{\rm path}$ Gmsh", zorder=5)
    ax_c.axhline(0.0, color="gray", lw=0.7, ls=":")
    ax_c.set_xticks(x_pos); ax_c.set_xticklabels(short_lbls, fontsize=8.0)
    ax_c.set_ylabel(r"$R_\sigma$ (bars), $R_{\rm path}$ (markers)", fontsize=8.8)
    ax_c.set_title("(c) Target agreement across solvers", fontsize=9.2)
    ax_c.legend(fontsize=7.4, loc="lower left", ncol=1, framealpha=0.9)

    # Bottom row: Damage fields for cexA (id=49) and winding_ellipses (id=178): FFT 127 vs Conforming Gmsh P1
    xc = (np.arange(127) + 0.5) / 127.0
    strip_m = (np.abs((xc - 0.95 + 0.5) % 1.0 - 0.5) < 1.0 / 127.0 + 1e-12)[:, None] * np.ones((1, 127), bool)
    panels_bot = [
        ("cexA_disks4_id49", "d_fft127", "(d) id 49: FFT $127^2$"),
        ("cexA_disks4_id49", "d_fem_conf", f"(e) id 49: Gmsh (IoU={summ.loc['cexA_disks4_id49','jaccard_fft127_vs_fem_conf']:.2f})"),
        ("winding_ellipses_id178", "d_fft127", "(f) id 178: FFT $127^2$"),
        ("winding_ellipses_id178", "d_fem_conf", f"(g) id 178: Gmsh (IoU={summ.loc['winding_ellipses_id178','jaccard_fft127_vs_fem_conf']:.2f})"),
    ]
    for k, (nm, dkey, ttl) in enumerate(panels_bot):
        axd = fig.add_subplot(gs_bot[0, k])
        mk = flds[f"{nm}_mask127"].astype(bool)
        dfld = flds[f"{nm}_{dkey}"]
        im = axd.imshow(dfld.T, origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        axd.contour(mk.T.astype(float), levels=[0.5], colors="c", linewidths=0.55)
        Gc = np.where(mk, 3.0, 1.0)
        Gc = np.where(strip_m, 0.98 * Gc, Gc)
        pth = shortest_path_coords(Gc, dfld >= 0.90)
        if pth is not None:
            axd.plot(pth[:, 0], pth[:, 1], ",", color="w", ms=0.7)
        axd.set_xticks([]); axd.set_yticks([])
        axd.set_title(ttl, fontsize=8.2)
    save_both(fig, "Fig_FEM_Benchmark")


def build_new_resolution_strip_power_figure():
    """New Fig_Resolution_Strip.pdf (R1.3, R1.5, R1.9, R2.S2):
       (a) Resolution study N in {127, 255, 381}: R_sigma and R_path parity against N=381 (highlighting top-6 curvature paths)
       (b) Weak-strip removal & shifts on 24 multi-inclusion cells: no strip & shifted strip vs baseline strip
       (c) 200-rep Monte Carlo power curves of the local-swap conditional test across noise levels
    """
    df_res = pd.read_csv(HERE / "resolution_127_255_381.csv")
    df_str = pd.read_csv(HERE / "weak_strip_study_24.csv")
    df_pow = pd.read_csv(HERE / "power_200rep.csv")

    fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.45))

    # (a) Discretization discrepancy |R(N) - R(375)| for N=127 and N=255 on the 14 cells solved at N=375
    df_res = df_res[df_res["has_381"]].reset_index(drop=True)
    curv = df_res["is_top6_curv"].values
    other = ~curv
    ax[0].scatter(df_res.loc[other, "abs_dRs_127_381"], df_res.loc[other, "abs_dRp_127_381"],
                  marker="o", color="0.55", s=22, label=r"$N=127$ vs $375$ (other $8$ cells)")
    ax[0].scatter(df_res.loc[curv, "abs_dRs_127_381"], df_res.loc[curv, "abs_dRp_127_381"],
                  marker="^", color="#A63D40", s=30, label=r"$N=127$ vs $375$ (top-6 curvature)")
    ax[0].scatter(df_res.loc[other, "abs_dRs_255_381"], df_res.loc[other, "abs_dRp_255_381"],
                  marker="o", color="#10324F", s=22, label=r"$N=255$ vs $375$ (other $8$ cells)")
    ax[0].scatter(df_res.loc[curv, "abs_dRs_255_381"], df_res.loc[curv, "abs_dRp_255_381"],
                  marker="^", color="#4C8C4A", s=30, label=r"$N=255$ vs $375$ (top-6 curvature)")
    ax[0].axvline(0.01, color="gray", ls=":", lw=0.9)
    ax[0].axhline(0.02, color="gray", ls="--", lw=0.9)
    ax[0].set_ylim(-0.006, 0.165)
    ax[0].set_xlabel(r"$|\Delta R_\sigma|$ relative to $N=375$ ($h/\ell=0.107$)")
    ax[0].set_ylabel(r"$|\Delta R_{\rm path}|$ relative to $N=375$")
    ax[0].set_title(r"(a) Grid convergence ($14$ cells, fixed $\ell=0.025L$)", fontsize=9.3)
    ax[0].legend(fontsize=6.5, loc="upper left", framealpha=0.9)

    # (b) Weak-strip invariance on 24 multi-inclusion cells
    ax[1].scatter(df_str["ln_cpath_true_base095"], df_str["ln_cpath_true_nostrip"],
                  marker="o", color="#10324F", s=24, label="no weak strip ($G_c$ unperturbed)")
    ax[1].scatter(df_str["ln_cpath_true_base095"], df_str["ln_cpath_true_x025"],
                  marker="s", facecolors="none", edgecolors="#A63D40", s=24, label="strip shifted to $x_1=0.25$")
    ax[1].scatter(df_str["ln_cpath_true_base095"], df_str["ln_cpath_true_x050"],
                  marker="^", facecolors="none", edgecolors="#4C8C4A", s=26, label="strip shifted to $x_1=0.50$")
    lims = [df_str["ln_cpath_true_base095"].min() - 0.01, df_str["ln_cpath_true_base095"].max() + 0.01]
    ax[1].plot(lims, lims, "k:", lw=1.0)
    ax[1].set_xlabel(r"$\ln C_{\rm path}^{\rm true}$ (baseline strip at $x_1=0.95$)")
    ax[1].set_ylabel(r"$\ln C_{\rm path}^{\rm true}$ (no strip / shifted strip)")
    ax[1].set_title(r"(b) Weak-strip sensitivity ($24$ cells, $n>1$)", fontsize=9.3)
    ax[1].legend(fontsize=7.0, loc="upper left")

    # (c) 200-rep Monte Carlo power curves of conditional test (local swap, worst-case Omega(1%))
    styles_p = [
        ("gaps_to_hazard", 0.08, "#4C8C4A", "o-", r"gaps$\to R_H$ ($\sigma_\varepsilon=0.08$, transl.)"),
        ("gaps_to_hazard", 0.15, "#10324F", "s-", r"gaps$\to R_H$ ($\sigma_\varepsilon=0.15$, mean res.)"),
        ("gaps_to_hazard", 0.50, "#A63D40", "^--", r"gaps$\to R_H$ ($\sigma_\varepsilon=0.50$, max res.)"),
        ("gaps_to_strength", 0.01, "#D9822B", "D:", r"gaps$\to R_\sigma$ ($\sigma_\varepsilon=0.01$, res.)"),
    ]
    for stp, nz, col_p, st_p, lbl_p in styles_p:
        sub = df_pow[(df_pow["step"] == stp) & (np.isclose(df_pow["noise"], nz))].sort_values("var_share_of_total_y")
        ax[2].plot(100.0 * sub["var_share_of_total_y"], sub["power_worst_case_200rep"], st_p, color=col_p, lw=1.4, ms=4, label=lbl_p)
    ax[2].axhline(0.80, color="k", ls=":", lw=0.9, label="80% power")
    ax[2].axhline(0.05, color="gray", ls=":", lw=0.7)
    ax[2].set_xlabel("variance share of added block (%)")
    ax[2].set_ylabel(r"rejection probability at $\alpha=0.05$ ($200$ reps)")
    ax[2].set_title(r"(c) Conditional permutation test power", fontsize=9.3)
    ax[2].legend(fontsize=6.5, loc="lower right")

    fig.tight_layout()
    save_both(fig, "Fig_Resolution_Strip")


def main():
    print("Building fixed existing figures...", flush=True)
    build_existing_fixed_figures()
    print("Building updated 4-panel Fig7 (TCD, comparators, ell-scaling, C1/C2 residuals)...", flush=True)
    build_updated_fig7_tcd()
    print("Building new Fig_FEM_Benchmark...", flush=True)
    build_new_fem_benchmark_figure()
    print("Building new Fig_Resolution_Strip...", flush=True)
    build_new_resolution_strip_power_figure()
    print("All figures built successfully!", flush=True)


if __name__ == "__main__":
    main()
