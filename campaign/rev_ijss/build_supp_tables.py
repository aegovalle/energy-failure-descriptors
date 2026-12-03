#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates `revision_IJSS_v10/02_supplementary_material/supplementary_tables.tex`
directly from the verified campaign and revision JSON/CSV outputs.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
OUT_FILE = CAMP.parent / "revision_IJSS_v10" / "02_supplementary_material" / "supplementary_tables.tex"


def main():
    cond_sens = pd.read_csv(HERE / "cond_sensitivity.csv")
    pow_df = pd.read_csv(HERE / "power_200rep.csv")
    pow_js = json.loads((HERE / "power_and_noeffect_bounds.json").read_text(encoding="utf-8"))
    tcd_js = json.loads((HERE / "tcd_nested_and_comparators.json").read_text(encoding="utf-8"))
    c12_js = json.loads((HERE / "c1_c2_extrapolation.json").read_text(encoding="utf-8"))
    rpath_js = json.loads((HERE / "rpath_reanalysis.json").read_text(encoding="utf-8"))
    pfc_js = json.loads((HERE / "pf_campaigns_summary.json").read_text(encoding="utf-8"))

    lines = []

    # 1. Original tab:S-cond with \rho_c -> \kappa_c + explicit local-swap Holm column + X8 (cov -> path)
    lines.append(r"""\begin{table}[ht]\centering\scriptsize\setlength{\tabcolsep}{2.2pt}
\resizebox{\textwidth}{!}{\begin{tabular}{llcccccccc}\toprule
 & & \multicolumn{3}{c}{resampling sampler (sensitivity only), standardized} & \multicolumn{2}{c}{resampling, Mahalanobis} & \multicolumn{3}{c}{local swap (inference)}\\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}
Code & Step & $\kappa_{\rm c}$ ($p_{\rm c}$) & Holm & mean: $\kappa_{\rm c}$ ($p_{\rm c}$) & $\kappa_{\rm c}$ ($p_{\rm c}$) & mean: $\kappa_{\rm c}$ ($p_{\rm c}$) & $\kappa_{\rm c}$ & $p_{\rm c}$ & Holm\\\midrule
P1 & gaps $\to$ hazard & 0.87 (0.110) & 0.440 & 1.13 (0.876) & 0.95 (0.179) & 0.84 (0.117) & 0.86 & 0.229 & 0.916\\
P2 & covariance $\to$ hazard & 0.96 (0.309) & 0.927 & 0.65 (0.011) & 0.84 (0.119) & 0.66 (0.020) & 0.94 & 0.618 & 1.000\\
P3 & gaps $\to$ strength & 1.05 (1.000) & 1.000 & 1.12 (0.891) & 0.96 (0.292) & 0.88 (0.128) & 1.04 & 1.000 & 1.000\\
P4 & hazard $\to$ strength & 0.52 (0.001) & 0.005 & 0.60 (0.000) & 0.53 (0.001) & 0.55 (0.000) & 0.64 & 0.144 & 0.720\\
P5 & ligament $\to$ hazard & 0.93 (0.324) & 0.927 & 0.68 (0.000) & 0.92 (0.326) & 0.71 (0.001) & 1.01 & 0.620 & 1.000\\
X1 & positive control: gaps $\to$ matrix energy & 0.66 (0.004) & --- & 0.78 (0.004) & 0.85 (0.059) & 0.81 (0.014) & 0.44 & 0.004 & ---\\
X2 & split $\to$ hazard & 0.86 (0.138) & --- & 0.87 (0.188) & 0.56 (0.001) & 0.48 (0.000) & 0.85 & 0.307 & ---\\
X3 & split $\to$ strength & 0.99 (0.501) & --- & 0.91 (0.220) & 0.76 (0.038) & 0.74 (0.018) & 0.98 & 0.362 & ---\\
X4 & covariance $\to$ strength & 0.98 (0.387) & --- & 0.82 (0.102) & 1.01 (0.498) & 0.93 (0.341) & 1.04 & 0.737 & ---\\
X5 & gaps $\to$ path & 0.52 (0.062) & --- & 0.96 (0.326) & 1.17 (0.774) & 0.92 (0.198) & 0.96 & 0.581 & ---\\
X6 & minimum cut $\to$ path & 0.75 (0.156) & --- & 1.08 (0.794) & 0.75 (0.152) & 1.06 (0.723) & 0.92 & 0.791 & ---\\
X7 & tail $I$ $\to$ strength & 0.82 (0.012) & --- & 0.79 (0.019) & 0.83 (0.022) & 0.83 (0.038) & 0.90 & 0.393 & ---\\
X8 & covariance $\to$ path & --- & --- & --- & --- & --- & 0.98 & 0.478 & ---\\
M2 & gaps $\to$ hazard, $\beta=2$ & 0.98 (0.489) & --- & 1.01 (0.527) & 0.96 (0.425) & 0.86 (0.097) & 0.87 & 0.230 & ---\\
M5 & gaps $\to$ hazard, $\beta=5$ & 0.93 (0.165) & --- & 1.03 (0.646) & 0.86 (0.128) & 0.82 (0.038) & 0.94 & 0.275 & ---\\
M10 & gaps $\to$ hazard, $\beta=10$ & 0.88 (0.162) & --- & 1.13 (0.868) & 0.98 (0.410) & 0.84 (0.131) & 0.87 & 0.239 & ---\\
M40 & gaps $\to$ hazard, $\beta=40$ & 0.90 (0.062) & --- & 1.02 (0.559) & 0.86 (0.035) & 0.83 (0.056) & 0.89 & 0.177 & ---\\
\midrule\multicolumn{10}{l}{Mechanics-preserving Hill--Mandel share swap ($t_i=f_{m,i}\Delta^E_{m,i}/D_i$, reconstructing $\Delta'^{\,E}_{m,i}=t_jD_i/f_{m,i}$, $\Delta'^{\,E}_{i,i}=(1-t_j)D_i/f_{i,i}$; identity defect $5.6\times10^{-17}$):}\\
\multicolumn{10}{l}{P1: $\kappa_{\rm c}=0.92$ ($p_{\rm c}=0.289$, Holm $1.000$; Mahal.\ $1.01$, $0.739$); P3: $1.04$ ($1.000$, Holm $1.000$; Mahal.\ $0.93$, $0.074$); X1 (pos.\ ctrl): $0.63$ ($0.016$; mean $0.88$, $0.049$); X5: $0.88$ ($0.498$).}\\
\bottomrule\end{tabular}}
\caption{Conditional permutation tests on the 150 multi-inclusion cells at $q=1\%$ (2000 resamples; $\kappa_{\rm c}$ denotes observed statistic divided by conditional null mean). P1--P5: primary family with explicit step-down Holm p-values reported separately for both the inference local-swap test (rightmost column) and the sensitivity model-resampling test; X, M: exploratory (for X8, local-swap mean statistic is $\kappa_{\rm c}=1.09$, $p_{\rm c}=0.799$). Local swap exchanges $\eta$ between $k_{\rm nn}=5$ nearest neighbours in the $\Psi_k$ metric and is used for all inference. The parametric quadratic resampling sampler is anti-conservative on realistic conditional nulls and is shown only as a sensitivity contrast.}\label{tab:S-cond}\end{table}""")

    # 2. NEW tab:S-cond-sens (11-configuration sensitivity grid, R1.5)
    cfg_labels = {
        "baseline_k5_swap_q1_euc": r"$k=5$, pair swap, $q=1\%$, Euclid.\ (base)",
        "k3_swap_q1_euc": r"$k=3$, pair swap, $q=1\%$, Euclid.",
        "k10_swap_q1_euc": r"$k=10$, pair swap, $q=1\%$, Euclid.",
        "k20_swap_q1_euc": r"$k=20$, pair swap, $q=1\%$, Euclid.",
        "k5_block_q1_euc": r"$k=5$, block $k$NN, $q=1\%$, Euclid.",
        "k10_block_q1_euc": r"$k=10$, block $k$NN, $q=1\%$, Euclid.",
        "k5_swap_q2_euc": r"$k=5$, pair swap, $q=2\%$, Euclid.",
        "k5_swap_q5_euc": r"$k=5$, pair swap, $q=5\%$, Euclid.",
        "k5_swap_q1_mahal": r"$k=5$, pair swap, $q=1\%$, Mahal.",
        "k5_swap_q1_rank": r"$k=5$, pair swap, $q=1\%$, rank",
        "k10_block_q2_mahal": r"$k=10$, block $k$NN, $q=2\%$, Mahal.",
    }
    steps_order = [
        "P1_gaps_hazard", "P2_cov_hazard", "P3_gaps_strength",
        "P4_hazard_strength", "P5_ligament_hazard", "X1_posctrl_matrixE", "TCD_J15_strength"
    ]
    lines.append(r"""\begin{table}[ht]\centering\scriptsize\setlength{\tabcolsep}{2.3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{lccccccc}\toprule
Configuration ($k_{\rm nn}$, exchange rule, $q$, metric) & P1: gaps$\to R_H$ & P2: cov$\to R_H$ & P3: gaps$\to R_\sigma$ & P4: $R_H\to R_\sigma$ & P5: $A_\ell\to R_H$ & X1: pos.\ ctrl & $J_{1.5\ell}\to R_\sigma$\\\midrule""")
    for cfg, lbl in cfg_labels.items():
        sub = cond_sens[cond_sens["config"] == cfg].set_index("step")
        cells = []
        for stp in steps_order:
            r = sub.loc[stp]
            cells.append(f"{r['rho_c_max']:.2f} ({r['p_c_max']:.3f})")
        lines.append(f"{lbl} & " + " & ".join(cells) + r"\\")
    lines.append(r"\midrule\multicolumn{8}{l}{Secondary mean-$|R_i-R_j|$ statistic $\kappa_{\rm c}$ ($p_{\rm c}$) for P5 ($A_\ell\to R_H$) and $J_{1.5\ell}\to R_\sigma$ across configurations:}\\")
    p5_m = [f"{cond_sens[(cond_sens.config==c)&(cond_sens.step=='P5_ligament_hazard')]['p_c_mean'].values[0]:.3f}" for c in cfg_labels]
    j15_m = [f"{cond_sens[(cond_sens.config==c)&(cond_sens.step=='TCD_J15_strength')]['p_c_mean'].values[0]:.3f}" for c in cfg_labels]
    lines.append(r"\multicolumn{8}{l}{P5 ($A_\ell\to R_H$, mean stat $p_{\rm c}$): min--max across all 11 settings = $" + f"{min(p5_m)}$--${max(p5_m)}" + r"$; $J_{1.5\ell}\to R_\sigma$ (mean stat $p_{\rm c}$): all $= 0.001$.}\\")
    lines.append(r"""\bottomrule\end{tabular}}
\caption{Sensitivity of the local conditional permutation test on the 150 multi-inclusion cells (1000 resamples per entry; cells report worst-case $\kappa_{\rm c}$ and unadjusted one-sided $p_{\rm c}$ in brackets) to neighbour count $k_{\rm nn}\in\{3,5,10,20\}$, exchange rule (pairwise swap with a random neighbour vs.\ full shuffle within $k_{\rm nn}$-blocks), coverage $q\in\{1\%,2\%,5\%\}$, and descriptor metric (standardized Euclidean, Mahalanobis, rank). Holm-adjusted primary worst-case decisions on P1--P3 and P5 remain non-significant across all 11 settings ($p_{\rm Holm}\ge 0.205$; under Mahalanobis at $q=1\%$, P3 has raw $p_{\rm c}=0.041$ and $p_{\rm Holm}=0.205$), and $J_{1.5\ell}\to R_\sigma$ remains significant across all Euclidean and Mahalanobis configurations ($p_{\rm c}\le 0.006$). Block $k$NN shuffling lowers raw $p_{\rm c}$ on P4 ($R_H\to R_\sigma$) to $0.001$--$0.014$ by exchanging across broader $\Psi_k$ balls, reaching primary-family Holm significance in two of the three block-shuffle configurations ($p_{\rm Holm}=0.070, 0.005,$ and $0.030$); exploratory X1 ($\Delta_m^E\to\langle W\rangle_{Y_m}$) gives $p_{\rm c}=0.001$--$0.009$ on the Euclidean supremum at $q=1\%,5\%$ ($0.188$ at $q=2\%$, where the mean statistic gives $p_{\rm c}=0.002$) and loses sensitivity under Mahalanobis whitening ($p_{\rm c}=0.782$) due to quadratic colinearity; and rank distances lose single-pair supremum sensitivity on $J_{1.5\ell}\to R_\sigma$ ($p_{\rm c}=0.987$) while retaining $p_{\rm c}=0.001$ on the mean statistic.}\label{tab:S-cond-sens}\end{table}""")

    # 3. Mahalanobis, m-sweep, dupcoord, dissipation
    lines.append(r"""\begin{table}[ht]\centering\small
\begin{tabular}{llcccc}\toprule Target & Level & ratio, standardized & ratio, Mahalanobis & $p$, std. & $p$, Mahal.\\\midrule
$R_H$ & $G1$ & 0.910 & 0.909 & 0.298 & 0.289\\
$R_H$ & $GL$ & 0.701 & 0.697 & 0.011 & 0.010\\
$R_H$ & $G2$ & 0.532 & 0.529 & 0.000 & 0.000\\
$R_H$ & $E0$ & 0.296 & 0.273 & 0.000 & 0.000\\
$R_H$ & $E1$ & 0.282 & 0.325 & 0.000 & 0.000\\
$R_H$ & $E0+$cov & 0.343 & 0.341 & 0.000 & 0.000\\
$R_H$ & $E0+$split & 0.271 & 0.187 & 0.000 & 0.000\\
$R_\sigma$ & $G1$ & 0.938 & 0.937 & 0.332 & 0.329\\
$R_\sigma$ & $GL$ & 1.087 & 1.081 & 0.746 & 0.733\\
$R_\sigma$ & $G2$ & 0.945 & 0.958 & 0.357 & 0.395\\
$R_\sigma$ & $E0$ & 0.768 & 0.782 & 0.110 & 0.137\\
$R_\sigma$ & $E1$ & 0.797 & 0.713 & 0.176 & 0.044\\
$R_\sigma$ & $E0+$cov & 0.720 & 0.716 & 0.057 & 0.073\\
$R_\sigma$ & $E0+$split & 0.716 & 0.532 & 0.040 & 0.000\\
$R_\sigma$ & $T1$ & 0.613 & 0.609 & 0.001 & 0.001\\
$R_\sigma$ & $E1+R_H$ & 0.394 & 0.395 & 0.000 & 0.000\\
$R_{\rm path}$ & $G1$ & 0.691 & 0.750 & 0.047 & 0.159\\
$R_{\rm path}$ & $GL$ & 0.754 & 0.750 & 0.166 & 0.153\\
$R_{\rm path}$ & $G2$ & 0.791 & 0.786 & 0.226 & 0.232\\
$R_{\rm path}$ & $E0$ & 0.332 & 0.363 & 0.000 & 0.000\\
$R_{\rm path}$ & $E1$ & 0.352 & 0.769 & 0.000 & 0.127\\
$R_{\rm path}$ & $E0+$cov & 0.354 & 0.338 & 0.000 & 0.000\\
$R_{\rm path}$ & $E0+$split & 0.740 & 0.726 & 0.100 & 0.076\\
$R_{\rm path}$ & $T1$ & 0.425 & 0.417 & 0.001 & 0.000\\
$R_{\rm path}$ & $E1+R_H$ & 0.435 & 0.756 & 0.000 & 0.116\\
\bottomrule\end{tabular}
\caption{Equal-coverage ratios $\Om(q)/\Om^{\rm null}$ at $q=1\%$ on the 150 multi-inclusion cells under standardized Euclidean and Mahalanobis (whitened pseudo-inverse) metrics (2000 permutations).}\label{tab:S-mahal}\end{table}

\begin{table}[ht]\centering\small
\begin{tabular}{llccccc}\toprule Scope & Level & $\beta=2$ & 5 & 10 & 20 & 40\\\midrule
all (216) & $G1$ & 1.230 (-0.10) & 1.049 (0.22) & 0.731 (0.21) & 0.776 (0.14) & 0.743 (0.11)\\
all (216) & $GL$ & 0.072 (0.22) & 0.495 (0.54) & 0.689 (0.63) & 0.613 (0.72) & 0.535 (0.77)\\
all (216) & $E0$ & 0.006 (0.90) & 0.033 (0.80) & 0.113 (0.62) & 0.258 (0.42) & 0.268 (0.29)\\
all (216) & $E1$ & 0.007 (0.97) & 0.036 (0.96) & 0.122 (0.91) & 0.262 (0.83) & 0.296 (0.78)\\
all (216) & $E0+$cov & 0.007 (0.97) & 0.035 (0.97) & 0.123 (0.91) & 0.260 (0.81) & 0.266 (0.75)\\
all (216) & $E0+$split & 0.007 (0.99) & 0.035 (0.99) & 0.122 (0.94) & 0.240 (0.87) & 0.225 (0.85)\\
$n>1$ (150) & $G1$ & 0.226 (0.99) & 0.604 (0.93) & 0.832 (0.77) & 0.912 (0.62) & 0.932 (0.55)\\
$n>1$ (150) & $GL$ & 0.217 (0.99) & 0.625 (0.93) & 0.754 (0.81) & 0.702 (0.74) & 0.659 (0.72)\\
$n>1$ (150) & $E0$ & 0.026 (1.00) & 0.049 (0.98) & 0.124 (0.88) & 0.296 (0.75) & 0.363 (0.68)\\
$n>1$ (150) & $E1$ & 0.021 (1.00) & 0.045 (0.98) & 0.129 (0.89) & 0.279 (0.78) & 0.343 (0.73)\\
$n>1$ (150) & $E0+$cov & 0.026 (1.00) & 0.058 (0.99) & 0.168 (0.93) & 0.343 (0.81) & 0.363 (0.74)\\
$n>1$ (150) & $E0+$split & 0.020 (1.00) & 0.044 (0.99) & 0.124 (0.92) & 0.272 (0.82) & 0.298 (0.76)\\
\bottomrule\end{tabular}
\caption{Hazard exponent sweep: $\Om/\Om^{\rm null}$ at $q=1\%$ ($10^4$ permutations) and, in brackets, linear $R^2_{\rm LOCO}$.}\label{tab:S-msweep}\end{table}

\begin{table}[ht]\centering\small
\begin{tabular}{llccc}\toprule Scope & Target & Level & base ratio & with one duplicated component (min--max)\\\midrule
all & $R_H$ & $E0$ & 0.259 & 0.258--0.259\\
all & $R_H$ & $E1$ & 0.262 & 0.256--0.264\\
all & $R_H$ & $G1$ & 0.777 & 0.493--0.775\\
all & $R_H$ & $GL$ & 0.614 & 0.611--0.615\\
$n>1$ & $R_H$ & $E0$ & 0.297 & 0.295--0.297\\
$n>1$ & $R_H$ & $E1$ & 0.278 & 0.276--0.329\\
$n>1$ & $R_H$ & $G1$ & 0.907 & 0.518--0.912\\
$n>1$ & $R_H$ & $GL$ & 0.700 & 0.697--0.702\\
$n>1$ & $R_{\rm path}$ & $E0$ & 0.329 & 0.325--0.330\\
$n>1$ & $R_{\rm path}$ & $E1$ & 0.351 & 0.346--0.448\\
$n>1$ & $R_{\rm path}$ & $G1$ & 0.685 & 0.690--1.056\\
$n>1$ & $R_\sigma$ & $E0$ & 0.766 & 0.765--0.771\\
$n>1$ & $R_\sigma$ & $E1$ & 0.800 & 0.789--0.801\\
\bottomrule\end{tabular}
\caption{Redundant-coordinate control under the standardized Euclidean metric (duplicating each standardized component in turn; under the Mahalanobis metric the change is identically zero).}\label{tab:S-dup}\end{table}

\begin{table}[ht]\centering\small
\begin{tabular}{cccccc}\toprule $N$ & $k_{\rm r}$ & load step & dissipation & plateau$/\ell$ & support$/\ell$\\\midrule
127 & $10^{-2}$ & $0.01\,\varepsilon_0$ & 2.248 & 3.15 & 7.56\\
127 & $10^{-2}$ & $0.001\,\varepsilon_0$ & 2.247 & 3.15 & 7.56\\
127 & $10^{-3}$ & $0.01\,\varepsilon_0$ & 1.340 & 1.26 & 4.41\\
127 & $10^{-3}$ & $0.001\,\varepsilon_0$ & 1.340 & 1.26 & 4.41\\
127 & $10^{-4}$ & $0.01\,\varepsilon_0$ & 1.112 & 0.63 & 3.78\\
127 & $10^{-4}$ & $0.001\,\varepsilon_0$ & 1.112 & 0.63 & 3.78\\
255 & $10^{-3}$ & $0.01\,\varepsilon_0$ & 1.378 & 0.94 & 5.02\\
255 & $10^{-4}$ & $0.01\,\varepsilon_0$ & 1.166 & 0.63 & 4.39\\
\bottomrule\end{tabular}
\caption{Regularized dissipation of the homogeneous cell at separation ($G_cL=0.98$) across three residual stiffnesses and two load steps.}\label{tab:S-diss}\end{table}""")

    # 4. Upgraded 200-repetition Monte Carlo power calibration table (tab:S-power)
    lines.append(r"""\begin{table}[ht]\centering\scriptsize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lccccc}\toprule
Step & Noise $\sigma_\eps$ & $\lambda$ & Variance share (\%) & Power, worst case $\Om(1\%)$ & Power, mean $|R_i-R_j|$\\\midrule""")
    step_names = {
        "gaps_to_hazard": r"gaps $\to R_H$",
        "cov_to_hazard": r"cov $\to R_H$",
        "gaps_to_strength": r"gaps $\to R_\sigma$",
    }
    for _, rw in pow_df[pow_df["lambda"].isin([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])].iterrows():
        lines.append(
            f"{step_names[rw['step']]} & {rw['noise']:.2f} & {rw['lambda']:.1f} & "
            f"{100.0*rw['var_share_of_total_y']:.1f} & {rw['power_worst_case_200rep']:.3f} & {rw['power_mean_stat_200rep']:.3f}\\\\"
        )
    p80 = pow_js["power_80pct_thresholds"]
    lines.append(r"\midrule\multicolumn{6}{l}{Interpolated minimum incremental variance share detected with $80\%$ power ($\alpha=0.05$, 200 repetitions):}\\")
    lines.append(
        r"\multicolumn{6}{l}{gaps $\to R_H$: $"
        f"{100*p80['gaps_to_hazard_noise_0.08']['worst_case']:.1f}\\%$ (worst) / ${100*p80['gaps_to_hazard_noise_0.08']['mean_stat']:.1f}\\%$ (mean) at $\\sigma_\\eps=0.08$; "
        f"${100*p80['gaps_to_hazard_noise_0.15']['worst_case']:.1f}\\%$ / ${100*p80['gaps_to_hazard_noise_0.15']['mean_stat']:.1f}\\%$ at $\\sigma_\\eps=0.15$; "
        f"${100*p80['gaps_to_hazard_noise_0.5']['worst_case']:.1f}\\%$ / ${100*p80['gaps_to_hazard_noise_0.5']['mean_stat']:.1f}\\%$ at $\\sigma_\\eps=0.50$.}}\\\\"
    )
    lines.append(
        r"\multicolumn{6}{l}{cov $\to R_H$: $"
        f"{100*p80['cov_to_hazard_noise_0.15']['worst_case']:.1f}\\%$ / ${100*p80['cov_to_hazard_noise_0.15']['mean_stat']:.1f}\\%$ at $\\sigma_\\eps=0.15$; "
        f"${100*p80['cov_to_hazard_noise_0.5']['worst_case']:.1f}\\%$ / ${100*p80['cov_to_hazard_noise_0.5']['mean_stat']:.1f}\\%$ at $\\sigma_\\eps=0.50$; "
        f"gaps $\\to R_\\sigma$ ($\\sigma_\\eps=0.01$): ${100*p80['gaps_to_strength_noise_0.01']['worst_case']:.1f}\\%$ / ${100*p80['gaps_to_strength_noise_0.01']['mean_stat']:.1f}\\%$.}}\\\\"
    )
    lines.append(r"""\bottomrule\end{tabular}
\caption{Graduated Monte Carlo size ($\lambda=0$) and power ($\lambda>0$) calibration of the local-swap conditional permutation test on the 150 multi-inclusion cells (\texttt{run\_cond\_sensitivity\_and\_power} in \texttt{rev\_ijss/rev\_reanalysis.py}: 200 independent synthetic repetitions per row; 199 conditional swaps per test; rejection rate at nominal $\alpha=0.05$). Noise benchmarks $\sigma_\eps=0.08, 0.15, 0.50$ match the single-disk translation spread, mean $N=127\to255$ resolution shift, and worst-case $N=127\to255$ shift of $R_H$; $\sigma_\eps=0.01$ matches the resolution noise of $R_\sigma$. At $\lambda=0$, empirical rejection is conservative ($0.005$--$0.040$) across $\sigma_\eps\in\{0.15,0.50,0.01\}$, whereas at the very low noise $\sigma_\eps=0.08$ smooth variation of $R_H$ across finite $k_{\rm nn}=5$ balls produces mild liberality ($20/200=0.100$, exact 95\% binomial CI $[0.062,0.150]$ on worst case; $32/200=0.160$, $[0.112,0.218]$ on mean); interpretation in the main text therefore relies on the conservative $\sigma_\eps\in\{0.15,0.50,0.01\}$ benchmarks. Simulated 80\%-power variance shares describe sensitivity against linear-additive synthetic alternatives rather than deterministic upper bounds on real effects.}\label{tab:S-power}\end{table}""")

    # Remove accidental extra closing brace in the two multicolumn lines above!
    lines[-3] = lines[-3].replace(".}}\\\\", ".}\\\\")
    lines[-2] = lines[-2].replace(".}}\\\\", ".}\\\\")

    # 5. Resolution, kr, dE, and weak-strip summary table (tab:S-res-strip)
    rs_sum = pfc_js["resolution_summary"]
    kr_sum = pfc_js["kres_and_loadstep_summary"]
    st_sum = pfc_js["weak_strip_summary_24_multi_inc"]
    s14 = rs_sum["subset14_with_375"]
    t6 = rs_sum["top6_highest_curvature"]
    lines.append(rf"""\begin{{table}}[ht]\centering\small
\resizebox{{\textwidth}}{{!}}{{\begin{{tabular}}{{lcccc}}\toprule
Study / comparison & Cells & $\max|\Delta R_\sigma|$ (mean) & $\max|\Delta R_{{\rm path}}|$ & Rank corr.\ / IoU\\\midrule
Grid $N=127\to 255$ ($h/\ell=0.31\to 0.16$) & {rs_sum['n_cells_255']} & {rs_sum['all_127_vs_255']['max_abs_dRs']:.4f} ({rs_sum['all_127_vs_255']['mean_abs_dRs']:.4f}) & {rs_sum['all_127_vs_255']['max_abs_dRp']:.4f} & median IoU $= {rs_sum['all_127_vs_255']['median_jaccard_127_255']:.2f}$\\
Grid $N=127\to 375$ ($h/\ell=0.31\to 0.107$) & {rs_sum['n_cells_375']} & {s14['max_abs_dRs_127_375']:.4f} ({s14['mean_abs_dRs_127_375']:.4f}) & {s14['max_abs_dRp_127_375']:.4f} & Spearman $R_\sigma / R_{{\rm path}} = {s14['spearman_Rs_127_375_inclusions']:.3f} / {s14['spearman_Rp_127_375_inclusions']:.3f}$\\
Grid $N=255\to 375$ ($h/\ell=0.16\to 0.107$) & {rs_sum['n_cells_375']} & {s14['max_abs_dRs_255_375']:.4f} ({s14['mean_abs_dRs_255_375']:.4f}) & {s14['max_abs_dRp_255_375']:.4f} & median IoU $= {s14['median_jaccard_255_375']:.2f}$\\
Top-6 highest-curvature paths ($N=255\to 375$) & 6 & {t6['max_abs_dRs_255_375']:.4f} & {t6['max_abs_dRp_255_375']:.4f} & median IoU $= {t6['median_jaccard_255_375']:.2f}$\\
Residual stiffness $k_{{\rm r}}=10^{{-4}}$ vs.\ $10^{{-3}}$ & {kr_sum['n_cells']} & {kr_sum['S_reg_kres_vs_1e3']['0.0001']['max_abs_dR_sigma']:.4f} ({kr_sum['S_reg_kres_vs_1e3']['0.0001']['mean_abs_dR_sigma']:.4f}) & {kr_sum['S_reg_kres_vs_1e3']['0.0001']['max_abs_dR_path']:.4f} & $\langle\Delta\Gamma\rangle = {kr_sum['S_reg_kres_vs_1e3']['0.0001']['mean_dGamma_diss']:+.2f}$\\
Residual stiffness $k_{{\rm r}}=10^{{-2}}$ vs.\ $10^{{-3}}$ & {kr_sum['n_cells']} & {kr_sum['S_reg_kres_vs_1e3']['0.01']['max_abs_dR_sigma']:.4f} ({kr_sum['S_reg_kres_vs_1e3']['0.01']['mean_abs_dR_sigma']:.4f}) & {kr_sum['S_reg_kres_vs_1e3']['0.01']['max_abs_dR_path']:.4f} & $\langle\Delta\Gamma\rangle = {kr_sum['S_reg_kres_vs_1e3']['0.01']['mean_dGamma_diss']:+.2f}$\\
Load increment $\Delta\bar\eps=0.005\,\eps_0$ vs.\ $0.01\,\eps_0$ & {kr_sum['n_cells']} & {kr_sum['S_reg_dE_vs_0.01']['0.005']['max_abs_dR_sigma']:.4f} ({kr_sum['S_reg_dE_vs_0.01']['0.005']['mean_abs_dR_sigma']:.4f}) & {kr_sum['S_reg_dE_vs_0.01']['0.005']['max_abs_dR_path']:.4f} & ---\\
Load increment $\Delta\bar\eps=0.0025\,\eps_0$ vs.\ $0.01\,\eps_0$ & {kr_sum['n_cells']} & {kr_sum['S_reg_dE_vs_0.01']['0.0025']['max_abs_dR_sigma']:.4f} ({kr_sum['S_reg_dE_vs_0.01']['0.0025']['mean_abs_dR_sigma']:.4f}) & {kr_sum['S_reg_dE_vs_0.01']['0.0025']['max_abs_dR_path']:.4f} & ---\\
Weak strip removed / shifted ($x_1\in\{{0.25,0.50\}}$) vs.\ $0.95$ & 24 ($n>1$) & rel.\ $\Delta\Sigma_{{\rm peak}}\le {st_sum['max_rel_diff_sigma_peak_across_strips']:.4f}$ (med.\ {st_sum['median_rel_diff_sigma_peak_across_strips']:.4f}) & $|\Delta\ln C_{{\rm path}}^{{\rm true}}|\le {st_sum['max_abs_diff_ln_cpath_true_across_strips']:.4f}$ (med.\ {st_sum['median_abs_diff_ln_cpath_true_across_strips']:.4f}) & median IoU $= {st_sum['median_jaccard_base_vs_nostrip']:.2f}$; double-winding: {st_sum['n_double_winding']}/24\\
\bottomrule\end{{tabular}}}}
\caption{{Systematic resolution, residual-stiffness, load-increment, and weak-strip sensitivity summary. Strength counterexample gap $\Delta R_\sigma$ (cell~49 minus cell~73): ${rs_sum['strength_counterexample_49_73']['dRs_127']:+.3f}$ ($N=127$), ${rs_sum['strength_counterexample_49_73']['dRs_255']:+.3f}$ ($N=255$), and ${rs_sum['strength_counterexample_49_73']['dRs_375']:+.3f}$ ($N=375$). The single-cell $|\Delta R_{{\rm path}}|$ maxima ($0.1430$ on $127\to 375$, $0.1782$ at $k_{{\rm r}}=10^{{-2}}$, and $0.1217$ at $\Delta\bar\eps=0.005,0.0025\,\eps_0$) all arise from branch switching between two competing corridors in 9-disk cell \texttt{{id=105}} (between $N=255$ and $375$, $|\Delta R_{{\rm path}}|=0.0100$ on \texttt{{id=105}}).}}\label{{tab:S-res-strip}}\end{{table}}""")

    # 6. Strength variance decomposition (tab:S-decomp)
    lines.append(r"""\begin{table}[ht]\centering\small
\resizebox{\textwidth}{!}{\begin{tabular}{lcccccccc}\toprule Scope & var stiff. & var onset & var growth & $\rho$(st,on) & $\rho$(st,gr) & $\rho$(on,gr) & corr($R_\sigma$, onset part) & slope\\\midrule
180 inclusions & 0.0157 & 0.0633 & 0.0291 & -0.66 & 0.01 & -0.70 & 0.47 & 0.20\\
150, $n>1$ & 0.0158 & 0.0582 & 0.0214 & -0.72 & 0.03 & -0.64 & 0.54 & 0.28\\
$n>1$, $f=0.1$ & 0.0001 & 0.0296 & 0.0191 & -0.75 & 0.51 & -0.88 & 0.56 & 0.26\\
$n>1$, $f=0.2$ & 0.0005 & 0.0313 & 0.0210 & -0.55 & 0.19 & -0.83 & 0.48 & 0.24\\
$n>1$, $f=0.3$ & 0.0015 & 0.0443 & 0.0248 & -0.74 & 0.43 & -0.86 & 0.52 & 0.24\\
\bottomrule\end{tabular}}
\caption{Variance structure of $R_\sigma=\ln R_E-J_\psi+\ln(\Gamma_\sigma/\Gamma^{\rm hom}_\sigma)$ (stiffness, onset, growth). Correlation of $\ln(\Gamma_\sigma/\Gamma^{\rm hom}_\sigma)$ with $\ln V_{\rm eff}$: $-0.92$ on all 180 inclusion cells (including 30 single-disk translation copies) and $-0.87$ on the 150 multi-inclusion cells ($n>1$; $-0.87, -0.85, -0.91$ at $f=0.1, 0.2, 0.3$; partial correlation $-0.55$ controlling for $\ln R_E-J_\psi$).}\label{tab:S-decomp}\end{table}""")

    # 7. Critical-distance comparators + nested LOCO + Arm-B inclusion-size scaling (tab:S-tcd)
    jr_b = tcd_js["J_r_both_phases_psic"]
    jr_u = tcd_js["J_r_both_phases_unweighted_psi"]
    jr_m = tcd_js["J_r_matrix_only_psic"]
    sr_t = tcd_js["S_r_taylor_matrix_stress"]
    armb = tcd_js["arm_b_inclusion_size_at_fixed_ell"]
    radii_list = ["0.0", "0.5", "1.0", "1.25", "1.5", "1.75", "2.0", "2.5", "3.0", "4.0"]
    lines.append(r"""\begin{table}[ht]\centering\scriptsize\setlength{\tabcolsep}{3.2pt}
\resizebox{\textwidth}{!}{\begin{tabular}{lcccc}\toprule
Averaging radius $r/\ell$ & $E1+J_r$ (both phases, $\psi^+/\psi_c$) & $E1+J_r^\psi$ (both phases, $\psi^+$) & $E1+J_r^m$ (matrix-only $\psi^+/\psi_c^m$) & $E1+S_r$ (Taylor matrix $\langle\sigma_1\rangle_+$)\\\midrule""")
    for rk in radii_list:
        lines.append(
            f"$r={float(rk):g}\\,\\ell$ & {jr_b['curve_fold_std'][rk]:.3f} & {jr_u['curve_fold_std'][rk]:.3f} & "
            f"{jr_m['curve_fold_std'][rk]:.3f} & {sr_t['curve_fold_std'][rk]:.3f}\\\\"
        )
    lines.append(
        rf"\midrule Nested LOCO $R^2$ (8-radius grid) & {jr_b['r2_nested_loco_8grid']:.3f} ($1.5\ell$: 14/15, $2\ell$: 1/15) & --- & "
        rf"{jr_m['r2_nested_loco_8grid']:.3f} ($3\ell$: 15/15) & {sr_t['r2_nested_loco_8grid']:.3f} ($3\ell$: 15/15)\\"
    )
    lines.append(
        rf"Nested LOCO $R^2$ (10-radius grid) & {jr_b['r2_nested_loco']:.3f} ($1.75\ell$: 15/15) & {jr_u['r2_nested_loco']:.3f} ($1.75\ell$: 15/15) & "
        rf"{jr_m['r2_nested_loco']:.3f} ($3\ell$: 15/15) & {sr_t['r2_nested_loco']:.3f} ($3\ell$: 15/15)\\"
    )
    lines.append(
        rf"$\Om(1\%)/\Om^{{\rm null}}$ at $r=1.5\ell$ & {jr_b['ratio_at_1.5ell']:.3f} & {jr_u['ratio_at_1.5ell']:.3f} & "
        rf"{jr_m['ratio_at_1.5ell']:.3f} & {sr_t['ratio_at_1.5ell']:.3f}\\"
    )
    lines.append(r"\midrule\multicolumn{5}{l}{Arm-B inclusion-size scaling at fixed $\ell=0.025L$ across multiplicity strata ($a/\ell$ shown at $f=0.2$):}\\")
    lines.append(
        rf"\multicolumn{{5}}{{l}}{{$n=4$ ($60$ cells, $a=5.05\ell$): $r_{{\rm opt}}={armb['all_n4']['r_opt_over_ell']:.2f}\ell$ [90\% CI ${armb['all_n4']['r_opt_over_ell_ci90'][0]:.2f},{armb['all_n4']['r_opt_over_ell_ci90'][1]:.2f}$], $R^2={armb['all_n4']['r2_curve_f_stratified']['1.75']:.3f}$; "
        rf"$n=9$ ($60$ cells, $a=3.36\ell$): $r_{{\rm opt}}={armb['all_n9']['r_opt_over_ell']:.2f}\ell$ [${armb['all_n9']['r_opt_over_ell_ci90'][0]:.2f},{armb['all_n9']['r_opt_over_ell_ci90'][1]:.2f}$], $R^2={armb['all_n9']['r2_curve_f_stratified']['1.75']:.3f}$;}}\\"
    )
    lines.append(
        rf"\multicolumn{{5}}{{l}}{{$n=16$ ($30$ cells, $a=2.52\ell$): $r_{{\rm opt}}={armb['all_n16']['r_opt_over_ell']:.2f}\ell$ [90\% CI ${armb['all_n16']['r_opt_over_ell_ci90'][0]:.2f},{armb['all_n16']['r_opt_over_ell_ci90'][1]:.2f}$], $R^2={armb['all_n16']['r2_curve_f_stratified']['1.5']:.3f}$.}}\\"
    )
    lines.append(
        r"\multicolumn{5}{l}{Disks only at matched $f\in\{0.1,0.2,0.3\}$ (30 circular-disk cells per $n$, avoiding ellipse mixing at $n=4,9$): $n=4$: $1.75\ell$ $[1.75,1.75]$; $n=9$: $1.50\ell$ $[1.50,1.75]$; $n=16$: $1.50\ell$ $[1.50,1.75]$.}\\"
    )
    lines.append(
        r"\multicolumn{5}{l}{Intermediate centre-ablation comparator $E1+J_r^{\mathrm{centre}\,m}$ ($x\in Y_m$, full two-phase disk $D_r$): $R^2_{\rm LOCO}(1.5\ell)=0.930$, nested 8-grid $=0.917$, nested 10-grid $=0.966$, ratio $=0.193$.}\\"
    )
    lines.append(r"""\bottomrule\end{tabular}}
\caption{Critical-distance onset descriptor $J_r$ vs.\ unweighted two-phase energy $J_r^\psi$, matrix-only energy $J_r^m$, and Taylor area-method matrix stress $S_r$ on the 150 multi-inclusion cells (leave-one-nominal-cell-out $R^2_{\rm LOCO}$ with training-fold standardization, nested radius selection inside each training fold, and Arm-B inclusion-size check).}\label{tab:S-tcd}\end{table}""")

    # 8. Four-level Arm-A process-zone scaling table (tab:S-tcdell)
    ell_sc = pfc_js["ell_scaling_4levels_45cells"]
    lines.append(r"""\begin{table}[ht]\centering\scriptsize\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{lccccccc}\toprule
$\ell/L$ (grid $N$, $h/\ell$) & $\langle\bar\eps_{\rm peak}/\eps_0\rangle$ & $r_{\rm opt}/\ell$ ($E1+J_r$) [90\% CI] & $r_{\rm opt}/L$ & $\max_r R^2_{\rm LOCO}$ & $R^2$ at $1.5\ell$ & $R^2$ at $2.0\ell$ & $r_{\rm opt}/\ell$ ($f+J_r$)\\\midrule""")
    for ek in sorted(ell_sc.keys(), key=float):
        ev = ell_sc[ek]
        e1d = ev["E1_plus_Jr"]
        fd = ev["f_plus_Jr"]
        lines.append(
            f"${ev['ell_over_L']:.4g}$ ($N={ev['N_grid']}$, ${ev['h_over_ell']:.2f}$) & {ev['mean_eps_peak_over_e0']:.2f} & "
            f"${e1d['r_opt_over_ell']:.2f}$ [{e1d['r_opt_over_ell_ci90'][0]:.2f}, {e1d['r_opt_over_ell_ci90'][1]:.2f}] & "
            f"${e1d['r_opt_over_L']:.4f}$ & {e1d['max_R2_LOCO']:.3f} & {e1d['R2_at_1.5ell']:.3f} & {e1d['R2_at_2.0ell']:.3f} & "
            f"${fd['r_opt_over_ell']:.2f}$ [{fd['r_opt_over_ell_ci90'][0]:.2f}, {fd['r_opt_over_ell_ci90'][1]:.2f}]\\\\"
        )
    lines.append(r"""\bottomrule\end{tabular}}
\caption{Arm-A process-zone scaling across four regularization lengths $\ell/L\in\{0.0175,0.025,0.035,0.050\}$ at fixed physical inclusion geometry on 45 stratified multi-inclusion cells (3 realizations per nominal cell across all 15 multi-inclusion nominal cells; 300-draw cell-cluster bootstrap 90\% intervals).}\label{tab:S-tcdell}\end{table}""")

    # 9. Prospective C1/C2 bootstrap & residual audit (tab:S-tcdr4) — two-column C1 vs C2 layout at readable \footnotesize (~9pt)
    c1, c2 = c12_js["C1"], c12_js["C2"]
    lines.append(rf"""\begin{{table}}[ht]\centering\footnotesize\setlength{{\tabcolsep}}{{4.2pt}}
\begin{{tabular}}{{lcc}}\toprule
Prospective metric / frozen rule & Set C1 ($n=30$, within-family) & Set C2 ($n=12$, $n_{{\rm inc}}\in\{{16,25\}}$)\\\midrule
Nominal strata $\times$ replicates & $15\times 2$ & $6\times 2$\\
$R^2_{{\rm oos}}(E1+J_{{1.5\ell}})$ [90\% bootstrap CI] & {c1['r2_oos']:.3f} [{c1['r2_ci90'][0]:.2f}, {c1['r2_ci90'][1]:.2f}] & {c2['r2_oos']:.3f} [{c2['r2_ci90'][0]:.2f}, {c2['r2_ci90'][1]:.2f}]\\
Mean bias $\langle\hat R_\sigma-R_\sigma\rangle$ [90\% CI] & ${c1['bias_pred_minus_obs']:+.4f}$ [${c1['bias_ci90'][0]:+.3f}, {c1['bias_ci90'][1]:+.3f}$] & ${c2['bias_pred_minus_obs']:+.4f}$ [${c2['bias_ci90'][0]:+.3f}, {c2['bias_ci90'][1]:+.3f}$]\\
RMSE [90\% CI] & {c1['rmse']:.4f} [{c1['rmse_ci90'][0]:.3f}, {c1['rmse_ci90'][1]:.3f}] & {c2['rmse']:.4f} [{c2['rmse_ci90'][0]:.3f}, {c2['rmse_ci90'][1]:.3f}]\\
MAE & {c1['mae']:.4f} & {c2['mae']:.4f}\\
Post-hoc $R^2$ (mean-bias removed) & {c1['r2_after_mean_bias_correction']:.3f} & {c2['r2_after_mean_bias_correction']:.3f}\\
\midrule
Comparator $R^2_{{\rm oos}}$: $E1+R_H$ & $0.71$ & $-1.16$\\
Comparator $R^2_{{\rm oos}}$: $E1+J_\psi$ & $0.57$ & $-3.69$\\
Comparator $R^2_{{\rm oos}}$: $E1$ & $0.54$ & $-3.30$\\
Exploratory univariate $J_{{1.5\ell}}$ & $0.77$ & $-1.20$ ($r=-0.89$)\\
\midrule
TCD-H1 ($R^2_{{\rm oos}}\ge 0.80$ on C1) & \textbf{{confirmed}} ($0.905$) & ---\\
TCD-H2 (5\% $\Delta R^2>0$, 2000 draws) & \textbf{{confirmed}} ($+0.100, +0.205$) & ---\\
TCD-H3 ($R^2_{{\rm oos}}\ge 0.70$ on C2) & --- & \textbf{{not confirmed}} ($0.689$)\\
\bottomrule\end{{tabular}}
\caption{{Complete statistical audit of the SHA-256-frozen prospective test of $E1+J_{{1.5\ell}}$ (commit \texttt{{bf49efe}}) placing Sets C1 and C2 side by side (10,000-draw cell-resampling bootstrap confidence intervals for $R^2_{{\rm oos}}$, bias, and RMSE; 2000-draw paired bootstrap in the frozen H2 rule; family-specific C2 bias: ${c2['by_family_bias']['disks']:+.3f}$ on 25-disk cells and ${c2['by_family_bias']['ellipses']:+.3f}$ on 16-ellipse cells).}}\label{{tab:S-tcdr4}}\end{{table}}""")

    # 10. Nonlinear R_path surrogates, jackknife, and 6-combo extraction sensitivity (tab:S-rpath)
    nl = rpath_js["nonlinear_surrogates_150"]
    jk = rpath_js["jackknife_150_design"]["levels"]
    jkb = rpath_js["jackknife_SetB_G2_q5pct"]
    ex6 = rpath_js["extraction_sensitivity_6combos"]
    lines.append(rf"""\begin{{table}}[ht]\centering\scriptsize\setlength{{\tabcolsep}}{{3pt}}
\resizebox{{\textwidth}}{{!}}{{\begin{{tabular}}{{lccccc}}\toprule
\multicolumn{{6}}{{l}}{{(a) Nested leave-one-nominal-cell-out $R^2_{{\rm LOCO}}$ for $R_{{\rm path}}$ on the 150 multi-inclusion cells}}\\\midrule
Descriptor set & Ridge ($\alpha=10^{{-3}}$) & Nested Ridge & Nested $k$NN & Nested GP (RBF) & Nested GBM (depth 2)\\\midrule
$G2=(f,\rho_I,\ln P_{{\min}})$ & {nl['G2']['linear_ridge_fixed_1e3']:.3f} & {nl['G2']['nested_ridge']:.3f} & {nl['G2']['nested_kNN']:.3f} & {nl['G2']['nested_GP_RBF']:.3f} & {nl['G2']['nested_GBM_depth2']:.3f}\\
$E0$ (phase means) & {nl['E0']['linear_ridge_fixed_1e3']:.3f} & {nl['E0']['nested_ridge']:.3f} & {nl['E0']['nested_kNN']:.3f} & {nl['E0']['nested_GP_RBF']:.3f} & {nl['E0']['nested_GBM_depth2']:.3f}\\
$E1$ ($+$ Jensen gaps) & {nl['E1']['linear_ridge_fixed_1e3']:.3f} & {nl['E1']['nested_ridge']:.3f} & {nl['E1']['nested_kNN']:.3f} & {nl['E1']['nested_GP_RBF']:.3f} & {nl['E1']['nested_GBM_depth2']:.3f}\\
$E0+$cov (16D) & {nl['E0+cov']['linear_ridge_fixed_1e3']:.3f} & {nl['E0+cov']['nested_ridge']:.3f} & {nl['E0+cov']['nested_kNN']:.3f} & {nl['E0+cov']['nested_GP_RBF']:.3f} & {nl['E0+cov']['nested_GBM_depth2']:.3f}\\
All 11 pre-critical features & {nl['All_precritical_11D']['linear_ridge_fixed_1e3']:.3f} & {nl['All_precritical_11D']['nested_ridge']:.3f} & {nl['All_precritical_11D']['nested_kNN']:.3f} & {nl['All_precritical_11D']['nested_GP_RBF']:.3f} & {nl['All_precritical_11D']['nested_GBM_depth2']:.3f}\\
\midrule\multicolumn{{6}}{{l}}{{(b) Leave-one-cell-out supremum jackknife of $\Om(1\%)/\Om^{{\rm null}}$ ($150$ design cells; max-$R_{{\rm path}}$ cell id$=178$, $R_{{\rm path}}=0.294$):}}\\
\multicolumn{{6}}{{l}}{{$G1$: {jk['G1']['base_ratio']:.3f} (without id$=178$: {jk['G1']['without_max_Rpath_id178']:.3f}); $G2$: {jk['G2']['base_ratio']:.3f} ($\to {jk['G2']['without_max_Rpath_id178']:.3f}$); $E0$: {jk['E0']['base_ratio']:.3f} ($\to {jk['E0']['without_max_Rpath_id178']:.3f}$); $E1$: {jk['E1']['base_ratio']:.3f} ($\to {jk['E1']['without_max_Rpath_id178']:.3f}$). Set B $G2$ ($q=5\%$): {jkb['base_ratio']:.3f} (without bid$=67$: {jkb['without_max_Rpath_bid67']:.3f}).}}\\
\midrule\multicolumn{{6}}{{l}}{{(c) Extraction sensitivity across $(d_c,\text{{stencil}})$ on the 150 multi-inclusion cells (baseline: $d_c=0.90$, 16-neighbour):}}\\
\multicolumn{{6}}{{l}}{{16-neigh., $d_c\in\{{0.85,0.90,0.95\}}$: $\max|\Delta R_{{\rm path}}|\le {ex6['16_neigh_dc_0.85']['max_abs_diff_vs_baseline']:.3f}$, Spearman $\ge {ex6['16_neigh_dc_0.85']['spearman_vs_baseline']:.4f}$, $E0$ ratio ${ex6['16_neigh_dc_0.85']['ratio_E0']:.3f}\text{{--}}{ex6['16_neigh_dc_0.90']['ratio_E0']:.3f}$, $G2$ $R^2_{{\rm LOCO}}={ex6['16_neigh_dc_0.90']['R2_LOCO_G2']:.3f}$.}}\\
\multicolumn{{6}}{{l}}{{8-neigh., $d_c\in\{{0.85,0.90,0.95\}}$: $\max|\Delta R_{{\rm path}}|= {ex6['8_neigh_dc_0.90']['max_abs_diff_vs_baseline']:.3f}$ ($14\%$ of range), Spearman $= {ex6['8_neigh_dc_0.90']['spearman_vs_baseline']:.4f}$, $E0$ ratio ${ex6['8_neigh_dc_0.90']['ratio_E0']:.3f}\text{{--}}{ex6['8_neigh_dc_0.85']['ratio_E0']:.3f}$, $G2$ $R^2_{{\rm LOCO}}={ex6['8_neigh_dc_0.90']['R2_LOCO_G2']:.3f}$.}}\\
\bottomrule\end{{tabular}}}}
\caption{{Realized crack-path cost $R_{{\rm path}}$ among the 150 multi-inclusion cells: (a) linear and nonlinear surrogates with nested hyperparameter selection; (b) leave-one-cell-out jackknife of the supremum ratio; (c) path-extraction threshold and stencil sensitivity.}}\label{{tab:S-rpath}}\end{{table}}""")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    full_tex = "\n\n".join(lines).replace("[ht]", "[!htbp]") + "\n"
    OUT_FILE.write_text(full_tex, encoding="utf-8")
    print(f"Wrote {OUT_FILE} successfully!", flush=True)


if __name__ == "__main__":
    main()
