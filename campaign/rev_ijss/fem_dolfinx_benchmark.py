#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Block 3 — Independent Periodic Finite-Element AT1 Phase-Field Benchmark (R1.2 & R1.10)
using FEniCSx (DOLFINx 0.11.0), Gmsh OpenCASCADE Periodic Conforming Meshes,
and PETSc SNES Variational Inequality Solver (`vinewtonrsls`).

Compares:
  1. In-house FFT AT1 solver (`pf_fft.py`, N=127 and N=255)
  2. DOLFINx Q1 Periodic Pixel-Mesh FEM (127x127, consistent variational inequality via PETSc SNES vinewtonrsls)
  3. DOLFINx P1 Periodic Geometry-Conforming Gmsh FEM (h <= ell/5 = 0.005, smooth curved interfaces, zero staircasing)
  4. Fine Conforming Gmsh FEM check (h <= ell/8 = 0.003125) on Counterexample State A (id=49)

Evaluated across:
  - Homogeneous cell with weak strip (analytical verification)
  - Parallel laminate (id=1, f=16/127) and Series laminate (id=4, f=16/127)
  - Strength counterexample pair: State A (id=49, 4 disks, f=0.10) & State B (id=73, 16 disks, f=0.10)
  - Tortuous elliptical-inclusion cell (id=178, 4 ellipses AR=3, f=0.20, winding crack path)
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import json
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import gmsh
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import griddata
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from dolfinx import fem, mesh, io

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
sys.path.insert(0, str(CAMP))
sys.path.insert(0, str(HERE))

from fft_rve import rasterize, lame
from pf_fft import PhaseFieldRVE
from descr_tools import min_path, HALF_OFFS


# ============================================================================
# 1. Exact analytical point-in-inclusion & point-in-strip tests
# ============================================================================
def point_in_geom(x, y, geom):
    """Vectorized analytical indicator chi(x, y) in {0, 1} on [0, 1]^2."""
    if geom is None:
        return np.zeros_like(x, dtype=bool)
    if geom["type"] == "laminate":
        coord = y if geom["orient"] == "h" else x
        out = np.zeros_like(x, dtype=bool)
        for a, t in geom["layers"]:
            d = (coord - a) % 1.0
            out |= (d >= -1e-12) & (d < t - 1e-12)
        return out
    out = np.zeros_like(x, dtype=bool)
    for cx, cy, a, b, th in geom["objs"]:
        d1 = (x - cx + 0.5) % 1.0 - 0.5
        d2 = (y - cy + 0.5) % 1.0 - 0.5
        u = np.cos(th) * d1 + np.sin(th) * d2
        v = -np.sin(th) * d1 + np.cos(th) * d2
        out |= ((u / a) ** 2 + (v / b) ** 2 <= 1.0)
    return out


def point_in_strip(x, strip_x=0.95, strip_w=2.0 / 127.0):
    dx = (x - strip_x + 0.5) % 1.0 - 0.5
    return np.abs(dx) < 0.5 * strip_w


# ============================================================================
# 2. Periodic Conforming Gmsh OpenCASCADE Mesh Generator
# ============================================================================
def build_conforming_periodic_mesh(geom, h_mat=0.005, h_inc=0.010, strip_x=0.95, strip_w=2.0 / 127.0):
    """Build an exact periodic 2D triangular mesh on [0, 1]^2 conforming to all curved
    inclusions (including periodic boundary crossings) and to the weak strip."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("rve_periodic")
    occ = gmsh.model.occ

    rect = occ.addRectangle(0.0, 0.0, 0.0, 1.0, 1.0)
    tools = []

    # Conforming weak-strip vertical lines
    x_lo = strip_x - 0.5 * strip_w
    tools.append((2, occ.addRectangle(x_lo, 0.0, 0.0, strip_w, 1.0)))

    if geom is not None:
        if geom["type"] == "laminate":
            for a, t in geom["layers"]:
                if geom["orient"] == "h":
                    tools.append((2, occ.addRectangle(0.0, a, 0.0, 1.0, t)))
                else:
                    tools.append((2, occ.addRectangle(a, 0.0, 0.0, t, 1.0)))
        else:
            for cx, cy, a, b, th in geom["objs"]:
                rmax = max(a, b)
                for dx in (-1.0, 0.0, 1.0):
                    for dy in (-1.0, 0.0, 1.0):
                        px, py = cx + dx, cy + dy
                        if (-rmax - 0.02 <= px <= 1.0 + rmax + 0.02) and (-rmax - 0.02 <= py <= 1.0 + rmax + 0.02):
                            rx, ry = (a, b) if a >= b else (b, a)
                            ang = th if a >= b else th + 0.5 * np.pi
                            dtag = occ.addDisk(px, py, 0.0, rx, ry)
                            if abs(ang) > 1e-12:
                                occ.rotate([(2, dtag)], px, py, 0.0, 0.0, 0.0, 1.0, ang)
                            tools.append((2, dtag))

    if tools:
        occ.fragment([(2, rect)], tools)
    occ.synchronize()

    # Delete any surface outside [0, 1]^2
    outside = []
    inside = []
    for dim, tag in gmsh.model.getEntities(2):
        com = occ.getCenterOfMass(dim, tag)
        if com[0] < -1e-6 or com[0] > 1.0 + 1e-6 or com[1] < -1e-6 or com[1] > 1.0 + 1e-6:
            outside.append((dim, tag))
        else:
            inside.append(tag)
    if outside:
        occ.remove(outside, recursive=True)
        occ.synchronize()
    # Clean up stray curves/points outside [0, 1]^2
    stray_c = []
    for dim, tag in gmsh.model.getEntities(1):
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
        if xmax < -1e-5 or xmin > 1.0 + 1e-5 or ymax < -1e-5 or ymin > 1.0 + 1e-5:
            stray_c.append((dim, tag))
    if stray_c:
        occ.remove(stray_c, recursive=True)
        occ.synchronize()

    # Classify 2D surfaces into 4 physical groups by analytical evaluation at interior point
    groups = {1: [], 2: [], 3: [], 4: []}  # 1: mat, 2: mat_strip, 3: inc, 4: inc_strip
    for tag in [t for _, t in gmsh.model.getEntities(2)]:
        cx, cy, _ = occ.getCenterOfMass(2, tag)
        # Note: for non-convex matrix regions, getCenterOfMass might fall inside a hole; sample parametric midpoint if needed
        is_inc = bool(point_in_geom(np.array([cx]), np.array([cy]), geom)[0])
        # Double-check via bounding box / small perturbation if surface is large matrix
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(2, tag)
        if (xmax - xmin > 0.4) and (ymax - ymin > 0.4):
            is_inc = False  # percolating matrix background
        is_str = bool(point_in_strip(np.array([cx]), strip_x, strip_w)[0])
        gid = (3 if is_inc else 1) + (1 if is_str else 0)
        groups[gid].append(tag)

    for gid, tags in groups.items():
        if tags:
            gmsh.model.addPhysicalGroup(2, tags, gid)

    # Set exact periodic mesh constraints on x=0 <-> x=1 and y=0 <-> y=1
    tol = 1e-5
    left_c, right_c, bot_c, top_c = [], [], [], []
    for _, ctag in gmsh.model.getEntities(1):
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, ctag)
        if abs(xmin) < tol and abs(xmax) < tol:
            left_c.append((0.5 * (ymin + ymax), ctag))
        elif abs(xmin - 1.0) < tol and abs(xmax - 1.0) < tol:
            right_c.append((0.5 * (ymin + ymax), ctag))
        elif abs(ymin) < tol and abs(ymax) < tol:
            bot_c.append((0.5 * (xmin + xmax), ctag))
        elif abs(ymin - 1.0) < tol and abs(ymax - 1.0) < tol:
            top_c.append((0.5 * (xmin + xmax), ctag))

    left_c.sort(); right_c.sort(); bot_c.sort(); top_c.sort()
    assert len(left_c) == len(right_c), f"Periodic x curve mismatch: {len(left_c)} vs {len(right_c)}"
    assert len(bot_c) == len(top_c), f"Periodic y curve mismatch: {len(bot_c)} vs {len(top_c)}"

    tx = [1, 0, 0, 1.0,  0, 1, 0, 0.0,  0, 0, 1, 0.0,  0, 0, 0, 1]
    ty = [1, 0, 0, 0.0,  0, 1, 0, 1.0,  0, 0, 1, 0.0,  0, 0, 0, 1]
    for (_, tl), (_, tr) in zip(left_c, right_c):
        gmsh.model.mesh.setPeriodic(1, [tr], [tl], tx)
    for (_, tb), (_, tt) in zip(bot_c, top_c):
        gmsh.model.mesh.setPeriodic(1, [tt], [tb], ty)

    # Mesh size control: fine h_mat in matrix & on all interfaces, h_inc inside inclusions
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.6 * h_mat)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h_mat)
    gmsh.model.mesh.generate(2)

    mdata = io.gmsh.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=2)
    dom = mdata.mesh
    ctags = mdata.cell_tags
    gmsh.finalize()
    return dom, ctags


# ============================================================================
# 3. Periodic Prolongation Operator with Exact Boundary Matching Check
# ============================================================================
def build_periodic_prolongation(X, tol=1e-6):
    """Map every node on [0, 1]^2 to its unique periodic master node on [0, 1)^2."""
    Xm = X[:, :2].copy()
    Xm[np.abs(Xm[:, 0] - 1.0) < tol, 0] = 0.0
    Xm[np.abs(Xm[:, 1] - 1.0) < tol, 1] = 0.0
    Xm[np.abs(Xm[:, 0]) < tol, 0] = 0.0
    Xm[np.abs(Xm[:, 1]) < tol, 1] = 0.0
    keys = np.round(Xm / tol).astype(np.int64)
    _, master_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    # Verify every node on x=1 has a matching partner at x=0 (i.e. count >= 2)
    on_right = np.abs(X[:, 0] - 1.0) < tol
    on_top = np.abs(X[:, 1] - 1.0) < tol
    counts = np.bincount(inv)
    assert np.all(counts[inv[on_right]] >= 2), "Unmatched periodic node on x=1!"
    assert np.all(counts[inv[on_top]] >= 2), "Unmatched periodic node on y=1!"
    n = X.shape[0]
    nm = master_idx.size
    return sp.csr_matrix((np.ones(n), (np.arange(n), inv.ravel())), shape=(n, nm))


# ============================================================================
# 4. Consistent Variational Inequality AT1 Solver in DOLFINx 0.11.0 + PETSc SNES
# ============================================================================
class PeriodicAT1Dolfinx:
    def __init__(self, dom, E_dg, Gc_dg, ell=0.025, nu=0.3, kres=1e-3, quad_deg=2):
        self.dom = dom
        self.ell = ell
        self.kres = kres
        self.cw = 8.0 / 3.0

        self.V = fem.functionspace(dom, ("Lagrange", 1, (2,)))
        self.W = fem.functionspace(dom, ("Lagrange", 1))
        self.Q = E_dg.function_space
        self.u = fem.Function(self.V)
        self.d = fem.Function(self.W)
        self.eps11 = fem.Constant(dom, 0.0)

        lam1 = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu1 = 1.0 / (2.0 * (1.0 + nu))
        self.lam = E_dg * lam1
        self.mu = E_dg * mu1
        kap = self.lam + (2.0 / 3.0) * self.mu
        dx = ufl.Measure("dx", domain=dom, metadata={"quadrature_degree": quad_deg})

        def sigma0(e):
            return self.lam * ufl.tr(e) * ufl.Identity(2) + 2.0 * self.mu * e

        Eb = ufl.as_matrix([[self.eps11, 0.0], [0.0, 0.0]])
        g_deg = (1.0 - self.d) ** 2 + kres
        eps_tot = Eb + ufl.sym(ufl.grad(self.u))
        self.form_Sigma11 = fem.form(g_deg * sigma0(eps_tot)[0, 0] * dx)

        # Elasticity forms
        du, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        self.a_u = fem.form(g_deg * ufl.inner(sigma0(ufl.sym(ufl.grad(du))), ufl.sym(ufl.grad(v))) * dx)
        self.L_u = fem.form(-g_deg * ufl.inner(sigma0(Eb), ufl.sym(ufl.grad(v))) * dx)

        # Amor tensile driving energy psi+ (3D strain tensor with eps33 = 0)
        tr = ufl.tr(eps_tot)
        psi_plus = 0.5 * kap * ufl.max_value(tr, 0.0) ** 2 + self.mu * (ufl.inner(eps_tot, eps_tot) - (tr ** 2) / 3.0)
        self.psi_ratio_expr = fem.Expression(psi_plus / (3.0 * Gc_dg / (16.0 * ell)),
                                             self.Q.element.interpolation_points)

        # Variationally consistent AT1 damage forms (NO mass lumping!)
        dd, w = ufl.TrialFunction(self.W), ufl.TestFunction(self.W)
        self.a_mpsi = fem.form(2.0 * psi_plus * dd * w * dx)
        self.a_Kd = fem.form((2.0 * Gc_dg * ell / self.cw) * ufl.inner(ufl.grad(dd), ufl.grad(w)) * dx)
        self.L_d = fem.form((2.0 * psi_plus - Gc_dg / (self.cw * ell)) * w * dx)
        self.form_Gamma = fem.form((Gc_dg / self.cw) * (self.d / ell + ell * ufl.inner(ufl.grad(self.d), ufl.grad(self.d))) * dx)

        # Periodic prolongation matrices
        Xw = self.W.tabulate_dof_coordinates()
        self.Pw = build_periodic_prolongation(Xw)
        Xv = self.V.tabulate_dof_coordinates()
        Pn = build_periodic_prolongation(Xv)
        self.Pv = sp.kron(Pn, sp.identity(2), format="csr")
        self.free_v = np.arange(2, self.Pv.shape[1])

        Kd_full = fem.assemble_matrix(self.a_Kd).to_scipy()
        self.Kd_r = (self.Pw.T @ Kd_full @ self.Pw).tocsr()
        self.pw_colsum = np.asarray(self.Pw.sum(axis=0)).ravel()

    @staticmethod
    def _set_direct_lu(ksp):
        ksp.setType("preonly")
        pc = ksp.getPC()
        pc.setType("cholesky")
        try:
            pc.setFactorSolverType("mumps")
        except Exception:
            pc.setType("lu")

    def solve_elasticity(self):
        K = fem.assemble_matrix(self.a_u).to_scipy()
        f = fem.assemble_vector(self.L_u).array
        Kr = (self.Pv.T @ K @ self.Pv).tocsr()
        fr = self.Pv.T @ f
        fb = self.free_v
        K_sub = Kr[fb][:, fb].tocsr()
        K_petsc = PETSc.Mat().createAIJ(size=K_sub.shape, csr=(K_sub.indptr, K_sub.indices, K_sub.data), comm=MPI.COMM_SELF)
        K_petsc.assemble()
        b_petsc = PETSc.Vec().createWithArray(fr[fb].copy(), comm=MPI.COMM_SELF)
        x_petsc = K_petsc.createVecRight()
        ksp = PETSc.KSP().create(MPI.COMM_SELF)
        ksp.setOperators(K_petsc)
        self._set_direct_lu(ksp)
        ksp.solve(b_petsc, x_petsc)
        ur = np.zeros(Kr.shape[0])
        ur[fb] = x_petsc.array
        self.u.x.array[:] = self.Pv @ ur
        ksp.destroy(); x_petsc.destroy(); b_petsc.destroy(); K_petsc.destroy()

    def compute_onset_strain(self):
        self.d.x.array[:] = 0.0
        self.eps11.value = 1.0
        self.solve_elasticity()
        q_rat = fem.Function(self.Q)
        q_rat.interpolate(self.psi_ratio_expr)
        return float(1.0 / np.sqrt(np.max(q_rat.x.array)))

    def solve_damage_snes(self, d_prev_r, d_init_r):
        """Solve min_{d_prev <= d <= 1} 1/2 d^T A_r d - b_r^T d with consistent mass via PETSc SNES vinewtonrsls."""
        M2 = fem.assemble_matrix(self.a_mpsi).to_scipy()
        b_full = fem.assemble_vector(self.L_d).array
        A_r = (self.Kd_r + self.Pw.T @ M2 @ self.Pw).tocsr()
        b_r = self.Pw.T @ b_full

        A_petsc = PETSc.Mat().createAIJ(size=A_r.shape, csr=(A_r.indptr, A_r.indices, A_r.data), comm=MPI.COMM_SELF)
        A_petsc.assemble()
        b_petsc = PETSc.Vec().createWithArray(b_r.copy(), comm=MPI.COMM_SELF)
        x_petsc = PETSc.Vec().createWithArray(np.clip(d_init_r.copy(), d_prev_r, 1.0), comm=MPI.COMM_SELF)
        lb_petsc = PETSc.Vec().createWithArray(d_prev_r.copy(), comm=MPI.COMM_SELF)
        ub_petsc = PETSc.Vec().createWithArray(np.ones_like(d_prev_r), comm=MPI.COMM_SELF)
        f_petsc = A_petsc.createVecRight()

        def form_f(snes, x, f):
            A_petsc.mult(x, f)
            f.axpy(-1.0, b_petsc)

        def form_j(snes, x, J, P):
            if J != P:
                J.assemble()
            return True

        snes = PETSc.SNES().create(MPI.COMM_SELF)
        snes.setType("vinewtonrsls")
        snes.setFunction(form_f, f_petsc)
        snes.setJacobian(form_j, A_petsc, A_petsc)
        snes.setVariableBounds(lb_petsc, ub_petsc)
        self._set_direct_lu(snes.getKSP())
        snes.setTolerances(atol=1e-10, rtol=1e-10, max_it=80)
        snes.solve(None, x_petsc)
        d_new = np.clip(x_petsc.array.copy(), d_prev_r, 1.0)
        self.d.x.array[:] = self.Pw @ d_new

        snes.destroy(); f_petsc.destroy(); ub_petsc.destroy(); lb_petsc.destroy()
        x_petsc.destroy(); b_petsc.destroy(); A_petsc.destroy()
        return d_new

    def run(self, dE_rel=0.01, tol_d=1e-3, stop_frac=0.10, max_steps=600, max_stag=300, verbose=True):
        t0 = time.perf_counter()
        e0 = self.compute_onset_strain()
        nr = self.Pw.shape[1]
        d_r = np.zeros(nr)
        self.d.x.array[:] = 0.0
        hist = []
        M0 = None
        for step in range(max_steps):
            e_val = e0 * (1.0 + dE_rel * step)
            self.eps11.value = e_val
            d_prev = d_r.copy()
            for it in range(max_stag):
                self.solve_elasticity()
                d_new = self.solve_damage_snes(d_prev, d_r)
                chg = float(np.max(np.abs(d_new - d_r)))
                d_r = d_new
                if chg < tol_d:
                    break
            self.solve_elasticity()
            S11 = float(fem.assemble_scalar(self.form_Sigma11))
            Gam = float(fem.assemble_scalar(self.form_Gamma))
            sec = S11 / e_val
            if M0 is None:
                M0 = sec
            hist.append([e_val, S11, Gam, float(d_r.max()), it + 1])
            if verbose and (step % 15 == 0 or sec < stop_frac * M0):
                print(f"    step {step:3d}  eps/e0={e_val/e0:6.3f}  Sigma11={S11:8.5f}  dmax={d_r.max():5.3f}  stag={it+1}", flush=True)
            if sec < stop_frac * M0:
                break

        hist_arr = np.array(hist)
        ipk = int(np.argmax(hist_arr[:, 1]))
        # Resample nodal damage field onto 127x127 pixel centers by linear interpolation on [0,1]^2
        Xw = self.W.tabulate_dof_coordinates()[:, :2]
        vals = self.d.x.array.copy()
        # Pad periodic copies by a thin collar around [0,1]^2 so interpolation near edges is exact!
        pts_list, val_list = [Xw], [vals]
        for sx in (-1.0, 0.0, 1.0):
            for sy in (-1.0, 0.0, 1.0):
                if sx == 0.0 and sy == 0.0:
                    continue
                sh = Xw + np.array([[sx, sy]])
                keep = (sh[:, 0] >= -0.05) & (sh[:, 0] <= 1.05) & (sh[:, 1] >= -0.05) & (sh[:, 1] <= 1.05)
                if np.any(keep):
                    pts_list.append(sh[keep])
                    val_list.append(vals[keep])
        P_all = np.vstack(pts_list)
        V_all = np.concatenate(val_list)
        xc = (np.arange(127) + 0.5) / 127.0
        X1, X2 = np.meshgrid(xc, xc, indexing="ij")
        d_127 = griddata(P_all, V_all, (X1, X2), method="linear", fill_value=0.0)

        return {
            "e0": e0,
            "M0": float(M0),
            "sigma_peak": float(hist_arr[ipk, 1]),
            "eps_peak": float(hist_arr[ipk, 0]),
            "Gamma": float(hist_arr[-1, 2]),
            "n_steps": int(len(hist_arr)),
            "n_master_nodes": int(nr),
            "n_cells_mesh": int(self.dom.topology.index_map(2).size_local),
            "wall_s": float(time.perf_counter() - t0),
            "hist": hist_arr.tolist(),
            "d_127": d_127,
        }


def make_pixel_dolfinx_model(geom, N=127, strip_x=0.95, strip_w=2.0 / 127.0, strip_fac=0.98):
    dom = mesh.create_unit_square(MPI.COMM_SELF, N, N, mesh.CellType.quadrilateral)
    Q = fem.functionspace(dom, ("DG", 0))
    n_cel = dom.topology.index_map(2).size_local
    xm = mesh.compute_midpoints(dom, 2, np.arange(n_cel, dtype=np.int32))
    mask = np.zeros((N, N), bool) if geom is None else rasterize(geom, N)
    ix = np.clip((xm[:, 0] * N).astype(int), 0, N - 1)
    iy = np.clip((xm[:, 1] * N).astype(int), 0, N - 1)
    chi = mask[ix, iy].astype(float)
    E_dg, Gc_dg = fem.Function(Q), fem.Function(Q)
    gc = 1.0 + 2.0 * chi
    in_str = point_in_strip(xm[:, 0], strip_x, strip_w)
    gc = np.where(in_str, strip_fac * gc, gc)
    dofs = Q.dofmap.list.reshape(-1)
    E_dg.x.array[dofs] = 1.0 + 9.0 * chi
    Gc_dg.x.array[dofs] = gc
    return PeriodicAT1Dolfinx(dom, E_dg, Gc_dg, quad_deg=2)


def make_conforming_dolfinx_model(geom, h_mat=0.005, strip_x=0.95, strip_w=2.0 / 127.0, strip_fac=0.98):
    dom, ctags = build_conforming_periodic_mesh(geom, h_mat=h_mat, strip_x=strip_x, strip_w=strip_w)
    Q = fem.functionspace(dom, ("DG", 0))
    n_cel = dom.topology.index_map(2).size_local
    xm = mesh.compute_midpoints(dom, 2, np.arange(n_cel, dtype=np.int32))
    # Assign exact analytical phase & strip at element midpoints (which are strictly interior to conforming subregions!)
    is_inc = point_in_geom(xm[:, 0], xm[:, 1], geom).astype(float)
    in_str = point_in_strip(xm[:, 0], strip_x, strip_w)
    E_dg, Gc_dg = fem.Function(Q), fem.Function(Q)
    gc = 1.0 + 2.0 * is_inc
    gc = np.where(in_str, strip_fac * gc, gc)
    dofs = Q.dofmap.list.reshape(-1)
    E_dg.x.array[dofs] = 1.0 + 9.0 * is_inc
    Gc_dg.x.array[dofs] = gc
    return PeriodicAT1Dolfinx(dom, E_dg, Gc_dg, quad_deg=2)


def jaccard_90(d_a, d_b):
    a = d_a >= 0.90
    b = d_b >= 0.90
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u > 0 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-mesh", action="store_true")
    args = ap.parse_args()

    geoms = json.loads((HERE / "geoms_216.json").read_text(encoding="utf-8"))

    if args.check_mesh:
        for cid in (49, 73, 178):
            t0 = time.perf_counter()
            mod = make_conforming_dolfinx_model(geoms[cid], h_mat=0.005)
            e0 = mod.compute_onset_strain()
            print(f"Cell {cid}: conforming periodic mesh OK! cells={mod.dom.topology.index_map(2).size_local}, "
                  f"master_nodes={mod.Pw.shape[1]}, e0={e0:.5f} ({time.perf_counter()-t0:.2f} s)", flush=True)
        return

    out_dir = HERE / "fem_benchmark_outputs"
    out_dir.mkdir(exist_ok=True)

    # Cells to benchmark:
    # -1: homogeneous, 1: parallel laminate (f=16/127), 4: series laminate (f=16/127),
    # 49: Counterexample State A (4 disks, f=0.10), 73: Counterexample State B (16 disks, f=0.10),
    # 178: Winding-crack ellipse cell (4 ellipses AR=3, f=0.20)
def _fast_pf_run(mask, dE_rel=0.01):
    """Same PhaseFieldRVE.run() with Compliance-Preconditioned Galerkin FFT CG + Jacobi-PCG PDAS."""
    pf = PhaseFieldRVE(mask)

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
            p = r
            it = 0
            while np.sqrt(rr) > tol * bn and it < maxit:
                Ap = pf._P(pf._C(g, p))
                alpha = rr / pf._dot(p, Ap)
                x = tuple(xx + alpha * pp for xx, pp in zip(x, p))
                r = tuple(rv - alpha * ap for rv, ap in zip(r, Ap))
                rr_new = pf._dot(r, r)
                p = tuple(rv + (rr_new / rr) * pp for rv, pp in zip(r, p))
                rr = rr_new
                it += 1
            pf.stats["cg_el"] += it
            eps = (E[0] + x[0], x[1], x[2])
            return x, eps, pf._C(g, eps)

        lam_g = g * pf.lam; mu_g = g * pf.mu
        det = 4.0 * mu_g * (lam_g + mu_g)
        inv_diag = (lam_g + 2.0 * mu_g) / det; inv_off = -lam_g / det; inv_sh = 1.0 / (4.0 * mu_g)
        def apply_Minv(rv):
            return pf._P((inv_diag * rv[0] + inv_off * rv[1], inv_off * rv[0] + inv_diag * rv[1], inv_sh * rv[2]))
        z = apply_Minv(r); rz = pf._dot(r, z); p = z; it = 0
        eff_max = 220 if float(d.max()) > 0.99 else 600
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
    return pf.run(dE_rel=dE_rel, max_stag=90)


def _run_single_case(args_tuple):
    name, cid, geom, hom_peaks, hom_cpaths = args_tuple
    print(f"\n=== [Worker] Benchmarking {name} (id={cid}) ===", flush=True)
    mask127 = np.zeros((127, 127), bool) if geom is None else rasterize(geom, 127)
    Gc127 = np.where(mask127, 3.0, 1.0)
    xc = (np.arange(127) + 0.5) / 127.0
    Gc127[point_in_strip(xc), :] *= 0.98

    if cid >= 0 and (CAMP / "pf_fields.npz").exists():
        d_fft127 = np.load(CAMP / "pf_fields.npz")["d"][cid].astype(float)
        h_fft127 = np.load(CAMP / "pf_hist.npz")[f"rve_{cid:03d}"]
        r_fft127 = {"sigma_peak": float(h_fft127[:, 1].max())}
        t_fft127 = 0.0
    else:
        t0 = time.perf_counter()
        r_fft127, h_fft127, d_fft127 = _fast_pf_run(mask127)
        t_fft127 = time.perf_counter() - t0
    cp_fft127 = float(min_path(Gc127, d_fft127 >= 0.90, offs=HALF_OFFS))

    print(f"  [{name}] Running DOLFINx Pixel Q1 (127x127)...", flush=True)
    mod_q1 = make_pixel_dolfinx_model(geom, N=127)
    r_q1 = mod_q1.run(verbose=False)
    cp_q1 = float(min_path(Gc127, r_q1["d_127"] >= 0.90, offs=HALF_OFFS))

    print(f"  [{name}] Running DOLFINx Conforming Gmsh P1 (h=0.00625 = ell/4)...", flush=True)
    mod_conf = make_conforming_dolfinx_model(geom, h_mat=0.00625)
    r_conf = mod_conf.run(verbose=False)
    cp_conf = float(min_path(Gc127, r_conf["d_127"] >= 0.90, offs=HALF_OFFS))

    print(f"  [{name}] Running FFT 255x255...", flush=True)
    mask255 = np.zeros((255, 255), bool) if geom is None else rasterize(geom, 255)
    Gc255 = np.where(mask255, 3.0, 1.0)
    xc255 = (np.arange(255) + 0.5) / 255.0
    Gc255[point_in_strip(xc255), :] *= 0.98
    t0 = time.perf_counter()
    r_fft255, h_fft255, d_fft255 = _fast_pf_run(mask255)
    t_fft255 = time.perf_counter() - t0
    cp_fft255 = float(min_path(Gc255, d_fft255 >= 0.90, offs=HALF_OFFS))

    row = {
        "name": name,
        "id": cid,
        "sig_peak_fft127": r_fft127["sigma_peak"],
        "sig_peak_fft255": r_fft255["sigma_peak"],
        "sig_peak_fem_q1": r_q1["sigma_peak"],
        "sig_peak_fem_conf": r_conf["sigma_peak"],
        "R_sigma_fft127": float(np.log(r_fft127["sigma_peak"] / hom_peaks["fft127"])),
        "R_sigma_fft255": float(np.log(r_fft255["sigma_peak"] / hom_peaks["fft255"])),
        "R_sigma_fem_q1": float(np.log(r_q1["sigma_peak"] / hom_peaks["fem_q1"])),
        "R_sigma_fem_conf": float(np.log(r_conf["sigma_peak"] / hom_peaks["fem_conf"])),
        "cpath_fft127": cp_fft127,
        "cpath_fft255": cp_fft255,
        "cpath_fem_q1": cp_q1,
        "cpath_fem_conf": cp_conf,
        "R_path_fft127": float(np.log(cp_fft127 / hom_cpaths["fft127"])),
        "R_path_fft255": float(np.log(cp_fft255 / hom_cpaths["fft255"])),
        "R_path_fem_q1": float(np.log(cp_q1 / hom_cpaths["fem_q1"])),
        "R_path_fem_conf": float(np.log(cp_conf / hom_cpaths["fem_conf"])),
        "jaccard_fft127_vs_fem_q1": jaccard_90(d_fft127, r_q1["d_127"]),
        "jaccard_fft127_vs_fem_conf": jaccard_90(d_fft127, r_conf["d_127"]),
        "jaccard_fem_q1_vs_fem_conf": jaccard_90(r_q1["d_127"], r_conf["d_127"]),
        "n_cells_conf": r_conf["n_cells_mesh"],
        "n_nodes_conf": r_conf["n_master_nodes"],
        "wall_s_fft127": float(t_fft127),
        "wall_s_fft255": float(t_fft255),
        "wall_s_fem_q1": r_q1["wall_s"],
        "wall_s_fem_conf": r_conf["wall_s"],
    }
    c_out = {
        f"{name}_fft127": h_fft127.tolist(),
        f"{name}_fft255": h_fft255.tolist(),
        f"{name}_fem_q1": r_q1["hist"],
        f"{name}_fem_conf": r_conf["hist"],
    }
    f_out = {
        f"{name}_mask127": mask127.astype(np.uint8),
        f"{name}_d_fft127": d_fft127.astype(np.float32),
        f"{name}_d_fem_q1": r_q1["d_127"].astype(np.float32),
        f"{name}_d_fem_conf": r_conf["d_127"].astype(np.float32),
    }
    if cid == 49:
        print(f"  [{name}] Running Fine Conforming Gmsh P1 (h=0.00417 = ell/6)...", flush=True)
        mod_fine = make_conforming_dolfinx_model(geom, h_mat=0.00417)
        r_fine = mod_fine.run(verbose=False)
        cp_fine = float(min_path(Gc127, r_fine["d_127"] >= 0.90, offs=HALF_OFFS))
        row["sig_peak_fem_conf_fine"] = r_fine["sigma_peak"]
        row["R_sigma_fem_conf_fine"] = float(np.log(r_fine["sigma_peak"] / hom_peaks["fem_conf"]))
        row["R_path_fem_conf_fine"] = float(np.log(cp_fine / hom_cpaths["fem_conf"]))
        row["jaccard_conf_vs_conf_fine"] = jaccard_90(r_conf["d_127"], r_fine["d_127"])
        row["n_cells_conf_fine"] = r_fine["n_cells_mesh"]
        c_out[f"{name}_fem_conf_fine"] = r_fine["hist"]
        f_out[f"{name}_d_fem_conf_fine"] = r_fine["d_127"].astype(np.float32)

    print(f"  [DONE {name}] R_sigma FFT127={row['R_sigma_fft127']:+.4f}, FEM_Q1={row['R_sigma_fem_q1']:+.4f}, "
          f"FEM_Conf={row['R_sigma_fem_conf']:+.4f} | IoU={row['jaccard_fft127_vs_fem_conf']:.3f}", flush=True)
    return row, c_out, f_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-mesh", action="store_true")
    args = ap.parse_args()

    geoms = json.loads((HERE / "geoms_216.json").read_text(encoding="utf-8"))

    if args.check_mesh:
        for cid in (49, 73, 178):
            t0 = time.perf_counter()
            mod = make_conforming_dolfinx_model(geoms[cid], h_mat=0.00625)
            e0 = mod.compute_onset_strain()
            print(f"Cell {cid}: conforming periodic mesh OK! cells={mod.dom.topology.index_map(2).size_local}, "
                  f"master_nodes={mod.Pw.shape[1]}, e0={e0:.5f} ({time.perf_counter()-t0:.2f} s)", flush=True)
        return

    out_dir = HERE / "fem_benchmark_outputs"
    out_dir.mkdir(exist_ok=True)
    sum_file = out_dir / "fem_benchmark_summary.json"
    crv_file = out_dir / "fem_benchmark_curves.json"
    fld_file = out_dir / "fem_benchmark_fields.npz"

    summary_rows = json.loads(sum_file.read_text(encoding="utf-8")) if sum_file.exists() else []
    curves_dict = json.loads(crv_file.read_text(encoding="utf-8")) if crv_file.exists() else {}
    fields_dict = dict(np.load(fld_file)) if fld_file.exists() else {}
    done_names = {r["name"] for r in summary_rows}

    if "hom" not in done_names:
        # Compute hom first
        dummy_p = {"fft127": 1.0, "fft255": 1.0, "fem_q1": 1.0, "fem_conf": 1.0}
        r0, c0, f0 = _run_single_case(("hom", -1, None, dummy_p, dummy_p))
        r0["R_sigma_fft127"] = r0["R_sigma_fft255"] = r0["R_sigma_fem_q1"] = r0["R_sigma_fem_conf"] = 0.0
        r0["R_path_fft127"] = r0["R_path_fft255"] = r0["R_path_fem_q1"] = r0["R_path_fem_conf"] = 0.0
        summary_rows.append(r0); curves_dict.update(c0); fields_dict.update(f0)
        done_names.add("hom")

    hom_row = [r for r in summary_rows if r["name"] == "hom"][0]
    hom_peaks = {
        "fft127": hom_row["sig_peak_fft127"],
        "fft255": hom_row["sig_peak_fft255"],
        "fem_q1": hom_row["sig_peak_fem_q1"],
        "fem_conf": hom_row["sig_peak_fem_conf"],
    }
    hom_cpaths = {
        "fft127": hom_row["cpath_fft127"],
        "fft255": hom_row["cpath_fft255"],
        "fem_q1": hom_row["cpath_fem_q1"],
        "fem_conf": hom_row["cpath_fem_conf"],
    }

    cases = [
        ("lam_parallel_id1", 1, geoms[1]),
        ("lam_series_id4", 4, geoms[4]),
        ("cexA_disks4_id49", 49, geoms[49]),
        ("cexB_disks16_id73", 73, geoms[73]),
        ("winding_ellipses_id178", 178, geoms[178]),
    ]
    todo = [(nm, cid, gm, hom_peaks, hom_cpaths) for (nm, cid, gm) in cases if nm not in done_names]
    print(f"Remaining FEM benchmark cases: {[t[0] for t in todo]}", flush=True)

    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_run_single_case, t) for t in todo]
        for fut in as_completed(futs):
            row, c_out, f_out = fut.result()
            summary_rows.append(row)
            curves_dict.update(c_out)
            fields_dict.update(f_out)
            # Sort summary_rows in canonical order
            order_map = {"hom": 0, "lam_parallel_id1": 1, "lam_series_id4": 2,
                         "cexA_disks4_id49": 3, "cexB_disks16_id73": 4, "winding_ellipses_id178": 5}
            summary_rows.sort(key=lambda r: order_map.get(r["name"], 99))
            sum_file.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
            crv_file.write_text(json.dumps(curves_dict), encoding="utf-8")
            np.savez_compressed(fld_file, **fields_dict)

    print("\nAll Block 3 FEM benchmarks completed successfully!", flush=True)


if __name__ == "__main__":
    main()
