#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Referencia FEM Q1 periódica del modelo AT1 híbrido del paper IJSS-D-26-02552
("Energy and failure select different descriptors").

Objetivo
--------
Disponer, sin instalar nada más que numpy y scipy, de una implementación por
elementos finitos del MISMO modelo que resuelve el código FFT, en la MISMA malla
de píxeles. Sirve para:
  1. depurar y verificar la implementación FEniCSx (o MOOSE) del benchmark R1.2;
  2. comprobar de inmediato casos con solución conocida (celda homogénea,
     laminados), incluida la réplica al revisor 2 sobre el laminado de la Fig. 2;
  3. dar un primer contraste FFT frente a FEM en celdas pequeñas.

Modelo (idéntico al del paper; adáptese si la versión enviada difiere)
---------------------------------------------------------------------
* Celda unidad [0,1]^2 periódica, N x N píxeles, mapa de fases fases[ix, iy]
  (ix: eje x1 = dirección de carga, axis 0 de fields.npz; iy: eje x2, axis 1).
  1 = inclusión (convención idéntica a fft_rve.py y pf_fft.py).
* Elasticidad isótropa por fase, deformación plana: E_m = 1, E_i = 10, nu = 0.3.
* Carga: deformación macroscópica uniaxial eps_bar = eps11 e1 (x) e1
  (eps22_bar = gamma12_bar = 0); u = eps_bar . x + u_periódico.
* AT1: disipación Gc/c_w (d/ell + ell |grad d|^2), c_w = 8/3, degradación
  g(d) = (1-d)^2 + k, k = 1e-3. Umbral psi_c = 3 Gc / (16 ell).
* Esquema híbrido: el equilibrio usa sigma = g(d) C : eps (degradación isótropa);
  el daño se impulsa con psi+ de la descomposición volumétrica-desviadora (Amor),
  calculada con el tensor 3D en deformación plana (eps33 = 0).
* Irreversibilidad como cotas d_{n-1} <= d <= 1. El subproblema de daño es un
  QP con cotas que se resuelve exactamente con un conjunto activo primal-dual
  (PDAS); la masa del término en psi+ se condensa (lumped) para que la matriz
  sea M-matriz y el PDAS sea monótono.
* Franja débil: píxeles centrados periódicamente en x1 = 0.95 de ancho 2/127
  (|dx1| < 0.5 * ancho) con Gc multiplicado por 0.98 (idéntico a pf_fft.py).
* Carga desde la deformación de inicio eps0 en pasos de 0.01 eps0 hasta que la
  rigidez secante cae por debajo del 10 % de la inicial; escalonado
  (staggering) hasta max|Delta d| < 1e-3.

Salidas: curva (eps11, Sigma11), pico, daño final por píxel (.npy) y resumen JSON.

Uso
---
    python3 at1_q1_periodico.py --prueba            # verificaciones rápidas
    python3 at1_q1_periodico.py --fases mapa.npy --ell 0.025 --salida res/celda07

Requisitos: Python 3, numpy, scipy.
"""
import argparse
import json
import os
import time
from dataclasses import dataclass, asdict

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ----------------------------------------------------------------------------
# Parámetros
# ----------------------------------------------------------------------------
@dataclass
class Parametros:
    E_m: float = 1.0
    E_i: float = 10.0
    nu: float = 0.3
    Gc_m: float = 1.0
    Gc_i: float = 3.0
    ell: float = 0.025
    k_res: float = 1e-3
    cw: float = 8.0 / 3.0
    franja_x: float = 0.95
    franja_ancho: float = 2.0 / 127.0
    franja_factor: float = 0.98
    paso_rel: float = 0.01          # incremento de carga relativo a eps0
    tol_escalonado: float = 1e-3    # max |Delta d| entre iteraciones
    parada_secante: float = 0.10    # fracción de la rigidez secante inicial
    max_pasos: int = 600
    max_iter_escalonado: int = 300


# ----------------------------------------------------------------------------
# Malla periódica de píxeles y elemento Q1
# ----------------------------------------------------------------------------
class MallaPeriodica:
    def __init__(self, N):
        self.N = N
        self.h = 1.0 / N
        self.n_nodos = N * N
        self.n_elem = N * N
        IX, IY = np.meshgrid(np.arange(N), np.arange(N), indexing="xy")
        self.ix = IX.ravel()            # índice de columna (x1) del elemento
        self.iy = IY.ravel()            # índice de fila (x2) del elemento
        nodo = lambda i, j: (i % N) + N * (j % N)
        self.conn = np.stack([nodo(self.ix, self.iy), nodo(self.ix + 1, self.iy),
                              nodo(self.ix + 1, self.iy + 1), nodo(self.ix, self.iy + 1)], axis=1)
        self.xc = (self.ix + 0.5) * self.h
        self.yc = (self.iy + 0.5) * self.h

        # Elemento de referencia: nodos (-1,-1), (1,-1), (1,1), (-1,1); Gauss 2x2
        g = 1.0 / np.sqrt(3.0)
        self.gp = np.array([[-g, -g], [g, -g], [g, g], [-g, g]])
        xi_a = np.array([-1.0, 1.0, 1.0, -1.0])
        eta_a = np.array([-1.0, -1.0, 1.0, 1.0])
        self.Nf = np.zeros((4, 4))              # Nf[g, a]
        self.dN = np.zeros((4, 4, 2))           # dN[g, a, (x, y)]
        for k, (xi, eta) in enumerate(self.gp):
            self.Nf[k] = 0.25 * (1 + xi * xi_a) * (1 + eta * eta_a)
            self.dN[k, :, 0] = 0.25 * xi_a * (1 + eta * eta_a) * (2.0 / self.h)
            self.dN[k, :, 1] = 0.25 * eta_a * (1 + xi * xi_a) * (2.0 / self.h)
        self.detJw = self.h ** 2 / 4.0          # peso de Gauss (1) x det J

        # Matrices B (3 x 8) en cada punto de Gauss; orden [ux0, uy0, ux1, ...]
        self.B = np.zeros((4, 3, 8))
        for k in range(4):
            for a in range(4):
                self.B[k, 0, 2 * a] = self.dN[k, a, 0]
                self.B[k, 1, 2 * a + 1] = self.dN[k, a, 1]
                self.B[k, 2, 2 * a] = self.dN[k, a, 1]
                self.B[k, 2, 2 * a + 1] = self.dN[k, a, 0]
        self.dofs = np.stack([2 * self.conn[:, a] + c for a in range(4) for c in range(2)], axis=1)
        # índices COO
        self.I8 = np.repeat(self.dofs, 8, axis=1).ravel()
        self.J8 = np.tile(self.dofs, (1, 8)).ravel()
        self.I4 = np.repeat(self.conn, 4, axis=1).ravel()
        self.J4 = np.tile(self.conn, (1, 4)).ravel()


def C_unitario(nu):
    """Matriz elástica de deformación plana para E = 1 (Voigt con gamma12)."""
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 1.0 / (2 * (1 + nu))
    C = np.array([[lam + 2 * mu, lam, 0.0], [lam, lam + 2 * mu, 0.0], [0.0, 0.0, mu]])
    return C, lam, mu


# ----------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------
class AT1Periodico:
    def __init__(self, fases, par=Parametros()):
        fases = np.asarray(fases, dtype=float)
        assert fases.shape[0] == fases.shape[1], "el mapa de fases debe ser N x N"
        self.par = par
        self.m = MallaPeriodica(fases.shape[0])
        m = self.m
        chi = fases[m.ix, m.iy]                  # por elemento: eje 0 = x1 (carga), eje 1 = x2
        self.chi = chi
        self.E = par.E_m + (par.E_i - par.E_m) * chi
        self.Gc = par.Gc_m + (par.Gc_i - par.Gc_m) * chi
        dx_franja = (m.xc - par.franja_x + 0.5) % 1.0 - 0.5
        en_franja = np.abs(dx_franja) < 0.5 * par.franja_ancho + 1e-12
        self.Gc = np.where(en_franja, self.Gc * par.franja_factor, self.Gc)
        self.C1, self.lam1, self.mu1 = C_unitario(par.nu)
        self.KB = np.einsum("gia,ij,gjb->gab", m.B, self.C1, m.B) * m.detJw   # (4, 8, 8)
        self.KD = np.einsum("gai,gbi->gab", m.dN, m.dN) * m.detJw                 # (4, 4, 4)
        self.KD_e = self.KD.sum(axis=0)
        # matriz de gradiente del daño (constante en el tiempo)
        coef = 2.0 * self.Gc * par.ell / par.cw
        data = (coef[:, None, None] * self.KD_e[None]).ravel()
        self.Kd = sp.coo_matrix((data, (m.I4, m.J4)), shape=(m.n_nodos, m.n_nodos)).tocsr()
        # término lineal de disipación: Gc/(cw ell) * integral de N_a
        intN = m.Nf.sum(axis=0) * m.detJw                                         # (4,)
        self.b_dis = np.bincount(m.conn.ravel(),
                                 weights=(self.Gc[:, None] / (par.cw * par.ell) * intN[None]).ravel(),
                                 minlength=m.n_nodos)
        self.libres = np.arange(2, 2 * m.n_nodos)   # se fija la traslación del nodo 0

    # --- elasticidad ---------------------------------------------------------
    def degradacion_gp(self, d):
        dg = d[self.m.conn] @ self.m.Nf.T            # (n_elem, 4) daño en puntos de Gauss
        return (1.0 - dg) ** 2 + self.par.k_res

    def resolver_elasticidad(self, d, eps11):
        m = self.m
        gdeg = self.degradacion_gp(d)                                     # (ne, 4)
        fac = self.E[:, None] * gdeg                                      # (ne, 4)
        Ke = np.einsum("eg,gab->eab", fac, self.KB)
        K = sp.coo_matrix((Ke.ravel(), (m.I8, m.J8)), shape=(2 * m.n_nodos,) * 2).tocsr()
        Eb = np.array([eps11, 0.0, 0.0])
        fe = -np.einsum("eg,gia,ij,j->ea", fac, m.B, self.C1, Eb) * m.detJw
        f = np.bincount(m.dofs.ravel(), weights=fe.ravel(), minlength=2 * m.n_nodos)
        u = np.zeros(2 * m.n_nodos)
        Kr = K[self.libres][:, self.libres].tocsc()
        u[self.libres] = spla.spsolve(Kr, f[self.libres])
        eps = Eb[None, None, :] + np.einsum("gia,ea->egi", m.B, u[m.dofs])   # (ne, 4, 3)
        sig = (fac[:, :, None] * np.einsum("ij,egj->egi", self.C1, eps))
        return u, eps, sig

    def psi_mas(self, eps):
        lam = self.E[:, None] * self.lam1
        mu = self.E[:, None] * self.mu1
        kap = lam + 2.0 * mu / 3.0
        e11, e22, g12 = eps[..., 0], eps[..., 1], eps[..., 2]
        tr = e11 + e22
        d11, d22, d33, d12 = e11 - tr / 3, e22 - tr / 3, -tr / 3, 0.5 * g12
        dev2 = d11 ** 2 + d22 ** 2 + d33 ** 2 + 2 * d12 ** 2
        return 0.5 * kap * np.maximum(tr, 0.0) ** 2 + mu * dev2       # (ne, 4)

    # --- daño -------------------------------------------------------------------
    def sistema_danio(self, psi):
        m = self.m
        w = (psi[:, :, None] * m.Nf[None]).sum(axis=1) * m.detJw          # (ne, 4): int psi N_a
        Mpsi = np.bincount(m.conn.ravel(), weights=w.ravel(), minlength=m.n_nodos)
        A = self.Kd + sp.diags(2.0 * Mpsi)
        b = 2.0 * Mpsi - self.b_dis
        return A.tocsr(), b

    @staticmethod
    def pdas(A, b, lb, ub, d0, max_iter=200):
        """min 1/2 d'Ad - b'd con lb <= d <= ub (conjunto activo primal-dual)."""
        d = np.clip(d0, lb, ub)
        diag = A.diagonal()
        AL_prev = AU_prev = None
        for _ in range(max_iter):
            r = A @ d - b
            prueba = d - r / diag
            AL = prueba <= lb
            AU = prueba >= ub
            ina = ~(AL | AU)
            dn = d.copy()
            dn[AL] = lb[AL]
            dn[AU] = ub[AU]
            idx = np.where(ina)[0]
            act = np.where(~ina)[0]
            if idx.size:
                Aii = A[idx][:, idx].tocsc()
                rhs = b[idx] - A[idx][:, act] @ dn[act]
                dn[idx] = spla.spsolve(Aii, rhs)
            d = dn
            if AL_prev is not None and np.array_equal(AL, AL_prev) and np.array_equal(AU, AU_prev):
                break
            AL_prev, AU_prev = AL, AU
        return np.clip(d, lb, ub)

    # --- carga ------------------------------------------------------------------
    def deformacion_inicio(self):
        d0 = np.zeros(self.m.n_nodos)
        _, eps, _ = self.resolver_elasticidad(d0, 1.0)
        psi1 = self.psi_mas(eps)
        psic = 3.0 * self.Gc / (16.0 * self.par.ell)
        return float(np.sqrt(np.min(psic[:, None] / np.maximum(psi1, 1e-300))))

    def ejecutar(self, verbose=True):
        par, m = self.par, self.m
        t0 = time.time()
        eps0 = self.deformacion_inicio()
        d = np.zeros(m.n_nodos)
        historia = []
        secante0 = None
        for paso in range(par.max_pasos):
            eps11 = eps0 * (1.0 + par.paso_rel * paso)
            d_prev = d.copy()
            ub = np.ones_like(d)
            for it in range(par.max_iter_escalonado):
                _, eps, sig = self.resolver_elasticidad(d, eps11)
                A, b = self.sistema_danio(self.psi_mas(eps))
                dn = self.pdas(A, b, d_prev, ub, d)
                cambio = np.max(np.abs(dn - d))
                d = dn
                if cambio < par.tol_escalonado:
                    break
            _, eps, sig = self.resolver_elasticidad(d, eps11)
            S11 = float(sig[..., 0].mean())
            historia.append((eps11, S11, it + 1, float(d.max())))
            sec = S11 / eps11
            if secante0 is None:
                secante0 = sec
            if verbose and paso % 10 == 0:
                print(f"  paso {paso:4d}  eps/eps0 = {eps11 / eps0:6.3f}  Sigma11 = {S11:9.5f}"
                      f"  iter = {it + 1:3d}  d_max = {d.max():5.3f}")
            if sec < par.parada_secante * secante0:
                break
        hist = np.array(historia)
        ipk = int(np.argmax(hist[:, 1]))
        d_elem = d[m.conn].mean(axis=1)
        d_pix = np.zeros((m.N, m.N))
        d_pix[m.ix, m.iy] = d_elem               # [ix, iy] compatible con descr_tools.min_path
        return {"eps0": eps0, "historia": hist, "Sigma_pico": float(hist[ipk, 1]),
                "eps_pico": float(hist[ipk, 0]), "d_pix": d_pix,
                "tiempo_s": time.time() - t0, "pasos": len(hist)}


# ----------------------------------------------------------------------------
# Soluciones cerradas de comprobación
# ----------------------------------------------------------------------------
def laminado_cerrado(f, c=10.0, nu=0.3, m=20, orientacion="paralelo"):
    """Campo de la matriz y ln B_ell de un laminado bajo eps_bar = eps11 e1 (x) e1.

    paralelo: capas con normal e2 (paralelas a la carga); serie: normal e1.
    Devuelve s = sigma11_matriz / (M_m eps11) y ln B_ell = ln(1 - f) + m ln s.
    """
    LoM = nu / (1 - nu)                       # lambda / (lambda + 2 mu), deformación plana
    if orientacion == "paralelo":
        e22i = (1 - c) * LoM / (c + f / (1 - f))
        e22m = -f / (1 - f) * e22i
        s = 1 + LoM * e22m
    else:
        s = 1.0 / (1.0 - f * (1.0 - 1.0 / c))
    return s, np.log(1 - f) + m * np.log(s)


def resistencia_at1_homogenea(Gc, ell, nu=0.3, E=1.0):
    C, lam, mu = C_unitario(nu)
    M = E * (lam + 2 * mu)
    return np.sqrt(3.0 * Gc * M / (8.0 * ell))


# ----------------------------------------------------------------------------
# Pruebas
# ----------------------------------------------------------------------------
def pruebas():
    print("1) PDAS frente a L-BFGS-B en un QP aleatorio con cotas")
    from scipy.optimize import minimize
    rng = np.random.default_rng(0)
    n = 60
    L = sp.diags([-np.ones(n - 1), 2.2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocsr()
    b = rng.normal(size=n)
    lb = np.zeros(n) + 0.05 * rng.random(n)
    ub = np.ones(n)
    d1 = AT1Periodico.pdas(L, b, lb, ub, np.zeros(n))
    res = minimize(lambda x: 0.5 * x @ (L @ x) - b @ x, np.clip(np.zeros(n), lb, ub),
                   jac=lambda x: L @ x - b, bounds=list(zip(lb, ub)), method="L-BFGS-B",
                   options={"ftol": 1e-14, "gtol": 1e-12, "maxiter": 5000})
    print(f"   max |d_PDAS - d_LBFGSB| = {np.max(np.abs(d1 - res.x)):.2e}")

    N = 64
    print("\n2) Laminado paralelo a la carga (8 de 64 en x2, normal e2): campo elástico de la matriz")
    fases = np.zeros((N, N))
    fases[:, :8] = 1.0
    sol = AT1Periodico(fases, Parametros(ell=0.05, franja_ancho=2.0 / N))
    _, eps, sig = sol.resolver_elasticidad(np.zeros(sol.m.n_nodos), 1.0)
    M_m = sol.E[sol.chi == 0][0] * (sol.lam1 + 2 * sol.mu1)
    s_fem = sig[sol.chi == 0][..., 0].mean() / M_m
    s_an, lnB_an = laminado_cerrado(8 / 64)
    print(f"   s (FEM) = {s_fem:.6f}   s (cerrado)*(1+k) = {s_an*(1+sol.par.k_res):.6f}   ln B_ell (cerrado, m = 20) = {lnB_an:+.3f}")
    s_an127, lnB127 = laminado_cerrado(16 / 127)
    print(f"   para f = 16/127: s = {s_an127:.4f}, ln B_ell = {lnB127:+.3f} (valor de la Fig. 2: +0.33)")
    fases_s = np.zeros((N, N))
    fases_s[:8, :] = 1.0
    sol_s = AT1Periodico(fases_s, Parametros(ell=0.05, franja_ancho=2.0 / N))
    _, eps_s, sig_s = sol_s.resolver_elasticidad(np.zeros(sol_s.m.n_nodos), 1.0)
    s_fem_s = sig_s[sol_s.chi == 0][..., 0].mean() / M_m
    s_an_s, _ = laminado_cerrado(8 / 64, orientacion="serie")
    print(f"   serie: s (FEM) = {s_fem_s:.6f}   s (cerrado)*(1+k) = {s_an_s*(1+sol_s.par.k_res):.6f}")

    print("\n3) Celda homogénea con franja débil (2 píxeles): pico frente a la resistencia AT1")
    sol_h = AT1Periodico(np.zeros((N, N)), Parametros(ell=0.05, franja_ancho=2.0 / N))
    r = sol_h.ejecutar(verbose=False)
    sc = resistencia_at1_homogenea(0.98, 0.05)
    print(f"   pico FEM = {r['Sigma_pico']:.4f}   AT1 1D = {sc:.4f}   diferencia = "
          f"{100 * (r['Sigma_pico'] / sc - 1):+.2f} %   ({r['pasos']} pasos, {r['tiempo_s']:.1f} s)")

    print("\n4) Inclusión circular f = 0.1, N = 64, ell = 0.05: ejecución completa")
    X, Y = np.meshgrid((np.arange(N) + 0.5) / N, (np.arange(N) + 0.5) / N, indexing="xy")
    R = np.sqrt(0.1 / np.pi)
    fases_c = ((X - 0.5) ** 2 + (Y - 0.5) ** 2 < R ** 2).astype(float)
    sol_c = AT1Periodico(fases_c, Parametros(ell=0.05, franja_ancho=2.0 / N))
    r = sol_c.ejecutar(verbose=False)
    print(f"   f real = {fases_c.mean():.4f}   pico = {r['Sigma_pico']:.4f}   eps_pico/eps0 = "
          f"{r['eps_pico'] / r['eps0']:.3f}   pasos = {r['pasos']}   tiempo = {r['tiempo_s']:.1f} s")
    columnas = np.where(r["d_pix"].max(axis=0) > 0.9)[0]
    print(f"   columnas con d > 0.9: {columnas.min() if columnas.size else '-'}"
          f"-{columnas.max() if columnas.size else '-'} de {N}")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prueba", action="store_true", help="ejecutar las verificaciones")
    ap.add_argument("--fases", help="mapa de fases N x N en .npy (1 = inclusión)")
    ap.add_argument("--ell", type=float, default=0.025)
    ap.add_argument("--salida", default="resultado_q1")
    args = ap.parse_args()
    if args.prueba or not args.fases:
        pruebas()
        return
    fases = np.load(args.fases)
    par = Parametros(ell=args.ell)
    r = AT1Periodico(fases, par).ejecutar()
    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    np.savetxt(args.salida + "_curva.csv", r["historia"], delimiter=",",
               header="eps11,Sigma11,iter_escalonado,d_max", comments="")
    np.save(args.salida + "_danio.npy", r["d_pix"])
    with open(args.salida + "_resumen.json", "w") as fh:
        json.dump({k: v for k, v in r.items() if k not in ("historia", "d_pix")} | {"parametros": asdict(par)},
                  fh, indent=2)
    print(f"Pico Sigma11 = {r['Sigma_pico']:.5f} en eps11 = {r['eps_pico']:.5f}; resultados en {args.salida}_*")


if __name__ == "__main__":
    main()
