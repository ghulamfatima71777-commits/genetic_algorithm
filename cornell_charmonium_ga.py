#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parameter optimization of the Cornell potential for charmonium using a Genetic Algorithm (GA),
including spin-dependent (Breit–Fermi) corrections.

This script is designed to be:
- Reproducible: fixed RNG seeds (configurable).
- Publishable: explicitly documents units, conventions, and algorithmic choices.
- Practical: fast spectrum calculation via a symmetric tridiagonal Hamiltonian.

Dependencies:
    numpy, scipy, matplotlib

Typical usage:
    python cornell_charmonium_ga.py --fit --plots
    python cornell_charmonium_ga.py --plots --use_params results/best_params.json

Outputs:
    results/best_params.json
    results/predicted_masses.json
    results/plots/*.png

Notes on physics:
- Natural units: ħ = c = 1.
- Distances r are in GeV^{-1}. (1 GeV^{-1} = 0.1973269804 fm)
- Cornell potential: V(r) = - (4/3) α_s / r + b r + V0
- Bound-state mass: M = 2 m_c + E_{nL} + ΔE_spin (1st order perturbation)

Spin-dependent corrections:
- Spin-spin contact term from OGE, with Gaussian smearing:
    δ_σ(r) = (σ/√π)^3 exp(-σ^2 r^2)
  and (optionally) applied only for S-waves (recommended to reproduce h_c ≈ χcJ c.o.g).
- Spin-orbit and tensor terms follow the standard Breit–Fermi Hamiltonian with scalar confinement.

License: MIT (recommended for academic code sharing)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize
import matplotlib.pyplot as plt


# -------------------------------
# Experimental dataset (PDG)
# -------------------------------
# Values below are in GeV (masses) and GeV (1-sigma uncertainties).
# Replace/update them if you want a different PDG edition.
PDG_DATA: Dict[str, Tuple[float, float]] = {
    "eta_c(1S)": (2.9841, 0.0004),
    "J/psi(1S)": (3.096900, 0.000006),
    "eta_c(2S)": (3.6375, 0.0011),
    "psi(2S)": (3.686097, 0.000010),
    "chi_c0(1P)": (3.41471, 0.00030),
    "chi_c1(1P)": (3.51067, 0.00005),
    "chi_c2(1P)": (3.55617, 0.00007),
    "h_c(1P)": (3.52537, 0.00014),
}

# state -> (n, L, S, J) with spectroscopic notation n^{2S+1}L_J
QN: Dict[str, Tuple[int, int, int, int]] = {
    "eta_c(1S)": (1, 0, 0, 0),
    "J/psi(1S)": (1, 0, 1, 1),
    "eta_c(2S)": (2, 0, 0, 0),
    "psi(2S)": (2, 0, 1, 1),
    "chi_c0(1P)": (1, 1, 1, 0),
    "chi_c1(1P)": (1, 1, 1, 1),
    "chi_c2(1P)": (1, 1, 1, 2),
    "h_c(1P)": (1, 1, 0, 1),
}


# -------------------------------
# Model configuration
# -------------------------------
@dataclass(frozen=True)
class GridConfig:
    N: int = 2000           # number of interior grid points
    h: float = 0.01         # step size in GeV^{-1}
    # r_i = i*h, i=1..N, with Dirichlet u(0)=u(r_max)=0; r_max=(N+1)h


@dataclass(frozen=True)
class FitConfig:
    # Experimental errors can be extremely small compared to model imperfections.
    # Add a model error floor (in GeV) to avoid overweighting ultra-precise PDG points.
    model_error_floor: float = 0.003  # 3 MeV

    # If True: apply hyperfine (spin-spin contact term) ONLY for S-waves.
    # This is often used so that P-wave hyperfine splittings remain ~0,
    # consistent with h_c(1P) ≈ center-of-gravity of χcJ.
    hyperfine_S_only: bool = True


@dataclass
class Params:
    alpha_s: float    # Coulomb strength (dimensionless)
    b: float          # string tension (GeV^2)
    V0: float         # additive constant (GeV)
    m_c: float        # effective charm quark mass (GeV)
    sigma_sm: float   # hyperfine smearing width (GeV)

    def as_list(self) -> List[float]:
        return [self.alpha_s, self.b, self.V0, self.m_c, self.sigma_sm]

    @staticmethod
    def from_list(x: List[float]) -> "Params":
        return Params(alpha_s=float(x[0]), b=float(x[1]), V0=float(x[2]), m_c=float(x[3]), sigma_sm=float(x[4]))


# Parameter bounds (can be tuned). These are "constituent-model plausible" ranges.
BOUNDS: List[Tuple[float, float]] = [
    (0.20, 0.80),   # alpha_s
    (0.08, 0.25),   # b [GeV^2]
    (-1.0, 0.50),   # V0 [GeV]
    (1.20, 1.80),   # m_c [GeV]
    (0.60, 2.00),   # sigma_sm [GeV]
]

PARAM_NAMES = ["alpha_s", "b_GeV2", "V0_GeV", "m_c_GeV", "sigma_sm_GeV"]


# -------------------------------
# Physics building blocks
# -------------------------------
def cornell_potential(r: np.ndarray, alpha_s: float, b: float, V0: float) -> np.ndarray:
    """Cornell potential V(r) in GeV, with r in GeV^{-1}."""
    return - (4.0 / 3.0) * alpha_s / r + b * r + V0


def delta_gauss(r: np.ndarray, sigma_sm: float) -> np.ndarray:
    """Gaussian-smeared delta function δ_σ(r), normalized in 3D."""
    return (sigma_sm / math.sqrt(math.pi)) ** 3 * np.exp(-(sigma_sm ** 2) * (r ** 2))


def S1dotS2(S: int) -> float:
    """⟨S1·S2⟩ for two spin-1/2 constituents."""
    return -3.0 / 4.0 if S == 0 else 1.0 / 4.0


def LdotS(L: int, S: int, J: int) -> float:
    """⟨L·S⟩ in the |(LS)J⟩ basis."""
    return 0.5 * (J * (J + 1) - L * (L + 1) - S * (S + 1))


def S12_expectation(L: int, S: int, J: int) -> float:
    """
    Tensor operator expectation value ⟨S12⟩ for S=1 and L>0.
    Standard results for triplet states:
        J=L+1: -2L/(2L+3)
        J=L  : +2
        J=L-1: -2(L+1)/(2L-1)
    """
    if S != 1 or L == 0:
        return 0.0
    if J == L + 1:
        return -2.0 * L / (2.0 * L + 3.0)
    if J == L:
        return 2.0
    if J == L - 1:
        return -2.0 * (L + 1) / (2.0 * L - 1.0)
    return 0.0


# -------------------------------
# Numerical spectrum solver
# -------------------------------
class CornellSpectrumSolver:
    """
    Computes eigenvalues/eigenvectors for the radial Schrödinger equation using a
    tridiagonal finite-difference Hamiltonian (Dirichlet BCs).

    Equation (equal masses):
        [-1/m_c d^2/dr^2 + L(L+1)/(m_c r^2) + V(r)] u(r) = E u(r)
    with u(0)=u(r_max)=0.

    Eigenvectors returned by eigh_tridiagonal are normalized in Euclidean norm:
        Σ_i v_i^2 = 1.
    For continuum-normalized u(r) with ∫|u|^2 dr = 1, set u_i = v_i / √h.
    For expectation values of functions f(r):
        ∫|u|^2 f dr ≈ Σ (v_i^2) f_i
    (no factor of h needed).
    """

    def __init__(self, grid: GridConfig):
        self.grid = grid
        self.r = np.arange(1, grid.N + 1) * grid.h
        self.inv_r = 1.0 / self.r
        self.inv_r2 = self.inv_r ** 2
        self.inv_r3 = self.inv_r ** 3

    def solve(self, params: Params, L: int, n_states: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (evals, evecs) for the lowest n_states of given L."""
        V = cornell_potential(self.r, params.alpha_s, params.b, params.V0)
        Veff = V + L * (L + 1) / params.m_c * self.inv_r2
        tdiag = 2.0 / (params.m_c * self.grid.h * self.grid.h) + Veff
        toff = -1.0 / (params.m_c * self.grid.h * self.grid.h) * np.ones(self.grid.N - 1)
        evals, evecs = eigh_tridiagonal(tdiag, toff, select="i", select_range=(0, n_states - 1))
        return evals, evecs

    @staticmethod
    def expectation(evec: np.ndarray, f_r: np.ndarray) -> float:
        return float(np.sum((evec ** 2) * f_r))


# -------------------------------
# Mass prediction with spin terms
# -------------------------------
def predict_masses(params: Params, solver: CornellSpectrumSolver, fitcfg: FitConfig) -> Dict[str, float]:
    # Solve base spectra
    evals_S, evecs_S = solver.solve(params, L=0, n_states=2)  # 1S, 2S
    evals_P, evecs_P = solver.solve(params, L=1, n_states=1)  # 1P

    # Smearing kernel and expectations
    delta_r = delta_gauss(solver.r, params.sigma_sm)
    exp_delta_1S = solver.expectation(evecs_S[:, 0], delta_r)
    exp_delta_2S = solver.expectation(evecs_S[:, 1], delta_r)

    exp_inv_r_1P = solver.expectation(evecs_P[:, 0], solver.inv_r)
    exp_inv_r3_1P = solver.expectation(evecs_P[:, 0], solver.inv_r3)

    masses: Dict[str, float] = {}

    for state, (n, L, S, J) in QN.items():
        if L == 0:
            E = float(evals_S[n - 1])
            exp_delta = exp_delta_1S if n == 1 else exp_delta_2S

            # Spin-spin contact (OGE)
            dE_SS = (32.0 * math.pi * params.alpha_s) / (9.0 * params.m_c * params.m_c) * exp_delta * S1dotS2(S)
            dE_LS = 0.0
            dE_T = 0.0

        elif L == 1:
            E = float(evals_P[0])

            # Hyperfine term
            if fitcfg.hyperfine_S_only:
                dE_SS = 0.0
            else:
                exp_delta_1P = solver.expectation(evecs_P[:, 0], delta_r)
                dE_SS = (32.0 * math.pi * params.alpha_s) / (9.0 * params.m_c * params.m_c) * exp_delta_1P * S1dotS2(S)

            # Spin-orbit and tensor (Breit–Fermi, scalar confinement)
            coeff_LS = (2.0 * params.alpha_s) * exp_inv_r3_1P - (params.b / 2.0) * exp_inv_r_1P
            dE_LS = (1.0 / (params.m_c * params.m_c)) * coeff_LS * LdotS(L, S, J)

            s12 = S12_expectation(L, S, J)
            dE_T = (params.alpha_s / (3.0 * params.m_c * params.m_c)) * exp_inv_r3_1P * s12

        else:
            raise NotImplementedError("This demo dataset uses only S and P waves.")

        masses[state] = 2.0 * params.m_c + E + dE_SS + dE_LS + dE_T

    return masses


def chi2(params_vec: List[float], solver: CornellSpectrumSolver, fitcfg: FitConfig) -> float:
    # bounds
    for x, (lo, hi) in zip(params_vec, BOUNDS):
        if not (lo <= x <= hi):
            return 1e12

    params = Params.from_list(params_vec)
    try:
        pred = predict_masses(params, solver, fitcfg)
    except Exception:
        return 1e12

    s = 0.0
    for st, (mexp, sig) in PDG_DATA.items():
        sig_tot = math.sqrt(sig ** 2 + fitcfg.model_error_floor ** 2)
        s += ((pred[st] - mexp) / sig_tot) ** 2
    return s


# -------------------------------
# Genetic Algorithm (real-coded)
# -------------------------------
def tournament_select(pop: List[List[float]], fitness: List[float], k: int = 3) -> List[float]:
    idxs = random.sample(range(len(pop)), k)
    best_i = min(idxs, key=lambda i: fitness[i])
    return pop[best_i]


def sbx_crossover(p1: np.ndarray, p2: np.ndarray, bounds: List[Tuple[float, float]], eta: float = 14, prob: float = 0.9) -> Tuple[np.ndarray, np.ndarray]:
    """Simulated Binary Crossover (SBX) for real-coded GAs."""
    if random.random() > prob:
        return p1.copy(), p2.copy()

    c1 = p1.copy()
    c2 = p2.copy()
    for i in range(len(p1)):
        x1, x2 = p1[i], p2[i]
        if random.random() <= 0.5 and abs(x1 - x2) > 1e-14:
            if x1 > x2:
                x1, x2 = x2, x1
            xl, xu = bounds[i]
            rand = random.random()

            beta = 1.0 + (2.0 * (x1 - xl) / (x2 - x1))
            alpha = 2.0 - beta ** (-(eta + 1))
            if rand <= 1.0 / alpha:
                betaq = (rand * alpha) ** (1.0 / (eta + 1))
            else:
                betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1))
            child1 = 0.5 * ((x1 + x2) - betaq * (x2 - x1))

            beta = 1.0 + (2.0 * (xu - x2) / (x2 - x1))
            alpha = 2.0 - beta ** (-(eta + 1))
            if rand <= 1.0 / alpha:
                betaq = (rand * alpha) ** (1.0 / (eta + 1))
            else:
                betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1))
            child2 = 0.5 * ((x1 + x2) + betaq * (x2 - x1))

            child1 = min(max(child1, xl), xu)
            child2 = min(max(child2, xl), xu)

            if random.random() <= 0.5:
                c1[i], c2[i] = child2, child1
            else:
                c1[i], c2[i] = child1, child2

    return c1, c2


def gaussian_mutation(ind: List[float], bounds: List[Tuple[float, float]], sigma_frac: float = 0.07, prob: float = 0.30) -> List[float]:
    """Gaussian mutation with per-gene probability."""
    out = ind.copy()
    for i, (lo, hi) in enumerate(bounds):
        if random.random() < prob:
            sigma = sigma_frac * (hi - lo)
            out[i] = min(max(out[i] + random.gauss(0.0, sigma), lo), hi)
    return out


def run_ga(
    solver: CornellSpectrumSolver,
    fitcfg: FitConfig,
    pop_size: int = 60,
    generations: int = 60,
    elite: int = 2,
    seed: int = 5,
) -> Tuple[List[float], float, List[Dict[str, float]]]:
    random.seed(seed)

    def rand_ind() -> List[float]:
        return [random.uniform(lo, hi) for (lo, hi) in BOUNDS]

    pop = [rand_ind() for _ in range(pop_size)]
    fitness = [chi2(ind, solver, fitcfg) for ind in pop]
    history: List[Dict[str, float]] = []

    for gen in range(generations):
        order = sorted(range(pop_size), key=lambda i: fitness[i])
        pop = [pop[i] for i in order]
        fitness = [fitness[i] for i in order]

        history.append(
            {"gen": gen, "best": float(fitness[0]), "mean": float(np.mean(fitness)), "worst": float(fitness[-1])}
        )

        next_pop = pop[:elite]
        while len(next_pop) < pop_size:
            p1 = tournament_select(pop, fitness, k=3)
            p2 = tournament_select(pop, fitness, k=3)
            c1, c2 = sbx_crossover(np.array(p1), np.array(p2), bounds=BOUNDS, eta=14, prob=0.9)
            c1 = gaussian_mutation(list(c1), bounds=BOUNDS, sigma_frac=0.07, prob=0.30)
            c2 = gaussian_mutation(list(c2), bounds=BOUNDS, sigma_frac=0.07, prob=0.30)
            next_pop.append(c1)
            if len(next_pop) < pop_size:
                next_pop.append(c2)

        pop = next_pop
        fitness = [chi2(ind, solver, fitcfg) for ind in pop]

        if gen % 10 == 0:
            print(f"[GA] gen={gen:3d} best_chi2={history[-1]['best']:.3f}")

    # final best
    order = sorted(range(pop_size), key=lambda i: fitness[i])
    best_ind = pop[order[0]]
    best_fit = float(fitness[order[0]])
    return best_ind, best_fit, history


def refine_local(
    x0: List[float],
    solver: CornellSpectrumSolver,
    fitcfg: FitConfig,
    maxiter: int = 300,
) -> Tuple[List[float], float]:
    """Local refinement starting from GA best (Nelder–Mead)."""
    res = minimize(lambda x: chi2(list(x), solver, fitcfg), np.array(x0), method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 1e-5, "fatol": 1e-5, "disp": True})
    return list(res.x), float(res.fun)


# -------------------------------
# Plotting helpers
# -------------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_convergence(history: List[Dict[str, float]], outpath: str) -> None:
    gens = [h["gen"] for h in history]
    best = [h["best"] for h in history]
    mean = [h["mean"] for h in history]
    plt.figure()
    plt.plot(gens, best, label="best")
    plt.plot(gens, mean, label="mean")
    plt.xlabel("Generation")
    plt.ylabel(r"$\chi^2$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.yscale("log")
    plt.close()


def plot_potential(params: Params, solver: CornellSpectrumSolver, outpath: str) -> None:
    V = cornell_potential(solver.r, params.alpha_s, params.b, params.V0)
    plt.figure()
    plt.plot(solver.r, V)
    plt.xlabel(r"$r \;[\mathrm{GeV}^{-1}]$")
    plt.ylabel(r"$V(r)\;[\mathrm{GeV}]$")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_wavefunctions(params: Params, solver: CornellSpectrumSolver, outpath: str) -> None:
    evals_S, evecs_S = solver.solve(params, L=0, n_states=2)
    evals_P, evecs_P = solver.solve(params, L=1, n_states=1)
    # convert eigenvectors v -> continuum u = v/sqrt(h)
    u1S = evecs_S[:, 0] / math.sqrt(solver.grid.h)
    u2S = evecs_S[:, 1] / math.sqrt(solver.grid.h)
    u1P = evecs_P[:, 0] / math.sqrt(solver.grid.h)
    plt.figure()
    plt.plot(solver.r, u1S, label="1S")
    plt.plot(solver.r, u2S, label="2S")
    plt.plot(solver.r, u1P, label="1P")
    plt.xlabel(r"$r \;[\mathrm{GeV}^{-1}]$")
    plt.ylabel(r"$u_{nL}(r)$ (normalized)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_masses(pred: Dict[str, float], outpath: str) -> None:
    states = list(PDG_DATA.keys())
    exp = [PDG_DATA[s][0] for s in states]
    prd = [pred[s] for s in states]
    x = np.arange(len(states))
    plt.figure(figsize=(10, 4))
    plt.plot(x, exp, marker="o", linestyle="", label="PDG")
    plt.plot(x, prd, marker="x", linestyle="", label="Model")
    plt.xticks(x, states, rotation=45, ha="right")
    plt.ylabel("Mass [GeV]")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def predict_masses_with_terms(params: Params, solver: CornellSpectrumSolver, fitcfg: FitConfig):
    # Solve base spectra
    evals_S, evecs_S = solver.solve(params, L=0, n_states=2)  # 1S, 2S
    evals_P, evecs_P = solver.solve(params, L=1, n_states=1)  # 1P

    delta_r = delta_gauss(solver.r, params.sigma_sm)

    exp_delta_1S = solver.expectation(evecs_S[:, 0], delta_r)
    exp_delta_2S = solver.expectation(evecs_S[:, 1], delta_r)

    exp_inv_r_1P = solver.expectation(evecs_P[:, 0], solver.inv_r)
    exp_inv_r3_1P = solver.expectation(evecs_P[:, 0], solver.inv_r3)

    masses = {}
    terms = {}

    for state, (n, L, S, J) in QN.items():
        if L == 0:
            E = float(evals_S[n - 1])
            exp_delta = exp_delta_1S if n == 1 else exp_delta_2S

            dE_SS = (32.0 * math.pi * params.alpha_s) / (9.0 * params.m_c**2) * exp_delta * S1dotS2(S)
            dE_LS = 0.0
            dE_T = 0.0

        elif L == 1:
            E = float(evals_P[0])

            # Hyperfine term
            dE_SS = 0.0 if fitcfg.hyperfine_S_only else (
                (32.0 * math.pi * params.alpha_s) / (9.0 * params.m_c**2)
                * solver.expectation(evecs_P[:, 0], delta_r) * S1dotS2(S)
            )

            coeff_LS = (2.0 * params.alpha_s) * exp_inv_r3_1P - (params.b / 2.0) * exp_inv_r_1P
            dE_LS = (1.0 / params.m_c**2) * coeff_LS * LdotS(L, S, J)

            s12 = S12_expectation(L, S, J)
            dE_T = (params.alpha_s / (3.0 * params.m_c**2)) * exp_inv_r3_1P * s12

        else:
            raise NotImplementedError("Only S and P waves are used in this dataset.")

        central = 2.0 * params.m_c + E
        total = central + dE_SS + dE_LS + dE_T

        masses[state] = total
        terms[state] = {"central": central, "SS": dE_SS, "LS": dE_LS, "T": dE_T, "total": total}

    return masses, terms


def plot_spin_contributions(terms: Dict[str, Dict[str, float]], outpath: str) -> None:
    states = list(PDG_DATA.keys())
    x = np.arange(len(states))

    SS = np.array([terms[s]["SS"] for s in states]) * 1000.0
    LS = np.array([terms[s]["LS"] for s in states]) * 1000.0
    TT = np.array([terms[s]["T"] for s in states]) * 1000.0

    width = 0.25
    plt.figure(figsize=(10, 4))
    plt.bar(x - width, SS, width=width, label=r"$\Delta SS$")
    plt.bar(x,         LS, width=width, label=r"$\Delta LS$")
    plt.bar(x + width, TT, width=width, label=r"$\Delta T$")
    plt.axhline(0.0, linewidth=1.0)

    plt.xticks(x, states, rotation=45, ha="right")
    plt.ylabel("Energy shift [MeV]")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_param_correlations_from_samples(samples: np.ndarray, outpath: str) -> None:
    corr = np.corrcoef(samples.T)
    labels = ["alpha_s", "b", "V0", "m_c", "sigma_sm"]

    plt.figure(figsize=(6, 5))
    plt.imshow(corr, vmin=-1, vmax=1)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.colorbar(label="Correlation")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

# -------------------------------
# Main
# -------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true", help="Run GA fit (and local refinement).")
    ap.add_argument("--plots", action="store_true", help="Generate plots.")
    ap.add_argument("--seed", type=int, default=5, help="RNG seed for GA.")
    ap.add_argument("--pop", type=int, default=60, help="GA population size.")
    ap.add_argument("--gen", type=int, default=60, help="GA generations.")
    ap.add_argument("--no_local", action="store_true", help="Skip local refinement.")
    ap.add_argument("--use_params", type=str, default="", help="Path to JSON file with Params to use.")
    ap.add_argument("--outdir", type=str, default="results", help="Output directory.")
    ap.add_argument("--corr_runs", type=int, default=0, help="Run multiple GA fits to estimate parameter correlations.")
    ap.add_argument("--corr_step", type=int, default=1, help="Seed increment for correlation runs.")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    ensure_dir(os.path.join(args.outdir, "plots"))

    grid = GridConfig()
    solver = CornellSpectrumSolver(grid)
    fitcfg = FitConfig()

    params: Optional[Params] = None
    history: Optional[List[Dict[str, float]]] = None

    if args.use_params:
        with open(args.use_params, "r", encoding="utf-8") as f:
            d = json.load(f)
        params = Params(**d)
        print("[INFO] Loaded params:", params)

    if args.fit:
        best_ind, best_fit, history = run_ga(
            solver=solver,
            fitcfg=fitcfg,
            pop_size=args.pop,
            generations=args.gen,
            elite=2,
            seed=args.seed,
        )
        print("[GA] best chi2 =", best_fit)
        if args.no_local:
            params = Params.from_list(best_ind)
        else:
            refined, refined_fit = refine_local(best_ind, solver=solver, fitcfg=fitcfg, maxiter=300)
            print("[LOCAL] refined chi2 =", refined_fit)
            params = Params.from_list(refined)

        with open(os.path.join(args.outdir, "best_params.json"), "w", encoding="utf-8") as f:
            json.dump(params.__dict__, f, indent=2)
        print("[INFO] wrote", os.path.join(args.outdir, "best_params.json"))

        if history is not None:
            with open(os.path.join(args.outdir, "ga_history.json"), "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

    if params is None:
        # default fallback parameters (reasonable)
        params = Params(alpha_s=0.5435, b=0.1463, V0=0.2342, m_c=1.3384, sigma_sm=1.1330)

    pred, term_breakdown = predict_masses_with_terms(params, solver, fitcfg)
    with open(os.path.join(args.outdir, "predicted_masses.json"), "w", encoding="utf-8") as f:
        json.dump(pred, f, indent=2)
    print("[INFO] wrote", os.path.join(args.outdir, "predicted_masses.json"))

    if args.plots:
        plot_potential(params, solver, os.path.join(args.outdir, "plots", "potential.png"))
        plot_wavefunctions(params, solver, os.path.join(args.outdir, "plots", "wavefunctions.png"))
        plot_masses(pred, os.path.join(args.outdir, "plots", "masses.png"))

        # Spin contribution plot (always available because you computed term_breakdown)
        plot_spin_contributions(term_breakdown, os.path.join(args.outdir, "plots", "spin_contributions.png"))

        # GA convergence plot only exists when you ran --fit (history is populated)
        if history is not None:
            plot_convergence(history, os.path.join(args.outdir, "plots", "ga_convergence.png"))

        # Correlation plot requires multiple runs
        if args.corr_runs > 0:
            samples = []
            for i in range(args.corr_runs):
                sd = args.seed + i * args.corr_step
                best_ind, best_fit, _ = run_ga(
                    solver=solver,
                    fitcfg=fitcfg,
                    pop_size=args.pop,
                    generations=args.gen,
                    elite=2,
                    seed=sd,
                )
                samples.append(best_ind)

            samples = np.array(samples, dtype=float)
            plot_param_correlations_from_samples(
                samples, os.path.join(args.outdir, "plots", "param_correlations.png")
            )

        print("[INFO] plots saved to", os.path.join(args.outdir, "plots"))

    # Print a small report
    print("\n=== Fit report ===")
    for name, val in zip(PARAM_NAMES, params.as_list()):
        print(f"{name:>12s} = {val:.6g}")
    print("\nState                 PDG [GeV]      Model [GeV]     Residual [MeV]")
    for st, (mexp, sig) in PDG_DATA.items():
        mp = pred[st]
        print(f"{st:18s} {mexp:12.6f}  {mp:12.6f}  {(mp-mexp)*1000:10.3f}")


if __name__ == "__main__":
    main()
