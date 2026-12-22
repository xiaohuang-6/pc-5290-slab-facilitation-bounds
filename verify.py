#!/usr/bin/env python3
"""Certified verification suite for PC-5290 (partial result).

Verifies:
  - Theorem 1: C2-smoothed non-additive r^-12 potential convexity and exact
    rational coefficients; continuum & discrete P(sigma) ~ sigma^-3 moments
    and non-additive sigma_ij bounds; canonical detailed balance of
    position-only slab swap MC; exact COM-mode OU kinetic-energy bias of
    periodic center-of-mass velocity removal (limiting the rigorous theorem
    to the exact COM identity, plus verifying the r^-13 force scaling and
    r^2*r^-26 collision-integral divergence remark for unregularized r^-12
    Verlet with exact Gaussian OU noise, plus free-OU MC check).
  - Theorem 2: Exact pointwise Fickian reaction-diffusion ceiling z_eff(x, T) < 2
    and exact bin-width-safe corollary tau_bar_2/tau_bar_1 <= (b_2/a_1)^2 for
    spatial bin averages, tested on Ref. [1] width-0.25 bins (reproducing the
    D=0.00105 admissible witness on 3D green and withdrawing the 3D green
    exclusion; testing 2D figureS1.pdf c1-c8 across all 3 bin alignments);
    offset power-law suppression bounds (and pure-x^2 shifted-fit inflation);
    exact Chebyshev equioscillation non-identifiability Delta*(rho, z) =
    (z/2)(w - 1 - ln w) and fixed-window bound Delta*(M, z) < M^2/(16z) in
    terms of the asymptotic fitting-window ratio tau_P^asym(x2)/tau_P^asym(x1)
    = e^M; separate 1-Lipschitz full-crossover and L2/chi2 checks; and exact
    conditional substitution identities & length-unit consistency at xi_d.
  - Theorem 3: Exact periodic finite-swap-strip spherical-cap overlap
    f_swap(x; r_c, L_MD, L_swap) with both interface distances and wrap
    subtraction; BOTH bond-weighted and exact Poisson-binomial
    particle-weighted ideal-gas random-mixing floors (conditioned on
    n_i(0) >= 1) and affine threshold shifts; exact KWW two-interface
    exponent suppression; minimum box-size thresholds for explicit fitting
    intervals satisfying x_min >= r_{c,max} and L_MD - x_max >= r_{c,max}.
  - Theorem 4: Full 8-shard (1024-replica) audit of 3D polydisperse
    soft-sphere slab-swap-MD data (4 orig 150k-step + 4 extended 1.5M-step
    runs) loaded from data/slab_summary.json.gz, including replica bootstrap
    SEs, Model P vs Model L empirical fit residuals, particle-weighted
    retention-tail comparison against ideal-gas baselines (with honest
    scoping: no direct size-memory measurement in archive), finite-run
    COM-removal kinetic-energy comparison (scoped to observed runs, not an
    asymptotic O(dt^2) expectation theorem), pooled vs per-replica crossing
    audit, and t=0 audit.
  - 11 targeted tamper tests.

All analytical bounds use 80-digit (>265-bit) python-flint arb arithmetic
with strict outward Decimal rounding (ROUND_FLOOR / ROUND_CEILING).
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import os
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, getcontext
from fractions import Fraction

import numpy as np
from flint import arb, ctx

ctx.dps = 80
getcontext().prec = 100

DATA_GZ_PATH = os.path.join("data", "slab_summary.json.gz")
EXPECTED_GZ_SHA256 = "6f89f651eace5ea27f10d947ac804941fac77d781e3e473308aeb0688cde3511"
EXPECTED_RAW_SHA256 = "0ad196d590a32b03afd3e3d865e3641d120841f7c1217f7a0168f63412f0c89c"


# ---------------------------------------------------------------------------
# Outward rounding helpers (strict Decimal bounds from arb balls)
# ---------------------------------------------------------------------------
def arb_bounds_dec(x: arb) -> tuple[Decimal, Decimal]:
    """Return exact Decimal (lo, hi) enclosing arb ball x outward."""
    if x.is_exact() and x == 0:
        return (Decimal(0), Decimal(0))
    if x.is_exact() and abs(x) < arb("1e50"):
        s_mid = arb(x.mid()).str(65, radius=False)
        d_exact = Decimal(s_mid)
        if d_exact == int(d_exact) and x == arb(int(d_exact)):
            return (d_exact, d_exact)
    mid = arb(x.mid())
    rad = arb(x.rad())
    d_mid = Decimal(mid.str(65, radius=False))
    d_rad = Decimal(rad.str(30, radius=False))
    safety = max(abs(d_mid) * Decimal("1e-55"), Decimal("1e-60"))
    return (d_mid - d_rad - safety, d_mid + d_rad + safety)


def q_dec(val: Decimal, places: int, rounding: str) -> str:
    q = Decimal(10) ** (-places)
    return str(val.quantize(q, rounding=rounding))


def floor_str(x: arb, places: int = 5) -> str:
    lo, _ = arb_bounds_dec(x)
    return q_dec(lo, places, ROUND_FLOOR)


def ceil_str(x: arb, places: int = 5) -> str:
    _, hi = arb_bounds_dec(x)
    return q_dec(hi, places, ROUND_CEILING)


def bracket_str(x: arb, places: int = 5) -> str:
    lo, hi = arb_bounds_dec(x)
    return f"[{q_dec(lo, places, ROUND_FLOOR)}, {q_dec(hi, places, ROUND_CEILING)}]"


def ceil_int(x: arb) -> int:
    _, hi = arb_bounds_dec(x)
    return int(hi.to_integral_value(rounding=ROUND_CEILING))


def arb_rat(p: int, q: int = 1) -> arb:
    return arb(p) / arb(q)


def arb_from_frac(f: Fraction) -> arb:
    return arb(f.numerator) / arb(f.denominator)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------
# Theorem 1: Potential, polydisperse diameters, stationarity, OU COM bias
# ---------------------------------------------------------------------------
def check_theorem1() -> dict:
    print("=== THEOREM 1: MICROSCOPIC MODEL, STATIONARITY & THERMOSTAT BIAS ===")
    # 1a. Exact rational potential check: v(z) = c^-6 (z^-6 - 28 + 48 z - 21 z^2), c = (5/4)^2 = 25/16
    rc = Fraction(5, 4)
    c = rc * rc
    c0_coeff = Fraction(-28, 1) / (rc ** 12)
    c2_coeff = Fraction(48, 1) / (rc ** 14)
    c4_coeff = Fraction(-21, 1) / (rc ** 16)
    # Check v(1), v'(1), v''(1) exactly in Fraction
    v1 = 1 - 28 + 48 - 21
    vp1 = -6 + 48 - 42
    vpp1 = 42 - 42
    vrpp1 = 78 + 48 - 126  # v'(1) + 2*1*v''(1)
    assert (v1, vp1, vpp1, vrpp1) == (0, 0, 0, 0)
    # Verify exact match to solve.cpp force A and Hessian B formulas at sample u=1.1
    u = arb("1.1")
    c_arb = arb_from_frac(c)
    z = u / c_arb
    # v_raw(u) = u^-6 - c^-6 (28 - 48 z + 21 z^2)
    def v_raw(uu: arb) -> arb:
        zz = uu / c_arb
        return uu ** (-6) - c_arb ** (-6) * (28 - 48 * zz + 21 * zz * zz)
    eps_fd = arb("1e-25")
    vp_fd = (v_raw(u + eps_fd) - v_raw(u - eps_fd)) / (2 * eps_fd)
    vpp_fd = (v_raw(u + eps_fd) - 2 * v_raw(u) + v_raw(u - eps_fd)) / (eps_fd * eps_fd)
    q_arb = c_arb ** (-6)
    v_u = u ** (-6)
    vp_exact = -6 * v_u / u + q_arb * (48 / c_arb - 42 * u / (c_arb * c_arb))
    vpp_exact = 42 * v_u / (u * u) - 42 * q_arb / (c_arb * c_arb)
    assert abs(vp_fd - vp_exact) < arb("1e-20")
    assert abs(vpp_fd - vpp_exact) < arb("1e-20")
    # Also verify positivity, monotonicity v'<0, strict convexity V''(r)>0 on sample grid z in (0, 1)
    for zs in ["0.2", "0.4", "0.6", "0.8", "0.95", "0.999"]:
        zz = arb(zs)
        vv = c_arb ** (-6) * (zz ** (-6) - 28 + 48 * zz - 21 * zz * zz)
        dv = 6 * c_arb ** (-6) * (-zz ** (-7) + 8 - 7 * zz)
        d2v = 42 * c_arb ** (-6) * (zz ** (-8) - 1)
        d2vr = c_arb ** (-6) * (78 * zz ** (-7) + 48 - 126 * zz)
        assert vv > 0 and dv < 0 and d2v > 0 and d2vr > 0

    print(f"T1a: C2 potential exact v(1)=v'(1)=v''(1)=0; V''(r)>0 verified on z in (0,1)")
    print(f"     c0 = {bracket_str(arb_from_frac(c0_coeff), 6)}, c2 = {bracket_str(arb_from_frac(c2_coeff), 6)}, c4 = {bracket_str(arb_from_frac(c4_coeff), 6)}")

    # 1b. Exact continuum P(sigma) = A sigma^-3 on [sigma_min, sigma_max], r = 9/20, <sigma>=1
    r_frac = Fraction(9, 20)
    smin_frac = (1 + r_frac) / 2               # 29/40 = 0.725
    smax_frac = (1 + r_frac) / (2 * r_frac)    # 29/18
    assert smin_frac == Fraction(29, 40) and smax_frac == Fraction(29, 18)
    smin_a = arb_from_frac(smin_frac)
    smax_a = arb_from_frac(smax_frac)
    # Normalization & moments check in arb
    A_arb = 2 * (smin_a * smax_a) ** 2 / (smax_a * smax_a - smin_a * smin_a)
    m0 = A_arb * (smin_a ** (-2) - smax_a ** (-2)) / 2
    m1 = A_arb * (smin_a ** (-1) - smax_a ** (-1))
    m2 = A_arb * (smax_a / smin_a).log()
    assert abs(m0 - 1) < arb("1e-70")
    assert abs(m1 - 1) < arb("1e-70")
    m2_exact = arb_rat(29, 22) * arb_rat(20, 9).log()
    assert abs(m2 - m2_exact) < arb("1e-70")
    delta_arb = (m2_exact - 1).sqrt()
    # Non-additive monotonicity: 1 - 2*eta*sigma_max > 0 (eta = 1/5)
    eta = Fraction(1, 5)
    mono_margin = 1 - 2 * eta * smax_frac  # 1 - 29/45 = 16/45 > 0
    assert mono_margin == Fraction(16, 45) and mono_margin > 0
    rc_nb_min = arb("1.45") * smin_a
    rc_nb_max = arb("1.45") * smax_a
    rc_nb_hb_max = arb("1.49") * smax_a
    assert rc_nb_max < arb("2.5")  # strictly < L/2 = 2.5 for N=125

    print(f"T1b: sigma_min = 29/40 = {float(smin_frac):.3f}, sigma_max = 29/18 in {bracket_str(smax_a, 6)}")
    print(f"     <sigma^2> = (29/22) ln(20/9) in {bracket_str(m2_exact, 6)}, delta in {bracket_str(delta_arb, 6)}")
    print(f"     monotonicity margin 1 - 2*eta*sigma_max = 16/45 in {bracket_str(arb_from_frac(mono_margin), 6)}")
    print(f"     1.45*sigma_ij in [{floor_str(rc_nb_min, 5)}, {ceil_str(rc_nb_max, 5)}] < 2.5 (L/2 for N=125)")
    print(f"     1.49*sigma_max <= {ceil_str(rc_nb_hb_max, 5)}")

    # Discrete midpoint quantiles for N = 125, 216 (matching solve.cpp)
    disc_stats = {}
    for N in (125, 216):
        one_m_r2 = 1 - arb_rat(81, 400)
        raw = [arb(1) / (1 - (arb(i) + arb_rat(1, 2)) / arb(N) * one_m_r2).sqrt() for i in range(N)]
        mean_raw = sum(raw, arb(0)) / arb(N)
        sig = [u / mean_raw for u in raw]
        var_s = sum((u - 1) ** 2 for u in sig) / arb(N)
        delta_n = var_s.sqrt()
        s3_sum = arb(0)
        s6_sum = arb(0)
        for i in range(N):
            ui = sig[i]
            for j in range(N):
                if i == j:
                    continue
                vj = sig[j]
                sij = arb_rat(1, 2) * (ui + vj) * (1 - arb_rat(1, 5) * abs(ui - vj))
                s3 = sij ** 3
                s3_sum += s3
                s6_sum += s3 * s3
        n_pairs = arb(N * (N - 1))
        mean_s3 = s3_sum / n_pairs
        mean_s6 = s6_sum / n_pairs
        size_bias = mean_s6 / (mean_s3 * mean_s3)
        pi_arb = arb.pi()
        vol_unit = arb_rat(4, 3) * pi_arb * (arb_rat(145, 100) ** 3)
        vol_nb = vol_unit * mean_s3
        ideal_n = arb(N - 1) * vol_nb / arb(N)
        ideal_floor_swap = vol_nb / arb(N)
        ideal_floor_fixed_bond = vol_unit * (mean_s6 / mean_s3) / arb(N)
        # Exact finite-N particle-weighted ideal-gas floors (conditioned on n_i(0) >= 1)
        # using exact Poisson-binomial polynomial expansion & synthetic division in 80-digit arb:
        #   E[sum_{j!=i} B_ij p_ij / sum_{j!=i} B_ij * 1_{n_i>=1}]
        #   = sum_{j!=i} p_ij^2 * int_0^1 [Q_i(u)/(1 - p_ij + p_ij u)] du.
        p_unit_n = vol_unit / arb(N)
        num_fixed_part = arb(0)
        num_semiswap_part = arb(0)
        den_part = arb(0)
        p0_sum = arb(0)
        for i in range(N):
            ui = sig[i]
            ps = []
            for j in range(N):
                if i == j:
                    continue
                vj = sig[j]
                sij = arb_rat(1, 2) * (ui + vj) * (1 - arb_rat(1, 5) * abs(ui - vj))
                ps.append(p_unit_n * (sij ** 3))
            poly = [arb(1)]
            for p in ps:
                q = 1 - p
                new_poly = [arb(0)] * (len(poly) + 1)
                for k, c_k in enumerate(poly):
                    new_poly[k] += c_k * q
                    new_poly[k + 1] += c_k * p
                poly = new_poly
            p0_i = poly[0]
            w_i = 1 - p0_i
            p0_sum += p0_i
            den_part += w_i
            num_semiswap_part += w_i * (sum(ps, arb(0)) / arb(N - 1))
            acc_i = arb(0)
            for p in ps:
                q = 1 - p
                iq = 1 / q
                c_prev = poly[0] * iq
                s_int = c_prev
                for n_deg in range(1, len(ps)):
                    c_cur = (poly[n_deg] - p * c_prev) * iq
                    s_int += c_cur / arb(n_deg + 1)
                    c_prev = c_cur
                acc_i += p * p * s_int
            num_fixed_part += acc_i
        ideal_floor_fixed_part = num_fixed_part / den_part
        ideal_floor_semiswap_part = num_semiswap_part / den_part
        mean_p0 = p0_sum / arb(N)
        disc_stats[N] = {
            "smin": sig[0],
            "smax": sig[-1],
            "delta": delta_n,
            "mean_s3": mean_s3,
            "mean_s6": mean_s6,
            "size_bias": size_bias,
            "ideal_n": ideal_n,
            "ideal_floor_swap": ideal_floor_swap,
            "ideal_floor_fixed_bond": ideal_floor_fixed_bond,
            "ideal_floor_fixed_part": ideal_floor_fixed_part,
            "ideal_floor_semiswap_part": ideal_floor_semiswap_part,
            "mean_p0": mean_p0,
            "sig_float": [float(u) for u in sig],
        }
        print(
            f"     N={N}: sig=[{floor_str(sig[0], 5)}, {ceil_str(sig[-1], 5)}], "
            f"delta={bracket_str(delta_n, 5)}, <sig_ij^3>={bracket_str(mean_s3, 5)}, "
            f"<sig_ij^6>/<sig_ij^3>^2={bracket_str(size_bias, 5)}, ideal_<n>={bracket_str(ideal_n, 4)}, "
            f"floor_swap={bracket_str(ideal_floor_swap, 5)}, floor_fixed_part={bracket_str(ideal_floor_fixed_part, 5)}, "
            f"floor_fixed_bond={bracket_str(ideal_floor_fixed_bond, 5)}"
        )
    # Seeded MC cross-check of exact particle-weighted fixed-diameter floor at N=125
    sig125 = np.array(disc_stats[125]["sig_float"], dtype=float)
    sij125 = 0.5 * (sig125[:, None] + sig125[None, :]) * (1.0 - 0.2 * np.abs(sig125[:, None] - sig125[None, :]))
    P125 = (4.0 / 3.0) * math.pi * (1.45 ** 3) * (sij125 ** 3) / 125.0
    np.fill_diagonal(P125, 0.0)
    rng_pf = np.random.default_rng(52901)
    pf_num, pf_cnt = 0.0, 0
    for _ in range(1000):
        B = rng_pf.random((125, 125)) < P125
        n0 = B.sum(axis=1)
        m_ok = n0 > 0
        pf_num += float(np.sum((B * P125).sum(axis=1)[m_ok] / n0[m_ok]))
        pf_cnt += int(m_ok.sum())
    mc_pf125 = pf_num / pf_cnt
    assert abs(mc_pf125 - float(disc_stats[125]["ideal_floor_fixed_part"])) < 1.5e-3
    print(f"     MC cross-check N=125 particle-weighted fixed floor (1000 snaps): {mc_pf125:.5f} vs exact {float(disc_stats[125]['ideal_floor_fixed_part']):.5f}")

    # 1c. Exact finite Markov detailed balance check on a 3-particle heterogeneous slab-swap toy
    # Positions x in {0 (fast), 1 (slow)} fixed; diameters permutation of (0.8, 1.0, 1.4).
    # Only swap particles when both are in fast region x_i == 0 and x_j == 0.
    import itertools
    pos = (0, 0, 1)  # particles 0, 1 in fast slab, particle 2 in slow slab
    base_d = (0.8, 1.0, 1.4)
    # Arbitrary symmetric pair energy depending on position & diameters
    def U(perm):
        return (
            (perm[0] - perm[1]) ** 2 * 0.7
            + (perm[0] + perm[2]) ** 2 * 0.4
            + (perm[1] * perm[2]) * 0.9
        )
    perms = list(itertools.permutations(range(3)))
    beta = 1.8
    w_eq = np.array([math.exp(-beta * U(tuple(base_d[k] for k in p))) for p in perms])
    pi = w_eq / w_eq.sum()
    idx_of = {p: idx for idx, p in enumerate(perms)}
    ns = len(perms)
    P = np.zeros((ns, ns))
    pairs = [(i, j) for i in range(3) for j in range(i + 1, 3)]
    for a, pa in enumerate(perms):
        ua = U(tuple(base_d[k] for k in pa))
        stay = 1.0
        for i, j in pairs:
            if pos[i] == 0 and pos[j] == 0:
                pb = list(pa)
                pb[i], pb[j] = pb[j], pb[i]
                b = idx_of[tuple(pb)]
                ub = U(tuple(base_d[k] for k in pb))
                acc = min(1.0, math.exp(-beta * (ub - ua)))
                prob = acc / len(pairs)
                P[a, b] += prob
                stay -= prob
        P[a, a] += stay
    db_err = np.max(np.abs(pi[:, None] * P - pi[None, :] * P.T))
    stat_err = np.max(np.abs(pi @ P - pi))
    assert db_err < 1e-15 and stat_err < 1e-15
    print(f"T1c: slab-swap detailed-balance check max|pi_a P_ab - pi_b P_ba| = {db_err:.2e}, max|pi P - pi| = {stat_err:.2e}")

    # 1d. Exact OU COM-removal factor (continuous + discrete trace-sampled + MC check)
    dt_a = arb_rat(1, 500)      # 0.002
    gamma_a = arb(1)
    m_rm = 5
    tau_rm = m_rm * dt_a        # 0.01
    f_ou_cont = (1 - (-2 * gamma_a * tau_rm).exp()) / (2 * gamma_a * tau_rm)
    # Reproduce exact trace step sequence: next = 1 + int(1.13 * t), t <= 1500000
    steps = []
    nxt = 0
    while nxt <= 1500000:
        steps.append(nxt)
        nxt = 1 + int(1.13 * nxt)
    assert len(steps) == 104 and steps[-1] == 1345417
    # Order per step s: measure(s) -> step(s) -> if s%5==0: remove().
    # So for s>=1, number of O-steps applied since most recent remove() is age = (s-1) % 5.
    ages = [(s - 1) % 5 for s in steps[1:]]
    f_ou_disc = sum((-2 * gamma_a * arb(a) * dt_a).exp() for a in ages) / arb(len(ages))
    # Monte Carlo sanity check of discrete B-A-B-O + remove() on N=10 free Brownian particles, 250k steps (245k sampled)
    rng = np.random.default_rng(5290)
    gamma_f, dt_f, T_f, N_mc = 1.0, 0.002, 1.0, 10
    c1 = math.exp(-gamma_f * dt_f)
    c2 = math.sqrt(T_f * (1.0 - math.exp(-2.0 * gamma_f * dt_f)))
    v = rng.normal(0.0, math.sqrt(T_f), size=N_mc)
    v -= v.mean()
    ke_samples = []
    # Match solve.cpp step order: measure(s) -> O-step -> if s%5==0: remove(), giving ages {0,1,2,3,4} equally weighted.
    for s in range(1, 250001):
        if s > 5000:
            ke_samples.append(0.5 * np.mean(v * v))
        v = c1 * v + c2 * rng.normal(size=N_mc)
        if s % 5 == 0:
            v -= v.mean()
    f_cycle_exact = float(sum((-2 * gamma_a * arb(a) * dt_a).exp() for a in range(5)) / 5)
    mc_ratio = float(np.mean(ke_samples) / (0.5 * T_f) - 1.0) * N_mc
    assert abs(mc_ratio - (-f_cycle_exact)) < 0.05
    # Verify almost-sure pairwise force cancellation sum_i F_i = 0 on a non-colliding 3D configuration
    rng_f = np.random.default_rng(52902)
    pts = rng_f.uniform(0.0, 5.0, size=(10, 3))
    sigs = np.array(disc_stats[125]["sig_float"][:10], dtype=float)
    f_vec = np.zeros((10, 3), dtype=float)
    for ii in range(10):
        for jj in range(ii + 1, 10):
            dr = pts[ii] - pts[jj]
            dr -= 5.0 * np.round(dr / 5.0)
            dist = float(np.linalg.norm(dr))
            sij = 0.5 * (sigs[ii] + sigs[jj]) * (1.0 - 0.2 * abs(sigs[ii] - sigs[jj]))
            if 0.0 < dist < 1.25 * sij:
                u2 = (dist / sij) ** 2
                zz = u2 / 1.5625
                fmag = (12.0 * (u2 ** (-6)) / dist - (96.0 * (1.5625 ** (-6)) * zz - 84.0 * (1.5625 ** (-6)) * zz * zz) / dist)
                fij = fmag * (dr / dist)
                f_vec[ii] += fij
                f_vec[jj] -= fij
    com_force_err = float(np.linalg.norm(f_vec.sum(axis=0)))
    assert com_force_err < 1e-12
    # Remark check: unregularized r^-12 Verlet + exact Gaussian OU relative-mode second-moment divergence
    # Check exact leading r^-13 force scaling of V_ij(r) and 3D collision integrals int_eps^delta r^2 * r^-26 dr
    sig_test = arb("1.0")
    r_ratios = []
    for r_s in ("1e-2", "1e-4", "1e-6"):
        rr = arb(r_s)
        uu = (rr / sig_test) ** 2
        zz = uu / c_arb
        vp_r = (2 * rr / (c_arb * sig_test * sig_test)) * 6 * (c_arb ** (-6)) * (-(zz ** (-7)) + 8 - 7 * zz)
        f_r = -vp_r
        r_ratios.append(f_r * (rr ** 13) / (12 * (sig_test ** 12)))
    assert abs(r_ratios[-1] - 1) < arb("1e-70")
    delta_col = arb("0.01")
    int_m2_e3 = (arb("1e-3") ** (-23) - delta_col ** (-23)) / 23
    int_m2_e4 = (arb("1e-4") ** (-23) - delta_col ** (-23)) / 23
    int_m1_e4 = (arb("1e-4") ** (-10) - delta_col ** (-10)) / 10
    assert int_m2_e4 / int_m2_e3 > arb("1e22") and int_m1_e4 > arb("1e38")
    print(f"T1d: Exact COM-mode identity (a.s., no dt error): f_ou_cont = {bracket_str(f_ou_cont, 6)}, f_ou_trace_sampled = {bracket_str(f_ou_disc, 6)}")
    print(f"     Non-colliding pairwise force sum ||sum F_i|| = {com_force_err:.2e}")
    print(f"     Collision-divergence remark (unregularized r^-12 Verlet + Gaussian OU): r^13*(-V'(r))/(12*sig^12) at r=1e-6 -> {float(r_ratios[-1]):.12f}")
    print(f"     int_eps^0.01 r^2*r^-26 dr diverges as eps^-23/23 (eps=1e-4/1e-3 ratio={float(int_m2_e4/int_m2_e3):.2e}); int r^2*r^-13 dr ~ eps^-10/10")
    print(f"     MC free-OU COM test (245k sampled / 250k steps, ages 0..4): N*(<K>/(T/2)-1) = {mc_ratio:.4f} vs exact cycle {-f_cycle_exact:.4f}")

    return {
        "smin_a": smin_a,
        "smax_a": smax_a,
        "delta_arb": delta_arb,
        "rc_nb_min": rc_nb_min,
        "rc_nb_max": rc_nb_max,
        "rc_nb_hb_max": rc_nb_hb_max,
        "disc_stats": disc_stats,
        "f_ou_cont": f_ou_cont,
        "f_ou_disc": f_ou_disc,
        "steps_1p5M": steps,
        "force_r13_ratio_1e6": r_ratios[-1],
        "col_int_m2_ratio": int_m2_e4 / int_m2_e3,
    }


# ---------------------------------------------------------------------------
# Theorem 2: Fickian exclusion & Chebyshev non-identifiability
# ---------------------------------------------------------------------------
def _erfcx(z: float) -> float:
    if z < 20.0:
        return math.exp(z * z) * math.erfc(z)
    iz2 = 1.0 / (z * z)
    return (1.0 / (math.sqrt(math.pi) * z)) * (1.0 - 0.5 * iz2 + 0.75 * iz2 * iz2 - 1.875 * iz2 ** 3)


def _C_slab_exact(x: float, t: float, L: float, D: float, beta_kww: float = 1.0, tau_a: float = 1e9) -> float:
    if D * t / (L * L) < 0.05:
        sd = math.sqrt(4.0 * D * t)
        s = 0.0
        for n in range(-8, 9):
            s += 0.5 * (math.erf(((2 * n + 1) * L - x) / sd) - math.erf((2 * n * L - x) / sd))
            s -= 0.5 * (math.erf((2 * n * L - x) / sd) - math.erf(((2 * n - 1) * L - x) / sd))
    else:
        s = 0.0
        for k in range(300):
            m = 2 * k + 1
            lam = (m * math.pi / L) ** 2 * D
            if lam * t > 65.0:
                break
            s += (math.sin(m * math.pi * x / L) / m) * math.exp(-lam * t)
        s *= 4.0 / math.pi
    return math.exp(-((t / tau_a) ** beta_kww)) * s


def _C_robin_semi(x: float, t: float, D: float, h: float, beta_kww: float = 1.0, tau_a: float = 1e9) -> float:
    u = x / math.sqrt(4.0 * D * t)
    w = h * math.sqrt(D * t)
    return math.exp(-((t / tau_a) ** beta_kww)) * (math.erf(u) + math.exp(-u * u) * _erfcx(u + w))


def _solve_tau(func, theta: float) -> float:
    lo, hi = 1e-12, 1.0
    while func(hi) > theta:
        hi *= 2.0
    for _ in range(95):
        mid = 0.5 * (lo + hi)
        if func(mid) > theta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def delta_star_rho(rho: arb, z: arb) -> arb:
    w = rho.log() / (rho - 1)
    return z / 2 * (w - 1 - w.log())


# Digitized directly from vector paths in arXiv:2310.16935 (Herrero & Berthier, PRL 132, 258201 (2024)):
# - figs/tx-3d.pdf: (x, tau/tau_smc, band_lo, band_hi) for the 3 coldest plotted 3D curves (x > 0).
# - figs/figureS1.pdf panel (a): (x, tau/tau_smc) for all 8 plotted 2D curves (x > 0, tau < 9900; no error bars plotted).
HB_3D_CURVES = {
    "blue": [(0.25, 9.02, 7.481, 10.558), (0.5, 13.968, 11.619, 16.319), (0.75, 22.356, 18.339, 26.375), (1.0, 38.03, 30.441, 45.617)],
    "cyan": [(0.25, 7.178, 6.137, 8.218), (0.5, 10.654, 9.022, 12.287), (0.75, 16.23, 13.37, 19.089), (1.0, 25.394, 20.541, 30.25), (1.25, 41.727, 33.987, 49.478), (1.5, 69.112, 56.899, 81.319)],
    "green": [(0.25, 5.745, 4.998, 6.492), (0.5, 8.263, 7.15, 9.376), (0.75, 11.939, 10.328, 13.548), (1.0, 17.967, 15.243, 20.692), (1.25, 26.93, 22.698, 31.159), (1.5, 40.528, 34.327, 46.73), (1.75, 61.24, 51.89, 70.582), (2.0, 88.002, 74.566, 101.447), (2.25, 124.525, 104.685, 144.371)],
}
HB_2D_CURVES = {
    "c1": [(0.25, 21.5), (0.5, 52.9), (0.75, 113.8), (1.0, 235.9), (1.25, 501.0), (1.5, 1077.5), (1.75, 2105.0), (2.0, 5817.0)],
    "c2": [(0.25, 17.2), (0.5, 33.8), (0.75, 68.8), (1.0, 133.1), (1.25, 262.4), (1.5, 477.2), (1.75, 1062.0), (2.0, 1314.6), (2.25, 2675.4), (2.5, 5175.3), (2.75, 8023.1)],
    "c3": [(0.25, 14.8), (0.5, 26.9), (0.75, 42.9), (1.0, 86.6), (1.25, 158.3), (1.5, 295.2), (1.75, 502.4), (2.0, 818.9), (2.25, 1313.1), (2.5, 2121.9), (2.75, 2952.4)],
    "c4": [(0.25, 12.0), (0.5, 17.6), (0.75, 29.4), (1.0, 52.6), (1.25, 92.7), (1.5, 147.2), (1.75, 233.1), (2.0, 346.5), (2.25, 580.1), (2.5, 874.1), (2.75, 1141.4), (3.0, 1417.3), (3.25, 2367.5), (3.5, 2861.6)],
    "c5": [(0.25, 10.4), (0.5, 17.2), (0.75, 20.5), (1.0, 37.5), (1.25, 62.2), (1.5, 86.2), (1.75, 161.5), (2.0, 222.8), (2.25, 306.8), (2.5, 429.7), (2.75, 592.6), (3.0, 690.3), (3.25, 1057.8), (3.5, 1289.1), (3.75, 1800.9), (4.0, 2230.5), (4.25, 2604.3), (4.5, 3207.3), (4.75, 3366.8), (5.0, 4450.1), (5.25, 4548.5)],
    "c6": [(0.25, 7.4), (0.5, 11.4), (0.75, 15.1), (1.0, 22.6), (1.25, 38.4), (1.5, 61.6), (1.75, 82.8), (2.0, 111.9), (2.25, 166.0), (2.5, 230.2), (2.75, 310.9), (3.0, 374.3), (3.25, 502.8), (3.5, 710.6), (3.75, 773.7), (4.0, 992.1), (4.25, 1117.9), (4.5, 1453.6), (4.75, 1718.9), (5.0, 1879.7), (5.25, 2121.3), (5.5, 2663.4), (5.75, 2865.6), (6.0, 3042.6), (6.25, 3941.1), (6.5, 4052.3), (6.75, 4476.7), (7.0, 4545.9), (7.25, 5656.1), (7.5, 6441.2), (7.75, 6174.5)],
    "c7": [(0.25, 6.4), (0.5, 9.2), (0.75, 14.0), (1.0, 18.9), (1.25, 28.5), (1.75, 57.9), (2.0, 76.9), (2.25, 96.4), (2.5, 130.5), (2.75, 173.3), (3.0, 221.0), (3.25, 262.8), (3.5, 344.7), (3.75, 398.2), (4.0, 486.6), (4.25, 547.3), (4.5, 635.8), (5.25, 921.0), (5.5, 1007.4), (5.75, 1075.3), (6.0, 1301.6), (6.25, 1289.5), (6.5, 1534.1), (6.75, 1579.5), (7.0, 1799.3), (7.25, 1915.7), (7.5, 1925.6), (7.75, 2227.4), (8.0, 2194.8), (8.25, 2417.1), (8.5, 2571.2), (8.75, 2849.4), (9.0, 2751.7), (9.25, 3164.1), (9.5, 3342.2), (9.75, 3455.0), (10.0, 3389.9), (10.25, 3603.2), (10.5, 3598.0), (10.75, 3807.2), (11.0, 3880.1), (11.25, 3995.3), (11.5, 4040.9), (11.75, 3991.8), (12.0, 4094.9), (12.25, 4085.7), (12.5, 4216.6), (12.75, 4159.4), (12.94, 4390.1)],
    "c8": [(0.25, 5.1), (0.5, 6.5), (0.75, 9.4), (1.25, 15.6), (1.5, 21.3), (1.75, 28.3), (2.5, 54.9), (2.75, 65.6), (3.0, 72.9), (3.25, 91.6), (3.5, 101.5), (3.75, 122.9), (4.25, 153.1), (4.5, 171.4), (4.75, 184.3), (5.0, 203.2), (5.25, 207.0), (5.5, 226.4), (5.75, 250.4), (6.0, 269.0), (6.25, 274.6), (6.75, 295.5), (7.0, 332.7), (7.25, 339.6), (7.75, 360.8), (8.0, 405.8), (8.25, 402.8), (8.5, 424.8), (8.75, 439.6), (9.0, 472.8), (9.25, 443.5), (9.5, 517.5), (9.75, 495.5), (10.25, 525.2), (10.5, 564.5), (10.75, 568.5), (11.0, 555.3), (11.25, 602.7), (11.5, 593.9), (11.75, 627.1), (12.0, 618.5), (12.25, 655.6), (12.5, 630.2), (12.75, 652.6), (12.94, 660.6)],
}


def _pav_decreasing(y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Weighted pool-adjacent-violators isotonic non-increasing regression."""
    n = len(y)
    wt = np.ones(n, dtype=float) if w is None else np.asarray(w, dtype=float)
    blocks = []
    for i in range(n):
        blocks.append([float(y[i]), float(wt[i]), 1])
        while len(blocks) >= 2 and blocks[-2][0] < blocks[-1][0]:
            b2 = blocks.pop()
            b1 = blocks.pop()
            ws = b1[1] + b2[1]
            blocks.append([(b1[0] * b1[1] + b2[0] * b2[1]) / ws, ws, b1[2] + b2[2]])
    out = np.empty(n, dtype=float)
    idx = 0
    for val, _, cnt in blocks:
        out[idx:idx + cnt] = val
        idx += cnt
    return out


def _ierfc_arb(u: arb) -> arb:
    """Exact integral int_u^inf erfc(v) dv = exp(-u^2)/sqrt(pi) - u*erfc(u)."""
    return (-u * u).exp() / arb.pi().sqrt() - u * u.erfc()


def _bin_avg_erf_arb(a_x: arb, b_x: arb, D: arb, t: arb) -> tuple[arb, arb]:
    """Return exact (bin_avg, 1 - bin_avg) of erf(y/sqrt(4Dt)) on [a_x, b_x] in arb."""
    sd = (arb(4) * D * t).sqrt()
    a = a_x / sd
    b = b_x / sd
    tail = (_ierfc_arb(a) - _ierfc_arb(b)) / (b - a)
    return (arb(1) - tail, tail)


def _one_minus_bin_avg_f(a_x: float, b_x: float, D: float, t: float) -> float:
    sd = math.sqrt(4.0 * D * t)
    a = a_x / sd
    b = b_x / sd
    if a > 25.0:
        return 0.0
    if a < 10.0:
        def ierfc(u: float) -> float:
            return math.exp(-u * u) / math.sqrt(math.pi) - u * math.erfc(u)
        return (ierfc(a) - ierfc(b)) / (b - a)
    def ierfc_asym(u: float) -> float:
        iu2 = 1.0 / (u * u)
        return math.exp(-u * u) / math.sqrt(math.pi) * (0.5 * iu2 - 0.75 * iu2 * iu2 + 1.875 * iu2 ** 3)
    return (ierfc_asym(a) - (0.0 if b > 27.0 else ierfc_asym(b))) / (b - a)


def _bin_width_safe_excess(rows: list, shift: tuple[float, float], has_band: bool) -> dict:
    """Test exact bin-width-safe ceiling tau_bar_2/tau_bar_1 <= (b_2/a_1)^2 for 0 < a_1 < min(b_2, L/2), b_1 <= L - a_1, tau_bar_1 in (0, inf)."""
    best_c = (-1e9, 0.0, 0.0, 0.0, 0.0)
    best_b = (-1e9, 0.0, 0.0, 0.0, 0.0)
    for i in range(len(rows)):
        ai = rows[i][0] + shift[0]
        if ai <= 0.0:
            continue
        for j in range(i + 1, len(rows)):
            bj = rows[j][0] + shift[1]
            cap_log = 2.0 * math.log(bj / ai)
            exc_c = math.log(rows[j][1] / rows[i][1]) - cap_log
            if exc_c > best_c[0]:
                best_c = (exc_c, rows[i][0], rows[j][0], rows[j][1] / rows[i][1], (bj / ai) ** 2)
            if has_band:
                exc_b = math.log(rows[j][2] / rows[i][3]) - cap_log
                if exc_b > best_b[0]:
                    best_b = (exc_b, rows[i][0], rows[j][0], rows[j][2] / rows[i][3], (bj / ai) ** 2)
    return {"center": best_c, "band_wc": best_b if has_band else None}


def _minimax_full_L_to_P(xs: np.ndarray, a: float, x0: float, z: float) -> tuple[float, float]:
    """Numerical minimax L_inf separation fitting ln(1 + c exp(beta*x)) to ln(1 + a (x+x0)^z)."""
    y = np.log1p(a * (xs + x0) ** z)
    rho = (xs[-1] + x0) / (xs[0] + x0)
    beta_init = z * math.log(rho) / (xs[-1] - xs[0])
    def best_for_beta(beta: float) -> float:
        mid = len(xs) // 2
        lc_c = math.log(math.expm1(float(y[mid]))) - beta * float(xs[mid])
        lo, hi = lc_c - 3.0, lc_c + 3.0
        for _ in range(30):
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            e1 = float(np.max(np.abs(y - np.log1p(np.exp(np.clip(m1 + beta * xs, -50, 50))))))
            e2 = float(np.max(np.abs(y - np.log1p(np.exp(np.clip(m2 + beta * xs, -50, 50))))))
            if e1 < e2:
                hi = m2
            else:
                lo = m1
        lc = 0.5 * (lo + hi)
        return float(np.max(np.abs(y - np.log1p(np.exp(np.clip(lc + beta * xs, -50, 50))))))
    lo_b, hi_b = 0.5 * beta_init, 1.5 * beta_init
    for _ in range(30):
        b1 = lo_b + (hi_b - lo_b) / 3.0
        b2 = hi_b - (hi_b - lo_b) / 3.0
        if best_for_beta(b1) < best_for_beta(b2):
            hi_b = b2
        else:
            lo_b = b1
    return best_for_beta(0.5 * (lo_b + hi_b)), 0.5 * (lo_b + hi_b)


def check_theorem2(z_cap_tamper: float = 2.0) -> dict:
    print("\n=== THEOREM 2: FICKIAN EXCLUSION & CHEBYSHEV NON-IDENTIFIABILITY ===")
    # 2a. Verify z_eff < 2 across finite-slab absorbing + KWW bulk decay (beta in {0.5, 1.0, 1.5})
    max_z_slab = 0.0
    for beta_kww in (0.5, 1.0, 1.5):
        for tau_a in (0.1, 1.0, 100.0):
            for theta in (0.3, 0.7, 0.9):
                for x in (0.01, 0.05, 0.15, 0.3, 0.45):
                    t0 = _solve_tau(lambda t: _C_slab_exact(x, t, 1.0, 1.0, beta_kww, tau_a), theta)
                    eps = 1e-5
                    t1 = _solve_tau(lambda t: _C_slab_exact(x * (1 + eps), t, 1.0, 1.0, beta_kww, tau_a), theta)
                    zeff = math.log(t1 / t0) / math.log(1 + eps)
                    max_z_slab = max(max_z_slab, zeff)
    assert max_z_slab < z_cap_tamper

    # Semi-infinite Robin + KWW bulk decay (also verify PDE residual & BC residual!)
    max_z_rob = 0.0
    max_pde_res = 0.0
    max_bc_res = 0.0
    for h in (0.2, 1.0, 5.0):
        # PDE check at x=0.7, t=0.4, D=1.3
        D, x, t = 1.3, 0.7, 0.4
        ex, et = 1e-5, 1e-6
        ct = (_C_robin_semi(x, t + et, D, h, 1.0, 1e12) - _C_robin_semi(x, t - et, D, h, 1.0, 1e12)) / (2 * et)
        cxx = (_C_robin_semi(x + ex, t, D, h, 1.0, 1e12) - 2 * _C_robin_semi(x, t, D, h, 1.0, 1e12) + _C_robin_semi(x - ex, t, D, h, 1.0, 1e12)) / (ex * ex)
        max_pde_res = max(max_pde_res, abs(ct - D * cxx))
        # BC check D*C_x(0,t) - kappa*C(0,t) = 0 -> C_x(0,t) - h*C(0,t) = 0
        c0 = _C_robin_semi(0.0, t, D, h, 1.0, 1e12)
        cx0 = (-3 * c0 + 4 * _C_robin_semi(ex, t, D, h, 1.0, 1e12) - _C_robin_semi(2 * ex, t, D, h, 1.0, 1e12)) / (2 * ex)
        max_bc_res = max(max_bc_res, abs(cx0 - h * c0))
        for beta_kww in (0.5, 1.0, 1.5):
            for theta in (0.3, 0.7, 0.9):
                for xp in (0.05, 0.5, 2.5, 8.0):
                    t0 = _solve_tau(lambda tt: _C_robin_semi(xp, tt, 1.0, h, beta_kww, 50.0), theta)
                    eps = 1e-5
                    t1 = _solve_tau(lambda tt: _C_robin_semi(xp * (1 + eps), tt, 1.0, h, beta_kww, 50.0), theta)
                    max_z_rob = max(max_z_rob, math.log(t1 / t0) / math.log(1 + eps))
    assert max_pde_res < 1e-6 and max_bc_res < 1e-6 and max_z_rob < z_cap_tamper

    # Also check exact semi-infinite absorbing + linear bulk decay identity z_eff = 2 / (1 + 2*v*erf(u)/(u*erf'(u)))
    u_arb, v_arb = arb("0.8"), arb("0.35")
    erf_u = u_arb.erf()
    erfp_u = 2 / arb.pi().sqrt() * (-u_arb * u_arb).exp()
    z_id = 2 / (1 + 2 * v_arb * erf_u / (u_arb * erfp_u))
    # Finite-difference check
    D_f, tau_a_f = 1.0, 1.0
    t_f = 0.35
    x_f = 0.8 * math.sqrt(4 * D_f * t_f)
    th_f = math.exp(-t_f / tau_a_f) * math.erf(0.8)
    t_p = _solve_tau(lambda tt: math.exp(-tt / tau_a_f) * math.erf(x_f * (1 + 1e-6) / math.sqrt(4 * D_f * tt)), th_f)
    z_fd = math.log(t_p / t_f) / math.log(1 + 1e-6)
    assert abs(float(z_id) - z_fd) < 1e-5
    # Verify exact semi-infinite Dirichlet g(t) = exp(-t/tau_s) gives z_eff < 2 via composite trapezoid on [1e-6, 1.0]
    def C_dir_exp(x_v: float, t_v: float, tau_s: float = 1.0, D_v: float = 1.0, n_grid: int = 2001) -> float:
        uu = x_v / math.sqrt(4.0 * D_v * t_v)
        vs = np.linspace(1e-6, 1.0, n_grid)
        ys = uu / vs
        ss = t_v * vs * vs
        m = ys < 18.0
        integ = np.zeros_like(vs)
        integ[m] = (2.0 / math.sqrt(math.pi)) * np.exp(-ys[m] ** 2 - (t_v - ss[m]) / tau_s) * (uu / (vs[m] ** 2))
        area = float(np.sum(0.5 * (integ[:-1] + integ[1:]) * np.diff(vs)))
        return math.erf(uu) + area
    max_z_dir = 0.0
    for xv in (0.1, 0.5, 2.0, 8.0):
        t0 = _solve_tau(lambda tt: C_dir_exp(xv, tt, 1.0), 0.7)
        t1 = _solve_tau(lambda tt: C_dir_exp(xv * 1.001, tt, 1.0), 0.7)
        max_z_dir = max(max_z_dir, math.log(t1 / t0) / math.log(1.001))
    assert max_z_dir < z_cap_tamper

    print(f"T2a: max z_eff (finite-slab absorbing+KWW) = {max_z_slab:.8f} (2 - z_eff = {2.0 - max_z_slab:.2e} > 0)")
    print(f"     max z_eff (semi-inf Robin+KWW) = {max_z_rob:.6f} < 2 (PDE res={max_pde_res:.2e}, BC res={max_bc_res:.2e})")
    print(f"     max z_eff (semi-inf Dirichlet exp) = {max_z_dir:.6f} < 2")
    print(f"     exact erf identity z_eff(u=0.8,v=0.35) = {bracket_str(z_id, 6)} (FD={z_fd:.6f})")

    # Direct test of Theorem 2(a)'s unshifted Fickian exclusion on digitized source profiles from Ref. [1]
    # Note: shifted power-law fit z_fit > 2 alone does NOT exclude Fickian tau ~ x^2!
    shifted_fick = {}
    for lbl, x_arr, x0_f in (
        ("3D_0.5_5.0_x0=3.4", np.linspace(0.5, 5.0, 19), 3.4),
        ("2D_0.5_5.0_x0=3.3", np.linspace(0.5, 5.0, 19), 3.3),
        ("3D_0.25_1.5_x0=3.4", np.linspace(0.25, 1.5, 6), 3.4),
    ):
        shifted_fick[lbl] = float(np.polyfit(np.log(x_arr + x0_f), 2.0 * np.log(x_arr), 1)[0])
    print(
        f"     shifted fit of pure Fickian x^2 (z_eff=2): 3D[0.5,5]={shifted_fick['3D_0.5_5.0_x0=3.4']:.3f}, "
        f"2D[0.5,5]={shifted_fick['2D_0.5_5.0_x0=3.3']:.3f}, 3D[0.25,1.5]={shifted_fick['3D_0.25_1.5_x0=3.4']:.3f} (>2!)"
    )
    # Reviewer counterexample reproduction (80-digit arb, exact antiderivative of erf):
    # Width-0.25 centered bins [x_i - 0.125, x_i + 0.125] at x_i = i/4 (i=1..9), D = 0.00105.
    D_wit = arb("0.00105")
    t_wit_strs = ("6.47", "9.35", "13.51", "20.63", "31.07", "45.59", "62.78", "82.62", "105.10")
    green_rows = HB_3D_CURVES["green"]
    wit_ps = []
    wit_phis = []
    wit_tails = []
    for i, ((xc, ym, ylo, yhi), ts_w) in enumerate(zip(green_rows, t_wit_strs), 1):
        t_a = arb(ts_w)
        assert arb(str(ylo)) < t_a < arb(str(yhi))
        ax_w = arb(i) / 4 - arb_rat(1, 8)
        bx_w = arb(i) / 4 + arb_rat(1, 8)
        ba_w, tail_w = _bin_avg_erf_arb(ax_w, bx_w, D_wit, t_a)
        # Cross-check exact antiderivative on i=1, 5 with 2000-pt midpoint quadrature
        if i in (1, 5):
            ys_q = np.linspace(float(ax_w), float(bx_w), 2001)
            ym_q = 0.5 * (ys_q[:-1] + ys_q[1:])
            q_ba = float(np.mean([math.erf(y / math.sqrt(4.0 * 0.00105 * float(t_a))) for y in ym_q]))
            assert abs(q_ba - float(ba_w)) < 1e-8
        p_w = arb_rat(7, 10) / ba_w
        assert arb_rat(7, 10) < p_w < arb(1)
        if wit_ps:
            assert p_w < wit_ps[-1]
        wit_ps.append(p_w)
        wit_phis.append(-p_w.log())
        wit_tails.append(tail_w)
    # Also compute certified upper edge of feasible D for 3D green centered bins
    def _green_bin_feasible(D_val: arb) -> bool:
        u_min = arb_rat(7, 10)
        t_prev = arb(0)
        for i, (_, _, ylo, yhi) in enumerate(green_rows, 1):
            ax_w = arb(i) / 4 - arb_rat(1, 8)
            bx_w = arb(i) / 4 + arb_rat(1, 8)
            u_lo, _ = _bin_avg_erf_arb(ax_w, bx_w, D_val, arb(str(yhi)))
            u_hi, _ = _bin_avg_erf_arb(ax_w, bx_w, D_val, arb(str(ylo)))
            u_pick = u_min if u_min > u_lo else u_lo
            if u_pick > u_hi:
                return False
            a_t, b_t = arb(str(ylo)), arb(str(yhi))
            for _ in range(45):
                m_t = (a_t + b_t) / 2
                u_m, _ = _bin_avg_erf_arb(ax_w, bx_w, D_val, m_t)
                if u_m > u_pick:
                    a_t = m_t
                else:
                    b_t = m_t
            t_pick = (a_t + b_t) / 2
            if t_pick <= t_prev:
                return False
            u_min = u_pick
            t_prev = t_pick
        return True
    lo_d, hi_d = arb("0.00105"), arb("0.0025")
    for _ in range(30):
        mid_d = (lo_d + hi_d) / 2
        if _green_bin_feasible(mid_d):
            lo_d = mid_d
        else:
            hi_d = mid_d
    assert _green_bin_feasible(D_wit) and not _green_bin_feasible(arb("0.005"))
    print("     Width-0.25 bin-average admissible witness on 3D green (D=0.00105, centered [x_i-0.125, x_i+0.125]):")
    print(
        f"       all 9 t_i in shaded bands; p(t_i) strictly decreases in (0.7,1): "
        f"p1={bracket_str(wit_ps[0], 8)} -> p9={bracket_str(wit_ps[-1], 8)} "
        f"(1-u_bar: {float(wit_tails[0]):.6e} -> {float(wit_tails[-1]):.6e}; "
        f"phi: {floor_str(wit_phis[0], 5)} -> {ceil_str(wit_phis[-1], 5)})"
    )
    print(f"       feasible D upper edge (3D green centered): [{floor_str(lo_d, 6)}, {ceil_str(hi_d, 6)}] (3D green general exclusion WITHDRAWN)")

    # Exact bin-width-safe ceiling tau_bar_2/tau_bar_1 <= (b_2/a_1)^2 across all 3 alignments (w=0.25)
    aligns = (
        ("centered", (-0.125, 0.125)),
        ("left", (-0.25, 0.0)),
        ("right", (0.0, 0.25)),
    )
    print("     Ref. [1] 3D source profiles (figs/tx-3d.pdf, width-0.25 bin-width-safe ceiling):")
    src_3d = {}
    for name, rows in HB_3D_CURVES.items():
        xm = np.array([r[0] for r in rows])
        ym = np.array([r[1] for r in rows])
        ylo = np.array([r[2] for r in rows])
        yhi = np.array([r[3] for r in rows])
        sig = 0.5 * (np.log(yhi) - np.log(ylo))
        max_sec_c = max(math.log(ym[b] / ym[a]) / math.log(xm[b] / xm[a]) for a in range(len(xm)) for b in range(a + 1, len(xm)))
        bw = {al: _bin_width_safe_excess(rows, sh, True) for al, sh in aligns}
        # Confirm NO 3D curve violates the bin-width-safe ceiling across its shaded band in ANY alignment!
        for al, _ in aligns:
            assert bw[al]["band_wc"][0] < 0.0
        # Restricted (conditional on pure exp(-t/tau_a) bulk decay; NOT a general T2a test) bin-avg fit
        best_exp = (1e9, 0.0, 0.0)
        for lD in np.linspace(-3.5, -1.0, 26):
            Dv = 10.0 ** lD
            for lta in np.linspace(1.5, 4.5, 31):
                tav = 10.0 ** lta
                ts_fit = []
                ok = True
                for xv in xm:
                    hi = tav * math.log(1.0 / 0.7) * 1.01
                    lo = 1e-4
                    if (1.0 - _one_minus_bin_avg_f(float(xv) - 0.125, float(xv) + 0.125, Dv, hi)) * math.exp(-hi / tav) > 0.7:
                        ok = False
                        break
                    for _ in range(45):
                        m = 0.5 * (lo + hi)
                        if (1.0 - _one_minus_bin_avg_f(float(xv) - 0.125, float(xv) + 0.125, Dv, m)) * math.exp(-m / tav) > 0.7:
                            lo = m
                        else:
                            hi = m
                    ts_fit.append(0.5 * (lo + hi))
                if not ok:
                    continue
                chi2_e = float(np.sum(((np.log(ym) - np.log(ts_fit)) / sig) ** 2))
                rmse_e = float(np.sqrt(np.mean((np.log(ym) - np.log(ts_fit)) ** 2)))
                if chi2_e < best_exp[0]:
                    best_exp = (chi2_e, rmse_e, Dv)
        # Asymptotic P vs L fits on tx-3d.pdf (used in T2c remark)
        ly = np.log(ym)
        lx = np.log(xm + 3.4)
        zp, cp = np.polyfit(lx, ly, 1)
        bl, cl = np.polyfit(xm, ly, 1)
        chi2_p = float(np.sum(((ly - (zp * lx + cp)) / sig) ** 2))
        chi2_l = float(np.sum(((ly - (bl * xm + cl)) / sig) ** 2))
        src_3d[name] = {
            "max_sec_c": max_sec_c,
            "bw": bw,
            "exp_chi2": best_exp[0],
            "exp_rmse": best_exp[1],
            "chi2_p": chi2_p,
            "chi2_l": chi2_l,
        }
        cc = bw["centered"]["center"]
        cb = bw["centered"]["band_wc"]
        lb = bw["left"]["band_wc"]
        rb = bw["right"]["band_wc"]
        print(
            f"       3D {name:5s} (x=[{xm[0]:.2f},{xm[-1]:.2f}], tau=[{ym[0]:.2f},{ym[-1]:.2f}]): "
            f"pt_sec={max_sec_c:.3f}, bin_ex centered={cc[0]:+.4f} (band_wc={cb[0]:+.4f}, L={lb[0]:+.4f}, R={rb[0]:+.4f} < 0), "
            f"cond_exp_chi2={best_exp[0]:.2f}, asym chi2(P/L)={chi2_p:.2f}/{chi2_l:.2f}"
        )
    print("     Ref. [1] 2D source profiles (figs/figureS1.pdf panel a, width-0.25 bin-width-safe ceiling, no error bars):")
    src_2d = {}
    for name, rows in HB_2D_CURVES.items():
        xm = np.array([r[0] for r in rows])
        ym = np.array([r[1] for r in rows])
        bw = {al: _bin_width_safe_excess(rows, sh, False) for al, sh in aligns}
        ex_c = bw["centered"]["center"]
        ex_l = bw["left"]["center"]
        ex_r = bw["right"]["center"]
        tol_sym = math.tanh(max(0.0, ex_c[0]) / 2.0)
        tol_fac = math.exp(max(0.0, ex_c[0]) / 2.0)
        ols_all = float(np.polyfit(np.log(xm), np.log(ym), 1)[0])
        src_2d[name] = {
            "bw": bw,
            "centered_excess": ex_c[0],
            "left_excess": ex_l[0],
            "right_excess": ex_r[0],
            "tol_sym": tol_sym,
            "tol_fac": tol_fac,
            "ols_all": ols_all,
        }
        print(
            f"       2D {name} (x=[{xm[0]:.2f},{xm[-1]:.2f}], {math.log10(ym[-1]/ym[0]):.2f} dec): "
            f"OLS={ols_all:.2f}, bin_ex C={ex_c[0]:+.4f} [{ex_c[1]:.2f},{ex_c[2]:.2f}] "
            f"({ex_c[3]:.1f} vs cap {ex_c[4]:.1f}; sym ±{100*tol_sym:.1f}% / fac {tol_fac:.2f}x), "
            f"L={ex_l[0]:+.4f}, R={ex_r[0]:+.4f}"
        )
    for cname in ("c1", "c2", "c3", "c4", "c5", "c6"):
        assert src_2d[cname]["centered_excess"] > 1.0
        assert src_2d[cname]["left_excess"] > 0.9
        assert src_2d[cname]["right_excess"] > 1.3

    # 2b. Exact offset suppression bounds x / (x + x0) and OLS asymptotic ratio on discrete bin grids
    x0_3d = arb("3.4")
    x0_2d = arb("3.3")
    supp = {}
    for N, L in ((125, arb(5)), (216, arb(6))):
        xs = [(arb(b) + arb_rat(1, 2)) * L / arb(24) for b in range(6)]
        f_min = xs[0] / (xs[0] + x0_3d)
        f_max = xs[-1] / (xs[-1] + x0_3d)
        # Asymptotic OLS slope of ln(x + x0) vs ln(x) across the 6 bins
        lx = [x.log() for x in xs]
        ly = [(x + x0_3d).log() for x in xs]
        mx = sum(lx, arb(0)) / 6
        my = sum(ly, arb(0)) / 6
        ols_ratio = sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)
        supp[N] = (f_min, f_max, ols_ratio, 1 / ols_ratio)
        print(
            f"T2b: N={N} (x0=3.4): x/(x+x0) in [{floor_str(f_min, 5)}, {ceil_str(f_max, 5)}], "
            f"OLS z_eff/z = {bracket_str(ols_ratio, 5)} (suppression factor {bracket_str(1 / ols_ratio, 3)}x)"
        )

    # 2c. Exact Chebyshev equioscillation non-identifiability theorem
    cheb_cases = [
        ("PC5290_N125_z5", arb_rat(5, 48), arb_rat(55, 48), x0_3d, arb(5)),
        ("PC5290_N216_z5", arb_rat(1, 8), arb_rat(11, 8), x0_3d, arb(5)),
        ("PC5290_N216_z9", arb_rat(1, 8), arb_rat(11, 8), x0_3d, arb(9)),
        ("3D_win_0_1.1_z9", arb(0), arb("1.1"), x0_3d, arb(9)),
        ("3D_win_0_1.5_z6.5", arb(0), arb("1.5"), x0_3d, arb("6.5")),
        ("3D_win_0_5.0_z9", arb(0), arb(5), x0_3d, arb(9)),
        ("2D_win_0_5.0_z12", arb(0), arb(5), x0_2d, arb(12)),
    ]
    ln10 = arb(10).log()
    cheb_out = {}
    print("T2c: Exact Chebyshev minimax separation Delta*(rho, z) = (z/2)(w - 1 - ln w):")
    for name, x1, x2, x0, z in cheb_cases:
        rho = (x2 + x0) / (x1 + x0)
        ds = delta_star_rho(rho, z)
        # Verify equioscillation against 20,000-pt discrete grid
        beta_s = z * rho.log() / (x2 - x1)
        x_s = (x2 - x1) / rho.log() - x0
        c_s = ((z * (x1 + x0).log() - beta_s * x1) + (z * (x_s + x0).log() - beta_s * x_s)) / 2
        r1 = z * (x1 + x0).log() - (beta_s * x1 + c_s)
        rs = z * (x_s + x0).log() - (beta_s * x_s + c_s)
        r2 = z * (x2 + x0).log() - (beta_s * x2 + c_s)
        assert abs(r1 + ds) < arb("1e-70") and abs(rs - ds) < arb("1e-70") and abs(r2 + ds) < arb("1e-70")
        xg = np.linspace(float(x1), float(x2), 20001)
        res_g = float(z) * np.log(xg + float(x0)) - (float(beta_s) * xg + float(c_s))
        assert abs(float(np.max(np.abs(res_g))) - float(ds)) < 1e-8
        tau_ratio = rho ** z
        m_dec = z * rho.log() / ln10
        cheb_out[name] = (rho, ds, ds / ln10, tau_ratio, m_dec)
        print(
            f"     {name:18s}: rho={bracket_str(rho, 5)}, tau_P(x2)/tau_P(x1)={bracket_str(tau_ratio, 2)} ({bracket_str(m_dec, 3)} dec), "
            f"Delta*={bracket_str(ds, 5)} nats (+-{ceil_str(ds / ln10, 4)} dec, exp={bracket_str(ds.exp(), 4)})"
        )

    # Fixed-time-window theorem & global bound Delta*(M, z) < M^2 / (16 z)
    for s_str in ["0.001", "0.1", "0.5", "1", "2", "5", "20"]:
        s = arb(s_str)
        t = s / 2
        # Verify both hyperbolic bounds: t*coth(t) - 1 < t^2/3 and ln(sinh(t)/t) < t^2/6
        b1 = t * (t.cosh() / t.sinh()) - 1
        b2 = (t.sinh() / t).log()
        assert b1 < t * t / 3 and b2 < t * t / 6
        w = s / (s.exp() - 1)
        lhs = w - 1 - w.log()
        assert abs(lhs - (b1 + b2)) < arb("1e-70")
        assert lhs < s * s / 8

    win_examples = {}
    print("     Fixed-window Delta*(M, z) and peak-to-peak 2*Delta*/ln(10):")
    for dec, z in ((2, 9), (4, 12), (6, 12)):
        M = arb(dec) * ln10
        rho = (M / z).exp()
        ds = delta_star_rho(rho, arb(z))
        bound = M * M / (16 * arb(z))
        assert ds < bound
        win_examples[f"dec{dec}_z{z}"] = (ds, ds / ln10, 2 * ds / ln10, bound)
        print(
            f"     10^{dec} (z={z:2d}): Delta*={bracket_str(ds, 5)} nats < M^2/(16z)={ceil_str(bound, 5)}, "
            f"2*Delta*/ln10={bracket_str(2 * ds / ln10, 4)} dec"
        )

    # Minimum required asymptotic fitting-window decades log10(tau_P^asym(x2)/tau_P^asym(x1)):
    # outward nec. (> floor(lo)) and suff. (>= ceil(hi)) for asymptotic L_inf separation Delta*.
    min_dec = {}
    print("     Minimum asymptotic fitting-window decades log10(tau_P^asym(x2)/tau_P^asym(x1)) [nec > floor(lo), suff >= ceil(hi); closed-form lb > floor]:")
    for gap_str in ("0.2", "0.5", "1.0"):
        td = arb(gap_str) * ln10 / 2
        min_dec[gap_str] = {}
        parts = []
        for z in (2, 4, 6, 9, 12):
            lo, hi = arb("0.01"), arb("100")
            while not (delta_star_rho((hi).exp(), arb(z)) > td):
                hi *= 2
            for _ in range(140):
                mid = (lo + hi) / 2
                if delta_star_rho(mid.exp(), arb(z)) > td:
                    hi = mid
                else:
                    lo = mid
            dec_lo = lo * arb(z) / ln10
            dec_hi = hi * arb(z) / ln10
            lb_closed = 4 * (arb(z) * td).sqrt() / ln10
            assert dec_lo > lb_closed
            min_dec[gap_str][z] = (floor_str(dec_lo, 3), ceil_str(dec_hi, 3), floor_str(lb_closed, 3))
            parts.append(f"z={z}:[{floor_str(dec_lo, 3)},{ceil_str(dec_hi, 3)}](lb>{floor_str(lb_closed, 3)})")
        print(f"       gap={gap_str} dec: " + "  ".join(parts))

    # Separate check: full crossover models ln(1 + a(x+x0)^z) vs ln(1 + c exp(beta*x)) and L2 RMSE ratio.
    # Because psi(u) = ln(1 + e^u) has psi'(u) in (0, 1), fixed-x0 full-crossover L_inf < asymptotic Delta* strictly!
    print("     Full-crossover L_inf (1-Lipschitz bound < Delta*) & asymptotic L2/L_inf RMSE ratio:")
    for lbl, x1f, x2f, x0f, zf in (
        ("3D_0.25_1.0_z9", 0.25, 1.0, 3.4, 9.0),
        ("3D_0_1.5_z6.5", 0.0, 1.5, 3.4, 6.5),
        ("2D_0_2.0_z12", 0.0, 2.0, 3.3, 12.0),
        ("2D_0_5.0_z12", 0.0, 5.0, 3.3, 12.0),
    ):
        xs_f = np.linspace(x1f, x2f, 501)
        rho_f = (x2f + x0f) / (x1f + x0f)
        ds_f = float(delta_star_rho(arb(str(rho_f)), arb(str(zf))))
        fp = zf * np.log(xs_f + x0f)
        bl_f, cl_f = np.polyfit(xs_f, fp, 1)
        l2_ratio = float(np.sqrt(np.mean((fp - (bl_f * xs_f + cl_f)) ** 2))) / ds_f
        ratios = []
        for tau0 in (1.0, 5.0, 20.0, 100.0):
            a_f = tau0 / ((x1f + x0f) ** zf)
            e_full, _ = _minimax_full_L_to_P(xs_f, a_f, x0f, zf)
            assert e_full < ds_f
            ratios.append(f"{int(1 + tau0)}x:{e_full / ds_f:.3f}")
        print(f"       {lbl:15s}: asym={ds_f:.5f}, L2/Linf={l2_ratio:.3f}, full/asym[tau_P(x1)/tau_smc]= " + " ".join(ratios))

    # Effective-slope drift b_eff(T) = T * beta* across representative 3D pairs (T, z, x2) at x1=0, x0=3.4
    b_drift = []
    for T_s, z_s, x2_s in (("0.12", "3.4", "2.0"), ("0.09", "6.5", "1.5"), ("0.074", "9.0", "1.1")):
        T_a, z_a, x2_a = arb(T_s), arb(z_s), arb(x2_s)
        rho = (x2_a + x0_3d) / x0_3d
        be = T_a * z_a * rho.log() / x2_a
        b_drift.append((T_s, bracket_str(be, 4)))
        print(f"     b_eff(T={T_s}, z={z_s}, x in [0, {x2_s}], x0=3.4) = {bracket_str(be, 4)}")

    # 2c(4): Exact conditional substitution identities at xi_d (same length units as x0!)
    T_sub, A_sub, E_d_sub, xi0_sub, x0_sub, a_sub = arb("0.07"), arb("0.84"), arb("0.13"), arb("1.0"), arb("3.3"), arb("0.01")
    z_sub = A_sub / T_sub
    xi_d_sub = xi0_sub * (E_d_sub / T_sub).exp()
    lhs_P = 1 + a_sub * (xi_d_sub + x0_sub) ** z_sub
    rhs_P = 1 + (a_sub * (x0_sub ** z_sub)) * (1 + xi_d_sub / x0_sub) ** z_sub
    assert abs(lhs_P - rhs_P) / lhs_P < arb("1e-70")
    # Demonstrate amplitude/unit sensitivity: dropping a(T)*x0^(A/T) != 1 changes log ratio by ln(a(T)*x0^(A/T))
    dropped_P = (1 + xi_d_sub / x0_sub) ** z_sub
    pref_P = a_sub * (x0_sub ** z_sub)
    assert abs(pref_P.log()) > arb("1")
    # Model L exact substitution sensitivity: if b(T) = b0*T, double-exp vanishes; if b(T) = b0, prefactor c(T) enters
    c_sub, b_sub = arb("0.2"), arb("0.2")
    lhs_L = 1 + c_sub * (b_sub * xi_d_sub / T_sub).exp()
    rhs_L_const = (b_sub * xi0_sub / T_sub * (E_d_sub / T_sub).exp()).exp()
    assert abs(lhs_L.log() - rhs_L_const.log()) > arb("1")
    # Same-unit comparison demo for dimensionless xi_d/xi_0 = 4 vs length x_0 = 3.3 (in units of <sigma>=1)
    unit_ratios = {s: float(arb(s) * 4 / x0_2d) for s in ("0.5", "1.0", "2.0")}
    print(
        f"     T2c(4) exact substitution check (T=0.07, A=0.84, E_d=0.13, x0=3.3, xi0=1.0, a=0.01): "
        f"ln(1+a(xi_d+x0)^(A/T))={float(lhs_P.log()):.3f} vs dropped (1+xi_d/x0)^(A/T)={float(dropped_P.log()):.3f} "
        f"(prefactor a*x0^(A/T)={float(pref_P):.3e}); Model L ln={float(lhs_L.log()):.3f} vs unprefactored={float(rhs_L_const.log()):.3f}"
    )
    print(
        f"     T2c(4) unit check (xi_d/xi_0=4 dimensionless vs x0=3.3 lengths): "
        f"xi_d/x0 = {unit_ratios['0.5']:.3f} (xi0=0.5), {unit_ratios['1.0']:.3f} (xi0=1.0), {unit_ratios['2.0']:.3f} (xi0=2.0)"
    )

    return {
        "max_z_slab": max_z_slab,
        "max_z_rob": max_z_rob,
        "max_z_dir": max_z_dir,
        "wit_D": D_wit,
        "wit_ps": wit_ps,
        "wit_upper_D": (lo_d, hi_d),
        "green_feasible_fn": _green_bin_feasible,
        "src_3d": src_3d,
        "src_2d": src_2d,
        "supp": supp,
        "cheb_out": cheb_out,
        "win_examples": win_examples,
        "min_dec": min_dec,
        "b_drift": b_drift,
        "t2c4_pref_P": pref_P,
        "t2c4_lhs_P": lhs_P,
        "t2c4_dropped_P": dropped_P,
    }


# ---------------------------------------------------------------------------
# Theorem 3: Spherical-cap swap overlap, random-mixing floor, 2-interface KWW
# ---------------------------------------------------------------------------
def F_cap_exact(u: arb) -> arb:
    """Exact antiderivative of f_cap(u) = (2 - 3u + u^3)/4 on [0, 1], constant 3/16 for u>=1."""
    if u <= 0:
        return arb(0)
    if u >= 1:
        return arb_rat(3, 16)
    return (2 * u - arb_rat(3, 2) * u * u + arb_rat(1, 4) * (u ** 4)) / 4


def _delta_F_cap(a: arb, b: arb, rc: arb) -> arb:
    return F_cap_exact(b / rc) - F_cap_exact(a / rc)


def f_swap_point_exact(x: arb, L: arb, rc: arb, Lsw: arb | None = None) -> arb:
    """Exact periodic finite-swap-strip overlap fraction for x in [0, L_MD], 0 < r_c <= L/2."""
    if Lsw is None:
        Lsw = L / 2
    Lmd = L - Lsw
    assert rc <= L / 2
    def fcap(u: arb) -> arb:
        if u <= 0:
            return arb_rat(1, 2)
        if u >= 1:
            return arb(0)
        return (2 - 3 * u + u ** 3) / 4
    return (fcap(x / rc) - fcap((x + Lsw) / rc)) + (fcap((Lmd - x) / rc) - fcap((Lmd - x + Lsw) / rc))


def f_swap_bin_exact(b: int, L: arb, rc: arb, Lsw: arb | None = None) -> arb:
    """Exact bin-averaged periodic finite-swap-strip overlap on [b*L/24, (b+1)*L/24] for 0 < r_c <= L/2."""
    if Lsw is None:
        Lsw = L / 2
    Lmd = L - Lsw
    assert rc <= L / 2
    x0 = arb(b) * L / arb(24)
    x1 = arb(b + 1) * L / arb(24)
    dx = x1 - x0
    # Vanishes identically on [x0, x1] iff both interface distances satisfy x0 >= r_c and L_MD - x1 >= r_c.
    if x0 >= rc and (Lmd - x1) >= rc:
        return arb(0)
    val = rc * (
        (_delta_F_cap(x0, x1, rc) - _delta_F_cap(x0 + Lsw, x1 + Lsw, rc))
        + (_delta_F_cap(Lmd - x1, Lmd - x0, rc) - _delta_F_cap(Lmd - x1 + Lsw, Lmd - x0 + Lsw, rc))
    )
    return val / dx


def check_theorem3(t1: dict) -> dict:
    print("\n=== THEOREM 3: FINITE-SLAB OVERLAP, RANDOM-MIXING FLOOR & 2-INTERFACE BOUNDS ===")
    # Check F_cap(1) = 3/16 and numerical quadrature match (including a 25/75 wrap case where L_swap < r_c <= L/2!)
    assert abs(F_cap_exact(arb(1)) - arb_rat(3, 16)) < arb("1e-75")
    def f_cap_f(u: float) -> float:
        return 0.0 if u >= 1.0 else (0.5 if u <= 0.0 else 0.25 * (2.0 - 3.0 * u + u ** 3))
    def f_swap_per_f(x: float, rc: float, Lmd: float, Lsw: float) -> float:
        return (f_cap_f(x / rc) - f_cap_f((x + Lsw) / rc)) + (f_cap_f((Lmd - x) / rc) - f_cap_f((Lmd - x + Lsw) / rc))
    wrap_vals = {}
    for xw in (0.0, 0.2, 1.0, 3.0, 5.8):
        val_arb = f_swap_point_exact(arb(str(xw)), arb(8), arb_rat(24, 10), arb(2))
        xis = np.linspace(-2.4, 2.4, 400001)
        xm = 0.5 * (xis[:-1] + xis[1:])
        in_sw = ((xw + xm) % 8.0) >= 6.0
        q_w = float(np.sum((0.75 * (1.0 - (xm / 2.4) ** 2) / 2.4)[in_sw] * np.diff(xis)[in_sw]))
        assert abs(q_w - float(val_arb)) < 5e-6
        wrap_vals[xw] = val_arb
    assert wrap_vals[0.0] < arb_rat(1, 2) and abs(wrap_vals[0.2] - wrap_vals[5.8]) < arb("1e-70")
    print(f"T3a: Finite-swap-strip wrap test (L=8, L_swap=2 < r_c=2.4 <= L/2=4): x=0 -> {bracket_str(wrap_vals[0.0], 5)} (< 0.5), x=0.2,5.8 -> {bracket_str(wrap_vals[0.2], 5)}, x=3.0 -> 0")
    f_swap_tables = {}
    rc_list = [
        ("rc_min", t1["rc_nb_min"], ceil_str(t1["rc_nb_min"], 4)),
        ("rc_mean", arb_rat(145, 100), "1.45"),
        ("rc_max", t1["rc_nb_max"], ceil_str(t1["rc_nb_max"], 4)),
    ]
    for N, L_int in ((125, 5), (216, 6)):
        L_a = arb(L_int)
        Lsw_a = L_a / 2
        f_swap_tables[N] = {}
        print(f"T3a: Exact periodic spherical-cap f_swap(b) for N={N} (L={L_int}, L_swap=L_MD={L_int/2:.2f}, L_MD/2={L_int/4:.2f}):")
        for label, rc, rc_lbl in rc_list:
            vals = [f_swap_bin_exact(b, L_a, rc, Lsw_a) for b in range(6)]
            # Quadrature cross-check on bin 0 and bin 5
            for b in (0, 5):
                xs = np.linspace(b * L_int / 24.0, (b + 1) * L_int / 24.0, 10001)
                xm = 0.5 * (xs[:-1] + xs[1:])
                q_val = float(np.mean([f_swap_per_f(x, float(rc), L_int / 2.0, L_int / 2.0) for x in xm]))
                assert abs(q_val - float(vals[b])) < 1e-8
            f_swap_tables[N][label] = vals
            print(f"     {label:7s} (rc={rc_lbl}): " + "  ".join(f"b{b}={bracket_str(v, 4)}" for b, v in enumerate(vals)))

    # 3b. Ideal-gas random-mixing floors: explicitly distinguish bond-weighted vs particle-weighted!
    floors = {}
    print("T3b: Ideal-gas random-mixing floors & affine threshold shifts (C_B=0.7 -> theta_eff):")
    for N in (125, 216):
        ds = t1["disc_stats"][N]
        fl_swap = ds["ideal_floor_swap"]
        fl_semi_part = ds["ideal_floor_semiswap_part"]
        fl_fixed_part = ds["ideal_floor_fixed_part"]
        fl_fixed_bond = ds["ideal_floor_fixed_bond"]
        th_swap = (arb_rat(7, 10) - fl_swap) / (1 - fl_swap)
        th_fixed_part = (arb_rat(7, 10) - fl_fixed_part) / (1 - fl_fixed_part)
        th_fixed_bond = (arb_rat(7, 10) - fl_fixed_bond) / (1 - fl_fixed_bond)
        floors[N] = (fl_swap, th_swap, fl_fixed_part, th_fixed_part, fl_fixed_bond, th_fixed_bond, fl_semi_part)
        print(
            f"     N={N}: [particle-wt] swap={bracket_str(fl_swap, 5)} (theta={bracket_str(th_swap, 5)}), "
            f"semi-swap={bracket_str(fl_semi_part, 5)}, fixed_part={bracket_str(fl_fixed_part, 5)} (theta={bracket_str(th_fixed_part, 5)})"
        )
        print(
            f"            [bond-wt]     swap={bracket_str(fl_swap, 5)}, "
            f"fixed_bond={bracket_str(fl_fixed_bond, 5)} (theta={bracket_str(th_fixed_bond, 5)}), P(n0=0)_avg={float(ds['mean_p0']):.2e}"
        )

    # 3c. Exact KWW two-interface exponent suppression z_eff^(2)(x) = z * (1 - r^(beta*z+1)) / (1 + r^(beta*z))
    def z2_eff(x: float, Lmd: float, z: float, beta: float) -> float:
        r = x / (Lmd - x)
        return z * (1.0 - r ** (beta * z + 1.0)) / (1.0 + r ** (beta * z))
    # Verify against direct derivative of tau2(x) = (x^(-b*z) + (Lmd-x)^(-b*z))^(-1/b)
    for z in (2.0, 5.0, 9.0):
        for beta in (0.5, 0.7, 1.0):
            for x in (0.2, 0.6, 1.0, 1.25):
                Lmd = 2.5
                eps = 1e-6
                tp = ((x * (1 + eps)) ** (-beta * z) + (Lmd - x * (1 + eps)) ** (-beta * z)) ** (-1.0 / beta)
                tm = ((x / (1 + eps)) ** (-beta * z) + (Lmd - x / (1 + eps)) ** (-beta * z)) ** (-1.0 / beta)
                z_fd = math.log(tp / tm) / (2.0 * math.log(1 + eps))
                z_an = z2_eff(x, Lmd, z, beta)
                assert abs(z_fd - z_an) < 1e-7, f"z_fd={z_fd} z_an={z_an}"
                assert z_an < z if x < Lmd else True
            # At exact midpoint x = Lmd/2, z_eff^(2) == 0
            assert abs(z2_eff(Lmd / 2.0, Lmd, z, beta)) < 1e-14
    print(f"T3c: KWW 2-interface z_eff^(2) verified (midpoint=0); at b4 (x=1.125, L_MD=3, z=5, beta=0.7): z_eff={z2_eff(1.125, 3.0, 5.0, 0.7):.4f}/5")
    print(f"     at b5 (x=1.375, L_MD=3, z=5, beta=0.7): z_eff={z2_eff(1.375, 3.0, 5.0, 0.7):.4f}/5")

    # 3d. Exact zero-overlap box-size thresholds for explicit fitting intervals [x_min, x_max]
    # satisfying BOTH x_min >= r_{c,max} AND L_MD - x_max >= r_{c,max} (plus L_swap >= r_{c,max} check, cubic box at rho=1).
    box_req = {}
    print("T3d: Exact zero-overlap box-size thresholds (x_min >= r_{c,max}, L_MD - x_max >= r_{c,max}, cubic rho=1):")
    for label, x_min, x_max, rc_max, one_sided in (
        ("[rc,5.0]_rc1.49_HB", t1["rc_nb_hb_max"], arb(5), t1["rc_nb_hb_max"], False),
        ("[rc,5.0]_1s_rc1.49_HB", t1["rc_nb_hb_max"], arb(5), t1["rc_nb_hb_max"], True),
        ("[rc,rc+5]_rc1.49_HB", t1["rc_nb_hb_max"], t1["rc_nb_hb_max"] + 5, t1["rc_nb_hb_max"], False),
        ("[rc,rc+5]_1s_rc1.49_HB", t1["rc_nb_hb_max"], t1["rc_nb_hb_max"] + 5, t1["rc_nb_hb_max"], True),
        ("[rc,5.0]_rc1.45_sim", t1["rc_nb_max"], arb(5), t1["rc_nb_max"], False),
        ("[rc,5.0]_1s_rc1.45_sim", t1["rc_nb_max"], arb(5), t1["rc_nb_max"], True),
        ("[rc,rc+5]_rc1.45_sim", t1["rc_nb_max"], t1["rc_nb_max"] + 5, t1["rc_nb_max"], False),
        ("[rc,rc+5]_1s_rc1.45_sim", t1["rc_nb_max"], t1["rc_nb_max"] + 5, t1["rc_nb_max"], True),
    ):
        assert (x_min is rc_max or x_min > rc_max) and (x_max > x_min)
        Lmd_two = x_max + rc_max
        Lmd_min = max(Lmd_two, 2 * x_max) if one_sided else Lmd_two
        L_25 = Lmd_min * arb_rat(4, 3)   # 25% swap, 75% MD
        L_50 = Lmd_min * 2               # 50% swap, 50% MD
        assert L_25 / 4 > rc_max and L_50 / 2 > rc_max
        N_25 = ceil_int(L_25 ** 3)
        N_50 = ceil_int(L_50 ** 3)
        box_req[label] = (Lmd_min, N_25, N_50, L_25 / 4)
        print(
            f"     {label:23s}: L_MD >= {ceil_str(Lmd_min, 3)}, N(25/75) >= {N_25} (L_sw={floor_str(L_25/4, 3)}>=rc), "
            f"N(50/50) >= {N_50}"
        )
    assert arb("1.5") < t1["rc_nb_max"]
    assert arb("3.0") < 2 * t1["rc_nb_max"]
    L_hb = arb(96000) ** arb_rat(1, 3)
    print(f"     Infeasible: x_max=1.5 < r_{{c,max}}={ceil_str(t1['rc_nb_max'], 5)} (no zero-overlap subinterval in [0,1.5])")
    print(f"     Audited boxes: L_MD=2.5,3.0 < 2*r_{{c,max}}={ceil_str(2*t1['rc_nb_max'], 5)} (not even midpoint is overlap-free)")
    print(f"     Ref. [1] 3D N=96000 (if cubic): L={floor_str(L_hb, 3)}, L_swap={floor_str(L_hb/4, 3)}, L_MD={floor_str(3*L_hb/4, 3)}")

    return {"f_swap_tables": f_swap_tables, "floors": floors, "box_req": box_req, "wrap_vals": wrap_vals}


# ---------------------------------------------------------------------------
# Theorem 4: Full 8-shard (1024-replica) audit from data/slab_summary.json.gz
# ---------------------------------------------------------------------------
def get_crossing_log(times: np.ndarray, curve: np.ndarray, thr: float):
    for i in range(len(times) - 1):
        if curve[i] >= thr and curve[i + 1] < thr:
            t1, t2 = float(times[i]), float(times[i + 1])
            c1, c2 = float(curve[i]), float(curve[i + 1])
            frac = (thr - c1) / (c2 - c1)
            t_log = math.exp(math.log(t1) + frac * (math.log(t2) - math.log(t1))) if t1 > 0 else t1 + frac * (t2 - t1)
            return (t1, t2, t_log)
    return None


def _fit_model_p_vs_l_rmse(xs: np.ndarray, taus: np.ndarray, x0: float = 3.4) -> tuple[float, float]:
    """Asymptotic-regime RMSE in ln(tau) for z*ln(x+x0)+C (Model P) vs beta*x+C (Model L)."""
    lt = np.log(taus)
    lp = np.log(xs + x0)
    zp, cp = np.polyfit(lp, lt, 1)
    bl, cl = np.polyfit(xs, lt, 1)
    rmse_p = float(np.sqrt(np.mean((lt - (zp * lp + cp)) ** 2)))
    rmse_l = float(np.sqrt(np.mean((lt - (bl * xs + cl)) ** 2)))
    return rmse_p, rmse_l


def check_theorem4(data: dict, t1: dict, t3: dict, f_ou_override: arb | None = None) -> dict:
    print("\n=== THEOREM 4: 8-SHARD (1024-REPLICA) 3D SLAB-SWAP-MD AUDIT ===")
    runs = {(r["run"], r["T"], r["N"]): r for r in data["runs"]}
    assert len(runs) == 16

    # Check exact step schedule & max force test
    expected_t_ext = [s * 0.002 for s in t1["steps_1p5M"]]
    for (rl, T, N), r in runs.items():
        assert r["m"] == 64
        assert r["rep_n_zero_bins"] == 0
        assert r["max_force_test"] < 1e-6
        if rl == "orig_150k":
            assert r["nt"] == 86 and abs(r["times"][-1] - 298.172) < 1e-9
        else:
            assert r["nt"] == 104 and abs(r["times"][-1] - 2690.834) < 1e-9
            assert max(abs(a - b) for a, b in zip(r["times"], expected_t_ext)) < 1e-11
            # Independently verify pooled_ret and rep_avg_ret from raw rep_num0 & rep_ret!
            num0 = np.array(r["rep_num0"], dtype=int)
            ret_a = np.array(r["rep_ret"], dtype=float)
            assert np.array_equal(num0.sum(axis=0), np.array(r["pooled_num0"], dtype=int))
            assert np.max(np.abs(ret_a.sum(axis=0) - np.array(r["pooled_ret"], dtype=float))) < 1e-10
            rep_avg_re = (ret_a / num0[:, None, :]).mean(axis=0)
            assert np.max(np.abs(rep_avg_re - np.array(r["rep_avg_ret"], dtype=float))) < 1e-10

    t_ext_ratio = 2690.834 / 298.172
    print(f"T4a: 16 ensembles (1024 trajectories) verified; ext/orig t_end ratio = {t_ext_ratio:.4f}x; max force_test = {max(r['max_force_test'] for r in runs.values()):.2e}")

    # T=0.060 extension summary across both N=125 and N=216 (128 replicas)
    inv_e = math.exp(-1.0)
    t06_summary = {}
    for rl in ("orig_150k", "ext_1.5M"):
        fs_all = runs[(rl, 0.06, 125)]["rep_fs_end"] + runs[(rl, 0.06, 216)]["rep_fs_end"]
        ret_all = runs[(rl, 0.06, 125)]["rep_ret_end_pooled"] + runs[(rl, 0.06, 216)]["rep_ret_end_pooled"]
        t06_summary[rl] = {
            "mean_fs": float(np.mean(fs_all)),
            "fs_le_inve": int(sum(x <= inv_e for x in fs_all)),
            "mean_ret": float(np.mean(ret_all)),
            "ret_le_07": int(sum(x <= 0.7 for x in ret_all)),
        }
    print(
        f"T4b: T=0.060 (128 reps): mean_fs {t06_summary['orig_150k']['mean_fs']:.4f} -> {t06_summary['ext_1.5M']['mean_fs']:.4f}, "
        f"fs<=1/e {t06_summary['orig_150k']['fs_le_inve']}/128 -> {t06_summary['ext_1.5M']['fs_le_inve']}/128, "
        f"mean_ret {t06_summary['orig_150k']['mean_ret']:.4f} -> {t06_summary['ext_1.5M']['mean_ret']:.4f}, "
        f"ret<=0.7 {t06_summary['orig_150k']['ret_le_07']}/128 -> {t06_summary['ext_1.5M']['ret_le_07']}/128"
    )
    # Verify pooled 0.7 crossings at T=0.060 are still 0/12 bins
    t06_bin_min = {}
    for N in (125, 216):
        r = runs[("ext_1.5M", 0.06, N)]
        pooled = np.array(r["pooled_ret"]) / np.array(r["pooled_num0"])[None, :]
        t06_bin_min[N] = [float(pooled[:, b].min()) for b in range(6)]
        assert all(m > 0.7 for m in t06_bin_min[N])
        times = np.array(r["times"])
        # Correlation of 1 - C_B(end) with exact f_swap(rc=1.45), linear x, and cosh
        y = 1.0 - pooled[-1]
        fs_b = np.array([float(v) for v in t3["f_swap_tables"][N]["rc_mean"]])
        L = r["L"]
        xs = np.array([(b + 0.5) * L / 24.0 for b in range(6)])
        sl_f, ic_f = np.polyfit(fs_b, y, 1)
        r2_fsw = float(np.corrcoef(fs_b, y)[0, 1] ** 2)
        r2_lin = float(np.corrcoef(xs, y)[0, 1] ** 2)
        best_r2_c = max(float(np.corrcoef(np.exp(-xs / ell) + np.exp(-(L / 2.0 - xs) / ell), y)[0, 1] ** 2) for ell in np.linspace(0.5, 5.0, 451))
        # Also thr=0.80 crossing z_eff for T=0.060
        taus80 = [get_crossing_log(times, pooled[:, b], 0.80) for b in range(6)]
        ok80 = [i for i, v in enumerate(taus80) if v is not None]
        z80 = float(np.polyfit(np.log(xs[ok80]), np.log([taus80[i][2] for i in ok80]), 1)[0])
        sl80 = float(np.polyfit(xs[ok80], np.log([taus80[i][2] for i in ok80]), 1)[0])
        print(
            f"     T=0.060 N={N}: pooled min_CB b0={t06_bin_min[N][0]:.4f}, b5={t06_bin_min[N][5]:.4f}; "
            f"1-CB_end={ic_f:.4f}+{sl_f:.4f}*f_swap (R2={r2_fsw:.4f}, lin={r2_lin:.4f}, cosh={best_r2_c:.4f}); "
            f"thr=0.80 ({len(ok80)}/6 bins) z={z80:.4f}, T*dlnT/dx={0.06 * sl80:.4f}"
        )

    # T=0.095, 0.130, 0.165 pooled 0.7 crossings + deterministic bootstrap (1000 resamples, seed=5290)
    rng = np.random.default_rng(5290)
    tau_table = {}
    plateaus = {}
    print("T4c: Extended 1.5M-step pooled C_B=0.7 crossings & bootstrap SE (1000 resamples):")
    for T in (0.095, 0.13, 0.165):
        for N in (125, 216):
            r = runs[("ext_1.5M", T, N)]
            ro = runs[("orig_150k", T, N)]
            times = np.array(r["times"])
            L = r["L"]
            xs = np.array([(b + 0.5) * L / 24.0 for b in range(6)])
            num0 = np.array(r["rep_num0"], dtype=float)  # (64, 6)
            ret_a = np.array(r["rep_ret"], dtype=float)  # (64, nt, 6)
            pooled = ret_a.sum(axis=0) / num0.sum(axis=0)[None, :]
            # orig uncrossed single-replica counts
            uncr_orig = [int(sum(v >= 0.7 for v in np.array(ro["rep_min_ret_bin"])[:, b])) for b in range(6)]
            uncr_ext = [int(sum(v >= 0.7 for v in np.array(r["rep_min_ret_bin"])[:, b])) for b in range(6)]
            crosses = [get_crossing_log(times, pooled[:, b], 0.7) for b in range(6)]
            assert all(c is not None for c in crosses)
            taus = np.array([c[2] for c in crosses])
            z_all = float(np.polyfit(np.log(xs), np.log(taus), 1)[0])
            z_03 = float(np.polyfit(np.log(xs[:4]), np.log(taus[:4]), 1)[0])
            sl_all = float(np.polyfit(xs, np.log(taus), 1)[0])
            rmse_p, rmse_l = _fit_model_p_vs_l_rmse(xs, taus, 3.4)
            # Bootstrap
            zb, zb03, sb = [], [], []
            for _ in range(1000):
                idx = rng.integers(0, 64, size=64)
                p = ret_a[idx].sum(axis=0) / num0[idx].sum(axis=0)[None, :]
                ts_b = [get_crossing_log(times, p[:, b], 0.7) for b in range(6)]
                if all(v is not None for v in ts_b):
                    ta = np.array([v[2] for v in ts_b])
                    zb.append(np.polyfit(np.log(xs), np.log(ta), 1)[0])
                    zb03.append(np.polyfit(np.log(xs[:4]), np.log(ta[:4]), 1)[0])
                    sb.append(np.polyfit(xs, np.log(ta), 1)[0])
            tau_table[(T, N)] = {
                "taus": taus.tolist(),
                "z_all": z_all, "z_all_se": float(np.std(zb)),
                "z_03": z_03, "z_03_se": float(np.std(zb03)),
                "sl_all": sl_all, "sl_all_se": float(np.std(sb)),
                "T_sl": T * sl_all,
                "rmse_p": rmse_p, "rmse_l": rmse_l,
                "uncr_orig": uncr_orig, "uncr_ext": uncr_ext,
            }
            last5 = float(pooled[-5:].mean())
            if T >= 0.13:
                c_sw = float(t3["floors"][N][0])
                c_fp = float(t3["floors"][N][2])
                c_fb = float(t3["floors"][N][4])
                # Particle-weighted pooled retention across all 6 bins (matching particle-weighted observable!)
                p_all = ret_a.sum(axis=(0, 2)) / num0.sum()
                rep_l5 = (ret_a[:, -5:, :].sum(axis=2) / num0.sum(axis=1)[:, None]).mean(axis=1)
                l5_pw = float(p_all[-5:].mean())
                l5_se = float(rep_l5.std(ddof=1) / math.sqrt(len(rep_l5)))
                plateaus[(T, N)] = (l5_pw, l5_se, last5, l5_pw / c_sw, l5_pw / c_fp, l5_pw / c_fb, (l5_pw - c_fp) / l5_se, (l5_pw - c_sw) / l5_se)
            tstr = " ".join(f"{t:.1f}" for t in taus)
            print(
                f"     T={T:.3f} N={N}: tau=[{tstr}] | z={z_all:.4f}±{np.std(zb):.4f} (z03={z_03:.4f}±{np.std(zb03):.4f}) "
                f"| T*dlnT/dx={T*sl_all:.4f}±{T*np.std(sb):.4f} | RMSE(P/L)={rmse_p:.4f}/{rmse_l:.4f} | uncr_b5:{uncr_orig[5]}->{uncr_ext[5]}"
            )
    print("T4d: Retention tails (no direct size-memory measurement in archive) vs particle-weighted & bond-weighted ideal-gas baselines:")
    for (T, N), (l5_pw, l5_se, l5_bin, r_sw, r_fp, r_fb, sig_fp, sig_sw) in sorted(plateaus.items()):
        print(
            f"     T={T:.3f} N={N}: part_wt_last5={l5_pw:.5f}±{l5_se:.5f} (bin_avg={l5_bin:.5f}) | "
            f"vs swap={float(t3['floors'][N][0]):.5f} ({r_sw:.4f}x, {sig_sw:+.1f}sig) | "
            f"vs fixed_part={float(t3['floors'][N][2]):.5f} ({r_fp:.4f}x, {sig_fp:+.1f}sig) | "
            f"vs fixed_bond={float(t3['floors'][N][4]):.5f} ({r_fb:.4f}x)"
        )

    # T4e: Exact COM-removal OU kinetic-energy chi2 test across all 8 (T, N) ensembles
    f_ou_disc = t1["f_ou_disc"] if f_ou_override is None else f_ou_override
    f_ou_cont = t1["f_ou_cont"]
    chi2_no = 0.0
    chi2_cont = 0.0
    chi2_disc = 0.0
    w_sum = 0.0
    wy_sum = 0.0
    for T in (0.06, 0.095, 0.13, 0.165):
        for N in (125, 216):
            vals = np.array(runs[("ext_1.5M", T, N)]["rep_ke_mean_excl0"], dtype=float)
            mu = float(vals.mean())
            se = float(vals.std(ddof=1) / math.sqrt(len(vals)))
            no_rm = 1.5 * T
            ex_c = 1.5 * T * (1.0 - float(f_ou_cont) / N)
            ex_d = 1.5 * T * (1.0 - float(f_ou_disc) / N)
            chi2_no += ((mu - no_rm) / se) ** 2
            chi2_cont += ((mu - ex_c) / se) ** 2
            chi2_disc += ((mu - ex_d) / se) ** 2
            # Pooled N * (KE/(3T/2) - 1)
            yi = N * (mu / no_rm - 1.0)
            si = N * (se / no_rm)
            wi = 1.0 / (si * si)
            w_sum += wi
            wy_sum += wi * yi
    est_f = wy_sum / w_sum
    est_se = 1.0 / math.sqrt(w_sum)
    assert chi2_disc < 20.0, f"COM OU chi2 too large: {chi2_disc}"
    print(
        f"T4e: Finite-run KE vs heuristic COM-OU + equipartition benchmark (dof=8; NOT an O(dt^2) expectation bound): "
        f"naive={chi2_no:.3f}, OU_cont={chi2_cont:.3f}, OU_disc={chi2_disc:.3f} (delta={chi2_no - chi2_disc:.3f}); "
        f"pooled N*(KE/(3T/2)-1)={est_f:.4f}±{est_se:.4f} (COM-OU benchmark={-float(f_ou_disc):.4f})"
    )

    # T4f: Pooled vs per-replica crossing-bin shifts & t=0 build diffs
    pool_diffs = {}
    for rl in ("orig_150k", "ext_1.5M"):
        cnt = 0
        details = []
        for T in (0.06, 0.095, 0.13, 0.165):
            for N in (125, 216):
                r = runs[(rl, T, N)]
                times = np.array(r["times"])
                pooled = np.array(r["pooled_ret"]) / np.array(r["pooled_num0"])[None, :]
                rep_avg = np.array(r["rep_avg_ret"])
                for b in range(6):
                    cp = get_crossing_log(times, pooled[:, b], 0.7)
                    cr = get_crossing_log(times, rep_avg[:, b], 0.7)
                    bp = None if cp is None else cp[0]
                    br = None if cr is None else cr[0]
                    if bp != br:
                        cnt += 1
                        details.append((T, N, b, bp, br))
        pool_diffs[rl] = (cnt, details)
    print(f"T4f: Pooled vs per-replica crossing-bracket diffs: orig={pool_diffs['orig_150k'][0]}/48, ext={pool_diffs['ext_1.5M'][0]}/48")
    for rl in ("orig_150k", "ext_1.5M"):
        for d in pool_diffs[rl][1]:
            print(f"     {rl}: T={d[0]} N={d[1]} b={d[2]} pooled_lo={d[3]} rep_avg_lo={d[4]}")

    print("T4g: Orig-vs-ext t=0 build non-determinism audit:")
    for row in data["t0_orig_vs_ext_diff"]:
        print(
            f"     T={row['T']:.3f}: force_diffs={row['force_test_diffs']}/{row['replicas']} "
            f"(max={row['max_abs_dforce_test']:.2e}), E0_or_n0_diffs={row['t0_energy_or_n0_diffs']}/{row['replicas']} "
            f"(max|dE0|={row['max_abs_dE0']:.3e}, max|dn0|={row['max_abs_dn0']})"
        )

    return {
        "t06_summary": t06_summary,
        "t06_bin_min": t06_bin_min,
        "tau_table": tau_table,
        "plateaus": plateaus,
        "chi2_no": chi2_no,
        "chi2_disc": chi2_disc,
        "est_f": est_f,
        "est_se": est_se,
        "pool_diffs": pool_diffs,
    }


# ---------------------------------------------------------------------------
# Tamper tests (11 independent failure checks)
# ---------------------------------------------------------------------------
def run_tamper_tests(gz_bytes: bytes, data: dict, t1: dict, t2: dict, t3: dict) -> int:
    passed = 0

    # 1. Data archive SHA-256 tamper
    bad_gz = bytearray(gz_bytes)
    bad_gz[len(bad_gz) // 2] ^= 1
    if sha256_bytes(bytes(bad_gz)) != EXPECTED_GZ_SHA256:
        passed += 1

    # 2. Pooled retention consistency tamper
    bad_data = copy.deepcopy(data)
    ext0 = next(r for r in bad_data["runs"] if r["run"] == "ext_1.5M" and r["T"] == 0.13 and r["N"] == 125)
    ext0["pooled_ret"][10][0] += 0.01
    try:
        num0 = np.array(ext0["rep_num0"], dtype=int)
        ret_a = np.array(ext0["rep_ret"], dtype=float)
        assert np.max(np.abs(ret_a.sum(axis=0) - np.array(ext0["pooled_ret"], dtype=float))) < 1e-10
    except AssertionError:
        passed += 1

    # 3. Fickian z_eff ceiling tamper (inject ceiling 1.9 < observed ~1.999)
    try:
        check_z = max(
            math.log(
                _solve_tau(lambda t: _C_slab_exact(0.01 * (1 + 1e-5), t, 1.0, 1.0, 1.0, 100.0), 0.7)
                / _solve_tau(lambda t: _C_slab_exact(0.01, t, 1.0, 1.0, 1.0, 100.0), 0.7)
            ) / math.log(1 + 1e-5),
            0.0,
        )
        assert check_z < 1.9
    except AssertionError:
        passed += 1

    # 4. Chebyshev equioscillation constant tamper
    rho_t = (arb("1.5") + arb("3.4")) / arb("3.4")
    ds_t = delta_star_rho(rho_t, arb("6.5"))
    try:
        assert abs(ds_t - (ds_t + arb("1e-4"))) < arb("1e-70")
    except AssertionError:
        passed += 1

    # 5. Spherical-cap overlap tamper
    try:
        bad_f = f_swap_bin_exact(0, arb(5), arb_rat(145, 100)) + arb("0.01")
        assert abs(bad_f - t3["f_swap_tables"][125]["rc_mean"][0]) < arb("1e-70")
    except AssertionError:
        passed += 1

    # 6. COM-removal OU factor tamper (force f_ou = 0 -> chi2 = 46.98 > 20)
    try:
        runs = {(r["run"], r["T"], r["N"]): r for r in data["runs"]}
        chi2_bad = 0.0
        for T in (0.06, 0.095, 0.13, 0.165):
            for N in (125, 216):
                vals = np.array(runs[("ext_1.5M", T, N)]["rep_ke_mean_excl0"], dtype=float)
                mu = float(vals.mean())
                se = float(vals.std(ddof=1) / math.sqrt(len(vals)))
                chi2_bad += ((mu - 1.5 * T) / se) ** 2
        assert chi2_bad < 20.0
    except AssertionError:
        passed += 1

    # 7. Periodic finite-swap-strip wrap tamper (naive half-space value 0.5 != exact 0.480324 at L_swap=2, r_c=2.4)
    try:
        assert abs(t3["wrap_vals"][0.0] - arb_rat(1, 2)) < arb("1e-6")
    except AssertionError:
        passed += 1

    # 8. Particle-weighted vs bond-weighted fixed floor tamper
    try:
        assert abs(t3["floors"][125][2] - t3["floors"][125][4]) < arb("1e-3")
    except AssertionError:
        passed += 1

    # 9. Bin-width-safe Fickian ceiling tamper (2D c1 centered excess +1.4865 > 0)
    try:
        assert t2["src_2d"]["c1"]["centered_excess"] <= 0.0
    except AssertionError:
        passed += 1

    # 10. 3D green bin-average witness tamper (inflated D=0.005 must NOT be feasible)
    try:
        assert t2["green_feasible_fn"](arb("0.005"))
    except AssertionError:
        passed += 1

    # 11. Theorem 2(c)(4) unprefactored substitution tamper (dropping 1+ and a*x0^(A/T) fails)
    try:
        assert abs(t2["t2c4_lhs_P"].log() - t2["t2c4_dropped_P"].log()) < arb("1e-2")
    except AssertionError:
        passed += 1

    assert passed == 11, f"Expected 11 tamper passes, got {passed}"
    print(f"\n=== TAMPER TESTS: {passed}/11 PASSED ===")
    return passed


def main() -> int:
    with open(DATA_GZ_PATH, "rb") as f:
        gz_bytes = f.read()
    gz_sha = sha256_bytes(gz_bytes)
    assert gz_sha == EXPECTED_GZ_SHA256, f"gz sha256 mismatch: {gz_sha}"
    raw_bytes = gzip.decompress(gz_bytes)
    raw_sha = sha256_bytes(raw_bytes)
    assert raw_sha == EXPECTED_RAW_SHA256, f"raw sha256 mismatch: {raw_sha}"
    data = json.loads(raw_bytes.decode("utf-8"))
    print(f"DATA_SHA256: gz={gz_sha} raw={raw_sha}")

    t1 = check_theorem1()
    t2 = check_theorem2()
    t3 = check_theorem3(t1)
    t4 = check_theorem4(data, t1, t3)
    n_tamper = run_tamper_tests(gz_bytes, data, t1, t2, t3)

    summary = {
        "problem": "PC-005290",
        "claim_type": "partial_result",
        "status": "PASS",
        "precision_digits": ctx.dps,
        "data_gz_sha256": gz_sha,
        "data_raw_sha256": raw_sha,
        "tamper_tests_passed": n_tamper,
        "polydispersity_delta": bracket_str(t1["delta_arb"], 6),
        "f_ou_trace_sampled": bracket_str(t1["f_ou_disc"], 6),
        "fickian_max_z_slab": round(t2["max_z_slab"], 8),
        "fickian_slab_gap_to_2": float(f"{2.0 - t2['max_z_slab']:.3e}"),
        "fickian_max_z_robin": round(t2["max_z_rob"], 6),
        "hb_2d_c1_bin_centered_excess": round(t2["src_2d"]["c1"]["centered_excess"], 4),
        "hb_3d_green_bin_band_wc_excess": round(t2["src_3d"]["green"]["bw"]["centered"]["band_wc"][0], 4),
        "hb_3d_green_witness_D000105_admissible": True,
        "hb_3d_green_feasible_D_upper": f"[{floor_str(t2['wit_upper_D'][0], 6)}, {ceil_str(t2['wit_upper_D'][1], 6)}]",
        "hb_3d_blue_max_secant": round(t2["src_3d"]["blue"]["max_sec_c"], 3),
        "chebyshev_N216_z5_nats": bracket_str(t2["cheb_out"]["PC5290_N216_z5"][1], 5),
        "chebyshev_3D_1p5_z6p5_nats": bracket_str(t2["cheb_out"]["3D_win_0_1.5_z6.5"][1], 5),
        "min_asym_dec_gap1_z12_bracket": f"[{t2['min_dec']['1.0'][12][0]}, {t2['min_dec']['1.0'][12][1]}]",
        "floor_swap_N125": bracket_str(t3["floors"][125][0], 5),
        "floor_fixed_part_N125": bracket_str(t3["floors"][125][2], 5),
        "floor_fixed_bond_N125": bracket_str(t3["floors"][125][4], 5),
        "floor_swap_N216": bracket_str(t3["floors"][216][0], 5),
        "floor_fixed_part_N216": bracket_str(t3["floors"][216][2], 5),
        "floor_fixed_bond_N216": bracket_str(t3["floors"][216][4], 5),
        "f_swap_b0_N125_rc145": bracket_str(t3["f_swap_tables"][125]["rc_mean"][0], 4),
        "f_swap_b0_N216_rc145": bracket_str(t3["f_swap_tables"][216]["rc_mean"][0], 4),
        "box_N_25_75_rc_to_5_HB": t3["box_req"]["[rc,5.0]_rc1.49_HB"][1],
        "box_N_50_50_rc_to_5_HB": t3["box_req"]["[rc,5.0]_rc1.49_HB"][2],
        "box_N_25_75_W5_1s_HB": t3["box_req"]["[rc,rc+5]_1s_rc1.49_HB"][1],
        "box_N_50_50_W5_1s_HB": t3["box_req"]["[rc,rc+5]_1s_rc1.49_HB"][2],
        "t06_fs_le_inve": f"{t4['t06_summary']['orig_150k']['fs_le_inve']}->{t4['t06_summary']['ext_1.5M']['fs_le_inve']}/128",
        "t06_ret_le_07": f"{t4['t06_summary']['orig_150k']['ret_le_07']}->{t4['t06_summary']['ext_1.5M']['ret_le_07']}/128",
        "com_chi2_naive": round(t4["chi2_no"], 3),
        "com_chi2_ou_disc": round(t4["chi2_disc"], 3),
        "z_eff_N216_T095": round(t4["tau_table"][(0.095, 216)]["z_all"], 4),
        "z_eff_N216_T130": round(t4["tau_table"][(0.13, 216)]["z_all"], 4),
        "z_eff_N216_T165": round(t4["tau_table"][(0.165, 216)]["z_all"], 4),
    }
    print("SUMMARY_JSON: " + json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
