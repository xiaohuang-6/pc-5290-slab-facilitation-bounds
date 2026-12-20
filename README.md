# PC-005290 — Analytical Exclusion, Non-Identifiability, and Finite-Slab Bounds for Interface-Facilitated Glass Relaxation

**Claim type:** `partial_result`. This package does **not** derive a parameter-free first-principles microscopic theory of dynamic facilitation strength or the dynamic exponent $z(T)$ in atomistic glass-formers (the full problem posed in [Herrero & Berthier, PRL 132, 258201 (2024)](https://doi.org/10.1103/PhysRevLett.132.258201) remains open).

Instead, it provides four rigorous analytical results certified with 80-digit (`>265`-bit) `python-flint` ball arithmetic and strict outward `Decimal` rounding (`ROUND_FLOOR` / `ROUND_CEILING`), paired with a complete verified audit of 8 simulation shards (1,024 trajectories: 4 original 150k-step runs and 4 extended 1.5M-step runs, $t_{\mathrm{end}}: 298.172 \to 2690.834$) of the off-lattice 3D size-polydisperse soft-sphere slab-swap-MD model:

1. **Theorem 1 (Microscopic regularity, stationarity, and thermostat bias):** Exact $C^2$ regularity and strict convexity ($V''(r) > 0$) of the smoothed non-additive $r^{-12}$ potential; exact continuum and finite-$N$ moments of $\mathcal{P}(\sigma) \propto \sigma^{-3}$ ($\delta \in [0.229299, 0.229300]$) and strict monotonicity of $\sigma(u,v)$; exact detailed-balance proof of canonical Gibbs invariance (hence uniform static marginals) under any position-only slab swap MC kernel; and an exact Ornstein–Uhlenbeck kinetic-energy bias formula for periodic COM velocity removal ($\bar{f}_{\mathrm{samp}} \in [0.991893, 0.991894]$).
2. **Theorem 2 (Fickian exclusion and Chebyshev window non-identifiability):** Parabolic scaling-comparison proof that constant-diffusivity Fickian diffusion-plus-bulk-decay models (absorbing, non-increasing Dirichlet, or Robin boundary; semi-infinite or finite symmetric slab; arbitrary non-increasing bulk decay including KWW) obey $z_{\mathrm{eff}}(x,T) < 2$ strictly under the stated non-degeneracy conditions; exact offset suppression bounds ($\approx 8.1\text{--}9.5\times$ on the audited bin grids); and the exact Chebyshev minimax separation between offset power laws (Model P) and linear distance barriers (Model L), $\Delta^*(\rho,z) = \frac{z}{2}(w - 1 - \ln w)$ ($w = \frac{\ln\rho}{\rho-1}$), yielding the global fixed-window bound $\Delta^*(M,z) < \frac{M^2}{16z}$ and the super-polynomial wall-time requirement $\tau_{\max}/\tau_{\mathrm{smc}} > \exp(4\sqrt{z\Delta^*})$ (exact root bracket $[6.525, 6.526]$ decades for a 1.0-decade peak-to-peak separation at $z=12$: $>6.525$ necessary, $\ge 6.526$ sufficient). Also explains the mild upward drift of fitted $b(T)$ in [1] as $x_2(T)$ shrinks on cooling.
3. **Theorem 3 (Finite-slab geometric contamination, random-mixing floors, and box-size bounds):** Exact polynomial spherical-cap overlap integrals $\bar{f}_{\mathrm{swap}}(b)$ (reaching $[0.4463, 0.4464]$ / $[0.4356, 0.4357]$ in bin 0 at $N=125,216$ and $0.17\text{--}0.28$ at $\sigma_{\max}$ even in bin 5); exact ideal-gas random-mixing floors for **both** fixed diameters ($C_{B,\mathrm{id}}^{\infty,\mathrm{fixed}}$: `[0.11575, 0.11576]` for $N=125$, `[0.06716, 0.06717]` for $N=216$) and swap-decorrelated diameters ($C_{B,\mathrm{id}}^{\infty,\mathrm{swap}}$: `[0.09237, 0.09238]`, `[0.05350, 0.05351]`, smaller by $\langle\sigma_{ij}^6\rangle/\langle\sigma_{ij}^3\rangle^2 \approx 1.253\text{--}1.255$) plus affine threshold shifts; exact KWW two-interface exponent suppression; and the necessary zero-overlap box-size threshold $L_{\mathrm{MD}} > 2(x_{\max} + r_{c,\max})$ ($N \ge 7{,}686$ for 25/75 or $25{,}941$ for 50/50 at $x_{\max}=5, r_{\mathrm{nb}}=1.49$).
4. **Theorem 4 (8-shard / 1,024-replica 3D off-lattice audit):** Independent recomputation from `data/slab_summary.json.gz` confirming: $T=0.060$ remains uncrossed at $C_B = 0.7$ across all 12 pooled bins after a $9.0244\times$ extension ($F_s \le 1/e: 49 \to 109/128$; single-replica retention $\le 0.7: 0 \to 12/128$), with excess bond loss matching both $f_{\mathrm{swap}}$ ($R^2 = 0.9704, 0.9923$) and $\cosh$ ($0.9867, 0.9961$); $T=0.095, N=216$, bin 5 resolves ($33/64 \to 0/64$ uncrossed single replicas, $\tau = 321.0$); $T=0.165$ tail plateaus (`0.10126`/`0.05812`) lie below $C_{B,\mathrm{id}}^{\infty,\mathrm{fixed}}$ (`0.8748x`/`0.8654x`) and above $C_{B,\mathrm{id}}^{\infty,\mathrm{swap}}$ (`1.0962x`/`1.0863x`), directly revealing dynamic $\sigma_{ij}(t)$ swap decorrelation; Model P vs L RMSE differs by $<0.01$ nats on every profile; and the COM-removal OU formula drops $\chi^2$ (dof $= 8$) from **`46.980` to `7.331`** ($\Delta\chi^2 = 39.649$).

## Contents

- `proof.md` — full proofs, certified bounds, audit tables, honest limits, and verified references.
- `verify.py` — self-contained verification script (80-digit `flint.arb`, PDE/MC/bootstrap checks, 6 tamper tests).
- `verify.sh` — runs `python3 -B verify.py`.
- `check_output.txt` — exact output of `sh verify.sh`.
- `data/slab_summary.json.gz` — compact anonymized dataset (SHA-256 `6f89f651eace5ea27f10d947ac804941fac77d781e3e473308aeb0688cde3511`, raw JSON `0ad196d590a32b03afd3e3d865e3641d120841f7c1217f7a0168f63412f0c89c`) with full per-replica counts/retentions for the 4 extended runs and pooled/replica diagnostics for all 8 shards.
- `log.md` — concise derivation and audit log.
- `candidate.json` — machine-readable summary of claims, bounds, limits, and checksums.

## Reproduction

Requires Python 3.7+ with `numpy` and `python-flint`. Run:

```sh
sh verify.sh
```

Expected result: exit status `0`, `SUMMARY_JSON` with `"status": "PASS"` and `"tamper_tests_passed": 6`, byte-identical to `check_output.txt`.

## Reproduction and provenance

Run `sh verify.sh` in this directory. The recorded output is in [check_output.txt](check_output.txt). The derivation is in [proof.md](proof.md) and the research summary in [log.md](log.md).

[Timestamped research trajectory](trace/events.jsonl) includes the recoverable research tool calls, their outputs and final verification. Each row is one pair. Timestamps are in UTC. Earlier screening results need not be part of the proof. Event names beginning with A refer to Antigravity and C to Codex. The last row records a fresh run of the packaged check. Failed attempts are retained where logged. The source harness may have truncated output. External works may be represented by their locators. Private conversation, internal reasoning, unrelated operations, local identifiers and access details are excluded or redacted. Historical commands depend on session state and should not be executed.

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
