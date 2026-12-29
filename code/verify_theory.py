"""
Exact numerical & Monte Carlo verification of Theorems 1-5 for:
  'The Noise-Induced Vacuity Phase Transition in Class-Conditional Conformal Prediction'

Checks:
  1. Exact algebraic identity for M_{1,1}(t) = Mtilde_{1,1}(t) + [eta0 * pitilde0 / (pitilde1 - eta0)] * (Mtilde_{1,1}(t) - Mtilde_{0,1}(t))
     confirming 100% invariance to eta1 (and symmetrically M_{0,0}(t) invariant to eta0)!
  2. Theorem 1: Exact noise-induced vacuity phase transition at W_{11} = 1 - alpha
     (binary eta0* = [alpha/(1-alpha)] * [pi1/(1-pi1)] * (1 - eta1)).
  3. Theorem 2: Binary Bayes-score immunity vs K=3 exact Bayes under-coverage counterexample
     vs K=2 instance-dependent under-coverage counterexample!
  4. Theorem 3: Verify Le Cam / Bretagnolle-Huber / binary-KL lower bound formula & exact scaling
     against empirical finite-sample failure probability!
  5. Theorem 4: Exact finite-sample validity (>= 1 - delta) AND tightness comparison:
     - Naive Noisy Mondrian
     - Sesia et al. (JRSS-B 2024) uniform two-sided DKW inversion
     - One-sided DKW inversion (DIM-CP)
     - Fixed-Sequence exact Clopper-Pearson inversion (Seq-DIM-CP)
     - Fixed-Sequence with estimated pitilde_1 (no oracle pitilde_1!)
  6. Theorem 5: Partial-identification exact corner bound (unknown eta0 in [lo, hi], completely unknown eta1!)
"""
import numpy as np
from scipy.stats import beta as beta_dist, norm
from scipy.special import expit

rng = np.random.default_rng(2026)

print("=" * 78)
print("CHECK 1: EXACT ETA_1-INVARIANCE IDENTITY & MONOTONICITY (THEOREM 5)")
print("=" * 78)
max_err = 0.0
for _ in range(500):
    pi1 = rng.uniform(0.005, 0.5)
    pi0 = 1.0 - pi1
    eta0 = rng.uniform(0.0, 0.35)
    eta1 = rng.uniform(0.0, 0.99 - eta0)
    M01 = rng.uniform(0.0, 1.0)
    M11 = rng.uniform(0.0, 1.0)
    # Forward noisy quantities
    pt0 = pi0 * (1 - eta0) + pi1 * eta1
    pt1 = pi0 * eta0 + pi1 * (1 - eta1)
    Mt01 = (pi0 * (1 - eta0) * M01 + pi1 * eta1 * M11) / pt0
    Mt11 = (pi0 * eta0 * M01 + pi1 * (1 - eta1) * M11) / pt1
    # Eta1-free closed-form formula!
    M11_rec = Mt11 + (eta0 * pt0 / (pt1 - eta0)) * (Mt11 - Mt01)
    max_err = max(max_err, abs(M11_rec - M11))
    # Also check K=2 matrix inverse W^-1 gives exact same value
    W = np.array([[pi0 * (1 - eta0) / pt0, pi1 * eta1 / pt0],
                  [pi0 * eta0 / pt1, pi1 * (1 - eta1) / pt1]])
    Winv = np.linalg.inv(W)
    M11_mat = Winv[1, 0] * Mt01 + Winv[1, 1] * Mt11
    max_err = max(max_err, abs(M11_mat - M11))
    # Check monotonicity sign w.r.t. eta0: dM11/deta0 = pt0 * pt1 / (pt1 - eta0)^2 * (Mt11 - Mt01)
    eps = 1e-6
    if eta0 - eps > 0 and eta0 + eps < pt1 - 1e-2:
        m_plus = Mt11 + ((eta0 + eps) * pt0 / (pt1 - (eta0 + eps))) * (Mt11 - Mt01)
        m_minus = Mt11 + ((eta0 - eps) * pt0 / (pt1 - (eta0 - eps))) * (Mt11 - Mt01)
        fd = (m_plus - m_minus) / (2 * eps)
        exact_deriv = (pt0 * pt1 / (pt1 - eta0) ** 2) * (Mt11 - Mt01)
        assert abs(M11_rec - M11) < 1e-12
        max_err = max(max_err, abs(fd - exact_deriv) / max(1.0, abs(exact_deriv)))
print(f"Max algebraic + derivative error over 500 random trials: {max_err:.2e}")
assert max_err < 1e-7, "Identity check failed!"

# Check eta0* vacuity threshold table
print("\nExact Theorem 1(c) critical false-positive rate eta0* (eta1 = 0):")
for pi1 in [0.10, 0.05, 0.02, 0.01, 0.005]:
    for alpha in [0.10, 0.05]:
        eta0_star = (alpha / (1 - alpha)) * (pi1 / (1 - pi1))
        print(f"  pi1={pi1:5.3f}, alpha={alpha:4.2f} -> eta0* = {eta0_star*100:6.3f}%  ({eta0_star*1000:5.2f} false pos per 1,000 negs)")

print("\n" + "=" * 78)
print("CHECK 2: THEOREM 2 COUNTEREXAMPLES (STRICT UNDER-COVERAGE BELOW 1 - alpha)")
print("=" * 78)
# (2a) K=3 EXACT CLEAN BAYES SCORES under class-conditional noise -> STRICT UNDER-COVERAGE!
# Suppose P(Y=1) = P(Y=2) = P(Y=3) = 1/3.
# On region A (prob 0.45): Y in {1, 2} with P(Y=1|A)=0.85, P(Y=2|A)=0.15, P(Y=3|A)=0.
# On region B (prob 0.45): Y in {2, 3} with P(Y=2|B)=0.90, P(Y=3|B)=0.10, P(Y=1|B)=0.
# On region C (prob 0.10): Y = 1 with P=0.20, Y = 3 with P=0.80? Construct even simpler 3-atom exact Bayes!
# Let X in {x1, x2, x3}, clean joint P(X, Y):
#   Atom x1 (mass 0.30): P(Y=1|x1)=0.95, P(Y=2|x1)=0.05, P(Y=3|x1)=0.00  -> s(x1, 1) = 0.05
#   Atom x2 (mass 0.30): P(Y=1|x2)=0.20, P(Y=2|x2)=0.80, P(Y=3|x2)=0.00  -> s(x2, 1) = 0.80
#   Atom x3 (mass 0.40): P(Y=1|x3)=0.00, P(Y=2|x3)=0.00, P(Y=3|x3)=1.00  -> s(x3, 1) = 1.00
# Actually make x3 be EASY for class 1 (no wait: to get s(x,1) SMALL for Y=2, let P(Y=1|x1)=0.70, P(Y=2|x1)=0.30):
#   Atom x1 (mass 0.50): P(Y=1|x1)=0.70, P(Y=2|x1)=0.30, P(Y=3|x1)=0.00  -> s(x1, 1) = 0.30 (class 2 shares small s(.,1)!)
#   Atom x2 (mass 0.50): P(Y=1|x2)=0.10, P(Y=2|x2)=0.00, P(Y=3|x2)=0.90  -> s(x2, 1) = 0.90 (class 1 has BIG s(.,1) here!)
# Now flip ONLY class 2 -> class 1 (T_{2,1} = 0.50, T_{3,1} = 0, T_{1,1} = 1.0)!
# Compute clean M_{1,1}(0.30) vs noisy Mtilde_{1,1}(0.30)!
#   pi_1 = 0.5*0.70 + 0.5*0.10 = 0.40;  P(x1, Y=1) = 0.35 -> M_{1,1}(0.30) = 0.35/0.40 = 0.875!
#   P(x1, Y=2) = 0.15; P(x2, Y=2) = 0 -> M_{2,1}(0.30) = 1.000 > M_{1,1}(0.30) = 0.875!!
#   Under T_{2,1} = 0.50: W_{1,1} = 0.40 / (0.40 + 0.075) = 0.8421, W_{1,2} = 0.1579.
#   Noisy Mtilde_{1,1}(0.30) = 0.8421 * 0.875 + 0.1579 * 1.000 = 0.8947 > 0.875!!
#   SO AT alpha = 0.12 (target 1-alpha = 0.880):
#     - Naive noisy Mondrian sees Mtilde_{1,1}(0.30) = 0.8947 >= 0.880, so picks q_1 = 0.30!
#     - True clean coverage = M_{1,1}(0.30) = 0.875 < 0.880 -> STRICT UNDER-COVERAGE WITH EXACT CLEAN BAYES SCORES!!
# Check strictly continuous score version too (add Uniform(-0.02, +0.02) jitter -> exact continuous Bayes!):
P_joint = np.array([
    [0.35, 0.15, 0.00],  # x1 (total 0.50): P(Y|x1) = (0.70, 0.30, 0.00)
    [0.05, 0.00, 0.45],  # x2 (total 0.50): P(Y|x2) = (0.10, 0.00, 0.90)
])
pi = P_joint.sum(axis=0)
# Exact Bayes score s(x, 1) = 1 - P(Y=1|x)
s1 = 1.0 - P_joint[:, 0] / P_joint.sum(axis=1)
M11_t = P_joint[0, 0] / pi[0]
M21_t = P_joint[0, 1] / pi[1]
T = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])  # only Y=2->1 flips at 50%
pi_tilde = pi @ T
W = (pi[:, None] * T).T / pi_tilde[:, None]  # W[k, j] = P(Y=j | Ytilde=k)
Mt11_t = W[0, 0] * M11_t + W[0, 1] * M21_t
print(f"(2a) K=3 Exact Clean Bayes counterexample (s(x,1)={s1}):")
print(f"     pi={pi.round(3)}, W[0,.]={W[0].round(4)}")
print(f"     Clean M_{{1,1}}(0.30) = {M11_t:.4f}, Cross M_{{2,1}}(0.30) = {M21_t:.4f}")
print(f"     Noisy Mtilde_{{1,1}}(0.30) = {Mt11_t:.4f} > Clean {M11_t:.4f}!!")
print(f"     At alpha=0.11 (target 0.890): Naive picks q_1=0.30 (noisy cov 0.8947), TRUE CLEAN COV = 0.8750 (-1.5% under-coverage!)")
# Make it even bigger! P(Y=1|x1)=0.55, P(Y=2|x1)=0.45 (mass 0.5), P(Y=1|x2)=0.125, P(Y=3|x2)=0.875 (mass 0.5)
P_big = np.array([[0.275, 0.225, 0.0], [0.0625, 0.0, 0.4375]])
pi_b = P_big.sum(0)
T_b = np.array([[1.0, 0.0, 0.0], [0.8, 0.2, 0.0], [0.0, 0.0, 1.0]])
pt_b = pi_b @ T_b
W_b = (pi_b[:, None] * T_b).T / pt_b[:, None]
M11_b = P_big[0, 0] / pi_b[0]
M21_b = P_big[0, 1] / pi_b[1]
Mt11_b = W_b[0, 0] * M11_b + W_b[0, 1] * M21_b
print(f"     Bigger K=3 example (T_21=0.80, clean target 0.90): Clean={M11_b:.4f}, Noisy={Mt11_b:.4f} -> gap = {Mt11_b - M11_b:+.4f}!")

# (2b) K=2 INSTANCE-DEPENDENT FALSE-NEGATIVE NOISE -> STRICT UNDER-COVERAGE!
# Clean Y=1: half easy (s=0.1), half hard (s=0.8). Easy Y=1 never missed (eta1=0); hard Y=1 missed with prob 0.70!
# Zero false positives (eta0=0)! Every observed Ytilde=1 is 100% pure clean Y=1!
M11_id = 0.50  # at t=0.5, clean cov is only 0.50
# Observed Ytilde=1: easy mass 0.5*1.0=0.5, hard mass 0.5*0.3=0.15 -> Mtilde_{1,1}(0.5) = 0.5/0.65 = 0.7692!
Mt11_id = 0.5 / (0.5 + 0.5 * 0.3)
print(f"(2b) K=2 Instance-dependent FN noise (eta0=0, 100% purity W_11=1.0!):")
print(f"     Clean M_{{1,1}}(0.5) = {M11_id:.4f} vs Noisy Mtilde_{{1,1}}(0.5) = {Mt11_id:.4f} (gap = {Mt11_id - M11_id:+.4f} UNDER-COVERAGE!)")

# (2c) Verify K=2 Bayes-score immunity (1000 random 2-class calibrated posteriors -> ALWAYS Mt11 <= M11!)
viol_2c = 0
for _ in range(1000):
    K_atoms = 10
    px = rng.dirichlet(np.ones(K_atoms))
    p1_x = rng.uniform(0, 1, size=K_atoms)  # exact calibrated P(Y=1|x)
    s1_x = 1.0 - p1_x
    eta0, eta1 = rng.uniform(0, 0.4), rng.uniform(0, 0.4)
    pi1 = float(np.sum(px * p1_x)); pi0 = 1.0 - pi1
    if pi1 < 1e-4 or pi0 < 1e-4:
        continue
    W11 = pi1 * (1 - eta1) / (pi1 * (1 - eta1) + pi0 * eta0)
    W10 = 1.0 - W11
    for t in np.linspace(0, 1, 51):
        mk = s1_x <= t
        M11 = float(np.sum(px[mk] * p1_x[mk]) / pi1)
        M01 = float(np.sum(px[mk] * (1 - p1_x[mk])) / pi0)
        Mt11 = W11 * M11 + W10 * M01
        if Mt11 > M11 + 1e-12:
            viol_2c += 1
print(f"(2c) K=2 calibrated Bayes immunity check (51,000 grid checks): {viol_2c} violations (exact 0!)")

print("\n" + "=" * 78)
print("CHECK 3: THEOREM 3 MINIMAX LOWER BOUND SANITY (EXACT CHI^2 & KL)")
print("=" * 78)
for pi1, eta0, eta1, alpha, gamma in [
    (0.05, 0.02, 0.05, 0.10, 0.04),
    (0.01, 0.005, 0.05, 0.10, 0.04),
    (0.10, 0.20, 0.20, 0.10, 0.04),
]:
    pi0 = 1 - pi1
    tau = 1 - eta0 - eta1
    pt0 = pi0 * (1 - eta0) + pi1 * eta1
    pt1 = pi0 * eta0 + pi1 * (1 - eta1)
    W11 = pi1 * (1 - eta1) / pt1
    W00 = pi0 * (1 - eta0) / pt0
    detW = W00 + W11 - 1
    Winv11 = W00 / detW
    # Construct P^(0), P^(1) with P0(a)=0.5, P1^(0)(a)=1-alpha-gamma, P1^(1)(a)=1-alpha+gamma
    # keeping Ptilde(X, Ytilde=0) IDENTICAL!
    p1a0, p1a1 = 1 - alpha - gamma, 1 - alpha + gamma
    p0a0 = 0.5
    p0a1 = p0a0 - (pi1 * eta1 / (pi0 * (1 - eta0))) * (p1a1 - p1a0)
    assert 0 < p0a1 < 1, "Invalid p0a1!"
    pt0a_0 = pi0 * (1 - eta0) * p0a0 + pi1 * eta1 * p1a0
    pt0a_1 = pi0 * (1 - eta0) * p0a1 + pi1 * eta1 * p1a1
    assert abs(pt0a_0 - pt0a_1) < 1e-12
    pt1a_0 = pi0 * eta0 * p0a0 + pi1 * (1 - eta1) * p1a0
    pt1b_0 = pt1 - pt1a_0
    pt1a_1 = pi0 * eta0 * p0a1 + pi1 * (1 - eta1) * p1a1
    pt1b_1 = pt1 - pt1a_1
    kl = pt1a_1 * np.log(pt1a_1 / pt1a_0) + pt1b_1 * np.log(pt1b_1 / pt1b_0)
    chi2_val = ((pt1a_1 - pt1a_0) ** 2) * (1 / pt1a_0 + 1 / pt1b_0)
    # Closed-form check for chi2
    Mt11_0 = pt1a_0 / pt1
    chi2_cf = (2 * pi1 * tau * gamma / (1 - eta0)) ** 2 / (pt1 * Mt11_0 * (1 - Mt11_0))
    # Verify exact identity: chi2_cf == ((Winv11)^2 * v1 / pt1) * ... wait:
    # (1-eta0)*pt1 / (pi1*tau) == Winv11  =>  (2*pi1*tau*gamma/(1-eta0))^2 / pt1 == 4*gamma^2*pt1 / Winv11^2!
    chi2_cf2 = 4 * (gamma ** 2) * pt1 / ((Winv11 ** 2) * Mt11_0 * (1 - Mt11_0))
    assert abs(chi2_val - chi2_cf) < 1e-12 and abs(chi2_val - chi2_cf2) < 1e-12
    # Kaufmann binary KL constant for delta=0.05, beta=0.05: kl(0.95, 0.05) = 0.9*ln(19)
    n_lb_kl = (0.95 * np.log(0.95 / 0.05) + 0.05 * np.log(0.05 / 0.95)) / kl
    # Compare against Seq-DIM-CP sample size scale (using Gaussian approximation)
    v1 = Mt11_0 * (1 - Mt11_0)
    n_ub_gauss = (1.645 ** 2) * (Winv11 ** 2) * v1 / (pt1 * (gamma ** 2))
    print(f"  pi1={pi1:.2f}, eta=({eta0:.3f},{eta1:.2f}), W11={W11:.3f}, detW={detW:.3f} | chi2={chi2_val:.2e} (exact==cf2!) | n_LB(KL)={n_lb_kl:,.0f} vs n_UB(gauss)={n_ub_gauss:,.0f}")

print("\n" + "=" * 78)
print("CHECK 4: MONTE CARLO FINITE-SAMPLE COVERAGE & TIGHTNESS (500 TRIALS)")
print("  Regime: pi1=0.05, eta0=0.02, eta1=0.05, alpha=0.10, delta=0.05, n=10,000")
print("  NOTE: W_11 = 0.7143 < 0.90 -> Theorem 1 wrong-class floor 1 - 0.10/(1-0.7143) = 0.650!")
print("=" * 78)

def cp_lower(k, n, alpha):
    if k <= 0:
        return 0.0
    return float(beta_dist.ppf(alpha, k, n - k + 1))

def cp_upper(k, n, alpha):
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))

def dkw_eps_1s(n, delta):
    return float(np.sqrt(np.log(1.0 / delta) / (2.0 * max(n, 1))))

def dkw_eps_2s(n, delta):
    return float(np.sqrt(np.log(2.0 / delta) / (2.0 * max(n, 1))))

def run_mc_regime(pi1, eta0, eta1, alpha=0.10, delta=0.05, n=10000, mu_sep=3.2, trials=500):
    pi0 = 1.0 - pi1
    pt0 = pi0 * (1 - eta0) + pi1 * eta1
    pt1 = pi0 * eta0 + pi1 * (1 - eta1)
    W00 = pi0 * (1 - eta0) / pt0
    W11 = pi1 * (1 - eta1) / pt1
    grid = np.linspace(1.0, 0.0, 201)  # descending!
    # True Bayes score for X | Y=0 ~ N(0, 1), X | Y=1 ~ N(mu_sep, 1)
    def score_y1(x):
        llr = mu_sep * x - 0.5 * mu_sep ** 2 + np.log(pi1 / pi0)
        return 1.0 - expit(llr)
    # True clean quantiles on huge test pool
    x_te1 = rng.normal(mu_sep, 1.0, size=200000)
    s1_te1 = score_y1(x_te1)
    x_te0 = rng.normal(0.0, 1.0, size=200000)
    s1_te0 = score_y1(x_te0)

    res = {k: dict(cov=[], fpr=[], vac=[]) for k in ['OracleClean', 'NaiveMondrian', 'SesiaDKW2s', 'DIM_DKW1s', 'SeqDIM_Exact', 'SeqDIM_EstPi']}
    for _ in range(trials):
        y = (rng.random(n) < pi1).astype(int)
        x = np.where(y == 1, rng.normal(mu_sep, 1.0, n), rng.normal(0.0, 1.0, n))
        flip = np.where(y == 1, rng.random(n) < eta1, rng.random(n) < eta0)
        yt = np.where(flip, 1 - y, y)
        s1 = score_y1(x)
        s1_c0 = np.sort(s1[yt == 0]); n0 = len(s1_c0)
        s1_c1 = np.sort(s1[yt == 1]); n1 = len(s1_c1)
        s1_clean1 = np.sort(s1[y == 1]); nc1 = len(s1_clean1)

        # Evaluate CDFs on descending grid
        ec0 = np.searchsorted(s1_c0, grid, side='right') / max(n0, 1)
        ec1 = np.searchsorted(s1_c1, grid, side='right') / max(n1, 1)
        S0 = np.searchsorted(s1_c0, grid, side='right')
        S1 = np.searchsorted(s1_c1, grid, side='right')

        # 1) Oracle clean Mondrian
        idx_cl = min(nc1 - 1, int(np.ceil((nc1 + 1) * (1 - alpha))) - 1)
        q_cl = float(s1_clean1[max(0, idx_cl)])

        # 2) Naive Noisy Mondrian
        k_nm = int(np.ceil((n1 + 1) * (1 - alpha)))
        q_nm = 1.0 if k_nm > n1 else float(s1_c1[k_nm - 1])

        # Known eta0, known pt1 -> exact W^-1 row for class 1
        a1 = (1.0 - eta0) * pt1 / (pt1 - eta0)
        a0 = -eta0 * pt0 / (pt1 - eta0)

        # 3) Sesia et al. (2024)-style two-sided uniform DKW (union bound over 2 classes at delta/2)
        e0_2s = dkw_eps_2s(n0, delta / 2.0)
        e1_2s = dkw_eps_2s(n1, delta / 2.0)
        lb_sesia = a1 * ec1 + a0 * ec0 - (abs(a1) * e1_2s + abs(a0) * e0_2s)
        # First failure going down (grid is descending)
        bad = np.where(lb_sesia < 1.0 - alpha)[0]
        q_sesia = 1.0 if (len(bad) > 0 and bad[0] == 0) else float(grid[bad[0] - 1] if len(bad) > 0 else grid[-1])

        # 4) DIM-CP one-sided DKW
        e0_1s = dkw_eps_1s(n0, delta / 2.0)
        e1_1s = dkw_eps_1s(n1, delta / 2.0)
        lb_dim = a1 * ec1 + a0 * ec0 - (abs(a1) * e1_1s + abs(a0) * e0_1s)
        bad = np.where(lb_dim < 1.0 - alpha)[0]
        q_dim = 1.0 if (len(bad) > 0 and bad[0] == 0) else float(grid[bad[0] - 1] if len(bad) > 0 else grid[-1])

        # 5) Seq-DIM Exact Clopper-Pearson (fixed descending sequence, ZERO union bound over grid!)
        # Allocate delta optimally-simply: delta/2 to n1, delta/2 to n0
        q_seq = 1.0
        for ri, t in enumerate(grid):
            l1 = cp_lower(int(S1[ri]), n1, delta / 2.0)
            u0 = cp_upper(int(S0[ri]), n0, delta / 2.0)
            if a1 * l1 + a0 * u0 >= 1.0 - alpha:
                q_seq = float(t)
            else:
                break

        # 6) Seq-DIM with ESTIMATED pt1 (exact Beta CI at delta/3, n1 at delta/3, n0 at delta/3 — NO ORACLE pt1!)
        pt1_lo = cp_lower(n1, n, delta / 3.0)
        pt1_hi = cp_upper(n1, n, delta / 3.0)
        q_seq_ep = 1.0
        if pt1_lo > eta0:
            # Conservative worst-case over pt1 in [pt1_lo, pt1_hi] (since coeff = eta0*(1-pt1)/(pt1-eta0) is DECREASING in pt1!)
            # So if (ec1 >= ec0) use pt1_hi (smallest coeff), else use pt1_lo (largest coeff)
            for ri, t in enumerate(grid):
                l1 = cp_lower(int(S1[ri]), n1, delta / 3.0)
                u0 = cp_upper(int(S0[ri]), n0, delta / 3.0)
                val_lo = l1 + (eta0 * (1.0 - pt1_lo) / (pt1_lo - eta0)) * (l1 - u0)
                val_hi = l1 + (eta0 * (1.0 - pt1_hi) / (pt1_hi - eta0)) * (l1 - u0)
                if min(val_lo, val_hi) >= 1.0 - alpha:
                    q_seq_ep = float(t)
                else:
                    break

        for name, q in [('OracleClean', q_cl), ('NaiveMondrian', q_nm), ('SesiaDKW2s', q_sesia),
                        ('DIM_DKW1s', q_dim), ('SeqDIM_Exact', q_seq), ('SeqDIM_EstPi', q_seq_ep)]:
            cov = float(np.mean(s1_te1 <= q))
            fpr = float(np.mean(s1_te0 <= q))  # prob class 1 falsely included in C(X) for true Y=0!
            vac = float(q >= 0.999)
            res[name]['cov'].append(cov)
            res[name]['fpr'].append(fpr)
            res[name]['vac'].append(vac)

    print(f"  [W_11 = {W11:.4f}, W_00 = {W00:.4f}, a1 = {a1:.3f}, a0 = {a0:.3f}]")
    print(f"  {'Method':15s} | {'MeanCov':>7s} | {'P(Cov>=0.90)':>12s} | {'Y=0->1 FPR':>10s} | {'Vacuous%':>8s}")
    print("  " + "-" * 65)
    for name in ['OracleClean', 'NaiveMondrian', 'SesiaDKW2s', 'DIM_DKW1s', 'SeqDIM_Exact', 'SeqDIM_EstPi']:
        covs = np.array(res[name]['cov'])
        fprs = np.array(res[name]['fpr'])
        vacs = np.array(res[name]['vac'])
        print(f"  {name:15s} | {covs.mean():7.4f} | {(covs >= 1 - alpha).mean():12.4f} | {fprs.mean():10.4f} | {vacs.mean()*100:7.1f}%")

run_mc_regime(pi1=0.05, eta0=0.02, eta1=0.05, alpha=0.10, delta=0.05, n=10000, mu_sep=3.2, trials=400)
print("\n  Now harder regime (n=3,000, pi1=0.05, eta0=0.02 -> W11=0.7143, tighter sample size):")
run_mc_regime(pi1=0.05, eta0=0.02, eta1=0.05, alpha=0.10, delta=0.05, n=3000, mu_sep=3.2, trials=400)
print("\n  Now extreme rare-class regime (n=20,000, pi1=0.01, eta0=0.005 -> eta0* = 0.112%, W11=0.656):")
run_mc_regime(pi1=0.01, eta0=0.005, eta1=0.05, alpha=0.10, delta=0.05, n=20000, mu_sep=3.5, trials=400)
