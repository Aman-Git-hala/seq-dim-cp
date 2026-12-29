"""
Cross-checks our binary Algorithm 2 implementation (sesia_alg2_binary_class1)
directly against the official repository of Sesia, Wang, and Tong (JRSS-B 2025):
  https://github.com/msesia/conformal-label-noise (cln/classification.py)

Also evaluates optimistic Adaptive+ (CI) (Eq. (19) of Sesia et al. 2025, optimistic=True)
on the audited CIFAR-10H dog_rare5 splits (m = 500, 1000, 2000).

Usage:
  git clone --depth 1 https://github.com/msesia/conformal-label-noise.git /tmp/conformal-label-noise
  python code/verify_authors_alg2.py /tmp/conformal-label-noise <path_to_cifar10h_dir> <path_to_fresh_probs.npy>
"""
import os, sys, types
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from run_alg2_and_fresh_cifar10 import sesia_alg2_binary_class1, seqdim_partid_binary_class1
from run_experiments import cp_lower, cp_upper
from run_upgrades import sample_human_votes


def main(sesia_repo_path, real_dir, fresh_probs_path):
    sys.path.insert(0, sesia_repo_path)
    sys.path.insert(0, os.path.join(sesia_repo_path, 'third_party'))

    # Lightweight shims only if statsmodels / tqdm are absent
    try:
        from statsmodels.distributions.empirical_distribution import ECDF
    except ImportError:
        class ECDF:
            def __init__(self, x):
                self.x = np.sort(np.asarray(x)); self.n = len(self.x)
            def __call__(self, v):
                return np.searchsorted(self.x, v, side='right') / self.n
        for mn in ['statsmodels', 'statsmodels.distributions', 'statsmodels.distributions.empirical_distribution']:
            sys.modules[mn] = types.ModuleType(mn)
        sys.modules['statsmodels.distributions.empirical_distribution'].ECDF = ECDF
    try:
        import tqdm  # noqa: F401
    except ImportError:
        m = types.ModuleType('tqdm')
        m.tqdm = lambda x, *a, **k: x
        sys.modules['tqdm'] = m

    from cln.classification import LabelNoiseConformal

    P_te = np.load(fresh_probs_path)
    c10h = np.load(os.path.join(real_dir, 'cifar10h-counts.npy'))
    y_orig = np.load(os.path.join(real_dir, 'cifar10_orig.npy')).astype(int)
    p_human = c10h / c10h.sum(1, keepdims=True)
    cls_id = 5
    eta0_t = float(p_human[y_orig != cls_id, cls_id].mean())
    eta1_t = float(1.0 - p_human[y_orig == cls_id, cls_id].mean())
    pt1_t = 0.95 * eta0_t + 0.05 * (1.0 - eta1_t)

    obj = object.__new__(LabelNoiseConformal)
    obj.K = 2; obj.known_noise = False; obj.Zeta_upp = 0.0; obj.V_alpha = 0.025

    rng = np.random.default_rng(123)
    rows = []
    max_diff = 0.0
    for m_neg in [500, 1000, 2000]:
        f2, f2p, fep, q2, q2p, qep, c2p, cep = [], [], [], [], [], [], [], []
        for _ in range(40):
            pos = rng.permutation(np.where(y_orig == cls_id)[0])
            neg = rng.permutation(np.where(y_orig != cls_id)[0])
            nk = int(round(len(neg) * 0.05 / 0.95))
            kept = rng.permutation(np.concatenate([pos[:nk], neg]))
            ca, te = kept[:len(kept)//2], kept[len(kept)//2:]
            yt_ca = (sample_human_votes(c10h[ca], rng) == cls_id).astype(int)
            y_te = (y_orig[te] == cls_id).astype(int)
            s1_ca, s1_te = 1.0 - P_te[ca, cls_id], 1.0 - P_te[te, cls_id]
            c0, c1 = np.sort(s1_ca[yt_ca == 0]), np.sort(s1_ca[yt_ca == 1])
            aud_idx = rng.choice(np.where(y_orig != cls_id)[0], size=m_neg, replace=False)
            aud_fp = int((sample_human_votes(c10h[aud_idx], rng) == cls_id).sum())
            elo, ehi = cp_lower(aud_fp, m_neg, 0.0125), cp_upper(aud_fp, m_neg, 0.0125)
            cmin = elo * (1.0 - pt1_t) / (pt1_t - elo); cmax = ehi * (1.0 - pt1_t) / (pt1_t - ehi)
            obj.V_low = np.array([[np.nan, np.nan], [-cmax, np.nan]])
            obj.V_upp = np.array([[np.nan, np.nan], [-cmin, np.nan]])
            obj.V_max = np.array([[0.0, 0.0], [cmax, 0.0]])
            Fh = {(0, 1): ECDF(c0), (1, 1): ECDF(c1), (0, 0): ECDF(1 - c0), (1, 0): ECDF(1 - c1)}
            Dh = obj.compute_Delta_hat_bounded(Fh, {0: np.sort(1 - c0), 1: c1})[1]
            dc = obj.compute_delta_const_bounded(1, len(c1), min(len(c0), len(c1)))
            ia = np.where(np.arange(1, len(c1) + 1) / len(c1) - 0.90 + Dh - dc >= 0)[0]
            qa = float(c1[np.min(ia)]) if len(ia) > 0 else 1.0
            iap = np.where(np.arange(1, len(c1) + 1) / len(c1) - 0.90 + np.maximum(-0.90 / len(c1), Dh - dc) >= 0)[0]
            qap = float(c1[np.min(iap)]) if len(iap) > 0 else 1.0
            q_ours = sesia_alg2_binary_class1(c0, c1, elo, ehi, pt1_t, pt1_t, alpha=0.10, alpha_V=0.025)
            max_diff = max(max_diff, abs(qa - q_ours))
            q_ep = seqdim_partid_binary_class1(c0, c1, len(ca), elo, ehi, alpha=0.10, delta=0.025)
            t0, t1 = (y_te == 0), (y_te == 1)
            f2.append(np.mean(s1_te[t0] <= qa)); f2p.append(np.mean(s1_te[t0] <= qap)); fep.append(np.mean(s1_te[t0] <= q_ep))
            q2.append(float(qa >= 1 - 1e-12)); q2p.append(float(qap >= 1 - 1e-12)); qep.append(float(q_ep >= 1 - 1e-12))
            c2p.append(np.mean(s1_te[t1] <= qap)); cep.append(np.mean(s1_te[t1] <= q_ep))
        print(f"m={m_neg:4d} | Alg2 FPR={np.mean(f2):.3f} (q1={np.mean(q2)*100:.0f}%) | "
              f"Adaptive+(CI) FPR={np.mean(f2p):.3f} (cov={np.mean(c2p):.3f}) | "
              f"PartID_EP FPR={np.mean(fep):.3f} (cov={np.mean(cep):.3f})")
        rows.append(dict(m=m_neg, auth_alg2_fpr=np.mean(f2), auth_alg2_q1=np.mean(q2),
                         adapt_plus_ci_fpr=np.mean(f2p), adapt_plus_ci_cov=np.mean(c2p),
                         partid_ep_fpr=np.mean(fep), partid_ep_cov=np.mean(cep)))
    print(f"Max |q_authors - q_ours| across 120 splits: {max_diff:.2e}")
    assert max_diff < 1e-12
    out_csv = os.path.join(SCRIPT_DIR, '..', 'results', 'verify_authors_alg2.csv')
    pd.DataFrame(rows).to_csv(out_csv, index=False)


if __name__ == '__main__':
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
