"""
Generates the COMPLETE Elsevier Pattern Recognition submission package under ../submission_PR/
plus updates ../manuscript.pdf directly from verified ../results/*.csv files:
  - ../manuscript.pdf & ../submission_PR/manuscript.pdf  (visually checked PDF)
  - ../submission_PR/manuscript.tex                      (elsarticle LaTeX, Overleaf/EM ready)
  - ../submission_PR/references.bib                      (17 verified BibTeX entries)
  - ../submission_PR/highlights.txt                      (5 bullets, each <= 85 chars incl. spaces)
  - ../submission_PR/cover_letter.txt                    (Pattern Recognition cover letter)
  - ../submission_PR/graphical_abstract.svg & .png       (1328 x 531 px Elsevier-compliant graphic)
  - ../submission_PR/fig1..fig6.svg                      (standalone vector figures for LaTeX/Overleaf)

Enforces strict assertions:
  - Unstructured abstract <= 250 words
  - 6 keywords max
  - 5 highlights, each <= 85 characters (including spaces)
  - Zero em dashes, zero placeholders, zero cleanlab references, 17/17 citations used
"""
import os, re, math, shutil, subprocess
import numpy as np
import pandas as pd

BASE = '/Users/coldpea/Desktop/Research/Independent_Research/conformal_noise_vacuity'
RES = os.path.join(BASE, 'results')
SUB = os.path.join(BASE, 'submission_PR')
SCRATCH = '/Users/coldpea/.gemini/antigravity/brain/3712e659-d2b8-4256-9494-d6f058533317/scratch'
os.makedirs(SUB, exist_ok=True)
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'

# Load all verified CSVs
r1 = pd.read_csv(os.path.join(RES, 'rev1_thm1_exact.csv'))
r2 = pd.read_csv(os.path.join(RES, 'rev2_n_scaling.csv'))
r3 = pd.read_csv(os.path.join(RES, 'rev3_k3_honest.csv'))
r4 = pd.read_csv(os.path.join(RES, 'rev4_openml_real_sesia.csv'))
r6 = pd.read_csv(os.path.join(RES, 'rev6_48cells_real_sesia.csv'))
a2o = pd.read_csv(os.path.join(RES, 'alg2_openml_bounded.csv'))
fc_bin = pd.read_csv(os.path.join(RES, 'fresh_cifar10_binary.csv'))
fc_aud = pd.read_csv(os.path.join(RES, 'fresh_cifar10_audited_alg2.csv'))
fc_diag = pd.read_csv(os.path.join(RES, 'fresh_cifar10_instdep.csv'))
e3b = pd.read_csv(os.path.join(RES, 'exp3_thm5_partial_id.csv'))
pr1 = pd.read_csv(os.path.join(RES, 'pr1_satimage_complete.csv'))
pr2 = pd.read_csv(os.path.join(RES, 'pr2_cifar10h_vision_models.csv'))
pr3 = pd.read_csv(os.path.join(RES, 'pr3_box_sensitivity.csv'))

# Dynamic exact counts
pf6 = r6.pivot_table(index=['dataset', 'model', 'score'], columns='method', values='mean_fpr')
pq6 = r6.pivot_table(index=['dataset', 'model', 'score'], columns='method', values='q_eq1')
a8_fw, a8_ft, a8_fl = int((pf6['SeqDIM_Opt'] < pf6['Sesia2024_Alg8']).sum()), int((pf6['SeqDIM_Opt'] == pf6['Sesia2024_Alg8']).sum()), int((pf6['SeqDIM_Opt'] > pf6['Sesia2024_Alg8']).sum())
a8_qw, a8_qt, a8_ql = int((pq6['SeqDIM_Opt'] < pq6['Sesia2024_Alg8']).sum()), int((pq6['SeqDIM_Opt'] == pq6['Sesia2024_Alg8']).sum()), int((pq6['SeqDIM_Opt'] > pq6['Sesia2024_Alg8']).sum())
a1_fw, a1_ft, a1_fl = int((pf6['SeqDIM_Opt'] < pf6['Sesia2024_Alg1']).sum()), int((pf6['SeqDIM_Opt'] == pf6['Sesia2024_Alg1']).sum()), int((pf6['SeqDIM_Opt'] > pf6['Sesia2024_Alg1']).sum())
a1_qw, a1_qt, a1_ql = int((pq6['SeqDIM_Opt'] < pq6['Sesia2024_Alg1']).sum()), int((pq6['SeqDIM_Opt'] == pq6['Sesia2024_Alg1']).sum()), int((pq6['SeqDIM_Opt'] > pq6['Sesia2024_Alg1']).sum())
pa2 = a2o.pivot_table(index='dataset', columns='method', values='mean_fpr')
a2_kw, a2_kt, a2_kl = int((pa2['SeqDIM_PartID_KnownPi'] < pa2['Sesia2024_Alg2']).sum()), int((pa2['SeqDIM_PartID_KnownPi'] == pa2['Sesia2024_Alg2']).sum()), int((pa2['SeqDIM_PartID_KnownPi'] > pa2['Sesia2024_Alg2']).sum())

# ---------- Mandatory Highlights (<= 85 chars incl. spaces each) ----------
HIGHLIGHTS = [
    "Exact naive Mondrian false-inclusion floor proved as 1 - alpha / (1 - W_kk).",
    "Binary Bayes immunity proved alongside K=3 and instance-dependent failures.",
    "Fixed-sequence Clopper-Pearson beats PAC Alg 8 on 44/48 OpenML FPR cells.",
    "Binary eta_1-invariance lowers bounded-noise FPR vs Alg 2 (0.457 vs 0.868).",
    "Three fresh CIFAR-10 models expose human instance-dependent bias (+0.01-0.04).",
]
assert 3 <= len(HIGHLIGHTS) <= 5
for h in HIGHLIGHTS:
    assert len(h) <= 85, f"Highlight too long ({len(h)} chars): {h}"
with open(os.path.join(SUB, 'highlights.txt'), 'w', encoding='utf-8') as f:
    for h in HIGHLIGHTS:
        f.write(f"- {h}\n")

# ---------- Unstructured Abstract (<= 250 words!) ----------
ABSTRACT_PLAIN = (
    "Class-conditional (Mondrian) conformal prediction preserves rare-class coverage under imbalance "
    "but degrades under noisy calibration labels. Building on the linear CDF-mixture inversion of "
    "Sesia, Wang, and Tong (2025), we establish five results and benchmark against their published "
    "Algorithm 1 (unconditional), Algorithm 2 (bounded contamination matrix), and Algorithm 8 (PAC). "
    "First, we prove a noise-induced false-inclusion phase transition: under score separation and "
    "continuous wrong-class scores, naive Mondrian maintains zero false inclusion above posterior "
    "purity 1 - alpha, yet converges to at least 1 - alpha/(1 - W_kk) below it (reaching 100% only "
    "with point mass at 1). Second, we state an iff dominance condition with binary Bayes immunity "
    "and K=3 and instance-dependent counterexamples. Third, we prove a fixed-parameter binary Le Cam "
    "sample-complexity lower bound. Fourth, Seq-DIM-CP combines mixture inversion with fixed-sequence "
    "Clopper-Pearson bounds for PAC validity without grid union bounds. Fifth, binary eta_1-invariance "
    "reduces minority-class calibration to bounding only eta_0 alongside the observed noisy prior. "
    "Across 48 OpenML (dataset, model, score) cells, Seq-DIM-CP beats PAC Algorithm 8 on 44/48 FPR "
    "cells (0 losses), while performing comparably to unconditional Algorithm 1 (37 wins, 9 losses). "
    "On bounded-noise intervals, Theorem 5 lowers mean OpenML FPR from 0.868 (Algorithm 2) to 0.457 "
    "(0.564 with estimated prior) and audited CIFAR-10H FPR from 1.000 to 0.277-0.308. Experiments "
    "with three fresh zero-overlap CIFAR-10 classifiers (61.5%-72.8% accuracy) also quantify "
    "real-human instance-dependent bias (+0.012 to +0.039) and show where naive Mondrian yields "
    "smaller multi-class sets."
)
abs_wc = len(ABSTRACT_PLAIN.split())
assert abs_wc <= 250, f"Abstract exceeds 250 words: {abs_wc}"
KEYWORDS = [
    "Conformal prediction",
    "Label noise",
    "Class imbalance",
    "Mondrian calibration",
    "Partial identification",
    "Uncertainty quantification",
]
assert len(KEYWORDS) <= 6

# ---------- SVG Figures (reused inline in PDF + saved standalone in submission_PR/) ----------
def svg_fig1_thm1():
    W_svg, H_svg = 620, 198
    x0, y0, pw, ph = 56, 18, 420, 136
    def sx(w): return x0 + (w - 0.48) / 0.50 * pw
    def sy(v): return y0 + (1.0 - v) * ph
    p = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">']
    p.append(f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fff"/>')
    for gv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        p.append(f'<line x1="{x0}" y1="{sy(gv):.1f}" x2="{x0+pw}" y2="{sy(gv):.1f}" stroke="#e5e7eb" stroke-width="0.8"/>')
        p.append(f'<text x="{x0-6}" y="{sy(gv)+3:.1f}" text-anchor="end" font-size="7.9" fill="#333">{gv:.1f}</text>')
    for wv in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:
        p.append(f'<line x1="{sx(wv):.1f}" y1="{y0}" x2="{sx(wv):.1f}" y2="{y0+ph}" stroke="#f0f2f5" stroke-width="0.7"/>')
        p.append(f'<text x="{sx(wv):.1f}" y="{y0+ph+12}" text-anchor="middle" font-size="7.8" fill="#333">{wv:.2f}</text>')
    p.append(f'<line x1="{sx(0.90):.1f}" y1="{y0}" x2="{sx(0.90):.1f}" y2="{y0+ph}" stroke="#c0392b" stroke-width="1.4" stroke-dasharray="3.5,2.5"/>')
    p.append(f'<text x="{sx(0.90)-4:.1f}" y="{y0+11:.1f}" text-anchor="end" font-size="7.5" fill="#c0392b">W&#x2081;&#x2081; = 1 &minus; &alpha; = 0.90</text>')
    ws = np.linspace(0.49, 0.90, 80)
    pts = ' '.join(f'{sx(w):.1f},{sy(max(0.0, 1.0 - 0.10/(1.0-w))):.1f}' for w in ws) + f' {sx(0.90):.1f},{sy(0.0):.1f} {sx(0.97):.1f},{sy(0.0):.1f}'
    p.append(f'<polyline points="{pts}" fill="none" stroke="#0d3b66" stroke-width="2.2"/>')
    for r in r1.itertuples():
        p.append(f'<circle cx="{sx(r.W11):.1f}" cy="{sy(r.emp_fpr):.1f}" r="3.2" fill="#fff" stroke="#0d3b66" stroke-width="1.5"/>')
    for i, r in enumerate(r4[r4['method'] == 'NaiveMondrian'].itertuples()):
        jx = (i - 3.5) * 2.1
        p.append(f'<polygon points="{sx(r.W11)+jx:.1f},{sy(r.mean_fpr)-3.1:.1f} {sx(r.W11)+jx-2.8:.1f},{sy(r.mean_fpr)+2.3:.1f} {sx(r.W11)+jx+2.8:.1f},{sy(r.mean_fpr)+2.3:.1f}" fill="#c0392b" opacity="0.85"/>')
    lx = x0 + pw + 14
    p += [f'<line x1="{lx}" y1="48" x2="{lx+22}" y2="48" stroke="#0d3b66" stroke-width="2.2"/>',
          f'<text x="{lx+27}" y="51" font-size="7.7" fill="#222">Thm 1: 1 &minus; &alpha;/(1&minus;W&#x2081;&#x2081;)</text>',
          f'<circle cx="{lx+11}" cy="70" r="3.1" fill="#fff" stroke="#0d3b66" stroke-width="1.5"/>',
          f'<text x="{lx+27}" y="73" font-size="7.7" fill="#222">Separated sim. (n=30k)</text>',
          f'<polygon points="{lx+11},89 {lx+8},95 {lx+14},95" fill="#c0392b" opacity="0.85"/>',
          f'<text x="{lx+27}" y="95" font-size="7.7" fill="#222">8 OpenML Naive FPRs</text>',
          f'<text x="{lx+27}" y="106" font-size="7.2" fill="#555">(floor = 0.300; q=1 is 0%)</text>',
          f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#222" stroke-width="0.9"/>',
          f'<text x="{x0+pw/2}" y="{y0+ph+27}" text-anchor="middle" font-size="8.8" fill="#111">Posterior purity W&#x2081;&#x2081; = P(Y = 1 | Y&#771; = 1)</text>',
          f'<text x="15" y="{y0+ph/2}" text-anchor="middle" font-size="8.8" fill="#111" transform="rotate(-90 15 {y0+ph/2})">Wrong-class FPR P(1 &isin; C(X) | Y = 0)</text></svg>']
    return '\n'.join(p)

def svg_fig2_scaling():
    W_svg, H_svg = 620, 198
    x0, y0, pw, ph = 56, 16, 412, 136
    lmin, lmax = math.log10(1300), math.log10(40000)
    def sx(n): return x0 + (math.log10(n) - lmin) / (lmax - lmin) * pw
    def sy(v): return y0 + (1.0 - v) * ph
    p = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">',
         f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fff"/>']
    for gv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        p += [f'<line x1="{x0}" y1="{sy(gv):.1f}" x2="{x0+pw}" y2="{sy(gv):.1f}" stroke="#e5e7eb" stroke-width="0.8"/>',
              f'<text x="{x0-6}" y="{sy(gv)+3:.1f}" text-anchor="end" font-size="7.8" fill="#333">{gv:.2f}</text>']
    for nv in [1500, 3000, 5000, 10000, 20000, 35000]:
        p += [f'<line x1="{sx(nv):.1f}" y1="{y0}" x2="{sx(nv):.1f}" y2="{y0+ph}" stroke="#f0f2f5" stroke-width="0.7"/>',
              f'<text x="{sx(nv):.1f}" y="{y0+ph+12}" text-anchor="middle" font-size="7.7" fill="#333">{nv:,}</text>']
    p += [f'<line x1="{x0}" y1="{sy(0.65):.1f}" x2="{x0+pw}" y2="{sy(0.65):.1f}" stroke="#7f8c8d" stroke-width="1.0" stroke-dasharray="2,2"/>',
          f'<line x1="{sx(4237):.1f}" y1="{y0}" x2="{sx(4237):.1f}" y2="{y0+ph}" stroke="#555" stroke-width="1.1" stroke-dasharray="3,2.5"/>',
          f'<text x="{sx(4237)+4:.1f}" y="{y0+ph-5:.1f}" font-size="7.2" fill="#333">Thm 3 LB (n=4,237)</text>']
    for i, (key, lbl, col, dash, sw) in enumerate([
        ('NaiveMondrian',  'Naive Mondrian (floor 0.65)', '#7f8c8d', '5,3',   1.7),
        ('Sesia2024_Alg8', 'Sesia Alg 8 (PAC, &delta;)',  '#c0392b', '',      1.9),
        ('Sesia2024_Alg1', 'Sesia Alg 1 (uncond.)',       '#d35400', '2.5,2', 1.7),
        ('SeqDIM_EstPi',   'Seq-DIM (est. &pi;&#x0303;&#x2081;)', '#2e86ab', '4,2', 1.8),
        ('SeqDIM_Opt',     'Seq-DIM (PAC, &delta;)',      '#0d3b66', '',      2.2),
    ]):
        sub = r2[r2['method'] == key].sort_values('n')
        pts = ' '.join(f'{sx(r.n):.1f},{sy(r.mean_fpr):.1f}' for r in sub.itertuples())
        da = f'stroke-dasharray="{dash}"' if dash else ''
        p.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}" {da}/>')
        for r in sub.itertuples():
            p.append(f'<circle cx="{sx(r.n):.1f}" cy="{sy(r.mean_fpr):.1f}" r="2.4" fill="{col}"/>')
        ly = y0 + 22 + i * 20
        p += [f'<line x1="{x0+pw+12}" y1="{ly}" x2="{x0+pw+34}" y2="{ly}" stroke="{col}" stroke-width="{sw}" {da}/>',
              f'<circle cx="{x0+pw+23}" cy="{ly}" r="2.1" fill="{col}"/>',
              f'<text x="{x0+pw+39}" y="{ly+3}" font-size="7.7" fill="#222">{lbl}</text>']
    p += [f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#222" stroke-width="0.9"/>',
          f'<text x="{x0+pw/2}" y="{y0+ph+27}" text-anchor="middle" font-size="8.8" fill="#111">Noisy calibration sample size n (log scale)</text>',
          f'<text x="15" y="{y0+ph/2}" text-anchor="middle" font-size="8.8" fill="#111" transform="rotate(-90 15 {y0+ph/2})">False-inclusion rate P(1 &isin; C(X) | Y=0)</text></svg>']
    return '\n'.join(p)

def svg_fig3_thm5():
    W_svg, H_svg = 620, 174
    p = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">',
         f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fff"/>']
    ox, oy, pw, ph = 52, 22, 226, 112
    p.append(f'<text x="{ox+pw/2}" y="13" text-anchor="middle" font-size="9.2" font-weight="bold" fill="#111">A. &eta;&#x2081;-Invariance (given only &eta;&#x2080;=0.02)</text>')
    for gv in [0.0, 0.5, 0.9, 1.0]:
        gy = oy + (1.0 - gv) * ph
        p += [f'<line x1="{ox}" y1="{gy:.1f}" x2="{ox+pw}" y2="{gy:.1f}" stroke="{"#c0392b" if gv==0.9 else "#e5e7eb"}" stroke-width="0.9" {"stroke-dasharray=\"3,2\"" if gv==0.9 else ""}/>',
              f'<text x="{ox-5}" y="{gy+3:.1f}" text-anchor="end" font-size="7.4" fill="#333">{gv:.1f}</text>']
    e1r = e3b[e3b['test'].str.startswith('Eta1Inv')]
    for i, r in enumerate(e1r.itertuples()):
        cx = ox + (i + 0.5) * (pw / len(e1r))
        p += [f'<rect x="{cx-19:.1f}" y="{oy+ph-r.mean_cov*ph:.1f}" width="18" height="{r.mean_cov*ph:.1f}" fill="#5b8fb9"/>',
              f'<rect x="{cx+1:.1f}" y="{oy+ph-r.p_valid*ph:.1f}" width="18" height="{r.p_valid*ph:.1f}" fill="#0d3b66"/>',
              f'<text x="{cx:.1f}" y="{oy+ph+11}" text-anchor="middle" font-size="7.5" fill="#222">&eta;&#x2081;={r.test.split("=")[1]}</text>']
    p.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="none" stroke="#222" stroke-width="0.8"/>')
    ox2, oy2, pw2, ph2 = 344, 22, 250, 112
    p.append(f'<text x="{ox2+pw2/2}" y="13" text-anchor="middle" font-size="9.2" font-weight="bold" fill="#111">B. Unknown &eta;&#x2080; &isin; [0.01, 0.03]: P(Cov &ge; 0.90)</text>')
    for gv in [0.0, 0.5, 0.95]:
        gy = oy2 + (1.0 - gv) * ph2
        p += [f'<line x1="{ox2}" y1="{gy:.1f}" x2="{ox2+pw2}" y2="{gy:.1f}" stroke="{"#c0392b" if gv==0.95 else "#e5e7eb"}" stroke-width="0.9" {"stroke-dasharray=\"3,2\"" if gv==0.95 else ""}/>',
              f'<text x="{ox2-5}" y="{gy+3:.1f}" text-anchor="end" font-size="7.4" fill="#333">{gv:.2f}</text>']
    for i, te0 in enumerate(['0.01', '0.02', '0.03']):
        cx = ox2 + (i + 0.5) * (pw2 / 3)
        sub = e3b[e3b['test'] == f'Box_trueE0={te0}']
        vm = float(sub[sub['method'] == 'Midpoint(0.02)']['p_valid'].iloc[0])
        vb = float(sub[sub['method'] == 'PartID[0.01,0.03]']['p_valid'].iloc[0])
        p += [f'<rect x="{cx-21:.1f}" y="{oy2+ph2-max(1.5,vm*ph2):.1f}" width="20" height="{max(1.5,vm*ph2):.1f}" fill="#c0392b"/>',
              f'<text x="{cx-11:.1f}" y="{oy2+ph2-max(1.5,vm*ph2)-3:.1f}" text-anchor="middle" font-size="7.0" fill="#c0392b">{vm:.2f}</text>',
              f'<rect x="{cx+1:.1f}" y="{oy2+ph2-vb*ph2:.1f}" width="20" height="{vb*ph2:.1f}" fill="#0d3b66"/>',
              f'<text x="{cx+11:.1f}" y="{oy2+ph2-vb*ph2-3:.1f}" text-anchor="middle" font-size="7.0" fill="#0d3b66">{vb:.3f}</text>',
              f'<text x="{cx:.1f}" y="{oy2+ph2+11}" text-anchor="middle" font-size="7.5" fill="#222">true &eta;&#x2080;={te0}</text>']
    p.append(f'<rect x="{ox2}" y="{oy2}" width="{pw2}" height="{ph2}" fill="none" stroke="#222" stroke-width="0.8"/>')
    for lx, col, txt in [(58, '#5b8fb9', 'Mean cov. (A)'), (158, '#0d3b66', 'P(Cov &ge; 0.90) / PartID (A, B)'), (348, '#c0392b', 'Naive Midpoint(0.02) (B) / target line')]:
        p += [f'<rect x="{lx}" y="155" width="10" height="7" fill="{col}"/>', f'<text x="{lx+14}" y="162" font-size="7.6" fill="#222">{txt}</text>']
    p.append('</svg>')
    return '\n'.join(p)

def svg_fig4_real():
    dsets = ['pendigits_9', 'letter_A', 'page-blocks', 'optdigits_8', 'bank_mkt', 'satimage_c4', 'wine_white_hi', 'mammography']
    short = ['pendigits', 'letter_A', 'page-blk', 'optdigits', 'bank_mkt', 'satimage', 'wine_hi', 'mammogr.']
    methods = [('OracleClean', 'Oracle', '#7f8c8d'), ('NaiveMondrian', 'Naive', '#e67e22'),
               ('Sesia2024_Alg8', 'Sesia Alg 8 (PAC)', '#c0392b'), ('Sesia2024_Alg1', 'Sesia Alg 1 (uncond.)', '#2e86ab'),
               ('SeqDIM_Opt', 'Seq-DIM (PAC)', '#0d3b66')]
    W_svg, H_svg = 660, 194
    ox, oy, pw, ph = 50, 14, 592, 134
    p = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">',
         f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fff"/>']
    for gv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gy = oy + (1.0 - gv) * ph
        p += [f'<line x1="{ox}" y1="{gy:.1f}" x2="{ox+pw}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="0.8"/>',
              f'<text x="{ox-5}" y="{gy+3:.1f}" text-anchor="end" font-size="7.8" fill="#333">{gv:.2f}</text>']
    p.append(f'<line x1="{ox}" y1="{oy+(1-0.30)*ph:.1f}" x2="{ox+pw}" y2="{oy+(1-0.30)*ph:.1f}" stroke="#555" stroke-width="0.9" stroke-dasharray="3,2"/>')
    slot = pw / len(dsets); bw = 9.5
    for di, ds in enumerate(dsets):
        cx = ox + (di + 0.5) * slot
        sub = r4[r4['dataset'] == ds].set_index('method')
        for mi, (mk, _, col) in enumerate(methods):
            v = float(sub.loc[mk, 'mean_fpr']); h = max(1.0, v * ph)
            p.append(f'<rect x="{cx+(mi-2.5)*(bw+1.4):.1f}" y="{oy+ph-h:.1f}" width="{bw}" height="{h:.1f}" fill="{col}"/>')
        p.append(f'<text x="{cx:.1f}" y="{oy+ph+11}" text-anchor="middle" font-size="7.6" fill="#222">{short[di]}</text>')
    p += [f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="none" stroke="#222" stroke-width="0.8"/>',
          f'<text x="14" y="{oy+ph/2}" text-anchor="middle" font-size="8.4" fill="#111" transform="rotate(-90 14 {oy+ph/2})">False-inclusion rate P(1 &isin; C(X) | Y=0)</text>']
    lx = 72
    for _, lbl, col in methods:
        p += [f'<rect x="{lx}" y="178" width="10" height="7" fill="{col}"/>', f'<text x="{lx+13}" y="184" font-size="7.7" fill="#222">{lbl}</text>']
        lx += 92 if len(lbl) < 12 else 124
    p.append('</svg>')
    return '\n'.join(p)

def svg_fig5_box_sens():
    """NEW Figure 5: PR-3 eta_0 box-width sensitivity curve (mean FPR across 4 OpenML datasets)."""
    W_svg, H_svg = 620, 186
    x0, y0, pw, ph = 56, 16, 396, 126
    def sx(w): return x0 + (w / 0.50) * pw
    def sy(v): return y0 + (1.0 - v) * ph
    p = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">',
         f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fff"/>']
    for gv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        p += [f'<line x1="{x0}" y1="{sy(gv):.1f}" x2="{x0+pw}" y2="{sy(gv):.1f}" stroke="#e5e7eb" stroke-width="0.8"/>',
              f'<text x="{x0-6}" y="{sy(gv)+3:.1f}" text-anchor="end" font-size="7.8" fill="#333">{gv:.2f}</text>']
    for wv in [0.0, 0.1, 0.2, 0.3, 0.5]:
        p += [f'<line x1="{sx(wv):.1f}" y1="{y0}" x2="{sx(wv):.1f}" y2="{y0+ph}" stroke="#f0f2f5" stroke-width="0.7"/>',
              f'<text x="{sx(wv):.1f}" y="{y0+ph+12}" text-anchor="middle" font-size="7.8" fill="#333">&plusmn;{int(wv*100)}%</text>']
    gp3 = pr3.groupby(['box_width', 'method'])['mean_fpr'].mean().unstack()
    for i, (mk, lbl, col, dash, sw) in enumerate([
        ('Sesia2024_Alg2',   'Sesia Alg 2 (uncond., &alpha;V=0)', '#c0392b', '', 2.2),
        ('SeqDIM_PartID_EP', 'Seq-DIM PartID (est. &pi;&#x0303;&#x2081;)', '#2e86ab', '4,2', 2.0),
        ('SeqDIM_PartID_KP', 'Seq-DIM PartID (known &pi;&#x0303;&#x2081;)', '#0d3b66', '', 2.3),
    ]):
        pts = ' '.join(f'{sx(w):.1f},{sy(float(gp3.loc[w, mk])):.1f}' for w in gp3.index)
        da = f'stroke-dasharray="{dash}"' if dash else ''
        p.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}" {da}/>')
        for w in gp3.index:
            val = float(gp3.loc[w, mk])
            p.append(f'<circle cx="{sx(w):.1f}" cy="{sy(val):.1f}" r="2.9" fill="{col}"/>')
            if w in (0.1, 0.2, 0.3) and mk != 'SeqDIM_PartID_EP':
                dy = -6 if mk == 'Sesia2024_Alg2' else 11
                p.append(f'<text x="{sx(w):.1f}" y="{sy(val)+dy:.1f}" text-anchor="middle" font-size="6.9" fill="{col}">{val:.2f}</text>')
        ly = y0 + 36 + i * 24
        p += [f'<line x1="{x0+pw+14}" y1="{ly}" x2="{x0+pw+36}" y2="{ly}" stroke="{col}" stroke-width="{sw}" {da}/>',
              f'<circle cx="{x0+pw+25}" cy="{ly}" r="2.4" fill="{col}"/>',
              f'<text x="{x0+pw+41}" y="{ly+3}" font-size="7.6" fill="#222">{lbl}</text>']
    p += [f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#222" stroke-width="0.9"/>',
          f'<text x="{x0+pw/2}" y="{y0+ph+27}" text-anchor="middle" font-size="8.6" fill="#111">Relative half-width of &eta;&#x2080; uncertainty box [ (1&minus;w)&eta;&#x2080;, (1+w)&eta;&#x2080; ]</text>',
          f'<text x="15" y="{y0+ph/2}" text-anchor="middle" font-size="8.6" fill="#111" transform="rotate(-90 15 {y0+ph/2})">Mean FPR (4 OpenML sets)</text></svg>']
    return '\n'.join(p)

def svg_fig6_cifar10h():
    W_svg, H_svg = 650, 184
    p = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">',
         f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fff"/>']
    # Panel A: Fresh 2-MLP K=10 set size across (0.10, 0.05) x (1-p, APS, RAPS)
    ox, oy, pw, ph = 46, 22, 276, 112
    p.append(f'<text x="{ox+pw/2}" y="13" text-anchor="middle" font-size="9.0" font-weight="bold" fill="#111">A. CIFAR-10H (72.8% MLP) K=10 Set Size</text>')
    for gv in [0, 2, 4, 6, 8, 10]:
        gy = oy + (1.0 - gv / 10.0) * ph
        p += [f'<line x1="{ox}" y1="{gy:.1f}" x2="{ox+pw}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="0.8"/>',
              f'<text x="{ox-5}" y="{gy+3:.1f}" text-anchor="end" font-size="7.3" fill="#333">{gv}</text>']
    cfgs = [(0.10, '1-p'), (0.10, 'RAPS'), (0.05, '1-p'), (0.05, 'APS'), (0.05, 'RAPS')]
    methods_a = [('OracleClean', '#7f8c8d'), ('NaiveMondrian', '#e67e22'), ('Sesia2024_Alg8', '#c0392b'), ('Sesia2024_Alg1', '#2e86ab'), ('SeqDIM_Opt', '#0d3b66')]
    slot = pw / len(cfgs); bw = 7.6
    for ci, (al, sc) in enumerate(cfgs):
        cx = ox + (ci + 0.5) * slot
        sub = pr2[(pr2['model'] == 'MLP_2seed') & (pr2['alpha'] == al) & (pr2['score'] == sc)].set_index('method')
        for mi, (mk, col) in enumerate(methods_a):
            val = float(sub.loc[mk, 'mean_set_size']); h = max(1.2, (val / 10.0) * ph)
            p.append(f'<rect x="{cx+(mi-2.5)*(bw+1.0):.1f}" y="{oy+ph-h:.1f}" width="{bw}" height="{h:.1f}" fill="{col}"/>')
        p += [f'<text x="{cx:.1f}" y="{oy+ph+10}" text-anchor="middle" font-size="6.9" fill="#222">&alpha;={al:.2f}</text>',
              f'<text x="{cx:.1f}" y="{oy+ph+19}" text-anchor="middle" font-size="6.7" fill="#444">{sc}</text>']
    p.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="none" stroke="#222" stroke-width="0.8"/>')
    # Panel B: Audited dog_rare5 FPR (Alg 2 vs PartID)
    ox2, oy2, pw2, ph2 = 374, 22, 250, 112
    p.append(f'<text x="{ox2+pw2/2}" y="13" text-anchor="middle" font-size="9.0" font-weight="bold" fill="#111">B. Audited-&eta;&#x2080; dog_rare5 FPR (Alg 2 vs. PartID)</text>')
    for gv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gy = oy2 + (1.0 - gv) * ph2
        p += [f'<line x1="{ox2}" y1="{gy:.1f}" x2="{ox2+pw2}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="0.8"/>',
              f'<text x="{ox2-5}" y="{gy+3:.1f}" text-anchor="end" font-size="7.3" fill="#333">{gv:.2f}</text>']
    ms = [500, 1000, 2000]; slot2 = pw2 / 3; bw2 = 17.0
    for i, mv in enumerate(ms):
        cx = ox2 + (i + 0.5) * slot2
        sub = fc_aud[fc_aud['m_audit_neg'] == mv].set_index('method')
        ehi = float(sub['mean_e_hi'].iloc[0])
        for mi, (mk, col) in enumerate([('Sesia2024_Alg2_KP', '#c0392b'), ('SeqDIM_PartID_KP', '#2e86ab'), ('SeqDIM_PartID_EP', '#0d3b66')]):
            val = float(sub.loc[mk, 'mean_fpr']); h = max(1.2, val * ph2)
            bx = cx + (mi - 1.5) * (bw2 + 2.0)
            p += [f'<rect x="{bx:.1f}" y="{oy2+ph2-h:.1f}" width="{bw2}" height="{h:.1f}" fill="{col}"/>',
                  f'<text x="{bx+bw2/2:.1f}" y="{oy2+ph2-h-2.5:.1f}" text-anchor="middle" font-size="6.3" fill="{col}">{val:.2f}</text>']
        p += [f'<text x="{cx:.1f}" y="{oy2+ph2+10}" text-anchor="middle" font-size="7.2" fill="#222">m={mv:,}</text>',
              f'<text x="{cx:.1f}" y="{oy2+ph2+19}" text-anchor="middle" font-size="6.7" fill="#444">(e_hi={ehi*100:.2f}%)</text>']
    p.append(f'<rect x="{ox2}" y="{oy2}" width="{pw2}" height="{ph2}" fill="none" stroke="#222" stroke-width="0.8"/>')
    for lx, col, txt in [(24, '#7f8c8d', 'Oracle'), (69, '#e67e22', 'Naive'), (112, '#c0392b', 'Alg 8 (A) / Alg 2 (B)'), (212, '#2e86ab', 'Alg 1 (A) / PartID-KP (B)'), (338, '#0d3b66', 'Seq-DIM (A) / PartID-EP (B)')]:
        p += [f'<rect x="{lx}" y="166" width="9" height="7" fill="{col}"/>', f'<text x="{lx+12}" y="172" font-size="7.2" fill="#222">{txt}</text>']
    p.append('</svg>')
    return '\n'.join(p)

# Save standalone SVG figures for submission_PR/
figs = {
    'fig1_thm1.svg': svg_fig1_thm1(),
    'fig2_scaling.svg': svg_fig2_scaling(),
    'fig3_thm5.svg': svg_fig3_thm5(),
    'fig4_openml.svg': svg_fig4_real(),
    'fig5_box_sensitivity.svg': svg_fig5_box_sens(),
    'fig6_cifar10h.svg': svg_fig6_cifar10h(),
}
for fn, content in figs.items():
    with open(os.path.join(SUB, fn), 'w', encoding='utf-8') as f:
        f.write(content)

# ---------- Mandatory Graphical Abstract (1328 x 531 px) ----------
def build_graphical_abstract():
    # Crisp 3-panel summary diagram
    gp3 = pr3.groupby(['box_width', 'method'])['mean_fpr'].mean().unstack()
    # Panel 1: Thm 1 mini curve
    def s1x(w): return 62 + (w - 0.50) / 0.45 * 300
    def s1y(v): return 372 - v * 210
    ws = np.linspace(0.50, 0.90, 50)
    t1_pts = ' '.join(f'{s1x(w):.1f},{s1y(max(0, 1-0.1/(1-w))):.1f}' for w in ws) + f' {s1x(0.90):.1f},{s1y(0):.1f} {s1x(0.95):.1f},{s1y(0):.1f}'
    # Panel 2: Box-width curve (PR-3)
    def s2x(w): return 504 + (w / 0.50) * 310
    def s2y(v): return 372 - v * 210
    p2_a2 = ' '.join(f'{s2x(w):.1f},{s2y(float(gp3.loc[w, "Sesia2024_Alg2"])):.1f}' for w in gp3.index)
    p2_kp = ' '.join(f'{s2x(w):.1f},{s2y(float(gp3.loc[w, "SeqDIM_PartID_KP"])):.1f}' for w in gp3.index)
    p2_ep = ' '.join(f'{s2x(w):.1f},{s2y(float(gp3.loc[w, "SeqDIM_PartID_EP"])):.1f}' for w in gp3.index)
    # Panel 3: Bars for K=10 CIFAR-10H a=0.05 (MLP 1-p) & OpenML 48-cell wins
    ga_svg = f'''<svg viewBox="0 0 1328 531" width="1328" height="531" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">
  <rect x="0" y="0" width="1328" height="531" fill="#ffffff"/>
  <rect x="0" y="0" width="1328" height="84" fill="#0d3b66"/>
  <text x="664" y="38" text-anchor="middle" font-size="25" font-weight="bold" fill="#ffffff">Noise-Induced False-Inclusion Phase Transition in Class-Conditional Conformal Prediction</text>
  <text x="664" y="66" text-anchor="middle" font-size="16" fill="#dce7f2">Sharp Naive Failure Limit  &middot;  Fixed-Sequence Clopper-Pearson (Seq-DIM-CP)  &middot;  Binary &eta;&#x2081;-Invariance (Theorem 5)</text>

  <!-- Panel 1 -->
  <rect x="28" y="106" width="386" height="346" rx="8" fill="#f9fafc" stroke="#cfd8e3" stroke-width="1.5"/>
  <text x="221" y="136" text-anchor="middle" font-size="18" font-weight="bold" fill="#0d3b66">1. Theorem 1: Sharp Barrier</text>
  <line x1="62" y1="372" x2="362" y2="372" stroke="#222" stroke-width="1.5"/>
  <line x1="62" y1="162" x2="62" y2="372" stroke="#222" stroke-width="1.5"/>
  <line x1="{s1x(0.90):.1f}" y1="162" x2="{s1x(0.90):.1f}" y2="372" stroke="#c0392b" stroke-width="2" stroke-dasharray="6,4"/>
  <polyline points="{t1_pts}" fill="none" stroke="#0d3b66" stroke-width="4"/>
  <text x="212" y="400" text-anchor="middle" font-size="14" fill="#333">Posterior Purity W&#x2081;&#x2081; (&alpha;=0.10)</text>
  <text x="221" y="430" text-anchor="middle" font-size="15" font-weight="bold" fill="#c0392b">FPR &rarr; 1 &minus; &alpha; / (1 &minus; W&#x2081;&#x2081;) below 0.90</text>
  <text x="155" y="190" font-size="13" fill="#0d3b66">e.g. W&#x2081;&#x2081;=0.857 &rArr; 0.30</text>
  <text x="155" y="210" font-size="13" fill="#555">&pi;&#x2081;=1% &rArr; &eta;&#x2080;* = 0.112%</text>

  <!-- Panel 2 -->
  <rect x="444" y="106" width="424" height="346" rx="8" fill="#f9fafc" stroke="#cfd8e3" stroke-width="1.5"/>
  <text x="656" y="136" text-anchor="middle" font-size="18" font-weight="bold" fill="#0d3b66">2. Theorem 5 vs. Bounded-V Alg 2</text>
  <line x1="504" y1="372" x2="814" y2="372" stroke="#222" stroke-width="1.5"/>
  <line x1="504" y1="162" x2="504" y2="372" stroke="#222" stroke-width="1.5"/>
  <polyline points="{p2_a2}" fill="none" stroke="#c0392b" stroke-width="4"/>
  <polyline points="{p2_ep}" fill="none" stroke="#2e86ab" stroke-width="3.5" stroke-dasharray="8,5"/>
  <polyline points="{p2_kp}" fill="none" stroke="#0d3b66" stroke-width="4"/>
  <text x="659" y="400" text-anchor="middle" font-size="14" fill="#333">&eta;&#x2080; Uncertainty Box Half-Width (&plusmn;0% to &plusmn;50%)</text>
  <text x="656" y="430" text-anchor="middle" font-size="15" font-weight="bold" fill="#0d3b66">FPR at &plusmn;30%: 0.23 vs. 0.78 (Alg 2)</text>
  <text x="580" y="196" font-size="13" font-weight="bold" fill="#c0392b">Sesia Alg 2</text>
  <text x="545" y="280" font-size="13" font-weight="bold" fill="#2e86ab">PartID (est. &pi;&#x0303;&#x2081;)</text>
  <text x="640" y="358" font-size="13" font-weight="bold" fill="#0d3b66">PartID (known &pi;&#x0303;&#x2081;)</text>

  <!-- Panel 3 -->
  <rect x="898" y="106" width="402" height="346" rx="8" fill="#f9fafc" stroke="#cfd8e3" stroke-width="1.5"/>
  <text x="1099" y="136" text-anchor="middle" font-size="18" font-weight="bold" fill="#0d3b66">3. CIFAR-10H &amp; OpenML Gains</text>
  <text x="935" y="185" font-size="16" font-weight="bold" fill="#222">48 OpenML cells vs. PAC Alg 8:</text>
  <text x="935" y="214" font-size="23" font-weight="bold" fill="#0d3b66">44 wins &middot; 4 ties &middot; 0 losses</text>
  <line x1="935" y1="236" x2="1265" y2="236" stroke="#d0d7de" stroke-width="1.5"/>
  <text x="935" y="268" font-size="16" font-weight="bold" fill="#222">Fresh CIFAR-10H K=10 (&alpha;=0.05):</text>
  <rect x="935" y="286" width="270" height="30" fill="#c0392b" rx="3"/>
  <text x="945" y="307" font-size="15" fill="#fff" font-weight="bold">Alg 8 (PAC): 10.00 (100% q=1)</text>
  <rect x="935" y="328" width="90" height="30" fill="#0d3b66" rx="3"/>
  <text x="1036" y="349" font-size="15" fill="#0d3b66" font-weight="bold">Seq-DIM: 3.32 (0% q=1)</text>
  <rect x="935" y="370" width="79" height="30" fill="#e67e22" rx="3"/>
  <text x="1025" y="391" font-size="15" fill="#b35900" font-weight="bold">Naive: 2.92 (mild noise)</text>
  <text x="1099" y="430" text-anchor="middle" font-size="14" fill="#555">Audited dog_rare5: 0.28 vs. 1.00 (Alg 2)</text>

  <text x="664" y="494" text-anchor="middle" font-size="15" fill="#444">Aman Githala  &middot;  Computer Science, Faculty of Technology, University of Delhi  &middot;  Zero-overlap benchmarks on OpenML &amp; CIFAR-10H</text>
</svg>'''
    ga_svg_path = os.path.join(SUB, 'graphical_abstract.svg')
    ga_html_path = os.path.join(SCRATCH, 'ga.html')
    ga_png_path = os.path.join(SUB, 'graphical_abstract.png')
    with open(ga_svg_path, 'w', encoding='utf-8') as f:
        f.write(ga_svg)
    with open(ga_html_path, 'w', encoding='utf-8') as f:
        f.write(f'<!DOCTYPE html><html><body style="margin:0;padding:0;overflow:hidden;background:#fff;">{ga_svg}</body></html>')
    subprocess.run([CHROME, '--headless', '--disable-gpu', '--no-sandbox', '--window-size=1328,531',
                    f'--screenshot={ga_png_path}', f'file://{ga_html_path}'],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

build_graphical_abstract()

# ---------- Build HTML Tables directly from CSVs ----------
tbl1_html = '\n'.join(
    f'<tr><td>{pi1:.3f}</td><td>{(0.10/0.90)*(pi1/(1-pi1))*100:.3f}% ({(0.10/0.90)*(pi1/(1-pi1))*1000:.2f} / 1,000)</td>'
    f'<td>{(0.05/0.95)*(pi1/(1-pi1))*100:.3f}% ({(0.05/0.95)*(pi1/(1-pi1))*1000:.2f} / 1,000)</td></tr>'
    for pi1 in [0.10, 0.05, 0.02, 0.01, 0.005]
)
tbl2_html = '\n'.join(
    f'<tr><td>{nv:,}</td>'
    + ''.join(f'<td>{sub.loc[m,"mean_fpr"]:.3f} ({sub.loc[m,"q_eq1"]*100:.0f}%)</td>'
              for m in ['NaiveMondrian', 'Sesia2024_Alg8', 'Sesia2024_Alg1', 'SeqDIM_EstPi', 'SeqDIM_Opt'])
    + f'<td>{sub.loc["SeqDIM_Opt","p_valid"]:.2f}</td></tr>'
    for nv in sorted(r2['n'].unique())
    for sub in [r2[r2['n'] == nv].set_index('method')]
)
tbl3a_html = '\n'.join(
    f'<tr><td><code>{r.method}</code></td><td>{r.mean_cov:.4f}</td><td>{r.p_valid:.2f}</td><td>{r.mean_fpr:.4f}</td><td>{r.frac_all_incl:.2f}</td></tr>'
    for r in r3.itertuples()
)
dset_order = ['pendigits_9', 'letter_A', 'page-blocks', 'optdigits_8', 'bank_mkt', 'satimage_c4', 'wine_white_hi', 'mammography']
t3b = []
for ds in dset_order:
    sub = r4[r4['dataset'] == ds].set_index('method'); r0 = sub.iloc[0]
    t3b.append(f'<tr><td><code>{ds}</code></td><td>{int(r0.n):,}</td><td>{r0.pi1*100:.2f}%</td><td>{sub.loc["Marginal","mean_cov"]:.3f}</td>'
               + ''.join(f'<td>{sub.loc[m,"mean_fpr"]:.3f} ({sub.loc[m,"q_eq1"]*100:.0f}%)</td>' for m in ['NaiveMondrian', 'Sesia2024_Alg8', 'Sesia2024_Alg1', 'SeqDIM_Opt'])
               + f'<td>{sub.loc["SeqDIM_Opt","mean_cov"]:.3f}</td></tr>')
gm4 = r4.groupby('method')[['mean_cov', 'mean_fpr', 'q_eq1']].mean()
t3b.append(f'<tr class="sep"><td>Mean (8 sets)</td><td>&ndash;</td><td>&ndash;</td><td>{gm4.loc["Marginal","mean_cov"]:.3f}</td>'
           + ''.join(f'<td>{gm4.loc[m,"mean_fpr"]:.3f} ({gm4.loc[m,"q_eq1"]*100:.1f}%)</td>' for m in ['NaiveMondrian', 'Sesia2024_Alg8', 'Sesia2024_Alg1', 'SeqDIM_Opt'])
           + f'<td>{gm4.loc["SeqDIM_Opt","mean_cov"]:.3f}</td></tr>')
tbl3b_html = '\n'.join(t3b)

t3c = []
for ds in dset_order:
    sub = a2o[a2o['dataset'] == ds].set_index('method')
    t3c.append(f'<tr><td><code>{ds}</code></td><td>{sub.loc["Sesia2024_Alg2","mean_fpr"]:.3f} ({sub.loc["Sesia2024_Alg2","q_eq1"]*100:.0f}%)</td>'
               f'<td>{sub.loc["Sesia2024_Alg2","mean_cov"]:.3f}</td><td>{sub.loc["SeqDIM_PartID_KnownPi","mean_fpr"]:.3f} ({sub.loc["SeqDIM_PartID_KnownPi","q_eq1"]*100:.0f}%)</td>'
               f'<td>{sub.loc["SeqDIM_PartID_EstPi","mean_fpr"]:.3f} ({sub.loc["SeqDIM_PartID_EstPi","q_eq1"]*100:.0f}%)</td>'
               f'<td>{sub.loc["SeqDIM_PartID_EstPi","mean_cov"]:.3f}</td></tr>')
ga2 = a2o.groupby('method')[['mean_cov', 'mean_fpr', 'q_eq1']].mean()
t3c.append(f'<tr class="sep"><td>Mean (8 sets)</td><td>{ga2.loc["Sesia2024_Alg2","mean_fpr"]:.3f} ({ga2.loc["Sesia2024_Alg2","q_eq1"]*100:.1f}%)</td>'
           f'<td>{ga2.loc["Sesia2024_Alg2","mean_cov"]:.3f}</td><td>{ga2.loc["SeqDIM_PartID_KnownPi","mean_fpr"]:.3f} ({ga2.loc["SeqDIM_PartID_KnownPi","q_eq1"]*100:.1f}%)</td>'
           f'<td>{ga2.loc["SeqDIM_PartID_EstPi","mean_fpr"]:.3f} ({ga2.loc["SeqDIM_PartID_EstPi","q_eq1"]*100:.1f}%)</td>'
           f'<td>{ga2.loc["SeqDIM_PartID_EstPi","mean_cov"]:.3f}</td></tr>')
tbl3c_html = '\n'.join(t3c)

# Table 4: COMPLETE PR-1 satimage 9 cells (Model x {1-p, APS, RAPS}) vs REAL Alg 1 & Alg 8 + singleton rate!
t4 = []
for fam in ['XGBoost', 'LogReg', 'MLP']:
    for sc in ['1-p', 'APS', 'RAPS']:
        sub = pr1[(pr1['model'] == fam) & (pr1['score'] == sc)].set_index('method')
        nm, a8, a1, sq = sub.loc['NaiveMondrian'], sub.loc['Sesia2024_Alg8'], sub.loc['Sesia2024_Alg1'], sub.loc['SeqDIM_Opt']
        t4.append(f'<tr><td>{fam}</td><td><code>{sc}</code></td><td>{nm.mean_set_size:.2f} ({nm.singleton_rate*100:.0f}%)</td>'
                  f'<td>{a8.mean_set_size:.2f} ({a8.q_eq1*100:.1f}%)</td><td>{a1.mean_set_size:.2f} ({a1.q_eq1*100:.1f}%)</td>'
                  f'<td>{sq.mean_set_size:.2f} ({sq.singleton_rate*100:.0f}%, {sq.q_eq1*100:.1f}%)</td><td>{sq.cls3_cov:.3f}</td></tr>')
tbl4_html = '\n'.join(t4)

diag_map = fc_diag.set_index('cls')
tbl5_html = '\n'.join(
    f'<tr><td style="white-space:nowrap;"><code>{ck}</code></td><td style="white-space:nowrap;">{r0.pi1:.2f} / {r0.alpha:.2f}</td>'
    f'<td>{r0.W11:.3f}</td><td>{sub.loc["NaiveMondrian","mean_fpr"]:.3f}</td><td>{sub.loc["Sesia2024_Alg8","mean_fpr"]:.3f}</td>'
    f'<td>{sub.loc["Sesia2024_Alg1","mean_fpr"]:.3f}</td><td>{sub.loc["SeqDIM_Opt","mean_fpr"]:.3f}</td>'
    f'<td>{sub.loc["SeqDIM_Opt","mean_cov"]:.3f}</td><td>{float(diag_map.loc[ck.replace("_rare5",""),"eq1_bias"]):+.3f}*</td></tr>'
    for ck in ['bird', 'cat', 'dog', 'horse', 'bird_rare5', 'cat_rare5', 'dog_rare5']
    for sub in [fc_bin[fc_bin['cls'] == ck].set_index('method')]
    for r0 in [sub.iloc[0]]
)

# Table 6: PR-2 3 fresh zero-overlap CIFAR-10H vision backbones (NOW includes Naive Worst Avg Cls!)
t6 = []
for fam, flbl, acc_txt in [('LinearLR', 'LinearLR', '61.5%'), ('NystroemRBF', 'Nystr&ouml;m-RBF', '65.4%'), ('MLP_2seed', '2-MLP ens.', '72.8%')]:
    sub_m = pr2[pr2['model'] == fam]
    for al in [0.10, 0.05]:
        for sc in sorted(sub_m[sub_m['alpha'] == al]['score'].unique(), key=lambda s: ['1-p','APS','RAPS'].index(s)):
            sub = sub_m[(sub_m['alpha'] == al) & (sub_m['score'] == sc)].set_index('method')
            nm, a8, a1, sq = sub.loc['NaiveMondrian'], sub.loc['Sesia2024_Alg8'], sub.loc['Sesia2024_Alg1'], sub.loc['SeqDIM_Opt']
            t6.append(f'<tr><td>{flbl} ({acc_txt})</td><td>{al:.2f} / <code>{sc}</code></td><td>{nm.mean_set_size:.2f} ({nm.worst_avg_cls:.3f})</td>'
                      f'<td>{a8.mean_set_size:.2f} ({a8.q_eq1*100:.0f}%)</td><td>{a1.mean_set_size:.2f} ({a1.q_eq1*100:.0f}%)</td>'
                      f'<td>{sq.mean_set_size:.2f} ({sq.singleton_rate*100:.1f}%, {sq.q_eq1*100:.1f}%)</td><td>{sq.worst_avg_cls:.3f}</td></tr>')
tbl6_html = '\n'.join(t6)

g6 = r6.groupby(['model', 'score', 'method'])[['mean_cov', 'mean_fpr', 'q_eq1']].mean()
tbl7_html = '\n'.join(
    f'<tr><td>{fam}</td><td><code>{sc}</code></td><td>{g6.loc[(fam,sc,"NaiveMondrian")].mean_fpr:.3f} ({g6.loc[(fam,sc,"NaiveMondrian")].q_eq1*100:.0f}%)</td>'
    f'<td>{g6.loc[(fam,sc,"Sesia2024_Alg8")].mean_fpr:.3f} ({g6.loc[(fam,sc,"Sesia2024_Alg8")].q_eq1*100:.1f}%)</td>'
    f'<td>{g6.loc[(fam,sc,"Sesia2024_Alg1")].mean_fpr:.3f} ({g6.loc[(fam,sc,"Sesia2024_Alg1")].q_eq1*100:.1f}%)</td>'
    f'<td>{g6.loc[(fam,sc,"SeqDIM_Opt")].mean_fpr:.3f} ({g6.loc[(fam,sc,"SeqDIM_Opt")].q_eq1*100:.1f}%)</td>'
    f'<td>{g6.loc[(fam,sc,"SeqDIM_Opt")].mean_cov:.3f}</td></tr>'
    for fam in ['XGBoost', 'LogReg', 'MLP'] for sc in ['1-p', 'APS']
)

KW_HTML = ' &middot; '.join(KEYWORDS)
HL_HTML = ''.join(f'<li>{h}</li>' for h in HIGHLIGHTS)

html_doc = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>The Noise-Induced False-Inclusion Phase Transition in Class-Conditional Conformal Prediction</title>
<style>
  @page { size: letter; margin: 9.5mm 13.5mm 9.5mm 13.5mm; }
  body { font-family: Georgia, "Times New Roman", serif; font-size: 8.3pt; line-height: 1.24; color: #111; margin: 0; padding: 0; }
  h1 { font-size: 13.9pt; text-align: center; margin: 1pt 0 2.5pt 0; line-height: 1.2; font-weight: bold; }
  .authors { text-align: center; font-size: 9.3pt; margin: 2pt 0 1pt 0; }
  .affil { text-align: center; font-size: 7.7pt; font-style: italic; color: #333; margin: 0 0 5pt 0; }
  .abstract { margin: 0 6pt 4pt 6pt; font-size: 7.85pt; line-height: 1.24; border-top: 0.75pt solid #333; border-bottom: 0.75pt solid #333; padding: 3.8pt 0; }
  .kw { margin: 2.5pt 6pt 5pt 6pt; font-size: 7.55pt; color: #222; }
  h2 { font-size: 10.1pt; margin: 6.2pt 0 2pt 0; border-bottom: 0.5pt solid #bbb; padding-bottom: 0.7pt; break-after: avoid; }
  h3 { font-size: 8.95pt; margin: 4.5pt 0 1.5pt 0; font-style: italic; break-after: avoid; }
  p { margin: 0 0 2.9pt 0; text-align: justify; }
  .thm { margin: 3.2pt 0 2.8pt 0; padding: 2.2pt 0 2.2pt 7pt; border-left: 1.6pt solid #222; break-inside: avoid; }
  .proof { margin: 1pt 0 3.2pt 0; }
  .proof .qed { float: right; font-style: normal; }
  .eq { display: block; text-align: center; margin: 2.2pt 0; font-size: 8.3pt; }
  table.data { width: 100%; border-collapse: collapse; margin: 2.6pt 0 0.9pt 0; font-size: 7.15pt; break-inside: avoid; }
  table.data th { border-top: 1.05pt solid #111; border-bottom: 0.65pt solid #111; padding: 1.6pt 2.2pt; text-align: right; font-weight: bold; }
  table.data th:first-child, table.data td:first-child { text-align: left; }
  table.data td { padding: 1.2pt 2.2pt; text-align: right; }
  table.data tr.sep td { border-top: 0.6pt solid #666; font-weight: bold; }
  table.data tbody tr:last-child td { border-bottom: 1.05pt solid #111; }
  .caption { font-size: 7.05pt; color: #333; margin: 0.9pt 0 3.5pt 0; text-align: left; line-height: 1.19; }
  .figbox { margin: 2.6pt 0 3.4pt 0; text-align: center; break-inside: avoid; }
  code { font-family: Menlo, Consolas, monospace; font-size: 6.95pt; }
  ol { margin: 1.4pt 0 2.4pt 14pt; padding: 0; }
  li { margin-bottom: 1.1pt; text-align: justify; }
  .decl p { font-size: 7.45pt; line-height: 1.21; margin: 0 0 2.2pt 0; }
  .refs p { font-size: 6.95pt; line-height: 1.14; margin: 0 0 1.05pt 13pt; text-indent: -13pt; text-align: left; }
</style></head><body>

<h1>The Noise-Induced False-Inclusion Phase Transition in Class-Conditional Conformal Prediction: Sharp Limits, Sample Complexity, and Fixed-Sequence De-Noising</h1>
<p class="authors">Aman Githala</p>
<p class="affil">Computer Science, Faculty of Technology, University of Delhi &middot; amangithala51@ce.du.ac.in</p>

<div class="abstract"><b>Abstract.</b> __ABS__</div>
<p class="kw"><b>Keywords:</b> __KW__</p>

<h2>1. Introduction</h2>
<p>Split conformal prediction (CP) [1, 2] converts classifier scores into prediction sets <i>C</i>(<i>X</i>) with distribution-free coverage. Marginal CP guarantees P(<i>Y</i> &isin; <i>C</i>(<i>X</i>)) &ge; 1 &minus; &alpha; on average, which can mask low coverage on rare classes; class-conditional (Mondrian) CP calibrates a separate threshold <i>q<sub>k</sub></i> per class [1, 3]. Under label noise, Einbinder et al. [4] showed that dispersive noise keeps standard CP conservative. Sesia, Wang, and Tong [5] derived the exact linear CDF-mixture inversion identity for label-conditional conformal classification under class-dependent contamination, introducing Algorithm 1 (unconditional label-conditional coverage), Algorithm 2 (bounded contamination matrix uncertainty), and Algorithm 8 (PAC calibration-conditional coverage, Section A6.2 of [5]), plus a <code>CIFAR-10H</code> evaluation. Penso, Goldberger, and Fetaya [6] developed trace inversion for marginal coverage across many classes.</p>
<p>This paper studies <b>severe class imbalance with noisy calibration labels</b>, addressing four focused questions: (1) the exact purity barrier <i>W<sub>kk</sub></i> = 1 &minus; &alpha; and asymptotic wrong-class inclusion floor for naive Mondrian CP; (2) when stochastic dominance holds or breaks under exact Bayes scores vs. instance-dependent false negatives; (3) the binary fixed-noise-rate sample-complexity floor separating valid from non-vacuous thresholds; and (4) whether exact fixed-sequence Clopper&ndash;Pearson bounds tighten PAC calibration-conditional inversion (vs. <code>Alg 8</code>) and binary interval-bounded &eta;&#x2080; calibration (vs. <code>Alg 2</code>).</p>
<p><b>Contributions and scope.</b> (1) Exact false-inclusion phase transition for naive Mondrian CP (Theorem 1). (2) Iff dominance condition with binary Bayes immunity and concrete <i>K</i> = 3 and instance-dependent counterexamples (Theorem 2). (3) Fixed-parameter binary Le Cam / KL sample-complexity lower bound (Theorem 3, not a general multi-class unknown-<i>T</i> minimax rate). (4) <code>Seq-DIM-CP</code>, applying closed testing with exact Clopper&ndash;Pearson intervals to the mixture identity of [5] for PAC calibration-conditional validity (Theorem 4). (5) Binary &eta;&#x2081;-invariance (given observed &pi;&#x0303;<sub>1</sub>) giving exact corner bounds over interval-bounded &eta;&#x2080; (Theorem 5). Empirically, we compare against published Algorithms 1, 2, and 8 of [5] across simulations, 8 OpenML benchmarks (3 model families, <code>1-p</code> and <code>APS</code>), 6-class <code>satimage</code> (<code>1-p</code>, <code>APS</code>, <code>RAPS</code>), box-width sensitivity curves, and real human label noise (<code>CIFAR-10H</code>) across 3 fresh zero-overlap vision classifiers.</p>

<h2>2. Related Work</h2>
<p>Split and Mondrian CP [1, 2, 3] guarantee validity under exchangeability, with clustered CP [9] pooling across many clean rare classes. Under label noise, Einbinder et al. [4] studied dispersive stochastic dominance; Penso and Goldberger [10] proposed noise-robust scores; Penso, Goldberger, and Fetaya [6] introduced trace inversion for marginal coverage; and Bortolotti et al. [7] analyzed noise-adaptive marginal guarantees. Feldman, Bates, and Romano [11] studied corrupted/missing labels via uncertain imputation and re-weighting, and Graham-Knight et al. [12] integrated conformal prediction into learning with imbalanced noisy data. Our closest reference is <b>Sesia, Wang, and Tong [5]</b>, who derived Eq. (1) and developed Algorithm 1 (unconditional, Eqs. (15)&ndash;(18)), Algorithm 2 (bounded contamination matrix, Eqs. (20)&ndash;(23)), and Algorithm 8 (PAC calibration-conditional, Eq. (A80)), plus a <code>CIFAR-10H</code> demonstration (Section A8.5). We reuse Eq. (1) from [5] and compare against all three algorithms; like Algorithms 1 and 8, <code>SeqDIM_Opt</code> assumes known noise rates and priors, while <code>SeqDIM_PartID</code> relaxes known &eta;&#x2080; to an interval (directly comparable to Algorithm 2 for <i>K</i> = 2).</p>

<h2>3. Setup and Linear Mixture Identity</h2>
<p>Let (<i>X</i>, <i>Y</i>) follow a clean distribution on <b>X</b> &times; {1, &hellip;, <i>K</i>} with priors &pi;<sub><i>j</i></sub> = P(<i>Y</i> = <i>j</i>) &gt; 0. We observe <i>n</i> i.i.d. noisy calibration pairs (<i>X<sub>i</sub></i>, <i>Y&#771;<sub>i</sub></i>) under class-conditional noise (<i>Y&#771;</i> &perp; <i>X</i> | <i>Y</i>) with invertible row-stochastic transition matrix <i>T<sub>jk</sub></i> = P(<i>Y&#771;</i> = <i>k</i> | <i>Y</i> = <i>j</i>). Let &pi;&#x0303;<sub><i>k</i></sub> = &sum;<sub><i>j</i></sub> &pi;<sub><i>j</i></sub> <i>T<sub>jk</sub></i> and <i>W<sub>kj</sub></i> := P(<i>Y</i> = <i>j</i> | <i>Y&#771;</i> = <i>k</i>) = &pi;<sub><i>j</i></sub> <i>T<sub>jk</sub></i> / &pi;&#x0303;<sub><i>k</i></sub>. For conformity scores <i>s</i>(<i>x</i>, &#x2113;) &isin; [0, 1] (smaller = more conforming), <i>C</i>(<i>x</i>) = {&#x2113; : <i>s</i>(<i>x</i>, &#x2113;) &le; <i>q</i><sub>&#x2113;</sub>}. Let <i>M</i><sub><i>j</i>,&#x2113;</sub>(<i>t</i>) := P(<i>s</i>(<i>X</i>, &#x2113;) &le; <i>t</i> | <i>Y</i> = <i>j</i>) and <i>M&#771;</i><sub><i>k</i>,&#x2113;</sub>(<i>t</i>) := P(<i>s</i>(<i>X</i>, &#x2113;) &le; <i>t</i> | <i>Y&#771;</i> = <i>k</i>). Total probability gives the linear mixture identity of [5]:</p>
<span class="eq"><i>M&#771;</i>(<i>t</i>) = <i>W M</i>(<i>t</i>) &nbsp;&nbsp;&rArr;&nbsp;&nbsp; <i>M</i><sub>&#x2113;,&#x2113;</sub>(<i>t</i>) = &sum;<sub><i>k</i>=1</sub><sup><i>K</i></sup> (<i>W</i><sup>&minus;1</sup>)<sub>&#x2113;,<i>k</i></sub> <i>M&#771;</i><sub><i>k</i>,&#x2113;</sub>(<i>t</i>). &nbsp;&nbsp;&nbsp; (1)</span>
<p>For <i>K</i> = 2, write &eta;<sub>0</sub> := <i>T</i><sub>01</sub>, &eta;<sub>1</sub> := <i>T</i><sub>10</sub>, &tau; := 1 &minus; &eta;<sub>0</sub> &minus; &eta;<sub>1</sub> &gt; 0, <i>n<sub>k</sub></i> = &sum;<sub><i>i</i></sub> <b>1</b>[<i>Y&#771;<sub>i</sub></i> = <i>k</i>], and <i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t</i>) = &sum;<sub><i>i</i>: <i>Y&#771;<sub>i</sub></i>=<i>k</i></sub> <b>1</b>[<i>s</i>(<i>X<sub>i</sub></i>, &#x2113;) &le; <i>t</i>].</p>

<h2>4. Theoretical Results</h2>
<div class="thm"><b>Theorem 1 (Noise-Induced False-Inclusion Phase Transition).</b> Let &alpha; &isin; (0, 1) and <i>W<sub>kk</sub></i> &lt; 1, and denote the contaminated wrong-class CDF by <i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>t</i>) := &sum;<sub><i>j</i>&ne;<i>k</i></sub> [<i>W<sub>kj</sub></i>/(1&minus;<i>W<sub>kk</sub></i>)] <i>M</i><sub><i>j</i>,<i>k</i></sub>(<i>t</i>). Let <i>q&#770;<sub>k</sub></i><sup>naive</sup> be the standard split-conformal quantile computed on the <i>n<sub>k</sub></i> calibration points with <i>Y&#771;<sub>i</sub></i> = <i>k</i>. Suppose sup<sub><i>j</i>&ne;<i>k</i></sub> <i>M</i><sub><i>j</i>,<i>k</i></sub>(1&minus;&delta;) = 0 for some &delta; &isin; (0, 1). Then as <i>n<sub>k</sub></i> &rarr; &infin;:
<ol>
  <li><i>Above barrier (W<sub>kk</sub> &gt; 1&minus;&alpha;):</i> If <i>M</i><sub><i>k</i>,<i>k</i></sub>(1&minus;&delta;) &gt; (1&minus;&alpha;)/<i>W<sub>kk</sub></i>, then <i>q&#770;<sub>k</sub></i><sup>naive</sup> &le; 1&minus;&delta; a.s. eventually, giving zero asymptotic wrong-class false inclusion (<i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>q&#770;<sub>k</sub></i><sup>naive</sup>) = 0).</li>
  <li><i>Below barrier (W<sub>kk</sub> &lt; 1&minus;&alpha;):</i> Then <i>q&#770;<sub>k</sub></i><sup>naive</sup> &ge; 1&minus;&delta; a.s. eventually. If both <i>M</i><sub><i>k</i>,<i>k</i></sub> and <i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub> are continuous on [1&minus;&delta;, 1] with <i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub> strictly increasing on [1&minus;&delta;, 1] and <i>M</i><sub><i>k</i>,<i>k</i></sub>(1)=<i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(1)=1, then <i>q&#770;<sub>k</sub></i><sup>naive</sup> &rarr; <i>t</i>* a.s., where <i>t</i>* &isin; (1&minus;&delta;, 1) uniquely solves <i>W<sub>kk</sub> M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>*)+(1&minus;<i>W<sub>kk</sub></i>)<i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>t</i>*) = 1&minus;&alpha;, so
  <span class="eq"><i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>q&#770;<sub>k</sub></i><sup>naive</sup>) &rarr; [1&minus;&alpha;&minus;<i>W<sub>kk</sub> M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>*)]/(1&minus;<i>W<sub>kk</sub></i>) &ge; <b>1 &minus; &alpha;/(1 &minus; <i>W<sub>kk</sub></i>)</b>,</span>
  with equality when <i>M</i><sub><i>k</i>,<i>k</i></sub>(1&minus;&delta;) = 1 (for <i>K</i>=2, this equals P(1&isin;<i>C</i><sub>naive</sub>(<i>X</i>)|<i>Y</i>=0) identically). Complete 100% wrong-class inclusion occurs only if wrong-class scores place a point mass &gt; &alpha;/(1&minus;<i>W<sub>kk</sub></i>) at <i>t</i>=1, or as <i>W<sub>kk</sub></i> &rarr; 0.</li>
  <li><i>Binary rare-class barrier:</i> For <i>K</i>=2, <i>W</i><sub>11</sub>=1&minus;&alpha; occurs at &eta;<sub>0</sub>* = [&alpha;/(1&minus;&alpha;)] &middot; [&pi;<sub>1</sub>/(1&minus;&pi;<sub>1</sub>)] &middot; (1&minus;&eta;<sub>1</sub>).</li>
</ol></div>
<p class="proof"><i>Proof.</i> Rewrite <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>) = <i>W<sub>kk</sub> M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>)+(1&minus;<i>W<sub>kk</sub></i>)<i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>t</i>). Glivenko&ndash;Cantelli gives uniform convergence of <i>M&#770;&#771;</i><sub><i>k</i>,<i>k</i></sub> to <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>. Part (1) follows from <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>(1&minus;&delta;) &gt; 1&minus;&alpha;. In part (2), <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>(1&minus;&delta;) &le; <i>W<sub>kk</sub></i> &lt; 1&minus;&alpha; &lt; 1 = <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>(1); continuity of both <i>M</i><sub><i>k</i>,<i>k</i></sub> and <i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub> plus strict monotonicity of <i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub> guarantee a unique root <i>t</i>* &isin; (1&minus;&delta;, 1) by the intermediate value theorem, and bracketing <i>t</i>* &plusmn; &epsilon; with <i>M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>*) &le; 1 yields the limit. Part (3) rearranges <i>W</i><sub>11</sub> = 1&minus;&alpha;. <span class="qed">&square;</span></p>

<table class="data" style="width:72%; margin-left:auto; margin-right:auto;">
  <thead><tr><th>Rare-class prior &pi;&#x2081;</th><th>Critical &eta;&#x2080;* at &alpha; = 0.10</th><th>Critical &eta;&#x2080;* at &alpha; = 0.05</th></tr></thead>
  <tbody>__TBL1__</tbody>
</table>
<p class="caption" style="width:72%; margin-left:auto; margin-right:auto;">Table 1: Critical false-positive flip rate &eta;&#x2080;* (at &eta;&#x2081;=0) where <i>W</i><sub>11</sub>=1&minus;&alpha;. Beyond &eta;&#x2080;*, separated continuous scores incur asymptotic false-inclusion rate 1&minus;&alpha;/(1&minus;<i>W</i><sub>11</sub>).</p>

<div class="thm"><b>Theorem 2 (Under-Coverage vs. Over-Coverage Condition).</b> Under class-conditional noise with <i>W<sub>kk</sub></i> &lt; 1, stochastic dominance <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>) &le; <i>M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>) for all <i>t</i> [4] holds iff <i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>t</i>) &le; <i>M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>) for all <i>t</i> &isin; [0, 1]. Moreover: (1) <i>Binary Bayes-score immunity:</i> for <i>K</i>=2 and <i>s</i>(<i>x</i>, <i>k</i>) = 1&minus;P(<i>Y</i>=<i>k</i>|<i>X</i>=<i>x</i>), this holds unconditionally when &eta;<sub>0</sub>+&eta;<sub>1</sub> &lt; 1; (2) <i>K=3 exact-Bayes counterexample:</i> at <i>T</i><sub>21</sub>=0.80, <i>M&#771;</i><sub>1,1</sub>(0.50)&minus;<i>M</i><sub>1,1</sub>(0.50) = +0.0644 (naive cov 0.8148 vs. 0.86 target, while every valid calibrator including the clean oracle must include class 1 on all inputs); (3) <i>Binary instance-dependent failure (W<sub>11</sub>=1):</i> dropping hard positives at &eta;<sub>0</sub>=0 gives <i>M&#771;</i><sub>1,1</sub>(0.5) = 0.7692 &gt; 0.5000.</div>
<p class="proof"><i>Proof.</i> Factor <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>)&minus;<i>M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>) = (1&minus;<i>W<sub>kk</sub></i>)[<i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>t</i>)&minus;<i>M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>)]. For (1), with <i>p</i>(<i>X</i>)=P(<i>Y</i>=1|<i>X</i>) and <i>u</i>=1&minus;<i>t</i>, E[<i>p</i><b>1</b><sub><i>p</i>&ge;<i>u</i></sub>] &ge; <i>u</i>P(<i>p</i>&ge;<i>u</i>) and E[<i>p</i><b>1</b><sub><i>p</i>&lt;<i>u</i></sub>] &le; <i>u</i>P(<i>p</i>&lt;<i>u</i>); cross-multiplying, adding P(<i>p</i>&ge;<i>u</i>,<i>Y</i>=1)P(<i>p</i>&ge;<i>u</i>,<i>Y</i>=0), and dividing by &pi;<sub>1</sub>&pi;<sub>0</sub> gives <i>M</i><sub>1,1</sub>(<i>t</i>) &ge; <i>M</i><sub>0,1</sub>(<i>t</i>). For (2), take <i>R</i><sub>0</sub>, <i>R</i><sub>1</sub> (mass 0.5 each) with P(<i>Y</i>|<i>R</i><sub>0</sub>)=(0.55,0.45,0), P(<i>Y</i>|<i>R</i><sub>1</sub>)=(0.125,0,0.875), <i>T</i><sub>21</sub>=0.80, <i>T</i><sub>22</sub>=0.20, <i>T</i><sub>11</sub>=<i>T</i><sub>33</sub>=1 (giving <i>M</i><sub>1,1</sub>(0.50)=0.8148, <i>M&#771;</i><sub>1,1</sub>(0.50)=0.8792). For (3), half easy positives (<i>s</i>=0.1) and half hard (<i>s</i>=0.8, dropped w.p. 0.70) give 0.5/(0.5+0.15)=0.7692. <span class="qed">&square;</span></p>

<div class="thm"><b>Theorem 3 (Fixed-Parameter Binary Sample-Complexity Lower Bound).</b> Fix known binary (&pi;<sub>0</sub>, &pi;<sub>1</sub>, &eta;<sub>0</sub>, &eta;<sub>1</sub>) with &tau; &gt; 0, &alpha; &isin; (0, 1), margin &gamma; &isin; (0, min(&alpha;, 1&minus;&alpha;)), and &delta;, &beta; &isin; (0, 1/2). On two-atom laws {<i>a</i>, <i>b</i>} with <i>s</i>(<i>a</i>,1)&lt;<i>t</i><sub>0</sub>&lt;<i>s</i>(<i>b</i>,1), <i>M</i><sub>1,1</sub><sup>(0)</sup>(<i>t</i><sub>0</sub>)=1&minus;&alpha;&minus;&gamma;, <i>M</i><sub>1,1</sub><sup>(1)</sup>(<i>t</i><sub>0</sub>)=1&minus;&alpha;+&gamma;, <i>P</i><sub>0</sub><sup>(0)</sup>(<i>a</i>)=1/2, and 2&gamma;&pi;<sub>1</sub>&eta;<sub>1</sub>/[&pi;<sub>0</sub>(1&minus;&eta;<sub>0</sub>)] &lt; 1/2, any calibrator valid w.p. &ge; 1&minus;&delta; on <i>P</i><sup>(0)</sup> and outputting <i>q&#770;</i><sub>1</sub> &le; <i>t</i><sub>0</sub> w.p. &ge; 1&minus;&beta; on <i>P</i><sup>(1)</sup> satisfies
<span class="eq"><i>n</i> &ge; kl(1&minus;&beta;, &delta;) / KL(<i>P&#771;</i><sup>(1)</sup> &#x2016; <i>P&#771;</i><sup>(0)</sup>) &ge; [(<i>W</i><sup>&minus;1</sup><sub>1,1</sub>)<sup>2</sup> <i>v</i><sub>1</sub><sup>(0)</sup> / (4&pi;&#x0303;<sub>1</sub>&gamma;<sup>2</sup>)] &middot; kl(1&minus;&beta;, &delta;),</span>
where <i>W</i><sup>&minus;1</sup><sub>1,1</sub>=(1&minus;&eta;<sub>0</sub>)&pi;&#x0303;<sub>1</sub>/(&pi;<sub>1</sub>&tau;) and <i>v</i><sub>1</sub><sup>(0)</sup>=<i>M&#771;</i><sub>1,1</sub><sup>(0)</sup>(<i>t</i><sub>0</sub>)(1&minus;<i>M&#771;</i><sub>1,1</sub><sup>(0)</sup>(<i>t</i><sub>0</sub>)).</div>
<p class="proof"><i>Proof.</i> Set <i>P</i><sub>0</sub><sup>(1)</sup>(<i>a</i>)=1/2&minus;2&gamma;&pi;<sub>1</sub>&eta;<sub>1</sub>/[&pi;<sub>0</sub>(1&minus;&eta;<sub>0</sub>)]. The <i>Y&#771;</i>=0 laws coincide while <i>Y&#771;</i>=1 mass shifts by &Delta;=2&gamma;&pi;&#x0303;<sub>1</sub>/<i>W</i><sup>&minus;1</sup><sub>1,1</sub>. The KL data-processing inequality [15] on {<i>q&#770;</i><sub>1</sub>&le;<i>t</i><sub>0</sub>} and KL &le; &chi;<sup>2</sup> = &Delta;<sup>2</sup>/(&pi;&#x0303;<sub>1</sub><i>v</i><sub>1</sub><sup>(0)</sup>) conclude. (Fixed-parameter two-point bound, not a general unknown-<i>T</i> minimax rate.) <span class="qed">&square;</span></p>

<div class="thm"><b>Theorem 4 (Fixed-Sequence Exact Inversion: Seq-DIM-CP).</b> Fix a deterministic descending grid 1 = <i>t</i><sub>1</sub> &gt; &hellip; &gt; <i>t<sub>G</sub></i> &ge; 0 and &alpha;, &delta; &isin; (0, 1). For each &#x2113;, write <i>a<sub>k</sub></i>=(<i>W</i><sup>&minus;1</sup>)<sub>&#x2113;,<i>k</i></sub> and pick &delta;<sub>&#x2113;,<i>k</i></sub> &gt; 0 depending only on (<i>W</i><sup>&minus;1</sup>, <i>n</i><sub>1</sub>, &hellip;, <i>n<sub>K</sub></i>) with &sum;<sub><i>k</i></sub> &delta;<sub>&#x2113;,<i>k</i></sub>=&delta;/<i>K</i> (minimizing &sum;<sub><i>k</i></sub> |<i>a<sub>k</sub></i>|&radic;[ln(1/&delta;<sub>&#x2113;,<i>k</i></sub>)/(2<i>n<sub>k</sub></i>)]). Define
<span class="eq"><i>L</i><sub>&#x2113;</sub>(<i>t<sub>r</sub></i>) := &sum;<sub><i>a<sub>k</sub></i>&gt;0</sub> <i>a<sub>k</sub></i> Beta<sup>&minus;1</sup>(&delta;<sub>&#x2113;,<i>k</i></sub>; <i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t<sub>r</sub></i>), <i>n<sub>k</sub></i>&minus;<i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t<sub>r</sub></i>)+1) + &sum;<sub><i>a<sub>k</sub></i>&lt;0</sub> <i>a<sub>k</sub></i> Beta<sup>&minus;1</sup>(1&minus;&delta;<sub>&#x2113;,<i>k</i></sub>; <i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t<sub>r</sub></i>)+1, <i>n<sub>k</sub></i>&minus;<i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t<sub>r</sub></i>))</span>
(0 if <i>S</i>=0, 1 if <i>S</i>=<i>n<sub>k</sub></i>). Scan downward and output <i>q&#770;</i><sub>&#x2113;</sub><sup>SeqDIM</sup> := <i>t</i><sub><i>r</i>*&minus;1</sub>, where <i>r</i>* is the first index with <i>L</i><sub>&#x2113;</sub>(<i>t<sub>r</sub></i>) &lt; 1&minus;&alpha; (or 1 if <i>r</i>*=1). Conditioned on (<i>n</i><sub>1</sub>, &hellip;, <i>n<sub>K</sub></i>) (and unconditionally by the tower property), with no union bound over <i>G</i>, P<sub>&#x1D49F;<sub>cal</sub></sub>(&forall;&#x2113; : P(<i>Y</i>&isin;<i>C</i><sub>SeqDIM</sub>(<i>X</i>)|<i>Y</i>=&#x2113;, &#x1D49F;<sub>cal</sub>) &ge; 1&minus;&alpha;) &ge; 1&minus;&delta;.</div>
<p class="proof"><i>Proof.</i> Let <i>r</i><sub>0</sub>=min{<i>r</i> : <i>M</i><sub>&#x2113;,&#x2113;</sub>(<i>t<sub>r</sub></i>) &lt; 1&minus;&alpha;}. Monotonicity of <i>M</i><sub>&#x2113;,&#x2113;</sub> and downward stopping imply any invalid output requires <i>L</i><sub>&#x2113;</sub>(<i>t</i><sub><i>r</i><sub>0</sub></sub>) &ge; 1&minus;&alpha; [13, 14]. Exact Clopper&ndash;Pearson bounds [8] for independent Binomials <i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t</i><sub><i>r</i><sub>0</sub></sub>) plus union bounds over <i>k</i> and &#x2113; finish the proof. <span class="qed">&square;</span></p>

<div class="thm"><b>Theorem 5 (Binary &eta;&#x2081;-Invariance and Corner-Attained Bounds).</b> Under binary class-conditional noise with &eta;<sub>0</sub>+&eta;<sub>1</sub>&lt;1 and &pi;<sub>1</sub>&gt;0 (so &eta;<sub>0</sub>&lt;&pi;&#x0303;<sub>1</sub>),
<span class="eq"><i>M</i><sub>1,1</sub>(<i>t</i>) = <i>M&#771;</i><sub>1,1</sub>(<i>t</i>) + [&eta;<sub>0</sub>(1&minus;&pi;&#x0303;<sub>1</sub>)/(&pi;&#x0303;<sub>1</sub>&minus;&eta;<sub>0</sub>)] &middot; (<i>M&#771;</i><sub>1,1</sub>(<i>t</i>)&minus;<i>M&#771;</i><sub>0,1</sub>(<i>t</i>)), &nbsp;&nbsp;&nbsp; (2)</span>
so &eta;<sub>1</sub> enters only implicitly through the observable prior &pi;&#x0303;<sub>1</sub>. Because <i>c</i>(&eta;<sub>0</sub>,&pi;&#x0303;<sub>1</sub>):=&eta;<sub>0</sub>(1&minus;&pi;&#x0303;<sub>1</sub>)/(&pi;&#x0303;<sub>1</sub>&minus;&eta;<sub>0</sub>) increases in &eta;<sub>0</sub> and decreases in &pi;&#x0303;<sub>1</sub>, on any box [<i>e</i><sub>lo</sub>, <i>e</i><sub>hi</sub>]&times;[<i>p</i><sub>lo</sub>, <i>p</i><sub>hi</sub>] with <i>e</i><sub>hi</sub>&lt;<i>p</i><sub>lo</sub> and valid <i>l</i><sub>1</sub>&le;<i>M&#771;</i><sub>1,1</sub>(<i>t</i>), <i>u</i><sub>0</sub>&ge;<i>M&#771;</i><sub>0,1</sub>(<i>t</i>), <i>M</i><sub>1,1</sub>(<i>t</i>) &ge; <i>l</i><sub>1</sub> + min{<i>c</i>(<i>e</i><sub>lo</sub>, <i>p</i><sub>hi</sub>)(<i>l</i><sub>1</sub>&minus;<i>u</i><sub>0</sub>), <i>c</i>(<i>e</i><sub>hi</sub>, <i>p</i><sub>lo</sub>)(<i>l</i><sub>1</sub>&minus;<i>u</i><sub>0</sub>)}. Replacing [<i>p</i><sub>lo</sub>, <i>p</i><sub>hi</sub>] with a Clopper&ndash;Pearson CI for <i>n</i><sub>1</sub>/<i>n</i> at &delta;<sub>&pi;</sub> (&delta;<sub>&pi;</sub>+&delta;<sub>1</sub>+&delta;<sub>0</sub>=&delta;) yields finite-sample validity without knowing &pi;&#x0303;<sub>1</sub> or &eta;<sub>1</sub>.</div>
<p class="proof"><i>Proof.</i> Substituting &pi;<sub>1</sub>&tau; = &pi;&#x0303;<sub>1</sub>&minus;&eta;<sub>0</sub> into (1) gives (2). Since &part;<i>c</i>/&part;&eta;<sub>0</sub> &gt; 0 and &part;<i>c</i>/&part;&pi;&#x0303;<sub>1</sub> &lt; 0, the affine map <i>c</i> &mapsto; <i>l</i><sub>1</sub>+<i>c</i>(<i>l</i><sub>1</sub>&minus;<i>u</i><sub>0</sub>) hits its minimum at an endpoint. <span class="qed">&square;</span></p>

<h2>5. Experimental Evaluation</h2>
<p>We benchmark <code>OracleClean</code>, <code>Marginal</code>, <code>NaiveMondrian</code>, <b><code>Sesia2024_Alg1</code></b> (Eqs. (15)&ndash;(18) of [5], unconditional, no &delta;), <b><code>Sesia2024_Alg2</code></b> (Eqs. (20)&ndash;(23) of [5], bounded <i>V</i>, unconditional, &zeta;&#x0302;<sub>1</sub>=0 for <i>K</i>=2), <b><code>Sesia2024_Alg8</code></b> (Eq. (A80) of [5], PAC at &delta;), <code>SeqDIM_Opt</code> (Theorem 4, known noise/priors, PAC at &delta;), <code>SeqDIM_EstPi</code> (Theorem 5, estimated &pi;&#x0303;<sub>1</sub>), and <code>SeqDIM_PartID</code> (Theorem 5, interval-bounded &eta;<sub>0</sub>). We exclude Sesia et al.&rsquo;s optimistic <code>Adaptive+</code> variant (Section 3.1.4, Eq. (19) of [5], which replaces &Delta;&#x0302;<sub><i>k</i></sub>&minus;&delta; with max{&minus;(1&minus;&alpha;)/<i>n<sub>k</sub></i>, &Delta;&#x0302;<sub><i>k</i></sub>&minus;&delta;}) from the main distribution-free tables because its guarantee (Proposition 2 of [5]) requires the extra condition inf<sub><i>t</i></sub> &Delta;<sub><i>k</i></sub>(<i>t</i>) &ge; &delta;(<i>n<sub>k</sub></i>,<i>n</i><sub>*</sub>)&minus;(1&minus;&alpha;)/<i>n<sub>k</sub></i>, which fails under the counterexamples of Theorem 2; we do report <code>Adaptive+ (CI)</code> explicitly in Section 5.4 for audited <code>dog_rare5</code>. We report actual <b>FPR = P(<i>k</i>&isin;<i>C</i>(<i>X</i>)|<i>Y</i>&ne;<i>k</i>)</b>, literal saturation <b>P(<i>q&#770;<sub>k</sub></i>=1)</b>, mean set size, and singleton rate <b>P(|<i>C</i>(<i>X</i>)|=1)</b>.</p>

<h3>5.1 Exact Theorem 1 Check and Sample-Size Scaling</h3>
<div class="figbox">__FIG1__<p class="caption">Figure 1: Empirical verification of Theorem 1 (&alpha;=0.10). Open circles: separated continuous simulation (<i>n</i>=30,000, 100 trials; literal P(<i>q&#770;</i><sub>1</sub>=1)=0% everywhere). Solid curve: max(0, 1&minus;&alpha;/(1&minus;<i>W</i><sub>11</sub>)). Red triangles: <code>NaiveMondrian</code> FPR on 8 OpenML sets at <i>W</i><sub>11</sub>=0.857 (floor 0.300; literal <i>q&#770;</i><sub>1</sub>=1 is 0% on all 8).</p></div>
<div class="figbox">__FIG2__<p class="caption">Figure 2: FPR vs. calibration size <i>n</i> (Gaussian Bayes scores, &pi;<sub>1</sub>=0.05, &eta;<sub>0</sub>=0.02, &eta;<sub>1</sub>=0.05, <i>W</i><sub>11</sub>=0.7143, 250 trials/<i>n</i>). Dotted line: Theorem 1 floor (0.650). Dashed line: Theorem 3 binary KL bound (<i>n</i><sub>LB</sub>=4,237; &delta;=&beta;=0.05, &gamma;=0.04).</p></div>
<div style="break-inside:avoid;"><table class="data"><thead><tr><th><i>n</i></th><th>Naive FPR (q=1)</th><th>Alg 8 FPR (q=1)</th><th>Alg 1 FPR (q=1)</th><th>Seq-DIM Est&pi;&#x0303;&#x2081;</th><th>Seq-DIM Opt (q=1)</th><th>Seq-DIM P(valid)</th></tr></thead><tbody>__TBL2__</tbody></table>
<p class="caption">Table 2: Sample-size scaling (250 trials/<i>n</i>). At <i>n</i>=1,500, finite-sample inversion penalties exceed <code>NaiveMondrian</code> (0.668). From <i>n</i>=5,000 onward, <code>SeqDIM_Opt</code> beats both PAC <code>Alg 8</code> (0.134 vs. 0.678 at <i>n</i>=8k) and unconditional <code>Alg 1</code> (0.134 vs. 0.318).</p></div>

<h3>5.2 Theorem 2 Counterexamples and Theorem 5 Verification</h3>
<div style="break-inside:avoid;"><table class="data" style="width:74%; margin-left:auto; margin-right:auto;"><thead><tr><th>Method (<i>K</i>=3, target 0.86, 400 trials)</th><th>Mean Cov</th><th>P(Cov &ge; 0.86)</th><th>FPR (Y &ne; 1)</th><th>P(q &ge; 0.855)</th></tr></thead><tbody>__TBL3A__</tbody></table>
<p class="caption" style="width:74%; margin-left:auto; margin-right:auto;">Table 3a: Results for Theorem 2(2)&rsquo;s <i>K</i>=3 counterexample (<i>n</i>=8,000). Because <i>M</i><sub>1,1</sub>(0.50)=0.8148&lt;0.86, every valid calibrator including <code>OracleClean</code> must include class 1 on 100% of inputs (FPR=1.000). Binary instance-dependent FN (Theorem 2(3), target 0.75): <code>NaiveMondrian</code> gets mean cov 0.6262 (25.3% valid) at <i>W</i><sub>11</sub>=1.</p></div>
<div class="figbox">__FIG3__<p class="caption">Figure 3: Theorem 5 verification (300 trials, <i>n</i>=12,000, &pi;<sub>1</sub>=0.05, &alpha;=0.10, &delta;=0.05). Panel A: &eta;<sub>1</sub>-invariance given observed &pi;&#x0303;<sub>1</sub> (<i>P</i>(valid)=0.993&ndash;1.000). Panel B: corner bound over &eta;<sub>0</sub>&isin;[0.01, 0.03] (0.997 valid) vs. midpoint plug-in (0.00 valid at true &eta;<sub>0</sub>=0.01).</p></div>

<h3>5.3 Imbalanced OpenML Benchmarks, Bounded-V Alg 2 Sensitivity, and 6-Class satimage</h3>
<div class="figbox">__FIG4__<p class="caption">Figure 4: Rare-class FPR across 8 OpenML benchmarks (109,807 rows, <code>XGBoost</code>, 20 splits, &eta;<sub>0</sub>=1.5&eta;<sub>0</sub>*, <i>W</i><sub>11</sub>=0.857). Dashed line: Theorem 1 floor (0.300). <code>NaiveMondrian</code> has literal P(<i>q&#770;</i><sub>1</sub>=1)=0% on all 8 datasets.</p></div>
<div style="break-inside:avoid;"><table class="data"><thead><tr><th>Dataset</th><th><i>n</i></th><th>&pi;&#x2081;</th><th>Marg. Cov</th><th>Naive FPR (q=1)</th><th>Alg 8 FPR (q=1)</th><th>Alg 1 FPR (q=1)</th><th>Seq-DIM FPR (q=1)</th><th>Seq-DIM Cov</th></tr></thead><tbody>__TBL3B__</tbody></table>
<p class="caption">Table 3b: Known-noise OpenML comparison (<i>W</i><sub>11</sub>=0.857, 20 splits). Mean <code>OracleClean</code>: cov 0.899, FPR 0.118. On <code>mammography</code> and <code>wine_white_hi</code>, all three de-noising methods incur higher FPR than <code>NaiveMondrian</code>. Against PAC <code>Alg 8</code>, <code>SeqDIM_Opt</code> halves mean FPR (0.540&rarr;0.276); against unconditional <code>Alg 1</code>, FPR drops modestly (0.312&rarr;0.276) while <code>Alg 1</code> has slightly fewer literal <i>q</i>=1 (15.0% vs. 16.9%).</p></div>
<div style="break-inside:avoid;"><table class="data" style="width:88%; margin-left:auto; margin-right:auto;"><thead><tr><th>Dataset (&plusmn;30% &eta;&#x2080; box)</th><th>Alg 2 FPR (q=1)</th><th>Alg 2 Cov</th><th>PartID-KP FPR (q=1)</th><th>PartID-EP FPR (q=1)</th><th>PartID-EP Cov</th></tr></thead><tbody>__TBL3C__</tbody></table>
<p class="caption" style="width:88%; margin-left:auto; margin-right:auto;">Table 3c: Bounded-<i>V</i> comparison (&eta;<sub>0</sub>&isin;[0.7&eta;<sub>0</sub>, 1.3&eta;<sub>0</sub>], 20 splits). Published <code>Sesia2024_Alg2</code> receives known &pi;&#x0303;<sub>1</sub> and &alpha;<sub><i>V</i></sub>=0 (zero confidence-box penalty, unconditional). <code>SeqDIM_PartID_KP</code> (PAC &delta;=0.05) wins __A2KPW__/8 strictly (__A2KPT__ tie at 1.000, __A2KPL__ losses), cutting mean FPR from <b>0.868 to 0.457</b> (<b>0.564</b> with estimated &pi;&#x0303;<sub>1</sub>).</p></div>
<div class="figbox">__FIG5__<p class="caption">Figure 5: Uncertainty box-width sensitivity (mean FPR across <code>pendigits_9</code>, <code>letter_A</code>, <code>page-blocks</code>, <code>bank_mkt</code>, 20 splits). At &plusmn;0% (&delta;&#x0302;<sub><i>V</i></sub>=0), <code>Alg 2</code> matches <code>SeqDIM_PartID_KP</code> (0.092 vs. 0.083); for any positive width, Eq. (21)&rsquo;s triangle-inequality term &minus;&delta;&#x0302;<sub><i>V</i></sub>|<i>F&#770;</i><sub>1</sub>&minus;<i>F&#770;</i><sub>0</sub>| drives <code>Alg 2</code> rapidly toward 0.900 while Theorem 5 degrades smoothly (0.112 at &plusmn;10%, 0.156 at &plusmn;20%, 0.232 at &plusmn;30%).</p></div>
<div style="break-inside:avoid;"><table class="data" style="width:94%; margin-left:auto; margin-right:auto;"><thead><tr><th>Model</th><th>Score</th><th>Naive Size (Sing.)</th><th>Alg 8 Size (q=1)</th><th>Alg 1 Size (q=1)</th><th>Seq-DIM Size (Sing., q=1)</th><th>Cls 3 Cov</th></tr></thead><tbody>__TBL4__</tbody></table>
<p class="caption" style="width:94%; margin-left:auto; margin-right:auto;">Table 4: Complete 6-class <code>satimage</code> ablation (<i>W</i><sub>33</sub>=0.616, &alpha;=0.10, &delta;=0.05, 20 splits) across <code>XGBoost</code>, <code>LogReg</code>, <code>MLP</code> and <code>1-p</code>, <code>APS</code> [3], <code>RAPS</code> [17] (&lambda;=0.02, <i>k</i><sub>reg</sub>=1). <code>SeqDIM_Opt</code> improves on PAC <code>Alg 8</code> on 9/9 cells and on unconditional <code>Alg 1</code> on 8/9 cells (all except <code>XGBoost APS</code>: 2.10 vs. 2.07). With <code>RAPS</code>, <code>SeqDIM_Opt</code> keeps 0.0&ndash;0.8% literal <i>q</i>=1 and 31&ndash;39% singletons (matching <code>NaiveMondrian</code> on <code>MLP RAPS</code>: 1.70 vs. 1.71).</p></div>

<h3>5.4 Three Fresh Zero-Overlap Vision Models on Real Human CIFAR-10H</h3>
<p>We trained <b>three independent vision classifiers strictly on the 50,000 official <code>CIFAR-10</code> training images</b> using vectorized 2,140-dim HOG + opponent-color features (zero CV overlap; 10,000/10,000 test alignment with <code>CIFAR-10H</code> [16]): <code>LinearLR</code> (PCA-300, flip TTA, <b>61.47%</b> test acc), kernel <code>Nystr&ouml;m-RBF</code> (1,200 landmarks + LR, flip TTA, <b>65.41%</b>), and a 2-seed <code>MLPClassifier(512, 256)</code> ensemble (horizontal-flip augmentation + TTA, <b>72.81%</b>). Calibration labels are sampled directly from the 47&ndash;63 real human votes/image (4.77% disagreement, zero synthetic flips).</p>
<div style="break-inside:avoid;"><table class="data"><thead><tr><th>Class (72.8% MLP)</th><th style="white-space:nowrap;">&pi;&#x2081; / &alpha;</th><th><i>W</i><sub>11</sub></th><th>Naive FPR</th><th>Alg 8 FPR</th><th>Alg 1 FPR</th><th>Seq-DIM FPR</th><th>Seq-DIM Cov</th><th>Eq. (1) Bias*</th></tr></thead><tbody>__TBL5__</tbody></table>
<p class="caption">Table 5: Binary one-vs-rest <code>CIFAR-10H</code> (72.81% 2-MLP, 40 splits, 0% literal <i>q</i>=1 for <code>SeqDIM_Opt</code> on all 13 tasks). *Population Eq. (1) bias at &pi;<sub>1</sub>=0.10, clean <i>t</i><sub>0.95</sub> (&alpha;=0.05). True-class probability drops from 0.6817 (disagreement &lt;5%) to 0.3879 (&ge;20%), causing +0.012 to +0.039 bias across all 10 classes. <b>Our PAC guarantee does not hold on this real human-noise data</b> because human label mistakes violate class-conditional independence: <code>cat</code> (0.939 vs. 0.950), <code>dog</code> (0.940 vs. 0.950), <code>cat_rare5</code> (0.886 vs. 0.900), and <code>dog_rare5</code> (0.892 vs. 0.900) all fall below target.</p></div>
<div class="figbox">__FIG6__<p class="caption">Figure 6: Fresh zero-overlap <code>CIFAR-10H</code> results (72.81% 2-MLP). Panel A: simultaneous <i>K</i>=10 mean set size across <code>1-p</code>, <code>APS</code>, and <code>RAPS</code> (20 splits, &delta;/10 per class). Panel B: audited-negative <code>dog_rare5</code> (&pi;<sub>1</sub>=0.05, &alpha;=0.10, 40 splits, independent 97.5% CP audit CI on &eta;<sub>0</sub>; <code>Alg 2</code> given known &pi;&#x0303;<sub>1</sub>, &alpha;<sub><i>V</i></sub>=0.025). Cross-checked directly against the authors&rsquo; official code (<code>github.com/msesia/conformal-label-noise</code>, <code>compute_Delta_hat_bounded</code> and <code>compute_delta_const_bounded</code>): exact 0.00 threshold difference on 120/120 splits across <i>m</i>=500, 1,000, 2,000. On a typical <i>m</i>=2,000 split (<i>n</i><sub>0</sub>=4,458, <i>n</i><sub>1</sub>=279, <i>c</i><sub>min</sub>=0.076, <i>c</i><sub>max</sub>=0.303), <code>Alg 2</code>&rsquo;s <code>delta_const_bounded</code>=0.1222 requires <i>i</i>/<i>n</i><sub>1</sub>+&Delta;&#x0302; &ge; 1.0222 while &Delta;&#x0302; &isin; [&minus;0.101, &minus;0.0005], forcing <i>q&#770;</i>=1.0 on 100% of splits. Optimistic <code>Adaptive+ (CI)</code> (Eq. (19) of [5]) falls back to <code>NaiveMondrian</code> here, giving FPR 0.273&ndash;0.282 (cov 0.942&ndash;0.949) vs. <code>PartID-EP</code> 0.276&ndash;0.330 (cov 0.941&ndash;0.958).</p></div>
<div style="break-inside:avoid;"><table class="data" style="width:96%; margin-left:auto; margin-right:auto;"><thead><tr><th>Vision Model</th><th>&alpha; / Score</th><th>Naive Size (W.Avg)</th><th>Alg 8 Size (q=1)</th><th>Alg 1 Size (q=1)</th><th>Seq-DIM Size (Sing., q=1)</th><th>Worst Avg Cls</th></tr></thead><tbody>__TBL6__</tbody></table>
<p class="caption" style="width:96%; margin-left:auto; margin-right:auto;">Table 6: Full 10-class <code>CIFAR-10H</code> across three fresh zero-overlap vision classifiers (20 splits; PAC &delta;/10 for <code>Alg 8</code>/<code>SeqDIM_Opt</code>, unconditional for <code>Alg 1</code>). <i>W.Avg</i> denotes worst class coverage averaged across the 20 splits. <code>NaiveMondrian</code> yields the smallest sets on every row, staying at or above nominal worst-class coverage on 11/14 rows (dipping slightly below on <code>LinearLR 0.05 RAPS</code>: 0.946, <code>LinearLR 0.10 RAPS</code>: 0.896, and <code>2-MLP 0.10 RAPS</code>: 0.898). At &alpha;=0.05, <code>Alg 8</code> collapses to 10.00 (100% <i>q</i>=1) on 7/7 settings, while <code>SeqDIM_Opt</code> beats unconditional <code>Alg 1</code> on 7/7 <code>&alpha;=0.05</code> settings.</p></div>

<h3>5.5 Binary Model-Family Diversity and APS Ablations (48 OpenML Cells)</h3>
<div style="break-inside:avoid;"><table class="data"><thead><tr><th>Model</th><th>Score</th><th>Naive FPR (q=1)</th><th>Alg 8 FPR (q=1)</th><th>Alg 1 FPR (q=1)</th><th>Seq-DIM FPR (q=1)</th><th>Seq-DIM Cov</th></tr></thead><tbody>__TBL7__</tbody></table>
<p class="caption">Table 7: Mean over 8 OpenML benchmarks &times; 3 models &times; 2 scores (20 matched splits/cell). Exact 48-cell counts: <b>vs. PAC <code>Alg 8</code>:</b> FPR __A8FW__ strict wins, __A8FT__ ties, __A8FL__ losses; <i>q</i>=1: __A8QW__/__A8QT__/__A8QL__. <b>vs. unconditional <code>Alg 1</code>:</b> FPR __A1FW__ strict wins, __A1FT__ ties, __A1FL__ losses; <i>q</i>=1: __A1QW__/__A1QT__/__A1QL__.</p></div>

<h2>6. Discussion and Limitations</h2>
<p><b>Summary of findings.</b> (1) Theorem 1 characterizes the naive Mondrian failure limit as the exact asymptotic wrong-class floor 1&minus;&alpha;/(1&minus;<i>W<sub>kk</sub></i>) under separation and continuity. (2) For <b>PAC calibration-conditional validity</b> under class-conditional noise, <code>SeqDIM_Opt</code> beats published PAC <code>Alg 8</code> in __A8FW__/48 OpenML FPR cells (0 losses) and avoids collapse across all 7 <code>&alpha;=0.05</code> settings on 3 fresh <code>CIFAR-10H</code> vision models (while also beating unconditional <code>Alg 1</code> on 7/7 <code>&alpha;=0.05</code> vision cells and 8/9 <code>satimage</code> cells). (3) For <b>interval-bounded &eta;<sub>0</sub></b>, Theorem 5 improves strongly over published bounded-<i>V</i> <code>Alg 2</code> (verified verbatim against the authors&rsquo; official code) across every positive box width (Figure 5: 0.232 vs. 0.781 at &plusmn;30%; audited <code>CIFAR-10H</code>: 0.277&ndash;0.308 vs. 1.000). (4) When unconditional coverage suffices under mild dispersive noise (<code>satimage</code> <i>K</i>=6, <code>CIFAR-10H</code> &alpha;=0.10), <code>NaiveMondrian</code> or <code>Alg 1</code> often yields smaller sets.</p>
<p><b>Limitations.</b> Point-identified <code>SeqDIM_Opt</code> requires known noise rates and priors. Crucially, <b>our PAC guarantee does not hold on real human-noise <code>CIFAR-10H</code></b>: human confusion breaks class-conditional noise, producing +0.012 to +0.039 Eq. (1) bias and pushing mean coverage below target on <code>cat</code> (0.939 vs. 0.950), <code>dog</code> (0.940 vs. 0.950), <code>cat_rare5</code> (0.886 vs. 0.900), and <code>dog_rare5</code> (0.892 vs. 0.900) (cf. [11]). Optimistic <code>Adaptive+</code> (Eq. (19) of [5]) relies on an extra dominance assumption and is omitted from the main distribution-free tables; on audited <code>dog_rare5</code>, <code>Adaptive+ (CI)</code> falls back to <code>NaiveMondrian</code> (FPR 0.273&ndash;0.282). Theorem 3 covers only fixed-parameter binary two-point laws. Finally, our three fresh <code>CIFAR-10</code> models use HOG/color descriptors (61.5%&ndash;72.8% acc) rather than GPU-trained deep ResNet backbones.</p>

<h2>Declarations</h2>
<div class="decl">
  <p><b>CRediT authorship contribution statement.</b> Aman Githala: Conceptualization, Methodology, Software, Validation, Formal analysis, Writing - original draft, Writing - review &amp; editing.</p>
  <p><b>Declaration of competing interest.</b> The author declares that he has no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.</p>
  <p><b>Funding.</b> No external funding was received for this work.</p>
  <p><b>Data and code availability.</b> All datasets are publicly available from OpenML, CIFAR-10, and CIFAR-10H. Complete reproducible Python scripts, archived CSV results, and the exact authors-code verification script are available at <a href="https://github.com/Aman-Git-hala/seq-dim-cp">https://github.com/Aman-Git-hala/seq-dim-cp</a>.</p>
  <p><b>Declaration of generative AI and AI-assisted technologies in the manuscript preparation process.</b> During the preparation of this work, the author used Google Antigravity in order to assist with drafting code, analysis, and manuscript preparation. After using this tool, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.</p>
</div>

<h2>References</h2>
<div class="refs">
  <p>[1] V. Vovk, A. Gammerman, and G. Shafer. <i>Algorithmic Learning in a Random World</i>. Springer, 2005.</p>
  <p>[2] J. Lei, M. G&rsquo;Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman. Distribution-free predictive inference for regression. <i>JASA</i>, 113(523):1094&ndash;1111, 2018.</p>
  <p>[3] Y. Romano, M. Sesia, and E. J. Cand&egrave;s. Classification with valid and adaptive coverage. In <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 33:3581&ndash;3591, 2020.</p>
  <p>[4] B.-S. Einbinder, S. Feldman, S. Bates, A. N. Angelopoulos, A. Gendler, and Y. Romano. Label noise robustness of conformal prediction. <i>Journal of Machine Learning Research</i>, 25(328):1&ndash;66, 2024. (arXiv:2209.14295.)</p>
  <p>[5] M. Sesia, Y. X. R. Wang, and X. Tong. Adaptive conformal classification with noisy labels. <i>Journal of the Royal Statistical Society Series B: Statistical Methodology</i>, 87(3):796&ndash;815, 2025. (doi:10.1093/jrsssb/qkae114; arXiv:2309.05092v2.)</p>
  <p>[6] C. Penso, J. Goldberger, and E. Fetaya. Conformal prediction of classifiers with many classes based on noisy labels. In <i>Proc. COPA 2025</i>, PMLR 266:82&ndash;95, 2025. (arXiv:2501.12749.)</p>
  <p>[7] T. Bortolotti, Y. X. R. Wang, X. Tong, A. Menafoglio, S. Vantini, and M. Sesia. Noise-adaptive conformal classification with marginal coverage. arXiv:2501.18060v2, 2025.</p>
  <p>[8] C. J. Clopper and E. S. Pearson. The use of confidence or fiducial limits illustrated in the case of the binomial. <i>Biometrika</i>, 26(4):404&ndash;413, 1934.</p>
  <p>[9] T. Ding, A. N. Angelopoulos, S. Bates, M. I. Jordan, and R. J. Tibshirani. Class-conditional conformal prediction with many classes. In <i>NeurIPS</i>, 36:64555&ndash;64576, 2023. (arXiv:2306.09335.)</p>
  <p>[10] C. Penso and J. Goldberger. A conformal prediction score that is robust to label noise. arXiv:2405.02648v2, 2024.</p>
  <p>[11] S. Feldman, S. Bates, and Y. Romano. Conformal prediction with corrupted labels: Uncertain imputation and robust re-weighting. arXiv:2505.04733v3, 2025.</p>
  <p>[12] J. B. Graham-Knight, J. Fayyad, N. Bayasi, P. Lasserre, and H. Najjaran. Conformal-in-the-loop for learning with imbalanced noisy data. arXiv:2411.02281v2, 2024.</p>
  <p>[13] R. Marcus, E. Peritz, and K. R. Gabriel. On closed testing procedures with special reference to ordered analysis of variance. <i>Biometrika</i>, 63(3):655&ndash;660, 1976.</p>
  <p>[14] A. N. Angelopoulos, S. Bates, E. J. Cand&egrave;s, M. I. Jordan, and L. Lei. Learn then test: Calibrating predictive algorithms to achieve risk control. <i>The Annals of Applied Statistics</i>, 19(2):1641&ndash;1662, 2025. (arXiv:2110.01052.)</p>
  <p>[15] E. Kaufmann, O. Capp&eacute;, and A. Garivier. On the complexity of best-arm identification in multi-armed bandit models. <i>Journal of Machine Learning Research</i>, 17(1):1&ndash;42, 2016.</p>
  <p>[16] J. C. Peterson, R. M. Battleday, T. L. Griffiths, and O. Russakovsky. Human uncertainty makes classification more robust. In <i>Proc. IEEE/CVF ICCV</i>, pp. 9616&ndash;9625, 2019. (doi:10.1109/iccv.2019.00971; arXiv:1908.07086.)</p>
  <p>[17] A. N. Angelopoulos, S. Bates, J. Malik, and M. I. Jordan. Uncertainty sets for image classifiers using conformal prediction. In <i>ICLR</i>, 2021. (arXiv:2009.14193.)</p>
</div>
</body></html>"""

abs_html = ABSTRACT_PLAIN.replace('1 - alpha/(1 - W_kk)', '1 &minus; &alpha;/(1 &minus; <i>W<sub>kk</sub></i>)').replace('1 - alpha', '1 &minus; &alpha;').replace('eta_1', '&eta;&#x2081;').replace('eta_0', '&eta;&#x2080;')
html_doc = (html_doc
    .replace("__ABS__", abs_html)
    .replace("__KW__", KW_HTML)
    .replace("__TBL1__", tbl1_html).replace("__TBL2__", tbl2_html)
    .replace("__TBL3A__", tbl3a_html).replace("__TBL3B__", tbl3b_html).replace("__TBL3C__", tbl3c_html)
    .replace("__TBL4__", tbl4_html).replace("__TBL5__", tbl5_html).replace("__TBL6__", tbl6_html).replace("__TBL7__", tbl7_html)
    .replace("__FIG1__", figs['fig1_thm1.svg']).replace("__FIG2__", figs['fig2_scaling.svg'])
    .replace("__FIG3__", figs['fig3_thm5.svg']).replace("__FIG4__", figs['fig4_openml.svg'])
    .replace("__FIG5__", figs['fig5_box_sensitivity.svg']).replace("__FIG6__", figs['fig6_cifar10h.svg'])
    .replace("__A8FW__", str(a8_fw)).replace("__A8FT__", str(a8_ft)).replace("__A8FL__", str(a8_fl))
    .replace("__A8QW__", str(a8_qw)).replace("__A8QT__", str(a8_qt)).replace("__A8QL__", str(a8_ql))
    .replace("__A1FW__", str(a1_fw)).replace("__A1FT__", str(a1_ft)).replace("__A1FL__", str(a1_fl))
    .replace("__A1QW__", str(a1_qw)).replace("__A1QT__", str(a1_qt)).replace("__A1QL__", str(a1_ql))
    .replace("__A2KPW__", str(a2_kw)).replace("__A2KPT__", str(a2_kt)).replace("__A2KPL__", str(a2_kl)))

assert '\u2014' not in html_doc and '&mdash;' not in html_doc and '---' not in html_doc
assert 'cleanlab' not in html_doc.lower() and 'SesiaDKW2s' not in html_doc
assert not re.findall(r'__[A-Z0-9]+__', html_doc), f'Leftover tokens: {re.findall(r"__[A-Z0-9]+__", html_doc)}'
body_only = html_doc.split('<h2>References</h2>')[0]
uncited = [k for k in range(1, 18) if not re.search(rf'\[(?:[^\]]*\b)?{k}\b(?:[^\]]*)\]', body_only)]
assert not uncited, f'Uncited refs: {uncited}'

html_path = os.path.join(SCRATCH, 'pr_manuscript.html')
pdf_root = os.path.join(BASE, 'manuscript.pdf')
pdf_sub = os.path.join(SUB, 'manuscript.pdf')
with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html_doc)
subprocess.run([CHROME, '--headless', '--disable-gpu', '--no-sandbox',
                f'--print-to-pdf={pdf_root}', '--no-pdf-header-footer', f'file://{html_path}'],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
shutil.copy2(pdf_root, pdf_sub)

# ---------- Write BibTeX (17 verified references) ----------
BIBTEX = r"""@book{vovk2005,
  author    = {Vovk, Vladimir and Gammerman, Alex and Shafer, Glenn},
  title     = {Algorithmic Learning in a Random World},
  publisher = {Springer},
  year      = {2005}
}
@article{lei2018,
  author  = {Lei, Jing and G'Sell, Max and Rinaldo, Alessandro and Tibshirani, Ryan J. and Wasserman, Larry},
  title   = {Distribution-free predictive inference for regression},
  journal = {Journal of the American Statistical Association},
  volume  = {113}, number = {523}, pages = {1094--1111}, year = {2018},
  doi     = {10.1080/01621459.2017.1307116}
}
@inproceedings{romano2020,
  author    = {Romano, Yaniv and Sesia, Matteo and Cand{\`e}s, Emmanuel J.},
  title     = {Classification with valid and adaptive coverage},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {33}, pages = {3581--3591}, year = {2020}
}
@article{einbinder2024,
  author  = {Einbinder, Bat-Sheva and Feldman, Shai and Bates, Stephen and Angelopoulos, Anastasios N. and Gendler, Asaf and Romano, Yaniv},
  title   = {Label noise robustness of conformal prediction},
  journal = {Journal of Machine Learning Research},
  volume  = {25}, number = {328}, pages = {1--66}, year = {2024}
}
@article{sesia2025,
  author  = {Sesia, Matteo and Wang, Y. X. Rachel and Tong, Xin},
  title   = {Adaptive conformal classification with noisy labels},
  journal = {Journal of the Royal Statistical Society Series B: Statistical Methodology},
  volume  = {87}, number = {3}, pages = {796--815}, year = {2025},
  doi     = {10.1093/jrsssb/qkae114}
}
@inproceedings{penso2025,
  author    = {Penso, Coby and Goldberger, Jacob and Fetaya, Ethan},
  title     = {Conformal prediction of classifiers with many classes based on noisy labels},
  booktitle = {Proceedings of the 14th Symposium on Conformal and Probabilistic Prediction with Applications (COPA), PMLR},
  volume    = {266}, pages = {82--95}, year = {2025}
}
@misc{bortolotti2025,
  author = {Bortolotti, Teresa and Wang, Y. X. Rachel and Tong, Xin and Menafoglio, Alessandra and Vantini, Simone and Sesia, Matteo},
  title  = {Noise-adaptive conformal classification with marginal coverage},
  howpublished = {arXiv:2501.18060v2}, year = {2025}
}
@article{clopper1934,
  author  = {Clopper, C. J. and Pearson, E. S.},
  title   = {The use of confidence or fiducial limits illustrated in the case of the binomial},
  journal = {Biometrika}, volume = {26}, number = {4}, pages = {404--413}, year = {1934},
  doi     = {10.1093/biomet/26.4.404}
}
@inproceedings{ding2023,
  author    = {Ding, Tiffany and Angelopoulos, Anastasios N. and Bates, Stephen and Jordan, Michael I. and Tibshirani, Ryan J.},
  title     = {Class-conditional conformal prediction with many classes},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {36}, pages = {64555--64576}, year = {2023}
}
@misc{penso2024,
  author = {Penso, Coby and Goldberger, Jacob},
  title  = {A conformal prediction score that is robust to label noise},
  howpublished = {arXiv:2405.02648v2}, year = {2024}
}
@misc{feldman2025,
  author = {Feldman, Shai and Bates, Stephen and Romano, Yaniv},
  title  = {Conformal prediction with corrupted labels: Uncertain imputation and robust re-weighting},
  howpublished = {arXiv:2505.04733v3}, year = {2025}
}
@misc{grahamknight2024,
  author = {Graham-Knight, John Brandon and Fayyad, Jamil and Bayasi, Nourhan and Lasserre, Patricia and Najjaran, Homayoun},
  title  = {Conformal-in-the-loop for learning with imbalanced noisy data},
  howpublished = {arXiv:2411.02281v2}, year = {2024}
}
@article{marcus1976,
  author  = {Marcus, Ruth and Peritz, Eric and Gabriel, K. R.},
  title   = {On closed testing procedures with special reference to ordered analysis of variance},
  journal = {Biometrika}, volume = {63}, number = {3}, pages = {655--660}, year = {1976},
  doi     = {10.1093/biomet/63.3.655}
}
@article{angelopoulos2025ltt,
  author  = {Angelopoulos, Anastasios N. and Bates, Stephen and Cand{\`e}s, Emmanuel J. and Jordan, Michael I. and Lei, Lihua},
  title   = {Learn then test: Calibrating predictive algorithms to achieve risk control},
  journal = {The Annals of Applied Statistics},
  volume  = {19}, number = {2}, pages = {1641--1662}, year = {2025}
}
@article{kaufmann2016,
  author  = {Kaufmann, {\'E}milie and Capp{\'e}, Olivier and Garivier, Aur{\'e}lien},
  title   = {On the complexity of best-arm identification in multi-armed bandit models},
  journal = {Journal of Machine Learning Research},
  volume  = {17}, number = {1}, pages = {1--42}, year = {2016}
}
@inproceedings{peterson2019,
  author    = {Peterson, Joshua C. and Battleday, Ruairidh M. and Griffiths, Thomas L. and Russakovsky, Olga},
  title     = {Human uncertainty makes classification more robust},
  booktitle = {Proc. IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {9616--9625}, year = {2019}, doi = {10.1109/iccv.2019.00971}
}
@inproceedings{angelopoulos2021raps,
  author    = {Angelopoulos, Anastasios N. and Bates, Stephen and Malik, Jitendra and Jordan, Michael I.},
  title     = {Uncertainty sets for image classifiers using conformal prediction},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2021}
}
"""
with open(os.path.join(SUB, 'references.bib'), 'w', encoding='utf-8') as f:
    f.write(BIBTEX.lstrip())

# ---------- Write Elsevier elsarticle LaTeX (ready for Overleaf / Editorial Manager) ----------
def tex_escape(s):
    return s.replace('_', r'\_').replace('%', r'\%').replace('&', r'\&').replace('#', r'\#')

tex_t4_rows = '\n'.join(
    f"{fam} & \\texttt{{{sc}}} & {sub.loc['NaiveMondrian'].mean_set_size:.2f} ({sub.loc['NaiveMondrian'].singleton_rate*100:.0f}\\%) & "
    f"{sub.loc['Sesia2024_Alg8'].mean_set_size:.2f} ({sub.loc['Sesia2024_Alg8'].q_eq1*100:.1f}\\%) & "
    f"{sub.loc['Sesia2024_Alg1'].mean_set_size:.2f} ({sub.loc['Sesia2024_Alg1'].q_eq1*100:.1f}\\%) & "
    f"{sub.loc['SeqDIM_Opt'].mean_set_size:.2f} ({sub.loc['SeqDIM_Opt'].singleton_rate*100:.0f}\\%, {sub.loc['SeqDIM_Opt'].q_eq1*100:.1f}\\%) & "
    f"{sub.loc['SeqDIM_Opt'].cls3_cov:.3f} \\\\"
    for fam in ['XGBoost', 'LogReg', 'MLP'] for sc in ['1-p', 'APS', 'RAPS']
    for sub in [pr1[(pr1['model']==fam) & (pr1['score']==sc)].set_index('method')]
)
tex_t3c_rows = '\n'.join(
    f"\\texttt{{{tex_escape(ds)}}} & {sub.loc['Sesia2024_Alg2'].mean_fpr:.3f} ({sub.loc['Sesia2024_Alg2'].q_eq1*100:.0f}\\%) & "
    f"{sub.loc['Sesia2024_Alg2'].mean_cov:.3f} & {sub.loc['SeqDIM_PartID_KnownPi'].mean_fpr:.3f} ({sub.loc['SeqDIM_PartID_KnownPi'].q_eq1*100:.0f}\\%) & "
    f"{sub.loc['SeqDIM_PartID_EstPi'].mean_fpr:.3f} ({sub.loc['SeqDIM_PartID_EstPi'].q_eq1*100:.0f}\\%) & "
    f"{sub.loc['SeqDIM_PartID_EstPi'].mean_cov:.3f} \\\\"
    for ds in dset_order for sub in [a2o[a2o['dataset']==ds].set_index('method')]
)
tex_t6_rows = '\n'.join(
    f"{flbl} ({acc_t}) & {al:.2f}/\\texttt{{{sc}}} & {sub.loc['NaiveMondrian'].mean_set_size:.2f} ({sub.loc['NaiveMondrian'].worst_avg_cls:.3f}) & "
    f"{sub.loc['Sesia2024_Alg8'].mean_set_size:.2f} ({sub.loc['Sesia2024_Alg8'].q_eq1*100:.0f}\\%) & "
    f"{sub.loc['Sesia2024_Alg1'].mean_set_size:.2f} ({sub.loc['Sesia2024_Alg1'].q_eq1*100:.0f}\\%) & "
    f"{sub.loc['SeqDIM_Opt'].mean_set_size:.2f} ({sub.loc['SeqDIM_Opt'].singleton_rate*100:.1f}\\%, {sub.loc['SeqDIM_Opt'].q_eq1*100:.1f}\\%) & "
    f"{sub.loc['SeqDIM_Opt'].worst_avg_cls:.3f} \\\\"
    for fam, flbl, acc_t in [('LinearLR','LinearLR','61.5\\%'),('NystroemRBF','Nystr\\\"{o}m-RBF','65.4\\%'),('MLP_2seed','2-MLP ens.','72.8\\%')]
    for sub_m in [pr2[pr2['model']==fam]]
    for al in [0.10, 0.05]
    for sc in sorted(sub_m[sub_m['alpha']==al]['score'].unique(), key=lambda s: ['1-p','APS','RAPS'].index(s))
    for sub in [sub_m[(sub_m['alpha']==al) & (sub_m['score']==sc)].set_index('method')]
)
tex_t7_rows = '\n'.join(
    f"{fam} & \\texttt{{{sc}}} & {g6.loc[(fam,sc,'NaiveMondrian')].mean_fpr:.3f} ({g6.loc[(fam,sc,'NaiveMondrian')].q_eq1*100:.0f}\\%) & "
    f"{g6.loc[(fam,sc,'Sesia2024_Alg8')].mean_fpr:.3f} ({g6.loc[(fam,sc,'Sesia2024_Alg8')].q_eq1*100:.1f}\\%) & "
    f"{g6.loc[(fam,sc,'Sesia2024_Alg1')].mean_fpr:.3f} ({g6.loc[(fam,sc,'Sesia2024_Alg1')].q_eq1*100:.1f}\\%) & "
    f"{g6.loc[(fam,sc,'SeqDIM_Opt')].mean_fpr:.3f} ({g6.loc[(fam,sc,'SeqDIM_Opt')].q_eq1*100:.1f}\\%) & "
    f"{g6.loc[(fam,sc,'SeqDIM_Opt')].mean_cov:.3f} \\\\"
    for fam in ['XGBoost','LogReg','MLP'] for sc in ['1-p','APS']
)
tex_abs = tex_escape(ABSTRACT_PLAIN).replace('1 - alpha/(1 - W\\_kk)', r'$1 - \alpha/(1 - W_{kk})$').replace('1 - alpha', r'$1 - \alpha$').replace('eta\\_1', r'$\eta_1$').replace('eta\\_0', r'$\eta_0$')
tex_hl = '\n'.join(f'\\item {tex_escape(h)}' for h in HIGHLIGHTS)
tex_kw = ' \\sep '.join(KEYWORDS)

TEX_DOC = r"""\documentclass[preprint,12pt]{elsarticle}
\usepackage{amsmath,amssymb,amsthm,booktabs,graphicx,hyperref}
\newtheorem{theorem}{Theorem}
\journal{Pattern Recognition}

\begin{document}
\begin{frontmatter}

\title{The Noise-Induced False-Inclusion Phase Transition in Class-Conditional Conformal Prediction: Sharp Limits, Sample Complexity, and Fixed-Sequence De-Noising}

\author[du]{Aman Githala\corref{cor1}}
\ead{amangithala51@ce.du.ac.in}
\cortext[cor1]{Corresponding author.}
\affiliation[du]{organization={Computer Science, Faculty of Technology, University of Delhi}, city={New Delhi}, country={India}}

\begin{abstract}
""" + tex_abs + r"""
\end{abstract}

\begin{keyword}
""" + tex_kw + r"""
\end{keyword}

\end{frontmatter}

\section{Introduction}
Split conformal prediction (CP) \cite{vovk2005,lei2018} converts classifier scores into prediction sets $C(X)$ with distribution-free coverage. Marginal CP guarantees $\mathbb{P}(Y \in C(X)) \ge 1-\alpha$ on average, which can mask low coverage on rare classes; class-conditional (Mondrian) CP calibrates a separate threshold $q_k$ per class \cite{vovk2005,romano2020}. Under label noise, Einbinder et al.~\cite{einbinder2024} showed that dispersive noise keeps standard CP conservative. Sesia, Wang, and Tong~\cite{sesia2025} derived the exact linear CDF-mixture inversion identity for label-conditional conformal classification under class-dependent contamination, introducing Algorithm~1 (unconditional label-conditional coverage), Algorithm~2 (bounded contamination matrix uncertainty), and Algorithm~8 (PAC calibration-conditional coverage, Section~A6.2 of \cite{sesia2025}), together with a CIFAR-10H evaluation. Penso, Goldberger, and Fetaya~\cite{penso2025} developed trace inversion for marginal coverage across many classes.

This paper studies severe class imbalance with noisy calibration labels, addressing four questions: (1) the exact purity barrier $W_{kk} = 1 - \alpha$ and asymptotic wrong-class inclusion floor for naive Mondrian CP; (2) when stochastic dominance holds or breaks under exact Bayes scores versus instance-dependent false negatives; (3) the binary fixed-noise-rate sample-complexity floor separating valid from non-vacuous thresholds; and (4) whether exact fixed-sequence Clopper--Pearson bounds tighten PAC calibration-conditional inversion (vs.~Algorithm~8) and binary interval-bounded $\eta_0$ calibration (vs.~Algorithm~2).

\section{Related Work}
Split and Mondrian CP \cite{vovk2005,lei2018,romano2020} guarantee validity under exchangeability, with clustered CP \cite{ding2023} pooling across many clean rare classes. Under label noise, Einbinder et al.~\cite{einbinder2024} studied dispersive dominance; Penso and Goldberger~\cite{penso2024} designed noise-robust scores; Penso, Goldberger, and Fetaya~\cite{penso2025} introduced trace inversion for marginal coverage; Bortolotti et al.~\cite{bortolotti2025} analyzed noise-adaptive marginal guarantees; Feldman, Bates, and Romano~\cite{feldman2025} addressed corrupted/missing labels via uncertain imputation and re-weighting; and Graham-Knight et al.~\cite{grahamknight2024} integrated CP into imbalanced noisy learning. Our closest reference is Sesia, Wang, and Tong~\cite{sesia2025}, whose mixture identity (Eq.~\eqref{eq:mix}) we reuse directly and against whose Algorithms~1, 2, and 8 we benchmark throughout.

\section{Setup and Linear Mixture Identity}
Let $(X,Y)$ follow a clean distribution on $\mathcal{X}\times\{1,\ldots,K\}$ with priors $\pi_j = \mathbb{P}(Y=j) > 0$. We observe $n$ i.i.d.\ noisy calibration pairs $(X_i,\tilde{Y}_i)$ under class-conditional noise ($\tilde{Y} \perp X \mid Y$) with invertible row-stochastic transition matrix $T_{jk} = \mathbb{P}(\tilde{Y}=k \mid Y=j)$. Let $\tilde{\pi}_k = \sum_j \pi_j T_{jk}$ and $W_{kj} := \mathbb{P}(Y=j \mid \tilde{Y}=k) = \pi_j T_{jk}/\tilde{\pi}_k$. For conformity scores $s(x,\ell) \in [0,1]$ (smaller means more conforming), $C(x)=\{\ell: s(x,\ell)\le q_\ell\}$. Defining $M_{j,\ell}(t):=\mathbb{P}(s(X,\ell)\le t\mid Y=j)$ and $\tilde{M}_{k,\ell}(t):=\mathbb{P}(s(X,\ell)\le t\mid \tilde{Y}=k)$, total probability yields \cite{sesia2025}:
\begin{equation}\label{eq:mix}
\tilde{M}(t) = W M(t) \implies M_{\ell,\ell}(t) = \sum_{k=1}^{K} (W^{-1})_{\ell,k}\,\tilde{M}_{k,\ell}(t).
\end{equation}
For $K=2$, write $\eta_0 := T_{01}$, $\eta_1 := T_{10}$, $\tau := 1-\eta_0-\eta_1 > 0$, $n_k = \sum_i \mathbf{1}[\tilde{Y}_i=k]$, and $S_{k,\ell}(t)=\sum_{i:\tilde{Y}_i=k}\mathbf{1}[s(X_i,\ell)\le t]$.

\section{Theoretical Results}

\begin{theorem}[Noise-Induced False-Inclusion Phase Transition]
Let $\alpha\in(0,1)$ and $W_{kk}<1$, and denote $\bar{M}_{-k,k}(t):=\sum_{j\neq k}[W_{kj}/(1-W_{kk})]M_{j,k}(t)$. Let $\hat{q}_k^{\mathrm{naive}}$ be the split-conformal quantile computed on the $n_k$ calibration points with $\tilde{Y}_i=k$. Suppose $\sup_{j\neq k}M_{j,k}(1-\delta)=0$ for some $\delta\in(0,1)$. Then as $n_k\to\infty$:
\begin{enumerate}
\item If $W_{kk}>1-\alpha$ and $M_{k,k}(1-\delta)>(1-\alpha)/W_{kk}$, then $\hat{q}_k^{\mathrm{naive}}\le 1-\delta$ a.s.\ eventually, yielding zero asymptotic wrong-class inclusion ($\bar{M}_{-k,k}(\hat{q}_k^{\mathrm{naive}})=0$).
\item If $W_{kk}<1-\alpha$, then $\hat{q}_k^{\mathrm{naive}}\ge 1-\delta$ a.s.\ eventually. If both $M_{k,k}$ and $\bar{M}_{-k,k}$ are continuous on $[1-\delta,1]$ with $\bar{M}_{-k,k}$ strictly increasing on $[1-\delta,1]$ and $M_{k,k}(1)=\bar{M}_{-k,k}(1)=1$, then $\hat{q}_k^{\mathrm{naive}}\to t^*$ a.s., where $t^*\in(1-\delta,1)$ uniquely solves $W_{kk}M_{k,k}(t^*)+(1-W_{kk})\bar{M}_{-k,k}(t^*)=1-\alpha$, so
\[\bar{M}_{-k,k}(\hat{q}_k^{\mathrm{naive}}) \longrightarrow \frac{1-\alpha-W_{kk}M_{k,k}(t^*)}{1-W_{kk}} \ge 1 - \frac{\alpha}{1-W_{kk}},\]
with equality when $M_{k,k}(1-\delta)=1$ (for $K=2$, this equals $\mathbb{P}(1\in C_{\mathrm{naive}}(X)\mid Y=0)$ identically). Inclusion reaches 100\% only if wrong-class scores place a point mass exceeding $\alpha/(1-W_{kk})$ at $t=1$, or as $W_{kk}\to 0$.
\item For $K=2$, $W_{11}=1-\alpha$ occurs at $\eta_0^* = [\alpha/(1-\alpha)][\pi_1/(1-\pi_1)](1-\eta_1)$.
\end{enumerate}
\end{theorem}
\begin{proof}
Write $\tilde{M}_{k,k}(t)=W_{kk}M_{k,k}(t)+(1-W_{kk})\bar{M}_{-k,k}(t)$ and apply Glivenko--Cantelli to $\hat{\tilde{M}}_{k,k}$. Part~(1) uses $\tilde{M}_{k,k}(1-\delta)>1-\alpha$. In part~(2), $\tilde{M}_{k,k}(1-\delta)\le W_{kk}<1-\alpha<1=\tilde{M}_{k,k}(1)$; continuity of both $M_{k,k}$ and $\bar{M}_{-k,k}$ with strict monotonicity of $\bar{M}_{-k,k}$ yields a unique root $t^*\in(1-\delta,1)$ by the intermediate value theorem, and bracketing $t^*\pm\varepsilon$ with $M_{k,k}(t^*)\le 1$ finishes the limit. Part~(3) rearranges $W_{11}=1-\alpha$.
\end{proof}

\begin{theorem}[Under-Coverage vs.\ Over-Coverage Condition]
Under class-conditional noise with $W_{kk}<1$, stochastic dominance $\tilde{M}_{k,k}(t)\le M_{k,k}(t)$ for all $t$ \cite{einbinder2024} holds iff $\bar{M}_{-k,k}(t)\le M_{k,k}(t)$ for all $t\in[0,1]$. Moreover: (1) for $K=2$ and Bayes score $s(x,k)=1-\mathbb{P}(Y=k\mid X=x)$, this holds unconditionally whenever $\eta_0+\eta_1<1$; (2) for $K=3$ exact Bayes scores, there exists a distribution with $T_{21}=0.80$ yielding $\tilde{M}_{1,1}(0.50)-M_{1,1}(0.50)=+0.0644$ (naive coverage $0.8148$ vs.\ target $0.86$, while every valid calibrator including the clean oracle must include class~1 on all inputs); (3) for $K=2$ with $\eta_0=0$ ($W_{11}=1$), instance-dependent false negatives dropping hard positives give $\tilde{M}_{1,1}(0.5)=0.7692>0.5000$.
\end{theorem}
\begin{proof}
Factor $\tilde{M}_{k,k}(t)-M_{k,k}(t)=(1-W_{kk})[\bar{M}_{-k,k}(t)-M_{k,k}(t)]$. For (1), let $p(X)=\mathbb{P}(Y=1\mid X)$ and $u=1-t$. From $\mathbb{E}[p\mathbf{1}_{p\ge u}]\ge u\mathbb{P}(p\ge u)$ and $\mathbb{E}[p\mathbf{1}_{p<u}]\le u\mathbb{P}(p<u)$, cross-multiplying, adding $\mathbb{P}(p\ge u,Y=1)\mathbb{P}(p\ge u,Y=0)$, and dividing by $\pi_1\pi_0$ gives $M_{1,1}(t)\ge M_{0,1}(t)$. For (2), take regions $R_0,R_1$ (mass $0.5$ each) with $\mathbb{P}(Y\mid R_0)=(0.55,0.45,0)$, $\mathbb{P}(Y\mid R_1)=(0.125,0,0.875)$, and $T_{21}=0.80, T_{22}=0.20, T_{11}=T_{33}=1$. For (3), let half of positives be easy ($s=0.1$) and half hard ($s=0.8$, dropped w.p.\ $0.70$).
\end{proof}

\begin{theorem}[Fixed-Parameter Binary Sample-Complexity Lower Bound]
Fix known binary $(\pi_0,\pi_1,\eta_0,\eta_1)$ with $\tau>0$, $\alpha\in(0,1)$, $\gamma\in(0,\min(\alpha,1-\alpha))$, and $\delta,\beta\in(0,1/2)$. On two-atom laws $\{a,b\}$ with $s(a,1)<t_0<s(b,1)$, $M_{1,1}^{(0)}(t_0)=1-\alpha-\gamma$, $M_{1,1}^{(1)}(t_0)=1-\alpha+\gamma$, $P_0^{(0)}(a)=1/2$, and $2\gamma\pi_1\eta_1/[\pi_0(1-\eta_0)]<1/2$, any calibrator valid w.p.\ $\ge 1-\delta$ on $P^{(0)}$ and outputting $\hat{q}_1\le t_0$ w.p.\ $\ge 1-\beta$ on $P^{(1)}$ obeys
\[n \ge \frac{\mathrm{kl}(1-\beta,\delta)}{\mathrm{KL}(\tilde{P}^{(1)}\|\tilde{P}^{(0)})} \ge \frac{(W^{-1}_{1,1})^2 v_1^{(0)}}{4\tilde{\pi}_1\gamma^2}\,\mathrm{kl}(1-\beta,\delta),\]
where $W^{-1}_{1,1}=(1-\eta_0)\tilde{\pi}_1/(\pi_1\tau)$ and $v_1^{(0)}=\tilde{M}_{1,1}^{(0)}(t_0)(1-\tilde{M}_{1,1}^{(0)}(t_0))$.
\end{theorem}
\begin{proof}
Set $P_0^{(1)}(a)=1/2 - 2\gamma\pi_1\eta_1/[\pi_0(1-\eta_0)]$. The $\tilde{Y}=0$ laws agree while the $\tilde{Y}=1$ atom mass shifts by $\Delta=2\gamma\tilde{\pi}_1/W^{-1}_{1,1}$. Applying the KL data-processing inequality \cite{kaufmann2016} on $\{\hat{q}_1\le t_0\}$ and $\mathrm{KL}\le \chi^2 = \Delta^2/(\tilde{\pi}_1 v_1^{(0)})$ completes the proof. (This is a fixed-parameter two-point bound, not a general unknown-$T$ minimax rate.)
\end{proof}

\begin{theorem}[Fixed-Sequence Exact Inversion: Seq-DIM-CP]
Fix a deterministic descending grid $1=t_1>\cdots>t_G\ge 0$ and $\alpha,\delta\in(0,1)$. For each class $\ell$, write $a_k=(W^{-1})_{\ell,k}$ and select $\delta_{\ell,k}>0$ depending only on $(W^{-1},n_1,\ldots,n_K)$ with $\sum_k\delta_{\ell,k}=\delta/K$ (minimizing $\sum_k |a_k|\sqrt{\ln(1/\delta_{\ell,k})/(2n_k)}$). Define
\[L_\ell(t_r):=\sum_{a_k>0} a_k\,\mathrm{Beta}^{-1}(\delta_{\ell,k}; S_{k,\ell}(t_r), n_k-S_{k,\ell}(t_r)+1) + \sum_{a_k<0} a_k\,\mathrm{Beta}^{-1}(1-\delta_{\ell,k}; S_{k,\ell}(t_r)+1, n_k-S_{k,\ell}(t_r)),\]
with boundary values $0$ at $S=0$ and $1$ at $S=n_k$. Output $\hat{q}_\ell^{\mathrm{SeqDIM}}:=t_{r^*-1}$ where $r^*$ is the first index with $L_\ell(t_r)<1-\alpha$ (or $1$ if $r^*=1$). Conditioned on $(n_1,\ldots,n_K)$ (and unconditionally by the tower property), with no union bound over $G$, $\mathbb{P}_{\mathcal{D}_{\mathrm{cal}}}(\forall\ell: \mathbb{P}(Y\in C_{\mathrm{SeqDIM}}(X)\mid Y=\ell,\mathcal{D}_{\mathrm{cal}})\ge 1-\alpha)\ge 1-\delta$.
\end{theorem}
\begin{proof}
Let $r_0=\min\{r: M_{\ell,\ell}(t_r)<1-\alpha\}$. Monotonicity of $M_{\ell,\ell}$ and downward stopping imply any invalid output requires $L_\ell(t_{r_0})\ge 1-\alpha$ \cite{marcus1976,angelopoulos2025ltt}. Exact Clopper--Pearson limits \cite{clopper1934} for independent Binomials $S_{k,\ell}(t_{r_0})$ and union bounds over $k$ and $\ell$ complete the proof.
\end{proof}

\begin{theorem}[Binary $\eta_1$-Invariance and Corner-Attained Bounds]
Under binary class-conditional noise with $\eta_0+\eta_1<1$ and $\pi_1>0$ (so $\eta_0<\tilde{\pi}_1$),
\begin{equation}\label{eq:eta1inv}
M_{1,1}(t) = \tilde{M}_{1,1}(t) + \frac{\eta_0(1-\tilde{\pi}_1)}{\tilde{\pi}_1-\eta_0}\,\big(\tilde{M}_{1,1}(t)-\tilde{M}_{0,1}(t)\big),
\end{equation}
so $\eta_1$ enters only implicitly via the observable prior $\tilde{\pi}_1$. Since $c(\eta_0,\tilde{\pi}_1):=\eta_0(1-\tilde{\pi}_1)/(\tilde{\pi}_1-\eta_0)$ strictly increases in $\eta_0$ and decreases in $\tilde{\pi}_1$, on any box $[e_{\mathrm{lo}},e_{\mathrm{hi}}]\times[p_{\mathrm{lo}},p_{\mathrm{hi}}]$ with $e_{\mathrm{hi}}<p_{\mathrm{lo}}$ and valid $l_1\le\tilde{M}_{1,1}(t)$, $u_0\ge\tilde{M}_{0,1}(t)$, we have $M_{1,1}(t)\ge l_1+\min\{c(e_{\mathrm{lo}},p_{\mathrm{hi}})(l_1-u_0),\, c(e_{\mathrm{hi}},p_{\mathrm{lo}})(l_1-u_0)\}$. Replacing $[p_{\mathrm{lo}},p_{\mathrm{hi}}]$ by a Clopper--Pearson CI for $n_1/n$ at $\delta_\pi$ ($\delta_\pi+\delta_1+\delta_0=\delta$) gives finite-sample validity without knowing $\tilde{\pi}_1$ or $\eta_1$.
\end{theorem}
\begin{proof}
Substitute $\pi_1\tau=\tilde{\pi}_1-\eta_0$ into Eq.~\eqref{eq:mix} to obtain Eq.~\eqref{eq:eta1inv}. Since $\partial c/\partial\eta_0>0$ and $\partial c/\partial\tilde{\pi}_1<0$, the affine map $c\mapsto l_1+c(l_1-u_0)$ achieves its minimum at an endpoint.
\end{proof}

\section{Experiments}
We benchmark against published Algorithms~1 (unconditional), 2 (bounded $V$, $\hat{\zeta}_1=0$ for $K=2$), and 8 (PAC) of Sesia, Wang, and Tong~\cite{sesia2025}, reporting actual false-inclusion rate $\mathrm{FPR}=\mathbb{P}(k\in C(X)\mid Y\neq k)$, literal $\mathbb{P}(\hat{q}_k=1)$, mean set size, and singleton rate. (Full tables for Theorem~1 verification, sample-size scaling, $K=3$ counterexample, and known-noise OpenML appear in the accompanying PDF and CSV archive.)

\begin{table}[h]\centering\scriptsize
\caption{Bounded-$\eta_0$ comparison on 8 OpenML benchmarks ($\pm 30\%$ box, 20 splits). Alg~2 receives known $\tilde{\pi}_1$ and $\alpha_V=0$.}
\begin{tabular}{lccccc}\toprule
Dataset & Alg 2 FPR ($q=1$) & Alg 2 Cov & PartID-KP FPR ($q=1$) & PartID-EP FPR ($q=1$) & PartID-EP Cov \\\midrule
""" + tex_t3c_rows + r"""
\bottomrule\end{tabular}\end{table}

\begin{table}[h]\centering\scriptsize
\caption{Complete 6-class \texttt{satimage} ablation ($W_{33}=0.616$, $\alpha=0.10$, $\delta=0.05$, 20 splits) across \texttt{1-p}, APS \cite{romano2020}, and RAPS \cite{angelopoulos2021raps}.}
\begin{tabular}{llccccc}\toprule
Model & Score & Naive Size (Sing.) & Alg 8 Size ($q=1$) & Alg 1 Size ($q=1$) & Seq-DIM Size (Sing., $q=1$) & Cls 3 Cov \\\midrule
""" + tex_t4_rows + r"""
\bottomrule\end{tabular}\end{table}

\begin{table}[h]\centering\scriptsize
\caption{Full 10-class CIFAR-10H \cite{peterson2019} across three fresh zero-overlap vision classifiers trained strictly on CIFAR-10 train (20 splits). \emph{W.Avg} denotes worst class coverage averaged over 20 splits.}
\begin{tabular}{llccccc}\toprule
Model (Acc) & $\alpha$/Score & Naive Size (W.Avg) & Alg 8 Size ($q=1$) & Alg 1 Size ($q=1$) & Seq-DIM Size (Sing., $q=1$) & Worst Avg Cls \\\midrule
""" + tex_t6_rows + r"""
\bottomrule\end{tabular}\end{table}

\begin{table}[h]\centering\scriptsize
\caption{Mean across 8 OpenML benchmarks $\times$ 3 models $\times$ 2 scores (20 splits/cell). vs.~Alg~8: FPR """ + f"{a8_fw}/{a8_ft}/{a8_fl}" + r""" (W/T/L), $q=1$ """ + f"{a8_qw}/{a8_qt}/{a8_ql}" + r""". vs.~Alg~1: FPR """ + f"{a1_fw}/{a1_ft}/{a1_fl}" + r""", $q=1$ """ + f"{a1_qw}/{a1_qt}/{a1_ql}" + r""".}
\begin{tabular}{llccccc}\toprule
Model & Score & Naive FPR ($q=1$) & Alg 8 FPR ($q=1$) & Alg 1 FPR ($q=1$) & Seq-DIM FPR ($q=1$) & Seq-DIM Cov \\\midrule
""" + tex_t7_rows + r"""
\bottomrule\end{tabular}\end{table}

\section{Discussion and Limitations}
Theorem~1 characterizes naive Mondrian failure as the exact asymptotic wrong-class floor $1-\alpha/(1-W_{kk})$ under separation and continuity. For PAC calibration-conditional validity under class-conditional noise, Seq-DIM-CP outperforms published Alg~8 in """ + f"{a8_fw}/48" + r""" strict OpenML FPR cells (0 losses) and avoids collapse on all 7/7 $\alpha=0.05$ CIFAR-10H settings (also outperforming unconditional Alg~1 on 7/7 $\alpha=0.05$ vision settings and 8/9 \texttt{satimage} cells). Under interval-bounded $\eta_0$, Theorem~5 beats published Alg~2 (verified to exact 0.00 threshold agreement on 120/120 audited \texttt{dog\_rare5} splits against \texttt{github.com/msesia/conformal-label-noise}) across every positive box width (0.232 vs.~0.781 at $\pm 30\%$; audited CIFAR-10H 0.277--0.308 vs.~1.000). Optimistic \texttt{Adaptive+} (Eq.~(19) of \cite{sesia2025}) is excluded from the main distribution-free tables because its Proposition~2 guarantee requires an extra dominance condition $\inf_t\Delta_k(t)\ge\delta(n_k,n_*)-(1-\alpha)/n_k$ that fails under Theorem~2's counterexamples; on audited \texttt{dog\_rare5}, \texttt{Adaptive+ (CI)} falls back to naive Mondrian (FPR 0.273--0.282, coverage 0.942--0.949). Under mild dispersive noise (\texttt{satimage} $K=6$, CIFAR-10H $\alpha=0.10$), naive Mondrian or Alg~1 can produce smaller sets (with naive worst-class coverage $\ge 0.896$ on CIFAR-10H). Crucially, our PAC guarantee does not hold on real human-noise CIFAR-10H because human mistakes violate class-conditional independence: Eq.~\eqref{eq:mix} exhibits $+0.012$ to $+0.039$ bias and mean coverage falls below target on \texttt{cat} (0.939 vs.~0.950), \texttt{dog} (0.940 vs.~0.950), \texttt{cat\_rare5} (0.886 vs.~0.900), and \texttt{dog\_rare5} (0.892 vs.~0.900) (cf.~\cite{feldman2025}). Other limitations include the known-noise assumption of SeqDIM\_Opt, the fixed-parameter binary scope of Theorem~3, and HOG/color CIFAR-10 backbones (61.5\%--72.8\% accuracy).

\section*{CRediT authorship contribution statement}
\textbf{Aman Githala:} Conceptualization, Methodology, Software, Validation, Formal analysis, Writing -- original draft, Writing -- review \& editing.

\section*{Declaration of competing interest}
The author declares that he has no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{Funding}
No external funding was received for this work.

\section*{Data and code availability}
All datasets are publicly available from OpenML, CIFAR-10, and CIFAR-10H. Complete reproducible Python scripts, archived CSV results, and the authors-code verification script are available at \url{https://github.com/Aman-Git-hala/seq-dim-cp}.

\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}
During the preparation of this work, the author used Google Antigravity in order to assist with drafting code, analysis, and manuscript preparation. After using this tool, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.

\bibliographystyle{elsarticle-num}
\bibliography{references}
\end{document}
"""
with open(os.path.join(SUB, 'manuscript.tex'), 'w', encoding='utf-8') as f:
    f.write(TEX_DOC)

# ---------- Cover Letter (brief 1-paragraph, states fit + subscription track) ----------
COVER_LETTER = """Dear Editor-in-Chief, Pattern Recognition,

Please consider our original manuscript, "The Noise-Induced False-Inclusion Phase Transition in Class-Conditional Conformal Prediction: Sharp Limits, Sample Complexity, and Fixed-Sequence De-Noising," for publication as a Research Article in Pattern Recognition via the standard subscription publishing route. Fitting the journal's focus on statistical classification and uncertainty quantification, this paper establishes the exact asymptotic wrong-class false-inclusion floor for naive Mondrian conformal prediction under label noise and score separation, proves binary Bayes-score immunity alongside multi-class and instance-dependent counterexamples, derives a fixed-parameter binary sample-complexity lower bound, and introduces Seq-DIM-CP and a binary eta_1-invariance bound that outperform published PAC Algorithm 8 and bounded-uncertainty Algorithm 2 of Sesia, Wang, and Tong (JRSS-B, 2025) across 8 OpenML benchmarks (including OCR and remote-sensing classification) and real human label noise on CIFAR-10H using three freshly trained zero-overlap classifiers, while candidly documenting regimes where naive Mondrian or unconditional Algorithm 1 remains tighter. The manuscript is original, not under consideration elsewhere, and accompanied by separate Highlights, a Graphical Abstract, CRediT and competing-interest statements, and Elsevier's required Generative AI declaration.

Sincerely,
Aman Githala
Computer Science, Faculty of Technology, University of Delhi
amangithala51@ce.du.ac.in
"""
with open(os.path.join(SUB, 'cover_letter.txt'), 'w', encoding='utf-8') as f:
    f.write(COVER_LETTER)

# ---------- Also export highlights.docx (minimal valid OOXML, zero extra deps) ----------
import zipfile, html as _html
def write_highlights_docx(path, bullets):
    paras = ['<w:p><w:r><w:rPr><w:b/></w:rPr><w:t>Highlights</w:t></w:r></w:p>']
    for b in bullets:
        esc = _html.escape(b)
        paras.append(f'<w:p><w:r><w:t xml:space="preserve">&#x2022; {esc}</w:t></w:r></w:p>')
    doc_xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
               '<w:body>' + ''.join(paras) + '<w:sectPr/></w:body></w:document>')
    ct_xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
              '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
              '<Default Extension="xml" ContentType="application/xml"/>'
              '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
              '</Types>')
    rels_xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
                '</Relationships>')
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('[Content_Types].xml', ct_xml)
        zf.writestr('_rels/.rels', rels_xml)
        zf.writestr('word/document.xml', doc_xml)

write_highlights_docx(os.path.join(SUB, 'highlights.docx'), HIGHLIGHTS)

print(f"Abstract words: {abs_wc}/250 | Keywords: {len(KEYWORDS)}/6 | Highlights max chars: {max(len(h) for h in HIGHLIGHTS)}/85")
print(f"Rendered {pdf_root} ({os.path.getsize(pdf_root)/1024:.1f} KB)")
print(f"Graphical abstract PNG: {os.path.getsize(os.path.join(SUB, 'graphical_abstract.png'))/1024:.1f} KB")
print(f"PDF pages: {len(re.findall(rb'/Type\s*/Page[^s]', open(pdf_root, 'rb').read()))}")
print(f"48-cell counts -> Alg8 FPR {a8_fw}/{a8_ft}/{a8_fl}, q1 {a8_qw}/{a8_qt}/{a8_ql} | Alg1 FPR {a1_fw}/{a1_ft}/{a1_fl}, q1 {a1_qw}/{a1_qt}/{a1_ql} | Alg2 vs PartID-KP {a2_kw}/{a2_kt}/{a2_kl}")
