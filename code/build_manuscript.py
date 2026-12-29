"""
Builds the final verified, zero-overlap, toned-down manuscript:
  - manuscript.html (with 5 data-driven vector SVG figures)
  - manuscript.pdf  (via headless Chrome)

Integrates:
  - Corrected Theorem 1 (1 - alpha / (1 - W_kk))
  - Real published Sesia, Wang, and Tong (JRSS-B 2025) Alg 1, Alg 2, and Alg 8
  - Fresh zero-overlap CIFAR-10 2-MLP ensemble (72.81% test acc) paired with CIFAR-10H
  - Fully verified bibliography (all 18 cited refs checked via arXiv/CrossRef/publisher pages)
  - Accurate AI-assistance and reproducibility statement
"""
import os, subprocess, math
import numpy as np
import pandas as pd

BASE = '/Users/coldpea/Desktop/Research/Independent_Research/conformal_noise_vacuity'
RES = os.path.join(BASE, 'results')
SCRATCH = '/Users/coldpea/.gemini/antigravity/brain/3712e659-d2b8-4256-9494-d6f058533317/scratch'

r1 = pd.read_csv(os.path.join(RES, 'rev1_thm1_exact.csv'))
r2 = pd.read_csv(os.path.join(RES, 'rev2_n_scaling.csv'))
r3 = pd.read_csv(os.path.join(RES, 'rev3_k3_honest.csv'))
r4 = pd.read_csv(os.path.join(RES, 'rev4_openml_real_sesia.csv'))
r4b = pd.read_csv(os.path.join(RES, 'rev4b_satimage_k6.csv'))
r6 = pd.read_csv(os.path.join(RES, 'rev6_48cells_real_sesia.csv'))
a2o = pd.read_csv(os.path.join(RES, 'alg2_openml_bounded.csv'))
fc_bin = pd.read_csv(os.path.join(RES, 'fresh_cifar10_binary.csv'))
fc_k10 = pd.read_csv(os.path.join(RES, 'fresh_cifar10_k10.csv'))
fc_aud = pd.read_csv(os.path.join(RES, 'fresh_cifar10_audited_alg2.csv'))
fc_diag = pd.read_csv(os.path.join(RES, 'fresh_cifar10_instdep.csv'))
e3b = pd.read_csv(os.path.join(RES, 'exp3_thm5_partial_id.csv'))

# Dynamic exact counts for 48 cells
pf6 = r6.pivot_table(index=['dataset', 'model', 'score'], columns='method', values='mean_fpr')
pq6 = r6.pivot_table(index=['dataset', 'model', 'score'], columns='method', values='q_eq1')
a8_fpr_w = int((pf6['SeqDIM_Opt'] < pf6['Sesia2024_Alg8']).sum())
a8_fpr_t = int((pf6['SeqDIM_Opt'] == pf6['Sesia2024_Alg8']).sum())
a8_fpr_l = int((pf6['SeqDIM_Opt'] > pf6['Sesia2024_Alg8']).sum())
a8_q1_w  = int((pq6['SeqDIM_Opt'] < pq6['Sesia2024_Alg8']).sum())
a8_q1_t  = int((pq6['SeqDIM_Opt'] == pq6['Sesia2024_Alg8']).sum())
a8_q1_l  = int((pq6['SeqDIM_Opt'] > pq6['Sesia2024_Alg8']).sum())
a1_fpr_w = int((pf6['SeqDIM_Opt'] < pf6['Sesia2024_Alg1']).sum())
a1_fpr_t = int((pf6['SeqDIM_Opt'] == pf6['Sesia2024_Alg1']).sum())
a1_fpr_l = int((pf6['SeqDIM_Opt'] > pf6['Sesia2024_Alg1']).sum())
a1_q1_w  = int((pq6['SeqDIM_Opt'] < pq6['Sesia2024_Alg1']).sum())
a1_q1_t  = int((pq6['SeqDIM_Opt'] == pq6['Sesia2024_Alg1']).sum())
a1_q1_l  = int((pq6['SeqDIM_Opt'] > pq6['Sesia2024_Alg1']).sum())

# Dynamic Alg 2 vs SeqDIM_PartID counts on 8 OpenML sets
pa2 = a2o.pivot_table(index='dataset', columns='method', values='mean_fpr')
a2_kp_w = int((pa2['SeqDIM_PartID_KnownPi'] < pa2['Sesia2024_Alg2']).sum())
a2_kp_t = int((pa2['SeqDIM_PartID_KnownPi'] == pa2['Sesia2024_Alg2']).sum())
a2_kp_l = int((pa2['SeqDIM_PartID_KnownPi'] > pa2['Sesia2024_Alg2']).sum())


def svg_fig1_thm1():
    W_svg, H_svg = 620, 200
    x0, y0, pw, ph = 56, 18, 420, 138
    w_min, w_max = 0.48, 0.98
    def sx(w): return x0 + (w - w_min) / (w_max - w_min) * pw
    def sy(v): return y0 + (1.0 - v) * ph
    alpha = 0.10
    parts = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">']
    parts.append(f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fff"/>')
    for gv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        parts.append(f'<line x1="{x0}" y1="{sy(gv):.1f}" x2="{x0+pw}" y2="{sy(gv):.1f}" stroke="#e5e7eb" stroke-width="0.8"/>')
        parts.append(f'<text x="{x0-6}" y="{sy(gv)+3:.1f}" text-anchor="end" font-size="7.9" fill="#333">{gv:.1f}</text>')
    for wv in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:
        parts.append(f'<line x1="{sx(wv):.1f}" y1="{y0}" x2="{sx(wv):.1f}" y2="{y0+ph}" stroke="#f0f2f5" stroke-width="0.7"/>')
        parts.append(f'<text x="{sx(wv):.1f}" y="{y0+ph+12}" text-anchor="middle" font-size="7.8" fill="#333">{wv:.2f}</text>')
    parts.append(f'<line x1="{sx(0.90):.1f}" y1="{y0}" x2="{sx(0.90):.1f}" y2="{y0+ph}" stroke="#c0392b" stroke-width="1.4" stroke-dasharray="3.5,2.5"/>')
    parts.append(f'<text x="{sx(0.90)-4:.1f}" y="{y0+11:.1f}" text-anchor="end" font-size="7.5" fill="#c0392b">W&#x2081;&#x2081; = 1 &minus; &alpha; = 0.90</text>')
    ws = np.linspace(0.49, 0.90, 80)
    pts = ' '.join(f'{sx(w):.1f},{sy(max(0.0, 1.0 - alpha/(1.0-w))):.1f}' for w in ws)
    pts += f' {sx(0.90):.1f},{sy(0.0):.1f} {sx(0.97):.1f},{sy(0.0):.1f}'
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#0d3b66" stroke-width="2.2"/>')
    for r in r1.itertuples():
        parts.append(f'<circle cx="{sx(r.W11):.1f}" cy="{sy(r.emp_fpr):.1f}" r="3.2" fill="#fff" stroke="#0d3b66" stroke-width="1.5"/>')
    nm_r4 = r4[r4['method'] == 'NaiveMondrian']
    for idx_i, r in enumerate(nm_r4.itertuples()):
        jx = (idx_i - 3.5) * 2.1
        parts.append(f'<polygon points="{sx(r.W11)+jx:.1f},{sy(r.mean_fpr)-3.1:.1f} {sx(r.W11)+jx-2.8:.1f},{sy(r.mean_fpr)+2.3:.1f} {sx(r.W11)+jx+2.8:.1f},{sy(r.mean_fpr)+2.3:.1f}" fill="#c0392b" opacity="0.85"/>')
    lx = x0 + pw + 14
    parts.append(f'<line x1="{lx}" y1="48" x2="{lx+22}" y2="48" stroke="#0d3b66" stroke-width="2.2"/>')
    parts.append(f'<text x="{lx+27}" y="51" font-size="7.7" fill="#222">Thm 1: 1 &minus; &alpha;/(1&minus;W&#x2081;&#x2081;)</text>')
    parts.append(f'<circle cx="{lx+11}" cy="70" r="3.1" fill="#fff" stroke="#0d3b66" stroke-width="1.5"/>')
    parts.append(f'<text x="{lx+27}" y="73" font-size="7.7" fill="#222">Separated sim. (n=30k)</text>')
    parts.append(f'<polygon points="{lx+11},89 {lx+8},95 {lx+14},95" fill="#c0392b" opacity="0.85"/>')
    parts.append(f'<text x="{lx+27}" y="95" font-size="7.7" fill="#222">8 OpenML Naive FPRs</text>')
    parts.append(f'<text x="{lx+27}" y="106" font-size="7.2" fill="#555">(floor = 0.300; q=1 is 0%)</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#222" stroke-width="0.9"/>')
    parts.append(f'<text x="{x0+pw/2}" y="{y0+ph+27}" text-anchor="middle" font-size="8.8" fill="#111">Posterior purity W&#x2081;&#x2081; = P(Y = 1 | Y&#771; = 1)</text>')
    parts.append(f'<text x="15" y="{y0+ph/2}" text-anchor="middle" font-size="8.8" fill="#111" transform="rotate(-90 15 {y0+ph/2})">Wrong-class FPR P(1 &isin; C(X) | Y = 0)</text>')
    parts.append('</svg>')
    return '\n'.join(parts)


def svg_fig2_scaling():
    W_svg, H_svg = 620, 200
    x0, y0, pw, ph = 56, 16, 412, 138
    log_min, log_max = math.log10(1300), math.log10(40000)
    def sx(n): return x0 + (math.log10(n) - log_min) / (log_max - log_min) * pw
    def sy(v): return y0 + (1.0 - v) * ph
    parts = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">']
    parts.append(f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fff"/>')
    for gv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        parts.append(f'<line x1="{x0}" y1="{sy(gv):.1f}" x2="{x0+pw}" y2="{sy(gv):.1f}" stroke="#e5e7eb" stroke-width="0.8"/>')
        parts.append(f'<text x="{x0-6}" y="{sy(gv)+3:.1f}" text-anchor="end" font-size="7.8" fill="#333">{gv:.2f}</text>')
    for nv in [1500, 3000, 5000, 10000, 20000, 35000]:
        parts.append(f'<line x1="{sx(nv):.1f}" y1="{y0}" x2="{sx(nv):.1f}" y2="{y0+ph}" stroke="#f0f2f5" stroke-width="0.7"/>')
        parts.append(f'<text x="{sx(nv):.1f}" y="{y0+ph+12}" text-anchor="middle" font-size="7.7" fill="#333">{nv:,}</text>')
    parts.append(f'<line x1="{x0}" y1="{sy(0.65):.1f}" x2="{x0+pw}" y2="{sy(0.65):.1f}" stroke="#7f8c8d" stroke-width="1.0" stroke-dasharray="2,2"/>')
    lx = sx(4237.0)
    parts.append(f'<line x1="{lx:.1f}" y1="{y0}" x2="{lx:.1f}" y2="{y0+ph}" stroke="#555" stroke-width="1.1" stroke-dasharray="3,2.5"/>')
    parts.append(f'<text x="{lx+4:.1f}" y="{y0+ph-5:.1f}" font-size="7.2" fill="#333">Thm 3 LB (n=4,237)</text>')
    series = [
        ('NaiveMondrian',  'Naive Mondrian (floor 0.65)', '#7f8c8d', '5,3',   1.7),
        ('Sesia2024_Alg8', 'Sesia Alg 8 (PAC, &delta;)',  '#c0392b', '',      1.9),
        ('Sesia2024_Alg1', 'Sesia Alg 1 (uncond.)',       '#d35400', '2.5,2', 1.7),
        ('SeqDIM_EstPi',   'Seq-DIM (est. &pi;&#x0303;&#x2081;)', '#2e86ab', '4,2', 1.8),
        ('SeqDIM_Opt',     'Seq-DIM (PAC, &delta;)',      '#0d3b66', '',      2.2),
    ]
    for idx_s, (key, lbl, col, dash, sw) in enumerate(series):
        sub = r2[r2['method'] == key].sort_values('n')
        pts = ' '.join(f'{sx(r.n):.1f},{sy(r.mean_fpr):.1f}' for r in sub.itertuples())
        da = f'stroke-dasharray="{dash}"' if dash else ''
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}" {da}/>')
        for r in sub.itertuples():
            parts.append(f'<circle cx="{sx(r.n):.1f}" cy="{sy(r.mean_fpr):.1f}" r="2.4" fill="{col}"/>')
        ly = y0 + 22 + idx_s * 20
        parts.append(f'<line x1="{x0+pw+12}" y1="{ly}" x2="{x0+pw+34}" y2="{ly}" stroke="{col}" stroke-width="{sw}" {da}/>')
        parts.append(f'<circle cx="{x0+pw+23}" cy="{ly}" r="2.1" fill="{col}"/>')
        parts.append(f'<text x="{x0+pw+39}" y="{ly+3}" font-size="7.7" fill="#222">{lbl}</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#222" stroke-width="0.9"/>')
    parts.append(f'<text x="{x0+pw/2}" y="{y0+ph+27}" text-anchor="middle" font-size="8.8" fill="#111">Noisy calibration sample size n (log scale)</text>')
    parts.append(f'<text x="15" y="{y0+ph/2}" text-anchor="middle" font-size="8.8" fill="#111" transform="rotate(-90 15 {y0+ph/2})">False-inclusion rate P(1 &isin; C(X) | Y=0)</text>')
    parts.append('</svg>')
    return '\n'.join(parts)


def svg_fig3_thm5():
    W_svg, H_svg = 620, 176
    parts = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">']
    parts.append(f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fff"/>')
    ox, oy, pw, ph = 52, 22, 226, 114
    parts.append(f'<text x="{ox+pw/2}" y="13" text-anchor="middle" font-size="9.3" font-weight="bold" fill="#111">A. &eta;&#x2081;-Invariance (given only &eta;&#x2080;=0.02)</text>')
    for gv in [0.0, 0.5, 0.9, 1.0]:
        gy = oy + (1.0 - gv) * ph
        parts.append(f'<line x1="{ox}" y1="{gy:.1f}" x2="{ox+pw}" y2="{gy:.1f}" stroke="{"#c0392b" if gv==0.9 else "#e5e7eb"}" stroke-width="0.9" {"stroke-dasharray=\"3,2\"" if gv==0.9 else ""}/>')
        parts.append(f'<text x="{ox-5}" y="{gy+3:.1f}" text-anchor="end" font-size="7.4" fill="#333">{gv:.1f}</text>')
    e1_rows = e3b[e3b['test'].str.startswith('Eta1Inv')]
    bw = 18
    for i, r in enumerate(e1_rows.itertuples()):
        cx = ox + (i + 0.5) * (pw / len(e1_rows))
        h1 = r.mean_cov * ph; h2 = r.p_valid * ph
        parts.append(f'<rect x="{cx-bw-1:.1f}" y="{oy+ph-h1:.1f}" width="{bw}" height="{h1:.1f}" fill="#5b8fb9"/>')
        parts.append(f'<rect x="{cx+1:.1f}" y="{oy+ph-h2:.1f}" width="{bw}" height="{h2:.1f}" fill="#0d3b66"/>')
        parts.append(f'<text x="{cx:.1f}" y="{oy+ph+11}" text-anchor="middle" font-size="7.5" fill="#222">&eta;&#x2081;={r.test.split("=")[1]}</text>')
    parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="none" stroke="#222" stroke-width="0.8"/>')
    ox2, oy2, pw2, ph2 = 344, 22, 250, 114
    parts.append(f'<text x="{ox2+pw2/2}" y="13" text-anchor="middle" font-size="9.3" font-weight="bold" fill="#111">B. Unknown &eta;&#x2080; &isin; [0.01, 0.03]: P(Cov &ge; 0.90)</text>')
    for gv in [0.0, 0.5, 0.95]:
        gy = oy2 + (1.0 - gv) * ph2
        parts.append(f'<line x1="{ox2}" y1="{gy:.1f}" x2="{ox2+pw2}" y2="{gy:.1f}" stroke="{"#c0392b" if gv==0.95 else "#e5e7eb"}" stroke-width="0.9" {"stroke-dasharray=\"3,2\"" if gv==0.95 else ""}/>')
        parts.append(f'<text x="{ox2-5}" y="{gy+3:.1f}" text-anchor="end" font-size="7.4" fill="#333">{gv:.2f}</text>')
    for i, te0 in enumerate(['0.01', '0.02', '0.03']):
        cx = ox2 + (i + 0.5) * (pw2 / 3)
        sub = e3b[e3b['test'] == f'Box_trueE0={te0}']
        vm = float(sub[sub['method'] == 'Midpoint(0.02)']['p_valid'].iloc[0])
        vb = float(sub[sub['method'] == 'PartID[0.01,0.03]']['p_valid'].iloc[0])
        parts.append(f'<rect x="{cx-21:.1f}" y="{oy2+ph2-max(1.5,vm*ph2):.1f}" width="20" height="{max(1.5, vm*ph2):.1f}" fill="#c0392b"/>')
        parts.append(f'<text x="{cx-11:.1f}" y="{oy2+ph2-max(1.5, vm*ph2)-3:.1f}" text-anchor="middle" font-size="7.1" fill="#c0392b">{vm:.2f}</text>')
        parts.append(f'<rect x="{cx+1:.1f}" y="{oy2+ph2-vb*ph2:.1f}" width="20" height="{vb*ph2:.1f}" fill="#0d3b66"/>')
        parts.append(f'<text x="{cx+11:.1f}" y="{oy2+ph2-vb*ph2-3:.1f}" text-anchor="middle" font-size="7.1" fill="#0d3b66">{vb:.3f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{oy2+ph2+11}" text-anchor="middle" font-size="7.5" fill="#222">true &eta;&#x2080;={te0}</text>')
    parts.append(f'<rect x="{ox2}" y="{oy2}" width="{pw2}" height="{ph2}" fill="none" stroke="#222" stroke-width="0.8"/>')
    ly = 164
    for lx, col, txt in [(58, '#5b8fb9', 'Mean cov. (A)'), (158, '#0d3b66', 'P(Cov &ge; 0.90) / PartID (A, B)'), (348, '#c0392b', 'Naive Midpoint(0.02) (B) / target line')]:
        parts.append(f'<rect x="{lx}" y="{ly-7}" width="10" height="7" fill="{col}"/>')
        parts.append(f'<text x="{lx+14}" y="{ly}" font-size="7.7" fill="#222">{txt}</text>')
    parts.append('</svg>')
    return '\n'.join(parts)


def svg_fig4_real():
    dsets = ['pendigits_9', 'letter_A', 'page-blocks', 'optdigits_8', 'bank_mkt', 'satimage_c4', 'wine_white_hi', 'mammography']
    short = ['pendigits', 'letter_A', 'page-blk', 'optdigits', 'bank_mkt', 'satimage', 'wine_hi', 'mammogr.']
    methods = [('OracleClean', 'Oracle', '#7f8c8d'),
               ('NaiveMondrian', 'Naive', '#e67e22'),
               ('Sesia2024_Alg8', 'Sesia Alg 8 (PAC)', '#c0392b'),
               ('Sesia2024_Alg1', 'Sesia Alg 1 (uncond.)', '#2e86ab'),
               ('SeqDIM_Opt', 'Seq-DIM (PAC)', '#0d3b66')]
    W_svg, H_svg = 660, 198
    ox, oy, pw, ph = 50, 14, 592, 138
    parts = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">']
    parts.append(f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fff"/>')
    for gv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gy = oy + (1.0 - gv) * ph
        parts.append(f'<line x1="{ox}" y1="{gy:.1f}" x2="{ox+pw}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="0.8"/>')
        parts.append(f'<text x="{ox-5}" y="{gy+3:.1f}" text-anchor="end" font-size="7.8" fill="#333">{gv:.2f}</text>')
    parts.append(f'<line x1="{ox}" y1="{oy+(1-0.30)*ph:.1f}" x2="{ox+pw}" y2="{oy+(1-0.30)*ph:.1f}" stroke="#555" stroke-width="0.9" stroke-dasharray="3,2"/>')
    slot = pw / len(dsets); bw = 9.5
    for di, ds in enumerate(dsets):
        cx = ox + (di + 0.5) * slot
        sub = r4[r4['dataset'] == ds].set_index('method')
        for mi, (mk, _, col) in enumerate(methods):
            v = float(sub.loc[mk, 'mean_fpr'])
            bx = cx + (mi - 2.5) * (bw + 1.4)
            h = max(1.0, v * ph)
            parts.append(f'<rect x="{bx:.1f}" y="{oy+ph-h:.1f}" width="{bw}" height="{h:.1f}" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{oy+ph+11}" text-anchor="middle" font-size="7.6" fill="#222">{short[di]}</text>')
    parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="none" stroke="#222" stroke-width="0.8"/>')
    parts.append(f'<text x="14" y="{oy+ph/2}" text-anchor="middle" font-size="8.5" fill="#111" transform="rotate(-90 14 {oy+ph/2})">False-inclusion rate P(1 &isin; C(X) | Y=0)</text>')
    lx = 72
    for mk, lbl, col in methods:
        parts.append(f'<rect x="{lx}" y="182" width="10" height="7" fill="{col}"/>')
        parts.append(f'<text x="{lx+13}" y="188" font-size="7.7" fill="#222">{lbl}</text>')
        lx += 92 if len(lbl) < 12 else 124
    parts.append('</svg>')
    return '\n'.join(parts)


def svg_fig5_fresh_cifar10h():
    W_svg, H_svg = 650, 186
    parts = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;">']
    parts.append(f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fff"/>')

    ox, oy, pw, ph = 46, 22, 274, 114
    parts.append(f'<text x="{ox+pw/2}" y="13" text-anchor="middle" font-size="9.1" font-weight="bold" fill="#111">A. Fresh CIFAR-10H K=10 Mean Set Size</text>')
    for gv in [0, 2, 4, 6, 8, 10]:
        gy = oy + (1.0 - gv / 10.0) * ph
        parts.append(f'<line x1="{ox}" y1="{gy:.1f}" x2="{ox+pw}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="0.8"/>')
        parts.append(f'<text x="{ox-5}" y="{gy+3:.1f}" text-anchor="end" font-size="7.4" fill="#333">{gv}</text>')
    cfgs = [(0.10, '1-p'), (0.10, 'APS'), (0.05, '1-p'), (0.05, 'APS')]
    methods_a = [('OracleClean', '#7f8c8d'), ('NaiveMondrian', '#e67e22'), ('Sesia2024_Alg8', '#c0392b'), ('Sesia2024_Alg1', '#2e86ab'), ('SeqDIM_Opt', '#0d3b66')]
    slot = pw / len(cfgs); bw = 8.8
    for ci, (al, sc) in enumerate(cfgs):
        cx = ox + (ci + 0.5) * slot
        sub = fc_k10[(fc_k10['alpha'] == al) & (fc_k10['score'] == sc)].set_index('method')
        for mi, (mk, col) in enumerate(methods_a):
            val = float(sub.loc[mk, 'mean_set_size'])
            bx = cx + (mi - 2.5) * (bw + 1.2)
            h = max(1.2, (val / 10.0) * ph)
            parts.append(f'<rect x="{bx:.1f}" y="{oy+ph-h:.1f}" width="{bw}" height="{h:.1f}" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{oy+ph+10}" text-anchor="middle" font-size="7.3" fill="#222">&alpha;={al:.2f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{oy+ph+19}" text-anchor="middle" font-size="7.0" fill="#444">{sc}</text>')
    parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="none" stroke="#222" stroke-width="0.8"/>')

    # Panel B: Audited-eta0 dog_rare5 comparing Sesia Alg 2 vs SeqDIM_PartID_KP vs SeqDIM_PartID_EP (FPR!)
    ox2, oy2, pw2, ph2 = 374, 22, 250, 114
    parts.append(f'<text x="{ox2+pw2/2}" y="13" text-anchor="middle" font-size="9.1" font-weight="bold" fill="#111">B. Audited-&eta;&#x2080; dog_rare5 FPR (Alg 2 vs. PartID)</text>')
    for gv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gy = oy2 + (1.0 - gv) * ph2
        parts.append(f'<line x1="{ox2}" y1="{gy:.1f}" x2="{ox2+pw2}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="0.8"/>')
        parts.append(f'<text x="{ox2-5}" y="{gy+3:.1f}" text-anchor="end" font-size="7.4" fill="#333">{gv:.2f}</text>')
    ms = [500, 1000, 2000]
    slot2 = pw2 / len(ms); bw2 = 17.0
    m_b = [('Sesia2024_Alg2_KP', '#c0392b'), ('SeqDIM_PartID_KP', '#2e86ab'), ('SeqDIM_PartID_EP', '#0d3b66')]
    for i, mv in enumerate(ms):
        cx = ox2 + (i + 0.5) * slot2
        sub = fc_aud[fc_aud['m_audit_neg'] == mv].set_index('method')
        ehi = float(sub['mean_e_hi'].iloc[0])
        for mi, (mk, col) in enumerate(m_b):
            val = float(sub.loc[mk, 'mean_fpr'])
            bx = cx + (mi - 1.5) * (bw2 + 2.0)
            h = max(1.2, val * ph2)
            parts.append(f'<rect x="{bx:.1f}" y="{oy2+ph2-h:.1f}" width="{bw2}" height="{h:.1f}" fill="{col}"/>')
            parts.append(f'<text x="{bx+bw2/2:.1f}" y="{oy2+ph2-h-2.5:.1f}" text-anchor="middle" font-size="6.4" fill="{col}">{val:.2f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{oy2+ph2+10}" text-anchor="middle" font-size="7.3" fill="#222">m={mv:,}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{oy2+ph2+19}" text-anchor="middle" font-size="6.8" fill="#444">(e_hi={ehi*100:.2f}%)</text>')
    parts.append(f'<rect x="{ox2}" y="{oy2}" width="{pw2}" height="{ph2}" fill="none" stroke="#222" stroke-width="0.8"/>')

    ly = 175
    for lx, col, txt in [(24, '#7f8c8d', 'Oracle'), (69, '#e67e22', 'Naive'), (112, '#c0392b', 'Alg 8 (A) / Alg 2 (B)'), (212, '#2e86ab', 'Alg 1 (A) / PartID-KP (B)'), (338, '#0d3b66', 'Seq-DIM (A) / PartID-EP (B)')]:
        parts.append(f'<rect x="{lx}" y="{ly-7}" width="9" height="7" fill="{col}"/>')
        parts.append(f'<text x="{lx+12}" y="{ly}" font-size="7.2" fill="#222">{txt}</text>')
    parts.append('</svg>')
    return '\n'.join(parts)


# ---- Tables directly from CSVs ----
t1_rows = []
for pi1 in [0.10, 0.05, 0.02, 0.01, 0.005]:
    e10 = (0.10 / 0.90) * (pi1 / (1 - pi1)) * 100
    e05 = (0.05 / 0.95) * (pi1 / (1 - pi1)) * 100
    t1_rows.append(f'<tr><td>{pi1:.3f}</td><td>{e10:.3f}% ({e10*10:.2f} / 1,000)</td><td>{e05:.3f}% ({e05*10:.2f} / 1,000)</td></tr>')
tbl1_html = '\n'.join(t1_rows)

t2_rows = []
for nv in sorted(r2['n'].unique()):
    sub = r2[r2['n'] == nv].set_index('method')
    t2_rows.append(
        f'<tr><td>{nv:,}</td>'
        f'<td>{sub.loc["NaiveMondrian","mean_fpr"]:.3f} ({sub.loc["NaiveMondrian","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["Sesia2024_Alg8","mean_fpr"]:.3f} ({sub.loc["Sesia2024_Alg8","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["Sesia2024_Alg1","mean_fpr"]:.3f} ({sub.loc["Sesia2024_Alg1","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["SeqDIM_EstPi","mean_fpr"]:.3f} ({sub.loc["SeqDIM_EstPi","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["SeqDIM_Opt","mean_fpr"]:.3f} ({sub.loc["SeqDIM_Opt","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["SeqDIM_Opt","p_valid"]:.2f}</td></tr>'
    )
tbl2_html = '\n'.join(t2_rows)

tbl3_k3 = '\n'.join(
    f'<tr><td><code>{r.method}</code></td><td>{r.mean_cov:.4f}</td><td>{r.p_valid:.2f}</td>'
    f'<td>{r.mean_fpr:.4f}</td><td>{r.frac_all_incl:.2f}</td></tr>'
    for r in r3.itertuples()
)

t3_rows = []
for ds in ['pendigits_9', 'letter_A', 'page-blocks', 'optdigits_8', 'bank_mkt', 'satimage_c4', 'wine_white_hi', 'mammography']:
    sub = r4[r4['dataset'] == ds].set_index('method')
    r0 = sub.iloc[0]
    t3_rows.append(
        f'<tr><td><code>{ds}</code></td><td>{int(r0.n):,}</td><td>{r0.pi1*100:.2f}%</td>'
        f'<td>{sub.loc["Marginal","mean_cov"]:.3f}</td>'
        f'<td>{sub.loc["NaiveMondrian","mean_fpr"]:.3f} ({sub.loc["NaiveMondrian","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["Sesia2024_Alg8","mean_fpr"]:.3f} ({sub.loc["Sesia2024_Alg8","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["Sesia2024_Alg1","mean_fpr"]:.3f} ({sub.loc["Sesia2024_Alg1","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["SeqDIM_Opt","mean_fpr"]:.3f} ({sub.loc["SeqDIM_Opt","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["SeqDIM_Opt","mean_cov"]:.3f}</td></tr>'
    )
gm4 = r4.groupby('method')[['mean_cov', 'mean_fpr', 'q_eq1']].mean()
t3_rows.append(
    f'<tr class="sep"><td>Mean (8 sets)</td><td>&ndash;</td><td>&ndash;</td>'
    f'<td>{gm4.loc["Marginal","mean_cov"]:.3f}</td>'
    f'<td>{gm4.loc["NaiveMondrian","mean_fpr"]:.3f} ({gm4.loc["NaiveMondrian","q_eq1"]*100:.1f}%)</td>'
    f'<td>{gm4.loc["Sesia2024_Alg8","mean_fpr"]:.3f} ({gm4.loc["Sesia2024_Alg8","q_eq1"]*100:.1f}%)</td>'
    f'<td>{gm4.loc["Sesia2024_Alg1","mean_fpr"]:.3f} ({gm4.loc["Sesia2024_Alg1","q_eq1"]*100:.1f}%)</td>'
    f'<td>{gm4.loc["SeqDIM_Opt","mean_fpr"]:.3f} ({gm4.loc["SeqDIM_Opt","q_eq1"]*100:.1f}%)</td>'
    f'<td>{gm4.loc["SeqDIM_Opt","mean_cov"]:.3f}</td></tr>'
)
tbl3_html = '\n'.join(t3_rows)

# New Table 3c: Bounded-V Sesia2024_Alg2 vs SeqDIM_PartID (8 OpenML sets, +-30% eta0 box)
t3c_rows = []
for ds in ['pendigits_9', 'letter_A', 'page-blocks', 'optdigits_8', 'bank_mkt', 'satimage_c4', 'wine_white_hi', 'mammography']:
    sub = a2o[a2o['dataset'] == ds].set_index('method')
    t3c_rows.append(
        f'<tr><td><code>{ds}</code></td>'
        f'<td>{sub.loc["Sesia2024_Alg2","mean_fpr"]:.3f} ({sub.loc["Sesia2024_Alg2","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["Sesia2024_Alg2","mean_cov"]:.3f}</td>'
        f'<td>{sub.loc["SeqDIM_PartID_KnownPi","mean_fpr"]:.3f} ({sub.loc["SeqDIM_PartID_KnownPi","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["SeqDIM_PartID_EstPi","mean_fpr"]:.3f} ({sub.loc["SeqDIM_PartID_EstPi","q_eq1"]*100:.0f}%)</td>'
        f'<td>{sub.loc["SeqDIM_PartID_EstPi","mean_cov"]:.3f}</td></tr>'
    )
ga2 = a2o.groupby('method')[['mean_cov', 'mean_fpr', 'q_eq1']].mean()
t3c_rows.append(
    f'<tr class="sep"><td>Mean (8 sets)</td>'
    f'<td>{ga2.loc["Sesia2024_Alg2","mean_fpr"]:.3f} ({ga2.loc["Sesia2024_Alg2","q_eq1"]*100:.1f}%)</td>'
    f'<td>{ga2.loc["Sesia2024_Alg2","mean_cov"]:.3f}</td>'
    f'<td>{ga2.loc["SeqDIM_PartID_KnownPi","mean_fpr"]:.3f} ({ga2.loc["SeqDIM_PartID_KnownPi","q_eq1"]*100:.1f}%)</td>'
    f'<td>{ga2.loc["SeqDIM_PartID_EstPi","mean_fpr"]:.3f} ({ga2.loc["SeqDIM_PartID_EstPi","q_eq1"]*100:.1f}%)</td>'
    f'<td>{ga2.loc["SeqDIM_PartID_EstPi","mean_cov"]:.3f}</td></tr>'
)
tbl3c_html = '\n'.join(t3c_rows)

tbl4_html = '\n'.join(
    f'<tr><td><code>{r.method}</code></td><td>{r.cls3_cov:.3f}</td><td>{r.worst_avg_cls:.3f}</td>'
    f'<td>{r.min_cls_cov:.3f}</td><td>{r.mean_cls_cov:.3f}</td><td>{r.mean_set_size:.2f}</td><td>{r.q_eq1*100:.1f}%</td></tr>'
    for r in r4b.itertuples()
)

diag_map = fc_diag.set_index('cls')
t5_rows = []
for cls_key in ['bird', 'cat', 'dog', 'horse', 'bird_rare5', 'cat_rare5', 'dog_rare5']:
    sub = fc_bin[fc_bin['cls'] == cls_key].set_index('method')
    r0 = sub.iloc[0]
    bias_val = float(diag_map.loc[cls_key.replace('_rare5', ''), 'eq1_bias'])
    t5_rows.append(
        f'<tr><td style="white-space:nowrap;"><code>{cls_key}</code></td>'
        f'<td style="white-space:nowrap;">{r0.pi1:.2f} / {r0.alpha:.2f}</td><td>{r0.W11:.3f}</td>'
        f'<td>{sub.loc["NaiveMondrian","mean_fpr"]:.3f}</td>'
        f'<td>{sub.loc["Sesia2024_Alg8","mean_fpr"]:.3f}</td>'
        f'<td>{sub.loc["Sesia2024_Alg1","mean_fpr"]:.3f}</td>'
        f'<td>{sub.loc["SeqDIM_Opt","mean_fpr"]:.3f}</td>'
        f'<td>{sub.loc["SeqDIM_Opt","mean_cov"]:.3f}</td>'
        f'<td>{bias_val:+.3f}*</td></tr>'
    )
tbl5_html = '\n'.join(t5_rows)

t6_rows = []
for al in [0.10, 0.05]:
    for sc in ['1-p', 'APS']:
        sub = fc_k10[(fc_k10['alpha'] == al) & (fc_k10['score'] == sc)].set_index('method')
        for mk in ['OracleClean', 'NaiveMondrian', 'Sesia2024_Alg8', 'Sesia2024_Alg1', 'SeqDIM_Opt']:
            r = sub.loc[mk]
            lbl = f'{al:.2f} / {sc}' if mk == 'OracleClean' else ''
            cls_tr = 'sep-top' if mk == 'OracleClean' and (al == 0.05 or sc == 'APS') else ''
            t6_rows.append(
                f'<tr class="{cls_tr}"><td>{lbl}</td><td><code>{mk}</code></td>'
                f'<td>{r.worst_avg_cls:.3f}</td><td>{r.mean_cls_cov:.3f}</td>'
                f'<td>{r.mean_set_size:.2f}</td><td>{r.q_eq1*100:.1f}%</td></tr>'
            )
tbl6_html = '\n'.join(t6_rows)

g6 = r6.groupby(['model', 'score', 'method'])[['mean_cov', 'mean_fpr', 'q_eq1']].mean()
t7_rows = []
for fam in ['XGBoost', 'LogReg', 'MLP']:
    for sc in ['1-p', 'APS']:
        nm = g6.loc[(fam, sc, 'NaiveMondrian')]
        a8 = g6.loc[(fam, sc, 'Sesia2024_Alg8')]
        a1 = g6.loc[(fam, sc, 'Sesia2024_Alg1')]
        sq = g6.loc[(fam, sc, 'SeqDIM_Opt')]
        t7_rows.append(
            f'<tr><td>{fam}</td><td><code>{sc}</code></td>'
            f'<td>{nm.mean_fpr:.3f} ({nm.q_eq1*100:.0f}%)</td>'
            f'<td>{a8.mean_fpr:.3f} ({a8.q_eq1*100:.1f}%)</td>'
            f'<td>{a1.mean_fpr:.3f} ({a1.q_eq1*100:.1f}%)</td>'
            f'<td>{sq.mean_fpr:.3f} ({sq.q_eq1*100:.1f}%)</td>'
            f'<td>{sq.mean_cov:.3f}</td></tr>'
        )
tbl7_html = '\n'.join(t7_rows)

html_doc = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>The Noise-Induced False-Inclusion Phase Transition in Class-Conditional Conformal Prediction</title>
<style>
  @page { size: letter; margin: 10mm 14mm 10mm 14mm; }
  body { font-family: Georgia, "Times New Roman", serif; font-size: 8.55pt; line-height: 1.26; color: #111; margin: 0; padding: 0; }
  h1 { font-size: 14.3pt; text-align: center; margin: 1pt 0 2.5pt 0; line-height: 1.21; font-weight: bold; }
  .authors { text-align: center; font-size: 9.5pt; margin: 2pt 0 1pt 0; }
  .affil { text-align: center; font-size: 7.9pt; font-style: italic; color: #333; margin: 0 0 5.5pt 0; }
  .abstract { margin: 0 7pt 5.5pt 7pt; font-size: 8.05pt; line-height: 1.25; border-top: 0.75pt solid #333; border-bottom: 0.75pt solid #333; padding: 4pt 0; }
  h2 { font-size: 10.4pt; margin: 7pt 0 2.3pt 0; border-bottom: 0.5pt solid #bbb; padding-bottom: 0.8pt; break-after: avoid; }
  h3 { font-size: 9.15pt; margin: 5pt 0 1.8pt 0; font-style: italic; break-after: avoid; }
  p { margin: 0 0 3.2pt 0; text-align: justify; }
  .thm { margin: 3.6pt 0 3.2pt 0; padding: 2.5pt 0 2.5pt 7.5pt; border-left: 1.7pt solid #222; break-inside: avoid; }
  .proof { margin: 1.1pt 0 3.6pt 0; }
  .proof .qed { float: right; font-style: normal; }
  .eq { display: block; text-align: center; margin: 2.5pt 0; font-size: 8.5pt; }
  table.data { width: 100%; border-collapse: collapse; margin: 3pt 0 1pt 0; font-size: 7.4pt; break-inside: avoid; }
  table.data th { border-top: 1.1pt solid #111; border-bottom: 0.7pt solid #111; padding: 1.8pt 2.5pt; text-align: right; font-weight: bold; }
  table.data th:first-child, table.data td:first-child { text-align: left; }
  table.data td { padding: 1.35pt 2.5pt; text-align: right; }
  table.data tr.sep td { border-top: 0.6pt solid #666; font-weight: bold; }
  table.data tr.sep-top td { border-top: 0.5pt solid #bbb; }
  table.data tbody tr:last-child td { border-bottom: 1.1pt solid #111; }
  .caption { font-size: 7.25pt; color: #333; margin: 1.1pt 0 4pt 0; text-align: left; line-height: 1.20; }
  .figbox { margin: 3pt 0 4pt 0; text-align: center; break-inside: avoid; }
  code { font-family: Menlo, Consolas, monospace; font-size: 7.2pt; }
  ol { margin: 1.6pt 0 2.8pt 15pt; padding: 0; }
  li { margin-bottom: 1.3pt; text-align: justify; }
  .refs p { font-size: 7.1pt; line-height: 1.15; margin: 0 0 1.2pt 14pt; text-indent: -14pt; text-align: left; }
</style>
</head>
<body>

<h1>The Noise-Induced False-Inclusion Phase Transition in Class-Conditional Conformal Prediction: Sharp Limits, Sample Complexity, and Fixed-Sequence De-Noising</h1>
<p class="authors">Aman Githala</p>
<p class="affil">Computer Science, Faculty of Technology, University of Delhi &middot; amangithala51@ce.du.ac.in</p>

<div class="abstract">
  <b>Abstract.</b> Class-conditional (Mondrian) conformal prediction preserves rare-class coverage under class imbalance, but degrades when calibration labels are noisy. Building on the linear CDF-mixture inversion identity of Sesia, Wang, and Tong (2025), we prove five results and benchmark directly against all three of their published algorithms: Algorithm 1 (unconditional guarantee, no &delta;), Algorithm 2 (bounded contamination matrix <i>V</i>), and Algorithm 8 (PAC calibration-conditional guarantee at &delta;). First, we prove an exact <b>noise-induced false-inclusion phase transition</b> (Theorem 1): under score separation and continuous wrong-class scores, naive Mondrian calibration maintains zero wrong-class inclusion when posterior purity <i>W<sub>kk</sub></i> = P(<i>Y</i> = <i>k</i> | <i>Y&#771;</i> = <i>k</i>) exceeds 1 &minus; &alpha;, but whenever <i>W<sub>kk</sub></i> &lt; 1 &minus; &alpha;, its asymptotic wrong-class false-inclusion rate jumps to <b>1 &minus; &alpha; / (1 &minus; <i>W<sub>kk</sub></i>)</b> (e.g., 0.300 at <i>W</i><sub>11</sub> = 0.857, &alpha; = 0.10; 0.650 at <i>W</i><sub>11</sub> = 0.714), reaching 100% only if wrong-class scores place mass exceeding &alpha;/(1 &minus; <i>W<sub>kk</sub></i>) at 1. Second, we state the iff dominance condition separating conservative over-coverage from strict under-coverage, with binary Bayes-score immunity and explicit <i>K</i> = 3 and instance-dependent counterexamples (Theorem 2). Third, we prove a fixed-parameter binary Le Cam / KL sample-complexity lower bound (Theorem 3). Fourth, we combine linear mixture inversion with fixed-sequence exact Clopper&ndash;Pearson testing and data-free &delta;-allocation (<b>Seq-DIM-CP</b>, Theorem 4) for finite-sample PAC calibration-conditional validity. Fifth, we prove binary <b>&eta;&#x2081;-invariance</b> (Theorem 5): given observed &pi;&#x0303;<sub>1</sub>, clean class-1 calibration requires bounding only &eta;&#x2080;, yielding exact corner bounds over interval-bounded &eta;&#x2080;. Across 48 (dataset, model, score) OpenML cells, <code>SeqDIM_Opt</code> beats PAC <code>Alg 8</code> in __A8FPRW__/48 strict FPR wins (__A8FPRT__ ties, __A8FPRL__ losses; literal <i>q</i>=1: __A8Q1W__/__A8Q1T__/__A8Q1L__), while against unconditional <code>Alg 1</code> results are mixed (__A1FPRW__/__A1FPRT__/__A1FPRL__ FPR; <code>Alg 1</code> wins literal <i>q</i>=1 __A1Q1L__ vs. __A1Q1W__, __A1Q1T__ ties). Under bounded &eta;&#x2080; (&plusmn;30% box), <code>SeqDIM_PartID</code> lowers mean FPR from <b>0.868 (<code>Alg 2</code>) to 0.457</b> (known &pi;&#x0303;<sub>1</sub>, __A2KPW__ strict wins, __A2KPT__ tie, __A2KPL__ losses) and <b>0.564</b> (estimated &pi;&#x0303;<sub>1</sub>). On <code>CIFAR-10H</code> using a freshly trained zero-overlap 72.81% 2-MLP ensemble, <code>SeqDIM_PartID</code> cuts audited <code>dog_rare5</code> FPR from <b>1.000 (<code>Alg 2</code>) to 0.264&ndash;0.308</b>, while transparently revealing real-human instance-dependent bias (+0.012 to +0.039 on Eq. (1)) that pushes <code>cat</code>/<code>dog</code> mean coverage 0.008&ndash;0.014 below target.
</div>

<h2>1. Introduction</h2>
<p>Split conformal prediction (CP) [1, 2] converts classifier scores into prediction sets <i>C</i>(<i>X</i>) with distribution-free coverage. Marginal CP guarantees P(<i>Y</i> &isin; <i>C</i>(<i>X</i>)) &ge; 1 &minus; &alpha; on average, which can mask low coverage on rare classes; class-conditional (Mondrian) CP calibrates a separate threshold <i>q<sub>k</sub></i> per class [1, 3]. Under label noise, Einbinder et al. [4] showed that dispersive noise keeps standard CP conservative. Sesia, Wang, and Tong [5] derived the exact linear CDF-mixture inversion identity for label-conditional conformal classification under class-dependent contamination, introducing Algorithm 1 (unconditional label-conditional coverage), Algorithm 2 (bounded contamination matrix uncertainty), and Algorithm 8 (PAC calibration-conditional coverage, Section A6.2 of [5]), plus a <code>CIFAR-10H</code> evaluation. Penso, Goldberger, and Fetaya [6] developed trace inversion for marginal coverage across many classes.</p>

<p>This paper studies <b>severe class imbalance with noisy calibration labels</b>, addressing four focused questions: (1) the exact purity barrier <i>W<sub>kk</sub></i> = 1 &minus; &alpha; and asymptotic wrong-class inclusion floor for naive Mondrian CP; (2) when stochastic dominance holds or breaks under exact Bayes scores vs. instance-dependent false negatives; (3) the binary fixed-noise-rate sample-complexity floor separating valid from non-vacuous thresholds; and (4) whether exact fixed-sequence Clopper&ndash;Pearson bounds tighten PAC calibration-conditional inversion (vs. <code>Alg 8</code>) and binary interval-bounded &eta;&#x2080; calibration (vs. <code>Alg 2</code>).</p>

<p><b>Contributions and scope.</b> (1) Corrected exact false-inclusion phase transition for naive Mondrian CP (Theorem 1). (2) Iff dominance condition with binary Bayes immunity and concrete <i>K</i> = 3 and instance-dependent counterexamples (Theorem 2). (3) Fixed-parameter binary Le Cam / KL sample-complexity lower bound (Theorem 3, not a general multi-class unknown-<i>T</i> minimax rate). (4) <code>Seq-DIM-CP</code>, applying closed testing with exact Clopper&ndash;Pearson intervals to the mixture identity of [5] for PAC calibration-conditional validity (Theorem 4). (5) Binary &eta;&#x2081;-invariance (given observed &pi;&#x0303;<sub>1</sub>) giving exact corner bounds over interval-bounded &eta;&#x2080; (Theorem 5). Empirically, we compare against published Algorithms 1, 2, and 8 of [5] on simulations, 8 OpenML benchmarks (3 model families, <code>1-p</code> and <code>APS</code> scores), 6-class <code>satimage</code>, and real human label noise (<code>CIFAR-10H</code>) using a freshly trained zero-overlap <code>CIFAR-10</code> classifier.</p>

<h2>2. Related Work</h2>
<p>Split and Mondrian CP [1, 2, 3] guarantee validity under exchangeability, with clustered CP [9] pooling across many clean rare classes. Under label noise, Einbinder et al. [4] studied dispersive stochastic dominance; Penso and Goldberger [10] proposed noise-robust scores; Penso, Goldberger, and Fetaya [6] introduced trace inversion for marginal coverage; and Bortolotti et al. [7] analyzed noise-adaptive marginal guarantees. Feldman, Bates, and Romano [11] studied corrupted/missing labels via uncertain imputation and re-weighting, and Graham-Knight et al. [12] integrated conformal prediction into learning with imbalanced noisy data.</p>

<p>Our closest reference is <b>Sesia, Wang, and Tong [5]</b>, who derived Eq. (1) and developed Algorithm 1 (unconditional guarantee, Eqs. (15)&ndash;(18)), Algorithm 2 (bounded contamination matrix intervals, Eqs. (20)&ndash;(23)), and Algorithm 8 (PAC calibration-conditional guarantee, Eq. (A80)), as well as a <code>CIFAR-10H</code> demonstration (Section A8.5). We reuse Eq. (1) directly from [5] and compare against all three algorithms; like Algorithms 1 and 8, our point-identified variant (<code>SeqDIM_Opt</code>) assumes known noise rates and priors, while <code>SeqDIM_PartID</code> relaxes known &eta;&#x2080; to an interval (directly comparable to Algorithm 2 in the binary case).</p>

<h2>3. Setup and Linear Mixture Identity</h2>
<p>Let (<i>X</i>, <i>Y</i>) follow a clean distribution on <b>X</b> &times; {1, &hellip;, <i>K</i>} with priors &pi;<sub><i>j</i></sub> = P(<i>Y</i> = <i>j</i>) &gt; 0. We observe <i>n</i> i.i.d. noisy calibration pairs (<i>X<sub>i</sub></i>, <i>Y&#771;<sub>i</sub></i>) under class-conditional noise (<i>Y&#771;</i> &perp; <i>X</i> | <i>Y</i>) with invertible row-stochastic transition matrix <i>T<sub>jk</sub></i> = P(<i>Y&#771;</i> = <i>k</i> | <i>Y</i> = <i>j</i>). Let &pi;&#x0303;<sub><i>k</i></sub> = &sum;<sub><i>j</i></sub> &pi;<sub><i>j</i></sub> <i>T<sub>jk</sub></i> and <i>W<sub>kj</sub></i> := P(<i>Y</i> = <i>j</i> | <i>Y&#771;</i> = <i>k</i>) = &pi;<sub><i>j</i></sub> <i>T<sub>jk</sub></i> / &pi;&#x0303;<sub><i>k</i></sub>. For conformity scores <i>s</i>(<i>x</i>, &#x2113;) &isin; [0, 1] (smaller = more conforming), <i>C</i>(<i>x</i>) = {&#x2113; : <i>s</i>(<i>x</i>, &#x2113;) &le; <i>q</i><sub>&#x2113;</sub>}. Let <i>M</i><sub><i>j</i>,&#x2113;</sub>(<i>t</i>) := P(<i>s</i>(<i>X</i>, &#x2113;) &le; <i>t</i> | <i>Y</i> = <i>j</i>) and <i>M&#771;</i><sub><i>k</i>,&#x2113;</sub>(<i>t</i>) := P(<i>s</i>(<i>X</i>, &#x2113;) &le; <i>t</i> | <i>Y&#771;</i> = <i>k</i>). Total probability gives the linear mixture identity of [5]:</p>
<span class="eq"><i>M&#771;</i>(<i>t</i>) = <i>W M</i>(<i>t</i>) &nbsp;&nbsp;&rArr;&nbsp;&nbsp; <i>M</i><sub>&#x2113;,&#x2113;</sub>(<i>t</i>) = &sum;<sub><i>k</i>=1</sub><sup><i>K</i></sup> (<i>W</i><sup>&minus;1</sup>)<sub>&#x2113;,<i>k</i></sub> <i>M&#771;</i><sub><i>k</i>,&#x2113;</sub>(<i>t</i>). &nbsp;&nbsp;&nbsp; (1)</span>
<p>For <i>K</i> = 2, write &eta;<sub>0</sub> := <i>T</i><sub>01</sub>, &eta;<sub>1</sub> := <i>T</i><sub>10</sub>, &tau; := 1 &minus; &eta;<sub>0</sub> &minus; &eta;<sub>1</sub> &gt; 0, <i>n<sub>k</sub></i> = &sum;<sub><i>i</i></sub> <b>1</b>[<i>Y&#771;<sub>i</sub></i> = <i>k</i>], and <i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t</i>) = &sum;<sub><i>i</i>: <i>Y&#771;<sub>i</sub></i>=<i>k</i></sub> <b>1</b>[<i>s</i>(<i>X<sub>i</sub></i>, &#x2113;) &le; <i>t</i>].</p>

<h2>4. Theoretical Results</h2>

<div class="thm">
  <b>Theorem 1 (Noise-Induced False-Inclusion Phase Transition).</b> Let &alpha; &isin; (0, 1) and <i>W<sub>kk</sub></i> &lt; 1, and denote the contaminated wrong-class CDF by <i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>t</i>) := &sum;<sub><i>j</i>&ne;<i>k</i></sub> [<i>W<sub>kj</sub></i> / (1 &minus; <i>W<sub>kk</sub></i>)] <i>M</i><sub><i>j</i>,<i>k</i></sub>(<i>t</i>). Let <i>q&#770;<sub>k</sub></i><sup>naive</sup> be the standard split-conformal quantile computed on the <i>n<sub>k</sub></i> calibration points with <i>Y&#771;<sub>i</sub></i> = <i>k</i>. Suppose sup<sub><i>j</i>&ne;<i>k</i></sub> <i>M</i><sub><i>j</i>,<i>k</i></sub>(1 &minus; &delta;) = 0 for some &delta; &isin; (0, 1). Then as <i>n<sub>k</sub></i> &rarr; &infin;:
  <ol>
    <li><i>Above barrier (W<sub>kk</sub> &gt; 1 &minus; &alpha;):</i> If <i>M</i><sub><i>k</i>,<i>k</i></sub>(1 &minus; &delta;) &gt; (1 &minus; &alpha;) / <i>W<sub>kk</sub></i>, then <i>q&#770;<sub>k</sub></i><sup>naive</sup> &le; 1 &minus; &delta; a.s. eventually, giving zero asymptotic wrong-class false inclusion (<i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>q&#770;<sub>k</sub></i><sup>naive</sup>) = 0).</li>
    <li><i>Below barrier (W<sub>kk</sub> &lt; 1 &minus; &alpha;):</i> Then <i>q&#770;<sub>k</sub></i><sup>naive</sup> &ge; 1 &minus; &delta; a.s. eventually. If <i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub> is continuous and strictly increasing on [1 &minus; &delta;, 1], then <i>q&#770;<sub>k</sub></i><sup>naive</sup> &rarr; <i>t</i>* a.s. solving <i>W<sub>kk</sub> M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>*) + (1 &minus; <i>W<sub>kk</sub></i>)<i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>t</i>*) = 1 &minus; &alpha;, so
    <span class="eq"><i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>q&#770;<sub>k</sub></i><sup>naive</sup>) &longrightarrow; [1 &minus; &alpha; &minus; <i>W<sub>kk</sub> M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>*)] / (1 &minus; <i>W<sub>kk</sub></i>) &ge; <b>1 &minus; &alpha; / (1 &minus; <i>W<sub>kk</sub></i>)</b>,</span>
    with equality when <i>M</i><sub><i>k</i>,<i>k</i></sub>(1 &minus; &delta;) = 1 (for <i>K</i> = 2, this equals P(1 &isin; <i>C</i><sub>naive</sub>(<i>X</i>) | <i>Y</i> = 0) identically). Complete 100% wrong-class inclusion occurs only if wrong-class scores place a point mass &gt; &alpha;/(1 &minus; <i>W<sub>kk</sub></i>) at <i>t</i> = 1, or as <i>W<sub>kk</sub></i> &rarr; 0.</li>
    <li><i>Binary rare-class barrier:</i> For <i>K</i> = 2, <i>W</i><sub>11</sub> = 1 &minus; &alpha; occurs at &eta;<sub>0</sub>* = [&alpha;/(1&minus;&alpha;)] &middot; [&pi;<sub>1</sub>/(1&minus;&pi;<sub>1</sub>)] &middot; (1&minus;&eta;<sub>1</sub>).</li>
  </ol>
</div>
<p class="proof"><i>Proof.</i> Rewrite <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>) = <i>W<sub>kk</sub> M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>) + (1&minus;<i>W<sub>kk</sub></i>)<i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>t</i>). Glivenko&ndash;Cantelli gives uniform convergence of <i>M&#770;&#771;</i><sub><i>k</i>,<i>k</i></sub> to <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>. Part (1) follows from <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>(1&minus;&delta;) &gt; 1&minus;&alpha;; part (2) follows from <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>(1&minus;&delta;) &le; <i>W<sub>kk</sub></i> &lt; 1&minus;&alpha;, bracketing <i>t</i>* &plusmn; &epsilon;, and using <i>M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>*) &le; 1. Part (3) rearranges <i>W</i><sub>11</sub> = 1&minus;&alpha;. <span class="qed">&square;</span></p>

<table class="data" style="width:72%; margin-left:auto; margin-right:auto;">
  <thead><tr><th>Rare-class prior &pi;&#x2081;</th><th>Critical &eta;&#x2080;* at &alpha; = 0.10</th><th>Critical &eta;&#x2080;* at &alpha; = 0.05</th></tr></thead>
  <tbody>__TBL1__</tbody>
</table>
<p class="caption" style="width:72%; margin-left:auto; margin-right:auto;">Table 1: Critical false-positive flip rate &eta;&#x2080;* (at &eta;&#x2081; = 0) where <i>W</i><sub>11</sub> = 1 &minus; &alpha;. Beyond &eta;&#x2080;*, separated continuous scores incur asymptotic false-inclusion rate 1 &minus; &alpha;/(1&minus;<i>W</i><sub>11</sub>).</p>

<div class="thm">
  <b>Theorem 2 (Under-Coverage vs. Over-Coverage Condition).</b> Under class-conditional noise with <i>W<sub>kk</sub></i> &lt; 1, stochastic dominance <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>) &le; <i>M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>) for all <i>t</i> [4] holds iff <i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>t</i>) &le; <i>M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>) for all <i>t</i> &isin; [0, 1]. Moreover: (1) <i>Binary Bayes-score immunity:</i> for <i>K</i> = 2 and <i>s</i>(<i>x</i>, <i>k</i>) = 1 &minus; P(<i>Y</i> = <i>k</i> | <i>X</i> = <i>x</i>), this holds unconditionally when &eta;<sub>0</sub>+&eta;<sub>1</sub> &lt; 1; (2) <i>K = 3 exact-Bayes counterexample:</i> at <i>T</i><sub>21</sub> = 0.80, <i>M&#771;</i><sub>1,1</sub>(0.50) &minus; <i>M</i><sub>1,1</sub>(0.50) = +0.0644 (naive cov 0.8148 vs. 0.86 target, while every valid calibrator including the clean oracle must include class 1 on all inputs); (3) <i>Binary instance-dependent failure (W<sub>11</sub> = 1):</i> dropping hard positives at &eta;<sub>0</sub> = 0 gives <i>M&#771;</i><sub>1,1</sub>(0.5) = 0.7692 &gt; 0.5000.
</div>
<p class="proof"><i>Proof.</i> Factor <i>M&#771;</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>)&minus;<i>M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>) = (1&minus;<i>W<sub>kk</sub></i>)[<i>M&#772;</i><sub>&minus;<i>k</i>,<i>k</i></sub>(<i>t</i>)&minus;<i>M</i><sub><i>k</i>,<i>k</i></sub>(<i>t</i>)]. For (1), with <i>p</i>(<i>X</i>)=P(<i>Y</i>=1|<i>X</i>) and <i>u</i>=1&minus;<i>t</i>, E[<i>p</i><b>1</b><sub><i>p</i>&ge;<i>u</i></sub>] &ge; <i>u</i>P(<i>p</i>&ge;<i>u</i>) and E[<i>p</i><b>1</b><sub><i>p</i>&lt;<i>u</i></sub>] &le; <i>u</i>P(<i>p</i>&lt;<i>u</i>); cross-multiplying, adding P(<i>p</i>&ge;<i>u</i>,<i>Y</i>=1)P(<i>p</i>&ge;<i>u</i>,<i>Y</i>=0), and dividing by &pi;<sub>1</sub>&pi;<sub>0</sub> gives <i>M</i><sub>1,1</sub>(<i>t</i>) &ge; <i>M</i><sub>0,1</sub>(<i>t</i>). For (2), take <i>R</i><sub>0</sub>, <i>R</i><sub>1</sub> (mass 0.5 each) with P(<i>Y</i>|<i>R</i><sub>0</sub>)=(0.55,0.45,0), P(<i>Y</i>|<i>R</i><sub>1</sub>)=(0.125,0,0.875), <i>T</i><sub>21</sub>=0.80, <i>T</i><sub>22</sub>=0.20, <i>T</i><sub>11</sub>=<i>T</i><sub>33</sub>=1 (giving <i>M</i><sub>1,1</sub>(0.50)=0.8148, <i>M&#771;</i><sub>1,1</sub>(0.50)=0.8792). For (3), half easy positives (<i>s</i>=0.1) and half hard (<i>s</i>=0.8, dropped w.p. 0.70) give 0.5/(0.5+0.15)=0.7692. <span class="qed">&square;</span></p>

<div class="thm">
  <b>Theorem 3 (Fixed-Parameter Binary Sample-Complexity Lower Bound).</b> Fix known binary (&pi;<sub>0</sub>, &pi;<sub>1</sub>, &eta;<sub>0</sub>, &eta;<sub>1</sub>) with &tau; &gt; 0, &alpha; &isin; (0, 1), margin &gamma; &isin; (0, min(&alpha;, 1&minus;&alpha;)), and &delta;, &beta; &isin; (0, 1/2). On two-atom laws {<i>a</i>, <i>b</i>} with <i>s</i>(<i>a</i>,1) &lt; <i>t</i><sub>0</sub> &lt; <i>s</i>(<i>b</i>,1), <i>M</i><sub>1,1</sub><sup>(0)</sup>(<i>t</i><sub>0</sub>)=1&minus;&alpha;&minus;&gamma;, <i>M</i><sub>1,1</sub><sup>(1)</sup>(<i>t</i><sub>0</sub>)=1&minus;&alpha;+&gamma;, <i>P</i><sub>0</sub><sup>(0)</sup>(<i>a</i>)=1/2, and 2&gamma;&pi;<sub>1</sub>&eta;<sub>1</sub>/[&pi;<sub>0</sub>(1&minus;&eta;<sub>0</sub>)] &lt; 1/2, any calibrator valid w.p. &ge; 1&minus;&delta; on <i>P</i><sup>(0)</sup> and outputting <i>q&#770;</i><sub>1</sub> &le; <i>t</i><sub>0</sub> w.p. &ge; 1&minus;&beta; on <i>P</i><sup>(1)</sup> satisfies
  <span class="eq"><i>n</i> &ge; kl(1&minus;&beta;, &delta;) / KL(<i>P&#771;</i><sup>(1)</sup> &#x2016; <i>P&#771;</i><sup>(0)</sup>) &ge; [(<i>W</i><sup>&minus;1</sup><sub>1,1</sub>)<sup>2</sup> <i>v</i><sub>1</sub><sup>(0)</sup> / (4&pi;&#x0303;<sub>1</sub>&gamma;<sup>2</sup>)] &middot; kl(1&minus;&beta;, &delta;),</span>
  where <i>W</i><sup>&minus;1</sup><sub>1,1</sub>=(1&minus;&eta;<sub>0</sub>)&pi;&#x0303;<sub>1</sub>/(&pi;<sub>1</sub>&tau;) and <i>v</i><sub>1</sub><sup>(0)</sup>=<i>M&#771;</i><sub>1,1</sub><sup>(0)</sup>(<i>t</i><sub>0</sub>)(1&minus;<i>M&#771;</i><sub>1,1</sub><sup>(0)</sup>(<i>t</i><sub>0</sub>)).
</div>
<p class="proof"><i>Proof.</i> Set <i>P</i><sub>0</sub><sup>(1)</sup>(<i>a</i>) = 1/2 &minus; 2&gamma;&pi;<sub>1</sub>&eta;<sub>1</sub>/[&pi;<sub>0</sub>(1&minus;&eta;<sub>0</sub>)]. The <i>Y&#771;</i>=0 laws coincide while <i>Y&#771;</i>=1 mass shifts by &Delta; = 2&gamma;&pi;&#x0303;<sub>1</sub>/<i>W</i><sup>&minus;1</sup><sub>1,1</sub>. The KL data-processing inequality [15] on {<i>q&#770;</i><sub>1</sub> &le; <i>t</i><sub>0</sub>} and KL &le; &chi;<sup>2</sup> = &Delta;<sup>2</sup>/(&pi;&#x0303;<sub>1</sub><i>v</i><sub>1</sub><sup>(0)</sup>) conclude. (This is a two-point fixed-parameter bound, not a general unknown-<i>T</i> minimax rate.) <span class="qed">&square;</span></p>

<div class="thm">
  <b>Theorem 4 (Fixed-Sequence Exact Inversion: Seq-DIM-CP).</b> Fix a deterministic descending grid 1 = <i>t</i><sub>1</sub> &gt; &hellip; &gt; <i>t<sub>G</sub></i> &ge; 0, &alpha;, &delta; &isin; (0, 1). For each &#x2113;, write <i>a<sub>k</sub></i> = (<i>W</i><sup>&minus;1</sup>)<sub>&#x2113;,<i>k</i></sub> and pick &delta;<sub>&#x2113;,<i>k</i></sub> &gt; 0 depending only on (<i>W</i><sup>&minus;1</sup>, <i>n</i><sub>1</sub>, &hellip;, <i>n<sub>K</sub></i>) with &sum;<sub><i>k</i></sub> &delta;<sub>&#x2113;,<i>k</i></sub> = &delta;/<i>K</i> (minimizing &sum;<sub><i>k</i></sub> |<i>a<sub>k</sub></i>|&radic;[ln(1/&delta;<sub>&#x2113;,<i>k</i></sub>)/(2<i>n<sub>k</sub></i>)]). Define
  <span class="eq"><i>L</i><sub>&#x2113;</sub>(<i>t<sub>r</sub></i>) := &sum;<sub><i>a<sub>k</sub></i>&gt;0</sub> <i>a<sub>k</sub></i> Beta<sup>&minus;1</sup>(&delta;<sub>&#x2113;,<i>k</i></sub>; <i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t<sub>r</sub></i>), <i>n<sub>k</sub></i>&minus;<i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t<sub>r</sub></i>)+1) + &sum;<sub><i>a<sub>k</sub></i>&lt;0</sub> <i>a<sub>k</sub></i> Beta<sup>&minus;1</sup>(1&minus;&delta;<sub>&#x2113;,<i>k</i></sub>; <i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t<sub>r</sub></i>)+1, <i>n<sub>k</sub></i>&minus;<i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t<sub>r</sub></i>))</span>
  (0 if <i>S</i>=0, 1 if <i>S</i>=<i>n<sub>k</sub></i>). Scan downward and output <i>q&#770;</i><sub>&#x2113;</sub><sup>SeqDIM</sup> := <i>t</i><sub><i>r</i>*&minus;1</sub>, where <i>r</i>* is the first index with <i>L</i><sub>&#x2113;</sub>(<i>t<sub>r</sub></i>) &lt; 1&minus;&alpha; (or 1 if <i>r</i>*=1). Conditioned on (<i>n</i><sub>1</sub>, &hellip;, <i>n<sub>K</sub></i>) (and unconditionally by the tower property), with no union bound over <i>G</i>, P<sub>&#x1D49F;<sub>cal</sub></sub>(&forall;&#x2113; : P(<i>Y</i> &isin; <i>C</i><sub>SeqDIM</sub>(<i>X</i>)|<i>Y</i>=&#x2113;, &#x1D49F;<sub>cal</sub>) &ge; 1&minus;&alpha;) &ge; 1&minus;&delta;.
</div>
<p class="proof"><i>Proof.</i> Let <i>r</i><sub>0</sub> = min{<i>r</i> : <i>M</i><sub>&#x2113;,&#x2113;</sub>(<i>t<sub>r</sub></i>) &lt; 1&minus;&alpha;}. Monotonicity of <i>M</i><sub>&#x2113;,&#x2113;</sub> and downward stopping imply any invalid output requires <i>L</i><sub>&#x2113;</sub>(<i>t</i><sub><i>r</i><sub>0</sub></sub>) &ge; 1&minus;&alpha; [13, 14]. Exact Clopper&ndash;Pearson bounds [8] for independent Binomials <i>S</i><sub><i>k</i>,&#x2113;</sub>(<i>t</i><sub><i>r</i><sub>0</sub></sub>) plus union bounds over <i>k</i> and &#x2113; finish the proof. <span class="qed">&square;</span></p>

<div class="thm">
  <b>Theorem 5 (Binary &eta;&#x2081;-Invariance and Corner-Attained Bounds).</b> Under binary class-conditional noise with &eta;<sub>0</sub>+&eta;<sub>1</sub> &lt; 1 and &pi;<sub>1</sub> &gt; 0 (so &eta;<sub>0</sub> &lt; &pi;&#x0303;<sub>1</sub>),
  <span class="eq"><i>M</i><sub>1,1</sub>(<i>t</i>) = <i>M&#771;</i><sub>1,1</sub>(<i>t</i>) + [&eta;<sub>0</sub>(1&minus;&pi;&#x0303;<sub>1</sub>)/(&pi;&#x0303;<sub>1</sub>&minus;&eta;<sub>0</sub>)] &middot; (<i>M&#771;</i><sub>1,1</sub>(<i>t</i>)&minus;<i>M&#771;</i><sub>0,1</sub>(<i>t</i>)), &nbsp;&nbsp;&nbsp; (2)</span>
  so &eta;<sub>1</sub> enters only implicitly through the observable prior &pi;&#x0303;<sub>1</sub>. Because <i>c</i>(&eta;<sub>0</sub>,&pi;&#x0303;<sub>1</sub>) := &eta;<sub>0</sub>(1&minus;&pi;&#x0303;<sub>1</sub>)/(&pi;&#x0303;<sub>1</sub>&minus;&eta;<sub>0</sub>) increases in &eta;<sub>0</sub> and decreases in &pi;&#x0303;<sub>1</sub>, on any box [<i>e</i><sub>lo</sub>, <i>e</i><sub>hi</sub>] &times; [<i>p</i><sub>lo</sub>, <i>p</i><sub>hi</sub>] with <i>e</i><sub>hi</sub> &lt; <i>p</i><sub>lo</sub> and valid <i>l</i><sub>1</sub> &le; <i>M&#771;</i><sub>1,1</sub>(<i>t</i>), <i>u</i><sub>0</sub> &ge; <i>M&#771;</i><sub>0,1</sub>(<i>t</i>), <i>M</i><sub>1,1</sub>(<i>t</i>) &ge; <i>l</i><sub>1</sub> + min{<i>c</i>(<i>e</i><sub>lo</sub>, <i>p</i><sub>hi</sub>)(<i>l</i><sub>1</sub>&minus;<i>u</i><sub>0</sub>), <i>c</i>(<i>e</i><sub>hi</sub>, <i>p</i><sub>lo</sub>)(<i>l</i><sub>1</sub>&minus;<i>u</i><sub>0</sub>)}. Replacing [<i>p</i><sub>lo</sub>, <i>p</i><sub>hi</sub>] with a Clopper&ndash;Pearson CI for <i>n</i><sub>1</sub>/<i>n</i> at &delta;<sub>&pi;</sub> (&delta;<sub>&pi;</sub>+&delta;<sub>1</sub>+&delta;<sub>0</sub>=&delta;) yields finite-sample validity without knowing &pi;&#x0303;<sub>1</sub> or &eta;<sub>1</sub>.
</div>
<p class="proof"><i>Proof.</i> Substituting &pi;<sub>1</sub>&tau; = &pi;&#x0303;<sub>1</sub>&minus;&eta;<sub>0</sub> into (1) gives (2). Sign of &part;<i>c</i>/&part;&eta;<sub>0</sub> &gt; 0 and &part;<i>c</i>/&part;&pi;&#x0303;<sub>1</sub> &lt; 0 implies the affine map <i>c</i> &mapsto; <i>l</i><sub>1</sub>+<i>c</i>(<i>l</i><sub>1</sub>&minus;<i>u</i><sub>0</sub>) hits its minimum at an endpoint. <span class="qed">&square;</span></p>

<h2>5. Experimental Evaluation</h2>
<p>We benchmark <code>OracleClean</code>, <code>Marginal</code>, <code>NaiveMondrian</code>, <b><code>Sesia2024_Alg1</code></b> (Eqs. (15)&ndash;(18) of [5], unconditional, no &delta;), <b><code>Sesia2024_Alg2</code></b> (Eqs. (20)&ndash;(23) of [5], bounded <i>V</i>, unconditional, &zeta;&#x0302;<sub>1</sub>=0 for <i>K</i>=2), <b><code>Sesia2024_Alg8</code></b> (Eq. (A80) of [5], PAC at &delta;), <code>SeqDIM_Opt</code> (Theorem 4, known noise/priors, PAC at &delta;), <code>SeqDIM_EstPi</code> (Theorem 5, estimated &pi;&#x0303;<sub>1</sub>), and <code>SeqDIM_PartID</code> (Theorem 5, interval-bounded &eta;<sub>0</sub>). We report actual <b>FPR = P(<i>k</i> &isin; <i>C</i>(<i>X</i>) | <i>Y</i> &ne; <i>k</i>)</b> and literal saturation <b>P(<i>q&#770;<sub>k</sub></i> = 1)</b>.</p>

<h3>5.1 Exact Theorem 1 Check and Sample-Size Scaling</h3>
<div class="figbox">__FIG1__
<p class="caption">Figure 1: Empirical verification of Theorem 1 (&alpha; = 0.10). Open circles: well-separated continuous simulation (<i>n</i> = 30,000, 100 trials; literal P(<i>q&#770;</i><sub>1</sub>=1) = 0% everywhere). Solid curve: exact asymptotic limit max(0, 1 &minus; &alpha;/(1&minus;<i>W</i><sub>11</sub>)). Red triangles: <code>NaiveMondrian</code> FPR on 8 OpenML sets at <i>W</i><sub>11</sub> = 0.857 (floor = 0.300; literal <i>q&#770;</i><sub>1</sub>=1 is 0% on all 8).</p>
</div>

<div class="figbox">__FIG2__
<p class="caption">Figure 2: FPR vs. calibration size <i>n</i> (Gaussian Bayes scores, &pi;<sub>1</sub>=0.05, &eta;<sub>0</sub>=0.02, &eta;<sub>1</sub>=0.05, <i>W</i><sub>11</sub>=0.7143, 250 trials/<i>n</i>). Dotted line: Theorem 1 floor (0.650). Dashed line: Theorem 3 binary KL bound (<i>n</i><sub>LB</sub> = 4,237; at &delta;=&beta;=0.05, &gamma;=0.04).</p>
</div>

<table class="data">
  <thead><tr><th><i>n</i></th><th>Naive FPR (q=1)</th><th>Alg 8 FPR (q=1)</th><th>Alg 1 FPR (q=1)</th><th>Seq-DIM Est&pi;&#x0303;&#x2081;</th><th>Seq-DIM Opt (q=1)</th><th>Seq-DIM P(valid)</th></tr></thead>
  <tbody>__TBL2__</tbody>
</table>
<p class="caption">Table 2: Sample-size scaling (250 trials/<i>n</i>). At <i>n</i> = 1,500, finite-sample inversion penalties exceed <code>NaiveMondrian</code> (0.668). From <i>n</i> = 5,000 onward, <code>SeqDIM_Opt</code> beats both PAC <code>Alg 8</code> (e.g., 0.134 vs. 0.678 at <i>n</i>=8k) and unconditional <code>Alg 1</code> (0.134 vs. 0.318).</p>

<h3>5.2 Theorem 2 Counterexamples and Theorem 5 Verification</h3>
<div style="break-inside:avoid;">
<table class="data" style="width:74%; margin-left:auto; margin-right:auto;">
  <thead><tr><th>Method (<i>K</i> = 3, target 0.86, 400 trials)</th><th>Mean Cov</th><th>P(Cov &ge; 0.86)</th><th>FPR (Y &ne; 1)</th><th>P(q &ge; 0.855)</th></tr></thead>
  <tbody>__TBL3K3__</tbody>
</table>
<p class="caption" style="width:74%; margin-left:auto; margin-right:auto;">Table 3a: Honest evaluation of Theorem 2(2)&rsquo;s <i>K</i> = 3 counterexample (<i>n</i> = 8,000). Because <i>M</i><sub>1,1</sub>(0.50) = 0.8148 &lt; 0.86, <i>every</i> valid calibrator including <code>OracleClean</code> must include class 1 on 100% of inputs (FPR = 1.000). Binary instance-dependent FN (Theorem 2(3), target 0.75): <code>NaiveMondrian</code> gets mean cov 0.6262 (25.3% valid) at <i>W</i><sub>11</sub>=1.</p>
</div>

<div class="figbox">__FIG3__
<p class="caption">Figure 3: Theorem 5 verification (300 trials, <i>n</i>=12,000, &pi;<sub>1</sub>=0.05, &alpha;=0.10, &delta;=0.05). Panel A: &eta;<sub>1</sub>-invariance given observed &pi;&#x0303;<sub>1</sub> (<i>P</i>(valid)=0.993&ndash;1.000). Panel B: corner-attained bound over &eta;<sub>0</sub>&isin;[0.01, 0.03] (0.997 valid) vs. midpoint plug-in (0.00 valid at true &eta;<sub>0</sub>=0.01).</p>
</div>

<h3>5.3 Real Imbalanced OpenML Benchmarks, Bounded-V Alg 2, and 6-Class Confusion</h3>
<div class="figbox">__FIG4__
<p class="caption">Figure 4: Rare-class FPR across 8 OpenML benchmarks (109,807 rows, <code>XGBoost</code>, 20 splits, &eta;<sub>0</sub>=1.5&eta;<sub>0</sub>*, <i>W</i><sub>11</sub>=0.857). Dashed line: Theorem 1 floor (0.300). <code>NaiveMondrian</code> has literal P(<i>q&#770;</i><sub>1</sub>=1) = 0% on all 8 datasets.</p>
</div>

<div style="break-inside:avoid;">
<table class="data">
  <thead><tr><th>Dataset</th><th><i>n</i></th><th>&pi;&#x2081;</th><th>Marg. Cov</th><th>Naive FPR (q=1)</th><th>Alg 8 FPR (q=1)</th><th>Alg 1 FPR (q=1)</th><th>Seq-DIM FPR (q=1)</th><th>Seq-DIM Cov</th></tr></thead>
  <tbody>__TBL3__</tbody>
</table>
<p class="caption">Table 3b: Known-noise OpenML comparison (<i>W</i><sub>11</sub>=0.857, 20 splits). Mean <code>OracleClean</code>: cov 0.899, FPR 0.118. On <code>mammography</code> and <code>wine_white_hi</code>, all three de-noising methods incur higher FPR than <code>NaiveMondrian</code>. Against PAC <code>Alg 8</code>, <code>SeqDIM_Opt</code> halves mean FPR (0.540 &rarr; 0.276); against unconditional <code>Alg 1</code>, FPR drops modestly (0.312 &rarr; 0.276) while <code>Alg 1</code> has slightly fewer literal <i>q</i>=1 (15.0% vs. 16.9%).</p>
</div>

<div style="break-inside:avoid;">
<table class="data" style="width:88%; margin-left:auto; margin-right:auto;">
  <thead><tr><th>Dataset (&plusmn;30% &eta;&#x2080; box)</th><th>Alg 2 FPR (q=1)</th><th>Alg 2 Cov</th><th>PartID-KP FPR (q=1)</th><th>PartID-EP FPR (q=1)</th><th>PartID-EP Cov</th></tr></thead>
  <tbody>__TBL3C__</tbody>
</table>
<p class="caption" style="width:88%; margin-left:auto; margin-right:auto;">Table 3c: Bounded-<i>V</i> comparison on OpenML (&eta;<sub>0</sub> &isin; [0.7&eta;<sub>0</sub>, 1.3&eta;<sub>0</sub>], 20 splits). Published <code>Sesia2024_Alg2</code> (Eqs. (20)&ndash;(23)) is given known &pi;&#x0303;<sub>1</sub> and &alpha;<sub><i>V</i></sub>=0 (zero confidence-box penalty, unconditional guarantee). <code>SeqDIM_PartID_KP</code> (known &pi;&#x0303;<sub>1</sub>, PAC &delta;=0.05) wins __A2KPW__/8 strictly (__A2KPT__ tie at 1.000, __A2KPL__ losses), cutting mean FPR from <b>0.868 to 0.457</b> (and <b>0.564</b> with estimated &pi;&#x0303;<sub>1</sub>). Note <code>Alg 2</code> shows lower literal <i>q</i>=1 (25.0%) while admitting 77&ndash;95% of negatives because it stops just below 1.0 at the largest order statistic.</p>
</div>

<p>Table 3c highlights the sharpest structural gain of Theorem 5 over published Algorithm 2 [5]. Because Eq. (21) of [5] accommodates arbitrary <i>K</i> &ge; 2 via a triangle-inequality term &minus;&delta;&#x0302;<sub><i>V</i></sub>|<i>F&#770;</i><sub>1</sub>&minus;<i>F&#770;</i><sub>0</sub>| (which shifts the coefficient toward the <i>wrong</i> endpoint in the binary case) and Eq. (22) bottlenecks on <i>n</i><sub>*</sub>=<i>n</i><sub>1</sub>, <code>Alg 2</code> produces nearly all-positive sets (mean FPR 0.868) even when &alpha;<sub><i>V</i></sub>=0. Exploiting exact binary affinity and exact Binomial bounds on <i>n</i><sub>0</sub> cuts FPR by 1.9&times; (known &pi;&#x0303;<sub>1</sub>) and up to 4.5&times; on <code>pendigits_9</code> (0.768 &rarr; 0.170).</p>

<div style="break-inside:avoid;">
<table class="data" style="width:86%; margin-left:auto; margin-right:auto;">
  <thead><tr><th>Method (<i>K</i> = 6 <code>satimage</code>)</th><th>Class 3 Cov</th><th>Worst Avg Cls</th><th>Min Cls Cov</th><th>Mean Cov</th><th>Set Size</th><th>P(q = 1)</th></tr></thead>
  <tbody>__TBL4__</tbody>
</table>
<p class="caption" style="width:86%; margin-left:auto; margin-right:auto;">Table 4: Simultaneous 6-class <code>satimage</code> (<i>W</i><sub>33</sub>=0.616, &alpha;=0.10, &delta;=0.05, 20 splits). <code>OracleClean</code>&rsquo;s per-split min drops to 0.863 from finite-sample Jensen bias. <b><code>NaiveMondrian</code> achieves the smallest noisy sets (1.56, 0% <i>q</i>=1)</b>; among de-noising methods, <code>SeqDIM_Opt</code> (1.82) is tighter than <code>Alg 1</code> (1.96) and <code>Alg 8</code> (3.18).</p>
</div>

<h3>5.4 Fresh Zero-Overlap CIFAR-10H Human Label Noise &amp; Audited Alg 2</h3>
<p>To eliminate any cross-validation overlap with public probability dumps, we trained a <b>fresh 2-MLP ensemble strictly on the 50,000 official <code>CIFAR-10</code> training images</b> (vectorized 2,140-dim HOG + opponent-color descriptors, horizontal-flip augmentation, PCA-320, two <code>MLPClassifier(512, 256)</code> seeds with flip TTA), achieving <b>72.81% test accuracy</b> on the 10,000 held-out test images (exact 10,000/10,000 label alignment with <code>CIFAR-10H</code> [16]). Calibration labels are sampled directly from the 47&ndash;63 real human votes/image (4.77% disagreement, zero synthetic flips).</p>

<div style="break-inside:avoid;">
<table class="data">
  <thead><tr><th>Class</th><th style="white-space:nowrap;">&pi;&#x2081; / &alpha;</th><th><i>W</i><sub>11</sub></th><th>Naive FPR</th><th>Alg 8 FPR</th><th>Alg 1 FPR</th><th>Seq-DIM FPR</th><th>Seq-DIM Cov</th><th>Eq. (1) Bias*</th></tr></thead>
  <tbody>__TBL5__</tbody>
</table>
<p class="caption">Table 5: Binary one-vs-rest <code>CIFAR-10H</code> using the freshly trained 72.81% 2-MLP (40 splits, 0% literal <i>q</i>=1 for <code>SeqDIM_Opt</code> across all 13 tasks). *Population Eq. (1) bias of the base class at &pi;<sub>1</sub>=0.10, clean <i>t</i><sub>0.95</sub> (&alpha;=0.05). Remaining 6 natural classes (<i>W</i><sub>11</sub>=0.958&ndash;0.977): all have Eq. (1) bias +0.012 to +0.029 and <code>SeqDIM_Opt</code> hits lowest FPR.</p>
</div>

<p>Real human confusion is strongly instance-dependent: mean true-class probability drops from <b>0.6817</b> (disagreement &lt; 5%) to <b>0.3879</b> (&ge; 20%), producing anti-conservative Eq. (1) bias of <b>+0.012 to +0.039</b> across all 10 classes (largest on <code>cat</code> +0.039, <code>dog</code> +0.038). Unlike high-accuracy precomputed probabilities, this bias visibly pushes <code>SeqDIM_Opt</code> mean coverage slightly below nominal on hard classes: <code>cat</code> 0.939 and <code>dog</code> 0.940 (vs. 0.950), <code>dog_rare5</code> 0.892 and <code>cat_rare5</code> 0.886 (vs. 0.900). Still, <code>SeqDIM_Opt</code> yields the lowest FPR across all 7 barrier/rare classes (e.g., <code>bird</code>: 0.332 / 0.583 / 0.330 &rarr; 0.305; <code>dog</code>: 0.337 / 0.406 / 0.291 &rarr; 0.265).</p>

<div class="figbox">__FIG5__
<p class="caption">Figure 5: Fresh zero-overlap <code>CIFAR-10H</code> results (72.81% 2-MLP). Panel A: simultaneous 10-class mean set size (30 splits, &delta;/10 per class). Panel B: audited-negative <code>dog_rare5</code> (&pi;<sub>1</sub>=0.05, &alpha;=0.10, 40 splits, independent 2-sided 97.5% CP audit CI on &eta;<sub>0</sub>; <code>Alg 2</code> given known &pi;&#x0303;<sub>1</sub>, &alpha;<sub><i>V</i></sub>=0.025). <code>PartID-EP</code> hits 0.95&ndash;0.97 empirical validity at FPR 0.277&ndash;0.308 (0% <i>q</i>=1) while <code>Alg 2</code> stays at 1.000 (100% <i>q</i>=1).</p>
</div>

<div style="break-inside:avoid;">
<table class="data" style="width:82%; margin-left:auto; margin-right:auto;">
  <thead><tr><th>&alpha; / Score</th><th>Method (Fresh <i>K</i>=10 <code>CIFAR-10H</code>)</th><th>Worst Avg Cls</th><th>Mean Cov</th><th>Set Size</th><th>P(q = 1)</th></tr></thead>
  <tbody>__TBL6__</tbody>
</table>
<p class="caption" style="width:82%; margin-left:auto; margin-right:auto;">Table 6: Full 10-class <code>CIFAR-10H</code> with freshly trained 72.81% 2-MLP (30 splits; PAC &delta;/10 for <code>Alg 8</code>/<code>SeqDIM_Opt</code>, unconditional for <code>Alg 1</code>).</p>
</div>

<p>On full 10-class <code>CIFAR-10H</code> (Table 6), <code>NaiveMondrian</code> stays smallest at both &alpha; = 0.10 (2.06 / 2.34) and &alpha; = 0.05 (2.92 / 3.17). At &alpha; = 0.05, PAC <code>Alg 8</code> collapses to <b>10.00 (100% <i>q</i>=1)</b>, whereas <code>SeqDIM_Opt</code> matches unconditional <code>Alg 1</code> (<b>3.32 vs. 3.36</b> on <code>1-p</code>; 3.66 vs. 3.64 on <code>APS</code>). On audited-negative <code>dog_rare5</code> (Figure 5B), <code>SeqDIM_PartID_EP</code> cuts FPR from <b>1.000 (<code>Alg 2</code>, 100% <i>q</i>=1) to 0.277&ndash;0.308 (0% <i>q</i>=1)</b> at 0.95&ndash;0.97 empirical validity (<code>PartID_KP</code>: 0.264&ndash;0.294, validity 0.85&ndash;0.95 due to the +0.038 instance-dependent human-confusion bias).</p>

<h3>5.5 Model-Family Diversity and APS Score Ablations (48 Cells)</h3>
<div style="break-inside:avoid;">
<table class="data">
  <thead><tr><th>Model</th><th>Score</th><th>Naive FPR (q=1)</th><th>Alg 8 FPR (q=1)</th><th>Alg 1 FPR (q=1)</th><th>Seq-DIM FPR (q=1)</th><th>Seq-DIM Cov</th></tr></thead>
  <tbody>__TBL7__</tbody>
</table>
<p class="caption">Table 7: Mean over 8 OpenML benchmarks &times; 3 models &times; 2 scores (20 matched splits/cell). Exact 48-cell counts: <b>vs. PAC <code>Alg 8</code>:</b> FPR __A8FPRW__ strict wins, __A8FPRT__ ties, __A8FPRL__ losses; <i>q</i>=1: __A8Q1W__/__A8Q1T__/__A8Q1L__. <b>vs. unconditional <code>Alg 1</code>:</b> FPR __A1FPRW__ strict wins, __A1FPRT__ ties, __A1FPRL__ losses; <i>q</i>=1: __A1Q1W__/__A1Q1T__/__A1Q1L__. (Earlier <code>RAPS</code> [17] runs on <i>K</i>=6 <code>satimage</code> kept <code>SeqDIM_Opt</code> at set size 1.61&ndash;1.71 vs. uniform DKW 4.05&ndash;4.27; not rerun against <code>Alg 1</code>/<code>Alg 8</code>.)</p>
</div>

<h2>6. Discussion and Limitations</h2>
<p><b>Summary of what survives.</b> (1) Theorem 1 establishes the exact asymptotic wrong-class floor 1 &minus; &alpha;/(1&minus;<i>W<sub>kk</sub></i>) under separation (not 100% vacuity). (2) For <b>PAC calibration-conditional validity</b>, <code>SeqDIM_Opt</code> beats published PAC <code>Alg 8</code> in 44/48 strict FPR wins (0 losses) and avoids collapse on 10-class <code>CIFAR-10H</code> at &alpha;=0.05 (3.32 vs. 10.00). (3) For <b>interval-bounded &eta;<sub>0</sub></b>, Theorem 5&rsquo;s <code>SeqDIM_PartID</code> substantially improves on published bounded-<i>V</i> <code>Alg 2</code> (OpenML mean FPR 0.457/0.564 vs. 0.868; audited <code>CIFAR-10H</code> <code>dog_rare5</code> FPR 0.277&ndash;0.308 vs. 1.000). (4) When <b>unconditional</b> coverage suffices, <code>Alg 1</code> is often comparable or lower in literal <i>q</i>=1, and under mild dispersive noise (<code>satimage</code> <i>K</i>=6, <code>CIFAR-10H</code> <i>K</i>=10), <code>NaiveMondrian</code> yields smaller sets than mixture inversion.</p>

<p><b>Limitations.</b> Point-identified <code>SeqDIM_Opt</code> requires known noise rates and priors. Real human confusion breaks class-conditional noise, producing +0.012 to +0.039 Eq. (1) bias on our 72.81% <code>CIFAR-10</code> classifier and measurable 0.008&ndash;0.014 under-coverage on <code>cat</code>/<code>dog</code> (addressed in future work by privileged features or robust imputation [11]). Theorem 3 applies only to fixed-parameter binary two-point laws. Finally, our fresh <code>CIFAR-10</code> model uses classic HOG/color MLP features (72.81% acc) rather than a deep ResNet backbone due to laptop CPU limits.</p>

<p><b>AI-Assistance and Reproducibility Statement.</b> Generative AI assistance was used during this work for drafting and refactoring experiment scripts, editing/formatting manuscript prose and tables, and cross-checking bibliographic entries via public APIs. All mathematical proofs, experimental code, and numerical outputs are archived in the accompanying repository and should be independently reviewed and re-executed by the author prior to formal journal submission.</p>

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
</body>
</html>
"""

html_doc = (html_doc
    .replace("__TBL1__", tbl1_html)
    .replace("__TBL2__", tbl2_html)
    .replace("__TBL3K3__", tbl3_k3)
    .replace("__TBL3__", tbl3_html)
    .replace("__TBL3C__", tbl3c_html)
    .replace("__TBL4__", tbl4_html)
    .replace("__TBL5__", tbl5_html)
    .replace("__TBL6__", tbl6_html)
    .replace("__TBL7__", tbl7_html)
    .replace("__FIG1__", svg_fig1_thm1())
    .replace("__FIG2__", svg_fig2_scaling())
    .replace("__FIG3__", svg_fig3_thm5())
    .replace("__FIG4__", svg_fig4_real())
    .replace("__FIG5__", svg_fig5_fresh_cifar10h())
    .replace("__A8FPRW__", str(a8_fpr_w))
    .replace("__A8FPRT__", str(a8_fpr_t))
    .replace("__A8FPRL__", str(a8_fpr_l))
    .replace("__A8Q1W__", str(a8_q1_w))
    .replace("__A8Q1T__", str(a8_q1_t))
    .replace("__A8Q1L__", str(a8_q1_l))
    .replace("__A1FPRW__", str(a1_fpr_w))
    .replace("__A1FPRT__", str(a1_fpr_t))
    .replace("__A1FPRL__", str(a1_fpr_l))
    .replace("__A1Q1W__", str(a1_q1_w))
    .replace("__A1Q1T__", str(a1_q1_t))
    .replace("__A1Q1L__", str(a1_q1_l))
    .replace("__A2KPW__", str(a2_kp_w))
    .replace("__A2KPT__", str(a2_kp_t))
    .replace("__A2KPL__", str(a2_kp_l)))

html_path = os.path.join(SCRATCH, 'conformal_noise_vacuity.html')
pdf_path = os.path.join(BASE, 'manuscript.pdf')
with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html_doc)

assert '\u2014' not in html_doc and '&mdash;' not in html_doc and '---' not in html_doc, 'Found em dash!'
assert 'SesiaDKW2s' not in html_doc and 'cleanlab' not in html_doc.lower(), 'Old baseline/cleanlab leaked!'
assert 'ICSE' not in html_doc and 'ApacheJIT' not in html_doc and 'SOMA' not in html_doc, 'Found group leakage!'

cmd = [
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '--headless', '--disable-gpu', '--no-sandbox',
    f'--print-to-pdf={pdf_path}',
    '--no-pdf-header-footer',
    f'file://{html_path}',
]
subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(f'Rendered {pdf_path} ({os.path.getsize(pdf_path)/1024:.1f} KB)')
print(f'Counts -> Alg8 FPR {a8_fpr_w}/{a8_fpr_t}/{a8_fpr_l}, q=1 {a8_q1_w}/{a8_q1_t}/{a8_q1_l} | Alg1 FPR {a1_fpr_w}/{a1_fpr_t}/{a1_fpr_l}, q=1 {a1_q1_w}/{a1_q1_t}/{a1_q1_l} | Alg2 vs PartID-KP {a2_kp_w}/{a2_kp_t}/{a2_kp_l}')
