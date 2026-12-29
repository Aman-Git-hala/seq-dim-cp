# Seq-DIM-CP: Noise-Induced False-Inclusion Phase Transition in Class-Conditional Conformal Prediction

Author: Aman Githala (Computer Science, Faculty of Technology, University of Delhi · `amangithala51@ce.du.ac.in`)

Repository: https://github.com/Aman-Git-hala/seq-dim-cp

## Contents
- `submission_PR/`: Complete Elsevier *Pattern Recognition* package:
  - `manuscript.pdf` (7 pages, synced with root `manuscript.pdf`), `manuscript.tex` (`elsarticle`), `references.bib` (17 verified references)
  - `highlights.docx` & `highlights.txt` (5 bullets, max 78/85 chars), `cover_letter.txt`, `declaration_of_interests.docx` & `.txt`
  - `graphical_abstract.png` (`1328 x 531` px) & `graphical_abstract.svg`, plus standalone vector figures `fig1_thm1.svg` through `fig6_cifar10h.svg`
- `code/verify_theory.py`: Algebraic and Monte Carlo verification of Theorems 1-5.
- `code/run_experiments.py` & `code/run_upgrades.py`: Simulation, OpenML loading, and score helpers.
- `code/run_revised_benchmarks.py`: Benchmarks against published Sesia, Wang, and Tong (*JRSS-B* 2025, `arXiv:2309.05092v2`) Algorithm 1 (unconditional) and Algorithm 8 (PAC calibration-conditional).
- `code/run_alg2_and_fresh_cifar10.py`: Bounded-`V` Algorithm 2 vs. `SeqDIM_PartID` and fresh zero-overlap `CIFAR-10` 2-MLP (`72.81%` test acc) paired with `CIFAR-10H`.
- `code/verify_authors_alg2.py`: Direct cross-check against `https://github.com/msesia/conformal-label-noise` (`cln/classification.py`, exact `0.00` threshold diff across 120/120 audited `dog_rare5` splits) plus optimistic `Adaptive+ (CI)`.
- `code/run_pr_strengthening.py`: Complete `satimage` `1-p`/`APS`/`RAPS` vs. `Alg 1`/`Alg 8`, 3 fresh zero-overlap `CIFAR-10` vision models (`LinearLR`, `Nystroem-RBF`, `2-MLP`), and `eta_0` box-width sensitivity curve (`+-0%..+-50%`).
- `code/build_pr_package.py`: Rebuilds `submission_PR/` and `manuscript.pdf` directly from `results/*.csv`.
- `results/`: All archived CSV outputs (including `verify_authors_alg2.csv`).

## Reproducibility
```bash
python code/verify_theory.py
python code/run_revised_benchmarks.py
python code/run_alg2_and_fresh_cifar10.py
python code/run_pr_strengthening.py
python code/build_pr_package.py

# Cross-check Algorithm 2 directly against Sesia et al.'s official repo:
git clone --depth 1 https://github.com/msesia/conformal-label-noise.git /tmp/conformal-label-noise
python code/verify_authors_alg2.py /tmp/conformal-label-noise <cifar10h_dir> <fresh_cifar10_test_probs.npy>
```
