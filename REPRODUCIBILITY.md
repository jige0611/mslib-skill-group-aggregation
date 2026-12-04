# Reproducibility package

This document is the companion to the manuscript *Exact Skill-Group Aggregation for the Multi-Skill Resource-Constrained Project Scheduling Problem*. It maps every table and figure in the paper to the command that produces it, and records the environment, data, protocol and verification anchors.

Public repository: <https://github.com/jige0611/mslib-skill-group-aggregation>.
Archived release (v1.0.2): <https://doi.org/10.5281/zenodo.24840524>.

The package is designed for **CPU-only, wall-clock-budgeted** reproduction. No GPU and no commercial solver are required.

---

## 1. TL;DR: the shortest path to the paper

```powershell
# 0) environment
python -m pip install -r requirements.txt

# 1) raw runs (example: MSLIB4, 4 shards per model)
foreach ($i in 0..3) {
  python scripts/mslib_scan.py --dir data/mslib/v2_2/MSLIB4 --bks data/mslib/mslib4_bks.csv `
    --time 10 --workers 2 --model base --shards 4 --shard $i `
    --out results/mslib4_full_s$i.jsonl --resume
  python scripts/mslib_scan.py --dir data/mslib/v2_2/MSLIB4 --bks data/mslib/mslib4_bks.csv `
    --time 10 --workers 2 --model compact --shards 4 --shard $i `
    --out results/mslib4_cmp_s$i.jsonl --resume
}

# 2) tables, statistics, figures
python scripts/mslib_paper_tables.py --out paper_mslib/generated --dataset-stats
python scripts/mslib_stats_tests.py
python scripts/mslib_extra_analysis.py
python scripts/fig_mslib_diag.py
python scripts/fig_mslib_budget.py

# 3) manuscript
cd paper_mslib
pdflatex main; bibtex main; pdflatex main; pdflatex main
```

The shipped `results/` tree already contains the raw JSONL produced for the paper, so steps 1–2 can be skipped for a quick inspection of the tables.

---

## 2. Environment

| Item | Value used for the paper |
|---|---|
| Python | 3.10+ (tested with 3.12) |
| OR-Tools / CP-SAT | 9.15.6755 |
| HiGHS (`highspy`) | 1.16.0 |
| NumPy | 2.5.4 |
| Matplotlib | 3.11.2 (figures only) |
| TeX | pdfLaTeX + `elsarticle` + `natbib` |
| Hardware | CPU only; **2 threads per solve**; no GPU |
| Time accounting | wall-clock limit per instance, as passed by `--time` |

Install:

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` includes `highspy` (needed only for the MILP control in Section 6.9).

The CP-SAT scripts insert `src/` into `sys.path` themselves, so no `PYTHONPATH` is required for the MSLIB pipeline.

---

## 3. Data

- Benchmark: **MSLIB v2.2** (Snauwaert & Vanhoucke), unpacked at
  `data/mslib/v2_2/MSLIB1` … `data/mslib/v2_2/MSLIB5`.
- Best-known solutions and published lower bounds:
  - `data/mslib/mslib_all_bks.csv` — all subsets;
  - `data/mslib/mslib4_bks.csv` — MSLIB4 with the `lb` column used for certification.
- Instance format: `.msrcp` (Patterson-style), read directly by `src/msrcpsp/mslib.py`. No preprocessing or reformatting is applied.
- The archive contains 32,519 files; the study covers the 32,499 categorical instances. The 20 hierarchical MSLIB5 variants (up to 209 activities, with skill levels) are **outside the scope** and are never read by the scripts.
- MSLIB5 has no published lower bound, so `lb` is empty for that subset; certification there is solver-internal and is audited separately (Section 6.8, `scripts/verify_set5_7.py`).

Data are public and the 32,499 instance files are **not** redistributed in the minimal archive.
Download MSLIB v2.2 from
<https://github.com/MarioVanhoucke/MSLIB-Multi-Skilled-Resource-Constrained-Project-Library>
(or the OR&S data page <https://www.projectmanagement.ugent.be/research/data>) and unpack it
under `data/mslib/v2_2/`. The two best-known-solution tables `mslib_all_bks.csv` and
`mslib4_bks.csv` are small derived metadata and **are** included in the archive, so the BKS
audit and all gap statistics can be regenerated without the instance files.

---

## 4. Models, protocol and definitions

Two exact formulations, same semantics and same objective:

| Label in results | Function | Meaning |
|---|---|---|
| `base` | `solve_msrcp` | Resource-indexed model with binary worker-activity assignment |
| `compact` | `solve_msrcp_compact` | Skill-group aggregated model (`unit_expand=True`, `energy_cuts=True`) |

Fixed protocol unless stated otherwise:

- budget **10 s** per instance, **2 threads**, CP-SAT seed **0**;
- no lower bound is fed to the solver (`--use-lb` is off), so a certificate is either `OPTIMAL` or a makespan equal to the published bound;
- every returned schedule is re-checked by `check_schedule` (precedence, skills, worker uniqueness); `check == null` means the independent checker accepted it.

Definitions used in the paper:

- **certified** = `status == "OPTIMAL"` **or** `mk == lb` (`lb_closed`), i.e. the union of the two certificate channels;
- **OPT share** = `status == "OPTIMAL"` only;
- **=LB share** = makespan equals the published lower bound only;
- **gap** = `100 * (mk - bks) / bks`; an instance with no schedule inside the budget counts as not solved and not certified, and stays in the denominator;
- **paired set** = instances for which **both** models returned a schedule; MSLIB4 has 4,999 pairs because one aggregated run returned `UNKNOWN`.

The analysis scripts de-duplicate repeated `(instance, model)` rows (for example after an interrupted shard was resumed), keeping the shortest makespan and, on ties, the shorter runtime.

---

## 5. Main experiment (main tables, Figures 1–2)

### 5.1 MSLIB4 — all 5,000 instances

```powershell
$dir = "data/mslib/v2_2/MSLIB4"
$bks = "data/mslib/mslib4_bks.csv"

foreach ($i in 0..3) {
  python scripts/mslib_scan.py --dir $dir --bks $bks --time 10 --workers 2 `
    --model base --shards 4 --shard $i --out results/mslib4_full_s$i.jsonl --resume
  python scripts/mslib_scan.py --dir $dir --bks $bks --time 10 --workers 2 `
    --model compact --shards 4 --shard $i --out results/mslib4_cmp_s$i.jsonl --resume
}
```

Sharding is by instance index modulo `--shards`, so the four shards are disjoint and their union is the full subset. If a run is interrupted, re-run the same command with `--resume`; the extra `s3b`/`s3c` continuation files shipped with the paper are exactly such resumes, and the analysis de-duplicates them.

### 5.2 MSLIB1–3 — stratified samples

```powershell
foreach ($s in 1..3) {
  python scripts/mslib_scan.py --dir "data/mslib/v2_2/MSLIB$s" --bks data/mslib/mslib_all_bks.csv `
    --strat 100 --time 10 --workers 2 --model base `
    --out "results/mslib${s}_base_strat.jsonl" --resume
  python scripts/mslib_scan.py --dir "data/mslib/v2_2/MSLIB$s" --bks data/mslib/mslib_all_bks.csv `
    --strat 100 --time 10 --workers 2 --model compact `
    --out "results/mslib${s}_cmp_strat.jsonl" --resume
}
```

`--strat 100` takes 100 instances per workforce bucket (`r<=16`, `17–40`, `41–80`, `>80`), i.e. about 400 per subset. The exact paired sets are pinned by `results/budget/names/MSLIB{1,2,3}.txt`.

### 5.3 MSLIB5 — all 19 categorical instances

```powershell
python scripts/mslib_scan.py --dir data/mslib/v2_2/MSLIB5 --bks data/mslib/mslib_all_bks.csv `
  --time 10 --workers 2 --model base --out results/mslib5_base.jsonl --resume
python scripts/mslib_scan.py --dir data/mslib/v2_2/MSLIB5 --bks data/mslib/mslib_all_bks.csv `
  --time 10 --workers 2 --model compact --out results/mslib5_cmp.jsonl --resume
```

---

## 6. Controls and ablations

The control queue is generated by `build_run_plan.py` and executed by `run_queue.py`:

```powershell
python scripts/build_run_plan.py
python scripts/run_queue.py --plan results/run_plan.json --workers 4
```

This produces:

| Directory / file | Experiment | Paper location |
|---|---|---|
| `results/sym/MSLIB4_sym_s*.jsonl` | prefix symmetry breaking on the resource-indexed model | Section 6.9, Table 9 |
| `results/milp/MSLIB4_milp100.jsonl` | time-indexed aggregated MILP via HiGHS | Section 6.9, Table 10 |
| `results/milp/MSLIB4_milp100_scip_s*.jsonl` | the same MILP with the SCIP backend (secondary check) | Appendix note below |
| `results/seed/MSLIB4_{base,compact}_seed{1..5}_s*.jsonl` | five extra seeds on the 1,000-instance sample | Section 6.11, Table 14 |
| `results/abl_budget/abl_{full,nounit,nocut,neither}_t{1,60}_s*.jsonl` | component ablation at 1 s and 60 s | Section 6.6, Tables 7–8 |

Instance lists used by these controls:

- `results/budget/names/MSLIB4.txt` — the 1,000-instance stratified MSLIB4 sample;
- `results/budget/names/MSLIB4_abl300.txt` — the 300 instances common to all four ablation variants;
- `results/budget/names/MSLIB4_r16_100.txt` — the 100 smallest-workforce instances used by the MILP control (actual maximum \(r=13\));
- `results/budget/names/MSLIB4_hard30.txt` — the 30 largest-gap instances used in the 60 s improvement search.

These lists are inputs, not outputs: keep them to reproduce the exact paired sets.

The Set5_7 audit is a single command:

```powershell
python scripts/verify_set5_7.py
```

It re-solves `MSLIB_Set5_7` with 12 configurations (four option sets × three seeds) and writes `results/mslib5_set5_7_verify.json`. It also reports the four restricted \(mk\le253\) runs (resource-indexed with/without prefix break, time-indexed CP-SAT, HiGHS MILP), all of which return `UNKNOWN` within 120 s.

The MILP script exposes three backends through `--solver highs|scip|gurobi`. The HiGHS
run is the one used in Table 10. The SCIP backend, run on the same 100 instances with
the same 10 s / 2-thread budget (`--solver scip --shards 4 --shard i`), returns one
incumbent (`MSLIB_Set4_49`, makespan 153) and no certificate; the Gurobi backend fails
immediately because the free restricted licence rejects the model size (`Model too
large for size-limited license`). We therefore make no commercial-solver claim; the
existing HiGHS control is the MILP evidence used in the paper.

The improvement-mode run behind the near-null result in Section 6.7 is:

```powershell
foreach ($i in 0..1) {
  python scripts/mslib_scan.py --dir data/mslib/v2_2/MSLIB4 `
    --names-file results/budget/names/MSLIB4_hard30.txt --bks data/mslib/mslib4_bks.csv `
    --time 60 --workers 2 --model compact --improve --shards 2 --shard $i `
    --out results/improve30_s$i.jsonl --resume
}
```

The 30 largest-gap runs are read by `mslib_extra_analysis.py` from `results/improve30_s*.jsonl`. The separate file `results/mslib4_cmp_improve3.jsonl` is an earlier 60 s improvement-mode pilot and is deliberately excluded from the main analysis.

---

## 7. Budget sweep (Tables 18–19, Figure 5)

```powershell
python scripts/exp_budget_mslib.py --workers 8
python scripts/mslib_budget_analysis.py
python scripts/fig_mslib_budget.py
```

- `exp_budget_mslib.py` reuses the 10 s main results as the anchor and runs 1, 5, 30 and 60 s on exactly the same instance sets; it writes `results/budget/MSLIB*_{base,compact}_t*_s*.jsonl` and regenerates `results/budget/names/*.txt` deterministically from the main results.
- `mslib_budget_analysis.py` writes `results/budget/summary.csv` and the two LaTeX tables `tab_budget_cert.tex`, `tab_budget_bks.tex`.
- The sweep reported in the paper cost 117 CPU-hours in total (timeouts included in the denominator).

If you want to reproduce the paper's exact instance sets without regenerating them, keep the shipped `results/budget/names/` directory and skip the name-regeneration step; the raw budget JSONL in `results/budget/` already correspond to those lists.

---

## 8. Tables, statistics and figures

Run in this order (the order matters: `numbers.tex` is truncated by the first script and appended to by the third):

```powershell
python scripts/mslib_paper_tables.py --out paper_mslib/generated --dataset-stats
python scripts/mslib_stats_tests.py
python scripts/mslib_extra_analysis.py
python scripts/fig_mslib_diag.py
python scripts/fig_mslib_budget.py
```

Output map:

| Generated file | Content | Paper element |
|---|---|---|
| `generated/numbers.tex` | all scalar macros used in the text | abstract, main sections |
| `generated/wilcoxon.tex` | `\W*` macros (CIs, p-values, Holm, cluster bootstrap) | statistics table |
| `generated/numbers_industrial.tex` | industrial-case macros | Section 6.12 |
| `generated/numbers_modelsize.tex` | formulation-size macros | Section 4.6 |
| `generated/numbers_cert.tex` | certificate-audit macros | Section 6.7 |
| `generated/numbers_bks.tex` | BKS-audit macros | Section 6.11 |
| `generated/numbers_imopse.tex` | iMOPSE macros | Section 6.17 |
| `generated/numbers_threads.tex` | thread-sensitivity macros | Section 6.16 |
| `generated/tab_forms.tex` | formulation comparison | Table 1 |
| `generated/tab_modelsize.tex` | model size and compression | Table 2 |
| `generated/tab_datasets.tex` | MSLIB subset description | Table 3 |
| `generated/tab_main.tex` | paired main comparison | Table 4 |
| `generated/tab_paired.tex` | paired differences by workforce size | Table 5 |
| `generated/tab_scale.tex` | model-size effect on nine MSLIB3 instances | Table 6 |
| `generated/tab_stats.tex` | paired significance (Wilcoxon + Holm) | Table 7 |
| `generated/tab_diag.tex` | certification by \((r,g)\) | Table 8 |
| `generated/tab_ablation.tex` | component ablation | Table 10 |
| `generated/tab_ablation_budget.tex` | ablation at 1/10/60 s | Table 11 |
| `generated/tab_sym.tex` | symmetry-breaking control | Table 12 |
| `generated/tab_milp.tex` | MILP control | Table 13 |
| `generated/tab_bks_audit.tex` | BKS vs published lower bound | Table 14 |
| `generated/tab_bks_gap.tex` | gap split by certification status | Table 15 |
| `generated/tab_industrial.tex` | worked-example summary | Table 16 |
| `generated/tab_mslib5.tex` | all 19 MSLIB5 instances | Table 17 |
| `generated/tab_budget_cert.tex` | certification vs budget | Table 18 |
| `generated/tab_budget_bks.tex` | BKS hit rate vs budget | Table 19 |
| `generated/tab_seed.tex` | seed robustness | Table 20 |
| `generated/tab_threads.tex` | 1/2/4-thread sensitivity | Table 21 |
| `generated/tab_imopse.tex` | external validity on iMOPSE | Table 22 |
| `generated/tab_heur.tex` | same-budget heuristic vs CP-SAT | Table 23 |
| `generated/tab_cert_audit.tex` | independent HiGHS certificate audit | Table 9 |
| `generated/fig_delta.pdf` | paired makespan-change distribution | Figure 1 |
| `generated/fig_heatmap.pdf` | certification heat map | Figure 2 |
| `generated/fig_pool_load.pdf` | pool-load curve of the worked example | Figure 3 |
| `generated/fig_gantt_worker.pdf` | worker-level Gantt of the worked example | Figure 4 |
| `generated/fig_budget.pdf` | certification vs budget | Figure 5 |

Additional commands for the new audits and the worked example:

```powershell
python scripts/mslib_industrial_case.py          # Figures 3-4, Table 16
python scripts/mslib_model_sizes.py              # Tables 1-2
python scripts/mslib_cert_audit.py --n 50 --rmax 12 --nontrivial   # Table 9
python scripts/mslib_bks_audit.py                # Tables 14-15
python scripts/mslib_external_imopse.py --summarize   # Table 22
python scripts/mslib_threads.py --summarize           # Table 21
python scripts/mslib_heuristic_cmp.py --summarize     # Table 23
```

The iMOPSE and thread experiments are sharded; the shipped raw JSONL in
`results/imopse/` and `results/threads/` already contain the runs used in the paper, so
the `--summarize` commands are enough to regenerate the tables. To reproduce the raw
runs, use `--shards 8 --shard i` (iMOPSE) and `--threads t --shards s --shard i`
(thread study) as documented in the script headers. The heuristic run is also shipped as
`results/heuristic/mslib_heur_t10.jsonl`; `--summarize` regenerates Table 23 without
re-running the 41-minute experiment.

Every table is `\input` from `generated/`, and the reported scalars are macros from
`numbers.tex` or `wilcoxon.tex`; a small number of illustrative counts quoted directly in
the text are cross-checked against the raw JSONL logs.

`dataset_stats.json` is a cache of the instance scan; add `--refresh-stats` to `mslib_paper_tables.py` to force a rescan of the `.msrcp` files.

---

## 8A. Appendix audits (tiny instances and hierarchical variants)

### 8A.1 Micro-instance equivalence audit (Appendix A)

```powershell
python scripts/mslib_tiny_equivalence.py --n 1000 --brute 1000
```

- Generates 1,000 tiny instances (6–10 activities, 3–6 workers, 2–4 skills) and solves
  each with three independent encodings: resource-indexed, aggregated, and time-indexed
  per worker;
- additionally enumerates start vectors and fixed worker-to-role assignments by
  backtracking on every instance with at most six activities (192 instances);
- writes `results/tiny_equivalence.jsonl` and
  `results/tiny_equivalence_summary.json`.

Expected summary: `{"n": 1000, "brute": 192, "mismatches": 0}`. This is the audit
reported in Appendix A; it requires ortools only.

### 8A.2 Hierarchical level-vector prototype (Appendix A)

```powershell
python scripts/mslib_hier_prototype.py --time 10 --workers 2
```

- Parses the 20 hierarchical MSLIB5 files (`MSLIB_Set5_20` … `MSLIB_Set5_39`,
  55–209 activities, 30–48 workers, six skills, three levels);
- groups workers by their full level vector and runs the aggregated CP-SAT model with
  the same unit expansion and energy cuts;
- writes `results/hier/MSLIB5_hier.jsonl`, `results/hier/summary.json`, and the
  optional table `paper_mslib/generated/tab_hier.tex` (not included in the manuscript,
  which only summarises the result in Appendix A).

Expected summary: `{"n": 20, "certified": 20, "paired_base": 15, "paired_equal": 15,
"paired_mismatch": []}`. The five 209-activity instances are not run with the
per-worker model because of its size.

---

## 9. Compilation and verification

```powershell
cd paper_mslib
pdflatex main
bibtex main
pdflatex main
pdflatex main

# review copy with continuous line numbers
pdflatex main_review
bibtex main_review
pdflatex main_review
pdflatex main_review
```

`main_review.tex` defines `\REVIEWMODE` and inputs `main.tex`; the line numbers are
produced by the `lineno` package and appear only in `main_review.pdf`.

Checks:

- **0 errors**, **0 undefined references/citations**, **no Overfull `\hbox` warnings**;
- **31 pages** with the `preprint,12pt` class and 2.5 cm margins (Appendix A included);
- the abstract ends on page 1.

Expected anchors (from `generated/numbers.tex` and `wilcoxon.tex`):

| Macro | Value | Meaning |
|---|---|---|
| `\PairND` | 4999 | MSLIB4 pairs |
| `\PairBetterD` / `\PairEqualD` / `\PairWorseD` | 2648 / 1834 / 517 | paired wins/ties/losses |
| `\PairDeltaD` | -3.12 | mean paired makespan change (%) |
| `\PairGapBaseD` → `\PairGapCmpD` | +7.20 → +3.32 | mean BKS gap (%) |
| `\PairBksBbD` → `\PairBksBcD` | 30.6 → 49.1 | BKS hit rate (%) |
| `\PairProvBbD` → `\PairProvBcD` | 22.3 → 37.4 | certification rate (%) |
| `\EquivViolD` | 0 | certificate contradictions |
| `\WcdloD` / `\WcdhiD` | -4.95 / -1.02 | cluster-bootstrap CI for MSLIB4 |
| `\SeedBaseCertMean` → `\SeedCmpCertMean` | 20.0 → 39.5 | certification over five extra seeds (%) |
| `\SetFiveSevenBks` → `\SetFiveSevenCmpMk` | 272 → 254 | MSLIB5 counterexample |
| `\SetFiveSevenGain` | 6.6 | relative improvement (%) |

A fresh run on different hardware may move individual instance outcomes slightly, because CP-SAT with two threads and a wall-clock limit is not bit-reproducible across machines. The five-seed study bounds this variation (certification sd 0.5–0.8 pp, against a 19.5 pp difference between models). The numbers in the manuscript correspond to the shipped raw JSONL, not to a fresh rerun.

---

## 10. Package contents

Minimal archive (recommended for submission):

```
src/msrcpsp/                  categorical models, parser, checker, reconstruction
src/msrcpsp/mslib_hier.py     hierarchical parser and level-vector model
scripts/mslib_scan.py         main scanning driver
scripts/mslib_compare.py      one-instance comparison helper
scripts/mslib_milp.py         MILP control (HiGHS/SCIP/Gurobi backends)
scripts/verify_set5_7.py      MSLIB5 audit
scripts/mslib_tiny_equivalence.py   micro-instance audit (Appendix A)
scripts/mslib_hier_prototype.py     hierarchical prototype (Appendix A)
scripts/exp_budget_mslib.py   budget sweep
scripts/mslib_budget_analysis.py
scripts/mslib_paper_tables.py
scripts/mslib_stats_tests.py
scripts/mslib_extra_analysis.py
scripts/mslib_industrial_case.py    worked example: pool-load and worker Gantt
scripts/mslib_model_sizes.py        formulation/model-size tables
scripts/mslib_cert_audit.py         independent HiGHS certificate audit
scripts/mslib_bks_audit.py          BKS vs published lower bound
scripts/mslib_external_imopse.py    iMOPSE external-validity experiment
scripts/mslib_threads.py            1/2/4-thread sensitivity
scripts/fig_mslib_diag.py
scripts/fig_mslib_budget.py
scripts/build_run_plan.py
scripts/run_queue.py
results/                      raw JSONL + budget/names lists
paper_mslib/                  LaTeX source, generated tables/figures, submission/
paper_mslib/main_review.tex   line-numbered review build (optional)
paper_mslib/submission/submission_checklist.md
requirements.txt
README.md
LICENSE
```

Excluded from the minimal archive (public or regenerable):

- `data/mslib/` — download MSLIB v2.2 instead;
- `models/` and the ALNS learning code — unrelated to this manuscript;
- `results/runs.csv` (the ALNS long table) and `results/raw_*` — from the separate ALNS study.

The shipped archive `paper_mslib/submission/mslib_aggregation_repro.zip` (about 4 MB)
contains `src/`, `scripts/`, `results/`, `data/mslib/{mslib_all_bks.csv, mslib4_bks.csv}`,
`requirements.txt`, `README.md`, `LICENSE`, `CITATION.cff`, `.zenodo.json`, and
`paper_mslib/{main.tex, main_review.tex, refs.bib, main.bbl, main_review.bbl, main.pdf, main_review.pdf, generated/, submission/{reproducibility.md, highlights.txt}}`. It excludes the
MSLIB instance files, the unrelated ALNS code under `models/`, `results/runs.csv`,
`results/raw_*`, stale control folders (`results/abl_budget_wrongmodel/`),
`__pycache__` directories, and the internal submission files
(`submission/cover_letter.*`, `submission/submission_checklist.md`,
`submission/suggested_reviewers.md`, `submission/review_rebuttal.md`).

To rebuild it, stage those paths in an empty directory, delete the exclusions, and run:

```powershell
Compress-Archive -Path _pack\* -DestinationPath paper_mslib\submission\mslib_aggregation_repro.zip -Force
```

The archive is a convenience copy; the authoritative sources are the repository files.

