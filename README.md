# Exact Skill-Group Aggregation for the MS-RCPSP

Reference implementation and reproducibility package for the manuscript

> Zhenxin Liu, *Exact Skill-Group Aggregation for the Multi-Skill Resource-Constrained
> Project Scheduling Problem: A Compact CP-SAT Model and a Systematic Certification Study
> on the MSLIB Benchmark*, submitted to *Computers & Industrial Engineering*.

Code and results: <https://github.com/jige0611/mslib-skill-group-aggregation>.
Archived release (v1.0.1): <https://doi.org/10.5281/zenodo.24838549>.

The repository contains the two CP-SAT formulations compared in the paper, the exact
aggregation and its reconstruction/checking routines, the time-indexed MILP control, the
independent certificate and best-known-solution audits, the iMOPSE external-validity
experiment, the same-budget heuristic comparison, and the scripts that regenerate every
table and figure from the raw JSONL logs.

## What is included

- `src/msrcpsp/mslib.py` — MSLIB parser, resource-indexed and skill-group aggregated
  CP-SAT models, greedy interval-colouring reconstruction, independent checker.
- `src/msrcpsp/mslib_hier.py` — level-vector prototype for hierarchical skills.
- `scripts/mslib_*.py` — scanning, statistics, audits, experiments and table/figure
  generation.
- `results/` — the JSONL logs used in the paper, including the 5,000-instance MSLIB4
  comparison, the 1,919-instance heuristic comparison, certificate audit, BKS audit,
  iMOPSE and 1/2/4-thread experiments.
- `paper_mslib/` — LaTeX source, bibliography, compiled manuscript and generated tables
  and figures.
- `REPRODUCIBILITY.md` — file-to-table mapping and regeneration details.

MSLIB and iMOPSE instance files are **not** redistributed here. Download MSLIB v2.2 from
the [MSLIB release page](https://github.com/MarioVanhoucke/MSLIB-Multi-Skilled-Resource-Constrained-Project-Library/releases)
(see also the [UGent project-data page](https://www.projectmanagement.ugent.be/research/data))
and place it under `data/mslib/v2_2/`; place [iMOPSE](http://imopse.ii.pwr.edu.pl/) `.def`
files under `data/imopse/`. The scripts fail with a clear message if the data directory is
missing. The two best-known-solution tables `data/mslib/mslib_all_bks.csv` and
`data/mslib/mslib4_bks.csv` **are** included, so the BKS audit and all gap tables can be
regenerated without the instance files.

## Install

Python 3.10 or newer.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

## Regenerate the paper artifacts

The shipped JSONL files are enough to regenerate the main tables, statistics and figures;
the long experiments do not need to be re-run. Commands marked `[data]` need the MSLIB
instance files described above:

```powershell
python scripts/mslib_paper_tables.py --out paper_mslib/generated --dataset-stats
python scripts/mslib_stats_tests.py
python scripts/mslib_extra_analysis.py
python scripts/mslib_budget_analysis.py
python scripts/mslib_industrial_case.py      # [data] Figures 3-4, Table 16
python scripts/mslib_model_sizes.py          # [data] formulation and model-size tables
python scripts/mslib_cert_audit.py --n 50    # [data] HiGHS infeasibility audit at mk-1
python scripts/mslib_bks_audit.py            # [data] BKS >= LB and gap distribution
python scripts/mslib_external_imopse.py --summarize
python scripts/mslib_threads.py --summarize
python scripts/mslib_heuristic_cmp.py --summarize
```

`--dataset-stats` uses the cached `generated/dataset_stats.json` when the MSLIB data are
absent; without the cache it skips the dataset table instead of overwriting it.

To rebuild the manuscript:

```powershell
cd paper_mslib
pdflatex main; bibtex main; pdflatex main; pdflatex main
```

`main.bbl` is shipped, so `pdflatex main; pdflatex main` also works without BibTeX.

To reproduce the raw runs, use the `--run`/`--shards` options documented at the top of
each script. The same-budget heuristic experiment takes about 41 minutes on eight
processes (1,919 instances, 10 s each).

## Protocol notes

- All comparisons use 10 s per instance and two threads unless stated otherwise.
- Neither CP-SAT formulation receives the published lower bound as a hint; the
  `lower_bound` flag is disabled in every reported run.
- The worked example (Set4_2286) is a synthetic MSLIB4 instance and is labelled as such
  in the paper.
- Schedules returned by the heuristic are validated with the same independent checker as
  the CP-SAT schedules.
- The certificate audit uses HiGHS on `Cmax <= mk-1`; the BKS audit checks BKS against
  the published lower bound.

## Data and license

Code is released under the MIT license (see `LICENSE`). MSLIB and iMOPSE remain under
their original terms; please cite the corresponding data papers when using them.

## Citation and archive

`CITATION.cff` and `.zenodo.json` contain the metadata for the archived release. The code
and results are archived at <https://doi.org/10.5281/zenodo.24838549> (v1.0.1). Until the
article is accepted, please cite the manuscript as submitted.
