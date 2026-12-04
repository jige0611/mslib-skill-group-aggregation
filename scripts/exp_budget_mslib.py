"""MSLIB 预算敏感性实验：1 / 5 / 30 / 60 s，两个模型，严格配对。

算例集与主实验（tab_main）完全一致：
  - MSLIB1--3：取主实验 base/cmp 两份结果中共同出现的算例（400 / 539 / 400）；
  - MSLIB4：从全部 5,000 个配对算例中按资源数分层抽 1,000 个（每桶 250）；
  - MSLIB5：全部 19 个。

10 s 锚点不重跑，直接复用主实验的 10 s 结果（同一批算例、同一 seed、同一 2 线程）。

用法：
    python scripts/exp_budget_mslib.py --workers 8
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "budget"
BUDGETS = (1, 5, 30, 60)
MODELS = ("base", "compact")
SUBSETS = ("MSLIB1", "MSLIB2", "MSLIB3", "MSLIB4", "MSLIB5")
PY = sys.executable

sys.path.insert(0, str(ROOT / "scripts"))
from mslib_paper_tables import dedup, load  # noqa: E402

PATTERNS = {
    "MSLIB1": ["results/mslib1_base_strat.jsonl", "results/mslib1_cmp_strat.jsonl"],
    "MSLIB2": ["results/mslib2_base_strat.jsonl", "results/mslib2_cmp_strat.jsonl"],
    "MSLIB3": ["results/mslib3_base_strat.jsonl", "results/mslib3_cmp_strat.jsonl"],
    "MSLIB4": ["results/mslib4_full_s*.jsonl", "results/mslib4_cmp_s*.jsonl"],
    "MSLIB5": ["results/mslib5_base.jsonl", "results/mslib5_cmp.jsonl"],
}


def main_names(sub: str) -> tuple[set[str], dict[str, int]]:
    """与主实验一致：先按 (inst, model) 去重，再要求两个模型都有可行解。"""
    best: dict[str, dict] = {}
    for r in dedup(load(PATTERNS[sub])):
        best.setdefault(r["inst"], {})[r.get("model", "base")] = r
    common = {n for n, d in best.items()
              if d.get("base", {}).get("mk") is not None
              and d.get("compact", {}).get("mk") is not None}
    r_of = {n: int(best[n]["base"].get("r") or 0) for n in common}
    return common, r_of


def sample_m4(common: set[str], r_of: dict[str, int], per_bucket: int = 250) -> list[str]:
    """按资源数分桶（<=16 / <=40 / <=80 / >80），每桶等距取 per_bucket 个。"""
    cuts = (16, 40, 80)

    def key(r: int) -> int:
        for i, c in enumerate(cuts):
            if r <= c:
                return i
        return len(cuts)

    buckets: dict[int, list[str]] = {}
    for name in sorted(common):
        buckets.setdefault(key(r_of.get(name, 0)), []).append(name)
    picked = []
    for k in sorted(buckets):
        g = buckets[k]
        if len(g) <= per_bucket:
            picked.extend(g)
        else:
            step = len(g) / per_bucket
            picked.extend(sorted({g[int(i * step)] for i in range(per_bucket)}))
    return sorted(picked)


def build_samples() -> dict[str, list[str]]:
    samples = {}
    for sub in ("MSLIB1", "MSLIB2", "MSLIB3"):
        common, _ = main_names(sub)
        samples[sub] = sorted(common)
    common, r_of = main_names("MSLIB4")
    samples["MSLIB4"] = sample_m4(common, r_of)
    samples["MSLIB5"] = sorted(main_names("MSLIB5")[0])
    return samples


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budgets", default=",".join(str(b) for b in BUDGETS))
    ap.add_argument("--subsets", default=",".join(SUBSETS))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    names_dir = OUT / "names"
    names_dir.mkdir(exist_ok=True)

    samples = build_samples()
    subset_filter = [x.strip() for x in args.subsets.split(",") if x.strip()]
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]

    tasks = []
    print("算例集：", flush=True)
    for sub in subset_filter:
        names = samples.get(sub) or []
        if not names:
            raise SystemExit(f"{sub} 没有可用算例")
        nf = names_dir / f"{sub}.txt"
        nf.write_text("\n".join(names) + "\n", encoding="utf-8")
        print(f"  {sub}: {len(names)}", flush=True)
        for model in MODELS:
            for budget in budgets:
                chunk = max(5, int(2400 / budget))
                shards = math.ceil(len(names) / chunk)
                for k in range(shards):
                    out = OUT / f"{sub}_{model}_t{budget}_s{k}.jsonl"
                    log = OUT / "logs" / f"{sub}_{model}_t{budget}_s{k}.log"
                    tasks.append({
                        "sub": sub, "model": model, "budget": budget, "shard": k,
                        "shards": shards, "out": out, "log": log,
                        "cost": (len(names) / shards) * budget,
                    })

    tasks.sort(key=lambda t: -t["cost"])
    print(f"共 {len(tasks)} 个任务，{args.workers} 并发，"
          f"预计 CPU 时间 {sum(t['cost'] for t in tasks) / 3600:.1f} 小时", flush=True)
    if args.dry_run:
        for t in tasks[:10]:
            print(t, flush=True)
        return

    t0 = time.perf_counter()
    done = 0
    failed = []

    def run(t: dict) -> tuple[dict, float]:
        cmd = [
            PY, str(ROOT / "scripts" / "mslib_scan.py"),
            "--dir", f"data/mslib/v2_2/{t['sub']}",
            "--names-file", str(names_dir / f"{t['sub']}.txt"),
            "--time", str(t["budget"]), "--workers", "2",
            "--bks", "data/mslib/mslib_all_bks.csv",
            "--model", t["model"],
            "--shard", str(t["shard"]), "--shards", str(t["shards"]),
            "--out", str(t["out"]), "--resume",
        ]
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        s = time.perf_counter()
        with t["log"].open("a", encoding="utf-8") as fh:
            p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        return t, (time.perf_counter() - s) if p.returncode == 0 else -1.0

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run, t) for t in tasks]
        for f in as_completed(futs):
            t, sec = f.result()
            done += 1
            if sec < 0:
                failed.append(t)
                state = "FAIL"
            else:
                state = f"{sec/60:5.1f}min"
            print(f"[{done:3d}/{len(tasks)}] {t['sub']} {t['model']:7s} "
                  f"t={t['budget']:2d}s shard={t['shard']}/{t['shards']} {state}"
                  f"  累计 {(time.perf_counter()-t0)/3600:.2f}h", flush=True)

    print(f"\n完成，用时 {(time.perf_counter()-t0)/3600:.2f} 小时，失败 {len(failed)} 个", flush=True)
    for t in failed:
        print("  FAILED:", t["out"].name, flush=True)


if __name__ == "__main__":
    main()
