"""对比原 CP-SAT 模型与技能组聚合紧凑模型。

用法：
    python scripts/mslib_compare.py --dir data/mslib/MSLIB4 --names Set4_1219,Set4_1237 \
        --time 60 --workers 2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msrcpsp.mslib import (
    check_schedule, group_resources, parse_msrcp, solve_msrcp, solve_msrcp_compact,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--names", default="", help="逗号分隔的算例名（不含扩展名）；空则全目录")
    ap.add_argument("--time", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bks", default="data/mslib/mslib_all_bks.csv")
    ap.add_argument("--only", default="both", choices=["both", "compact", "base", "cvar"],
                    help="both=基线+紧凑(展开)；cvar=紧凑但用变量需求 cumulative")
    args = ap.parse_args()

    import csv

    bks = {}
    if Path(args.bks).exists():
        with open(args.bks, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    bks[Path(str(row["instance"])).stem] = int(float(row["makespan"]))
                except (KeyError, TypeError, ValueError):
                    pass

    names = [x.strip() for x in args.names.split(",") if x.strip()]
    files = sorted(Path(args.dir).rglob("*.msrcp"))
    if names:
        files = [f for f in files if f.stem in names]

    print(f"{'instance':>22s} {'n':>4s} {'r':>4s} {'|G|':>4s} {'bks':>5s} "
          f"{'base':>7s} {'cmpct':>7s} {'base_gap':>9s} {'cmp_gap':>9s} {'base_t':>7s} {'cmp_t':>7s}")
    for f in files:
        inst = parse_msrcp(f)
        groups = group_resources(inst)
        ref = bks.get(inst.name)

        def rel(mk):
            return "-" if (mk is None or not ref) else f"{100.0 * (mk - ref) / ref:+.2f}%"

        base_mk = base_sec = base_err = None
        cmp_mk = cmp_sec = cmp_err = None
        if args.only in ("both", "base"):
            rb = solve_msrcp(inst, time_limit=args.time, workers=args.workers)
            base_mk, base_sec, base_err = rb.makespan, rb.elapsed, check_schedule(inst, rb)
        if args.only in ("both", "compact", "cvar"):
            rc = solve_msrcp_compact(
                inst, time_limit=args.time, workers=args.workers,
                unit_expand=(args.only != "cvar"),
            )
            cmp_mk, cmp_sec, cmp_err = rc.makespan, rc.elapsed, check_schedule(inst, rc)

        row = [
            f"{inst.name:>22s}", f"{inst.n_tasks:4d}", f"{inst.n_resources:4d}",
            f"{len(groups):4d}", f"{ref if ref else '-':>5}",
            f"{base_mk if base_mk is not None else '-':>7}",
            f"{cmp_mk if cmp_mk is not None else '-':>7}",
            f"{rel(base_mk):>9s}", f"{rel(cmp_mk):>9s}",
            f"{base_sec if base_sec is not None else 0:7.2f}",
            f"{cmp_sec if cmp_sec is not None else 0:7.2f}",
        ]
        if base_mk is not None and cmp_mk is not None:
            row.append(f"  Δ={100.0 * (cmp_mk - base_mk) / base_mk:+.2f}%")
        if base_err:
            row.append(f" !!BASE:{base_err}")
        if cmp_err:
            row.append(f" !!CMP:{cmp_err}")
        print(" ".join(row), flush=True)


if __name__ == "__main__":
    main()
