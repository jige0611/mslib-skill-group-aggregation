"""MSLIB `.msrcp` 批量认证/改进扫描。

用法示例：
    python scripts/mslib_scan.py --dir data/mslib/MSLIB4 --time 10 --workers 2 \
        --out results/mslib4_s0.jsonl

每个算例一行 JSON（增量写盘，中断可续跑）：--resume 会跳过已完成的算例。
若给出 --bks（csv: instance,makespan），额外记录与 BKS 的差值；
--improve 打开"只找严格更优解"的改进模式（bounded search）。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msrcpsp.mslib import (
    check_schedule, group_resources, parse_msrcp, solve_msrcp, solve_msrcp_compact,
)


def load_bks(path: str) -> dict:
    """读取 BKS 表 → {instance: {'makespan': int, 'lb': int|None}}。"""
    if not path:
        return {}
    p = Path(path)
    out = {}
    if p.suffix.lower() in (".csv", ".txt"):
        with p.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                key = next(k for k in row if k and "inst" in k.lower())
                val = next(k for k in row if k and ("bks" in k.lower() or "makespan" in k.lower()))
                name = Path(str(row[key]).strip()).stem
                try:
                    mk = int(float(str(row[val]).replace(",", ".")))
                except (TypeError, ValueError):
                    continue
                lb = None
                for k in row:
                    if k and k.strip().lower() == "lb":
                        try:
                            lb = int(float(str(row[k])))
                        except (TypeError, ValueError):
                            lb = None
                        break
                out[name] = {"makespan": mk, "lb": lb}
                for k in row:
                    if k and k.strip().lower() in ("n_res", "r"):
                        try:
                            out[name]["r"] = int(float(str(row[k])))
                        except (TypeError, ValueError):
                            pass
                        break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pattern", default="*.msrcp")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--time", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bks", default="")
    ap.add_argument("--improve", action="store_true")
    ap.add_argument("--use-lb", action="store_true", help="把表中的 LB 作为模型下界（mk >= LB）")
    ap.add_argument("--mem", type=int, default=0, help="每个算例的 CP-SAT 内存上限（MB），0 表示不限")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-cut", action="store_true", help="关闭负载割/能量割（消融）")
    ap.add_argument("--no-unit", action="store_true",
                    help="紧凑模型关闭单位展开（消融）：p_{ig} 直接用整数需求")
    ap.add_argument("--model", default="base", choices=["base", "compact"],
                    help="base=逐资源指派模型；compact=技能组聚合紧凑模型")
    ap.add_argument("--sym", action="store_true",
                    help="base 模型加入组内前缀对称性破除（结果 model 记为 base_sym）")
    ap.add_argument("--names", default="", help="逗号分隔的算例名（不含扩展名），给定时只跑这些")
    ap.add_argument("--names-file", default="",
                    help="算例名清单文件（每行一个），用于与主实验严格配对")
    ap.add_argument("--strat", type=int, default=0,
                    help="分层抽样：每个资源桶取 N 个（需 --bks 提供资源数）")
    ap.add_argument("--strat-buckets", default="16,40,80", help="资源桶上界，如 16,40,80")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    files = sorted(Path(args.dir).rglob(args.pattern))
    bks = load_bks(args.bks)
    if args.strat:
        cuts = [int(x) for x in args.strat_buckets.split(",") if x.strip()]

        def rkey(x):
            if not x:
                return -1
            for i, c in enumerate(cuts):
                if x <= c:
                    return i
            return len(cuts)

        groups = {}
        for f in files:
            groups.setdefault(rkey((bks.get(f.stem) or {}).get("r")), []).append(f)
        picked = []
        for k in sorted(groups):
            g = groups[k]
            if len(g) <= args.strat:
                picked.extend(g)
            else:
                step = len(g) / args.strat
                picked.extend(g[int(i * step)] for i in range(args.strat))
        files = sorted(picked)
        print("分层抽样：" + "  ".join(f"桶{k}={len(groups[k])}取{min(len(groups[k]), args.strat)}"
                                    for k in sorted(groups)), flush=True)
    if args.names:
        want = {x.strip() for x in args.names.split(",") if x.strip()}
        files = [f for f in files if f.stem in want]
    if args.names_file:
        want = {ln.strip() for ln in Path(args.names_file).read_text(encoding="utf-8").splitlines()
                if ln.strip()}
        files = [f for f in files if f.stem in want]
    if args.limit:
        files = files[: args.limit]
    files = [f for i, f in enumerate(files) if i % args.shards == args.shard]
    out = Path(args.out) if args.out else Path("results") / f"mslib_{Path(args.dir).name}_s{args.shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if args.resume and out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["inst"])
            except Exception:
                pass
    files = [f for f in files if f.stem not in done]

    print(f"待处理 {len(files)} 个算例（BKS 表 {len(bks)} 条）→ {out}", flush=True)
    stats = {"n": 0, "opt": 0, "lb_close": 0, "better": 0, "equal": 0, "worse": 0,
             "infeasible": 0, "infeas_check": 0}
    t_start = time.perf_counter()

    with out.open("a", encoding="utf-8") as fh:
        for f in files:
            inst = parse_msrcp(f)
            info = bks.get(inst.name) or {}
            prior = info.get("makespan")
            lb = info.get("lb")
            if args.model == "compact":
                r = solve_msrcp_compact(
                    inst, time_limit=args.time, workers=args.workers, random_seed=args.seed,
                    prior_makespan=(prior if (args.improve and prior) else None),
                    lower_bound=(lb if args.use_lb else None),
                    max_memory_mb=args.mem,
                    energy_cuts=not args.no_cut,
                    unit_expand=not args.no_unit,
                )
            else:
                r = solve_msrcp(
                    inst, time_limit=args.time, workers=args.workers, random_seed=args.seed,
                    load_cuts=not args.no_cut,
                    prior_makespan=(prior if (args.improve and prior) else None),
                    lower_bound=(lb if args.use_lb else None),
                    max_memory_mb=args.mem,
                    symmetry_break=args.sym,
                )
            err = check_schedule(inst, r) if r.makespan is not None else None
            closed_by_lb = bool(lb and r.makespan is not None and r.makespan == lb)
            model_label = "base_sym" if (args.model == "base" and args.sym) else args.model
            row = {
                "inst": inst.name, "n": inst.n_tasks, "r": inst.n_resources, "s": inst.n_skills,
                "ng": len(group_resources(inst)), "model": model_label,
                "status": r.status, "mk": r.makespan, "bound": r.bound, "sec": round(r.elapsed, 3),
                "bks": prior, "lb": lb, "lb_closed": closed_by_lb, "check": err,
            }
            if prior and r.makespan is not None:
                row["vs_bks"] = 100.0 * (r.makespan - prior) / prior
            stats["n"] += 1
            if r.status == "OPTIMAL" or closed_by_lb:
                stats["opt"] += 1
            if closed_by_lb:
                stats["lb_close"] += 1
            if err:
                stats["infeas_check"] += 1
            if r.makespan is None:
                stats["infeasible"] += 1
            elif prior:
                if r.makespan < prior:
                    stats["better"] += 1
                elif r.makespan == prior:
                    stats["equal"] += 1
                else:
                    stats["worse"] += 1
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            flag = "OPT" if r.status == "OPTIMAL" else ("LB!" if closed_by_lb else r.status[:5])
            extra = "" if prior is None or r.makespan is None else f" bks {prior} ({row['vs_bks']:+.2f}%)"
            print(f"{inst.name:>28s} n={inst.n_tasks:3d} r={inst.n_resources:3d} {flag:>5s} "
                  f"mk={r.makespan} {r.elapsed:6.2f}s{extra}"
                  + (" !!CHECK" if err else ""), flush=True)

    dt = time.perf_counter() - t_start
    print(f"\n完成 {stats['n']} 个，用时 {dt/60:.1f} 分钟")
    print(f"证明最优 {stats['opt']}（其中下界闭合 {stats['lb_close']}）"
          f"  校验失败 {stats['infeas_check']}  无可行解 {stats['infeasible']}")
    if bks:
        print(f"相对 BKS：更优 {stats['better']}  持平 {stats['equal']}  更差 {stats['worse']}")
    print(f"已写入 {out}")


if __name__ == "__main__":
    main()
