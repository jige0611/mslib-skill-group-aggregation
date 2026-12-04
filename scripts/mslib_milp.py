"""MSLIB 的聚合时间索引 MILP 基线（HiGHS）。

与 CP-SAT 的紧凑模型使用同一组技能组，但把 cumulative 约束展开到离散时间：
对每个组 g、时刻 tau 引入 y[t,g,tau]（任务 t 在 tau 时占用组 g 的人数），
用 big-M 把 y 与开工选择 x[t,sigma] 线性连接。模型精确，但规模随
活动数 x 组数 x 时域增长，因此只用于小工作力算例的基线比较。

用法：
    python scripts/mslib_milp.py --dir data/mslib/v2_2/MSLIB4 \
        --names-file results/budget/names/MSLIB4.txt --limit 50 \
        --time 10 --workers 2 --bks data/mslib/mslib4_bks.csv \
        --out results/mslib4_milp.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msrcpsp.mslib import (
    MslibResult, check_schedule, group_resources, parse_msrcp,
)

def _highspy():
    try:
        import highspy
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("需要先安装 highspy：python -m pip install highspy") from exc
    return highspy


def load_bks(path: str) -> dict:
    out = {}
    if not path:
        return out
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = Path(str(row["instance"]).strip()).stem
            try:
                mk = int(float(str(row["makespan"]).replace(",", ".")))
            except (TypeError, ValueError):
                continue
            lb = row.get("lb")
            try:
                lb = int(float(lb)) if lb not in (None, "") else None
            except (TypeError, ValueError):
                lb = None
            out[name] = {"makespan": mk, "lb": lb}
    return out


class _Rows:
    """COO 形式累积约束，最后一次性 addRows，避免逐行 Python 调用。"""

    def __init__(self) -> None:
        self.lo: list[float] = []
        self.hi: list[float] = []
        self.starts: list[int] = [0]
        self.idx: list[int] = []
        self.val: list[float] = []

    def add(self, lo: float, hi: float, terms) -> None:
        self.lo.append(lo)
        self.hi.append(hi)
        for i, v in terms:
            self.idx.append(int(i))
            self.val.append(float(v))
        self.starts.append(len(self.idx))


def build_milp(inst, lower_bound=None, upper_bound=None, feasibility=False):
    groups = group_resources(inst)
    g_skills = [set(key) for key, _ in groups]
    G = len(groups)
    tasks = list(inst.duration)
    dur = inst.duration
    horizon = int(sum(dur.values()))
    # 给定上界时把时域截到上界：任何 C<=ub 的排程都不可能在上界之后开工。
    H = int(upper_bound) if upper_bound is not None else horizon

    lb: list[float] = []
    ub: list[float] = []
    cost: list[float] = []
    integ: list[int] = []
    names: list[str] = []

    def new_var(name, lo, hi, integer=True, obj=0.0):
        i = len(lb)
        lb.append(float(lo)); ub.append(float(hi)); cost.append(float(obj))
        integ.append(1 if integer else 0); names.append(name)
        return i

    # 前驱/后继上的最早/最晚开工窗口：给定上界时显著收紧时域模型。
    indeg = {t: 0 for t in tasks}
    for t, vs in inst.successors.items():
        for v in vs:
            indeg[v] += 1
    stack = [t for t in tasks if indeg[t] == 0]
    topo = []
    while stack:
        u = stack.pop()
        topo.append(u)
        for v in inst.successors[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    early = {t: 0 for t in tasks}
    for t in topo:
        for v in inst.successors[t]:
            early[v] = max(early[v], early[t] + dur[t])
    tail = {t: 0 for t in tasks}
    for t in reversed(topo):
        tail[t] = max((dur[v] + tail[v] for v in inst.successors[t]), default=0)
    deadline = H if upper_bound is not None else horizon
    latest = {t: deadline - dur[t] - tail[t] for t in tasks}

    # x[t, sigma]
    x = {}
    for t in tasks:
        d = dur[t]
        lo = max(0, early[t])
        hi = min(H - d, latest[t])
        for sig in range(lo, hi + 1):
            x[(t, sig)] = new_var(f"x{t}_{sig}", 0, 1)
    # z[t, j, g]
    z = {}
    for t, need in inst.demand.items():
        for j, c in need.items():
            for g in range(G):
                if j in g_skills[g]:
                    z[(t, j, g)] = new_var(f"z{t}_{j}_{g}", 0, c)
    # p[t, g]
    p = {}
    for t, need in inst.demand.items():
        total = sum(need.values())
        for g in range(G):
            if any((t, j, g) in z for j in need):
                p[(t, g)] = new_var(f"p{t}_{g}", 0, min(len(groups[g][1]), total))
    # y[t, g, tau]：只需覆盖窗口 [early, latest+dur-1]
    y = {}
    for t, need in inst.demand.items():
        for g in range(G):
            if (t, g) not in p:
                continue
            for tau in range(max(0, early[t]), min(H, latest[t] + dur[t])):
                y[(t, g, tau)] = new_var(f"y{t}_{g}_{tau}", 0, len(groups[g][1]))
    C = new_var("C", 0, H, obj=0.0 if feasibility else 1.0)

    rows = _Rows()

    # 每个任务恰好一个开工时刻
    for t in tasks:
        rows.add(1.0, 1.0, [(x[(t, s)], 1.0) for s in sorted(
            sig for (tt, sig) in x if tt == t)])
    # 前驱
    for t, vs in inst.successors.items():
        for v in vs:
            terms = [(x[(v, s)], float(s)) for s in sorted(sig for (tt, sig) in x if tt == v)]
            terms += [(x[(t, s)], -float(s)) for s in sorted(sig for (tt, sig) in x if tt == t)]
            rows.add(float(dur[t]), np.inf, terms)
    # 技能需求
    for t, need in inst.demand.items():
        for j, c in need.items():
            rows.add(float(c), float(c), [(z[(t, j, g)], 1.0)
                                          for g in range(G) if (t, j, g) in z])
    # p = sum_j z
    for (t, g), pv in p.items():
        terms = [(pv, 1.0)] + [(z[(t, j, g)], -1.0) for j in inst.demand[t] if (t, j, g) in z]
        rows.add(0.0, 0.0, terms)
    # y 与 p、开工的线性连接
    for (t, g, tau), yv in y.items():
        pv = p[(t, g)]
        cap = len(groups[g][1])
        d = dur[t]
        smin = max(0, tau - d + 1)
        smax = min(tau, H - d)
        win = [(x[(t, s)], 1.0) for s in range(smin, smax + 1) if (t, s) in x]
        # y <= p
        rows.add(-np.inf, 0.0, [(yv, 1.0), (pv, -1.0)])
        # y <= cap * sum x
        rows.add(-np.inf, 0.0, [(yv, 1.0)] + [(i, -float(cap)) for i, _ in win])
        # y >= p - cap + cap * sum x
        rows.add(-float(cap), np.inf, [(yv, 1.0), (pv, -1.0)] + [(i, -float(cap)) for i, _ in win])
    # 组容量
    for g in range(G):
        cap = len(groups[g][1])
        for tau in range(H):
            terms = [(y[(t, g, tau)], 1.0) for t in tasks if (t, g, tau) in y]
            if terms:
                rows.add(-np.inf, float(cap), terms)
    # makespan
    for t in tasks:
        terms = [(C, 1.0)] + [(x[(t, s)], -float(s + dur[t]))
                              for s in sorted(sig for (tt, sig) in x if tt == t)]
        rows.add(0.0, np.inf, terms)
    # 能量割：每组的总工时不超过 容量 × 完工时间；技能池同理。
    for g in range(G):
        cap = len(groups[g][1])
        rows.add(-np.inf, 0.0,
                 [(p[(t, g)], -float(dur[t])) for t in tasks if (t, g) in p]
                 + [(C, float(cap))])
    for j in sorted({j for need in inst.demand.values() for j in need}):
        pool = sum(1 for w in inst.masters if j in inst.masters[w])
        work_terms = [(z[(t, j, g)], -float(dur[t]))
                      for t, need in inst.demand.items() if j in need
                      for g in range(G) if (t, j, g) in z]
        if work_terms and pool:
            rows.add(-np.inf, 0.0, work_terms + [(C, float(pool))])
    if lower_bound:
        rows.add(float(lower_bound), np.inf, [(C, 1.0)])
    if upper_bound is not None:
        rows.add(-np.inf, float(upper_bound), [(C, 1.0)])

    return {"groups": groups, "tasks": tasks, "dur": dur, "H": H,
            "lb": lb, "ub": ub, "cost": cost, "integ": integ, "names": names,
            "rows": rows, "x": x, "z": z, "p": p, "y": y, "C": C}


def _reconstruct(inst, d, vals, status, bound, elapsed):
    groups, tasks, dur, H = d["groups"], d["tasks"], d["dur"], d["H"]
    x, z, p, C = d["x"], d["z"], d["p"], d["C"]
    mk = int(round(vals[C]))
    start = {}
    for t in tasks:
        start[t] = None
        for s in sorted(sig for (tt, sig) in x if tt == t):
            if vals[x[(t, s)]] > 0.5:
                start[t] = s
                break
        if start[t] is None:
            raise RuntimeError(f"{inst.name}: 无法从 MILP 解还原任务 {t} 的开工时刻")
    z_val = {k: int(round(vals[v])) for k, v in z.items()}
    p_val = {k: int(round(vals[v])) for k, v in p.items()}
    free_until = {g: {w: 0 for w in members} for g, (_, members) in enumerate(groups)}
    assign = {}
    for t in sorted(tasks, key=lambda z_: (start[z_], z_)):
        for g, (_, members) in enumerate(groups):
            k = p_val.get((t, g), 0)
            if not k:
                continue
            roles = []
            for j in inst.demand[t]:
                roles.extend([j] * z_val.get((t, j, g), 0))
            avail = sorted((w for w in members if free_until[g][w] <= start[t]),
                           key=lambda w: (free_until[g][w], w))
            if len(avail) < k or len(roles) != k:
                raise RuntimeError(f"{inst.name}: MILP 解还原失败 t={t} g={g}")
            for w, j in zip(avail, roles):
                assign.setdefault(t, []).append((j, w))
                free_until[g][w] = start[t] + dur[t]
    res = MslibResult(name=inst.name, status=status, makespan=mk, bound=bound,
                      elapsed=elapsed, start=start, assign=assign, n_workers_used=0)
    if res.makespan != max(start[t] + dur[t] for t in tasks):
        raise RuntimeError(f"{inst.name}: MILP makespan 与开工时间不一致")
    return res


def solve_milp(inst, time_limit=10.0, workers=2, lower_bound=None, upper_bound=None,
               feasibility=False):
    mb = build_milp(inst, lower_bound, upper_bound, feasibility)
    groups, tasks, dur, H = mb["groups"], mb["tasks"], mb["dur"], mb["H"]
    lb, ub, cost, integ = mb["lb"], mb["ub"], mb["cost"], mb["integ"]
    rows, x, z, p, y, C = mb["rows"], mb["x"], mb["z"], mb["p"], mb["y"], mb["C"]

    highspy = _highspy()
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("threads", int(workers))
    h.setOptionValue("mip_rel_gap", 0.0)
    h.addVars(len(lb), np.array(lb), np.array(ub))
    h.changeColsCost(len(lb), np.arange(len(lb), dtype=np.int32), np.array(cost))
    h.changeColsIntegrality(len(lb), np.arange(len(lb), dtype=np.int32),
                            np.array(integ, dtype=np.uint8))
    h.addRows(len(rows.lo), np.array(rows.lo), np.array(rows.hi), len(rows.idx),
              np.array(rows.starts, dtype=np.int32), np.array(rows.idx, dtype=np.int32),
              np.array(rows.val))
    h.changeObjectiveSense(highspy.ObjSense.kMinimize)
    t0 = time.perf_counter()
    h.run()
    elapsed = time.perf_counter() - t0
    status = h.modelStatusToString(h.getModelStatus())
    info = h.getInfo()
    sol = h.getSolution()
    vals = list(sol.col_value)

    if status == "Optimal":
        return _reconstruct(inst, mb, vals, "OPTIMAL",
                            float(info.mip_dual_bound), elapsed)
    if status in ("Infeasible", "Unbounded", "Unbounded or infeasible"):
        return MslibResult(name=inst.name, status="INFEASIBLE", makespan=None,
                           bound=None, elapsed=elapsed)
    # 时间上限但已有可行解
    if sol.col_value and any(vals[x[k]] > 0.5 for k in x):
        return _reconstruct(inst, mb, vals, "FEASIBLE",
                            float(info.mip_dual_bound), elapsed)
    return MslibResult(name=inst.name, status="UNKNOWN", makespan=None, bound=None,
                       elapsed=elapsed)


def solve_milp_scip(inst, time_limit=10.0, workers=2, lower_bound=None, upper_bound=None):
    """同一 MILP 的 SCIP 后端（开源，作为第二个独立 MILP 求解器）。"""
    try:
        from pyscipopt import Model, quicksum
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("需要先安装 pyscipopt：python -m pip install pyscipopt") from exc

    mb = build_milp(inst, lower_bound, upper_bound)
    lb, ub, cost, integ = mb["lb"], mb["ub"], mb["cost"], mb["integ"]
    names, rows = mb["names"], mb["rows"]
    m = Model()
    m.hideOutput()
    try:
        m.setParam("limits/time", float(time_limit))
        m.setParam("limits/gap", 0.0)
        m.setParam("parallel/maxnthreads", int(workers))
    except Exception:
        pass
    vs = [m.addVar(name=names[i], lb=float(lb[i]), ub=float(ub[i]),
                   vtype="I" if integ[i] else "C", obj=float(cost[i]))
          for i in range(len(lb))]
    for r in range(len(rows.lo)):
        a, b = rows.starts[r], rows.starts[r + 1]
        expr = quicksum(vs[rows.idx[k]] * float(rows.val[k]) for k in range(a, b))
        lo, hi = rows.lo[r], rows.hi[r]
        if lo == hi:
            m.addCons(expr == float(lo))
        else:
            if np.isfinite(lo):
                m.addCons(expr >= float(lo))
            if np.isfinite(hi):
                m.addCons(expr <= float(hi))
    m.setMinimize()
    t0 = time.perf_counter()
    m.optimize()
    elapsed = time.perf_counter() - t0
    st = m.getStatus()
    if m.getNSols() == 0:
        status = "INFEASIBLE" if st == "infeasible" else "UNKNOWN"
        return MslibResult(name=inst.name, status=status, makespan=None, bound=None,
                           elapsed=elapsed)
    vals = [m.getVal(v) for v in vs]
    bound = float(m.getDualbound())
    status = "OPTIMAL" if st == "optimal" else "FEASIBLE"
    return _reconstruct(inst, mb, vals, status, bound, elapsed)


def solve_milp_gurobi(inst, time_limit=10.0, workers=2, lower_bound=None, upper_bound=None):
    """同一 MILP 的 Gurobi 后端；受限许可证可能拒绝该规模。"""
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("需要先安装 gurobipy：python -m pip install gurobipy") from exc

    mb = build_milp(inst, lower_bound, upper_bound)
    lb, ub, cost, integ = mb["lb"], mb["ub"], mb["cost"], mb["integ"]
    names, rows = mb["names"], mb["rows"]
    m = gp.Model("mslib")
    m.Params.OutputFlag = 0
    m.Params.TimeLimit = float(time_limit)
    m.Params.Threads = int(workers)
    m.Params.MIPGap = 0.0
    vs = m.addVars(len(lb), lb=lb, ub=ub, obj=cost,
                   vtype=[GRB.INTEGER if x else GRB.CONTINUOUS for x in integ],
                   name=names)
    for r in range(len(rows.lo)):
        a, b = rows.starts[r], rows.starts[r + 1]
        expr = gp.quicksum(vs[rows.idx[k]] * float(rows.val[k]) for k in range(a, b))
        lo, hi = rows.lo[r], rows.hi[r]
        if lo == hi:
            m.addConstr(expr == float(lo))
        else:
            if np.isfinite(lo):
                m.addConstr(expr >= float(lo))
            if np.isfinite(hi):
                m.addConstr(expr <= float(hi))
    m.ModelSense = GRB.MINIMIZE
    t0 = time.perf_counter()
    m.optimize()
    elapsed = time.perf_counter() - t0
    if m.SolCount == 0:
        status = "INFEASIBLE" if m.Status == GRB.INFEASIBLE else "UNKNOWN"
        return MslibResult(name=inst.name, status=status, makespan=None, bound=None,
                           elapsed=elapsed)
    vals = [v.X for v in vs]
    bound = float(m.ObjBound)
    status = "OPTIMAL" if m.Status == GRB.OPTIMAL else "FEASIBLE"
    return _reconstruct(inst, mb, vals, status, bound, elapsed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--names-file", default="")
    ap.add_argument("--names", default="", help="逗号分隔的算例名")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--time", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--bks", default="")
    ap.add_argument("--out", default="results/mslib4_milp.jsonl")
    ap.add_argument("--solver", choices=["highs", "scip", "gurobi"], default="highs")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    files = sorted(Path(args.dir).rglob("*.msrcp"))
    if args.names:
        want = {x.strip() for x in args.names.split(",") if x.strip()}
        files = [f for f in files if f.stem in want]
    if args.names_file:
        want = {ln.strip() for ln in Path(args.names_file).read_text(encoding="utf-8").splitlines()
                if ln.strip()}
        files = [f for f in files if f.stem in want]
    if args.shards > 1:
        files = [f for k, f in enumerate(files) if k % args.shards == args.shard]
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit("没有匹配的算例")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume and out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["inst"])
            except Exception:
                pass
    files = [f for f in files if f.stem not in done]
    bks = load_bks(args.bks)
    print(f"待处理 {len(files)} 个算例 → {out}", flush=True)

    with out.open("a", encoding="utf-8") as fh:
        for f in files:
            inst = parse_msrcp(f)
            info = bks.get(inst.name) or {}
            t0 = time.perf_counter()
            fn = {"highs": solve_milp, "scip": solve_milp_scip,
                  "gurobi": solve_milp_gurobi}[args.solver]
            try:
                r = fn(inst, args.time, args.workers, info.get("lb") or None)
            except Exception as exc:
                r = MslibResult(name=inst.name, status="ERROR", makespan=None,
                                bound=None, elapsed=time.perf_counter() - t0)
                print(f"  !! {inst.name}: {exc}", flush=True)
            err = check_schedule(inst, r) if r.makespan is not None and r.assign else None
            prior = info.get("makespan")
            closed = bool(info.get("lb") and r.makespan is not None and r.makespan == info["lb"])
            row = {"inst": inst.name, "n": inst.n_tasks, "r": inst.n_resources,
                   "s": inst.n_skills, "ng": len(group_resources(inst)), "model": "milp",
                   "solver": args.solver,
                   "status": r.status, "mk": r.makespan, "bound": r.bound,
                   "sec": round(r.elapsed, 3), "bks": prior, "lb": info.get("lb"),
                   "lb_closed": closed, "check": err}
            if prior and r.makespan is not None:
                row["vs_bks"] = 100.0 * (r.makespan - prior) / prior
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{inst.name:>28s} r={inst.n_resources:3d} {r.status[:8]:>8s} "
                  f"mk={r.makespan} {r.elapsed:6.2f}s", flush=True)

    print("完成 →", out)


if __name__ == "__main__":
    main()
