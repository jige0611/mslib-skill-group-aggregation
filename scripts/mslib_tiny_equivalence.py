"""微算例等价性审计：逐资源模型 / 聚合模型 / 独立时间索引编码 / 穷举。

目的：把 Theorem 1（技能组聚合的精确性）从“大规模抽样一致”加强为“微算例上
三种独立编码与穷举枚举的最优值完全一致”。

用法（仓库根）：
    python scripts/mslib_tiny_equivalence.py --n 1000 --brute 100
输出：
    results/tiny_equivalence.jsonl   每个算例一行
    results/tiny_equivalence_summary.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ortools.sat.python import cp_model  # noqa: E402

from msrcpsp.mslib import (  # noqa: E402
    MslibInstance, check_schedule, solve_msrcp, solve_msrcp_compact,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tiny_equivalence.jsonl"
SUMMARY = ROOT / "results" / "tiny_equivalence_summary.json"


def _matching_ok(masters: dict[int, list[int]], roles: list[tuple[int, int]]) -> bool:
    """角色（任务, 技能）能否一一分配给合格工人。"""
    adj = [[w for w in masters if j in masters[w]] for _, j in roles]
    match: dict[int, int] = {}

    def aug(ri: int, seen: set[int]) -> bool:
        for w in adj[ri]:
            if w in seen:
                continue
            seen.add(w)
            if w not in match or aug(match[w], seen):
                match[w] = ri
                return True
        return False

    return all(aug(ri, set()) for ri in range(len(roles)))


def random_instance(rng: random.Random, idx: int, n: int, R: int, S: int) -> MslibInstance:
    """生成一个保证可行性（串行排程总可行）的小算例。"""
    # 每个工人至少会一门技能，且每门技能至少有一个工人
    masters = {}
    for w in range(1, R + 1):
        skills = [j for j in range(1, S + 1) if rng.random() < 0.6]
        if not skills:
            skills = [rng.randint(1, S)]
        masters[w] = sorted(set(skills))
    for j in range(1, S + 1):
        if not any(j in sk for sk in masters.values()):
            w = rng.randint(1, R)
            masters[w] = sorted(set(masters[w]) | {j})

    pools = {j: [w for w, sk in masters.items() if j in sk] for j in range(1, S + 1)}
    duration, demand, successors = {}, {}, {}
    for t in range(1, n + 1):
        duration[t] = rng.randint(1, 3)
        # 选 1~2 门技能，每门 1 人（必要时 2 人）
        k = 1 if S == 1 else rng.choice([1, 1, 2])
        skills = rng.sample(range(1, S + 1), k)
        need = {}
        for j in skills:
            pool = len(pools[j])
            need[j] = 2 if pool >= 2 and rng.random() < 0.2 else 1
        # 同一个工人不能同时填两个角色：若该任务的技能组合无法匹配，退回单技能
        roles = [(t, j) for j, c in need.items() for _ in range(c)]
        if not _matching_ok(masters, roles):
            j = skills[0]
            need = {j: 1}
        demand[t] = need
        successors[t] = []

    # 随机拓扑序 + 稀疏前驱，保证无环
    order = list(range(1, n + 1))
    rng.shuffle(order)
    for a in range(n):
        for b in range(a + 1, n):
            if rng.random() < 0.18:
                successors[order[a]].append(order[b])
    # 至少一条链，避免所有任务并行
    for a in range(n - 1):
        if not successors[order[a]]:
            successors[order[a]].append(order[a + 1])

    inst = MslibInstance(
        name=f"TINY_{idx:05d}", n_tasks=n, n_resources=R, n_skills=S,
        duration=duration, demand=demand, successors=successors, masters=masters,
    )
    inst.validate()
    return inst


def solve_time_indexed(inst: MslibInstance, time_limit: float = 5.0,
                       workers: int = 2) -> tuple[str, int | None]:
    """独立编码：逐工人、逐开工时刻的 0/1 变量，不共用区间/累计约束。"""
    H = int(sum(inst.duration.values()))
    m = cp_model.CpModel()
    x = {}
    for t in inst.duration:
        for st in range(0, H - inst.duration[t] + 1):
            x[(t, st)] = m.NewBoolVar(f"x{t}_{st}")
        m.Add(sum(x[(t, st)] for st in range(0, H - inst.duration[t] + 1)) == 1)

    y = {}
    for t, need in inst.demand.items():
        for j in need:
            for w in inst.masters:
                if j not in inst.masters[w]:
                    continue
                for st in range(0, H - inst.duration[t] + 1):
                    y[(t, w, j, st)] = m.NewBoolVar(f"y{t}_{w}_{j}_{st}")
                    m.Add(y[(t, w, j, st)] <= x[(t, st)])

    for t, need in inst.demand.items():
        total = sum(need.values())
        for st in range(0, H - inst.duration[t] + 1):
            m.Add(sum(v for (tt, _, _, s2), v in y.items()
                      if tt == t and s2 == st) == total * x[(t, st)])
            for j, c in need.items():
                m.Add(sum(v for (tt, _, jj, s2), v in y.items()
                          if tt == t and jj == j and s2 == st) == c * x[(t, st)])
            for w in inst.masters:
                m.Add(sum(v for (tt, ww, _, s2), v in y.items()
                          if tt == t and ww == w and s2 == st) <= x[(t, st)])

    # 每个工人每个时刻至多一个任务
    for w in inst.masters:
        for tau in range(H):
            terms = [v for (t, ww, _, st), v in y.items()
                     if ww == w and st <= tau < st + inst.duration[t]]
            if terms:
                m.Add(sum(terms) <= 1)

    start = {t: m.NewIntVar(0, H - inst.duration[t], f"s{t}") for t in inst.duration}
    for t in inst.duration:
        m.Add(start[t] == sum(st * x[(t, st)]
                              for st in range(0, H - inst.duration[t] + 1)))
    for t, vs in inst.successors.items():
        for v in vs:
            m.Add(start[v] >= start[t] + inst.duration[t])
    mk = m.NewIntVar(0, H, "mk")
    m.AddMaxEquality(mk, [start[t] + inst.duration[t] for t in inst.duration])
    m.Minimize(mk)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = 0
    status = solver.Solve(m)
    if status == cp_model.OPTIMAL:
        return "OPTIMAL", int(solver.Value(mk))
    if status == cp_model.FEASIBLE:
        return "FEASIBLE", int(solver.Value(mk))
    return solver.StatusName(status), None


def _assignable(inst: MslibInstance, starts: dict[int, int]) -> bool:
    """检查部分排程能否固定到具体工人（同一角色必须整段由同一人承担）。

    逐时刻匹配会错误地允许工人在任务中途换人；这里对角色做带区间冲突的回溯分配。
    """
    roles = []
    for t, st in starts.items():
        for j, c in inst.demand[t].items():
            for k in range(c):
                roles.append((t, j, k, st, st + inst.duration[t]))
    roles.sort(key=lambda r: (sum(1 for w in inst.masters if r[1] in inst.masters[w]),
                              -(r[4] - r[3])))
    busy: dict[int, list[tuple[int, int]]] = {}

    def rec(i: int) -> bool:
        if i == len(roles):
            return True
        _, j, _, s0, e0 = roles[i]
        for w in inst.masters:
            if j not in inst.masters[w]:
                continue
            if any(s0 < e1 and s1 < e0 for s1, e1 in busy.get(w, [])):
                continue
            busy.setdefault(w, []).append((s0, e0))
            if rec(i + 1):
                return True
            busy[w].pop()
        return False

    return rec(0)


def brute_force(inst: MslibInstance, upper: int) -> tuple[int | None, dict[int, int]]:
    """按拓扑序穷举开工时刻，用逐时刻二部匹配剪枝。只用于 n<=6 的微算例。"""
    order = []
    indeg = {t: 0 for t in inst.duration}
    for t, vs in inst.successors.items():
        for v in vs:
            indeg[v] += 1
    stack = sorted(t for t, d in indeg.items() if d == 0)
    while stack:
        u = stack.pop(0)
        order.append(u)
        for v in inst.successors[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    H = int(sum(inst.duration.values()))
    best = [upper]
    best_starts: dict[int, int] = {}
    starts: dict[int, int] = {}

    def dfs(i: int) -> None:
        if i == len(order):
            mk = max(starts[t] + inst.duration[t] for t in order)
            if mk < best[0] or not best_starts:
                best[0] = mk
                best_starts.clear()
                best_starts.update(starts)
            return
        t = order[i]
        lb = 0
        for p, vs in inst.successors.items():
            if t in vs:
                lb = max(lb, starts.get(p, 0) + inst.duration[p])
        for st in range(lb, H - inst.duration[t] + 1):
            if st + inst.duration[t] > best[0]:
                break
            starts[t] = st
            if _assignable(inst, starts):
                dfs(i + 1)
            del starts[t]

    dfs(0)
    return (best[0] if best_starts else None), dict(best_starts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--brute", type=int, default=100,
                    help="前多少个算例再做穷举（自动限制到 n<=6）")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--time", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    mismatches = []
    brute_done = 0
    t0 = time.perf_counter()

    with OUT.open("w", encoding="utf-8") as fh:
        for idx in range(args.n):
            n = rng.randint(6, 10)
            R = rng.randint(3, 6)
            S = rng.randint(2, 4)
            inst = random_instance(rng, idx, n, R, S)

            rb = solve_msrcp(inst, time_limit=args.time, workers=args.workers, random_seed=0)
            rc = solve_msrcp_compact(inst, time_limit=args.time, workers=args.workers,
                                     random_seed=0)
            st, mk_ti = solve_time_indexed(inst, time_limit=args.time, workers=args.workers)

            check_b = check_schedule(inst, rb) if rb.makespan is not None else "no solution"
            check_c = check_schedule(inst, rc) if rc.makespan is not None else "no solution"
            vals = {"base": rb.makespan, "compact": rc.makespan, "time_indexed": mk_ti}
            ok = (rb.status == "OPTIMAL" and rc.status == "OPTIMAL" and st == "OPTIMAL"
                  and len(set(vals.values())) == 1
                  and check_b is None and check_c is None)

            brute = None
            if idx < args.brute and n <= 6:
                brute, _ = brute_force(inst, upper=int(sum(inst.duration.values())))
                brute_done += 1
                ok = ok and brute == rb.makespan

            row = {
                "inst": inst.name, "n": n, "r": R, "s": S,
                "base": rb.makespan, "compact": rc.makespan, "time_indexed": mk_ti,
                "brute": brute,
                "status": [rb.status, rc.status, st],
                "check": [check_b, check_c],
                "ok": bool(ok),
            }
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not ok:
                mismatches.append(row)
                print("MISMATCH", row, flush=True)

    elapsed = time.perf_counter() - t0
    summary = {
        "n": len(rows), "brute": brute_done,
        "mismatches": len(mismatches),
        "elapsed_sec": round(elapsed, 2),
        "seconds_per_instance": round(elapsed / max(1, len(rows)), 3),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("written", OUT, SUMMARY)
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
