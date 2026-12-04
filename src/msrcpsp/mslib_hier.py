"""MSLIB hierarchical（带技能等级）变体的解析与原型模型。

范围说明：这里只实现“最小化 makespan”的层次技能版本，用于检验按等级向量聚合
是否仍然精确；MSLIB 的 RLF/CRS/HRU/QRP 变体带有截止期/成本目标，不在本原型内。

语义：
- 工人 w 在技能 j 上的等级 level[w][j]（0 表示不掌握）；
- 活动 t 对技能 j 需要 r_tj 个等级 >= req[t][j] 的工人；
- 同一工人同一时刻只做一个活动；活动不可中断；目标为最小化 makespan。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ortools.sat.python import cp_model

from .mslib import MslibResult


@dataclass
class HierInstance:
    name: str
    n_tasks: int
    n_resources: int
    n_skills: int
    n_levels: int
    duration: Dict[int, int] = field(default_factory=dict)
    demand: Dict[int, Dict[int, int]] = field(default_factory=dict)
    roles: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)  # (skill, level)
    successors: Dict[int, List[int]] = field(default_factory=dict)
    levels: Dict[int, List[int]] = field(default_factory=dict)  # worker -> levels per skill
    bks_basic: Optional[int] = None
    deadline: Optional[int] = None

    def validate(self) -> None:
        for t, roles in self.roles.items():
            for j in {j for j, _ in roles}:
                req = sorted((lv for jj, lv in roles if jj == j), reverse=True)
                have = sorted((self.levels[w][j - 1] for w in self.levels), reverse=True)
                if any(have[k] < req[k] for k in range(len(req))):
                    raise ValueError(
                        f"{self.name}: 任务 {t} 的技能 {j} 需要等级 {req}，"
                        f"可用等级 {have} 不足"
                    )
        for t, vs in self.successors.items():
            for v in vs:
                if v not in self.duration:
                    raise ValueError(f"{self.name}: 后继 {v} 不存在")


def parse_msrcp_hier(path: str | Path) -> HierInstance:
    p = Path(path)
    raw = [line.strip() for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()]
    markers: List[Tuple[int, str]] = []
    for i, line in enumerate(raw):
        if line.startswith("\\*") and line.replace(" ", "").endswith("*\\"):
            markers.append((i, line.replace("\\*", "").replace("*\\", "").strip()))

    def block(name: str) -> List[str]:
        idx = next(i for i, (_, n) in enumerate(markers) if n == name)
        start = markers[idx][0] + 1
        end = markers[idx + 1][0] if idx + 1 < len(markers) else len(raw)
        return [l for l in raw[start:end] if l.strip()]

    proj = block("Project Module")
    head = [int(x) for x in proj[0].split()]
    n, r, s, n_levels = head[0], head[1], head[2], head[3]

    # 活动数据：跳过表头后的单数字行（BKS / deadline 等）
    k = next(i for i, l in enumerate(proj[1:], 1) if len(l.split()) >= 2)
    toks: List[str] = []
    for line in proj[k:]:
        toks.extend(line.split())
    it = iter(toks)
    duration, successors = {}, {}
    for t in range(1, n + 1):
        duration[t] = int(next(it))
        cnt = int(next(it))
        successors[t] = [int(next(it)) for _ in range(cnt)]

    wf = block("Workforce Module with Skill Levels")
    levels = {}
    for w in range(1, r + 1):
        vals = [int(x) for x in wf[w - 1].split()][:s]
        levels[w] = vals

    sr = block("Skill Requirements Module")
    demand = {}
    for t in range(1, n + 1):
        vals = [int(x) for x in sr[t - 1].split()][:s]
        demand[t] = {j: c for j, c in enumerate(vals, 1) if c}

    slr = block("Skill Level Requirements Module")
    roles = {}
    for t in range(1, n + 1):
        vals = [int(x) for x in slr[t - 1].split()]
        if not demand[t]:
            roles[t] = []
            continue
        # 等级行按“技能升序、每个需求人数重复一次”排列
        if len(vals) != sum(demand[t].values()):
            raise ValueError(f"{p.stem}: 任务 {t} 等级需求 {vals} 与需求 {demand[t]} 数量不符")
        pos = 0
        roles[t] = []
        for j in sorted(demand[t]):
            for _ in range(demand[t][j]):
                roles[t].append((j, vals[pos]))
                pos += 1

    inst = HierInstance(
        name=p.stem, n_tasks=n, n_resources=r, n_skills=s, n_levels=n_levels,
        duration=duration, demand=demand, roles=roles,
        successors=successors, levels=levels,
    )
    inst.validate()
    return inst


def group_resources_hier(inst: HierInstance) -> List[Tuple[Tuple[int, ...], List[int]]]:
    """按完整等级向量分组：向量相同的工人完全可互换。"""
    buckets: Dict[Tuple[int, ...], List[int]] = {}
    for w in sorted(inst.levels):
        key = tuple(inst.levels[w])
        if not any(key):
            continue
        buckets.setdefault(key, []).append(w)
    return sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))


def _eligible(gkey: Tuple[int, ...], j: int, need_level: int) -> bool:
    return gkey[j - 1] >= need_level


def solve_hier_compact(
    inst: HierInstance,
    time_limit: float = 10.0,
    workers: int = 2,
    random_seed: int = 0,
    unit_expand: bool = True,
    energy_cuts: bool = True,
) -> MslibResult:
    groups = group_resources_hier(inst)
    gkeys = [k for k, _ in groups]
    G = len(groups)
    horizon = int(sum(inst.duration.values()))
    m = cp_model.CpModel()
    s = {t: m.NewIntVar(0, horizon, f"s{t}") for t in inst.duration}
    z: Dict[Tuple[int, int, int], cp_model.IntVar] = {}
    p: Dict[Tuple[int, int], cp_model.IntVar] = {}

    for t, roles in inst.roles.items():
        total = len(roles)
        for k, (j, lv) in enumerate(roles):
            cand = [g for g in range(G) if _eligible(gkeys[g], j, lv)]
            if not cand:
                return MslibResult(name=inst.name, status="INFEASIBLE", makespan=None,
                                   bound=None, elapsed=0.0)
            for g in cand:
                z[(t, k, g)] = m.NewBoolVar(f"z{t}_{k}_{g}")
            m.Add(sum(z[(t, k, g)] for g in cand) == 1)
        for g in range(G):
            rows = [k for k in range(len(roles)) if (t, k, g) in z]
            if not rows:
                continue
            pv = m.NewIntVar(0, min(len(groups[g][1]), total), f"p{t}_{g}")
            p[(t, g)] = pv
            m.Add(pv == sum(z[(t, k, g)] for k in rows))

    for g, (_, members) in enumerate(groups):
        ivs, demands = [], []
        for t in inst.duration:
            if (t, g) not in p:
                continue
            dur = inst.duration[t]
            if unit_expand:
                cap = min(len(members), sum(inst.demand[t].values()))
                lits, prev = [], None
                for k in range(1, cap + 1):
                    lit = m.NewBoolVar(f"b{t}_{g}_{k}")
                    if prev is not None:
                        m.AddImplication(lit, prev)
                    prev = lit
                    lits.append(lit)
                    ivs.append(m.NewOptionalIntervalVar(s[t], dur, s[t] + dur, lit,
                                                       f"iv{t}_{g}_{k}"))
                    demands.append(1)
                m.Add(sum(lits) == p[(t, g)])
            else:
                ivs.append(m.NewIntervalVar(s[t], dur, s[t] + dur, f"iv{t}_{g}"))
                demands.append(p[(t, g)])
        if ivs:
            m.AddCumulative(ivs, demands, len(members))

    for t, vs in inst.successors.items():
        for v in vs:
            m.Add(s[v] >= s[t] + inst.duration[t])

    mk = m.NewIntVar(0, horizon, "mk")
    m.AddMaxEquality(mk, [s[t] + inst.duration[t] for t in inst.duration])
    if energy_cuts:
        for g, (_, members) in enumerate(groups):
            rows = [t for t in inst.duration if (t, g) in p]
            if rows:
                m.Add(sum(inst.duration[t] * p[(t, g)] for t in rows) <= len(members) * mk)
        for j in range(1, inst.n_skills + 1):
            pool = sum(1 for lv in inst.levels.values() if lv[j - 1] > 0)
            work = sum(inst.duration[t] * need.get(j, 0) for t, need in inst.demand.items())
            if pool and work:
                m.Add(mk >= -(-work // pool))
    m.Minimize(mk)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = random_seed
    t0 = time.perf_counter()
    status = solver.Solve(m)
    elapsed = time.perf_counter() - t0
    name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return MslibResult(name=inst.name, status=name, makespan=None, bound=None,
                           elapsed=elapsed)

    start = {t: int(solver.Value(s[t])) for t in inst.duration}
    p_val = {k: int(solver.Value(v)) for k, v in p.items()}
    z_val = {k: int(solver.Value(v)) for k, v in z.items()}
    free_until = {g: {w: 0 for w in members} for g, (_, members) in enumerate(groups)}
    assign: Dict[int, List[Tuple[int, int]]] = {}
    used = set()
    for t in sorted(inst.duration, key=lambda x: (start[x], x)):
        dur = inst.duration[t]
        for g, (_, members) in enumerate(groups):
            k = p_val.get((t, g), 0)
            if not k:
                continue
            skills: List[int] = []
            for rk, (j, _) in enumerate(inst.roles[t]):
                skills.extend([j] * z_val.get((t, rk, g), 0))
            avail = sorted((w for w in members if free_until[g][w] <= start[t]),
                           key=lambda w: (free_until[g][w], w))
            if len(avail) < k or len(skills) != k:
                raise RuntimeError(f"{inst.name}: 层次聚合解还原失败 t={t} g={g}")
            for w, j in zip(avail, skills):
                assign.setdefault(t, []).append((j, w))
                free_until[g][w] = start[t] + dur
                used.add(w)

    res = MslibResult(
        name=inst.name, status=name,
        makespan=max(start[t] + inst.duration[t] for t in inst.duration),
        bound=float(solver.BestObjectiveBound()), elapsed=elapsed,
        start=start, assign=assign, n_workers_used=len(used),
    )
    err = check_hier_schedule(inst, res)
    if err:
        raise RuntimeError(f"{inst.name}: 层次解复核失败：{err}")
    return res


def solve_hier_base(
    inst: HierInstance,
    time_limit: float = 10.0,
    workers: int = 2,
    random_seed: int = 0,
) -> MslibResult:
    """逐工人基线（带等级）；只用于小规模交叉核对。"""
    m = cp_model.CpModel()
    horizon = int(sum(inst.duration.values()))
    s = {t: m.NewIntVar(0, horizon, f"s{t}") for t in inst.duration}
    y: Dict[Tuple[int, int, int], cp_model.IntVar] = {}
    p: Dict[Tuple[int, int], cp_model.IntVar] = {}
    ivs_by_w: Dict[int, list] = {w: [] for w in inst.levels}

    for t, roles in inst.roles.items():
        touched = set()
        for k, (j, lv) in enumerate(roles):
            cand = [w for w, wl in inst.levels.items() if wl[j - 1] >= lv]
            lits = []
            for w in cand:
                lit = m.NewBoolVar(f"y{t}_{k}_{w}")
                y[(t, k, w)] = lit
                lits.append(lit)
                touched.add(w)
            m.Add(sum(lits) == 1)
        for w in touched:
            pv = m.NewBoolVar(f"p{t}_{w}")
            p[(t, w)] = pv
            m.Add(pv == sum(y[(t, k, w)] for k in range(len(roles)) if (t, k, w) in y))
            ivs_by_w[w].append(
                m.NewOptionalIntervalVar(s[t], inst.duration[t],
                                         s[t] + inst.duration[t], pv, f"iv{t}_{w}")
            )
    for w, ivs in ivs_by_w.items():
        if ivs:
            m.AddNoOverlap(ivs)
    for t, vs in inst.successors.items():
        for v in vs:
            m.Add(s[v] >= s[t] + inst.duration[t])
    mk = m.NewIntVar(0, horizon, "mk")
    m.AddMaxEquality(mk, [s[t] + inst.duration[t] for t in inst.duration])
    m.Minimize(mk)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = random_seed
    t0 = time.perf_counter()
    status = solver.Solve(m)
    elapsed = time.perf_counter() - t0
    name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return MslibResult(name=inst.name, status=name, makespan=None, bound=None,
                           elapsed=elapsed)
    start = {t: int(solver.Value(s[t])) for t in inst.duration}
    assign: Dict[int, List[Tuple[int, int]]] = {}
    used = set()
    for (t, k, w), lit in y.items():
        if solver.Value(lit):
            assign.setdefault(t, []).append((inst.roles[t][k][0], w))
            used.add(w)
    res = MslibResult(name=inst.name, status=name,
                      makespan=max(start[t] + inst.duration[t] for t in inst.duration),
                      bound=float(solver.BestObjectiveBound()), elapsed=elapsed,
                      start=start, assign=assign, n_workers_used=len(used))
    err = check_hier_schedule(inst, res)
    if err:
        raise RuntimeError(f"{inst.name}: 层次基线解复核失败：{err}")
    return res


def check_hier_schedule(inst: HierInstance, res: MslibResult) -> Optional[str]:
    if res.makespan is None:
        return "无解"
    for t, need in inst.demand.items():
        got: Dict[int, int] = {}
        have: Dict[int, List[int]] = {}
        for j, w in res.assign.get(t, []):
            got[j] = got.get(j, 0) + 1
            have.setdefault(j, []).append(inst.levels[w][j - 1])
        if got != need:
            return f"任务 {t}: 需求 {need} 但指派 {got}"
        for j in need:
            req = sorted((lv for jj, lv in inst.roles[t] if jj == j), reverse=True)
            got_lv = sorted(have.get(j, []), reverse=True)
            if any(got_lv[k] < req[k] for k in range(len(req))):
                return f"任务 {t}: 技能 {j} 的等级 {got_lv} 不足以覆盖需求 {req}"
    for t, vs in inst.successors.items():
        for v in vs:
            if res.start[v] < res.start[t] + inst.duration[t]:
                return f"前驱约束违反 {t}->{v}"
    by_w: Dict[int, List[Tuple[int, int]]] = {}
    for t, lst in res.assign.items():
        for _, w in lst:
            by_w.setdefault(w, []).append((res.start[t], res.start[t] + inst.duration[t]))
    for w, spans in by_w.items():
        spans.sort()
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            if s2 < e1:
                return f"资源 {w} 重叠: [{s1},{e1}) 与 [{s2},{e2})"
    mk = max(res.start[t] + inst.duration[t] for t in inst.duration)
    if mk != res.makespan:
        return f"makespan 不一致 {mk} != {res.makespan}"
    return None
