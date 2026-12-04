"""MSLIB（UGent）`.msrcp` 算例的解析与 CP-SAT 模型。

`.msrcp` 文件格式（Snauwaert & Vanhoucke 2023 的分类库）：

    第一行：N  R  S        （活动数 / 资源数 / 技能数）
    接着 R 行，每行 S 个 0/1：资源 r 是否掌握技能 j
    接着 N 行：duration, r_{i1} ... r_{iS}, n_succ, succ_1 ... succ_n

语义（categorical 版本）：
- 活动 i 需要 r_{ij} 个掌握技能 j 的资源 **同时** 参与，可跨多个技能；
- 同一资源同一时刻只能参与一个活动；
- 活动一旦开工不可中断，工期固定；
- 目标：最小化 makespan。

与 iMOPSE `.def` 的区别：`.msrcp` 不区分技能等级（掌握即 1），且允许一个活动
同时占用多个资源（r_{ij} > 1）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ortools.sat.python import cp_model


@dataclass
class MslibInstance:
    name: str
    n_tasks: int
    n_resources: int
    n_skills: int
    duration: Dict[int, int] = field(default_factory=dict)
    demand: Dict[int, Dict[int, int]] = field(default_factory=dict)  # task -> skill -> count
    successors: Dict[int, List[int]] = field(default_factory=dict)
    masters: Dict[int, List[int]] = field(default_factory=dict)  # resource -> skills
    bks: Optional[int] = None

    @property
    def workers_per_task(self) -> Dict[int, int]:
        return {t: sum(d.values()) for t, d in self.demand.items()}

    def validate(self) -> None:
        for t in range(1, self.n_tasks + 1):
            need = self.demand[t]
            for j, r in need.items():
                pool = [w for w, sk in self.masters.items() if j in sk]
                if len(pool) < r:
                    raise ValueError(
                        f"{self.name}: 任务 {t} 需要 {r} 个技能 {j} 的资源，但只有 {len(pool)} 个"
                    )
            for v in self.successors[t]:
                if v not in self.duration:
                    raise ValueError(f"{self.name}: 任务 {t} 的后继 {v} 不存在")
        # 无环检查
        indeg = {t: 0 for t in self.duration}
        for t, vs in self.successors.items():
            for v in vs:
                indeg[v] += 1
        stack = [t for t, d in indeg.items() if d == 0]
        seen = 0
        while stack:
            u = stack.pop()
            seen += 1
            for v in self.successors[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    stack.append(v)
        if seen != len(self.duration):
            raise ValueError(f"{self.name}: 网络存在环（{seen}/{len(self.duration)} 可达）")


def _parse_mslib_format(p: Path, raw: List[str]) -> MslibInstance:
    """MSLIB v2.x 的模块化格式。

    文件由若干 `\\* 模块名 *\\` 段组成：
      - Project Module：首行 `N R S maxLevel`，随后若干单数字行（忽略），
        再是 N 行 `duration n_succ succ_1 ...`；
      - Workforce Module：R 行 × S 个 0/1（categorical：资源是否掌握技能）；
      - Skill Requirements Module：N 行 × S 个需求人数。
    另有 "Workforce Module with Skill Levels" 与 "Skill Level Requirements Module"，
    属于 hierarchical 变体，categorical 模型不使用。
    """
    markers: List[Tuple[int, str]] = []
    for i, line in enumerate(raw):
        if line.startswith("\\*") and line.replace(" ", "").endswith("*\\"):
            name = line.replace("\\*", "").replace("*\\", "").strip()
            markers.append((i, name))

    def block(name: str) -> List[str]:
        idx = next(i for i, (_, n) in enumerate(markers) if n == name)
        start = markers[idx][0] + 1
        end = markers[idx + 1][0] if idx + 1 < len(markers) else len(raw)
        return [l for l in raw[start:end] if l.strip()]

    proj = block("Project Module")
    head = [int(x) for x in proj[0].split()]
    n, r, s = head[0], head[1], head[2]
    # 跳过 "130" 这类单独数字行（规划上界/参考值），定位活动数据起点
    k = next(i for i, l in enumerate(proj[1:], 1) if len(l.split()) >= 2)
    toks: List[str] = []
    for line in proj[k:]:
        toks.extend(line.split())
    it = iter(toks)
    duration, demand, successors = {}, {}, {}
    for t in range(1, n + 1):
        duration[t] = int(next(it))
        cnt = int(next(it))
        successors[t] = [int(next(it)) for _ in range(cnt)]
        demand[t] = {}

    wf = block("Workforce Module")
    masters: Dict[int, List[int]] = {}
    for w in range(1, r + 1):
        vals = [int(x) for x in wf[w - 1].split()]
        masters[w] = [j for j in range(1, s + 1) if vals[j - 1] == 1]

    sr = block("Skill Requirements Module")
    for t in range(1, n + 1):
        vals = [int(x) for x in sr[t - 1].split()]
        demand[t] = {j: c for j, c in enumerate(vals[:s], 1) if c}

    inst = MslibInstance(
        name=p.stem, n_tasks=n, n_resources=r, n_skills=s,
        duration=duration, demand=demand, successors=successors, masters=masters,
    )
    inst.validate()
    return inst


def parse_msrcp(path: str | Path) -> MslibInstance:
    p = Path(path)
    raw = [line.strip() for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()]
    if any(line.startswith("\\*") for line in raw):
        return _parse_mslib_format(p, raw)
    toks: List[str] = []
    for line in raw:
        if not line:
            continue
        toks.extend(line.split())
    it = iter(toks)
    n = int(next(it)); r = int(next(it)); s = int(next(it))
    masters: Dict[int, List[int]] = {}
    for w in range(1, r + 1):
        skills = []
        for j in range(1, s + 1):
            if int(next(it)) == 1:
                skills.append(j)
        masters[w] = skills
    duration, demand, successors = {}, {}, {}
    for t in range(1, n + 1):
        duration[t] = int(next(it))
        need = {}
        for j in range(1, s + 1):
            c = int(next(it))
            if c:
                need[j] = c
        demand[t] = need
        k = int(next(it))
        successors[t] = [int(next(it)) for _ in range(k)]
    inst = MslibInstance(
        name=p.stem, n_tasks=n, n_resources=r, n_skills=s,
        duration=duration, demand=demand, successors=successors, masters=masters,
    )
    inst.validate()
    return inst


@dataclass
class MslibResult:
    name: str
    status: str
    makespan: Optional[int]
    bound: Optional[float]
    elapsed: float
    start: Dict[int, int] = field(default_factory=dict)
    assign: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)  # task -> [(skill, worker)]
    n_workers_used: int = 0

    @property
    def proven(self) -> bool:
        return self.status in ("OPTIMAL",)

    @property
    def gap_pct(self) -> Optional[float]:
        if self.makespan is None or self.bound is None:
            return None
        return 100.0 * (self.makespan - self.bound) / max(self.makespan, 1)


def solve_msrcp(
    inst: MslibInstance,
    time_limit: float = 30.0,
    workers: int = 8,
    load_cuts: bool = True,
    prior_makespan: Optional[int] = None,
    lower_bound: Optional[int] = None,
    random_seed: int = 0,
    max_memory_mb: int = 0,
    symmetry_break: bool = False,
) -> MslibResult:
    """categorical MSRCPSP 的 CP-SAT 模型。

    `prior_makespan` 给定时只搜索严格更优的工期（用于改进已知 BKS 的"改进型"调用）。
    `lower_bound` 给定时加入 `mk >= LB`；由于 LB 是有效下界，一旦找到 mk == LB 的解
    即可直接宣布最优（CP-SAT 也会立刻闭合）。

    `symmetry_break=True` 时加入一个有效的静态对称性破除：在同一技能组内，被使用
    的资源必须构成前缀（用 w_k 则 w_1..w_{k-1} 也必须被使用）。任意可行指派都可
    通过组内重命名满足该性质，因此不改变最优值。
    """
    m = cp_model.CpModel()
    horizon = int(sum(inst.duration.values()))
    makespan_ub = horizon if prior_makespan is None else max(1, prior_makespan - 1)
    s = {t: m.NewIntVar(0, makespan_ub, f"s{t}") for t in inst.duration}
    ivs_by_res: Dict[int, list] = {w: [] for w in inst.masters}
    y: Dict[Tuple[int, int, int], cp_model.IntVar] = {}
    p: Dict[Tuple[int, int], cp_model.IntVar] = {}

    skill_pool = {j: [w for w, sk in inst.masters.items() if j in sk]
                  for j in range(1, inst.n_skills + 1)}

    for t, dur in inst.duration.items():
        need = inst.demand[t]
        roles = [(j, w) for j, c in need.items() for w in skill_pool[j]]
        for j, c in need.items():
            pool = skill_pool[j]
            lits = []
            for w in pool:
                lit = m.NewBoolVar(f"y{t}_{j}_{w}")
                y[(t, j, w)] = lit
                lits.append(lit)
            m.Add(sum(lits) == c)
        touched = sorted({w for j, c in need.items() for w in skill_pool[j]})
        for w in touched:
            lit = m.NewBoolVar(f"p{t}_{w}")
            p[(t, w)] = lit
            m.Add(lit == sum(y[(t, j, w)] for j in need if (t, j, w) in y))
            ivs_by_res[w].append(
                m.NewOptionalIntervalVar(s[t], dur, s[t] + dur, lit, f"iv{t}_{w}")
            )

    if symmetry_break:
        # 有效静态对称性破除：同组内“被使用”的资源构成前缀。
        ys_by_w = {}
        for (t, j, w), lit in y.items():
            ys_by_w.setdefault(w, []).append(lit)
        for _, members in group_resources(inst):
            used = {}
            for w in members:
                if w not in ys_by_w:
                    used[w] = m.NewBoolVar(f"used{w}")
                    m.Add(used[w] == 0)
                    continue
                u = m.NewBoolVar(f"used{w}")
                m.AddMaxEquality(u, ys_by_w[w])
                used[w] = u
            for a, b in zip(members, members[1:]):
                m.Add(used[b] <= used[a])

    for w, ivs in ivs_by_res.items():
        if ivs:
            m.AddNoOverlap(ivs)

    for t, vs in inst.successors.items():
        for v in vs:
            m.Add(s[v] >= s[t] + inst.duration[t])

    mk = m.NewIntVar(0, makespan_ub, "mk")
    m.AddMaxEquality(mk, [s[t] + inst.duration[t] for t in inst.duration])
    if lower_bound is not None and lower_bound > 0:
        m.Add(mk >= lower_bound)
    if load_cuts:
        # 每个资源的累计工作量不超过工期（energetic 割，冗余但消除"串行退化"解）
        for w in inst.masters:
            terms = [inst.duration[t] * p[(t, w)] for t in inst.duration if (t, w) in p]
            if terms:
                m.Add(sum(terms) <= mk)
    m.Minimize(mk)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = random_seed
    if max_memory_mb > 0:
        solver.parameters.max_memory_in_mb = max_memory_mb
    t0 = time.perf_counter()
    status = solver.Solve(m)
    elapsed = time.perf_counter() - t0
    name = solver.StatusName(status)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        start = {t: int(solver.Value(s[t])) for t in inst.duration}
        assign: Dict[int, List[Tuple[int, int]]] = {}
        used = set()
        for (t, j, w), lit in y.items():
            if solver.Value(lit):
                assign.setdefault(t, []).append((j, w))
                used.add(w)
        return MslibResult(
            name=inst.name, status=name,
            makespan=max(start[t] + inst.duration[t] for t in inst.duration),
            bound=float(solver.BestObjectiveBound()),
            elapsed=elapsed, start=start, assign=assign, n_workers_used=len(used),
        )
    return MslibResult(name=inst.name, status=name, makespan=None, bound=None, elapsed=elapsed)


def group_resources(inst: MslibInstance) -> List[Tuple[Tuple[int, ...], List[int]]]:
    """把技能集合完全相同的资源聚成一组（同质资源组），返回 [(技能元组, 资源列表)]。

    MSLIB 里资源数可达 192，但不同技能集合往往只有 6~13 种：同组资源在模型里完全
    可互换，这既是原模型 `y[t,j,w]` 指派对称的来源，也是本紧凑模型的压缩入口。
    """
    buckets: Dict[Tuple[int, ...], List[int]] = {}
    for w in sorted(inst.masters):
        key = tuple(sorted(inst.masters[w]))
        if not key:
            continue  # 无技能资源无法承担任何活动
        buckets.setdefault(key, []).append(w)
    return sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))


def solve_msrcp_compact(
    inst: MslibInstance,
    time_limit: float = 30.0,
    workers: int = 8,
    prior_makespan: Optional[int] = None,
    lower_bound: Optional[int] = None,
    random_seed: int = 0,
    max_memory_mb: int = 0,
    energy_cuts: bool = True,
    unit_expand: bool = True,
) -> MslibResult:
    """技能组聚合的紧凑 CP-SAT 模型（与原 `solve_msrcp` 等价，但无 w 维对称）。

    变量
        z[t,j,g] ∈ [0, r_tj]：活动 t 的技能 j 从同质组 g 抽 z 个人；
        p[t,g]  = Σ_j z[t,j,g]：活动 t 占用组 g 的人数（=0 表示不占用）。
    约束
        (1) Σ_g z[t,j,g] = r_tj                    —— 每个技能需求被满足；
        (2) p[t,g] ≤ |G_g|                          —— 同组不能超编；
        (3) AddCumulative(iv[t], demand=p[t,g], cap=|G_g|) —— 组内资源不重叠；
        (4) 前驱、makespan 与原模型一致。

    `unit_expand=True`（默认）把"需求为 p 的区间"展开成 p 个单位需求的相同区间，
    用前缀布尔 b[t,g,1..p] 表示（b[k] ⇒ b[k-1]，p = Σb）。语义不变，但 CP-SAT 的
    时间表推理按单位区间做，传播强度接近逐资源的 NoOverlap —— 实测对偶界明显更强。

    等价性：组内资源技能集合相同，问题退化为"区间任务在 m=|G_g| 台同型机上
    非抢占占用 p[t,g] 台"。区间图的加权着色数等于最大加权团（每个时刻的总占用），
    因此 (3) 恰是充要条件；按开工时间贪心分配具体资源即可还原可行指派。
    """
    groups = group_resources(inst)
    g_skills = [set(key) for key, _ in groups]
    n_groups = len(groups)
    horizon = int(sum(inst.duration.values()))
    makespan_ub = horizon if prior_makespan is None else max(1, prior_makespan - 1)

    m = cp_model.CpModel()
    s = {t: m.NewIntVar(0, makespan_ub, f"s{t}") for t in inst.duration}
    z: Dict[Tuple[int, int, int], cp_model.IntVar] = {}
    p: Dict[Tuple[int, int], cp_model.IntVar] = {}

    for t, need in inst.demand.items():
        total = sum(need.values())
        for j, c in need.items():
            cand = [g for g in range(n_groups) if j in g_skills[g]]
            for g in cand:
                z[(t, j, g)] = m.NewIntVar(0, c, f"z{t}_{j}_{g}")
            m.Add(sum(z[(t, j, g)] for g in cand) == c)
        for g in range(n_groups):
            rows = [j for j in need if (t, j, g) in z]
            if not rows:
                continue
            pv = m.NewIntVar(0, min(len(groups[g][1]), total), f"p{t}_{g}")
            p[(t, g)] = pv
            m.Add(pv == sum(z[(t, j, g)] for j in rows))

    for g, (_, members) in enumerate(groups):
        ivs = []
        demands = []
        for t in inst.duration:
            if (t, g) not in p:
                continue
            dur = inst.duration[t]
            if unit_expand:
                cap = min(len(members), sum(inst.demand[t].values()))
                lits = []
                prev = None
                for k in range(1, cap + 1):
                    lit = m.NewBoolVar(f"b{t}_{g}_{k}")
                    if prev is not None:
                        m.AddImplication(lit, prev)
                    prev = lit
                    lits.append(lit)
                    ivs.append(
                        m.NewOptionalIntervalVar(s[t], dur, s[t] + dur, lit, f"iv{t}_{g}_{k}")
                    )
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

    mk = m.NewIntVar(0, makespan_ub, "mk")
    m.AddMaxEquality(mk, [s[t] + inst.duration[t] for t in inst.duration])
    if lower_bound is not None and lower_bound > 0:
        m.Add(mk >= lower_bound)

    if energy_cuts:
        for g, (_, members) in enumerate(groups):
            rows = [t for t in inst.duration if (t, g) in p]
            if rows:
                m.Add(sum(inst.duration[t] * p[(t, g)] for t in rows) <= len(members) * mk)
        # 技能池工作量下界（静态、有效）：mk ≥ 该技能总工时 / 掌握该技能的资源数
        for j in range(1, inst.n_skills + 1):
            pool = sum(1 for w in inst.masters if j in inst.masters[w])
            work = sum(inst.duration[t] * need.get(j, 0) for t, need in inst.demand.items())
            if pool and work:
                m.Add(mk >= -(-work // pool))
    m.Minimize(mk)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = random_seed
    if max_memory_mb > 0:
        solver.parameters.max_memory_in_mb = max_memory_mb
    t0 = time.perf_counter()
    status = solver.Solve(m)
    elapsed = time.perf_counter() - t0
    name = solver.StatusName(status)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return MslibResult(name=inst.name, status=name, makespan=None, bound=None, elapsed=elapsed)

    start = {t: int(solver.Value(s[t])) for t in inst.duration}
    p_val = {key: int(solver.Value(v)) for key, v in p.items()}
    z_val = {key: int(solver.Value(v)) for key, v in z.items()}

    # 按开工时间贪心把"组内人数"落到具体资源（区间图着色贪心，必然成功）
    free_until = {g: {w: 0 for w in members} for g, (_, members) in enumerate(groups)}
    assign: Dict[int, List[Tuple[int, int]]] = {}
    used: set = set()
    for t in sorted(inst.duration, key=lambda x: (start[x], x)):
        dur = inst.duration[t]
        for g, (_, members) in enumerate(groups):
            k = p_val.get((t, g), 0)
            if not k:
                continue
            roles: List[int] = []
            for j in inst.demand[t]:
                if (t, j, g) in z_val:
                    roles.extend([j] * z_val[(t, j, g)])
            avail = sorted(
                (w for w in members if free_until[g][w] <= start[t]),
                key=lambda w: (free_until[g][w], w),
            )
            if len(avail) < k or len(roles) != k:
                raise RuntimeError(
                    f"{inst.name}: 聚合解还原失败 t={t} g={g} 需要 {k} 可用 {len(avail)} 角色 {len(roles)}"
                )
            for w, j in zip(avail, roles):
                assign.setdefault(t, []).append((j, w))
                free_until[g][w] = start[t] + dur
                used.add(w)

    return MslibResult(
        name=inst.name, status=name,
        makespan=max(start[t] + inst.duration[t] for t in inst.duration),
        bound=float(solver.BestObjectiveBound()),
        elapsed=elapsed, start=start, assign=assign, n_workers_used=len(used),
    )


def check_schedule(inst: MslibInstance, res: MslibResult) -> Optional[str]:
    """独立复核：返回 None 表示可行，否则返回第一个违反点。"""
    if res.makespan is None:
        return "无解"
    for t, need in inst.demand.items():
        got: Dict[int, int] = {}
        for j, w in res.assign.get(t, []):
            if j not in inst.masters[w]:
                return f"任务 {t}: 资源 {w} 不具备技能 {j}"
            got[j] = got.get(j, 0) + 1
        if got != need:
            return f"任务 {t}: 需求 {need} 但指派 {got}"
    for t, vs in inst.successors.items():
        for v in vs:
            if res.start[v] < res.start[t] + inst.duration[t]:
                return f"前驱约束违反 {t}->{v}"
    by_res: Dict[int, List[Tuple[int, int]]] = {}
    for t, lst in res.assign.items():
        for _, w in lst:
            by_res.setdefault(w, []).append((res.start[t], res.start[t] + inst.duration[t]))
    for w, spans in by_res.items():
        spans.sort()
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            if s2 < e1:
                return f"资源 {w} 重叠: [{s1},{e1}) 与 [{s2},{e2})"
    mk = max(res.start[t] + inst.duration[t] for t in inst.duration)
    if mk != res.makespan:
        return f"makespan 不一致 {mk} != {res.makespan}"
    return None
