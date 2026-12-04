"""外部效度：iMOPSE（Myszkowski 等）200 例上，resource-indexed 与技能组聚合模型同预算对比。

iMOPSE 语义：每个活动需要 1 名具备指定技能等级的工人。把工人按“完整技能-等级向量”
分组后，同组工人对任何活动要么全部可胜任、要么全部不可胜任，因此聚合模型只需为
每个活动选择一个可胜任的组，并用 Cumulative 约束限制组内并发人数。

用法（可分片并行）：
    python scripts/mslib_external_imopse.py --shards 8 --shard 0
    python scripts/mslib_external_imopse.py --summarize
输出：
    results/imopse/imopse_cmp_s*.jsonl
    paper_mslib/generated/tab_imopse.tex
    paper_mslib/generated/numbers_imopse.tex
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

from ortools.sat.python import cp_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from msrcpsp.instance import Instance, parse_def  # noqa: E402

DATA = ROOT / "data/imopse_repo/configurations/problems/MSRCPSP"
OUT = ROOT / "paper_mslib" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results" / "imopse"
RES.mkdir(parents=True, exist_ok=True)

# 200 例的确定性分层配额
QUOTA = {"d36": 36, "d45": 45, "Dense": 7, "GenBig": 60,
         "GenRegular": 40, "NoConstr": 8, "Small": 4}


def spread(files, k):
    if k >= len(files):
        return files
    step = len(files) / k
    return [files[int(i * step)] for i in range(k)]


def select():
    out = []
    for fam, k in QUOTA.items():
        files = sorted((DATA / fam).glob("*.def"))
        out += spread(files, k)
    return out


def groups_of(inst: Instance):
    buckets = defaultdict(list)
    for rid, r in inst.resources.items():
        buckets[tuple(sorted(r.skills.items()))].append(rid)
    return sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))


def eligible_groups(inst: Instance, groups, tid):
    t = inst.tasks[tid]
    out = []
    for g, (vec, _) in enumerate(groups):
        if dict(vec).get(t.skill, -1) >= t.level:
            out.append(g)
    return out


def solve_base(inst: Instance, time_limit: float, workers: int):
    m = cp_model.CpModel()
    horizon = int(sum(t.duration for t in inst.tasks.values()))
    s = {tid: m.NewIntVar(0, horizon, f"s{tid}") for tid in inst.tasks}
    by_res = {rid: [] for rid in inst.resources}
    pres = {}
    for tid, t in inst.tasks.items():
        lits = []
        for rid in inst.eligible_map[tid]:
            lit = m.NewBoolVar(f"p{tid}_{rid}")
            pres[(tid, rid)] = lit
            lits.append(lit)
            by_res[rid].append(m.NewOptionalIntervalVar(
                s[tid], t.duration, s[tid] + t.duration, lit, f"iv{tid}_{rid}"))
        m.AddExactlyOne(lits)
    for ivs in by_res.values():
        m.AddNoOverlap(ivs)
    for tid, t in inst.tasks.items():
        for p in t.predecessors:
            m.Add(s[tid] >= s[p] + inst.tasks[p].duration)
    mk = m.NewIntVar(0, horizon, "mk")
    m.AddMaxEquality(mk, [s[tid] + inst.tasks[tid].duration for tid in inst.tasks])
    for rid in inst.resources:
        terms = [inst.tasks[tid].duration * pres[(tid, rid)]
                 for tid in inst.tasks if (tid, rid) in pres]
        if terms:
            m.Add(sum(terms) <= mk)
    m.Minimize(mk)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = 0
    t0 = time.perf_counter()
    status = solver.Solve(m)
    sec = time.perf_counter() - t0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": solver.StatusName(status), "mk": None, "sec": sec,
                "start": {}, "assign": {}, "check": None, "bound": None}
    start = {tid: int(solver.Value(s[tid])) for tid in inst.tasks}
    assign = {tid: rid for (tid, rid), lit in pres.items() if solver.Value(lit)}
    mk_val = max(start[tid] + inst.tasks[tid].duration for tid in inst.tasks)
    return {"status": solver.StatusName(status), "mk": int(mk_val), "sec": sec,
            "start": start, "assign": assign,
            "bound": float(solver.BestObjectiveBound())}


def solve_agg(inst: Instance, time_limit: float, workers: int):
    groups = groups_of(inst)
    m = cp_model.CpModel()
    horizon = int(sum(t.duration for t in inst.tasks.values()))
    s = {tid: m.NewIntVar(0, horizon, f"s{tid}") for tid in inst.tasks}
    choose = {}
    by_group = defaultdict(list)
    for tid, t in inst.tasks.items():
        elig = eligible_groups(inst, groups, tid)
        lits = []
        for g in elig:
            lit = m.NewBoolVar(f"b{tid}_{g}")
            choose[(tid, g)] = lit
            lits.append(lit)
            by_group[g].append(m.NewOptionalIntervalVar(
                s[tid], t.duration, s[tid] + t.duration, lit, f"iv{tid}_{g}"))
        m.AddExactlyOne(lits)
    for g, (_, members) in enumerate(groups):
        if by_group[g]:
            m.AddCumulative(by_group[g], [1] * len(by_group[g]), len(members))
    for tid, t in inst.tasks.items():
        for p in t.predecessors:
            m.Add(s[tid] >= s[p] + inst.tasks[p].duration)
    mk = m.NewIntVar(0, horizon, "mk")
    m.AddMaxEquality(mk, [s[tid] + inst.tasks[tid].duration for tid in inst.tasks])
    for g, (_, members) in enumerate(groups):
        terms = [inst.tasks[tid].duration * choose[(tid, g)]
                 for tid in inst.tasks if (tid, g) in choose]
        if terms:
            m.Add(sum(terms) <= len(members) * mk)
    m.Minimize(mk)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = 0
    t0 = time.perf_counter()
    status = solver.Solve(m)
    sec = time.perf_counter() - t0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": solver.StatusName(status), "mk": None, "sec": sec,
                "start": {}, "assign": {}, "check": None, "bound": None}
    start = {tid: int(solver.Value(s[tid])) for tid in inst.tasks}
    # 组内贪心落人（区间着色）
    free = {g: {w: 0 for w in members} for g, (_, members) in enumerate(groups)}
    assign = {}
    for tid in sorted(inst.tasks, key=lambda x: (start[x], x)):
        g = next(g for (tt, g), lit in choose.items() if tt == tid and solver.Value(lit))
        dur = inst.tasks[tid].duration
        avail = [w for w in groups[g][1] if free[g][w] <= start[tid]]
        if not avail:
            raise RuntimeError(f"{inst.name}: 组 {g} 无可开工工人")
        w = min(avail, key=lambda x: (free[g][x], x))
        free[g][w] = start[tid] + dur
        assign[tid] = w
    mk_val = max(start[tid] + inst.tasks[tid].duration for tid in inst.tasks)
    return {"status": solver.StatusName(status), "mk": int(mk_val), "sec": sec,
            "start": start, "assign": assign,
            "bound": float(solver.BestObjectiveBound())}


def check(inst: Instance, r) -> str | None:
    if r["mk"] is None:
        return None
    for tid, t in inst.tasks.items():
        w = r["assign"].get(tid)
        if w is None:
            return f"task {tid} unassigned"
        if not inst.resources[w].can_do(t.skill, t.level):
            return f"task {tid}: worker {w} lacks {t.skill}:{t.level}"
    spans = defaultdict(list)
    for tid, w in r["assign"].items():
        spans[w].append((r["start"][tid], r["start"][tid] + inst.tasks[tid].duration))
    for w, sp in spans.items():
        sp.sort()
        for a, b in zip(sp, sp[1:]):
            if b[0] < a[1]:
                return f"worker {w} overlap"
    for tid, t in inst.tasks.items():
        for p in t.predecessors:
            if r["start"][tid] < r["start"][p] + inst.tasks[p].duration:
                return f"precedence {p}->{tid}"
    if max(r["start"][tid] + inst.tasks[tid].duration for tid in inst.tasks) != r["mk"]:
        return "makespan mismatch"
    return None


def run(shards: int, shard: int, time_limit: float, workers: int) -> None:
    files = select()
    files = [f for i, f in enumerate(files) if i % shards == shard]
    out = RES / f"imopse_cmp_s{shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["inst"] + "|" + json.loads(line)["model"])
    print(f"shard {shard}/{shards}: {len(files)} instances -> {out}", flush=True)
    with out.open("a", encoding="utf-8") as fh:
        for f in files:
            inst = parse_def(f)
            groups = groups_of(inst)
            for model, fn in (("base", solve_base), ("compact", solve_agg)):
                key = inst.name + "|" + model
                if key in done:
                    continue
                try:
                    r = fn(inst, time_limit, workers)
                except Exception as exc:
                    r = {"status": "ERROR", "mk": None, "sec": 0.0,
                         "start": {}, "assign": {}, "check": str(exc)}
                err = check(inst, r) if r["mk"] is not None else None
                row = {"inst": inst.name, "family": f.parent.name,
                       "n": inst.n_tasks, "r": inst.n_resources,
                       "s": inst.n_skills, "ng": len(groups), "model": model,
                       "status": r["status"], "mk": r["mk"],
                       "bound": r.get("bound"), "sec": round(r["sec"], 3),
                       "check": err}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"{inst.name:>12s} {model:>7s} {r['status']:>8s} "
                      f"mk={r['mk']} {r['sec']:6.2f}s", flush=True)


def summarize() -> None:
    rows = []
    for p in sorted(glob.glob(str(RES / "imopse_cmp_s*.jsonl"))):
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    best = {}
    for r in rows:
        k = (r["family"], r["inst"], r["model"])
        if k not in best or (r["mk"] is not None and
                             (best[k]["mk"] is None or r["mk"] < best[k]["mk"])):
            best[k] = r
    rows = list(best.values())
    fams = sorted({r["family"] for r in rows})
    paired = defaultdict(dict)
    for r in rows:
        paired[(r["family"], r["inst"])][r["model"]] = r
    ok = [v for v in paired.values() if "base" in v and "compact" in v]
    comp = [v for v in ok if v["base"]["mk"] is not None and v["compact"]["mk"] is not None]
    dd = [100.0 * (v["compact"]["mk"] - v["base"]["mk"]) / v["base"]["mk"] for v in comp]

    def cert(v, model):
        return v[model]["status"] == "OPTIMAL"

    lines = ["% auto-generated by scripts/mslib_external_imopse.py",
             "\\small", "\\setlength{\\tabcolsep}{3.5pt}",
             "\\begin{tabular}{lrrrrrr}", "\\toprule",
             "Family & $n$ & $r/g$ med. & certified b/a & better/tie/worse & "
             "$\\Delta$ mean (\\%) & max s \\\\",
             "\\midrule"]
    for fam in fams:
        vs = [v for v in ok if v["base"]["family"] == fam]
        if not vs:
            continue
        rc = [v for v in vs if v["base"]["mk"] is not None and v["compact"]["mk"] is not None]
        d = [100.0 * (v["compact"]["mk"] - v["base"]["mk"]) / v["base"]["mk"] for v in rc]
        cb = sum(1 for v in vs if cert(v, "base")) / len(vs) * 100
        cc = sum(1 for v in vs if cert(v, "compact")) / len(vs) * 100
        ratio = st.median([v["base"]["r"] / max(v["base"]["ng"], 1) for v in vs])
        lines.append(
            f"{fam} & {len(vs)} & {ratio:.2f} & {cb:.0f}/{cc:.0f} & "
            f"{sum(1 for x in d if x < -1e-9)}/{sum(1 for x in d if abs(x) <= 1e-9)}/"
            f"{sum(1 for x in d if x > 1e-9)} & "
            f"{('+' if st.mean(d) >= 0 else '')}{st.mean(d):.2f} & "
            f"{max(v['base']['sec'] for v in vs):.2f} \\\\")
    cb = sum(1 for v in ok if cert(v, "base")) / len(ok) * 100
    cc = sum(1 for v in ok if cert(v, "compact")) / len(ok) * 100
    lines += ["\\midrule",
              f"All & {len(ok)} & & {cb:.0f}/{cc:.0f} & "
              f"{sum(1 for x in dd if x < -1e-9)}/{sum(1 for x in dd if abs(x) <= 1e-9)}/"
              f"{sum(1 for x in dd if x > 1e-9)} & "
              f"{('+' if st.mean(dd) >= 0 else '')}{st.mean(dd):.2f} & \\\\",
              "\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_imopse.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    mac = ["% auto-generated by scripts/mslib_external_imopse.py"]
    nc = [v for v in ok if v["base"]["family"] == "NoConstr"]
    ncd = [100.0 * (v["compact"]["mk"] - v["base"]["mk"]) / v["base"]["mk"]
           for v in nc if v["base"]["mk"] is not None and v["compact"]["mk"] is not None]
    vals = {"ImopseN": len(ok),
            "ImopseNGroupsMed": f"{st.median([v['base']['r'] / max(v['base']['ng'], 1) for v in ok]):.2f}",
            "ImopseCertBase": f"{cb:.1f}", "ImopseCertCmp": f"{cc:.1f}",
            "ImopseBetter": sum(1 for x in dd if x < -1e-9),
            "ImopseEqual": sum(1 for x in dd if abs(x) <= 1e-9),
            "ImopseWorse": sum(1 for x in dd if x > 1e-9),
            "ImopseDelta": f"{st.mean(dd):+.2f}" if dd else "--",
            "ImopseBoth": len(dd),
            "ImopseBaseOnly": sum(1 for v in ok if v["base"]["mk"] is not None
                                  and v["compact"]["mk"] is None),
            "ImopseCmpOnly": sum(1 for v in ok if v["base"]["mk"] is None
                                 and v["compact"]["mk"] is not None),
            "ImopseNeither": sum(1 for v in ok if v["base"]["mk"] is None
                                 and v["compact"]["mk"] is None),
            "ImopseCheckFail": sum(1 for v in ok if v["base"].get("check") or v["compact"].get("check")),
            "ImopseR": max(v["base"]["r"] for v in ok),
            "ImopseNMax": max(v["base"]["n"] for v in ok),
            "ImopseNcN": len(nc),
            "ImopseNcRatio": f"{st.median([v['base']['r'] / max(v['base']['ng'], 1) for v in nc]):.1f}" if nc else "--",
            "ImopseNcCertBase": f"{100.0 * sum(1 for v in nc if cert(v, 'base')) / max(len(nc), 1):.0f}",
            "ImopseNcCertCmp": f"{100.0 * sum(1 for v in nc if cert(v, 'compact')) / max(len(nc), 1):.0f}",
            "ImopseNcDelta": f"{st.mean(ncd):+.2f}" if ncd else "--",
            "ImopseNcGain": f"{-st.mean(ncd):.2f}" if ncd else "--"}
    for k, v in vals.items():
        mac.append(f"\\providecommand{{\\{k}}}{{{v}}}")
    (OUT / "numbers_imopse.tex").write_text("\n".join(mac) + "\n", encoding="utf-8")
    print(f"iMOPSE: {len(ok)} pairs, cert {cb:.1f}->{cc:.1f}, "
          f"better/tie/worse {sum(1 for x in dd if x < -1e-9)}/"
          f"{sum(1 for x in dd if abs(x) <= 1e-9)}/{sum(1 for x in dd if x > 1e-9)}, "
          f"delta {st.mean(dd):+.2f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--time", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize()
    else:
        run(args.shards, args.shard, args.time, args.workers)


if __name__ == "__main__":
    main()
