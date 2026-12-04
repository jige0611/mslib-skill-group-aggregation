"""同预算启发式对照：team-aware 多起点 SGS（parallel/serial + FBI）vs 两种 CP-SAT。

协议与主实验一致：10 s/算例、不注入下界。启发式天然不产生证书，
因此“认证率”一列恒为 0；表的作用是把 gap 与 certificate 两个维度放在一起。

用法（仓库根）：
    python scripts/mslib_heuristic_cmp.py --run --time 10 --procs 8
    python scripts/mslib_heuristic_cmp.py --summarize

输出：
    results/heuristic/mslib_heur_*.jsonl
    paper_mslib/generated/tab_heur.tex
    paper_mslib/generated/numbers_heur.tex
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msrcpsp.mslib import MslibInstance, MslibResult, check_schedule, parse_msrcp  # noqa: E402

SUBSETS = ["MSLIB1", "MSLIB2", "MSLIB3", "MSLIB4", "MSLIB5"]
SAMPLE = {"MSLIB1": 300, "MSLIB2": 300, "MSLIB3": 300, "MSLIB4": 1000, "MSLIB5": 19}


def load_bks() -> Dict[str, int]:
    out: Dict[str, int] = {}
    path = ROOT / "data/mslib/mslib_all_bks.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                out[Path(str(row["instance"])).stem] = int(float(row["makespan"]))
            except (KeyError, TypeError, ValueError):
                pass
    return out


def topo(inst: MslibInstance) -> List[int]:
    indeg = {t: 0 for t in inst.duration}
    for t, ss in inst.successors.items():
        for u in ss:
            indeg[u] += 1
    q = [t for t in sorted(inst.duration) if indeg[t] == 0]
    order: List[int] = []
    while q:
        t = q.pop(0)
        order.append(t)
        for u in inst.successors[t]:
            indeg[u] -= 1
            if indeg[u] == 0:
                q.append(u)
    if len(order) != len(inst.duration):
        raise RuntimeError(f"{inst.name}: precedence graph is not acyclic")
    return order


def ranks(inst: MslibInstance, order: List[int]) -> Dict[int, int]:
    rank: Dict[int, int] = {}
    for t in reversed(order):
        rank[t] = inst.duration[t] + max((rank[u] for u in inst.successors[t]), default=0)
    return rank


def descendants(inst: MslibInstance, order: List[int]) -> Dict[int, set]:
    desc: Dict[int, set] = {}
    for t in reversed(order):
        s: set = set()
        for u in inst.successors[t]:
            s.add(u)
            s |= desc[u]
        desc[t] = s
    return desc


def preds_of(inst: MslibInstance) -> Dict[int, List[int]]:
    pred: Dict[int, List[int]] = {t: [] for t in inst.duration}
    for t, ss in inst.successors.items():
        for u in ss:
            pred[u].append(t)
    return pred


def skill_workers(inst: MslibInstance) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {s: [] for s in range(1, inst.n_skills + 1)}
    for w, skills in inst.masters.items():
        for s in skills:
            out[s].append(w)
    return out


def match_task(
    inst: MslibInstance,
    need: Dict[int, int],
    avail: List[int],
    rule: str,
    rng: random.Random,
    busy: Dict[int, List[Tuple[int, int]]],
) -> Optional[Dict[int, List[int]]]:
    """把任务的技能槽匹配到可用工人；Kuhn 匹配避免贪心死锁。"""
    slots = [s for s, c in need.items() for _ in range(c)]
    cand: Dict[int, List[int]] = {}
    for i, s in enumerate(slots):
        ws = [w for w in avail if s in inst.masters[w]]
        if rule == "scarce":
            ws.sort(key=lambda w: (len(inst.masters[w]), rng.random()))
        elif rule == "flex":
            ws.sort(key=lambda w: (-len(inst.masters[w]), rng.random()))
        elif rule == "load":
            ws.sort(key=lambda w: (sum(e - s2 for s2, e in busy[w]), rng.random()))
        else:
            rng.shuffle(ws)
        cand[i] = ws
    match: Dict[int, int] = {}  # worker -> slot

    def dfs(i: int, seen: set) -> bool:
        for w in cand[i]:
            if w in seen:
                continue
            seen.add(w)
            if w not in match or dfs(match[w], seen):
                match[w] = i
                return True
        return False

    for i in sorted(range(len(slots)), key=lambda x: len(cand[x])):
        if not dfs(i, set()):
            return None
    out: Dict[int, List[int]] = {}
    for w, i in match.items():
        out.setdefault(slots[i], []).append(w)
    return out


def sgs(
    inst: MslibInstance,
    order: List[int],
    rule: str,
    rng: random.Random,
    succ: Dict[int, List[int]],
    pred: Dict[int, List[int]],
    sw: Dict[int, List[int]],
) -> Tuple[Dict[int, int], Dict[int, List[Tuple[int, int]]], int]:
    """Serial SGS：按 order 逐个排，选最早可行开工时间与工人。"""
    start: Dict[int, int] = {}
    assign: Dict[int, List[Tuple[int, int]]] = {}
    busy: Dict[int, List[Tuple[int, int]]] = {w: [] for w in inst.masters}

    def free(w: int, s: int, e: int) -> bool:
        return all(not (s < e2 and s2 < e) for s2, e2 in busy[w])

    for t in order:
        est = max((start[p] + inst.duration[p] for p in pred[t]), default=0)
        need = inst.demand[t]
        chosen: Optional[Dict[int, List[int]]] = None
        while chosen is None:
            avail = [w for w in inst.masters if free(w, est, est + inst.duration[t])]
            chosen = match_task(inst, need, avail, rule, rng, busy)
            if chosen is not None:
                break
            ends = [e2 for w in inst.masters for s2, e2 in busy[w]
                    if s2 < est + inst.duration[t] and est < e2]
            est = max(est + 1, min(ends) if ends else est + 1)
            if est > 10_000:
                raise RuntimeError(f"{inst.name}: SGS failed to place task {t}")
        start[t] = est
        assign[t] = [(s, w) for s in need for w in chosen[s]]
        for s, ws in chosen.items():
            for w in ws:
                busy[w].append((est, est + inst.duration[t]))
    mk = max(start[t] + inst.duration[t] for t in inst.duration)
    return start, assign, mk


def mirror(
    inst: MslibInstance,
    start: Dict[int, int],
    mk: int,
) -> Dict[int, int]:
    return {t: mk - (start[t] + inst.duration[t]) for t in inst.duration}


def fbi(
    inst: MslibInstance,
    order: List[int],
    rule: str,
    rng: random.Random,
    succ: Dict[int, List[int]],
    pred: Dict[int, List[int]],
    sw: Dict[int, List[int]],
) -> Tuple[Dict[int, int], Dict[int, List[Tuple[int, int]]], int]:
    """Forward-backward improvement：右对齐一次，再按新顺序左对齐。"""
    s1, a1, mk1 = sgs(inst, order, rule, rng, succ, pred, sw)
    # reverse precedence and time
    rev_succ = pred
    rev_pred = succ
    s2, _, _ = sgs(inst, order[::-1], rule, rng, rev_succ, rev_pred, sw)
    mk2 = max(s2[t] + inst.duration[t] for t in inst.duration)
    mirrored = mirror(inst, s2, mk2)
    order2 = sorted(order, key=lambda t: mirrored[t])
    s3, a3, mk3 = sgs(inst, order2, rule, rng, succ, pred, sw)
    if mk3 < mk1:
        return s3, a3, mk3
    return s1, a1, mk1


def build_order(
    inst: MslibInstance,
    rank: Dict[int, int],
    desc: Dict[int, set],
    pred: Dict[int, List[int]],
    rule: str,
    rng: random.Random,
    noise: float,
) -> List[int]:
    """优先级规则 + Kahn，保证生成的顺序是拓扑序。"""
    tasks = list(inst.duration)
    indeg = {t: len(pred[t]) for t in tasks}
    ready = [t for t in tasks if indeg[t] == 0]
    order: List[int] = []
    while ready:
        if rule == "spt":
            t = min(ready, key=lambda x: (inst.duration[x], rng.random()))
        elif rule == "mts":
            t = min(ready, key=lambda x: (-len(desc[x]), rng.random()))
        elif rule == "random":
            t = ready[rng.randrange(len(ready))]
        else:  # lft / grpw
            t = min(ready, key=lambda x: (-rank[x] * (1.0 + noise * rng.random()),
                                          rng.random()))
        ready.remove(t)
        order.append(t)
        for u in inst.successors[t]:
            indeg[u] -= 1
            if indeg[u] == 0:
                ready.append(u)
    if len(order) != len(tasks):
        raise RuntimeError(f"{inst.name}: precedence graph is not acyclic")
    return order


def run_one(path: str, time_limit: float, seed: int) -> dict:
    inst = parse_msrcp(path)
    bks = load_bks().get(inst.name)
    order0 = topo(inst)
    rank = ranks(inst, order0)
    desc = descendants(inst, order0)
    pred = preds_of(inst)
    sw = skill_workers(inst)
    rng = random.Random(seed)
    rules = ["lft", "spt", "mts", "grpw", "random"]
    res_rules = ["scarce", "flex", "load", "random"]
    deadline = time.perf_counter() + time_limit
    best: Optional[Tuple[int, Dict[int, int], Dict[int, List[Tuple[int, int]]], str]] = None
    it = 0
    while time.perf_counter() < deadline:
        rule = rules[it % len(rules)]
        rr = res_rules[(it // len(rules)) % len(res_rules)]
        order = build_order(inst, rank, desc, pred, rule, rng, noise=0.25)
        s, a, mk = fbi(inst, order, rr, rng, inst.successors, pred, sw)
        it += 1
        if best is None or mk < best[0]:
            best = (mk, s, a, f"{rule}/{rr}")
    mk, start, assign, used = best  # type: ignore[misc]
    chk = check_schedule(
        inst, MslibResult(name=inst.name, status="FEASIBLE", makespan=mk,
                          bound=None, elapsed=time_limit, start=start, assign=assign)
    )
    gap = None if not bks else 100.0 * (mk - bks) / bks
    return {
        "inst": inst.name,
        "subset": path.split("MSLIB")[-1][0] if "MSLIB" in path else "?",
        "mk": mk,
        "bks": bks,
        "gap": gap,
        "reached_bks": bool(bks is not None and mk <= bks),
        "valid": chk is None,
        "check": chk,
        "sec": time_limit,
        "iters": it,
        "rule": used,
    }


def pick_files() -> List[Tuple[str, str]]:
    """从 CP-SAT 结果里取实例名，保证启发式与 CP-SAT 完全配对。"""
    sources = {
        "MSLIB1": ["results/mslib1_cmp_strat.jsonl"],
        "MSLIB2": ["results/mslib2_cmp_strat.jsonl"],
        "MSLIB3": ["results/mslib3_cmp_strat.jsonl"],
        "MSLIB4": ["results/mslib4_cmp_s*.jsonl"],
        "MSLIB5": ["results/mslib5_cmp.jsonl"],
    }
    out: List[Tuple[str, str]] = []
    for subset, pats in sources.items():
        names = set()
        for p in pats:
            for path in glob.glob(str(ROOT / p)):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            names.add(json.loads(line)["inst"])
        names = sorted(names)
        n = min(SAMPLE[subset], len(names))
        stride = max(1, len(names) // n)
        chosen = names[::stride][:n]
        for name in chosen:
            out.append((str(ROOT / f"data/mslib/v2_2/{subset}/{name}.msrcp"), subset))
    return out


def run(args: argparse.Namespace) -> None:
    outdir = ROOT / "results/heuristic"
    outdir.mkdir(parents=True, exist_ok=True)
    files = pick_files()
    print(f"instances {len(files)}  procs {args.procs}  time {args.time}s", flush=True)
    outpath = outdir / f"mslib_heur_t{args.time:g}.jsonl"
    done = 0
    t0 = time.perf_counter()
    with open(outpath, "w", encoding="utf-8") as f, \
            ProcessPoolExecutor(max_workers=args.procs) as ex:
        futs = {ex.submit(run_one, p, args.time, args.seed + i): (p, s)
                for i, (p, s) in enumerate(files)}
        for fut in as_completed(futs):
            row = fut.result()
            row["subset"] = futs[fut][1]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done += 1
            if done % 50 == 0:
                el = time.perf_counter() - t0
                print(f"{done}/{len(files)}  {el/60:.1f} min", flush=True)
    print(f"wrote {outpath} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


def summarize(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from mslib_paper_tables import dedup, load  # noqa: E402

    hp = sorted(glob.glob(str(ROOT / "results/heuristic/mslib_heur_t*.jsonl")))
    hrows = []
    for p in hp:
        with open(p, encoding="utf-8") as f:
            hrows += [json.loads(l) for l in f if l.strip()]
    hby = {r["inst"]: r for r in hrows}

    pats = ["results/mslib1_base_strat.jsonl", "results/mslib1_cmp_strat.jsonl",
            "results/mslib2_base_strat.jsonl", "results/mslib2_cmp_strat.jsonl",
            "results/mslib3_base_strat.jsonl", "results/mslib3_cmp_strat.jsonl",
            "results/mslib4_full_s*.jsonl", "results/mslib4_cmp_s*.jsonl",
            "results/mslib5_base.jsonl", "results/mslib5_cmp.jsonl"]
    crows = []
    for p in pats:
        crows += load(glob.glob(str(ROOT / p)))
    crows = dedup(crows)
    cby = {}
    for r in crows:
        cby[(r["inst"], r.get("model", "base"))] = r

    def agg(rows: List[dict], model: str) -> dict:
        gaps, cert, feas, bksh = [], 0, 0, 0
        for r in rows:
            mk = r.get("mk")
            if mk is None:
                continue
            feas += 1
            b = r.get("bks")
            if b:
                gaps.append(100.0 * (mk - b) / b)
                if mk <= b:
                    bksh += 1
            if model == "heur":
                pass
            else:
                if r.get("status") == "OPTIMAL" or (r.get("lb") is not None and mk == r["lb"]):
                    cert += 1
        n = len(rows)
        return {
            "n": n, "feas": 100.0 * feas / n if n else 0.0,
            "bks": 100.0 * bksh / n if n else 0.0,
            "gap": st.fmean(gaps) if gaps else float("nan"),
            "med": st.median(gaps) if gaps else float("nan"),
            "cert": 100.0 * cert / n if n else 0.0,
        }

    def fmt(x: float, nd: int = 2) -> str:
        return "--" if x != x else f"{x:+.{nd}f}"

    lines = [
        "% auto-generated by scripts/mslib_heuristic_cmp.py",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{SGS-PR (10\,s)} & \multicolumn{2}{c}{Resource-indexed} & \multicolumn{2}{c}{Aggregated} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Subset & $n$ & gap & cert & gap & cert & gap & cert \\",
        r"\midrule",
    ]
    nums = {}
    for subset in ["All"] + SUBSETS:
        if subset == "All":
            hsel = [hby[k] for k in hby]
            bsel = [cby[(k, "base")] for k in hby if (k, "base") in cby]
            csel = [cby[(k, "compact")] for k in hby if (k, "compact") in cby]
        else:
            hsel = [r for r in hrows if r["subset"] == subset]
            names = {r["inst"] for r in hsel}
            bsel = [cby[(k, "base")] for k in names if (k, "base") in cby]
            csel = [cby[(k, "compact")] for k in names if (k, "compact") in cby]
        h = agg(hsel, "heur")
        b = agg(bsel, "base")
        c = agg(csel, "compact")
        nums[subset] = (h, b, c)
        lines.append(
            f"{subset} & {len(hsel)} & {fmt(h['gap'])} & {h['cert']:.1f} & "
            f"{fmt(b['gap'])} & {b['cert']:.1f} & {fmt(c['gap'])} & {c['cert']:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "paper_mslib/generated"
    (out / "tab_heur.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    h, b, c = nums["All"]
    h4, _, c4 = nums["MSLIB4"]
    macros = [
        f"\\newcommand{{\\HeurN}}{{{h['n']}}}",
        f"\\newcommand{{\\HeurFeas}}{{{h['feas']:.1f}}}",
        f"\\newcommand{{\\HeurReach}}{{{h['bks']:.1f}}}",
        f"\\newcommand{{\\HeurGap}}{{{fmt(h['gap'])}}}",
        f"\\newcommand{{\\HeurMedGap}}{{{fmt(h['med'])}}}",
        f"\\newcommand{{\\HeurBaseGap}}{{{fmt(b['gap'])}}}",
        f"\\newcommand{{\\HeurAggGap}}{{{fmt(c['gap'])}}}",
        f"\\newcommand{{\\HeurBaseCert}}{{{b['cert']:.1f}}}",
        f"\\newcommand{{\\HeurAggCert}}{{{c['cert']:.1f}}}",
        f"\\newcommand{{\\HeurBaseReach}}{{{b['bks']:.1f}}}",
        f"\\newcommand{{\\HeurAggReach}}{{{c['bks']:.1f}}}",
        f"\\newcommand{{\\HeurFourGap}}{{{fmt(h4['gap'])}}}",
        f"\\newcommand{{\\HeurFourReach}}{{{h4['bks']:.1f}}}",
        f"\\newcommand{{\\HeurFourAggGap}}{{{fmt(c4['gap'])}}}",
        f"\\newcommand{{\\HeurFourAggCert}}{{{c4['cert']:.1f}}}",
    ]
    (out / "numbers_heur.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
    print("heuristic", h)
    print("base", b)
    print("agg", c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--time", type=float, default=10.0)
    ap.add_argument("--procs", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.run:
        run(args)
    if args.summarize:
        summarize(args)


if __name__ == "__main__":
    main()
