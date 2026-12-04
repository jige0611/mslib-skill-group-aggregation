"""独立证书审计：对已证 OPTIMAL 的小算例，用 HiGHS 在 mk-1 上验不可行。

对每个算例，时间索引 MILP 只问“是否存在 C_max <= mk-1 的排程”：
- INFEASIBLE：独立证明了 mk 是下界，与聚合模型的证书一致；
- FEASIBLE：会构成反例（不应发生）；
- UNKNOWN：预算内未判定。

用法：
    python scripts/mslib_cert_audit.py --n 50 --time 60
输出：
    results/cert_audit/mslib4_cert_audit.jsonl
    paper_mslib/generated/tab_cert_audit.tex
    paper_mslib/generated/numbers_cert.tex
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from msrcpsp.mslib import group_resources, parse_msrcp  # noqa: E402
from mslib_milp import solve_milp  # noqa: E402
from mslib_paper_tables import load, dedup  # noqa: E402

OUT = ROOT / "paper_mslib" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results" / "cert_audit"
RES.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data/mslib/v2_2"


def critical_path(inst) -> int:
    indeg = {t: 0 for t in inst.duration}
    for t, vs in inst.successors.items():
        for v in vs:
            indeg[v] += 1
    stack = [t for t in inst.duration if indeg[t] == 0]
    topo = []
    while stack:
        u = stack.pop()
        topo.append(u)
        for v in inst.successors[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    es = {t: 0 for t in inst.duration}
    for t in topo:
        for v in inst.successors[t]:
            es[v] = max(es[v], es[t] + inst.duration[t])
    return max(es[t] + inst.duration[t] for t in inst.duration)


def instance_path(name: str, d: int) -> Path:
    return DATA / f"MSLIB{d}" / f"{name}.msrcp"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--time", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rmax", type=int, default=20)
    ap.add_argument("--nontrivial", action="store_true",
                    help="只审计公开下界未闭合的算例（mk = BKS > LB）")
    args = ap.parse_args()

    pats = ["results/mslib1_cmp_strat.jsonl", "results/mslib2_cmp_strat.jsonl",
            "results/mslib3_cmp_strat.jsonl", "results/mslib4_cmp_s*.jsonl",
            "results/mslib5_cmp.jsonl"]
    rows = []
    for p in pats:
        rows += load(glob.glob(str(ROOT / p)))
    rows = dedup(rows)
    if args.nontrivial:
        # 公开下界无法闭合的算例：聚合模型达到 BKS，但 LB < BKS。
        # 在这些算例上审计 mk-1 才是在检验真正的证书，而不是复核已发布的界。
        # 只取 MSLIB4，保证正文与表标题的“MSLIB4”说法成立。
        cand = [r for r in rows if r.get("check") is None
                and r.get("mk") is not None and r.get("bks") is not None
                and r.get("lb") is not None and r["mk"] == r["bks"]
                and r["bks"] > r["lb"] and r["r"] <= args.rmax
                and "_Set4_" in r["inst"]]
    else:
        cand = [r for r in rows if r.get("status") == "OPTIMAL"
                and r.get("check") is None and r.get("mk") is not None
                and r["r"] <= args.rmax]
    # 优先小工作力、短算例；同一算例只取一次
    cand.sort(key=lambda r: (r["r"], r["n"], r["inst"]))
    seen, chosen = set(), []
    for r in cand:
        if r["inst"] in seen:
            continue
        seen.add(r["inst"])
        chosen.append(r)
        if len(chosen) >= args.n:
            break
    if not chosen:
        raise SystemExit("没有可审计的算例")

    out = RES / "mslib4_cert_audit.jsonl"
    out.write_text("", encoding="utf-8")
    records = []
    for i, r in enumerate(chosen, 1):
        name = r["inst"]
        d = int(name.split("_Set")[1].split("_")[0])
        f = instance_path(name, d)
        inst = parse_msrcp(f)
        cp = critical_path(inst)
        t0 = time.perf_counter()
        res = solve_milp(inst, time_limit=args.time, workers=args.workers,
                         lower_bound=None, upper_bound=r["mk"] - 1, feasibility=True)
        sec = time.perf_counter() - t0
        rec = {"inst": name, "d": d, "n": inst.n_tasks, "r": inst.n_resources,
               "g": len(group_resources(inst)), "mk": r["mk"], "lb": r.get("lb"),
               "cp": cp, "ub": r["mk"] - 1, "status": res.status,
               "sec": round(sec, 3),
               "nontrivial": bool(r.get("lb") is None or r["mk"] > r["lb"])}
        records.append(rec)
        print(f"[{i:2d}/{len(chosen)}] {name:>24s} r={inst.n_resources:3d} "
              f"mk={r['mk']:3d} cp={cp:3d} -> {res.status:>10s} {sec:6.2f}s",
              flush=True)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    infeas = [x for x in records if x["status"] == "INFEASIBLE"]
    unknown = [x for x in records if x["status"] == "UNKNOWN"]
    feasible = [x for x in records if x["status"] not in ("INFEASIBLE", "UNKNOWN")]
    secs = [x["sec"] for x in records]
    nontrivial = [x for x in records if x["nontrivial"]]
    resource = [x for x in records if x["cp"] < x["mk"]]
    resource_inf = [x for x in infeas if x["cp"] < x["mk"]]
    nontrivial_inf = [x for x in infeas if x["nontrivial"]]

    lines = ["% auto-generated by scripts/mslib_cert_audit.py",
             "\\small", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{lrrrr}", "\\toprule",
             "Audit outcome & instances & share (\\%) & median s & max s \\\\",
             "\\midrule",
             f"HiGHS proves infeasible at $C_{{\\max}}\\le mk-1$ & {len(infeas)} & "
             f"{100.0 * len(infeas) / len(records):.1f} & "
             f"{st.median([x['sec'] for x in infeas]) if infeas else 0:.2f} & "
             f"{max((x['sec'] for x in infeas), default=0):.2f} \\\\",
             f"\\quad of which critical path $<mk$ (resource-driven) & {len(resource_inf)} & "
             f"{100.0 * len(resource_inf) / len(infeas) if infeas else 0:.1f} & & \\\\",
             f"\\quad of which public LB $<mk$ & {len(nontrivial_inf)} & "
             f"{100.0 * len(nontrivial_inf) / len(infeas) if infeas else 0:.1f} & & \\\\",
             f"Timeout (no verdict) & {len(unknown)} & "
             f"{100.0 * len(unknown) / len(records):.1f} & -- & -- \\\\",
             f"Feasible at $mk-1$ (would be a contradiction) & {len(feasible)} & "
             f"{100.0 * len(feasible) / len(records):.1f} & -- & -- \\\\",
             "\\midrule",
             f"All audited & {len(records)} & 100.0 & {st.median(secs):.2f} & {max(secs):.2f} \\\\",
             "\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_cert_audit.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    mac = ["% auto-generated by scripts/mslib_cert_audit.py"]
    vals = {"CertAuditN": len(records), "CertAuditInfeas": len(infeas),
            "CertAuditUnknown": len(unknown), "CertAuditFeas": len(feasible),
            "CertAuditNontrivial": len(nontrivial), "CertAuditResource": len(resource),
            "CertAuditMedSec": f"{st.median(secs):.2f}",
            "CertAuditMaxSec": f"{max(secs):.2f}",
            "CertAuditRMax": max(x["r"] for x in records)}
    for k, v in vals.items():
        mac.append(f"\\providecommand{{\\{k}}}{{{v}}}")
    (OUT / "numbers_cert.tex").write_text("\n".join(mac) + "\n", encoding="utf-8")
    print(f"audit {len(records)}: infeasible {len(infeas)}, unknown {len(unknown)}, "
          f"feasible {len(feasible)}; median {st.median(secs):.2f}s")


if __name__ == "__main__":
    main()
