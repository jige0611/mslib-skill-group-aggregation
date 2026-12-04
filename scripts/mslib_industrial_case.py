"""worked example：Set4_2286（25 -> 24 的已证改进）的池负荷与工人级甘特图。

遵循论文主实验协议：10 s、2 线程、不注入公开下界。

用法：
    python scripts/mslib_industrial_case.py

输出：
    paper_mslib/generated/fig_pool_load.pdf
    paper_mslib/generated/fig_gantt_worker.pdf
    paper_mslib/generated/tab_industrial.tex
    paper_mslib/generated/numbers_industrial.tex
    results/industrial/mslib4_2286_schedule.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msrcpsp.mslib import (  # noqa: E402
    check_schedule, group_resources, parse_msrcp, solve_msrcp_compact,
)

OUT = ROOT / "paper_mslib" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results" / "industrial"
RES.mkdir(parents=True, exist_ok=True)

INST = ROOT / "data/mslib/v2_2/MSLIB4/MSLIB_Set4_2286.msrcp"
NAME = "MSLIB_Set4_2286"


def solve(inst):
    # 与第 5 节协议一致：10 s、2 线程、不注入公开下界。
    for seed in (3, 5, 0, 1, 2, 4):
        r = solve_msrcp_compact(inst, time_limit=10.0, workers=2,
                                lower_bound=None, random_seed=seed)
        err = check_schedule(inst, r) if r.makespan is not None else None
        if r.status == "OPTIMAL" and r.makespan == 24 and err is None:
            return r, seed
    raise SystemExit("Set4_2286 未在 10 s / 2 线程 / 无下界协议内复现已证最优 24")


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


def main() -> None:
    inst = parse_msrcp(INST)
    res, seed = solve(inst)

    groups = group_resources(inst)
    gid = {w: g for g, (_, members) in enumerate(groups) for w in members}
    p_val = defaultdict(int)  # (t, g) -> workers
    for t, lst in res.assign.items():
        for _, w in lst:
            p_val[(t, gid[w])] += 1

    used = sorted({w for lst in res.assign.values() for _, w in lst})
    busy = sum(inst.duration[t] * len(lst) for t, lst in res.assign.items())
    util = 100.0 * busy / (res.makespan * inst.n_resources)
    concurrency = defaultdict(int)
    for t, lst in res.assign.items():
        for tau in range(res.start[t], res.start[t] + inst.duration[t]):
            concurrency[tau] += len(lst)
    peak = max(concurrency.values()) if concurrency else 0
    total_work = sum(inst.duration[t] * sum(inst.demand[t].values()) for t in inst.duration)

    payload = {
        "inst": NAME, "n": inst.n_tasks, "r": inst.n_resources,
        "s": inst.n_skills, "ng": len(groups), "bks": 25, "lb": 24,
        "mk": res.makespan, "status": res.status, "sec": round(res.elapsed, 3),
        "seed": seed, "n_workers_used": len(used),
        "utilisation_pct": round(util, 1), "peak_concurrency": peak,
        "total_work": total_work, "cp": critical_path(inst),
        "groups": [{"g": g + 1, "skills": list(key), "size": len(members),
                    "members": members} for g, (key, members) in enumerate(groups)],
        "start": {str(t): res.start[t] for t in inst.duration},
        "assign": {str(t): [[j, w] for j, w in lst] for t, lst in res.assign.items()},
    }
    (RES / "mslib4_2286_schedule.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- 组级负荷曲线（每个技能池的忙工人数） ----------------
    colors = plt.get_cmap("tab10")
    horizon = res.makespan
    load = {g: [0] * horizon for g in range(len(groups))}
    for t in inst.duration:
        dur = inst.duration[t]
        s = res.start[t]
        for g in range(len(groups)):
            p = p_val.get((t, g), 0)
            if p:
                for tau in range(s, s + dur):
                    load[g][tau] += p
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    xs = list(range(horizon))
    for g, (key, members) in enumerate(groups):
        ax.step(xs, load[g], where="post", color=colors(g % 10), linewidth=1.4,
                label=f"$G_{{{g + 1}}}$ capacity {len(members)}")
    ax.set_xlim(0, horizon)
    ax.set_ylim(0, max(len(m) for _, m in groups) + 2)
    ax.set_xlabel("time", fontsize=8)
    ax.set_ylabel("busy workers", fontsize=8)
    ax.set_title("Pool load of the certified optimum: busy workers per skill pool",
                 fontsize=8.5)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, loc="upper right", frameon=True, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_pool_load.pdf")
    fig.savefig(OUT / "fig_pool_load.png", dpi=200)
    plt.close(fig)
    for suffix in ("pdf", "png"):
        stale = OUT / f"fig_gantt_group.{suffix}"
        if stale.exists():
            stale.unlink()

    # ---------------- 工人级甘特 ----------------
    order = [w for _, members in groups for w in sorted(members)]
    ypos = {w: i for i, w in enumerate(order)}
    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    for t in sorted(inst.duration, key=lambda x: (res.start[x], x)):
        for j, w in res.assign.get(t, []):
            g = gid[w]
            ax.barh(ypos[w], inst.duration[t], left=res.start[t], height=0.78,
                    color=colors(g % 10), edgecolor="black", linewidth=0.25,
                    alpha=0.92)
            if inst.duration[t] >= 3:
                ax.text(res.start[t] + inst.duration[t] / 2, ypos[w], str(t),
                        ha="center", va="center", fontsize=4.2, color="black")
    # 组分隔线
    acc = 0
    for g, (_, members) in enumerate(groups):
        acc += len(members)
        if g < len(groups) - 1:
            ax.axhline(acc - 0.5, color="0.2", linewidth=1.0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"W{w}" for w in order], fontsize=4.5)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("time", fontsize=8)
    ax.set_title(f"Worker-level Gantt of the certified optimum (makespan {res.makespan})",
                 fontsize=8.5)
    ax.tick_params(axis="x", labelsize=7)
    handles = [Patch(facecolor=colors(g % 10), edgecolor="black",
                     label=f"G{g + 1} (skills {{{','.join(map(str, key))}}})")
               for g, (key, _) in enumerate(groups)]
    ax.legend(handles=handles, fontsize=6.5, loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig_gantt_worker.pdf")
    fig.savefig(OUT / "fig_gantt_worker.png", dpi=200)
    plt.close(fig)

    # ---------------- 表与宏 ----------------
    lines = ["% auto-generated by scripts/mslib_industrial_case.py",
             "\\begin{tabular}{lrrrrrr}", "\\toprule",
             "Instance & $n$ & $r$ & groups $g$ & BKS & certified $C_{\\max}$ & workers used \\\\",
             "\\midrule",
             f"\\texttt{{Set4\\_2286}} & {inst.n_tasks} & {inst.n_resources} & {len(groups)} & "
             f"25 & \\textbf{{{res.makespan}}} & {len(used)} \\\\",
             "\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_industrial.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    mac = ["% auto-generated by scripts/mslib_industrial_case.py"]
    vals = {
        "IndN": inst.n_tasks, "IndR": inst.n_resources, "IndS": inst.n_skills,
        "IndG": len(groups), "IndBks": 25, "IndLb": 24, "IndMk": res.makespan,
        "IndSec": f"{res.elapsed:.2f}", "IndUsed": len(used),
        "IndUtil": f"{util:.1f}", "IndPeak": peak, "IndSeed": seed,
        "IndCp": critical_path(inst),
        "IndGmin": min(len(m) for _, m in groups),
        "IndGmax": max(len(m) for _, m in groups),
    }
    for k, v in vals.items():
        mac.append(f"\\providecommand{{\\{k}}}{{{v}}}")
    (OUT / "numbers_industrial.tex").write_text("\n".join(mac) + "\n", encoding="utf-8")

    print(f"{NAME}: {res.status} mk={res.makespan} in {res.elapsed:.2f}s (seed {seed}); "
          f"groups={len(groups)} used={len(used)}/{inst.n_resources} util={util:.1f}% peak={peak}")


if __name__ == "__main__":
    main()
