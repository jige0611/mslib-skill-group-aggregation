"""汇总 MSLIB 扫描结果：按模型/资源规模分桶统计认证率、达 BKS 率、gap 分布。

用法：
    python scripts/mslib_report.py results/mslib4_full_s*.jsonl
    python scripts/mslib_report.py results/mslib4_cmp_*.jsonl --base results/mslib4_full_s*.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def fill_structure(rows, data_dir):
    """旧结果文件可能缺 ng 字段：从算例文件补齐 n/r/s/ng。"""
    if not data_dir:
        return rows
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from msrcpsp.mslib import group_resources, parse_msrcp

    meta = {}
    for f in Path(data_dir).rglob("*.msrcp"):
        inst = parse_msrcp(f)
        meta[inst.name] = {"n": inst.n_tasks, "r": inst.n_resources,
                           "s": inst.n_skills, "ng": len(group_resources(inst))}
    for r in rows:
        m = meta.get(r["inst"])
        if m:
            for k, v in m.items():
                r.setdefault(k, v)
            for k, v in m.items():
                if r.get(k) is None:
                    r[k] = v
    return rows


def load(patterns):
    rows = []
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def dedup(rows):
    best = {}
    for r in rows:
        key = (r["inst"], r.get("model", "base"))
        prev = best.get(key)
        # 同一算例多次运行：保留 makespan 更小（更优）的那次
        if prev is None or (r.get("mk") is not None and (prev.get("mk") is None or r["mk"] < prev["mk"])):
            best[key] = r
    return list(best.values())


def bucket(r):
    x = r["r"]
    if x <= 16:
        return "r<=16"
    if x <= 40:
        return "17-40"
    if x <= 80:
        return "41-80"
    return "r>80"


def summarize(rows, title):
    print(f"\n=== {title} (n={len(rows)}) ===")
    if not rows:
        return
    proven = sum(1 for r in rows if r.get("status") == "OPTIMAL" or r.get("lb_closed"))
    closed = sum(1 for r in rows if r.get("lb_closed"))
    infeas = sum(1 for r in rows if r.get("mk") is None)
    bad = sum(1 for r in rows if r.get("check"))
    gaps = [100.0 * (r["mk"] - r["bks"]) / r["bks"] for r in rows
            if r.get("mk") is not None and r.get("bks")]
    reach = sum(1 for r in rows if r.get("mk") is not None and r.get("bks") and r["mk"] == r["bks"])
    beat = sum(1 for r in rows if r.get("mk") is not None and r.get("bks") and r["mk"] < r["bks"])
    print(f"证明最优/LB闭合 {proven} ({100*proven/len(rows):.1f}%)  其中 LB 闭合 {closed}"
          f" | 达 BKS {reach} ({100*reach/len(rows):.1f}%) | 刷新 BKS {beat}"
          f" | 校验失败 {bad} | 无解 {infeas}")
    if gaps:
        print(f"gap vs BKS: mean {st.mean(gaps):+.2f}%  median {st.median(gaps):+.2f}%  "
              f"p90 {sorted(gaps)[int(0.9*(len(gaps)-1))]:+.2f}%  max {max(gaps):+.2f}%")

    groups = defaultdict(list)
    for r in rows:
        groups[bucket(r)].append(r)
    print(f"{'bucket':>8s} {'n':>5s} {'proven%':>8s} {'=BKS%':>7s} {'gap_mean':>9s} {'gap_med':>8s}")
    for b in ("r<=16", "17-40", "41-80", "r>80"):
        g = groups.get(b)
        if not g:
            continue
        gs = [100.0 * (r["mk"] - r["bks"]) / r["bks"] for r in g if r.get("mk") is not None and r.get("bks")]
        pr = sum(1 for r in g if r.get("status") == "OPTIMAL" or r.get("lb_closed"))
        rc = sum(1 for r in g if r.get("mk") is not None and r.get("bks") and r["mk"] == r["bks"])
        gm = f"{st.mean(gs):+.2f}" if gs else "-"
        gd = f"{st.median(gs):+.2f}" if gs else "-"
        print(f"{b:>8s} {len(g):5d} {100*pr/len(g):7.1f}% {100*rc/len(g):6.1f}% {gm:>9s} {gd:>8s}")


def gbucket(ng):
    if ng is None:
        return None
    if ng <= 4:
        return "g<=4"
    if ng <= 8:
        return "g5-8"
    if ng <= 16:
        return "g9-16"
    return "g>16"


def proven(r):
    return r.get("status") == "OPTIMAL" or r.get("lb_closed")


def diagnos(rows, title):
    """结构 → 可证性诊断：资源池规模 r 与技能组数 ng 如何影响认证率与 gap。"""
    rows = [r for r in rows if r.get("bks") and r.get("mk") is not None]
    if not rows:
        return
    print(f"\n=== 结构诊断：{title} (n={len(rows)}) ===")
    print(f"{'':>7s} " + " ".join(f"{g:>9s}" for g in ("g<=4", "g5-8", "g9-16", "g>16")))
    for rb in ("r<=16", "17-40", "41-80", "r>80"):
        cells = []
        for gb in ("g<=4", "g5-8", "g9-16", "g>16"):
            cell = [r for r in rows if bucket(r) == rb and gbucket(r.get("ng")) == gb]
            if not cell:
                cells.append(f"{'-':>9s}")
                continue
            pr = 100.0 * sum(1 for r in cell if proven(r)) / len(cell)
            gp = st.median([100.0 * (r["mk"] - r["bks"]) / r["bks"] for r in cell])
            cells.append(f"{pr:5.1f}%/{gp:+.1f}")
        print(f"{rb:>7s} " + " ".join(cells))
    print("单元格 = 认证率 / gap 中位数(%)")
    # 相关：ng 与 gap 的 Spearman（秩相关），只用未认证算例更干净
    def spearman(xs, ys):
        def rank(v):
            order = sorted(range(len(v)), key=lambda i: v[i])
            rk = [0.0] * len(v)
            i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                    j += 1
                avg = (i + j) / 2.0 + 1
                for k in range(i, j + 1):
                    rk[order[k]] = avg
                i = j + 1
            return rk
        rx, ry = rank(xs), rank(ys)
        mx, my = st.mean(rx), st.mean(ry)
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
        return num / den if den else 0.0
    gaps = [100.0 * (r["mk"] - r["bks"]) / r["bks"] for r in rows]
    print(f"Spearman(r, gap) = {spearman([r['r'] for r in rows], gaps):+.3f}   "
          f"Spearman(ng, gap) = {spearman([r['ng'] for r in rows if r.get('ng')], [g for r, g in zip(rows, gaps) if r.get('ng')]):+.3f}   "
          f"Spearman(r, ng) = {spearman([r['r'] for r in rows if r.get('ng')], [r['ng'] for r in rows if r.get('ng')]):+.3f}")
    for key in ("r", "ng"):
        got = [r for r in rows if not proven(r) and r.get(key) is not None]
        if got:
            vals = sorted({r[key] for r in got})
            print(f"未认证算例的 {key} 取值数 {len(vals)}，最小值 {vals[0]}，中位 {st.median(vals)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--base", nargs="*", default=[], help="基线模型的结果文件（用于配对比较）")
    ap.add_argument("--diag", action="store_true", help="额外输出 r×ng 结构诊断表")
    ap.add_argument("--only", default="", help="只汇总指定模型（base/compact）")
    ap.add_argument("--dir", default="", help="算例目录（补齐旧结果缺失的 n/r/s/ng）")
    args = ap.parse_args()

    rows = fill_structure(dedup(load(args.files)), args.dir)
    by_model = defaultdict(list)
    for r in rows:
        by_model[r.get("model", "base")].append(r)
    for m, rs in sorted(by_model.items()):
        if args.only and m != args.only:
            continue
        summarize(rs, f"模型 {m}")
        if args.diag:
            diagnos(rs, f"模型 {m}")

    if args.base:
        base = {r["inst"]: r for r in dedup(load(args.base))}
        for m, rs in sorted(by_model.items()):
            if m == "base":
                continue
            pairs = [(base[r["inst"]], r) for r in rs
                     if r["inst"] in base and r.get("mk") is not None
                     and base[r["inst"]].get("mk") is not None]
            if not pairs:
                continue
            d = [100.0 * (c["mk"] - b["mk"]) / b["mk"] for b, c in pairs]
            better = sum(1 for x in d if x < -1e-9)
            equal = sum(1 for x in d if abs(x) <= 1e-9)
            worse = sum(1 for x in d if x > 1e-9)
            print(f"\n=== 配对比较（{m} vs base，n={len(pairs)}） ===")
            print(f"更好 {better}  持平 {equal}  更差 {worse}  "
                  f"Δmean {st.mean(d):+.2f}%  Δmedian {st.median(d):+.2f}%")
            # 等价性检查：基线已证明最优的算例上，紧凑模型不应给出更小的值
            viol = [(b["inst"], b["mk"], c["mk"]) for b, c in pairs
                    if b.get("status") == "OPTIMAL" and c["mk"] < b["mk"]]
            print(f"等价性检查：基线 OPTIMAL 且紧凑更小 = {len(viol)}"
                  + ("" if not viol else f"  {viol[:5]}"))
            gc = [100.0 * (c["mk"] - c["bks"]) / c["bks"] for _, c in pairs if c.get("bks")]
            gb = [100.0 * (b["mk"] - b["bks"]) / b["bks"] for b, _ in pairs if b.get("bks")]
            if gc and gb:
                print(f"gap vs BKS: base mean {st.mean(gb):+.2f}% median {st.median(gb):+.2f}%  →  "
                      f"{m} mean {st.mean(gc):+.2f}% median {st.median(gc):+.2f}%")
            tiers = defaultdict(list)
            for b, c in pairs:
                tiers[bucket(b)].append((b, c))
            print(f"{'bucket':>8s} {'n':>5s} {'base_gap':>9s} {'cmp_gap':>9s} {'Δmean':>8s}")
            for t in ("r<=16", "17-40", "41-80", "r>80"):
                g = tiers.get(t)
                if not g:
                    continue
                gb_t = [100.0 * (b["mk"] - b["bks"]) / b["bks"] for b, c in g if b.get("bks")]
                gc_t = [100.0 * (c["mk"] - c["bks"]) / c["bks"] for b, c in g if c.get("bks")]
                dd = [100.0 * (c["mk"] - b["mk"]) / b["mk"] for b, c in g]
                print(f"{t:>8s} {len(g):5d} {st.mean(gb_t):+8.2f}% {st.mean(gc_t):+8.2f}% {st.mean(dd):+7.2f}%")


if __name__ == "__main__":
    main()
