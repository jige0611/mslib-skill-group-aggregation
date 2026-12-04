"""把 results/mslib*.jsonl 导出为论文用的 LaTeX 片段（唯一数值来源，避免手抄）。

用法：
    python scripts/mslib_paper_tables.py --out paper_mslib/generated

输出：
    numbers.tex      标量宏（各数据集认证率、gap、配对差、等价性违规数）
    tab_main.tex     主表：数据集 × 模型（n / 认证率 / 达 BKS / gap）
    tab_paired.tex   配对比较（按资源桶）
    tab_diag.tex     r × ng 结构诊断（紧凑模型）
    tab_seed.tex     单算例耗时与加速比极值

数据集从算例名 `MSLIB_Set<d>_...` 推断；模型取自行内 model 字段。
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

BUCKETS = (("$r\\le16$", 16), ("$17$--$40$", 40), ("$41$--$80$", 80), (">80", 10 ** 9))

# 正文表格的权威算例集：统一 10 s / 2 线程的配对运行。
# 故意排除 mslib4_cmp_improve3（60 s 改进模式）与 mslib4_cvar_*（策略变体），
# 以及 mslib3_scale_*（单独在 tab_scale 中报告），否则预算不再一致。
MAIN_PATTERNS = [
    "results/mslib1_base_strat.jsonl",
    "results/mslib1_cmp_strat.jsonl",
    "results/mslib2_base_strat.jsonl",
    "results/mslib2_cmp_strat.jsonl",
    "results/mslib3_base_strat.jsonl",
    "results/mslib3_cmp_strat.jsonl",
    "results/mslib4_full_s*.jsonl",
    "results/mslib4_cmp_s*.jsonl",
    "results/mslib5_base.jsonl",
    "results/mslib5_cmp.jsonl",
]


def load(patterns):
    rows = []
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def dedup(rows):
    """同一算例同一模型多次运行，保留 makespan 最小（同则取更快）的那次。"""
    best = {}
    for r in rows:
        key = (r["inst"], r.get("model", "base"))
        prev = best.get(key)
        if prev is None:
            best[key] = r
            continue
        a, b = r.get("mk"), prev.get("mk")
        if a is not None and (b is None or a < b or (a == b and r.get("sec", 0) < prev.get("sec", 0))):
            best[key] = r
    return list(best.values())


def ds_of(name):
    m = re.match(r"MSLIB_Set(\d)_", name)
    if not m:
        raise ValueError(f"无法从算例名推断子集（期望 MSLIB_Set<d>_...）：{name}")
    return int(m.group(1))


def proven(r):
    return r.get("status") == "OPTIMAL" or r.get("lb_closed")


def gap(r):
    if r.get("mk") is None or not r.get("bks"):
        return None
    return 100.0 * (r["mk"] - r["bks"]) / r["bks"]


def bucket(r):
    for label, hi in BUCKETS:
        if r["r"] <= hi:
            return label
    return BUCKETS[-1][0]


def fmt(x, nd=1, sign=False):
    if x is None:
        return "--"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def fmtc(x, nd=1, sign=False):
    """表格单元用：负数放进数学模式，避免文字模式的连字符减号。"""
    s = fmt(x, nd, sign)
    return f"${s[0]}${s[1:]}" if s.startswith("-") else s


def summarize(rows):
    g = [gap(r) for r in rows if gap(r) is not None]
    return {
        "n": len(rows),
        "prov": sum(1 for r in rows if proven(r)),
        "lb": sum(1 for r in rows if r.get("lb_closed")),
        "opt": sum(1 for r in rows if r.get("status") == "OPTIMAL"),
        "bks": sum(1 for r in rows if r.get("mk") is not None and r.get("bks") and r["mk"] == r["bks"]),
        "beat": sum(1 for r in rows if r.get("mk") is not None and r.get("bks") and r["mk"] < r["bks"]),
        "bad": sum(1 for r in rows if r.get("check")),
        "none": sum(1 for r in rows if r.get("mk") is None),
        "gmean": st.mean(g) if g else None,
        "gmed": st.median(g) if g else None,
        "gp90": sorted(g)[int(0.9 * (len(g) - 1))] if g else None,
        "sec": st.median([r["sec"] for r in rows]) if rows else None,
        "fast": sum(1 for r in rows if r.get("sec", 999) < 1.0),
    }


def dataset_stats(root="data/mslib/v2_2"):
    """只读 Workforce Module，统计每个数据集的规模与不同技能集合数 ng。"""
    out = {}
    for d in range(1, 6):
        files = sorted(Path(root, f"MSLIB{d}").rglob("*.msrcp"))
        # 官方 v2.2 存档里含一个重复副本 "MSLIB_Set2_3563 copy"，不计入算例数
        files = [f for f in files if "copy" not in f.stem.lower()]
        if not files:
            continue
        ns, rs, ss, gs = [], [], [], []
        bad = 0
        for f in files:
            try:
                raw = [x.strip() for x in f.read_text(encoding="utf-8", errors="ignore").splitlines()]
                idx = {}
                for i, l in enumerate(raw):
                    if l.startswith("\\*"):
                        idx[l.replace("\\*", "").replace("*\\", "").strip()] = i
                j = idx["Project Module"] + 1
                while not raw[j]:
                    j += 1
                n, r, s = (int(v) for v in raw[j].split()[:3])
                k, rows = idx["Workforce Module"] + 1, []
                while len(rows) < r and k < len(raw):
                    t = raw[k].split()
                    if len(t) == s:
                        rows.append(tuple(t))
                    k += 1
                if len(rows) != r:
                    raise ValueError(f"{f.name}: Workforce Module 解析到 {len(rows)} 行，应为 {r}")
                ng = len({x for x in rows if any(v != "0" for v in x)})
            except Exception as exc:
                bad += 1
                print(f"[warn] {f.name}: {exc}", flush=True)
                continue
            ns.append(n); rs.append(r); ss.append(s); gs.append(ng)
        if ns:
            out[d] = {"n_files": len(files), "bad": bad,
                      "n_act": [min(ns), max(ns)],
                      "n_res": [min(rs), max(rs)],
                      "n_skills": [min(ss), max(ss)],
                      "n_groups": [min(gs), max(gs)],
                      "ng_med": st.median(gs),
                      "r_med": st.median(rs)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default=",".join(MAIN_PATTERNS))
    ap.add_argument("--out", default="paper_mslib/generated")
    ap.add_argument("--dataset-stats", action="store_true", help="额外扫描算例文件生成数据集描述表")
    ap.add_argument("--refresh-stats", action="store_true", help="忽略缓存，重新扫描算例文件")
    args = ap.parse_args()

    raw = dedup(load([p.strip() for p in args.pattern.split(",") if p.strip()]))
    bad = [r for r in raw if r.get("check")]
    if bad:
        raise SystemExit(f"{len(bad)} 行未通过独立校验，拒绝生成表格；示例：{bad[:3]}")
    rows = [r for r in raw if "mk" in r]
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[ds_of(r["inst"])][r.get("model", "base")].append(r)
    for d, models in by.items():
        if d not in range(1, 6):
            raise SystemExit(f"未知子集编号 {d}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------- numbers.tex ----------
    # 用 \providecommand 输出 D1..D5 × {B,C} 全部宏，缺数据时给 "--"，保证任何时候都能编译。
    macros = ["% auto-generated by scripts/mslib_paper_tables.py -- do not edit"]
    for d in range(1, 6):
        for model in ("base", "compact"):
            tag = f"{'ABCDE'[d - 1]}{'b' if model == 'base' else 'c'}"
            rs = by.get(d, {}).get(model)
            if not rs:
                vals = {"N": "--", "Prov": "--", "ProvCnt": "--", "LbCnt": "--", "OptCnt": "--",
                        "Bks": "--", "Beat": "--", "Gap": "--", "GapMed": "--", "GapP": "--", "Bad": "--"}
            else:
                s = summarize(rs)
                vals = {"N": s["n"], "Prov": f"{pct(s['prov'], s['n']):.1f}", "ProvCnt": s["prov"],
                        "LbCnt": s["lb"], "OptCnt": s["opt"], "Bks": f"{pct(s['bks'], s['n']):.1f}",
                        "Beat": s["beat"], "Gap": fmt(s["gmean"], 2, True),
                        "GapMed": fmt(s["gmed"], 2, True), "GapP": fmt(s["gp90"], 2, True), "Bad": s["bad"]}
            for k, v in vals.items():
                macros.append(f"\\providecommand{{\\{k}{tag}}}{{{v}}}")

    # ---------- 配对比较 ----------
    paired = {}
    for d in sorted(by):
        b = {r["inst"]: r for r in by[d].get("base", [])}
        c = {r["inst"]: r for r in by[d].get("compact", [])}
        pairs = [(b[k], c[k]) for k in c if k in b and b[k].get("mk") is not None and c[k].get("mk") is not None]
        if not pairs:
            continue
        dd = [100.0 * (y["mk"] - x["mk"]) / x["mk"] for x, y in pairs]
        viol = [(x["inst"], x["mk"], y["mk"]) for x, y in pairs
                if proven(x) and proven(y) and x["mk"] != y["mk"]]
        paired[d] = {
            "n": len(pairs),
            "better": sum(1 for v in dd if v < -1e-9),
            "equal": sum(1 for v in dd if abs(v) <= 1e-9),
            "worse": sum(1 for v in dd if v > 1e-9),
            "dmean": st.mean(dd), "dmed": st.median(dd),
            "gb": st.mean([g for g in (gap(x) for x, _ in pairs) if g is not None]),
            "gc": st.mean([g for g in (gap(y) for _, y in pairs) if g is not None]),
            "pb": pct(sum(1 for x, _ in pairs if proven(x)), len(pairs)),
            "pc": pct(sum(1 for _, y in pairs if proven(y)), len(pairs)),
            "kb": pct(sum(1 for x, _ in pairs if x.get("bks") and x["mk"] == x["bks"]), len(pairs)),
            "kc": pct(sum(1 for _, y in pairs if y.get("bks") and y["mk"] == y["bks"]), len(pairs)),
            "viol": len(viol), "viol_ex": viol[:3],
        }
    for d in range(1, 6):
        p = paired.get(d)
        L = "ABCDE"[d - 1]
        vals = ({"PairN": "--", "PairBetter": "--", "PairEqual": "--", "PairWorse": "--",
                 "PairDelta": "--", "PairDeltaMed": "--", "PairGapBase": "--",
                 "PairGapCmp": "--", "PairProvBb": "--", "PairProvBc": "--",
                 "PairBksBb": "--", "PairBksBc": "--", "EquivViol": "--"} if not p else
                {"PairN": p["n"], "PairBetter": p["better"], "PairEqual": p["equal"],
                 "PairWorse": p["worse"], "PairDelta": fmt(p["dmean"], 2, True),
                 "PairDeltaMed": fmt(p["dmed"], 2, True), "PairGapBase": fmt(p["gb"], 2, True),
                 "PairGapCmp": fmt(p["gc"], 2, True), "PairProvBb": f"{p['pb']:.1f}",
                 "PairProvBc": f"{p['pc']:.1f}", "PairBksBb": f"{p['kb']:.1f}",
                 "PairBksBc": f"{p['kc']:.1f}", "EquivViol": p["viol"]})
        for k, v in vals.items():
            macros.append(f"\\providecommand{{\\{k}{L}}}{{{v}}}")
    (out / "numbers.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # ---------- tab_main.tex ----------
    # 认证拆成三个通道：CP-SAT 自证 OPTIMAL、命中公开下界、二者任一。
    # 两个模型分面板，避免一行的列数过多。
    cells = {}
    for d in sorted(by):
        b = {r["inst"]: r for r in by[d].get("base", [])}
        c = {r["inst"]: r for r in by[d].get("compact", [])}
        keys = [k for k in c if k in b and b[k].get("mk") is not None and c[k].get("mk") is not None]
        if not keys:
            continue
        cells[d] = {"n": len(keys),
                    "base": summarize([b[k] for k in keys]),
                    "compact": summarize([c[k] for k in keys])}

    def _cell(s, key, nd=1):
        if key == "n":
            return str(s["n"])
        if key == "bks":
            return f"{pct(s['bks'], s['n']):.1f}"
        if key == "either":
            return f"{pct(s['prov'], s['n']):.1f}"
        if key == "opt":
            return f"{pct(s['opt'], s['n']):.1f}"
        if key == "lb":
            return f"{pct(s['lb'], s['n']):.1f}"
        if key == "gap":
            return fmtc(s["gmean"], 2, True)
        raise KeyError(key)

    def _bold(d, model, key):
        other = "compact" if model == "base" else "base"
        if d not in cells:
            return "--"
        if key == "lb" and d == 5:  # MSLIB5 没有公布下界
            return "n/a"
        a, b = cells[d][model], cells[d][other]
        if key in ("n",):
            return _cell(a, key)
        va = {"opt": a["opt"], "lb": a["lb"], "either": a["prov"], "bks": a["bks"]}.get(key)
        vb = {"opt": b["opt"], "lb": b["lb"], "either": b["prov"], "bks": b["bks"]}.get(key)
        if key == "gap":
            va, vb = a["gmean"], b["gmean"]
            better = va is not None and (vb is None or va < vb)
        else:
            better = va is not None and (vb is None or va > vb)
        txt = _cell(a, key)
        return f"\\textbf{{{txt}}}" if better else txt

    lines = ["% auto-generated by scripts/mslib_paper_tables.py (paired intersection)",
             "\\small", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{lrrrrrr}", "\\toprule",
             " & & \\multicolumn{3}{c}{Certified} & & \\\\",
             "\\cmidrule(lr){3-5}",
             "Subset & $n$ & OPT & $=$LB & either & $=$BKS & gap \\\\", "\\midrule"]
    for model, label in (("base", "Resource-indexed"), ("compact", "Skill-group aggregated")):
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{label}}}}} \\\\")
        for d in sorted(cells):
            lines.append(f"MSLIB{d} & {_bold(d, model, 'n')} & {_bold(d, model, 'opt')} & "
                         f"{_bold(d, model, 'lb')} & {_bold(d, model, 'either')} & "
                         f"{_bold(d, model, 'bks')} & {_bold(d, model, 'gap')} \\\\")
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}"]
    (out / "tab_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- tab_paired.tex ----------
    lines = ["% auto-generated by scripts/mslib_paper_tables.py",
             "\\begin{tabular}{llrrrrr}", "\\toprule",
             "Subset & Workers & $n$ & better/tie/worse & $\\Delta$ mean (\\%) & base gap & aggr. gap \\\\",
             "\\midrule"]
    for d in sorted(by):
        b = {r["inst"]: r for r in by[d].get("base", [])}
        c = {r["inst"]: r for r in by[d].get("compact", [])}
        pairs = [(b[k], c[k]) for k in c if k in b and b[k].get("mk") is not None and c[k].get("mk") is not None]
        for label, _ in BUCKETS:
            sub = [(x, y) for x, y in pairs if bucket(x) == label]
            if not sub:
                continue
            dd = [100.0 * (y["mk"] - x["mk"]) / x["mk"] for x, y in sub]
            gb = st.mean([g for g in (gap(x) for x, _ in sub) if g is not None])
            gc = st.mean([g for g in (gap(y) for _, y in sub) if g is not None])
            be = sum(1 for v in dd if v < -1e-9)
            eq = sum(1 for v in dd if abs(v) <= 1e-9)
            wo = sum(1 for v in dd if v > 1e-9)
            lines.append(f"MSLIB{d} & {label} & {len(sub)} & {be}/{eq}/{wo} & "
                         f"{fmtc(st.mean(dd), 2, True)} & {fmtc(gb, 2, True)} & {fmtc(gc, 2, True)} \\\\")
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}"]
    (out / "tab_paired.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- tab_diag.tex ----------
    # 只保留非空的 g 列；每格给出 算例数；认证率/中位 gap。
    gl = [("$g\\le4$", 4), ("$g5$--$8$", 8), ("$g9$--$16$", 16)]
    lines = ["% auto-generated by scripts/mslib_paper_tables.py",
             "\\begin{tabular}{lrrr}", "\\toprule",
             "Workers & " + " & ".join(x for x, _ in gl) + " \\\\", "\\midrule"]
    for d in sorted(by):
        rs = by[d].get("compact") or by[d].get("base") or []
        if not rs:
            continue
        for label, _ in BUCKETS:
            cells, any_cell = [], False
            for gi, (_, hi) in enumerate(gl):
                lo = gl[gi - 1][1] if gi else 0
                cell = [r for r in rs if bucket(r) == label and r.get("ng") is not None
                        and lo < r["ng"] <= hi]
                if cell:
                    any_cell = True
                    gg = [g for g in (gap(r) for r in cell) if g is not None]
                    cells.append(f"{len(cell)}: {pct(sum(1 for r in cell if proven(r)), len(cell)):.0f}/"
                                 f"{fmtc(st.median(gg) if gg else None, 1, True)}")
                else:
                    cells.append("--")
            if any_cell:
                lines.append(f"MSLIB{d}, {label} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}"]
    (out / "tab_diag.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- tab_datasets.tex ----------
    if args.dataset_stats:
        cache = out / "dataset_stats.json"
        if cache.exists() and not args.refresh_stats:
            sts = {int(k): v for k, v in json.loads(cache.read_text(encoding="utf-8")).items()}
        else:
            sts = dataset_stats()
            if sts:
                cache.write_text(json.dumps(sts, indent=2), encoding="utf-8")
            else:
                print("WARNING: data/mslib/v2_2 not found; skipping dataset statistics "
                      "and keeping the existing tab_datasets.tex. Download MSLIB v2.2 "
                      "or keep the cached generated/dataset_stats.json.")
        if sts:
            lines = ["% auto-generated by scripts/mslib_paper_tables.py --dataset-stats",
                     "\\begin{tabular}{lrrrrrr}", "\\toprule",
                     "Subset & Instances & Activities & Workers $r$ & Skills $s$ & Skill sets $g$ "
                     "& $r_{\\mathrm{med}}/g_{\\mathrm{med}}$ \\\\",
                     "\\midrule"]
            for d, s in sts.items():
                def rng(v):
                    return f"{v[0]}" if v[0] == v[1] else f"{v[0]}--{v[1]}"
                lines.append(
                    f"MSLIB{d} & {s['n_files']} & {rng(s['n_act'])} & "
                    f"{rng(s['n_res'])} & {rng(s['n_skills'])} & "
                    f"{rng(s['n_groups'])} & "
                    f"{s['r_med'] / max(s['ng_med'], 1):.1f} \\\\")
            lines += ["\\bottomrule", "\\end{tabular}"]
            (out / "tab_datasets.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
            print("数据集统计：", json.dumps(sts, ensure_ascii=False))

    # ---------- tab_scale.tex（大工作力算例的模型规模效应） ----------
    sb_p, sc_p = Path("results/mslib3_scale_base.jsonl"), Path("results/mslib3_scale_cmp.jsonl")
    if sb_p.exists() and sc_p.exists():
        sb = {r["inst"]: r for r in load([str(sb_p)])}
        sc = {r["inst"]: r for r in load([str(sc_p)])}
        keys = sorted(k for k in sc if k in sb)
        if keys:
            lines = ["% auto-generated by scripts/mslib_paper_tables.py",
                     "\\begin{tabular}{llrrrrr}", "\\toprule",
                     "Instance & Workers $r$ & BKS & Base (s) & Aggr. (s) & Speed-up \\\\", "\\midrule"]
            ratios = []
            for k in keys:
                a, b = sb[k], sc[k]
                ratio = a["sec"] / b["sec"] if b["sec"] else None
                if ratio:
                    ratios.append(ratio)
                lines.append(f"\\texttt{{{k.replace('_', chr(92) + '_')}}} & {a['r']} & {a.get('bks')} & "
                             f"{a['sec']:.2f} & {b['sec']:.2f} & "
                             + (f"$\\times${ratio:.0f}" if ratio else "--") + " \\\\")
            lines += ["\\midrule",
                      f"median & & & {st.median([sb[k]['sec'] for k in keys]):.2f} & "
                      f"{st.median([sc[k]['sec'] for k in keys]):.2f} & "
                      f"$\\times${st.median(ratios):.0f} \\\\",
                      "\\bottomrule", "\\end{tabular}"]
            (out / "tab_scale.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- tab_ablation.tex（紧凑模型的组件消融） ----------
    abl_files = [("Full", "results/abl_full.jsonl"),
                 ("No unit exp.", "results/abl_nounit.jsonl"),
                 ("No energy cuts", "results/abl_nocut.jsonl"),
                 ("Neither", "results/abl_neither.jsonl")]
    if all(Path(p).exists() for _, p in abl_files):
        dmap = {label: {r["inst"]: r for r in dedup(load([p]))} for label, p in abl_files}
        common = set.intersection(*(set(v) for v in dmap.values()))
        lines = ["% auto-generated by scripts/mslib_paper_tables.py",
                 "\\begin{tabular}{lrrrrr}", "\\toprule",
                 "Variant & $n$ & Certified (\\%) & $=$BKS (\\%) & gap mean (\\%) & gap med. (\\%) \\\\",
                 "\\midrule"]
        tag_of = {"Full": "Full", "No unit exp.": "NoUnit",
                  "No energy cuts": "NoCut", "Neither": "Neither"}
        abl_macros = []
        for label, _ in abl_files:
            s = summarize([dmap[label][k] for k in sorted(common)])
            lines.append(f"{label} & {s['n']} & {pct(s['prov'], s['n']):.1f} & "
                         f"{pct(s['bks'], s['n']):.1f} & {fmtc(s['gmean'], 2, True)} & "
                         f"{fmtc(s['gmed'], 2, True)} \\\\")
            t = tag_of[label]
            abl_macros.append(f"\\providecommand{{\\AblProv{t}}}{{{pct(s['prov'], s['n']):.1f}}}")
            abl_macros.append(f"\\providecommand{{\\AblBks{t}}}{{{pct(s['bks'], s['n']):.1f}}}")
            abl_macros.append(f"\\providecommand{{\\AblGap{t}}}{{{fmt(s['gmean'], 2, True)}}}")
            abl_macros.append(f"\\providecommand{{\\AblGapMed{t}}}{{{fmt(s['gmed'], 2, True)}}}")
        abl_macros.append(f"\\providecommand{{\\AblN}}{{{len(common)}}}")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (out / "tab_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        with (out / "numbers.tex").open("a", encoding="utf-8") as fh:
            fh.write("\n".join(abl_macros) + "\n")

    # ---------- tab_mslib5.tex（19 个 categorical 逐实例） ----------
    p5b, p5c = Path("results/mslib5_base.jsonl"), Path("results/mslib5_cmp.jsonl")
    if p5b.exists() and p5c.exists():
        b5 = {r["inst"]: r for r in dedup(load([str(p5b)]))}
        c5 = {r["inst"]: r for r in dedup(load([str(p5c)]))}
        keys = sorted((k for k in c5 if k in b5), key=lambda s: int(s.rsplit("_", 1)[-1]))
        if keys:
            lines = ["% auto-generated by scripts/mslib_paper_tables.py",
                     "\\small", "\\setlength{\\tabcolsep}{4pt}",
                     "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
                     "Instance & $n$ & $r$ & $g$ & BKS & Base mk & Base s & Aggr. mk & Aggr. s \\\\",
                     "\\midrule"]
            for k in keys:
                a, z = b5[k], c5[k]
                name = k.replace("MSLIB_Set5_", "Set5\\_")
                bm = "\\textbf{" + str(z["mk"]) + "}" if (z.get("mk") is not None and a.get("mk") is not None
                                                          and z["mk"] < a["mk"]) else str(z.get("mk"))
                lines.append(f"\\texttt{{{name}}} & {a['n']} & {a['r']} & {a['ng']} & {a['bks']} & "
                             f"{a.get('mk')} & {a['sec']:.2f} & {bm} & {z['sec']:.2f} \\\\")
            lines += ["\\bottomrule", "\\end{tabular}"]
            (out / "tab_mslib5.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

            ns = [b5[k]["n"] for k in keys]
            rs = [b5[k]["r"] for k in keys]
            ss = [b5[k]["s"] for k in keys]
            gs = [b5[k]["ng"] for k in keys]
            s7 = next((k for k in keys if k.endswith("_7")), None)
            mac5 = [
                f"\\providecommand{{\\MsFiveNMin}}{{{min(ns)}}}",
                f"\\providecommand{{\\MsFiveNMax}}{{{max(ns)}}}",
                f"\\providecommand{{\\MsFiveRMin}}{{{min(rs)}}}",
                f"\\providecommand{{\\MsFiveRMax}}{{{max(rs)}}}",
                f"\\providecommand{{\\MsFiveSMin}}{{{min(ss)}}}",
                f"\\providecommand{{\\MsFiveSMax}}{{{max(ss)}}}",
                f"\\providecommand{{\\MsFiveGMin}}{{{min(gs)}}}",
                f"\\providecommand{{\\MsFiveGMax}}{{{max(gs)}}}",
                f"\\providecommand{{\\MsFiveCheap}}{{{sum(1 for k in keys if c5[k]['sec'] < 1.0)}}}",
                f"\\providecommand{{\\MsFiveBaseMedSec}}{{{st.median([b5[k]['sec'] for k in keys]):.2f}}}",
                f"\\providecommand{{\\MsFiveCmpMedSec}}{{{st.median([c5[k]['sec'] for k in keys]):.2f}}}",
                f"\\providecommand{{\\MsFiveCmpMaxSec}}{{{max(c5[k]['sec'] for k in keys):.2f}}}",
            ]
            if s7:
                a, z = b5[s7], c5[s7]
                gain = 100.0 * (a["bks"] - z["mk"]) / a["bks"]
                mac5 += [
                    f"\\providecommand{{\\SetFiveSevenN}}{{{a['n']}}}",
                    f"\\providecommand{{\\SetFiveSevenR}}{{{a['r']}}}",
                    f"\\providecommand{{\\SetFiveSevenG}}{{{a['ng']}}}",
                    f"\\providecommand{{\\SetFiveSevenBks}}{{{a['bks']}}}",
                    f"\\providecommand{{\\SetFiveSevenBaseMk}}{{{a['mk']}}}",
                    f"\\providecommand{{\\SetFiveSevenBaseSec}}{{{a['sec']:.2f}}}",
                    f"\\providecommand{{\\SetFiveSevenCmpMk}}{{{z['mk']}}}",
                    f"\\providecommand{{\\SetFiveSevenCmpSec}}{{{z['sec']:.2f}}}",
                    f"\\providecommand{{\\SetFiveSevenGain}}{{{gain:.1f}}}",
                ]
            with (out / "numbers.tex").open("a", encoding="utf-8") as fh:
                fh.write("\n".join(mac5) + "\n")

    # ---------- 终端摘要 ----------
    print(f"写入 {out}（{len(rows)} 行）")
    for d in sorted(by):
        for model in ("base", "compact"):
            rs = by[d].get(model)
            if rs:
                s = summarize(rs)
                print(f"  MSLIB{d} {model:>7s}: n={s['n']:5d} 认证 {pct(s['prov'], s['n']):5.1f}% "
                      f"(LB {s['lb']}) 达BKS {pct(s['bks'], s['n']):5.1f}% "
                      f"gap {fmt(s['gmean'], 2, True)}/{fmt(s['gmed'], 2, True)} 校验失败 {s['bad']}")
        if d in paired:
            p = paired[d]
            print(f"    配对 {p['n']}: 优{p['better']}/平{p['equal']}/劣{p['worse']} "
                  f"Δ{p['dmean']:+.2f}% gap {p['gb']:+.2f}→{p['gc']:+.2f} 违规 {p['viol']}")


if __name__ == "__main__":
    main()
