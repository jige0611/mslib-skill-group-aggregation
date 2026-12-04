"""配对统计检验：Wilcoxon signed-rank + bootstrap 置信区间（纯后处理）。

读取 results/mslib*.jsonl（与表格脚本同一套去重规则），对每个数据集比较
base 与 compact 两个模型在同一算例上的结果：

  * makespan 相对差（%）的均值与 bootstrap 95% CI、Wilcoxon signed-rank p 值
  * 认证率差（百分点）的 bootstrap 95% CI
  * 达到 BKS 比例差（百分点）的 bootstrap 95% CI

输出：
  paper_mslib/generated/tab_stats.tex   论文用表
  paper_mslib/generated/wilcoxon.tex    正文标量宏（\\WdeltaA 等）

用法：
  python scripts/mslib_stats_tests.py
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from mslib_paper_tables import MAIN_PATTERNS, dedup, ds_of, load, proven  # noqa: E402

N_BOOT = 10_000
SEED = 2026
LETTERS = "ABCDE"


def pairs_of(rows):
    """按数据集构造 (base, compact) 配对，仅保留两边都有 makespan 的算例。"""
    by = {}
    for r in rows:
        by.setdefault(ds_of(r["inst"]), {}).setdefault(r.get("model", "base"), {})[r["inst"]] = r
    out = {}
    for d, md in by.items():
        b, c = md.get("base", {}), md.get("compact", {})
        keys = sorted(k for k in c if k in b and b[k].get("mk") is not None and c[k].get("mk") is not None)
        if keys:
            out[d] = [(b[k], c[k]) for k in keys]
    return out


def boot_ci(sample, rng, stat=np.mean):
    n = len(sample)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    vals = stat(sample[idx], axis=1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def ng_bucket(ng):
    if ng is None:
        return 0
    if ng <= 4:
        return 0
    if ng <= 8:
        return 1
    if ng <= 16:
        return 2
    return 3


def cluster_key(row):
    """结构参数族：工作力桶 × 技能集合数桶。"""
    r = row.get("r", 0)
    rb = 0 if r <= 16 else 1 if r <= 40 else 2 if r <= 80 else 3
    return (rb, ng_bucket(row.get("ng")))


def cluster_boot(pairs, rng):
    """按结构参数族做 cluster bootstrap（整簇重抽样，保留簇内相关）。"""
    groups = {}
    for i, (b, _) in enumerate(pairs):
        groups.setdefault(cluster_key(b), []).append(i)
    clusters = [np.array(v, dtype=np.int64) for v in groups.values()]
    rel = np.array([100.0 * (c["mk"] - b["mk"]) / b["mk"] for b, c in pairs], dtype=float)
    dc = np.array([100.0 * ((1.0 if proven(c) else 0.0) - (1.0 if proven(b) else 0.0))
                   for b, c in pairs], dtype=float)
    db = np.array([100.0 * ((1.0 if c.get("bks") and c["mk"] == c["bks"] else 0.0)
                            - (1.0 if b.get("bks") and b["mk"] == b["bks"] else 0.0))
                   for b, c in pairs], dtype=float)
    k = len(clusters)
    d_vals, c_vals, b_vals = [], [], []
    for _ in range(N_BOOT):
        pick = rng.integers(0, k, size=k)
        idx = np.concatenate([clusters[j] for j in pick])
        d_vals.append(rel[idx].mean())
        c_vals.append(dc[idx].mean())
        b_vals.append(db[idx].mean())
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return {"n_clusters": k, "dlo": ci(d_vals)[0], "dhi": ci(d_vals)[1],
            "certlo": ci(c_vals)[0], "certhi": ci(c_vals)[1],
            "bkslo": ci(b_vals)[0], "bkshi": ci(b_vals)[1]}


def analyse(pairs, rng):
    rel = np.array([100.0 * (c["mk"] - b["mk"]) / b["mk"] for b, c in pairs], dtype=float)
    cert_b = np.array([1.0 if proven(b) else 0.0 for b, _ in pairs])
    cert_c = np.array([1.0 if proven(c) else 0.0 for _, c in pairs])
    bks_b = np.array([1.0 if b.get("bks") and b["mk"] == b["bks"] else 0.0 for b, _ in pairs])
    bks_c = np.array([1.0 if c.get("bks") and c["mk"] == c["bks"] else 0.0 for _, c in pairs])

    nz = rel[np.abs(rel) > 1e-12]
    if len(nz) >= 10:
        stat, p = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        p = float(p)
    else:
        stat, p = float("nan"), float("nan")

    d_lo, d_hi = boot_ci(rel, rng)
    dc = 100.0 * (cert_c - cert_b)
    cb_lo, cb_hi = boot_ci(dc, rng)
    db = 100.0 * (bks_c - bks_b)
    bb_lo, bb_hi = boot_ci(db, rng)

    return {
        "n": len(pairs),
        "n_zero": len(pairs) - len(nz),
        "mean": float(rel.mean()),
        "med": float(np.median(rel)),
        "lo": d_lo, "hi": d_hi,
        "p": p, "stat": float(stat),
        "dcert": float(dc.mean()), "dcert_lo": cb_lo, "dcert_hi": cb_hi,
        "dbks": float(db.mean()), "dbks_lo": bb_lo, "dbks_hi": bb_hi,
    }


def holm(pvals: dict) -> dict:
    """Holm--Bonferroni 校正：对同一族（MSLIB1--5）的 5 个 Wilcoxon 检验。"""
    items = [(k, v) for k, v in pvals.items() if v == v]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def fmt_p(p):
    if p != p:
        return "--"
    if p < 1e-4:
        return r"$<10^{-4}$"
    if p < 0.001:
        mant, exp = f"{p:.1e}".split("e")
        return rf"${mant}\times10^{{{int(exp)}}}$"
    return f"{p:.3f}"


def fmt_ci(lo, hi, nd=2, sign=True):
    f = f"{{:+.{nd}f}}" if sign else f"{{:.{nd}f}}"
    return f"[{f.format(lo)}, {f.format(hi)}]"


def main() -> None:
    os.chdir(ROOT)
    rows = [r for r in dedup(load(MAIN_PATTERNS)) if "mk" in r]
    pr = pairs_of(rows)
    rng = np.random.default_rng(SEED)

    res = {d: analyse(pairs, rng) for d, pairs in sorted(pr.items())}
    hp = holm({d: res[d]["p"] for d in pr})
    for d in pr:
        res[d]["p_holm"] = hp.get(d, float("nan"))
    allp = [p for d in sorted(pr) for p in pr[d]]
    res["All"] = analyse(allp, rng)
    res["All"]["p_holm"] = float("nan")
    cres = {d: cluster_boot(pairs, rng) for d, pairs in sorted(pr.items())}
    cres["All"] = cluster_boot(allp, rng)

    out = ROOT / "paper_mslib" / "generated"
    out.mkdir(parents=True, exist_ok=True)

    # ---------- tab_stats.tex ----------
    lines = ["% auto-generated by scripts/mslib_stats_tests.py",
             r"\footnotesize", r"\setlength{\tabcolsep}{1.5pt}",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Subset & $n$ & $\Delta$ mk (\%) & $p$ & $p$ (Holm) "
             r"& $\Delta$ cert (pp) & $\Delta$ =BKS (pp) \\", r"\midrule"]
    for d in sorted(pr):
        r = res[d]
        lines.append(
            f"MSLIB{d} & {r['n']} & {r['mean']:+.2f} {fmt_ci(r['lo'], r['hi'])} & {fmt_p(r['p'])} & "
            f"{fmt_p(r['p_holm'])} & "
            f"{r['dcert']:+.1f} {fmt_ci(r['dcert_lo'], r['dcert_hi'], 1)} & "
            f"{r['dbks']:+.1f} {fmt_ci(r['dbks_lo'], r['dbks_hi'], 1)} \\\\")
    r = res["All"]
    lines += [r"\midrule",
              f"All & {r['n']} & {r['mean']:+.2f} {fmt_ci(r['lo'], r['hi'])} & {fmt_p(r['p'])} & "
              f"{fmt_p(r['p_holm'])} & "
              f"{r['dcert']:+.1f} {fmt_ci(r['dcert_lo'], r['dcert_hi'], 1)} & "
              f"{r['dbks']:+.1f} {fmt_ci(r['dbks_lo'], r['dbks_hi'], 1)} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    for i, ln in enumerate(lines):
        if ln.startswith(("MSLIB", "All &")):
            lines[i] = re.sub(r"(?<![\w${^])-(?=\d)", "$-$", ln)
    (out / "tab_stats.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- wilcoxon.tex ----------
    mac = ["% auto-generated by scripts/mslib_stats_tests.py -- do not edit"]
    for key, r in res.items():
        tag = "All" if key == "All" else LETTERS[key - 1]
        vals = {
            "n": r["n"], "nzero": r["n_zero"],
            "delta": f"{r['mean']:+.2f}", "dlo": f"{r['lo']:+.2f}", "dhi": f"{r['hi']:+.2f}",
            "med": f"{r['med']:+.2f}",
            "p": fmt_p(r["p"]),
            "pholm": fmt_p(r.get("p_holm", float("nan"))),
            "dcert": f"{r['dcert']:+.1f}", "dcertlo": f"{r['dcert_lo']:+.1f}", "dcerthi": f"{r['dcert_hi']:+.1f}",
            "dbks": f"{r['dbks']:+.1f}", "dbkslo": f"{r['dbks_lo']:+.1f}", "dbkshi": f"{r['dbks_hi']:+.1f}",
        }
        for k, v in vals.items():
            mac.append(f"\\providecommand{{\\W{k}{tag}}}{{{v}}}")
        c = cres[key]
        cvals = {"nd": c["n_clusters"],
                 "delta": f"{r['mean']:+.2f}", "dlo": f"{c['dlo']:+.2f}", "dhi": f"{c['dhi']:+.2f}",
                 "dcert": f"{r['dcert']:+.1f}", "dcertlo": f"{c['certlo']:+.1f}",
                 "dcerthi": f"{c['certhi']:+.1f}", "dbks": f"{r['dbks']:+.1f}",
                 "dbkslo": f"{c['bkslo']:+.1f}", "dbkshi": f"{c['bkshi']:+.1f}"}
        for k, v in cvals.items():
            mac.append(f"\\providecommand{{\\Wc{k}{tag}}}{{{v}}}")
    (out / "wilcoxon.tex").write_text("\n".join(mac) + "\n", encoding="utf-8")

    # 控制台摘要
    for key, r in res.items():
        name = "All" if key == "All" else f"MSLIB{key}"
        print(f"{name:8s} n={r['n']:5d} zero={r['n_zero']:5d} "
              f"delta={r['mean']:+.2f}% [{r['lo']:+.2f},{r['hi']:+.2f}] p={r['p']:.3g} "
              f"dcert={r['dcert']:+.1f}pp [{r['dcert_lo']:+.1f},{r['dcert_hi']:+.1f}] "
              f"dbks={r['dbks']:+.1f}pp [{r['dbks_lo']:+.1f},{r['dbks_hi']:+.1f}]")
        c = cres[key]
        print(f"  cluster: {c['n_clusters']} 簇  delta[{c['dlo']:+.2f},{c['dhi']:+.2f}] "
              f"dcert[{c['certlo']:+.1f},{c['certhi']:+.1f}] "
              f"dbks[{c['bkslo']:+.1f},{c['bkshi']:+.1f}]")


if __name__ == "__main__":
    main()
