"""列出两个模型在同一批算例上的配对差异（默认按"紧凑更差"排序）。"""

from __future__ import annotations

import argparse
import glob
import json


def load(patterns):
    out = {}
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            for line in open(p, encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                prev = out.get(r["inst"])
                if prev is None or (r.get("mk") is not None and
                                    (prev.get("mk") is None or r["mk"] < prev["mk"])):
                    out[r["inst"]] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmp", nargs="+", required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--order", choices=["worse", "better"], default="worse")
    args = ap.parse_args()

    base = load(args.base)
    cmp = load(args.cmp)
    rows = []
    for k, c in cmp.items():
        b = base.get(k)
        if not b or b.get("mk") is None or c.get("mk") is None:
            continue
        rows.append((100.0 * (c["mk"] - b["mk"]) / b["mk"], k, b, c))
    rows.sort(reverse=(args.order == "worse"))
    print(f"{'instance':>22s} {'r':>4s} {'bks':>5s} {'base':>5s} {'cmpct':>5s} {'delta':>7s} "
          f"{'gap_b':>7s} {'gap_c':>7s} {'bnd_b':>6s} {'bnd_c':>6s}")
    for d, k, b, c in rows[: args.top]:
        gb = 100.0 * (b["mk"] - b["bks"]) / b["bks"] if b.get("bks") else 0.0
        gc = 100.0 * (c["mk"] - c["bks"]) / c["bks"] if c.get("bks") else 0.0
        print(f"{k:>22s} {b['r']:4d} {b['bks']:5d} {b['mk']:5d} {c['mk']:5d} {d:+7.2f} "
              f"{gb:+7.2f} {gc:+7.2f} {b['bound']:6.0f} {c['bound']:6.0f}")


if __name__ == "__main__":
    main()
