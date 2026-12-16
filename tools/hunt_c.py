"""ねらった |C| の配置を狩る。

|C| を目標にぴったり合わせる山登りをして、当たったら k_min と Dmin を見る。
25ch.jp/thread/2374 >>109 が求めている「|C|=12427・k_min=3・Dmin=260」用。

  uv run python tools/hunt_c.py --c 12427 --kmin 3 --dmin 260 --seconds 300
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from saisan.fast import Q, D, c_size, full_components  # noqa: E402
from saisan.core import load_impl                      # noqa: E402

FOURIER = load_impl("fourier")


def climb_to(free, target, rng):
    """||C| - target| を小さくする方へ。"""
    best = abs(c_size(free) - target)
    improved = True
    while improved and best > 0:
        improved = False
        order = [(i, j, v) for i in range(len(free))
                 for j in range(D) for v in range(Q)]
        rng.shuffle(order)
        for i, j, v in order:
            if free[i][j] == v:
                continue
            old = free[i][j]
            free[i][j] = v
            s = abs(c_size(free) - target)
            if s < best:
                best, improved = s, True
                break
            free[i][j] = old
    return best, free


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", type=int, required=True)
    ap.add_argument("--kmin", type=int, default=None)
    ap.add_argument("--dmin", type=int, default=None)
    ap.add_argument("--free", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    nprng = np.random.default_rng(args.seed)
    seen = Counter()
    hits = []
    t0 = time.time()
    tries = 0

    while time.time() - t0 < args.seconds:
        free = nprng.integers(0, Q, size=(args.free, D)).tolist()
        gap, free = climb_to(free, args.c, rng)
        tries += 1
        if gap:
            continue
        comps = full_components(free)
        r = FOURIER.solve({"q": Q, "d": D, "components": comps})
        seen[(r["k_min"], r["D_min"])] += 1
        ok = ((args.kmin is None or r["k_min"] == args.kmin)
              and (args.dmin is None or r["D_min"] == args.dmin))
        if ok:
            hits.append({"q": Q, "d": D, "components": comps,
                         "C_size": r["C_size"], "k_min": r["k_min"],
                         "D_min": r["D_min"], "D_min_count": r["D_min_count"],
                         "witnesses": r["witnesses"]})
            print(f"  ★ 当たり {len(hits)} 件目  "
                  f"|C|={r['C_size']} k_min={r['k_min']} Dmin={r['D_min']}",
                  flush=True)
            if len(hits) >= 3:
                break

    print(f"\n山登り {tries} 回 / {time.time() - t0:.0f} 秒")
    print(f"|C|={args.c} に当たった配置: {sum(seen.values())} 件")
    print("その (k_min, Dmin) の内わけ:", dict(sorted(seen.items())))
    if hits:
        out = ROOT / "out" / f"hit-c{args.c}.jsonl"
        out.write_text("".join(json.dumps(h, ensure_ascii=False) + "\n"
                               for h in hits), encoding="utf-8")
        print(f"→ {out}")
    return 0 if hits else 1


if __name__ == "__main__":
    sys.exit(main())
