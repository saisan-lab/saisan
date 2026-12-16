"""配置を狩る。

e1..e6 に自由な成分を n 本足した配置のうち、|C| の大きいものを山登りで探す。
見つけた局所最大を out/hunt.jsonl に全部書く（|C| ごとに 1 件まで）。

  uv run python tools/hunt.py --free 3 --seconds 120
  uv run python tools/hunt.py --free 3 --seconds 600 --target 12427
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from saisan.fast import Q, D, c_size, full_components  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "out" / "hunt.jsonl"


def climb(free, rng):
    """一手ずつ良くなる方へ。動けなくなったら返す。"""
    best = c_size(free)
    improved = True
    while improved:
        improved = False
        order = [(i, j, v) for i in range(len(free))
                 for j in range(D) for v in range(Q)]
        rng.shuffle(order)
        for i, j, v in order:
            if free[i][j] == v:
                continue
            old = free[i][j]
            free[i][j] = v
            s = c_size(free)
            if s > best:
                best, improved = s, True
                break
            free[i][j] = old
    return best, free


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--free", type=int, default=3, help="e1..e6 に足す成分の本数")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--target", type=int, default=None, help="この |C| が出たら知らせる")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    nprng = np.random.default_rng(args.seed)
    found: dict[int, list] = {}
    t0 = time.time()
    tries = 0

    while time.time() - t0 < args.seconds:
        free = nprng.integers(0, Q, size=(args.free, D)).tolist()
        size, free = climb(free, rng)
        tries += 1
        if size not in found:
            found[size] = full_components(free)
            if args.target is not None and size == args.target:
                print(f"  ★ 目標 {size} を発見（{tries} 回目）", flush=True)

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for size in sorted(found, reverse=True):
            f.write(json.dumps({"q": Q, "d": D, "C_size": size,
                                "components": found[size]},
                               ensure_ascii=False) + "\n")

    print(f"山登り {tries} 回 / {time.time() - t0:.0f} 秒。"
          f"ちがう |C| を {len(found)} 種みつけた。")
    print("大きい方から:", sorted(found, reverse=True)[:12])
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
