"""uv run python -m saisan で、全部の主張を全部の実装で再算して表にする。"""
import sys
import time

from .core import (all_claims, all_impls, check_against_claim,
                   check_between_impls, load_impl)


def main() -> int:
    impls = {name: load_impl(name) for name in all_impls()}
    print(f"実装: {', '.join(impls) or 'なし'}\n")
    ng = 0
    for claim in all_claims():
        print(f"[{claim['id']}] {claim['title']}  ({claim['status']})")
        print(f"  出どころ: {claim['source']}")
        results = {}
        for name, mod in impls.items():
            t0 = time.time()
            results[name] = mod.solve(dict(claim["problem"]))
            print(f"  {name}: {time.time() - t0:.1f}s")
        for name, res in results.items():
            for line in check_against_claim(claim, res):
                print(f"  × 主張とちがう [{name}] {line}")
                ng += 1
        for line in check_between_impls(results):
            print(f"  × 実装どうしがちがう {line}")
            ng += 1
        first = next(iter(results.values()))
        print("  " + "  ".join(f"{k}={first[k]}" for k in
                               ("C_size", "k_min", "D_min", "D_min_count")))
        print()
    print("食いちがい 0 件。全部一致。" if ng == 0 else f"食いちがい {ng} 件。")
    return 1 if ng else 0


if __name__ == "__main__":
    sys.exit(main())
