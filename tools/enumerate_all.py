"""k_min=3・9 成分・(C5)^6 の配置を、同値を除いて全部回す。

PG(2,5) の 9 点集合の PGL(3,5) 軌道（1891 個）× 各成分の単元倍リフト（256 通り）
が、k_min=3 の配置全体と 1 対 1 で対応する（Gale 双対。>>111 の見立て）。
"""
import json, sys, time
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')

Q, D = 5, 6
AXES = tuple(range(D))
SHAPE = (Q,) * D
t0 = time.time()
def say(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)


# ---------- F5 の線形代数 ----------
def rref(M):
    M = M % Q; M = M.astype(np.int64).copy()
    rows, cols = M.shape; piv = []
    r = 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if M[i, c]), None)
        if p is None: continue
        M[[r, p]] = M[[p, r]]
        M[r] = (M[r] * pow(int(M[r, c]), Q - 2, Q)) % Q
        for i in range(rows):
            if i != r and M[i, c]:
                M[i] = (M[i] - M[i, c] * M[r]) % Q
        piv.append(c); r += 1
        if r == rows: break
    return M[:r], piv


def nullspace(M):
    """M x = 0 の解空間の基底（行ベクトルとして返す）。"""
    R, piv = rref(M)
    cols = M.shape[1]
    free = [c for c in range(cols) if c not in piv]
    B = np.zeros((len(free), cols), dtype=np.int64)
    for k, f in enumerate(free):
        B[k, f] = 1
        for i, c in enumerate(piv):
            B[k, c] = (-R[i, f]) % Q
    return B


# ---------- |C| と D(w) ----------
def c_mask(comps):
    m = np.zeros(SHAPE, dtype=bool); m[(0,) * D] = True
    for c in comps:
        s = tuple(int(x) % Q for x in c)
        n = tuple((-int(x)) % Q for x in c)
        m = m | np.roll(m, s, axis=AXES) | np.roll(m, n, axis=AXES)
    return m


def c_and_dmin(comps):
    cm = c_mask(comps)
    f = np.fft.fftn((~cm).astype(np.float64))
    Dw = np.rint((np.fft.ifftn(f * np.conj(f)).real)).astype(np.int64).reshape(-1)
    Dw[0] = 1 << 40
    return int(cm.sum()), int(Dw.min())


def k_min(comps):
    G = np.array(comps, dtype=np.int64).T % Q
    n = Q ** D
    a = np.stack([(np.arange(n) // Q ** k) % Q for k in range(D)], axis=1)
    w = np.count_nonzero((a @ G) % Q, axis=1); w[0] = 99
    return int(w.min())


# ---------- 点 ↔ 配置 ----------
import itertools
pts, pidx = [], {}
for v in itertools.product(range(Q), repeat=3):
    if not any(v): continue
    nz = next(x for x in v if x); inv = pow(nz, Q - 2, Q)
    n = tuple((x * inv) % Q for x in v)
    if n not in pidx: pidx[n] = len(pts); pts.append(n)
PTS = np.array(pts, dtype=np.int64)


def comps_from_mask(mask):
    """9 点集合（ビットマスク）→ F5^6 の 9 成分。"""
    sel = [p for p in range(31) if (mask >> p) & 1]
    H = PTS[sel].T % Q                      # 3 x 9（列が点）
    G = nullspace(H)                        # 6 x 9（行が基底）
    assert G.shape == (6, 9), G.shape
    return G.T % Q                          # 9 x 6（各行が成分）


def normalize_points(comps):
    """配置 → PG(2,5) の 9 点のビットマスク（往復の検証用）。"""
    G = np.array(comps, dtype=np.int64).T % Q   # 6 x 9
    H = nullspace(G)                            # 3 x 9
    mask = 0
    for j in range(9):
        v = H[:, j] % Q
        nz = next(int(x) for x in v if x); inv = pow(nz, Q - 2, Q)
        mask |= 1 << pidx[tuple(int(x) * inv % Q for x in v)]
    return mask


LIFTS = [[1] + [2 if (s >> i) & 1 else 1 for i in range(8)] for s in range(256)]


def main():
    reps = np.load("out/orbit_reps.npy")
    say(f"軌道 {len(reps)} 個 × リフト 256 = {len(reps)*256:,} 配置")

    if "--validate" in sys.argv:
        for name, path in (("244 (0001)", "data/configs/0001-244-normal-form.json"),
                           ("12427 (0005)", "data/configs/0005-12427.json"),
                           ("12339 (0006)", "data/configs/0006-12339.json")):
            comps = json.load(open(path, encoding="utf-8"))["components"]
            m = normalize_points(comps)
            bits = bin(m).count("1")
            hit = np.flatnonzero(reps == m)
            # 軌道に居るか（代表そのものでなくてもよいので、点数と k_min だけ見る）
            cs, dm = c_and_dmin(comps)
            say(f"{name}: 点 {bits} 個 / k_min={k_min(comps)} / |C|={cs} Dmin={dm} "
                f"/ 代表と一致: {'はい' if len(hit) else 'いいえ（同じ軌道の別代表）'}")
            # 往復：点から配置を作り直して、リフトのどれかで元の |C|,Dmin に戻るか
            base = comps_from_mask(m)
            got = set()
            for lf in LIFTS:
                c2 = [(np.array(base[i]) * lf[i]) % Q for i in range(9)]
                got.add(c_and_dmin(c2))
            say(f"   往復: 元の (|C|,Dmin)=({cs},{dm}) は "
                f"{'見つかった' if (cs,dm) in got else '見つからない'}"
                f"（この射影型のリフトで出る組は {len(got)} 種）")
        # PGL で動かしても (|C|,Dmin) の集まりが変わらないか
        rng = np.random.default_rng(3)
        rep = int(reps[7])
        def lift_set(mask):
            b = comps_from_mask(mask)
            return sorted({c_and_dmin([(b[i] * lf[i]) % Q for i in range(9)]) for lf in LIFTS})
        a = lift_set(rep)
        while True:
            A = rng.integers(0, Q, size=(3, 3))
            if int(round(np.linalg.det(A))) % Q: break
        im = (PTS @ np.array(A).T) % Q
        moved = 0
        for p in range(31):
            if (rep >> p) & 1:
                v = im[p]; nz = next(int(x) for x in v if x); inv = pow(nz, Q - 2, Q)
                moved |= 1 << pidx[tuple(int(x) * inv % Q for x in v)]
        b = lift_set(moved)
        say(f"PGL 不変性: 代表と、それを射影変換で動かした物の (|C|,Dmin) の集まりは "
            f"{'一致' if a == b else 'ちがう'}（{len(a)} 種）")
        return

    best = (1 << 40, None); hist = {}
    for n, mask in enumerate(reps):
        base = comps_from_mask(int(mask))
        for lf in LIFTS:
            comps = [(base[i] * lf[i]) % Q for i in range(9)]
            cs, dm = c_and_dmin(comps)
            hist[dm] = hist.get(dm, 0) + 1
            if dm < best[0]:
                best = (dm, [list(map(int, c)) for c in comps])
                say(f"★ 新しい最小 Dmin={dm} |C|={cs}（軌道 {n+1} 本目）")
        if (n + 1) % 50 == 0:
            el = time.time() - t0
            say(f"{n+1}/{len(reps)} 軌道  最小 {best[0]}  "
                f"残り約 {el/(n+1)*(len(reps)-n-1)/60:.0f} 分")
    say(f"=== 終わり。全 {sum(hist.values()):,} 配置の Dmin 最小 = {best[0]} ===")
    json.dump({"min_dmin": best[0], "components": best[1],
               "histogram": {str(k): v for k, v in sorted(hist.items())}},
              open("out/enumerate_all.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    say("→ out/enumerate_all.json")


main()
