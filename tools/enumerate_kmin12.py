"""9 成分・(C5)^6 の配置を k_min=1,2,3 すべてで全列挙する。

H（3x9）の列を PG(2,5) の点 + 零 と見ると、
  零列がある              → k_min=1
  零列なし・比例する列あり → k_min=2
  相異なる 9 点            → k_min=3
なので、PG(2,5) の点の多重集合（0〜9 個）を PGL(3,5) で割れば全部出る。
"""
import itertools, json, sys, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")

Q, D = 5, 6
AXES = tuple(range(D)); SHAPE = (Q,) * D
t0 = time.time()
def say(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

# ---------- PG(2,5) と PGL(3,5) ----------
pts, pidx = [], {}
for v in itertools.product(range(Q), repeat=3):
    if not any(v): continue
    nz = next(x for x in v if x); inv = pow(nz, Q-2, Q)
    n = tuple((x*inv) % Q for x in v)
    if n not in pidx: pidx[n] = len(pts); pts.append(n)
P = len(pts); PA = np.array(pts, dtype=np.int64)

def perm_of(M):
    im = (PA @ np.array(M, dtype=np.int64).T) % Q
    out = np.empty(P, dtype=np.int64)
    for i, v in enumerate(im):
        nz = next(int(x) for x in v if x); inv = pow(nz, Q-2, Q)
        out[i] = pidx[tuple(int(x)*inv % Q for x in v)]
    return out

rng = np.random.default_rng(0)
def rand_gl():
    while True:
        M = rng.integers(0, Q, size=(3,3))
        if int(round(np.linalg.det(M))) % Q: return M

gens = [perm_of(rand_gl()) for _ in range(3)]
seen = {tuple(range(P))}; front = [np.arange(P)]
while front:
    nxt = []
    for p in front:
        for g in gens:
            q = g[p]; t = tuple(q.tolist())
            if t not in seen: seen.add(t); nxt.append(q)
    front = nxt
assert len(seen) == 372000, len(seen)
GRP = np.array(sorted(seen), dtype=np.uint8)
say(f"PGL(3,5) を展開した: {GRP.shape}")

def canon(mult):
    """重複度ベクトル（長さ31）の、群での辞書順最小。"""
    rows = mult[GRP]
    for c in range(P):
        col = rows[:, c]; v = col.min()
        rows = rows[col == v]
        if len(rows) == 1: break
    return bytes(rows[0])

# ---------- 多重集合の軌道を 1 個ずつ伸ばして作る ----------
levels = {0: {bytes(np.zeros(P, np.uint8)): np.zeros(P, np.uint8)}}
for m in range(1, 10):
    cur = {}
    for base in levels[m-1].values():
        for p in range(P):
            nxt = base.copy(); nxt[p] += 1
            k = canon(nxt)
            if k not in cur: cur[k] = np.frombuffer(k, np.uint8).copy()
    levels[m] = cur
    say(f"  点 {m} 個の軌道: {len(cur)}")

# ---------- 配置を作って回す ----------
def rref(M):
    M = (M % Q).astype(np.int64).copy(); rows, cols = M.shape; piv = []; r = 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if M[i, c]), None)
        if p is None: continue
        M[[r, p]] = M[[p, r]]
        M[r] = (M[r] * pow(int(M[r, c]), Q-2, Q)) % Q
        for i in range(rows):
            if i != r and M[i, c]: M[i] = (M[i] - M[i, c] * M[r]) % Q
        piv.append(c); r += 1
        if r == rows: break
    return M[:r], piv

def nullspace(M):
    R, piv = rref(M); cols = M.shape[1]
    free = [c for c in range(cols) if c not in piv]
    B = np.zeros((len(free), cols), dtype=np.int64)
    for k, f in enumerate(free):
        B[k, f] = 1
        for i, c in enumerate(piv): B[k, c] = (-R[i, f]) % Q
    return B

def c_and_dmin(comps):
    m = np.zeros(SHAPE, dtype=bool); m[(0,)*D] = True
    for c in comps:
        s = tuple(int(x) % Q for x in c); n = tuple((-int(x)) % Q for x in c)
        m = m | np.roll(m, s, axis=AXES) | np.roll(m, n, axis=AXES)
    f = np.fft.fftn((~m).astype(np.float64))
    Dw = np.rint(np.fft.ifftn(f*np.conj(f)).real).astype(np.int64).reshape(-1)
    Dw[0] = 1 << 40
    return int(m.sum()), int(Dw.min())

def k_min_of(comps):
    G = np.array(comps, dtype=np.int64).T % Q
    n = Q ** D
    a = np.stack([(np.arange(n)//Q**k) % Q for k in range(D)], axis=1)
    w = np.count_nonzero((a @ G) % Q, axis=1); w[0] = 99
    return int(w.min())

LIFTS = [[1] + [2 if (s >> i) & 1 else 1 for i in range(8)] for s in range(256)]
best = {1: (1<<40, None), 2: (1<<40, None), 3: (1<<40, None)}
hist = {1: {}, 2: {}, 3: {}}
counts = {1: 0, 2: 0, 3: 0}
done = 0

for m in range(3, 10):
    z = 9 - m
    for mult in levels[m].values():
        cols = []
        for p in range(P): cols += [PA[p]] * int(mult[p])
        cols += [np.zeros(3, dtype=np.int64)] * z
        H = np.array(cols, dtype=np.int64).T % Q
        if len(rref(H)[1]) != 3: continue          # 点が張っていない → rank 6 にならない
        Gm = nullspace(H)
        if Gm.shape != (6, 9): continue
        base = Gm.T % Q
        kind = 1 if z > 0 else (3 if max(mult) == 1 else 2)
        counts[kind] += 1
        for lf in LIFTS:
            comps = [(base[i] * lf[i]) % Q for i in range(9)]
            cs, dm = c_and_dmin(comps)
            hist[kind][dm] = hist[kind].get(dm, 0) + 1
            if dm < best[kind][0]:
                best[kind] = (dm, [list(map(int, c)) for c in comps])
                say(f"★ k_min={kind} の新しい最小 Dmin={dm} |C|={cs}")
        done += 1
        if done % 100 == 0: say(f"  {done} 軌道め（k_min 別 {counts}）")

say("=== 終わり ===")
for k in (1, 2, 3):
    say(f"k_min={k}: 軌道 {counts[k]} 本 / 最小 Dmin = {best[k][0]}")
    if best[k][1]:
        kk = k_min_of(best[k][1])
        say(f"   最小を与える配置の k_min を測り直す → {kk} "
            f"({'合う' if kk == k else '合わない！'})")
json.dump({str(k): {"orbits": counts[k], "min_dmin": best[k][0],
                    "components": best[k][1],
                    "histogram": {str(a): b for a, b in sorted(hist[k].items())}}
           for k in (1, 2, 3)},
          open("out/kmin123.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
say("→ out/kmin123.json")
