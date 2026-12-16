"""PG(2,5) の 9 点集合を PGL(3,5) の作用で分類する。

>>111 の Gale 双対の見立てを、全列挙に変える土台。
k_min=3 の 9 成分配置は、PG(2,5) の相異なる 9 点と 1 対 1 で対応する
（9 点は必ず PG(2,5) を張り、どの 9 点にも必ず 3 点共線がある。
  直線は 6 点しかなく、q 奇の最大弧は q+1=6 なので）。
"""
import itertools, sys, time
import numpy as np

t0 = time.time()
def say(*a): print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

Q = 5
# --- PG(2,5) の 31 点（最初の非零成分を 1 に正規化）
pts, idx = [], {}
for v in itertools.product(range(Q), repeat=3):
    if not any(v): continue
    nz = next(x for x in v if x)
    inv = pow(nz, Q - 2, Q)
    n = tuple((x * inv) % Q for x in v)
    if n not in idx:
        idx[n] = len(pts); pts.append(n)
P = len(pts)
say(f"PG(2,5) の点: {P} 個")
pts_a = np.array(pts, dtype=np.int64)

def perm_of(A):
    """3x3 可逆行列 A が引き起こす 31 点の置換。"""
    im = (pts_a @ np.array(A, dtype=np.int64).T) % Q
    out = np.empty(P, dtype=np.int64)
    for i, v in enumerate(im):
        nz = next(int(x) for x in v if x)
        inv = pow(nz, Q - 2, Q)
        out[i] = idx[tuple(int(x) * inv % Q for x in v)]
    return out

rng = np.random.default_rng(0)
def rand_gl():
    while True:
        A = rng.integers(0, Q, size=(3, 3))
        d = (int(round(np.linalg.det(A))) % Q)
        if d: return A

# --- 生成元が本当に PGL(3,5) 全体を生むか確かめる（位数 372000）
gens = [perm_of(rand_gl()) for _ in range(3)]
seen = {tuple(range(P))}
frontier = [np.arange(P)]
while frontier:
    nxt = []
    for p in frontier:
        for g in gens:
            q = g[p]
            t = tuple(q.tolist())
            if t not in seen:
                seen.add(t); nxt.append(q)
    frontier = nxt
say(f"生成した群の位数: {len(seen)}（PGL(3,5) は 372000）")
assert len(seen) == 372000, "生成元が足りない"

# --- 9 点集合を全部作る（ビットマスク）
K = 9
masks = np.zeros(1, dtype=np.int64)
tops = np.full(1, -1, dtype=np.int64)
for step in range(K):
    need = K - step - 1
    new_m, new_t = [], []
    for p in range(P):
        sel = (tops < p) & (P - 1 - p >= need)
        if not sel.any(): continue
        new_m.append(masks[sel] | (np.int64(1) << p))
        new_t.append(np.full(int(sel.sum()), p, dtype=np.int64))
    masks = np.concatenate(new_m); tops = np.concatenate(new_t)
    say(f"  {step+1} 点集合: {len(masks):,}")
del tops
order = np.argsort(masks); masks = masks[order]; del order
N = len(masks)
say(f"9 点集合: {N:,}")

# --- 生成元ごとに「移った先の番号」を前もって作る
def image_index(g):
    out = np.zeros(N, dtype=np.int64)
    for p in range(P):
        bit = (masks >> np.int64(p)) & np.int64(1)
        out |= bit << np.int64(int(g[p]))
    return np.searchsorted(masks, out).astype(np.int32)

# 生成元は「全体を生むと確かめた物を全部」使う。
# 一部だけ使うと部分群の軌道（＝細かすぎる分解）になる（12/16 のバグ）。
maps = []
for i, g in enumerate(gens):
    maps.append(image_index(g)); say(f"  生成元 {i+1} の対応表を作った")

# --- 連結成分（＝軌道）を最小番号で塗る
label = np.arange(N, dtype=np.int32)
for it in range(200):
    before = label.copy()
    for m in maps:
        np.minimum(label, label[m], out=label)
    for _ in range(3):
        label = label[label]
    if np.array_equal(before, label):
        say(f"  {it+1} 回で安定"); break
orb = np.unique(label)
say(f"★ PGL(3,5) の軌道数: {len(orb)}")

np.save("out/orbit_reps.npy", masks[orb])
say(f"代表を out/orbit_reps.npy に保存（{len(orb)} 件）")
print()
print(f"全列挙に要る配置の数 = 軌道 {len(orb)} × リフト 256 = {len(orb)*256:,}")
