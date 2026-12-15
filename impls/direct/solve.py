"""実装 A: 直接数える。

C は添字の算術で広げ、D(w) は M の差を全部数える（bincount）。
k_min は a in F_q^d を総当たりする。
"""
import itertools
import numpy as np

NAME = "direct"


def _pow(q, d):
    return q ** np.arange(d, dtype=np.int64)


def _to_idx(vecs, q, d):
    return (np.asarray(vecs, dtype=np.int64) % q) @ _pow(q, d)


def _to_vec(idx, q, d):
    idx = np.asarray(idx, dtype=np.int64)
    return np.stack([(idx // q ** k) % q for k in range(d)], axis=1)


def _build_C(components, q, d):
    cur = np.zeros((1, d), dtype=np.int64)
    for comp in components:
        comp = np.asarray(comp, dtype=np.int64)
        cur = np.concatenate([cur, (cur + comp) % q, (cur - comp) % q]) % q
        cur = _to_vec(np.unique(_to_idx(cur, q, d)), q, d)
    return np.unique(_to_idx(cur, q, d))


def _k_min(components, q, d):
    G = np.asarray(components, dtype=np.int64).T % q   # d x m
    best = G.shape[1] + 1
    for a in itertools.product(range(q), repeat=d):
        if not any(a):
            continue
        w = int(np.count_nonzero((np.asarray(a, dtype=np.int64) @ G) % q))
        if w < best:
            best = w
    return best


def _D(C_idx, q, d):
    n = q ** d
    M = np.setdiff1d(np.arange(n, dtype=np.int64), C_idx)
    Mv = _to_vec(M, q, d).astype(np.int8)
    p = _pow(q, d)
    cnt = np.zeros(n, dtype=np.int64)
    for i in range(0, len(Mv), 256):
        diff = (Mv[None, :, :] - Mv[i:i + 256, None, :]) % q
        cnt += np.bincount((diff.astype(np.int64) @ p).ravel(), minlength=n)
    return len(M), cnt


def solve(problem):
    q, d = problem["q"], problem["d"]
    comps = problem["components"]
    C_idx = _build_C(comps, q, d)
    m_size, cnt = _D(C_idx, q, d)

    nz = cnt.copy()
    nz[0] = -1                        # w = 0 は除く
    pos = nz[nz >= 0]
    d_min = int(pos.min())
    wit_idx = np.flatnonzero(nz == d_min)
    witnesses = sorted(_to_vec(wit_idx, q, d).tolist())

    vals, counts = np.unique(pos, return_counts=True)
    spectrum = [[int(v), int(c)] for v, c in zip(vals[:5], counts[:5])]

    return {
        "C_size": int(len(C_idx)),
        "M_size": int(m_size),
        "k_min": _k_min(comps, q, d),
        "D_min": d_min,
        "D_min_count": int(len(wit_idx)),
        "witnesses": witnesses,
        "D_spectrum_head": spectrum,
    }
