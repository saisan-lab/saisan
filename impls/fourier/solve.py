"""実装 B: フーリエ変換で自己相関を取る。

C は多次元配列を roll して広げ、D(w) は ifftn(|fftn(1_M)|^2)。
実装 A とは別の筋道（数えるのではなく変換する）。
"""
import numpy as np

NAME = "fourier"


def _build_C_mask(components, q, d):
    mask = np.zeros((q,) * d, dtype=bool)
    mask[(0,) * d] = True
    axes = tuple(range(d))
    for comp in components:
        shift = tuple(int(c) % q for c in comp)
        neg = tuple((-int(c)) % q for c in comp)
        mask = mask | np.roll(mask, shift, axis=axes) | np.roll(mask, neg, axis=axes)
    return mask


def _k_min(components, q, d):
    G = np.asarray(components, dtype=np.int64).T % q        # d x m
    n = q ** d
    a = np.stack([(np.arange(n) // q ** k) % q for k in range(d)], axis=1)
    words = (a @ G) % q                                     # n x m
    weights = np.count_nonzero(words, axis=1)
    weights[0] = words.shape[1] + 1                         # a = 0 は除く
    return int(weights.min())


def solve(problem):
    q, d = problem["q"], problem["d"]
    comps = problem["components"]
    c_mask = _build_C_mask(comps, q, d)
    m_mask = (~c_mask).astype(np.float64)

    f = np.fft.fftn(m_mask)
    corr = np.fft.ifftn(f * np.conj(f)).real
    D = np.rint(corr).astype(np.int64)                      # D[w] = |M ∩ (M+w)|

    flat = D.reshape(-1).copy()
    flat[0] = -1                                            # w = 0 は除く
    pos = flat[flat >= 0]
    d_min = int(pos.min())
    wit = [list(map(int, w)) for w in zip(*np.where(D == d_min)) if any(w)]
    witnesses = sorted(wit)

    vals, counts = np.unique(pos, return_counts=True)
    spectrum = [[int(v), int(c)] for v, c in zip(vals[:5], counts[:5])]

    return {
        "C_size": int(c_mask.sum()),
        "M_size": int((~c_mask).sum()),
        "k_min": _k_min(comps, q, d),
        "D_min": d_min,
        "D_min_count": len(witnesses),
        "witnesses": witnesses,
        "D_spectrum_head": spectrum,
    }
