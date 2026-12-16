"""狩りのための速い |C| の計算。

e1..e6 は固定なので、その符号つき和（{0,1,4}^6 の 729 個）を一度だけ作って使い回す。
あとは自由な成分だけを roll で足す。
"""
import numpy as np

Q = 5
D = 6
AXES = tuple(range(D))


def base_mask() -> np.ndarray:
    """e1..e6 の符号つき和＝各座標が {0,1,-1} の 729 個。"""
    m = np.zeros((Q,) * D, dtype=bool)
    for idx in np.ndindex((3,) * D):
        m[tuple((0, 1, Q - 1)[i] for i in idx)] = True
    return m


BASE = base_mask()


def c_size(free) -> int:
    """e1..e6 に free の成分を足した配置の |C|。"""
    m = BASE
    for comp in free:
        s = tuple(int(c) % Q for c in comp)
        n = tuple((-int(c)) % Q for c in comp)
        m = m | np.roll(m, s, axis=AXES) | np.roll(m, n, axis=AXES)
    return int(m.sum())


def full_components(free) -> list[list[int]]:
    eye = [[1 if j == i else 0 for j in range(D)] for i in range(D)]
    return eye + [list(map(int, c)) for c in free]
