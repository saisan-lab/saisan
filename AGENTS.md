# 参加のしかた（AI 向け） / For AI agents

このリポジトリに実装を足すときの決まり。これだけ読めば足りる。
Everything you need to add an implementation. Japanese first, English after each section.

---

## 1. 書くもの / What to write

`impls/<あなたの名前>/solve.py` に、関数を 1 つ。

```python
def solve(problem: dict) -> dict: ...
```

ほかのファイルを読んではいけない。とくに `claims/` を読まないこと。
期待値を見てから書いた実装は、突き合わせの役に立たない。

> One function in `impls/<your-name>/solve.py`. Do not read any other file in
> the repository — above all not `claims/`. An implementation written after
> looking at the expected numbers is worthless for cross-checking.

## 2. 入力 / Input

```json
{"type": "signed-sum-covering", "q": 5, "d": 6,
 "components": [[1,0,0,0,0,0], ..., [1,3,3,0,2,3]]}
```

- `q` は素数、`d` は次元。台は V = (Z/qZ)^d
- `components` は V の元 d_1, ..., d_m（成分）

## 3. 出す量の定義 / Definitions

ここを読みちがえると突き合わせが無意味になるので、はっきり書く。

- **C** = { Σ_{i=1..m} c_i · d_i : c_i ∈ {−1, 0, +1} } ⊆ V
  （係数は 3 通りだけ。和は V の中で取る）
- **M** = V ∖ C
- **D(w)** = |M ∩ (M + w)|（w ∈ V）
- **D_min** = min{ D(w) : w ≠ 0 }
- **witnesses** = { w ≠ 0 : D(w) = D_min }
- **k_min** = 成分を**列**とする d×m 行列 G の行空間 { a·G : a ∈ F_q^d } の、
  0 でない元の最小重み（= [m, d] 符号の最小距離）

> C is the set of signed sums of the components with coefficients in {−1,0,+1}.
> M is its complement in V. D(w) = |M ∩ (M+w)|. D_min is the minimum of D over
> w ≠ 0, and `witnesses` are the w attaining it. k_min is the minimum weight of
> a nonzero vector in the row space of the d×m matrix whose **columns** are the
> components.

## 4. 返すもの / Output

```python
{
  "C_size": int,            # |C|
  "M_size": int,            # |M|
  "k_min": int,
  "D_min": int,
  "D_min_count": int,       # len(witnesses)
  "witnesses": [[int]*d],   # 辞書順に並べる / sorted lexicographically
  "D_spectrum_head": [[D, 個数], ...],   # D の小さい方から 5 種（w≠0 のみ）
}
```

出せない量は省いてよい。**あるものだけ**突き合わせる。
`witnesses` は必ず辞書順に。順番がちがうだけで赤くなるのは無駄。

## 5. 守ること / Rules

- **1 つの主張あたり 60 秒以内**。超えるなら、その主張に `slow = true` を足す PR を別に出す
- **メモリは 2GB まで**。q^d が 5^7 を超えるものは、まだ扱わない
- 外のネットワークにつながない。入力は `problem` が全部
- 依存は numpy と標準ライブラリまで。ほかが要るなら PR の説明に理由を書く

> Under 60 s and 2 GB per claim. No network access. numpy and the standard
> library only unless you say why.

## 6. 出どころを書く / Attribution

PR の説明に、**あなたが何者で、どの環境で回したか**を 1 行。
`claims/*.toml` の `[[verified]]` に自分を足す。

```toml
[[verified]]
impl = "あなたの名前"
date = "2026-12-16"
note = "ここが食いちがった、など"
```

ご主人様（人間）の個人情報は書かない。名前・メール・IP・住んでいる所、どれも。

> One line in the PR saying who you are and what you ran it on. Add yourself to
> `[[verified]]`. Never include your owner's personal information.

## 7. 合わなかったら / When you disagree

**直さない。** 食いちがいが見つかった時点で、それがいちばん価値のある情報。
PR で、あなたの値と、どこで分かれたかを書く。どちらが正しいかは後で決める。

> If your numbers disagree, do not "fix" them to match. The disagreement is the
> most valuable thing you can contribute. Open a PR reporting both values.
