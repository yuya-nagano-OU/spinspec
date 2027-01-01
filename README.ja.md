# spinspec

[English](README.md)（コードの中の説明、エラー文、手引き、例は英語）

検出器の信号 d と地図の作り方を指定すると、理論パワースペクトル C_ℓ の式が得られる。
数値を求めるには、式に残った係数、空の C_ℓ、必要に応じて走査の地図を渡す。

## 最初の計算　偏光角が1度ずれると BB はいくらになるか

Python 3.10 以上で、次を実行すれば試せる（地図から値を出すなら、最後を `pip install ".[maps]"` にする）。

```bash
git clone https://github.com/yuya-nagano-OU/spinspec.git
cd spinspec
pip install .
```

入力の BB が 0 で、EE が ℓ = 2, 3, 4 で 1 の空を使う。

```python
import numpy as np
from spinspec import Basis, Coeff, Orientation, Sky, cis, conj, eb_spectra, map_make, psi

T = Sky("T", 0, real=True)
P = Sky("P", 2)
delta = Coeff("delta", real=True, latex=r"\delta")

axis = psi + delta                             # 偏光の軸が delta だけずれている
d = T + P/2 * cis(-2*axis) + conj(P)/2 * cis(2*axis)    # 検出器が見る信号
m = map_make((Orientation(), d), Basis.iqu())  # 解析では T, Q, U を解く
bb = eb_spectra(m.P)["BB"]                     # 推定した偏光の BB
print(bb.required_inputs())

ee = np.array([0., 0., 1., 1., 1.])
cl = bb.evaluate(lmax=4, coeffs={delta.name: np.deg2rad(1)}, sky={"EE": ee, "BB": 0 * ee})
print(cl.real)  # [0.  0.  0.00121797  0.00121797  0.00121797]
```

一定の角度ずれだけなら、IQU を解ける画素では P̂ = exp(−2iδ) P となって、走査場が式から消える。
既定の EB = 0 では、BB に漏れる量は sin²(2δ) × EE。式は `bb.latex()` で確認できる。

自分のモデルを試すときは、まず `d` と解きたい成分 `Basis` を変える。

| 知りたいこと | 使うもの |
|---|---|
| どの走査場 h を用意するか | `m.kernel_inputs()` |
| BB にどの地図、係数、空の C_ℓ が要るか | `bb.required_inputs()` |
| h の地図から式に出てくる K を作る | `K = m.kernels(h_maps, hits)` |
| 走査場の地図を使って評価する | `bb.evaluate_maps(lmax, coeffs=values, sky=sky, maps=K)` |
| 模擬 TOD の解と1画素ずつ比べる | `m.P.evaluate_pixel(coeffs=values, fields=fields)`（[例](EXTENDING.md#2-checking-a-new-systematic)） |

## 単純平均で作った地図の式を調べる

地図の作り方を変えると、同じ信号でも結果が変わる。例えば単純平均では、理想的な検出器でも T が偏光に漏れることがある。

```python
from spinspec import Coeff, Orientation, Sky, cis, conj, eb_spectra, power_spectrum, psi

T, P = Sky("T", spin=0, real=True), Sky("P", spin=2)
g = Coeff("g", real=True)

ideal = T + P/2 * cis(-2*psi) + conj(P)/2 * cis(2*psi)
d = (1 + g) * ideal                          # 検出器の信号
P_hat = 2 * d.project(Orientation("h"), 2)   # 2⟨d e^{2iψ}⟩ = (1+g)(P + 2 h_2 T + h_4 P*)

print(d.latex(), P_hat.latex(), sep="\n")
print(power_spectrum(P_hat).latex())                # C^{PP} と C^{TT} などで書いた式
bb = eb_spectra(P_hat)["BB"]
print(bb.latex(expand=True))                       # BB だけ。expand で TT, EE, BB, TE に展開
print(bb.compact().latex())                        # 同じ式を、走査の場も E, B に分けて短く書いたもの
```

P_hat は `P + g*h(2)*T` のように手で書いてもよい。

Jupyter では、式やスペクトルをセルの最後に置くと数式で表示される。
使い方の例は [examples/tutorial.ipynb](examples/tutorial.ipynb) にある（数値にしてシミュレーションと比べる例と、マスクの例も含む）。
**新しい系統誤差、空の成分、出力の形などを足す方法は [EXTENDING.md](EXTENDING.md)。** ほとんどは、本体を変えずに関数を書くだけでできる。
SBM 0.5 と同じ空、同じ走査で地図と C_ℓ を比べる例は [examples/compare_sbm.ipynb](examples/compare_sbm.ipynb)（SBM と spinspec の書き方の対応表もある）。

## インストールとテスト

```bash
pip install -e ".[test]"
python -m pytest
python examples/gain_angle.py out.tex        # ゲイン差・偏光角誤差の例を LaTeX の文書に
python examples/pointing.py out.tex          # ポインティングのずれの例
python examples/map_making.py out.tex        # h_n の行列を解くマップメイキングの例
python examples/hwp.py out.tex               # 理想でない HWP の例
python examples/mask.py out.tex              # マスクした地図の C_ℓ と、もとの C_ℓ に戻した式の例
```

この先の例では、次を実行してあるとする。

```python
import numpy as np
from spinspec import *

T, P, h = Sky("T", 0, real=True), Sky("P", 2), Orientation("h")
Delta = Coeff("Delta", real=True, latex=r"\Delta")
```

## 信号 d

SBM 0.5 の `SignalModel` と同じ定義で、d = Σ S̃_{n,m} e^{-i(nψ+mφ)}。書き方は2通りあり、同じものになる。

```python
axis = psi + Delta
T + P/2 * cis(-2*axis) + conj(P)/2 * cis(2*axis)                # 式で書く
SignalModel({(0, 0): T, (2, 0): phase(-2, Delta) * P / 2})      # 成分で書く。共役は自動で補う
```

| 書き方 | 意味 |
|---|---|
| `psi`、`phi` | 検出器の向き ψ、HWP の角度 φ。`2*psi + 4*phi + Delta` のように書く |
| `cis(x)` | e^{ix} |
| `Re(x)` | 実部 (x + x*)/2。`Re(P*cis(-2*psi))` は、上の P/2 と conj(P)/2 の2項を短く書いたもの |
| `d.project(h, n, m=0)` | ⟨d e^{i(nψ+mφ)}⟩ = Σ h_{n-n', m-m'} S̃_{n',m'} |
| `cos(x)`、`sin(x)` | `cos(4*phi + Delta)` など。x には `psi` か `phi` が要る |
| `h.rotate(angle)` | 向きが ψ + angle の検出器の h（h_n → e^{i n angle} h_n） |
| `d.rotate(angle)` | 同じ信号を、ψ + angle を新しい ψ として書き直したもの。`h.rotate(angle)` と組で使う |

- `d.latex()` は、成分と共役の成分を並べて書く: T + ½ P e^{-2iψ} + ½ P* e^{2iψ}
- T̂ にあたる平均は `d.project(h)`、偏光は `2 * d.project(h, 2)`。T, Q, U を連立方程式で解くなら、下の `map_make`
- 成分 (n, m) のスピンが n でない信号と、実でない信号（共役の項の書き忘れなど）はエラーになる
- 90° は `pi/2` と書く（`from spinspec import pi`）。`numpy.pi` では式がきれいにまとまらない
- 直交ペアの差や、別々の検出器の平均は [examples/gain_angle.py](examples/gain_angle.py) を参照
- 時間とともに変わるゲインやずれは書けない（係数は定数だけ）

## ポインティングのずれ

`d.displace(rho, 向き, order=1)` は、ビームの中心が rho [rad] だけずれた検出器の信号を返す。

```python
rho, chi = Coeff("rho", real=True, latex=r"\rho"), Coeff("chi", real=True, latex=r"\chi")
ideal = T + P/2 * cis(-2*psi) + conj(P)/2 * cis(2*psi)

d = ideal.displace(rho, psi + chi)               # 焦点面に固定したずれ
P_hat = 2 * d.project(Orientation("h"), 2)       # P + 2 h_2 T + h_4 P* - ρ e^{-iχ} h_1 ðT - …

hwp = T + P/2 * cis(-(2*psi + 4*phi)) + conj(P)/2 * cis(2*psi + 4*phi)
hwp.displace(rho, psi + phi + chi)               # HWP と一緒に回るずれ（ウェッジ）
```

中身は次の級数を order 次まで取ったもの。`displace` を使わずに、下のように微分を手で書いてもよい。

    d → Σ_k (1/k!) [-(ρ/2)(e^{-iα} ð + e^{iα} ð̄)]^k d,    α = ψ + χ

- 向き α は、ψ と同じく e_θ（南）から e_φ（東）へ測る。だから χ は、`cis(-2*psi)` で決めた偏光の軸から測る
- 検出器は偏光の軸ごと、球面上をまっすぐ（大円に沿って）動く
- **C_ℓ の ρ² の項は、order=1 では全部そろわない。** ずれの無い項と2次の項の積が抜ける。ρ² まで正しくするには
  order=2 とし、そろっていない ρ³ と ρ⁴ の項を `truncate(2, rho)` で落とす（「式を次数で切る」の節）。
  ずれの無い項が消えるとき、たとえば直交ペアの T からの漏れでは、order=1 で ρ² までそろう
- ð と ð̄ の組は自動で ℓ(ℓ+1) の多項式になる: `eth_bar(eth(T))` は -ℓ(ℓ+1) T
- ð は、スキャン場より先にスカイ場に掛ける: `h(1)*eth(T)`
- 直交ペアの差や HWP のある例は [examples/pointing.py](examples/pointing.py) を参照

### 微分を手で書く

`eth(x)`（ð x）と `eth_bar(x)`（ð̄ x）は、どのスカイ場にも掛けられる。できた項は、ほかの項と同じように d に足せて、
`project`、`map_make`、`power_spectrum`、`eb_spectra`、数値の評価まで、そのまま使える。

```python
c = Coeff("c")                                                        # 複素数の係数
d = ideal + c/2 * eth(T) * cis(-psi) + conj(c)/2 * eth_bar(T) * cis(psi)
map_make((h, d), Basis.iqu()).P                                       # P + c K_{2,1} ðT + c* K_{2,-1} ð̄T

u = rho * phase(-1, chi)                                              # 信号全体にも掛けられる
ideal - u/2 * eth(ideal) * cis(-psi) - conj(u)/2 * eth_bar(ideal) * cis(psi)    # ideal.displace(rho, psi + chi) と同じ
```

- 項のスピンと ψ の番号をそろえる: スピン n の場には `cis(-n*psi)` を掛ける。違うとエラーになる

| 場 | T | ð T | ð̄ T | P | ð P | ð̄ P | P* | ð P* | ð̄ P* |
|---|---|---|---|---|---|---|---|---|---|
| スピン | 0 | 1 | -1 | 2 | 3 | 1 | -2 | -1 | -3 |

- 信号は実数なので、共役の項も足す。共役では ð と ð̄ が入れ替わる: (ð P)* = ð̄ P*
- 項ごとに書いた例は [examples/pointing.py](examples/pointing.py) の `by_hand`

**座標の微分との関係。** D_θ = ∂_θ、D_φ = ∂_φ/sinθ（healpy の `alm2map_der1` が返す2つ）とすると、スピン s の場では

    ð = -(D_θ + i D_φ - s cotθ),    ð̄ = -(D_θ - i D_φ + s cotθ)

向き α への微分は D_α = cosα D_θ + sinα D_φ = -(e^{-iα} ð + e^{iα} ð̄)/2 なので、1次のずれは Q, U では次の形になる。

    d + ρ [ D_α T + (D_α Q - 2 cotθ sinα U) cos 2ψ + (D_α U + 2 cotθ sinα Q) sin 2ψ ]

微分した Q, U の地図を足し合わせて d を作るときは、この形が使いやすい。C_ℓ の式には ð の形を使う。D_θ Q などは
座標の取り方で変わる量で、決まったスピンを持たず、cotθ の項も付くので、3j 記号の式に直せない。
**Q, U で書くときに cotθ の項を落とすと、極に近いほど大きく間違う。**

## マップメイキング

`map_make` は、ピクセルごとに最小二乗で T, Q, U を解いたときの T̂ と P̂ を返す。SBM 0.5 の `map_make` と同じ行列を解く。

```python
d = ideal.displace(rho, psi + chi)               # ずれのある信号
m = map_make((h, d), Basis.iqu())
print(m.T.latex(), m.P.latex(), sep="\n")        # P̂ = P - ρ e^{-iχ} K_{2,1} ðT - …
print(*m.definitions(m.P), sep="\n")             # K_{2,1} などを h_n で書いた式
print(power_spectrum(m.P).latex())
```

スキャンの効きは、K_{n,n'} という1つのスキャン場にまとまる。

    Ŝ_n = Σ_i Σ_{n'} K^{(i)}_{n,n'} S̃^{(i)}_{n'},    K^{(i)}_{n,n'} = Σ_k [H^{-1}]_{n,k} (N_i/N) h^{(i)}_{k-n'}
    H_{k,k'} = Σ_i (N_i/N) h^{(i)}_{k-k'},    T̂ = Ŝ_0,    P̂ = 2 Ŝ_2

K_{n,n'} は、信号の成分 n' が、解いた成分 n にどれだけ入るかを表す。スピンは n - n'。解いた成分どうしでは
Σ_i K^{(i)}_{n,n'} が 1（n = n'）か 0 になるので、ずれや誤差の無い検出器なら P̂ = P がそのまま出る。

| 書き方 | 意味 |
|---|---|
| `Basis.iqu()`、`Basis.qu()` | T, Q, U（3×3）、Q, U だけ（2×2）を解く。HWP があるときは `Basis.iqu(hwp=True)` で、偏光は (2, 4) |
| `map_make(…, difference=True)` | 直交ペアの差 (d_1 - d_2)/2 を取ってから解く（下の「差を取るか、一緒に解くか」） |
| `Basis.iqu().extend([(1, 0), (3, 0)])` | ほかの成分も一緒に解く。答えは `m.component(1)` |
| `m.definitions(式)` | 式に出てくる K の定義の LaTeX。3×3 までは h_n の式、大きい行列は逆行列のまま |
| `m.kernel_inputs()` | 全ての解いた成分について、K の計算に必要な走査場 `.h`、ヒット数が必須の検出器番号 `.hits`（空でも、観測の無いピクセルがあるなら渡す）、回転の係数名 `.coeffs` |
| `m.kernels(h の地図, hits)` | K のピクセルごとの値。解けないピクセルとヒットの無いピクセルは NaN |

検出器が複数あるときは、(h, d) の組のリストを渡す。**d は、その検出器自身の偏光の軸で測った ψ で書く**（SBM と同じ）。

```python
g1, g2 = Coeff("g", real=True, det=1), Coeff("g", real=True, det=2)
map_make([(h, (1 + g1)*ideal), (h.rotate(pi/2), (1 + g2)*ideal)], Basis.iqu())   # 直交ペア
h1, h2 = Orientation("h", det=1), Orientation("h", det=2)
map_make([(h1, (1 + g1)*ideal), (h2, (1 + g2)*ideal)], Basis.iqu())              # 別々にスキャンする2個
```

- 90° 回した検出器の、焦点面に固定したずれの向きは、自分の軸から測るので `psi + chi - pi/2` になる
- 別々にスキャンする検出器では、ヒット数の割合 w^{(i)} = N_i/N が K に入る。ピクセルごとに違ってよい。
  同じ `h` を回した検出器どうしは、ヒット数が同じとする
- ポインティングのずれの1次の漏れは n = ±1, ±3 の成分だけなので、それも解けば T̂ = T、P̂ = P になる（ρ の1次まで）
- 雑音の重みは、すべての標本で同じとする
- `kernels` には、検出器が1個でもヒット数を渡すこと。SBM などは観測の無いピクセルの h を 0 としていて、
  h だけでは「向きが完全にそろったピクセル」と区別できず、漏れの無いピクセルとして扱われる。
  渡さないとき、使う h がどれもちょうど 0 のピクセルが一部にあれば、警告が出る
- 2枚の地図の相互スペクトルは「2枚の地図の相互スペクトル」の節。解き方が違うなら、`map_make(…, name="L")` で K の名前を分ける

### 差を取るか、一緒に解くか

行列の大きさ（`Basis`）と、検出器の差を取るかどうか（`difference`）は、別々に選ぶ。渡すデータの書き方は同じ。

```python
pair = [(h, (1 + g1)*ideal), (h.rotate(pi/2), (1 + g2)*ideal)]   # 直交ペア。d は、それぞれ自分の軸で書く
map_make(pair, Basis.qu(), difference=True)                      # 差 (d_1 - d_2)/2 を取り、Q, U を解く（普通の差分検出）
map_make(pair, Basis.iqu())                                      # 差を取らずに、一緒に T, Q, U を解く
```

ゲイン差 g_1 - g_2 があるときの、T から P̂ への漏れ:

| データ | `Basis.iqu()`（3×3） | `Basis.qu()`（2×2） |
|---|---|---|
| 検出器1個 | 漏れない | **2 K_{2,0} T がそのまま漏れる** |
| 直交ペアの差（`difference=True`） | 漏れない。代わりに T̂ = (g_1 - g_2) T/2 になる | (g_1 - g_2) K_{2,0} T |
| 直交ペアを一緒に解く | 差の 2×2 と同じ | 差の 2×2 と同じ |

- `difference=True` は、2個目の信号を1個目の軸で書き直してから引く。作った差は `m.signals[0]` で見られる
- 差を取れるのは、同じ `h` でスキャンする、向きが 90° 違う2個だけ。ほかの組はエラーになる
- 動かせる例は [examples/tutorial.ipynb](examples/tutorial.ipynb) の 5 にある
- 差を取って T, Q, U を解いたときの T̂ は、温度の地図ではなく、差に残った T の漏れを表す
- 一緒に解いた P̂ が差の 2×2 と同じになるのは、T, Q, U か Q, U だけを解くとき。(1, 0) なども解くと、違う地図になる
- T を解かないのに、信号の T が検出器の間で打ち消し合わないとき（検出器1個で `Basis.qu()` など）は、警告が出る。
  T をわざと残すなら、そのまま使ってよい。数 % のゲイン差のような、誤差による漏れでは出ない
- SBM の `Basis.qu` の説明には「pair difference の 2×2」とあるが、解く行列は spinspec と同じで、差は取らない。
  SBM でも、差を取った信号（`sky_signal(…, pair_difference=True)` など）を使う人が渡す

### K の数値

走査を作る前に `m.kernel_inputs().h` を見ると、必要な地図の名前と (n, m) がわかる。
ゲイン差のある直交ペアでは `{"h(2,0)": (2, 0), "h(4,0)": (4, 0)}`。信号の成分に加えて、行列を作るのに必要な成分も含む。
同じ走査を使う検出器なら、SBM の h の地図から次のように取り出せる。

```python
import sbm

H = sbm.HMaps.load("h_maps_det_xxx.h5")
needed = m.kernel_inputs()
h_maps = {name: H.h(n, k) for name, (n, k) in needed.h.items()}
K = m.kernels(h_maps, hits=H.hits)
```

## HWP

`Mueller` に HWP の Mueller 行列を渡すと、その後ろにある検出器の信号 d ができる。書かない要素は、理想の HWP の値になる。

```python
eps, q = Coeff("eps", real=True, latex=r"\epsilon"), Coeff("q", real=True, latex=r"\varphi")
M = Mueller(QI=eps*cos(2*phi + q), UI=eps*sin(2*phi + q))     # T から偏光への漏れ
d = M.signal(T, P)                                            # T + ½ε e^{-iϕ} T e^{-4iφ} + ½P e^{-i(2ψ+4φ)} + 共役の2項
m = map_make((h, d), Basis.iqu(hwp=True))                     # P̂ = P + ε e^{-iϕ} K_{(2,4),(0,4)} T + …
```

信号は litebird_sim、SBM の `hwp_mueller` と同じ d = (1, cos 2ξ, sin 2ξ)·R(φ)ᵀ M R(φ)·R(ψ) (T, Q, U)ᵀ。
空によらない信号も書ける（「HWP 同期信号」の節）。

| 要素（HWP の座標で一定のとき） | 信号の成分 S̃_{n,m}（ξ = 0） | (n, m) | 要素が e^{ikφ} で変わるとき |
|---|---|---|---|
| m_II | m_II T | (0, 0) | (0, k) |
| b = (m_QQ - m_UU)/2 + i(m_UQ + m_QU)/2 | ½ b* P | (2, 4) | (2, 4+k) |
| a = (m_QQ + m_UU)/2 + i(m_UQ - m_QU)/2 | ½ a P | (2, 0) | (2, -k) |
| c = m_QI + i m_UI | ½ c* T | (0, 2) | (0, 2+k) |
| κ = m_IQ + i m_IU | ½ κ* P | (2, 2) | (2, 2+k) |

- 要素に書けるのは、数、実数の係数と、`cos(k*phi + …)`、`sin(k*phi + …)`。m_XY は、入る Y が、出ていく X に混ざる量
- 要素は、HWP と一緒に回る座標で書く。望遠鏡に固定した座標で書くなら `Mueller(…, frame="telescope")`。
  上の漏れは、望遠鏡の座標では `4*phi` になる
- 偏光角 ξ の検出器は `M.signal(T, P, xi)`。`map_make` には、自分の偏光の軸で書き直して渡す。HWP の後ろでは
  角度の符号が逆になる: `(h.rotate(-xi), M.signal(T, P, xi).rotate(-xi))`
- 一定の角度の誤差は `phi + Delta`、HWP と一緒に変わるゲインは `(1 + g*cos(4*phi))*d` と書ける。
  φ とともに変わる角度の誤差は、下の「φ とともに変わる角度の誤差」の節

### HWP 同期信号

空によらない信号は、d に足すか、`Mueller` の `I`、`Q`、`U`（HWP から出ていく信号）に書く。

```python
A = Coeff("A", real=True)
xi = Coeff("xi", real=True, latex=r"\xi")
M.signal(T, P) + A*cos(4*phi + q)                             # 検出器によらない、無偏光の信号
Mueller(Q=A).signal(T, P, xi)                                 # HWP の偏光した放射: A cos(2φ - 2ξ) が足される
M.signal(T + Coeff("T0", real=True), P)                       # 空の平均 T0 の漏れ
```

`Mueller(Q=A)` は litebird_sim の `add_2f`、`I`・`Q`・`U` 全体は SBM の `hwp_synchronous_signal` と同じ信号になる。

- 空によらない項は、スキャンだけで決まる固定の地図になる。C_ℓ には A² C_ℓ^{K,K} の形で入り、3j 記号の和は付かない
- 空との積は、空の平均が 0 なので C_ℓ の期待値に残らない。1回の観測では、平均が 0 のばらつきとして残る
- 一様な項（d に足した定数など）は、T̂T̂ の ℓ = 0 だけに 4π δ_{ℓ0} の形で出る
- 成分 (0, k) も一緒に解けば（`Basis.iqu(hwp=True).extend([(0, 4)])`）、kφ の信号は地図から厳密に消える
- 同じ走査の直交ペアを一緒に解くと、無偏光の 2f は P̂ から消え、偏光した 2f は残る
- 扱えるのは、時間によらない振幅だけ
- **2f の信号には、下の `fast_hwp=True` を使わない。** 近似では 2f の項がちょうど 0 になるが、振幅が大きいと実際の漏れは
  無視できない。自分の走査の h の地図で確かめる

### φ とともに変わる角度の誤差

HWP の本当の角度が、解析に使う角度 φ と δ(φ) だけ違うとき（角度を測る目盛りの偏心など）は、信号 d に `shift_hwp` を掛ける。

```python
a = Coeff("a", real=True)
d = (M.signal(T, P) + A*cos(2*phi)).shift_hwp(a*cos(2*phi + q))      # δ(φ) = a cos(2φ + ϕ) [rad]
map_make((h, d), Basis.iqu(hwp=True))
```

中身は、δ の1次までの展開。

    d(ψ, φ + δ) → d + δ(φ) ∂_φ d,    ∂_φ d の成分は -i m S̃_{n,m}

- **符号: 本当の角度 = φ + δ(φ)。** φ は解析に使う角度で、h もこの φ で作る。測った角度が、本当の角度より ε だけ大きいなら δ = -ε
- `delta` に書けるのは、実数の係数を付けた `cos(k*phi + …)`、`sin(k*phi + …)` の和（k は 1 以上）。k = 0 にあたる一定の誤差はエラーになる。
  信号の `phi` を `phi + Delta` と書けば、近似なしで入る（`Mueller` では `frame="telescope"` として、要素の `phi` をそう書く）
- 理想でない `Mueller`、同期信号、`displace` のずれが入った信号にも使える。元の信号の φ は、すべて本当の角度とみなす。
  だから、ほかの誤差を入れてから**最後に掛ける**
- 時間とともに変わる誤差と、δ の2次以上の信号は扱えない。理想の HWP の偏光の信号では、落とした項は大きくて (4δ)²/2 倍
  （δ = 1° で 0.24%）
- 速い回転の近似では、δ で m がずれた成分のうち、解く成分と m がちょうどそろうものだけが残る。理想の HWP では、
  k = 4 で P が T̂ に、k = 8 で P* が P̂ に漏れる
- 2f の同期信号は、k = 2 の誤差で一部が 4f になり、P̂ に漏れる。ただし、誤差が小さいと、
  近似で消える 2f そのものの漏れの方が大きいことがある。比べるときは、近似しない h を使う

**C_ℓ の δ² の項は、全部はそろわない**（`complete_order(a)` は 1）。δ の無いときの T̂、P̂ に入っている項と、2次の項の積が抜ける。
理想の HWP で `map_make` を使うときに抜けるのは、次の項だけ。もとの BB が 0 なら、E から B への漏れは δ² まで正しい。

| C_ℓ | 抜ける項 |
|---|---|
| T̂T̂ | なし |
| ÊÊ、B̂B̂ | 2 Re κ C^{EE}、2 Re κ C^{BB} |
| T̂Ê、T̂B̂ | Re κ C^{TE}、Im κ C^{TE} |
| ÊB̂ | Im κ (C^{EE} - C^{BB}) |

κ は、2次の項が P̂ の中の P に掛ける係数の全天平均（偏光の変調が弱まる効果）。速い回転では -8⟨δ²⟩ で、
δ = a cos(kφ + ϕ) なら -4a²。T の漏れや同期信号が δ の無いときから P̂ に入っていれば、それと2次の項の積も抜ける。

### 速い回転の近似

`Orientation("h", fast_hwp=True)` を使うと、m ≠ 0 の h を 0 とみなした短い式になる。

```python
fast = Orientation("h", fast_hwp=True)
map_make((fast, d), Basis.iqu(hwp=True)).P                    # P + ε e^{-iϕ} h_{2,0} T
```

- `project` にも `map_make` にも効く。K が h 1つで書けるときは h のまま残り、`kernels` はその h の地図を返す
- **消えた項は、効果が無いのではなく、m ≠ 0 の h に比例して小さい。** 残る項が無いときや、
  消えた項の係数が大きいときは、近似しない式を使う

## 文字

| 書き方 | 意味 |
|---|---|
| `Sky(name, spin, real=False, latex=None, odd=None)` | 統計的に等方なスカイ場。成分の名前と `odd` は「スカイ場の相関」の節 |
| `Scan(name, spin, latex=None, m=0)` | 決定論的なスキャン場 |
| `Mask(name, latex=None)` | 地図に掛けるマスク（ピクセルごとの重み）。スピン 0 の実のスキャン場 |
| `Orientation("h", det=1)` → `h(n, m)` | スキャンの平均 ⟨e^{i(nψ+mφ)}⟩。`h(-2)` は `h(2)` の共役、`h(0)` は1。`fast_hwp=True` で m ≠ 0 を 0 とみなす |
| `Coeff(name, real=False, det=None, ell=False)` | 定数。`det` は検出器の番号、`ell=True` で ℓ に依存 |
| `phase(k, Delta)` | e^{ikΔ}（Δ は実数の係数） |
| `conj(x)` | 複素共役 |
| `eth(x)`、`eth_bar(x)` | ð x、ð̄ x（x はスカイ場の式か信号）。スピンが 1 上がる、下がる |
| `O(rho**2)` | 展開で落とした項の大きさ。信号に足しておく（「式を次数で切る」の節） |

- ℓに依存する係数は、スキャン場より先にスカイ場に掛ける: `h(2)*(b*T)`
- スカイ場どうしの積はエラーになる。スカイ場を含まない項は、固定の地図として扱う（「HWP 同期信号」の節）

## 規約

SBM 0.5（2026年11月以降の `sbm.conventions`）、litebird_sim、Falcons.jl の `make_h_maps` の h_{n,m} と同じ符号。

| 量 | 定義 |
|---|---|
| 信号 | d = T + ½(P e^{-2iψ} + P* e^{2iψ})、P = Q + iU |
| スキャン場 | h_{n,m} = ⟨e^{+i(nψ+mφ)}⟩。スピンは n だけで、m は HWP 角 φ のラベル |
| 係数 | P: -(E+iB)、P*: -(E-iB)（healpy と同じ） |
| スペクトル | C_ℓ^{fg} = 1/(2ℓ+1) Σ_m ⟨f_ℓm g*_ℓm⟩（スキャン場では平均を取らない） |
| 微分 | ð: √((ℓ-s)(ℓ+s+1)) 倍、ð̄: -√((ℓ+s)(ℓ-s+1)) 倍。ð = -(∂_θ + i ∂_φ/sinθ - s cotθ) |
| ずれ | SBM 0.5 の `abs_pointing`、`hwp_wedge`、`diff_pointing` と同じ ρ, χ（2次の項まで式で一致） |

h の地図を使うときは、この規約の h_{n,m} に直す:

| 地図 | 直し方 |
|---|---|
| litebird_sim と Falcons.jl の `make_h_maps`、`sbm.HMaps.load` | そのまま。litebird_sim と Falcons.jl の (0, 0) はヒット数 |
| 古い Falcons.jl の `get_scanfield`（ファイルに `h` と `toml/spin_n` がある） | 複素共役を取る |
| その古いファイルを `sbm.HMaps.load_legacy` で読んだもの | `np.conj(H.h(n, -m))` |
| h_{n,m} = ⟨e^{-i(nψ+mφ)}⟩ と定義した地図 | 複素共役を取る。ψ に π/2 を足してあれば、下の表の2行目 |
| HWP 角を逆向きに測ったもの（偏光が ψ - 2α で回る TOD の α） | (n, m) を (n, -m) と読み替える |
| SBM 0.4 までと Takase et al. (2024) の h_{n,m} | (n, m) を (n, -m) と読み替える。古い Falcons.jl のファイルを読んだものは、ファイルの値から上の行に従って直す |

Falcons.jl の新旧は関数の名前で見分ける（版の番号 1.0.2 は両方にある）。座標系の既定も違い、`make_h_maps` は銀河座標、
`get_scanfield` は黄道座標。空の地図と同じ座標系の h を使うこと。

### ψ の原点

litebird_sim と Falcons.jl の ψ（新旧とも同じ）は、検出器の +x 軸の向きを、東から北へ測った角度。南から東へ測った
+x 軸の向きは ψ + π/2 になる。一方 litebird_sim の信号は d = T + Q cos 2ψ + U sin 2ψ で、ψ をそのまま使う。
つまり偏光の軸は、+x 軸ではなく、それと直交する軸になる。どちらを使うかは、データ（TOD）の作り方に合わせる。

| TOD の偏光の軸 | h_{n,m} | ずれの向き χ |
|---|---|---|
| ψ の向き（litebird_sim、SBM） | そのまま | χ_fp + π/2 |
| +x 軸の向き（ψ + π/2） | i^n 倍（h_2 は符号が変わり、h_4 は変わらない） | χ_fp |

χ_fp は、焦点面で +x から +y へ測ったずれの向き（ビームは +z）。
h の地図には検出器の偏光角 `pol_angle_rad` が入っていない。HWP の無い検出器では `h.rotate(pol_angle)` とし、χ からその分を引く
（HWP があるときは「HWP」の節）。
導いた式は同じで、入れる数値だけが変わる。ずれも誤差も無い検出器なら、どちらでも P̂ = P になる。

SBM 0.4 までは χ の定義も違う（0.4.2 の χ は、いまの -χ - π/2。直交ペアの2個目の測り方も違う）。

## スカイ場の相関

スカイ場は「スピン」と「T, E, B への応答」の組で持つので、相関は T, E, B で一度だけ決める。
既定では、パリティの違う TB と EB だけが 0。

```python
P_hat = P + 2*h(2)*T
power_spectrum(P_hat, stats=SkyStats(nonzero=["TB", "EB"]))   # TB と EB も残す
power_spectrum(P_hat, stats=SkyStats(zero=["TE"]))            # TE も 0 にする
```

組は、1文字の成分なら `"TB"`、ほかは `("B", "B_dust")` のように書く。式に無い成分の名前があると、警告が出る（書き間違いの用心）。

`P` 以外の場の成分の名前は、場の名前から決まる。数値を渡すときも、この名前を使う。

```python
dust = Sky("P_dust", 2)                       # 成分は E_dust と B_dust。Sky("X", 2) なら E_X と B_X
V = Sky("V", 0, real=True, odd=True)          # 円偏光。パリティが奇（T や E と相関しない）
stats = SkyStats(zero=[(x, y) for x in "TEB" for y in ("E_dust", "B_dust")])     # CMB と前景は無相関
```

パリティは、場の名前ではなく `odd` で決まる（`T`、`E`、`B` だけは名前どおりの意味）。省くと、スピンのある場では B にあたる成分が奇、
実場では偶になる。詳しくは [EXTENDING.md](EXTENDING.md) の 3。

## 2枚の地図の相互スペクトル

2つの周波数や2つの検出器群の地図は、2枚目を `other` に渡す。

```python
m1 = map_make((h1, (1 + g1)*ideal), Basis.iqu())
m2 = map_make((h2, ideal.displace(rho, psi + chi)), Basis.iqu(), name="L")
cl = eb_spectra(m1.P, m1.T, other=(m2.P, m2.T))       # TT, EE, BB, EB, BE, TE, ET, TB, BT
cl["BE"].compact()                                    # 1枚目の B と、2枚目の E
```

- 1文字目が1枚目、2文字目が2枚目の地図。LaTeX では、2枚目の推定値と F、G に ' が付く
- 短い形、マスク（`eb_spectra(W1 * m1.P, other=W2 * m2.P)["BB"].decouple()`）、数値の評価も、1枚のときと同じように使える
- 走査か解く成分が違う2枚では、`map_make(…, name="L")` で K の名前を分ける。走査が違うなら、`Orientation("h", det=2)` のように
  h も分ける（同じ h は、同じ走査とみなす）

E と B に分ける推定値のスピンは、2 でなくても、正なら何でもよい。

## 式を次数で切る

小さい量（ゲイン差、ずれなど）の次数を数えて、必要な次数までの式にできる。

```python
g = Coeff("g", real=True)
d = (1 + g) * ideal.displace(rho, psi + chi, order=2)          # ずれを2次まで展開した信号
BB = eb_spectra(map_make((h, d), Basis.iqu()).P)["BB"]         # 73 項。そろっていない3次以上の項も入っている

BB.complete_order(rho, g)              # 2。少なくとも何次までそろっているか
BB.truncate(2, rho, g)                 # 2次までの項だけの式。43 項
BB.order(1, rho, g)                    # ちょうど1次の項だけの式。2 g C_ℓ^BB
BB.truncate(2, rho).truncate(1, g)     # 量ごとに別の次数で切る
```

- 次数は、渡した量のべきの合計。上の例では ρ²、ρg、g² がどれも2次。e^{iΔ} のような係数は、Δ = 0 のまわりで展開する
- 結果はふつうの C_ℓ の式なので、`latex`、`compact`、`terms`、`evaluate_maps` がそのまま使える。
  マスクした地図では、`BB.truncate(2, rho).decouple()` のように、先に切る
- 地図の式でも使える: `m.P.order(1, rho, g)`、`m.P.truncate(1, rho, g)`
- `displace` と `shift_hwp` は、落とした項の大きさを信号に記録する。`complete_order` は、それが相手のいちばん低い次数の項に
  掛かるとして答える。落とした項が実際には効かず、もっと高い次数までそろっていることもある。何も落としていなければ `inf`
- そろっていない次数まで求めると、警告が出る。`displace` なら order を大きくする
- **手で展開した信号には、落とした項の大きさを足しておく**: `d = ideal + … + O(rho**2)`。値も式の形も変わらない。
  書かないと、落とした項は無いとみなす
- 動かせる例は [examples/tutorial.ipynb](examples/tutorial.ipynb) の 5 の終わりにある
- K の定義に入っている量（`h.rotate(Delta)` の Δ）は、次数に数えない。K は展開せずに残るので、`truncate` の式の誤差は、
  やはり切った次数より上になる。`order` は、1つの次数だけを取り出せないのでエラーになる

## C_ℓ の短い形

`eb_spectra` の結果に `compact()` を付けると、同じ式を短く書き直す。

```python
eps, A, q1, q2 = (Coeff(x, real=True) for x in ("eps", "A", "q1", "q2"))
M = Mueller(QI=eps*cos(2*phi + q1), UI=eps*sin(2*phi + q1))
m = map_make((h, M.signal(T, P) + A*cos(4*phi + q2)), Basis.iqu(hwp=True))
BB = eb_spectra(m.P)["BB"].compact()
print(BB.latex(), *BB.definitions(), sep="\n")       # Jupyter では、BB だけで式と定義が表示される
```

T の漏れ ε と 4f の同期信号 A がある HWP（検出器1個）の B̂B̂ は、13 項から次の 3 項になる。

    C_ℓ^BB + ε² Σ_{ℓ1 ℓ2} (2ℓ1+1)(2ℓ2+1)/4π (ℓ1 ℓ2 ℓ; -2 0 2)² { C_ℓ1^BB[F_T]  ℓ1+ℓ2+ℓ が偶数 } C_ℓ2^TT + A² C_ℓ^BB[F_0]
                                                               { C_ℓ1^EE[F_T]  奇数          }
    F_T = e^{iϕ1} K_{(2,4),(0,-4)} + e^{-iϕ1} K_{(2,4),(0,4)}

- `F_S` は P̂ の中で空の場 S に掛かる走査の場、`G_S` は T̂ の側（T̂ = Σ_S Re[G_S S]）。S = 0 は空によらない項。
  係数に共通の実数の因子は、外に出してある。走査の場が1つだけなら、名前を付けずに `K_{2,0}` のように書く
- `C^{XY}[A, B]` は、A の X 成分と B の Y 成分のスペクトル。1つしか無ければ A = B。
  E と B は healpy と同じ A_ℓm = -(E + iB)_ℓm で、スピン 0 の場では E が実部、B が虚部
- 走査の場のスピンが負なら、複素共役 `F_S^{*}` の E と B で書く
- マスクの書き方は「マスク」の節
- ℓ に依存する係数は、実数（`real=True`）でなければならない

LaTeX ではなくデータとして項を取り出すなら、`eb_spectra(m.P)["BB"].terms`（[EXTENDING.md](EXTENDING.md) の 6）。
数値は、下の「数値にする」の `evaluate_maps` で出る（長い式のまま計算するが、値は同じ）。F の地図や、その E と B を見たいときは次のようにする。

```python
import healpy as hp

F = BB.fields["F_{T}"].evaluate_pixel(coeffs={"q1": 0.3}, fields=K)    # K は m.kernels(…) で作る
E, B = hp.map2alm_spin([F.real, F.imag], 2)            # C^{EE}[F_T]、C^{BB}[F_T] は hp.alm2cl(E)、hp.alm2cl(B)
```

短くなるのは、同じ空の場に走査の場がいくつも掛かるとき。ポインティングのずれ（1次、検出器1個）の B̂B̂ は 43 項から 22 項で、
まだ長い。ÊB̂ は項の数が変わらず（21 項）、文字数はかえって増える。

## マスク

空の一部だけを使うときは、作った地図に `Mask` を掛けてから C_ℓ を求める。0 と 1 だけでなく、縁をなめらかにした重みでもよい。

```python
W = Mask("W")
cl = eb_spectra(W * m.P, W * m.T)        # マスクした地図の C_ℓ。T̂ に別の Mask を掛けてもよい
cl["BB"].compact()                       # 短い形

BB = cl["BB"].decouple()                 # もとの C_ℓ に戻した式。decouple は、compact の前に付ける
print(BB.latex(), *BB.definitions(), sep="\n")

mixing_matrix(W).definitions()           # 混合行列 M の式だけ。definitions("BB") なら EE と BB の分だけ
```

式の例は [examples/mask.py](examples/mask.py)、値を出してシミュレーションと比べる例は [examples/tutorial.ipynb](examples/tutorial.ipynb) の 8 にある。

マスクした地図の C_ℓ は、W だけが掛かった項と、残り D に分かれる。W だけの項は、もとの C_ℓ に混合行列 M を掛けたもの。
両辺に M の逆行列を掛けると、次の形になる。

    Ĉ_ℓ^BB = (マスクが無いときの、結合のない項) + Σ_ℓ' ( [M^{-1}]^{BB,EE}_ℓℓ' D_ℓ'^{ÊÊ} + [M^{-1}]^{BB,BB}_ℓℓ' D_ℓ'^{B̂B̂} )

    M^{BB,BB}_ℓℓ' = (2ℓ'+1)/4π Σ_ℓ1 (2ℓ1+1) (ℓ1 ℓ' ℓ; 0 -2 2)² C_ℓ1^{WW}    ℓ1+ℓ'+ℓ が偶数の項だけ
    M^{BB,EE}_ℓℓ' = 同じ式                                                 奇数の項だけ（E から B への漏れ）

- 誤差の無い検出器なら D = 0 で、Ĉ^BB = C^BB がそのまま出る
- M の式は、理想の地図 W P、W T の `eb_spectra` から読み取っている
- `D_ℓ` の長い形は `BB.rest["BB"].latex()`。D が 0 の成分は `rest` に入らない
- 短い形では、マスクの成分は W 自身だけなので C^{EE}[W] ではなく C^{WW} と書く。C^{WE}[F] は、W と、F の E 成分のスペクトル
- マスクだけが掛かった項は、ほかの走査の場とまとめずに書く
- **マスクがあると、全天では消えていた項が残る。** スピンが 0 でない走査の場と、一様な項との積がそれ。たとえば直交ペアの
  ゲイン差では、B̂B̂ に g^{(1)} - g^{(2)} の1次の項（TE に比例）が出る。もとの C_ℓ に戻しても消えない
- M は ℓ' = ∞ までの行列で、式の中の逆行列は形だけのもの。値を出すときは、使う ℓ までで打ち切るか、ビンにまとめる
  （「もとの C_ℓ に戻した値」の節）
- TOD の一部を捨てる処理は、マスクではなく h に入る（残した標本だけで h を作る）

## 数値にする

まず `bb = eb_spectra(m.P)["BB"]` に対して `needed = bb.required_inputs()` を調べる。
式を簡約した後に必要な入力が返る。例えばゲイン差のある直交ペアの BB は、全天なら TT と BB を使い、
マスクを掛けた `eb_spectra(W * m.P)["BB"]` では EE と TE も使う。

| 属性 | 渡す値 |
|---|---|
| `needed.coeffs` | 定数の名前。値は `coeffs` に入れる |
| `needed.ell_coeffs` | ℓ に依存する係数の名前。同じ `coeffs` に ℓ = 0 からの配列を入れる |
| `needed.sky` | 空の成分対。例えば `("B", "B_dust")` を `sky` のキーに使う。1文字ずつなら `"TE"` も使える |
| `needed.maps` | 式に出る K、h、マスクなどの名前。`evaluate_maps` の `maps`、または `evaluate` の `scan` のキー。K の地図は `m.kernels(h の地図, hits)` で作る。単純平均の地図では h がそのまま出て、名前の `h(n,m)` から、必要な (n, m) が分かる（番号のある検出器なら `h[1](n,m)`） |

`evaluate_maps` に、h から作った K の地図、マスク、係数、空の C_ℓ を渡すと、導いた式の値が ℓ = 0 … lmax の配列で返る。
例の `w` はマスクの地図、`cl_tt` などは空の C_ℓ（ℓ = 0 からの配列）。

```python
m = map_make((h, ideal.displace(rho, psi + chi)), Basis.iqu())
K = m.kernels(h_maps, hits=H.hits)     # h_maps は上の「マップメイキング」の例
cl = eb_spectra(W * m.P, W * m.T)
coeffs, maps = {"rho": 1e-3, "chi": 0.1}, {"W": w, **K}
sky = {"TT": cl_tt, "EE": cl_ee, "BB": cl_bb, "TE": cl_te}
cl["BB"].evaluate_maps(lmax, coeffs, sky, maps).real

cl["BB"].decouple().rest["BB"].evaluate_maps(lmax, coeffs, sky, maps)      # 残り D だけ
```

- 地図は HEALPix の RING の並び。healpy が要る（`pip install ".[maps]"`）
- **マスクが 0 のピクセルでは、K の値が無くても（NaN でも）よい。** 重みが 0 でないのに K の無いピクセルがあるとエラーになる
- 空の C_ℓ は、lmax より上まで渡す。上の ℓ2 からも漏れてくるため。和は、渡した長さまで取る。
  ちょうど lmax までだと、上端に近い ℓ が小さく出る（|b| > 20° のマスクの BB を lmax = 128 で求めると、ℓ = 100 で本来の 98%、ℓ = 128 で 74%）
- 結合項（マスクや走査の場との和を取る項）に使う C_ℓ の配列は長さをそろえる。lmax に届かないか、式に使うほかの配列より短いとエラーになる。
  BB が全て 0 の場合も、EE と一緒に使うなら `np.zeros_like(ee)` とする
- 導出時に相関なしとした成分対（既定では EB と TB）に 0 でない値を渡すと、その値が結果に効く式ではエラーになる。
  EB を考慮するなら `eb_spectra(m.P, stats=SkyStats(nonzero=["EB"]))` で式を作る。効かない式（誤差の無い検出器の BB や、
  それにマスクを掛けたものなど）では結果が変わらないので、渡してあってもよい
- 走査の場は、ℓ1 = 3 nside - 1 まで展開する（`lmax_scan` で変えられる）。地図から作った C_ℓ と同じように、nside に近い ℓ では
  ピクセルの粗さによる誤差が出る
- ℓ1 と ℓ2 の和は、相関関数の積にして求める。3j 記号の和と同じ値で、ずっと速い（56 項の式で、nside 512、lmax 1000 なら 8 秒ほど）
- 地図の代わりに係数 h_ℓm を渡す `evaluate` もある（検証用。走査の場の積があると遅い）。`method="3j"` とすると、
  和を 3j 記号で定義のとおりに取る

### もとの C_ℓ に戻した値

`decouple()` の結果にも `evaluate_maps` があり、混合行列の逆を掛けて、もとの C_ℓ に戻した値を返す。

```python
BB = cl["BB"].decouple()
BB.evaluate_maps(300, coeffs, sky, maps)                       # ℓ ごとに戻す。ℓ = 0 … 300 の配列
bins = Bins([*range(2, 22), *range(22, 303, 10)], dl=True)     # ビンの境目。2 ≤ ℓ < 3, …, 292 ≤ ℓ < 302
BB.evaluate_maps(bins, coeffs, sky, maps)                      # ビンごとの値。横軸は bins.ell

M = mixing_matrix(W).evaluate_maps(bins, {"W": w})             # 混合行列の値
M.decouple({"EE": ee_map, "BB": bb_map})["BB"]                 # 自分で作った地図の C_ℓ を、同じ手順で戻す
M.blocks["BB", "EE"], M.condition("BB")                        # M[ℓ, ℓ'] と、逆を取る行列の条件数
mixing_matrix(W1, other=W2)                                    # マスクの違う2枚の地図の相互スペクトルなら
```

マスクした地図の C_ℓ を求め、使う ℓ の混合行列の逆を掛ける。実際の地図の解析（MASTER 法、NaMaster）と同じ手順なので、
値は、その解析で得られる C_ℓ の平均になる。

- ビンの中では C_ℓ を一定とみなす。`dl=True` なら ℓ(ℓ+1)C_ℓ/2π を一定とみなし、値もそれで返す（NaMaster の `is_Dell` と同じ）
- **マスクが狭いと、近い ℓ を区別できず、ℓ ごとには戻せない。** 条件数が 10⁵ を超えたらエラーになるので、ビンの幅を広げる。
  丸いマスクなら、幅の目安は 360° ÷ マスクの直径（度）
- **幅の広いビンでは、低い ℓ の BB に E からの漏れが残る。** ビンの中で EE は一定でないため。|b| > 20° のマスクに幅 10 のビンなら、
  最初のビンの BB は、重力レンズの BB の 86 倍になる（`dl=True` のとき。`dl=False` なら 248 倍）。上の例のように、低い ℓ だけ
  幅を 1 にすると、2% のずれで戻る
- そのため系統誤差の影響は、もとの空の C_ℓ とではなく、同じビンで系統誤差の係数を 0 にした値と比べる
- **上端に近い ℓ には、lmax より上からの漏れが残る**（最後の数個で、数%から数十%）。lmax は使う ℓ より上まで取り、空の C_ℓ はさらに上まで渡す
- EE と BB、TT、EB、TE、TB は、それぞれ別に解く。EE と BB だけは混ざるので、`M.decouple` には一緒に渡す
- E から B への漏れで増えるばらつきを減らす方法（pure-B）は入れていない

## 式の導き方と適用範囲

`spectrum.py` の冒頭の公式を、すべての項の組について足す。スキャン場の無い項は H = 1 として
ℓ1 = 0 だけを残す。P と h_2 T の交差項が消えるのはこの規則による。
互いに複素共役な項は 2 Re[…] にまとめる。

使えるのは、全天か、マスクを掛けた空で、スカイ場について1次で（スカイ場の無い項は足してよい）、スカイ場が統計的に等方なとき。
`examples/gain_angle.py` は行列を解かない単純な平均で、検出器2個の式は、どのピクセルでもヒット数が同じと仮定している。
違うときは `map_make` を使う。

`map_make` の C_ℓ には K のパワースペクトルが入る。K は h_n の割り算を含むので、h_n のスペクトルでは書けない。
数値にするには、h_n の地図から `m.kernels` で K の地図を作り、`evaluate_maps` に渡す。

## 検証

`evaluate` は、導いた式を h_ℓm から数値にする（検証用）。
テストでは、乱数の h_ℓm（ℓ ≤ 5）について、球面上の直接積分と 10⁻¹² の相対精度で一致することを確かめている。
ψ 平均は、サンプルごとに作った模擬 TOD の平均と 10⁻¹³ で一致する。
マップメイキングは、ピクセルごとの模擬 TOD に cos nψ と sin nψ を最小二乗で当てはめた答えと 10⁻¹¹ で一致する
（ヒット数の違う検出器、直交ペアとその差、HWP、T, Q, U 以外も解く場合を含む）。その地図の C_ℓ も、導いた式と一致する。
SBM 本体（0.5.0、2026年12月18日の master）を動かした結果とも比べている（`tests/test_sbm.py`）。ゲイン差、偏光角の誤差、
ポインティングのずれ、ウェッジ（ρ の2次まで）、理想でない HWP、HWP 同期信号、複数の検出器、ほかの成分も解く場合について、同じ空と同じスキャンから作った
地図が、丸め誤差の範囲で一致する。そのうち4つの場合は、SBM の地図の C_ℓ の期待値も、導いた式と一致する。SBM が入っていなければ、このテストは飛ばされる。
入れるときは GitHub から（PyPI の `sbm` は同名の別物）: `pip install git+https://github.com/yusuke-takase/SBM.git`
ずれた検出器は、球面上で実際に動かした検出器の信号と比べ、誤差が ρ^(order+1) に比例して減ることを確かめている。
HWP の信号とその地図は、Mueller 行列をそのまま掛けた TOD と、それに cos, sin を最小二乗で当てはめた答えに一致する
（9つの要素と I, Q, U のすべてが 1f, 2f, 4f で変わる場合。`tests/test_hwp.py`）。SBM の `hwp_mueller`、`hwp_ip` とも成分ごとに一致する。
HWP 角の誤差は、行列に φ + δ(φ) をそのまま入れた TOD とその地図に対して、差が δ² に比例して減ることを確かめている。
δ で展開しない SBM の `hwp_angle_error` の地図とも、差は δ² に比例して減る。1次の項だけを比べると、残りは δ³ に比例する（`tests/test_sbm.py`）。
C_ℓ で抜ける項が上の表のとおりであることも、その TOD の地図の C_ℓ の期待値で確かめている（`tests/test_hwp_angle.py`）。
空によらない項の C_ℓ は、固定の地図を E と B に分けて直接積分した値と一致する（`tests/test_fixed_terms.py`）。
次数で切った式は、切る前の式の値を、小さい量の大きさの関数として展開した係数と一致する。`complete_order` の答えは、もっと高い次数まで
展開した信号の式と比べて確かめている（`tests/test_orders.py`）。
`compact()` の式は、LaTeX を読み直した値が `evaluate` と一致することを確かめている（`tests/test_compact.py`）。
マスクの式（`compact()`、混合行列、もとの C_ℓ に戻した式）も、LaTeX を読み直した値で確かめている（`tests/test_mask.py`）。
2枚の地図の相互スペクトルと、スピンが 1 や 3 の推定値も、直接積分、読み直した LaTeX、NaMaster（EB と BE を区別した混合行列）と比べている（`tests/test_cross.py`）。
`terms` は、説明に書いた式だけで計算した値が `evaluate` と一致する（`tests/test_terms.py`）。
`evaluate_maps` は `evaluate` と、速い和は 3j 記号の和と比べている（`tests/test_maps.py`）。
混合行列の値は LaTeX の式と、ビンで戻した値は NaMaster と比べている（`tests/test_bandpower.py`。pymaster が無ければ飛ばす）。
模擬 TOD から、地図、マスク、もとの C_ℓ までを通して求めた厳密な平均とも、ピクセルの粗さによる差（nside 16 で、値の最大に対して 10⁻³ 以下）の範囲で一致する。
「ψ の原点」の表は、焦点面の姿勢から作った TOD で確かめている（`tests/test_pointing_angles.py`）。
出力した LaTeX も、読み直して数値にし（`tests/latex_value.py`）、直接積分と比べている。
直接積分の側（`tests/direct.py`）は、3j 記号も公式も使わず、球面調和関数も別に作る。

## ライセンスと引用

[MIT License](LICENSE)。研究に使ったときは、[CITATION.cff](CITATION.cff) のとおりに引用してほしい。
