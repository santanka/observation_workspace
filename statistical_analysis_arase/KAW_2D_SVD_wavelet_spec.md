# KAW検出アルゴリズムへの2D magnetic SVDの導入仕様

## 1. 目的と基本方針

Araseの電磁場データに対する既存のKAW検出アルゴリズムに、背景磁場に垂直な平面内での磁場スペクトル行列のSVD（以下、2D B-SVD）を導入する。

従来は固定FAC座標系の `Ex–By` を用いてE/B比、位相差、coherenceを評価していた。これを、時間・周波数ごとの磁場の主変動方向に基づいて定義した `Ex'–By'` に置き換える。

- 波数方位軸は磁場のみから推定する。電場を方向推定に使用しない。
- 波数の大きさはSVDから求めず、従来のTaylor仮説による変換を維持する。
- 既存のWavelet変換、Grinsted et al. (2004)に基づく平滑化、PSD規格化、KAW理論式、イベント検出・fittingの基本的な枠組みを維持する。
- 2D B-SVDはKAWの波数方向を独立に測定する手法ではない。Alfvénicな偏波を仮定して、E/B比の評価に適した成分を抽出する手法と位置付ける。

## 2. Wavelet変換の入力に関する前提

Wavelet変換以降の仕様を中心とするが、電場復元に用いる磁場とFAC座標系に用いる磁場を区別する必要がある。

### 2.1. 磁場と座標系

- $\mathbf B(t)$：瞬時磁場（背景磁場と擾乱を含む全磁場）。
- $\mathbf B_0(t)$：既存手法により求めた背景磁場。
- $\hat{\mathbf b}=\mathbf B/|\mathbf B|$、$\hat{\mathbf b}_0=\mathbf B_0/|\mathbf B_0|$。
- $\hat{\mathbf s}$：DSI-z方向（spin axis）の単位ベクトル。
- DSI-x, yはspin plane内の直接電場計測方向。
- FAC-zは $\hat{\mathbf b}_0$ に沿う。FAC-x, yは従来の定義を維持する。

内積・外積を計算する場合、対象ベクトルを同一時刻・同一座標系に揃えること。

### 2.2. DSI-z電場の復元

理想MHD近似 $\mathbf E\cdot\mathbf B=0$ を全電場に対して仮定し、瞬時磁場を用いてDSI-z電場を復元する。

$$
E_z^{\mathrm{DSI,est}}(t)
=-\frac{E_x^{\mathrm{DSI}}(t)B_x^{\mathrm{DSI}}(t)+E_y^{\mathrm{DSI}}(t)B_y^{\mathrm{DSI}}(t)}{B_z^{\mathrm{DSI}}(t)}.
$$

ここで使用する磁場は $\mathbf B_0$ ではなく $\mathbf B$ である。ただし、KAWは有限の平行電場を持つため、これは近似的な復元であり、真の平行電場は復元できない。

磁場のspin planeに対する符号付き傾斜角を以下のように区別する。

$$
\theta_{\mathrm{spin},0}=\arcsin(\hat{\mathbf b}_0\cdot\hat{\mathbf s}),
\qquad
\theta_{\mathrm{spin},B}=\arcsin(\hat{\mathbf b}\cdot\hat{\mathbf s}).
$$

従来の背景磁場に基づく角度は $\theta_{\mathrm{spin},0}$ に相当する。瞬時磁場を使った電場復元の事前品質管理には $\theta_{\mathrm{spin},B}$ を用いる。

暫定条件：

$$
|\theta_{\mathrm{spin},B}(t)|\ge 10^\circ.
$$

10°は発散的な復元値を抑えるための暫定値であり、Breneman et al. (2022)を参考にした従来の15°条件を一般的に置き換える実証済みの値ではない。設定値として変更可能にする。背景磁場の欠損、瞬時磁場の欠損、磁場強度ゼロ、分母の特異性なども品質管理の対象とする。

この条件をWavelet変換前に適用する。無効点をゼロで埋めて通常の有効データとして扱わない。欠損区間およびその影響を受けるWavelet係数・平滑化範囲の取り扱いは、既存の欠損処理と整合させる。

### 2.3. FAC変換

復元後の電場および磁場を背景磁場 $\mathbf B_0$ に基づく既存FAC座標系に変換する。背景場の推定方法やFAC座標系の定義は本変更の対象外とする。

以降、$E_x,E_y,B_x,B_y$ はFAC垂直成分を表す。Wavelet変換の入力となる波動成分の抽出・デトレンドは既存処理を維持する。

## 3. 複素Wavelet変換

FAC垂直電磁場の各成分について、既存の複素Wavelet変換を実行する。

$$
\mathbf W_E(t,s)=\begin{pmatrix}W_{E_x}(t,s)\\W_{E_y}(t,s)\end{pmatrix},\qquad
\mathbf W_B(t,s)=\begin{pmatrix}W_{B_x}(t,s)\\W_{B_y}(t,s)\end{pmatrix}.
$$

ここで $s$ はWavelet scale、$f_{\mathrm{sc}}(s)$ は対応する観測周波数。以下では $(t,f)$ と $(t,s)$ の表記を適宜使用する。

- E/Bで同一の時間・scale格子および互換性のあるWavelet規格化を用いる。
- 複素Wavelet係数を保持する。絶対値やPSDのみからクロススペクトルを復元することはできない。
- Cone of Influence (COI)、欠損、既存の周波数範囲制限を反映する。

## 4. 平滑化済み複素スペクトル行列

Grinsted et al. (2004)に基づく既存の時間・scale方向の平滑化演算子を $\mathcal S$ とする。

Grinsted型の $s^{-1}$ 重みを用いた表記では、磁場・電場・電磁場クロススペクトル行列は以下となる。

$$
\begin{aligned}
\mathbf J_B(t,s)&=\mathcal S[s^{-1}\mathbf W_B\mathbf W_B^\dagger],\\
\mathbf J_E(t,s)&=\mathcal S[s^{-1}\mathbf W_E\mathbf W_E^\dagger],\\
\mathbf J_{EB}(t,s)&=\mathcal S[s^{-1}\mathbf W_E\mathbf W_B^\dagger].
\end{aligned}
$$

$\dagger$ は複素共役転置。平滑化は各行列要素に適用する。

具体的には、

$$
\mathbf J_B=\begin{pmatrix}
P_{B_x}&C_{B_xB_y}\\
C_{B_xB_y}^*&P_{B_y}
\end{pmatrix},\qquad
\mathbf J_E=\begin{pmatrix}
P_{E_x}&C_{E_xE_y}\\
C_{E_xE_y}^*&P_{E_y}
\end{pmatrix},
$$

$$
\mathbf J_{EB}=\begin{pmatrix}
C_{E_xB_x}&C_{E_xB_y}\\
C_{E_yB_x}&C_{E_yB_y}
\end{pmatrix}.
$$

クロススペクトルの規約は $C_{XY}=\mathcal S(s^{-1}W_XW_Y^*)$ とする。この規約を既存の位相差・Poynting fluxの符号規約と照合すること。

### 実装上の注意

- 上式はGrinsted型の平滑化を示す。実際のPSD単位への規格化は既存コードの定義を確認し、二重に $s^{-1}$ やPSD変換係数を適用しないこと。
- auto-spectrumとcross-spectrumには整合した規格化と同一の平滑化・有効データ支持範囲を使用する。
- 複素クロススペクトルを先に平滑化する。絶対値、位相、coherenceを計算してから平滑化する処理とは区別する。
- SVDはスペクトル行列の平滑化後に実行する。
- 既存のPSD/coherence処理から再利用できる計算は再利用する。

## 5. 2D magnetic SVD

### 5.1. 実スペクトル行列

各 $(t,f)$ において、磁場スペクトル行列の実部を求める。

$$
\mathbf M_B=\operatorname{Re}(\mathbf J_B)
=\begin{pmatrix}a&c\\c&b\end{pmatrix},
$$

$$
a=P_{B_x},\quad b=P_{B_y},\quad c=\operatorname{Re}C_{B_xB_y}.
$$

実空間の任意の単位方向 $\hat{\mathbf n}$ への磁場射影パワーは $\hat{\mathbf n}^{\mathrm T}\mathbf M_B\hat{\mathbf n}$ である。この最大・最小化に対応する方向をSVDで求める。

### 5.2. SVDと固有値

$$
\mathbf M_B=\mathbf U\boldsymbol\Sigma\mathbf V^{\mathrm T},\qquad
\boldsymbol\Sigma=\operatorname{diag}(\lambda_{\max},\lambda_{\min}),
$$

$$
\lambda_{\max}\ge\lambda_{\min}\ge0.
$$

$\mathbf M_B$ は実対称半正定値行列であるため、SVDの特異値と固有値は一致する。`numpy.linalg.svd` または実対称行列用の `numpy.linalg.eigh` を使用してよい。ただし後者は固有値の順序が通常昇順となることに注意する。

$\mathbf v_{\max}$ と $\mathbf v_{\min}$ をそれぞれ最大・最小固有値に対応する単位ベクトルとする。

解析的な照合式：

$$
\lambda_{\max,\min}=\frac{a+b\pm\sqrt{(a-b)^2+4c^2}}{2},
$$

$$
\theta_{\max}=\tfrac12\operatorname{atan2}(2c,a-b),\qquad
\theta_{\min}=\theta_{\max}+\tfrac\pi2\pmod\pi.
$$

固有ベクトルを直接使用する場合、

$$
\theta_{\min}=\operatorname{atan2}(v_{\min,y},v_{\min,x})\pmod\pi.
$$

角度は診断・可視化用であり、射影計算に必須ではない。

### 5.3. 波数方位軸と新しいFAC軸

強斜め伝搬のAlfvénic fluctuationについて、

$$
\mathbf k_\perp\cdot\delta\mathbf B_\perp
=-k_\parallel\delta B_\parallel\simeq0
$$

を仮定し、最小変動方向を波数方位軸の推定値とする。

$$
\hat{\mathbf k}_\perp^{\mathrm{est}}\simeq\pm\mathbf v_{\min}.
$$

新しい右手系を背景磁場に垂直な平面内で定義する。

$$
\hat{\mathbf e}_{x'}=\begin{pmatrix}v_x\\v_y\\0\end{pmatrix}_{\mathrm{FAC}},\qquad
\hat{\mathbf e}_{y'}=\hat{\mathbf b}_0\times\hat{\mathbf e}_{x'}
=\begin{pmatrix}-v_y\\v_x\\0\end{pmatrix}_{\mathrm{FAC}},\qquad
\hat{\mathbf e}_{z'}=\hat{\mathbf b}_0.
$$

以下、$\mathbf q=\hat{\mathbf e}_{x'}$ と置く。$\mathbf q$ はFAC垂直面内の単位ベクトルであり、$\mathbf q\cdot\hat{\mathbf b}_0=0$。

SVDには180°の符号不定性がある。$x'$ と $y'$ の符号は連動させて右手系を保持する。同時符号反転はPSD、E/B比、対象クロススペクトル、coherence、位相差を変化させない。

### 5.4. 方向異方性

$$
A_B(t,f)=\frac{\lambda_{\max}-\lambda_{\min}}{\lambda_{\max}+\lambda_{\min}}.
$$

- $A_B\simeq1$：磁場変動が一方向に集中する。
- $A_B\simeq0$：主軸が不明瞭であり、波数方位軸の推定が不安定となる。

これは3D SVDのmagnetic planarityではなく、垂直平面内のdirectional anisotropy（linearityの指標）である。$A_B$ の閾値は未確定。設定可能とし、実データ検証前に確定値として扱わない。

全パワーゼロ、非有限値、固有値の縮退などでは方向を無効とする。丸め誤差を超えた半正定値性の破れがある場合は、スペクトル推定・平滑化・欠損処理を確認する。

## 6. DSI-z関連の電場復元誤差評価

### 6.1. 波数方位軸とDSI-zの内角

$$
\theta_{ks}(t,f)=\arccos(|\mathbf q(t,f)\cdot\hat{\mathbf s}(t)|),\qquad 0\le\theta_{ks}\le\pi/2.
$$

内積の絶対値を用いることでSVDの符号不定性を排除する。

### 6.2. 有限の平行電場に起因する復元誤差

瞬時磁場に沿う真の平行電場を $E_\parallel^{(B)}=\mathbf E^{\mathrm{true}}\cdot\hat{\mathbf b}$ とする。直接計測電場と磁場方向が正確であると仮定すると、$\mathbf E\cdot\mathbf B=0$ による復元誤差は、

$$
\mathbf E^{\mathrm{est}}-\mathbf E^{\mathrm{true}}
=-\frac{E_\parallel^{(B)}}{\hat{\mathbf b}\cdot\hat{\mathbf s}}\hat{\mathbf s}.
$$

したがって、$x'$ 方向の電場成分への誤差は、

$$
\Delta E_{x'}=-\frac{\mathbf q\cdot\hat{\mathbf s}}{\hat{\mathbf b}\cdot\hat{\mathbf s}}E_\parallel^{(B)}.
$$

幾何学的誤差係数を、

$$
Q_B=\left|\frac{\mathbf q\cdot\hat{\mathbf s}}{\hat{\mathbf b}\cdot\hat{\mathbf s}}\right|
=\frac{\cos\theta_{ks}}{|\sin\theta_{\mathrm{spin},B}|}
$$

と定義する。すると $|\Delta E_{x'}|=Q_B|E_\parallel^{(B)}|$ となる。

暫定条件：$Q_B\le1$。これは平行電場に起因する振幅誤差を $|E_\parallel^{(B)}|$ 以下に制限する幾何学的な条件である。真の平行電場は未計測なので、実際の相対誤差を保証するものではない。

### 6.3. 直接計測電場のノイズ増幅率

DSI-x, yの計測ノイズが同一分散かつ無相関であると仮定する。また、背景磁場・瞬時磁場・SVD方向の推定誤差はここでは考慮しない。

符号付き係数を

$$
r=\frac{\mathbf q\cdot\hat{\mathbf s}}{\hat{\mathbf b}\cdot\hat{\mathbf s}}
$$

とする。抽出電場は、spin plane内の直接計測電場 $\mathbf E_{\rm spin}$ を用いて

$$
E_{x'}^{\mathrm{est}}=(\mathbf q-r\hat{\mathbf b})\cdot\mathbf E_{\rm spin}
$$

と書ける。$\mathbf q-r\hat{\mathbf b}$ はspin plane内にあるため、ノイズ振幅の増幅率 $G_E$ の二乗は

$$
\boxed{G_E^2=|\mathbf q-r\hat{\mathbf b}|^2=1+Q_B^2-2r(\mathbf q\cdot\hat{\mathbf b})}.
$$

これは瞬時磁場による復元時の厳密な点ごとの幾何学的ノイズ利得（上記ノイズ仮定の下）である。

**注意：** FACとSVD方向は背景磁場を基準とするため、一般に $\mathbf q\cdot\hat{\mathbf b}\ne0$。したがって $G_E^2=1+Q_B^2$ は厳密には成立しない。背景磁場を用いて復元する場合、または瞬時磁場と背景磁場の差の寄与を無視できる場合に成立する。

従来の $Q_B\le1$ のみでは $G_E^2\le2$ を保証しない。ノイズPSD増幅を2倍以内とする従来の設計意図を厳密に維持するなら、別途 $G_E^2\le2$ の条件を設定する必要がある。現時点ではこれを設定可能な暫定条件とし、採用の有無を明示する。$Q_B$ と $G_E^2$ は両方計算・保存する。

### 6.4. Wavelet解析への適用上の制約

上記の誤差式は瞬時の射影・復元に対する式である。Wavelet変換および平滑化の支持範囲内で磁場方向や電場復元係数が変化する場合、中心時刻の $Q_B(t,f)$、$G_E^2(t,f)$ は局所的な品質指標であり、平滑化後PSDに対する厳密な誤差上限ではない。

瞬時磁場の傾斜角制限はWavelet変換前に行い、無効な電場復元値の周辺への混入を防ぐ。DFなど磁場方向の変化が大きい区間については、この局所近似の妥当性を検証する。

## 7. 新しい座標系でのスペクトル成分抽出

各 $(t,f)$ のSVDから求めた実数の2次元ベクトルを、$\mathbf q_2=(v_x,v_y)^{\mathrm T}$、$\mathbf p_2=(-v_y,v_x)^{\mathrm T}$ とする。

$$
\mathbf R=\begin{pmatrix}v_x&v_y\\-v_y&v_x\end{pmatrix}.
$$

同じ回転行列を平滑化済みスペクトル行列に適用する。

$$
\mathbf J'_E=\mathbf R\mathbf J_E\mathbf R^{\mathrm T},\quad
\mathbf J'_B=\mathbf R\mathbf J_B\mathbf R^{\mathrm T},\quad
\mathbf J'_{EB}=\mathbf R\mathbf J_{EB}\mathbf R^{\mathrm T}.
$$

KAW検出に使用する成分は以下のとおり。

$$
\begin{aligned}
P_{E_{x'}}&=\mathbf q_2^{\mathrm T}\mathbf J_E\mathbf q_2,\\
P_{B_{y'}}&=\mathbf p_2^{\mathrm T}\mathbf J_B\mathbf p_2=\lambda_{\max},\\
C_{E_{x'}B_{y'}}&=\mathbf q_2^{\mathrm T}\mathbf J_{EB}\mathbf p_2.
\end{aligned}
$$

auto-spectrumの虚部は理論上ゼロ。数値丸め誤差を除き、PSDは非負である。

実スペクトル行列を平滑化してSVDを行った後、同じ時間・周波数点で電磁場スペクトルを射影する。時変・周波数依存のSVD軸で各Wavelet係数を先に回転させてから平滑化する処理とは一般に等価でないため、混同しない。

## 8. 既存KAW検出への接続

### 8.1. E/B比

$$
R_{EB}(t,f)=\sqrt{\frac{P_{E_{x'}}(t,f)}{P_{B_{y'}}(t,f)}}.
$$

PSDが $(\mathrm{mV/m})^2/\mathrm{Hz}$ と $\mathrm{nT}^2/\mathrm{Hz}$ の場合、比の平方根の数値単位は km/s となる。既存のAlfvén速度規格化などは従来どおりとする。

### 8.2. 位相差とcoherence

$$
\Delta\phi_{EB}=\arg C_{E_{x'}B_{y'}},\qquad
\gamma^2_{EB}=\frac{|C_{E_{x'}B_{y'}}|^2}{P_{E_{x'}}P_{B_{y'}}}.
$$

既存コードがcoherenceとして $\gamma$ と $\gamma^2$ のどちらを採用しているかを確認し、既存の閾値との整合を取る。位相差についても既存のクロススペクトルの複素共役・符号規約を維持する。

### 8.3. Poynting flux、spectral fitting、その他

既存手法が選択された電磁場成分対からPoynting fluxを求める場合は、新しい $E_{x'},B_{y'}$ の成分対へ対応させる。背景磁場方向の全Poynting fluxを評価する場合は、$E_{x'}B_{y'}^*-E_{y'}B_{x'}^*$ の両項を区別し、既存の定義と正規化を維持する。

SVDにより抽出された成分は時間・周波数依存の軸に対する成分である。個別PSDの振幅やspectral indexは従来の固定FAC成分と同一の物理量ではないことに注意する。

### 8.4. Taylor仮説

従来の $f_{\rm sc}\to k_\perp$ または $k_\perp\rho_i$ への変換を維持する。SVDの方位軸を使った流速射影補正やEM-SVDによる波数推定は今回の変更範囲外とする。

ただし、既存のTaylor変換が復元電場から求めた流速に依存する場合、電場復元方式の変更によってその流速が変わる可能性がある。これは変換式の変更とは区別して確認する。

### 8.5. 有効データの選定

時間・周波数点ごとに以下を組み合わせて有効データを判定する。

- 既存のデータ品質条件、COI、欠損、ノイズ除去条件。
- 2D B-SVDの方向推定の有効性および方向異方性。
- $Q_B\le1$（暫定）。
- $G_E^2\le2$（必要に応じて有効化する暫定条件）。
- 既存のE/B比、位相差、coherence等に関する条件。

条件を満たさない周波数点はmaskする。KAWイベント全体の採否は既存の検出・fitting条件と、有効周波数データの数・範囲に基づいて判定する。方向異方性や有効周波数数の新たな閾値は未確定のため、既存設定を確認した上で設定可能にする。

既存のspin-tone noise除去条件が固定FACのExを前提にしている場合、新成分へ機械的に転用してよいか確認する。

統計解析においては、観測品質不足によりKAWの有無を判定できない時間と、有効な観測にもかかわらずKAWが検出されなかった時間を区別する。

## 9. 処理フロー

```text
[前処理]
瞬時磁場 B(t) と背景磁場 B0(t) を取得
    ├─ B(t) による瞬時磁場傾斜角 θ_spin,B を計算
    ├─ |θ_spin,B| >= 10°（暫定）で復元可能な時系列を選定
    ├─ E·B = 0 に基づき DSI-z 電場を復元
    └─ B0(t) に基づく既存FAC座標系に電磁場を変換
                 ↓
[Wavelet以降]
FAC垂直電磁場の複素Wavelet変換
                 ↓
Grinsted型平滑化済み複素スペクトル行列 J_B, J_E, J_EB
                 ↓
Re(J_B) に対する2D SVD
    ├─ λ_max, λ_min
    ├─ v_min → k_perp 方位軸（KAW偏波を仮定）
    └─ 方向異方性 A_B
                 ↓
右手系 x', y', z' の定義
                 ↓
θ_ks, Q_B, G_E² の計算・品質評価
                 ↓
平滑化済みスペクトル行列を x', y' に射影
                 ↓
P_Ex', P_By', C_Ex'By'
                 ↓
E/B ratio, phase difference, coherence
                 ↓
既存Taylor仮説による波数変換・既存KAW理論式との比較
                 ↓
有効周波数点の選定・既存イベント検出・spectral fitting
```

## 10. Codexへの実装指示

まず既存コードを確認し、Wavelet変換、Grinsted平滑化、PSD規格化、FAC変換、DSI-z復元、coherence、Taylor変換、イベント検出の実装箇所を特定する。

本仕様は既存コードを確認せずに作成したため、既存の関数名・変数名・配列次元・ファイル構造は仮定しない。既存コードの構造に合わせて最小限の変更で実装すること。特に背景磁場を用いた電場復元から瞬時磁場を用いた復元へ変更する箇所は、既存処理への影響を確認する。

追加で保存・診断できるようにする物理量（変数名は例）：

| 変数名（例） | 内容 |
|---|---|
| `theta_spin_0` | 背景磁場のspin plane傾斜角 |
| `theta_spin_B` | 瞬時磁場のspin plane傾斜角 |
| `svd_lambda_max`, `svd_lambda_min` | 磁場の最大・最小固有値 |
| `svd_kperp_hat` | 推定波数方位軸（座標系を明示） |
| `svd_phi_k` | FAC内波数方位角（mod 180°） |
| `svd_anisotropy` | $A_B$ |
| `theta_ks` | 波数方位軸とDSI-zとの内角 |
| `Q_B` | 有限平行電場に関する幾何学的誤差係数 |
| `G_E2` | 計測ノイズPSDの幾何学的増幅率 |
| `PSD_Ex_prime`, `PSD_By_prime` | SVD軸への射影後PSD |
| `C_Ex_prime_By_prime` | 射影後の複素クロススペクトル |
| `EB_ratio`, `EB_phase`, `EB_coherence` | KAW同定用物理量 |
| `valid_mask` | 時間・周波数ごとの品質mask |

既存の固定FAC成分による解析結果と比較できるようにし、既存の出力・処理を意図せず破壊しないこと。

### 最低限の検証項目

1. $\mathbf M_B=\begin{pmatrix}4&2\\2&1\end{pmatrix}$ について、固有値が5, 0、最小変動方位が116.565° (mod 180°)、$A_B=1$ となること。
2. $\lambda_{\max}+\lambda_{\min}=P_{B_x}+P_{B_y}$、$P_{B_{y'}}=\lambda_{\max}$ が数値誤差内で成立すること。
3. SVD軸が直交し右手系を満たすこと。両垂直軸の同時符号反転でE/B比・phase・coherenceが変化しないこと。
4. 理想的な直線偏波の合成電磁場について、元のFAC垂直軸を回転しても新しい成分対のE/B比が保存されること。
5. $\mathbf q\cdot\hat{\mathbf b}=0$ の場合に $G_E^2=1+Q_B^2$ へ帰着すること。また、瞬時磁場と背景磁場が異なる場合、直接射影係数の二乗和と一般式が一致すること。
6. 等方的な磁場パワー、全パワーゼロ、欠損、磁場傾斜角の特異性、COI等で誤った方向推定や無効値の伝播が起きないこと。
7. 従来のEx–By、Ey–Bx、および新しいEx'–By'の結果について、coherence、E/B理論曲線からの残差、検出結果、有効周波数範囲、spectral fitting結果を比較すること。

### 確定事項と未確定事項

| 項目 | 状態 |
|---|---|
| 2D磁場のみのSVD、平滑化後の射影 | 採用方針 |
| 瞬時磁場に対するE·B=0復元、背景磁場FAC | 採用方針（近似であることに注意） |
| 既存Taylor仮説・KAW理論式・Wavelet平滑化 | 維持 |
| 瞬時磁場の傾斜角下限10° | 暫定。従来15°との比較が必要 |
| Q_B <= 1 | 暫定 |
| G_E² <= 2の追加適用 | 未確定。計算・保存は行う |
| 方向異方性の閾値 | 未確定 |
| 有効周波数データの最低数・範囲 | 既存条件を確認。追加条件は未確定 |
| DF付近における局所的誤差指標の妥当性 | 未検証 |

## 11. 参考文献

- Taubenschuss, U., & Santolík, O. (2019). Wave Polarization Analyzed by Singular Value Decomposition of the Spectral Matrix in the Presence of Noise. *Surveys in Geophysics*, 40, 39–69. https://doi.org/10.1007/s10712-018-9496-9 — Section 3の実スペクトル行列のSVDを今回の2D主軸解析の主たる引用とする。FAC垂直面への適用、KAW波数方位軸への解釈、および方向異方性の選定条件は今回の解析設定である。
- Grinsted, A., Moore, J. C., & Jevrejeva, S. (2004). Application of the cross wavelet transform and wavelet coherence to geophysical time series. *Nonlinear Processes in Geophysics*, 11, 561–566. https://doi.org/10.5194/npg-11-561-2004 — Cross Wavelet、coherence、スペクトル平滑化。
- Santolík, O., Parrot, M., & Lefeuvre, F. (2003). Singular value decomposition methods for wave propagation analysis. *Radio Science*, 38(1), 1010. https://doi.org/10.1029/2000RS002523 — 3D B-SVDおよびEM-SVDとの区別のための参考文献。今回の2D実スペクトル行列SVDそのものとは区別する。
- Breneman et al. (2022). https://doi.org/10.1007/s11214-022-00934-y — Van Allen Probesの電場復元に関する従来の15°条件の参考文献。今回の10°およびQ_B条件は同論文が検証した閾値ではない。
