# 開発指示：β依存型 Dispersive Alfvén Wave Identification Method の実装

関連仕様として [Notebook の整理と Kinetic-scale Spectral Fitting](DAW_kinetic_scale_spectral_fitting_spec.md) を参照する。検出窓の最終評価集合をスペクトル回帰に引き渡す。回帰と Bootstrap の出力は DAW 検出判定に使用しない。

## 1. 背景と目的

現在、Araseの電場・磁場観測データを用いたKinetic Alfvén Wave（KAW）の統計的検出手法を改良している。

従来の検出手法では、固定FAC座標系におけるEx–Byの組み合わせとTaylor仮説に基づき、観測E/B比と理論E/B比を各CWT timestepで比較していた。

これまでの開発において、以下の改良を行ってきた。

- 磁場変動の2D SVDによる垂直波数方位軸の推定
- SVD座標系におけるEx′–By′の抽出
- DSI-z成分の電場復元に関する品質評価
- 磁場PSDノイズフロアの導入
- 電場spin-tone noise判定の再導入
- 低波数域のE/B比によるAlfvén速度の推定
- 固有周波数を考慮したDoppler補正
- 60秒間に共通する波数異方性εの推定
- 時間窓単位のKAW検出評価パラメータの出力
- Low-beta KAWの暫定検出条件の設定

今回の開発では、このLow-beta KAW検出手法を、プラズマβに応じて異なる分散関係および偏波関係を選択する汎用的なDispersive Alfvén Wave（DAW）検出手法へ拡張する。

対象とする分散モデルは以下の3種類とする。

1. High-beta KAW
2. Low-beta KAW
3. FLR-affected IAW（純粋なIAWを含む統合モデル）

純粋なIAWについては、FLR-affected IAWの低イオン温度・低イオンFLR極限として扱う。独立した第4の分散モデルは実装しない。

既存の解析処理を最大限再利用し、今回の目的に不要なアルゴリズム変更や大規模なリファクタリングは行わない。

---

## 2. 対象ファイル

主な対象は以下のファイルおよび関連モジュールである。

- `Arase_BE_dispersion_relation_third.ipynb`
- `arase_kaw_fit.py`
- 既存のAW fittingモジュール
- 既存の2D SVD、spin-tone noise判定および描画モジュール

従来手法との比較が必要な場合は、以下も参照する。

- `Arase_BE_dispersion_relation_second.ipynb`

実装前に現在のコード構造、保存済みDataset、変数名、単位、各maskの定義を確認すること。

以下で示す変数名は仕様上の名称であり、既存コードの命名規則に合わせて変更してよい。

---

## 3. 基本的な物理量と記号

### 3.1 プラズマパラメータ

以下では単一の実効イオン種、電荷数Z = 1、準中性を仮定する。

イオンおよび電子のプラズマβを、

$$
\beta_i=\frac{2\mu_0n_i k_{\mathrm B}T_i}{B_0^2}
$$

$$
\beta_e=\frac{2\mu_0n_e k_{\mathrm B}T_e}{B_0^2}
$$

とする。

全プラズマβは、

$$
\beta=\beta_i+\beta_e
$$

とする。

また、

$$
\tau=\frac{T_e}{T_i},
\qquad
\eta=\frac{m_e}{m_i}
$$

と定義する。

m_iには現在の実効イオン質量を使用する。陽子質量に固定しない。

温度がeV単位で保存されている場合は、エネルギーへの換算を適切に行うこと。k_Bや素電荷eを二重に乗じないこと。

### 3.2 熱速度と特性スケール

熱速度は以下の定義を使用する。

$$
v_{\mathrm{th},s}
=
\sqrt{\frac{2k_{\mathrm B}T_s}{m_s}}
$$

$$
\Omega_i=\frac{eB_0}{m_i},
\qquad
|\Omega_e|=\frac{eB_0}{m_e}
$$

$$
\rho_i=\frac{v_{\mathrm{th},i}}{\Omega_i},
\qquad
\rho_e=\frac{v_{\mathrm{th},e}}{|\Omega_e|}
$$

電子慣性長は、

$$
d_e=\frac{c}{\omega_{pe}}
=
\sqrt{\frac{m_e}{\mu_0n_e e^2}}
$$

とする。

これらの定義に従えば、

$$
\frac{\rho_i}{d_e}
=
\sqrt{\frac{\beta_i}{\eta}}
$$

$$
\frac{\rho_e}{d_e}
=
\sqrt{\beta_e}
$$

$$
\frac{\rho_i}{\rho_e}
=
\sqrt{\frac{T_i m_i}{T_e m_e}}
$$

となる。

イオン熱速度およびLarmor radiusの定義が文献によってsqrt(2)だけ異なる場合がある。今回の分散式におけるFLR項の係数1/2は、上記の熱速度の定義に対応するため、変更しないこと。

### 3.3 規格化波数

以下の2種類の規格化波数を定義する。

$$
x=k_\perp\rho_i
$$

$$
y=k_\perp d_e
$$

IAW系については、さらに、

$$
\ell_{\mathrm{IAW}}
=
\max(\rho_i,d_e)
$$

$$
z=k_\perp\ell_{\mathrm{IAW}}
=\max(x,y)
$$

と定義する。

すべてのモデルについて、可能な限りx、y、k_perp rho_eを計算・保存する。

---

## 4. βによる分散モデルの選択

### 4.1 モデルの分類条件

以下の条件を使用する。

| モデル | 全β | 電子β | 規格化波数 |
|---|---|---|---|
| High-beta KAW | β ≥ 0.5 | β_e ≥ η | x |
| Low-beta KAW | β < 0.5 | β_e ≥ η | x |
| FLR-affected IAW | β < 0.5 | β_e < η | z |
| Unsupported regime | β ≥ 0.5 | β_e < η | — |

ここでη = m_e/m_iである。

High-beta / Low-beta KAWの境界は、以前の0.1から0.5に変更する。

### 4.2 High-beta / Low-beta境界の根拠

High-beta KAWの漸近式とLow-beta KAWの大波数極限の差は、分散関係およびE/B比ともに、

$$
C_\beta
=
\frac{1}{\sqrt{1+\beta/2}}
$$

で表される。

β = 0.5では、

$$
C_\beta\simeq0.8944
$$

となる。

すなわち、Low-betaの大波数漸近式との差は約10.6%、対数差では約0.048 dexである。

現在のE/B比の観測精度および検出条件を考慮し、この差を許容する。

High-beta KAWではAW–KAW遷移領域を評価対象から外す必要があるため、可能な範囲でLow-beta transition modelを利用することには、有効データ数を確保する上でも利点がある。

ただし、β = 0.5は解析上のモデル選択境界であり、物理的なモード境界ではない。また、大波数漸近式の差が小さいことは、遷移領域における近似精度を保証するものではない。

### 4.3 Unsupported regime

β ≥ 0.5かつβ_e < ηとなる環境については、今回採用するcold-electron・低β近似の適用範囲から外れる可能性がある。

この環境にFLR-affected IAWモデルを無条件で適用しない。

該当する時間窓は、

`unsupported_regime`

として保存する。

これはDAWが存在しないことを意味せず、現在のモデルでは評価対象外であることを意味する。

### 4.4 モデル選択の時間単位

各60秒窓について、1種類の分散モデルを選択する。

初期実装では、窓内の観測値が利用可能な全時刻について求めたβ_i、β_eおよび実効イオン質量の中央値をモデル選択に使用する。

βについては、各時刻でβ_i + β_eを計算した後、その中央値を求める。

モデル選択後のfittingでは、プラズマパラメータを時間平均せず、各時刻の観測値を使用する。

分類境界を横断する時間窓については、各分類に属する時刻の割合や25・75 percentileを診断量として保存する。

βの時間変動のみを理由とする新たな棄却条件は、現段階では導入しない。

---

## 5. 共通の分散関係・偏波関係の定義

固有角周波数 $\omega$ は正の周波数枝で定義し、平行伝搬の向きは $k_\parallel$ の符号に持たせる。Taylor端点 $\epsilon=0$ では $\omega=0$ とする。

各モデルの分散関係を、

$$
\omega
=
|k_\parallel|v_A^{\mathrm{fit}}F(x,y)
$$

とする。

また、理論E/B比を、

$$
R_{\mathrm{EB}}^{\mathrm{th}}
=
\frac{|\delta E_{x'}|}{|\delta B_{y'}|}
=
v_A^{\mathrm{fit}}G(x,y)
$$

とする。

Fは規格化平行位相速度、Gは規格化E/B比である。

FとGは一般には等しくないため、両者を混同しないこと。

---

## 6. Low-beta KAW model

### 6.1 分散関係

現在実装されているAW–KAW transition modelを維持する。

$$
\omega^2
=
k_\parallel^2(v_A^{\mathrm{fit}})^2
\left[
1+\frac{x^2}{2}(1+\tau)
\right]
$$

したがって、

$$
F_{\mathrm{LK}}(x)
=
\sqrt{1+\frac{x^2}{2}(1+\tau)}
$$

となる。

### 6.2 理論E/B比

$$
G_{\mathrm{LK}}(x)
=
\frac{1+x^2/2}
{\sqrt{1+x^2(1+\tau)/2}}
$$

したがって、

$$
R_{\mathrm{EB,LK}}^{\mathrm{th}}
=
v_A^{\mathrm{fit}}
\frac{1+x^2/2}
{\sqrt{1+x^2(1+\tau)/2}}
$$

となる。

### 6.3 適用範囲

Low-beta KAWではAW–KAW遷移領域を含めてfittingする。

k_perp rho_i ≥ 3のような漸近領域への限定は行わない。

既存のLow-beta KAW候補bin選定の下限および上限を維持する。

KAWとしての運動論スケールの評価には、Doppler補正後の、

$$
x\geq1
$$

を使用する。

### 6.4 AW極限および大波数極限

$$
\lim_{x\to0}F_{\mathrm{LK}}
=
\lim_{x\to0}G_{\mathrm{LK}}
=1
$$

また、x >> 1では、

$$
F_{\mathrm{LK}}
\simeq
x\sqrt{\frac{1+\tau}{2}}
$$

$$
G_{\mathrm{LK}}
\simeq
\frac{x}{\sqrt{2(1+\tau)}}
$$

となる。

これらを実装時の数値検証に使用する。

---

## 7. High-beta KAW model

### 7.1 理論的背景

Schekochihin et al. (2009), Section 7.3, Eqs. (230)–(233)に基づく有限βのsub-ion scale漸近式を使用する。

この式はk_perp rho_i >> 1における近似式であり、AW–KAW遷移領域を記述するものではない。

特に高イオンβの環境では、k_perp rho_i ~ 1付近における分散関係の変化およびイオンLandau dampingが重要になり得る。

したがって、Low-beta transition modelのような経験的な補間式を導入して、AW領域とKAW領域を無理に接続することは行わない。

### 7.2 分散関係

$$
\omega^2
=
k_\parallel^2(v_A^{\mathrm{fit}})^2
\frac{x^2(1+\tau)}
{2+\beta}
$$

したがって、

$$
F_{\mathrm{HK}}(x)
=
x\sqrt{\frac{1+\tau}{2+\beta}}
$$

となる。

### 7.3 理論E/B比

$$
G_{\mathrm{HK}}(x)
=
\frac{x}{\sqrt{(1+\tau)(2+\beta)}}
$$

したがって、

$$
R_{\mathrm{EB,HK}}^{\mathrm{th}}
=
v_A^{\mathrm{fit}}
\frac{x}{\sqrt{(1+\tau)(2+\beta)}}
$$

となる。

High-beta KAWの有限な磁場平行成分を分母に加えない。

従来と同様に、SVDによって得たEx′およびBy′の組み合わせを使用する。

### 7.4 波数による適用領域

以下の3領域を設定する。

| 波数範囲 | 取り扱い |
|---|---|
| x ≤ 1/3 | Ideal AW |
| 1/3 < x < 3 | 遷移領域・評価対象外 |
| x ≥ 3 | High-beta KAW |

境界の1/3および3は実用的な近似領域の設定値である。厳密な漸近近似精度を保証する境界ではない。

遷移領域についてはNaNまたは明示的な適用範囲外maskを使用し、理論曲線を描画する際にも補間によって接続しない。

AW fittingにはTaylor波数による、

$$
x_T\leq\frac13
$$

を使用する。

High-beta KAW fittingの初期候補binには、

$$
x_T\geq3
$$

を使用する。

ただし、Doppler補正後にx < 3となる可能性があるため、Taylor波数による候補選定と、補正後波数による理論適用性の判定を区別する。

---

## 8. FLR-affected IAW model

### 8.1 基本方針

純粋なIAWとFLR-affected IAWを統合する。

電子慣性効果に加え、イオンFLR効果を含む共通のcold-electron近似式を使用する。

β_iが十分小さい場合には、共通式が純粋なIAWに漸近するため、分散モデルを切り替える必要はない。

### 8.2 分散関係

$$
\omega^2
=
k_\parallel^2(v_A^{\mathrm{fit}})^2
\frac{1+x^2/2}{1+y^2}
$$

したがって、

$$
F_{\mathrm{IAW}}(x,y)
=
\sqrt{\frac{1+x^2/2}{1+y^2}}
$$

となる。

### 8.3 理論E/B比

$$
G_{\mathrm{IAW}}(x,y)
=
\sqrt{
(1+x^2/2)(1+y^2)
}
$$

したがって、

$$
R_{\mathrm{EB,IAW}}^{\mathrm{th}}
=
v_A^{\mathrm{fit}}
\sqrt{
(1+x^2/2)(1+y^2)
}
$$

となる。

Low-beta KAWと異なり、平行位相速度が減少する場合でもE/B比は増加する。

E/B比の増加のみを理由としてKAWとIAWを識別しないこと。

### 8.4 イオンLarmor radiusと電子慣性長の関係

$$
\frac{\rho_i}{d_e}
=
\sqrt{\frac{\beta_i}{\eta}}
$$

より、

$$
\rho_i=d_e
\quad\Longleftrightarrow\quad
\beta_i=\eta
$$

である。

| 条件 | 基準スケール | 規格化波数 |
|---|---|---|
| β_i ≥ η | rho_i | x |
| β_i < η | d_e | y |

実装上は、

$$
z=\max(x,y)
$$

を使用することで統一する。

この定義は、イオンFLR効果または電子慣性効果のうち、より大きな空間スケールで現れる方を基準にすることを意味する。

ただし、厳密な分散開始点は温度比やFLR係数にも依存する。

### 8.5 rho_i基準での表現

$$
y^2=x^2\frac{\eta}{\beta_i}
$$

より、

$$
F_{\mathrm{IAW}}(x)
=
\sqrt{
\frac{1+x^2/2}
{1+x^2\eta/\beta_i}
}
$$

$$
G_{\mathrm{IAW}}(x)
=
\sqrt{
(1+x^2/2)
(1+x^2\eta/\beta_i)
}
$$

となる。

### 8.6 d_e基準での表現

$$
x^2=y^2\frac{\beta_i}{\eta}
$$

より、

$$
F_{\mathrm{IAW}}(y)
=
\sqrt{
\frac{1+(y^2/2)\beta_i/\eta}
{1+y^2}
}
$$

$$
G_{\mathrm{IAW}}(y)
=
\sqrt{
\left(1+\frac{y^2}{2}\frac{\beta_i}{\eta}\right)
(1+y^2)
}
$$

となる。

実装では可能な限り直接計算したrho_i、d_eからx、yを求め、両形式の整合性を数値的に確認する。

### 8.7 純粋なIAW極限

x << 1では、

$$
F_{\mathrm{IAW}}
\to
\frac{1}{\sqrt{1+y^2}}
$$

$$
G_{\mathrm{IAW}}
\to
\sqrt{1+y^2}
$$

となる。

したがって、従来の純粋なIAWの分散関係およびE/B比が再現される。

純粋なIAWと比較するための理論式は診断用として保持してよいが、検出モデルとしては分離しない。

### 8.8 AW fittingおよび運動論スケール

AW fittingの上限は、

$$
z_T=\max(x_T,y_T)\leq0.8
$$

とする。

現在の加算型Doppler補正では、

$$
z_{\mathrm{fit}}\leq z_T
$$

であることから、現段階では0.8を維持する。

新たな感度評価は必要に応じて行うが、最初から0.3や0.5に変更しない。

IAW系のfittingはAW–IAW遷移領域を含めて行う。

運動論スケールとの一致率の計算には、

$$
z_{\mathrm{fit}}\geq1
$$

を使用する。

---

## 9. 全モデル共通の波数上限

電子Larmor radiusを解析上の波数上限とする。

$$
k_\perp\rho_e\leq1
$$

### 9.1 rho_i基準

$$
x_{\max}
=
\frac{\rho_i}{\rho_e}
=
\sqrt{\frac{T_i m_i}{T_e m_e}}
$$

### 9.2 d_e基準

$$
y_{\max}
=
\frac{d_e}{\rho_e}
=
\frac{1}{\sqrt{\beta_e}}
$$

### 9.3 IAW系の共通基準

$$
z_{\max}
=
\frac{\max(\rho_i,d_e)}{\rho_e}
$$

IAW系についても、電子Larmor radiusを上限として使用する。

IAWの波数上限をsqrt(m_i/m_e)に固定しない。

sqrt(m_i/m_e)は、β_e = m_e/m_iの境界におけるd_e/rho_eに相当する値であり、一般的な電子スケール上限ではない。

候補bin選定では、現行手法との連続性を維持するため、

$$
k_{\perp,T}\rho_e\leq1
$$

を使用する。

現在の加算モデルでは補正後波数がTaylor波数を超えないため、候補選定を通過したbinは補正後にもこの上限を満たす。

電子Larmor radiusは解析上の上限であり、そこまで各近似分散式が厳密に成立することを保証するものではない。

---

## 10. 2D SVDおよび観測E/B比

既存の2D SVD処理を維持する。

背景磁場に垂直な磁場変動から、各時刻・各観測周波数における垂直波数の方位軸を推定する。

$$
\hat{\mathbf e}_{x'}(t,f)
\parallel
\mathbf k_\perp(t,f)
$$

$$
\hat{\mathbf e}_{y'}(t,f)
=
\hat{\mathbf b}_0(t)
\times
\hat{\mathbf e}_{x'}(t,f)
$$

電場・磁場PSDをSVD座標系に射影し、

$$
R_{\mathrm{EB}}^{\mathrm{obs}}(t,f)
=
\sqrt{
\frac{P_{E_{x'}}(t,f)}
{P_{B_{y'}}(t,f)}
}
$$

を観測E/B比とする。

PSDの単位が(mV/m)^2/HzおよびnT^2/Hzの場合、その平方根比の数値はkm/sに対応する。

単位変換を明示し、理論値と観測値を同一単位で比較すること。

SVDによって得られるのは波数方位軸であり、波数の符号や大きさを独立に観測したものではない。

---

## 11. 観測品質条件

これまでに設定した品質条件を維持する。

| 評価項目 | 採用条件 |
|---|---|
| Wavelet COI | COI内 |
| SVD方向異方性 A_B | ≥ 0.5 |
| 電場復元誤差係数 Q_B | ≤ 3 |
| 電場ノイズ増幅率 G_E² | 診断量 |
| 磁場PSD | > 1E-4 nT²/Hz |
| Coherence R² | > 0.5 |
| Phase difference | 棄却条件なし |
| 磁場spin-plane elevation | 現行設定を維持 |
| 必要な観測パラメータ | 有限かつ物理的に有効 |
| Poynting flux | 棄却条件なし |

今回のβ依存型モデルの導入に伴って、既存のSVD、電場復元、磁場ノイズフロアの条件を無断で変更しない。

磁場PSD下限は、観測結果において1E-4 nT²/Hz未満でスペクトルの平坦化が見られたことに基づく。

Poynting fluxの固定閾値は導入しない。磁気圏内の位置やプラズマ環境による波動強度の違いを検出条件に含めると、発生確率や振幅の統計解析に選択バイアスが生じるためである。

---

## 12. 電場spin-tone noise判定

現在実装されているSVD-Ex′によるspin-tone noise判定を維持する。

固定FAC-Exは比較・診断用とし、検出条件には使用しない。

### 12.1 設定

| 項目 | 設定 |
|---|---|
| 電場PSD | SVD-Ex′ |
| Coherence | Ex′–By′ |
| Spin frequency | 0.125 Hz、または既存設定 |
| Power-law fitting範囲 | 0.01 Hz～0.8 f_spin、6 f_spin～3 Hz |
| Noise評価範囲 | 0.8 f_spin～6 f_spin |
| Power-law fitting時のcoherence | 制限なし |
| Noise評価時のcoherence | R² > 0.5 |
| Power-law fitting最低bin数 | 10 |
| Noise評価最低bin数 | 10 |
| logRMSE_E | ≤ 0.75 dex |
| Undefined | 棄却 |

0.8 f_spinおよび6 f_spinの境界はnoise評価側に含める。

### 12.2 判定量

$$
\log_{10}P_{E,\mathrm{fit}}
=
C_E-\kappa_E\log_{10}f
$$

$$
L_E(t)
=
\sqrt{
\frac1{N_E}
\sum_j
\left[
\log_{10}
\frac{P_{E,\mathrm{obs}}(t,f_j)}
{P_{E,\mathrm{fit}}(t,f_j)}
\right]^2
}
$$

$$
M_{\mathrm{spin}}(t)
=
[L_E(t)\leq0.75]
$$

必要なデータ数および既存の基本品質条件を満たすことを前提とする。

FailedまたはUndefinedとなった時刻については、全周波数binを後段のAW fitting採用およびDAW fittingの対象から除外する。

元のCWTおよび時系列そのものは変更しない。

---

## 13. AW fittingによるAlfvén速度の推定

### 13.1 基本方針

観測パラメータから求めたAlfvén速度を、

$$
v_A^{\mathrm{obs}}
=
\frac{B_0}{\sqrt{\mu_0n_im_i}}
$$

とする。

一方、低波数領域では、

$$
R_{\mathrm{EB}}^{\mathrm{obs}}
\simeq v_A
$$

と仮定し、観測E/B比からv_A_fitを推定する。

DAW fittingにはv_A_fitを使用する。

AW fittingが成立しない時刻はDAW fittingに使用しない。

HFAの数密度、実効イオン質量、電場復元などによる不確実性を考慮し、v_A_fitとv_A_obsの乖離を理由とする棄却は行わない。

### 13.2 モデル別AW fitting波数上限

| モデル | AW fitting範囲 |
|---|---|
| Low-beta KAW | x_T ≤ 0.8 |
| High-beta KAW | x_T ≤ 1/3 |
| FLR-affected IAW | z_T ≤ 0.8 |

上限にはDoppler補正前のTaylor波数を使用する。

これによりεの推定より前にAW fittingを実行でき、処理の循環依存を避ける。

### 13.3 AW fitting品質

- AW fittingの最低有効bin数：10
- AW fitting log RMSE：現行の設定を維持する。
- Spin-tone noise判定の通過を要求する。
- v_A_fitとv_A_obsの比：診断量とする。

現行のAW fittingが対数空間の等重み定数fitである場合、その解は、

$$
v_A^{\mathrm{fit}}
=
10^{
\frac1{N_{\mathrm{AW}}}
\sum_j\log_{10}R_{\mathrm{EB}}^{\mathrm{obs}}(f_j)
}
$$

となる。

実際の既存実装を確認し、今回の開発でfitting方法を無断変更しない。

### 13.4 プラズマパラメータとの関係

v_A_fitを使用することによって、数密度やβを再計算して置き換える処理は行わない。

以下の量は観測ベースを維持する。

- n_e
- m_i
- T_i、T_e
- β_i、β_e
- rho_i、rho_e、d_e
- f_ci、f_pe

v_A_fitと観測プラズマパラメータが厳密には自己無撞着でないことを認識し、必要に応じて診断量を出力する。

---

## 14. Taylor波数およびDoppler補正

### 14.1 相対流速

SVDによるx′方位軸への相対流速の射影を使用する。

$$
U(t,f)
=
|V_{\mathrm{sys},x'}(t,f)|
=
|\mathbf V_{\mathrm{sys}}(t)
\cdot\hat{\mathbf e}_{x'}(t,f)|
$$

Uは時間・周波数依存量である。

V_sys,perpの絶対値とUを混同しない。

### 14.2 Taylor波数

$$
k_{\perp,T}
=
\frac{2\pi f_{\mathrm{sc}}}{U}
$$

$$
x_T=k_{\perp,T}\rho_i
$$

$$
y_T=k_{\perp,T}d_e
$$

$$
z_T=\max(x_T,y_T)
$$

既存の候補選定に使用しているTaylor波数の定義を維持する。

### 14.3 Doppler補正モデル

現在の絶対値ベースの加算モデルを使用する。

$$
\omega_{\mathrm{sc}}
=
\omega+k_\perp U
$$

波数異方性を、

$$
\epsilon
=
\frac{|k_\parallel|}{k_\perp}
$$

と定義すると、

$$
\omega
=
\epsilon k_\perp v_A^{\mathrm{fit}}F(x,y)
$$

である。

したがって、

$$
\boxed{
\omega_{\mathrm{sc}}
=
k_\perp
\left[
U+\epsilon v_A^{\mathrm{fit}}F(x,y)
\right]
}
$$

となる。

各モデルのFを使用して、観測周波数に対応するk_perpを求める。

現行の加算モデルは、固有周波数と垂直Doppler項が加算される枝を仮定したものである。

SVD方位軸の符号不定性が物理的に解消されたことを意味しない。

相殺枝、平行流速によるDoppler項、観測系電場のLorentz変換に関する新たな補正は今回導入しない。

### 14.4 Taylor極限

ε = 0では、

$$
k_\perp=k_{\perp,T}
$$

となる。

すべてのモデルでこの関係を厳密に再現すること。

### 14.5 Low-beta KAWの波数換算

$$
\omega_{\mathrm{sc}}
=
\frac{x}{\rho_i}
\left[
U+
\epsilon v_A^{\mathrm{fit}}
\sqrt{1+\frac{x^2}{2}(1+\tau)}
\right]
$$

現在の数値解法を再利用する。

### 14.6 High-beta KAWの波数換算

$$
A_{\mathrm{HK}}
=
\sqrt{\frac{1+\tau}{2+\beta}}
$$

とすると、

$$
\omega_{\mathrm{sc}}
=
\frac{x}{\rho_i}
\left[
U+\epsilon v_A^{\mathrm{fit}}A_{\mathrm{HK}}x
\right]
$$

となる。

$$
a=
\frac{\epsilon v_A^{\mathrm{fit}}A_{\mathrm{HK}}}{\rho_i},
\qquad
b=\frac{U}{\rho_i}
$$

と定義すれば、

$$
ax^2+bx-\omega_{\mathrm{sc}}=0
$$

である。

正の解は、

$$
x_{\mathrm{fit}}
=
\frac{2\omega_{\mathrm{sc}}}
{b+\sqrt{b^2+4a\omega_{\mathrm{sc}}}}
$$

となる。

この形式は通常の二次方程式の解よりも、εが小さい場合の桁落ちを抑えられる。

ε = 0でもTaylor極限を再現する。

### 14.7 FLR-affected IAWの波数換算

$$
\omega_{\mathrm{sc}}
=
k_\perp
\left[
U+
\epsilon v_A^{\mathrm{fit}}
\sqrt{
\frac{1+k_\perp^2\rho_i^2/2}
{1+k_\perp^2d_e^2}
}
\right]
$$

となる。

一般には数値的に解く。

現在の加算モデルではF > 0であるから、

$$
0<k_{\perp,\mathrm{fit}}\leq k_{\perp,T}
$$

となる。

U > 0の場合、[0, k_perp,T]を探索区間として使用できる。

IAW系ではFが波数とともに減少する場合があるが、k_perp F(k_perp)は単調増加するため、今回の加算モデルは一意な正の解を持つ。

既存のベクトル化されたroot solverを再利用できる場合は再利用する。

### 14.8 数値計算上の注意

- Uが0または無効なbinを除外する。
- Uに関する既存の下限制限を維持する。
- NaN、inf、負の温度・密度等を適切に処理する。
- 波数の符号は扱わず、k_perp ≥ 0とする。
- 角周波数と通常の周波数を混同しない。
- 数値解の収束状態および方程式残差を保存する。
- ε = 0は明示的にTaylor解を返してよい。

---

## 15. Taylor仮説の妥当性に関する診断

以下の量を計算する。

$$
\mathcal D
=
\frac{\omega}{k_\perp U}
=
\epsilon
\frac{v_A^{\mathrm{fit}}}{U}
F(x,y)
$$

現在の加算モデルでは、

$$
\frac{k_{\perp,\mathrm{fit}}}{k_{\perp,T}}
=
\frac1{1+\mathcal D}
$$

である。

波数補正率を、

$$
D_{\mathrm{Taylor}}
=
1-\frac{k_{\perp,\mathrm{fit}}}{k_{\perp,T}}
$$

とする。

High-beta KAWでは、

$$
\mathcal D_{\mathrm{HK}}
=
\epsilon
\frac{v_A^{\mathrm{fit}}}{U}
x\sqrt{\frac{1+\tau}{2+\beta}}
$$

となる。

同じ規格化波数、温度比、ε、v_A/Uを仮定した場合、有限β効果によって固有周波数の寄与は低下する。

さらに、観測値から自己無撞着に求めたv_Aについては、

$$
v_A=\frac{v_{\mathrm{th},i}}{\sqrt{\beta_i}}
$$

となるため、一定のv_th,i/Uを仮定した場合には、高βほどTaylor仮説が成立しやすい傾向がある。

ただし、実際のTaylor仮説の妥当性はε、U、規格化波数にも依存する。

High-beta KAWであることだけを理由にDoppler補正を省略しない。

各モデルについて以下を保存する。

- Dの中央値、25・75 percentile
- k_fit/k_Tの中央値、25・75 percentile
- Taylor波数から10%、30%、50%以上減少したbinの割合
- Taylor modelとDoppler-corrected modelのlog RMSE差

---

## 16. 時間窓fitting

### 16.1 時間窓

すべてのモデルで60秒を使用する。

```python
DAW_WINDOW_DURATION_SEC = 60.0
DAW_WINDOW_STEP_SEC = 60.0
```

解析開始時刻を起点とする半開区間、

$$
[t_{\mathrm{start}},t_{\mathrm{start}}+60\ \mathrm{s})
$$

を使用する。

窓長および移動間隔は独立して変更可能とする。

IAW系についても時間窓を変更しない。

同じ規格化波数と射影流速を仮定した場合、イオンLarmor radiusと電子慣性長に対応する通過時間の比は、

$$
\frac{\tau_{d_e}}{\tau_{\rho_i}}
=
\frac{d_e}{\rho_i}
=
\sqrt{\frac{\eta}{\beta_i}}
$$

となる。

極端な低イオンβではd_eに対応する通過時間が長くなるが、現在の段階では全モデルで60秒窓を共通化する。

実際に十分な周期数および有効観測時間が得られるかは、今後のIAWイベントによって検証する。

### 16.2 共通波数異方性

各60秒窓において、共通のεを仮定する。

$$
0\leq\epsilon\leq10^{-2}
$$

各時刻の温度、β、Alfvén速度、Larmor radius、電子慣性長、および周波数依存の射影流速は個別に使用する。

PSD、流速、プラズマパラメータを時間平均してからfittingする処理は行わない。

### 16.3 目的関数

$$
r_j(t,f;\epsilon)
=
\log_{10}
\left[
\frac{R_{\mathrm{EB}}^{\mathrm{obs}}(t,f)}
{v_A^{\mathrm{fit}}(t)G_j(x,y)}
\right]
$$

$$
L_j(\epsilon)
=
\sqrt{
\frac1{N_{\mathrm{fit}}}
\sum_{(t,f)\in\mathcal M}
r_j(t,f;\epsilon)^2
}
$$

$$
\epsilon_{\mathrm{fit}}
=
\underset{0\leq\epsilon\leq10^{-2}}
{\arg\min}
L_j(\epsilon)
$$

とする。

初期実装では既存の等bin重みを維持する。

CWT係数は時間・周波数方向に相関しているため、有効bin数を独立な観測サンプル数とはみなさない。

候補bin集合をεに応じて変更し、理論との一致度が悪いbinをfitting中に恣意的に除外しないこと。

---

## 17. High-beta KAWに固有の候補bin問題

### 17.1 問題

High-beta KAWの初期候補条件は、

$$
x_T\geq3
$$

である。

しかし、Doppler補正後には、

$$
x_{\mathrm{fit}}\leq x_T
$$

となるため、一部のbinが、

$$
x_{\mathrm{fit}}<3
$$

となる可能性がある。

この場合、High-beta KAWの漸近式の適用範囲から外れる。

### 17.2 初期実装

今回の第1段階では、以下の試験的な処理とする。

1. x_T ≥ 3の固定候補bin集合を作成する。
2. 固定集合上でεを最適化する。
3. Doppler補正後のx_fitを求める。
4. x_fit ≥ 3を満たすbinと、適用範囲から外れたbinを区別する。
5. 両集合のデータ量および残差を評価する。

この最適化では、漸近式の適用範囲外への形式的な外挿が生じ得るため、結果を試験的なfittingとして明示する。

遷移領域について、外挿した理論値を物理的に有効な値として保存・表示しない。必要な場合は最適化診断用として別変数に保存する。

### 17.3 保存する評価量

$$
F_{\mathrm{HK,domain}}
=
\frac{N(x_{\mathrm{fit}}\geq3)}
{N_{\mathrm{fit,initial}}}
$$

$$
F_{\mathrm{HK,outside}}
=
1-F_{\mathrm{HK,domain}}
$$

以下も保存する。

- 初期候補bin数
- 補正後x_fit ≥ 3のbin数
- 補正後1/3 < x_fit < 3のbin数
- 補正後x_fit ≤ 1/3のbin数
- 初期固定集合上の試験的log RMSE
- 理論適用範囲内のbinに限定したlog RMSE
- 理論適用範囲内のbinに限定したモデル改善量
- 理論適用範囲内の時間被覆率

理論適用範囲内でIdeal AW、Taylor KAW、Doppler KAWを比較する場合は、3モデルすべてについて同一のbin集合を使用する。

### 17.4 最終判定上の注意

適用範囲外となったbinをKinetic match fractionの分子に含めない。

分母には初期固定候補bin数を用い、範囲外binを除外したことによって一致率が見かけ上増大しないようにする。

High-beta KAWの暫定検出では、適用範囲内での残差および時間被覆率を用いて既存の検出条件を評価する。

ただし、適用範囲外への外挿を含む最適化がε_fitに与える影響については未検証である。

今回の実装では新たなF_HK,outsideの棄却閾値を設定せず、High-betaイベントでの試験結果を確認した後に、最終的な候補選定・最適化方式を決定する。

---

## 18. 電子運動論的応答 xi_e

### 18.1 定義

$$
\xi_e
=
\frac{\omega}
{|k_\parallel|v_{\mathrm{th},e}}
$$

現在の分散関係を用いると、

$$
\xi_e
=
\frac{v_A^{\mathrm{fit}}}
{v_{\mathrm{th},e}}
F(x,y)
$$

となる。

数値計算では後者を使用する。

これによりε = 0の場合も0/0を避け、有限εからの連続極限として評価できる。

### 18.2 β_eとの関係

観測プラズマパラメータから自己無撞着に求めたAlfvén速度を使用する場合、

$$
\xi_e^2
=
\frac{\eta}{\beta_e}
F^2(x,y)
$$

となる。

MHD極限ではF → 1であるため、

$$
\beta_e=\eta
$$

がwarm-electron / cold-electron領域の実用的な分類境界となる。

ただし、有限波数ではFが1から変化するため、β_eのみで電子応答の近似条件を保証することはできない。

また、今回の解析ではv_A_fitを使用するため、実際のxi_eは観測βからの換算ではなく、速度比から直接評価する。

### 18.3 xi_eの扱い

Warm-electron limitでは本来、

$$
\xi_e\ll1
$$

が必要であり、cold-electron limitでは、

$$
\xi_e\gg1
$$

が必要である。

しかし、Araseの低β領域ではβ_eがηに近い場合があり、xi_eに厳密な制限を与えると、多くの既知KAW候補が失われる。

また、実際の波動分散関係がxi_e = 1で不連続に変化するわけではない。

したがって、今回の実装では、

- xi_e < 1をKAWの必須条件としない。
- xi_e > 1をIAWの必須条件としない。
- xi_eに応じた動的な分散モデルの切り替えを行わない。
- xi_eによるfitting binの除外を行わない。

xi_eは近似分散関係の適用性を評価する診断量とする。

### 18.4 出力する診断量

各モデルについて以下を保存する。

- xi_eの中央値
- 10、25、75、90 percentile
- 最大値
- xi_e ≤ 0.1の割合
- xi_e ≤ 0.3の割合
- xi_e ≤ 1の割合
- xi_e > 1の割合
- xi_e ≥ 3の割合
- xi_e ≥ 10の割合

KAWとIAWでは、近似の成立に有利なxi_eの方向が逆であることに注意する。

xi_eに関する診断量が存在しない場合はNaNとする。

---

## 19. 固有周波数の低周波近似

以下の量を計算する。

$$
q_\omega
=
\frac{\omega}{\Omega_{\mathrm{i}}}
$$

保存する診断量は以下とする。

- q_omegaの中央値
- 90 percentile
- 最大値
- q_omega ≤ 0.1の割合
- q_omega ≤ 0.3の割合
- q_omega < 1の割合

現在採用する分散式は低周波近似に基づいている。

ただし、今回の開発ではq_omegaに基づく新たな棄却条件は設けない。

xi_eと同様に、近似理論の適用性を評価する診断量として保持する。

High-beta KAWの漸近式の適用範囲外となったbinについては、これらの診断量も物理的な推定値と形式的な外挿値を区別する。

---

## 20. DAW検出条件

### 20.1 基本方針

これまでのLow-beta KAWイベントを用いた検討に基づき、5種類の暫定検出条件を設定した。

これらをHigh-beta KAWおよびFLR-affected IAWにも適用する。

ただし、新規モデルで同じ閾値が適切であることは未検証であるため、現時点では共通の暫定設定と位置付ける。

### 20.2 理論E/B比との一致度

$$
L_{\mathrm{DAW}}\leq0.5\ \mathrm{dex}
$$

### 20.3 理想AWからの改善量

$$
\Delta L_{\mathrm{AW}}
=
L_{\mathrm{AW}}-L_{\mathrm{DAW}}
$$

$$
\Delta L_{\mathrm{AW}}
\geq0.03\ \mathrm{dex}
$$

Ideal AW modelでは、

$$
R_{\mathrm{EB,AW}}^{\mathrm{th}}
=
v_A^{\mathrm{fit}}
$$

とする。

Taylor DAWからの改善量は診断量として保存するが、検出条件には使用しない。

Taylor仮説で十分に説明できるDAWも検出対象である。

### 20.4 Kinetic match fraction

以下の量を定義する。

$$
F_{\mathrm{match,kinetic}}(\delta)
=
\frac{
N(\text{kinetic range},|r|\leq\delta)
}
{N_{\mathrm{fit}}}
$$

モデル別のkinetic rangeは以下とする。

| モデル | Doppler補正後の波数条件 |
|---|---|
| Low-beta KAW | x ≥ 1 |
| High-beta KAW | x ≥ 3 |
| FLR-affected IAW | z ≥ 1 |

High-beta KAWについては、前述の通り、分母を初期固定候補bin数とする。

採用条件は、

$$
F_{\mathrm{match,kinetic}}(0.3)
\geq0.3
$$

とする。

0.3 dexは観測E/B比が理論E/B比の概ね0.5～2倍に収まることに相当する。

### 20.5 Nominal time coverage

$$
F_{\mathrm{coverage}}
=
\frac{\tau_{\mathrm{valid}}}{60\ \mathrm{s}}
$$

とする。

採用条件は、

$$
F_{\mathrm{coverage}}\geq0.3
$$

とする。

すなわち、公称60秒窓のうち少なくとも18秒間の有効データを要求する。

入力欠損によって分母が小さくならないようにする。

High-beta KAWでは、理論適用範囲内のbinが存在する時刻に基づく被覆率を採用する。

有効時間被覆率は、独立した波動周期数や連続性を保証するものではないため、その点は今後の検証事項とする。

### 20.6 εの探索上限

εが探索上限の10^-2に到達した場合は棄却する。

$$
\epsilon_{\mathrm{fit}}<10^{-2}
$$

実装では既存の`epsilon_at_upper_bound` flagを使用する。

optimizerの数値許容誤差を考慮すること。

ε = 0の下限解は棄却しない。

ε = 0はTaylor仮説で十分に説明できたことを意味し、実際にk_parallel = 0であることを確定したわけではない。

同様に、探索上限に到達することはDAWが存在しないことを意味せず、設定した探索範囲内で適切なfitting解を得られなかったことを意味する。

### 20.7 最終的な検出mask

Fittingが正常に成立していることを前提に、以下の5条件をすべて満たした時間窓をDAW候補窓とする。

| No. | 評価量 | 採用条件 |
|---|---|---|
| 1 | DAW log RMSE | ≤ 0.5 dex |
| 2 | Improvement over AW | ≥ 0.03 dex |
| 3 | Kinetic match fraction (0.3 dex) | ≥ 0.3 |
| 4 | Nominal time coverage | ≥ 0.3 |
| 5 | ε upper-bound flag | False |

概念的には以下の処理とする。

```python
daw_detected = (
    fit_success
    & regime_supported
    & (log_rmse_daw <= 0.5)
    & (delta_rmse_aw >= 0.03)
    & (kinetic_match_fraction_03 >= 0.3)
    & (nominal_time_coverage >= 0.3)
    & (~epsilon_at_upper_bound)
)
```

High-beta KAWについては第17節の暫定的な評価方法を使用し、試験実装に基づく判定であることをflagまたはmetadataに記録する。

---

## 21. 検出条件として使用しない評価量

以下は引き続き診断量とする。

- Poynting flux
- Electric field amplitude
- Magnetic field amplitude（既存ノイズフロアを除く）
- xi_e
- ω/Ω_i
- Phase difference
- Taylor modelからの改善量
- Taylor波数からの補正率
- v_A_fitとv_A_obsの乖離
- Spin pass fractionに対する独立した時間窓閾値
- 生のCWT bin総数に対する追加の検出閾値

Spin-tone noiseについては、既に各時刻の品質maskとして導入されている。

最終的な時間被覆率によって有効時間が制限されるため、現時点ではSpin pass fractionに別の検出閾値を与えない。

---

## 22. 設定パラメータ

既存の設定セルに、以下に相当するパラメータを追加する。

```python
# Plasma regime
DAW_BETA_HIGH_THRESHOLD = 0.5
DAW_ELECTRON_BETA_MASS_RATIO_FACTOR = 1.0

# Window
DAW_WINDOW_DURATION_SEC = 60.0
DAW_WINDOW_STEP_SEC = 60.0

# AW fitting
DAW_AW_LIMIT_LOW_BETA = 0.8
DAW_AW_LIMIT_HIGH_BETA = 1.0 / 3.0
DAW_AW_LIMIT_IAW = 0.8
DAW_AW_MIN_BINS = 10

# High-beta KAW asymptotic domain
DAW_HIGH_BETA_KAW_MIN = 3.0

# Kinetic-scale matching
DAW_KINETIC_MIN_LOW_BETA = 1.0
DAW_KINETIC_MIN_HIGH_BETA = 3.0
DAW_KINETIC_MIN_IAW = 1.0

# Upper wave-number limit
DAW_KPERP_RHOE_MAX = 1.0

# Anisotropy
DAW_EPSILON_MIN = 0.0
DAW_EPSILON_MAX = 1.0e-2
DAW_REJECT_EPSILON_UPPER_BOUND = True

# Detection thresholds
DAW_LOG_RMSE_MAX = 0.5
DAW_IMPROVEMENT_AW_MIN = 0.03
DAW_MATCH_RESIDUAL_DEX = 0.3
DAW_KINETIC_MATCH_MIN = 0.3
DAW_NOMINAL_TIME_COVERAGE_MIN = 0.3

# Diagnostics only
DAW_XI_E_FILTER_ENABLED = False
DAW_OMEGA_RATIO_FILTER_ENABLED = False
DAW_POYNTING_FLUX_FILTER_ENABLED = False
DAW_PHASE_FILTER_ENABLED = False
DAW_VA_OBS_AGREEMENT_FILTER_ENABLED = False
```

既存のパラメータと重複する場合は共通利用する。

同じ物理量や同じ品質条件を複数箇所で独立に管理しない。

---

## 23. 出力Dataset

### 23.1 モデルおよび検出結果

各時間窓について以下を保存する。

- window_start
- window_center
- window_end
- window_duration_sec
- window_step_sec
- daw_regime
- regime_supported
- daw_fit_success
- daw_detected
- detection_status
- rejection_reason
- 各検出条件の独立mask

モデル名の例：

```text
high_beta_kaw
low_beta_kaw
flr_affected_iaw
unsupported_regime
```

IAW系については、使用した規格化波数の基準がrho_iかd_eかも保存する。

### 23.2 Fitting評価量

既存のKAW評価パラメータをDAW全般に拡張する。

- log_rmse_aw
- log_rmse_taylor
- log_rmse_daw
- delta_rmse_aw
- delta_rmse_taylor
- median_log_residual
- median_abs_log_residual
- max_abs_log_residual
- p90_abs_log_residual
- match_fraction_01～05
- kinetic_match_fraction_02～04
- kinetic_log_rmse
- kinetic_fraction
- nominal_time_coverage
- fitting_coverage
- spin_pass_fraction
- AW fitting成立率
- 候補bin数、有効bin数、有効時刻数
- 有効周波数範囲

既存の変数名との互換性を可能な限り維持する。

### 23.3 波数およびDoppler補正

以下について中央値、10、25、75、90 percentileおよび必要な最大・最小値を保存する。

- k_perp,T
- k_perp,fit
- k_perp rho_i
- k_perp d_e
- k_perp rho_e
- k_perp max(rho_i, d_e)
- k_fit/k_T
- D_Taylor
- D
- epsilon_fit
- k_perp/abs(k_parallel)
- wave normal angle
- epsilon_at_lower_bound
- epsilon_at_upper_bound
- 目的関数L(ε)
- 目的関数の感度範囲

ε = 0の場合は、

$$
\frac{k_\perp}{|k_\parallel|}=\infty
$$

として扱う。

対数軸の描画では別のmarkerなどによって区別する。

### 23.4 プラズマパラメータ

以下について中央値、25・75 percentile、および集計に使用した有効データ数を保存する。

- B_0
- n_e
- T_i、T_e
- T_i/T_e
- β_i、β_e、β
- β_i/η
- β_e/η
- 実効イオン質量
- rho_i、rho_e、d_e
- rho_i/d_e
- rho_e/d_e
- v_A_obs、v_A_fit
- v_th,i、v_th,e
- V_sys,perp
- MLAT、MLT、L-shell

従来の仕様に従い、

- 窓内の観測値が利用可能な全時刻（all）
- DAW fittingに寄与した時刻（fit）

の両方について保存する。

時間依存の物理量は時刻ごとに等重みとする。

周波数依存のabs(V_sys,x′)については、実際のfitting使用bin上で別途集計する。

MLTについては0時と24時の周期境界を考慮する。

### 23.5 理論適用範囲

- xi_eに関する各診断量
- ω/Ω_iに関する各診断量
- High-beta KAWの適用範囲内bin割合
- High-beta KAWの遷移領域に入ったbin割合
- High-beta KAWの適用範囲内時間被覆率
- β分類境界を横断する時刻割合
- Unsupported regimeのflag

### 23.6 検出状態

以下の状態を区別する。

- Detected
- Not detected
- Insufficient coverage
- No valid AW fit
- No valid candidate bins
- Spin rejected
- Epsilon upper-bound solution
- Unsupported regime
- Invalid input
- Numerical failure

複数の棄却要因が存在する場合は個別のflagを保存する。

観測品質や理論適用範囲が原因で評価できない時間窓と、十分なデータがあるがDAW検出条件を満たさない時間窓を区別する。

Fitting不能な時間窓も出力から除外しない。

---

## 24. 評価図

既存の診断図を維持し、β依存型モデルに対応させる。

すべての図についてフォントサイズを15 pt以上とする。

軸ラベル、目盛、凡例、注釈、カラーバーについても15 pt以上とする。

### 24.1 分散モデル比較図

指定したプラズマパラメータについて以下を描画する。

1. 規格化平行位相速度F
2. 規格化E/B比G
3. 固有周波数ω/Ω_i
4. xi_e
5. Taylor波数とDoppler補正後波数の関係
6. k_fit/k_T

High-beta KAW、Low-beta KAW、FLR-affected IAWおよび純粋なIAW極限をこの順で表示する。

High-beta KAWでは1/3 < x < 3の領域を空白または灰色で表示する。

適用範囲外を補間して連続曲線にしない。

### 24.2 βによる分類図

横軸をβ_i、縦軸をβ_eとする対数軸の分類図を作成する。

以下の境界を表示する。

$$
\beta_i+\beta_e=0.5
$$

$$
\beta_e=\frac{m_e}{m_i}
$$

$$
\beta_i=\frac{m_e}{m_i}
$$

High-beta KAW、Low-beta KAW、FLR-affected IAWおよびUnsupported regimeを区別する。

実効イオン質量が時間変動する場合には、描画に使用した代表質量を明記する。

### 24.3 指定時刻の診断図

既存の指定時刻診断図に以下を反映する。

- 選択した分散モデル
- β_i、β_e、β
- β_i/η、β_e/η
- rho_i/d_e
- x_T、y_T、z_T
- x_fit、y_fit、z_fit
- k_perp rho_e = 1の境界
- 観測E/B比と理論E/B比
- SVD品質
- Coherence
- Phase difference
- Poynting flux
- xi_e
- ω/Ω_i
- High-beta KAWの適用範囲外mask

規格化波数の基準スケールを軸ラベル等に明記する。

### 24.4 時間窓fitting診断図

既存の60秒窓診断図を全モデルに対応させる。

以下を描画する。

- 時間・周波数空間における対数残差
- 各時刻の候補bin数
- 補正後波数と規格化E/B比の散布図
- εに対する目的関数
- Taylor modelとの比較
- Ideal AW modelとの比較
- xi_eの分布
- ω/Ω_iの分布
- モデルの理論適用範囲
- 5種類の検出条件の採否

High-beta KAWでは、適用範囲内と範囲外のbinを明確に区別する。

### 24.5 解析区間全体のDAW検出図

既存のKAW detection diagnosticsに以下を追加する。

- β_i、β_e、βの時系列
- β_e/ηの時系列
- rho_i/d_eの時系列
- 時間窓ごとの分散モデル
- 各モデルのlog RMSE
- Ideal AWからの改善量
- Kinetic match fraction
- Nominal time coverage
- ε_fit
- 各検出条件の独立mask
- 最終検出mask
- 評価不能時間窓の状態

検出されたDAW候補窓を電場・磁場PSD spectrogram上に表示する。

KAWとIAWを異なる色で区別する。

非検出と評価不能を同じ色で表示しない。

---

## 25. 検証方法

### 25.1 既存Low-beta KAWの回帰テスト

以下の既存イベントを使用する。

| 日付 | UTC区間 | 位置付け |
|---|---|---|
| 2022-09-01 | 22:35–22:40 | Low-beta KAWの既知イベント |
| 2022-04-14 | 17:12–17:17 | 比較的高βの既知KAWイベント |
| 2022-09-01 | 06:00–06:05 | Spin-tone noise優勢の負例候補 |
| 2022-09-01 | 03:48–03:53 | 短時間擾乱・混在イベント |

これらは新しいHigh/Low-beta境界では、KAW候補側については基本的にLow-beta KAWモデルによる評価になる。

4月14日のイベントをHigh-beta KAWモデルの検証例と混同しない。

以下を確認する。

- Low-beta KAW分散モデルが変更されていないこと。
- 既存のspin-tone noise判定を再現できること。
- 既存設定と同じ候補bin集合を使用した場合に、従来のεおよびlog RMSEを再現できること。
- 5種類の暫定検出条件が正しく適用されること。
- εが上限に到達した窓が棄却されること。
- 既知KAWイベントが過剰に失われないこと。
- ノイズ優勢イベントをKAWとして誤採用しないこと。

以前の固定FAC・各timestep検出手法で非検出だった時間帯を、直ちに負例とはみなさない。

新手法ではSVD、Doppler補正、v_A_fitおよび時間窓fittingを導入しているため、検出結果が異なること自体は想定される。

### 25.2 High-beta KAWの検証

β ≥ 0.5かつβ_e ≥ ηのイベントに対して、High-beta KAWモデルを試験する。

以下を重点的に確認する。

- AW fitting上限1/3で十分なbin数が得られるか。
- High-beta KAW漸近領域の候補binが十分に存在するか。
- Doppler補正後にx < 3となるbinの割合。
- 適用範囲内に限定したE/B比の一致度。
- Taylor仮説がLow-beta KAW環境よりも成立しやすい傾向が見られるか。
- 既存の5検出条件が適切に機能するか。

特に、Doppler補正後に遷移領域へ移行するbinの割合を重視する。

### 25.3 FLR-affected IAWの検証

β < 0.5かつβ_e < ηのイベントに対して統合IAWモデルを試験する。

以下の2環境を含める。

- rho_i ≥ d_e
- rho_i < d_e

以下を確認する。

- 共通分散式が両環境に対応できること。
- 純粋なIAW極限が正しく再現されること。
- z_T ≤ 0.8によるAW fittingが成立すること。
- Doppler補正後にz_fitがTaylor値より小さくなること。
- 電子Larmor radiusによる上限が正しく適用されること。
- 60秒窓で十分な有効データが得られること。
- Kinetic match fractionがDAW検出に有効であること。

High-beta KAWおよびIAW系の具体的な検証イベントについては、利用可能な観測データから別途指定できる構成とする。

今回、新規イベントの存在や検出成功を前提としない。

### 25.4 数値単体テスト

少なくとも以下を検証する。

1. Low-beta KAWおよびIAWのAW極限でF = G = 1となる。
2. Low-beta KAWの大波数極限と、β → 0におけるHigh-beta KAW漸近式が一致する。
3. FLR-affected IAWのx → 0極限が純粋なIAWに一致する。
4. rho_i基準とd_e基準のIAW計算が一致する。
5. ε = 0でTaylor波数が厳密に再現される。
6. 加算型Doppler補正においてk_fit ≤ k_Tとなる。
7. High-beta KAWの解析解が数値解と一致する。
8. Doppler方程式の数値残差が十分に小さい。
9. βによる分類境界の等号処理が仕様と一致する。
10. 電子スケール上限が各規格化波数で一致する。
11. εの探索上限到達が正しく検出される。
12. 欠損データ、空の候補集合、極端な低βに対して数値計算が破綻しない。

---

## 26. 実装構成

分散モデルの違いを既存のfitting処理から分離する。

概念的には以下の共通interfaceを用意する。

```python
class DAWDispersionModel:
    def phase_speed_factor(self, k_perp, plasma):
        """Return F = omega / (abs(k_parallel) * v_A)."""

    def eb_ratio_factor(self, k_perp, plasma):
        """Return G = (E/B) / v_A."""

    def normalized_wavenumber(self, k_perp, plasma):
        """Return the model-specific normalized wave number."""

    def aw_candidate_mask(self, k_taylor, plasma):
        """Return the low-wave-number AW fitting mask."""

    def dispersion_domain_mask(self, k_perp, plasma):
        """Return the model-specific wave-number validity mask."""

    def solve_doppler(self, omega_sc, epsilon, u, plasma):
        """Return the Doppler-corrected perpendicular wave number."""
```

具体的な実装形式は既存コードの構造に合わせてよい。

次の3モデルを共通interfaceで扱えるようにする。

```text
LowBetaKAWModel
HighBetaKAWModel
FLRInertialAlfvenModel
```

モデル選択は独立した関数として実装する。

既存のCWT、SVD、電場品質判定、時間窓fitting、出力処理をモデルごとに複製しない。

計算効率を考慮し、可能な限り時間・周波数binに対してベクトル化した処理を使用する。

---

## 27. 今回の開発対象外

以下については今回導入しない。

- 完全なVlasov–Maxwell dispersion solver
- Plasma dispersion functionを使用した複素分散関係の数値計算
- Landau dampingを含む完全な偏波関係
- xi_eによる強制的なbin棄却
- xi_eに応じた動的なモデル切り替え
- ω/Ω_iによる新規棄却
- High-beta AW–KAW遷移領域の補間モデル
- Poynting fluxによる固定強度閾値
- Doppler相殺枝の実装
- k_parallel V_sys,parallelの追加
- εの周波数依存性を導入するfitting
- 多イオン種の完全な分散関係
- 相対論的Alfvén速度補正
- モデルごとに異なる検出時間窓
- 最終的な統計解析への全面適用

まず3種類の近似分散モデルを共通のDAW検出手法に統合し、実イベントで検証する。

---

## 28. 参考文献

### 28.1 High-beta KAW

Schekochihin, A. A., et al. (2009).

Astrophysical Gyrokinetics: Kinetic and Fluid Turbulent Cascades in Magnetized Weakly Collisional Plasmas.

The Astrophysical Journal Supplement Series, 182, 310–377.

https://doi.org/10.1088/0067-0049/182/1/310

特に以下を参照する。

- Section 7.2: Electron Reduced Magnetohydrodynamics
- Section 7.3: Kinetic Alfvén Waves
- Eqs. (230)–(233): 分散関係および偏波関係
- Figure 8: Gyrokinetic dispersion relationと漸近式の比較
- Section 7.6: Electron Landau damping

同論文のtauはT_i/T_eであり、本仕様書のtau = T_e/T_iとは逆である。

### 28.2 Low-beta KAWおよびFLR-affected IAW

Lysak, R. L., and Lotko, W. (1996).

On the kinetic dispersion relation for shear Alfvén waves.

Journal of Geophysical Research: Space Physics.

https://doi.org/10.1029/95JA03712

Lysak, R. L. (2023).

Kinetic Alfvén waves and auroral particle acceleration: a review.

Reviews of Modern Plasma Physics, 7.

https://doi.org/10.1007/s41614-022-00111-2

特にEqs. (7)–(11)を参照する。

- Eq. (7): 運動論的分散関係
- Eq. (8): Warm-electron limit
- Eq. (9): Cold-electron limit
- Eq. (11): 電場・磁場振幅比

文献中のFLRパラメータは、

$$
\mu_i=\frac{k_\perp^2\rho_i^2}{2}
$$

に対応することに注意する。

本仕様書の熱速度およびLarmor radiusの定義を使用した場合、分散式のFLR項にはx²/2が入る。

---

## 29. 実装後の報告事項

以下について報告すること。

1. 変更したファイルおよび関数
2. 3種類の分散モデルの実装方法
3. βによるモデル選択方法
4. 各モデルのAW fitting波数範囲
5. 候補binおよび理論適用範囲の定義
6. Doppler補正の数値解法
7. 既存Low-beta KAWの回帰テスト結果
8. 5種類の暫定検出条件の適用結果
9. High-beta KAWおよびIAW系の試験結果
10. High-beta KAWの遷移領域への移行割合
11. xi_eおよびω/Ω_iの分布
12. 追加・変更した出力変数
13. 追加・変更した評価図
14. 数値単体テストの結果
15. 計算時間、メモリ使用量
16. 未検証事項および既存解析への影響

---

## 30. 最終的な仕様一覧

| 項目 | High-beta KAW | Low-beta KAW | FLR-affected IAW |
|---|---|---|---|
| 全β | ≥ 0.5 | < 0.5 | < 0.5 |
| 電子β | ≥ η | ≥ η | < η |
| 規格化波数 | x | x | z = max(x,y) |
| AW fitting上限（Taylor波数） | 1/3 | 0.8 | 0.8 |
| 遷移領域 | 除外 | 使用 | 使用 |
| Kinetic match下限（補正後波数） | 3 | 1 | 1 |
| 電子スケール上限 | k_perp rho_e ≤ 1 | 同左 | 同左 |
| 積算時間 | 60 sec | 60 sec | 60 sec |
| ε探索範囲 | 0–0.01 | 同左 | 同左 |
| ε上限到達 | 棄却 | 棄却 | 棄却 |
| ε = 0 | 採用可能 | 採用可能 | 採用可能 |
| DAW log RMSE | ≤ 0.5 dex | 同左 | 同左 |
| Improvement over AW | ≥ 0.03 dex | 同左 | 同左 |
| Kinetic match fraction (0.3 dex) | ≥ 0.3 | 同左 | 同左 |
| Nominal time coverage | ≥ 0.3 | 同左 | 同左 |
| Spin-tone noise判定 | Ex′ | Ex′ | Ex′ |
| xi_e | 診断量 | 診断量 | 診断量 |
| ω/Ω_i | 診断量 | 診断量 | 診断量 |
| Poynting flux | 診断・科学評価量 | 同左 | 同左 |

最終的な目的は、観測された電磁場変動について、プラズマ環境に応じた近似分散関係と偏波関係を選択し、Taylor仮説を必須としない統一的なDispersive Alfvén Wave検出手法を構築することである。

検出されたDAWは、採用した近似モデルと観測E/B比が整合する候補であり、完全な運動論的モード同定を行ったものではない。

今後、独立したイベント群を用いて検出条件と理論近似の妥当性を検証し、統計解析への適用条件を確定する。

---

# 追加開発指示：時間窓内のプラズマβ変動に対応したDAW fitting

## 1. 目的

前回の開発指示「β依存型 Dispersive Alfvén Wave Identification Method の実装」では、60秒窓内の代表的なプラズマβに基づき、一つの分散モデルを選択する仕様としていた。

しかし、60秒間にプラズマ環境が変化し、複数の分散領域にまたがる可能性がある。

そのため、分散モデルを各CWT timestepのプラズマパラメータに基づいて選択する方式に変更する。

60秒窓を導入した目的は、fittingに使用可能なデータ数を確保し、波数異方性εの推定を安定化することであり、窓内のプラズマ環境を一定と仮定することではない。

今回の変更の基本方針は以下とする。

- 分散モデル：各timestepで選択する。
- AW fitting：各timestepで選択された分散モデルに対応する。
- プラズマパラメータ：各timestepの値を使用する。
- 波数異方性ε：60秒窓内で共通とする。
- DAW検出：60秒窓単位で行う。
- 複数の分散領域の混在を許容する。

本指示は前回の開発指示に対する追加・変更仕様である。以下で明示的に変更する内容以外は、前回の仕様を維持すること。

---

## 2. 各timestepにおける分散モデルの選択

### 2.1 分類条件

各CWT timestepについて、以下の量を計算する。

$$
\beta(t)=\beta_i(t)+\beta_e(t)
$$

$$
\eta(t)=\frac{m_e}{m_i(t)}
$$

ここでm_iは観測ベースの実効イオン質量である。

各時刻の分散モデルj(t)を以下の条件によって選択する。

| 分散モデル | 全β | 電子β |
|---|---|---|
| High-beta KAW | β ≥ 0.5 | β_e ≥ η |
| Low-beta KAW | β < 0.5 | β_e ≥ η |
| FLR-affected IAW | β < 0.5 | β_e < η |
| Unsupported regime | β ≥ 0.5 | β_e < η |

必要なプラズマパラメータが欠損している場合は、`invalid_regime`などとして区別する。

Unsupported regimeと観測データ欠損を同一の状態として扱わない。

### 2.2 モデル選択の時間単位

従来予定していた60秒窓内のβ中央値によるモデル選択は行わない。

各CWT timestepに対応する観測ベースのプラズマパラメータを使用してモデルを選択する。

分散モデルの選択はfitting前に確定し、εの最適化によって変更しない。

また、観測E/B比との一致度を用いて、KAWとIAWのうち都合のよいモデルを選択する処理は行わない。

### 2.3 β境界付近の処理

β = 0.5およびβ_e = ηの境界を横断する時間窓を許容する。

現段階では以下の処理を導入しない。

- β境界横断による時間窓の棄却
- モデル選択に対する新たな時間平滑化
- ヒステリシス
- 境界付近のbuffer regionによる棄却
- 複数の分散モデル間の補間
- ξ_eによる動的なモデル切り替え

既存のプラズマパラメータの時間補間処理を維持する。

HFA数密度等の元の観測時間分解能と、CWT timestepへの補間後の時間分解能は区別すること。

---

## 3. 各分散モデルの理論式

前回の仕様から分散関係およびE/B比の式は変更しない。

以下の記号を使用する。

$$
x=k_\perp\rho_i
$$

$$
y=k_\perp d_e
$$

$$
z=\max(x,y)
$$

$$
\tau=\frac{T_e}{T_i}
$$

各モデルの分散関係および偏波関係を、

$$
\omega
=
|k_\parallel|v_A^{\mathrm{fit}}F_j(x,y)
$$

$$
R_{\mathrm{EB},j}^{\mathrm{th}}
=
v_A^{\mathrm{fit}}G_j(x,y)
$$

と定義する。

### 3.1 Low-beta KAW

$$
F_{\mathrm{LK}}(x)
=
\sqrt{1+\frac{x^2}{2}(1+\tau)}
$$

$$
G_{\mathrm{LK}}(x)
=
\frac{1+x^2/2}
{\sqrt{1+x^2(1+\tau)/2}}
$$

AW–KAW遷移領域を含めて使用する。

### 3.2 High-beta KAW

$$
F_{\mathrm{HK}}(x)
=
x\sqrt{\frac{1+\tau}{2+\beta}}
$$

$$
G_{\mathrm{HK}}(x)
=
\frac{x}{\sqrt{(1+\tau)(2+\beta)}}
$$

理論適用範囲は以下とする。

| 波数範囲 | 取り扱い |
|---|---|
| x ≤ 1/3 | Ideal AW |
| 1/3 < x < 3 | 評価対象外 |
| x ≥ 3 | High-beta KAW |

High-beta KAWに関するDoppler補正後の適用範囲判定は、前回の開発指示に従う。

### 3.3 FLR-affected IAW

$$
F_{\mathrm{IAW}}(x,y)
=
\sqrt{\frac{1+x^2/2}{1+y^2}}
$$

$$
G_{\mathrm{IAW}}(x,y)
=
\sqrt{(1+x^2/2)(1+y^2)}
$$

純粋なIAWを独立した分散モデルとして実装しない。

規格化波数には、

$$
z=\max(x,y)
$$

を使用する。

したがって、各時刻のρ_iとd_eの大小関係に応じて、基準スケールが切り替わることを許容する。

全モデルについて、x、y、zおよびk_perp rho_eを可能な限り保存する。

---

## 4. AW fittingの変更

### 4.1 基本方針

AW fittingによるv_A_fitの推定についても、各timestepの分散モデルに応じて候補波数範囲を切り替える。

AW fitting自体は、これまでと同様に各timestepで行う。

### 4.2 モデル別AW fitting範囲

| 分散モデル | Taylor波数によるAW fitting上限 |
|---|---|
| Low-beta KAW | x_T ≤ 0.8 |
| High-beta KAW | x_T ≤ 1/3 |
| FLR-affected IAW | z_T ≤ 0.8 |
| Unsupported regime | 評価対象外 |
| Invalid regime | 評価不能 |

ここで、

$$
x_T=k_{\perp,T}\rho_i
$$

$$
y_T=k_{\perp,T}d_e
$$

$$
z_T=\max(x_T,y_T)
$$

である。

一つの60秒窓にHigh-beta KAW領域が含まれることを理由に、窓全体のAW fitting上限を1/3に変更しないこと。

High-beta KAW領域に属する時刻のみ1/3を使用する。

### 4.3 AW fittingの品質条件

以下の既存条件を維持する。

- AW fittingの最低有効bin数：10
- AW fitting log RMSEの現行閾値
- Spin-tone noise判定
- その他の既存観測品質条件

v_A_fitとv_A_obsの差による棄却は行わない。

β、数密度、温度、実効イオン質量、特性スケールは観測ベースの値を使用する。

v_A_fitから数密度やβを再計算し、モデル選択に使用する処理は行わない。

### 4.4 診断

分散モデルの切り替えによってAW fittingの候補bin集合が変化するため、v_A_fitに不連続な変化が現れる可能性がある。

以下を診断量として保存・表示する。

- 各時刻の分散モデル
- 各時刻のAW fitting上限
- AW fitting使用bin数
- AW fitting log RMSE
- v_A_fit
- v_A_obs
- log10(v_A_fit/v_A_obs)
- モデル切り替え時刻

現段階では、この不連続性を理由とする新たな棄却条件は設定しない。

---

## 5. Doppler補正

### 5.1 共通方程式

従来の加算型Doppler補正を維持する。

$$
U(t,f)
=
|\mathbf V_{\mathrm{sys}}(t)
\cdot\hat{\mathbf e}_{x'}(t,f)|
$$

$$
\omega_{\mathrm{sc}}(t,f)=2\pi f_{\mathrm{sc}}
$$

$$
\epsilon
=
\frac{|k_\parallel|}{k_\perp}
$$

各時間・周波数binに対して、各時刻に選択された分散モデルj(t)を用い、

$$
\omega_{\mathrm{sc}}(t,f)
=
k_\perp(t,f)
\left[
U(t,f)
+
\epsilon v_A^{\mathrm{fit}}(t)
F_{j(t)}(x,y)
\right]
$$

を解く。

### 5.2 Taylor波数

$$
k_{\perp,T}(t,f)
=
\frac{\omega_{\mathrm{sc}}(t,f)}{U(t,f)}
$$

現在の加算型モデルでは、

$$
k_{\perp,\mathrm{fit}}\leq k_{\perp,T}
$$

となる。

ε = 0ではTaylor波数を厳密に再現する。

### 5.3 実装方法

各分散モデルに対応する時間・周波数maskを作成し、モデルごとにベクトル化されたDoppler補正を実行する。

結果を共通の時間・周波数配列に戻す。

各binについてPython loopを実行するような非効率な実装は可能な限り避ける。

分散モデルごとに既存のCWT、SVD、coherence等の計算を再実行しない。

---

## 6. DAW fittingの候補bin

### 6.1 モデル別候補選定

各timestepの分散モデルに対応する候補bin選定条件を使用する。

| 分散モデル | 候補選定 |
|---|---|
| Low-beta KAW | 現行のAW–KAW transition fitting範囲 |
| High-beta KAW | x_T ≥ 3 |
| FLR-affected IAW | AW–IAW transition fitting範囲 |
| Unsupported regime | 全bin除外 |
| Invalid regime | 全bin除外 |

FLR-affected IAWでは、既存Low-beta KAWの規格化波数に基づく候補範囲を参考とし、規格化波数をz_Tに置き換える。

既存の観測品質条件およびspin-tone noise判定を適用する。

### 6.2 共通の電子スケール上限

すべてのモデルについて、

$$
k_{\perp,T}\rho_e\leq1
$$

を候補bin選定時の上限とする。

### 6.3 候補集合の固定

候補bin集合はεの最適化前に確定する。

εに応じて候補binを自由に追加・削除することは行わない。

High-beta KAWにおける補正後の理論適用範囲については、第9節で別途定義する。

---

## 7. 60秒窓内で共通のε fitting

### 7.1 時間窓

前回の設定を維持する。

```python
DAW_WINDOW_DURATION_SEC = 60.0
DAW_WINDOW_STEP_SEC = 60.0
```

60秒窓内に複数の分散モデルが存在する場合でも、時間窓の分割は行わない。

### 7.2 共通波数異方性

一つの60秒窓に対して、一つのεを推定する。

$$
0\leq\epsilon\leq10^{-2}
$$

各分散領域について個別のεを推定する処理は、今回導入しない。

したがって、分散モデルが複数存在してもfittingの自由パラメータ数は増加しない。

### 7.3 観測E/B比

$$
R_{\mathrm{EB}}^{\mathrm{obs}}(t,f)
=
\sqrt{
\frac{P_{E_{x'}}(t,f)}
{P_{B_{y'}}(t,f)}
}
$$

### 7.4 理論E/B比

各時刻の分散モデルに応じて、

$$
R_{\mathrm{EB}}^{\mathrm{th}}(t,f;\epsilon)
=
v_A^{\mathrm{fit}}(t)
G_{j(t)}(x,y)
$$

とする。

ここでxおよびyは、εに対するDoppler補正後の波数から求める。

### 7.5 対数残差

$$
r(t,f;\epsilon)
=
\log_{10}
\left[
\frac{R_{\mathrm{EB}}^{\mathrm{obs}}(t,f)}
{v_A^{\mathrm{fit}}(t)
G_{j(t)}(x,y)}
\right]
$$

### 7.6 目的関数

60秒窓内のすべての候補binを用いて、

$$
L_{\mathrm{DAW}}(\epsilon)
=
\sqrt{
\frac{1}{N_{\mathrm{fit}}}
\sum_{(t,f)\in\mathcal M}
r(t,f;\epsilon)^2
}
$$

を計算する。

$$
\epsilon_{\mathrm{fit}}
=
\underset{0\leq\epsilon\leq10^{-2}}
{\arg\min}
L_{\mathrm{DAW}}(\epsilon)
$$

初期実装では現在の等bin重みを維持する。

モデルごとのRMSEを単純平均する処理は行わない。

一つの窓内にLow-beta KAW、High-beta KAW、IAWが混在する場合も、それぞれの理論値から求めた残差を一つの目的関数に集約する。

### 7.7 比較モデル

以下の3モデルを比較する。

1. Ideal AW
2. Taylor DAW
3. Doppler-corrected DAW

Ideal AW：

$$
R_{\mathrm{EB,AW}}^{\mathrm{th}}
=
v_A^{\mathrm{fit}}
$$

Taylor DAW：

$$
R_{\mathrm{EB,T}}^{\mathrm{th}}
=
v_A^{\mathrm{fit}}
G_{j(t)}(x_T,y_T)
$$

Doppler-corrected DAW：

$$
R_{\mathrm{EB,D}}^{\mathrm{th}}
=
v_A^{\mathrm{fit}}
G_{j(t)}(x_{\mathrm{fit}},y_{\mathrm{fit}})
$$

Taylor DAWにおいても、各timestepに選択された分散モデルを使用する。

モデル間のRMSE比較は同じ評価bin集合上で行う。

---

## 8. Kinetic match fraction

### 8.1 モデル別kinetic range

各binについて、補正後の規格化波数からkinetic rangeを判定する。

$$
M_{\mathrm{kinetic}}(t,f)
=
\begin{cases}
[x_{\mathrm{fit}}\geq1]
& \mathrm{Low\mathchar`-beta\ KAW}\\
[x_{\mathrm{fit}}\geq3]
& \mathrm{High\mathchar`-beta\ KAW}\\
[z_{\mathrm{fit}}\geq1]
& \mathrm{IAW}\\
0
& \mathrm{Otherwise}
\end{cases}
$$

### 8.2 理論E/B比との一致判定

$$
M_{\mathrm{match}}(t,f;\delta)
=
[|r(t,f)|\leq\delta]
$$

### 8.3 窓全体のKinetic match fraction

$$
F_{\mathrm{match,kinetic}}(\delta)
=
\frac{
\displaystyle\sum_{(t,f)\in\mathcal M}
M_{\mathrm{kinetic}}(t,f)
M_{\mathrm{match}}(t,f;\delta)
}{
N_{\mathrm{fit,initial}}
}
$$

ここでN_fit,initialは、εの最適化前に確定した窓全体の候補bin数である。

High-beta KAWの理論適用範囲から外れたbinを分子に含めない。

また、適用範囲外binを分母から除外することによって一致率が見かけ上増加しないようにする。

採用閾値は変更しない。

$$
F_{\mathrm{match,kinetic}}(0.3)\geq0.3
$$

---

## 9. High-beta KAWの理論適用範囲

前回の開発指示で定義した試験的fitting方式を維持する。

ただし、High-beta KAWに属する時刻・周波数binにのみ適用する。

### 9.1 初期候補

High-beta KAWに属する時刻について、

$$
x_T\geq3
$$

を候補とする。

### 9.2 補正後の適用範囲

共通εによるfitting後に、

$$
x_{\mathrm{fit}}\geq3
$$

を満たすか判定する。

満たさないHigh-beta KAW binについては、理論適用範囲外として扱う。

Low-beta KAWおよびIAWに属するbinには、このx_fit ≥ 3の条件を適用しない。

### 9.3 最終評価集合

初期固定候補集合をM_initial、最終的な理論適用範囲内の集合をM_evalとする。

M_evalは以下によって構成する。

- Low-beta KAW：有効なfitting bin
- High-beta KAW：補正後にx_fit ≥ 3を満たすbin
- IAW：有効なfitting bin

Ideal AW、Taylor DAW、Doppler-corrected DAWの最終的なRMSEは、すべてM_eval上で比較する。

ただし、Kinetic match fractionの分母にはM_initialのbin数を使用する。

Nominal time coverageはM_evalに属するbinが少なくとも1つ存在する時刻から算出する。

### 9.4 診断量

High-beta KAW部分について、以下を保存する。

- 初期候補bin数
- 補正後の理論適用範囲内bin数
- 遷移領域に入ったbin数
- AW領域まで移行したbin数
- 理論適用範囲外binの割合
- 理論適用範囲内のlog RMSE
- 理論適用範囲内の時間被覆率

High-beta KAW binが存在しない時間窓では、これらの割合・RMSE等はNaNとする。

---

## 10. DAW検出条件

既存の5条件を維持する。

| No. | 評価量 | 採用条件 |
|---|---|---|
| 1 | DAW log RMSE | ≤ 0.5 dex |
| 2 | Improvement over Ideal AW | ≥ 0.03 dex |
| 3 | Kinetic match fraction (0.3 dex) | ≥ 0.3 |
| 4 | Nominal time coverage | ≥ 0.3 |
| 5 | ε upper-bound flag | False |

すべてAND条件とする。

$$
\Delta L_{\mathrm{AW}}
=
L_{\mathrm{AW}}-L_{\mathrm{DAW}}
$$

$$
F_{\mathrm{coverage}}
=
\frac{\tau_{\mathrm{valid}}}{60\ \mathrm{s}}
$$

概念的には以下とする。

```python
daw_detected = (
    fit_success
    & (log_rmse_daw <= 0.5)
    & (delta_rmse_aw >= 0.03)
    & (kinetic_match_fraction_03 >= 0.3)
    & (nominal_time_coverage >= 0.3)
    & (~epsilon_at_upper_bound)
)
```

一部の時刻がUnsupported regimeであることのみを理由として、時間窓全体を棄却しない。

Unsupported regimeの時刻を除外した後、残りのデータで既存の検出条件を満たすか評価する。

Unsupported regimeおよびInvalid regimeの時刻も、公称60秒の分母から除外しない。

ε = 0は引き続き採用可能とする。

以下の量による追加棄却は行わない。

- β領域の混在
- β境界の横断回数
- Poynting flux
- ξ_e
- ω/Ω_i
- v_A_fitとv_A_obsの差
- Phase difference
- Taylor DAWからの改善量

---

## 11. 分散領域の混在に関する出力

### 11.1 各timestepの分散モデル

CWTの時間軸上に、以下に相当する変数を保存する。

```text
regime_at_time(time)
```

分類値の例：

```text
high_beta_kaw
low_beta_kaw
flr_affected_iaw
unsupported_regime
invalid_regime
```

数値によるcategory codeを使用する場合は、その対応表をmetadataに保存する。

### 11.2 各分散領域の時間割合

各60秒窓について以下を保存する。

```text
high_beta_kaw_fraction_all
low_beta_kaw_fraction_all
iaw_fraction_all
unsupported_fraction_all
invalid_fraction_all

high_beta_kaw_fraction_fit
low_beta_kaw_fraction_fit
iaw_fraction_fit
```

`all`は窓内の全時間を対象とし、`fit`は最終的な評価集合に1 bin以上寄与した時刻を対象とする。

各割合の分母は明確に区別する。

時間割合は、各時刻の有効周波数bin数によって重み付けしない。

時間軸に欠損や不等間隔が存在する場合は、単純なサンプル数比ではなく、各時刻が代表する時間幅を考慮する。

Fittingが成立しない時間窓についても、可能な限り`all`の情報を保存する。

`fit`の分母が0の場合はNaNとする。

### 11.3 公称時間窓に対する領域別fitting coverage

各分散モデルについて、実際にfittingに寄与した時間を公称窓長60秒で規格化した量も保存する。

$$
F_{\mathrm{coverage},j}
=
\frac{\tau_{\mathrm{fit},j}}{60\ \mathrm{s}}
$$

変数名の例：

```text
low_beta_kaw_nominal_coverage
high_beta_kaw_nominal_coverage
iaw_nominal_coverage
```

これらの合計が窓全体のnominal time coverageと一致することを確認する。

### 11.4 混在flag

以下の変数を保存する。

```text
dominant_regime_all
dominant_regime_fit

mixed_regime_all
mixed_regime_fit

high_low_beta_transition_all
high_low_beta_transition_fit

kaw_iaw_transition_all
kaw_iaw_transition_fit
```

`dominant_regime`は時間割合が最も大きい分散領域とする。

`mixed_regime`は複数のサポート対象モデルが存在する場合にTrueとする。

`high_low_beta_transition`はHigh-beta KAWとLow-beta KAWの両方が存在する場合にTrueとする。

`kaw_iaw_transition`はKAW領域とIAW領域の両方が存在する場合にTrueとする。

これらは領域の混在を表す診断flagであり、短時間の物理的な波動モード遷移を直接観測したことを意味しない。

現段階では、混在flagによる棄却やdominant regimeの最低割合に関する閾値設定は行わない。

---

## 12. 各分散モデルに限定したfitting評価量

60秒窓全体に対して推定した共通εを使用し、各分散モデルに属するbinについて個別の評価量を計算する。

各モデルについて保存する項目：

- 初期候補bin数
- 最終評価bin数
- Fitting寄与時刻数
- 公称時間窓に対する有効時間被覆率
- Ideal AW log RMSE
- Taylor DAW log RMSE
- Doppler-corrected DAW log RMSE
- Improvement over AW
- Improvement over Taylor
- Kinetic fraction
- Match fraction
- Kinetic match fraction
- k_fit/k_Tの中央値およびpercentile
- ξ_eの中央値およびpercentile
- ω/Ω_iの中央値およびpercentile

例えば、モデルjについて、

$$
L_j
=
\sqrt{
\frac{1}{N_{\mathrm{eval},j}}
\sum_{(t,f)\in\mathcal M_{\mathrm{eval},j}}
r(t,f;\epsilon_{\mathrm{fit}})^2
}
$$

とする。

また、モデル内のKinetic match fractionを、

$$
F_{\mathrm{match,kinetic},j}
=
\frac{
N_{\mathrm{match,kinetic},j}
}{
N_{\mathrm{initial},j}
}
$$

として保存する。

併せて、窓全体のKinetic match fractionへの各モデルの寄与を、

$$
C_{\mathrm{match,kinetic},j}
=
\frac{
N_{\mathrm{match,kinetic},j}
}{
N_{\mathrm{initial,total}}
}
$$

として保存する。

これにより、

$$
F_{\mathrm{match,kinetic}}
=
\sum_j C_{\mathrm{match,kinetic},j}
$$

となる。

各モデルの局所的な一致度と、窓全体の検出への寄与を区別する。

モデル別の評価量を計算する際にεを再最適化しない。

今回の検出判定はあくまで60秒窓全体に対して行う。モデル別の評価量は診断用とする。

---

## 13. 検出された時間窓の分類

各60秒窓について、DAW検出結果と分散領域の分類を別々に保存する。

例えば以下の情報を持たせる。

```text
daw_detected
dominant_regime_fit
mixed_regime_fit
high_low_beta_transition_fit
kaw_iaw_transition_fit
```

単一モデルに属する時間窓については、従来どおりモデル名を使用できる。

複数モデルが混在する時間窓については、単一のモデル名に強制的に置き換えない。

特に以下を区別できるようにする。

- High-beta KAWのみ
- Low-beta KAWのみ
- FLR-affected IAWのみ
- High/Low-beta KAW混在
- KAW/IAW混在

窓全体がDAW検出条件を満たした場合でも、その窓に含まれるすべての分散モデルが個別に検出されたとはみなさない。

例えば、KAWとIAWが混在する窓でDAW検出が成立しても、KAWおよびIAWの両方が検出されたというflagを自動的に設定しないこと。

将来的にKAWとIAWの発生確率を個別に評価する際には、モデル別のfitting評価量、時間被覆率、Kinetic match fractionなどに基づいて別途分類方法を検討する。

---

## 14. プラズマパラメータの集計

これまでの仕様を維持し、以下の両方について統計量を保存する。

- 窓内で観測値が利用可能な全時刻（all）
- 最終的なDAW評価に寄与した時刻（fit）

中央値、25 percentile、75 percentile、有効データ数を保存する。

さらに、分散領域の混在を評価するため、以下の量を重視する。

- β_i
- β_e
- β_i + β_e
- β_e/η
- β_i/η
- ρ_i/d_e
- v_A_fit/v_A_obs

温度やβなどの中央値は診断・統計用途として保存するが、60秒窓全体の分散モデル選択には使用しない。

---

## 15. 診断図の更新

既存の診断図を維持し、分散領域の時間変化を確認できるようにする。

すべての図について、フォントサイズ15 pt以上を維持する。

### 15.1 解析区間全体の診断図

既存の図に以下を追加する。

1. β_i、β_eおよび全βの時系列
2. β_e/ηの時系列
3. β_i/ηまたはρ_i/d_eの時系列
4. 各timestepの分散モデル
5. 各60秒窓の領域別時間割合
6. 各領域のnominal time coverage
7. β境界横断flag
8. 最終DAW検出結果

以下の境界を表示する。

$$
\beta=0.5
$$

$$
\frac{\beta_e}{\eta}=1
$$

$$
\frac{\rho_i}{d_e}=1
$$

分散モデルの時系列はcategorical stripなどによって表示する。

High-beta KAW、Low-beta KAW、FLR-affected IAW、Unsupported regime、Invalid regimeをこの順で表示し、色で区別する。

### 15.2 AW fitting診断図

以下を既存のAW fitting診断図に追加する。

- 各時刻のモデル分類
- モデル別AW fitting上限
- v_A_fit
- v_A_obs
- AW fitting log RMSE
- AW fitting使用bin数

分散モデルの切り替えとv_A_fitの変化の対応を確認できるようにする。

### 15.3 60秒窓fitting診断図

既存のwindow fitting診断図について、以下の変更を行う。

- 各時刻の分散モデルを表示する。
- 残差spectrogram上で分散領域を確認可能にする。
- 補正後波数とE/B比の散布図をモデルごとに色分けする。
- 共通εを用いた各モデルの理論値を表示する。
- High-beta KAWの適用範囲外binを区別する。
- 各モデルのRMSE、Kinetic match fraction、時間被覆率を表示する。

規格化波数の異なるモデルを単一の理論曲線と比較しないこと。

モデル別規格化波数を使用する場合は、その定義を明記する。

必要であれば、以下の共通横軸を用いた比較図を作成する。

$$
\frac{R_{\mathrm{EB}}^{\mathrm{th}}}
{v_A^{\mathrm{fit}}}
\quad\mathrm{vs.}\quad
\frac{R_{\mathrm{EB}}^{\mathrm{obs}}}
{v_A^{\mathrm{fit}}}
$$

この図では異なる分散モデルに属するbinについても、理論値と観測値の一致を同じ尺度で比較できる。

### 15.4 領域割合の表示

各60秒窓のモデル別時間割合をstacked barなどによって表示する。

以下を区別する。

- 全観測時間におけるモデル割合
- Fitting寄与時間におけるモデル割合
- 公称60秒に対するモデル別fitting coverage

---

## 16. 検証

### 16.1 既存イベントの回帰テスト

前回まで使用していた以下のイベントを使用する。

| 日付 | UTC区間 |
|---|---|
| 2022-09-01 | 22:35–22:40 |
| 2022-04-14 | 17:12–17:17 |
| 2022-09-01 | 06:00–06:05 |
| 2022-09-01 | 03:48–03:53 |

一つの分散領域のみから構成される時間窓については、今回の変更前後で以下が一致することを確認する。

- AW fitting候補bin
- DAW fitting候補bin
- v_A_fit
- ε_fit
- Doppler補正後波数
- 理論E/B比
- Log RMSE
- Kinetic match fraction
- Nominal time coverage
- DAW検出結果

同一モデルのみの時間窓で結果が変化した場合は、その原因を確認する。

### 16.2 High/Low-beta KAW混在

β = 0.5を横断する時間窓について以下を確認する。

- 各timestepで正しいモデルが選択される。
- AW fitting上限が適切に切り替わる。
- High-beta KAW時刻のみに遷移領域の除外が適用される。
- 一つの共通εによるfittingが成立する。
- モデル別評価量と窓全体の評価量が正しく計算される。

### 16.3 KAW/IAW混在

β_e = ηを横断する時間窓について以下を確認する。

- KAWとIAWが適切に切り替わる。
- 各モデルに対応するDoppler補正が適用される。
- 理論E/B比の切り替えによる残差の変化を確認できる。
- 混在flagが正しく保存される。
- 共通εが探索上限に到達するなどの問題がないか確認できる。

KAWとIAWの混在窓において共通εの仮定が物理的に妥当かについては、実イベントを用いて検証する。

### 16.4 Unsupported regimeの混在

Supported regimeとUnsupported regimeが同じ窓内に存在する場合について、以下を確認する。

- Unsupported regimeに属するbinのみが除外される。
- Supported regimeのbinが保持される。
- 公称時間窓の分母が60秒のままである。
- 残りの有効データで既存の検出条件を評価できる。
- Unsupported regimeのみの時間窓が適切に評価不能となる。

### 16.5 数値テスト

実際の混在イベントが見つからない場合も、人工的なプラズマパラメータの時系列を用いて、分類およびmask処理を検証する。

最低限、以下のケースを含める。

- 全時刻Low-beta KAW
- 全時刻High-beta KAW
- 全時刻IAW
- Low-beta KAWとHigh-beta KAWの混在
- Low-beta KAWとIAWの混在
- 3モデルすべての混在
- Unsupported regimeの混在
- プラズマパラメータ欠損
- ρ_i/d_e = 1の横断
- β = 0.5およびβ_e = ηの等号処理

各モデルについて、ε = 0でTaylor波数を再現することも確認する。

---

## 17. 今回変更しない仕様

以下は前回の仕様から変更しない。

- 2D SVDの方法
- SVDによるEx′–By′の抽出
- 電場復元誤差に関する条件
- 磁場PSDノイズフロア：1E-4 nT²/Hz
- Coherence：R² > 0.5
- Spin-tone noise判定
- Spin-tone log RMSE_E上限：0.75 dex
- 3種類の近似分散関係
- 3種類の理論E/B比
- High/Low-beta境界：β = 0.5
- KAW/IAW境界：β_e = m_e/m_i
- 加算型Doppler補正
- 電子Larmor radiusによる波数上限
- 観測ベースのプラズマパラメータの使用
- 60秒窓および60秒step
- ε探索範囲：0～0.01
- ε上限到達時の棄却
- 5種類のDAW検出条件
- ξ_eおよびω/Ω_iの診断量としての取り扱い
- Poynting fluxによる棄却を行わない方針

---

## 18. 実装後の報告事項

以下について報告すること。

1. 変更したファイルおよび関数
2. 各timestepの分散モデル選択方法
3. モデル別AW fitting候補選定方法
4. 複数モデルに対するDoppler補正の処理方法
5. 共通εによる目的関数の実装方法
6. 初期候補集合と最終評価集合の定義
7. モデル別Kinetic match fractionおよび寄与率の定義
8. 各時間割合の分母
9. 追加した出力変数
10. 追加・変更した診断図
11. 既存イベントの回帰テスト結果
12. 混在領域に対する検証結果
13. モデル切り替えによるv_A_fitおよび残差への影響
14. 計算時間およびメモリ使用量への影響
15. 未検証事項および残存する問題

---

## 19. 変更仕様の要約

| 項目 | 変更前 | 変更後 |
|---|---|---|
| 分散モデル選択 | 60秒窓の代表β | 各timestepのβ |
| AW fitting上限 | 窓内で共通 | 各timestepで選択 |
| 理論分散関係 | 窓内で共通 | 各timestepで選択 |
| 理論E/B比 | 窓内で共通 | 各timestepで選択 |
| 規格化波数 | 窓内で共通 | 各timestepで選択 |
| Kinetic range | 窓内で共通 | 各timestepのモデルに依存 |
| ε | 60秒窓で共通 | 変更なし |
| 検出時間窓 | 60秒 | 変更なし |
| DAW検出条件 | 5条件 | 変更なし |
| β領域の混在 | 単一モデルとして処理 | 混在を許容 |
| モデル別評価量 | なし、または限定的 | 追加 |
| β境界横断による棄却 | なし | なし |

今回の変更によって、局所的なプラズマ環境に適した分散モデルを使用しながら、60秒間に共通する波数異方性εを推定することを可能とする。

プラズマ環境と分散モデルは各timestepで扱い、波数異方性の推定およびDAW検出は60秒窓単位で行う。

既存のLow-beta KAW検出手法との連続性を維持し、複数分散領域の混在に対応するために必要な変更のみを行うこと。

---

# 実装前の確定事項

## CWT 時刻の欠損と時間割合

全時間の領域割合は公称窓長（初期値60秒）で規格化する。次の6種類の割合の和は数値誤差の範囲で1とする。

- `high_beta_kaw_fraction_all`
- `low_beta_kaw_fraction_all`
- `iaw_fraction_all`
- `unsupported_fraction_all`
- `invalid_fraction_all`
- `missing_cwt_fraction_all`

`invalid_fraction_all` は CWT 時刻は存在するが分類に必要な観測量が欠損または無効な時間、`missing_cwt_fraction_all` は CWT 時刻自体が存在しない時間に対応する。各時刻の代表区間は公称サンプリング間隔と半開窓の境界で制限し、欠損区間を周囲の時刻に配分しない。重複する代表区間は隣接時刻の中点で分割する。`*_fraction_fit` は最終評価集合に1 bin以上寄与した時間の合計を分母とする。

## 初期候補集合と最終評価集合

初期候補は3 bin以上とし、この固定集合上で窓に共通の ε を最適化する。High-beta KAW の補正後適用範囲を判定した後、最終評価集合が空なら評価不能とし、1 bin以上なら既存の5検出条件を適用する。ε の再最適化は行わない。

最終 RMSE は Ideal AW、Taylor DAW、Doppler-corrected DAW のすべてで同一の最終評価集合を使う。Kinetic match fraction は初期候補 bin 数、Nominal time coverage は公称窓長で規格化する。初期集合上で最適化した RMSE、最終集合上の RMSE、初期候補数、最終評価数、High-beta KAW の適用範囲外となった bin 数を区別して保存する。
