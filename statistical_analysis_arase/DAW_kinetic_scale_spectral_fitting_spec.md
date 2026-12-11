# 開発指示：Arase DAW解析Notebookの整理およびKinetic-scale Spectral Fittingの実装

## 1. 背景と目的

現在、Araseの電場・磁場観測データを用いたDispersive Alfvén Wave（DAW）の検出手法を開発している。

これまでに、CWT、2D SVD、電場spin-tone noise判定、AW fitting、Doppler補正、β依存型分散モデルの選択、60秒窓での共通波数異方性の推定、およびDAW検出条件の設定を行った。

一方で、開発過程において多数の検証処理や診断図を追加したため、現在のNotebookは複雑化している。既に使用しなくなった検証セルも残っており、図の保存ディレクトリも過度に深くなっている。

今回の開発では、以下を実施する。

1. Notebookの構成および実行経路の整理
2. 不要となった検証セルの末尾への退避
3. 図・データの保存ディレクトリの簡略化
4. Notebook内の説明、数式、図中の表記の統一
5. 標準的な解析図および詳細診断図の整理
6. DAW検出結果に基づくkinetic-scale spectral fittingの実装
7. Block Bootstrapによるスペクトルfittingの誤差評価
8. 統計解析用Datasetの生成・保存

今回の開発を通じて、統計解析に必要となる基礎データを生成できるNotebookを完成させる。

将来的には、このNotebookを基に長期間の観測データを処理するbatch解析コードを作成する予定である。ただし、今回の開発ではbatch処理コード自体は作成しない。

---

## 2. 対象ファイル

主な対象は以下とする。

### 2.1 Notebook

- `Arase_BE_dispersion_relation_third.ipynb`：今回の主な編集対象
- `Arase_BE_dispersion_relation_second.ipynb`：従来のスペクトルfittingおよび統計解析仕様の参照用

第2版Notebookは原則として編集しない。

### 2.2 Pythonモジュール

`module_handmade`内の以下のモジュールを中心に確認する。

- `arase_daw_fit.py`
- `arase_daw_plots.py`
- `arase_alfven_fit.py`
- `arase_kaw_fit.py`
- `arase_kaw_detection.py`
- `arase_spin_noise.py`
- `kaw_wavelet_svd.py`
- `kaw_wavelet_plots.py`
- `arase_geomagnetic_indices.py`
- `wavelet_quality.py`

その他、実際に依存しているモジュールについても確認すること。

### 2.3 既存仕様書

- `DAW_beta_dependent_identification_spec.md`

既存のDAW検出仕様については、この仕様書および末尾に追記された追加指示に従う。

今回の指示は既存仕様書を補完するものであり、明示的に変更する事項以外の物理的・数値的な仕様を変更しないこと。

---

## 3. 開発の進め方

今回の開発は以下の4段階に分けて実施する。

### Phase 1：Notebookの構成整理

- セルの依存関係を確認する。
- 現行DAW解析に必要な処理を特定する。
- 不要となった検証処理を末尾へ移動する。
- 設定およびImportsを整理する。
- 既存のDAW検出結果を再現できることを確認する。

### Phase 2：保存構造・数式・図の整理

- 保存ディレクトリを簡略化する。
- Notebook内のMarkdownおよび数式を整理する。
- 図中の数式、単位、フォント、色、レイアウトを統一する。
- 標準図と詳細診断図を分離する。
- 図の出力設定が解析結果に影響しないことを確認する。

### Phase 3：Kinetic-scale spectral fitting

- DAW検出結果からスペクトルfitting用のデータを取得する。
- 波数規格化、E/B残差によるbin選択、Poynting fluxの規格化を行う。
- Power-law fittingを実装する。
- 波数空間PSDへの変換を実装する。
- Block Bootstrapによる誤差評価を行う。
- スペクトル診断図を作成する。

### Phase 4：統計解析用Datasetの生成

- DAW検出結果とスペクトルfitting結果を統合する。
- 観測位置、プラズマパラメータ、地磁気指数、品質情報を保存する。
- 最終的なNotebookの実行経路を確認する。

各Phaseの終了時に変更内容と検証結果を記録する。

今回のNotebook整理に伴って、既存のDAW検出結果が意図せず変化することを避ける。結果が変化した場合には、その原因を特定し、仕様変更によるものか実装上の問題かを区別すること。

---

# Part I. Notebookの構成整理

## 4. 整理後のNotebook構成

以下を基本構成とする。

| Section | 内容 |
|---|---|
| 1 | Imports and Analysis Configuration |
| 2 | Magnetic and Electric Field Data |
| 3 | Background Magnetic Field and FAC Coordinates |
| 4 | Spacecraft Motion, Plasma Parameters, and Geomagnetic Indices |
| 5 | Overview of Observation Conditions |
| 6 | Wavelet Transform and Cross-Wavelet Analysis |
| 7 | Two-Dimensional Magnetic SVD and Spectral Quantities |
| 8 | Electric Field Spin-tone Noise Evaluation |
| 9 | Alfvén Speed Estimation and DAW Model Selection |
| 10 | Doppler Correction and DAW Identification |
| 11 | Kinetic-scale Spectral Fitting |
| 12 | Statistical Data Output |
| Appendix | Archived Development and Validation Cells |

実際のコード依存関係に応じてSectionの順番や分割方法を調整してよい。

ただし、Notebookの先頭から順番に実行することで、標準的な解析結果が得られる構造とする。

---

## 5. 不要セルの取り扱い

開発過程で使用した以下の処理について、現行DAW解析に必要かどうかを確認する。

- 固定FACとSVDの比較処理
- 旧Low-beta KAW fitting
- 各timestepに対する旧波数異方性fitting
- 旧AW–KAW transition modelの検証
- 30秒、60秒、120秒窓の比較
- Spin-tone noise判定の有無による比較
- 旧Low-beta KAW検出処理
- 閾値の感度評価
- その他、開発時に使用した一時的な診断図

現在の主解析に不要なセルはNotebook末尾のAppendixに移動する。

### 5.1 退避方法

不要となったセルは削除せず、コードをコメントアウトして保存する。

各退避セルの冒頭には、可能な範囲で以下を記載する。

- 元の処理内容
- 退避した理由
- 現行処理との対応関係
- 再実行する場合に必要となる入力

元のセルのコードは可能な限り保持する。

旧セルに大量の実行結果や図が残っている場合は、コードを保持した上で古い出力をクリアしてよい。

Notebook全体をRun Allした場合にも、Appendixの処理が実行されない構造とする。

### 5.2 依存関係の確認

現行のDAW解析は、旧KAW解析で定義された設定や変数を参照している可能性がある。

例えば以下について確認する。

- `kaw_fit_options`
- `kaw_orbit`
- `ds_alfven_fit`
- 保存済みCWT Datasetの参照
- プラズマパラメータの整列処理
- 地磁気指数および軌道情報
- 共通の品質mask

必要な定義を主解析部分へ移してから、旧セルを退避すること。

単純に旧セルをコメントアウトしてNameErrorや暗黙的な依存関係が生じないようにする。

### 5.3 旧モジュールの取り扱い

Notebook内の旧検証セルを退避しても、旧Pythonモジュールを直ちに削除しない。

現行の `arase_daw_fit.py` や `arase_daw_plots.py` は、旧KAWモジュール内の共通関数を再利用している。

そのため、今回の整理ではモジュール名や既存関数名の大規模な変更を行わず、必要な依存関係を維持する。

---

## 6. Notebook内のMarkdownの整理

Notebook内のMarkdownを、開発経緯を記録する文章から、最終的な解析手法を説明する文章へ変更する。

各Sectionについて以下を明示する。

- 処理の目的
- 使用する観測データ
- 使用する物理量
- 必要な理論式
- 座標系
- 品質条件
- 主要な出力変数

Markdownは原則として英語に統一し、研究者がNotebookを読んだ際に解析の流れを理解できる内容とする。

過去の変更履歴、暫定的なテストの説明、同じ内容の重複説明は主解析部分から除く。

詳細な開発経緯については、既存仕様書またはAppendixに残す。

Notebookを論文そのもののように長文化する必要はないが、解析の物理的な意味と処理条件は理解できるようにする。

---

## 7. 設定の集約

Notebookの前方に解析設定を集約する。

### 7.1 基本設定

- 解析開始時刻
- 解析終了時刻
- データ保存先
- 既存キャッシュの使用
- データダウンロードの可否
- 解析結果の上書き設定

### 7.2 解析設定

- CWT設定
- SVD品質条件
- Spin-tone noise条件
- AW fitting条件
- βによる分散モデル選択条件
- DAW fitting時間窓
- 波数異方性の探索範囲
- DAW検出条件
- Spectral fitting条件
- Bootstrap条件

### 7.3 描画設定

- 標準図の表示・保存
- 詳細診断図の表示・保存
- 詳細診断対象時刻
- 詳細診断対象時間窓
- 図の形式
- DPI
- フォント設定

同一パラメータを複数のセルで独立に定義しない。

既存コードが共通設定辞書やdataclassを使用している場合は、それを利用してよい。

設定変更によって既存キャッシュとの互換性が失われないように注意する。

---

# Part II. 保存ディレクトリおよび図の整理

## 8. 保存ディレクトリの簡略化

現在の保存先には、解析手法名、設定名、時間窓長、検証方法などを表す多数のディレクトリが存在する。

これらの深い階層を廃止する。

基本的には解析期間を表すディレクトリの直下に、以下のディレクトリを配置する。

```text
case_study/
└── E_B_ratio_Arase/
    └── 2022-09-01_060000-060500/
        ├── analysis_config.json
        ├── data/
        ├── wavelet/
        ├── figures/
        └── window_diagnostics/
```

解析期間が日付境界をまたぐ場合には、開始・終了日時の両方を明確に含むディレクトリ名とする。

### 8.1 data

以下に相当する解析結果を保存する。

```text
data/
├── plasma_parameters.nc
├── alfven_fit.nc
├── spin_noise.nc
├── daw_summary.nc
├── spectral_fit.nc
├── statistics.nc
└── statistics.csv
```

実際のDataset構成に応じてファイルを統合してよい。

同一内容のDatasetを不必要に複数のファイルへ保存しない。

### 8.2 wavelet

既存のCWT、XWT、SVD関連のキャッシュを保存する。

```text
wavelet/
├── Arase_cwt_xwt_seg0.nc
└── ...
```

現在保存されているCWTキャッシュは可能な限り再利用する。

保存先を変更したことのみを理由として、CWTを再計算しない。

既存ディレクトリからのキャッシュ読み込みに対応し、キャッシュの設定および解析期間が現在の解析と一致していることを確認する。

既存のキャッシュや解析結果を無断で削除しない。

### 8.3 figures

解析期間全体を対象とする標準図を保存する。

```text
figures/
├── 01_observation_context.png
├── 02_plasma_parameters.png
├── 03_velocity.png
├── 04_wavelet_spectrogram.png
├── 05_svd_quality.png
├── 06_spin_noise.png
├── 07_alfven_speed.png
├── 08_daw_detection.png
└── 09_spectral_fit.png
```

図の内容に応じてファイル名や番号を調整してよい。

### 8.4 window_diagnostics

指定時刻または指定時間窓の詳細診断図を保存する。

```text
window_diagnostics/
├── daw_20220901T060000.png
├── spectral_20220901T060000.png
└── ...
```

時間窓長や解析手法名をさらにディレクトリ階層として追加しない。

解析設定は `analysis_config.json`、NetCDF attributes、必要に応じてファイル名で管理する。

異なる設定で再解析した場合に既存結果を意図せず上書きしないよう、明示的な上書き設定またはrun identifierを用意する。

設定管理のために再び深い階層を導入しない。

---

## 9. 図の分類

図を以下の3種類に区別する。

| 分類 | 内容 | 既定の動作 |
|---|---|---|
| Overview figures | 解析期間全体の物理量・解析結果 | 作成 |
| Detailed diagnostics | 指定時刻・指定時間窓の詳細 | 必要に応じて作成 |
| Development diagnostics | 旧手法との比較・閾値感度評価 | Appendixへ退避 |

詳細診断図については、以下のような出力モードを設定できるようにする。

```python
WINDOW_DIAGNOSTIC_MODE = "selected"
```

選択肢：

```text
none
selected
detected
all
```

- `none`：詳細診断図を作成しない。
- `selected`：指定した時刻・時間窓のみ作成する。
- `detected`：DAW検出が成立した時間窓について作成する。
- `all`：すべての時間窓について作成する。

図を作成するかどうかによって、DAW検出結果、スペクトルfitting結果、Bootstrap結果が変化してはならない。

---

## 10. 標準図の整理

以下を標準図の基本構成とする。

### 10.1 Observation context

- 衛星位置
- L-shell
- MLAT
- MLT
- AE、AL、AU、Dst、SYM-Hなど利用可能な地磁気指数
- 背景磁場の概要

地磁気指数が利用できない場合には、他の解析を停止させない。

### 10.2 Plasma parameters

- 背景磁場強度
- 電子数密度
- イオン温度
- 電子温度
- 温度比
- イオンβ
- 電子β
- 全β
- イオンLarmor radius
- 電子Larmor radius
- 電子慣性長
- Alfvén速度

関連する物理量を適切にグループ化する。

### 10.3 Velocity

最終的な解析で使用する速度を中心に表示する。

- イオンbulk velocity
- 衛星速度
- 相対流速
- FAC成分
- 垂直方向の相対流速
- SVD座標系への射影流速

GSE、J2000、DSI、FACそれぞれに対する冗長な比較図は、必要に応じて詳細診断またはAppendixへ移動する。

### 10.4 Wavelet spectrogram

主に以下を表示する。

- Electric field PSD：Ex′
- Magnetic field PSD：By′
- Poynting flux density：Ex′By′成分
- E/B ratio
- Coherence squared
- Phase difference

必要に応じて電子・イオン特性スケール、spin frequency、COIを表示する。

### 10.5 SVD quality

- 推定垂直波数方位
- 磁場異方性
- 電場復元品質
- 電場ノイズ増幅率
- SVD有効mask
- その他必要な幾何学的条件

### 10.6 Spin-tone noise

- Spin-tone noiseの判定量
- Power-law fittingの品質
- Passed、Failed、Undefinedの時系列
- 指定時刻における電場PSDとpower-law fitting

### 10.7 Alfvén speed

- 観測Alfvén速度
- E/B比から求めたAlfvén速度
- AW fitting log RMSE
- 使用bin数
- 分散モデル
- 各モデルに対応するAW fitting範囲

### 10.8 DAW detection

- βによるモデル分類
- 波数異方性
- DAW log RMSE
- Ideal AWからの改善量
- Kinetic match fraction
- Nominal time coverage
- 波数異方性の上限到達flag
- 最終検出結果
- 必要な理論適用性診断量

### 10.9 Spectral fitting

- 電場・磁場・Poynting fluxの基準振幅
- 各スペクトル指数
- Bootstrap誤差
- Fitting使用bin数
- Fitting波数範囲
- E/B残差制限の有無による違い

すべての量を一枚の過密な図に詰め込む必要はない。

読みやすさを優先して複数の標準図へ分割してよい。

---

## 11. 数式および図中の表記

### 11.1 基本方針

数式中における物理量を表す変数は斜体とする。

変数または座標成分を表す添字も斜体とする。

一方、物理量の種類、名称、状態、略語を表す識別用添字は立体とする。

例えば、

- E、B、S、k、v、x、y：物理変数として斜体
- x′、y′：座標成分として斜体
- Alfvén速度のA：名称を表すため立体
- スペクトル指数のE、B、S：物理量の種類を識別するため立体
- ion、electron、obs、fit、sys、sc、Taylor等：立体

とする。

### 11.2 統一する表記

| 物理量 | LaTeX表記 |
|---|---|
| SVD電場 | `E_{x'}` |
| SVD磁場 | `B_{y'}` |
| 背景磁場強度 | `B_0` |
| Alfvén速度 | `v_{\mathrm{A}}` |
| 観測Alfvén速度 | `v_{\mathrm{A}}^{\mathrm{obs}}` |
| 推定Alfvén速度 | `v_{\mathrm{A}}^{\mathrm{fit}}` |
| 相対流速 | `V_{\mathrm{sys},x'}` |
| イオン熱速度 | `v_{\mathrm{th},\mathrm{i}}` |
| 電子熱速度 | `v_{\mathrm{th},\mathrm{e}}` |
| イオンLarmor radius | `\rho_{\mathrm{i}}` |
| 電子Larmor radius | `\rho_{\mathrm{e}}` |
| 電子慣性長 | `d_{\mathrm{e}}` |
| イオンβ | `\beta_{\mathrm{i}}` |
| 電子β | `\beta_{\mathrm{e}}` |
| 観測周波数 | `f_{\mathrm{sc}}` |
| Taylor波数 | `\lvert k_{x',\mathrm{T}}\rvert` |
| 補正後波数 | `\lvert k_{x'}\rvert` |
| 電場スペクトル指数 | `\kappa_{\mathrm{E}}` |
| 磁場スペクトル指数 | `\kappa_{\mathrm{B}}` |
| Poynting fluxスペクトル指数 | `\kappa_{\mathrm{S}}` |
| 電場基準振幅 | `X_{0,\mathrm{E}}` |
| 磁場基準振幅 | `X_{0,\mathrm{B}}` |
| Poynting flux基準振幅 | `X_{0,\mathrm{S}}` |
| 磁場異方性 | `A_{\mathrm{B}}` |
| 電場復元品質 | `Q_{\mathrm{B}}` |
| 電場ノイズ増幅率 | `G_{\mathrm{E}}^2` |
| 電子運動論的応答 | `\xi_{\mathrm{e}}` |
| Poynting flux | `S_\parallel^{x'y'}` |

### 11.3 波数異方性

波数異方性の定義を以下の表記に統一する。

$$
\epsilon
=
\frac{|k_\parallel|}{|k_{x'}|}
$$

今回の2D SVDでは、x′軸を背景磁場に垂直な推定波数方位軸としている。

したがって、現在のモデルにおいては、

$$
k_\perp=|k_{x'}|
$$

である。

一般的な理論式の説明ではk_perpを使用してよいが、今回の観測解析で使用する波数の表記は原則として|k_x′|とする。

これに伴う数値計算上の変更は行わない。

### 11.4 規格化波数の略記を使用しない

Notebookの説明、数式、図中の軸ラベルでは、規格化波数をx、y、z、qなどの新たな変数で置き換えない。

以下を直接使用する。

$$
|k_{x'}|\rho_{\mathrm{i}}
$$

$$
|k_{x'}|d_{\mathrm{e}}
$$

$$
|k_{x'}|\rho_{\mathrm{e}}
$$

IAW系の特性スケールを表す場合には、必要に応じて、

$$
|k_{x'}|\max(\rho_{\mathrm{i}},d_{\mathrm{e}})
$$

と明記する。

例えば、現在の図中に存在する以下のような表記は変更する。

```text
Model wave number (x for KAW, z for IAW)
```

物理的意味を理解するために別の説明を参照しなければならない軸ラベルは使用しない。

ただし、Python内部の `corrected_x`、`corrected_y`、`corrected_z` などの既存変数名は、互換性維持のためにそのまま使用してよい。

### 11.5 単位

単位は立体とする。

例：

```latex
\mathrm{km\,s^{-1}}
\mathrm{nT}
\mathrm{Hz}
\mathrm{W\,m^{-2}\,Hz^{-1}}
```

電場PSDと磁場PSDの比からE/B比を求める際には、既存の単位変換を維持する。

電場PSDが(mV/m)²/Hz、磁場PSDがnT²/Hzの場合、平方根比に10³を乗じることでkm/sになる。

### 11.6 Matplotlib

共通のstyle設定を用意する。

- 基本フォントサイズ：15 pt以上
- 軸ラベル：15 pt以上
- 目盛：15 pt以上
- 凡例：15 pt以上
- カラーバー：15 pt以上
- 数式の字体を統一
- UTC表示を統一
- 物理量ごとの色を統一
- 図のサイズとパネル数を適切に設定
- 凡例やタイトルの重なりを避ける
- 保存時の文字切れを避ける

Mathtextまたは既存のLaTeX描画環境を使用し、外部LaTeXへの新たな必須依存は導入しない。

単にフォントサイズを大きくするだけでなく、図全体の視認性を確認すること。

---

# Part III. 現行DAW検出との接続

## 12. DAW検出仕様の維持

既存のDAW検出仕様は変更しない。

特に以下を維持する。

- 磁場変動による2D SVD
- SVD座標系におけるEx′–By′
- 既存のSVD品質条件
- 磁場PSDノイズフロア
- Coherence条件
- Spin-tone noise判定
- 各timestepのβによる分散モデル選択
- 各timestepのAW fitting
- 60秒窓で共通の波数異方性
- 既存の加算型Doppler補正
- 既存の初期候補集合と最終評価集合
- High-beta KAWの理論適用範囲
- 既存の5種類のDAW検出条件

### 12.1 分散モデル

| モデル | 条件 |
|---|---|
| Low-beta KAW | β < 0.5、β_e ≥ m_e/m_i |
| High-beta KAW | β ≥ 0.5、β_e ≥ m_e/m_i |
| FLR-affected IAW | β < 0.5、β_e < m_e/m_i |
| Unsupported regime | β ≥ 0.5、β_e < m_e/m_i |

分散モデルは各CWT timestepで選択する。

複数の分散モデルが60秒窓内に混在しても、共通のεを使用する。

### 12.2 検出条件

| 評価量 | 採用条件 |
|---|---|
| DAW log RMSE | ≤ 0.5 dex |
| Improvement over Ideal AW | ≥ 0.03 dex |
| Kinetic match fraction | ≥ 0.3 |
| Nominal time coverage | ≥ 0.3 |
| Epsilon upper-bound flag | False |

Kinetic match fractionにはE/B比残差0.3 dexの条件を使用する。

ξ_e、ω/Ω_i、Poynting flux等による新たな棄却条件は導入しない。

今回追加するspectral fittingおよびBootstrapの結果をDAW検出条件へ組み込まない。

---

## 13. Spectral fittingへのデータ受け渡し

現在のDAW解析では、各時間窓についてDoppler補正後波数、残差、候補maskなどが計算されている。

これらをspectral fittingへ直接利用する。

必要なデータは以下とする。

- 時刻
- 観測周波数
- CWT sampling interval
- DAW検出結果
- ε_fit
- 各時刻の分散モデル
- 初期候補mask
- 最終評価mask
- Doppler補正後の物理波数
- Doppler補正後のイオンLarmor radius規格化波数
- Doppler補正後の電子慣性長規格化波数
- Doppler補正後の電子Larmor radius規格化波数
- 観測E/B比
- 理論E/B比
- E/B比の対数残差
- Ex′のPSD
- By′のPSD
- Ex′By′成分のPoynting flux density
- Phase difference
- 背景磁場強度
- MLAT等の伝搬方向分類に必要な情報

既存Datasetの変数名を確認し、再利用する。

以下は既存の主要な変数名の例である。

```text
candidate
used
corrected_x
corrected_y
corrected_z
k_perp_fit
k_perp_rho_e
log_residual
regime_at_time
high_beta_outside_domain
PSD_Ex_prime
PSD_By_prime
Spara_Ex_prime_By_prime
```

実際の変数名やdimensionに合わせて実装する。

### 13.1 描画処理からの独立

現状、DAWの詳細な時間・周波数配列の保持が、指定窓や診断図作成の有無に依存している場合がある。

これを修正し、詳細診断図を作成しない場合でも、すべてのDAW検出窓についてspectral fittingを実行できるようにする。

### 13.2 メモリ管理

長期間のbatch処理への移行を考慮し、すべての時間窓の詳細な時間・周波数配列をメモリに保持する構造は避ける。

原則として、

1. 一つの時間窓のDAW fitting
2. DAW検出判定
3. Spectral fitting
4. Bootstrap
5. 統計量の保存
6. 不要となった詳細配列の解放

という処理を行う。

指定窓の詳細配列のみ必要に応じて保持する。

既存CWTやDoppler補正結果を不要に再計算しない。

---

# Part IV. Kinetic-scale Spectral Fitting

## 14. 基本方針

DAWとして検出された時間窓について、電場、磁場およびPoynting fluxのスペクトル特性を評価する。

対象はSVD座標系における以下の成分とする。

$$
P_{\mathrm{E}}
=
P_{E_{x'}}
$$

$$
P_{\mathrm{B}}
=
P_{B_{y'}}
$$

$$
S_\parallel^{x'y'}
=
\frac{1}{\mu_0}
\operatorname{Re}
\left(C_{E_{x'}B_{y'}}\right)
$$

固定FACのEx–Byに戻さない。

FittingはDoppler補正後の波数を使用する。

---

## 15. Spectral fittingの時間窓

初期実装では、DAW検出と同じ60秒窓を使用する。

```python
DAW_WINDOW_DURATION_SEC = 60.0
DAW_WINDOW_STEP_SEC = 60.0
```

今回のNotebookでは、DAW検出窓をそのままspectral fittingの時間窓とする。

将来的な統計解析では、最適な窓長およびstepを別途検討する予定である。

そのため、60秒という数値をspectral fitting関数内に直接埋め込まない。

各時間窓の開始時刻、終了時刻、公称窓長、実際の有効時間を入力として扱う。

今回、DAW検出窓とは独立した別のspectral fitting時間窓を新たに導入する必要はない。

---

## 16. Spectral fittingの波数範囲

### 16.1 下限

スペクトルfittingの下限は、対応する特性スケールの3以上とする。

DAW検出時のKinetic match fractionの条件とは独立に扱う。

| モデル | Spectral fittingの下限 |
|---|---|
| Low-beta KAW | イオンLarmor radius規格化波数 ≥ 3 |
| High-beta KAW | イオンLarmor radius規格化波数 ≥ 3 |
| FLR-affected IAW：rho_i ≥ d_e | イオンLarmor radius規格化波数 ≥ 3 |
| FLR-affected IAW：rho_i < d_e | 電子慣性長規格化波数 ≥ 3 |

KAWについては、

$$
|k_{x'}|\rho_{\mathrm{i}}\geq3
$$

とする。

IAWについては、

$$
|k_{x'}|\max(\rho_{\mathrm{i}},d_{\mathrm{e}})
\geq3
$$

とする。

IAW系における特性スケールの選択は各時刻のプラズマパラメータに従う。

### 16.2 上限

全モデルについて、

$$
|k_{x'}|\rho_{\mathrm{e}}\leq1
$$

を使用する。

下限・上限ともにDoppler補正後波数によって評価する。

### 16.3 波数範囲の保存

各fittingについて以下を保存する。

- 実際に使用した最小波数
- 実際に使用した最大波数
- 対数波数幅
- 使用bin数
- 異なる有効波数点の数
- 有効時刻数
- 有効時間
- 有効時間被覆率

例えばイオンLarmor radius規格化波数の対数幅は、

$$
\log_{10}
\left[
\frac{
\max(|k_{x'}|\rho_{\mathrm{i}})
}{
\min(|k_{x'}|\rho_{\mathrm{i}})
}
\right]
$$

とする。

現段階では対数波数幅による新たな棄却閾値は設けない。

ただし、回帰計算が数学的に成立するための波数分散は必要である。

---

## 17. E/B比残差によるbin選択

### 17.1 背景

DAW検出が成立した時間窓においても、すべての時間・周波数binがDAWであるとは限らない。

特に高周波・高波数側で、観測E/B比が理論E/B比から外れる場合がある。

これらのbinを含めてスペクトルfittingを行うと、DAW以外の擾乱やノイズによってスペクトル指数が変化する可能性がある。

一方で、E/B比残差による制限は、電場PSDと磁場PSDの関係を事前に制限するため、選択バイアスを生じさせる可能性がある。

そのため、以下の2種類のスペクトルfittingを行う。

### 17.2 all_valid

DAWの最終評価集合のうち、第16節の波数範囲を満たすbinを使用する。

E/B比残差による追加制限を行わない。

```text
all_valid
```

### 17.3 eb_matched

`all_valid`のうち、Doppler補正後の理論E/B比との対数残差が0.3 dex以下のbinのみを使用する。

$$
r(t,f)
=
\log_{10}
\left[
\frac{
R_{\mathrm{EB}}^{\mathrm{obs}}(t,f)
}{
R_{\mathrm{EB}}^{\mathrm{th}}(t,f)
}
\right]
$$

$$
|r(t,f)|\leq0.3
$$

```text
eb_matched
```

### 17.4 比較

両方の結果について、電場・磁場・Poynting fluxの基準振幅およびスペクトル指数を保存する。

さらに、以下を保存する。

- Residual selectionの通過率
- 各selectionの使用bin数
- 各selectionの波数範囲
- 各selectionの時間被覆率
- スペクトル指数の差
- 対数基準振幅の差

例えば電場スペクトル指数の差は、

$$
\Delta\kappa_{\mathrm{E}}
=
\kappa_{\mathrm{E}}^{\mathrm{matched}}
-
\kappa_{\mathrm{E}}^{\mathrm{all}}
$$

とする。

`eb_matched`をDAW固有のスペクトル特性を評価するための主候補とし、`all_valid`を選択バイアスの評価に使用できる構成とする。

ただし、どちらを最終的な統計解析の主結果とするかは今回確定しない。

### 17.5 注意事項

大波数KAW領域では、

$$
\frac{E_{x'}}{B_{y'}}
\propto
|k_{x'}|\rho_{\mathrm{i}}
$$

となる。

そのため、

$$
\frac{P_{\mathrm{E}}}{P_{\mathrm{B}}}
\propto
(|k_{x'}|\rho_{\mathrm{i}})^2
$$

であり、両PSDがpower lawに従う場合には、

$$
\kappa_{\mathrm{B}}-\kappa_{\mathrm{E}}
\simeq2
$$

となる。

E/B比によるbin選択後にこの関係が現れたとしても、完全に独立した理論検証とはみなせない。

また、Residual selectionによって高波数側のデータが失われた場合、スペクトル指数の違いにはfitting波数範囲の違いも寄与する。

診断図および出力Datasetからこれらを評価できるようにする。

Residual selectionの結果をDAW検出結果へfeedbackしない。

---

## 18. KAWとIAWが混在する時間窓

### 18.1 基本方針

各時刻に選択された分散モデルと、スペクトルfittingに使用する規格化波数を独立に扱う。

時間窓内でKAWとIAWが混在しても、元のDAW fittingで推定された共通εを使用する。

モデルごとのεの再最適化は行わない。

### 18.2 データ集合

以下の3種類のデータ集合を用意する。

```text
kaw
iaw
daw_all
```

- `kaw`：Low-beta KAWおよびHigh-beta KAWに属するbin
- `iaw`：FLR-affected IAWに属するbin
- `daw_all`：上記の和集合

High/Low-beta KAWは、共通のイオンLarmor radius規格化波数の下限3以上を使用するため、統合してスペクトルfittingを行ってよい。

元のHigh/Low-beta分類は診断情報として保持する。

`daw_all`は主に混在窓の比較・診断用とする。

KAWとIAWの両方が含まれる窓全体でDAW検出が成立した場合でも、KAWとIAWが個別に検出されたことを意味しない。

### 18.3 規格化波数

各データ集合について以下の2種類の規格化波数に対するfittingを行う。

イオンLarmor radius基準：

$$
|k_{x'}|\rho_{\mathrm{i}}
$$

電子慣性長基準：

$$
|k_{x'}|d_{\mathrm{e}}
$$

両者の関係は、

$$
|k_{x'}|\rho_{\mathrm{i}}
=
|k_{x'}|d_{\mathrm{e}}
\frac{\rho_{\mathrm{i}}}{d_{\mathrm{e}}}
$$

である。

同一時刻であれば単なる横軸の定数倍であるが、時間窓内でρ_i/d_eが変化する場合は、全binをまとめたfittingによって得られるスペクトル指数も変化し得る。

そのため両方の結果を保存する。

### 18.4 同一bin集合の使用

二つの規格化波数で結果を比較する際には、元のbin選択を変更しない。

例えば、KAWのスペクトルfitting用として、

$$
|k_{x'}|\rho_{\mathrm{i}}\geq3
$$

によって選択したbinは、電子慣性長基準でfittingする際にも同じbinを使用する。

電子慣性長で規格化したという理由で、

$$
|k_{x'}|d_{\mathrm{e}}\geq3
$$

を追加要求しない。

IAWについても同様である。

こうすることで、規格化方法による違いとデータ選択による違いを区別する。

波数空間PSD変換に必要なJacobianが無効な場合などは、該当するspectrum typeに固有の追加maskとして扱う。

---

## 19. Poynting fluxの処理

### 19.1 使用成分

以下の成分を使用する。

$$
S_\parallel^{x'y'}
=
\frac{1}{\mu_0}
\operatorname{Re}
\left(C_{E_{x'}B_{y'}}\right)
$$

既存の `Spara_Ex_prime_By_prime` を使用する。

今回、全平行Poynting fluxへの変更は行わない。

### 19.2 背景磁場規格化

従来の第2版Notebookの仕様に従い、背景磁場強度による規格化を行う。

$$
P_{\mathrm{S}}
=
\frac{|S_\parallel^{x'y'}|}{B_0}
$$

B_0は各timestepの背景磁場強度とする。

60秒窓内の平均値で一括規格化しない。

元の符号付きPoynting flux densityは保持する。

Power-law fittingの入力として絶対値化する。

Poynting fluxの符号は、伝搬方向の判定および診断に利用できるようにする。

### 19.3 単位

第2版NotebookにおけるB_0の単位、Poynting fluxの単位およびX0の定義を確認する。

B_0をTまたはnTで扱う場合の換算係数を明示する。

既存の統計結果との比較が可能になるように単位を管理する。

Poynting flux densityはauto-PSDではなく、電場・磁場のcross-spectrumから得たcospectral flux densityである。

Notebook内では必要に応じてこの区別を明記する。

---

## 20. 伝搬方向による分類

従来の第2版Notebookで使用していた伝搬方向分類を継承する。

基本的には以下の区分を使用する。

```text
all
northward
southward
standing
```

具体的な位相差条件、Poynting fluxの符号の扱い、および閾値については、第2版Notebookの実装を確認すること。

これらを今回の開発で無断変更しない。

座標系は今回のSVD座標系に対応させる。

- Ex′–By′の位相差
- Ex′By′成分のPoynting flux
- FAC座標系における磁力線方向の符号

を整合的に扱う。

Northward/Southwardと、地球向き・電離圏向きの分類が必ずしも同じではないことに注意する。

必要な場合にのみ、MLATおよびFACの向きを考慮した伝搬方向の分類を追加する。

新しい物理的定義を導入する必要がある場合は、既存実装との差を明示する。

伝搬方向の分類はspectral fittingのデータ選択として使用し、DAW検出条件には追加しない。

---

# Part V. PSDの定義と波数空間への変換

## 21. 二種類のスペクトル

以下の2種類のスペクトルを評価可能とする。

```text
frequency_psd
wavenumber_psd
```

### 21.1 Frequency PSD

既存の周波数PSDの値を変更せず、横軸のみDoppler補正後の規格化波数へ置き換える。

例えば、

$$
P_{\mathrm{E},f}
\quad\mathrm{vs.}\quad
|k_{x'}|\rho_{\mathrm{i}}
$$

とする。

PSDの単位は周波数PSDのままとする。

- 電場：(mV/m)²/Hz
- 磁場：nT²/Hz
- Poynting flux：既存のB_0規格化後の単位

従来の解析との比較には、この結果を使用する。

厳密には波数空間におけるスペクトル密度ではなく、観測周波数PSDを推定波数に対して評価したものである。

### 21.2 Wavenumber PSD

観測周波数と推定波数の変換におけるJacobianを考慮する。

イオンLarmor radius規格化の場合、

$$
P_{\mathrm{E},|k_{x'}|\rho_{\mathrm{i}}}
=
P_{\mathrm{E},f}
\left|
\frac{
df_{\mathrm{sc}}
}{
d(|k_{x'}|\rho_{\mathrm{i}})
}
\right|
$$

とする。

電子慣性長規格化の場合、

$$
P_{\mathrm{E},|k_{x'}|d_{\mathrm{e}}}
=
P_{\mathrm{E},f}
\left|
\frac{
df_{\mathrm{sc}}
}{
d(|k_{x'}|d_{\mathrm{e}})
}
\right|
$$

とする。

磁場についても同様である。

Poynting fluxについては、

$$
\frac{|S_{\parallel,f}^{x'y'}|}{B_0}
\left|
\frac{
df_{\mathrm{sc}}
}{
d(|k_{x'}|\rho_{\mathrm{i}})
}
\right|
$$

または電子慣性長規格化に対応するJacobianを用いる。

規格化波数は無次元であるため、変換後のスペクトルには元のHz^-1をそのまま付けない。

単位規格化波数あたりのスペクトルであることをmetadataに明示する。

### 21.3 物理的な位置付け

今回の波数空間PSDは、単一衛星観測および採用した分散モデルに基づく推定値である。

独立に観測された真の多次元波数スペクトルではない。

この点をNotebook内に明記する。

---

## 22. Jacobianの計算方法

### 22.1 周波数依存の射影流速

今回の2D SVDでは、

$$
|V_{\mathrm{sys},x'}(t,f)|
$$

が周波数依存量である。

そのため、各周波数binにおける射影流速を定数とみなして分散式を解析的に微分するだけでは、実際の周波数–波数写像のJacobianを評価できない。

初期実装では、Doppler補正後の波数配列から数値的にJacobianを計算する。

### 22.2 数値微分

各timestepの周波数方向に対して、隣接する有効な波数binから以下を評価する。

$$
J_{\rho_{\mathrm{i}}}
=
\left|
\frac{
df_{\mathrm{sc}}
}{
d(|k_{x'}|\rho_{\mathrm{i}})
}
\right|
$$

$$
J_{d_{\mathrm{e}}}
=
\left|
\frac{
df_{\mathrm{sc}}
}{
d(|k_{x'}|d_{\mathrm{e}})
}
\right|
$$

内部点では適切な中心差分または非等間隔格子用の数値微分を使用する。

端点の片側差分については、使用する場合にその定義を明示する。

CWTの周波数軸が対数間隔であることを考慮する。

### 22.3 微分に使用するデータ

JacobianはE/B比残差によるbin選択前に計算する。

`eb_matched`によって除外された周波数binを飛び越えて差分を計算しない。

元の周波数軸上で隣接する有効な波数点を使用する。

欠損データやHigh-beta KAWの理論適用範囲外をまたいで数値微分しない。

### 22.4 非単調な波数配列

周波数依存のSVD射影流速により、Doppler補正後波数が観測周波数に対して非単調になる場合がある。

単一の一対一写像として扱えない領域を、絶対値付きJacobianだけで無条件に変換しない。

初期実装では、連続した単調増加部分に限定してJacobianを評価する。

波数の折り返し、重複、差分が数値精度に対して過度に小さい場合などは、変換不能として扱う。

非単調な複数の枝を加算して完全な波数スペクトルを再構成する処理は今回導入しない。

### 22.5 無効なJacobian

以下の場合には波数空間PSDをNaNとする。

- 必要な隣接binが存在しない。
- 波数が無効である。
- 波数の差分が0または数値的に不安定である。
- 局所的に波数写像が非単調である。
- Jacobianが有限かつ正ではない。
- 理論適用範囲外である。

数値安定性のための許容誤差を設定する場合には、その定義を明示する。

大きなJacobianを任意の値でclipして見かけ上のスペクトルを整形しない。

### 22.6 診断量

以下を保存する。

- Jacobianの有効bin割合
- Jacobianの中央値
- Jacobianのpercentile
- 非単調領域の割合
- 数値的に不安定な領域の割合
- 波数空間PSDに使用できたbin数
- 波数空間PSDに使用できた時間被覆率

Jacobianが無効であっても、元のfrequency PSDによるfitting結果は保持する。

DAW検出結果は変更しない。

---

## 23. PSD変換の数値検証

少なくとも以下を確認する。

### 23.1 Taylor極限

射影流速が一定であり、

$$
f_{\mathrm{sc}}\propto|k_{x'}|
$$

となる場合、Jacobianは定数となる。

同一bin集合を使用する限り、frequency PSDとwavenumber PSDのスペクトル指数は一致する。

### 23.2 KAW固有周波数支配の極限

$$
f_{\mathrm{sc}}\propto|k_{x'}|^2
$$

を仮定する。

観測周波数PSDが、

$$
P_f\propto f_{\mathrm{sc}}^{-p}
$$

である場合、横軸のみを波数へ変換したスペクトルは、

$$
P_f\propto|k_{x'}|^{-2p}
$$

となる。

Jacobian補正後は、

$$
P_k\propto|k_{x'}|^{-(2p-1)}
$$

となる。

したがって両者のスペクトル指数が1異なることを確認する。

### 23.3 積分値

単調かつ連続した波数写像において、

$$
\int P_f\,df_{\mathrm{sc}}
\simeq
\int P_k\,d|k_{x'}|
$$

に対応する積分値が数値積分の精度内で保存されることを確認する。

規格化波数を使用する場合も同様に検証する。

### 23.4 同一集合での比較

Jacobian補正前後のスペクトル指数を比較する場合、Jacobianが有効である共通bin集合上でのfrequency PSD fittingも診断的に計算できるようにする。

これにより、

- Jacobianそのものによる変化
- Jacobian無効binの除外による変化

を区別できるようにする。

---

# Part VI. Power-law Fitting

## 24. Fittingモデル

### 24.1 イオンLarmor radius規格化

電場：

$$
P_{\mathrm{E}}
=
X_{0,\mathrm{E}}
\left(
|k_{x'}|\rho_{\mathrm{i}}
\right)^{-\kappa_{\mathrm{E}}}
$$

磁場：

$$
P_{\mathrm{B}}
=
X_{0,\mathrm{B}}
\left(
|k_{x'}|\rho_{\mathrm{i}}
\right)^{-\kappa_{\mathrm{B}}}
$$

Poynting flux：

$$
\frac{|S_\parallel^{x'y'}|}{B_0}
=
X_{0,\mathrm{S}}
\left(
|k_{x'}|\rho_{\mathrm{i}}
\right)^{-\kappa_{\mathrm{S}}}
$$

### 24.2 電子慣性長規格化

電場：

$$
P_{\mathrm{E}}
=
X_{0,\mathrm{E}}
\left(
|k_{x'}|d_{\mathrm{e}}
\right)^{-\kappa_{\mathrm{E}}}
$$

磁場およびPoynting fluxについても同様とする。

それぞれの規格化方法に対応する基準振幅とスペクトル指数を保存する。

### 24.3 Wavenumber PSD

Jacobian補正後のスペクトルについても同じpower-law形式を使用する。

ただし、frequency PSDの場合とは物理量の定義および単位が異なるため、別のspectrum typeとして保存する。

---

## 25. Fitting方法

第2版Notebookと同様に、対数空間の線形最小二乗法を使用する。

例えば電場について、

$$
\log_{10}P_{\mathrm{E}}
=
\log_{10}X_{0,\mathrm{E}}
-
\kappa_{\mathrm{E}}
\log_{10}
\left(
|k_{x'}|\rho_{\mathrm{i}}
\right)
$$

とする。

主たるfittingは、対数波数binに集約した代表点ではなく、元の有効な時間・周波数binに対して行う。

等bin重みの回帰を使用する。

対数波数binごとの中央値、percentile、代表スペクトルは可視化および診断用として計算してよい。

これらを使用したfittingへ無断で変更しない。

### 25.1 最低bin数

従来の第2版Notebookの条件に従い、初期設定として30 binを使用する。

```python
SPECTRAL_MIN_BINS = 30
```

以下の場合はfitting不能とする。

- 有効bin数が30未満
- PSDが有限かつ正でない
- 規格化波数が有限かつ正でない
- 対数波数の分散が0または数値的に不十分
- 回帰計算が正常に成立しない

Fitting不能な場合には、推定量をNaNとし、理由および使用可能だったデータ数を保存する。

DAW検出結果は変更しない。

### 25.2 共通maskと成分別mask

波数範囲、E/B残差制限、分散モデル、伝搬方向に関する基本maskは、電場・磁場・Poynting fluxで共通とする。

その後、各物理量に固有の有限値・正値条件を適用する。

例えばPoynting fluxが0となるbinはPoynting fluxの対数fittingに使用できないが、その理由だけで電場・磁場PSDを除外しない。

各成分の実際の使用bin数を保存する。

---

## 26. 基準振幅X0

基準振幅X0は、従来と同様に規格化波数1におけるfittingモデルの値として定義する。

Fitting下限が3以上であるため、X0は実際のfitting範囲外への外挿値となる場合がある。

この点を明記する。

規格化波数3における値は、例えば、

$$
P_{\mathrm{E}}(3)
=
X_{0,\mathrm{E}}
3^{-\kappa_{\mathrm{E}}}
$$

から後で計算できる。

したがって、P(3)を独立した出力変数として保存しない。

X0とκの共分散を保存することにより、任意の規格化波数におけるモデル値の不確かさも後から評価できるようにする。

---

## 27. Fitting評価量

各spectral fittingについて以下を保存する。

- X0
- log10(X0)
- κ
- log RMSE
- Determination coefficient
- Formal error of log10(X0)
- Formal error of κ
- Formal covariance
- 使用bin数
- 有効時刻数
- 有効時間
- 有効時間被覆率
- 最小規格化波数
- 最大規格化波数
- 対数波数幅
- Fitting成功flag
- Fitting失敗理由

通常の最小二乗法のformal errorは、時間・周波数bin間の相関を考慮した誤差ではないことを明記する。

主たる統計的不確かさの評価には、後述するBlock Bootstrapも使用する。

---

# Part VII. Block Bootstrap

## 28. 基本方針

第2版Notebookと同様に、Bootstrapによるスペクトルfittingの誤差評価を行う。

CWTデータは時間方向・周波数方向に相関しているため、個々の時間・周波数binを独立にresamplingしない。

時間方向のBlock Bootstrapを使用する。

Bootstrapによる誤差評価はspectral fittingの診断量とし、DAW検出条件には組み込まない。

---

## 29. Bootstrap設定

初期設定は以下とする。

```python
SPECTRAL_BOOTSTRAP_ENABLED = True
SPECTRAL_BOOTSTRAP_N = 2000
SPECTRAL_BOOTSTRAP_BLOCK_SEC = 10.0
SPECTRAL_BOOTSTRAP_MIN_BLOCKS = 3
SPECTRAL_BOOTSTRAP_REFERENCE_BLOCKS = 6
SPECTRAL_BOOTSTRAP_SEED = 42
```

Random seedの値は設定可能とする。

窓長60秒の場合、10秒の非重複blockを最大6個設定する。

従来の最低6有効blockという条件は、現在の60秒窓では厳しすぎる可能性がある。

そのため、初期実装では3有効block以上でBootstrapを実行する。

3～5有効blockから得た誤差評価については、信頼性が限定的であることをflagとして保存する。

有効block数が3未満の場合にはBootstrap誤差をNaNとするが、通常のspectral fitting結果は保持する。

---

## 30. Bootstrap時に固定する量

BootstrapではDAW検出を再実行しない。

以下を固定する。

- DAW検出結果
- ε_fit
- 各時刻の分散モデル
- 各時刻のAlfvén速度
- 各binのDoppler補正後波数
- 理論E/B比
- E/B比の対数残差
- 観測品質mask
- Spectral fittingの候補mask
- E/B残差選択mask
- 伝搬方向分類
- Jacobian
- 背景磁場規格化後のPoynting flux

すなわち、DAW検出時に求めたεおよび波数を所与として、スペクトルfittingの不確かさのみを評価する。

Bootstrapの各試行でεを再最適化しない。

CWT、SVD、AW fitting、Doppler補正を繰り返し実行しない。

このBootstrap誤差には、εの推定誤差や観測プラズマパラメータの系統的不確かさは含まれない。

---

## 31. Block Bootstrapの実行方法

### 31.1 Blockの定義

時間窓の開始時刻を起点として、非重複の時間blockを定義する。

60秒窓、10秒blockの場合：

```text
Block 0: [0, 10) sec
Block 1: [10, 20) sec
Block 2: [20, 30) sec
Block 3: [30, 40) sec
Block 4: [40, 50) sec
Block 5: [50, 60) sec
```

各blockには該当する時刻の全周波数binを含める。

欠損区間を詰めて時刻を再配置しない。

### 31.2 Resampling

各Bootstrap試行において、元の時間blockを復元抽出する。

初期実装では公称時間窓に対応する全blockを抽出母集団とし、元のblock数と同じ数のblockを抽出する。

データが存在しないblockも時間窓内の欠損として維持する。

この抽出方式は、実装時にmetadataとして記録する。

各試行において、抽出されたblockのデータに対してpower-law fittingを行う。

有効bin数不足、波数分散不足等によってfittingが成立しない試行は無効とする。

### 31.3 共通resampling

同一時間窓について、可能な限り以下の組み合わせで共通のblock抽出系列を使用する。

- Electric field
- Magnetic field
- Poynting flux
- all_valid
- eb_matched
- Ion gyroradius normalization
- Electron inertial length normalization
- Frequency PSD
- Wavenumber PSD
- KAW
- IAW
- All DAW

成分やselectionによって各block内の有効bin数が異なることは許容する。

共通のblock抽出系列を使用することで、スペクトル指数間の差や共分散をpaired Bootstrapとして評価できるようにする。

### 31.4 有効block数

各fittingに対し、元データにおいて有効binを1個以上含む時間block数を保存する。

最低有効block数は3とする。

これはBootstrap誤差の計算可否を決める条件であり、DAW検出や通常のspectral fittingの棄却条件ではない。

---

## 32. Bootstrapの高速化

今回のpower-law fittingは対数空間の線形最小二乗である。

そのため、各Bootstrap試行で元の時間・周波数配列を復元する必要はない。

回帰の内部変数として、規格化波数の対数をu、PSDの対数をvとする。

各時間blockについて、以下の十分統計量を事前に計算する。

$$
N,\quad
\sum u,\quad
\sum v,\quad
\sum u^2,\quad
\sum uv
$$

必要に応じて、

$$
\sum v^2
$$

も計算する。

抽出されたblockの十分統計量を加算し、

$$
b
=
\frac{
N\sum uv-\sum u\sum v
}{
N\sum u^2-(\sum u)^2
}
$$

$$
a
=
\frac{
\sum v-b\sum u
}{
N
}
$$

から、

$$
\kappa=-b
$$

$$
\log_{10}X_0=a
$$

を求める。

数値安定性のため、共通の基準値を使用した中心化などを導入してよい。

回帰分母が0または数値的に不安定な試行は無効とする。

Bootstrapの抽出と回帰計算を可能な限りベクトル化する。

十分統計量を使用したBootstrap結果が、実際にblock内の配列を連結して通常の回帰を行った結果と一致することを単体テストで確認する。

---

## 33. Bootstrapの出力

各fittingについて以下を保存する。

```text
log10_X0_bootstrap_mean
log10_X0_bootstrap_std
log10_X0_bootstrap_p025
log10_X0_bootstrap_p16
log10_X0_bootstrap_p50
log10_X0_bootstrap_p84
log10_X0_bootstrap_p975

kappa_bootstrap_mean
kappa_bootstrap_std
kappa_bootstrap_p025
kappa_bootstrap_p16
kappa_bootstrap_p50
kappa_bootstrap_p84
kappa_bootstrap_p975

bootstrap_cov_log10_X0_kappa
bootstrap_corr_log10_X0_kappa

bootstrap_n_requested
bootstrap_n_valid
bootstrap_valid_fraction
bootstrap_n_blocks
bootstrap_block_sec
bootstrap_success
bootstrap_low_block_count
```

X0の分布については、対数空間を基本とする。

必要に応じて、X0に変換したpercentileも保存してよい。

元データに対するpoint estimateと、Bootstrap分布の中央値を区別する。

通常のfittingによって得られたX0およびκをBootstrap中央値で置き換えない。

Bootstrapの有効試行数が少ない場合には、その情報を保存する。

有効試行率に関する新たなDAW棄却条件は設けない。

### 33.1 基準振幅とスペクトル指数の共分散

Fitting範囲が規格化波数3以上であるため、X0は外挿値である。

従って、log10(X0)とκの共分散を保存することを重視する。

将来的なX0–κ相関の統計解析において、物理的な相関とfittingに由来する相関を区別するために利用する。

### 33.2 Electric/Magnetic/Poynting flux間の共分散

共通のBootstrap抽出系列を使用している場合には、対応する試行が両方とも有効であるものについて、成分間のスペクトル指数の共分散や差の分布を計算できる構成とする。

特に、

$$
\kappa_{\mathrm{B}}-\kappa_{\mathrm{E}}
$$

の不確かさを評価できるようにする。

また、`all_valid`と`eb_matched`の差についてもpaired Bootstrapを利用できる構造とする。

すべてのBootstrap試行の配列を統計解析用Datasetに恒常的に保存する必要はない。

必要な共分散および分布統計量を保存し、全試行配列は指定窓の診断用途に限定してよい。

---

## 34. Bootstrap block lengthの感度評価

初期設定は10秒とする。

ただし、60秒窓では有効block数が限られるため、10秒が最適であることは確定していない。

必要に応じて以下の比較を行えるようにする。

```text
5 sec
10 sec
15 sec
```

感度評価は標準解析で毎回実行する必要はない。

CWTの時間相関、平滑化幅、fitting対象の最低周波数とblock lengthの関係を考慮して評価する。

Bootstrap回数を増加させても、元データの独立情報量が増えるわけではない。

---

# Part VIII. Spectral Fittingの診断図

## 35. 指定時間窓のスペクトル図

指定された時間窓について、以下を表示する。

- Electric field PSD
- Magnetic field PSD
- B_0規格化Poynting flux
- Power-law fitting曲線
- X0
- κ
- Fitting log RMSE
- Bootstrap誤差
- Fitting波数範囲
- 使用bin数
- 有効block数

電場・磁場・Poynting fluxを区別して表示する。

### 35.1 規格化波数

以下の二種類の横軸を選択可能とする。

$$
|k_{x'}|\rho_{\mathrm{i}}
$$

$$
|k_{x'}|d_{\mathrm{e}}
$$

x、y、z、qなどの略記を軸ラベルに使用しない。

### 35.2 E/B残差制限の比較

以下を区別して表示する。

- all_validに属するbin
- eb_matchedに属するbin
- E/B比残差制限によって除外されたbin
- all_validのfitting曲線
- eb_matchedのfitting曲線

同一図に重ねることで比較できる構成としてよい。

ただし、色やmarkerが過度に複雑になる場合には図を分割する。

E/B比が高波数側で理論から逸脱している場合、その範囲とスペクトルfittingへの影響が確認できるようにする。

### 35.3 Frequency PSDとWavenumber PSD

両者の単位が異なることに注意する。

同一縦軸に無条件で重ねず、別パネルまたは別図として表示する。

### 35.4 代表スペクトル

必要に応じて、対数波数空間におけるbin中央値およびpercentileを表示する。

第2版Notebookの代表スペクトル表示を参考にしてよい。

代表点は可視化用であり、元の有効binに対するpower-law fittingと混同しない。

### 35.5 Bootstrap信頼区間

可能であれば、Bootstrap試行で得られたlog10(X0)とκの組を使用し、各波数におけるfitting曲線のpercentileを求める。

例えば16–84 percentileまたは2.5–97.5 percentileを陰影で表示する。

X0およびκの個別誤差を独立と仮定して信頼区間を描画しない。

信頼区間は、推定されたpower-law曲線のBootstrap不確かさであり、個々のPSD観測点のprediction intervalではない。

---

## 36. Jacobian診断図

指定時刻または指定時間窓について以下を確認できるようにする。

- 観測周波数と補正後波数の関係
- 波数写像の非単調領域
- Jacobian
- Jacobian有効mask
- Frequency PSD
- Wavenumber PSD
- Jacobian補正前後のスペクトル指数

標準解析で全時刻について作成する必要はない。

---

## 37. 解析期間全体のスペクトル診断図

各時間窓について以下を時系列として表示する。

- X0,E
- X0,B
- X0,S
- κ_E
- κ_B
- κ_S
- Bootstrap誤差
- Fitting使用bin数
- Fitting波数幅
- Residual selection通過率
- 有効block数
- DAW検出状態
- 分散モデルの分類

必要に応じて、all_validとeb_matchedの結果を比較する。

KAW、IAW、KAW/IAW混在窓についても区別できるようにする。

有効なDAW検出結果が存在するがspectral fittingが成立しない時間窓を、DAW非検出窓と同一視しない。

---

# Part IX. 出力Dataset

## 38. Datasetの基本構成

Spectral fitting結果はxarray Datasetとして保存する。

多数の組み合わせについて個別の変数名を作成するのではなく、dimensionおよびcoordinateを利用する。

推奨dimension：

| Dimension | Coordinate |
|---|---|
| window | 時間窓 |
| regime | kaw、iaw、daw_all |
| normalization | rho_i、d_e |
| selection | all_valid、eb_matched |
| spectrum_type | frequency_psd、wavenumber_psd |
| component | electric、magnetic、poynting |
| propagation | all、northward、southward、standing |

必要に応じて、既存Datasetの命名規則と整合する名称へ調整してよい。

例えば以下のようにアクセスできる構造とする。

```python
ds_spectral_fit["kappa"].sel(
    regime="kaw",
    normalization="rho_i",
    selection="eb_matched",
    spectrum_type="frequency_psd",
    component="magnetic",
    propagation="all",
)
```

同一内容を多数の独立した変数名として保存する方式は避ける。

計算対象とする組み合わせは設定可能にしてよい。

初期検証では本仕様の主要な組み合わせが実際に計算できることを確認する。

---

## 39. 保存する主要変数

### 39.1 Spectral fitting

```text
X0
log10_X0
kappa
log_rmse
r_squared

log10_X0_formal_error
kappa_formal_error
formal_cov_log10_X0_kappa

fit_success
fit_status
n_fit_bins
n_fit_times
fit_duration_sec
nominal_time_coverage

wave_number_min
wave_number_max
log_wave_number_span
```

### 39.2 Bootstrap

第33節のBootstrap統計量を保存する。

### 39.3 Selection diagnostics

- all_validの候補bin数
- eb_matchedの候補bin数
- E/B残差制限の通過率
- 共通波数範囲
- 各selectionの波数範囲
- 各selectionの時間被覆率
- 各selectionにおけるfitting成功状態

### 39.4 Wavenumber PSD diagnostics

- Jacobian有効割合
- Jacobian無効bin数
- Jacobianの分布統計量
- 非単調波数写像の割合
- 共通bin集合上でのfrequency PSDとwavenumber PSDの比較結果

### 39.5 Metadata

以下を保存する。

- 各変数の単位
- 各dimensionの定義
- X0の定義
- Power-law fittingの方法
- 波数選択条件
- PSD変換方法
- Poynting fluxの規格化方法
- E/B残差制限
- Bootstrap方法
- Bootstrap回数
- Block length
- Random seed
- 最低有効block数
- DAW検出仕様
- 解析期間
- 解析設定

Frequency PSDとwavenumber PSD、および物理量の種類によって単位が異なるため、単一のunits attributeで曖昧に表現しない。

必要に応じて、componentおよびspectrum_typeに対応した単位coordinateまたはmetadataを使用する。

---

## 40. 統計解析用Dataset

既存のDAW検出結果とspectral fitting結果を時間窓単位で対応付ける。

### 40.1 時刻・位置

- Window start
- Window center
- Window end
- Window duration
- Window step
- L-shell
- MLAT
- MLT
- 必要な衛星位置情報

### 40.2 DAW検出結果

- DAW detection flag
- Detection status
- Regime fractions
- Dominant regime
- Mixed regime flags
- ε_fit
- ε upper-bound flag
- DAW log RMSE
- Improvement over Ideal AW
- Improvement over Taylor DAW
- Kinetic match fraction
- Nominal time coverage
- High-beta KAW理論適用範囲の診断量
- ξ_e
- ω/Ω_i
- その他既存のDAW診断量

### 40.3 Spectral fitting結果

- Electric fieldのX0、κ
- Magnetic fieldのX0、κ
- Poynting fluxのX0、κ
- 各formal error
- 各Bootstrap誤差
- 共分散
- Fitting品質
- 使用波数範囲
- 使用bin数
- 有効時間
- E/B残差制限の通過率
- Fitting成功flag

### 40.4 プラズマ環境

- B_0
- n_e
- T_i
- T_e
- T_i/T_e
- β_i
- β_e
- β
- 実効イオン質量
- ρ_i
- ρ_e
- d_e
- v_A_obs
- v_A_fit
- Ion thermal speed
- Electron thermal speed
- 相対流速
- SVD射影流速

既存の仕様に従い、可能な範囲で全観測時刻（all）とDAW fitting寄与時刻（fit）の統計量を保存する。

### 40.5 地磁気指数

利用可能な以下の量を保存する。

- AE
- AU
- AL
- AO
- Dst
- SYM-H

元の観測時間分解能、使用データの出典、時間整列方法および欠損を保持する。

地磁気指数の欠損を理由にDAW検出やspectral fittingを棄却しない。

### 40.6 保存形式

NetCDFを主たる統計解析用の保存形式とする。

CSVについては、時間窓単位のsummaryまたは必要なdimensionを行方向に展開したlong formatとして保存してよい。

すべての組み合わせを個別のCSV列に展開した過度に横長のファイルは避ける。

NetCDFとCSVの対応関係を明記する。

### 40.7 非検出窓および評価不能窓

DAWが検出されなかった時間窓や、DAW fittingが成立しなかった時間窓を統計解析用Datasetから削除しない。

これらの時間窓は将来的な発生確率の分母評価に必要となる。

Spectral fittingを実行しなかった時間窓についてはNaNとし、処理状態を保存する。

以下の状態を区別する。

- DAW非検出
- DAW評価不能
- DAW検出・spectral fitting成功
- DAW検出・spectral fitting不能
- Spectral fitting成功・Bootstrap不能

---

# Part X. 実装構成

## 41. Spectral fittingモジュール

新規のspectral fitting処理は、可能な限り独立したPythonモジュールに実装する。

例えば以下の構成を検討する。

```text
module_handmade/
├── arase_daw_fit.py
├── arase_daw_plots.py
├── arase_spectral_fit.py
└── arase_spectral_plots.py
```

既存コードの構成に応じて名称を調整してよい。

### 41.1 数値計算

`arase_spectral_fit.py`に以下に相当する処理を実装する。

- Spectral fitting入力の構築
- 波数範囲mask
- Regime mask
- E/B残差mask
- 伝搬方向mask
- Poynting fluxのB_0規格化
- Jacobian計算
- Wave number PSD変換
- Power-law fitting
- Block Bootstrap
- Dataset生成

### 41.2 描画処理

`arase_spectral_plots.py`に以下に相当する処理を実装する。

- 指定時間窓のスペクトル図
- Selection比較図
- Bootstrap信頼区間
- Jacobian診断図
- 時間窓ごとのスペクトル特性の時系列図

描画処理は数値計算処理から独立させる。

描画を無効化した場合も、同一の解析結果が得られることを保証する。

### 41.3 Notebook

Notebook側では主として以下を行う。

- 設定
- データ取得
- モジュールの呼び出し
- Datasetの保存
- 図の表示

長い回帰計算、Bootstrapのloop、複雑なmask処理をNotebookのセルへ直接大量に追加しない。

将来batch処理コードから再利用できるinterfaceとする。

---

## 42. 追加する設定パラメータ

以下に相当するパラメータを設定箇所に追加する。

```python
# Spectral fitting
SPECTRAL_FIT_ENABLED = True
SPECTRAL_MIN_BINS = 30

# Kinetic scale
SPECTRAL_KINETIC_MIN_KAW = 3.0
SPECTRAL_KINETIC_MIN_IAW = 3.0
SPECTRAL_ELECTRON_SCALE_MAX = 1.0

# E/B selection
SPECTRAL_SELECTIONS = (
    "all_valid",
    "eb_matched",
)

SPECTRAL_EB_RESIDUAL_MAX_DEX = 0.3

# Regime groups
SPECTRAL_REGIMES = (
    "kaw",
    "iaw",
    "daw_all",
)

# Wave-number normalization
SPECTRAL_NORMALIZATIONS = (
    "rho_i",
    "d_e",
)

# PSD definitions
SPECTRAL_TYPES = (
    "frequency_psd",
    "wavenumber_psd",
)

# Poynting flux
SPECTRAL_POYNTING_NORMALIZE_B0 = True

# Bootstrap
SPECTRAL_BOOTSTRAP_ENABLED = True
SPECTRAL_BOOTSTRAP_N = 2000
SPECTRAL_BOOTSTRAP_BLOCK_SEC = 10.0
SPECTRAL_BOOTSTRAP_MIN_BLOCKS = 3
SPECTRAL_BOOTSTRAP_REFERENCE_BLOCKS = 6
SPECTRAL_BOOTSTRAP_SEED = 42

# Figure output
SAVE_OVERVIEW_FIGURES = True
WINDOW_DIAGNOSTIC_MODE = "selected"
```

既存設定と重複する場合には共通利用する。

特にDAW検出時のE/B比残差閾値とspectral fitting時のE/B比残差閾値は、物理的に異なる用途の設定である。

初期値はともに0.3 dexであるが、将来的に独立して調整できるようにする。

---

# Part XI. 検証

## 43. 既存DAW解析の回帰テスト

以下の既存イベントを使用する。

| Date | UTC interval |
|---|---|
| 2022-09-01 | 22:35–22:40 |
| 2022-04-14 | 17:12–17:17 |
| 2022-09-01 | 06:00–06:05 |
| 2022-09-01 | 03:48–03:53 |

Notebook整理前後について以下を比較する。

- CWTキャッシュ
- SVD結果
- Spin-tone noise判定
- AW fitting結果
- 各時刻の分散モデル
- 初期候補mask
- 最終評価mask
- ε_fit
- Doppler補正後波数
- DAW log RMSE
- Kinetic match fraction
- Nominal time coverage
- DAW検出結果

設定が同じである場合に、解析結果が数値誤差内で一致することを確認する。

保存先や描画方法の変更によってこれらが変化してはならない。

---

## 44. Spectral fittingの検証

### 44.1 人工power-lawデータ

既知のX0およびκを持つ人工スペクトルを使用する。

例えば、

$$
P_{\mathrm{E}}
=
X_{0,\mathrm{E}}
(|k_{x'}|\rho_{\mathrm{i}})^{-\kappa_{\mathrm{E}}}
$$

を生成し、入力したX0およびκを回帰によって再現できることを確認する。

### 44.2 波数規格化

ρ_i/d_eが時間変動しない場合、同一bin集合上で横軸のみ変更したfrequency PSD fittingのスペクトル指数が一致することを確認する。

ρ_i/d_eが時間変動する場合には、両規格化方法によるfitting結果が異なり得ることを確認する。

### 44.3 Selection

人工データの高波数側に理論E/B比から外れるbinを加える。

以下を確認する。

- all_validでは該当binが保持される。
- eb_matchedでは該当binが除外される。
- 使用bin数および波数範囲が正しく保存される。
- 両selectionのスペクトル指数を比較できる。
- DAW検出結果に影響しない。

### 44.4 KAW/IAW混在

人工的なモデル分類を用いて以下を確認する。

- KAWとIAWのbinが正しく分離される。
- 各モデルの特性スケールによる下限が適用される。
- 両規格化波数で同じ元bin集合が使用される。
- daw_allが正しい和集合となる。
- 一つの時間窓の共通εが維持される。

### 44.5 Poynting flux

以下を確認する。

- Ex′By′成分が使用されている。
- 符号付きの元データが保持される。
- B_0規格化が各時刻で適用される。
- 単位換算が正しい。
- 伝搬方向の分類が従来仕様と整合する。

### 44.6 Jacobian

第23節の数値テストを実行する。

非単調波数配列、欠損bin、重複波数、極端なJacobianについても確認する。

### 44.7 Bootstrap

以下を確認する。

- 既知のpower lawを再現できる。
- Random seedを固定した場合に結果を再現できる。
- 元のblock配列を直接resamplingした回帰結果と十分統計量による回帰結果が一致する。
- εが再最適化されない。
- 有効block数不足時の処理が正しい。
- Bootstrap失敗時にも通常のfitting結果が保持される。
- 共通block抽出によるpaired Bootstrapが正しく実行される。
- Bootstrapの有無でDAW検出結果が変化しない。

---

## 45. 実データでの検証

既存のDAW検出イベントについて、以下を確認する。

- 電場、磁場、Poynting fluxのスペクトルfittingが成立するか。
- 特性スケール3以上で十分な波数範囲が得られるか。
- all_validとeb_matchedの結果がどの程度異なるか。
- 高波数側におけるE/B比の逸脱がfitting結果へ与える影響。
- イオンLarmor radius基準と電子慣性長基準による違い。
- Jacobianの有効割合。
- Frequency PSDとWavenumber PSDのスペクトル指数の違い。
- Bootstrap誤差の大きさ。
- 60秒窓における有効block数。
- X0とκの共分散。

High-beta KAWおよびIAWについて利用可能な実イベントが存在する場合には、同様に検証する。

適切な実イベントが見つからない場合には人工データによる数値検証を行い、実観測データによる検証が未完了であることを明記する。

---

## 46. Notebookの実行確認

整理後のNotebookについて、可能な範囲で以下を確認する。

- Kernel restart後のRun All
- 既存CWTキャッシュを使用した実行
- 詳細診断図を無効にした実行
- 指定時間窓のみ図を保存する実行
- Spectral fittingを無効にした実行
- Bootstrapを無効にした実行
- DAW検出窓が存在しない解析期間
- プラズマパラメータが欠損する解析期間

旧セルの実行状態に依存しないことを確認する。

AppendixのコードがRun Allによって実行されないことを確認する。

---

# Part XII. 今回の開発対象外

## 47. 今回導入しない変更

以下については今回実装しない。

- 既存DAW検出条件の変更
- 新たな分散モデルの導入
- 完全な運動論的分散solver
- ξ_eやω/Ω_iによる追加棄却
- Poynting fluxによるDAW強度閾値
- Spectral indexによるDAW棄却
- Bootstrap誤差によるDAW棄却
- εのBootstrap再推定
- KAW/IAW混在窓でのモデル別εの再推定
- PSDの任意の平滑化による形状修正
- 波数写像の非単調枝を含む完全なスペクトル再構成
- 最終的な統計解析時間窓の最適化
- 長期間batch解析コードの作成
- 発生確率やスペクトル特性の最終的な統計解析

今回の目的は、統計解析を行うための基礎出力を生成するNotebookを完成させることである。

統計解析時の最終的な採用条件については、今回の出力を利用して後から検討する。

---

# Part XIII. 最終成果物および報告

## 48. 成果物

以下を作成・更新する。

1. 整理済み `Arase_BE_dispersion_relation_third.ipynb`
2. 必要な既存Pythonモジュールの更新
3. Spectral fitting用Pythonモジュール
4. Spectral fitting診断図用Pythonモジュール
5. 整理された保存ディレクトリ
6. DAW検出Dataset
7. Spectral fitting Dataset
8. 統計解析用統合Dataset
9. 解析設定ファイル
10. 実装・検証結果の記録

第2版Notebookおよび旧解析コードは保持する。

---

## 49. 実装後の報告事項

以下について報告すること。

### Notebook整理

- 整理前後のセル数
- 新しいSection構成
- Appendixへ移動した処理
- 主解析部分へ移動した共通定義
- 解消した暗黙的な依存関係

### 保存構造と図

- 新しいディレクトリ構造
- 既存キャッシュの再利用方法
- 標準図の一覧
- 詳細診断図の一覧
- 修正した数式表記
- 図の視認性に関する改善内容

### Spectral fitting

- DAW検出結果からのデータ受け渡し方法
- 使用した波数範囲
- all_validとeb_matchedの定義
- KAW/IAW混在窓の処理
- 二種類の規格化波数の取り扱い
- Poynting fluxのB_0規格化と単位
- Jacobianの計算方法
- 非単調波数配列の処理
- Power-law fittingの方法
- Bootstrapの実装方法
- 追加した設定

### 検証

- 既存DAW解析の回帰テスト結果
- 数値単体テスト結果
- 実イベントのspectral fitting結果
- Bootstrapの有効block数
- Selectionによるスペクトル指数の違い
- PSD変換によるスペクトル指数の違い
- 計算時間
- メモリ使用量
- 未検証事項
- 今後の統計解析に向けた注意点

---

## 50. 最終仕様一覧

| 項目 | 設定 |
|---|---|
| DAW検出 | 既存仕様を維持 |
| Spectral fitting対象 | DAW検出窓 |
| 時間窓 | 初期設定60秒 |
| 波数 | Doppler補正後の波数 |
| 波数異方性 | 検出時のεを使用 |
| KAW fitting下限 | イオンLarmor radius規格化波数3 |
| IAW fitting下限 | 大きい方の特性スケールで規格化した波数3 |
| 波数上限 | 電子Larmor radius規格化波数1 |
| E/B残差選択 | なし・0.3 dex以下の両方 |
| 規格化波数 | イオンLarmor radius、電子慣性長 |
| データ集合 | KAW、IAW、All DAW |
| PSD | Frequency PSD、Wavenumber PSD |
| Jacobian | 補正後波数配列から数値計算 |
| 電場成分 | Ex′ |
| 磁場成分 | By′ |
| Poynting flux | Ex′By′成分 |
| Poynting flux規格化 | B_0 |
| 伝搬方向 | 第2版Notebookの仕様を継承 |
| Fitting方法 | 対数線形最小二乗 |
| 最低bin数 | 30 |
| X0 | 規格化波数1におけるモデル値 |
| P(3) | 保存しない |
| Bootstrap | 時間方向のBlock Bootstrap |
| Bootstrap回数 | 2000 |
| Block length | 初期設定10秒 |
| 最低有効block数 | 3 |
| 有効block数6未満 | 診断flag |
| Bootstrap時のε | 固定 |
| BootstrapによるDAW棄却 | なし |
| Figure font size | 15 pt以上 |
| 旧検証セル | 末尾にコメントアウトして保存 |
| 統計解析用保存形式 | NetCDFおよび必要なCSV |
| Batch処理 | 将来実装 |

今回の開発では、既存のDAW検出アルゴリズムの物理的仕様を維持しながら、Notebookを研究者間で共有可能な構成へ整理する。

その上で、DAWの検出結果に基づく電場・磁場・Poynting fluxのkinetic-scale spectral fittingおよび誤差評価を実装し、将来の統計解析に必要な基礎データを保存する。

解析処理、描画処理、検出条件、スペクトル品質評価を相互に分離し、後から統計解析の設定を変更できる構成とすること。

---

# 現行実装との接続

既存の検出条件と追加指示の時刻別モデル選択は、[β依存型 DAW 検出仕様](DAW_beta_dependent_identification_spec.md)に従う。図とモデル別出力の表示順は High-β KAW、Low-β KAW、FLR-affected IAW とする。スペクトル回帰の `kaw` は前二者を統合した選択を指す。

[third](Arase_BE_dispersion_relation_third.ipynb) の `arase-kaw-settings` セルは、現行 DAW が参照する `kaw_fit_options` と `kaw_orbit` を定義する。旧診断セルの退避前に主解析側へ移す。`arase_daw_fit._fit_window` の詳細配列は、現在、選択窓の保存または図出力が有効なときに作られる。スペクトル回帰は描画設定と独立に、検出された窓の最終評価マスク、補正後波数、残差と、同じ時刻・周波数の SVD スペクトルを受け取る。

[second](Arase_BE_dispersion_relation_second.ipynb) の `make_phase_mask` は絶対位相差で伝搬を分類する。Northward は $|\phi|\leq60^\circ$、Southward は $|\phi|\geq120^\circ$、Standing は $60^\circ<|\phi|<120^\circ$。方向別の選択は `EB_phase_primed` に同じ境界を適用し、Poynting flux の符号は診断用に保持する。既存の `Spara_Ex_prime_By_prime` は W m⁻² Hz⁻¹、`B_total_nT` は nT である。したがって $10^3|S_\parallel^{x'y'}|/B_0$ の周波数スペクトル単位は mW m⁻² nT⁻¹ Hz⁻¹となる。波数空間への変換後は無次元規格化波数あたりである。

## 確定した Jacobian の計算手順

DAW 検出と補正波数を確定し、最終評価集合 `used` を使って、元の CWT 周波数軸上で各時刻の微分を計算する。内部点には非等間隔の3点差分、区間端には有効な隣接点との片側差分を使用できる。欠損、適用範囲外、折り返しや数値的に不安定な波数差分をまたがない。物理波数で求めた Jacobian を各時刻のイオン Larmor 半径または電子慣性長で割り、対応する波数空間 PSD に変換した後でスペクトル回帰用の選択を適用する。Jacobian と変換結果は全 selection・伝搬区分および Bootstrap で共用する。無効な点は波数空間 PSD の回帰から除外する。

## 実装・検証記録

- Notebook の前方に設定を集約した。主解析は節1–12で実行し、旧図と比較処理はコメントアウトした Appendix に置いた。
- 新規出力は解析期間の直下にある `data/`、`wavelet/`、`figures/`、`window_diagnostics/` に保存する。既存 CWT はデータと設定の fingerprint を照合し、旧保存先および `case_study_old_DAW検出構築まで` を読み取り候補に含める。
- DAW の時間窓処理は検出後の波数と `used` をスペクトル処理に渡す。波数空間 PSD の有効判定を周波数 PSD の回帰に伝播させない。規格化波数、残差選択、成分、および伝搬区分ごとの結果を同一の Dataset に保存する。
- 統計用 NetCDF と窓単位 CSV は非検出・評価不能窓も収録する。スペクトル回帰の追加 CSV は長形式を使う。
- 保存済み CWT を再利用した4区間では、DAW 検出フラグ、ε、初期候補・最終評価 bin 数、DAW Log RMSE、公称被覆率、時刻別分散領域が従来出力と一致した。全11検出窓でスペクトル回帰が成立した。実観測に High-beta KAW 候補は含まれておらず、High/Low-beta KAW と IAW を混ぜた人工データも検証に使った。
- 2022-04-14 の実データを用い、保存済み CWT・AW を入力した Notebook の処理で、図を作る場合と作らない場合の統計 Dataset が一致した。
- 図では電場を緑、磁場を紫、Poynting flux を黒系とする。スペクトル図では残差選択の違いを線種・濃さ・マーカーで表し、キャプションと図中注記は半透明の白背景に載せる。
- 軸と凡例には第11節の組版規則を反映した。スペクトル密度の単位は負の指数と立体で表示する。周波数 PSD の `Hz⁻¹` は波数空間 PSD の単位から外し、成分識別の添字は立体、座標添字は斜体で示す。
- 2022-09-01 06:00–06:05 UTC は、ローカルの元観測ファイルから統計保存まで、標準図の有無を切り替えて通しで実行した。旧 CWT 2セグメントは fingerprint 照合で再利用し、従来の DAW 指標を再現した。両実行の統計 Dataset は一致し、図ありの実行では PNG 12枚を検証した。

## 観測環境と基本物理量の標準図

`SAVE_OVERVIEW_FIGURES` と `DISPLAY_OVERVIEW_FIGURES` は標準図、`SAVE_DIAGNOSTIC_FIGURES` と `DISPLAY_DIAGNOSTIC_FIGURES` は詳細図の保存と Notebook 内表示をそれぞれ制御する。既定値は両方の保存が有効、両方の表示が無効。表示と保存を個別に有効化できる。以下のファイル名は既定の PNG 出力。

| `figures/` のファイル | パネル構成と入力 |
|---|---|
| `01_orbit_GSM.png` | 上段は地球を含む GSM X–Y、Y–Z、X–Z 投影とモデル磁力線の GSM Z=0 交点、下段は対応するズーム。Arase ORB L2、OMNI などのドライバ、T96 と TS05 (also known as TS04) を使用。解析区間の開始・終了・中央・定間隔の位置を示す。 |
| `01_observation_context.png` | ORB の L-shell、MLAT、MLT が各1段。地磁気指数は AE・AL・AU・AO と Dst・SYM-H の2段。短区間の Dst は既存の時刻対応済み系列で表示する。 |
| `01_fac_waveforms.png` | FAC の電場3成分と磁場変動3成分。電場は EFD を MGF の時刻に合わせ、DSI の欠測成分を既存の $\mathbf{E}\cdot\mathbf{B}=0$ で復元した波形。磁場はスピントーン除去済み MGF から既存の背景磁場を差し引いた $\delta\mathbf{B}$。 |
| `02_plasma_parameters.png` | $B_0$、HFA $n_{\mathrm{e}}$、$T_{\mathrm{i}}$ と $T_{\mathrm{e}}$、温度比、イオン・電子・全 $\beta$、$\rho_{\mathrm{i}},\rho_{\mathrm{e}},d_{\mathrm{e}}$、3組のスケール比、観測 Alfvén・イオン熱・電子熱・イオン音速の8段。既存のプラズマ量と速度系列を使用。 |
| `02_ion_composition.png` | LEP-i 部分モーメントの H⁺・He⁺・O⁺ と合計数密度、実効イオン質量を陽子質量で規格化した比の2段。 |
| `02_hfa_context.png` | 上段は PWE/HFA L2 low-band `spectra_esum`（既定 5–50 kHz）と表示範囲内の UHR・プラズマ・電子サイクロトロン周波数。下段は品質選別済み HFA L3 と LEP-e 部分モーメントによる電子数密度。表示専用の HFA L2 が得られない場合も数密度を描画する。 |
| `03_velocity.png` | FAC におけるイオン速度、衛星速度、相対流速の各3成分と、垂直相対流速・SVD の $x'$ 方向投影流速の絶対値の周波数中央値の4段。 |
| `04_wavelet_spectrogram.png` | SVD の $E_{x'}$ と $B_{y'}$ の PSD、$R^2$、絶対位相差、観測 $v_{\mathrm A}$ で規格化した E/B、符号付き Poynting flux の6段。磁場 PSD と $R^2$ の閾値、規格化 E/B が1の等値線を表示し、下3段は規定の品質条件を適用する。 |
| `05_svd_quality.png` | 背景・瞬時磁場のスピン面に対する傾斜、波数方位、磁場異方性、波数軸とスピン軸の角度、電場復元品質係数、ノイズの PSD 増幅率、品質区分の7段。 |
| `06_spin_noise.png` | DAW の時間選別に使用する成分（既定は SVD の $E_{x'}$）の電場 PSD、主ペアの $R^2$、log RMSE、周波数 bin 数、PSD 基準線のスペクトル指数、合否の6段。bin 数はスピン帯域外で基準線を推定する点と、帯域内でコヒーレンス条件を満たし RMSE を計算する点を示す。 |
| `07_alfven_speed.png` | SVD の電場・磁場 PSD、3種の $\beta$、$\beta_{\mathrm{e}}/(m_{\mathrm{e}}/m_{\mathrm{i}})$、$\rho_{\mathrm{i}}/d_{\mathrm{e}}$、CWT 時刻ごとの分散モデル、観測・推定 Alfvén 速度、$\mathrm{RMSE}_{\mathrm{AW,fit}}$、観測値に対する速度の対数比、AW fit の bin 数、モデルごとの Taylor 波数上限の11段。 |
| `08_daw_detection.png` | 公称窓と fit 寄与時刻におけるモデル構成、モデル別の公称被覆率と判定閾値、3モデルの $\mathrm{RMSE}$、$\Delta\mathrm{RMSE}_{\mathrm{AW}}$、kinetic-match fraction、$\epsilon$、検出条件、混在フラグ、最終判定の10段。判定閾値は保存済みの解析設定から読み込む。 |
| `09_spectral_fit.png` | 周波数 PSD・波数 PSD の2列。電場・磁場・Poynting flux の規格化波数1での振幅と傾き（Bootstrap 16–84% 区間付き）、log RMSE、bin 数、波数幅、有効 block 数、E/B 適合率と Jacobian 有効率、DAW・spectral fit の状態の8段。全 DAW・全伝搬方向・イオン Larmor 半径規格化を示す。 |
| `Arase_daw_beta_regimes.png` | 代表イオン質量に対するイオン・電子 $\beta$ 平面での分散領域と境界。 |
| `Arase_daw_model_comparison.png` | 代表パラメータにおける3つの DAW モデルと純粋な IAW 極限。位相速度因子、E/B 因子、規格化角周波数、$\xi_{\mathrm{e}}$、Taylor 波数、補正波数と Taylor 波数の比の6パネル。 |

整理直後は FAC 電磁場波形、イオン組成・実効イオン質量、HFA スペクトログラム、およびプラズマ図の一部の特性速度とスケール比が標準出力から外れていた。これらを観測環境用の共通関数に復元し、$B_0$ はプラズマ図へ集約した。スペクトル回帰の標準図には保存済み log RMSE と振幅の Bootstrap 区間を加えた。

### 詳細診断図

既定で `window_diagnostics/` 直下に保存する。明示指定が空の場合は解析中央時刻と、そこを含む設定済み DAW 窓を選ぶ。FAC 基底図は解析中央時刻と解析区間内の毎 UTC 分を使う。時刻診断は対象時刻付近の保存済み CWT の被覆に依存する。

| ファイル名 | パネル構成と入力 |
|---|---|
| `fac_basis_dsi_midpoint_YYYYMMDDThhmmss.png`、`fac_basis_dsi_minute_YYYYMMDDThhmmss.png` | DSI の3平面に投影した FAC 基底と、FAC-$z$ の仰角・方位角。既存の FAC→DSI 行列を使う。仰角を自動スケールし、方位角の表示境界は空白区間に置く。 |
| `waveforms_dsi_fac.png` | DSI・FAC の2列。各列は電場3成分と背景差し引き済み磁場変動3成分。 |
| `velocity_frames.png` | 衛星速度は GSE・J2000・DSI・FAC、イオン速度と相対流速は DSI・FAC の各3成分。 |
| `fixed_fac_svd_main_pair.png` | 固定 FAC の $E_x,B_y$ と SVD の $E_{x'},B_{y'}$ を2列で比較。各列は E/B 両 PSD、E/B 比、コヒーレンス、絶対位相差、符号付き Poynting flux。保存済み主ペアの固定 FAC flux は未平滑化、SVD flux は平滑化済み。従来の副ペア $E_{y'},B_{x'}$ の再構成比較は Appendix の処理で扱う。 |
| `spin_noise_psd_YYYYMMDD_hhmmss_ffffff.png` | 指定時刻の選別対象成分（既定は SVD の $E_{x'}$）の電場 PSD、べき乗基準線と用途別の bin、および主ペアのコヒーレンス。 |
| `Arase_daw_sample_YYYY-MM-DDThhmmss.png` | 指定時刻の波数、E/B、残差、分散近似の適用診断。 |
| `Arase_daw_window_YYYYMMDDThhmmss.sss.png` | 指定窓の残差、波数異方性、観測量とモデル、目的関数、時刻別分散領域と検出指標。ファイル名の時刻は窓開始時刻。 |
| `spectral_YYYYMMDDThhmmss.png`、`jacobian_YYYYMMDDThhmmss.png` | 指定窓の各成分の回帰、Bootstrap 区間、両規格化の Jacobian と有効領域。スペクトル評価が成立しない場合は状態を記した図を保存する。 |

### 観測図の実データ確認

2022-09-01 22:35–22:40 UTC のローカル観測データと保存済み解析結果を用い、標準図15枚、詳細図12枚を再描画し、PNG を読み戻した。T96・TS04 の磁力線と GSM Z=0 の交点、HFA L2 のスペクトルと数密度、FAC 波形、イオン組成、特性スケールと速度、中央時刻 22:37:30 および 22:37–22:38 の窓を確認した。AO の有効な観測値はこの検証環境では得られなかった。中央窓のスペクトル回帰詳細図と Jacobian の2枚は同じイベントの既存出力を確認した。描画検証には保存済み CWT・AW・DAW・スペクトル回帰を使い、これらの数値処理や Bootstrap を再実行していない。

## 固定FACのWavelet診断

Section 7のSVD図の前に、`data/wavelet/` の保存済みスペクトルから解析期間全体の固定FAC図を描く。出力先は `figures/`。基本3枚を `PLOT_FIXED_FAC_WAVELET`、ペア別2枚を `PLOT_FIXED_FAC_PAIR_DIAGNOSTICS` で切り替える。保存・表示・解像度・書式は標準図の設定を使う。

| 図 | パネル |
|---|---|
| `fixed_fac_cwt.png` | 固定FACの電場3成分・磁場3成分のCWT PSD。旧図に合わせて 0.01–32 Hz、turbo。各成分のCOIを適用し、磁場PSDのノイズフロアを等値線で示す。 |
| `fixed_fac_xwt.png` | $E_x$–$B_y$、$E_y$–$B_x$ の $R^2$ と絶対位相差の4段。両成分のCOIを満たす範囲を使い、位相のみ設定されたコヒーレンス閾値を適用する。 |
| `fixed_fac_poynting_flux.png` | $E_x$–$B_y$ の寄与、負号込みの $E_y$–$B_x$ の寄与、両者の和。平滑化前の保存値を使い、$+$FAC-$z$ を正として `bwr` と対称対数カラーバーで示す。表示単位は mW m⁻² Hz⁻¹。 |
| `fixed_fac_exby_wavelet.png`、`fixed_fac_eybx_wavelet.png` | 各ペアの電場PSD、磁場PSD、$R^2$、絶対位相、観測 Alfvén 速度で規格化した E/B、Poynting flux の6段。E/B は $10^3\sqrt{P_E/P_B}$ km/s をPSDから求める。 |

固定FAC図にはSVDの品質条件を適用しない。COIと欠損処理は表示用配列に適用する。表示のために既存の比の単位属性を参照せず、キャッシュの数値と属性は保存時の状態を維持する。軌道図と本文の表記には TS05 を使い、トレースの内部キー `t04` およびドライバファイル名を維持する。
