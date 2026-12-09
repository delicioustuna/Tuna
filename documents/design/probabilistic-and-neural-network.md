# 確率的推論・ニューラルネットワークの設計

## 1. 確率的推論・MCMC（`Tuna.Probabilistic`）

### 構造体ジェネリクスによるゼロオーバーヘッド抽象化
- 対数密度（`ILogDensity` / `IDifferentiableLogDensity`）と制約変換（`IBijector`）をインターフェースとして定義し、各サンプラーのジェネリック型引数（`TDensity`, `TBijector` 等）で受け取る設計としています。利用者が `struct` で実装して渡すことで、JIT による仮想呼び出し除去とインライン展開が可能になります。
- `IDifferentiableLogDensity` の既定の明示的実装 `ILogDensity.LogDensity` は勾配バッファを都度確保するため、対数密度の値だけを安価に評価できる型は `ILogDensity.LogDensity` を個別実装する前提としています。

### 並列度に依存しない決定論的乱数ストリーム
- 全サンプラーと標本への写像（`DrawMapping`）で、`Philox4x32Random` のストリーム ID を次のビット配置で固定生成しています（再現性のための固定仕様）。
  - `[63..56]`: 用途（`Transition = 0`, `Initialization = 1`, `Exchange = 2`, 標本への写像 `Mapping = 3`）
  - `[55..32]`: レプリカ番号（`uint`）。標本への写像ではチェーン番号（24 ビット）
  - `[31..0]`: チェーン／ウォーカー番号（`uint`）。標本への写像では反復番号
- これにより、同一の `Seed`・設定・初期点・対数密度であれば `MaxDegreeOfParallelism` によらずビット単位で同一の標本列が得られます。標本への写像ではストリームが `(シード, チェーン, 反復)` のみで決まるため、作業分割や並列度によらず同じ乱数が割り当てられ、サンプラーと同一シードを再利用しても用途ビットで分離されます。チェーン・反復の添字は渡されたビュー内の位置であるため、標本を分割して処理する場合は部分ごとにシードを変える前提としています。

### 共通ウォームアップ適応スケジュールと双対平均法
- ウォームアップ期間は Stan 準拠の 3 段階（初期バッファ 75 ステップ → 基準幅 25 から倍々拡張する適応ウィンドウ → 終端バッファ 50 ステップ）で構成します。合計が `Warmup` を超える場合は 15% / 10% に縮小し、`Warmup < 20` では計量・共分散適応をスキップしてステップ幅のみ適応します。
- 共分散推定は Welford 法でオンライン更新し、各ウィンドウ終端で Stan と同じ縮小推定 $\frac{n}{n+5}\hat{\Sigma} + 10^{-3}\frac{5}{n+5}I$ を適用して正定値性を保証します。
- 双対平均法（Nesterov 2009 / Hoffman & Gelman 2014 §3.2、$t_0 = 10$, $\kappa = 0.75$）のハイパーパラメータは手法特性に応じて切り替えています。
  - **NUTS / HMC**: 大きめの初期ステップ幅から探索するため `centerFactor = 10`、`gamma = 0.05`（論文推奨値）。初期ステップ幅未指定時は 1 リープフロッグ受理確率が 0.5 をまたぐ値を倍増・半減探索します（Hoffman & Gelman 2014 Algorithm 4）。
  - **Adaptive RWM / Parallel Tempering のローカル更新**: 理論最適スケール $2.38 / \sqrt{d}$（Gelman, Roberts & Gilks 1996）および最適目標受理率（1 次元: 0.44、2 次元以上: 0.234; Roberts, Gelman & Gilks 1997; Roberts & Rosenthal 2001）から開始するため `centerFactor = 1`、`gamma = 1` を採用しています。単一遷移の受理確率 $\min(1, \pi'/\pi)$ は分散が大きく、`gamma = 0.05` では最終固定スケールが目標受理率から乖離しやすいためです。

### 制約変換の作業バッファ方針
- `TransformedLogDensity`・`TransformedDifferentiableLogDensity`・`SimplexBijector` の一時作業領域は、`Bijection.StackLimit`（256 要素）以下を `stackalloc`、超過時は `ArrayPool<double>.Shared` から借用して `finally` で返却します。低〜中次元でのヒープアロケーションを避けつつ、スレッドセーフな並列評価を両立しています。

### 制約変換のテープへの記録（`LogDensities.RecordTransform`）
- 文字列名によるパラメータ宣言層は持たず、`CompositeBijector` が返す座標範囲（`Range`）を共通の受け渡し単位としています。名前・形状の管理を上位のモデル記述層や利用者型へ委ねることで、同じ `Range` をノード・標本の双方にそのまま渡せ、辞書引きや不要な演算記録を避けられます。
- 制約変換は出力末尾に対数ヤコビアンを置いた 1 回の利用者定義演算として記録します。`RecordTransformParts` は `IdentityBijector` の構成要素を演算から除外し入力のゼロコピービューとして返すため、無制約パラメータが多い階層モデルでもコピーと逆伝播加算を変換対象のみに抑えられます。
- `IBijector.PullBack` は対数ヤコビアンの随伴を 1 に固定しているため、随伴 $a \neq 1$（0 を含む）で随伴 1 の結果から $\nabla \ln|J|$ を差し引くと小勾配の成分で桁落ちします。組み込みの制約変換（`CompositeBijector` 経由の伝播を含む）は内部インターフェースで随伴 $a$ を直接受け取り $J^\top g + a \nabla \ln|J|$ を減算なしで計算し、$e^y$ がオーバーフローする領域の積 $g e^y$ も対数計算で `0 × ∞ = NaN` を防ぎます。`IBijector` の公開インターフェースは変更せず、ユーザー定義の制約変換は制約付き側の随伴 0 呼び出しで $\nabla \ln|J|$ を求めて補正します。

### 各サンプラー・収束診断・モデル評価の採用方針
- **NUTS (`NoUTurnSampler`)**: Hoffman & Gelman (2014) と Betancourt (2017) の多項サンプリング版を採用。倍増間のバイアス付き漸進サンプリング、部分木内の一様多項サンプリング、部分木間境界を含む一般化 U ターン判定を組み合わせています。
- **HMC (`HamiltonianMonteCarlo`)**: 固定リープフロッグ回数に加え、目標分布の周期との共振による停滞を防ぐステップ幅ジッター（Neal 2011 §5.4.2.2）を提供します。発散閾値超過時は即座に打ち切り・棄却します。
- **Adaptive RWM (`RandomWalkMetropolis`)**: ウィンドウ単位の適応メトロポリス法（Haario, Saksman & Tamminen 2001）と双対平均法スケール適応を組み合わせ、サンプリング期間中はパラメータを完全固定してエルゴード性を保証します。
- **Slice Sampler (`SliceSampler`)**: Neal (2003, Figs. 3 & 5) のステップアウト・縮小 1 次元スライス更新に、ウィンドウ標本共分散の固有ベクトルを用いる因子スライス法（Tibbits et al. 2014）と標準偏差 3 倍幅適応を組み合わせています。
- **Elliptical Slice Sampler (`EllipticalSliceSampler`)**: Murray, Adams & MacKay (2010, Fig. 2) による正規事前分布＋任意尤度向けサンプラー。
- **Ensemble Sampler (`EnsembleSampler`)**: Goodman & Weare (2010) のアフィン不変ストレッチ移動を、ウォーカー 2 群分割の赤黒並列更新で実装し、詳細釣り合いと並列化を両立しています。
- **Parallel Tempering (`ParallelTempering`)**: Syed, Bouchard-Côté, Deligiannidis & Doucet (2022) の非可逆交換（偶数／奇数ペア交互試行）を採用。累積交換棄却率の区分線形補間（下限 `MinimumRejection = 1e-3` で狭義単調性を保護）により温度ラダーを適応し、往復回数と大域的通信障壁 $\Lambda$ を診断値として提供します。全密度焼きなましでは $\beta_{\min} = 0$ が正規化不能となるため正値を要求します（目安: モード間対数密度差 $\Delta E$ に対し $\beta_{\min}\Delta E \lesssim 1$）。
- **収束診断 (`ConvergenceDiagnostics`)**: Vehtari et al. (2021) 準拠の順位正規化・折り返し分割 $\hat{R}$、FFT 自己相関＋Geyer 初期正単調列によるバルク／裾／分位点 ESS、Beta 分布による分位点 MCSE（§4.3）、および E-BFMI を実装しています。
- **分位点と信用区間 (`ConvergenceDiagnostics`, `PosteriorSummary`)**: 分位点は全チェーンの標本へコアの `XMath.Quantile` を適用して定義を統一し、複数の確率は 1 回のソートで一括計算します。HDI は Chen & Shao (1999) に従い、$\lfloor \text{mass} \cdot S \rfloor + 1$ 個の標本を含む最短区間（同幅時は下端最小）を補間なしの標本値で返します。`PosteriorSummary` は各行の 5%・50%・95% 分位点と既存の `ParameterSummary` レコード構成を維持したまま、指定区間を要約側の `Intervals` へ分離して保持し、等裾区間の下側確率は小数点以下 15 桁に丸めて既定値（90%）との一致を保っています。
- **PSIS (`ParetoSmoothedImportanceSampling`)**: Vehtari et al. (2024) に従い、長さ $\min(S/5,\ 3\sqrt{S/R_\mathrm{eff}})$ の裾に Zhang & Stephens (2009) の経験ベイズ推定（形状を 0.5 へ寄せる弱情報事前分布付き）で一般化パレート分布を当てはめ、期待順序統計量で平滑化します。裾は全体を整列せず (値, 添字) の順で上位だけを選ぶので、同じ値の比を含めて結果は入力の並びだけで決まります。LOO 以外の重要度サンプリングでも同じ実装と $\hat{k}$ 診断を使えるよう単体で公開しています。
- **標本への写像 (`DrawMapping`)**: 反復とチェーンの組ごとに独立に写像するため、作業分割や並列度は結果に影響しません。乱数生成器は作業単位ごとに 1 つだけ確保して標本ごとに `RestoreState` でストリームを切り替えるため、標本数に比例したアロケーションは発生しません。並列実行では入力・出力領域を `fixed` で固定して作業スレッドへ渡し、入力と出力先が重複する場合は論理要素数と参照範囲（ストライド間の要素を含む）の少ない方を事前に退避することで、間隔の広いビューの過剰確保とブロードキャストの不要な展開の双方を避けています。
- **モデル評価 (`ModelEvaluation`)**: モデルにもサンプラーにも依存せず、`SamplingResult.Draws` と軸を揃えた `[観測, 反復, チェーン]` の点毎対数尤度テンソルだけを受け取ります。相対有効標本数は観測ごとに尤度の ESS から求め、比較の差は観測ごとの差を合計し、合計と比較の標準誤差は Vehtari, Gelman & Gabry (2017) と同じく観測ごとの値の不偏標本分散から求めます。ArviZ とは、超過量の第 1 四分位が正なら当てはめること、相対有効標本数を観測ごとに求めること、比較の標準誤差に不偏標本分散を使うこと、$\hat{k}$ が `NaN` の観測もしきい値超えとして列挙することが異なります。WAIC は補助として提供します。

---

## 2. ニューラルネットワーク・推論演算（`Tuna.NeuralNetwork`）

### テンソル・特徴量レイアウトと対応型
- 2 次元特徴行列は列優先の `[channels × positions]`（行 = チャネル、列 = 時刻・空間位置・系列位置）を標準とします。
- `Convolution2D` と 2 次元プーリングの 3 次元特徴マップは `[channels, width, height]` です（PyTorch の行優先 `[C, H, W]` とは軸順が異なります）。
- 計算対応型は `float` と `double` です。カーネル本体は列要素が連続（`RowStride == 1`、列ストライドは任意）であることを前提とし、非連続な入力・出力は必要な場合のみ `ArrayPool<T>` 経由で詰め替えます。

### SIMD 幅・スレッド数に依存しないビット一致再現性
- 並列化はコアの `Parallelism`（`LinearAlgebraSettings.MaxDegreeOfParallelism`）に委譲し、正規化・PReLU・im2col-GEMM の独立列、`SelectiveScan` の独立チャネル、`Step` / `SelectiveScanStep` の独立系列など、結果がスレッド数や分割数に依存せずビット単位で一致するようにタスクを分割しています。
- 要素ごとの SIMD カーネルはレーン独立演算と FMA を `Vector512`・`Vector256`・スカラー経路で統一し、命令セット幅によるビット差が出ないようにしています。
- 正規化（`NormalizeColumn`）の平均・分散縮約は、SIMD 累積器幅を `Vector256` に固定して加算順序を CPU 間で統一し、Chan–Golub–LeVeque (1983) のシフト分散法で桁落ちと平均丸め誤差の偏りを防いでいます。

### 名前空間と Source Generator の構成
- `using Tuna.LinearAlgebra;` は `namespace Tuna.NeuralNetwork;` 内に配置し、`Tuna.LinearAlgebra.Vector<T>` が `System.Numerics.Vector<T>` より優先されるようにしています。
- `XMathInPlaceExtensions`（`extension(XMath.InPlace)`）は `XMathExtensions`（`extension(XMath)`）と別クラスに分離し、`[InferenceOverloads]` Source Generator におけるオーバーロードシグネチャ衝突を防いでいます。
- `XMathExtensions`・`XMathInPlaceExtensions`・`XMathDifferentiationExtensions` にはいずれも `[EditorBrowsable(EditorBrowsableState.Never)]` を付与し、IntelliSense 上の入口を `XMath` / `XMath.InPlace` に統一しています。

### 2 次元畳み込みとストリーミング実行（`Convolution2D`, `Convolution2DStream`）
- 重みは構築時に 1 度だけピン留めされた列優先配列 `[OutChannels × K]`（im2col 行順 `(i, j, c)`）へ詰め替えます。これにより、推論時の im2col 列構築がチャネル長の連続 `Buffer.MemoryCopy` だけで完結します（Chellapilla, Puri & Simard 2006）。
- `Convolution2DStream` は `(KernelHeight - 1) * DilationHeight + 1` 行分のピン留めリングバッファを保持します。現在行が連続かつ出力と非重複なら入力から直接読みつつリングバッファへ並列コピーし、GEMM 重みパッキングの重複を避けるため並列チャンク数をスレッドあたり 1 に抑えています。

### 2 次元プーリング（`MaxPool2D`, `AveragePool2D`, `GlobalMaxPool2D`, `GlobalAveragePool2D`）
- 窓の配置（出力サイズ・パディング・ダイレーション）は `Convolution2D` と共通です。入力と重ならない窓を持つ組み合わせを `ArgumentException` とすることで、`countIncludePad == false` の 0 除算やパディングのみによる最大値を仕様から除いています。平均値プーリングで中間和だけがオーバーフローした窓は、`XMath.Mean` と同じく 2 のべき乗スケーリングで再加算して有限な平均を返します。
- 連続したチャネル軸を `System.Numerics.Vector<T>` のレーンに割り当て、窓内の要素を走査順（高さが外側、幅が内側）に比較・加算します。比較・選択・加算・除算はいずれもレーン独立であるため、SIMD 幅や端数チャネルのスカラー経路によらずビット単位で一致します（最大値の比較順序は `XMath.IndexOfMax` と同一）。
- 並列化は出力位置で分割し、大域プーリングのように出力位置が少ない場合はチャネルを 16 の倍数幅のタイルに分けます。

### 状態空間モデル（`MambaBlock`, `MambaState`, `XMathExtensions.StateSpace`）
- `in_proj → causal depthwise conv1d → SiLU → x_proj / dt_proj (+ softplus) → selective scan → SiLU gate → out_proj` を実行し、`mamba_ssm` 形式の行優先重みは構築時にピン留め列優先バッファへ 1 回だけ変換します。
- `Forward` では射影・畳み込みを系列位置で並列化し、`SelectiveScan` は偽共有を避けるためスレッドローカル作業領域を用いて `ChannelUnit = 16`（`Vector512<float>` 倍数）単位のチャネルブロックで並列化します。`MambaState` を引き継ぐチャンク実行は全系列一括の `Forward` とビット単位で一致します。
- `Step` は独立した系列ごとに並列化し、各スレッドが担当系列の全パイプラインを実行します。

### Dropout（`XMath.Dropout`）
- マスクは状態を持たない `Philox4x32Random` のカウンタ方式で決めます。列優先の通し位置 `k`（行列は `i + rows·j`、テンソルは `i + rows·(j + columns·m)`）の要素に `(seed, streamId)` のストリームの `k` 番目の 32 bit 値 `u` を割り当て、`u·2⁻³² < p` のとき `+0` にします。マスクは位置だけで決まるため、並列数・作業分割・ストライドによらずビット単位で一致し、層や反復ごとに `streamId` を変えるだけで独立なマスクが得られます。
- 判定は `u > ⌈p·2³²⌉ − 1` の整数比較で行い、倍率 `s = 1/(1 − p)` は `double` で求めて要素型へ丸めます。残す要素は `x·s`、落とす要素は入力が `NaN`・±∞ でも `+0` です。比較と選択はレーン独立であるため、SIMD 経路とスカラー経路の結果はビット単位で一致します。
- 処理時間の大半は乱数生成であるため、要素位置に揃えた 1024 語単位のタイルごとに `Philox4x32Random` のブロックを一括生成し、タイル単位で並列化します。

### 学習用の記録（`XMathDifferentiationExtensions`）
- 学習用 API は推論用の `XMathExtensions` と別の静的クラス `XMathDifferentiationExtensions`（`extension(XMath)`）に配置し、`MatrixNode<T>`・`VectorNode<T>`・`TensorNode<T>` を受け取ります。`Tuna.Differentiation` の型を参照するのは `XMathDifferentiationExtensions` だけであるため、推論のみの呼び出しでは `Tuna.Differentiation.dll` を読み込みません。
- 各層は `IDifferentiableOperation<T>` を実装した非公開の readonly struct で、`MatrixNode<T>.Record`・`VectorNode<T>.Record`・`TensorNode<T>.Record` のいずれかにより 1 つの演算として記録します。順伝播は推論と共通の内部カーネルを呼び出すため、出力値は推論 API とビット単位で一致します。
- LayerNorm・RMSNorm は、順伝播カーネルが求める列ごとの `(K, δ, r = 1/√(σ² + ε))` だけを `AllocateSaved` に保存します。逆伝播では正規化した値 `x̂ = ((x − K) − δ)·r` を順伝播と同じ式で再計算するため、`x̂` 自体を保存せず（保存量は列数の 3 倍）、順伝播との丸め差も入りません。
- 逆伝播の列ごとのカーネル（`GradientKernels.NormalizeBackwardColumn`・`PreluBackwardColumn`）は、順伝播と同じく縮約の SIMD 幅を `Vector256` に固定し、列の範囲で並列化します。パラメーター勾配は作業領域に置いた列ごとの項を `XMath.RowSums`（共有傾き PReLU は `XMath.Sum`）で集約するため、並列数・命令セットによらずビット単位で一致します。
- 全結合の逆伝播は `Blas.Gemm` を β = 1 で呼び出し、勾配のビューへ直接加算します（転置ビューの場合は転置した積として計算します）。行列積の逆伝播と同じ呼び出しになるため、勾配は基本演算で組み立てた記録とビット単位で一致します。
- 推論の正規化・PReLU の並列処理は値型ワーク（`Split.For<TWork>`）で渡し、呼び出しごとのクロージャ・デリゲートのアロケーションを排除しています。学習記録の 2 回目以降のゼロアロケーションはこれに依存しています。
- 2 次元畳み込みの重み勾配には、推論と同じ展開処理で再計算した入力パッチを使用します。入力勾配は重みの転置と出力勾配の行列積をパッチ内の有効な位置へ加算し、重複する位置は出力位置の順で集約します。
- 2 次元最大値プーリングは、入力が勾配を必要とする場合のみ、最大値の位置を窓内の通し番号として窓サイズに応じた 8・16・32 ビット整数で `AllocateSaved` に保存します。プーリングの逆伝播は入力の行をブロックに分け、各ブロックが自分の行への寄与だけを出力位置の順に加算するため、重なる窓でもアトミック加算やスレッドごとの作業領域を使わずに並列数非依存のビット一致を保ちます。`GlobalAveragePool2D` は `XMath.RowMeans` として記録します。
- Dropout はマスクを保存せず、シード・ストリーム ID・しきい値・倍率だけを演算に保持します。逆伝播では順伝播と同じ乱数を再生成し、残した要素の勾配にだけ `dy·s` を加算するため、テープの保存量は要素数に依存せず、落とした要素には出力勾配が `NaN` でも何も加算しません。
- 選択的走査の逆伝播は、短い系列では保存した状態を直接参照します。系列長が 64 を超えると 32 位置ごとに状態を保存し、順伝播と同じカーネルでチェックポイント間の状態を区間ごとに再計算します。状態の保存と作業領域の大きさは系列長に応じて決まります。

### SafeTensors I/O（`SafeTensorFile`, `SafeTensorHeader`）
- 公式 `safetensors` 仕様の検証ルールに準拠しています（ヘッダ上限 100 MB、JSON ネスト上限 `MaxDepth = 128`（`serde_json` 準拠）、無視される追加フィールドを含む全ヘッダでの厳密な UTF-8・エスケープ検証、`__metadata__: null` を未指定扱い、JSON キー順に依存しないデータ領域の隙間なし非重複被覆検証）。
- 読み取り操作と `Dispose` はインスタンスごとのロックで直列化しています。
