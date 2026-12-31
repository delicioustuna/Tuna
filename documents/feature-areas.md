# 機能領域の概要

確率分布・信号処理・数値最適化・数値積分・自動微分・線形代数は、領域ごとに名前空間が分かれています。
必要な名前空間を `using` して利用してください。
なお各名前空間の詳細な API 一覧は [API リファレンス一覧](api/README.md) を参照してください。

## 1. 確率分布（`Tuna.Statistics.Distributions`）

連続分布（正規・ガンマ・ベータ・スチューデントの t・指数・ワイブル等）、離散分布（ベルヌーイ・二項・ポアソン・カテゴリカル等）、多変量分布（多変量正規・ディリクレ・ウィシャート・LKJ 相関等）、合成分布（位置尺度変換・切断分布）を提供します。

- 統一インターフェース: `IContinuousDistribution`, `IDiscreteDistribution`, `IMultivariateContinuousDistribution`, `IMultivariateDiscreteDistribution`, `IMatrixContinuousDistribution`
- 主な操作: `Pdf`/`Pmf`, `LogPdf`/`LogPmf`, `Cdf`, `Sf`, `LogCdf`, `LogSf`, `LogIntervalProbability`, `InverseCdf`, `InverseSf`, `InverseLogCdf`, `InverseLogSf`, `Sample`

```csharp
using Tuna.RandomSource;
using Tuna.Statistics.Distributions;

var normal = new NormalDistribution(mean: 1.0, standardDeviation: 2.0);
double logP = normal.LogPdf(2.5);
double q95 = normal.InverseCdf(0.95);
double sample = normal.Sample(new Pcg64DxsmRandom(seed: 1));
```

1 変量分布・多変量分布の `LogPdf` / `LogPmf`（および対応する分布の `LogCdf`・`LogSf`）には、自動微分に対応する静的オーバーロードがあります。
観測ベクトルの対数尤度は合計（`LogPdf` / `LogPmf`）および点ごとの値（`LogPdfPointwise` / `LogPmfPointwise`）を共通・点ごとのパラメータ混在で 1 回の演算として自動微分のテープに記録することができ、連続分布では評価点自体も `VectorNode<double>` として微分対象になります。
打ち切りデータ向けに一括 `LogCdf` / `LogSf` と連続分布の区間対数確率 `LogIntervalProbability` があり、1 変量分布については勾配を記録しない一括評価（分布インスタンスおよび静的 `*Pointwise`）も実行できます。
ロバスト回帰でスチューデントの t 分布を尤度に、コーシー分布を尺度の事前分布に用いる例などは [確率分布の自動微分](distribution-differentiation.md) を参照してください。

API 一覧: [Tuna.Statistics.Distributions.md](api/Tuna.Statistics.Distributions.md)

## 2. 信号処理（`Tuna.SignalProcessing`）— FFT・畳み込み・ウェーブレット

周波数変換・畳み込み・相関・ウェーブレット変換を提供します（窓関数や IIR / FIR デジタルフィルタ設計は含みません）。

- **フーリエ変換**: 1D/2D 複素 FFT、実数 FFT、DCT / DST、ズーム FFT、周波数軸生成（`Fourier`、再利用可能な変換プラン `FourierPlan` / `RealFourierPlan`）
- **畳み込み・相関**: 1D 畳み込み（`Full` / `Same` / `Valid`）、整数厳密畳み込み、相互相関・自己相関（`XMath` 拡張: `XMath.Convolve` / `XMath.Correlate` / `XMath.AutoCorrelate`。`XMath.` を付けて呼び出します）
- **ウェーブレット**: 離散ウェーブレット変換（DWT / 多段 / 2D / MODWT / SWT / パケット / ノイズ除去 `Wavelets.Denoise`）、連続ウェーブレット変換（`Wavelets`, `DiscreteWavelet`, `ContinuousWavelet`）

```csharp
using Tuna;
using Tuna.LinearAlgebra;
using Tuna.SignalProcessing;
using Complex = System.Numerics.Complex; // System.Numerics.Vector<T> との名前衝突を回避

var signal = new Vector<double>([1.0, 0.0, -1.0, 0.0]);
Vector<Complex> spectrum = Fourier.ForwardReal(signal);
Vector<double> recovered = Fourier.InverseReal(spectrum, signal.Length);

// 畳み込み・ウェーブレットノイズ除去
Vector<double> smoothed = XMath.Convolve(signal, new Vector<double>([0.25, 0.5, 0.25]), ConvolutionMode.Same);
Vector<double> denoised = Wavelets.Denoise(signal, DiscreteWavelet.Haar);
```

API 一覧: [Tuna.SignalProcessing.md](api/Tuna.SignalProcessing.md)

## 3. 数値最適化（`Tuna.Optimization`）

目的関数のインターフェース（`IObjectiveFunction` / `IDifferentiableObjectiveFunction`）・結果（`MinimizationResult`）・数値微分（`FiniteDifferenceGradient`）などの共通型は `Tuna.Optimization` にあり、手法は用途に応じて 3 つの下位の名前空間に分かれています。

- `Tuna.Optimization.Gradient`: L-BFGS（`Lbfgs`）、L-BFGS-B（範囲制約、`LbfgsB`）
- `Tuna.Optimization.Stochastic`: SGD（`StochasticGradientDescent`）、Adam（`AdamOptions { DecoupledWeightDecay = true }` で AdamW 方式）、NAdam、AdaGrad、AdaMax、RMSProp（`RmsProp`）、学習率スケジュール（`CosineAnnealingSchedule` 等）
- `Tuna.Optimization.Proximal`: FISTA、ADMM、GIST（非凸罰則向け）、近接写像（L1 / L2 / ElasticNet / GroupLasso / MCP / SCAD / Capped L1 / 非負 / 単体 / 範囲制約など）

自動微分を用いて学習する場合は、`ParameterSet<float>` または `ParameterSet<double>` を `Adam<T>` などのコンストラクタに渡してください。
逆伝播後の `Step()` はパラメータをインプレースで更新し、`GradientClipNorm` には全パラメータの勾配に対する L2 ノルムの上限を指定できます。
`Lbfgs` など、ベクトルを受け取るソルバーは、`CopyValuesFrom`・`CopyGradientsTo` などを用いて全パラメータの値と勾配を一括で受け渡せます。

> **補足（`LbfgsOptions.FunctionTolerance`）**: `Lbfgs` / `LbfgsB` の `FunctionTolerance` の既定値（約 `2.2e-9`）は FORTRAN L-BFGS-B と同じ基準です。滑らかな問題で勾配許容誤差（`GradientTolerance`）まで収束させたい場合は `new LbfgsOptions { FunctionTolerance = 0 }` のように小さくしてください。

```csharp
using Tuna.LinearAlgebra;
using Tuna.Optimization.Gradient;
using Tuna.Optimization.Proximal;

// 1. L-BFGS（目的関数と勾配をデリゲートで渡す）
var lbfgs = new Lbfgs(2, new LbfgsOptions { GradientTolerance = 1e-8, FunctionTolerance = 0 });
var res = lbfgs.Minimize((x, g) =>
{
    g[0] = 2 * (x[0] - 3);
    g[1] = 2 * (x[1] + 1);
    return (x[0] - 3) * (x[0] - 3) + (x[1] + 1) * (x[1] + 1);
}, [0.0, 0.0]);

// 2. 近接勾配法 FISTA（LASSO: 0.5 * ||A x - b||² + λ ||x||₁）
var A = Matrix<double>.Identity(2);
var b = new Vector<double>([1.0, -2.0]);
double[] initialPoint = [0.0, 0.0];
var lasso = new Fista().Minimize(new LeastSquaresObjective(A, b), new L1Penalty(0.1), initialPoint);
```

```csharp
using Tuna;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;
using Tuna.Optimization.Stochastic;

// 3. 自動微分（ParameterSet + Tape）と Adam の学習ループ（1 列 = 1 標本）
const int numClasses = 2, numFeatures = 2;
var xBatch = Matrix<double>.Identity(numFeatures);
int[] labels = [0, 1];

var w = Parameter<double>.Matrix(numClasses, numFeatures);
var b = Parameter<double>.Vector(numClasses);
var parameters = new ParameterSet<double>([w, b]);
var optimizer = new Adam<double>(parameters, new AdamOptions { LearningRate = 1e-2, DecoupledWeightDecay = true });
var tape = new Tape();

for (int step = 0; step < 100; step++)
{
    tape.Reset();
    parameters.ZeroGradients();
    var logits = tape.UseMatrix(w) * tape.Constant(xBatch) + tape.UseVector(b).Broadcast(xBatch.Columns);
    var loss = XMath.SoftmaxCrossEntropy(logits, labels) / labels.Length;
    tape.Backward(loss);
    optimizer.Step();
}
```

API 一覧: [Tuna.Optimization.md](api/Tuna.Optimization.md)・[Tuna.Optimization.Gradient.md](api/Tuna.Optimization.Gradient.md)・[Tuna.Optimization.Proximal.md](api/Tuna.Optimization.Proximal.md)・[Tuna.Optimization.Stochastic.md](api/Tuna.Optimization.Stochastic.md)

## 4. 数値積分（`Tuna.Integration`）

- `Quadrature`: 1 次元の適応的ガウス＝クロンロッド求積法・台形則
- `Cubature`: 多次元の適応的数値積分
- `QuasiMonteCarlo`: `SobolSequence` を用いた準モンテカルロ積分と標準誤差推定

```csharp
using Tuna.Integration;

// 有限区間・無限区間の適応数値積分
IntegrationResult area = Quadrature.Integrate(x => Math.Exp(-x * x), double.NegativeInfinity, double.PositiveInfinity);
```

API 一覧: [Tuna.Integration.md](api/Tuna.Integration.md)

## 5. 自動微分（`Tuna.Differentiation`）

逆モード自動微分（テープベース）を提供します。スカラー（`ScalarNode`）、ベクトル・行列・3 階テンソル・要素収集（`XMath.Gather`）・埋め込み・連立一次方程式・LU / Cholesky / QR / 対称固有値 / SVD 分解（`VectorNode<T>`, `MatrixNode<T>`, `TensorNode<T>`）、共通または点ごとの一括入力（`ScalarSetNode<T>`, `VectorSetNode<T>`）、および `[ElementwiseOperation]` / `IDifferentiableOperation<T>` によるユーザー定義演算に対応しています。行列ノードの分解は、通常の行列と同じく `a.Cholesky()` のような拡張メソッドでも計算できます。演算は `XMath` / `XMath.Special` の拡張メンバーとして提供されるため、`using static Tuna.XMath;` ではなく `XMath.Sin(x)`・`XMath.Sum(v)` のように修飾して呼び出してください。

```csharp
using Tuna;
using Tuna.Differentiation;

var tape = new Tape();
var x = tape.Leaf(2.0);
var y = XMath.Sin(x) + x * x;
tape.Backward(y);
double dydx = tape.GetGradient(x); // cos(2) + 4
```

配列・テンソルのノードと学習パラメータ（`Parameter<T>`・`ParameterSet<T>`）の要素型は `float`・`double` です。
`Parameter<Half>.Vector(n)` や `tape.Leaf(new Vector<Half>(n))` のような呼び出しは、ビルド時に `TNG005` として警告されます（要素型を型引数のまま受け取るジェネリックなコードは、実行時に `NotSupportedException` になります）。

`XMath.Sin(1.0)`・`XMath.Exp(1.0f)` のように `double`・`float` を明示して値を渡した場合、`using Tuna.Differentiation;` の有無によらず通常のオーバーロードが選ばれ、戻り値も `double`・`float` になります。
自動微分で定数ノードが必要な場合は `XMath.Sin((ScalarNode)1.0)` のように `ScalarNode` を明示してください。
なお、`XMath.Sin(1)` のような整数の引数は、`Log(1)` や `Sqrt(1)` と同じく、`using Tuna.Differentiation;` の下では `ScalarNode` に変換されます。

API 一覧: [Tuna.Differentiation.md](api/Tuna.Differentiation.md)
