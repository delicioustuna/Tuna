# Tuna.Optimization.Stochastic API リファレンス

[API リファレンス一覧に戻る](README.md)

> `(+N overloads)` は `Vector` / `VectorSpan` / `ReadOnlyVectorSpan` 等のコンテナ・ビュー組み合わせや `double` / `float` 固定型オーバーロードの省略を表します。
> `ReadOnlyVectorSpan<T>`・`ReadOnlyMatrixSpan<T>`・`ReadOnlyTensorSpan<T>`（および書き込み用の `VectorSpan<T>`・`MatrixSpan<T>`・`TensorSpan<T>`）を受け取る引数には、暗黙の型変換により `Vector<T>`・`Matrix<T>`・`Tensor<T>` をそのまま渡せます（ジェネリックメソッドでスカラー引数を併せて渡す場合は、ユーザー定義の暗黙変換から型引数が推論されないため、スカラーの型を要素型に合わせるか型引数を明示してください。例: `XMath.Add(v, 1.0)` または `XMath.Add<double>(v, 1)`）。

## 公開型一覧

- `Tuna.Optimization.Stochastic` (27 型): [`AdaGrad`](#class-adagrad), [`AdaGrad<T>`](#class-adagradt), [`AdaGradOptions`](#class-adagradoptions), [`AdaMax`](#class-adamax), [`AdaMax<T>`](#class-adamaxt), [`AdaMaxOptions`](#class-adamaxoptions), [`Adam`](#class-adam), [`Adam<T>`](#class-adamt), [`AdamOptions`](#class-adamoptions), [`CosineAnnealingSchedule`](#class-cosineannealingschedule), [`ExponentialDecaySchedule`](#class-exponentialdecayschedule), [`ILearningRateSchedule`](#interface-ilearningrateschedule), [`InverseTimeDecaySchedule`](#class-inversetimedecayschedule), [`LinearWarmupSchedule`](#class-linearwarmupschedule), [`NAdam`](#class-nadam), [`NAdam<T>`](#class-nadamt), [`NAdamOptions`](#class-nadamoptions), [`RmsProp`](#class-rmsprop), [`RmsProp<T>`](#class-rmspropt), [`RmsPropOptions`](#class-rmspropoptions), [`StepDecaySchedule`](#class-stepdecayschedule), [`StochasticGradientDescent`](#class-stochasticgradientdescent), [`StochasticGradientDescent<T>`](#class-stochasticgradientdescentt), [`StochasticGradientDescentOptions`](#class-stochasticgradientdescentoptions), [`StochasticGradientOptimizer`](#abstract-class-stochasticgradientoptimizer), [`StochasticGradientOptimizer<T>`](#abstract-class-stochasticgradientoptimizert), [`StochasticGradientOptions`](#abstract-class-stochasticgradientoptions)

## `class AdaGrad`

Implements the diagonal AdaGrad optimizer. / 対角型 AdaGrad オプティマイザーです。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaGrad(int dimension, AdaGradOptions? options = null)` | Initializes a new `AdaGrad` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `AdaGrad` オプティマイザーを初期化します。 |

## `class AdaGrad<T>`

Updates a parameter set with the AdaGrad optimizer. / AdaGrad でパラメーター一式を更新します。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaGrad(ParameterSet<T> parameters, AdaGradOptions? options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

## `class AdaGradOptions`

Configures options for `AdaGrad` and `AdaGrad` (default learning rate 0.01). / `AdaGrad` および `AdaGrad` の設定オプションを表します（基準学習率の既定値は 0.01）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaGradOptions()` | Initializes a new instance with default AdaGrad options. / 既定の AdaGrad 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Epsilon { get; init; }` | Gets or sets the numerical stability constant ε added to the denominator. / 分母に加算する数値安定化定数 ε を取得または設定します。 |
| `double InitialAccumulator { get; init; }` | Gets or sets the initial value of the squared-gradient accumulator. / 勾配二乗和アキュムレーターの初期値を取得または設定します。 |

## `class AdaMax`

Implements the AdaMax optimizer, an infinity-norm variant of Adam. / Adam の 2 次モーメントを無限大ノルムに置き換えた AdaMax オプティマイザーです。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaMax(int dimension, AdaMaxOptions? options = null)` | Initializes a new `AdaMax` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `AdaMax` オプティマイザーを初期化します。 |

## `class AdaMax<T>`

Updates a parameter set with the AdaMax optimizer. / AdaMax でパラメーター一式を更新します。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaMax(ParameterSet<T> parameters, AdaMaxOptions? options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

## `class AdaMaxOptions`

Configures options for `AdaMax` and `AdaMax` (default learning rate 0.002). / `AdaMax` および `AdaMax` の設定オプションを表します（基準学習率の既定値は 0.002）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaMaxOptions()` | Initializes a new instance with default AdaMax options. / 既定の AdaMax 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Beta1 { get; init; }` | Gets or sets the exponential decay rate β₁ for the first-moment estimate. / 1次モーメント推定の指数移動平均係数 β₁ を取得または設定します。 |
| `double Beta2 { get; init; }` | Gets or sets the exponential decay rate β₂ for the infinity-norm estimate. / 無限大ノルム推定の指数減衰係数 β₂ を取得または設定します。 |

## `class Adam`

Implements the Adam optimizer, supporting AMSGrad and decoupled weight decay (AdamW). / Adam オプティマイザーです（AMSGrad および切り離した重み減衰による AdamW に対応）。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Adam(int dimension, AdamOptions? options = null)` | Initializes a new `Adam` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `Adam` オプティマイザーを初期化します。 |

## `class Adam<T>`

Updates a parameter set with Adam, including optional AMSGrad or decoupled weight decay. / Adam でパラメーター一式を更新します。AMSGrad と、勾配更新から切り離した重み減衰（AdamW）も使用できます。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Adam(ParameterSet<T> parameters, AdamOptions? options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

## `class AdamOptions`

Configures options for `Adam` and `Adam` (default learning rate 0.001). / `Adam` および `Adam` の設定オプションを表します（基準学習率の既定値は 0.001）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdamOptions()` | Initializes a new instance with default Adam options. / 既定の Adam 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool Amsgrad { get; init; }` | Gets or sets a value indicating whether to use the AMSGrad variant (maintaining the running maximum of the second moment). / 2次モーメントのこれまでの最大値を分母に使用する AMSGrad バリアントを有効にするかどうかを取得または設定します。 |
| `double Beta1 { get; init; }` | Gets or sets the exponential decay rate β₁ for the first-moment estimate. / 1次モーメント推定の指数移動平均係数 β₁ を取得または設定します。 |
| `double Beta2 { get; init; }` | Gets or sets the exponential decay rate β₂ for the second-moment estimate. / 2次モーメント推定の指数移動平均係数 β₂ を取得または設定します。 |
| `double Epsilon { get; init; }` | Gets or sets the numerical stability constant ε added to the denominator. / 分母に加算する数値安定化定数 ε を取得または設定します。 |

## `class CosineAnnealingSchedule`

Implements a cosine annealing learning-rate schedule, optionally with periodic restarts. / 余弦曲線に沿って学習率を減衰させるコサインアニーリングスケジュールを表します（周期的リスタートにも対応）。

- 継承・実装: `ILearningRateSchedule`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `CosineAnnealingSchedule(long period, double minimumMultiplier = 0, bool restart = false)` | Initializes a cosine annealing schedule. / コサインアニーリングスケジュールを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double MinimumMultiplier { get; }` | Gets the minimum learning-rate multiplier. / 最小倍率を取得します。 |
| `long Period { get; }` | Gets the decay period in update steps. / 減衰周期のステップ数を取得します。 |
| `bool Restart { get; }` | Gets a value indicating whether the schedule restarts every `Period` steps. / `Period` ステップごとに倍率を 1 に戻すかどうかを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

## `class ExponentialDecaySchedule`

Implements a continuous exponential decay learning-rate schedule `r^(t / s)`. / 連続的な指数減衰スケジュール `r^(t / s)` を表します（`s` 回の更新で倍率 `r`）。

- 継承・実装: `ILearningRateSchedule`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ExponentialDecaySchedule(double rate, long decaySteps = 1)` | Initializes an exponential decay schedule. / 指数減衰スケジュールを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `long DecaySteps { get; }` | Gets the number of updates corresponding to `Rate`. / 倍率 `Rate` に対応する更新回数を取得します。 |
| `double Rate { get; }` | Gets the decay multiplier applied per `DecaySteps` updates. / `DecaySteps` 回の更新ごとに掛かる倍率を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

## `interface ILearningRateSchedule`

Represents a learning-rate schedule that returns a multiplier for the base learning rate at each update step. / 各更新ステップにおいて基準学習率に掛ける倍率を返す学習率スケジュールを表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

## `class InverseTimeDecaySchedule`

Implements an inverse-time decay learning-rate schedule `1 / (1 + λt)`. / 時間に反比例して減衰する学習率スケジュール `1 / (1 + λt)` を表します。

- 継承・実装: `ILearningRateSchedule`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `InverseTimeDecaySchedule(double decay)` | Initializes an inverse-time decay schedule. / 時間に反比例して減衰する学習率スケジュールを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Decay { get; }` | Gets the decay coefficient λ. / 減衰係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

## `class LinearWarmupSchedule`

Implements linear warmup `(t + 1) / W` over the first `W` steps, followed by an optional schedule. / 最初の `W` ステップで倍率を `(t + 1) / W` と線形に 1 まで立ち上げ、その後は任意のスケジュール（未指定時は倍率 1 を維持）に従うウォームアップスケジュールを表します。

- 継承・実装: `ILearningRateSchedule`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LinearWarmupSchedule(long warmupSteps, ILearningRateSchedule? after = null)` | Initializes a linear warmup schedule. / 線形ウォームアップスケジュールを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ILearningRateSchedule? After { get; }` | Gets the schedule applied after warmup completes, or `null` for constant multiplier 1. / ウォームアップ完了後に適用されるスケジュールを取得します（倍率 1 を維持する場合は `null`）。 |
| `long WarmupSteps { get; }` | Gets the number of linear warmup steps. / ウォームアップのステップ数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

## `class NAdam`

Implements the NAdam optimizer (Adam with Nesterov momentum and constant `β₁`). / Nesterov モーメンタムを組み込んだ NAdam オプティマイザーです（モーメンタム係数 `β₁` は一定）。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `NAdam(int dimension, NAdamOptions? options = null)` | Initializes a new `NAdam` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `NAdam` オプティマイザーを初期化します。 |

## `class NAdam<T>`

Updates a parameter set with the NAdam optimizer. / NAdam でパラメーター一式を更新します。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `NAdam(ParameterSet<T> parameters, NAdamOptions? options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

## `class NAdamOptions`

Configures options for `NAdam` and `NAdam` (default learning rate 0.002). / `NAdam` および `NAdam` の設定オプションを表します（基準学習率の既定値は 0.002）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `NAdamOptions()` | Initializes a new instance with default NAdam options. / 既定の NAdam 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Beta1 { get; init; }` | Gets or sets the exponential decay rate β₁ for the first-moment estimate. / 1次モーメント推定の指数移動平均係数 β₁ を取得または設定します。 |
| `double Beta2 { get; init; }` | Gets or sets the exponential decay rate β₂ for the second-moment estimate. / 2次モーメント推定の指数移動平均係数 β₂ を取得または設定します。 |
| `double Epsilon { get; init; }` | Gets or sets the numerical stability constant ε added to the denominator. / 分母に加算する数値安定化定数 ε を取得または設定します。 |

## `class RmsProp`

Implements the RMSProp optimizer with optional centering and momentum. / 中心化およびモーメンタムに対応した RMSProp オプティマイザーです。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `RmsProp(int dimension, RmsPropOptions? options = null)` | Initializes a new `RmsProp` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `RmsProp` オプティマイザーを初期化します。 |

## `class RmsProp<T>`

Updates a parameter set with RMSProp, with optional centering and momentum. / RMSProp でパラメーター一式を更新します。中心化とモーメンタムも使用できます。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `RmsProp(ParameterSet<T> parameters, RmsPropOptions? options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

## `class RmsPropOptions`

Configures options for `RmsProp` and `RmsProp` (default learning rate 0.001). / `RmsProp` および `RmsProp` の設定オプションを表します（基準学習率の既定値は 0.001）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `RmsPropOptions()` | Initializes a new instance with default RMSProp options. / 既定の RMSProp 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool Centered { get; init; }` | Gets or sets a value indicating whether to use centered RMSProp (normalizing by the estimated variance `s − m²`). / 勾配の移動平均を引いた分散推定値 `s − m²` で正規化する中心化 RMSProp を使用するかどうかを取得または設定します。 |
| `double Decay { get; init; }` | Gets or sets the exponential moving average decay factor ρ for squared gradients. / 勾配二乗の指数移動平均係数 ρ を取得または設定します。 |
| `double Epsilon { get; init; }` | Gets or sets the numerical stability constant ε added to the denominator. / 分母に加算する数値安定化定数 ε を取得または設定します。 |
| `double Momentum { get; init; }` | Gets or sets the momentum coefficient μ. / モーメンタム係数 μ を取得または設定します。 |

## `class StepDecaySchedule`

Implements a step decay learning-rate schedule `γ^⌊t / s⌋`. / 一定間隔ごとに倍率を掛けるステップ減衰スケジュール `γ^⌊t / s⌋` を表します。

- 継承・実装: `ILearningRateSchedule`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `StepDecaySchedule(long stepSize, double factor)` | Initializes a step decay schedule. / ステップ減衰スケジュールを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Factor { get; }` | Gets the decay factor applied at each interval. / 間隔ごとに掛ける倍率を取得します。 |
| `long StepSize { get; }` | Gets the number of steps between multiplier drops. / 倍率を減衰させる間隔を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

## `class StochasticGradientDescent`

Implements stochastic gradient descent (SGD) with optional classical or Nesterov momentum. / モーメンタム（Polyak 型および Nesterov 型）に対応した確率的勾配降下法（SGD）オプティマイザーです。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `StochasticGradientDescent(int dimension, StochasticGradientDescentOptions? options = null)` | Initializes a new `StochasticGradientDescent` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `StochasticGradientDescent` オプティマイザーを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Momentum { get; }` | Gets the momentum coefficient μ. / モーメンタム係数 μ を取得します。 |
| `bool Nesterov { get; }` | Gets a value indicating whether Nesterov momentum is active. / Nesterov モーメンタムが有効かどうかを取得します。 |

## `class StochasticGradientDescent<T>`

Updates a parameter set with stochastic gradient descent, with optional momentum. / 確率的勾配降下法でパラメーター一式を更新します。モーメンタムも使用できます。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `StochasticGradientDescent(ParameterSet<T> parameters, StochasticGradientDescentOptions? options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Momentum { get; }` | Gets the momentum coefficient μ. / モーメンタム係数 μ を取得します。 |
| `bool Nesterov { get; }` | Gets a value indicating whether Nesterov momentum is active. / Nesterov モーメンタムが有効かどうかを取得します。 |

## `class StochasticGradientDescentOptions`

Configures options for `StochasticGradientDescent` and `StochasticGradientDescent` (default learning rate 0.01). / `StochasticGradientDescent` および `StochasticGradientDescent` の設定オプションを表します（基準学習率の既定値は 0.01）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `StochasticGradientDescentOptions()` | Initializes a new instance with default SGD options. / 既定の SGD 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Momentum { get; init; }` | Gets or sets the momentum coefficient μ. / モーメンタム係数 μ を取得または設定します。 |
| `bool Nesterov { get; init; }` | Gets or sets a value indicating whether Nesterov momentum is enabled. / Nesterov モーメンタムを使用するかどうかを取得または設定します。 |

## `abstract class StochasticGradientOptimizer`

Provides a base class for stochastic gradient optimizers that update parameters from supplied gradients. / 与えられた勾配からパラメーターを更新する確率的勾配法オプティマイザーの基底クラスです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double CurrentLearningRate { get; }` | Gets the effective learning rate that will be used on the next `Step` (`LearningRate` multiplied by the schedule multiplier). / 次の `Step` で使用される実効学習率（`LearningRate` × スケジュール倍率）を取得します。 |
| `int Dimension { get; }` | Gets the number of parameters. / パラメーターの数を取得します。 |
| `double LearningRate { get; set; }` | Gets or sets the base learning rate (may be modified between steps). / 基準学習率を取得または設定します（更新の合間に変更できます）。 |
| `ILearningRateSchedule? Schedule { get; }` | Gets the learning-rate schedule, or `null` if constant. / 学習率スケジュールを取得します（一定の場合は `null`）。 |
| `long StepCount { get; }` | Gets the number of updates performed so far (reset to 0 by `Reset`). / これまでに行った更新回数を取得します（`Reset` で 0 に戻ります）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MinimizationResult Minimize(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> objective, ReadOnlySpan<double> initialPoint, int maxIterations, double gradientTolerance = 0, CancellationToken cancellationToken = default)` | Minimizes a delegate objective function for up to `maxIterations` updates. / デリゲート目的関数を評価しながら、最大 `maxIterations` 回の更新で最小化します。 |
| `MinimizationResult Minimize<TObjective>(TObjective objective, ReadOnlySpan<double> initialPoint, int maxIterations, double gradientTolerance = 0, CancellationToken cancellationToken = default)` | Minimizes a differentiable objective function for up to `maxIterations` updates. / 微分可能な目的関数を評価しながら、最大 `maxIterations` 回の更新で最小化します。 |
| `void Reset()` | Resets the step count and all internal optimizer state (such as moment estimates). / 更新回数とオプティマイザーの内部状態（モーメントなど）を初期化します。 |
| `void Step(VectorSpan<double> parameters, ReadOnlyVectorSpan<double> gradient)` | Performs a single in-place parameter update using the specified gradient. / 指定した勾配を用いてパラメーターをインプレースで1回更新します。 |

## `abstract class StochasticGradientOptimizer<T>`

Updates a fixed set of learnable parameters using their accumulated gradients. / 蓄積された勾配を使用して、初期化時に指定した学習パラメーターを更新します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double CurrentLearningRate { get; }` | Gets the learning rate for the next update, including the schedule multiplier. / 学習率スケジュールの倍率を反映した次回の学習率を取得します。 |
| `long Dimension { get; }` | Gets the total number of parameter elements. / パラメーターの総要素数を取得します。 |
| `double LearningRate { get; set; }` | Gets or sets the base learning rate. / 学習率スケジュールを適用する前の基準学習率を取得または設定します。 |
| `ParameterSet<T> Parameters { get; }` | Gets the parameter set bound to this optimizer. / このオプティマイザーが更新するパラメーター一式を取得します。 |
| `ILearningRateSchedule? Schedule { get; }` | Gets the learning rate schedule, or `null` for a constant learning rate. / 学習率スケジュールを取得します。固定の学習率の場合は `null` です。 |
| `long StepCount { get; }` | Gets the number of completed updates since initialization or the last reset. / 初期化または直近のリセットからの更新回数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Reset()` | Resets the update count and optimizer state. / 更新回数とモーメントなどのオプティマイザーの状態を初期化します。 |
| `void Step()` | Updates all bound parameter values in place using their accumulated gradients. / 蓄積された勾配に基づき、パラメーターの値をまとめてインプレースで更新します。 |

## `abstract class StochasticGradientOptions`

Provides common configuration options for stochastic gradient optimizers. / 確率的勾配法オプティマイザーに共通する設定オプションの基底クラスです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool DecoupledWeightDecay { get; init; }` | Gets or sets a value indicating whether weight decay is decoupled from the gradient update (as in AdamW). / 重み減衰を勾配更新から切り離して適用するかどうか（AdamW 方式）を取得または設定します。 |
| `double? GradientClipNorm { get; init; }` | Gets or sets the optional maximum Euclidean norm for gradient clipping. / 勾配クリッピングにおける L2 ノルム上限を取得または設定します。 |
| `double LearningRate { get; init; }` | Gets or sets the base learning rate η. / 基準学習率 η を取得または設定します。 |
| `ILearningRateSchedule? Schedule { get; init; }` | Gets or sets the optional learning-rate schedule. / 学習率スケジュールを取得または設定します。 |
| `double WeightDecay { get; init; }` | Gets or sets the weight decay coefficient λ. / 重み減衰係数 λ を取得または設定します。 |

