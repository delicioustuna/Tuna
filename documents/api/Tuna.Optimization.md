# Tuna.Optimization API リファレンス

[API リファレンス一覧に戻る](README.md)

> `(+N overloads)` は `Vector` / `VectorSpan` / `ReadOnlyVectorSpan` 等のコンテナ・ビュー組み合わせや `double` / `float` 固定型オーバーロードの省略を表します。
> `ReadOnlyVectorSpan<T>`・`ReadOnlyMatrixSpan<T>`・`ReadOnlyTensorSpan<T>`（および書き込み用の `VectorSpan<T>`・`MatrixSpan<T>`・`TensorSpan<T>`）を受け取る引数には、暗黙の型変換により `Vector<T>`・`Matrix<T>`・`Tensor<T>` をそのまま渡せます（ジェネリックメソッドでスカラー引数を併せて渡す場合は、ユーザー定義の暗黙変換から型引数が推論されないため、スカラーの型を要素型に合わせるか型引数を明示してください。例: `XMath.Add(v, 1.0)` または `XMath.Add<double>(v, 1)`）。

## 公開型一覧

- `Tuna.Optimization` (6 型): [`FiniteDifferenceGradient`](#class-finitedifferencegradient), [`GradientCheck`](#static-class-gradientcheck), [`IDifferentiableObjectiveFunction`](#interface-idifferentiableobjectivefunction), [`IObjectiveFunction`](#interface-iobjectivefunction), [`MinimizationResult`](#class-minimizationresult), [`MinimizationTermination`](#enum-minimizationtermination)

## `class FiniteDifferenceGradient`

Approximates the gradient of a value-only objective function using finite differences. / 値のみを返す目的関数に対し、有限差分で勾配を近似するラッパーです。

- 継承・実装: `IDifferentiableObjectiveFunction`, `IObjectiveFunction`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `FiniteDifferenceGradient(Func<ReadOnlyVectorSpan<double>, double> function, int dimension, ReadOnlySpan<double> lowerBounds = default, ReadOnlySpan<double> upperBounds = default)` | Initializes a new instance that approximates the gradient of a delegate objective function. / デリゲートで与えた目的関数の勾配を有限差分で近似するインスタンスを初期化します。 |
| `FiniteDifferenceGradient(IObjectiveFunction objective, int dimension, ReadOnlySpan<double> lowerBounds = default, ReadOnlySpan<double> upperBounds = default)` | Initializes a new instance that approximates the gradient of an `IObjectiveFunction`. / `IObjectiveFunction` の勾配を有限差分で近似するインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the number of variables. / 変数の数を取得します。 |
| `long FunctionEvaluations { get; }` | Gets the total number of evaluations performed on the wrapped objective, including value-only evaluations. / ラップした目的関数の評価回数（値のみの評価を含む）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the wrapped objective function at the specified point. / 指定した点でラップした目的関数を評価します。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x, VectorSpan<double> gradient)` | Evaluates the wrapped objective function at the specified point and writes its finite-difference gradient approximation. / 指定した点で目的関数を評価し、有限差分で近似した勾配を書き込みます。 |

## `static class GradientCheck`

Provides utilities for verifying analytic gradients against finite-difference approximations. / 解析勾配を有限差分近似と照合して検証するためのユーティリティを提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static double MaximumError<TObjective>(TObjective objective, ReadOnlySpan<double> x)` | Compares the analytic gradient of an objective function against a central finite-difference approximation at the specified point. / 指定した点で目的関数の解析勾配と中心差分近似を比較します。 |
| `static double MaximumError(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> objective, ReadOnlySpan<double> x)` | Compares the analytic gradient of a delegate objective function against a central finite-difference approximation at the specified point. / 指定した点でデリゲート目的関数の解析勾配と中心差分近似を比較します。 |

## `interface IDifferentiableObjectiveFunction`

Represents a differentiable objective function to minimize over ℝⁿ. / ℝⁿ 上で最小化する、勾配を計算できる目的関数を表します。

- 継承・実装: `IObjectiveFunction`

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(ReadOnlyVectorSpan<double> x, VectorSpan<double> gradient)` | Evaluates the objective function at the specified point and writes its gradient. / 指定した点で目的関数を評価し、勾配を書き込みます。 |

## `interface IObjectiveFunction`

Represents an objective function to minimize over ℝⁿ. / ℝⁿ 上で最小化する目的関数を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the objective function at the specified point. / 指定した点で目的関数を評価します。 |

## `class MinimizationResult`

Represents the result of a minimization run. / 最小化の実行結果を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool Converged { get; }` | Gets a value indicating whether minimization terminated by satisfying a convergence tolerance. / 収束許容誤差の条件を満たして終了したかどうかを取得します。 |
| `long Evaluations { get; }` | Gets the total number of objective evaluations. / 目的関数の評価回数を取得します。 |
| `double GradientNorm { get; }` | Gets the infinity norm of the gradient (or projected gradient for bound-constrained problems) at `Point`; for `Fista` the gradient mapping, and for `Gist` the stationarity residual. / `Point` における勾配（範囲制約付き問題では射影勾配）の最大ノルムを取得します。`Fista` では勾配写像の最大ノルム、`Gist` では停留残差です。 |
| `int Iterations { get; }` | Gets the number of completed iterations (accepted steps). / 反復回数（採用したステップ数）を取得します。 |
| `Vector<double> Point { get; }` | Gets the solution point. / 解の点を取得します。 |
| `MinimizationTermination Termination { get; }` | Gets the reason minimization terminated. / 終了理由を取得します。 |
| `double Value { get; }` | Gets the objective value at `Point`. / `Point` における目的関数値を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `string ToString()` | Returns a string containing the objective value, gradient norm, iteration and evaluation counts, and termination reason. / 目的関数値、勾配ノルム、反復回数、評価回数、および終了理由を含む文字列を返します。 |

## `enum MinimizationTermination`

Specifies the reason a gradient-based or proximal minimization terminated. / 勾配法または近接最適化手法の終了理由を表します。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `None` | The optimizer has not terminated yet. / まだ終了していません。 |
| `GradientTolerance` | The infinity norm of the gradient (or projected gradient for bound-constrained problems) fell within tolerance. For proximal methods, the measured quantity is the gradient mapping (`Fista`) or the stationarity residual (`Gist`). / 勾配（範囲制約付き問題では射影勾配）の最大ノルムが許容誤差以下になりました。近接勾配法では、勾配写像の最大ノルム（`Fista`）または停留残差（`Gist`）で判定します。 |
| `FunctionTolerance` | The relative decrease in the objective value over one iteration fell within tolerance. / 1反復あたりの目的関数値の相対的な減少量が許容誤差以下になりました。 |
| `StepTolerance` | The relative step size between consecutive iterates fell within tolerance. / 1 反復あたりの点の相対移動量が許容誤差以下になりました。 |
| `ResidualTolerance` | Both primal and dual residuals of ADMM fell within tolerance. / ADMM の主残差と双対残差がともに許容誤差以下になりました。 |
| `MaxIterations` | The maximum number of iterations was reached. / 反復回数が上限に達しました。 |
| `MaxEvaluations` | The maximum number of objective evaluations was reached. / 目的関数の評価回数が上限に達しました。 |
| `LineSearchFailed` | Line search failed to find a step length satisfying the acceptance conditions (including finite-precision stagnation or gradient inconsistency). / 直線探索が条件を満たすステップ幅を見つけられませんでした（有限精度での停滞や、勾配と関数値変化の不整合を含みます）。 |
| `NonFiniteValue` | An objective value, gradient, or intermediate evaluation was non-finite. / 目的関数値や勾配などの評価値が有限値ではありませんでした。 |

