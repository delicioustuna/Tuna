# Tuna.Optimization.Gradient API リファレンス

[API リファレンス一覧に戻る](README.md)

> `(+N overloads)` は `Vector` / `VectorSpan` / `ReadOnlyVectorSpan` 等のコンテナ・ビュー組み合わせや `double` / `float` 固定型オーバーロードの省略を表します。
> `ReadOnlyVectorSpan<T>`・`ReadOnlyMatrixSpan<T>`・`ReadOnlyTensorSpan<T>`（および書き込み用の `VectorSpan<T>`・`MatrixSpan<T>`・`TensorSpan<T>`）を受け取る引数には、暗黙の型変換により `Vector<T>`・`Matrix<T>`・`Tensor<T>` をそのまま渡せます（ジェネリックメソッドでスカラー引数を併せて渡す場合は、ユーザー定義の暗黙変換から型引数が推論されないため、スカラーの型を要素型に合わせるか型引数を明示してください。例: `XMath.Add(v, 1.0)` または `XMath.Add<double>(v, 1)`）。

## 公開型一覧

- `Tuna.Optimization.Gradient` (4 型): [`Lbfgs`](#class-lbfgs), [`LbfgsB`](#class-lbfgsb), [`LbfgsOptions`](#class-lbfgsoptions), [`LineSearchMinimizer`](#abstract-class-linesearchminimizer)

## `class Lbfgs`

Minimizes an unconstrained differentiable objective function using the L-BFGS method. / L-BFGS 法を用いて無制約の微分可能な目的関数を最小化します。

- 継承・実装: `LineSearchMinimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Lbfgs(int dimension, LbfgsOptions? options = null)` | Initializes a new L-BFGS minimizer for the specified problem dimension. / 指定した次元に対する L-BFGS オプティマイザーを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int HistoryCount { get; }` | Gets the number of curvature pairs currently stored in history. / 現在履歴に保持している曲率ペアの数を取得します。 |
| `int HistorySize { get; }` | Gets the maximum number of curvature pairs retained in history. / 履歴に保持する曲率ペアの最大数 `m` を取得します。 |

## `class LbfgsB`

Minimizes a differentiable objective function subject to simple box bounds using the L-BFGS-B method. / L-BFGS-B 法を用いて上下限のボックス制約を持つ微分可能な目的関数を最小化します。

- 継承・実装: `LineSearchMinimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LbfgsB(ReadOnlySpan<double> lowerBounds, ReadOnlySpan<double> upperBounds, LbfgsOptions? options = null)` | Initializes a new L-BFGS-B minimizer over the box `[lowerBounds[i], upperBounds[i]]`. / ボックス領域 `[lowerBounds[i], upperBounds[i]]` 上で最小化を行う L-BFGS-B オプティマイザーを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int HistoryCount { get; }` | Gets the number of curvature pairs currently stored in history. / 現在履歴に保持している曲率ペアの数を取得します。 |
| `int HistorySize { get; }` | Gets the maximum number of curvature pairs retained in history. / 履歴に保持する曲率ペアの最大数 `m` を取得します。 |
| `ReadOnlySpan<double> LowerBounds { get; }` | Gets the lower bounds for each variable. / 各変数の下限を取得します。 |
| `ReadOnlySpan<double> UpperBounds { get; }` | Gets the upper bounds for each variable. / 各変数の上限を取得します。 |

## `class LbfgsOptions`

Configures options for `Lbfgs` and `LbfgsB`. / `Lbfgs` および `LbfgsB` の設定オプションを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LbfgsOptions()` | Initializes a new instance with default L-BFGS / L-BFGS-B options. / 既定の L-BFGS / L-BFGS-B 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Curvature { get; init; }` | Gets or sets the curvature coefficient η for the strong Wolfe condition `\|φ′(α)\| ≤ η\|φ′(0)\|`. / 直線探索の強 Wolfe 曲率条件 `\|φ′(α)\| ≤ η\|φ′(0)\|` の係数 η を取得または設定します。 |
| `double FunctionTolerance { get; init; }` | Gets or sets the convergence tolerance on the relative decrease in the objective value per iteration. / 1反復あたりの目的関数値の相対減少に対する収束許容誤差を取得または設定します。 |
| `double GradientTolerance { get; init; }` | Gets or sets the convergence tolerance on the infinity norm of the gradient (or projected gradient for `LbfgsB`). / 勾配（`LbfgsB` では射影勾配）の最大ノルムに対する収束許容誤差を取得または設定します。 |
| `int HistorySize { get; init; }` | Gets or sets the maximum number of curvature pairs `(s, y)` retained in history. / 履歴として保持する曲率ペア `(s, y)` の最大数 `m` を取得または設定します。 |
| `long? MaxEvaluations { get; init; }` | Gets or sets the optional maximum number of objective function evaluations. / 目的関数の評価回数の上限を取得または設定します。 |
| `int MaxIterations { get; init; }` | Gets or sets the maximum number of iterations. / 反復回数の上限を取得または設定します。 |
| `int MaxLineSearchEvaluations { get; init; }` | Gets or sets the maximum number of objective evaluations allowed in a single line search. / 1回の直線探索で許容する目的関数評価回数の上限を取得または設定します。 |
| `double? StepTolerance { get; init; }` | Gets or sets the optional convergence tolerance on the relative step size per iteration. / 1 反復あたりの点の相対移動量に対する収束許容誤差を取得または設定します。 |
| `double SufficientDecrease { get; init; }` | Gets or sets the sufficient decrease (Armijo) coefficient μ used by the line search. / 直線探索の十分減少（Armijo）条件の係数 μ を取得または設定します。 |

## `abstract class LineSearchMinimizer`

Provides a base class for gradient-based minimizers using line search. / 勾配と直線探索を用いて目的関数を最小化するオプティマイザーの基底クラスです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the number of variables. / 変数の数を取得します。 |
| `long Evaluations { get; }` | Gets the total number of objective evaluations. / 目的関数の総評価回数を取得します。 |
| `ReadOnlyVectorSpan<double> Gradient { get; }` | Gets the gradient at the current iterate. / 現在の反復点における勾配を取得します。 |
| `double GradientNorm { get; }` | Gets the infinity norm of the gradient (or projected gradient `x − P(x − ∇f)` for `LbfgsB`) at the current iterate. / 現在の反復点における勾配（`LbfgsB` では射影勾配 `x − P(x − ∇f)`）の最大ノルムを取得します。 |
| `bool IsFinished { get; }` | Gets a value indicating whether minimization has terminated. / 最小化が終了したかどうかを取得します。 |
| `int Iterations { get; }` | Gets the number of completed iterations (accepted steps). / 反復回数（採用したステップ数）を取得します。 |
| `ReadOnlyVectorSpan<double> Point { get; }` | Gets the current iterate. / 現在の反復点を取得します。 |
| `MinimizationTermination Termination { get; }` | Gets the reason minimization terminated. / 最小化の終了理由を取得します。 |
| `double Value { get; }` | Gets the objective value at the current iterate. / 現在の反復点における目的関数値を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyVectorSpan<double> Ask()` | Returns the next trial point to evaluate. / 次に評価する試行点を取得します。 |
| `MinimizationResult GetResult()` | Gets a snapshot of the current minimization result. / 現在の最小化結果のスナップショットを取得します。 |
| `MinimizationResult Minimize(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> objective, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the specified delegate objective function starting from `initialPoint`. / 指定した初期点からデリゲート目的関数を最小化します。 |
| `MinimizationResult Minimize<TObjective>(TObjective objective, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the specified differentiable objective function starting from `initialPoint`. / 指定した初期点から微分可能な目的関数を最小化します。 |
| `void Start(ReadOnlySpan<double> initialPoint)` | Starts a new minimization run from the specified initial point. / 指定した初期点から新しい最小化を開始します。 |
| `void Tell(double value, ReadOnlyVectorSpan<double> gradient)` | Reports the objective value and gradient for the trial point returned by `Ask` and advances the solver. / `Ask` が返した試行点での目的関数値と勾配を報告し、探索を進めます。 |

