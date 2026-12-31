# Tuna.Optimization.Proximal API リファレンス

[API リファレンス一覧に戻る](README.md)

> `(+N overloads)` は `Vector` / `VectorSpan` / `ReadOnlyVectorSpan` 等のコンテナ・ビュー組み合わせや `double` / `float` 固定型オーバーロードの省略を表します。
> `ReadOnlyVectorSpan<T>`・`ReadOnlyMatrixSpan<T>`・`ReadOnlyTensorSpan<T>`（および書き込み用の `VectorSpan<T>`・`MatrixSpan<T>`・`TensorSpan<T>`）を受け取る引数には、暗黙の型変換により `Vector<T>`・`Matrix<T>`・`Tensor<T>` をそのまま渡せます（ジェネリックメソッドでスカラー引数を併せて渡す場合は、ユーザー定義の暗黙変換から型引数が推論されないため、スカラーの型を要素型に合わせるか型引数を明示してください。例: `XMath.Add(v, 1.0)` または `XMath.Add<double>(v, 1)`）。

## 公開型一覧

- `Tuna.Optimization.Proximal` (25 型): [`Admm`](#class-admm), [`AdmmOptions`](#class-admmoptions), [`AdmmResult`](#class-admmresult), [`BoxConstraint`](#class-boxconstraint), [`CappedL1Penalty`](#class-cappedl1penalty), [`ElasticNetPenalty`](#class-elasticnetpenalty), [`Fista`](#class-fista), [`FistaOptions`](#class-fistaoptions), [`Gist`](#class-gist), [`GistOptions`](#class-gistoptions), [`GroupLassoPenalty`](#class-grouplassopenalty), [`IAdmmSubproblem`](#interface-iadmmsubproblem), [`IProximalOperator`](#interface-iproximaloperator), [`L1BallConstraint`](#class-l1ballconstraint), [`L1Penalty`](#class-l1penalty), [`L2BallConstraint`](#class-l2ballconstraint), [`L2NormPenalty`](#class-l2normpenalty), [`LeastSquaresObjective`](#class-leastsquaresobjective), [`McpPenalty`](#class-mcppenalty), [`NonNegativeConstraint`](#class-nonnegativeconstraint), [`QuadraticAdmmSubproblem`](#class-quadraticadmmsubproblem), [`QuadraticObjective`](#class-quadraticobjective), [`ScadPenalty`](#class-scadpenalty), [`SimplexConstraint`](#class-simplexconstraint), [`ZeroFunction`](#class-zerofunction)

## `class Admm`

Minimizes the sum of convex functions `f(x) + g(z)` subject to `Dx = z` using ADMM. / ADMM を用いて制約 `Dx = z` の下で凸関数の和 `f(x) + g(z)` を最小化します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Admm(AdmmOptions? options = null)` | Initializes a new ADMM solver with the specified options. / 指定した設定で ADMM ソルバーを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `AdmmResult Minimize<TF, TG>(TF f, TG g, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Solves the consensus-form problem `min f(x) + g(z)` subject to `x = z`. / 合意形式の最適化問題 `min f(x) + g(z)`（`x = z`）を解きます。 |
| `AdmmResult Minimize<TG>(IAdmmSubproblem f, TG g, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Solves the splitting-form problem `min f(x) + g(z)` subject to `Dx = z`. / 分割形式の最適化問題 `min f(x) + g(z)`（`Dx = z`）を解きます。 |

## `class AdmmOptions`

Configures options for `Admm`. / `Admm` の設定オプションを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdmmOptions()` | Initializes a new instance with default ADMM options. / 既定の ADMM 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double AbsoluteTolerance { get; init; }` | Gets or sets the absolute residual stopping tolerance `ε_abs`. / 残差停止条件の絶対許容誤差 `ε_abs` を取得または設定します。 |
| `bool AdaptivePenalty { get; init; }` | Gets or sets a value indicating whether ρ is adaptively adjusted based on the primal-to-dual residual ratio. / 主残差と双対残差の比に応じて罰則係数 ρ を適応的に調整するかどうかを取得または設定します。 |
| `int MaxIterations { get; init; }` | Gets or sets the maximum number of iterations. / 反復回数の上限を取得または設定します。 |
| `int MaxPenaltyUpdates { get; init; }` | Gets or sets the maximum number of adaptive ρ updates allowed. / 罰則係数 ρ の適応更新回数の上限を取得または設定します。 |
| `double OverRelaxation { get; init; }` | Gets or sets the over-relaxation parameter α. / 過緩和係数 α を取得または設定します。 |
| `double Penalty { get; init; }` | Gets or sets the initial augmented Lagrangian penalty parameter ρ. / 拡張ラグランジュ法の罰則係数 ρ の初期値を取得または設定します。 |
| `double PenaltyBalance { get; init; }` | Gets or sets the residual ratio threshold μ triggering a ρ update. / 罰則係数 ρ を更新する残差比のしきい値 μ を取得または設定します。 |
| `double PenaltyFactor { get; init; }` | Gets or sets the multiplicative scaling factor τ applied when adjusting ρ. / 罰則係数 ρ の調整時に掛けたり割ったりする倍率 τ を取得または設定します。 |
| `double RelativeTolerance { get; init; }` | Gets or sets the relative residual stopping tolerance `ε_rel`. / 残差停止条件の相対許容誤差 `ε_rel` を取得または設定します。 |

## `class AdmmResult`

Represents the result of an `Admm` minimization run. / `Admm` による最小化の実行結果を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool Converged { get; }` | Gets a value indicating whether ADMM terminated by satisfying the residual tolerances. / 残差の許容誤差を満たして収束したかどうかを取得します。 |
| `double DualResidual { get; }` | Gets the Euclidean norm of the dual residual `‖ρDᵀ(z − z_old)‖₂`. / 双対残差の L2 ノルム `‖ρDᵀ(z − z_old)‖₂` を取得します。 |
| `int Iterations { get; }` | Gets the number of completed iterations. / 完了した反復回数を取得します。 |
| `double Penalty { get; }` | Gets the final penalty parameter ρ. / 最終的な罰則係数 ρ を取得します。 |
| `double PrimalResidual { get; }` | Gets the Euclidean norm of the primal residual `‖Dx − z‖₂` (or `‖x − z‖₂` in consensus form). / 主残差の L2 ノルム `‖Dx − z‖₂`（合意形式では `‖x − z‖₂`）を取得します。 |
| `Vector<double> ScaledDual { get; }` | Gets the final scaled dual variable `u = y / ρ` (the Lagrange multiplier is `ρu`). / 最終スケール化双対変数 `u = y / ρ` を取得します（ラグランジュ乗数は `ρu`）。 |
| `MinimizationTermination Termination { get; }` | Gets the termination reason (`MinimizationTermination.ResidualTolerance`, `MinimizationTermination.MaxIterations`, or `MinimizationTermination.NonFiniteValue`). / 終了理由（`MinimizationTermination.ResidualTolerance`、`MinimizationTermination.MaxIterations`、または `MinimizationTermination.NonFiniteValue`）を取得します。 |
| `double Value { get; }` | Gets the composite objective value `f(x) + g(z)`. / 複合目的関数値 `f(x) + g(z)` を取得します。 |
| `Vector<double> X { get; }` | Gets the final primal iterate `x`. / 最終主変数 `x` を取得します。 |
| `Vector<double> Z { get; }` | Gets the final split variable `z`, which lies in the domain of `g` as the output of its proximal operator. / 最終分割変数 `z` を取得します（`g` の近接写像の出力のため `g` の定義域内に属します）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `string ToString()` | Returns a string containing the objective value, residuals, penalty parameter, iteration count, and termination reason. / 目的関数値、残差、罰則係数、反復回数、および終了理由を含む文字列を返します。 |

## `class BoxConstraint`

Represents the indicator function of a box constraint `{x | l ≤ x ≤ u}`. / ボックス制約 `{x | l ≤ x ≤ u}` の指示関数を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `BoxConstraint(ReadOnlySpan<double> lowerBounds, ReadOnlySpan<double> upperBounds)` | Initializes a box constraint from componentwise lower and upper bounds. / 成分ごとの下限および上限からボックス制約を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlySpan<double> LowerBounds { get; }` | Gets the lower bounds for each component. / 各成分の下限を取得します。 |
| `ReadOnlySpan<double> UpperBounds { get; }` | Gets the upper bounds for each component. / 各成分の上限を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class CappedL1Penalty`

Represents the capped L1 penalty `h(x) = λ Σ min(|xᵢ|, θ)` (Zhang 2010). / Capped L1 罰則 `h(x) = λ Σ min(|xᵢ|, θ)` を表します（Zhang 2010）。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `CappedL1Penalty(double lambda, double theta)` | Initializes a capped L1 penalty with the specified regularization strength and cap. / 指定した正則化係数と上限で Capped L1 罰則を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool IsConvex { get; }` | Gets a value indicating whether `h` is convex. / `h` が凸関数かどうかを取得します。 |
| `double Lambda { get; }` | Gets the regularization strength λ. / 正則化係数 λ を取得します。 |
| `double Theta { get; }` | Gets the cap θ. / 上限 θ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class ElasticNetPenalty`

Represents the elastic net penalty `h(x) = λ₁‖x‖₁ + (λ₂/2)‖x‖₂²`. / Elastic Net 罰則 `h(x) = λ₁‖x‖₁ + (λ₂/2)‖x‖₂²` を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ElasticNetPenalty(double l1, double l2)` | Initializes an elastic net penalty with the specified L1 and squared-L2 coefficients. / 指定した L1 係数および L2 二乗係数で Elastic Net 罰則を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double L1 { get; }` | Gets the L1 coefficient λ₁. / L1 係数 λ₁ を取得します。 |
| `double L2 { get; }` | Gets the squared-L2 coefficient λ₂. / L2 二乗係数 λ₂ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class Fista`

Minimizes the sum of a smooth convex function and a proximable convex function using FISTA. / FISTA を用いて、滑らかな凸関数と近接写像を持つ凸関数の和を最小化します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Fista(FistaOptions? options = null)` | Initializes a new FISTA solver with the specified options. / 指定した設定で FISTA ソルバーを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double LastStep { get; }` | Gets the final step size `t` used in the most recent call to `Minimize` (`1/t` estimates the Lipschitz constant). / 直近の `Minimize` 呼び出しで使用した最終ステップ幅 `t`（`1/t` がリプシッツ定数の推定値）を取得します。 |
| `int Restarts { get; }` | Gets the number of adaptive momentum restarts performed in the most recent call to `Minimize`. / 直近の `Minimize` 呼び出しで行われた適応的リスタートの回数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MinimizationResult Minimize<TSmooth, TProximal>(TSmooth smooth, TProximal proximal, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the composite objective `f(x) + h(x)`. / 複合目的関数 `f(x) + h(x)` を最小化します。 |
| `MinimizationResult Minimize<TProximal>(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> smooth, TProximal proximal, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the composite objective `f(x) + h(x)` using a delegate for the smooth term. / 滑らかな項をデリゲートで指定して複合目的関数 `f(x) + h(x)` を最小化します。 |

## `class FistaOptions`

Configures options for `Fista`. / `Fista` の設定オプションを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `FistaOptions()` | Initializes a new instance with default FISTA options. / 既定の FISTA 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool AdaptiveRestart { get; init; }` | Gets or sets a value indicating whether gradient-based adaptive momentum restart (O'Donoghue & Candès 2015) is enabled. / 勾配に基づく適応的リスタート（O'Donoghue & Candès 2015）を有効にするかどうかを取得または設定します。 |
| `double BacktrackingFactor { get; init; }` | Gets or sets the multiplicative step-size shrinkage factor used during backtracking. / バックトラッキング時にステップ幅へ掛ける縮小倍率を取得または設定します。 |
| `double GradientTolerance { get; init; }` | Gets or sets the convergence tolerance on the infinity norm of the gradient mapping `(y − x⁺) / t`. / 勾配写像 `(y − x⁺) / t` の最大ノルムに対する収束許容誤差を取得または設定します。 |
| `double? InitialStep { get; init; }` | Gets or sets the optional initial proximal gradient step size. / 近接勾配法の初期ステップ幅を取得または設定します。 |
| `long? MaxEvaluations { get; init; }` | Gets or sets the optional maximum number of evaluations of the smooth term. / 滑らかな項の評価回数の上限を取得または設定します。 |
| `int MaxIterations { get; init; }` | Gets or sets the maximum number of iterations. / 反復回数の上限を取得または設定します。 |

## `class Gist`

Minimizes the sum of a smooth function and a proximable function, either of which may be nonconvex, using GIST (Gong et al. 2013). / GIST（Gong et al. 2013）を用いて、滑らかな関数と近接写像を持つ関数の和を最小化します。どちらの項も非凸で構いません。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Gist(GistOptions? options = null)` | Initializes a new GIST solver with the specified options. / 指定した設定で GIST ソルバーを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MinimizationResult Minimize<TSmooth, TProximal>(TSmooth smooth, TProximal proximal, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the composite objective `F(x) = f(x) + h(x)`. / 複合目的関数 `F(x) = f(x) + h(x)` を最小化します。 |
| `MinimizationResult Minimize<TProximal>(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> smooth, TProximal proximal, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the composite objective `F(x) = f(x) + h(x)` using a delegate for the smooth term. / 滑らかな項をデリゲートで指定して複合目的関数 `F(x) = f(x) + h(x)` を最小化します。 |

## `class GistOptions`

Configures options for `Gist`. / `Gist` の設定オプションを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `GistOptions()` | Initializes a new instance with default GIST options. / 既定の GIST 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double BacktrackingFactor { get; init; }` | Gets or sets the multiplicative step-size shrinkage factor used during backtracking. / バックトラッキング時にステップ幅へ掛ける縮小倍率を取得または設定します。 |
| `double GradientTolerance { get; init; }` | Gets or sets the convergence tolerance on the stationarity residual at the new point `x⁺`. / 新しい点 `x⁺` における停留残差の収束許容誤差を取得または設定します。 |
| `double? InitialStep { get; init; }` | Gets or sets the optional step size of the first iteration. / 最初の反復のステップ幅を取得または設定します。 |
| `long? MaxEvaluations { get; init; }` | Gets or sets the optional maximum number of evaluations of the smooth term. / 滑らかな項の評価回数の上限を取得または設定します。 |
| `int MaxIterations { get; init; }` | Gets or sets the maximum number of iterations. / 反復回数の上限を取得または設定します。 |
| `double MaxStep { get; init; }` | Gets or sets the upper bound of the Barzilai–Borwein step size. / Barzilai–Borwein ステップ幅の上限を取得または設定します。 |
| `double MinStep { get; init; }` | Gets or sets the lower bound of the step size; the line search fails when backtracking would go below it. / ステップ幅の下限を取得または設定します。バックトラッキングでこれを下回る場合、直線探索は失敗します。 |
| `int NonmonotoneMemory { get; init; }` | Gets or sets the number of recent composite objective values whose maximum is the reference value `F_ref` of the nonmonotone line search. / 非単調直線探索の参照値 `F_ref` として最大値を取る、直近の複合目的関数値の個数を取得または設定します。 |
| `double SufficientDecrease { get; init; }` | Gets or sets the sufficient decrease parameter σ of the Armijo condition `F(x⁺) ≤ F_ref − σ‖x⁺ − x‖² / (2t)`. / Armijo 条件 `F(x⁺) ≤ F_ref − σ‖x⁺ − x‖² / (2t)` の十分減少パラメータ σ を取得または設定します。 |

## `class GroupLassoPenalty`

Represents the group lasso penalty over contiguous variable groups `h(x) = λ Σ_g √|g| ‖x_g‖₂`. / 連続する変数グループに対するグループ Lasso 罰則 `h(x) = λ Σ_g √|g| ‖x_g‖₂` を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `GroupLassoPenalty(double lambda, ReadOnlySpan<int> groupSizes)` | Initializes a group lasso penalty with contiguous groups of the specified sizes. / 先頭から順に指定したサイズで分割したグループに対するグループ Lasso 罰則を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int GroupCount { get; }` | Gets the number of groups. / グループ数を取得します。 |
| `double Lambda { get; }` | Gets the regularization strength λ. / 正則化係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `interface IAdmmSubproblem`

Represents the `x`-update subproblem `argmin_x [f(x) + (ρ/2)‖Dx − c‖²]` and linear coupling `D` (`p × n`) for splitting-form ADMM `f(x) + g(Dx)`. / 分割形式 ADMM `f(x) + g(Dx)` における `x` 更新部分問題 `argmin_x [f(x) + (ρ/2)‖Dx − c‖²]` と線形写像 `D`（`p × n`）を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int ConstraintCount { get; }` | Gets the dimension `p` of `z = Dx` (the number of rows of `D`). / 分割変数 `z = Dx` の次元 `p`（`D` の行数）を取得します。 |
| `int Dimension { get; }` | Gets the dimension `n` of the primal variable `x`. / 主変数 `x` の次元 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates `f(x)`. / `f(x)` を評価します。 |
| `void Multiply(ReadOnlyVectorSpan<double> x, VectorSpan<double> result)` | Computes `result = Dx`. / `result = Dx` を計算します。 |
| `void MultiplyTransposed(ReadOnlyVectorSpan<double> y, VectorSpan<double> result)` | Computes `result = Dᵀy`. / `result = Dᵀy` を計算します。 |
| `void Solve(ReadOnlyVectorSpan<double> target, double penalty, VectorSpan<double> x)` | Solves `argmin_x [f(x) + (ρ/2)‖Dx − target‖²]` and writes the solution to `x`. / `argmin_x [f(x) + (ρ/2)‖Dx − target‖²]` を解き、解を `x` に書き込みます。 |

## `interface IProximalOperator`

Represents a function `h` with a computable proximal operator, including convex functions, indicator functions of convex sets, and nonconvex penalties. / 近接写像を計算できる関数 `h`（凸関数、凸集合の指示関数、および非凸罰則を含む）を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool IsConvex { get; }` | Gets a value indicating whether `h` is convex. / `h` が凸関数かどうかを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class L1BallConstraint`

Represents the indicator function of the L1 ball `{x | ‖x‖₁ ≤ r}`. / L1 球 `{x | ‖x‖₁ ≤ r}` の指示関数を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `L1BallConstraint(double radius)` | Initializes an L1 ball constraint with the specified radius. / 指定した半径の L1 球制約を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Radius { get; }` | Gets the radius `r` of the L1 ball. / L1 球の半径 `r` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class L1Penalty`

Represents the (optionally weighted) L1 norm penalty `h(x) = λ Σ wᵢ|xᵢ|`. / L1 ノルム罰則 `h(x) = λ Σ wᵢ|xᵢ|` を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `L1Penalty(double lambda)` | Initializes an unweighted L1 penalty with uniform weight `lambda`. / すべての成分に共通の係数 `lambda` を適用する L1 罰則を初期化します。 |
| `L1Penalty(double lambda, ReadOnlySpan<double> weights)` | Initializes a weighted L1 penalty with componentwise weights `λwᵢ`. / 成分ごとの重み `λwᵢ` を持つ L1 罰則を初期化します。変数の次元は重みベクトルの長さで固定されます。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Lambda { get; }` | Gets the global regularization strength λ. / 全体の正則化係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class L2BallConstraint`

Represents the indicator function of the origin-centered L2 ball `{x | ‖x‖₂ ≤ r}`. / 原点を中心とする半径 `r` の L2 球 `{x | ‖x‖₂ ≤ r}` の指示関数を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `L2BallConstraint(double radius)` | Initializes an L2 ball constraint with the specified radius. / 指定した半径の L2 球制約を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Radius { get; }` | Gets the radius `r` of the L2 ball. / L2 球の半径 `r` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class L2NormPenalty`

Represents the unsquared L2 norm penalty `h(x) = λ‖x‖₂`. / 二乗しない L2 ノルム罰則 `h(x) = λ‖x‖₂` を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `L2NormPenalty(double lambda)` | Initializes an L2 norm penalty with coefficient `lambda`. / 指定した係数 `lambda` で L2 ノルム罰則を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Lambda { get; }` | Gets the regularization strength λ. / 正則化係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class LeastSquaresObjective`

Represents the least-squares objective `f(x) = ½‖Ax − b‖²`, usable as both a differentiable objective (such as for `Fista` or `Lbfgs`) and a proximal operator (such as for `Admm`). / 最小二乗目的関数 `f(x) = ½‖Ax − b‖²` を表します。微分可能な目的関数（`Fista` などの滑らかな項）としても、近接写像（`Admm` などの近接項）としても利用できます。

- 継承・実装: `IDifferentiableObjectiveFunction`, `IObjectiveFunction`, `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LeastSquaresObjective(Matrix<double> a, ReadOnlyVectorSpan<double> b)` | Initializes a least-squares objective `½‖Ax − b‖²`. / 最小二乗目的関数 `½‖Ax − b‖²` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the number of variables `n`. / 変数の数 `n` を取得します。 |
| `int Rows { get; }` | Gets the number of rows `m` of the matrix `A`. / 行列 `A` の行数 `m` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates `½‖Ax − b‖²` at `x`. / `x` における `½‖Ax − b‖²` を評価します。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x, VectorSpan<double> gradient)` | Evaluates `½‖Ax − b‖²` and writes its gradient `Aᵀ(Ax − b)` to `gradient`. / `½‖Ax − b‖²` を評価し、勾配 `Aᵀ(Ax − b)` を `gradient` に書き込みます。 |

## `class McpPenalty`

Represents the minimax concave penalty (MCP) `h(x) = Σ ρ(|xᵢ|)` with `ρ(z) = λz − z² / (2γ)` for `z ≤ γλ` and `γλ² / 2` otherwise (Zhang 2010). / Minimax Concave Penalty（MCP）`h(x) = Σ ρ(|xᵢ|)` を表します。`z ≤ γλ` で `ρ(z) = λz − z² / (2γ)`、それ以外で `γλ² / 2` です（Zhang 2010）。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `McpPenalty(double lambda, double gamma)` | Initializes a minimax concave penalty with the specified regularization strength and concavity. / 指定した正則化係数と凹性パラメータで MCP を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Gamma { get; }` | Gets the concavity parameter γ. / 凹性パラメータ γ を取得します。 |
| `bool IsConvex { get; }` | Gets a value indicating whether `h` is convex. / `h` が凸関数かどうかを取得します。 |
| `double Lambda { get; }` | Gets the regularization strength λ. / 正則化係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class NonNegativeConstraint`

Represents the indicator function of the non-negative orthant `{x | x ≥ 0}`. / 非負象限 `{x | x ≥ 0}` の指示関数を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `NonNegativeConstraint()` | Initializes a new instance of the `NonNegativeConstraint` class. / `NonNegativeConstraint` の新しいインスタンスを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class QuadraticAdmmSubproblem`

Represents a splitting-form ADMM subproblem for the quadratic term `f(x) = ½xᵀPx + qᵀx + c`. / 二次形式 `f(x) = ½xᵀPx + qᵀx + c` に対する分割形式 ADMM の部分問題を表します。

- 継承・実装: `IAdmmSubproblem`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `QuadraticAdmmSubproblem(Matrix<double> p, ReadOnlyVectorSpan<double> q, Matrix<double> d, double constant = 0)` | Initializes a quadratic ADMM subproblem for `½xᵀPx + qᵀx + c` with linear operator `D`. / 二次形式 `½xᵀPx + qᵀx + c` と線形写像 `D` から ADMM 部分問題を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int ConstraintCount { get; }` | Gets the dimension `p` of `z = Dx` (the number of rows of `D`). / 分割変数 `z = Dx` の次元 `p`（`D` の行数）を取得します。 |
| `int Dimension { get; }` | Gets the dimension `n` of the primal variable `x`. / 主変数 `x` の次元 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates `f(x)`. / `f(x)` を評価します。 |
| `static QuadraticAdmmSubproblem LeastSquares(Matrix<double> a, ReadOnlyVectorSpan<double> b, Matrix<double> d)` | Creates a quadratic ADMM subproblem for the least-squares term `½‖Ax − b‖²`. / 最小二乗項 `½‖Ax − b‖²` に対応する ADMM 部分問題（`P = AᵀA`、`q = −Aᵀb`、`c = ½‖b‖²`）を生成します。 |
| `void Multiply(ReadOnlyVectorSpan<double> x, VectorSpan<double> result)` | Computes `result = Dx`. / `result = Dx` を計算します。 |
| `void MultiplyTransposed(ReadOnlyVectorSpan<double> y, VectorSpan<double> result)` | Computes `result = Dᵀy`. / `result = Dᵀy` を計算します。 |
| `void Solve(ReadOnlyVectorSpan<double> target, double penalty, VectorSpan<double> x)` | Solves `argmin_x [f(x) + (ρ/2)‖Dx − target‖²]` and writes the solution to `x`. / `argmin_x [f(x) + (ρ/2)‖Dx − target‖²]` を解き、解を `x` に書き込みます。 |

## `class QuadraticObjective`

Represents the convex quadratic objective `f(x) = ½xᵀPx + qᵀx + c` for symmetric positive semidefinite `P`, usable as both a differentiable objective and a proximal operator. / 対称半正定値行列 `P` に対する二次形式目的関数 `f(x) = ½xᵀPx + qᵀx + c` を表します。微分可能な目的関数としても近接写像としても利用できます。

- 継承・実装: `IDifferentiableObjectiveFunction`, `IObjectiveFunction`, `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `QuadraticObjective(Matrix<double> p, ReadOnlyVectorSpan<double> q, double constant = 0)` | Initializes a quadratic objective `½xᵀPx + qᵀx + c`. / 二次形式目的関数 `½xᵀPx + qᵀx + c` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the number of variables `n`. / 変数の数 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates `½xᵀPx + qᵀx + c` at `x`. / `x` における `½xᵀPx + qᵀx + c` を評価します。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x, VectorSpan<double> gradient)` | Evaluates `½xᵀPx + qᵀx + c` and writes its gradient `Px + q` to `gradient`. / `½xᵀPx + qᵀx + c` を評価し、勾配 `Px + q` を `gradient` に書き込みます。 |

## `class ScadPenalty`

Represents the smoothly clipped absolute deviation (SCAD) penalty `h(x) = Σ ρ(|xᵢ|)` (Fan & Li 2001). / SCAD（Smoothly Clipped Absolute Deviation）罰則 `h(x) = Σ ρ(|xᵢ|)` を表します（Fan & Li 2001）。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ScadPenalty(double lambda, double a)` | Initializes a SCAD penalty with the specified regularization strength and shape parameter. / 指定した正則化係数と形状パラメータで SCAD 罰則を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double A { get; }` | Gets the shape parameter `a`. / 形状パラメータ `a` を取得します。 |
| `bool IsConvex { get; }` | Gets a value indicating whether `h` is convex. / `h` が凸関数かどうかを取得します。 |
| `double Lambda { get; }` | Gets the regularization strength λ. / 正則化係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class SimplexConstraint`

Represents the indicator function of the simplex `{x | x ≥ 0, Σx = s}`. / 単体 `{x | x ≥ 0, Σx = s}` の指示関数を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `SimplexConstraint(double total = 1)` | Initializes a simplex constraint with the specified coordinate sum. / 指定した総和の単体制約を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Total { get; }` | Gets the target sum `s` of the simplex coordinates. / 単体の成分総和 `s` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## `class ZeroFunction`

Represents the identically zero function, whose proximal operator is the identity mapping. / 恒等的に 0 を返す関数を表します（近接写像は恒等写像です）。ADMM で一方の項が存在しない場合などに使用します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ZeroFunction()` | Initializes a new instance of the `ZeroFunction` class. / `ZeroFunction` の新しいインスタンスを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

