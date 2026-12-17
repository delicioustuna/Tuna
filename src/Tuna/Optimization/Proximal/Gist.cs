using Tuna.LinearAlgebra;

namespace Tuna.Optimization.Proximal;

/// <summary>
/// Configures options for <see cref="Gist"/>.
/// <para><see cref="Gist"/> の設定オプションを表します。</para>
/// </summary>
/// <remarks>
/// <para>Option values are validated by the <see cref="Gist"/> constructor.</para>
/// <para>各設定値の妥当性は <see cref="Gist"/> のコンストラクターで検証されます。</para>
/// </remarks>
public sealed class GistOptions
{
    /// <summary>
    /// Gets the convergence tolerance on the stationarity residual at the new point <c>x⁺</c>.
    /// <para>新しい点 <c>x⁺</c> における停留残差の収束許容誤差を取得します。</para>
    /// </summary>
    /// <value>A non-negative finite number. The default is <c>1e-6</c>. / 0 以上の有限値。既定値は <c>1e-6</c>。</value>
    /// <remarks>
    /// <para>The residual is based on the infinity norm of the subgradient element <c>∇f(x⁺) + (v − x⁺) / t</c>, where <c>v = x − t∇f(x)</c> is the rounded proximal input. To guard against proximal shrinkage lost to rounding of <c>v</c>, built-in separable penalties and bound constraints take the maximum with the exact distance from <c>−∇f(x⁺)</c> to the subdifferential of <c>h</c> at <c>x⁺</c>, while other operators add the rounding margin <c>ε · max(‖v‖∞, ‖x⁺‖∞) / t</c>.</para>
    /// <para>停留残差は、丸め後の近接写像の入力 <c>v = x − t∇f(x)</c> から求める劣勾配要素 <c>∇f(x⁺) + (v − x⁺) / t</c> の最大ノルムを基準とします。近接写像による縮小が <c>v</c> の丸めで失われる場合にも見かけの収束を防ぐため、組み込みの可分離な罰則および範囲制約では <c>−∇f(x⁺)</c> から <c>h</c> の劣微分までの距離との大きい方を採用し、それ以外の近接写像では丸め余裕 <c>ε · max(‖v‖∞, ‖x⁺‖∞) / t</c> を加算します。</para>
    /// </remarks>
    public double GradientTolerance { get; init; } = 1e-6;

    /// <summary>
    /// Gets the maximum number of iterations.
    /// <para>反復回数の上限を取得します。</para>
    /// </summary>
    /// <value>An integer greater than or equal to 1. The default is 10000. / 1 以上の整数。既定値は 10000。</value>
    public int MaxIterations { get; init; } = 10000;

    /// <summary>
    /// Gets the optional maximum number of evaluations of the smooth term.
    /// <para>滑らかな項の評価回数の上限を取得します。</para>
    /// </summary>
    /// <value>An integer greater than or equal to 1, or <see langword="null"/> (the default) for no limit. / 1 以上の整数、または無制限を表す <see langword="null"/>（既定値）。</value>
    public long? MaxEvaluations { get; init; }

    /// <summary>
    /// Gets the optional step size of the first iteration.
    /// <para>最初の反復のステップ幅を取得します。</para>
    /// </summary>
    /// <value>A positive finite number, or <see langword="null"/> (the default) to estimate the inverse Lipschitz constant near the initial point. The value is clamped to [<see cref="MinStep"/>, <see cref="MaxStep"/>]. / 正の有限値、または初期点近傍で推定したリプシッツ定数の逆数を使用する <see langword="null"/>（既定値）。値は [<see cref="MinStep"/>, <see cref="MaxStep"/>] に制限されます。</value>
    /// <remarks>
    /// <para>The probe gradient evaluation used for estimation counts toward <see cref="MaxEvaluations"/> and is skipped if the budget is already exhausted after the initial evaluation.</para>
    /// <para>ステップ幅の推定に使用する勾配評価も <see cref="MaxEvaluations"/> に計上されます。初期点評価時点で上限に達している場合は推定を行いません。</para>
    /// </remarks>
    public double? InitialStep { get; init; }

    /// <summary>
    /// Gets the lower bound of the step size; the line search fails when backtracking would go below it.
    /// <para>ステップ幅の下限を取得します。バックトラッキングでこれを下回る場合、直線探索は失敗します。</para>
    /// </summary>
    /// <value>A positive finite number not greater than <see cref="MaxStep"/>. The default is <c>1e-30</c>. / <see cref="MaxStep"/> 以下の正の有限値。既定値は <c>1e-30</c>。</value>
    public double MinStep { get; init; } = 1e-30;

    /// <summary>
    /// Gets the upper bound of the Barzilai–Borwein step size.
    /// <para>Barzilai–Borwein ステップ幅の上限を取得します。</para>
    /// </summary>
    /// <value>A positive finite number. The default is <c>1e30</c>. / 正の有限値。既定値は <c>1e30</c>。</value>
    public double MaxStep { get; init; } = 1e30;

    /// <summary>
    /// Gets the multiplicative step-size shrinkage factor used during backtracking.
    /// <para>バックトラッキング時にステップ幅へ掛ける縮小倍率を取得します。</para>
    /// </summary>
    /// <value>A value strictly between 0 and 1. The default is 0.5. / 0 より大きく 1 未満の値。既定値は 0.5。</value>
    public double BacktrackingFactor { get; init; } = 0.5;

    /// <summary>
    /// Gets the sufficient decrease parameter σ of the Armijo condition <c>F(x⁺) ≤ F_ref − σ‖x⁺ − x‖² / (2t)</c>.
    /// <para>Armijo 条件 <c>F(x⁺) ≤ F_ref − σ‖x⁺ − x‖² / (2t)</c> の十分減少パラメータ σ を取得します。</para>
    /// </summary>
    /// <value>A value strictly between 0 and 1. The default is <c>1e-5</c>. / 0 より大きく 1 未満の値。既定値は <c>1e-5</c>。</value>
    public double SufficientDecrease { get; init; } = 1e-5;

    /// <summary>
    /// Gets the number of recent composite objective values whose maximum is the reference value <c>F_ref</c> of the nonmonotone line search.
    /// <para>非単調直線探索の参照値 <c>F_ref</c> として最大値を取る、直近の複合目的関数値の個数を取得します。</para>
    /// </summary>
    /// <value>An integer greater than or equal to 1; 1 gives a monotone line search. The default is 5. / 1 以上の整数。1 の場合は単調な直線探索になります。既定値は 5。</value>
    public int NonmonotoneMemory { get; init; } = 5;
}

/// <summary>
/// Minimizes the sum of a smooth function and a proximable function, either of which may be nonconvex, using GIST (Gong et al. 2013).
/// <para>GIST（Gong et al. 2013）を用いて、滑らかな関数と近接写像を持つ関数の和を最小化します。どちらの項も非凸で構いません。</para>
/// </summary>
/// <remarks>
/// <para>Each iteration takes a proximal gradient step whose size is a Barzilai–Borwein estimate (the previous step is kept when the curvature along the last move is not positive) and backtracks until a nonmonotone Armijo condition holds. This makes it suitable for nonconvex penalties such as <see cref="McpPenalty"/>, <see cref="ScadPenalty"/>, and <see cref="CappedL1Penalty"/>, which <see cref="Fista"/> and <see cref="Admm"/> reject; for nonconvex problems the result is a stationary point, not necessarily a global minimizer. Instances are not thread-safe and must not be called concurrently.</para>
/// <para>各反復では、Barzilai–Borwein 法で推定したステップ幅（直前の移動方向の曲率が正でない場合は直前のステップ幅）で近接勾配ステップを試し、非単調 Armijo 条件を満たすまでバックトラッキングします。そのため、<see cref="Fista"/> や <see cref="Admm"/> が受け付けない <see cref="McpPenalty"/>、<see cref="ScadPenalty"/>、<see cref="CappedL1Penalty"/> などの非凸罰則に使用できます。非凸問題で得られるのは停留点であり、大域最小解とは限りません。インスタンスはスレッドセーフではないため、複数スレッドから同時に呼び出さないでください。</para>
/// </remarks>
public sealed class Gist
{
    private readonly double gradientTolerance;
    private readonly int maxIterations;
    private readonly long maxEvaluations;
    private readonly double? initialStep;
    private readonly double minStep;
    private readonly double maxStep;
    private readonly double backtracking;
    private readonly double sufficientDecrease;
    private readonly int memory;

    /// <summary>
    /// Initializes a new GIST solver with the specified options.
    /// <para>指定した設定で GIST ソルバーを初期化します。</para>
    /// </summary>
    /// <param name="options">Optional solver configuration, or <see langword="null"/> for defaults. / オプション設定。<see langword="null"/> の場合は既定値を使用します。</param>
    /// <exception cref="ArgumentOutOfRangeException">An option value in <paramref name="options"/> is out of range. / <paramref name="options"/> の設定値が有効範囲外の場合。</exception>
    public Gist(GistOptions? options = null)
    {
        options ??= new GistOptions();
        if (!(options.GradientTolerance >= 0 && double.IsFinite(options.GradientTolerance)))
        {
            throw new ArgumentOutOfRangeException(nameof(options.GradientTolerance), "The gradient tolerance must be non-negative and finite.");
        }

        ArgumentOutOfRangeException.ThrowIfLessThan(options.MaxIterations, 1, nameof(options.MaxIterations));
        if (options.MaxEvaluations is { } maxEval)
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(maxEval, 1L, nameof(options.MaxEvaluations));
        }

        if (options.InitialStep is { } t && !(t > 0 && double.IsFinite(t)))
        {
            throw new ArgumentOutOfRangeException(nameof(options.InitialStep), "The initial step must be positive and finite.");
        }

        if (!(options.MaxStep > 0 && double.IsFinite(options.MaxStep)))
        {
            throw new ArgumentOutOfRangeException(nameof(options.MaxStep), "The maximum step must be positive and finite.");
        }

        if (!(options.MinStep > 0 && options.MinStep <= options.MaxStep))
        {
            throw new ArgumentOutOfRangeException(nameof(options.MinStep), "The minimum step must be positive and not greater than the maximum step.");
        }

        if (!(options.BacktrackingFactor > 0 && options.BacktrackingFactor < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(options.BacktrackingFactor), "The backtracking factor must lie in (0, 1).");
        }

        if (!(options.SufficientDecrease > 0 && options.SufficientDecrease < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(options.SufficientDecrease), "The sufficient decrease parameter must lie in (0, 1).");
        }

        ArgumentOutOfRangeException.ThrowIfLessThan(options.NonmonotoneMemory, 1, nameof(options.NonmonotoneMemory));
        gradientTolerance = options.GradientTolerance;
        maxIterations = options.MaxIterations;
        maxEvaluations = options.MaxEvaluations ?? long.MaxValue;
        initialStep = options.InitialStep;
        minStep = options.MinStep;
        maxStep = options.MaxStep;
        backtracking = options.BacktrackingFactor;
        sufficientDecrease = options.SufficientDecrease;
        memory = options.NonmonotoneMemory;
    }

    /// <summary>
    /// Minimizes the composite objective <c>F(x) = f(x) + h(x)</c>.
    /// <para>複合目的関数 <c>F(x) = f(x) + h(x)</c> を最小化します。</para>
    /// </summary>
    /// <typeparam name="TSmooth">The smooth differentiable objective type. / 滑らかな微分可能目的関数の型。</typeparam>
    /// <typeparam name="TProximal">The proximal operator type for <c>h</c>. / 非平滑項 <c>h</c> の近接写像の型。</typeparam>
    /// <param name="smooth">The smooth, possibly nonconvex objective <c>f</c> with a Lipschitz continuous gradient. / 勾配がリプシッツ連続な滑らかな目的関数 <c>f</c>（非凸でも可）。</param>
    /// <param name="proximal">The proximable, possibly nonconvex function <c>h</c>. / 近接写像を持つ関数 <c>h</c>（非凸でも可）。</param>
    /// <param name="initialPoint">A finite non-empty initial point. It need not lie in the domain of <c>h</c>: the first trial point with a finite composite value is then accepted without the Armijo condition. / 空でない有限の初期点。<c>h</c> の定義域外でも構いません。その場合は複合目的関数値が有限な最初の試行点を Armijo 条件なしで採用します。</param>
    /// <param name="cancellationToken">A cancellation token checked at each iteration. / 反復ごとに確認されるキャンセルトークン。</param>
    /// <returns>A result containing the last accepted point <c>x⁺</c>, composite value <c>F(x⁺)</c>, stationarity residual at <c>x⁺</c> (see <see cref="GistOptions.GradientTolerance"/>), evaluation count of <c>f</c>, and termination reason (<see cref="MinimizationTermination.LineSearchFailed"/> if backtracking goes below <see cref="GistOptions.MinStep"/>, <see cref="MinimizationTermination.NonFiniteValue"/> if <c>f</c> or its gradient is non-finite at the initial point). Trial points where <c>f</c>, its gradient, or <c>h</c> is non-finite are rejected by backtracking. / 最後に採用した点 <c>x⁺</c>、複合目的関数値 <c>F(x⁺)</c>、<c>x⁺</c> における停留残差（<see cref="GistOptions.GradientTolerance"/> を参照）、<c>f</c> の評価回数、および終了理由を含む結果（バックトラッキングで <see cref="GistOptions.MinStep"/> を下回る場合は <see cref="MinimizationTermination.LineSearchFailed"/>、初期点で <c>f</c> またはその勾配が有限でない場合は <see cref="MinimizationTermination.NonFiniteValue"/>）。<c>f</c>、その勾配、または <c>h</c> が有限でない試行点はバックトラッキングで棄却します。</returns>
    /// <exception cref="ArgumentNullException"><paramref name="smooth"/> or <paramref name="proximal"/> is <see langword="null"/>. / <paramref name="smooth"/> または <paramref name="proximal"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException"><paramref name="initialPoint"/> is empty or contains a non-finite value. / <paramref name="initialPoint"/> が空、または有限でない値を含む場合。</exception>
    /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> was canceled. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public MinimizationResult Minimize<TSmooth, TProximal>(TSmooth smooth, TProximal proximal, ReadOnlySpan<double> initialPoint,
        CancellationToken cancellationToken = default)
        where TSmooth : IDifferentiableObjectiveFunction
        where TProximal : IProximalOperator
    {
        ArgumentNullException.ThrowIfNull(smooth);
        ArgumentNullException.ThrowIfNull(proximal);
        if (initialPoint.IsEmpty)
        {
            throw new ArgumentException("The initial point must not be empty.", nameof(initialPoint));
        }

        foreach (double v in initialPoint)
        {
            if (!double.IsFinite(v))
            {
                throw new ArgumentException("The initial point must be finite.", nameof(initialPoint));
            }
        }

        int n = initialPoint.Length;
        var x = initialPoint.ToArray();
        var gradient = new double[n];
        var trial = new double[n];
        var trialGradient = new double[n];
        var work = new double[n];
        long evaluations = 0;

        double fx = ProximalSteps.EvaluateWithGradient(smooth, x, gradient, ref evaluations);
        if (!double.IsFinite(fx) || !ProximalSteps.AllFinite(gradient))
        {
            return new MinimizationResult(new Vector<double>(x), fx + proximal.Evaluate(x), double.NaN, 0, evaluations, MinimizationTermination.NonFiniteValue);
        }

        // 非単調直線探索の参照値の履歴。定義域外の初期点の +∞ は入れない（入れると最初の M 反復で Armijo 条件が効かなくなる）
        double value = fx + proximal.Evaluate(x);
        var history = new double[memory];
        int count = 0, next = 0;
        if (double.IsFinite(value))
        {
            history[next] = value;
            next = (next + 1) % memory;
            count++;
        }

        double step = initialStep ?? (evaluations < maxEvaluations ? ProximalSteps.EstimateStep(smooth, x, gradient, work, trial, ref evaluations) : 1);
        step = Math.Clamp(step, minStep, maxStep);
        var subdifferential = proximal as ISeparableSubdifferential;
        double subgradientNorm = double.NaN;
        int iterations = 0;
        var termination = MinimizationTermination.MaxIterations;
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (iterations >= maxIterations)
            {
                break;
            }

            double reference = double.NegativeInfinity;
            for (int k = 0; k < count; k++)
            {
                reference = Math.Max(reference, history[k]);
            }

            // バックトラッキングつきの近接勾配の一歩。‖x⁺ − x‖² は変位を 2^scale で正規化した二乗和 squares を使って 2^(2·scale)·squares と表す
            double trialValue, squares;
            int scale;
            while (true)
            {
                if (evaluations >= maxEvaluations)
                {
                    termination = MinimizationTermination.MaxEvaluations;
                    goto Done;
                }

                for (int i = 0; i < n; i++)
                {
                    work[i] = x[i] - step * gradient[i];
                }

                proximal.Apply(work, step, trial);
                double ftrial = ProximalSteps.EvaluateWithGradient(smooth, trial, trialGradient, ref evaluations);
                scale = DifferenceExponent(trial, x);
                squares = ScaledDot(trial, x, scale, trial, x, scale);
                trialValue = double.IsFinite(ftrial) && ProximalSteps.AllFinite(trialGradient) ? ftrial + proximal.Evaluate(trial) : double.NaN;
                if (double.IsFinite(trialValue) && (count == 0 || Accepts(trialValue, reference, squares, scale, step, trialGradient, gradient, trial, x)))
                {
                    break;
                }

                step *= backtracking;
                if (!(step >= minStep) || squares == 0)
                {
                    termination = MinimizationTermination.LineSearchFailed;
                    goto Done;
                }
            }

            // 劣勾配の要素 ∇f(x⁺) − ∇f(x) + (x − x⁺)/t ∈ ∂F(x⁺) で判定する（勾配写像 (x − x⁺)/t だけでは BB 法の長いステップで小さく見える）。
            // 丸めたあとの近接写像の入力 v = x − t∇f(x) を使い ∇f(x⁺) + (v − x⁺)/t として計算し、v が丸めで x に戻っても 0 にならないようにする。
            // 近接写像の縮小が v の丸めより小さいと x⁺ = v となってこの要素から消えるので、組み込みの可分な関数では閉形式の劣微分までの距離で、
            // それ以外では丸め誤差の許容量 ε·max(‖v‖∞, ‖x⁺‖∞)/t を加えて確かめる
            double norm = 0, magnitude = 0;
            for (int i = 0; i < n; i++)
            {
                norm = Math.Max(norm, Math.Abs(trialGradient[i] + (work[i] - trial[i]) / step));
                magnitude = Math.Max(magnitude, Math.Max(Math.Abs(work[i]), Math.Abs(trial[i])));
            }

            norm = subdifferential is null
                ? norm + NumericConstants.MachineEpsilon * magnitude / step
                : Math.Max(norm, subdifferential.StationarityResidual(trial, trialGradient));
            int gradientScale = DifferenceExponent(trialGradient, gradient);
            double curvature = gradientScale == int.MaxValue ? double.NaN : ScaledDot(trial, x, scale, trialGradient, gradient, gradientScale);

            (x, trial) = (trial, x);
            (gradient, trialGradient) = (trialGradient, gradient);
            value = trialValue;
            subgradientNorm = norm;
            history[next] = value;
            next = (next + 1) % memory;
            count = Math.Min(count + 1, memory);
            iterations++;
            if (norm <= gradientTolerance)
            {
                termination = MinimizationTermination.GradientTolerance;
                break;
            }

            if (squares == 0)
            {
                // ステップが丸め誤差に埋もれて点が動かない
                termination = MinimizationTermination.LineSearchFailed;
                break;
            }

            // Barzilai–Borwein ステップ幅 ‖Δx‖²/(Δxᵀ Δ∇f) = 2^(scale − gradientScale)·squares/curvature。
            // 曲率が正でない（非凸な方向）か求められないときは直前のステップ幅を使う
            if (curvature > 0)
            {
                double candidate = Math.ScaleB(squares / curvature, scale - gradientScale);
                if (!double.IsNaN(candidate))
                {
                    step = Math.Clamp(candidate, minStep, maxStep);
                }
            }
        }

    Done:
        return new MinimizationResult(new Vector<double>(x), value, subgradientNorm, iterations, evaluations, termination);
    }

    /// <summary>
    /// Minimizes the composite objective <c>F(x) = f(x) + h(x)</c> using a delegate for the smooth term.
    /// <para>滑らかな項をデリゲートで指定して複合目的関数 <c>F(x) = f(x) + h(x)</c> を最小化します。</para>
    /// </summary>
    /// <typeparam name="TProximal">The proximal operator type for <c>h</c>. / 非平滑項 <c>h</c> の近接写像の型。</typeparam>
    /// <param name="smooth">The delegate returning the smooth objective value and writing its gradient to the second parameter. / 目的関数値を返し、第2引数に勾配を書き込む滑らかな関数 <c>f</c> のデリゲート。</param>
    /// <param name="proximal">The proximable, possibly nonconvex function <c>h</c>. / 近接写像を持つ関数 <c>h</c>（非凸でも可）。</param>
    /// <param name="initialPoint">A finite non-empty initial point (need not lie in the domain of <c>h</c>). / 空でない有限の初期点（<c>h</c> の定義域外でも可）。</param>
    /// <param name="cancellationToken">A cancellation token checked at each iteration. / 反復ごとに確認されるキャンセルトークン。</param>
    /// <returns>A result containing the last accepted point <c>x⁺</c>, composite value <c>F(x⁺)</c>, stationarity residual at <c>x⁺</c> (see <see cref="GistOptions.GradientTolerance"/>), evaluation count of <c>f</c>, and termination reason. / 最後に採用した点 <c>x⁺</c>、複合目的関数値 <c>F(x⁺)</c>、<c>x⁺</c> における停留残差（<see cref="GistOptions.GradientTolerance"/> を参照）、<c>f</c> の評価回数、および終了理由を含む結果。</returns>
    /// <exception cref="ArgumentNullException"><paramref name="smooth"/> or <paramref name="proximal"/> is <see langword="null"/>. / <paramref name="smooth"/> または <paramref name="proximal"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException"><paramref name="initialPoint"/> is empty or contains a non-finite value. / <paramref name="initialPoint"/> が空、または有限でない値を含む場合。</exception>
    /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> was canceled. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public MinimizationResult Minimize<TProximal>(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> smooth, TProximal proximal,
        ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)
        where TProximal : IProximalOperator
    {
        ArgumentNullException.ThrowIfNull(smooth);
        return Minimize(new DelegateObjective(smooth), proximal, initialPoint, cancellationToken);
    }

    // 非単調 Armijo 条件 F(x⁺) ≤ F_ref − σ‖x⁺ − x‖²/(2t)。丸め誤差の範囲で成り立たないときは、
    // 勾配の差による条件 (∇f(x⁺) − ∇f(x))ᵀ(x⁺ − x) ≤ (1 − σ)‖x⁺ − x‖²/t に切り替える。近接写像が大域最小解を返すことと合わせると、
    // 二次関数では F(x⁺) ≤ F(x) − σ‖x⁺ − x‖²/(2t) と同値で、最適解の近くで値の差が丸め誤差に埋もれても停滞しない。
    // ‖x⁺ − x‖² = 2^(2·scale)·squares の形のまま比べ、二乗和や内積がオーバーフローしても両辺が無限大にならないようにする
    private bool Accepts(double trialValue, double reference, double squares, int scale, double step,
        double[] trialGradient, double[] gradient, double[] trial, double[] x)
    {
        // 丸めの許容幅は (|F_ref| + |F(x⁺)|)/2 を基準にし、値が MaxValue に近くても和がオーバーフローして無限大にならないようにする。
        // ステップ幅も仮数と指数に分け、2t のオーバーフローで十分減少項が 0 にならないようにする
        int stepScale = Math.ILogB(step);
        double stepMantissa = Math.ScaleB(step, -stepScale);
        double excess = trialValue - reference + Math.ScaleB(sufficientDecrease * squares / (2 * stepMantissa), 2 * scale - stepScale);
        double magnitude = 0.5 * Math.Abs(reference) + 0.5 * Math.Abs(trialValue);
        if (excess <= 8 * NumericConstants.MachineEpsilon * magnitude)
        {
            return true;
        }

        if (!(excess <= 2 * NumericConstants.SqrtMachineEpsilon * magnitude))
        {
            return false;
        }

        // 両辺を 2^scale で割った 2^gradientScale·curvature ≤ 2^scale·(1 − σ)·squares/t で比べる
        int gradientScale = DifferenceExponent(trialGradient, gradient);
        if (gradientScale == int.MaxValue)
        {
            return false;
        }

        double curvature = Math.ScaleB(ScaledDot(trial, x, scale, trialGradient, gradient, gradientScale), gradientScale);
        return double.IsFinite(curvature) && curvature <= Math.ScaleB((1 - sufficientDecrease) * squares / stepMantissa, scale - stepScale);
    }

    // 2 のべき乗による正規化の指数: max|aᵢ − bᵢ| ∈ [2^k, 2^(k+1))。差がすべて 0 なら 0、有限でなければ int.MaxValue。
    // 2^-k が正規化数に収まるよう [−1000, 1000] に制限する
    private static int DifferenceExponent(double[] a, double[] b)
    {
        double max = 0;
        for (int i = 0; i < a.Length; i++)
        {
            max = Math.Max(max, Math.Abs(a[i] - b[i]));
        }

        return !double.IsFinite(max) ? int.MaxValue : max == 0 ? 0 : Math.Clamp(Math.ILogB(max), -1000, 1000);
    }

    // Σ ((aᵢ − bᵢ)·2^-k)((cᵢ − dᵢ)·2^-j)
    private static double ScaledDot(double[] a, double[] b, int k, double[] c, double[] d, int j)
    {
        double sk = Math.ScaleB(1.0, -k), sj = Math.ScaleB(1.0, -j), sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            sum += ((a[i] - b[i]) * sk) * ((c[i] - d[i]) * sj);
        }

        return sum;
    }
}
