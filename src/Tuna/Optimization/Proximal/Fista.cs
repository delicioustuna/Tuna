using Tuna.LinearAlgebra;

namespace Tuna.Optimization.Proximal;

/// <summary>
/// Configures options for <see cref="Fista"/>.
/// <para><see cref="Fista"/> の設定オプションを表します。</para>
/// </summary>
/// <remarks>
/// <para>Option values are validated by the <see cref="Fista"/> constructor.</para>
/// <para>各設定値の妥当性は <see cref="Fista"/> のコンストラクターで検証されます。</para>
/// </remarks>
public sealed class FistaOptions
{
    /// <summary>
    /// Initializes a new instance with default FISTA options.
    /// <para>既定の FISTA 設定でインスタンスを初期化します。</para>
    /// </summary>
    public FistaOptions()
    {
    }

    /// <summary>
    /// Gets or sets the convergence tolerance on the infinity norm of the gradient mapping <c>(y − x⁺) / t</c>.
    /// <para>勾配写像 <c>(y − x⁺) / t</c> の最大ノルムに対する収束許容誤差を取得または設定します。</para>
    /// </summary>
    /// <value>A non-negative finite number. The default is <c>1e-6</c>. / 0 以上の有限値。既定値は <c>1e-6</c>。</value>
    /// <remarks>
    /// <para>The gradient mapping is evaluated as <c>∇f(y) + (v − x⁺) / t</c>, where <c>v = y − t∇f(y)</c> is the rounded proximal input, so that it does not vanish when <c>v</c> rounds back to <c>y</c>. To guard against proximal shrinkage lost to rounding of <c>v</c>, built-in separable penalties and bound constraints take the maximum with the exact distance from <c>−∇f(y)</c> to the subdifferential of <c>h</c> at <c>x⁺</c>, while other operators add the rounding margin <c>ε · max(‖v‖∞, ‖x⁺‖∞) / t</c>.</para>
    /// <para>勾配写像は、丸め後の近接写像の入力 <c>v = y − t∇f(y)</c> を用いて <c>∇f(y) + (v − x⁺) / t</c> として評価し、<c>v</c> が丸めで <c>y</c> に戻った場合も 0 にならないようにします。近接写像による縮小が <c>v</c> の丸めで失われる場合にも見かけの収束を防ぐため、組み込みの可分離な罰則および範囲制約では <c>−∇f(y)</c> から <c>x⁺</c> における <c>h</c> の劣微分までの距離との大きい方を採用し、それ以外の近接写像では丸め余裕 <c>ε · max(‖v‖∞, ‖x⁺‖∞) / t</c> を加算します。</para>
    /// </remarks>
    public double GradientTolerance { get; init; } = 1e-6;

    /// <summary>
    /// Gets or sets the maximum number of iterations.
    /// <para>反復回数の上限を取得または設定します。</para>
    /// </summary>
    /// <value>An integer greater than or equal to 1. The default is 10000. / 1 以上の整数。既定値は 10000。</value>
    public int MaxIterations { get; init; } = 10000;

    /// <summary>
    /// Gets or sets the optional maximum number of evaluations of the smooth term.
    /// <para>滑らかな項の評価回数の上限を取得または設定します。</para>
    /// </summary>
    /// <value>An integer greater than or equal to 1, or <see langword="null"/> (the default) for no limit. / 1 以上の整数、または無制限を表す <see langword="null"/>（既定値）。</value>
    public long? MaxEvaluations { get; init; }

    /// <summary>
    /// Gets or sets the optional initial proximal gradient step size.
    /// <para>近接勾配法の初期ステップ幅を取得または設定します。</para>
    /// </summary>
    /// <value>A positive finite number, or <see langword="null"/> (the default) to estimate the inverse Lipschitz constant near the initial point. / 正の有限値、または初期点近傍で推定したリプシッツ定数の逆数を使用する <see langword="null"/>（既定値）。</value>
    /// <remarks>
    /// <para>The probe gradient evaluation used for estimation counts toward <see cref="MaxEvaluations"/> and is skipped if the budget is already exhausted after the initial evaluation.</para>
    /// <para>ステップ幅の推定に使用する勾配評価も <see cref="MaxEvaluations"/> に計上されます。初期点評価時点で上限に達している場合は推定を行いません。</para>
    /// </remarks>
    public double? InitialStep { get; init; }

    /// <summary>
    /// Gets or sets the multiplicative step-size shrinkage factor used during backtracking.
    /// <para>バックトラッキング時にステップ幅へ掛ける縮小倍率を取得または設定します。</para>
    /// </summary>
    /// <value>A value strictly between 0 and 1. The default is 0.5. / 0 より大きく 1 未満の値。既定値は 0.5。</value>
    public double BacktrackingFactor { get; init; } = 0.5;

    /// <summary>
    /// Gets or sets a value indicating whether gradient-based adaptive momentum restart (O'Donoghue &amp; Candès 2015) is enabled.
    /// <para>勾配に基づく適応的リスタート（O'Donoghue &amp; Candès 2015）を有効にするかどうかを取得または設定します。</para>
    /// </summary>
    /// <value><see langword="true"/> (the default) to restart momentum when overshoot is detected; otherwise, <see langword="false"/>. / オーバーシュート検出時にモーメンタムをリセットする場合は <see langword="true"/>（既定値）、無効にする場合は <see langword="false"/>。</value>
    public bool AdaptiveRestart { get; init; } = true;
}

/// <summary>
/// Minimizes the sum of a smooth convex function and a proximable convex function using FISTA.
/// <para>FISTA を用いて、滑らかな凸関数と近接写像を持つ凸関数の和を最小化します。</para>
/// </summary>
/// <remarks>
/// <para>Constrained problems can be expressed by using a set indicator as the proximal term. For composite penalties involving a linear transform <c>h(Dx)</c>, use <see cref="Admm"/>; for nonconvex penalties, use <see cref="Gist"/>. Instances are not thread-safe and must not be called concurrently.</para>
/// <para>制約付き最適化は、非平滑項に集合の指示関数（近接写像が射影）を指定することで表現できます。線形変換を含む <c>h(Dx)</c> 形式には <see cref="Admm"/>、非凸罰則には <see cref="Gist"/> を使用してください。インスタンスはスレッドセーフではないため、複数スレッドから同時に呼び出さないでください。</para>
/// </remarks>
public sealed class Fista
{
    private readonly double gradientTolerance;
    private readonly int maxIterations;
    private readonly long maxEvaluations;
    private readonly double? initialStep;
    private readonly double backtracking;
    private readonly bool restart;

    /// <summary>
    /// Initializes a new FISTA solver with the specified options.
    /// <para>指定した設定で FISTA ソルバーを初期化します。</para>
    /// </summary>
    /// <param name="options">Optional solver configuration, or <see langword="null"/> for defaults. / オプション設定。<see langword="null"/> の場合は既定値を使用します。</param>
    /// <exception cref="ArgumentOutOfRangeException">An option value in <paramref name="options"/> is out of range. / <paramref name="options"/> の設定値が有効範囲外の場合。</exception>
    public Fista(FistaOptions? options = null)
    {
        options ??= new FistaOptions();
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

        if (!(options.BacktrackingFactor > 0 && options.BacktrackingFactor < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(options.BacktrackingFactor), "The backtracking factor must lie in (0, 1).");
        }

        gradientTolerance = options.GradientTolerance;
        maxIterations = options.MaxIterations;
        maxEvaluations = options.MaxEvaluations ?? long.MaxValue;
        initialStep = options.InitialStep;
        backtracking = options.BacktrackingFactor;
        restart = options.AdaptiveRestart;
    }

    /// <summary>
    /// Gets the final step size <c>t</c> used in the most recent call to <c>Minimize</c> (<c>1/t</c> estimates the Lipschitz constant).
    /// <para>直近の <c>Minimize</c> 呼び出しで使用した最終ステップ幅 <c>t</c>（<c>1/t</c> がリプシッツ定数の推定値）を取得します。</para>
    /// </summary>
    public double LastStep { get; private set; } = double.NaN;

    /// <summary>
    /// Gets the number of adaptive momentum restarts performed in the most recent call to <c>Minimize</c>.
    /// <para>直近の <c>Minimize</c> 呼び出しで行われた適応的リスタートの回数を取得します。</para>
    /// </summary>
    public int Restarts { get; private set; }

    /// <summary>
    /// Minimizes the composite objective <c>f(x) + h(x)</c>.
    /// <para>複合目的関数 <c>f(x) + h(x)</c> を最小化します。</para>
    /// </summary>
    /// <typeparam name="TSmooth">The smooth differentiable objective type. / 滑らかな微分可能目的関数の型。</typeparam>
    /// <typeparam name="TProximal">The proximal operator type for <c>h</c>. / 非平滑項 <c>h</c> の近接写像の型。</typeparam>
    /// <param name="smooth">The smooth convex objective <c>f</c>. / 滑らかな凸目的関数 <c>f</c>。</param>
    /// <param name="proximal">The proximable convex function <c>h</c>. / 近接写像を持つ凸関数 <c>h</c>。</param>
    /// <param name="initialPoint">A finite non-empty initial point (need not lie in the domain of <c>h</c>). / 空でない有限の初期点（<c>h</c> の定義域外でも可）。</param>
    /// <param name="cancellationToken">A cancellation token checked at each iteration. / 反復ごとに確認されるキャンセルトークン。</param>
    /// <returns>A result containing the last accepted point <c>x⁺</c>, composite value <c>f(x⁺) + h(x⁺)</c>, gradient mapping infinity norm, evaluation count of <c>f</c>, and termination reason (<see cref="MinimizationTermination.LineSearchFailed"/> if backtracking reaches underflow or the iterates stop moving in finite precision before the tolerance is met, <see cref="MinimizationTermination.NonFiniteValue"/> if <c>f</c> or its gradient is non-finite). / 最後に採用した点 <c>x⁺</c>、複合目的関数値 <c>f(x⁺) + h(x⁺)</c>、勾配写像の最大ノルム、<c>f</c> の評価回数、および終了理由を含む結果（バックトラッキング不能時、または許容誤差を満たす前に有限精度で点が動かなくなった場合は <see cref="MinimizationTermination.LineSearchFailed"/>、非有限値発生時は <see cref="MinimizationTermination.NonFiniteValue"/>）。</returns>
    /// <exception cref="ArgumentNullException"><paramref name="smooth"/> or <paramref name="proximal"/> is <see langword="null"/>. / <paramref name="smooth"/> または <paramref name="proximal"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException"><paramref name="initialPoint"/> is empty or contains a non-finite value, or <paramref name="proximal"/> is nonconvex (<see cref="IProximalOperator.IsConvex"/> is <see langword="false"/>). / <paramref name="initialPoint"/> が空または有限でない値を含む場合、あるいは <paramref name="proximal"/> が非凸（<see cref="IProximalOperator.IsConvex"/> が <see langword="false"/>）の場合。</exception>
    /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> was canceled. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public MinimizationResult Minimize<TSmooth, TProximal>(TSmooth smooth, TProximal proximal, ReadOnlySpan<double> initialPoint,
        CancellationToken cancellationToken = default)
        where TSmooth : IDifferentiableObjectiveFunction
        where TProximal : IProximalOperator
    {
        ArgumentNullException.ThrowIfNull(smooth);
        ArgumentNullException.ThrowIfNull(proximal);
        if (!proximal.IsConvex)
        {
            throw new ArgumentException("FISTA requires a convex proximal term; use Gist for nonconvex penalties.", nameof(proximal));
        }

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
        var x = initialPoint.ToArray();       // 直前の点 xₖ
        var y = initialPoint.ToArray();       // 外挿点
        var gy = new double[n];
        var trial = new double[n];            // x⁺
        var work = new double[n];
        var trialGradient = new double[n];
        long evaluations = 0;
        Restarts = 0;

        double fy = ProximalSteps.EvaluateWithGradient(smooth, y, gy, ref evaluations);
        if (!double.IsFinite(fy) || !ProximalSteps.AllFinite(gy))
        {
            LastStep = double.NaN;
            return new MinimizationResult(new Vector<double>(x), fy + proximal.Evaluate(x), double.NaN, 0, evaluations, MinimizationTermination.NonFiniteValue);
        }

        // ステップ幅の見積もりも評価の上限に数える。残りがなければ見積もらない（1歩も進めずに上限で止まる）
        double step = initialStep ?? (evaluations < maxEvaluations ? ProximalSteps.EstimateStep(smooth, y, gy, work, trial, ref evaluations) : 1);
        double theta = 1;
        var subdifferential = proximal as ISeparableSubdifferential;
        double fx = double.NaN, mappingNorm = double.NaN;
        int iterations = 0;
        var termination = MinimizationTermination.MaxIterations;
        bool hasPoint = false;
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (iterations >= maxIterations)
            {
                break;
            }

            // バックトラッキングつきの近接勾配の一歩。‖x⁺ − y‖² は変位を 2^scale で正規化した二乗和 squares を使って 2^(2·scale)·squares と表す
            double ftrial, squares;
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
                    work[i] = y[i] - step * gy[i];
                }

                proximal.Apply(work, step, trial);
                ftrial = smooth.Evaluate(trial);
                evaluations++;
                scale = ProximalSteps.DifferenceExponent(trial, y);
                squares = scale == int.MaxValue ? double.NaN : ProximalSteps.ScaledDot(trial, y, scale, trial, y, scale);
                if (double.IsFinite(ftrial) && double.IsFinite(squares) && Accepts(smooth, fy, ftrial, y, gy, trial, trialGradient, scale, squares, step, ref evaluations))
                {
                    break;
                }

                step *= backtracking;
                if (!(step > 0) || squares == 0)
                {
                    termination = MinimizationTermination.LineSearchFailed;
                    goto Done;
                }
            }

            // 勾配写像 (y − x⁺)/t は、丸めたあとの近接写像の入力 v = y − t∇f(y) を使い ∇f(y) + (v − x⁺)/t として計算し、v が丸めで y に戻っても 0 にならないようにする。
            // 近接写像の縮小が v の丸めより小さいと x⁺ = v となってこの値から消えるので、組み込みの可分な関数では −∇f(y) から ∂h(x⁺) までの距離
            // （(v − x⁺)/t ∈ ∂h(x⁺) なので丸めがなければ勾配写像以下）との大きい方を、それ以外では丸め誤差の許容量 ε·max(‖v‖∞, ‖x⁺‖∞)/t を加えた値を使う
            double norm = 0, magnitude = 0, alignment = 0;
            bool moved = false;
            for (int i = 0; i < n; i++)
            {
                double mapping = gy[i] + (work[i] - trial[i]) / step;
                norm = Math.Max(norm, Math.Abs(mapping));
                magnitude = Math.Max(magnitude, Math.Max(Math.Abs(work[i]), Math.Abs(trial[i])));
                alignment += mapping * (trial[i] - x[i]);
                moved |= trial[i] != x[i];
            }

            norm = subdifferential is null
                ? norm + NumericConstants.MachineEpsilon * magnitude / step
                : Math.Max(norm, subdifferential.StationarityResidual(trial, gy));

            (x, trial) = (trial, x);           // x ← x⁺、trial は直前の点を持つ
            fx = ftrial;
            mappingNorm = norm;
            hasPoint = true;
            iterations++;
            if (norm <= gradientTolerance)
            {
                termination = MinimizationTermination.GradientTolerance;
                break;
            }

            if (squares == 0 && !moved)
            {
                // x⁺ = y = 直前の点でモーメンタムも 0 になり、以降は同じ点を繰り返す（有限精度での停滞）
                termination = MinimizationTermination.LineSearchFailed;
                break;
            }

            if (restart && alignment > 0)
            {
                theta = 1;
                Restarts++;
                x.CopyTo(y, 0);
            }
            else
            {
                double next = 0.5 * (1 + Math.Sqrt(1 + 4 * theta * theta));
                double momentum = (theta - 1) / next;
                for (int i = 0; i < n; i++)
                {
                    y[i] = x[i] + momentum * (x[i] - trial[i]);
                }

                theta = next;
            }

            if (evaluations >= maxEvaluations)
            {
                termination = MinimizationTermination.MaxEvaluations;
                break;
            }

            fy = ProximalSteps.EvaluateWithGradient(smooth, y, gy, ref evaluations);
            if (!double.IsFinite(fy) || !ProximalSteps.AllFinite(gy))
            {
                termination = MinimizationTermination.NonFiniteValue;
                break;
            }
        }

    Done:
        LastStep = step;
        if (!hasPoint)
        {
            // 1歩も進めなかった: 初期点のまま（外挿点は初期点と同じ）
            fx = fy;
        }

        return new MinimizationResult(new Vector<double>(x), fx + proximal.Evaluate(x), mappingNorm, iterations, evaluations, termination);
    }

    // 二次上界の条件 f(x⁺) ≤ f(y) + ∇f(y)ᵀ(x⁺ − y) + ‖x⁺ − y‖²/(2t)。差が値の丸め誤差に埋もれうる大きさなら、
    // 勾配の差による条件 (∇f(x⁺) − ∇f(y))ᵀ(x⁺ − y) ≤ ‖x⁺ − y‖²/t に切り替える（Becker, Candès & Grant 2011 §5.3。二次関数では値による条件と同じ）。
    // 丸めの許容幅は (|f(y)| + |f(x⁺)|)/2 を基準にする。内積・二次項・ステップ幅はそれぞれ仮数と 2 のべき乗の指数に分け、
    // 各項を最も大きい項の指数にそろえてから比べて、途中のオーバーフローで条件の成否が変わらないようにする
    private bool Accepts<TSmooth>(TSmooth smooth, double fy, double ftrial, double[] y, double[] gy, double[] trial, double[] trialGradient,
        int scale, double squares, double step, ref long evaluations)
        where TSmooth : IDifferentiableObjectiveFunction
    {
        int stepScale = Math.ILogB(step);
        double stepMantissa = Math.ScaleB(step, -stepScale);

        // ∇f(y)ᵀ(x⁺ − y) = 2^linearScale·linear、‖x⁺ − y‖²/(2t) = 2^(2·scale − stepScale)·quadratic
        double linear = ProximalSteps.ScaledDot(trial, y, gy, null, out int linearScale);
        double quadratic = squares / (2 * stepMantissa);
        int quadraticScale = 2 * scale - stepScale;
        int common = Math.Max(
            Math.Max(ProximalSteps.Exponent(fy, 0), ProximalSteps.Exponent(ftrial, 0)),
            Math.Max(ProximalSteps.Exponent(linear, linearScale), ProximalSteps.Exponent(quadratic, quadraticScale)));
        double excess = Math.ScaleB(ftrial, -common) - Math.ScaleB(fy, -common)
            - Math.ScaleB(linear, linearScale - common) - Math.ScaleB(quadratic, quadraticScale - common);
        double magnitude = 0.5 * Math.Abs(Math.ScaleB(fy, -common)) + 0.5 * Math.Abs(Math.ScaleB(ftrial, -common));
        if (excess <= 8 * NumericConstants.MachineEpsilon * magnitude)
        {
            return true;
        }

        if (!(excess <= 2 * NumericConstants.SqrtMachineEpsilon * magnitude) || evaluations >= maxEvaluations)
        {
            return false;
        }

        // 2^curvatureScale·curvature ≤ 2^(2·scale − stepScale)·squares/stepMantissa で比べる
        double value = ProximalSteps.EvaluateWithGradient(smooth, trial, trialGradient, ref evaluations);
        double curvature = ProximalSteps.ScaledDot(trial, y, trialGradient, gy, out int curvatureScale);
        if (!double.IsFinite(value) || double.IsNaN(curvature))
        {
            return false;
        }

        return ProximalSteps.ScaledLessOrEqual(curvature, curvatureScale, squares / stepMantissa, 2 * scale - stepScale);
    }

    /// <summary>
    /// Minimizes the composite objective <c>f(x) + h(x)</c> using a delegate for the smooth term.
    /// <para>滑らかな項をデリゲートで指定して複合目的関数 <c>f(x) + h(x)</c> を最小化します。</para>
    /// </summary>
    /// <typeparam name="TProximal">The proximal operator type for <c>h</c>. / 非平滑項 <c>h</c> の近接写像の型。</typeparam>
    /// <param name="smooth">The delegate returning the smooth objective value and writing its gradient to the second parameter. / 目的関数値を返し、第2引数に勾配を書き込む滑らかな凸関数 <c>f</c> のデリゲート。</param>
    /// <param name="proximal">The proximable convex function <c>h</c>. / 近接写像を持つ凸関数 <c>h</c>。</param>
    /// <param name="initialPoint">A finite non-empty initial point (need not lie in the domain of <c>h</c>). / 空でない有限の初期点（<c>h</c> の定義域外でも可）。</param>
    /// <param name="cancellationToken">A cancellation token checked at each iteration. / 反復ごとに確認されるキャンセルトークン。</param>
    /// <returns>A result containing the last accepted point <c>x⁺</c>, composite value <c>f(x⁺) + h(x⁺)</c>, gradient mapping infinity norm, evaluation count of <c>f</c>, and termination reason. / 最後に採用した点 <c>x⁺</c>、複合目的関数値 <c>f(x⁺) + h(x⁺)</c>、勾配写像の最大ノルム、<c>f</c> の評価回数、および終了理由を含む結果。</returns>
    /// <exception cref="ArgumentNullException"><paramref name="smooth"/> or <paramref name="proximal"/> is <see langword="null"/>. / <paramref name="smooth"/> または <paramref name="proximal"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException"><paramref name="initialPoint"/> is empty or contains a non-finite value, or <paramref name="proximal"/> is nonconvex (<see cref="IProximalOperator.IsConvex"/> is <see langword="false"/>). / <paramref name="initialPoint"/> が空または有限でない値を含む場合、あるいは <paramref name="proximal"/> が非凸（<see cref="IProximalOperator.IsConvex"/> が <see langword="false"/>）の場合。</exception>
    /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> was canceled. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public MinimizationResult Minimize<TProximal>(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> smooth, TProximal proximal,
        ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)
        where TProximal : IProximalOperator
    {
        ArgumentNullException.ThrowIfNull(smooth);
        return Minimize(new DelegateObjective(smooth), proximal, initialPoint, cancellationToken);
    }
}
