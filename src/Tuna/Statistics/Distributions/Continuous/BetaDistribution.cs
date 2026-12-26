using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

/// <summary>
/// Represents the beta distribution on <c>[0, 1]</c> with shape parameters <c>α</c> and <c>β</c>.
/// <para>形状パラメーター <c>α</c>、<c>β</c> を持つ <c>[0, 1]</c> 上のベータ分布を表します。</para>
/// </summary>
public readonly partial struct BetaDistribution : IContinuousDistribution
{
    private readonly double _alpha;
    private readonly double _beta;

    /// <summary>
    /// Initializes a new instance of <see cref="BetaDistribution"/> with the specified shape parameters.
    /// <para>2 つの形状パラメーターを指定して <see cref="BetaDistribution"/> を初期化します。</para>
    /// </summary>
    /// <param name="alpha">The first shape parameter <c>α</c> (positive and finite). / 第 1 形状パラメーター <c>α</c>（正かつ有限）。</param>
    /// <param name="beta">The second shape parameter <c>β</c> (positive and finite). / 第 2 形状パラメーター <c>β</c>（正かつ有限）。</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="alpha"/> or <paramref name="beta"/> is not positive and finite. / <paramref name="alpha"/> または <paramref name="beta"/> が正の有限値でない場合。</exception>
    public BetaDistribution(double alpha, double beta)
        : this(alpha, beta, forDifferentiation: false)
    {
    }

    private BetaDistribution(double alpha, double beta, bool forDifferentiation)
    {
        DistributionArgument.PositiveFinite(alpha, nameof(alpha), forDifferentiation);
        DistributionArgument.PositiveFinite(beta, nameof(beta), forDifferentiation);
        _alpha = alpha;
        _beta = beta;
    }

    /// <summary>
    /// Gets the first shape parameter <c>α</c>.
    /// <para>第 1 形状パラメーター <c>α</c> を取得します。</para>
    /// </summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Gets the second shape parameter <c>β</c>.
    /// <para>第 2 形状パラメーター <c>β</c> を取得します。</para>
    /// </summary>
    public double Beta => _beta;

    /// <inheritdoc/>
    public double Mean => _alpha / (_alpha + _beta);

    /// <inheritdoc/>
    public double Variance
    {
        get
        {
            double s = _alpha + _beta;
            return _alpha / s * (_beta / s) / (s + 1);
        }
    }

    /// <inheritdoc/>
    public double StandardDeviation => Math.Sqrt(Variance);

    /// <inheritdoc/>
    public double Skewness
    {
        get
        {
            double s = _alpha + _beta;
            return 2 * (_beta - _alpha) / (s + 2) * Math.Sqrt((s + 1) / _alpha / _beta);
        }
    }

    /// <inheritdoc/>
    public double ExcessKurtosis
    {
        get
        {
            double s = _alpha + _beta;
            double d = _alpha - _beta;
            return 6 * (d / _alpha * (d / _beta) * ((s + 1) / (s + 2)) / (s + 3) - 1 / (s + 3));
        }
    }

    /// <inheritdoc/>
    public double Entropy
    {
        get
        {
            double a = _alpha, b = _beta, s = a + b;
            if (Math.Abs(a - 1) <= 0.25 && Math.Abs(b - 1) <= 0.25)
            {
                // Near the uniform distribution the entropy is O((a - 1)² + (b - 1)²), while the Stirling form below cancels O(1) terms.
                // The defining formula cancels only O(a - 1) terms. A differential entropy on [0, 1] never exceeds 0.
                double direct = XMath.Special.LogGamma(a) + XMath.Special.LogGamma(b) - XMath.Special.LogGamma(s)
                    - (a - 1) * XMath.Special.Digamma(a) - (b - 1) * XMath.Special.Digamma(b) + (s - 2) * XMath.Special.Digamma(s);
                return Math.Min(direct, 0);
            }

            // The O(1) terms of the Stirling form cancel when the entropy is small, so they are summed with compensation,
            // including the low part of ln √(2π).
            ReadOnlySpan<double> terms =
            [
                XMath.Constants.LnSqrtTwoPi, 0.5 * DistributionMath.Log(a / s), 0.5 * DistributionMath.Log(b / s), -0.5 * DistributionMath.Log(s),
                0.5, -0.5 / a, -0.5 / b, 1 / s,
                DistributionMath.StirlingRemainder(a), DistributionMath.StirlingRemainder(b), -DistributionMath.StirlingRemainder(s),
                (a - 1) * DistributionMath.DigammaRemainder(a), (b - 1) * DistributionMath.DigammaRemainder(b),
                -(s - 2) * DistributionMath.DigammaRemainder(s), NumericConstants.LnSqrtTwoPiLo,
            ];
            var sum = new CompensatedSum();
            foreach (double term in terms)
            {
                sum.Add(term);
            }

            // An infinite partial sum makes the correction NaN (∞ - ∞)
            return double.IsFinite(sum.Sum) ? sum.Value : sum.Sum;
        }
    }

    /// <inheritdoc/>
    public double Median => InverseCdf(0.5);

    /// <inheritdoc/>
    public double SupportMinimum => 0;

    /// <inheritdoc/>
    public double SupportMaximum => 1;

    private static double EndpointDensity(double near, double far) =>
        near < 1 ? double.PositiveInfinity : near == 1 ? far : 0;

    /// <inheritdoc/>
    public double Pdf(double x)
    {
        if (double.IsNaN(x))
        {
            return double.NaN;
        }

        if (x < 0 || x > 1)
        {
            return 0;
        }

        if (x == 0)
        {
            return EndpointDensity(_alpha, _beta);
        }

        if (x == 1)
        {
            return EndpointDensity(_beta, _alpha);
        }

        double y = 1 - x;
        double prefix = XMath.Special.BetaPrefix(_alpha, _beta, x, y);
        if (prefix >= NumericConstants.MinNormal && prefix < double.PositiveInfinity && x >= NumericConstants.MinNormal)
        {
            return prefix / x / y;
        }

        return DistributionMath.Exp(LogPdf(x));
    }

    /// <inheritdoc/>
    public double LogPdf(double x)
    {
        if (double.IsNaN(x))
        {
            return double.NaN;
        }

        if (x < 0 || x > 1)
        {
            return double.NegativeInfinity;
        }

        if (x == 0)
        {
            return DistributionMath.Log(EndpointDensity(_alpha, _beta));
        }

        if (x == 1)
        {
            return DistributionMath.Log(EndpointDensity(_beta, _alpha));
        }

        double y = 1 - x;
        return XMath.Special.LogBetaPrefix(_alpha, _beta, x, y) - DistributionMath.Log(x) - DistributionMath.Log1p(-x);
    }

    /// <inheritdoc/>
    public double Cdf(double x) => x <= 0 ? 0 : x >= 1 ? 1 : XMath.Special.RegularizedIncompleteBeta(_alpha, _beta, x);

    /// <inheritdoc/>
    public double Sf(double x) => x <= 0 ? 1 : x >= 1 ? 0 : XMath.Special.RegularizedIncompleteBetaComplement(_alpha, _beta, x);

    /// <inheritdoc/>
    public double LogCdf(double x) =>
        x <= 0 ? double.NegativeInfinity : x >= 1 ? 0 : XMath.Special.LogRegularizedIncompleteBeta(_alpha, _beta, x);

    /// <inheritdoc/>
    public double LogSf(double x) =>
        x <= 0 ? 0 : x >= 1 ? double.NegativeInfinity : XMath.Special.LogRegularizedIncompleteBetaComplement(_alpha, _beta, x);

    /// <summary>
    /// Evaluates the natural logarithm of the probability that the variate lies between two limits, <c>ln(F(u) - F(l))</c>.
    /// <para>確率変数が 2 つの端点の間に入る確率の自然対数 <c>ln(F(u) - F(l))</c> を評価します。</para>
    /// </summary>
    /// <param name="lowerLimit">The lower limit <c>l</c>. / 区間の下限 <c>l</c>。</param>
    /// <param name="upperLimit">The upper limit <c>u</c>. / 区間の上限 <c>u</c>。</param>
    /// <returns>The log interval probability. <see cref="double.NegativeInfinity"/> when <c>l = u</c>, and <see cref="double.NaN"/> when <c>l &gt; u</c> or either limit is <see cref="double.NaN"/>. / 区間確率の対数。<c>l = u</c> の場合は <see cref="double.NegativeInfinity"/>、<c>l &gt; u</c> またはいずれかの端点が <see cref="double.NaN"/> の場合は <see cref="double.NaN"/>。</returns>
    /// <remarks>
    /// <para>The computation uses <see cref="LogCdf(double)"/> for an interval on the lower side and <see cref="LogSf(double)"/> for one on the upper side, and evaluates <c>ln(1 - eʳ)</c> stably for the ratio of the two tail probabilities. The result therefore stays finite when both limits lie in a far tail where <c>F(u) - F(l)</c> underflows. Infinite limits are allowed. For an interval so narrow that the two tail probabilities agree in most digits, the relative error grows in inverse proportion to the width.</para>
    /// <para>区間が下側に寄るときは <see cref="LogCdf(double)"/>、上側に寄るときは <see cref="LogSf(double)"/> を基準にし、2 つの裾確率の比について <c>ln(1 - eʳ)</c> を安定に評価します。そのため、両端が遠い裾にあって <c>F(u) - F(l)</c> がアンダーフローする場合も有限の値を保ちます。端点には無限大も指定できます。2 つの裾確率がほとんどの桁で一致するほど狭い区間では、相対誤差が幅に反比例して大きくなります。</para>
    /// </remarks>
    public double LogIntervalProbability(double lowerLimit, double upperLimit) => IntervalLogProbability.Value(this, lowerLimit, upperLimit);

    /// <summary>
    /// Evaluates the log interval probability <c>ln(F(u) - F(l))</c> for each pair of limits and writes the results to the destination.
    /// <para>端点の組ごとに区間確率の対数 <c>ln(F(u) - F(l))</c> を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="lowerLimits">The lower limits <c>l</c>. / 区間の下限 <c>l</c> のベクトル。</param>
    /// <param name="upperLimits">The upper limits <c>u</c>, with the same length as <paramref name="lowerLimits"/>. / 区間の上限 <c>u</c> のベクトル。<paramref name="lowerLimits"/> と同じ長さ。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="lowerLimits"/>. / 結果の書き込み先。<paramref name="lowerLimits"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogIntervalProbability(double, double)"/> for the corresponding limits. <paramref name="destination"/> may identically alias an input (in-place); partial overlap throws.</para>
    /// <para>各要素は対応する端点での <see cref="LogIntervalProbability(double, double)"/> と一致します。<paramref name="destination"/> は入力と完全に同一の領域（インプレース）を指定できます。部分的な重なりは例外となります。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The lengths differ, or <paramref name="destination"/> partially overlaps an input. / 長さが一致しない場合、または <paramref name="destination"/> が入力と部分的に重なる場合。</exception>
    public void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination) =>
        IntervalLogProbability.Evaluate(this, lowerLimits, upperLimits, destination);

    /// <summary>
    /// Evaluates the log interval probability <c>ln(F(u) - F(l))</c> for each pair of limits.
    /// <para>端点の組ごとに区間確率の対数 <c>ln(F(u) - F(l))</c> を評価します。</para>
    /// </summary>
    /// <param name="lowerLimits">The lower limits <c>l</c>. / 区間の下限 <c>l</c> のベクトル。</param>
    /// <param name="upperLimits">The upper limits <c>u</c>, with the same length as <paramref name="lowerLimits"/>. / 区間の上限 <c>u</c> のベクトル。<paramref name="lowerLimits"/> と同じ長さ。</param>
    /// <returns>A new vector of log interval probabilities in input order, each equal to <see cref="LogIntervalProbability(double, double)"/>. / 入力順に並べた区間確率の対数を格納した新しいベクトル。各要素は <see cref="LogIntervalProbability(double, double)"/> と一致します。</returns>
    /// <exception cref="ArgumentException">The lengths differ. / 長さが一致しない場合。</exception>
    public Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits) =>
        IntervalLogProbability.Evaluate(this, lowerLimits, upperLimits);

    /// <inheritdoc/>
    public double InverseCdf(double p)
    {
        if (!(p >= 0 && p <= 1))
        {
            return double.NaN;
        }

        double x = XMath.Special.InverseRegularizedIncompleteBeta(_alpha, _beta, p);
        if (x < NumericConstants.MinNormal && p > 0)
        {
            return DistributionMath.Exp(LowerLogQuantileFromLog(_alpha, _beta, DistributionMath.Log(p)));
        }

        return x;
    }

    /// <inheritdoc/>
    public double InverseSf(double q)
    {
        if (!(q >= 0 && q <= 1))
        {
            return double.NaN;
        }

        double x = XMath.Special.InverseRegularizedIncompleteBetaComplement(_alpha, _beta, q);
        if (x < NumericConstants.MinNormal && q < 1)
        {
            return DistributionMath.Exp(LowerLogQuantileFromLog(_alpha, _beta, DistributionMath.Log1p(-q)));
        }

        return x;
    }

    /// <inheritdoc/>
    public double InverseLogCdf(double logP)
    {
        if (!(logP <= 0))
        {
            return double.NaN;
        }

        if (logP > -XMath.Constants.Ln2)
        {
            return InverseSf(-DistributionMath.Expm1(logP));
        }

        if (logP >= DistributionMath.LogProbabilityLinearLimit)
        {
            return InverseCdf(DistributionMath.Exp(logP));
        }

        return DistributionMath.Exp(LowerLogQuantileFromLog(_alpha, _beta, logP));
    }

    /// <inheritdoc/>
    public double InverseLogSf(double logQ)
    {
        if (!(logQ <= 0))
        {
            return double.NaN;
        }

        if (logQ > -XMath.Constants.Ln2)
        {
            return InverseCdf(-DistributionMath.Expm1(logQ));
        }

        if (logQ >= DistributionMath.LogProbabilityLinearLimit)
        {
            return InverseSf(DistributionMath.Exp(logQ));
        }

        // In extreme upper tails, solve for ln(1 - x) via symmetry Beta(β, α).
        double logY = LowerLogQuantileFromLog(_beta, _alpha, logQ);
        if (logY <= -XMath.Constants.Ln2)
        {
            return -DistributionMath.Expm1(logY);
        }

        // For 1 - x > 1/2, recovering x from 1 - x cancels digits, so solve again for ln x.
        return DistributionMath.Exp(UpperLogQuantileFromLog(_alpha, _beta, logQ, -DistributionMath.Expm1(logY)));
    }

    // Solves ln(1 - I_x(a, b)) = logQ for s = ln x, giving an upper quantile x < 1/2 without going through 1 - x.
    // estimate approximates x; a nonpositive estimate starts the search from the smallest normal number.
    internal static double UpperLogQuantileFromLog(double a, double b, double logQ, double estimate)
    {
        double guess = DistributionMath.Log(Math.Max(estimate, NumericConstants.MinNormal));
        return DistributionMath.SolveIncreasing(
            (double s, out double derivative) =>
            {
                double x = DistributionMath.Exp(s);
                double value = XMath.Special.LogRegularizedIncompleteBetaComplement(a, b, x);
                derivative = DistributionMath.Exp(XMath.Special.LogBetaPrefix(a, b, x, 1 - x) - DistributionMath.Log1p(-x) - value);
                return -value;
            },
            -logQ, guess, NumericConstants.SqrtMachineEpsilon, upper: -XMath.Constants.Ln2);
    }

    // Solves ln I_x(a, b) = logP for t = ln x in the deep lower tail.
    internal static double LowerLogQuantileFromLog(double a, double b, double logP)
    {
        if (double.IsNegativeInfinity(logP))
        {
            return double.NegativeInfinity;
        }

        double logMinNormal = DistributionMath.Log(NumericConstants.MinNormal);
        // Asymptotic initial guess from I_x(a, b) ≈ x^a / (a B(a, b)).
        double guess = Math.Min((logP + DistributionMath.Log(a) + XMath.Special.LogBeta(a, b)) / a, -NumericConstants.MachineEpsilon);
        return DistributionMath.SolveIncreasing(
            (double t, out double derivative) =>
            {
                double value = DistributionMath.LogRegularizedIncompleteBetaFromLog(a, b, t);
                if (t < logMinNormal)
                {
                    derivative = a;
                }
                else
                {
                    double x = DistributionMath.Exp(t);
                    double y = 1 - x;
                    derivative = DistributionMath.Exp(XMath.Special.LogBetaPrefix(a, b, x, y) - DistributionMath.Log1p(-x) - value);
                }

                return value;
            },
            logP, guess, 1 / Math.Max(a, 1), upper: 0);
    }

    /// <inheritdoc/>
    public double Sample(IRandomSource random)
    {
        ArgumentNullException.ThrowIfNull(random);
        return SampleCore(random);
    }

    /// <inheritdoc/>
    public void Sample(IRandomSource random, Span<double> destination)
    {
        ArgumentNullException.ThrowIfNull(random);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = SampleCore(random);
        }
    }

    private double SampleCore(IRandomSource random)
    {
        double logA = Sampling.LogStandardGamma(random, _alpha);
        double logB = Sampling.LogStandardGamma(random, _beta);
        return 1 / (1 + DistributionMath.Exp(logB - logA));
    }
}
