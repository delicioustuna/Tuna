using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

/// <summary>
/// Represents the gamma distribution parameterized by shape <c>k</c> and scale <c>θ</c> on <c>[0, ∞)</c>.
/// <para>形状 <c>k</c> と尺度 <c>θ</c> でパラメータ化された <c>[0, ∞)</c> 上のガンマ分布を表します。</para>
/// </summary>
public readonly partial struct GammaDistribution : IContinuousDistribution
{
    private readonly double _shape;
    private readonly double _scale;

    /// <summary>
    /// Initializes a new instance of <see cref="GammaDistribution"/> with the specified shape and scale.
    /// <para>形状および尺度パラメータを指定して <see cref="GammaDistribution"/> を初期化します。</para>
    /// </summary>
    /// <param name="shape">The shape parameter <c>k</c> (positive and finite). / 形状パラメータ <c>k</c>（正かつ有限）。</param>
    /// <param name="scale">The scale parameter <c>θ</c> (positive and finite). / 尺度パラメータ <c>θ</c>（正かつ有限）。</param>
    /// <exception cref="DistributionParameterOutOfRangeException"><paramref name="shape"/> or <paramref name="scale"/> is not positive and finite. / <paramref name="shape"/> または <paramref name="scale"/> が正の有限値でない場合。</exception>
    public GammaDistribution(double shape, double scale)
    {
        DistributionArgument.PositiveFinite(shape, nameof(shape));
        DistributionArgument.PositiveFinite(scale, nameof(scale));
        _shape = shape;
        _scale = scale;
    }

    /// <summary>
    /// Creates a <see cref="GammaDistribution"/> from shape <c>k</c> and rate <c>β = 1/θ</c>.
    /// <para>形状 <c>k</c> と率 <c>β = 1/θ</c> を指定して <see cref="GammaDistribution"/> を生成します。</para>
    /// </summary>
    /// <param name="shape">The shape parameter <c>k</c> (positive and finite). / 形状パラメータ <c>k</c>（正かつ有限）。</param>
    /// <param name="rate">The rate parameter <c>β = 1/θ</c> (positive, with finite reciprocal). / 率パラメータ <c>β = 1/θ</c>（正で、逆数が有限）。</param>
    /// <returns>A gamma distribution with shape <paramref name="shape"/> and scale <c>1 / rate</c>. / 形状 <paramref name="shape"/>、尺度 <c>1 / rate</c> のガンマ分布。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException"><paramref name="shape"/> or <paramref name="rate"/> is not positive and finite, or <c>1 / rate</c> overflows. / <paramref name="shape"/> または <paramref name="rate"/> が正の有限値でない、または <c>1 / rate</c> がオーバーフローする場合。</exception>
    public static GammaDistribution FromShapeRate(double shape, double rate)
    {
        DistributionArgument.PositiveFinite(shape, nameof(shape));
        DistributionArgument.PositiveFinite(rate, nameof(rate));
        double scale = 1 / rate;
        if (!(scale > 0) || !double.IsFinite(scale))
        {
            throw new DistributionParameterOutOfRangeException(nameof(rate), rate, "The reciprocal of the rate must be positive and finite.");
        }

        return new GammaDistribution(shape, scale);
    }

    /// <summary>
    /// Gets the shape parameter <c>k</c>.
    /// <para>形状パラメータ <c>k</c> を取得します。</para>
    /// </summary>
    public double Shape => _shape;

    /// <summary>
    /// Gets the scale parameter <c>θ</c>.
    /// <para>尺度パラメータ <c>θ</c> を取得します。</para>
    /// </summary>
    public double Scale => _scale;

    /// <summary>
    /// Gets the rate parameter <c>1/θ</c>.
    /// <para>率パラメータ <c>1/θ</c> を取得します。</para>
    /// </summary>
    public double Rate => 1 / _scale;

    /// <inheritdoc/>
    public double Mean => _shape * _scale;

    /// <inheritdoc/>
    public double Variance => _shape * _scale * _scale;

    /// <inheritdoc/>
    public double StandardDeviation => Math.Sqrt(_shape) * _scale;

    /// <inheritdoc/>
    public double Skewness => 2 / Math.Sqrt(_shape);

    /// <inheritdoc/>
    public double ExcessKurtosis => 6 / _shape;

    /// <inheritdoc/>
    public double Entropy => DistributionMath.Log(_scale) + StandardEntropy(_shape);

    internal static double StandardEntropy(double shape)
    {
        if (shape < 1)
        {
            return shape + XMath.Special.LogGamma(shape) + (1 - shape) * XMath.Special.Digamma(shape);
        }

        // Adding ln √(2π) to 0.5 ln k first rounds it to a coarse grid in the same direction for every k; add it to the small k-dependent terms first.
        return 0.5 * DistributionMath.Log(shape) + (XMath.Constants.LnSqrtTwoPi + (0.5 - 0.5 / shape
            + DistributionMath.StirlingRemainder(shape) + (shape - 1) * DistributionMath.DigammaRemainder(shape)));
    }

    /// <inheritdoc/>
    public double Median => InverseCdf(0.5);

    /// <inheritdoc/>
    public double SupportMinimum => 0;

    /// <inheritdoc/>
    public double SupportMaximum => double.PositiveInfinity;

    private static bool IsRegular(double y) => y >= NumericConstants.MinNormal && y < double.PositiveInfinity;

    /// <inheritdoc/>
    public double Pdf(double x)
    {
        if (double.IsNaN(x))
        {
            return double.NaN;
        }

        if (x < 0 || double.IsPositiveInfinity(x))
        {
            return 0;
        }

        if (x == 0)
        {
            return _shape < 1 ? double.PositiveInfinity : _shape == 1 ? 1 / _scale : 0;
        }

        double y = x / _scale;
        if (IsRegular(y))
        {
            double prefix = XMath.Special.GammaPrefix(_shape, y);
            if (prefix >= NumericConstants.MinNormal && prefix < double.PositiveInfinity)
            {
                return prefix / x;
            }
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

        if (x < 0 || double.IsPositiveInfinity(x))
        {
            return double.NegativeInfinity;
        }

        if (x == 0)
        {
            return _shape < 1 ? double.PositiveInfinity : _shape == 1 ? -DistributionMath.Log(_scale) : double.NegativeInfinity;
        }

        double y = x / _scale;
        if (IsRegular(y))
        {
            return XMath.Special.LogGammaPrefix(_shape, y) - DistributionMath.Log(x);
        }

        double logY = DistributionMath.Log(x) - DistributionMath.Log(_scale);
        return (_shape - 1) * logY - y - XMath.Special.LogGamma(_shape) - DistributionMath.Log(_scale);
    }

    private double LogLowerProbability(double x)
    {
        double y = x / _scale;
        return y >= NumericConstants.MinNormal
            ? XMath.Special.LogRegularizedGammaP(_shape, y)
            : DistributionMath.LogRegularizedGammaPFromLog(_shape, DistributionMath.Log(x) - DistributionMath.Log(_scale));
    }

    /// <inheritdoc/>
    public double Cdf(double x)
    {
        if (!(x > 0))
        {
            return double.IsNaN(x) ? double.NaN : 0;
        }

        double y = x / _scale;
        return y >= NumericConstants.MinNormal ? XMath.Special.RegularizedGammaP(_shape, y) : DistributionMath.Exp(LogLowerProbability(x));
    }

    /// <inheritdoc/>
    public double Sf(double x)
    {
        if (!(x > 0))
        {
            return double.IsNaN(x) ? double.NaN : 1;
        }

        double y = x / _scale;
        return y >= NumericConstants.MinNormal ? XMath.Special.RegularizedGammaQ(_shape, y) : -DistributionMath.Expm1(LogLowerProbability(x));
    }

    /// <inheritdoc/>
    public double LogCdf(double x)
    {
        if (!(x > 0))
        {
            return double.IsNaN(x) ? double.NaN : double.NegativeInfinity;
        }

        return LogLowerProbability(x);
    }

    /// <inheritdoc/>
    public double LogSf(double x)
    {
        if (!(x > 0))
        {
            return double.IsNaN(x) ? double.NaN : 0;
        }

        double y = x / _scale;
        return y >= NumericConstants.MinNormal
            ? XMath.Special.LogRegularizedGammaQ(_shape, y)
            : DistributionMath.Log1mExp(LogLowerProbability(x));
    }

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

        double y = XMath.Special.InverseRegularizedGammaP(_shape, p);
        if (y < NumericConstants.MinNormal && p > 0)
        {
            return LowerQuantileFromLog(DistributionMath.Log(p));
        }

        return _scale * y;
    }

    /// <inheritdoc/>
    public double InverseSf(double q)
    {
        if (!(q >= 0 && q <= 1))
        {
            return double.NaN;
        }

        double y = XMath.Special.InverseRegularizedGammaQ(_shape, q);
        if (y < NumericConstants.MinNormal && q < 1)
        {
            return LowerQuantileFromLog(DistributionMath.Log1p(-q));
        }

        return _scale * y;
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

        return LowerQuantileFromLog(logP);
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

        // For tiny shapes, Q(k, y) ≈ k*E₁(y) is tiny even for tiny y (e.g., k = 1e-308, logQ = -703 => y = 1e-208);
        // linear-space solver StandardUpperQuantileFromLog cannot reach near 0, so route through InverseSf or lower-tail log solve.
        if (logQ >= DistributionMath.Log(NumericConstants.MinNormal))
        {
            return InverseSf(DistributionMath.Exp(logQ));
        }

        if (logQ > XMath.Special.LogRegularizedGammaQ(_shape, NumericConstants.MinNormal))
        {
            return LowerQuantileFromLog(DistributionMath.Log1mExp(logQ));
        }

        return _scale * StandardUpperQuantileFromLog(_shape, logQ);
    }

    private double LowerQuantileFromLog(double logP)
    {
        if (double.IsNegativeInfinity(logP))
        {
            return 0;
        }

        double t = StandardLowerLogQuantileFromLog(_shape, logP);
        return DistributionMath.Exp(t + DistributionMath.Log(_scale));
    }

    // Solves ln P(shape, e^t) = logP for t = ln(x/scale).
    internal static double StandardLowerLogQuantileFromLog(double shape, double logP)
    {
        double guess = (logP + XMath.Special.LogGamma1p(shape)) / shape;
        if (shape > 1)
        {
            double approximation = DistributionMath.WilsonHilferty(shape, XMath.Special.InverseNormalLogCdf(logP));
            if (approximation > 0)
            {
                guess = Math.Max(guess, DistributionMath.Log(approximation));
            }
        }

        double logMinNormal = DistributionMath.Log(NumericConstants.MinNormal);
        return DistributionMath.SolveIncreasing(
            (double t, out double derivative) =>
            {
                double value = DistributionMath.LogRegularizedGammaPFromLog(shape, t);
                derivative = t < logMinNormal
                    ? shape
                    : DistributionMath.Exp(XMath.Special.LogGammaPrefix(shape, DistributionMath.Exp(t)) - value);
                return value;
            },
            logP, guess, 1 / Math.Sqrt(Math.Max(shape, 1)), upper: DistributionMath.Log(shape) + 1);
    }

    // Solves ln Q(shape, y) = logQ for y in the deep upper tail.
    internal static double StandardUpperQuantileFromLog(double shape, double logQ)
    {
        if (double.IsNegativeInfinity(logQ))
        {
            return double.PositiveInfinity;
        }

        // Asymptotic initial guess from Q(k, y) ≈ y^(k-1) e^(-y) / Γ(k).
        double guess = -logQ + (shape - 1) * DistributionMath.Log(-logQ) - XMath.Special.LogGamma(shape);
        if (shape > 1)
        {
            double approximation = DistributionMath.WilsonHilferty(shape, XMath.Special.InverseNormalLogSf(logQ));
            if (approximation > guess || !(guess > 0))
            {
                guess = approximation;
            }
        }

        if (!(guess > 0))
        {
            guess = -logQ;
        }

        return DistributionMath.SolveIncreasing(
            (double y, out double derivative) =>
            {
                double value = -XMath.Special.LogRegularizedGammaQ(shape, y);
                derivative = DistributionMath.Exp(XMath.Special.LogGammaPrefix(shape, y) - DistributionMath.Log(y) + value);
                return value;
            },
            -logQ, guess, Math.Max(1, Math.Sqrt(shape)), lower: 0);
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

    private double SampleCore(IRandomSource random) =>
        _shape >= 1
            ? _scale * Sampling.StandardGamma(random, _shape)
            : DistributionMath.Exp(Sampling.LogStandardGamma(random, _shape) + DistributionMath.Log(_scale));
}
