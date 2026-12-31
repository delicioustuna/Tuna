using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

/// <summary>
/// Represents the exponential distribution parameterized by rate <c>λ</c> on <c>[0, ∞)</c>.
/// <para>率パラメータ <c>λ</c> でパラメータ化された <c>[0, ∞)</c> 上の指数分布を表します。</para>
/// </summary>
public readonly partial struct ExponentialDistribution : IContinuousDistribution
{
    private readonly double _rate;

    /// <summary>
    /// Initializes a new instance of <see cref="ExponentialDistribution"/> with the specified rate parameter.
    /// <para>率パラメータを指定して <see cref="ExponentialDistribution"/> を初期化します。</para>
    /// </summary>
    /// <param name="rate">The rate parameter <c>λ</c> (positive and finite; the mean is <c>1/λ</c>). / 率パラメータ <c>λ</c>（正かつ有限。平均は <c>1/λ</c>）。</param>
    /// <exception cref="DistributionParameterOutOfRangeException"><paramref name="rate"/> is not positive and finite. / <paramref name="rate"/> が正の有限値でない場合。</exception>
    public ExponentialDistribution(double rate)
    {
        DistributionArgument.PositiveFinite(rate, nameof(rate));
        _rate = rate;
    }

    /// <summary>
    /// Creates an <see cref="ExponentialDistribution"/> from its scale (mean) parameter <c>θ = 1/λ</c>.
    /// <para>尺度（平均）パラメータ <c>θ = 1/λ</c> を指定して <see cref="ExponentialDistribution"/> を生成します。</para>
    /// </summary>
    /// <param name="scale">The scale parameter <c>θ</c> (positive, with finite reciprocal). / 尺度パラメータ <c>θ</c>（正で、逆数が有限）。</param>
    /// <returns>An exponential distribution with rate <c>1 / scale</c>. / 率 <c>1 / scale</c> の指数分布。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException"><paramref name="scale"/> is not positive and finite, or <c>1 / scale</c> overflows. / <paramref name="scale"/> が正の有限値でない、または <c>1 / scale</c> がオーバーフローする場合。</exception>
    public static ExponentialDistribution FromScale(double scale)
    {
        DistributionArgument.PositiveFinite(scale, nameof(scale));
        double rate = 1 / scale;
        if (!(rate > 0) || !double.IsFinite(rate))
        {
            throw new DistributionParameterOutOfRangeException(nameof(scale), scale, "The reciprocal of the scale must be positive and finite.");
        }

        return new ExponentialDistribution(rate);
    }

    /// <summary>
    /// Gets the rate parameter <c>λ</c>.
    /// <para>率パラメータ <c>λ</c> を取得します。</para>
    /// </summary>
    public double Rate => _rate;

    /// <summary>
    /// Gets the scale parameter <c>1/λ</c>.
    /// <para>尺度パラメータ <c>1/λ</c> を取得します。</para>
    /// </summary>
    public double Scale => 1 / _rate;

    /// <inheritdoc/>
    public double Mean => 1 / _rate;

    /// <inheritdoc/>
    public double Variance => 1 / (_rate * _rate);

    /// <inheritdoc/>
    public double StandardDeviation => 1 / _rate;

    /// <inheritdoc/>
    public double Skewness => 2;

    /// <inheritdoc/>
    public double ExcessKurtosis => 6;

    /// <inheritdoc/>
    public double Entropy => 1 - DistributionMath.Log(_rate);

    /// <inheritdoc/>
    public double Median => XMath.Constants.Ln2 / _rate;

    /// <inheritdoc/>
    public double SupportMinimum => 0;

    /// <inheritdoc/>
    public double SupportMaximum => double.PositiveInfinity;

    /// <inheritdoc/>
    public double Pdf(double x)
    {
        if (x < 0)
        {
            return 0;
        }

        double standard = DistributionMath.Exp(-_rate * x);
        // A subnormal or zero e^(-λx) loses precision before the multiplication by a large rate; exponentiate the log density instead.
        return standard >= NumericConstants.MinNormal || double.IsNaN(standard)
            ? _rate * standard
            : DistributionMath.Exp(LogPdfValue(x, DistributionMath.Log(_rate)));
    }

    /// <inheritdoc/>
    public double LogPdf(double x) => LogPdfValue(x, DistributionMath.Log(_rate));

    private double LogPdfValue(double x, double logRate) => x < 0 ? double.NegativeInfinity : logRate - _rate * x;

    /// <inheritdoc/>
    public double Cdf(double x) => x <= 0 ? 0 : -DistributionMath.Expm1(-_rate * x);

    /// <inheritdoc/>
    public double Sf(double x) => x <= 0 ? 1 : DistributionMath.Exp(-_rate * x);

    /// <inheritdoc/>
    public double LogCdf(double x)
    {
        if (x <= 0)
        {
            return double.NegativeInfinity;
        }

        // A subnormal or zero λx has lost digits, so use ln(1 - e^(-λx)) ≈ ln λ + ln x (the omitted -λx/2 is far below ε).
        double t = _rate * x;
        return t >= NumericConstants.MinNormal ? DistributionMath.Log1mExp(-t) : DistributionMath.Log(_rate) + DistributionMath.Log(x);
    }

    /// <inheritdoc/>
    public double LogSf(double x) => x <= 0 ? 0 : -_rate * x;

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
    public double InverseCdf(double p) => p >= 0 && p <= 1 ? -DistributionMath.Log1p(-p) / _rate : double.NaN;

    /// <inheritdoc/>
    public double InverseSf(double q) => q >= 0 && q <= 1 ? -DistributionMath.Log(q) / _rate : double.NaN;

    /// <inheritdoc/>
    public double InverseLogCdf(double logP)
    {
        if (!(logP <= 0))
        {
            return double.NaN;
        }

        // Where e^logP is subnormal, -ln(1 - e^logP) / λ ≈ e^logP / λ is computed as one exponential to keep the digits.
        double probability = DistributionMath.Exp(logP);
        return probability >= NumericConstants.MinNormal ? -DistributionMath.Log1mExp(logP) / _rate : DistributionMath.Exp(logP - DistributionMath.Log(_rate));
    }

    /// <inheritdoc/>
    public double InverseLogSf(double logQ) => logQ <= 0 ? -logQ / _rate : double.NaN;

    /// <inheritdoc/>
    public double Sample(IRandomSource random)
    {
        ArgumentNullException.ThrowIfNull(random);
        return Ziggurat.StandardExponential(random) / _rate;
    }

    /// <inheritdoc/>
    public void Sample(IRandomSource random, Span<double> destination)
    {
        ArgumentNullException.ThrowIfNull(random);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = Ziggurat.StandardExponential(random) / _rate;
        }
    }
}
