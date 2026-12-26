using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

/// <summary>
/// Represents the logistic distribution with location <c>μ</c> and scale <c>s</c>.
/// <para>位置 <c>μ</c>、尺度 <c>s</c> を持つロジスティック分布を表します。</para>
/// </summary>
public readonly partial struct LogisticDistribution : IContinuousDistribution
{
    private readonly double _location;
    private readonly double _scale;

    /// <summary>
    /// Initializes a new instance of <see cref="LogisticDistribution"/> with the specified location and scale.
    /// <para>位置および尺度パラメーターを指定して <see cref="LogisticDistribution"/> を初期化します。</para>
    /// </summary>
    /// <param name="location">The location parameter <c>μ</c> (finite). / 位置パラメーター <c>μ</c>（有限）。</param>
    /// <param name="scale">The scale parameter <c>s</c> (positive and finite). / 尺度パラメーター <c>s</c>（正かつ有限）。</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="location"/> is not finite, or <paramref name="scale"/> is not positive and finite. / <paramref name="location"/> が有限でない、または <paramref name="scale"/> が正の有限値でない場合。</exception>
    public LogisticDistribution(double location, double scale)
        : this(location, scale, forDifferentiation: false)
    {
    }

    private LogisticDistribution(double location, double scale, bool forDifferentiation)
    {
        DistributionArgument.Finite(location, nameof(location), forDifferentiation);
        DistributionArgument.PositiveFinite(scale, nameof(scale), forDifferentiation);
        _location = location;
        _scale = scale;
    }

    /// <summary>
    /// Gets the location parameter <c>μ</c>.
    /// <para>位置パラメーター <c>μ</c> を取得します。</para>
    /// </summary>
    public double Location => _location;

    /// <summary>
    /// Gets the scale parameter <c>s</c>.
    /// <para>尺度パラメーター <c>s</c> を取得します。</para>
    /// </summary>
    public double Scale => _scale;

    /// <inheritdoc/>
    public double Mean => _location;

    /// <inheritdoc/>
    public double Variance => Math.PI * Math.PI / 3 * _scale * _scale;

    /// <inheritdoc/>
    public double StandardDeviation => Math.PI / XMath.Constants.Sqrt3 * _scale;

    /// <inheritdoc/>
    public double Skewness => 0;

    /// <inheritdoc/>
    public double ExcessKurtosis => 1.2;

    /// <inheritdoc/>
    public double Entropy => DistributionMath.Log(_scale) + 2;

    /// <inheritdoc/>
    public double Median => _location;

    /// <inheritdoc/>
    public double SupportMinimum => double.NegativeInfinity;

    /// <inheritdoc/>
    public double SupportMaximum => double.PositiveInfinity;

    private double Standardize(double x) => DistributionMath.Standardize(x, _location, _scale);

    /// <inheritdoc/>
    public double Pdf(double x)
    {
        double z = Standardize(x);
        double e = DistributionMath.Exp(-Math.Abs(z));
        double denominator = 1 + e;
        double standard = e / (denominator * denominator);
        // A subnormal or zero standard density loses precision before the division by a small scale; exponentiate the log density instead.
        return standard >= NumericConstants.MinNormal || double.IsNaN(standard)
            ? standard / _scale
            : DistributionMath.Exp(LogPdfValue(z, DistributionMath.Log(_scale)));
    }

    /// <inheritdoc/>
    public double LogPdf(double x) => LogPdfValue(Standardize(x), DistributionMath.Log(_scale));

    private static double LogPdfValue(double z, double logScale)
    {
        double t = Math.Abs(z);
        return -t - 2 * DistributionMath.Log1p(DistributionMath.Exp(-t)) - logScale;
    }

    /// <inheritdoc/>
    public double Cdf(double x) => StandardCdf(Standardize(x));

    /// <inheritdoc/>
    public double Sf(double x) => StandardCdf(-Standardize(x));

    /// <inheritdoc/>
    public double LogCdf(double x) => -DistributionMath.Log1pExp(-Standardize(x));

    /// <inheritdoc/>
    public double LogSf(double x) => -DistributionMath.Log1pExp(Standardize(x));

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

    private static double StandardCdf(double t)
    {
        if (t < 0)
        {
            double e = DistributionMath.Exp(t);
            return e / (1 + e);
        }

        return 1 / (1 + DistributionMath.Exp(-t));
    }

    /// <inheritdoc/>
    public double InverseCdf(double p) => p >= 0 && p <= 1 ? DistributionMath.Unstandardize(_location, _scale, DistributionMath.Logit(p)) : double.NaN;

    /// <inheritdoc/>
    public double InverseSf(double q) => q >= 0 && q <= 1 ? DistributionMath.Unstandardize(_location, _scale, -DistributionMath.Logit(q)) : double.NaN;

    /// <inheritdoc/>
    public double InverseLogCdf(double logP) =>
        logP <= 0 ? DistributionMath.Unstandardize(_location, _scale, logP - DistributionMath.Log1mExp(logP)) : double.NaN;

    /// <inheritdoc/>
    public double InverseLogSf(double logQ) =>
        logQ <= 0 ? DistributionMath.Unstandardize(_location, _scale, -(logQ - DistributionMath.Log1mExp(logQ))) : double.NaN;

    private double SampleCore(IRandomSource random) => DistributionMath.Unstandardize(_location, _scale, DistributionMath.Logit(random.NextDoubleOpen()));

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
}
