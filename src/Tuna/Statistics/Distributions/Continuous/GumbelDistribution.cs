using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

/// <summary>
/// Represents the Gumbel (Type I extreme value for maxima) distribution with location <c>μ</c> and scale <c>β</c>.
/// <para>位置 <c>μ</c>、尺度 <c>β</c> を持つガンベル分布（最大値の I 型極値分布）を表します。</para>
/// </summary>
/// <remarks>
/// <para>
/// This is the right-skewed maximum extreme value distribution with CDF <c>exp(-exp(-(x - μ)/β))</c>.
/// The minimum extreme value distribution corresponds to <c>-X</c>.
/// </para>
/// <para>
/// 累積分布関数が <c>exp(-exp(-(x - μ)/β))</c> で与えられる右歪みの最大値極値分布です。
/// 最小値の極値分布は <c>-X</c> に対応します。
/// </para>
/// </remarks>
public readonly partial struct GumbelDistribution : IContinuousDistribution
{
    // 12 * sqrt(6) * zeta(3) / pi^3
    private const double StandardSkewness = 1.1395470994046486;

    // -ln(ln 2)
    private const double StandardMedian = 0.36651292058166435;

    private readonly double _location;
    private readonly double _scale;

    /// <summary>
    /// Initializes a new instance of <see cref="GumbelDistribution"/> with the specified location and scale.
    /// <para>位置および尺度パラメーターを指定して <see cref="GumbelDistribution"/> を初期化します。</para>
    /// </summary>
    /// <param name="location">The location parameter <c>μ</c> (finite; also the mode). / 位置パラメーター <c>μ</c>（有限、最頻値）。</param>
    /// <param name="scale">The scale parameter <c>β</c> (positive and finite). / 尺度パラメーター <c>β</c>（正かつ有限）。</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="location"/> is not finite, or <paramref name="scale"/> is not positive and finite. / <paramref name="location"/> が有限でない、または <paramref name="scale"/> が正の有限値でない場合。</exception>
    public GumbelDistribution(double location, double scale)
        : this(location, scale, forDifferentiation: false)
    {
    }

    private GumbelDistribution(double location, double scale, bool forDifferentiation)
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
    /// Gets the scale parameter <c>β</c>.
    /// <para>尺度パラメーター <c>β</c> を取得します。</para>
    /// </summary>
    public double Scale => _scale;

    /// <inheritdoc/>
    public double Mean => DistributionMath.Unstandardize(_location, _scale, XMath.Special.EulerGamma);

    /// <inheritdoc/>
    public double Variance => XMath.Constants.PiSquaredOver6 * _scale * _scale;

    /// <inheritdoc/>
    public double StandardDeviation => 1.282549830161864 * _scale;

    /// <inheritdoc/>
    public double Skewness => StandardSkewness;

    /// <inheritdoc/>
    public double ExcessKurtosis => 2.4;

    /// <inheritdoc/>
    public double Entropy => DistributionMath.Log(_scale) + (XMath.Special.EulerGamma + 1);

    /// <inheritdoc/>
    public double Median => DistributionMath.Unstandardize(_location, _scale, StandardMedian);

    /// <inheritdoc/>
    public double SupportMinimum => double.NegativeInfinity;

    /// <inheritdoc/>
    public double SupportMaximum => double.PositiveInfinity;

    private double Standardize(double x) => DistributionMath.Standardize(x, _location, _scale);

    /// <inheritdoc/>
    public double Pdf(double x)
    {
        double z = Standardize(x);
        double t = DistributionMath.Exp(-z);
        // exp(-t) underflows to 0 for t > 746; guard avoids Inf * 0 = NaN when t = +Inf.
        double standard = t > 746 ? 0 : t * DistributionMath.Exp(-t);
        if (standard >= NumericConstants.MinNormal)
        {
            return standard / _scale;
        }

        return double.IsNaN(standard) ? double.NaN : DistributionMath.Exp(LogPdf(x));
    }

    /// <inheritdoc/>
    public double LogPdf(double x) => LogPdfValue(Standardize(x), DistributionMath.Log(_scale));

    private static double LogPdfValue(double z, double logScale)
    {
        double t = DistributionMath.Exp(-z);
        return double.IsPositiveInfinity(t) ? double.NegativeInfinity : -z - t - logScale;
    }

    /// <inheritdoc/>
    public double Cdf(double x) => DistributionMath.Exp(-DistributionMath.Exp(-Standardize(x)));

    /// <inheritdoc/>
    public double Sf(double x) => -DistributionMath.Expm1(-DistributionMath.Exp(-Standardize(x)));

    /// <inheritdoc/>
    public double LogCdf(double x) => -DistributionMath.Exp(-Standardize(x));

    /// <inheritdoc/>
    public double LogSf(double x)
    {
        double z = Standardize(x);
        double t = DistributionMath.Exp(-z);
        // When t is subnormal, ln(1 - exp(-t)) = ln(t) + O(t) = -z within floating-point precision.
        return t >= NumericConstants.MinNormal ? DistributionMath.Log1mExp(-t) : -z;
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

    private double FromNegativeLogP(double negativeLogP) =>
        DistributionMath.Unstandardize(_location, _scale, -DistributionMath.Log(negativeLogP));

    /// <inheritdoc/>
    public double InverseCdf(double p) => p >= 0 && p <= 1 ? FromNegativeLogP(-DistributionMath.Log(p)) : double.NaN;

    /// <inheritdoc/>
    public double InverseSf(double q) => q >= 0 && q <= 1 ? FromNegativeLogP(-DistributionMath.Log1p(-q)) : double.NaN;

    /// <inheritdoc/>
    public double InverseLogCdf(double logP) => logP <= 0 ? FromNegativeLogP(-logP) : double.NaN;

    /// <inheritdoc/>
    public double InverseLogSf(double logQ)
    {
        if (!(logQ <= 0))
        {
            return double.NaN;
        }

        // For logQ < -40, -ln(-ln(1 - e^logQ)) = -logQ - e^logQ/2 + ... agrees with -logQ within ε even if e^logQ underflows.
        return logQ < -40
            ? DistributionMath.Unstandardize(_location, _scale, -logQ)
            : FromNegativeLogP(-DistributionMath.Log1mExp(logQ));
    }

    private double SampleCore(IRandomSource random) => FromNegativeLogP(-DistributionMath.Log(random.NextDoubleOpen()));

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
