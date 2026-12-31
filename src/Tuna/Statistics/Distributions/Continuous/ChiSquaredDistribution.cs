using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

/// <summary>
/// Represents the chi-squared distribution <c>χ²(ν)</c> (equivalent to a gamma distribution with shape <c>ν/2</c> and scale 2).
/// <para>カイ二乗分布 <c>χ²(ν)</c>（形状 <c>ν/2</c>、尺度 2 のガンマ分布と同値）を表します。</para>
/// </summary>
public readonly partial struct ChiSquaredDistribution : IContinuousDistribution
{
    private readonly GammaDistribution _gamma;

    /// <summary>
    /// Initializes a new instance of <see cref="ChiSquaredDistribution"/> with the specified degrees of freedom.
    /// <para>自由度を指定して <see cref="ChiSquaredDistribution"/> を初期化します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">The degrees of freedom <c>ν</c> (positive and finite, with <c>ν/2</c> representable as a positive value; need not be an integer). / 自由度 <c>ν</c>（正かつ有限で、<c>ν/2</c> が正の値として表現できること。整数でなくてもよい）。</param>
    /// <exception cref="DistributionParameterOutOfRangeException"><paramref name="degreesOfFreedom"/> is not positive and finite, or <c>degreesOfFreedom / 2</c> underflows to zero. / <paramref name="degreesOfFreedom"/> が正の有限値でない、または <c>degreesOfFreedom / 2</c> が 0 にアンダーフローする場合。</exception>
    public ChiSquaredDistribution(double degreesOfFreedom)
    {
        DistributionArgument.PositiveFinite(degreesOfFreedom, nameof(degreesOfFreedom));
        double half = 0.5 * degreesOfFreedom;
        if (!(half > 0))
        {
            throw new DistributionParameterOutOfRangeException(
                nameof(degreesOfFreedom), degreesOfFreedom, "Half of the degrees of freedom must be positive.");
        }

        _gamma = new GammaDistribution(half, 2);
    }

    /// <summary>
    /// Gets the degrees of freedom <c>ν</c>.
    /// <para>自由度 <c>ν</c> を取得します。</para>
    /// </summary>
    public double DegreesOfFreedom => 2 * _gamma.Shape;

    /// <inheritdoc/>
    public double Mean => _gamma.Mean;

    /// <inheritdoc/>
    public double Variance => _gamma.Variance;

    /// <inheritdoc/>
    public double StandardDeviation => _gamma.StandardDeviation;

    /// <inheritdoc/>
    public double Skewness => _gamma.Skewness;

    /// <inheritdoc/>
    public double ExcessKurtosis => _gamma.ExcessKurtosis;

    /// <inheritdoc/>
    public double Entropy => _gamma.Entropy;

    /// <inheritdoc/>
    public double Median => _gamma.Median;

    /// <inheritdoc/>
    public double SupportMinimum => 0;

    /// <inheritdoc/>
    public double SupportMaximum => double.PositiveInfinity;

    /// <inheritdoc/>
    public double Pdf(double x) => _gamma.Pdf(x);

    /// <inheritdoc/>
    public double LogPdf(double x) => _gamma.LogPdf(x);

    /// <inheritdoc/>
    public double Cdf(double x) => _gamma.Cdf(x);

    /// <inheritdoc/>
    public double Sf(double x) => _gamma.Sf(x);

    /// <inheritdoc/>
    public double LogCdf(double x) => _gamma.LogCdf(x);

    /// <inheritdoc/>
    public double LogSf(double x) => _gamma.LogSf(x);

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
    public double InverseCdf(double p) => _gamma.InverseCdf(p);

    /// <inheritdoc/>
    public double InverseSf(double q) => _gamma.InverseSf(q);

    /// <inheritdoc/>
    public double InverseLogCdf(double logP) => _gamma.InverseLogCdf(logP);

    /// <inheritdoc/>
    public double InverseLogSf(double logQ) => _gamma.InverseLogSf(logQ);

    /// <inheritdoc/>
    public double Sample(IRandomSource random) => _gamma.Sample(random);

    /// <inheritdoc/>
    public void Sample(IRandomSource random, Span<double> destination) => _gamma.Sample(random, destination);
}
