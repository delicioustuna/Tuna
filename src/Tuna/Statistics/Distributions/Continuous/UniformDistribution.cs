using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

/// <summary>
/// Represents the continuous uniform distribution <c>U(a, b)</c> on <c>[a, b]</c>.
/// <para><c>[a, b]</c> 上の連続一様分布 <c>U(a, b)</c> を表します。</para>
/// </summary>
public readonly partial struct UniformDistribution : IContinuousDistribution
{
    private readonly double _lower;
    private readonly double _upper;
    private readonly double _width;

    /// <summary>
    /// Initializes a new instance of <see cref="UniformDistribution"/> over the specified interval.
    /// <para>区間の下端と上端を指定して <see cref="UniformDistribution"/> を初期化します。</para>
    /// </summary>
    /// <param name="lower">The lower bound <c>a</c> (finite). / 下端 <c>a</c>（有限）。</param>
    /// <param name="upper">The upper bound <c>b</c> (<c>a &lt; b</c> with finite width <c>b - a</c>). / 上端 <c>b</c>（<c>a &lt; b</c> かつ幅 <c>b - a</c> が有限）。</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="lower"/> or <paramref name="upper"/> is not finite, or <c>upper - lower</c> is not positive and finite. / <paramref name="lower"/> または <paramref name="upper"/> が有限でない、または <c>upper - lower</c> が正の有限値でない場合。</exception>
    public UniformDistribution(double lower, double upper)
        : this(lower, upper, forDifferentiation: false)
    {
    }

    private UniformDistribution(double lower, double upper, bool forDifferentiation)
    {
        DistributionArgument.Finite(lower, nameof(lower), forDifferentiation);
        DistributionArgument.Finite(upper, nameof(upper), forDifferentiation);
        double width = upper - lower;
        if (!(width > 0 && double.IsFinite(width)))
        {
            throw DistributionArgument.ParameterOutOfRange(forDifferentiation, nameof(upper), upper, "The upper bound must exceed the lower bound by a finite width.");
        }

        _lower = lower;
        _upper = upper;
        _width = width;
    }

    /// <summary>
    /// Gets the lower bound <c>a</c>.
    /// <para>下端 <c>a</c> を取得します。</para>
    /// </summary>
    public double Lower => _lower;

    /// <summary>
    /// Gets the upper bound <c>b</c>.
    /// <para>上端 <c>b</c> を取得します。</para>
    /// </summary>
    public double Upper => _upper;

    /// <inheritdoc/>
    public double Mean => 0.5 * _lower + 0.5 * _upper;

    /// <inheritdoc/>
    public double Variance => _width * _width / 12;

    /// <inheritdoc/>
    public double StandardDeviation => _width / Math.Sqrt(12);

    /// <inheritdoc/>
    public double Skewness => 0;

    /// <inheritdoc/>
    public double ExcessKurtosis => -1.2;

    /// <inheritdoc/>
    public double Entropy => DistributionMath.Log(_width);

    /// <inheritdoc/>
    public double Median => Mean;

    /// <inheritdoc/>
    public double SupportMinimum => _lower;

    /// <inheritdoc/>
    public double SupportMaximum => _upper;

    /// <inheritdoc/>
    public double Pdf(double x) => double.IsNaN(x) ? double.NaN : x >= _lower && x <= _upper ? 1 / _width : 0;

    /// <inheritdoc/>
    public double LogPdf(double x) => LogPdfValue(x, -DistributionMath.Log(_width));

    private double LogPdfValue(double x, double logDensity) =>
        double.IsNaN(x) ? double.NaN : x >= _lower && x <= _upper ? logDensity : double.NegativeInfinity;

    /// <inheritdoc/>
    public double Cdf(double x) => x <= _lower ? 0 : x >= _upper ? 1 : double.IsNaN(x) ? double.NaN : (x - _lower) / _width;

    /// <inheritdoc/>
    public double Sf(double x) => x <= _lower ? 1 : x >= _upper ? 0 : double.IsNaN(x) ? double.NaN : (_upper - x) / _width;

    /// <inheritdoc/>
    public double LogCdf(double x)
    {
        double p = Cdf(x);
        if (p < NumericConstants.MinNormal && x > _lower)
        {
            // Take logs before dividing when the ratio underflows or becomes subnormal on very wide intervals.
            return DistributionMath.Log(x - _lower) - DistributionMath.Log(_width);
        }

        // Use Log1p(-Sf(x)) above 0.5 to avoid rounding p near 1.
        return p <= 0.5 ? DistributionMath.Log(p) : DistributionMath.Log1p(-Sf(x));
    }

    /// <inheritdoc/>
    public double LogSf(double x)
    {
        double q = Sf(x);
        if (q < NumericConstants.MinNormal && x < _upper)
        {
            return DistributionMath.Log(_upper - x) - DistributionMath.Log(_width);
        }

        return q <= 0.5 ? DistributionMath.Log(q) : DistributionMath.Log1p(-Cdf(x));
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

        return p <= 0.5 ? _lower + p * _width : _upper - (1 - p) * _width;
    }

    /// <inheritdoc/>
    public double InverseSf(double q)
    {
        if (!(q >= 0 && q <= 1))
        {
            return double.NaN;
        }

        return q <= 0.5 ? _upper - q * _width : _lower + (1 - q) * _width;
    }

    /// <inheritdoc/>
    public double InverseLogCdf(double logP)
    {
        if (!(logP <= 0))
        {
            return double.NaN;
        }

        return logP > -XMath.Constants.Ln2 ? InverseSf(-DistributionMath.Expm1(logP)) : _lower + Offset(logP);
    }

    /// <inheritdoc/>
    public double InverseLogSf(double logQ)
    {
        if (!(logQ <= 0))
        {
            return double.NaN;
        }

        return logQ > -XMath.Constants.Ln2 ? InverseCdf(-DistributionMath.Expm1(logQ)) : _upper - Offset(logQ);
    }

    private double Offset(double logP)
    {
        double p = DistributionMath.Exp(logP);
        return p >= NumericConstants.MinNormal ? p * _width : DistributionMath.Exp(logP + DistributionMath.Log(_width));
    }

    /// <inheritdoc/>
    public double Sample(IRandomSource random)
    {
        ArgumentNullException.ThrowIfNull(random);
        return _lower + random.NextDouble() * _width;
    }

    /// <inheritdoc/>
    public void Sample(IRandomSource random, Span<double> destination)
    {
        ArgumentNullException.ThrowIfNull(random);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = _lower + random.NextDouble() * _width;
        }
    }
}
