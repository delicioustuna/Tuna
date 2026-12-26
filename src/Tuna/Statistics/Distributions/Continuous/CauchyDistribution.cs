using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

/// <summary>
/// Represents the Cauchy distribution with location <c>x₀</c> and scale <c>γ</c>.
/// <para>位置 <c>x₀</c>、尺度 <c>γ</c> を持つコーシー分布を表します。</para>
/// </summary>
/// <remarks>
/// <para>
/// The mean, variance, standard deviation, skewness, and excess kurtosis are undefined and return <see cref="double.NaN"/>.
/// </para>
/// <para>
/// 平均、分散、標準偏差、歪度、および超過尖度は定義されないため <see cref="double.NaN"/> を返します。
/// </para>
/// </remarks>
public readonly partial struct CauchyDistribution : IContinuousDistribution
{
    private readonly double _location;
    private readonly double _scale;

    /// <summary>
    /// Initializes a new instance of <see cref="CauchyDistribution"/> with the specified location and scale.
    /// <para>位置および尺度パラメーターを指定して <see cref="CauchyDistribution"/> を初期化します。</para>
    /// </summary>
    /// <param name="location">The location parameter <c>x₀</c> (finite). / 位置パラメーター <c>x₀</c>（有限）。</param>
    /// <param name="scale">The scale parameter <c>γ</c> (positive and finite). / 尺度パラメーター <c>γ</c>（正かつ有限）。</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="location"/> is not finite, or <paramref name="scale"/> is not positive and finite. / <paramref name="location"/> が有限でない、または <paramref name="scale"/> が正の有限値でない場合。</exception>
    public CauchyDistribution(double location, double scale)
        : this(location, scale, forDifferentiation: false)
    {
    }

    private CauchyDistribution(double location, double scale, bool forDifferentiation)
    {
        DistributionArgument.Finite(location, nameof(location), forDifferentiation);
        DistributionArgument.PositiveFinite(scale, nameof(scale), forDifferentiation);
        _location = location;
        _scale = scale;
    }

    /// <summary>
    /// Gets the location parameter <c>x₀</c>.
    /// <para>位置パラメーター <c>x₀</c> を取得します。</para>
    /// </summary>
    public double Location => _location;

    /// <summary>
    /// Gets the scale parameter <c>γ</c>.
    /// <para>尺度パラメーター <c>γ</c> を取得します。</para>
    /// </summary>
    public double Scale => _scale;

    /// <inheritdoc/>
    public double Mean => double.NaN;

    /// <inheritdoc/>
    public double Variance => double.NaN;

    /// <inheritdoc/>
    public double StandardDeviation => double.NaN;

    /// <inheritdoc/>
    public double Skewness => double.NaN;

    /// <inheritdoc/>
    public double ExcessKurtosis => double.NaN;

    /// <inheritdoc/>
    public double Entropy => DistributionMath.Log(4 * Math.PI) + DistributionMath.Log(_scale);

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
        double t = Math.Abs(Standardize(x));
        double peak = 1 / (Math.PI * _scale);
        if (peak < NumericConstants.MinNormal)
        {
            // When πγ overflows or 1/(πγ) is subnormal, compute standard density first and divide by γ once.
            double standard = t > 1e150 ? 1 / Math.PI / t / t : 1 / (Math.PI * (1 + t * t));
            return standard / _scale;
        }

        return t > 1e150 ? peak / t / t : peak / (1 + t * t);
    }

    /// <inheritdoc/>
    public double LogPdf(double x)
    {
        return LogPdfValue(Standardize(x), -XMath.Constants.LnPi - DistributionMath.Log(_scale));
    }

    private static double LogPdfValue(double t, double constant) => constant - LogOnePlusSquare(Math.Abs(t));

    // Overflow-safe ln(1 + t²) for t >= 0.
    private static double LogOnePlusSquare(double t) =>
        t > 1e150 ? 2 * DistributionMath.Log(t) : t > 1 ? 2 * DistributionMath.Log(t) + DistributionMath.Log1p(1 / (t * t)) : DistributionMath.Log1p(t * t);

    /// <inheritdoc/>
    public double Cdf(double x)
    {
        double t = Standardize(x);
        return t <= 0 ? SmallTail(x, t) : Math.Atan2(1, -t) / Math.PI;
    }

    /// <inheritdoc/>
    public double Sf(double x)
    {
        double t = Standardize(x);
        return t >= 0 ? SmallTail(x, t) : Math.Atan2(1, t) / Math.PI;
    }

    /// <inheritdoc/>
    public double LogCdf(double x)
    {
        double t = Standardize(x);
        return t <= 0 ? LogSmallTail(x, t) : DistributionMath.Log1p(-SmallTail(x, t));
    }

    /// <inheritdoc/>
    public double LogSf(double x)
    {
        double t = Standardize(x);
        return t >= 0 ? LogSmallTail(x, t) : DistributionMath.Log1p(-SmallTail(x, t));
    }

    // 小さい側の裾 atan2(1, |t|)/π。t だけがオーバーフローする有限の評価点では γ/(π|x - x₀|) とする
    private double SmallTail(double x, double t) =>
        IsOverflowed(x, t) ? DistributionMath.Exp(LogSmallTail(x, t)) : Math.Atan2(1, Math.Abs(t)) / Math.PI;

    private double LogSmallTail(double x, double t) =>
        IsOverflowed(x, t)
            ? -XMath.Constants.LnPi - DistributionMath.LogAbsStandardized(x, _location, _scale)
            : DistributionMath.Log(Math.Atan2(1, Math.Abs(t)) / Math.PI);

    private static bool IsOverflowed(double x, double t) => double.IsInfinity(t) && double.IsFinite(x);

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

    private static double StandardQuantile(double p)
    {
        if (p < 0.25)
        {
            // Explicit zero check so p = -0.0 (from -expm1(0)) still returns -∞.
            return p == 0 ? double.NegativeInfinity : -1 / double.TanPi(p);
        }

        if (p > 0.75)
        {
            return 1 / double.TanPi(1 - p);
        }

        return double.TanPi(p - 0.5);
    }

    private double Quantile(double p, bool upper)
    {
        if (p > 0 && p < NumericConstants.MinNormal)
        {
            // For subnormal p, tan(πp) = πp within relative ε; scale by 2^64 before unstandardizing to avoid intermediate overflow.
            double m = -1 / (Math.PI * Math.ScaleB(p, 64));
            return DistributionMath.UnstandardizeScaled(_location, _scale, upper ? -m : m, 64);
        }

        double z = StandardQuantile(p);
        return DistributionMath.Unstandardize(_location, _scale, upper ? -z : z);
    }

    /// <inheritdoc/>
    public double InverseCdf(double p) => p >= 0 && p <= 1 ? Quantile(p, false) : double.NaN;

    /// <inheritdoc/>
    public double InverseSf(double q) => q >= 0 && q <= 1 ? Quantile(q, true) : double.NaN;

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

        // Asymptotic tail -1/tan(πp) ≈ -1/(πp) evaluated in log-space to avoid overflow when scale is small.
        return DistributionMath.UnstandardizeFromLog(_location, _scale, true, -XMath.Constants.LnPi - logP);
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

        return DistributionMath.UnstandardizeFromLog(_location, _scale, false, -XMath.Constants.LnPi - logQ);
    }

    /// <inheritdoc/>
    public double Sample(IRandomSource random)
    {
        ArgumentNullException.ThrowIfNull(random);
        return DistributionMath.Unstandardize(_location, _scale, double.TanPi(random.NextDoubleOpen() - 0.5));
    }

    /// <inheritdoc/>
    public void Sample(IRandomSource random, Span<double> destination)
    {
        ArgumentNullException.ThrowIfNull(random);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = DistributionMath.Unstandardize(_location, _scale, double.TanPi(random.NextDoubleOpen() - 0.5));
        }
    }
}
