using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

/// <summary>
/// Represents the log-normal distribution where <c>ln X ~ N(μ, σ²)</c>.
/// <para><c>ln X ~ N(μ, σ²)</c> を満たす対数正規分布を表します。</para>
/// </summary>
public readonly partial struct LogNormalDistribution : IContinuousDistribution
{
    private readonly double _mu;
    private readonly double _sigma;

    /// <summary>
    /// Initializes a new instance of <see cref="LogNormalDistribution"/> with the mean and standard deviation of the underlying normal distribution.
    /// <para>対数変換後の正規分布の平均と標準偏差を指定して <see cref="LogNormalDistribution"/> を初期化します。</para>
    /// </summary>
    /// <param name="mu">The mean <c>μ</c> of <c>ln X</c> (finite). / <c>ln X</c> の平均 <c>μ</c>（有限）。</param>
    /// <param name="sigma">The standard deviation <c>σ</c> of <c>ln X</c> (positive and finite). / <c>ln X</c> の標準偏差 <c>σ</c>（正かつ有限）。</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="mu"/> is not finite, or <paramref name="sigma"/> is not positive and finite. / <paramref name="mu"/> が有限でない、または <paramref name="sigma"/> が正の有限値でない場合。</exception>
    public LogNormalDistribution(double mu, double sigma)
        : this(mu, sigma, forDifferentiation: false)
    {
    }

    private LogNormalDistribution(double mu, double sigma, bool forDifferentiation)
    {
        DistributionArgument.Finite(mu, nameof(mu), forDifferentiation);
        DistributionArgument.PositiveFinite(sigma, nameof(sigma), forDifferentiation);
        _mu = mu;
        _sigma = sigma;
    }

    /// <summary>
    /// Gets the mean <c>μ</c> of <c>ln X</c>.
    /// <para><c>ln X</c> の平均 <c>μ</c> を取得します。</para>
    /// </summary>
    public double Mu => _mu;

    /// <summary>
    /// Gets the standard deviation <c>σ</c> of <c>ln X</c>.
    /// <para><c>ln X</c> の標準偏差 <c>σ</c> を取得します。</para>
    /// </summary>
    public double Sigma => _sigma;

    /// <inheritdoc/>
    public double Mean => DistributionMath.Exp(_mu + 0.5 * _sigma * _sigma);

    /// <inheritdoc/>
    public double Variance
    {
        get
        {
            double s2 = _sigma * _sigma;
            return DistributionMath.Expm1(s2) * DistributionMath.Exp(2 * _mu + s2);
        }
    }

    /// <inheritdoc/>
    public double StandardDeviation
    {
        get
        {
            double s2 = _sigma * _sigma;
            return Math.Sqrt(DistributionMath.Expm1(s2)) * DistributionMath.Exp(_mu + 0.5 * s2);
        }
    }

    /// <inheritdoc/>
    public double Skewness
    {
        get
        {
            double w = DistributionMath.Expm1(_sigma * _sigma);
            return (w + 3) * Math.Sqrt(w);
        }
    }

    /// <inheritdoc/>
    public double ExcessKurtosis
    {
        get
        {
            // Express e^(4σ²) + 2e^(3σ²) + 3e^(2σ²) - 6 in w = expm1(σ²) to avoid cancellation for small σ.
            double w = DistributionMath.Expm1(_sigma * _sigma);
            return w * (16 + w * (15 + w * (6 + w)));
        }
    }

    /// <inheritdoc/>
    public double Entropy => _mu + 0.5 + XMath.Constants.LnSqrtTwoPi + DistributionMath.Log(_sigma);

    /// <inheritdoc/>
    public double Median => DistributionMath.Exp(_mu);

    /// <inheritdoc/>
    public double SupportMinimum => 0;

    /// <inheritdoc/>
    public double SupportMaximum => double.PositiveInfinity;

    private double Standardize(double x) => (DistributionMath.Log(x) - _mu) / _sigma;

    /// <inheritdoc/>
    public double Pdf(double x)
    {
        if (double.IsNaN(x))
        {
            return double.NaN;
        }

        if (x <= 0 || double.IsPositiveInfinity(x))
        {
            return 0;
        }

        // Fall back to log-space when NormalPdf or its quotient by σ is subnormal or zero, since dividing by σx cannot restore the lost digits.
        double standard = XMath.Special.NormalPdf(Standardize(x));
        double scaled = standard / _sigma;
        double value = scaled / x;
        return standard >= NumericConstants.MinNormal && scaled >= NumericConstants.MinNormal
            && value >= NumericConstants.MinNormal && value < double.PositiveInfinity
            ? value
            : DistributionMath.Exp(LogPdf(x));
    }

    /// <inheritdoc/>
    public double LogPdf(double x) => LogPdfValue(x, DistributionMath.Log(_sigma));

    private double LogPdfValue(double x, double logSigma)
    {
        if (double.IsNaN(x))
        {
            return double.NaN;
        }

        if (x <= 0 || double.IsPositiveInfinity(x))
        {
            return double.NegativeInfinity;
        }

        double logX = DistributionMath.Log(x);
        return XMath.Special.NormalLogPdf((logX - _mu) / _sigma) - logSigma - logX;
    }

    /// <inheritdoc/>
    public double Cdf(double x) => x <= 0 ? 0 : XMath.Special.NormalCdf(Standardize(x));

    /// <inheritdoc/>
    public double Sf(double x) => x <= 0 ? 1 : XMath.Special.NormalSf(Standardize(x));

    /// <inheritdoc/>
    public double LogCdf(double x) => x <= 0 ? double.NegativeInfinity : XMath.Special.NormalLogCdf(Standardize(x));

    /// <inheritdoc/>
    public double LogSf(double x) => x <= 0 ? 0 : XMath.Special.NormalLogSf(Standardize(x));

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
    public double InverseCdf(double p) => DistributionMath.Exp(_mu + _sigma * XMath.Special.InverseNormalCdf(p));

    /// <inheritdoc/>
    public double InverseSf(double q) => DistributionMath.Exp(_mu + _sigma * XMath.Special.InverseNormalSf(q));

    /// <inheritdoc/>
    public double InverseLogCdf(double logP) => DistributionMath.Exp(_mu + _sigma * XMath.Special.InverseNormalLogCdf(logP));

    /// <inheritdoc/>
    public double InverseLogSf(double logQ) => DistributionMath.Exp(_mu + _sigma * XMath.Special.InverseNormalLogSf(logQ));

    /// <inheritdoc/>
    public double Sample(IRandomSource random)
    {
        ArgumentNullException.ThrowIfNull(random);
        return DistributionMath.Exp(_mu + _sigma * Ziggurat.StandardNormal(random));
    }

    /// <inheritdoc/>
    public void Sample(IRandomSource random, Span<double> destination)
    {
        ArgumentNullException.ThrowIfNull(random);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = DistributionMath.Exp(_mu + _sigma * Ziggurat.StandardNormal(random));
        }
    }
}
