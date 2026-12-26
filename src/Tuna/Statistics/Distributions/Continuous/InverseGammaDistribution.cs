using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

/// <summary>
/// Represents the inverse gamma distribution with shape <c>α</c> and scale <c>β</c> on <c>(0, ∞)</c>, where <c>1/X</c> follows a gamma distribution with shape <c>α</c> and rate <c>β</c>.
/// <para>形状 <c>α</c>、尺度 <c>β</c> を持つ <c>(0, ∞)</c> 上の逆ガンマ分布（<c>1/X</c> が形状 <c>α</c>、率 <c>β</c> のガンマ分布に従う分布）を表します。</para>
/// </summary>
/// <remarks>
/// <para>
/// Moments depend on <c>α</c>: <see cref="Mean"/> is finite for <c>α &gt; 1</c> (otherwise <see cref="double.PositiveInfinity"/>);
/// <see cref="Variance"/> and <see cref="StandardDeviation"/> are finite for <c>α &gt; 2</c>, <see cref="double.PositiveInfinity"/> for <c>1 &lt; α ≤ 2</c>, and <see cref="double.NaN"/> for <c>α ≤ 1</c>;
/// <see cref="Skewness"/> is finite for <c>α &gt; 3</c>, <see cref="double.PositiveInfinity"/> for <c>2 &lt; α ≤ 3</c>, and <see cref="double.NaN"/> for <c>α ≤ 2</c>;
/// <see cref="ExcessKurtosis"/> is finite for <c>α &gt; 4</c>, <see cref="double.PositiveInfinity"/> for <c>2 &lt; α ≤ 4</c>, and <see cref="double.NaN"/> for <c>α ≤ 2</c>.
/// </para>
/// <para>
/// モーメントの存在条件は <c>α</c> に依存します。<see cref="Mean"/> は <c>α &gt; 1</c> で有限（それ以外は <see cref="double.PositiveInfinity"/>）、
/// <see cref="Variance"/> および <see cref="StandardDeviation"/> は <c>α &gt; 2</c> で有限（<c>1 &lt; α ≤ 2</c> で <see cref="double.PositiveInfinity"/>、<c>α ≤ 1</c> で <see cref="double.NaN"/>）、
/// <see cref="Skewness"/> は <c>α &gt; 3</c> で有限（<c>2 &lt; α ≤ 3</c> で <see cref="double.PositiveInfinity"/>、<c>α ≤ 2</c> で <see cref="double.NaN"/>）、
/// <see cref="ExcessKurtosis"/> は <c>α &gt; 4</c> で有限（<c>2 &lt; α ≤ 4</c> で <see cref="double.PositiveInfinity"/>、<c>α ≤ 2</c> で <see cref="double.NaN"/>）です。
/// </para>
/// </remarks>
public readonly partial struct InverseGammaDistribution : IContinuousDistribution
{
    private readonly double _shape;
    private readonly double _scale;

    /// <summary>
    /// Initializes a new instance of <see cref="InverseGammaDistribution"/> with the specified shape and scale.
    /// <para>形状および尺度パラメーターを指定して <see cref="InverseGammaDistribution"/> を初期化します。</para>
    /// </summary>
    /// <param name="shape">The shape parameter <c>α</c> (positive and finite). / 形状パラメーター <c>α</c>（正かつ有限）。</param>
    /// <param name="scale">The scale parameter <c>β</c> (positive and finite). / 尺度パラメーター <c>β</c>（正かつ有限）。</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="shape"/> or <paramref name="scale"/> is not positive and finite. / <paramref name="shape"/> または <paramref name="scale"/> が正の有限値でない場合。</exception>
    public InverseGammaDistribution(double shape, double scale)
        : this(shape, scale, forDifferentiation: false)
    {
    }

    private InverseGammaDistribution(double shape, double scale, bool forDifferentiation)
    {
        DistributionArgument.PositiveFinite(shape, nameof(shape), forDifferentiation);
        DistributionArgument.PositiveFinite(scale, nameof(scale), forDifferentiation);
        _shape = shape;
        _scale = scale;
    }

    /// <summary>
    /// Gets the shape parameter <c>α</c>.
    /// <para>形状パラメーター <c>α</c> を取得します。</para>
    /// </summary>
    public double Shape => _shape;

    /// <summary>
    /// Gets the scale parameter <c>β</c>.
    /// <para>尺度パラメーター <c>β</c> を取得します。</para>
    /// </summary>
    public double Scale => _scale;

    /// <inheritdoc/>
    public double Mean => _shape > 1 ? _scale / (_shape - 1) : double.PositiveInfinity;

    /// <inheritdoc/>
    public double Variance
    {
        get
        {
            if (_shape > 2)
            {
                double mean = _scale / (_shape - 1);
                return mean * (mean / (_shape - 2));
            }

            return _shape > 1 ? double.PositiveInfinity : double.NaN;
        }
    }

    /// <inheritdoc/>
    public double StandardDeviation
    {
        get
        {
            if (_shape > 2)
            {
                return _scale / (_shape - 1) / Math.Sqrt(_shape - 2);
            }

            return _shape > 1 ? double.PositiveInfinity : double.NaN;
        }
    }

    /// <inheritdoc/>
    public double Skewness
    {
        get
        {
            if (_shape > 3)
            {
                return 4 * Math.Sqrt(_shape - 2) / (_shape - 3);
            }

            return _shape > 2 ? double.PositiveInfinity : double.NaN;
        }
    }

    /// <inheritdoc/>
    public double ExcessKurtosis
    {
        get
        {
            if (_shape > 4)
            {
                return 6 * (5 * _shape - 11) / (_shape - 3) / (_shape - 4);
            }

            return _shape > 2 ? double.PositiveInfinity : double.NaN;
        }
    }

    /// <inheritdoc/>
    public double Entropy =>
        DistributionMath.Log(_scale) + (XMath.Constants.LnSqrtTwoPi - 1.5 * DistributionMath.Log(_shape) + 0.5 + 0.5 / _shape
            + DistributionMath.StirlingRemainder(_shape) + (_shape + 1) * DistributionMath.DigammaRemainder(_shape));

    /// <inheritdoc/>
    public double Median => InverseCdf(0.5);

    /// <inheritdoc/>
    public double SupportMinimum => 0;

    /// <inheritdoc/>
    public double SupportMaximum => double.PositiveInfinity;

    private double LogUpperProbability(double x)
    {
        double y = _scale / x;
        return y >= NumericConstants.MinNormal
            ? XMath.Special.LogRegularizedGammaP(_shape, y)
            : DistributionMath.LogRegularizedGammaPFromLog(_shape, DistributionMath.Log(_scale) - DistributionMath.Log(x));
    }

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

        double y = _scale / x;
        if (y >= NumericConstants.MinNormal && y < double.PositiveInfinity)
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

        if (x <= 0 || double.IsPositiveInfinity(x))
        {
            return double.NegativeInfinity;
        }

        double y = _scale / x;
        if (double.IsPositiveInfinity(y))
        {
            return double.NegativeInfinity;
        }

        if (y >= NumericConstants.MinNormal)
        {
            return XMath.Special.LogGammaPrefix(_shape, y) - DistributionMath.Log(x);
        }

        return _shape * DistributionMath.Log(_scale) - (_shape + 1) * DistributionMath.Log(x) - y - XMath.Special.LogGamma(_shape);
    }

    /// <inheritdoc/>
    public double Cdf(double x)
    {
        if (!(x > 0))
        {
            return double.IsNaN(x) ? double.NaN : 0;
        }

        double y = _scale / x;
        return y >= NumericConstants.MinNormal ? XMath.Special.RegularizedGammaQ(_shape, y) : -DistributionMath.Expm1(LogUpperProbability(x));
    }

    /// <inheritdoc/>
    public double Sf(double x)
    {
        if (!(x > 0))
        {
            return double.IsNaN(x) ? double.NaN : 1;
        }

        double y = _scale / x;
        return y >= NumericConstants.MinNormal ? XMath.Special.RegularizedGammaP(_shape, y) : DistributionMath.Exp(LogUpperProbability(x));
    }

    /// <inheritdoc/>
    public double LogCdf(double x)
    {
        if (!(x > 0))
        {
            return double.IsNaN(x) ? double.NaN : double.NegativeInfinity;
        }

        double y = _scale / x;
        return y >= NumericConstants.MinNormal
            ? XMath.Special.LogRegularizedGammaQ(_shape, y)
            : DistributionMath.Log1mExp(LogUpperProbability(x));
    }

    /// <inheritdoc/>
    public double LogSf(double x)
    {
        if (!(x > 0))
        {
            return double.IsNaN(x) ? double.NaN : 0;
        }

        return LogUpperProbability(x);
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

    private double FromStandard(double y) => _scale / y;

    private double FromStandardLog(double t)
    {
        double y = DistributionMath.Exp(t);
        return y >= NumericConstants.MinNormal && y < double.PositiveInfinity ? _scale / y : DistributionMath.Exp(DistributionMath.Log(_scale) - t);
    }

    /// <inheritdoc/>
    public double InverseCdf(double p)
    {
        if (!(p >= 0 && p <= 1))
        {
            return double.NaN;
        }

        double y = XMath.Special.InverseRegularizedGammaQ(_shape, p);
        if (y < NumericConstants.MinNormal && p < 1)
        {
            return FromStandardLog(GammaDistribution.StandardLowerLogQuantileFromLog(_shape, DistributionMath.Log1p(-p)));
        }

        return FromStandard(y);
    }

    /// <inheritdoc/>
    public double InverseSf(double q)
    {
        if (!(q >= 0 && q <= 1))
        {
            return double.NaN;
        }

        double y = XMath.Special.InverseRegularizedGammaP(_shape, q);
        if (y < NumericConstants.MinNormal && q > 0)
        {
            return FromStandardLog(GammaDistribution.StandardLowerLogQuantileFromLog(_shape, DistributionMath.Log(q)));
        }

        return FromStandard(y);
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

        // Same tiny-shape guard as GammaDistribution.InverseLogSf since F(x) = Q(α, β/x).
        if (logP >= DistributionMath.Log(NumericConstants.MinNormal))
        {
            return InverseCdf(DistributionMath.Exp(logP));
        }

        if (logP > XMath.Special.LogRegularizedGammaQ(_shape, NumericConstants.MinNormal))
        {
            return FromStandardLog(GammaDistribution.StandardLowerLogQuantileFromLog(_shape, DistributionMath.Log1mExp(logP)));
        }

        return FromStandard(GammaDistribution.StandardUpperQuantileFromLog(_shape, logP));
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

        return double.IsNegativeInfinity(logQ)
            ? double.PositiveInfinity
            : FromStandardLog(GammaDistribution.StandardLowerLogQuantileFromLog(_shape, logQ));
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
            ? _scale / Sampling.StandardGamma(random, _shape)
            : DistributionMath.Exp(DistributionMath.Log(_scale) - Sampling.LogStandardGamma(random, _shape));
}
