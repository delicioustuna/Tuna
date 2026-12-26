using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

/// <summary>
/// Represents the location-scale Student's t-distribution <c>X = μ + σT</c>, where <c>T</c> has <c>ν</c> degrees of freedom.
/// <para>位置・尺度付きスチューデントの t 分布（<c>X = μ + σT</c>、<c>T</c> は自由度 <c>ν</c> の標準 t 分布）を表します。</para>
/// </summary>
/// <remarks>
/// <para>
/// Setting <see cref="DegreesOfFreedom"/> to <see cref="double.PositiveInfinity"/> yields the normal distribution <c>N(μ, σ²)</c>.
/// Moment existence depends on <c>ν</c>: <see cref="Mean"/> is <c>μ</c> for <c>ν &gt; 1</c> (otherwise <see cref="double.NaN"/>);
/// <see cref="Variance"/> and <see cref="StandardDeviation"/> are finite for <c>ν &gt; 2</c>, <see cref="double.PositiveInfinity"/> for <c>1 &lt; ν ≤ 2</c>, and <see cref="double.NaN"/> for <c>ν ≤ 1</c>;
/// <see cref="Skewness"/> is 0 for <c>ν &gt; 3</c> (otherwise <see cref="double.NaN"/>);
/// <see cref="ExcessKurtosis"/> is finite for <c>ν &gt; 4</c>, <see cref="double.PositiveInfinity"/> for <c>2 &lt; ν ≤ 4</c>, and <see cref="double.NaN"/> for <c>ν ≤ 2</c>.
/// </para>
/// <para>
/// <see cref="DegreesOfFreedom"/> に <see cref="double.PositiveInfinity"/> を指定すると、正規分布 <c>N(μ, σ²)</c> として振る舞います。
/// モーメントの存在条件は <c>ν</c> に依存します。<see cref="Mean"/> は <c>ν &gt; 1</c> で <c>μ</c>（それ以外は <see cref="double.NaN"/>）、
/// <see cref="Variance"/> および <see cref="StandardDeviation"/> は <c>ν &gt; 2</c> で有限（<c>1 &lt; ν ≤ 2</c> で <see cref="double.PositiveInfinity"/>、<c>ν ≤ 1</c> で <see cref="double.NaN"/>）、
/// <see cref="Skewness"/> は <c>ν &gt; 3</c> で 0（それ以外は <see cref="double.NaN"/>）、
/// <see cref="ExcessKurtosis"/> は <c>ν &gt; 4</c> で有限（<c>2 &lt; ν ≤ 4</c> で <see cref="double.PositiveInfinity"/>、<c>ν ≤ 2</c> で <see cref="double.NaN"/>）です。
/// </para>
/// </remarks>
public readonly partial struct StudentTDistribution : IContinuousDistribution
{
    private readonly double _degreesOfFreedom;
    private readonly double _location;
    private readonly double _scale;

    /// <summary>
    /// Initializes a new instance of <see cref="StudentTDistribution"/> with the specified degrees of freedom, location, and scale.
    /// <para>自由度・位置・尺度を指定して <see cref="StudentTDistribution"/> を初期化します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">The degrees of freedom <c>ν</c> (positive, or <see cref="double.PositiveInfinity"/> for the normal limit). / 自由度 <c>ν</c>（正、または正規極限として <see cref="double.PositiveInfinity"/>）。</param>
    /// <param name="location">The location parameter <c>μ</c> (finite). / 位置パラメーター <c>μ</c>（有限）。</param>
    /// <param name="scale">The scale parameter <c>σ</c> (positive and finite). / 尺度パラメーター <c>σ</c>（正かつ有限）。</param>
    /// <exception cref="ArgumentOutOfRangeException">Any parameter is outside its valid domain. / いずれかのパラメーターが有効な範囲外の場合。</exception>
    public StudentTDistribution(double degreesOfFreedom, double location = 0, double scale = 1)
        : this(degreesOfFreedom, location, scale, forDifferentiation: false)
    {
    }

    private StudentTDistribution(double degreesOfFreedom, double location, double scale, bool forDifferentiation)
    {
        DistributionArgument.PositiveOrInfinity(degreesOfFreedom, nameof(degreesOfFreedom), forDifferentiation);
        DistributionArgument.Finite(location, nameof(location), forDifferentiation);
        DistributionArgument.PositiveFinite(scale, nameof(scale), forDifferentiation);
        _degreesOfFreedom = degreesOfFreedom;
        _location = location;
        _scale = scale;
    }

    /// <summary>
    /// Gets the degrees of freedom <c>ν</c>.
    /// <para>自由度 <c>ν</c> を取得します。</para>
    /// </summary>
    public double DegreesOfFreedom => _degreesOfFreedom;

    /// <summary>
    /// Gets the location parameter <c>μ</c>.
    /// <para>位置パラメーター <c>μ</c> を取得します。</para>
    /// </summary>
    public double Location => _location;

    /// <summary>
    /// Gets the scale parameter <c>σ</c>.
    /// <para>尺度パラメーター <c>σ</c> を取得します。</para>
    /// </summary>
    public double Scale => _scale;

    private bool IsNormal => double.IsPositiveInfinity(_degreesOfFreedom);

    /// <inheritdoc/>
    public double Mean => _degreesOfFreedom > 1 ? _location : double.NaN;

    /// <inheritdoc/>
    public double Variance
    {
        get
        {
            double nu = _degreesOfFreedom;
            if (nu > 2)
            {
                return IsNormal ? _scale * _scale : _scale * _scale * (nu / (nu - 2));
            }

            return nu > 1 ? double.PositiveInfinity : double.NaN;
        }
    }

    /// <inheritdoc/>
    public double StandardDeviation
    {
        get
        {
            double nu = _degreesOfFreedom;
            if (nu > 2)
            {
                return IsNormal ? _scale : _scale * Math.Sqrt(nu / (nu - 2));
            }

            return nu > 1 ? double.PositiveInfinity : double.NaN;
        }
    }

    /// <inheritdoc/>
    public double Skewness => _degreesOfFreedom > 3 ? 0 : double.NaN;

    /// <inheritdoc/>
    public double ExcessKurtosis
    {
        get
        {
            double nu = _degreesOfFreedom;
            if (nu > 4)
            {
                return 6 / (nu - 4);
            }

            return nu > 2 ? double.PositiveInfinity : double.NaN;
        }
    }

    /// <inheritdoc/>
    public double Entropy
    {
        get
        {
            if (IsNormal)
            {
                return 0.5 + XMath.Constants.LnSqrtTwoPi + DistributionMath.Log(_scale);
            }

            double half = 0.5 * _degreesOfFreedom;
            return (half + 0.5) * DistributionMath.DigammaHalfStep(half) + XMath.Constants.LnSqrtTwoPi
                - DistributionMath.LogGammaHalfStepCorrection(half) + DistributionMath.Log(_scale);
        }
    }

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
        if (IsNormal)
        {
            double t = Standardize(x);
            double standard = XMath.Special.NormalPdf(t);
            // A subnormal or zero standard density loses precision before the division by a small scale; exponentiate the log density instead.
            return standard >= NumericConstants.MinNormal || double.IsNaN(standard) ? standard / _scale : DistributionMath.Exp(LogPdfStandardized(t));
        }

        return DistributionMath.Exp(LogPdf(x));
    }

    /// <inheritdoc/>
    public double LogPdf(double x) => LogPdfStandardized(Standardize(x));

    private double LogPdfStandardized(double t) => LogPdfStandardized(t, IsNormal ? 0 : LogPdfConstant(), DistributionMath.Log(_scale));

    private double LogPdfStandardized(double t, double constant, double logScale) =>
        IsNormal ? XMath.Special.NormalLogPdf(t) - logScale : LogPdfValue(t, constant, logScale);

    private double LogPdfConstant()
    {
        double nu = _degreesOfFreedom;
        if (!(nu > 0 && nu < 20))
        {
            return ComputeLogPdfConstant(nu);
        }

        // 小さい自由度の漸化式は、同じ自由度で位置だけが変わる回帰の観測間で共有できる。
        if (nu == normalizationCache.FirstDegrees)
        {
            return normalizationCache.FirstValue;
        }

        if (nu == normalizationCache.SecondDegrees)
        {
            return normalizationCache.SecondValue;
        }

        double value = ComputeLogPdfConstant(nu);
        normalizationCache = (nu, value, normalizationCache.FirstDegrees, normalizationCache.FirstValue);
        return value;
    }

    [ThreadStatic]
    private static (double FirstDegrees, double FirstValue, double SecondDegrees, double SecondValue) normalizationCache;

    private static double ComputeLogPdfConstant(double degreesOfFreedom) =>
        DistributionMath.LogGammaHalfStepCorrection(0.5 * degreesOfFreedom) - XMath.Constants.LnSqrtTwoPi;

    private double LogPdfValue(double t, double constant, double logScale) =>
        constant - 0.5 * (_degreesOfFreedom + 1) * LogOnePlusRatio(t) - logScale;

    // Overflow-safe ln(1 + t²/ν).
    private double LogOnePlusRatio(double t)
    {
        double a = Math.Abs(t);
        double ratio = SquareRatio(a);
        if (ratio < 1e300)
        {
            return ratio > 1 ? DistributionMath.Log(ratio) + DistributionMath.Log1p(1 / ratio) : DistributionMath.Log1p(ratio);
        }

        // For t²/ν >= 1e300, ln(1 + 1/ratio) is below ε.
        return double.IsNaN(a) ? double.NaN : 2 * DistributionMath.Log(a) - DistributionMath.Log(_degreesOfFreedom);
    }

    // t²/ν。t² だけがオーバーフローまたはアンダーフロー（非正規化数）する場合は t(t/ν) とする
    private double SquareRatio(double a)
    {
        double square = a * a;
        return (double.IsInfinity(square) && double.IsFinite(a)) || (square < NumericConstants.MinNormal && a != 0)
            ? a * (a / _degreesOfFreedom) : square / _degreesOfFreedom;
    }

    private double Tail(double a)
    {
        double nu = _degreesOfFreedom;
        double ratio = SquareRatio(a);
        if (ratio < 1e300)
        {
            double x = 1 / (1 + ratio);
            if (x <= 0.5)
            {
                return 0.5 * XMath.Special.RegularizedIncompleteBeta(0.5 * nu, 0.5, x);
            }

            double y = ratio / (1 + ratio);
            return 0.5 * XMath.Special.RegularizedIncompleteBetaComplement(0.5, 0.5 * nu, y);
        }

        return 0.5 * DistributionMath.Exp(LogTailFromLogA(DistributionMath.Log(a)));
    }

    private double LogTail(double a)
    {
        double nu = _degreesOfFreedom;
        double ratio = SquareRatio(a);
        if (ratio < 1e300)
        {
            double x = 1 / (1 + ratio);
            if (x <= 0.5)
            {
                return XMath.Special.LogRegularizedIncompleteBeta(0.5 * nu, 0.5, x) - XMath.Constants.Ln2;
            }

            double y = ratio / (1 + ratio);
            return XMath.Special.LogRegularizedIncompleteBetaComplement(0.5, 0.5 * nu, y) - XMath.Constants.Ln2;
        }

        return LogTailFromLogA(DistributionMath.Log(a)) - XMath.Constants.Ln2;
    }

    private double LogTailFromLogA(double logA)
    {
        double logX = DistributionMath.Log(_degreesOfFreedom) - 2 * logA;
        return DistributionMath.LogRegularizedIncompleteBetaFromLog(0.5 * _degreesOfFreedom, 0.5, logX);
    }

    // 小さい側の裾。|t| だけがオーバーフローする有限の評価点では ln|t| を |x - μ| と σ の対数から求める
    private double TailAt(double x, double a) =>
        IsOverflowed(x, a) ? 0.5 * DistributionMath.Exp(LogOverflowedTail(x)) : Tail(a);

    private double LogTailAt(double x, double a) =>
        IsOverflowed(x, a) ? LogOverflowedTail(x) - XMath.Constants.Ln2 : LogTail(a);

    private double LogOverflowedTail(double x) =>
        LogTailFromLogA(DistributionMath.LogAbsStandardized(x, _location, _scale));

    private static bool IsOverflowed(double x, double a) => double.IsInfinity(a) && double.IsFinite(x);

    /// <inheritdoc/>
    public double Cdf(double x)
    {
        double t = Standardize(x);
        if (IsNormal)
        {
            return XMath.Special.NormalCdf(t);
        }

        if (double.IsNaN(t))
        {
            return double.NaN;
        }

        return t <= 0 ? TailAt(x, -t) : 1 - TailAt(x, t);
    }

    /// <inheritdoc/>
    public double Sf(double x)
    {
        double t = Standardize(x);
        if (IsNormal)
        {
            return XMath.Special.NormalSf(t);
        }

        if (double.IsNaN(t))
        {
            return double.NaN;
        }

        return t >= 0 ? TailAt(x, t) : 1 - TailAt(x, -t);
    }

    /// <inheritdoc/>
    public double LogCdf(double x)
    {
        double t = Standardize(x);
        if (IsNormal)
        {
            return XMath.Special.NormalLogCdf(t);
        }

        if (double.IsNaN(t))
        {
            return double.NaN;
        }

        return t <= 0 ? LogTailAt(x, -t) : DistributionMath.Log1p(-TailAt(x, t));
    }

    /// <inheritdoc/>
    public double LogSf(double x)
    {
        double t = Standardize(x);
        if (IsNormal)
        {
            return XMath.Special.NormalLogSf(t);
        }

        if (double.IsNaN(t))
        {
            return double.NaN;
        }

        return t >= 0 ? LogTailAt(x, t) : DistributionMath.Log1p(-TailAt(x, -t));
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

    private double TwoSidedQuantile(double r, bool negative)
    {
        if (r >= 1)
        {
            return DistributionMath.Unstandardize(_location, _scale, negative ? -0.0 : 0.0);
        }

        if (r <= 0)
        {
            return negative ? double.NegativeInfinity : double.PositiveInfinity;
        }

        double nu = _degreesOfFreedom;
        double x = XMath.Special.InverseRegularizedIncompleteBeta(0.5 * nu, 0.5, r);
        if (x < NumericConstants.MinNormal)
        {
            return DistributionMath.UnstandardizeFromLog(_location, _scale, negative, LogTwoSidedQuantileFromLog(DistributionMath.Log(r)));
        }

        double a;
        if (x <= 0.5)
        {
            a = Math.Sqrt(nu) * Math.Sqrt((1 - x) / x);
        }
        else
        {
            // When x is near 1, solve directly for y = 1 - x to avoid cancellation.
            double y = XMath.Special.InverseRegularizedIncompleteBetaComplement(0.5, 0.5 * nu, r);
            a = Math.Sqrt(nu) * Math.Sqrt(y / (1 - y));
        }

        return DistributionMath.Unstandardize(_location, _scale, negative ? -a : a);
    }

    // Solves ln(2 P(T > a)) = logR in log-space since a can overflow for small degrees of freedom.
    private double LogTwoSidedQuantileFromLog(double logR)
    {
        double logX = BetaDistribution.LowerLogQuantileFromLog(0.5 * _degreesOfFreedom, 0.5, logR);
        if (logX <= -XMath.Constants.Ln2)
        {
            return 0.5 * (DistributionMath.Log(_degreesOfFreedom) + DistributionMath.Log1p(-DistributionMath.Exp(logX)) - logX);
        }

        // When x = ν / (ν + a²) exceeds 1/2, 1 - x cancels digits, so solve 1 - I_y(1/2, ν/2) = r again for y = 1 - x.
        double logY = BetaDistribution.UpperLogQuantileFromLog(0.5, 0.5 * _degreesOfFreedom, logR, -DistributionMath.Expm1(logX));
        return 0.5 * (DistributionMath.Log(_degreesOfFreedom) + logY - DistributionMath.Log1p(-DistributionMath.Exp(logY)));
    }

    /// <inheritdoc/>
    public double InverseCdf(double p)
    {
        if (!(p >= 0 && p <= 1))
        {
            return double.NaN;
        }

        if (IsNormal)
        {
            return DistributionMath.Unstandardize(_location, _scale, XMath.Special.InverseNormalCdf(p));
        }

        return p <= 0.5 ? TwoSidedQuantile(2 * p, true) : TwoSidedQuantile(2 * (1 - p), false);
    }

    /// <inheritdoc/>
    public double InverseSf(double q)
    {
        if (!(q >= 0 && q <= 1))
        {
            return double.NaN;
        }

        if (IsNormal)
        {
            return DistributionMath.Unstandardize(_location, _scale, XMath.Special.InverseNormalSf(q));
        }

        return q <= 0.5 ? TwoSidedQuantile(2 * q, false) : TwoSidedQuantile(2 * (1 - q), true);
    }

    /// <inheritdoc/>
    public double InverseLogCdf(double logP)
    {
        if (!(logP <= 0))
        {
            return double.NaN;
        }

        if (IsNormal)
        {
            return DistributionMath.Unstandardize(_location, _scale, XMath.Special.InverseNormalLogCdf(logP));
        }

        if (logP > -XMath.Constants.Ln2)
        {
            return InverseSf(-DistributionMath.Expm1(logP));
        }

        if (logP >= DistributionMath.LogProbabilityLinearLimit)
        {
            return InverseCdf(DistributionMath.Exp(logP));
        }

        return DistributionMath.UnstandardizeFromLog(_location, _scale, true, LogTwoSidedQuantileFromLog(logP + XMath.Constants.Ln2));
    }

    /// <inheritdoc/>
    public double InverseLogSf(double logQ)
    {
        if (!(logQ <= 0))
        {
            return double.NaN;
        }

        if (IsNormal)
        {
            return DistributionMath.Unstandardize(_location, _scale, XMath.Special.InverseNormalLogSf(logQ));
        }

        if (logQ > -XMath.Constants.Ln2)
        {
            return InverseCdf(-DistributionMath.Expm1(logQ));
        }

        if (logQ >= DistributionMath.LogProbabilityLinearLimit)
        {
            return InverseSf(DistributionMath.Exp(logQ));
        }

        return DistributionMath.UnstandardizeFromLog(_location, _scale, false, LogTwoSidedQuantileFromLog(logQ + XMath.Constants.Ln2));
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
        double z = Ziggurat.StandardNormal(random);
        if (IsNormal)
        {
            return DistributionMath.Unstandardize(_location, _scale, z);
        }

        // V = 2G ~ χ²(ν), T = Z * sqrt(ν / V) evaluated in log-space to avoid underflow for tiny ν.
        double logV = XMath.Constants.Ln2 + Sampling.LogStandardGamma(random, 0.5 * _degreesOfFreedom);
        return DistributionMath.Unstandardize(_location, _scale, z * DistributionMath.Exp(0.5 * (DistributionMath.Log(_degreesOfFreedom) - logV)));
    }
}
