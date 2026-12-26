using System.Runtime.CompilerServices;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.Statistics.Distributions;

public readonly partial struct StudentTDistribution
{
    /// <summary>
    /// Records the sum of Student's t log densities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、スチューデントの t 分布の対数尤度の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The log likelihood in observation order (zero for empty observations). / 入力順に集計した対数尤度。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordSum(observations, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, degreesOfFreedom, location, scale);

    /// <summary>
    /// Records the Student's t log density for each observation as a single operation.
    /// <para>スチューデントの t 分布の観測ごとの対数密度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log densities in observation order. / 入力順に並べた観測ごとの対数密度。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordVector(observations, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, degreesOfFreedom, location, scale, tape: tape);

    /// <summary>
    /// Records the sum of Student's t log densities at differentiable variates with shared or per-point parameters as a single operation.
    /// <para>共通または点ごとのパラメータを用いて、微分対象の評価点におけるスチューデントの t 分布の対数密度の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="x">The variates. / 評価点のベクトル。</param>
    /// <returns>The sum of log densities in input order (zero for an empty vector). / 入力順に合計した対数密度。評価点が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from <paramref name="x"/>. / パラメータベクトルの長さが評価点の数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    [OverloadResolutionPriority(-1)]
    public static ScalarNode LogPdf(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale,
        VectorNode<double> x) =>
        PointwiseLogLikelihood.RecordSum(x, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, degreesOfFreedom, location, scale);

    /// <summary>
    /// Records the Student's t log density at each differentiable variate as a single operation.
    /// <para>微分対象の各評価点におけるスチューデントの t 分布の対数密度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="x">The variates. / 評価点のベクトル。</param>
    /// <returns>The log densities in input order. / 入力順に並べた評価点ごとの対数密度。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from <paramref name="x"/>. / パラメータベクトルの長さが評価点の数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    [OverloadResolutionPriority(-1)]
    public static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale,
        VectorNode<double> x) =>
        PointwiseLogLikelihood.RecordVector(x, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, degreesOfFreedom, location, scale);

    /// <summary>
    /// Records the sum of Student's t log cumulative probabilities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、スチューデントの t 分布の対数累積確率の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The sum of log cumulative probabilities in observation order (zero for empty observations). / 入力順に集計した対数累積確率の合計。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogCdf(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordTailSum(observations, LogProbability.LowerTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            degreesOfFreedom, location, scale);

    /// <summary>
    /// Records the Student's t log cumulative probability for each observation as a single operation.
    /// <para>スチューデントの t 分布の観測ごとの対数累積確率を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log cumulative probabilities in observation order. / 入力順に並べた観測ごとの対数累積確率。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordTailVector(observations, LogProbability.LowerTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            degreesOfFreedom, location, scale, tape: tape);

    /// <summary>
    /// Records the sum of Student's t log survival probabilities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、スチューデントの t 分布の対数生存確率の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The sum of log survival probabilities in observation order (zero for empty observations). / 入力順に集計した対数生存確率の合計。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogSf(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordTailSum(observations, LogProbability.UpperTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            degreesOfFreedom, location, scale);

    /// <summary>
    /// Records the Student's t log survival probability for each observation as a single operation.
    /// <para>スチューデントの t 分布の観測ごとの対数生存確率を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log survival probabilities in observation order. / 入力順に並べた観測ごとの対数生存確率。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogSfPointwise(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordTailVector(observations, LogProbability.UpperTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            degreesOfFreedom, location, scale, tape: tape);

    /// <summary>
    /// Records the sum of Student's t log interval probabilities <c>ln(F(u) - F(l))</c> with shared or per-interval parameters as a single operation.
    /// <para>共通または区間ごとのパラメータを用いて、スチューデントの t 分布の区間確率の対数 <c>ln(F(u) - F(l))</c> の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="lowerLimits">The lower limits <c>l</c>. / 区間の下限 <c>l</c> のベクトル。</param>
    /// <param name="upperLimits">The upper limits <c>u</c>, with the same length as <paramref name="lowerLimits"/>. / 区間の上限 <c>u</c> のベクトル。<paramref name="lowerLimits"/> と同じ長さ。</param>
    /// <returns>The sum of log interval probabilities in input order (zero when no intervals are supplied). / 入力順に集計した区間確率の対数の合計。区間の数が 0 の場合は 0。</returns>
    /// <remarks>
    /// <para>An interval with <c>l &gt; u</c> or a <see cref="double.NaN"/> limit gives <see cref="double.NaN"/>, and <c>l = u</c> gives <see cref="double.NegativeInfinity"/>. Infinite limits are allowed.</para>
    /// <para><c>l &gt; u</c> または端点が <see cref="double.NaN"/> の区間は <see cref="double.NaN"/>、<c>l = u</c> の区間は <see cref="double.NegativeInfinity"/> になります。端点には無限大も指定できます。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter or <paramref name="upperLimits"/> has a different length from <paramref name="lowerLimits"/>. / パラメータベクトルまたは <paramref name="upperLimits"/> の長さが <paramref name="lowerLimits"/> と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogIntervalProbability(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits) =>
        PointwiseLogLikelihood.RecordIntervalSum(lowerLimits, upperLimits, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            degreesOfFreedom, location, scale);

    /// <summary>
    /// Records the Student's t log interval probability <c>ln(F(u) - F(l))</c> for each interval as a single operation.
    /// <para>スチューデントの t 分布の区間ごとの区間確率の対数 <c>ln(F(u) - F(l))</c> を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="lowerLimits">The lower limits <c>l</c>. / 区間の下限 <c>l</c> のベクトル。</param>
    /// <param name="upperLimits">The upper limits <c>u</c>, with the same length as <paramref name="lowerLimits"/>. / 区間の上限 <c>u</c> のベクトル。<paramref name="lowerLimits"/> と同じ長さ。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log interval probabilities in input order. / 入力順に並べた区間ごとの区間確率の対数。</returns>
    /// <remarks>
    /// <para>An interval with <c>l &gt; u</c> or a <see cref="double.NaN"/> limit gives <see cref="double.NaN"/>, and <c>l = u</c> gives <see cref="double.NegativeInfinity"/>. Infinite limits are allowed.</para>
    /// <para><c>l &gt; u</c> または端点が <see cref="double.NaN"/> の区間は <see cref="double.NaN"/>、<c>l = u</c> の区間は <see cref="double.NegativeInfinity"/> になります。端点には無限大も指定できます。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter or <paramref name="upperLimits"/> has a different length from <paramref name="lowerLimits"/>, or no tape is available. / パラメータベクトルまたは <paramref name="upperLimits"/> の長さが <paramref name="lowerLimits"/> と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordIntervalVector(lowerLimits, upperLimits, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            degreesOfFreedom, location, scale, tape: tape);

    private static void ValidateSharedLikelihoodParameters(double? degreesOfFreedom, double? location, double? scale) =>
        _ = new StudentTDistribution(degreesOfFreedom ?? 1, location ?? 0, scale ?? 1, forDifferentiation: true);

    private static LikelihoodEvaluation EvaluateLikelihoodPoint(double observation, double degreesOfFreedom, double location, double scale,
        LikelihoodGradients gradients) =>
        new StudentTDistribution(degreesOfFreedom, location, scale, forDifferentiation: true).DensityPoint(observation,
            (gradients & LikelihoodGradients.First) != 0, (gradients & (LikelihoodGradients.Second | LikelihoodGradients.X)) != 0,
            (gradients & LikelihoodGradients.Third) != 0);

    private static LikelihoodEvaluation EvaluateTailPoint(double observation, double degreesOfFreedom, double location, double scale,
        LikelihoodGradients gradients, LogProbability kind) =>
        PointwiseLogLikelihood.LocationScaleTail(TailPoint, observation, degreesOfFreedom, location, scale, gradients, kind, leadingShape: true);

    private static LikelihoodEvaluation TailPoint(double observation, double degreesOfFreedom, double location, double scale,
        LikelihoodGradients gradients, LogProbability kind)
    {
        var distribution = new StudentTDistribution(degreesOfFreedom, location, scale, forDifferentiation: true);
        bool upper = kind == LogProbability.UpperTail;
        double value = upper ? distribution.LogSf(observation) : distribution.LogCdf(observation);
        if (gradients == LikelihoodGradients.None)
        {
            return new(value);
        }

        double dNu = (gradients & LikelihoodGradients.First) != 0 ? distribution.LogTailDegreesOfFreedomDerivative(observation, value, upper) : 0;
        if ((gradients & ~LikelihoodGradients.First) == 0)
        {
            return new(value, new(dNu));
        }

        var (dLocation, dScale, dX) = distribution.LogTailDerivatives(observation, value, upper);
        return new(value, new(dNu), new(dLocation), new(dScale), new(dX));
    }

    // 正規分布の極限では 0。大きい側の裾 1 - P は ∂ln(1 - P) = -P/(1 - P) ∂ln P で小さい側の裾 P から求める。
    private double LogTailDegreesOfFreedomDerivative(double x, double value, bool upper)
    {
        double t = Standardize(x);
        if (IsNormal || double.IsNaN(t))
        {
            return IsNormal ? 0 : double.NaN;
        }

        double a = Math.Abs(t);
        if (upper ? t >= 0 : t <= 0)
        {
            return SmallTailDegreesOfFreedomDerivative(x, a, value);
        }

        if (double.IsInfinity(a) && !double.IsFinite(x))
        {
            return 0;
        }

        double logTail = LogTailAt(x, a);
        return -DistributionMath.Exp(logTail - value) * SmallTailDegreesOfFreedomDerivative(x, a, logTail);
    }

    // P = I_w(ν/2, 1/2)/2（w = 1/(1 + t²/ν)）は dw/dν = w(1 - w)/ν から ∂ln P/∂ν = (∂ln I/∂a)/2 + R/ν
    // （R は不完全ベータ関数の前因子と値の比 w^(ν/2)(1-w)^(1/2)/(B I)）。
    private double SmallTailDegreesOfFreedomDerivative(double x, double a, double logTail)
    {
        if (a == 0)
        {
            return 0;
        }

        double nu = _degreesOfFreedom;
        double ratio = SquareRatio(a);
        if (!(ratio < 1e300))
        {
            // w < 10⁻³⁰⁰ では R = ν/2 の相対誤差が O(w)。
            double logA = IsOverflowed(x, a) ? DistributionMath.LogAbsStandardized(x, _location, _scale) : DistributionMath.Log(a);
            double logW = DistributionMath.Log(nu) - 2 * logA;
            return 0.5 * XMath.Special.LogRegularizedIncompleteBetaShapeDerivativesFromLog(0.5 * nu, 0.5, logW, upper: false).A + 0.5;
        }

        // w > 1/2 では I_w(ν/2, 1/2) = 1 - I_(1-w)(1/2, ν/2) の補関数として求める（LogTailDerivatives と同じ）。
        double w = 1 / (1 + ratio);
        double shape;
        (double Mantissa, long Exponent) prefixRatio;
        if (w <= 0.5)
        {
            shape = XMath.Special.LogRegularizedIncompleteBetaShapeDerivatives(0.5 * nu, 0.5, w, upper: false).A;
            prefixRatio = XMath.Special.ScaledBetaTailPrefixRatio(0.5 * nu, 0.5, w, 0, logTail + XMath.Constants.Ln2, upper: false);
        }
        else
        {
            double y = ratio / (1 + ratio);
            shape = XMath.Special.LogRegularizedIncompleteBetaShapeDerivatives(0.5, 0.5 * nu, y, upper: true).B;
            prefixRatio = XMath.Special.ScaledBetaTailPrefixRatio(0.5, 0.5 * nu, y, 0, logTail + XMath.Constants.Ln2, upper: true);
        }

        return 0.5 * shape + DistributionMath.ScaledRatio([], [nu], prefixRatio.Mantissa, prefixRatio.Exponent);
    }

    /// <summary>
    /// Records the Student's t log density and its derivatives with respect to the degrees of freedom, location, scale, and variate.
    /// <para>スチューデントの t 分布の対数密度と、自由度・位置・尺度・評価点に関する微分を記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">The positive degrees of freedom <c>ν</c>. / 正の自由度 <c>ν</c>。</param>
    /// <param name="location">The finite location <c>μ</c>. / 有限の位置 <c>μ</c>。</param>
    /// <param name="scale">The positive finite scale <c>σ</c>. / 正で有限の尺度 <c>σ</c>。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log density node. / 対数密度を表すノード。</returns>
    /// <remarks>
    /// <para>Positive infinity for the degrees of freedom gives the normal limit with derivative zero in that argument.</para>
    /// <para>自由度が正の無限大の場合は正規分布の極限を使い、自由度の局所微分は 0 です。</para>
    /// </remarks>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが範囲外の場合。</exception>
    /// <exception cref="InvalidOperationException">An input node is stale, the input nodes belong to different tapes, or the tape has already run backward. / 失効したノードがある場合、ノードのテープが異なる場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarNode degreesOfFreedom, ScalarNode location, ScalarNode scale, ScalarNode x)
    {
        var distribution = new StudentTDistribution(degreesOfFreedom.Value, location.Value, scale.Value, forDifferentiation: true);
        double observation = x.Value;
        bool requiresNu = degreesOfFreedom.RequiresGradient;
        bool requiresLocation = location.RequiresGradient || x.RequiresGradient;
        bool requiresScale = scale.RequiresGradient;
        var point = distribution.DensityPoint(observation, requiresNu, requiresLocation, requiresScale);
        return requiresNu || requiresLocation || requiresScale
            ? ScalarNode.Record(point.Value, [(degreesOfFreedom, point.First.Value), (location, point.Second.Value), (scale, point.Third.Value), (x, point.X.Value)])
            : point.Value;
    }

    private LikelihoodEvaluation DensityPoint(double observation, bool requiresNu, bool requiresLocation, bool requiresScale)
    {
        double t = Standardize(observation);
        double value = LogPdfStandardized(t);
        if (!requiresNu && !requiresLocation && !requiresScale)
        {
            return new(value);
        }

        if (IsNormal)
        {
            var normal = new NormalDistribution(_location, _scale);
            double locationDerivative = requiresLocation ? normal.LogPdfMeanDerivative(observation, t) : 0;
            double scaleDerivative = requiresScale ? normal.LogPdfScaleDerivative(observation, t) : 0;
            return new(value, default, new(locationDerivative), new(scaleDerivative), new(-locationDerivative));
        }

        var gradient = new StudentTLogPdfGradient(_degreesOfFreedom, _location, _scale, requiresNu);
        var (dLocation, dScale) = gradient.LocationScale(observation, t, requiresLocation, requiresScale);
        var dNu = requiresNu ? gradient.DegreesOfFreedom(observation, t) : default;
        return new(value, dNu, dLocation, dScale, -dLocation);
    }

    // ∂ln P/∂x = g/σ、∂ln P/∂μ = -g/σ、∂ln P/∂σ = -t g/σ（g = ∂ln P/∂t）。
    // 裾 P = I_w(ν/2, 1/2)/2（w = 1/(1 + t²/ν)）では dw/d|t| = -2|t|w²/ν と 1 - w = w t²/ν から |g| = 2R/|t| となる
    // （R は不完全ベータ関数の前因子と値の比 w^(ν/2)(1-w)^(1/2)/(B I)）。
    private (double Location, double Scale, double X) LogTailDerivatives(double x, double value, bool upper)
    {
        double t = Standardize(x);
        if (IsNormal)
        {
            var normal = new NormalDistribution(_location, _scale);
            var (location, scale) = normal.LogTailDerivatives(x, t, upper, requiresScale: true);
            return upper ? (location, scale, -location) : (-location, -scale, location);
        }

        if (double.IsNaN(t))
        {
            return (double.NaN, double.NaN, double.NaN);
        }

        bool small = upper ? t >= 0 : t <= 0;
        double a = Math.Abs(t), nu = _degreesOfFreedom;
        double ratio = SquareRatio(a);
        double magnitude, scaleDerivative;
        if (small && !(ratio < 1e300))
        {
            // w < 10⁻³⁰⁰ では P ∝ (σ/|x - μ|)^ν の相対誤差が O(w) なので、|g| = ν/|t| とする。
            magnitude = double.IsFinite(a) ? DistributionMath.ScaledRatio([nu], [a, _scale])
                : double.IsFinite(x) ? 0.5 * nu / Math.Abs(0.5 * x - 0.5 * _location) : 0;
            scaleDerivative = nu / _scale;
        }
        else if (small && (1 / (1 + ratio) <= 0.5 || value < -1))
        {
            // w > 1/2 では I_w(ν/2, 1/2) = 1 - I_(1-w)(1/2, ν/2) の補関数として同じ前因子比を求める。
            // ln f - ln P の差は、ν が大きいと両方が O(ν) になって桁落ちする。
            double w = 1 / (1 + ratio);
            var (mantissa, exponent) = w <= 0.5
                ? XMath.Special.ScaledBetaTailPrefixRatio(0.5 * nu, 0.5, w, 0, value + XMath.Constants.Ln2, upper: false)
                : XMath.Special.ScaledBetaTailPrefixRatio(0.5, 0.5 * nu, ratio / (1 + ratio), 0, value + XMath.Constants.Ln2, upper: true);
            magnitude = DistributionMath.ScaledRatio([2], [a, _scale], mantissa, exponent);
            scaleDerivative = DistributionMath.ScaledRatio([2], [_scale], mantissa, exponent);
        }
        else if (double.IsInfinity(a))
        {
            if (!double.IsFinite(x))
            {
                return (0, 0, 0);
            }

            // 1 - P は小さい側の裾 Q ∝ (σ/|x - μ|)^ν で、|g|/σ = ν Q/(|x - μ| P)、∂ln P/∂σ = -ν Q/(σ P) とする。
            // 自由度が小さいと Q は 1 に比べて無視できない。
            var tail = (LogOverflowedTail(x) - XMath.Constants.Ln2 - value, 0.0);
            magnitude = DistributionMath.ExponentialRatio(tail, [0.5 * nu], [Math.Abs(0.5 * x - 0.5 * _location)]);
            scaleDerivative = -DistributionMath.ExponentialRatio(tail, [nu], [_scale]);
        }
        else
        {
            var exponent = (LogPdfStandardized(t) - value, 0.0);
            magnitude = DistributionMath.ExponentialRatio(exponent, [], []);
            scaleDerivative = (small ? 1 : -1) * DistributionMath.ExponentialRatio(exponent, [a], []);
        }

        double dx = upper ? -magnitude : magnitude;
        return (-dx, scaleDerivative, dx);
    }

    /// <summary>
    /// Records the Student's t log likelihood of independent observations as a single operation.
    /// <para>スチューデントの t 分布に従う独立な観測値の対数尤度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">The positive degrees of freedom <c>ν</c>. Positive infinity gives the normal limit. / 正の自由度 <c>ν</c>。正の無限大では正規分布の極限を使います。</param>
    /// <param name="location">The finite location <c>μ</c>. / 有限の位置 <c>μ</c>。</param>
    /// <param name="scale">The positive finite scale <c>σ</c>. / 正で有限の尺度 <c>σ</c>。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The log likelihood node for the observations. / 観測全体の対数尤度を表すノード。</returns>
    /// <remarks>
    /// <para>Values are summed in input order. An empty vector gives zero for the value and gradient. The tape stores only the aggregated partial derivatives.</para>
    /// <para>対数密度を入力順に合計します。空のベクトルでは値と勾配がともに 0 です。テープには各パラメータの偏微分の合計だけを保存します。</para>
    /// </remarks>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが範囲外の場合。</exception>
    /// <exception cref="InvalidOperationException">An input node is stale, the input nodes belong to different tapes, or the tape has already run backward. / 失効したノードがある場合、ノードのテープが異なる場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarNode degreesOfFreedom, ScalarNode location, ScalarNode scale, ReadOnlyVectorSpan<double> observations)
    {
        var distribution = new StudentTDistribution(degreesOfFreedom.Value, location.Value, scale.Value, forDifferentiation: true);
        bool requiresNu = degreesOfFreedom.RequiresGradient;
        bool requiresLocation = location.RequiresGradient;
        bool requiresScale = scale.RequiresGradient;
        double value, dNu = 0, dLocation, dScale;
        if (distribution.IsNormal)
        {
            var normal = new NormalDistribution(distribution._location, distribution._scale);
            (value, dLocation, dScale) = normal.LogPdfSum(observations, requiresLocation, requiresScale);
        }
        else
        {
            (value, dNu, dLocation, dScale) = distribution.LogPdfSum(observations, requiresNu, requiresLocation, requiresScale);
        }

        return requiresNu || requiresLocation || requiresScale
            ? ScalarNode.Record(value, [(degreesOfFreedom, dNu), (location, dLocation), (scale, dScale)])
            : value;
    }

    private (double Value, double Nu, double Location, double Scale) LogPdfSum(
        ReadOnlyVectorSpan<double> observations, bool requiresNu, bool requiresLocation, bool requiresScale)
    {
        if (observations.Length == 0)
        {
            return default;
        }

        var gradient = new StudentTLogPdfGradient(_degreesOfFreedom, _location, _scale, requiresNu);
        var nuSum = new ScaledDerivativeSum();
        var locationSum = new ScaledDerivativeSum();
        var scaleSum = new ScaledDerivativeSum();
        double value = 0, constant = LogPdfConstant(), logScale = DistributionMath.Log(_scale);
        for (int i = 0; i < observations.Length; i++)
        {
            double x = observations[i];
            double t = Standardize(x);
            value += LogPdfValue(t, constant, logScale);
            if (requiresLocation || requiresScale)
            {
                var (dLocation, dScale) = gradient.LocationScale(x, t, requiresLocation, requiresScale);
                locationSum.Add(dLocation);
                scaleSum.Add(dScale);
            }

            if (requiresNu)
            {
                nuSum.Add(gradient.DegreesOfFreedom(x, t));
            }
        }

        return (value, nuSum.Value, locationSum.Value, scaleSum.Value);
    }

    /// <summary>
    /// Records the Student's t log cumulative probability and its derivatives with respect to the degrees of freedom, location, scale, and variate.
    /// <para>スチューデントの t 分布の対数累積確率と、自由度・位置・尺度・評価点に関する微分を記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">The positive degrees of freedom <c>ν</c>. Positive infinity gives the normal limit. / 正の自由度 <c>ν</c>。正の無限大では正規分布の極限を使います。</param>
    /// <param name="location">The finite location <c>μ</c>. / 有限の位置 <c>μ</c>。</param>
    /// <param name="scale">The positive finite scale <c>σ</c>. / 正で有限の尺度 <c>σ</c>。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log cumulative probability node. / 対数累積確率を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが範囲外の場合。</exception>
    /// <exception cref="InvalidOperationException">An input node is stale, the input nodes belong to different tapes, or the tape has already run backward. / 失効したノードがある場合、ノードのテープが異なる場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogCdf(ScalarNode degreesOfFreedom, ScalarNode location, ScalarNode scale, ScalarNode x) =>
        ScalarDistributionLogProbability.RecordTail(degreesOfFreedom, location, scale, x, LogProbability.LowerTail, EvaluateTailPoint);

    /// <summary>
    /// Records the Student's t log survival probability and its derivatives with respect to the degrees of freedom, location, scale, and variate.
    /// <para>スチューデントの t 分布の対数生存確率と、自由度・位置・尺度・評価点に関する微分を記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">The positive degrees of freedom <c>ν</c>. Positive infinity gives the normal limit. / 正の自由度 <c>ν</c>。正の無限大では正規分布の極限を使います。</param>
    /// <param name="location">The finite location <c>μ</c>. / 有限の位置 <c>μ</c>。</param>
    /// <param name="scale">The positive finite scale <c>σ</c>. / 正で有限の尺度 <c>σ</c>。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log survival probability node. / 対数生存確率を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが範囲外の場合。</exception>
    /// <exception cref="InvalidOperationException">An input node is stale, the input nodes belong to different tapes, or the tape has already run backward. / 失効したノードがある場合、ノードのテープが異なる場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogSf(ScalarNode degreesOfFreedom, ScalarNode location, ScalarNode scale, ScalarNode x) =>
        ScalarDistributionLogProbability.RecordTail(degreesOfFreedom, location, scale, x, LogProbability.UpperTail, EvaluateTailPoint);

    /// <summary>
    /// Records the Student's t log interval probability <c>ln(F(u) - F(l))</c> and its derivatives.
    /// <para>スチューデントの t 分布の区間確率の対数 <c>ln(F(u) - F(l))</c> とその微分を記録します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">The positive degrees of freedom <c>ν</c>. Positive infinity gives the normal limit. / 正の自由度 <c>ν</c>。正の無限大では正規分布の極限を使います。</param>
    /// <param name="location">The finite location <c>μ</c>. / 有限の位置 <c>μ</c>。</param>
    /// <param name="scale">The positive finite scale <c>σ</c>. / 正で有限の尺度 <c>σ</c>。</param>
    /// <param name="lowerLimit">The lower limit <c>l</c>. / 区間の下限 <c>l</c>。</param>
    /// <param name="upperLimit">The upper limit <c>u</c>. / 区間の上限 <c>u</c>。</param>
    /// <returns>The log interval probability node. / 区間確率の対数を表すノード。</returns>
    /// <remarks>
    /// <para>Returns <see cref="double.NaN"/> when <c>l &gt; u</c> or either limit is <see cref="double.NaN"/>, and <see cref="double.NegativeInfinity"/> with zero derivatives when <c>l = u</c>. Infinite limits are allowed.</para>
    /// <para><c>l &gt; u</c> またはいずれかの端点が <see cref="double.NaN"/> の場合は <see cref="double.NaN"/>、<c>l = u</c> の場合は微分が 0 の <see cref="double.NegativeInfinity"/> を返します。端点には無限大も指定できます。</para>
    /// </remarks>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが範囲外の場合。</exception>
    /// <exception cref="InvalidOperationException">An input node is stale, the input nodes belong to different tapes, or the tape has already run backward. / 失効したノードがある場合、ノードのテープが異なる場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogIntervalProbability(ScalarNode degreesOfFreedom, ScalarNode location, ScalarNode scale, ScalarNode lowerLimit, ScalarNode upperLimit) =>
        IntervalLogProbability.Record(degreesOfFreedom, location, scale, lowerLimit, upperLimit, EvaluateTailPoint);
}
