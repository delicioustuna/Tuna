using System.Runtime.CompilerServices;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.Statistics.Distributions;

public readonly partial struct WeibullDistribution
{
    /// <summary>
    /// Records the sum of Weibull log densities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、ワイブル分布の対数尤度の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="shape">Shape. / 形状パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The log likelihood in observation order (zero for empty observations). / 入力順に集計した対数尤度。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordSum(observations, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, shape, scale);

    /// <summary>
    /// Records the Weibull log density for each observation as a single operation.
    /// <para>ワイブル分布の観測ごとの対数密度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="shape">Shape. / 形状パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log densities in observation order. / 入力順に並べた観測ごとの対数密度。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordVector(observations, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, shape, scale, tape: tape);

    /// <summary>
    /// Records the sum of Weibull log densities at differentiable variates with shared or per-point parameters as a single operation.
    /// <para>共通または点ごとのパラメータを用いて、微分対象の評価点におけるワイブル分布の対数密度の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="shape">Shape. / 形状パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="x">The variates. / 評価点のベクトル。</param>
    /// <returns>The sum of log densities in input order (zero for an empty vector). / 入力順に合計した対数密度。評価点が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from <paramref name="x"/>. / パラメータベクトルの長さが評価点の数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    [OverloadResolutionPriority(-1)]
    public static ScalarNode LogPdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, VectorNode<double> x) =>
        PointwiseLogLikelihood.RecordSum(x, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, shape, scale);

    /// <summary>
    /// Records the Weibull log density at each differentiable variate as a single operation.
    /// <para>微分対象の各評価点におけるワイブル分布の対数密度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="shape">Shape. / 形状パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="x">The variates. / 評価点のベクトル。</param>
    /// <returns>The log densities in input order. / 入力順に並べた評価点ごとの対数密度。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from <paramref name="x"/>. / パラメータベクトルの長さが評価点の数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    [OverloadResolutionPriority(-1)]
    public static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, VectorNode<double> x) =>
        PointwiseLogLikelihood.RecordVector(x, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, shape, scale);

    /// <summary>
    /// Records the sum of Weibull log cumulative probabilities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、ワイブル分布の対数累積確率の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="shape">Shape. / 形状パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The sum of log cumulative probabilities in observation order (zero for empty observations). / 入力順に集計した対数累積確率の合計。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogCdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordTailSum(observations, LogProbability.LowerTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            shape, scale);

    /// <summary>
    /// Records the Weibull log cumulative probability for each observation as a single operation.
    /// <para>ワイブル分布の観測ごとの対数累積確率を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="shape">Shape. / 形状パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log cumulative probabilities in observation order. / 入力順に並べた観測ごとの対数累積確率。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordTailVector(observations, LogProbability.LowerTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            shape, scale, tape: tape);

    /// <summary>
    /// Records the sum of Weibull log survival probabilities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、ワイブル分布の対数生存確率の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="shape">Shape. / 形状パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The sum of log survival probabilities in observation order (zero for empty observations). / 入力順に集計した対数生存確率の合計。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogSf(ScalarSetNode<double> shape, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordTailSum(observations, LogProbability.UpperTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            shape, scale);

    /// <summary>
    /// Records the Weibull log survival probability for each observation as a single operation.
    /// <para>ワイブル分布の観測ごとの対数生存確率を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="shape">Shape. / 形状パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log survival probabilities in observation order. / 入力順に並べた観測ごとの対数生存確率。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogSfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordTailVector(observations, LogProbability.UpperTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            shape, scale, tape: tape);

    /// <summary>
    /// Records the sum of Weibull log interval probabilities <c>ln(F(u) - F(l))</c> with shared or per-interval parameters as a single operation.
    /// <para>共通または区間ごとのパラメータを用いて、ワイブル分布の区間確率の対数 <c>ln(F(u) - F(l))</c> の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="shape">Shape. / 形状パラメータ。</param>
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
    public static ScalarNode LogIntervalProbability(ScalarSetNode<double> shape, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits) =>
        PointwiseLogLikelihood.RecordIntervalSum(lowerLimits, upperLimits, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            shape, scale);

    /// <summary>
    /// Records the Weibull log interval probability <c>ln(F(u) - F(l))</c> for each interval as a single operation.
    /// <para>ワイブル分布の区間ごとの区間確率の対数 <c>ln(F(u) - F(l))</c> を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="shape">Shape. / 形状パラメータ。</param>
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
    public static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordIntervalVector(lowerLimits, upperLimits, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            shape, scale, tape: tape);

    private static void ValidateSharedLikelihoodParameters(double? shape, double? scale, double? unusedThird) =>
        _ = new WeibullDistribution(shape ?? 1, scale ?? 1, forDifferentiation: true);

    private static LikelihoodEvaluation EvaluateLikelihoodPoint(double observation, double shape, double scale, double _, LikelihoodGradients gradients) =>
        PointwiseLogLikelihood.Density(new WeibullDistribution(shape, scale, forDifferentiation: true), observation, gradients, Gradient);

    private static LikelihoodEvaluation EvaluateTailPoint(double observation, double shape, double scale, double _, LikelihoodGradients gradients,
        LogProbability kind) =>
        PointwiseLogLikelihood.Tail(new WeibullDistribution(shape, scale, forDifferentiation: true), observation, gradients, kind, Gradient);

    /// <summary>
    /// Records the Weibull log density and its derivatives.
    /// <para>ワイブル分布の対数密度とその微分を記録します。</para>
    /// </summary>
    /// <param name="shape">The positive finite shape. / 正で有限の形状。</param>
    /// <param name="scale">The positive finite scale. / 正で有限の尺度。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log density node. / 対数密度を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarNode shape, ScalarNode scale, ScalarNode x) =>
        ScalarDistributionLogProbability.Record(new WeibullDistribution(shape.Value, scale.Value, forDifferentiation: true), shape, scale, x, LogProbability.Density, Gradient);

    /// <summary>
    /// Records the Weibull log cumulative probability and its derivatives.
    /// <para>ワイブル分布の対数累積確率とその微分を記録します。</para>
    /// </summary>
    /// <param name="shape">The positive finite shape. / 正で有限の形状。</param>
    /// <param name="scale">The positive finite scale. / 正で有限の尺度。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log cumulative probability node. / 対数累積確率を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogCdf(ScalarNode shape, ScalarNode scale, ScalarNode x) =>
        ScalarDistributionLogProbability.Record(new WeibullDistribution(shape.Value, scale.Value, forDifferentiation: true), shape, scale, x, LogProbability.LowerTail, Gradient);

    /// <summary>
    /// Records the Weibull log survival probability and its derivatives.
    /// <para>ワイブル分布の対数生存確率とその微分を記録します。</para>
    /// </summary>
    /// <param name="shape">The positive finite shape. / 正で有限の形状。</param>
    /// <param name="scale">The positive finite scale. / 正で有限の尺度。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log survival probability node. / 対数生存確率を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogSf(ScalarNode shape, ScalarNode scale, ScalarNode x) =>
        ScalarDistributionLogProbability.Record(new WeibullDistribution(shape.Value, scale.Value, forDifferentiation: true), shape, scale, x, LogProbability.UpperTail, Gradient);

    /// <summary>
    /// Records the Weibull log likelihood of independent observations as a single operation.
    /// <para>ワイブル分布の対数尤度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="shape">The positive finite shape. / 正で有限の形状。</param>
    /// <param name="scale">The positive finite scale. / 正で有限の尺度。</param>
    /// <param name="observations">The observations, summed in input order. / 入力順に集計する観測値。</param>
    /// <returns>The log likelihood node. / 対数尤度を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarNode shape, ScalarNode scale, ReadOnlyVectorSpan<double> observations) =>
        ScalarDistributionLogProbability.RecordSum(new WeibullDistribution(shape.Value, scale.Value, forDifferentiation: true), shape, scale, observations, Gradient);

    private static (double, double, double) Gradient(WeibullDistribution d, double x, double value, LogProbability kind)
    {
        if (double.IsNaN(x))
        {
            return (double.NaN, double.NaN, double.NaN);
        }

        double a = d._shape, scale = d._scale;
        if (x < 0)
        {
            return default;
        }

        if (x == 0)
        {
            double edge = a == 1 ? -1 / scale : a < 1 ? double.NegativeInfinity : 0;
            return kind switch
            {
                LogProbability.Density => (double.NegativeInfinity, -a / scale,
                    a > 1 ? double.PositiveInfinity : edge),
                LogProbability.LowerTail => (double.NegativeInfinity, -a / scale, double.PositiveInfinity),
                _ => (0, 0, edge),
            };
        }

        if (double.IsPositiveInfinity(x))
        {
            double edge = a == 1 ? -1 / scale : a > 1 ? double.NegativeInfinity : 0;
            return kind == LogProbability.LowerTail ? default : (double.NegativeInfinity, double.PositiveInfinity, edge);
        }

        double logX = DistributionMath.Log(x), logScale = DistributionMath.Log(scale);
        double ratio = x / scale;
        double logRatio = Math.Abs(ratio - 1) < 0.5
            ? DistributionMath.Log1p((x - scale) / scale)
            : ratio >= NumericConstants.MinNormal && double.IsFinite(ratio) ? DistributionMath.Log(ratio) : logX - logScale;
        double logPower = a * logRatio;
        double power = DistributionMath.Exp(logPower);
        if (kind != LogProbability.Density)
        {
            bool upper = kind == LogProbability.UpperTail;
            if (!upper && power > 4096)
            {
                return default;
            }

            if (!upper && power <= 0.5)
            {
                double factor = power < NumericConstants.MinNormal ? 1 : power / DistributionMath.Expm1(power);
                return (logRatio * factor, -DistributionMath.ScaledRatio([a, factor], [scale]),
                    DistributionMath.ScaledRatio([a, factor], [x]));
            }

            var exponent = Math.Abs(logPower) is > 8 and < 8192 || !upper && power > 4
                ? XMath.Special.PreciseLogPowerRatio(x, scale, a) : (Hi: logPower, Lo: 0.0);
            if (upper)
            {
                double shape = logRatio == 0 ? 0
                    : -Math.CopySign(DistributionMath.ExponentialRatio(exponent, [Math.Abs(logRatio)], []), logRatio);
                return (shape, DistributionMath.ExponentialRatio(exponent, [a], [scale]),
                    -DistributionMath.ExponentialRatio(exponent, [a], [x]));
            }

            var precisePower = power > 4 ? XMath.Special.PreciseExp(exponent) : (Hi: power, Lo: 0.0);
            var decay = (-precisePower.Hi, -precisePower.Lo);
            double denominator = -DistributionMath.Expm1(-precisePower.Hi);
            return (DistributionMath.ExponentialRatio(decay, [logRatio, precisePower.Hi], [denominator]),
                -DistributionMath.ExponentialRatio(decay, [a, precisePower.Hi], [denominator, scale]),
                DistributionMath.ExponentialRatio(decay, [a, precisePower.Hi], [denominator, x]));
        }

        double delta = -DistributionMath.Expm1(logPower);
        double dDensityShape = 1 / a + delta * logRatio;
        double dScale = double.IsFinite(delta) ? -DistributionMath.ScaledRatio([a, delta], [scale])
            : DistributionMath.Exp(logPower + DistributionMath.Log(a) - logScale);
        double dX = a == 1 ? -1 / scale
            : power < 0.5 && a is >= 0.5 and <= 2 ? Math.FusedMultiplyAdd(-a, power, a - 1) / x
            : double.IsFinite(delta) ? Math.FusedMultiplyAdd(a, delta, -1) / x
            : -DistributionMath.Exp(logPower + DistributionMath.Log(a) - logX);
        return (dDensityShape, dScale, dX);
    }

    /// <summary>
    /// Records the Weibull log interval probability <c>ln(F(u) - F(l))</c> and its derivatives.
    /// <para>ワイブル分布の区間確率の対数 <c>ln(F(u) - F(l))</c> とその微分を記録します。</para>
    /// </summary>
    /// <param name="shape">The positive finite shape. / 正で有限の形状。</param>
    /// <param name="scale">The positive finite scale. / 正で有限の尺度。</param>
    /// <param name="lowerLimit">The lower limit <c>l</c>. / 区間の下限 <c>l</c>。</param>
    /// <param name="upperLimit">The upper limit <c>u</c>. / 区間の上限 <c>u</c>。</param>
    /// <returns>The log interval probability node. / 区間確率の対数を表すノード。</returns>
    /// <remarks>
    /// <para>Returns <see cref="double.NaN"/> when <c>l &gt; u</c> or either limit is <see cref="double.NaN"/>, and <see cref="double.NegativeInfinity"/> with zero derivatives when <c>l = u</c>. Infinite limits are allowed.</para>
    /// <para><c>l &gt; u</c> またはいずれかの端点が <see cref="double.NaN"/> の場合は <see cref="double.NaN"/>、<c>l = u</c> の場合は微分が 0 の <see cref="double.NegativeInfinity"/> を返します。端点には無限大も指定できます。</para>
    /// </remarks>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogIntervalProbability(ScalarNode shape, ScalarNode scale, ScalarNode lowerLimit, ScalarNode upperLimit) =>
        IntervalLogProbability.Record(shape, scale, default, lowerLimit, upperLimit, EvaluateTailPoint);
}
