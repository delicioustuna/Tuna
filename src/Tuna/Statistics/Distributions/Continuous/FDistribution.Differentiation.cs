using System.Runtime.CompilerServices;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.Statistics.Distributions;

public readonly partial struct FDistribution
{
    /// <summary>
    /// Records the sum of F distribution log densities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、F 分布の対数尤度の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">Numerator degrees of freedom. / 分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">Denominator degrees of freedom. / 分母の自由度。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The log likelihood in observation order (zero for empty observations). / 入力順に集計した対数尤度。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordSum(observations, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom);

    /// <summary>
    /// Records the F distribution log density for each observation as a single operation.
    /// <para>F 分布の観測ごとの対数密度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">Numerator degrees of freedom. / 分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">Denominator degrees of freedom. / 分母の自由度。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log densities in observation order. / 入力順に並べた観測ごとの対数密度。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordVector(observations, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, tape: tape);

    /// <summary>
    /// Records the sum of F distribution log densities at differentiable variates with shared or per-point parameters as a single operation.
    /// <para>共通または点ごとのパラメータを用いて、微分対象の評価点における F 分布の対数密度の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">Numerator degrees of freedom. / 分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">Denominator degrees of freedom. / 分母の自由度。</param>
    /// <param name="x">The variates. / 評価点のベクトル。</param>
    /// <returns>The sum of log densities in input order (zero for an empty vector). / 入力順に合計した対数密度。評価点が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from <paramref name="x"/>. / パラメータベクトルの長さが評価点の数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    [OverloadResolutionPriority(-1)]
    public static ScalarNode LogPdf(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom,
        VectorNode<double> x) =>
        PointwiseLogLikelihood.RecordSum(x, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom);

    /// <summary>
    /// Records the F distribution log density at each differentiable variate as a single operation.
    /// <para>微分対象の各評価点における F 分布の対数密度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">Numerator degrees of freedom. / 分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">Denominator degrees of freedom. / 分母の自由度。</param>
    /// <param name="x">The variates. / 評価点のベクトル。</param>
    /// <returns>The log densities in input order. / 入力順に並べた評価点ごとの対数密度。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from <paramref name="x"/>. / パラメータベクトルの長さが評価点の数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    [OverloadResolutionPriority(-1)]
    public static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom,
        VectorNode<double> x) =>
        PointwiseLogLikelihood.RecordVector(x, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom);

    /// <summary>
    /// Records the sum of F distribution log cumulative probabilities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、F 分布の対数累積確率の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">Numerator degrees of freedom, supplied as a constant. / 定数として渡す分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">Denominator degrees of freedom, supplied as a constant. / 定数として渡す分母の自由度。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The sum of log cumulative probabilities in observation order (zero for empty observations). / 入力順に集計した対数累積確率の合計。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="NotSupportedException">A degrees-of-freedom node requires a gradient. / 自由度のノードが勾配を必要とする場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogCdf(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordTailSum(observations, LogProbability.LowerTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, constants: LikelihoodGradients.First | LikelihoodGradients.Second);

    /// <summary>
    /// Records the F distribution log cumulative probability for each observation as a single operation.
    /// <para>F 分布の観測ごとの対数累積確率を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">Numerator degrees of freedom, supplied as a constant. / 定数として渡す分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">Denominator degrees of freedom, supplied as a constant. / 定数として渡す分母の自由度。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log cumulative probabilities in observation order. / 入力順に並べた観測ごとの対数累積確率。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="NotSupportedException">A degrees-of-freedom node requires a gradient. / 自由度のノードが勾配を必要とする場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordTailVector(observations, LogProbability.LowerTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, tape: tape, constants: LikelihoodGradients.First | LikelihoodGradients.Second);

    /// <summary>
    /// Records the sum of F distribution log survival probabilities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、F 分布の対数生存確率の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">Numerator degrees of freedom, supplied as a constant. / 定数として渡す分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">Denominator degrees of freedom, supplied as a constant. / 定数として渡す分母の自由度。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The sum of log survival probabilities in observation order (zero for empty observations). / 入力順に集計した対数生存確率の合計。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="NotSupportedException">A degrees-of-freedom node requires a gradient. / 自由度のノードが勾配を必要とする場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogSf(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordTailSum(observations, LogProbability.UpperTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, constants: LikelihoodGradients.First | LikelihoodGradients.Second);

    /// <summary>
    /// Records the F distribution log survival probability for each observation as a single operation.
    /// <para>F 分布の観測ごとの対数生存確率を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">Numerator degrees of freedom, supplied as a constant. / 定数として渡す分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">Denominator degrees of freedom, supplied as a constant. / 定数として渡す分母の自由度。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log survival probabilities in observation order. / 入力順に並べた観測ごとの対数生存確率。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="NotSupportedException">A degrees-of-freedom node requires a gradient. / 自由度のノードが勾配を必要とする場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogSfPointwise(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordTailVector(observations, LogProbability.UpperTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, tape: tape, constants: LikelihoodGradients.First | LikelihoodGradients.Second);

    /// <summary>
    /// Records the sum of F distribution log interval probabilities <c>ln(F(u) - F(l))</c> with shared or per-interval parameters as a single operation.
    /// <para>共通または区間ごとのパラメータを用いて、F 分布の区間確率の対数 <c>ln(F(u) - F(l))</c> の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">Numerator degrees of freedom, supplied as a constant. / 定数として渡す分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">Denominator degrees of freedom, supplied as a constant. / 定数として渡す分母の自由度。</param>
    /// <param name="lowerLimits">The lower limits <c>l</c>. / 区間の下限 <c>l</c> のベクトル。</param>
    /// <param name="upperLimits">The upper limits <c>u</c>, with the same length as <paramref name="lowerLimits"/>. / 区間の上限 <c>u</c> のベクトル。<paramref name="lowerLimits"/> と同じ長さ。</param>
    /// <returns>The sum of log interval probabilities in input order (zero when no intervals are supplied). / 入力順に集計した区間確率の対数の合計。区間の数が 0 の場合は 0。</returns>
    /// <remarks>
    /// <para>An interval with <c>l &gt; u</c> or a <see cref="double.NaN"/> limit gives <see cref="double.NaN"/>, and <c>l = u</c> gives <see cref="double.NegativeInfinity"/>. Infinite limits are allowed.</para>
    /// <para><c>l &gt; u</c> または端点が <see cref="double.NaN"/> の区間は <see cref="double.NaN"/>、<c>l = u</c> の区間は <see cref="double.NegativeInfinity"/> になります。端点には無限大も指定できます。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter or <paramref name="upperLimits"/> has a different length from <paramref name="lowerLimits"/>. / パラメータベクトルまたは <paramref name="upperLimits"/> の長さが <paramref name="lowerLimits"/> と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="NotSupportedException">A degrees-of-freedom node requires a gradient. / 自由度のノードが勾配を必要とする場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogIntervalProbability(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom,
        ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits) =>
        PointwiseLogLikelihood.RecordIntervalSum(lowerLimits, upperLimits, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, constants: LikelihoodGradients.First | LikelihoodGradients.Second);

    /// <summary>
    /// Records the F distribution log interval probability <c>ln(F(u) - F(l))</c> for each interval as a single operation.
    /// <para>F 分布の区間ごとの区間確率の対数 <c>ln(F(u) - F(l))</c> を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">Numerator degrees of freedom, supplied as a constant. / 定数として渡す分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">Denominator degrees of freedom, supplied as a constant. / 定数として渡す分母の自由度。</param>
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
    /// <exception cref="NotSupportedException">A degrees-of-freedom node requires a gradient. / 自由度のノードが勾配を必要とする場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom,
        ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordIntervalVector(lowerLimits, upperLimits, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, tape: tape, constants: LikelihoodGradients.First | LikelihoodGradients.Second);

    private static void ValidateSharedLikelihoodParameters(double? numeratorDegreesOfFreedom, double? denominatorDegreesOfFreedom, double? unusedThird) =>
        _ = new FDistribution(numeratorDegreesOfFreedom ?? 1, denominatorDegreesOfFreedom ?? 1, forDifferentiation: true);

    private static LikelihoodEvaluation EvaluateLikelihoodPoint(double observation, double numeratorDegreesOfFreedom, double denominatorDegreesOfFreedom,
        double _, LikelihoodGradients gradients)
    {
        var distribution = new FDistribution(numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, forDifferentiation: true);
        double value = distribution.LogPdf(observation);
        if (gradients == LikelihoodGradients.None)
        {
            return new(value);
        }

        var (da, db, dx) = distribution.DensityGradient(observation,
            (gradients & LikelihoodGradients.First) != 0, (gradients & LikelihoodGradients.Second) != 0, (gradients & LikelihoodGradients.X) != 0);
        return new(value, new(da), new(db), X: new(dx));
    }

    private static LikelihoodEvaluation EvaluateTailPoint(double observation, double numeratorDegreesOfFreedom, double denominatorDegreesOfFreedom, double _, LikelihoodGradients gradients,
        LogProbability kind) =>
        PointwiseLogLikelihood.Tail(new FDistribution(numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, forDifferentiation: true), observation, gradients, kind, TailGradient);

    /// <summary>
    /// Records the F log density and its derivatives.
    /// <para>F 分布の対数密度とその微分を記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">The positive finite numerator degrees of freedom. / 正で有限の分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">The positive finite denominator degrees of freedom. / 正で有限の分母の自由度。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log density node. / 対数密度を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarNode numeratorDegreesOfFreedom, ScalarNode denominatorDegreesOfFreedom, ScalarNode x)
    {
        var d = new FDistribution(numeratorDegreesOfFreedom.Value, denominatorDegreesOfFreedom.Value, forDifferentiation: true);
        double value = d.LogPdf(x.Value);
        if (!numeratorDegreesOfFreedom.RequiresGradient && !denominatorDegreesOfFreedom.RequiresGradient && !x.RequiresGradient)
        {
            return value;
        }

        var (da, db, dx) = d.DensityGradient(x.Value,
            numeratorDegreesOfFreedom.RequiresGradient, denominatorDegreesOfFreedom.RequiresGradient, x.RequiresGradient);
        return ScalarNode.Record(value, [(numeratorDegreesOfFreedom, da), (denominatorDegreesOfFreedom, db), (x, dx)]);
    }

    /// <summary>
    /// Records the F log cumulative probability and its derivatives.
    /// <para>F 分布の対数累積確率とその微分を記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">The positive finite numerator degrees of freedom, supplied as a constant. / 定数として渡す正で有限の分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">The positive finite denominator degrees of freedom, supplied as a constant. / 定数として渡す正で有限の分母の自由度。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log cumulative probability node. / 対数累積確率を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    /// <exception cref="NotSupportedException">A degrees-of-freedom node requires a gradient. / 自由度のノードが勾配を必要とする場合。</exception>
    public static ScalarNode LogCdf(ScalarNode numeratorDegreesOfFreedom, ScalarNode denominatorDegreesOfFreedom, ScalarNode x)
    {
        var distribution = new FDistribution(numeratorDegreesOfFreedom.Value, denominatorDegreesOfFreedom.Value, forDifferentiation: true);
        if (numeratorDegreesOfFreedom.RequiresGradient || denominatorDegreesOfFreedom.RequiresGradient)
        {
            throw new NotSupportedException("The log tail derivatives with respect to the shape parameters are unavailable.");
        }

        return ScalarDistributionLogProbability.Record(distribution, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, x, LogProbability.LowerTail, TailGradient);
    }

    /// <summary>
    /// Records the F log survival probability and its derivatives.
    /// <para>F 分布の対数生存確率とその微分を記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">The positive finite numerator degrees of freedom, supplied as a constant. / 定数として渡す正で有限の分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">The positive finite denominator degrees of freedom, supplied as a constant. / 定数として渡す正で有限の分母の自由度。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log survival probability node. / 対数生存確率を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    /// <exception cref="NotSupportedException">A degrees-of-freedom node requires a gradient. / 自由度のノードが勾配を必要とする場合。</exception>
    public static ScalarNode LogSf(ScalarNode numeratorDegreesOfFreedom, ScalarNode denominatorDegreesOfFreedom, ScalarNode x)
    {
        var distribution = new FDistribution(numeratorDegreesOfFreedom.Value, denominatorDegreesOfFreedom.Value, forDifferentiation: true);
        if (numeratorDegreesOfFreedom.RequiresGradient || denominatorDegreesOfFreedom.RequiresGradient)
        {
            throw new NotSupportedException("The log tail derivatives with respect to the shape parameters are unavailable.");
        }

        return ScalarDistributionLogProbability.Record(distribution, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, x, LogProbability.UpperTail, TailGradient);
    }

    /// <summary>
    /// Records the F log likelihood of independent observations as a single operation.
    /// <para>F 分布の対数尤度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">The positive finite numerator degrees of freedom. / 正で有限の分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">The positive finite denominator degrees of freedom. / 正で有限の分母の自由度。</param>
    /// <param name="observations">The observations, summed in input order. / 入力順に集計する観測値。</param>
    /// <returns>The log likelihood node. / 対数尤度を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarNode numeratorDegreesOfFreedom, ScalarNode denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations)
    {
        var d = new FDistribution(numeratorDegreesOfFreedom.Value, denominatorDegreesOfFreedom.Value, forDifferentiation: true);
        bool requiresGradient = numeratorDegreesOfFreedom.RequiresGradient || denominatorDegreesOfFreedom.RequiresGradient;
        double? dA = numeratorDegreesOfFreedom.RequiresGradient && !observations.IsEmpty
            ? XMath.Special.LogBetaDerivative(d.A, d.B) : null;
        double? dB = denominatorDegreesOfFreedom.RequiresGradient && !observations.IsEmpty
            ? XMath.Special.LogBetaDerivative(d.B, d.A) : null;
        double value = 0;
        var numeratorSum = new ScaledDerivativeSum();
        var denominatorSum = new ScaledDerivativeSum();
        for (int i = 0; i < observations.Length; i++)
        {
            double x = observations[i];
            value += d.LogPdf(x);
            if (requiresGradient)
            {
                var (da, db, _) = d.DensityGradient(x, dA, dB, differentiateX: false);
                numeratorSum.Add(new(da));
                denominatorSum.Add(new(db));
            }
        }

        return requiresGradient
            ? ScalarNode.Record(value, [(numeratorDegreesOfFreedom, numeratorSum.Value), (denominatorDegreesOfFreedom, denominatorSum.Value)])
            : value;
    }

    private (double, double, double) DensityGradient(double x, bool differentiateA, bool differentiateB, bool differentiateX)
    {
        double? dA = differentiateA ? XMath.Special.LogBetaDerivative(A, B) : null;
        double? dB = differentiateB ? XMath.Special.LogBetaDerivative(B, A) : null;
        return DensityGradient(x, dA, dB, differentiateX);
    }

    private (double, double, double) DensityGradient(double x, double? dA, double? dB, bool differentiateX)
    {
        if (double.IsNaN(x))
        {
            return (double.NaN, double.NaN, double.NaN);
        }

        if (x < 0)
        {
            return default;
        }

        double a = A, b = B;
        if (x == 0)
        {
            return (double.NegativeInfinity, a == 1 ? 0 : -0.5 * dB.GetValueOrDefault() - a / _denominator,
                a < 1 ? double.NegativeInfinity : a > 1 ? double.PositiveInfinity : -1 - 2 / _denominator);
        }

        if (double.IsPositiveInfinity(x))
        {
            return (b == 1 ? 0 : -0.5 * dA.GetValueOrDefault() - b / _numerator, double.NegativeInfinity, -0.0);
        }

        bool smallUpper = SmallCoordinate(x, out double small);
        double centered = smallUpper ? Math.FusedMultiplyAdd(a, small, -b * (1 - small))
            : Math.FusedMultiplyAdd(-b, small, a * (1 - small));
        double da = 0, db = 0, dx = 0;
        if (dA.HasValue || dB.HasValue)
        {
            double logSmall = small >= NumericConstants.MinNormal ? Math.Log(small) : LogSmallCoordinate(LogR(x), smallUpper);
            // 大きい側の座標の対数は、小さい側の座標から計算して桁落ちを避ける。
            double logLarge = DistributionMath.Log1p(-small);
            if (dA is double dBetaA)
            {
                double logP = smallUpper ? logLarge : logSmall;
                da = 0.5 * (logP - dBetaA) + centered / _numerator;
            }

            if (dB is double dBetaB)
            {
                double logQ = smallUpper ? logSmall : logLarge;
                db = 0.5 * (logQ - dBetaB) - centered / _denominator;
            }
        }

        if (differentiateX)
        {
            dx = !smallUpper && a == 1
                ? -(1 - small) * (1 + 2 / _denominator)
                : (!smallUpper && a is >= 0.5 and <= 2
                    ? Math.FusedMultiplyAdd(-a, small, a - 1) - b * small : centered - 1) / x;
        }

        return (da, db, dx);
    }

    private static (double, double, double) TailGradient(FDistribution d, double x, double value, LogProbability kind)
    {
        if (double.IsNaN(x))
        {
            return (double.NaN, double.NaN, double.NaN);
        }

        if (x < 0 || double.IsPositiveInfinity(x))
        {
            return default;
        }

        double a = d.A, b = d.B;
        if (x == 0)
        {
            return kind == LogProbability.LowerTail ? (0, 0, double.PositiveInfinity)
                : (0, 0, a < 1 ? double.NegativeInfinity : a == 1 ? -1 : 0);
        }

        bool smallUpper = d.SmallCoordinate(x, out double small);
        bool upperTail = kind == LogProbability.UpperTail;
        var (smallShape, otherShape) = smallUpper ? (b, a) : (a, b);
        double sign = upperTail ? -1 : 1;
        (double Mantissa, long Exponent) ratio;
        if (small >= NumericConstants.MinNormal)
        {
            double correction = d.CoordinateCorrection(x, small, smallUpper);
            ratio = XMath.Special.ScaledBetaTailPrefixRatio(smallShape, otherShape, small, correction, value,
                upperTail != smallUpper);
        }
        else
        {
            if (upperTail == smallUpper)
            {
                return (0, 0, sign * (smallShape / x));
            }

            var (hi, lo) = XMath.Special.PreciseLogProductRatio(d._numerator, x, d._denominator);
            ratio = XMath.Special.ScaledBetaTailPrefixRatioFromLog(smallShape, otherShape, smallUpper ? (-hi, -lo) : (hi, lo), value);
        }

        return (0, 0, sign * DistributionMath.ScaledRatio([], [x], ratio.Mantissa, ratio.Exponent));
    }

    private double CoordinateCorrection(double x, double coordinate, bool upper)
    {
        double product = _numerator * x;
        double total = product + _denominator;
        if (!double.IsFinite(total) || product < NumericConstants.MinNormal)
        {
            return 0;
        }

        double productError = Math.FusedMultiplyAdd(_numerator, x, -product);
        double displaced = total - product;
        double totalError = (product - (total - displaced)) + (_denominator - displaced) + productError;
        double selected = upper ? _denominator : product;
        double error = Math.FusedMultiplyAdd(-coordinate, total, selected);
        return ((error + (upper ? 0 : productError)) - coordinate * totalError) / total;
    }

    /// <summary>
    /// Records the F distribution log interval probability <c>ln(F(u) - F(l))</c> and its derivatives with respect to the limits.
    /// <para>F 分布の区間確率の対数 <c>ln(F(u) - F(l))</c> と端点に関する微分を記録します。</para>
    /// </summary>
    /// <param name="numeratorDegreesOfFreedom">The positive finite numerator degrees of freedom, supplied as a constant. / 定数として渡す正で有限の分子の自由度。</param>
    /// <param name="denominatorDegreesOfFreedom">The positive finite denominator degrees of freedom, supplied as a constant. / 定数として渡す正で有限の分母の自由度。</param>
    /// <param name="lowerLimit">The lower limit <c>l</c>. / 区間の下限 <c>l</c>。</param>
    /// <param name="upperLimit">The upper limit <c>u</c>. / 区間の上限 <c>u</c>。</param>
    /// <returns>The log interval probability node. / 区間確率の対数を表すノード。</returns>
    /// <remarks>
    /// <para>Returns <see cref="double.NaN"/> when <c>l &gt; u</c> or either limit is <see cref="double.NaN"/>, and <see cref="double.NegativeInfinity"/> with zero derivatives when <c>l = u</c>. Infinite limits are allowed.</para>
    /// <para><c>l &gt; u</c> またはいずれかの端点が <see cref="double.NaN"/> の場合は <see cref="double.NaN"/>、<c>l = u</c> の場合は微分が 0 の <see cref="double.NegativeInfinity"/> を返します。端点には無限大も指定できます。</para>
    /// </remarks>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    /// <exception cref="NotSupportedException">A degrees-of-freedom node requires a gradient. / 自由度のノードが勾配を必要とする場合。</exception>
    public static ScalarNode LogIntervalProbability(ScalarNode numeratorDegreesOfFreedom, ScalarNode denominatorDegreesOfFreedom, ScalarNode lowerLimit, ScalarNode upperLimit) =>
        IntervalLogProbability.Record(numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, default, lowerLimit, upperLimit, EvaluateTailPoint, constants: LikelihoodGradients.First | LikelihoodGradients.Second);
}
