using System.Runtime.CompilerServices;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.Statistics.Distributions;

public readonly partial struct CauchyDistribution
{
    /// <summary>
    /// Records the sum of Cauchy log densities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、コーシー分布の対数尤度の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The log likelihood in observation order (zero for empty observations). / 入力順に集計した対数尤度。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordSum(observations, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, location, scale);

    /// <summary>
    /// Records the Cauchy log density for each observation as a single operation.
    /// <para>コーシー分布の観測ごとの対数密度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log densities in observation order. / 入力順に並べた観測ごとの対数密度。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordVector(observations, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, location, scale, tape: tape);

    /// <summary>
    /// Records the sum of Cauchy log densities at differentiable variates with shared or per-point parameters as a single operation.
    /// <para>共通または点ごとのパラメータを用いて、微分対象の評価点におけるコーシー分布の対数密度の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="x">The variates. / 評価点のベクトル。</param>
    /// <returns>The sum of log densities in input order (zero for an empty vector). / 入力順に合計した対数密度。評価点が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from <paramref name="x"/>. / パラメータベクトルの長さが評価点の数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    [OverloadResolutionPriority(-1)]
    public static ScalarNode LogPdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x) =>
        PointwiseLogLikelihood.RecordSum(x, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, location, scale);

    /// <summary>
    /// Records the Cauchy log density at each differentiable variate as a single operation.
    /// <para>微分対象の各評価点におけるコーシー分布の対数密度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="x">The variates. / 評価点のベクトル。</param>
    /// <returns>The log densities in input order. / 入力順に並べた評価点ごとの対数密度。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from <paramref name="x"/>. / パラメータベクトルの長さが評価点の数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    [OverloadResolutionPriority(-1)]
    public static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x) =>
        PointwiseLogLikelihood.RecordVector(x, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, location, scale);

    /// <summary>
    /// Records the sum of Cauchy log cumulative probabilities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、コーシー分布の対数累積確率の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The sum of log cumulative probabilities in observation order (zero for empty observations). / 入力順に集計した対数累積確率の合計。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogCdf(ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordTailSum(observations, LogProbability.LowerTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            location, scale);

    /// <summary>
    /// Records the Cauchy log cumulative probability for each observation as a single operation.
    /// <para>コーシー分布の観測ごとの対数累積確率を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log cumulative probabilities in observation order. / 入力順に並べた観測ごとの対数累積確率。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordTailVector(observations, LogProbability.LowerTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            location, scale, tape: tape);

    /// <summary>
    /// Records the sum of Cauchy log survival probabilities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、コーシー分布の対数生存確率の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The sum of log survival probabilities in observation order (zero for empty observations). / 入力順に集計した対数生存確率の合計。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogSf(ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations) =>
        PointwiseLogLikelihood.RecordTailSum(observations, LogProbability.UpperTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            location, scale);

    /// <summary>
    /// Records the Cauchy log survival probability for each observation as a single operation.
    /// <para>コーシー分布の観測ごとの対数生存確率を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log survival probabilities in observation order. / 入力順に並べた観測ごとの対数生存確率。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogSfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordTailVector(observations, LogProbability.UpperTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            location, scale, tape: tape);

    /// <summary>
    /// Records the sum of Cauchy log interval probabilities <c>ln(F(u) - F(l))</c> with shared or per-interval parameters as a single operation.
    /// <para>共通または区間ごとのパラメータを用いて、コーシー分布の区間確率の対数 <c>ln(F(u) - F(l))</c> の合計を 1 回の演算として記録します。</para>
    /// </summary>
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
    public static ScalarNode LogIntervalProbability(ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits) =>
        PointwiseLogLikelihood.RecordIntervalSum(lowerLimits, upperLimits, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            location, scale);

    /// <summary>
    /// Records the Cauchy log interval probability <c>ln(F(u) - F(l))</c> for each interval as a single operation.
    /// <para>コーシー分布の区間ごとの区間確率の対数 <c>ln(F(u) - F(l))</c> を 1 回の演算として記録します。</para>
    /// </summary>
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
    public static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale,
        ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordIntervalVector(lowerLimits, upperLimits, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            location, scale, tape: tape);

    private static void ValidateSharedLikelihoodParameters(double? location, double? scale, double? unusedThird) =>
        _ = new CauchyDistribution(location ?? 0, scale ?? 1, forDifferentiation: true);

    private static LikelihoodEvaluation EvaluateLikelihoodPoint(double observation, double location, double scale, double _, LikelihoodGradients gradients) =>
        new CauchyDistribution(location, scale, forDifferentiation: true).DensityPoint(observation,
            (gradients & (LikelihoodGradients.First | LikelihoodGradients.X)) != 0, (gradients & LikelihoodGradients.Second) != 0);

    private static LikelihoodEvaluation EvaluateTailPoint(double observation, double location, double scale, double third,
        LikelihoodGradients gradients, LogProbability kind) =>
        PointwiseLogLikelihood.LocationScaleTail(TailPoint, observation, location, scale, third, gradients, kind);

    private static LikelihoodEvaluation TailPoint(double observation, double location, double scale, double _,
        LikelihoodGradients gradients, LogProbability kind)
    {
        var distribution = new CauchyDistribution(location, scale, forDifferentiation: true);
        bool upper = kind == LogProbability.UpperTail;
        double value = upper ? distribution.LogSf(observation) : distribution.LogCdf(observation);
        if (gradients == LikelihoodGradients.None)
        {
            return new(value);
        }

        var (dLocation, dScale, dX) = distribution.LogTailDerivatives(observation, upper);
        return new(value, new(dLocation), new(dScale), X: new(dX));
    }

    /// <summary>
    /// Records the Cauchy log density and its derivatives with respect to the location, scale, and variate.
    /// <para>コーシー分布の対数密度と、位置・尺度・評価点に関する微分を記録します。</para>
    /// </summary>
    /// <param name="location">The finite location <c>x₀</c>. / 有限の位置 <c>x₀</c>。</param>
    /// <param name="scale">The positive finite scale <c>γ</c>. / 正で有限の尺度 <c>γ</c>。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log density node. / 対数密度を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが範囲外の場合。</exception>
    /// <exception cref="InvalidOperationException">An input node is stale, the input nodes belong to different tapes, or the tape has already run backward. / 失効したノードがある場合、ノードのテープが異なる場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarNode location, ScalarNode scale, ScalarNode x)
    {
        var distribution = new CauchyDistribution(location.Value, scale.Value, forDifferentiation: true);
        double observation = x.Value;
        bool requiresLocation = location.RequiresGradient || x.RequiresGradient;
        bool requiresScale = scale.RequiresGradient;
        var point = distribution.DensityPoint(observation, requiresLocation, requiresScale);
        return requiresLocation || requiresScale
            ? ScalarNode.Record(point.Value, [(location, point.First.Value), (scale, point.Second.Value), (x, point.X.Value)])
            : point.Value;
    }

    private LikelihoodEvaluation DensityPoint(double observation, bool requiresLocation, bool requiresScale)
    {
        double t = Standardize(observation);
        double value = LogPdfValue(t, -XMath.Constants.LnPi - DistributionMath.Log(_scale));
        if (!requiresLocation && !requiresScale)
        {
            return new(value);
        }

        var gradient = new StudentTLogPdfGradient(1, _location, _scale);
        var (dLocation, dScale) = gradient.LocationScale(observation, t, requiresLocation, requiresScale);
        return new(value, dLocation, dScale, X: -dLocation);
    }

    // ∂ln P/∂x = g/γ、∂ln P/∂x₀ = -g/γ、∂ln P/∂γ = -t g/γ（g = ∂ln P/∂t）。
    // P が小さい側では P = A/π（A = atan2(1, |t|)）なので |g| = 1/((1 + t²)A)、大きい側では |g| = 1/(π(1 + t²)P)。
    private (double Location, double Scale, double X) LogTailDerivatives(double x, bool upper)
    {
        double t = Standardize(x);
        if (double.IsNaN(t))
        {
            return (double.NaN, double.NaN, double.NaN);
        }

        bool small = upper ? t >= 0 : t <= 0;
        double a = Math.Abs(t);
        double magnitude, scale;
        if (small)
        {
            if (double.IsInfinity(a))
            {
                // P ≈ γ/(π|x - x₀|) の極限。γ が小さく t だけがオーバーフローした場合も |x - x₀| から求める。
                magnitude = double.IsFinite(x) ? 0.5 / Math.Abs(0.5 * x - 0.5 * _location) : 0;
                scale = 1 / _scale;
            }
            else if (a > 1e150)
            {
                magnitude = DistributionMath.ScaledRatio([1], [a, _scale]);
                scale = 1 / _scale;
            }
            else
            {
                double h = (1 + a * a) * Math.Atan2(1, a);
                magnitude = DistributionMath.ScaledRatio([1], [h, _scale]);
                scale = DistributionMath.ScaledRatio([a], [h, _scale]);
            }
        }
        else if (double.IsInfinity(a))
        {
            if (!double.IsFinite(x))
            {
                return (0, 0, 0);
            }

            // 1 - P ≈ γ/(π|x - x₀|) の極限で、P ≈ 1 として |g|/γ = γ/(π(x - x₀)²)、∂ln P/∂γ = -1/(π|x - x₀|) とする。
            double half = Math.Abs(0.5 * x - 0.5 * _location);
            magnitude = DistributionMath.ScaledRatio([_scale], [4 * Math.PI, half, half]);
            scale = -DistributionMath.ScaledRatio([1], [2 * Math.PI, half]);
        }
        else
        {
            double probability = 1 - Math.Atan2(1, a) / Math.PI;
            if (a > 1e150)
            {
                magnitude = DistributionMath.ScaledRatio([1], [Math.PI, a, a, probability, _scale]);
                scale = -DistributionMath.ScaledRatio([1], [Math.PI, a, probability, _scale]);
            }
            else
            {
                double denominator = Math.PI * (1 + a * a) * probability;
                magnitude = DistributionMath.ScaledRatio([1], [denominator, _scale]);
                scale = -DistributionMath.ScaledRatio([a], [denominator, _scale]);
            }
        }

        double dx = upper ? -magnitude : magnitude;
        return (-dx, scale, dx);
    }

    /// <summary>
    /// Records the Cauchy log likelihood of independent observations as a single operation.
    /// <para>コーシー分布に従う独立な観測値の対数尤度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="location">The finite location <c>x₀</c>. / 有限の位置 <c>x₀</c>。</param>
    /// <param name="scale">The positive finite scale <c>γ</c>. / 正で有限の尺度 <c>γ</c>。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>The log likelihood node for the observations. / 観測全体の対数尤度を表すノード。</returns>
    /// <remarks>
    /// <para>Values are summed in input order. An empty vector gives zero for the value and gradient. The tape stores only the aggregated partial derivatives.</para>
    /// <para>対数密度を入力順に合計します。空のベクトルでは値と勾配がともに 0 です。テープには各パラメータの偏微分の合計だけを保存します。</para>
    /// </remarks>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが範囲外の場合。</exception>
    /// <exception cref="InvalidOperationException">An input node is stale, the input nodes belong to different tapes, or the tape has already run backward. / 失効したノードがある場合、ノードのテープが異なる場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPdf(ScalarNode location, ScalarNode scale, ReadOnlyVectorSpan<double> observations)
    {
        var distribution = new CauchyDistribution(location.Value, scale.Value, forDifferentiation: true);
        var gradient = new StudentTLogPdfGradient(1, distribution._location, distribution._scale);
        bool requiresLocation = location.RequiresGradient;
        bool requiresScale = scale.RequiresGradient;
        var locationSum = new ScaledDerivativeSum();
        var scaleSum = new ScaledDerivativeSum();
        double value = 0, constant = -XMath.Constants.LnPi - DistributionMath.Log(distribution._scale);
        for (int i = 0; i < observations.Length; i++)
        {
            double x = observations[i];
            double t = distribution.Standardize(x);
            value += LogPdfValue(t, constant);
            if (requiresLocation || requiresScale)
            {
                var (dLocation, dScale) = gradient.LocationScale(x, t, requiresLocation, requiresScale);
                locationSum.Add(dLocation);
                scaleSum.Add(dScale);
            }
        }

        return requiresLocation || requiresScale
            ? ScalarNode.Record(value, [(location, locationSum.Value), (scale, scaleSum.Value)])
            : value;
    }

    /// <summary>
    /// Records the Cauchy log cumulative probability and its derivatives with respect to the location, scale, and variate.
    /// <para>コーシー分布の対数累積確率と、位置・尺度・評価点に関する微分を記録します。</para>
    /// </summary>
    /// <param name="location">The finite location <c>x₀</c>. / 有限の位置 <c>x₀</c>。</param>
    /// <param name="scale">The positive finite scale <c>γ</c>. / 正で有限の尺度 <c>γ</c>。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log cumulative probability node. / 対数累積確率を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが範囲外の場合。</exception>
    /// <exception cref="InvalidOperationException">An input node is stale, the input nodes belong to different tapes, or the tape has already run backward. / 失効したノードがある場合、ノードのテープが異なる場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogCdf(ScalarNode location, ScalarNode scale, ScalarNode x) =>
        ScalarDistributionLogProbability.RecordTail(location, scale, default, x, LogProbability.LowerTail, EvaluateTailPoint);

    /// <summary>
    /// Records the Cauchy log survival probability and its derivatives with respect to the location, scale, and variate.
    /// <para>コーシー分布の対数生存確率と、位置・尺度・評価点に関する微分を記録します。</para>
    /// </summary>
    /// <param name="location">The finite location <c>x₀</c>. / 有限の位置 <c>x₀</c>。</param>
    /// <param name="scale">The positive finite scale <c>γ</c>. / 正で有限の尺度 <c>γ</c>。</param>
    /// <param name="x">The variate. / 評価点。</param>
    /// <returns>The log survival probability node. / 対数生存確率を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが範囲外の場合。</exception>
    /// <exception cref="InvalidOperationException">An input node is stale, the input nodes belong to different tapes, or the tape has already run backward. / 失効したノードがある場合、ノードのテープが異なる場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogSf(ScalarNode location, ScalarNode scale, ScalarNode x) =>
        ScalarDistributionLogProbability.RecordTail(location, scale, default, x, LogProbability.UpperTail, EvaluateTailPoint);

    /// <summary>
    /// Records the Cauchy log interval probability <c>ln(F(u) - F(l))</c> and its derivatives.
    /// <para>コーシー分布の区間確率の対数 <c>ln(F(u) - F(l))</c> とその微分を記録します。</para>
    /// </summary>
    /// <param name="location">The finite location <c>x₀</c>. / 有限の位置 <c>x₀</c>。</param>
    /// <param name="scale">The positive finite scale <c>γ</c>. / 正で有限の尺度 <c>γ</c>。</param>
    /// <param name="lowerLimit">The lower limit <c>l</c>. / 区間の下限 <c>l</c>。</param>
    /// <param name="upperLimit">The upper limit <c>u</c>. / 区間の上限 <c>u</c>。</param>
    /// <returns>The log interval probability node. / 区間確率の対数を表すノード。</returns>
    /// <remarks>
    /// <para>Returns <see cref="double.NaN"/> when <c>l &gt; u</c> or either limit is <see cref="double.NaN"/>, and <see cref="double.NegativeInfinity"/> with zero derivatives when <c>l = u</c>. Infinite limits are allowed.</para>
    /// <para><c>l &gt; u</c> またはいずれかの端点が <see cref="double.NaN"/> の場合は <see cref="double.NaN"/>、<c>l = u</c> の場合は微分が 0 の <see cref="double.NegativeInfinity"/> を返します。端点には無限大も指定できます。</para>
    /// </remarks>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが範囲外の場合。</exception>
    /// <exception cref="InvalidOperationException">An input node is stale, the input nodes belong to different tapes, or the tape has already run backward. / 失効したノードがある場合、ノードのテープが異なる場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogIntervalProbability(ScalarNode location, ScalarNode scale, ScalarNode lowerLimit, ScalarNode upperLimit) =>
        IntervalLogProbability.Record(location, scale, default, lowerLimit, upperLimit, EvaluateTailPoint);
}
