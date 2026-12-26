using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.Statistics.Distributions;

public readonly partial struct NegativeBinomialDistribution
{
    /// <summary>
    /// Records the sum of negative binomial log masses with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、負の二項分布の対数尤度の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="successes">Number of successes. / 成功回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <returns>The log likelihood in observation order (zero for empty observations). / 入力順に集計した対数尤度。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPmf(ScalarSetNode<double> successes, ScalarSetNode<double> probability,
        ReadOnlyVectorSpan<long> observations) =>
        PointwiseLogLikelihood.RecordSum(observations, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, successes, probability);

    /// <summary>
    /// Records the negative binomial log mass for each observation as a single operation.
    /// <para>負の二項分布の観測ごとの対数確率質量を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="successes">Number of successes. / 成功回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log masses in observation order. / 入力順に並べた観測ごとの対数確率質量。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogPmfPointwise(ScalarSetNode<double> successes, ScalarSetNode<double> probability,
        ReadOnlyVectorSpan<long> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordVector(observations, EvaluateLikelihoodPoint, ValidateSharedLikelihoodParameters, successes, probability, tape: tape);

    /// <summary>
    /// Records the sum of negative binomial log cumulative probabilities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、負の二項分布の対数累積確率の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="successes">Number of successes. / 成功回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <returns>The sum of log cumulative probabilities in observation order (zero for empty observations). / 入力順に集計した対数累積確率の合計。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogCdf(ScalarSetNode<double> successes, ScalarSetNode<double> probability,
        ReadOnlyVectorSpan<long> observations) =>
        PointwiseLogLikelihood.RecordTailSum(observations, LogProbability.LowerTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            successes, probability);

    /// <summary>
    /// Records the negative binomial log cumulative probability for each observation as a single operation.
    /// <para>負の二項分布の観測ごとの対数累積確率を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="successes">Number of successes. / 成功回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log cumulative probabilities in observation order. / 入力順に並べた観測ごとの対数累積確率。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> successes, ScalarSetNode<double> probability,
        ReadOnlyVectorSpan<long> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordTailVector(observations, LogProbability.LowerTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            successes, probability, tape: tape);

    /// <summary>
    /// Records the sum of negative binomial log survival probabilities with shared or per-observation parameters as a single operation.
    /// <para>共通または観測ごとのパラメータを用いて、負の二項分布の対数生存確率の合計を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="successes">Number of successes. / 成功回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <returns>The sum of log survival probabilities in observation order (zero for empty observations). / 入力順に集計した対数生存確率の合計。観測値が空の場合は 0。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogSf(ScalarSetNode<double> successes, ScalarSetNode<double> probability,
        ReadOnlyVectorSpan<long> observations) =>
        PointwiseLogLikelihood.RecordTailSum(observations, LogProbability.UpperTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            successes, probability);

    /// <summary>
    /// Records the negative binomial log survival probability for each observation as a single operation.
    /// <para>負の二項分布の観測ごとの対数生存確率を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="successes">Number of successes. / 成功回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <param name="tape">The tape, required when all parameters are scalar constants. / テープ。すべてのパラメータがスカラー定数の場合は必須です。</param>
    /// <returns>The log survival probabilities in observation order. / 入力順に並べた観測ごとの対数生存確率。</returns>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations, or no tape is available. / パラメータベクトルの長さが観測数と一致しない場合、またはテープが未指定の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A distribution parameter is outside its domain. / 分布パラメータが定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is invalid, the tapes differ, or backpropagation has completed for a differentiable input. / ノードが無効、テープが異なる、または微分対象のノードのテープが逆伝播済みの場合。</exception>
    public static VectorNode<double> LogSfPointwise(ScalarSetNode<double> successes, ScalarSetNode<double> probability,
        ReadOnlyVectorSpan<long> observations, Tape? tape = null) =>
        PointwiseLogLikelihood.RecordTailVector(observations, LogProbability.UpperTail, EvaluateTailPoint, ValidateSharedLikelihoodParameters,
            successes, probability, tape: tape);

    private static void ValidateSharedLikelihoodParameters(double? successes, double? probability, double? unusedThird) =>
        _ = new NegativeBinomialDistribution(successes ?? 1, probability ?? 1, forDifferentiation: true);

    private static LikelihoodEvaluation EvaluateLikelihoodPoint(long observation, double successes, double probability, double _, LikelihoodGradients gradients) =>
        new NegativeBinomialDistribution(successes, probability, forDifferentiation: true).MassPoint(observation,
            (gradients & LikelihoodGradients.First) != 0, (gradients & LikelihoodGradients.Second) != 0);

    private static LikelihoodEvaluation EvaluateTailPoint(long observation, double successes, double probability, double _, LikelihoodGradients gradients,
        LogProbability kind)
    {
        var distribution = new NegativeBinomialDistribution(successes, probability, forDifferentiation: true);
        bool upper = kind == LogProbability.UpperTail;
        double value = upper ? distribution.LogSf(observation) : distribution.LogCdf(observation);
        if (gradients == LikelihoodGradients.None)
        {
            return new(value);
        }

        var (dr, dp) = distribution.TailGradient(observation, value, upper, (gradients & LikelihoodGradients.First) != 0);
        return new(value, new(dr), new(dp));
    }

    /// <summary>
    /// Records the negative binomial log mass and its derivatives.
    /// <para>負の二項分布の対数質量とその微分を記録します。</para>
    /// </summary>
    /// <param name="successes">The success count in the distribution domain. / 分布の定義域内の成功回数。</param>
    /// <param name="probability">The success probability. / 成功確率。</param>
    /// <param name="k">The integer observation. / 整数の観測値。</param>
    /// <returns>The log mass node. / 対数質量を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPmf(ScalarNode successes, ScalarNode probability, long k)
    {
        var d = new NegativeBinomialDistribution(successes.Value, probability.Value, forDifferentiation: true);
        bool requiresShape = successes.RequiresGradient, requiresProbability = probability.RequiresGradient;
        var point = d.MassPoint(k, requiresShape, requiresProbability);
        return requiresShape || requiresProbability
            ? ScalarNode.Record(point.Value, [(successes, point.First.Value), (probability, point.Second.Value)])
            : point.Value;
    }

    private LikelihoodEvaluation MassPoint(long k, bool requiresShape, bool requiresProbability)
    {
        double value = LogPmf(k);
        double dr = k >= 0 && requiresShape ? ShapeDerivative(k, DistributionMath.Log(_p)) : 0;
        double dp = k >= 0 && requiresProbability ? ProbabilityDerivative(k) : 0;
        return new(value, new(dr), new(dp));
    }

    /// <summary>
    /// Records the negative binomial log cumulative probability and its derivatives.
    /// <para>負の二項分布の対数累積確率とその微分を記録します。</para>
    /// </summary>
    /// <param name="successes">The success count in the distribution domain. / 分布の定義域内の成功回数。</param>
    /// <param name="probability">The success probability. / 成功確率。</param>
    /// <param name="k">The integer observation. / 整数の観測値。</param>
    /// <returns>The log cumulative probability node. / 対数累積確率を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogCdf(ScalarNode successes, ScalarNode probability, long k) => RecordLogTail(successes, probability, k, upper: false);

    /// <summary>
    /// Records the negative binomial log survival probability and its derivatives.
    /// <para>負の二項分布の対数生存確率とその微分を記録します。</para>
    /// </summary>
    /// <param name="successes">The success count in the distribution domain. / 分布の定義域内の成功回数。</param>
    /// <param name="probability">The success probability. / 成功確率。</param>
    /// <param name="k">The integer observation. / 整数の観測値。</param>
    /// <returns>The log survival probability node. / 対数生存確率を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogSf(ScalarNode successes, ScalarNode probability, long k) => RecordLogTail(successes, probability, k, upper: true);

    private static ScalarNode RecordLogTail(ScalarNode successes, ScalarNode probability, long k, bool upper)
    {
        var distribution = new NegativeBinomialDistribution(successes.Value, probability.Value, forDifferentiation: true);
        double value = upper ? distribution.LogSf(k) : distribution.LogCdf(k);
        if (!successes.RequiresGradient && !probability.RequiresGradient)
        {
            return value;
        }

        var (dr, dp) = distribution.TailGradient(k, value, upper, successes.RequiresGradient);
        return ScalarNode.Record(value, [(successes, dr), (probability, dp)]);
    }

    /// <summary>
    /// Records the negative binomial log likelihood of independent observations as a single operation.
    /// <para>負の二項分布の対数尤度を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="successes">The success count in the distribution domain. / 分布の定義域内の成功回数。</param>
    /// <param name="probability">The success probability. / 成功確率。</param>
    /// <param name="observations">The observations, summed in input order. / 入力順に集計する観測値。</param>
    /// <returns>The log likelihood node. / 対数尤度を表すノード。</returns>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its distribution domain. / パラメータが分布の定義域外の場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode LogPmf(ScalarNode successes, ScalarNode probability, ReadOnlyVectorSpan<long> observations)
    {
        var d = new NegativeBinomialDistribution(successes.Value, probability.Value, forDifferentiation: true);
        bool differentiateShape = successes.RequiresGradient, differentiateProbability = probability.RequiresGradient;
        double logP = differentiateShape ? DistributionMath.Log(d._p) : 0;
        // 小さい観測値の出現回数を数え、同じ形状微分を繰り返し計算しない。
        Span<int> counts = differentiateShape ? stackalloc int[64] : [];
        counts.Clear();
        double value = 0;
        var shapeSum = new ScaledDerivativeSum();
        var probabilitySum = new ScaledDerivativeSum();
        for (int i = 0; i < observations.Length; i++)
        {
            long k = observations[i];
            value += d.LogPmf(k);
            if (k < 0)
            {
                continue;
            }

            if (differentiateShape)
            {
                if (k < counts.Length)
                {
                    counts[(int)k]++;
                }
                else
                {
                    shapeSum.Add(new(d.ShapeDerivative(k, logP)));
                }
            }

            if (differentiateProbability)
            {
                probabilitySum.Add(new(d.ProbabilityDerivative(k)));
            }
        }

        for (int k = 0; k < counts.Length; k++)
        {
            int count = counts[k];
            if (count == 0)
            {
                continue;
            }

            double derivative = d.ShapeDerivative(k, logP);
            double contribution = derivative * count;
            shapeSum.Add(double.IsInfinity(contribution) && double.IsFinite(derivative)
                ? new(Math.ScaleB(derivative, -32) * count, 32) : new(contribution));
        }

        return differentiateShape || differentiateProbability
            ? ScalarNode.Record(value, [(successes, shapeSum.Value), (probability, probabilitySum.Value)]) : value;
    }

    private double ShapeDerivative(long k, double logP) =>
        logP - (k == 0 ? 0 : XMath.Special.LogBetaDerivative(_r, k));

    private double ProbabilityDerivative(long k) =>
        k == 0 ? _r / _p : _q == 0 ? double.NegativeInfinity : Math.FusedMultiplyAdd(-k, _p, _r * _q) / _p / _q;

    // CDF(k) = I_p(r, k + 1) なので、∂ln CDF/∂r は不完全ベータ関数の第 1 形状パラメータに関する微分になる。
    private (double Shape, double Probability) TailGradient(long k, double value, bool upper, bool requiresShape)
    {
        if (k < 0)
        {
            return default;
        }

        double r = _r, p = _p, q = _q;
        if (q == 0)
        {
            double limit = upper && requiresShape ? XMath.Special.LogRegularizedIncompleteBetaShapeDerivatives(r, k + 1.0, 1, upper: true).A : 0;
            return (limit, upper ? double.NegativeInfinity : k == 0 ? r : 0);
        }

        var (mantissa, exponent) = p <= 0.5 ? XMath.Special.ScaledBetaTailPrefixRatio(r, k + 1.0, p, 0, value, upper)
            : XMath.Special.ScaledBetaTailPrefixRatio(k + 1.0, r, q, 0, value, !upper);
        double dp = (upper ? -1 : 1) * DistributionMath.ScaledRatio([], [p, q], mantissa, exponent);
        if (!requiresShape)
        {
            return (0, dp);
        }

        double dr = p <= 0.5 ? XMath.Special.LogRegularizedIncompleteBetaShapeDerivatives(r, k + 1.0, p, upper).A
            : XMath.Special.LogRegularizedIncompleteBetaShapeDerivatives(k + 1.0, r, q, !upper).B;
        return (dr, dp);
    }
}
