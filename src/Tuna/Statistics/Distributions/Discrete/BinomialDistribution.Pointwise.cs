using System.Runtime.CompilerServices;
using Tuna.LinearAlgebra;

namespace Tuna.Statistics.Distributions;

public readonly partial struct BinomialDistribution : IPointwiseDistribution<long>
{
    /// <summary>
    /// Evaluates the log probability mass at each point and writes the results to the destination.
    /// <para>各評価点で確率質量関数の自然対数を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="k">The integer evaluation points. / 整数の評価点のベクトル。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="k"/>. / 結果の書き込み先。<paramref name="k"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogPmf(long)"/> at the corresponding point. <paramref name="destination"/> must not overlap <paramref name="k"/>.</para>
    /// <para>各要素は対応する評価点での <see cref="LogPmf(long)"/> と一致します。<paramref name="destination"/> は <paramref name="k"/> と重なってはいけません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The lengths differ, or <paramref name="destination"/> overlaps <paramref name="k"/>. / 長さが一致しない場合、または <paramref name="destination"/> が <paramref name="k"/> と重なる場合。</exception>
    public void LogPmf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate(k, destination, new MassOperator<BinomialDistribution>(this));

    /// <summary>
    /// Evaluates the log probability mass at each point.
    /// <para>各評価点で確率質量関数の自然対数を評価します。</para>
    /// </summary>
    /// <param name="k">The integer evaluation points. / 整数の評価点のベクトル。</param>
    /// <returns>A new vector of log probability masses in input order, each equal to <see cref="LogPmf(long)"/>. / 入力順に並べた対数確率質量を格納した新しいベクトル。各要素は <see cref="LogPmf(long)"/> と一致します。</returns>
    public Vector<double> LogPmf(ReadOnlyVectorSpan<long> k) =>
        PointwiseEvaluation.Evaluate(k, new MassOperator<BinomialDistribution>(this));

    /// <summary>
    /// Evaluates the log cumulative probability at each point and writes the results to the destination.
    /// <para>各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="k">The integer evaluation points. / 整数の評価点のベクトル。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="k"/>. / 結果の書き込み先。<paramref name="k"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogCdf(long)"/> at the corresponding point. <paramref name="destination"/> must not overlap <paramref name="k"/>.</para>
    /// <para>各要素は対応する評価点での <see cref="LogCdf(long)"/> と一致します。<paramref name="destination"/> は <paramref name="k"/> と重なってはいけません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The lengths differ, or <paramref name="destination"/> overlaps <paramref name="k"/>. / 長さが一致しない場合、または <paramref name="destination"/> が <paramref name="k"/> と重なる場合。</exception>
    public void LogCdf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate(k, destination, new LowerTailOperator<BinomialDistribution, long>(this));

    /// <summary>
    /// Evaluates the log cumulative probability at each point.
    /// <para>各評価点で累積分布関数の自然対数を評価します。</para>
    /// </summary>
    /// <param name="k">The integer evaluation points. / 整数の評価点のベクトル。</param>
    /// <returns>A new vector of log cumulative probabilities in input order, each equal to <see cref="LogCdf(long)"/>. / 入力順に並べた対数累積確率を格納した新しいベクトル。各要素は <see cref="LogCdf(long)"/> と一致します。</returns>
    public Vector<double> LogCdf(ReadOnlyVectorSpan<long> k) =>
        PointwiseEvaluation.Evaluate(k, new LowerTailOperator<BinomialDistribution, long>(this));

    /// <summary>
    /// Evaluates the log survival probability at each point and writes the results to the destination.
    /// <para>各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="k">The integer evaluation points. / 整数の評価点のベクトル。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="k"/>. / 結果の書き込み先。<paramref name="k"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogSf(long)"/> at the corresponding point. <paramref name="destination"/> must not overlap <paramref name="k"/>.</para>
    /// <para>各要素は対応する評価点での <see cref="LogSf(long)"/> と一致します。<paramref name="destination"/> は <paramref name="k"/> と重なってはいけません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The lengths differ, or <paramref name="destination"/> overlaps <paramref name="k"/>. / 長さが一致しない場合、または <paramref name="destination"/> が <paramref name="k"/> と重なる場合。</exception>
    public void LogSf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate(k, destination, new UpperTailOperator<BinomialDistribution, long>(this));

    /// <summary>
    /// Evaluates the log survival probability at each point.
    /// <para>各評価点で生存関数の自然対数を評価します。</para>
    /// </summary>
    /// <param name="k">The integer evaluation points. / 整数の評価点のベクトル。</param>
    /// <returns>A new vector of log survival probabilities in input order, each equal to <see cref="LogSf(long)"/>. / 入力順に並べた対数生存確率を格納した新しいベクトル。各要素は <see cref="LogSf(long)"/> と一致します。</returns>
    public Vector<double> LogSf(ReadOnlyVectorSpan<long> k) =>
        PointwiseEvaluation.Evaluate(k, new UpperTailOperator<BinomialDistribution, long>(this));

    /// <summary>
    /// Evaluates the binomial log probability mass for each observation with shared or per-observation parameters.
    /// <para>共通または観測ごとのパラメータを用いて、二項分布の観測ごとの対数確率質量を評価します。</para>
    /// </summary>
    /// <param name="trials">Number of trials. / 試行回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <returns>A new vector of log probability masses in observation order. / 入力順に並べた観測ごとの対数確率質量を格納した新しいベクトル。</returns>
    /// <remarks>
    /// <para>Each element equals <see cref="LogPmf(long)"/> of the distribution with the parameters of that observation. Unlike the overloads that take nodes, this method records no gradient.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogPmf(long)"/> と一致します。ノードを受け取るオーバーロードと異なり、勾配を記録しません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">A trial count is outside <c>[0, MaxTrials]</c>. / 試行回数が <c>[0, MaxTrials]</c> の範囲外の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A probability parameter is outside <c>[0, 1]</c>. / 成功確率が <c>[0, 1]</c> の範囲外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static Vector<double> LogPmfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations) =>
        PointwiseEvaluation.Evaluate<BinomialDistribution, PointwiseFamily, long, long, double, double>(
            LogProbability.Density, trials, probability, default, observations, nameof(trials), nameof(probability));

    /// <summary>
    /// Evaluates the binomial log probability mass for each observation with shared or per-observation parameters and writes the results to the destination.
    /// <para>共通または観測ごとのパラメータを用いて、二項分布の観測ごとの対数確率質量を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="trials">Number of trials. / 試行回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="observations"/>. / 結果の書き込み先。<paramref name="observations"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogPmf(long)"/> of the distribution with the parameters of that observation. All parameters are validated before any element is written. <paramref name="destination"/> may identically alias a parameter vector of type <see cref="double"/> (in-place); any other overlap with an input throws.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogPmf(long)"/> と一致します。書き込みの前にすべてのパラメータを検証します。<paramref name="destination"/> は <see cref="double"/> 型のパラメータベクトルと完全に同一の領域（インプレース）を指定できます。それ以外の形で入力と重なる場合は例外となります。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter or <paramref name="destination"/> has a different length from the observations, or <paramref name="destination"/> overlaps an input other than as an exact alias of <paramref name="probability"/>. / パラメータベクトルまたは <paramref name="destination"/> の長さが観測数と一致しない場合、または <paramref name="destination"/> が <paramref name="probability"/> との完全一致以外の形で入力と重なる場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">A trial count is outside <c>[0, MaxTrials]</c>. / 試行回数が <c>[0, MaxTrials]</c> の範囲外の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A probability parameter is outside <c>[0, 1]</c>. / 成功確率が <c>[0, 1]</c> の範囲外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static void LogPmfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate<BinomialDistribution, PointwiseFamily, long, long, double, double>(
            LogProbability.Density, trials, probability, default, observations, destination, nameof(trials), nameof(probability));

    /// <summary>
    /// Evaluates the binomial log cumulative probability for each observation with shared or per-observation parameters.
    /// <para>共通または観測ごとのパラメータを用いて、二項分布の観測ごとの対数累積確率を評価します。</para>
    /// </summary>
    /// <param name="trials">Number of trials. / 試行回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <returns>A new vector of log cumulative probabilities in observation order. / 入力順に並べた観測ごとの対数累積確率を格納した新しいベクトル。</returns>
    /// <remarks>
    /// <para>Each element equals <see cref="LogCdf(long)"/> of the distribution with the parameters of that observation. Unlike the overloads that take nodes, this method records no gradient.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogCdf(long)"/> と一致します。ノードを受け取るオーバーロードと異なり、勾配を記録しません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">A trial count is outside <c>[0, MaxTrials]</c>. / 試行回数が <c>[0, MaxTrials]</c> の範囲外の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A probability parameter is outside <c>[0, 1]</c>. / 成功確率が <c>[0, 1]</c> の範囲外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static Vector<double> LogCdfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations) =>
        PointwiseEvaluation.Evaluate<BinomialDistribution, PointwiseFamily, long, long, double, double>(
            LogProbability.LowerTail, trials, probability, default, observations, nameof(trials), nameof(probability));

    /// <summary>
    /// Evaluates the binomial log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination.
    /// <para>共通または観測ごとのパラメータを用いて、二項分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="trials">Number of trials. / 試行回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="observations"/>. / 結果の書き込み先。<paramref name="observations"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogCdf(long)"/> of the distribution with the parameters of that observation. All parameters are validated before any element is written. <paramref name="destination"/> may identically alias a parameter vector of type <see cref="double"/> (in-place); any other overlap with an input throws.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogCdf(long)"/> と一致します。書き込みの前にすべてのパラメータを検証します。<paramref name="destination"/> は <see cref="double"/> 型のパラメータベクトルと完全に同一の領域（インプレース）を指定できます。それ以外の形で入力と重なる場合は例外となります。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter or <paramref name="destination"/> has a different length from the observations, or <paramref name="destination"/> overlaps an input other than as an exact alias of <paramref name="probability"/>. / パラメータベクトルまたは <paramref name="destination"/> の長さが観測数と一致しない場合、または <paramref name="destination"/> が <paramref name="probability"/> との完全一致以外の形で入力と重なる場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">A trial count is outside <c>[0, MaxTrials]</c>. / 試行回数が <c>[0, MaxTrials]</c> の範囲外の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A probability parameter is outside <c>[0, 1]</c>. / 成功確率が <c>[0, 1]</c> の範囲外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static void LogCdfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate<BinomialDistribution, PointwiseFamily, long, long, double, double>(
            LogProbability.LowerTail, trials, probability, default, observations, destination, nameof(trials), nameof(probability));

    /// <summary>
    /// Evaluates the binomial log survival probability for each observation with shared or per-observation parameters.
    /// <para>共通または観測ごとのパラメータを用いて、二項分布の観測ごとの対数生存確率を評価します。</para>
    /// </summary>
    /// <param name="trials">Number of trials. / 試行回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <returns>A new vector of log survival probabilities in observation order. / 入力順に並べた観測ごとの対数生存確率を格納した新しいベクトル。</returns>
    /// <remarks>
    /// <para>Each element equals <see cref="LogSf(long)"/> of the distribution with the parameters of that observation. Unlike the overloads that take nodes, this method records no gradient.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogSf(long)"/> と一致します。ノードを受け取るオーバーロードと異なり、勾配を記録しません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">A trial count is outside <c>[0, MaxTrials]</c>. / 試行回数が <c>[0, MaxTrials]</c> の範囲外の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A probability parameter is outside <c>[0, 1]</c>. / 成功確率が <c>[0, 1]</c> の範囲外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static Vector<double> LogSfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations) =>
        PointwiseEvaluation.Evaluate<BinomialDistribution, PointwiseFamily, long, long, double, double>(
            LogProbability.UpperTail, trials, probability, default, observations, nameof(trials), nameof(probability));

    /// <summary>
    /// Evaluates the binomial log survival probability for each observation with shared or per-observation parameters and writes the results to the destination.
    /// <para>共通または観測ごとのパラメータを用いて、二項分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="trials">Number of trials. / 試行回数。</param>
    /// <param name="probability">Success probability. / 成功確率。</param>
    /// <param name="observations">The integer observations. / 整数の観測値。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="observations"/>. / 結果の書き込み先。<paramref name="observations"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogSf(long)"/> of the distribution with the parameters of that observation. All parameters are validated before any element is written. <paramref name="destination"/> may identically alias a parameter vector of type <see cref="double"/> (in-place); any other overlap with an input throws.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogSf(long)"/> と一致します。書き込みの前にすべてのパラメータを検証します。<paramref name="destination"/> は <see cref="double"/> 型のパラメータベクトルと完全に同一の領域（インプレース）を指定できます。それ以外の形で入力と重なる場合は例外となります。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter or <paramref name="destination"/> has a different length from the observations, or <paramref name="destination"/> overlaps an input other than as an exact alias of <paramref name="probability"/>. / パラメータベクトルまたは <paramref name="destination"/> の長さが観測数と一致しない場合、または <paramref name="destination"/> が <paramref name="probability"/> との完全一致以外の形で入力と重なる場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">A trial count is outside <c>[0, MaxTrials]</c>. / 試行回数が <c>[0, MaxTrials]</c> の範囲外の場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A probability parameter is outside <c>[0, 1]</c>. / 成功確率が <c>[0, 1]</c> の範囲外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static void LogSfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate<BinomialDistribution, PointwiseFamily, long, long, double, double>(
            LogProbability.UpperTail, trials, probability, default, observations, destination, nameof(trials), nameof(probability));

    double IPointwiseDistribution<long>.Evaluate(LogProbability kind, long x) => kind switch
    {
        LogProbability.Density => LogPmf(x),
        LogProbability.LowerTail => LogCdf(x),
        _ => LogSf(x),
    };

    void IPointwiseDistribution<long>.Evaluate(LogProbability kind, ReadOnlyVectorSpan<long> x, VectorSpan<double> destination)
    {
        switch (kind)
        {
            case LogProbability.Density:
                LogPmf(x, destination);
                break;
            case LogProbability.LowerTail:
                LogCdf(x, destination);
                break;
            default:
                LogSf(x, destination);
                break;
        }
    }

    private readonly struct PointwiseFamily : IDistributionFamily<BinomialDistribution, long, double, double>
    {
        public static BinomialDistribution Create(long trials, double probability, double unusedThird) => new(trials, probability);

        public static void ValidateShared(long? trials, double? probability, double? unusedThird) =>
            _ = new BinomialDistribution(trials ?? 0, probability ?? 0.5);
    }
}
