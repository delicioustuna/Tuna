using System.Runtime.CompilerServices;
using Tuna.LinearAlgebra;

namespace Tuna.Statistics.Distributions;

public sealed partial class CategoricalDistribution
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
        PointwiseEvaluation.Evaluate(k, destination, new MassOperator<CategoricalDistribution>(this));

    /// <summary>
    /// Evaluates the log probability mass at each point.
    /// <para>各評価点で確率質量関数の自然対数を評価します。</para>
    /// </summary>
    /// <param name="k">The integer evaluation points. / 整数の評価点のベクトル。</param>
    /// <returns>A new vector of log probability masses in input order, each equal to <see cref="LogPmf(long)"/>. / 入力順に並べた対数確率質量を格納した新しいベクトル。各要素は <see cref="LogPmf(long)"/> と一致します。</returns>
    public Vector<double> LogPmf(ReadOnlyVectorSpan<long> k) =>
        PointwiseEvaluation.Evaluate(k, new MassOperator<CategoricalDistribution>(this));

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
        PointwiseEvaluation.Evaluate(k, destination, new LowerTailOperator<CategoricalDistribution, long>(this));

    /// <summary>
    /// Evaluates the log cumulative probability at each point.
    /// <para>各評価点で累積分布関数の自然対数を評価します。</para>
    /// </summary>
    /// <param name="k">The integer evaluation points. / 整数の評価点のベクトル。</param>
    /// <returns>A new vector of log cumulative probabilities in input order, each equal to <see cref="LogCdf(long)"/>. / 入力順に並べた対数累積確率を格納した新しいベクトル。各要素は <see cref="LogCdf(long)"/> と一致します。</returns>
    public Vector<double> LogCdf(ReadOnlyVectorSpan<long> k) =>
        PointwiseEvaluation.Evaluate(k, new LowerTailOperator<CategoricalDistribution, long>(this));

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
        PointwiseEvaluation.Evaluate(k, destination, new UpperTailOperator<CategoricalDistribution, long>(this));

    /// <summary>
    /// Evaluates the log survival probability at each point.
    /// <para>各評価点で生存関数の自然対数を評価します。</para>
    /// </summary>
    /// <param name="k">The integer evaluation points. / 整数の評価点のベクトル。</param>
    /// <returns>A new vector of log survival probabilities in input order, each equal to <see cref="LogSf(long)"/>. / 入力順に並べた対数生存確率を格納した新しいベクトル。各要素は <see cref="LogSf(long)"/> と一致します。</returns>
    public Vector<double> LogSf(ReadOnlyVectorSpan<long> k) =>
        PointwiseEvaluation.Evaluate(k, new UpperTailOperator<CategoricalDistribution, long>(this));

    /// <summary>
    /// Evaluates the categorical log probability mass for each observation with per-observation weights.
    /// <para>観測ごとのカテゴリ重みを用いて、カテゴリカル分布の観測ごとの対数確率質量を評価します。</para>
    /// </summary>
    /// <param name="weights">A matrix with one column of non-negative finite weights per observation. / 観測ごとの非負かつ有限の重みを列に並べた行列。</param>
    /// <param name="observations">The observed category indices. / 観測されたカテゴリのインデックス。</param>
    /// <returns>A new vector of log probability masses in observation order. / 入力順に並べた観測ごとの対数確率質量を格納した新しいベクトル。</returns>
    /// <remarks>
    /// <para>Each element equals <see cref="LogPmf(long)"/> of the distribution constructed from the corresponding column. For weights shared by all observations, use <see cref="LogPmf(ReadOnlyVectorSpan{long})"/> on an instance. Unlike the overloads that take nodes, this method records no gradient.</para>
    /// <para>各要素は、対応する列の重みから構築した分布の <see cref="LogPmf(long)"/> と一致します。全観測で共通の重みにはインスタンスの <see cref="LogPmf(ReadOnlyVectorSpan{long})"/> を使います。ノードを受け取るオーバーロードと異なり、勾配を記録しません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The column count differs from the observation count, or observations are supplied with no category rows. / 列数が観測数と一致しない場合、または観測値があるのにカテゴリの行がない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A weight is negative or non-finite, or the sum of a weight column is zero or non-finite. / 負または非有限の重みがある場合、または列ごとの重みの総和が 0 または非有限の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static Vector<double> LogPmfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations) =>
        EvaluateColumns(weights, observations, LogProbability.Density);

    /// <summary>
    /// Evaluates the categorical log probability mass for each observation with per-observation weights and writes the results to the destination.
    /// <para>観測ごとのカテゴリ重みを用いてカテゴリカル分布の観測ごとの対数確率質量を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="weights">A matrix with one column of non-negative finite weights per observation. / 観測ごとの非負かつ有限の重みを列に並べた行列。</param>
    /// <param name="observations">The observed category indices. / 観測されたカテゴリのインデックス。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="observations"/>. / 結果の書き込み先。<paramref name="observations"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogPmf(long)"/> of the distribution constructed from the corresponding column. For weights shared by all observations, use <see cref="LogPmf(ReadOnlyVectorSpan{long}, VectorSpan{double})"/> on an instance. All weights are validated before any element is written. <paramref name="destination"/> must not overlap an input.</para>
    /// <para>各要素は、対応する列の重みから構築した分布の <see cref="LogPmf(long)"/> と一致します。全観測で共通の重みにはインスタンスの <see cref="LogPmf(ReadOnlyVectorSpan{long}, VectorSpan{double})"/> を使います。書き込みの前にすべての重みを検証します。<paramref name="destination"/> は入力と重なってはいけません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The column count or the length of <paramref name="destination"/> differs from the observation count, observations are supplied with no category rows, or <paramref name="destination"/> overlaps an input. / 列数または <paramref name="destination"/> の長さが観測数と一致しない場合、観測値があるのにカテゴリの行がない場合、または <paramref name="destination"/> が入力と重なる場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A weight is negative or non-finite, or the sum of a weight column is zero or non-finite. / 負または非有限の重みがある場合、または列ごとの重みの総和が 0 または非有限の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static void LogPmfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination) =>
        EvaluateColumns(weights, observations, destination, LogProbability.Density);

    /// <summary>
    /// Evaluates the categorical log cumulative probability for each observation with per-observation weights.
    /// <para>観測ごとのカテゴリ重みを用いて、カテゴリカル分布の観測ごとの対数累積確率を評価します。</para>
    /// </summary>
    /// <param name="weights">A matrix with one column of non-negative finite weights per observation. / 観測ごとの非負かつ有限の重みを列に並べた行列。</param>
    /// <param name="observations">The observed category indices. / 観測されたカテゴリのインデックス。</param>
    /// <returns>A new vector of log cumulative probabilities in observation order. / 入力順に並べた観測ごとの対数累積確率を格納した新しいベクトル。</returns>
    /// <remarks>
    /// <para>Each element equals <see cref="LogCdf(long)"/> of the distribution constructed from the corresponding column. For weights shared by all observations, use <see cref="LogCdf(ReadOnlyVectorSpan{long})"/> on an instance. Unlike the overloads that take nodes, this method records no gradient.</para>
    /// <para>各要素は、対応する列の重みから構築した分布の <see cref="LogCdf(long)"/> と一致します。全観測で共通の重みにはインスタンスの <see cref="LogCdf(ReadOnlyVectorSpan{long})"/> を使います。ノードを受け取るオーバーロードと異なり、勾配を記録しません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The column count differs from the observation count, or observations are supplied with no category rows. / 列数が観測数と一致しない場合、または観測値があるのにカテゴリの行がない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A weight is negative or non-finite, or the sum of a weight column is zero or non-finite. / 負または非有限の重みがある場合、または列ごとの重みの総和が 0 または非有限の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static Vector<double> LogCdfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations) =>
        EvaluateColumns(weights, observations, LogProbability.LowerTail);

    /// <summary>
    /// Evaluates the categorical log cumulative probability for each observation with per-observation weights and writes the results to the destination.
    /// <para>観測ごとのカテゴリ重みを用いてカテゴリカル分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="weights">A matrix with one column of non-negative finite weights per observation. / 観測ごとの非負かつ有限の重みを列に並べた行列。</param>
    /// <param name="observations">The observed category indices. / 観測されたカテゴリのインデックス。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="observations"/>. / 結果の書き込み先。<paramref name="observations"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogCdf(long)"/> of the distribution constructed from the corresponding column. For weights shared by all observations, use <see cref="LogCdf(ReadOnlyVectorSpan{long}, VectorSpan{double})"/> on an instance. All weights are validated before any element is written. <paramref name="destination"/> must not overlap an input.</para>
    /// <para>各要素は、対応する列の重みから構築した分布の <see cref="LogCdf(long)"/> と一致します。全観測で共通の重みにはインスタンスの <see cref="LogCdf(ReadOnlyVectorSpan{long}, VectorSpan{double})"/> を使います。書き込みの前にすべての重みを検証します。<paramref name="destination"/> は入力と重なってはいけません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The column count or the length of <paramref name="destination"/> differs from the observation count, observations are supplied with no category rows, or <paramref name="destination"/> overlaps an input. / 列数または <paramref name="destination"/> の長さが観測数と一致しない場合、観測値があるのにカテゴリの行がない場合、または <paramref name="destination"/> が入力と重なる場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A weight is negative or non-finite, or the sum of a weight column is zero or non-finite. / 負または非有限の重みがある場合、または列ごとの重みの総和が 0 または非有限の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static void LogCdfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination) =>
        EvaluateColumns(weights, observations, destination, LogProbability.LowerTail);

    /// <summary>
    /// Evaluates the categorical log survival probability for each observation with per-observation weights.
    /// <para>観測ごとのカテゴリ重みを用いて、カテゴリカル分布の観測ごとの対数生存確率を評価します。</para>
    /// </summary>
    /// <param name="weights">A matrix with one column of non-negative finite weights per observation. / 観測ごとの非負かつ有限の重みを列に並べた行列。</param>
    /// <param name="observations">The observed category indices. / 観測されたカテゴリのインデックス。</param>
    /// <returns>A new vector of log survival probabilities in observation order. / 入力順に並べた観測ごとの対数生存確率を格納した新しいベクトル。</returns>
    /// <remarks>
    /// <para>Each element equals <see cref="LogSf(long)"/> of the distribution constructed from the corresponding column. For weights shared by all observations, use <see cref="LogSf(ReadOnlyVectorSpan{long})"/> on an instance. Unlike the overloads that take nodes, this method records no gradient.</para>
    /// <para>各要素は、対応する列の重みから構築した分布の <see cref="LogSf(long)"/> と一致します。全観測で共通の重みにはインスタンスの <see cref="LogSf(ReadOnlyVectorSpan{long})"/> を使います。ノードを受け取るオーバーロードと異なり、勾配を記録しません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The column count differs from the observation count, or observations are supplied with no category rows. / 列数が観測数と一致しない場合、または観測値があるのにカテゴリの行がない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A weight is negative or non-finite, or the sum of a weight column is zero or non-finite. / 負または非有限の重みがある場合、または列ごとの重みの総和が 0 または非有限の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static Vector<double> LogSfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations) =>
        EvaluateColumns(weights, observations, LogProbability.UpperTail);

    /// <summary>
    /// Evaluates the categorical log survival probability for each observation with per-observation weights and writes the results to the destination.
    /// <para>観測ごとのカテゴリ重みを用いてカテゴリカル分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="weights">A matrix with one column of non-negative finite weights per observation. / 観測ごとの非負かつ有限の重みを列に並べた行列。</param>
    /// <param name="observations">The observed category indices. / 観測されたカテゴリのインデックス。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="observations"/>. / 結果の書き込み先。<paramref name="observations"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogSf(long)"/> of the distribution constructed from the corresponding column. For weights shared by all observations, use <see cref="LogSf(ReadOnlyVectorSpan{long}, VectorSpan{double})"/> on an instance. All weights are validated before any element is written. <paramref name="destination"/> must not overlap an input.</para>
    /// <para>各要素は、対応する列の重みから構築した分布の <see cref="LogSf(long)"/> と一致します。全観測で共通の重みにはインスタンスの <see cref="LogSf(ReadOnlyVectorSpan{long}, VectorSpan{double})"/> を使います。書き込みの前にすべての重みを検証します。<paramref name="destination"/> は入力と重なってはいけません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The column count or the length of <paramref name="destination"/> differs from the observation count, observations are supplied with no category rows, or <paramref name="destination"/> overlaps an input. / 列数または <paramref name="destination"/> の長さが観測数と一致しない場合、観測値があるのにカテゴリの行がない場合、または <paramref name="destination"/> が入力と重なる場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A weight is negative or non-finite, or the sum of a weight column is zero or non-finite. / 負または非有限の重みがある場合、または列ごとの重みの総和が 0 または非有限の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static void LogSfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination) =>
        EvaluateColumns(weights, observations, destination, LogProbability.UpperTail);

    private static void EvaluateColumns(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination,
        LogProbability kind)
    {
        RequireColumns(weights, observations.Length);
        PointwiseEvaluation.RequireDestination(destination, observations.Length, "the evaluation points");
        PointwiseEvaluation.RequireElementwiseAlias(observations, destination);
        var output = destination.AsMatrix().AsReadOnly();
        if (StridedLayout.Overlaps(
            in weights.Reference, weights.Rows, weights.Columns, weights.RowStride, weights.ColumnStride,
            in output.Reference, output.Rows, output.Columns, output.RowStride, output.ColumnStride, out _))
        {
            throw new ArgumentException("The destination must not overlap the inputs.", nameof(destination));
        }

        ValidateColumns(weights);
        FillColumns(weights, observations, destination, kind);
    }

    // 結果を割り当てる前に、列数とすべての重みを検証する。
    private static Vector<double> EvaluateColumns(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations, LogProbability kind)
    {
        RequireColumns(weights, observations.Length);
        ValidateColumns(weights);
        var result = Vector<double>.Uninitialized(observations.Length);
        FillColumns(weights, observations, result, kind);
        return result;
    }

    private static void RequireColumns(ReadOnlyMatrixSpan<double> weights, int length)
    {
        if (weights.Columns != length)
        {
            throw new ArgumentException("The matrix column count must match the number of points.", nameof(weights));
        }

        if (length != 0 && weights.Rows == 0)
        {
            throw new ArgumentException("At least one category is required when observations are supplied.", nameof(weights));
        }
    }

    private static void ValidateColumns(ReadOnlyMatrixSpan<double> weights)
    {
        for (int i = 0; i < weights.Columns; i++)
        {
            _ = Total(weights.Column(i));
        }
    }

    private static void FillColumns(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination,
        LogProbability kind)
    {
        for (int i = 0; i < observations.Length; i++)
        {
            var column = weights.Column(i);
            destination[i] = ColumnValue(column, Total(column), observations[i], kind);
        }
    }

    private static double Total(ReadOnlyVectorSpan<double> weights)
    {
        double total = 0;
        for (int i = 0; i < weights.Length; i++)
        {
            double weight = weights[i];
            if (!(weight >= 0 && weight < double.PositiveInfinity))
            {
                throw new DistributionParameterOutOfRangeException(nameof(weights), weight, "Each weight must be non-negative and finite.");
            }

            total += weight;
        }

        if (!(total > 0 && total < double.PositiveInfinity))
        {
            throw new DistributionParameterOutOfRangeException(nameof(weights), total, "The total weight must be positive and finite.");
        }

        return total;
    }

    // 構築時の前計算（確率、対数確率、補償付きの累積和）と同じ順序で演算し、インスタンスの単点評価と同じ値を返す。
    private static double ColumnValue(ReadOnlyVectorSpan<double> weights, double total, long k, LogProbability kind)
    {
        int n = weights.Length;
        if (kind == LogProbability.Density)
        {
            return k >= 0 && k < n ? LogMass(weights, total, (int)k) : double.NegativeInfinity;
        }

        double lower = k < 0 ? 0 : k >= n - 1 ? 1 : LowerSum(weights, total, (int)k);
        double upper = k < 0 ? 1 : k >= n - 1 ? 0 : UpperSum(weights, total, (int)k);
        double p = kind == LogProbability.LowerTail ? lower : upper;
        double q = kind == LogProbability.LowerTail ? upper : lower;
        return p <= 0.5 ? DistributionMath.Log(p) : DistributionMath.Log1p(-q);
    }

    private static double LogMass(ReadOnlyVectorSpan<double> weights, double total, int k)
    {
        double probability = weights[k] / total;
        if (probability <= 0.5)
        {
            return DistributionMath.Log(probability);
        }

        double sum = 0, compensation = 0;
        for (int j = 0; j < weights.Length; j++)
        {
            if (j != k)
            {
                Accumulate(ref sum, ref compensation, weights[j] / total);
            }
        }

        return DistributionMath.Log1p(-(sum + compensation));
    }

    private static double LowerSum(ReadOnlyVectorSpan<double> weights, double total, int k)
    {
        double sum = 0, compensation = 0;
        for (int j = 0; j <= k; j++)
        {
            Accumulate(ref sum, ref compensation, weights[j] / total);
        }

        return Math.Min(1, sum + compensation);
    }

    private static double UpperSum(ReadOnlyVectorSpan<double> weights, double total, int k)
    {
        double sum = 0, compensation = 0;
        for (int j = weights.Length - 1; j > k; j--)
        {
            Accumulate(ref sum, ref compensation, weights[j] / total);
        }

        return Math.Min(1, sum + compensation);
    }
}
