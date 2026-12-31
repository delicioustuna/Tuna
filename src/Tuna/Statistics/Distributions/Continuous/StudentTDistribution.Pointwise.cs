using System.Runtime.CompilerServices;
using Tuna.LinearAlgebra;

namespace Tuna.Statistics.Distributions;

public readonly partial struct StudentTDistribution : IPointwiseDistribution<double>
{
    /// <summary>
    /// Evaluates the log density at each point and writes the results to the destination.
    /// <para>各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="x">The evaluation points. / 評価点のベクトル。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="x"/>. / 結果の書き込み先。<paramref name="x"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogPdf(double)"/> at the corresponding point. <paramref name="destination"/> may identically alias <paramref name="x"/> (in-place); partial overlap throws.</para>
    /// <para>各要素は対応する評価点での <see cref="LogPdf(double)"/> と一致します。<paramref name="destination"/> は <paramref name="x"/> と完全に同一の領域（インプレース）を指定できます。部分的な重なりは例外となります。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The lengths differ, or <paramref name="destination"/> partially overlaps <paramref name="x"/>. / 長さが一致しない場合、または <paramref name="destination"/> が <paramref name="x"/> と部分的に重なる場合。</exception>
    public void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate(x, destination, new PreparedDensity(this));

    /// <summary>
    /// Evaluates the log density at each point.
    /// <para>各評価点で確率密度関数の自然対数を評価します。</para>
    /// </summary>
    /// <param name="x">The evaluation points. / 評価点のベクトル。</param>
    /// <returns>A new vector of log densities in input order, each equal to <see cref="LogPdf(double)"/>. / 入力順に並べた対数密度を格納した新しいベクトル。各要素は <see cref="LogPdf(double)"/> と一致します。</returns>
    public Vector<double> LogPdf(ReadOnlyVectorSpan<double> x) =>
        PointwiseEvaluation.Evaluate(x, new PreparedDensity(this));

    /// <summary>
    /// Evaluates the log cumulative probability at each point and writes the results to the destination.
    /// <para>各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="x">The evaluation points. / 評価点のベクトル。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="x"/>. / 結果の書き込み先。<paramref name="x"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogCdf(double)"/> at the corresponding point. <paramref name="destination"/> may identically alias <paramref name="x"/> (in-place); partial overlap throws.</para>
    /// <para>各要素は対応する評価点での <see cref="LogCdf(double)"/> と一致します。<paramref name="destination"/> は <paramref name="x"/> と完全に同一の領域（インプレース）を指定できます。部分的な重なりは例外となります。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The lengths differ, or <paramref name="destination"/> partially overlaps <paramref name="x"/>. / 長さが一致しない場合、または <paramref name="destination"/> が <paramref name="x"/> と部分的に重なる場合。</exception>
    public void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate(x, destination, new LowerTailOperator<StudentTDistribution, double>(this));

    /// <summary>
    /// Evaluates the log cumulative probability at each point.
    /// <para>各評価点で累積分布関数の自然対数を評価します。</para>
    /// </summary>
    /// <param name="x">The evaluation points. / 評価点のベクトル。</param>
    /// <returns>A new vector of log cumulative probabilities in input order, each equal to <see cref="LogCdf(double)"/>. / 入力順に並べた対数累積確率を格納した新しいベクトル。各要素は <see cref="LogCdf(double)"/> と一致します。</returns>
    public Vector<double> LogCdf(ReadOnlyVectorSpan<double> x) =>
        PointwiseEvaluation.Evaluate(x, new LowerTailOperator<StudentTDistribution, double>(this));

    /// <summary>
    /// Evaluates the log survival probability at each point and writes the results to the destination.
    /// <para>各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="x">The evaluation points. / 評価点のベクトル。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="x"/>. / 結果の書き込み先。<paramref name="x"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogSf(double)"/> at the corresponding point. <paramref name="destination"/> may identically alias <paramref name="x"/> (in-place); partial overlap throws.</para>
    /// <para>各要素は対応する評価点での <see cref="LogSf(double)"/> と一致します。<paramref name="destination"/> は <paramref name="x"/> と完全に同一の領域（インプレース）を指定できます。部分的な重なりは例外となります。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The lengths differ, or <paramref name="destination"/> partially overlaps <paramref name="x"/>. / 長さが一致しない場合、または <paramref name="destination"/> が <paramref name="x"/> と部分的に重なる場合。</exception>
    public void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate(x, destination, new UpperTailOperator<StudentTDistribution, double>(this));

    /// <summary>
    /// Evaluates the log survival probability at each point.
    /// <para>各評価点で生存関数の自然対数を評価します。</para>
    /// </summary>
    /// <param name="x">The evaluation points. / 評価点のベクトル。</param>
    /// <returns>A new vector of log survival probabilities in input order, each equal to <see cref="LogSf(double)"/>. / 入力順に並べた対数生存確率を格納した新しいベクトル。各要素は <see cref="LogSf(double)"/> と一致します。</returns>
    public Vector<double> LogSf(ReadOnlyVectorSpan<double> x) =>
        PointwiseEvaluation.Evaluate(x, new UpperTailOperator<StudentTDistribution, double>(this));

    /// <summary>
    /// Evaluates the Student's t log density for each observation with shared or per-observation parameters.
    /// <para>共通または観測ごとのパラメータを用いて、スチューデントの t 分布の観測ごとの対数密度を評価します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>A new vector of log densities in observation order. / 入力順に並べた観測ごとの対数密度を格納した新しいベクトル。</returns>
    /// <remarks>
    /// <para>Each element equals <see cref="LogPdf(double)"/> of the distribution with the parameters of that observation. Unlike the overloads that take nodes, this method records no gradient.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogPdf(double)"/> と一致します。ノードを受け取るオーバーロードと異なり、勾配を記録しません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its domain. / パラメータが定義域外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static Vector<double> LogPdfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations) =>
        PointwiseEvaluation.Evaluate<StudentTDistribution, PointwiseFamily, double, double, double, double>(
            LogProbability.Density, degreesOfFreedom, location, scale, observations, nameof(degreesOfFreedom), nameof(location), nameof(scale));

    /// <summary>
    /// Evaluates the Student's t log density for each observation with shared or per-observation parameters and writes the results to the destination.
    /// <para>共通または観測ごとのパラメータを用いて、スチューデントの t 分布の観測ごとの対数密度を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="observations"/>. / 結果の書き込み先。<paramref name="observations"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogPdf(double)"/> of the distribution with the parameters of that observation. All parameters are validated before any element is written. <paramref name="destination"/> may identically alias <paramref name="observations"/> or a parameter vector (in-place); partial overlap throws.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogPdf(double)"/> と一致します。書き込みの前にすべてのパラメータを検証します。<paramref name="destination"/> は <paramref name="observations"/> またはパラメータベクトルと完全に同一の領域（インプレース）を指定できます。部分的な重なりは例外となります。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter or <paramref name="destination"/> has a different length from the observations, or <paramref name="destination"/> partially overlaps an input. / パラメータベクトルまたは <paramref name="destination"/> の長さが観測数と一致しない場合、または <paramref name="destination"/> が入力と部分的に重なる場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its domain. / パラメータが定義域外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static void LogPdfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate<StudentTDistribution, PointwiseFamily, double, double, double, double>(
            LogProbability.Density, degreesOfFreedom, location, scale, observations, destination, nameof(degreesOfFreedom), nameof(location), nameof(scale));

    /// <summary>
    /// Evaluates the Student's t log cumulative probability for each observation with shared or per-observation parameters.
    /// <para>共通または観測ごとのパラメータを用いて、スチューデントの t 分布の観測ごとの対数累積確率を評価します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>A new vector of log cumulative probabilities in observation order. / 入力順に並べた観測ごとの対数累積確率を格納した新しいベクトル。</returns>
    /// <remarks>
    /// <para>Each element equals <see cref="LogCdf(double)"/> of the distribution with the parameters of that observation. Unlike the overloads that take nodes, this method records no gradient.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogCdf(double)"/> と一致します。ノードを受け取るオーバーロードと異なり、勾配を記録しません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its domain. / パラメータが定義域外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static Vector<double> LogCdfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations) =>
        PointwiseEvaluation.Evaluate<StudentTDistribution, PointwiseFamily, double, double, double, double>(
            LogProbability.LowerTail, degreesOfFreedom, location, scale, observations, nameof(degreesOfFreedom), nameof(location), nameof(scale));

    /// <summary>
    /// Evaluates the Student's t log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination.
    /// <para>共通または観測ごとのパラメータを用いて、スチューデントの t 分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="observations"/>. / 結果の書き込み先。<paramref name="observations"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogCdf(double)"/> of the distribution with the parameters of that observation. All parameters are validated before any element is written. <paramref name="destination"/> may identically alias <paramref name="observations"/> or a parameter vector (in-place); partial overlap throws.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogCdf(double)"/> と一致します。書き込みの前にすべてのパラメータを検証します。<paramref name="destination"/> は <paramref name="observations"/> またはパラメータベクトルと完全に同一の領域（インプレース）を指定できます。部分的な重なりは例外となります。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter or <paramref name="destination"/> has a different length from the observations, or <paramref name="destination"/> partially overlaps an input. / パラメータベクトルまたは <paramref name="destination"/> の長さが観測数と一致しない場合、または <paramref name="destination"/> が入力と部分的に重なる場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its domain. / パラメータが定義域外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static void LogCdfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate<StudentTDistribution, PointwiseFamily, double, double, double, double>(
            LogProbability.LowerTail, degreesOfFreedom, location, scale, observations, destination, nameof(degreesOfFreedom), nameof(location), nameof(scale));

    /// <summary>
    /// Evaluates the Student's t log survival probability for each observation with shared or per-observation parameters.
    /// <para>共通または観測ごとのパラメータを用いて、スチューデントの t 分布の観測ごとの対数生存確率を評価します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <returns>A new vector of log survival probabilities in observation order. / 入力順に並べた観測ごとの対数生存確率を格納した新しいベクトル。</returns>
    /// <remarks>
    /// <para>Each element equals <see cref="LogSf(double)"/> of the distribution with the parameters of that observation. Unlike the overloads that take nodes, this method records no gradient.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogSf(double)"/> と一致します。ノードを受け取るオーバーロードと異なり、勾配を記録しません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter has a different length from the observations. / パラメータベクトルの長さが観測数と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its domain. / パラメータが定義域外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static Vector<double> LogSfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations) =>
        PointwiseEvaluation.Evaluate<StudentTDistribution, PointwiseFamily, double, double, double, double>(
            LogProbability.UpperTail, degreesOfFreedom, location, scale, observations, nameof(degreesOfFreedom), nameof(location), nameof(scale));

    /// <summary>
    /// Evaluates the Student's t log survival probability for each observation with shared or per-observation parameters and writes the results to the destination.
    /// <para>共通または観測ごとのパラメータを用いて、スチューデントの t 分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="observations">The observations. / 観測値のベクトル。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="observations"/>. / 結果の書き込み先。<paramref name="observations"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogSf(double)"/> of the distribution with the parameters of that observation. All parameters are validated before any element is written. <paramref name="destination"/> may identically alias <paramref name="observations"/> or a parameter vector (in-place); partial overlap throws.</para>
    /// <para>各要素は、その観測のパラメータを持つ分布の <see cref="LogSf(double)"/> と一致します。書き込みの前にすべてのパラメータを検証します。<paramref name="destination"/> は <paramref name="observations"/> またはパラメータベクトルと完全に同一の領域（インプレース）を指定できます。部分的な重なりは例外となります。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter or <paramref name="destination"/> has a different length from the observations, or <paramref name="destination"/> partially overlaps an input. / パラメータベクトルまたは <paramref name="destination"/> の長さが観測数と一致しない場合、または <paramref name="destination"/> が入力と部分的に重なる場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its domain. / パラメータが定義域外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static void LogSfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination) =>
        PointwiseEvaluation.Evaluate<StudentTDistribution, PointwiseFamily, double, double, double, double>(
            LogProbability.UpperTail, degreesOfFreedom, location, scale, observations, destination, nameof(degreesOfFreedom), nameof(location), nameof(scale));

    /// <summary>
    /// Evaluates the Student's t log interval probability <c>ln(F(u) - F(l))</c> for each interval with shared or per-interval parameters.
    /// <para>共通または区間ごとのパラメータを用いて、スチューデントの t 分布の区間ごとの区間確率の対数 <c>ln(F(u) - F(l))</c> を評価します。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="lowerLimits">The lower limits <c>l</c>. / 区間の下限 <c>l</c> のベクトル。</param>
    /// <param name="upperLimits">The upper limits <c>u</c>, with the same length as <paramref name="lowerLimits"/>. / 区間の上限 <c>u</c> のベクトル。<paramref name="lowerLimits"/> と同じ長さ。</param>
    /// <returns>A new vector of log interval probabilities in input order. / 入力順に並べた区間ごとの区間確率の対数を格納した新しいベクトル。</returns>
    /// <remarks>
    /// <para>Each element equals <see cref="LogIntervalProbability(double, double)"/> of the distribution with the parameters of that interval. Unlike the overloads that take nodes, this method records no gradient.</para>
    /// <para>各要素は、その区間のパラメータを持つ分布の <see cref="LogIntervalProbability(double, double)"/> と一致します。ノードを受け取るオーバーロードと異なり、勾配を記録しません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter or <paramref name="upperLimits"/> has a different length from <paramref name="lowerLimits"/>. / パラメータベクトルまたは <paramref name="upperLimits"/> の長さが <paramref name="lowerLimits"/> と一致しない場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its domain. / パラメータが定義域外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits) =>
        PointwiseEvaluation.EvaluateInterval<StudentTDistribution, PointwiseFamily, double, double, double>(
            degreesOfFreedom, location, scale, lowerLimits, upperLimits, nameof(degreesOfFreedom), nameof(location), nameof(scale));

    /// <summary>
    /// Evaluates the Student's t log interval probability <c>ln(F(u) - F(l))</c> for each interval with shared or per-interval parameters and writes the results to the destination.
    /// <para>共通または区間ごとのパラメータを用いて、スチューデントの t 分布の区間ごとの区間確率の対数 <c>ln(F(u) - F(l))</c> を評価し、出力先へ書き込みます。</para>
    /// </summary>
    /// <param name="degreesOfFreedom">Degrees of freedom. / 自由度。</param>
    /// <param name="location">Location. / 位置パラメータ。</param>
    /// <param name="scale">Scale. / 尺度パラメータ。</param>
    /// <param name="lowerLimits">The lower limits <c>l</c>. / 区間の下限 <c>l</c> のベクトル。</param>
    /// <param name="upperLimits">The upper limits <c>u</c>, with the same length as <paramref name="lowerLimits"/>. / 区間の上限 <c>u</c> のベクトル。<paramref name="lowerLimits"/> と同じ長さ。</param>
    /// <param name="destination">The destination, with the same length as <paramref name="lowerLimits"/>. / 結果の書き込み先。<paramref name="lowerLimits"/> と同じ長さ。</param>
    /// <remarks>
    /// <para>Each element equals <see cref="LogIntervalProbability(double, double)"/> of the distribution with the parameters of that interval. All parameters are validated before any element is written. <paramref name="destination"/> may identically alias a limit vector or a parameter vector (in-place); partial overlap throws.</para>
    /// <para>各要素は、その区間のパラメータを持つ分布の <see cref="LogIntervalProbability(double, double)"/> と一致します。書き込みの前にすべてのパラメータを検証します。<paramref name="destination"/> は端点のベクトルまたはパラメータベクトルと完全に同一の領域（インプレース）を指定できます。部分的な重なりは例外となります。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">A vector parameter, <paramref name="upperLimits"/>, or <paramref name="destination"/> has a different length from <paramref name="lowerLimits"/>, or <paramref name="destination"/> partially overlaps an input. / パラメータベクトル、<paramref name="upperLimits"/>、または <paramref name="destination"/> の長さが <paramref name="lowerLimits"/> と一致しない場合、または <paramref name="destination"/> が入力と部分的に重なる場合。</exception>
    /// <exception cref="DistributionParameterOutOfRangeException">A parameter is outside its domain. / パラメータが定義域外の場合。</exception>
    [OverloadResolutionPriority(1)]
    public static void LogIntervalProbabilityPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits,
        VectorSpan<double> destination) =>
        PointwiseEvaluation.EvaluateInterval<StudentTDistribution, PointwiseFamily, double, double, double>(
            degreesOfFreedom, location, scale, lowerLimits, upperLimits, destination, nameof(degreesOfFreedom), nameof(location), nameof(scale));

    double IPointwiseDistribution<double>.Evaluate(LogProbability kind, double x) => kind switch
    {
        LogProbability.Density => LogPdf(x),
        LogProbability.LowerTail => LogCdf(x),
        _ => LogSf(x),
    };

    void IPointwiseDistribution<double>.Evaluate(LogProbability kind, ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)
    {
        switch (kind)
        {
            case LogProbability.Density:
                LogPdf(x, destination);
                break;
            case LogProbability.LowerTail:
                LogCdf(x, destination);
                break;
            default:
                LogSf(x, destination);
                break;
        }
    }

    private readonly struct PointwiseFamily : IDistributionFamily<StudentTDistribution, double, double, double>
    {
        public static StudentTDistribution Create(double degreesOfFreedom, double location, double scale) => new(degreesOfFreedom, location, scale);

        public static void ValidateShared(double? degreesOfFreedom, double? location, double? scale) =>
            _ = new StudentTDistribution(degreesOfFreedom ?? 1, location ?? 0, scale ?? 1);
    }

    private readonly struct PreparedDensity : IPointOperator<double>
    {
        private readonly StudentTDistribution _distribution;
        private readonly double _constant;
        private readonly double _logScale;

        public PreparedDensity(StudentTDistribution distribution)
        {
            _distribution = distribution;
            _constant = distribution.IsNormal ? 0 : distribution.LogPdfConstant();
            _logScale = DistributionMath.Log(distribution._scale);
        }

        public double Invoke(double x) => _distribution.LogPdfStandardized(_distribution.Standardize(x), _constant, _logScale);
    }
}
