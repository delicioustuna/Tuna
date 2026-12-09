using System.Buffers;
using System.Collections;
using System.Collections.ObjectModel;
using System.Globalization;
using System.Text;
using Tuna.LinearAlgebra;

namespace Tuna.Probabilistic.Inference;

/// <summary>
/// Represents posterior summary statistics and convergence diagnostics for a single parameter (one row of <see cref="PosteriorSummary"/>).
/// <para>単一パラメータの事後分布要約統計量および収束診断を表します（<see cref="PosteriorSummary"/> の 1 行）。</para>
/// </summary>
/// <param name="Name">The parameter name. / パラメータ名。</param>
/// <param name="Mean">The sample mean pooled across all chains. / 全チェーンを統合した標本平均。</param>
/// <param name="StandardDeviation">The unbiased sample standard deviation pooled across all chains (divisor <c>N − 1</c>). / 全チェーンを統合した不偏標本標準偏差（分母 <c>N − 1</c>）。</param>
/// <param name="MeanStandardError">The Monte Carlo standard error of the mean (<see cref="ConvergenceDiagnostics.MeanStandardError"/>). / 平均のモンテカルロ標準誤差（<see cref="ConvergenceDiagnostics.MeanStandardError"/>）。</param>
/// <param name="Quantile5">The 5th percentile (<see cref="ConvergenceDiagnostics.Quantile(ReadOnlyMatrixSpan{double}, double)"/>). / 5% 分位点（<see cref="ConvergenceDiagnostics.Quantile(ReadOnlyMatrixSpan{double}, double)"/>）。</param>
/// <param name="Median">The median (50th percentile). / 中央値（50% 分位点）。</param>
/// <param name="Quantile95">The 95th percentile. / 95% 分位点。</param>
/// <param name="BulkEffectiveSampleSize">The bulk effective sample size (<see cref="ConvergenceDiagnostics.BulkEffectiveSampleSize"/>). / バルクの有効標本数（<see cref="ConvergenceDiagnostics.BulkEffectiveSampleSize"/>）。</param>
/// <param name="TailEffectiveSampleSize">The tail effective sample size (<see cref="ConvergenceDiagnostics.TailEffectiveSampleSize"/>). / 裾の有効標本数（<see cref="ConvergenceDiagnostics.TailEffectiveSampleSize"/>）。</param>
/// <param name="RHat">The rank-normalized split-<c>R̂</c> (<see cref="ConvergenceDiagnostics.RHat"/>). / 順位正規化した分割チェーンの <c>R̂</c>（<see cref="ConvergenceDiagnostics.RHat"/>）。</param>
public sealed record ParameterSummary(
    string Name, double Mean, double StandardDeviation, double MeanStandardError,
    double Quantile5, double Median, double Quantile95,
    double BulkEffectiveSampleSize, double TailEffectiveSampleSize, double RHat);

/// <summary>
/// Specifies how <see cref="PosteriorSummary"/> computes the credible interval of each parameter.
/// <para><see cref="PosteriorSummary"/> が各パラメータの信用区間を計算する方法を指定します。</para>
/// </summary>
public enum CredibleIntervalKind
{
    /// <summary>
    /// The equal-tailed interval between the quantiles at <c>(1 − mass) / 2</c> and <c>(1 + mass) / 2</c> (<see cref="ConvergenceDiagnostics.Quantiles(ReadOnlyMatrixSpan{double}, ReadOnlySpan{double})"/>), with the lower probability rounded to 15 decimal places (0.025 and 0.975 for a mass of 0.95).
    /// <para><c>(1 − mass) / 2</c> と <c>(1 + mass) / 2</c> の分位点を両端とする等裾区間（<see cref="ConvergenceDiagnostics.Quantiles(ReadOnlyMatrixSpan{double}, ReadOnlySpan{double})"/>）。下側の確率は小数点以下 15 桁に丸めます（確率質量 0.95 なら 0.025 と 0.975）。</para>
    /// </summary>
    EqualTailed,

    /// <summary>
    /// The highest density interval, the shortest interval containing the mass (<see cref="ConvergenceDiagnostics.HighestDensityInterval(ReadOnlyMatrixSpan{double}, double)"/>).
    /// <para>確率質量を含む最短の区間である最高密度区間（<see cref="ConvergenceDiagnostics.HighestDensityInterval(ReadOnlyMatrixSpan{double}, double)"/>）。</para>
    /// </summary>
    HighestDensity,
}

/// <summary>
/// Represents a table of per-parameter posterior summary statistics and convergence diagnostics.
/// <para>パラメータごとの事後分布要約統計量と収束診断の表を表します。</para>
/// </summary>
/// <remarks>
/// <para>
/// Each row always contains the 5%, 50%, and 95% quantiles, and <see cref="Intervals"/> holds the credible interval of each parameter given by <see cref="IntervalMass"/> and <see cref="IntervalKind"/> (by default, the 90% equal-tailed interval between the 5% and 95% quantiles).
/// <see cref="ToString"/> formats the summary as an aligned text table with the interval in place of the 5% and 95% columns. See <see cref="ConvergenceDiagnostics"/> for diagnostic definitions.
/// </para>
/// <para>
/// 各行は常に 5%・50%・95% 分位点を含み、<see cref="Intervals"/> には <see cref="IntervalMass"/> と <see cref="IntervalKind"/> で指定した各パラメータの信用区間を格納します（既定では 5% と 95% の分位点を両端とする 90% 等裾区間）。
/// <see cref="ToString"/> は 5% と 95% の列の代わりにこの区間を表示する、列を揃えたテキスト表を返します。各診断指標の定義は <see cref="ConvergenceDiagnostics"/> を参照してください。
/// </para>
/// </remarks>
public sealed class PosteriorSummary : IReadOnlyList<ParameterSummary>
{
    private const double DefaultIntervalMass = 0.9;
    private readonly ParameterSummary[] rows;

    private PosteriorSummary(ParameterSummary[] rows, (double Lower, double Upper)[] intervals, double intervalMass, CredibleIntervalKind intervalKind)
    {
        this.rows = rows;
        Intervals = new ReadOnlyCollection<(double Lower, double Upper)>(intervals);
        IntervalMass = intervalMass;
        IntervalKind = intervalKind;
    }

    /// <summary>
    /// Gets the summary row for the parameter at the specified index.
    /// <para>指定したインデックスのパラメータの要約行を取得します。</para>
    /// </summary>
    /// <param name="index">The zero-based parameter index. / 0 から始まるパラメータのインデックス。</param>
    /// <value>The <see cref="ParameterSummary"/> at <paramref name="index"/>. / <paramref name="index"/> 番目の <see cref="ParameterSummary"/>。</value>
    public ParameterSummary this[int index] => rows[index];

    /// <summary>
    /// Gets the number of parameters.
    /// <para>パラメータ数を取得します。</para>
    /// </summary>
    public int Count => rows.Length;

    /// <summary>
    /// Gets the credible interval of each parameter given by <see cref="IntervalMass"/> and <see cref="IntervalKind"/>, in the same order as the rows.
    /// <para><see cref="IntervalMass"/> と <see cref="IntervalKind"/> で指定した各パラメータの信用区間を、行と同じ順に取得します。</para>
    /// </summary>
    /// <value>The lower and upper bounds of each parameter; by default, <see cref="ParameterSummary.Quantile5"/> and <see cref="ParameterSummary.Quantile95"/>. / 各パラメータの区間の下端と上端。既定では <see cref="ParameterSummary.Quantile5"/> と <see cref="ParameterSummary.Quantile95"/>。</value>
    /// <remarks>
    /// <para>The intervals are kept in the summary rather than in <see cref="ParameterSummary"/> because their meaning depends on <see cref="IntervalMass"/> and <see cref="IntervalKind"/>.</para>
    /// <para>区間の意味は <see cref="IntervalMass"/> と <see cref="IntervalKind"/> によって決まるため、<see cref="ParameterSummary"/> ではなくこの要約が保持します。</para>
    /// </remarks>
    public IReadOnlyList<(double Lower, double Upper)> Intervals { get; }

    /// <summary>
    /// Gets the probability mass of the credible intervals in <see cref="Intervals"/>.
    /// <para><see cref="Intervals"/> の信用区間に含まれる確率質量を取得します。</para>
    /// </summary>
    /// <value>The mass in <c>(0, 1)</c>; 0.9 by default. / <c>(0, 1)</c> の確率質量。既定値は 0.9。</value>
    public double IntervalMass { get; }

    /// <summary>
    /// Gets how the credible intervals in <see cref="Intervals"/> are computed.
    /// <para><see cref="Intervals"/> の信用区間の計算方法を取得します。</para>
    /// </summary>
    /// <value><see cref="CredibleIntervalKind.EqualTailed"/> by default. / 既定値は <see cref="CredibleIntervalKind.EqualTailed"/>。</value>
    public CredibleIntervalKind IntervalKind { get; }

    /// <summary>
    /// Gets the maximum <c>R̂</c> across all parameters, ignoring <see cref="double.NaN"/>.
    /// <para>全パラメータにわたる <c>R̂</c> の最大値を取得します（<see cref="double.NaN"/> は除外）。</para>
    /// </summary>
    /// <value>The maximum finite <c>R̂</c>, or <see cref="double.NaN"/> if all parameters have <see cref="double.NaN"/>. / <see cref="double.NaN"/> を除いた最大値。すべて <see cref="double.NaN"/> の場合は <see cref="double.NaN"/>。</value>
    public double MaxRHat => Extreme(r => r.RHat, Math.Max);

    /// <summary>
    /// Gets the minimum of bulk and tail effective sample sizes across all parameters, ignoring <see cref="double.NaN"/>.
    /// <para>全パラメータにわたるバルクおよび裾の有効標本数の最小値を取得します（<see cref="double.NaN"/> は除外）。</para>
    /// </summary>
    /// <value>The minimum effective sample size, or <see cref="double.NaN"/> if all values are <see cref="double.NaN"/>. / <see cref="double.NaN"/> を除いた最小値。すべて <see cref="double.NaN"/> の場合は <see cref="double.NaN"/>。</value>
    public double MinEffectiveSampleSize => Extreme(r => Math.Min(r.BulkEffectiveSampleSize, r.TailEffectiveSampleSize), Math.Min);

    /// <summary>
    /// Computes per-parameter posterior summary statistics and convergence diagnostics from the specified draws tensor.
    /// <para>指定した標本テンソルからパラメータごとの事後分布要約と収束診断を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws tensor with shape <c>[dimension, draw, chain]</c>. / 標本を格納したテンソル（形状 <c>[パラメータ数, 反復, チェーン]</c>）。</param>
    /// <param name="names">Optional parameter names; defaults to <c>theta[0]</c>, <c>theta[1]</c>, etc. / 省略可能なパラメータ名一覧（省略時は <c>theta[0]</c>, <c>theta[1]</c>, ...）。</param>
    /// <returns>A <see cref="PosteriorSummary"/> containing one row per parameter. / 各パラメータの要約と収束診断を格納した <see cref="PosteriorSummary"/>。</returns>
    /// <exception cref="ArgumentNullException"><paramref name="draws"/> is <see langword="null"/>. / <paramref name="draws"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty, or <paramref name="names"/> has a count different from the parameter dimension. / 標本が空の場合、または <paramref name="names"/> の要素数がパラメータ数と一致しない場合。</exception>
    public static PosteriorSummary Compute(Tensor<double> draws, IReadOnlyList<string>? names = null) =>
        Compute(draws, names, DefaultIntervalMass, CredibleIntervalKind.EqualTailed);

    /// <summary>
    /// Computes per-parameter posterior summary statistics, convergence diagnostics, and credible intervals with the specified mass from the specified draws tensor.
    /// <para>指定した標本テンソルから、パラメータごとの事後分布要約と収束診断、および指定した確率質量の信用区間を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws tensor with shape <c>[dimension, draw, chain]</c>. / 標本を格納したテンソル（形状 <c>[パラメータ数, 反復, チェーン]</c>）。</param>
    /// <param name="intervalMass">The probability mass of the credible interval in <c>(0, 1)</c>, such as 0.95. / 信用区間に含める確率質量（<c>0 &lt; intervalMass &lt; 1</c>。例: 0.95）。</param>
    /// <param name="intervalKind">The kind of credible interval (default is <see cref="CredibleIntervalKind.EqualTailed"/>). / 信用区間の種類（既定値 <see cref="CredibleIntervalKind.EqualTailed"/>）。</param>
    /// <param name="names">Optional parameter names; defaults to <c>theta[0]</c>, <c>theta[1]</c>, etc. / 省略可能なパラメータ名一覧（省略時は <c>theta[0]</c>, <c>theta[1]</c>, ...）。</param>
    /// <returns>A <see cref="PosteriorSummary"/> containing one row per parameter. / 各パラメータの要約と収束診断を格納した <see cref="PosteriorSummary"/>。</returns>
    /// <exception cref="ArgumentNullException"><paramref name="draws"/> is <see langword="null"/>. / <paramref name="draws"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty, or <paramref name="names"/> has a count different from the parameter dimension. / 標本が空の場合、または <paramref name="names"/> の要素数がパラメータ数と一致しない場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="intervalMass"/> is not in <c>(0, 1)</c>, or <paramref name="intervalKind"/> is not a defined value. / <paramref name="intervalMass"/> が <c>(0, 1)</c> の範囲外の場合、または <paramref name="intervalKind"/> が定義済みの値でない場合。</exception>
    /// <remarks>
    /// <para>
    /// For <see cref="CredibleIntervalKind.EqualTailed"/>, the lower probability <c>(1 − intervalMass) / 2</c> is rounded to 15 decimal places with <see cref="Math.Round(double, int)"/>, and the upper probability is 1 minus the lower one.
    /// A mass of 0.9 thus gives the same interval as <see cref="Compute(Tensor{double}, IReadOnlyList{string})"/>, a mass of 0.95 gives the 0.025 and 0.975 quantiles, and a mass within about <c>1e-15</c> of 0 or 1 gives the median or the minimum and maximum.
    /// </para>
    /// <para>
    /// <see cref="CredibleIntervalKind.EqualTailed"/> では、下側の確率 <c>(1 − intervalMass) / 2</c> を <see cref="Math.Round(double, int)"/> で小数点以下 15 桁に丸め、上側の確率は 1 からこれを引いた値とします。
    /// このため確率質量 0.9 では <see cref="Compute(Tensor{double}, IReadOnlyList{string})"/> と同じ区間、0.95 では 0.025 と 0.975 の分位点になり、0 または 1 との差がおよそ <c>1e-15</c> 以下の確率質量では中央値、または最小値と最大値になります。
    /// </para>
    /// </remarks>
    public static PosteriorSummary Compute(Tensor<double> draws, double intervalMass, CredibleIntervalKind intervalKind = CredibleIntervalKind.EqualTailed, IReadOnlyList<string>? names = null)
    {
        ArgumentNullException.ThrowIfNull(draws);
        if (!(intervalMass > 0 && intervalMass < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(intervalMass), "The interval mass must lie in (0, 1).");
        }

        if (intervalKind is not (CredibleIntervalKind.EqualTailed or CredibleIntervalKind.HighestDensity))
        {
            throw new ArgumentOutOfRangeException(nameof(intervalKind));
        }

        return Compute(draws, names, intervalMass, intervalKind);
    }

    /// <inheritdoc/>
    public IEnumerator<ParameterSummary> GetEnumerator() => ((IEnumerable<ParameterSummary>)rows).GetEnumerator();

    IEnumerator IEnumerable.GetEnumerator() => rows.GetEnumerator();

    private static PosteriorSummary Compute(Tensor<double> draws, IReadOnlyList<string>? names, double intervalMass, CredibleIntervalKind intervalKind)
    {
        ArgumentNullException.ThrowIfNull(draws);
        int d = (int)draws.Lengths[0], n = (int)draws.Lengths[1], m = (int)draws.Lengths[2];
        if (d == 0 || n == 0 || m == 0)
        {
            throw new ArgumentException("The draws must not be empty.", nameof(draws));
        }

        if (names is not null && names.Count != d)
        {
            throw new ArgumentException($"The number of names must be {d}.", nameof(names));
        }

        // 5%・50%・95% 分位点と等裾区間の両端は 1 回の並べ替えでまとめて求める
        (double lowerProbability, double upperProbability) = TailProbabilities(intervalMass);
        bool equalTailed = intervalKind == CredibleIntervalKind.EqualTailed;
        int quantileCount = equalTailed ? 5 : 3;
        Span<double> probabilities = stackalloc double[] { 0.05, 0.5, 0.95, lowerProbability, upperProbability };
        Span<double> quantiles = stackalloc double[5];
        int count = checked(n * m);
        var rows = new ParameterSummary[d];
        var intervals = new (double Lower, double Upper)[d];
        double[] rented = ArrayPool<double>.Shared.Rent(count);
        try
        {
            Span<double> values = rented.AsSpan(0, count);
            for (int i = 0; i < d; i++)
            {
                ReadOnlyMatrixSpan<double> x = SamplingResult.ParameterView(draws, i);
                double mean = 0;
                for (int c = 0; c < m; c++)
                {
                    for (int t = 0; t < n; t++)
                    {
                        mean += x[t, c];
                    }
                }

                mean /= (double)n * m;
                double sd = n * m > 1 ? StandardDeviation(x, mean) : double.NaN;
                ConvergenceDiagnostics.Gather(x, values);
                XMath.Quantiles(new ReadOnlyVectorSpan<double>(values), probabilities[..quantileCount], new VectorSpan<double>(quantiles[..quantileCount]));
                rows[i] = new ParameterSummary(
                    names?[i] ?? $"theta[{i}]", mean, sd, ConvergenceDiagnostics.MeanStandardError(x),
                    quantiles[0], quantiles[1], quantiles[2],
                    ConvergenceDiagnostics.BulkEffectiveSampleSize(x), ConvergenceDiagnostics.TailEffectiveSampleSize(x), ConvergenceDiagnostics.RHat(x));
                intervals[i] = equalTailed
                    ? (quantiles[3], quantiles[4])
                    : ConvergenceDiagnostics.HighestDensityIntervalOfUnsorted(values, intervalMass);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rented);
        }

        return new PosteriorSummary(rows, intervals, intervalMass, intervalKind);
    }

    /// <summary>
    /// Formats the posterior summary as an aligned text table.
    /// <para>事後分布の要約を列を揃えたテキスト表として書式設定します。</para>
    /// </summary>
    /// <returns>An aligned table formatted to 4 significant digits with effective sample sizes rounded to integers. The interval columns are labeled by their tail percentages, prefixed with <c>hdi_</c> for <see cref="CredibleIntervalKind.HighestDensity"/>. / 有効数字 4 桁（有効標本数は整数に丸め）で列を揃えた表。区間の列名は裾の百分率で、<see cref="CredibleIntervalKind.HighestDensity"/> の場合は先頭に <c>hdi_</c> が付きます。</returns>
    public override string ToString()
    {
        string prefix = IntervalKind == CredibleIntervalKind.HighestDensity ? "hdi_" : "";
        (double lowerProbability, double upperProbability) = TailProbabilities(IntervalMass);
        string[] header = [
            "", "mean", "sd", "mcse", prefix + Percent(lowerProbability), "50%", prefix + Percent(upperProbability),
            "ess_bulk", "ess_tail", "r_hat"];
        var table = new List<string[]> { header };
        for (int i = 0; i < rows.Length; i++)
        {
            ParameterSummary r = rows[i];
            table.Add([
                r.Name, Format(r.Mean), Format(r.StandardDeviation), Format(r.MeanStandardError),
                Format(Intervals[i].Lower), Format(r.Median), Format(Intervals[i].Upper),
                FormatCount(r.BulkEffectiveSampleSize), FormatCount(r.TailEffectiveSampleSize), r.RHat.ToString("F3", CultureInfo.InvariantCulture)]);
        }

        var widths = new int[header.Length];
        foreach (string[] line in table)
        {
            for (int j = 0; j < line.Length; j++)
            {
                widths[j] = Math.Max(widths[j], line[j].Length);
            }
        }

        var builder = new StringBuilder();
        foreach (string[] line in table)
        {
            for (int j = 0; j < line.Length; j++)
            {
                builder.Append(j == 0 ? line[j].PadRight(widths[j]) : "  " + line[j].PadLeft(widths[j]));
            }

            builder.AppendLine();
        }

        return builder.ToString();
    }

    private static string Format(double value) => value.ToString("G4", CultureInfo.InvariantCulture);

    // double の (1 − 0.9)/2 は 0.04999999999999999 になるため、小数点以下 15 桁に丸めて既定の 5%・95% 分位点と一致させる
    private static (double Lower, double Upper) TailProbabilities(double mass)
    {
        double lower = Math.Round((1 - mass) / 2, 15);
        return (lower, 1 - lower);
    }

    private static string Percent(double probability) => (100 * probability).ToString("G6", CultureInfo.InvariantCulture) + "%";

    private static string FormatCount(double value) =>
        double.IsFinite(value) ? Math.Round(value).ToString("F0", CultureInfo.InvariantCulture) : value.ToString(CultureInfo.InvariantCulture);

    private static double StandardDeviation(ReadOnlyMatrixSpan<double> x, double mean)
    {
        double sum = 0;
        for (int c = 0; c < x.Columns; c++)
        {
            for (int t = 0; t < x.Rows; t++)
            {
                double centered = x[t, c] - mean;
                sum += centered * centered;
            }
        }

        return Math.Sqrt(sum / ((double)x.Rows * x.Columns - 1));
    }

    private double Extreme(Func<ParameterSummary, double> select, Func<double, double, double> combine)
    {
        double result = double.NaN;
        foreach (ParameterSummary r in rows)
        {
            double v = select(r);
            if (!double.IsNaN(v))
            {
                result = double.IsNaN(result) ? v : combine(result, v);
            }
        }

        return result;
    }
}
