using System.Buffers;
using Tuna.LinearAlgebra;
using Tuna.SignalProcessing;
using Tuna.Statistics.Distributions;

namespace Tuna.Probabilistic.Inference;

/// <summary>
/// Computes MCMC convergence diagnostics, effective sample sizes, Monte Carlo standard errors, and credible intervals (quantiles and HDI).
/// <para>MCMC の収束診断、有効標本数、モンテカルロ標準誤差、および信用区間（分位点・HDI）を計算します。</para>
/// </summary>
/// <remarks>
/// <para>
/// Single-parameter methods accept a matrix with rows representing iterations and columns representing chains; tensor overloads accept draws with shape <c>[dimension, draw, chain]</c>.
/// Split-chain diagnostics divide each chain into first and second halves, dropping the middle draw when the iteration count is odd.
/// As a rule of thumb, <c>R̂ &lt; 1.01</c> and both bulk and tail effective sample sizes of at least 100 per chain indicate reliable mixing.
/// </para>
/// <para>
/// 単一パラメータ向けのメソッドは「行 = 反復、列 = チェーン」の標本行列を受け取り、テンソル向けオーバーロードは形状 <c>[次元, 反復, チェーン]</c> の標本を受け取ります。
/// 分割チェーン診断では各チェーンを前半・後半に 2 分割し、反復数が奇数の場合は中央の標本を除外します。
/// 一般的な目安として、<c>R̂ &lt; 1.01</c>、かつバルクおよび裾の有効標本数がチェーン当たり 100 以上であることが望ましいとされます。
/// </para>
/// </remarks>
/// <seealso href="https://doi.org/10.1214/20-BA1221">Vehtari et al. (2021)</seealso>
public static class ConvergenceDiagnostics
{
    private const int MinimumSplitLength = 4;
    private static readonly double LowerProbability = XMath.Special.NormalCdf(-1);
    private static readonly double UpperProbability = XMath.Special.NormalCdf(1);

    /// <summary>
    /// Computes the rank-normalized split-<c>R̂</c> convergence diagnostic.
    /// <para>順位正規化した分割チェーンの収束診断 <c>R̂</c> を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <returns>The maximum of rank-normalized split-<c>R̂</c> and folded rank-normalized split-<c>R̂</c> (on absolute deviations from the median), or <see cref="double.NaN"/> if split chains have length less than 4, contain non-finite values, or are constant. / 順位正規化分割 <c>R̂</c> と中央値からの絶対偏差に対する順位正規化分割 <c>R̂</c> の大きい方。分割チェーン長が 4 未満、非有限値を含む、または全標本が定数の場合は <see cref="double.NaN"/>。</returns>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty. / <paramref name="draws"/> が空の場合。</exception>
    public static double RHat(ReadOnlyMatrixSpan<double> draws)
    {
        Require(draws);
        if (!Usable(draws, out int half))
        {
            return double.NaN;
        }

        double[] split = Split(draws, half);
        double bulk = SplitRHatCore(RankNormalize(split), half);
        double median = Quantile(Pooled(draws), 0.5);
        double[] folded = Split(draws, half);
        for (int i = 0; i < folded.Length; i++)
        {
            folded[i] = Math.Abs(folded[i] - median);
        }

        double tail = SplitRHatCore(RankNormalize(folded), half);
        return double.IsNaN(bulk) || double.IsNaN(tail) ? double.NaN : Math.Max(bulk, tail);
    }

    /// <summary>
    /// Computes the classical split-<c>R̂</c> convergence diagnostic without rank normalization.
    /// <para>順位正規化を行わない分割チェーンの収束診断 <c>R̂</c> を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <returns>The split-<c>R̂</c> value, or <see cref="double.NaN"/> if split chains have length less than 4, contain non-finite values, or are constant. / 分割チェーンの <c>R̂</c>。分割チェーン長が 4 未満、非有限値を含む、または全標本が定数の場合は <see cref="double.NaN"/>。</returns>
    /// <remarks>
    /// <para>Intended for distributions with finite mean and variance.</para>
    /// <para>有限の平均と分散を持つ分布を対象とします。</para>
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty. / <paramref name="draws"/> が空の場合。</exception>
    public static double SplitRHat(ReadOnlyMatrixSpan<double> draws)
    {
        Require(draws);
        return Usable(draws, out int half) ? SplitRHatCore(Split(draws, half), half) : double.NaN;
    }

    /// <summary>
    /// Computes the effective sample size for estimating the posterior mean.
    /// <para>事後平均の推定に対する有効標本数を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <returns>The split-chain effective sample size, or <see cref="double.NaN"/> if split chains have length less than 4, contain non-finite values, or are constant. / 分割チェーンから求めた有効標本数。分割チェーン長が 4 未満、非有限値を含む、または全標本が定数の場合は <see cref="double.NaN"/>。</returns>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty. / <paramref name="draws"/> が空の場合。</exception>
    public static double EffectiveSampleSize(ReadOnlyMatrixSpan<double> draws)
    {
        Require(draws);
        return Usable(draws, out int half) ? EffectiveSampleSizeCore(Split(draws, half), half) : double.NaN;
    }

    /// <summary>
    /// Computes the rank-normalized bulk effective sample size for estimating location summaries.
    /// <para>分布中心部の推定に対する順位正規化バルク有効標本数を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <returns>The bulk effective sample size, or <see cref="double.NaN"/> if split chains have length less than 4, contain non-finite values, or are constant. / 順位正規化した分割チェーンの有効標本数。分割チェーン長が 4 未満、非有限値を含む、または全標本が定数の場合は <see cref="double.NaN"/>。</returns>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty. / <paramref name="draws"/> が空の場合。</exception>
    public static double BulkEffectiveSampleSize(ReadOnlyMatrixSpan<double> draws)
    {
        Require(draws);
        return Usable(draws, out int half) ? EffectiveSampleSizeCore(RankNormalize(Split(draws, half)), half) : double.NaN;
    }

    /// <summary>
    /// Computes the tail effective sample size for estimating extreme quantiles.
    /// <para>分布の裾の推定に対する裾有効標本数を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <returns>The minimum of the quantile effective sample sizes at 5% and 95%, or <see cref="double.NaN"/> if split chains have length less than 4, contain non-finite values, or are constant. / 5% 分位点と 95% 分位点に対する有効標本数の小さい方。分割チェーン長が 4 未満、非有限値を含む、または全標本が定数の場合は <see cref="double.NaN"/>。</returns>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty. / <paramref name="draws"/> が空の場合。</exception>
    public static double TailEffectiveSampleSize(ReadOnlyMatrixSpan<double> draws)
    {
        Require(draws);
        if (!Usable(draws, out int half))
        {
            return double.NaN;
        }

        Span<double> thresholds = stackalloc double[2];
        XMath.Quantiles(new ReadOnlyVectorSpan<double>(Pooled(draws)), [0.05, 0.95], new VectorSpan<double>(thresholds));
        double lower = IndicatorEffectiveSampleSize(draws, half, thresholds[0]);
        double upper = IndicatorEffectiveSampleSize(draws, half, thresholds[1]);
        return double.IsNaN(lower) || double.IsNaN(upper) ? double.NaN : Math.Min(lower, upper);
    }

    /// <summary>
    /// Computes the effective sample size for estimating the quantile at the specified probability.
    /// <para>指定した確率の分位点推定に対する有効標本数を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <param name="probability">The quantile probability <c>p</c> in <c>(0, 1)</c>. / 分位点の確率 <c>p</c>（<c>0 &lt; p &lt; 1</c>）。</param>
    /// <returns>The effective sample size of the indicator <c>I(θ ≤ qₚ)</c> for the pooled quantile <c>qₚ</c>, or <see cref="double.NaN"/> if split chains have length less than 4, contain non-finite values, or are constant. / 全標本の分位点 <c>qₚ</c> に対する指示関数 <c>I(θ ≤ qₚ)</c> の有効標本数。分割チェーン長が 4 未満、非有限値を含む、または全標本が定数の場合は <see cref="double.NaN"/>。</returns>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty. / <paramref name="draws"/> が空の場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="probability"/> is not in <c>(0, 1)</c>. / <paramref name="probability"/> が <c>(0, 1)</c> の範囲外の場合。</exception>
    public static double QuantileEffectiveSampleSize(ReadOnlyMatrixSpan<double> draws, double probability)
    {
        Require(draws);
        RequireProbability(probability);
        return Usable(draws, out int half) ? IndicatorEffectiveSampleSize(draws, half, Quantile(Pooled(draws), probability)) : double.NaN;
    }

    /// <summary>
    /// Computes the Monte Carlo standard error of the sample mean, <c>s / √S_eff</c>.
    /// <para>標本平均のモンテカルロ標準誤差 <c>s / √S_eff</c> を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <returns>The pooled sample standard deviation divided by the square root of <see cref="EffectiveSampleSize(ReadOnlyMatrixSpan{double})"/>, or <see cref="double.NaN"/> if unavailable. / 全標本の標準偏差を <see cref="EffectiveSampleSize(ReadOnlyMatrixSpan{double})"/> の平方根で割った値。計算不能な場合は <see cref="double.NaN"/>。</returns>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty. / <paramref name="draws"/> が空の場合。</exception>
    public static double MeanStandardError(ReadOnlyMatrixSpan<double> draws)
    {
        Require(draws);
        if (!Usable(draws, out int half))
        {
            return double.NaN;
        }

        double ess = EffectiveSampleSizeCore(Split(draws, half), half);
        return StandardDeviation(Pooled(draws)) / Math.Sqrt(ess);
    }

    // I(θ ≤ q_p) の有効標本数 S_eff から Beta(S_eff·p + 1, S_eff·(1 − p) + 1) の Φ(±1) 分位点に対応する順序統計量差の半分を求める（Vehtari et al. 2021, §4.3）
    /// <summary>
    /// Computes the Monte Carlo standard error of the quantile at the specified probability.
    /// <para>指定した確率の分位点に対するモンテカルロ標準誤差を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <param name="probability">The quantile probability <c>p</c> in <c>(0, 1)</c>. / 分位点の確率 <c>p</c>（<c>0 &lt; p &lt; 1</c>）。</param>
    /// <returns>The estimated Monte Carlo standard error of the quantile, or <see cref="double.NaN"/> if split chains have length less than 4, contain non-finite values, or are constant. / 分位点のモンテカルロ標準誤差の推定値。分割チェーン長が 4 未満、非有限値を含む、または全標本が定数の場合は <see cref="double.NaN"/>。</returns>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty. / <paramref name="draws"/> が空の場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="probability"/> is not in <c>(0, 1)</c>. / <paramref name="probability"/> が <c>(0, 1)</c> の範囲外の場合。</exception>
    public static double QuantileStandardError(ReadOnlyMatrixSpan<double> draws, double probability)
    {
        Require(draws);
        RequireProbability(probability);
        if (!Usable(draws, out int half))
        {
            return double.NaN;
        }

        double[] sorted = Pooled(draws);
        Array.Sort(sorted);
        double ess = IndicatorEffectiveSampleSize(draws, half, Quantile(sorted, probability));
        if (double.IsNaN(ess))
        {
            return double.NaN;
        }

        var beta = new BetaDistribution(ess * probability + 1, ess * (1 - probability) + 1);
        int size = sorted.Length;
        double lowerPosition = Math.Max(beta.InverseCdf(LowerProbability) * size - 1, 0);
        double upperPosition = Math.Min(beta.InverseCdf(UpperProbability) * size - 1, size - 1);
        return (sorted[(int)Math.Ceiling(upperPosition)] - sorted[(int)Math.Floor(lowerPosition)]) / 2;
    }

    /// <summary>
    /// Computes the sample quantile pooled across all chains using Hyndman–Fan definition 7 linear interpolation.
    /// <para>全チェーンを統合した標本の分位点を Hyndman–Fan 定義 7 の線形補間で計算します。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <param name="probability">The quantile probability <c>p</c> in <c>[0, 1]</c>. / 分位点の確率 <c>p</c>（<c>0 ≤ p ≤ 1</c>）。</param>
    /// <returns>The interpolated quantile of the pooled draws, or <see cref="double.NaN"/> if any draw is <see cref="double.NaN"/>. / 全標本から線形補間された分位点。<see cref="double.NaN"/> を含む場合は <see cref="double.NaN"/>。</returns>
    /// <remarks>
    /// <para>The result equals <see cref="XMath.Quantile{T}(ReadOnlyVectorSpan{T}, double)"/> applied to all draws, including the handling of infinite values.</para>
    /// <para>結果は、全標本に <see cref="XMath.Quantile{T}(ReadOnlyVectorSpan{T}, double)"/> を適用した値と一致します（無限大の扱いを含みます）。</para>
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty. / <paramref name="draws"/> が空の場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="probability"/> is not in <c>[0, 1]</c>. / <paramref name="probability"/> が <c>[0, 1]</c> の範囲外の場合。</exception>
    public static double Quantile(ReadOnlyMatrixSpan<double> draws, double probability)
    {
        Require(draws);
        if (!(probability >= 0 && probability <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(probability), "The probability must lie in [0, 1].");
        }

        int count = PooledCount(draws);
        double[] rented = ArrayPool<double>.Shared.Rent(count);
        try
        {
            Span<double> values = rented.AsSpan(0, count);
            Gather(draws, values);
            return XMath.Quantile(new ReadOnlyVectorSpan<double>(values), probability);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Computes the sample quantiles pooled across all chains at multiple probabilities, sorting the draws only once.
    /// <para>全チェーンを統合した標本について、複数の確率の分位点を計算します。標本の並べ替えは 1 回だけ行います。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <param name="probabilities">The quantile probabilities, each in <c>[0, 1]</c>. / 分位点の確率の列（各値は 0 以上 1 以下）。</param>
    /// <returns>A new vector whose element <c>k</c> equals <see cref="Quantile(ReadOnlyMatrixSpan{double}, double)"/> at <c>probabilities[k]</c>. / 第 <c>k</c> 要素が <c>probabilities[k]</c> に対する <see cref="Quantile(ReadOnlyMatrixSpan{double}, double)"/> と一致する新しいベクトル。</returns>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty. / <paramref name="draws"/> が空の場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">Any element of <paramref name="probabilities"/> is outside <c>[0, 1]</c> or is <see cref="double.NaN"/>. / <paramref name="probabilities"/> に <c>[0, 1]</c> の範囲外、または <see cref="double.NaN"/> の値が含まれる場合。</exception>
    public static Vector<double> Quantiles(ReadOnlyMatrixSpan<double> draws, ReadOnlySpan<double> probabilities)
    {
        Require(draws);
        RequireProbabilities(probabilities);
        var result = new Vector<double>(probabilities.Length);
        Quantiles(draws, probabilities, result);
        return result;
    }

    /// <summary>
    /// Computes the sample quantiles pooled across all chains at multiple probabilities and writes them to the destination, sorting the draws only once.
    /// <para>全チェーンを統合した標本について複数の確率の分位点を計算し、書き込み先へ書き込みます。標本の並べ替えは 1 回だけ行います。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <param name="probabilities">The quantile probabilities, each in <c>[0, 1]</c>. / 分位点の確率の列（各値は 0 以上 1 以下）。</param>
    /// <param name="destination">The destination of length <c>probabilities.Length</c>, which may overlap the inputs. / 長さ <c>probabilities.Length</c> の書き込み先（入力と重なっていても構いません）。</param>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty, or the length of <paramref name="destination"/> differs from that of <paramref name="probabilities"/>. / <paramref name="draws"/> が空の場合、または <paramref name="destination"/> の長さが <paramref name="probabilities"/> と異なる場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">Any element of <paramref name="probabilities"/> is outside <c>[0, 1]</c> or is <see cref="double.NaN"/>. / <paramref name="probabilities"/> に <c>[0, 1]</c> の範囲外、または <see cref="double.NaN"/> の値が含まれる場合。</exception>
    public static void Quantiles(ReadOnlyMatrixSpan<double> draws, ReadOnlySpan<double> probabilities, VectorSpan<double> destination)
    {
        Require(draws);
        RequireProbabilities(probabilities);
        if (destination.Length != probabilities.Length)
        {
            throw new ArgumentException($"The destination length must be {probabilities.Length}.", nameof(destination));
        }

        int count = PooledCount(draws), length = probabilities.Length;
        double[] rented = ArrayPool<double>.Shared.Rent(count + length);
        try
        {
            Span<double> values = rented.AsSpan(0, count), result = rented.AsSpan(count, length);
            Gather(draws, values);
            XMath.Quantiles(new ReadOnlyVectorSpan<double>(values), probabilities, new VectorSpan<double>(result));
            new ReadOnlyVectorSpan<double>(result).CopyTo(destination);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Computes the pooled sample quantiles of every parameter in a draws tensor at multiple probabilities.
    /// <para>標本テンソルのすべてのパラメータについて、全チェーンを統合した標本の複数の確率の分位点を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="probabilities">The quantile probabilities, each in <c>[0, 1]</c>. / 分位点の確率の列（各値は 0 以上 1 以下）。</param>
    /// <returns>A new <c>dimension × probabilities.Length</c> matrix whose row <c>i</c> equals <see cref="Quantiles(ReadOnlyMatrixSpan{double}, ReadOnlySpan{double})"/> for parameter <c>i</c>. / 第 <c>i</c> 行がパラメータ <c>i</c> に対する <see cref="Quantiles(ReadOnlyMatrixSpan{double}, ReadOnlySpan{double})"/> と一致する <c>次元 × probabilities.Length</c> の新しい行列。</returns>
    /// <exception cref="ArgumentException"><paramref name="draws"/> has no draws or no chains. / <paramref name="draws"/> の反復数またはチェーン数が 0 の場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">Any element of <paramref name="probabilities"/> is outside <c>[0, 1]</c> or is <see cref="double.NaN"/>. / <paramref name="probabilities"/> に <c>[0, 1]</c> の範囲外、または <see cref="double.NaN"/> の値が含まれる場合。</exception>
    public static Matrix<double> Quantiles(ReadOnlyTensorSpan<double> draws, ReadOnlySpan<double> probabilities)
    {
        Require(draws);
        RequireProbabilities(probabilities);
        var result = new Matrix<double>((int)draws.Lengths[0], probabilities.Length);
        Quantiles(draws, probabilities, result);
        return result;
    }

    /// <summary>
    /// Computes the pooled sample quantiles of every parameter in a draws tensor at multiple probabilities and writes them to the destination.
    /// <para>標本テンソルのすべてのパラメータについて、全チェーンを統合した標本の複数の確率の分位点を計算し、書き込み先へ書き込みます。</para>
    /// </summary>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="probabilities">The quantile probabilities, each in <c>[0, 1]</c>. / 分位点の確率の列（各値は 0 以上 1 以下）。</param>
    /// <param name="destination">The <c>dimension × probabilities.Length</c> destination whose row <c>i</c> receives the quantiles of parameter <c>i</c>; it may overlap the inputs. / 第 <c>i</c> 行にパラメータ <c>i</c> の分位点を書き込む <c>次元 × probabilities.Length</c> の書き込み先（入力と重なっていても構いません）。</param>
    /// <exception cref="ArgumentException"><paramref name="draws"/> has no draws or no chains, or the shape of <paramref name="destination"/> is not <c>dimension × probabilities.Length</c>. / <paramref name="draws"/> の反復数またはチェーン数が 0 の場合、または <paramref name="destination"/> の形状が <c>次元 × probabilities.Length</c> でない場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">Any element of <paramref name="probabilities"/> is outside <c>[0, 1]</c> or is <see cref="double.NaN"/>. / <paramref name="probabilities"/> に <c>[0, 1]</c> の範囲外、または <see cref="double.NaN"/> の値が含まれる場合。</exception>
    public static void Quantiles(ReadOnlyTensorSpan<double> draws, ReadOnlySpan<double> probabilities, MatrixSpan<double> destination)
    {
        Require(draws);
        RequireProbabilities(probabilities);
        int dimension = (int)draws.Lengths[0], length = probabilities.Length;
        RequireShape(destination, dimension, length);
        if (dimension == 0 || length == 0)
        {
            return;
        }

        int count = PooledCount(draws), size = checked(dimension * length);
        double[] rented = ArrayPool<double>.Shared.Rent(checked(count + size));
        try
        {
            Span<double> values = rented.AsSpan(0, count);
            var result = new MatrixSpan<double>(rented.AsSpan(count, size), dimension, length);
            for (int i = 0; i < dimension; i++)
            {
                Gather(draws, i, values);
                XMath.Quantiles(new ReadOnlyVectorSpan<double>(values), probabilities, result.Row(i));
            }

            result.CopyTo(destination);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Computes the highest density interval (HDI), the shortest interval that contains the specified probability mass of the draws pooled across all chains.
    /// <para>全チェーンを統合した標本について、指定した確率質量を含む最短の区間である最高密度区間（HDI）を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws matrix with rows as iterations and columns as chains. / 行を反復、列をチェーンとする標本行列。</param>
    /// <param name="mass">The probability mass of the interval in <c>(0, 1)</c>, such as 0.95. / 区間に含める確率質量（<c>0 &lt; mass &lt; 1</c>。例: 0.95）。</param>
    /// <returns>The lower and upper bounds of the interval, or <see cref="double.NaN"/> for both if any draw is <see cref="double.NaN"/>. / 区間の下端と上端。<see cref="double.NaN"/> を含む場合はどちらも <see cref="double.NaN"/>。</returns>
    /// <remarks>
    /// <para>
    /// With the <c>S</c> pooled draws sorted as <c>x₍₀₎ ≤ … ≤ x₍S−1₎</c> and <c>k = ⌊mass · S⌋</c>, returns the narrowest interval <c>[x₍ⱼ₎, x₍ⱼ₊ₖ₎]</c>, which contains <c>k + 1</c> draws (Chen and Shao, 1999). Both bounds are draws, not interpolated values.
    /// When several intervals have the same width, the one with the smallest lower bound (smallest <c>j</c>) is chosen. Widths are compared without overflow, and an interval whose bounds are the same infinity has width 0.
    /// The result is a single interval, so for a multimodal distribution it may include low-density regions between the modes.
    /// </para>
    /// <para>
    /// 全標本 <c>S</c> 個を昇順に <c>x₍₀₎ ≤ … ≤ x₍S−1₎</c> と並べ、<c>k = ⌊mass · S⌋</c> としたとき、<c>k + 1</c> 個の標本を含む区間 <c>[x₍ⱼ₎, x₍ⱼ₊ₖ₎]</c> のうち幅が最小のものを返します（Chen and Shao, 1999）。両端は補間値ではなく標本の値です。
    /// 幅が等しい区間が複数ある場合は、下端が最も小さいもの（<c>j</c> が最小のもの）を選びます。幅はオーバーフローさせずに比較し、両端が同じ無限大である区間の幅は 0 とします。
    /// 結果は 1 つの区間であるため、多峰性の分布では峰の間の密度が低い領域を含むことがあります。
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="draws"/> is empty. / <paramref name="draws"/> が空の場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="mass"/> is not in <c>(0, 1)</c>. / <paramref name="mass"/> が <c>(0, 1)</c> の範囲外の場合。</exception>
    /// <seealso href="https://doi.org/10.1080/10618600.1999.10474802">Chen and Shao (1999)</seealso>
    public static (double Lower, double Upper) HighestDensityInterval(ReadOnlyMatrixSpan<double> draws, double mass)
    {
        Require(draws);
        RequireMass(mass);
        int count = PooledCount(draws);
        double[] rented = ArrayPool<double>.Shared.Rent(count);
        try
        {
            Span<double> values = rented.AsSpan(0, count);
            Gather(draws, values);
            return HighestDensityIntervalOfUnsorted(values, mass);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Computes the highest density interval (HDI) of every parameter in a draws tensor.
    /// <para>標本テンソルのすべてのパラメータについて、最高密度区間（HDI）を計算します。</para>
    /// </summary>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="mass">The probability mass of the interval in <c>(0, 1)</c>, such as 0.95. / 区間に含める確率質量（<c>0 &lt; mass &lt; 1</c>。例: 0.95）。</param>
    /// <returns>A new <c>dimension × 2</c> matrix whose row <c>i</c> holds the lower and upper bounds returned by <see cref="HighestDensityInterval(ReadOnlyMatrixSpan{double}, double)"/> for parameter <c>i</c>. / 第 <c>i</c> 行にパラメータ <c>i</c> に対する <see cref="HighestDensityInterval(ReadOnlyMatrixSpan{double}, double)"/> の下端と上端を格納した <c>次元 × 2</c> の新しい行列。</returns>
    /// <exception cref="ArgumentException"><paramref name="draws"/> has no draws or no chains. / <paramref name="draws"/> の反復数またはチェーン数が 0 の場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="mass"/> is not in <c>(0, 1)</c>. / <paramref name="mass"/> が <c>(0, 1)</c> の範囲外の場合。</exception>
    public static Matrix<double> HighestDensityIntervals(ReadOnlyTensorSpan<double> draws, double mass)
    {
        Require(draws);
        RequireMass(mass);
        var result = new Matrix<double>((int)draws.Lengths[0], 2);
        HighestDensityIntervals(draws, mass, result);
        return result;
    }

    /// <summary>
    /// Computes the highest density interval (HDI) of every parameter in a draws tensor and writes the bounds to the destination.
    /// <para>標本テンソルのすべてのパラメータについて最高密度区間（HDI）を計算し、両端を書き込み先へ書き込みます。</para>
    /// </summary>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="mass">The probability mass of the interval in <c>(0, 1)</c>, such as 0.95. / 区間に含める確率質量（<c>0 &lt; mass &lt; 1</c>。例: 0.95）。</param>
    /// <param name="destination">The <c>dimension × 2</c> destination whose row <c>i</c> receives the lower and upper bounds for parameter <c>i</c>; it may overlap the draws. / 第 <c>i</c> 行にパラメータ <c>i</c> の下端と上端を書き込む <c>次元 × 2</c> の書き込み先（標本と重なっていても構いません）。</param>
    /// <exception cref="ArgumentException"><paramref name="draws"/> has no draws or no chains, or the shape of <paramref name="destination"/> is not <c>dimension × 2</c>. / <paramref name="draws"/> の反復数またはチェーン数が 0 の場合、または <paramref name="destination"/> の形状が <c>次元 × 2</c> でない場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="mass"/> is not in <c>(0, 1)</c>. / <paramref name="mass"/> が <c>(0, 1)</c> の範囲外の場合。</exception>
    public static void HighestDensityIntervals(ReadOnlyTensorSpan<double> draws, double mass, MatrixSpan<double> destination)
    {
        Require(draws);
        RequireMass(mass);
        int dimension = (int)draws.Lengths[0];
        RequireShape(destination, dimension, 2);
        if (dimension == 0)
        {
            return;
        }

        int count = PooledCount(draws), size = checked(dimension * 2);
        double[] rented = ArrayPool<double>.Shared.Rent(checked(count + size));
        try
        {
            Span<double> values = rented.AsSpan(0, count);
            var result = new MatrixSpan<double>(rented.AsSpan(count, size), dimension, 2);
            for (int i = 0; i < dimension; i++)
            {
                Gather(draws, i, values);
                (result[i, 0], result[i, 1]) = HighestDensityIntervalOfUnsorted(values, mass);
            }

            result.CopyTo(destination);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rented);
        }
    }

    // 全チェーンの標本をチェーンの順に連続領域へ集める（Pooled と同じ順序）
    internal static void Gather(ReadOnlyMatrixSpan<double> draws, Span<double> destination)
    {
        int n = draws.Rows;
        for (int c = 0; c < draws.Columns; c++)
        {
            draws.Column(c).CopyTo(destination.Slice(c * n, n));
        }
    }

    internal static int PooledCount(ReadOnlyMatrixSpan<double> draws) => checked(draws.Rows * draws.Columns);

    // values はその場で並べ替える
    internal static (double Lower, double Upper) HighestDensityIntervalOfUnsorted(Span<double> values, double mass)
    {
        XMath.InPlace.Sort(new VectorSpan<double>(values));
        return HighestDensityIntervalOfSorted(values, mass);
    }

    // Chen & Shao (1999): k = ⌊mass·S⌋ として k + 1 個の標本を含む区間 [x₍ⱼ₎, x₍ⱼ₊ₖ₎] のうち最短のもの（同じ幅なら j が最小）。
    // XMath.InPlace.Sort は NaN を末尾に置く
    private static (double Lower, double Upper) HighestDensityIntervalOfSorted(ReadOnlySpan<double> sorted, double mass)
    {
        int count = sorted.Length;
        if (double.IsNaN(sorted[count - 1]))
        {
            return (double.NaN, double.NaN);
        }

        int k = Math.Min((int)Math.Floor(mass * count), count - 1);
        int best = 0;
        (bool Overflows, double Value) bestWidth = Width(sorted[0], sorted[k]);
        for (int j = 1; j + k < count; j++)
        {
            (bool Overflows, double Value) width = Width(sorted[j], sorted[j + k]);
            if (width.Overflows == bestWidth.Overflows ? width.Value < bestWidth.Value : bestWidth.Overflows)
            {
                best = j;
                bestWidth = width;
            }
        }

        return (sorted[best], sorted[best + k]);
    }

    // 差が有限なら元の幅。有限な両端の差がオーバーフローするときは両端とも絶対値が大きく丸めずに半分にできるので、半分の幅を
    // Overflows = true として返す（端点が無限大なら ∞）。Overflows = true の幅は false の幅より常に広い。同じ値（同じ無限大を含む）の幅は 0
    private static (bool Overflows, double Value) Width(double lower, double upper)
    {
        if (lower == upper)
        {
            return (false, 0);
        }

        double width = upper - lower;
        if (double.IsFinite(width))
        {
            return (false, width);
        }

        return (true, double.IsFinite(lower) && double.IsFinite(upper) ? 0.5 * upper - 0.5 * lower : double.PositiveInfinity);
    }

    // GetMatrix(c) は第 c チェーンの [次元 × 反復] 行列で、その第 index 行が第 index パラメータの標本
    private static void Gather(ReadOnlyTensorSpan<double> draws, int index, Span<double> destination)
    {
        int n = (int)draws.Lengths[1];
        for (int c = 0; c < (int)draws.Lengths[2]; c++)
        {
            draws.GetMatrix(c).Row(index).CopyTo(destination.Slice(c * n, n));
        }
    }

    private static int PooledCount(ReadOnlyTensorSpan<double> draws) => checked((int)draws.Lengths[1] * (int)draws.Lengths[2]);

    // E-BFMI: Σ(Eₜ − Eₜ₋₁)² / Σ(Eₜ − Ē)²（要素数 2 未満なら NaN）
    internal static double EnergyFractionOfMissingInformation(ReadOnlyVectorSpan<double> energies)
    {
        int n = energies.Length;
        if (n < 2)
        {
            return double.NaN;
        }

        double mean = 0;
        for (int t = 0; t < n; t++)
        {
            mean += energies[t];
        }

        mean /= n;
        double numerator = 0, denominator = 0;
        for (int t = 0; t < n; t++)
        {
            double centered = energies[t] - mean;
            denominator += centered * centered;
            if (t > 0)
            {
                double step = energies[t] - energies[t - 1];
                numerator += step * step;
            }
        }

        return numerator / denominator;
    }

    internal static double StandardDeviation(ReadOnlySpan<double> values)
    {
        double mean = 0;
        foreach (double v in values)
        {
            mean += v;
        }

        mean /= values.Length;
        double sum = 0;
        foreach (double v in values)
        {
            double c = v - mean;
            sum += c * c;
        }

        return Math.Sqrt(sum / (values.Length - 1));
    }

    internal static double Quantile(double[] values, double probability) => XMath.Quantile(new ReadOnlyVectorSpan<double>(values), probability);

    private static void Require(ReadOnlyMatrixSpan<double> draws)
    {
        if (draws.IsEmpty)
        {
            throw new ArgumentException("The draws must not be empty.", nameof(draws));
        }
    }

    private static void Require(ReadOnlyTensorSpan<double> draws)
    {
        if (draws.Lengths[1] == 0 || draws.Lengths[2] == 0)
        {
            throw new ArgumentException("The draws must contain at least one draw and one chain.", nameof(draws));
        }
    }

    private static void RequireProbabilities(ReadOnlySpan<double> probabilities)
    {
        foreach (double p in probabilities)
        {
            if (!(p >= 0 && p <= 1))
            {
                throw new ArgumentOutOfRangeException(nameof(probabilities), "Each probability must lie in [0, 1].");
            }
        }
    }

    private static void RequireMass(double mass)
    {
        if (!(mass > 0 && mass < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(mass), "The mass must lie in (0, 1).");
        }
    }

    private static void RequireShape(MatrixSpan<double> destination, int rows, int columns)
    {
        if (destination.Rows != rows || destination.Columns != columns)
        {
            throw new ArgumentException($"The destination must have shape {rows} x {columns}.", nameof(destination));
        }
    }

    private static void RequireProbability(double probability)
    {
        if (!(probability > 0 && probability < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(probability), "The probability must lie in (0, 1).");
        }
    }

    private static bool Usable(ReadOnlyMatrixSpan<double> draws, out int half)
    {
        half = draws.Rows / 2;
        if (half < MinimumSplitLength)
        {
            return false;
        }

        double first = draws[0, 0];
        bool constant = true;
        for (int c = 0; c < draws.Columns; c++)
        {
            for (int t = 0; t < draws.Rows; t++)
            {
                double v = draws[t, c];
                if (!double.IsFinite(v))
                {
                    return false;
                }

                constant &= v == first;
            }
        }

        return !constant;
    }

    private static double[] Pooled(ReadOnlyMatrixSpan<double> draws)
    {
        var values = new double[draws.Rows * draws.Columns];
        int k = 0;
        for (int c = 0; c < draws.Columns; c++)
        {
            for (int t = 0; t < draws.Rows; t++)
            {
                values[k++] = draws[t, c];
            }
        }

        return values;
    }

    // 各チェーンを前半・後半に分割した 2M 本の列優先配列（長さ half、奇数行時は中央を除外）
    private static double[] Split(ReadOnlyMatrixSpan<double> draws, int half)
    {
        int n = draws.Rows;
        var split = new double[half * 2 * draws.Columns];
        for (int c = 0; c < draws.Columns; c++)
        {
            int first = 2 * c * half, second = first + half;
            for (int t = 0; t < half; t++)
            {
                split[first + t] = draws[t, c];
                split[second + t] = draws[n - half + t, c];
            }
        }

        return split;
    }

    private static double[] RankNormalize(double[] values)
    {
        int s = values.Length;
        int[] order = new int[s];
        for (int i = 0; i < s; i++)
        {
            order[i] = i;
        }

        double[] keys = (double[])values.Clone();
        Array.Sort(keys, order);
        var z = new double[s];
        int start = 0;
        while (start < s)
        {
            int end = start + 1;
            while (end < s && keys[end] == keys[start])
            {
                end++;
            }

            // 同順位には平均順位（1 始まりの start + 1, …, end の平均）を割り当てる
            double rank = (start + 1 + end) / 2.0;
            double normal = XMath.Special.InverseNormalCdf((rank - 0.375) / (s + 0.25));
            for (int i = start; i < end; i++)
            {
                z[order[i]] = normal;
            }

            start = end;
        }

        return z;
    }

    private static double SplitRHatCore(double[] split, int n)
    {
        int m = split.Length / n;
        Moments(split, n, m, out double within, out double betweenOverN, out _);
        double varPlus = (n - 1.0) / n * within + betweenOverN;
        return Math.Sqrt(varPlus / within);
    }

    // チェーン内分散 W、チェーン間分散 B/N、および各チェーンの平均を計算する
    private static void Moments(double[] split, int n, int m, out double within, out double betweenOverN, out double[] means)
    {
        means = new double[m];
        within = 0;
        for (int c = 0; c < m; c++)
        {
            ReadOnlySpan<double> chain = split.AsSpan(c * n, n);
            double mean = 0;
            foreach (double v in chain)
            {
                mean += v;
            }

            mean /= n;
            double sum = 0;
            foreach (double v in chain)
            {
                double centered = v - mean;
                sum += centered * centered;
            }

            means[c] = mean;
            within += sum / (n - 1);
        }

        within /= m;
        double grand = 0;
        foreach (double v in means)
        {
            grand += v;
        }

        grand /= m;
        double between = 0;
        foreach (double v in means)
        {
            between += (v - grand) * (v - grand);
        }

        betweenOverN = m > 1 ? between / (m - 1) : 0;
    }

    private static double IndicatorEffectiveSampleSize(ReadOnlyMatrixSpan<double> draws, int half, double threshold)
    {
        double[] split = Split(draws, half);
        bool anyBelow = false, anyAbove = false;
        for (int i = 0; i < split.Length; i++)
        {
            split[i] = split[i] <= threshold ? 1 : 0;
            anyBelow |= split[i] == 1;
            anyAbove |= split[i] == 0;
        }

        return anyBelow && anyAbove ? EffectiveSampleSizeCore(split, half) : double.NaN;
    }

    private static double EffectiveSampleSizeCore(double[] split, int n)
    {
        int m = split.Length / n;
        Moments(split, n, m, out _, out double betweenOverN, out double[] means);
        var centered = new Matrix<double>(n, m);
        for (int c = 0; c < m; c++)
        {
            for (int t = 0; t < n; t++)
            {
                centered[t, c] = split[c * n + t] - means[c];
            }
        }

        // チェーンごとの自己共分散 γ̂ₘ(t)（長さ n で割る）の、チェーンについての平均
        Matrix<double> sums = XMath.ColumnAutoCorrelations<double>(centered, n - 1);
        var autocovariance = new double[n];
        for (int t = 0; t < n; t++)
        {
            double sum = 0;
            for (int c = 0; c < m; c++)
            {
                sum += sums[t, c];
            }

            autocovariance[t] = sum / ((double)m * n);
        }

        double meanVariance = autocovariance[0] * n / (n - 1.0);
        double varPlus = meanVariance * (n - 1.0) / n + betweenOverN;
        if (!(varPlus > 0))
        {
            return double.NaN;
        }

        double Rho(int t) => t == 0 ? 1 : 1 - (meanVariance - autocovariance[t]) / varPlus;

        // Geyer の初期正列: 組 P_k = ρ̂(2k) + ρ̂(2k+1) が正の間だけ累積し、初期単調列として非増加に補正する。
        // 終了時の組（非正またはラグ n − 2 到達）は総和に含めず、その偶数項のみを加算する（非正時は正の場合のみ）
        double first = Rho(0) + Rho(1);
        double total = first, previous = first, extra = 0;
        if (first > 0 && n - 2 >= 3)
        {
            for (int k = 1; ; k++)
            {
                double even = Rho(2 * k);
                double pair = even + Rho(2 * k + 1);
                if (!(pair > 0) || 2 * k + 3 > n - 2)
                {
                    extra = pair >= 0 ? even : Math.Max(even, 0);
                    break;
                }

                previous = Math.Min(previous, pair);
                total += previous;
            }
        }

        long size = (long)n * m;
        double tau = Math.Max(-1 + 2 * total + extra, 1 / Math.Log10(size));
        return size / tau;
    }
}
