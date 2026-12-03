using System.Buffers;
using Tuna.LinearAlgebra;

namespace Tuna.Probabilistic.Inference;

/// <summary>
/// Estimates and compares the out-of-sample predictive accuracy of models from pointwise log-likelihood values evaluated at posterior draws.
/// <para>事後標本で評価した点毎の対数尤度から、モデルの未知データに対する予測性能を推定・比較します。</para>
/// </summary>
/// <remarks>
/// <para>
/// The log-likelihood is a 3D tensor with shape <c>[observation, draw, chain]</c>, whose element <c>(i, t, c)</c> is <c>log p(yᵢ | θ)</c> at draw <c>t</c> of chain <c>c</c>.
/// The draw and chain axes follow <see cref="SamplingResult.Draws"/>, and the methods depend on neither the model nor the sampler.
/// </para>
/// <para>
/// 対数尤度は形状 <c>[観測, 反復, チェーン]</c> の 3 階テンソルで、要素 <c>(i, t, c)</c> は第 <c>c</c> チェーンの第 <c>t</c> 標本における <c>log p(yᵢ | θ)</c> です。
/// 反復とチェーンの軸は <see cref="SamplingResult.Draws"/> と揃えてあり、各メソッドはモデルにもサンプラーにも依存しません。
/// </para>
/// </remarks>
/// <seealso href="https://doi.org/10.1007/s11222-016-9696-4">Vehtari, Gelman and Gabry (2017)</seealso>
public static class ModelEvaluation
{
    /// <summary>
    /// Estimates the expected log pointwise predictive density by Pareto smoothed importance sampling leave-one-out cross-validation (PSIS-LOO).
    /// <para>パレート平滑化重要度サンプリングによる一個抜き交差検証（PSIS-LOO）で、期待対数点毎予測密度を推定します。</para>
    /// </summary>
    /// <param name="logLikelihood">The pointwise log-likelihood with shape <c>[observation, draw, chain]</c>. / 形状 <c>[観測, 反復, チェーン]</c> の点毎の対数尤度。</param>
    /// <returns>The PSIS-LOO estimate with the Pareto shape of each observation. / 観測ごとのパレート形状を含む PSIS-LOO の推定結果。</returns>
    /// <remarks>
    /// <para>
    /// For each observation, the importance ratios <c>1 / p(yᵢ | θˢ)</c> are smoothed by <see cref="ParetoSmoothedImportanceSampling"/>.
    /// The relative effective sample size is that of the likelihood <c>p(yᵢ | θˢ)</c> computed by <see cref="ConvergenceDiagnostics.EffectiveSampleSize"/> divided by <c>S</c>, so it accounts for autocorrelation within chains; 1 is used when it is unavailable (for example, fewer than 8 draws per chain or a constant likelihood).
    /// The result is invariant to adding a constant to the log-likelihood of an observation, except for the corresponding shift of the pointwise values.
    /// An observation whose log-likelihood contains <see cref="double.NaN"/> or an infinity yields <see cref="double.NaN"/> pointwise values and Pareto shape.
    /// </para>
    /// <para>
    /// 観測ごとに、重要度比 <c>1 / p(yᵢ | θˢ)</c> を <see cref="ParetoSmoothedImportanceSampling"/> で平滑化します。
    /// 相対有効標本数には、尤度 <c>p(yᵢ | θˢ)</c> に対する <see cref="ConvergenceDiagnostics.EffectiveSampleSize"/> を <c>S</c> で割った値を使うので、チェーン内の自己相関が反映されます。求められない場合（チェーンごとの標本が 8 未満、尤度が一定など）は 1 を使います。
    /// ある観測の対数尤度に定数を加えても、その観測の点毎の値が同じだけシフトするほかは結果が変わりません。
    /// 対数尤度に <see cref="double.NaN"/> または無限大を含む観測は、点毎の値とパレート形状が <see cref="double.NaN"/> になります。
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="logLikelihood"/> is empty. / <paramref name="logLikelihood"/> が空の場合。</exception>
    /// <exception cref="OverflowException">Twice the total number of draws (draws × chains) exceeds <see cref="Array.MaxLength"/>. / 標本の総数（反復数 × チェーン数）の 2 倍が <see cref="Array.MaxLength"/> を超える場合。</exception>
    public static LeaveOneOutResult LeaveOneOut(ReadOnlyTensorSpan<double> logLikelihood)
    {
        RequireNonEmpty(logLikelihood);
        int size = SampleCount(logLikelihood, 2);
        return LeaveOneOutCore(logLikelihood, size, default, computeRelativeEfficiency: true);
    }

    /// <summary>
    /// Estimates the expected log pointwise predictive density by PSIS-LOO using the specified relative effective sample sizes.
    /// <para>指定した相対有効標本数を使い、PSIS-LOO で期待対数点毎予測密度を推定します。</para>
    /// </summary>
    /// <param name="logLikelihood">The pointwise log-likelihood with shape <c>[observation, draw, chain]</c>. / 形状 <c>[観測, 反復, チェーン]</c> の点毎の対数尤度。</param>
    /// <param name="relativeEffectiveSampleSizes">The relative effective sample size <c>R_eff</c> of each observation (for example, all 1 for independent draws). / 観測ごとの相対有効標本数 <c>R_eff</c>（独立な標本ならすべて 1 など）。</param>
    /// <returns>The PSIS-LOO estimate with the Pareto shape of each observation. / 観測ごとのパレート形状を含む PSIS-LOO の推定結果。</returns>
    /// <remarks>
    /// <para>Apart from the relative effective sample sizes, this method behaves like <see cref="LeaveOneOut(ReadOnlyTensorSpan{double})"/>.</para>
    /// <para>相対有効標本数のほかは <see cref="LeaveOneOut(ReadOnlyTensorSpan{double})"/> と同じです。</para>
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="logLikelihood"/> is empty, or the length of <paramref name="relativeEffectiveSampleSizes"/> differs from the number of observations. / <paramref name="logLikelihood"/> が空の場合、または <paramref name="relativeEffectiveSampleSizes"/> の長さが観測数と異なる場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">A relative effective sample size is not positive and finite. / 相対有効標本数に正の有限値でない値がある場合。</exception>
    /// <exception cref="OverflowException">Twice the total number of draws (draws × chains) exceeds <see cref="Array.MaxLength"/>. / 標本の総数（反復数 × チェーン数）の 2 倍が <see cref="Array.MaxLength"/> を超える場合。</exception>
    public static LeaveOneOutResult LeaveOneOut(ReadOnlyTensorSpan<double> logLikelihood, ReadOnlyVectorSpan<double> relativeEffectiveSampleSizes)
    {
        RequireNonEmpty(logLikelihood);
        int size = SampleCount(logLikelihood, 2);
        if (relativeEffectiveSampleSizes.Length != (int)logLikelihood.Lengths[0])
        {
            throw new ArgumentException("The relative effective sample sizes must have one value per observation.", nameof(relativeEffectiveSampleSizes));
        }

        for (int i = 0; i < relativeEffectiveSampleSizes.Length; i++)
        {
            ParetoSmoothedImportanceSampling.RequireRelativeEffectiveSampleSize(relativeEffectiveSampleSizes[i], nameof(relativeEffectiveSampleSizes));
        }

        return LeaveOneOutCore(logLikelihood, size, relativeEffectiveSampleSizes, computeRelativeEfficiency: false);
    }

    /// <summary>
    /// Computes the widely applicable information criterion (WAIC) on the elpd scale.
    /// <para>広く使える情報量規準（WAIC）を elpd の尺度で計算します。</para>
    /// </summary>
    /// <param name="logLikelihood">The pointwise log-likelihood with shape <c>[observation, draw, chain]</c>. / 形状 <c>[観測, 反復, チェーン]</c> の点毎の対数尤度。</param>
    /// <returns>The WAIC estimate <c>elpd_waic = lppd − p_waic</c>. / WAIC による推定値 <c>elpd_waic = lppd − p_waic</c>。</returns>
    /// <remarks>
    /// <para>
    /// WAIC is provided as a supplement; prefer <see cref="LeaveOneOut(ReadOnlyTensorSpan{double})"/>, which is more robust with weak priors or influential observations and diagnoses unreliable estimates.
    /// With a single draw, the sample variance and therefore every value is <see cref="double.NaN"/>.
    /// An observation whose log-likelihood contains <see cref="double.NaN"/> or an infinity yields <see cref="double.NaN"/> pointwise values.
    /// </para>
    /// <para>
    /// WAIC は補助として提供しています。弱い事前分布や影響の大きい観測に対して頑健で、信頼できない推定を診断できる <see cref="LeaveOneOut(ReadOnlyTensorSpan{double})"/> の利用を推奨します。
    /// 標本が 1 つの場合は標本分散が求められないため、すべての値が <see cref="double.NaN"/> になります。
    /// 対数尤度に <see cref="double.NaN"/> または無限大を含む観測は、点毎の値が <see cref="double.NaN"/> になります。
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="logLikelihood"/> is empty. / <paramref name="logLikelihood"/> が空の場合。</exception>
    /// <exception cref="OverflowException">The total number of draws (draws × chains) exceeds <see cref="Array.MaxLength"/>. / 標本の総数（反復数 × チェーン数）が <see cref="Array.MaxLength"/> を超える場合。</exception>
    public static WaicResult Waic(ReadOnlyTensorSpan<double> logLikelihood)
    {
        RequireNonEmpty(logLikelihood);
        int observations = (int)logLikelihood.Lengths[0], size = SampleCount(logLikelihood, 1);
        var pointwise = new double[observations];
        var penalty = new double[observations];
        double logSize = Math.Log(size);
        int blockLength = BlockLength(observations, size);
        double[] block = ArrayPool<double>.Shared.Rent(blockLength * size);
        try
        {
            for (int first = 0; first < observations; first += blockLength)
            {
                int count = Math.Min(blockLength, observations - first);
                GatherBlock(logLikelihood, first, count, block);
                for (int k = 0; k < count; k++)
                {
                    int i = first + k;
                    ReadOnlySpan<double> values = block.AsSpan(k * size, size);
                    if (!IsFinite(values))
                    {
                        pointwise[i] = penalty[i] = double.NaN;
                        continue;
                    }

                    // lppd − p_waic は観測内の最大値を引いた尺度で求めてから最大値を戻す（共通の大きな定数による丸めを避ける）。
                    // 最大値との差がオーバーフローする標本は exp で 0 になり、lppd への寄与も無視できる
                    double max = Max(values), exponentials = 0;
                    foreach (double v in values)
                    {
                        exponentials += Math.Exp(v - max);
                    }

                    penalty[i] = UnbiasedVariance(values);
                    pointwise[i] = max + (Math.Log(exponentials) - logSize - penalty[i]);
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(block);
        }

        return new WaicResult(pointwise, penalty);
    }

    /// <summary>
    /// Compares the PSIS-LOO estimates of two models fitted to the same observations.
    /// <para>同じ観測に当てはめた 2 つのモデルの PSIS-LOO の推定値を比較します。</para>
    /// </summary>
    /// <param name="first">The estimate of the first model. / 1 つ目のモデルの推定結果。</param>
    /// <param name="second">The estimate of the second model. / 2 つ目のモデルの推定結果。</param>
    /// <returns>The sum and standard error of the pointwise elpd differences (<c>first − second</c>). / 観測ごとの elpd の差（<c>first − second</c>）の合計と標準誤差。</returns>
    /// <remarks>
    /// <para>
    /// The standard error can be underestimated when there are few observations (fewer than about 100), when the models make similar predictions (an absolute difference below about 4), or when the models are misspecified with outliers (Sivula et al. 2022).
    /// The observations must be in the same order in both estimates.
    /// </para>
    /// <para>
    /// 観測が少ない場合（おおよそ 100 未満）、モデルの予測が似ている場合（差の絶対値がおおよそ 4 未満）、外れ値のある誤指定のモデルの場合には、標準誤差が過小評価されやすくなります（Sivula et al. 2022）。
    /// 両方の推定結果で観測の並びが同じである必要があります。
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException"><paramref name="first"/> or <paramref name="second"/> is <see langword="null"/>. / <paramref name="first"/> または <paramref name="second"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException">The estimates have different numbers of observations. / 推定結果の観測数が異なる場合。</exception>
    /// <seealso href="https://arxiv.org/abs/2008.10296">Sivula et al. (2022)</seealso>
    public static ModelComparison Compare(LeaveOneOutResult first, LeaveOneOutResult second) => CompareCore(first, second);

    /// <summary>
    /// Compares the WAIC estimates of two models fitted to the same observations.
    /// <para>同じ観測に当てはめた 2 つのモデルの WAIC の推定値を比較します。</para>
    /// </summary>
    /// <param name="first">The estimate of the first model. / 1 つ目のモデルの推定結果。</param>
    /// <param name="second">The estimate of the second model. / 2 つ目のモデルの推定結果。</param>
    /// <returns>The sum and standard error of the pointwise elpd differences (<c>first − second</c>). / 観測ごとの elpd の差（<c>first − second</c>）の合計と標準誤差。</returns>
    /// <remarks>
    /// <para>The same caveats on the standard error apply as for <see cref="Compare(LeaveOneOutResult, LeaveOneOutResult)"/>.</para>
    /// <para>標準誤差の注意点は <see cref="Compare(LeaveOneOutResult, LeaveOneOutResult)"/> と同じです。</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException"><paramref name="first"/> or <paramref name="second"/> is <see langword="null"/>. / <paramref name="first"/> または <paramref name="second"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException">The estimates have different numbers of observations. / 推定結果の観測数が異なる場合。</exception>
    public static ModelComparison Compare(WaicResult first, WaicResult second) => CompareCore(first, second);

    internal static double Sum(ReadOnlySpan<double> values)
    {
        double sum = 0;
        foreach (double v in values)
        {
            sum += v;
        }

        if (double.IsFinite(sum) || !IsFinite(values))
        {
            return sum;
        }

        // 有限の値の途中の和だけがオーバーフローした場合は、2^-k 倍（k = ⌈log₂ n⌉ + 1、途中の和が最大値を超えない）して足し直す。
        // 2 のべきの倍率なので、非正規化数にならない限り丸めは増えない
        int k = System.Numerics.BitOperations.Log2((uint)(values.Length - 1)) + 2;
        double scale = Math.ScaleB(1, -k);
        sum = 0;
        foreach (double v in values)
        {
            sum += v * scale;
        }

        return Math.ScaleB(sum, k);
    }

    // √(n · V)（V は不偏標本分散。n = 1 では NaN）
    internal static double StandardErrorOfSum(ReadOnlySpan<double> values) => Math.Sqrt(values.Length * UnbiasedVariance(values));

    // 不偏標本分散。値域が有限なら最初の値を引いた尺度で求め、大きな共通の定数を含む値の平均で小さな差が丸め落ちるのを避ける
    // （最初の値なら符号を反転した列でもビット単位で同じ分散になる）。値域がオーバーフローする場合は元の尺度で求める
    // （基準値との差が ±∞ になり平均と打ち消し合って NaN になるのを避ける。分散は +∞）
    internal static double UnbiasedVariance(ReadOnlySpan<double> values)
    {
        double max = double.NegativeInfinity, min = double.PositiveInfinity;
        foreach (double v in values)
        {
            max = Math.Max(max, v);
            min = Math.Min(min, v);
        }

        double reference = double.IsFinite(max - min) ? values[0] : 0, sum = 0;
        foreach (double v in values)
        {
            sum += v - reference;
        }

        double mean = sum / values.Length, squares = 0;
        foreach (double v in values)
        {
            double centered = v - reference - mean;
            squares += centered * centered;
        }

        return squares / (values.Length - 1);
    }

    private static ModelComparison CompareCore(PredictiveAccuracyResult first, PredictiveAccuracyResult second)
    {
        ArgumentNullException.ThrowIfNull(first);
        ArgumentNullException.ThrowIfNull(second);
        if (first.ObservationCount != second.ObservationCount)
        {
            throw new ArgumentException("The estimates must have the same number of observations.", nameof(second));
        }

        int n = first.ObservationCount;
        var differences = new double[n];
        ReadOnlyVectorSpan<double> a = first.PointwiseExpectedLogPredictiveDensity, b = second.PointwiseExpectedLogPredictiveDensity;
        for (int i = 0; i < n; i++)
        {
            differences[i] = a[i] - b[i];
        }

        // モデルごとの合計を丸めてから引くと差が失われるので、観測ごとの差を合計する
        return new ModelComparison(Sum(differences), StandardErrorOfSum(differences));
    }

    private static LeaveOneOutResult LeaveOneOutCore(ReadOnlyTensorSpan<double> logLikelihood, int size, ReadOnlyVectorSpan<double> relativeEffectiveSampleSizes, bool computeRelativeEfficiency)
    {
        int observations = (int)logLikelihood.Lengths[0], draws = (int)logLikelihood.Lengths[1], chains = (int)logLikelihood.Lengths[2];
        var pointwise = new double[observations];
        var penalty = new double[observations];
        var shapes = new double[observations];
        var efficiencies = new double[observations];
        double logSize = Math.Log(size);
        int blockLength = BlockLength(observations, size);
        double[] block = ArrayPool<double>.Shared.Rent(blockLength * size);
        double[] work = ArrayPool<double>.Shared.Rent(2 * size);
        int[] order = ArrayPool<int>.Shared.Rent(size);
        try
        {
            Span<double> weights = work.AsSpan(0, size), keys = work.AsSpan(size, size);
            for (int first = 0; first < observations; first += blockLength)
            {
                int count = Math.Min(blockLength, observations - first);
                GatherBlock(logLikelihood, first, count, block);
                for (int k = 0; k < count; k++)
                {
                    int i = first + k;
                    ReadOnlySpan<double> values = block.AsSpan(k * size, size);
                    if (!IsFinite(values))
                    {
                        pointwise[i] = penalty[i] = shapes[i] = double.NaN;
                        efficiencies[i] = computeRelativeEfficiency ? double.NaN : relativeEffectiveSampleSizes[i];
                        continue;
                    }

                    double max = Max(values);
                    double efficiency = computeRelativeEfficiency
                        ? RelativeEfficiency(values, max, weights, draws, chains)
                        : relativeEffectiveSampleSizes[i];
                    for (int s = 0; s < size; s++)
                    {
                        weights[s] = -values[s];
                    }

                    shapes[i] = ParetoSmoothedImportanceSampling.SmoothCore(weights, keys, order.AsSpan(0, size), efficiency);

                    // lppd と elpd は観測内の最大値を引いた尺度で求めて差を取り、elpd を返すときに最大値を戻す
                    // （大きな共通の定数を含む値を丸めてから引くと p_loo が失われる）。値域がオーバーフローする場合は、
                    // 最大値を引いた尺度では elpd を表せないことがあるので元の尺度で求める
                    double reference = double.IsFinite(max - Min(values)) ? max : 0;
                    for (int s = 0; s < size; s++)
                    {
                        keys[s] = values[s] - reference;
                        weights[s] += keys[s];
                    }

                    double elpd = ParetoSmoothedImportanceSampling.LogSumExp(weights);
                    pointwise[i] = reference + elpd;
                    penalty[i] = ParetoSmoothedImportanceSampling.LogSumExp(keys) - logSize - elpd;
                    efficiencies[i] = efficiency;
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(block);
            ArrayPool<double>.Shared.Return(work);
            ArrayPool<int>.Shared.Return(order);
        }

        return new LeaveOneOutResult(pointwise, penalty, shapes, efficiencies, size);
    }

    // 尤度 exp(ℓ − max ℓ)（定数倍は有効標本数を変えない）の有効標本数 / S。求められなければ 1
    private static double RelativeEfficiency(ReadOnlySpan<double> logLikelihood, double max, Span<double> work, int draws, int chains)
    {
        for (int s = 0; s < logLikelihood.Length; s++)
        {
            work[s] = Math.Exp(logLikelihood[s] - max);
        }

        double ess = ConvergenceDiagnostics.EffectiveSampleSize(new ReadOnlyMatrixSpan<double>(work, draws, chains));
        return double.IsNaN(ess) ? 1 : ess / logLikelihood.Length;
    }

    // 一度に写す観測の数（作業領域がおおよそ 1 MiB に収まる範囲で最大 32）
    private static int BlockLength(int observations, int size) => Math.Clamp((1 << 17) / size, 1, Math.Min(32, observations));

    // 観測 first から count 個の対数尤度を、観測ごとに長さ S の連続区間（チェーンごとに連結した 反復 × チェーン の列優先）として写す。
    // 観測の軸がふつう最も速く変化するので、反復とチェーンを外側にして読み出しを連続させる
    private static void GatherBlock(ReadOnlyTensorSpan<double> logLikelihood, int first, int count, Span<double> block)
    {
        int draws = (int)logLikelihood.Lengths[1], chains = (int)logLikelihood.Lengths[2], size = draws * chains;
        for (int c = 0; c < chains; c++)
        {
            for (int t = 0; t < draws; t++)
            {
                ReadOnlyVectorSpan<double> column = logLikelihood.GetVector(t, c);
                int offset = c * draws + t;
                for (int k = 0; k < count; k++)
                {
                    block[k * size + offset] = column[first + k];
                }
            }
        }
    }

    private static double Max(ReadOnlySpan<double> values)
    {
        double max = double.NegativeInfinity;
        foreach (double v in values)
        {
            max = Math.Max(max, v);
        }

        return max;
    }

    private static double Min(ReadOnlySpan<double> values)
    {
        double min = double.PositiveInfinity;
        foreach (double v in values)
        {
            min = Math.Min(min, v);
        }

        return min;
    }

    // 標本数 S = 反復数 × チェーン数。作業領域 multiplier × S を配列で表せなければ OverflowException
    private static int SampleCount(ReadOnlyTensorSpan<double> logLikelihood, int multiplier)
    {
        long size = (long)logLikelihood.Lengths[1] * logLikelihood.Lengths[2];
        ParetoSmoothedImportanceSampling.RequireWorkLength(size, multiplier);
        return (int)size;
    }

    private static bool IsFinite(ReadOnlySpan<double> values)
    {
        foreach (double v in values)
        {
            if (!double.IsFinite(v))
            {
                return false;
            }
        }

        return true;
    }

    private static void RequireNonEmpty(ReadOnlyTensorSpan<double> logLikelihood)
    {
        if (logLikelihood.IsEmpty)
        {
            throw new ArgumentException("The log-likelihood must not be empty.", nameof(logLikelihood));
        }
    }
}
