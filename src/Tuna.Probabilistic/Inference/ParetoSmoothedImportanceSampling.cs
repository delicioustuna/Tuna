using System.Buffers;
using Tuna.LinearAlgebra;

namespace Tuna.Probabilistic.Inference;

/// <summary>
/// Provides Pareto smoothed importance sampling (PSIS), which stabilizes importance weights and diagnoses their reliability with the estimated Pareto shape <c>k̂</c>.
/// <para>重要度の重みを安定化し、推定したパレート形状 <c>k̂</c> で信頼性を診断する、パレート平滑化重要度サンプリング（PSIS）を提供します。</para>
/// </summary>
/// <remarks>
/// <para>
/// Of the <c>S</c> importance ratios, the <c>M = ⌊min(S / 5, 3√(S / R_eff))⌋</c> largest are replaced by the expected order statistics of a generalized Pareto distribution fitted to their exceedances over the next largest ratio.
/// The fit uses the Zhang–Stephens estimator with a weakly informative prior that shrinks the shape toward 0.5.
/// Smoothed ratios are truncated at the largest raw ratio, and the weights are normalized so that their exponentials sum to 1.
/// The draws may come from several Markov chains; their autocorrelation enters only through the relative effective sample size <c>R_eff</c>.
/// </para>
/// <para>
/// <c>S</c> 個の重要度比のうち大きい方から <c>M = ⌊min(S / 5, 3√(S / R_eff))⌋</c> 個を、その次に大きい比からの超過量に当てはめた一般化パレート分布の期待順序統計量で置き換えます。
/// 当てはめには、形状を 0.5 へ寄せる弱情報事前分布を加えた Zhang–Stephens の推定量を使います。
/// 平滑化した比は元の比の最大値で打ち切り、重みの指数の和が 1 になるよう正規化します。
/// 標本は複数のマルコフ連鎖から得たものでもよく、自己相関は相対有効標本数 <c>R_eff</c> を通してだけ反映されます。
/// </para>
/// </remarks>
/// <seealso href="https://jmlr.org/papers/v25/19-556.html">Vehtari et al. (2024)</seealso>
/// <seealso href="https://doi.org/10.1198/tech.2009.08017">Zhang and Stephens (2009)</seealso>
public static class ParetoSmoothedImportanceSampling
{
    private const int MinimumTailLength = 5;
    private const int StackLimit = 256;

    // 形状の弱情報事前分布（Vehtari et al. 2024）: k = 0.5 に置いた 10 個の擬似観測
    private const double PriorCount = 10;
    private const double PriorShape = 0.5;

    /// <summary>
    /// Smooths the specified log importance ratios and writes the normalized log weights to the destination.
    /// <para>指定した対数重要度比を平滑化し、正規化した対数重みを出力先に書き込みます。</para>
    /// </summary>
    /// <param name="logRatios">The log importance ratios <c>log(p(θˢ) / q(θˢ))</c>, up to an additive constant. / 定数差を除いた対数重要度比 <c>log(p(θˢ) / q(θˢ))</c>。</param>
    /// <param name="destination">The destination for the normalized log weights, whose exponentials sum to 1. / 指数の和が 1 になる正規化した対数重みの出力先。</param>
    /// <param name="relativeEffectiveSampleSize">The relative effective sample size <c>R_eff = S_eff / S</c> of the draws, used to choose the tail length. / 裾の長さを決めるのに使う、標本の相対有効標本数 <c>R_eff = S_eff / S</c>。</param>
    /// <returns>The estimated Pareto shape <c>k̂</c>; <see cref="double.NegativeInfinity"/> when the largest ratios are all equal (bounded weights), or <see cref="double.NaN"/> when it cannot be estimated. / 推定したパレート形状 <c>k̂</c>。大きい方の比がすべて等しい（重みが有界な）場合は <see cref="double.NegativeInfinity"/>、推定できない場合は <see cref="double.NaN"/>。</returns>
    /// <remarks>
    /// <para>
    /// The shape cannot be estimated when the tail has fewer than 5 ratios (about <c>S &lt; 25</c>) or when the ratios just above the cutoff are too heavily tied; the weights are then normalized without smoothing.
    /// When <paramref name="logRatios"/> contains <see cref="double.NaN"/> or <see cref="double.PositiveInfinity"/>, or all ratios are <see cref="double.NegativeInfinity"/>, the destination is filled with <see cref="double.NaN"/>.
    /// A ratio of <see cref="double.NegativeInfinity"/>, or one whose difference from the largest ratio overflows, receives a weight of 0 (a log weight of <see cref="double.NegativeInfinity"/>) and is excluded from the tail; if fewer than <c>M + 1</c> other ratios remain, the tail is shortened accordingly.
    /// The ratios are copied before writing, so <paramref name="destination"/> may overlap <paramref name="logRatios"/>, including in-place use.
    /// </para>
    /// <para>
    /// 裾の比が 5 個未満（おおよそ <c>S &lt; 25</c>）の場合や、打ち切り点の直上の比に同じ値が多すぎる場合は形状を推定できず、平滑化せずに正規化だけを行います。
    /// <paramref name="logRatios"/> に <see cref="double.NaN"/> や <see cref="double.PositiveInfinity"/> が含まれる場合、またはすべてが <see cref="double.NegativeInfinity"/> の場合は、出力先を <see cref="double.NaN"/> で埋めます。
    /// <see cref="double.NegativeInfinity"/> の比と、最大の比との差がオーバーフローする比は重み 0（対数重み <see cref="double.NegativeInfinity"/>）になり、裾には含めません。残りの比が <c>M + 1</c> 個未満の場合は、その個数に合わせて裾を短くします。
    /// 比を複製してから書き込むので、<paramref name="destination"/> は <paramref name="logRatios"/> と重なっていても構いません（インプレースでの利用を含む）。
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="destination"/> has a different length from <paramref name="logRatios"/>. / <paramref name="destination"/> の長さが <paramref name="logRatios"/> と異なる場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="relativeEffectiveSampleSize"/> is not positive and finite. / <paramref name="relativeEffectiveSampleSize"/> が正の有限値でない場合。</exception>
    /// <exception cref="OverflowException">Twice the length of <paramref name="logRatios"/> exceeds <see cref="Array.MaxLength"/>. / <paramref name="logRatios"/> の長さの 2 倍が <see cref="Array.MaxLength"/> を超える場合。</exception>
    public static double Smooth(ReadOnlyVectorSpan<double> logRatios, VectorSpan<double> destination, double relativeEffectiveSampleSize = 1)
    {
        if (destination.Length != logRatios.Length)
        {
            throw new ArgumentException("The destination must have the same length as the log ratios.", nameof(destination));
        }

        RequireRelativeEffectiveSampleSize(relativeEffectiveSampleSize, nameof(relativeEffectiveSampleSize));
        int size = logRatios.Length;
        if (size == 0)
        {
            return double.NaN;
        }

        RequireWorkLength(size, 2);
        double[] rented = ArrayPool<double>.Shared.Rent(2 * size);
        int[] order = ArrayPool<int>.Shared.Rent(size);
        try
        {
            Span<double> values = rented.AsSpan(0, size);
            logRatios.CopyTo(values);
            double shape = SmoothCore(values, rented.AsSpan(size, size), order.AsSpan(0, size), relativeEffectiveSampleSize);
            new ReadOnlyVectorSpan<double>(values).CopyTo(destination);
            return shape;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rented);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    /// <summary>
    /// Smooths the specified log importance ratios and returns the normalized log weights in a new vector.
    /// <para>指定した対数重要度比を平滑化し、正規化した対数重みを新しいベクトルで返します。</para>
    /// </summary>
    /// <param name="logRatios">The log importance ratios <c>log(p(θˢ) / q(θˢ))</c>, up to an additive constant. / 定数差を除いた対数重要度比 <c>log(p(θˢ) / q(θˢ))</c>。</param>
    /// <param name="paretoShape">When this method returns, the estimated Pareto shape <c>k̂</c> (see <see cref="Smooth(ReadOnlyVectorSpan{double}, VectorSpan{double}, double)"/>). / 推定したパレート形状 <c>k̂</c>（<see cref="Smooth(ReadOnlyVectorSpan{double}, VectorSpan{double}, double)"/> を参照）。</param>
    /// <param name="relativeEffectiveSampleSize">The relative effective sample size <c>R_eff = S_eff / S</c> of the draws, used to choose the tail length. / 裾の長さを決めるのに使う、標本の相対有効標本数 <c>R_eff = S_eff / S</c>。</param>
    /// <returns>A new vector of normalized log weights whose exponentials sum to 1. / 指数の和が 1 になる正規化した対数重みを格納した新しいベクトル。</returns>
    /// <remarks>
    /// <para>Apart from allocating the output vector, this method behaves like <see cref="Smooth(ReadOnlyVectorSpan{double}, VectorSpan{double}, double)"/>.</para>
    /// <para>出力ベクトルを新規確保するほかは <see cref="Smooth(ReadOnlyVectorSpan{double}, VectorSpan{double}, double)"/> と同じです。</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="relativeEffectiveSampleSize"/> is not positive and finite. / <paramref name="relativeEffectiveSampleSize"/> が正の有限値でない場合。</exception>
    /// <exception cref="OverflowException">Twice the length of <paramref name="logRatios"/> exceeds <see cref="Array.MaxLength"/>. / <paramref name="logRatios"/> の長さの 2 倍が <see cref="Array.MaxLength"/> を超える場合。</exception>
    public static Vector<double> Smooth(ReadOnlyVectorSpan<double> logRatios, out double paretoShape, double relativeEffectiveSampleSize = 1)
    {
        RequireRelativeEffectiveSampleSize(relativeEffectiveSampleSize, nameof(relativeEffectiveSampleSize));
        RequireWorkLength(logRatios.Length, 2);
        var result = new Vector<double>(logRatios.Length);
        paretoShape = Smooth(logRatios, result, relativeEffectiveSampleSize);
        return result;
    }

    /// <summary>
    /// Gets the sample-size-dependent threshold above which the estimated Pareto shape indicates an unreliable importance sampling estimate.
    /// <para>推定したパレート形状がこれを超えると重要度サンプリングの推定値が信頼できないと判断する、標本数に応じたしきい値を取得します。</para>
    /// </summary>
    /// <param name="sampleCount">The total number of draws <c>S</c>. / 標本の総数 <c>S</c>。</param>
    /// <returns><c>min(1 − 1 / log₁₀ S, 0.7)</c>. / <c>min(1 − 1 / log₁₀ S, 0.7)</c>。</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="sampleCount"/> is less than 1. / <paramref name="sampleCount"/> が 1 未満の場合。</exception>
    public static double ParetoShapeThreshold(int sampleCount)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(sampleCount, 1);
        return Math.Min(1 - 1 / Math.Log10(sampleCount), 0.7);
    }

    internal static void RequireRelativeEffectiveSampleSize(double value, string name)
    {
        if (!(value > 0 && double.IsFinite(value)))
        {
            throw new ArgumentOutOfRangeException(name, "The relative effective sample size must be positive and finite.");
        }
    }

    // 標本数 S に対する作業領域 multiplier × S を配列で表せることを確かめる
    internal static void RequireWorkLength(long sampleCount, int multiplier)
    {
        if (sampleCount > Array.MaxLength / multiplier)
        {
            throw new OverflowException("The number of draws is too large for the work area.");
        }
    }

    // values の対数比をその場で正規化した対数重みに置き換え、k̂ を返す（keys と order は長さ S の作業領域）
    internal static double SmoothCore(Span<double> values, Span<double> keys, Span<int> order, double relativeEffectiveSampleSize)
    {
        int size = values.Length;
        double max = double.NegativeInfinity;
        foreach (double v in values)
        {
            if (double.IsNaN(v) || v == double.PositiveInfinity)
            {
                values.Fill(double.NaN);
                return double.NaN;
            }

            max = Math.Max(max, v);
        }

        if (max == double.NegativeInfinity)
        {
            values.Fill(double.NaN);
            return double.NaN;
        }

        // 最大の比を 0 にずらしてから指数を取る（比の指数は 1 以下になりオーバーフローしない）。
        // 有限の比もずらすと −∞ になることがあり、その重みは 0 なので、ずらした後の有限の比を数える
        int finite = 0;
        for (int s = 0; s < size; s++)
        {
            values[s] -= max;
            if (values[s] != double.NegativeInfinity)
            {
                finite++;
            }
        }

        double shape = double.NaN;
        // 重み 0 の比（−∞）を裾に入れると分位点で置き換えられて正の重みを持つので、打ち切り点も有限の比から選ぶ
        int tail = Math.Min(TailLength(size, relativeEffectiveSampleSize), finite - 1);
        if (tail >= MinimumTailLength)
        {
            // 打ち切り点と裾の M + 1 個だけを昇順に並べる（全体を整列するより速い）
            SelectLargest(values, tail + 1, keys, order);
            double cutoff = keys[0];
            if (keys[tail] == cutoff)
            {
                shape = double.NegativeInfinity;
            }
            else
            {
                double threshold = Math.Exp(cutoff);
                Span<double> exceedances = keys[1..(tail + 1)];
                for (int z = 0; z < tail; z++)
                {
                    exceedances[z] = Math.Exp(exceedances[z]) - threshold;
                }

                if (TryFitGeneralizedPareto(exceedances, out double fitted, out double scale))
                {
                    shape = fitted;

                    // 昇順で z 番目の比を、当てはめた分布の (z − 1/2) / M 分位点（期待順序統計量の近似）で置き換え、元の最大値 0 で打ち切る
                    for (int z = 0; z < tail; z++)
                    {
                        double quantile = GeneralizedParetoQuantile((z + 0.5) / tail, fitted, scale);
                        values[order[z + 1]] = Math.Min(Math.Log(threshold + quantile), 0);
                    }
                }
            }
        }

        double normalizer = LogSumExp(values);
        for (int s = 0; s < size; s++)
        {
            values[s] -= normalizer;
        }

        return shape;
    }

    // (値, 添字) の辞書式順で大きい方から count 個を、昇順に keys[..count] と order[..count] へ並べる（安定な昇順の整列の末尾 count 個と同じ）。
    // 大きさ count の最小ヒープで選び、ヒープソートで並べる
    private static void SelectLargest(ReadOnlySpan<double> values, int count, Span<double> keys, Span<int> order)
    {
        int size = 0;
        for (int s = 0; s < values.Length; s++)
        {
            if (size < count)
            {
                int child = size++;
                keys[child] = values[s];
                order[child] = s;
                while (child > 0)
                {
                    int parent = (child - 1) / 2;
                    if (!Precedes(keys[child], order[child], keys[parent], order[parent]))
                    {
                        break;
                    }

                    Swap(keys, order, child, parent);
                    child = parent;
                }
            }
            else if (Precedes(keys[0], order[0], values[s], s))
            {
                keys[0] = values[s];
                order[0] = s;
                SiftDown(keys, order, count);
            }
        }

        // 根（最小）を末尾へ移していくと降順に並ぶので、最後に反転する
        for (int end = count - 1; end > 0; end--)
        {
            Swap(keys, order, 0, end);
            SiftDown(keys, order, end);
        }

        keys[..count].Reverse();
        order[..count].Reverse();
    }

    private static bool Precedes(double a, int i, double b, int j) => a < b || (a == b && i < j);

    private static void Swap(Span<double> keys, Span<int> order, int a, int b)
    {
        (keys[a], keys[b]) = (keys[b], keys[a]);
        (order[a], order[b]) = (order[b], order[a]);
    }

    private static void SiftDown(Span<double> keys, Span<int> order, int length)
    {
        int parent = 0;
        while (true)
        {
            int smallest = parent, left = 2 * parent + 1, right = left + 1;
            if (left < length && Precedes(keys[left], order[left], keys[smallest], order[smallest]))
            {
                smallest = left;
            }

            if (right < length && Precedes(keys[right], order[right], keys[smallest], order[smallest]))
            {
                smallest = right;
            }

            if (smallest == parent)
            {
                return;
            }

            Swap(keys, order, parent, smallest);
            parent = smallest;
        }
    }

    internal static int TailLength(int size, double relativeEffectiveSampleSize) =>
        (int)Math.Floor(Math.Min(size / 5.0, 3 * Math.Sqrt(size / relativeEffectiveSampleSize)));

    internal static double LogSumExp(ReadOnlySpan<double> values)
    {
        double max = double.NegativeInfinity;
        foreach (double v in values)
        {
            max = Math.Max(max, v);
        }

        if (double.IsInfinity(max))
        {
            return max;
        }

        double sum = 0;
        foreach (double v in values)
        {
            sum += Math.Exp(v - max);
        }

        return max + Math.Log(sum);
    }

    // 昇順に並べた超過量 x（長さ 5 以上）に一般化パレート分布 F(x) = 1 − (1 + kx/σ)^(−1/k) を当てはめる。
    // Zhang & Stephens (2009) の経験ベイズ推定: θ = −k/σ の格子 θⱼ = 1/x₍ₙ₎ + (1 − √(m/(j − 1/2)))/(3x*)（x* は第1四分位）上で、
    // プロファイル対数尤度 ℓ(θ) = n(log(−θ/k(θ)) − k(θ) − 1)、k(θ) = mean(log(1 − θx)) を重みとして θ の事後平均を取る。
    // 格子点数 m = 30 + ⌊√n⌋ と形状の事前分布は Vehtari et al. (2024) に従う
    internal static bool TryFitGeneralizedPareto(ReadOnlySpan<double> x, out double shape, out double scale)
    {
        shape = double.NaN;
        scale = double.NaN;
        int n = x.Length;
        double quartile = x[(int)(n / 4.0 + 0.5) - 1];
        if (!(quartile > 0))
        {
            return false;
        }

        double largest = x[n - 1];
        int m = 30 + (int)Math.Sqrt(n);
        double[]? rented = m > StackLimit ? ArrayPool<double>.Shared.Rent(m) : null;
        Span<double> profile = rented is null ? stackalloc double[m] : rented.AsSpan(0, m);
        try
        {
            double peak = double.NegativeInfinity;
            for (int j = 0; j < m; j++)
            {
                double theta = GridPoint(j, m, quartile, largest);
                double k = MeanLog1p(x, theta);
                double value = n * (Math.Log(-theta / k) - k - 1);
                profile[j] = double.IsNaN(value) ? double.NegativeInfinity : value;
                peak = Math.Max(peak, profile[j]);
            }

            if (!double.IsFinite(peak))
            {
                return false;
            }

            double weightSum = 0, weightedTheta = 0;
            for (int j = 0; j < m; j++)
            {
                double weight = Math.Exp(profile[j] - peak);
                weightSum += weight;
                weightedTheta += weight * GridPoint(j, m, quartile, largest);
            }

            double estimate = weightedTheta / weightSum;
            double raw = MeanLog1p(x, estimate);
            scale = -raw / estimate;
            shape = (n * raw + PriorCount * PriorShape) / (n + PriorCount);
            return scale > 0 && double.IsFinite(scale) && double.IsFinite(shape);
        }
        finally
        {
            if (rented is not null)
            {
                ArrayPool<double>.Shared.Return(rented);
            }
        }
    }

    // 格子点はすべて θ·x₍ₙ₎ < 1 を満たす（√(m/(j − 1/2)) > 1）ので log(1 − θx) は有限
    private static double GridPoint(int j, int m, double quartile, double largest) =>
        (1 - Math.Sqrt(m / (j + 0.5))) / (3 * quartile) + 1 / largest;

    private static double MeanLog1p(ReadOnlySpan<double> x, double theta)
    {
        double sum = 0;
        foreach (double v in x)
        {
            sum += XMath.Log1p(-theta * v);
        }

        return sum / x.Length;
    }

    // 位置 0 の一般化パレート分布の分位点 σ((1 − p)^(−k) − 1)/k（k = 0 では −σ log(1 − p)）
    private static double GeneralizedParetoQuantile(double probability, double shape, double scale)
    {
        double log = XMath.Log1p(-probability);
        return shape == 0 ? -scale * log : scale * XMath.Expm1(-shape * log) / shape;
    }
}
