using Tuna.LinearAlgebra;
using Tuna.Probabilistic.Inference;
using Tuna.RandomSource;
using Tuna.Statistics.Distributions;

namespace Tuna.Tests.Probabilistic;

[Trait("Probabilistic", "Mcmc")]
public class DrawMappingTests
{
    private static readonly int[] Parallelisms = [1, 2, 3, 4, 8, -1];

    [Fact]
    public void DeterministicMapMatchesTheLoopForEveryDegreeOfParallelism()
    {
        Tensor<double> draws = RandomDraws(3, 57, 5, 1);
        var expected = new Tensor<double>(4, 57, 5);
        for (int c = 0; c < 5; c++)
        {
            for (int t = 0; t < 57; t++)
            {
                new Nonlinear().Map(draws.GetVector(t, c), expected.GetVector(t, c));
            }
        }

        foreach (int parallelism in Parallelisms)
        {
            AssertBitwiseEqual(expected, DrawMapping.Map(draws, 4, new Nonlinear(), parallelism));
            AssertBitwiseEqual(expected, DrawMapping.Map(draws, 4, (x, y) => new Nonlinear().Map(x, y), parallelism));
            var destination = new Tensor<double>(4, 57, 5);
            destination.AsTensorSpan().Fill(double.NaN);
            DrawMapping.Map(draws, new Nonlinear(), destination, parallelism);
            AssertBitwiseEqual(expected, destination);
            destination.AsTensorSpan().Fill(double.NaN);
            DrawMapping.Map(draws, (x, y) => new Nonlinear().Map(x, y), destination, parallelism);
            AssertBitwiseEqual(expected, destination);
        }
    }

    [Fact]
    public void RandomMapIsReproducibleForEveryDegreeOfParallelism()
    {
        Tensor<double> draws = RandomDraws(2, 41, 6, 2);
        Tensor<double> expected = DrawMapping.MapRandom(draws, 3, 7, new NoisyMean());
        foreach (int parallelism in Parallelisms)
        {
            AssertBitwiseEqual(expected, DrawMapping.MapRandom(draws, 3, 7, new NoisyMean(), parallelism));
            AssertBitwiseEqual(expected, DrawMapping.MapRandom(draws, 3, 7, (x, random, y) => new NoisyMean().Map(x, random, y), parallelism));
            var destination = new Tensor<double>(3, 41, 6);
            DrawMapping.MapRandom(draws, 7, new NoisyMean(), destination, parallelism);
            AssertBitwiseEqual(expected, destination);
            destination.AsTensorSpan().Fill(0);
            DrawMapping.MapRandom(draws, 7, (x, random, y) => new NoisyMean().Map(x, random, y), destination, parallelism);
            AssertBitwiseEqual(expected, destination);
        }

        // シードを変えると乱数部分だけが変わる
        Tensor<double> other = DrawMapping.MapRandom(draws, 3, 8, new NoisyMean(), 4);
        Assert.NotEqual(expected[0, 0, 0], other[0, 0, 0]);
        Assert.NotEqual(expected[2, 40, 5], other[2, 40, 5]);
    }

    [Fact]
    public void RandomStreamsFollowTheFixedLayoutAndAreSeparateFromSamplerStreams()
    {
        const ulong seed = 20261204;
        Tensor<double> draws = RandomDraws(1, 9, 3, 3);
        Tensor<double> words = DrawMapping.MapRandom(draws, 4, seed, new RawWords(), 3);
        var samplerWords = new HashSet<uint>();
        for (int c = 0; c < 3; c++)
        {
            samplerWords.Add(new Philox4x32Random(seed, (ulong)c).NextUInt32());
            for (int t = 0; t < 9; t++)
            {
                var stream = new Philox4x32Random(seed, (3UL << 56) | ((ulong)c << 32) | (uint)t);
                for (int k = 0; k < 4; k++)
                {
                    Assert.Equal(stream.NextUInt32(), words[k, t, c]);
                }
            }
        }

        // 同じシードでも、サンプラーの遷移用ストリーム（用途 0、下位 32 ビットがチェーン番号）とは一致しない
        for (int c = 0; c < 3; c++)
        {
            for (int t = 0; t < 9; t++)
            {
                Assert.DoesNotContain((uint)words[0, t, c], samplerWords);
            }
        }

        // ストリームは反復数やチェーン数によらず (シード, チェーン, 反復) だけで決まる
        Tensor<double> prefix = DrawMapping.MapRandom(draws[.., 0..4, 0..2], 4, seed, new RawWords());
        AssertBitwiseEqual(words[.., 0..4, 0..2], prefix);

        // チェーンと反復の番号は渡したビューの中の位置なので、開始位置が 0 でないスライスを同じシードで写像すると、
        // 全体を写像したときの先頭の標本と同じ乱数になる
        Tensor<double> shifted = DrawMapping.MapRandom(draws[.., 3..6, 1..3], 4, seed, new RawWords());
        AssertBitwiseEqual(words[.., 0..3, 0..2], shifted);
    }

    [Fact]
    public void RandomStreamsDifferAcrossDrawsAndChains()
    {
        const int draws = 400, chains = 8;
        Tensor<double> words = DrawMapping.MapRandom(new Tensor<double>(1, draws, chains), 2, 11, new RawWords(), -1);
        var seen = new HashSet<ulong>();
        double sum = 0, lagProduct = 0;
        for (int c = 0; c < chains; c++)
        {
            for (int t = 0; t < draws; t++)
            {
                Assert.True(seen.Add(((ulong)words[0, t, c] << 32) | (uint)words[1, t, c]), $"draw {t} of chain {c} repeats a stream");
                double u = words[0, t, c] / 4294967296.0 - 0.5;
                sum += u;
                if (t > 0)
                {
                    lagProduct += u * (words[0, t - 1, c] / 4294967296.0 - 0.5);
                }
            }
        }

        // 一様乱数の平均（標準誤差 √(1/12/3200) ≈ 0.005）と隣り合う反復の相関（標準誤差 ≈ 1/√3192 ≈ 0.018）
        Assert.True(Math.Abs(sum / (draws * chains)) < 0.025, $"mean {sum / (draws * chains)}");
        Assert.True(Math.Abs(lagProduct / (chains * (draws - 1)) * 12) < 0.08, $"lag-1 correlation {lagProduct / (chains * (draws - 1)) * 12}");
    }

    [Fact]
    public void StridedViewsGiveTheSameResultAsContiguousTensors()
    {
        Tensor<double> wide = RandomDraws(6, 30, 4, 4);
        ReadOnlyTensorSpan<double> strided = wide[1..4, .., ..];
        Tensor<double> contiguous = strided.ToTensor();
        Tensor<double> expected = DrawMapping.Map(contiguous, 4, new Nonlinear());
        Tensor<double> expectedRandom = DrawMapping.MapRandom(contiguous, 3, 5, new NoisyMean());

        // 標本の軸を入れ替えたビュー（第 1 軸のストライドが 1 でない）
        var transposedStorage = new Tensor<double>(30, 3, 4);
        XMath.Transpose(contiguous, transposedStorage);
        ReadOnlyTensorSpan<double> transposed = transposedStorage.AsTensorSpan().T;
        Assert.NotEqual(1, transposed.Strides[0]);

        var output = new Tensor<double>(9, 30, 4);
        foreach (int parallelism in new[] { 1, 4 })
        {
            AssertBitwiseEqual(expected, DrawMapping.Map(strided, 4, new Nonlinear(), parallelism));
            AssertBitwiseEqual(expected, DrawMapping.Map(transposed, 4, new Nonlinear(), parallelism));
            AssertBitwiseEqual(expectedRandom, DrawMapping.MapRandom(transposed, 3, 5, new NoisyMean(), parallelism));
            DrawMapping.Map(strided, new Nonlinear(), output[2..6, .., ..], parallelism);
            AssertBitwiseEqual(expected, output[2..6, .., ..]);
            DrawMapping.MapRandom(strided, 5, new NoisyMean(), output[6..9, .., ..], parallelism);
            AssertBitwiseEqual(expectedRandom, output[6..9, .., ..]);
        }
    }

    [Fact]
    public void OverlappingDestinationReadsTheOriginalDraws()
    {
        foreach (int parallelism in new[] { 1, 4 })
        {
            Tensor<double> draws = RandomDraws(4, 25, 3, 5);
            Tensor<double> expected = DrawMapping.Map(draws, 4, new Reverse());

            // インプレース
            DrawMapping.Map(draws, new Reverse(), draws, parallelism);
            AssertBitwiseEqual(expected, draws);

            // 標本の領域と一部だけ重なる出力先
            var storage = new Tensor<double>(4, 26, 3);
            RandomDraws(4, 25, 3, 5).AsTensorSpan().CopyTo(storage[.., 1..26, ..]);
            DrawMapping.Map(storage[.., 1..26, ..], new Reverse(), storage[.., 0..25, ..], parallelism);
            AssertBitwiseEqual(expected, storage[.., 0..25, ..]);
        }
    }

    [Fact]
    public void BroadcastDrawsOverlappingTheDestinationAreCopiedWithTheirStrides()
    {
        // 全反復が同じ 65,536 成分の領域を参照する（論理要素数 2³² の）ブロードキャスト
        const int length = 65_536;
        foreach (int parallelism in new[] { 1, 4 })
        {
            var storage = new double[length];
            storage[0] = 4;
            storage[^1] = 12;
            var separate = new double[length];
            DrawMapping.Map(new ReadOnlyTensorSpan<double>(storage, [length, length, 1], [1, 0, 0]), new FirstPlusLast(), new TensorSpan<double>(separate, 1, length, 1), parallelism);
            Assert.All(separate, v => Assert.Equal(16.0, v));

            DrawMapping.Map(new ReadOnlyTensorSpan<double>(storage, [length, length, 1], [1, 0, 0]), new FirstPlusLast(), new TensorSpan<double>(storage, 1, length, 1), parallelism);
            Assert.Equal(separate, storage);
        }
    }

    [Fact]
    public void WidelyStridedInPlaceMappingCopiesOnlyTheLogicalElements()
    {
        // 1 行だけ切り出したビュー。論理要素は 256 個だが、ストライド間の要素を含む参照範囲は 1,044,481 要素になる
        foreach (int parallelism in new[] { 1, 4 })
        {
            Tensor<double> storage = RandomDraws(4_096, 256, 1, 6), expected = RandomDraws(4_096, 256, 1, 6);
            for (int t = 0; t < 256; t++)
            {
                expected[31, t, 0] *= 2;
            }

            DrawMapping.Map(storage[31..32, .., ..], new FirstPlusLast(), storage[31..32, .., ..], parallelism);
            AssertBitwiseEqual(expected, storage);
        }

        var target = new Tensor<double>(4_096, 256, 1);
        long allocated = Allocated(() => DrawMapping.Map(target[31..32, .., ..], new FirstPlusLast(), target[31..32, .., ..]));
        Assert.InRange(allocated, 256 * sizeof(double), 4 * 256 * sizeof(double));
    }

    [Fact]
    public void LargeDegreesOfParallelismMapEveryDraw()
    {
        // 反復とチェーンの組が 2³² 件あり、入力も出力も第 1 軸が 0 の場合
        var draws = new Tensor<double>(0, 65_536, 65_536);
        var destination = new Tensor<double>(0, 65_536, 65_536);
        foreach (int parallelism in new[] { 1, 2, 64, int.MaxValue, -1 })
        {
            Assert.Throws<InvalidOperationException>(() => DrawMapping.Map(draws, 0, (x, y) => throw new InvalidOperationException(), parallelism));
            Assert.Throws<InvalidOperationException>(() => DrawMapping.Map(draws, (x, y) => throw new InvalidOperationException(), destination, parallelism));
            Assert.Throws<InvalidOperationException>(() => DrawMapping.MapRandom(draws, 0, 1, (x, random, y) => throw new InvalidOperationException(), parallelism));
        }

        // 標本数より大きい並列度でも、すべての標本をちょうど 1 回ずつ写像する
        Tensor<double> small = RandomDraws(2, 7, 3, 12);
        Tensor<double> expected = DrawMapping.Map(small, 4, new Nonlinear());
        foreach (int parallelism in new[] { 64, int.MaxValue })
        {
            int calls = 0;
            AssertBitwiseEqual(expected, DrawMapping.Map(small, 4, (x, y) =>
            {
                Interlocked.Increment(ref calls);
                new Nonlinear().Map(x, y);
            }, parallelism));
            Assert.Equal(21, calls);
        }
    }

    [Fact]
    public void EmptyAndZeroDimensionalShapesCallTheMappingOncePerDraw()
    {
        int calls = 0;
        Tensor<double> none = DrawMapping.Map(new Tensor<double>(2, 0, 3), 5, (x, y) => Interlocked.Increment(ref calls), 4);
        Assert.Equal([5, 0, 3], none.Lengths.ToArray());
        Tensor<double> noChains = DrawMapping.MapRandom(new Tensor<double>(2, 4, 0), 5, 1, (x, r, y) => Interlocked.Increment(ref calls));
        Assert.Equal([5, 4, 0], noChains.Lengths.ToArray());
        Assert.Equal(0, calls);

        // 次元 0 の標本（パラメータを持たないモデルの事前予測など）
        Tensor<double> constant = DrawMapping.MapRandom(new Tensor<double>(0, 6, 2), 2, 3, (x, random, y) =>
        {
            Assert.True(x.IsEmpty);
            Interlocked.Increment(ref calls);
            y[0] = random.NextDouble();
            y[1] = 1;
        }, 3);
        Assert.Equal(12, calls);
        Assert.Equal(1.0, constant[1, 5, 1]);
        Assert.NotEqual(constant[0, 0, 0], constant[0, 1, 0]);

        // 出力次元 0
        calls = 0;
        Tensor<double> empty = DrawMapping.Map(RandomDraws(2, 6, 2, 6), 0, (x, y) =>
        {
            Assert.Equal(2, x.Length);
            Assert.True(y.IsEmpty);
            Interlocked.Increment(ref calls);
        }, 2);
        Assert.Equal([0, 6, 2], empty.Lengths.ToArray());
        Assert.Equal(12, calls);
    }

    [Fact]
    public void InvalidArgumentsThrow()
    {
        Tensor<double> draws = RandomDraws(2, 5, 3, 7);
        Assert.Throws<ArgumentNullException>(() => DrawMapping.Map(draws, 1, (Action<ReadOnlyVectorSpan<double>, VectorSpan<double>>)null!));
        Assert.Throws<ArgumentNullException>(() => DrawMapping.Map(draws, (Action<ReadOnlyVectorSpan<double>, VectorSpan<double>>)null!, new Tensor<double>(1, 5, 3)));
        Assert.Throws<ArgumentNullException>(() => DrawMapping.Map(draws, 1, (IDrawMapping)null!));
        Assert.Throws<ArgumentNullException>(() => DrawMapping.MapRandom(draws, 1, 0, (Action<ReadOnlyVectorSpan<double>, IRandomSource, VectorSpan<double>>)null!));
        Assert.Throws<ArgumentNullException>(() => DrawMapping.MapRandom(draws, 0, (IRandomDrawMapping)null!, new Tensor<double>(1, 5, 3)));

        Assert.Equal("outputDimension", Assert.Throws<ArgumentOutOfRangeException>(() => DrawMapping.Map(draws, -1, new Nonlinear())).ParamName);
        Assert.Equal("outputDimension", Assert.Throws<ArgumentOutOfRangeException>(() => DrawMapping.MapRandom(draws, Array.MaxLength / 14, 0, new NoisyMean())).ParamName);
        foreach (int parallelism in new[] { 0, -2 })
        {
            Assert.Equal("maxDegreeOfParallelism", Assert.Throws<ArgumentOutOfRangeException>(() => DrawMapping.Map(draws, 1, new Nonlinear(), parallelism)).ParamName);
            Assert.Equal("maxDegreeOfParallelism", Assert.Throws<ArgumentOutOfRangeException>(() => DrawMapping.MapRandom(draws, 0, new NoisyMean(), new Tensor<double>(3, 5, 3), parallelism)).ParamName);
        }

        Assert.Equal("destination", Assert.Throws<ArgumentException>(() => DrawMapping.Map(draws, new Nonlinear(), new Tensor<double>(4, 4, 3))).ParamName);
        Assert.Equal("destination", Assert.Throws<ArgumentException>(() => DrawMapping.MapRandom(draws, 0, new NoisyMean(), new Tensor<double>(3, 5, 4))).ParamName);

        // 乱数を使う写像のチェーン数の上限（2²⁴）は、写像を呼び出す前に検証する
        const int manyChains = (1 << 24) + 1;
        Assert.Equal("draws", Assert.Throws<ArgumentException>(() =>
            DrawMapping.MapRandom(new ReadOnlyTensorSpan<double>([], 0, 1, manyChains), 0, 0, new NoisyMean())).ParamName);
        Assert.Equal("draws", Assert.Throws<ArgumentException>(() =>
            DrawMapping.MapRandom(new ReadOnlyTensorSpan<double>([], 0, 1, manyChains), 0, new NoisyMean(), new TensorSpan<double>([], 0, 1, manyChains))).ParamName);
    }

    [Fact]
    public void CancellationStopsMapping()
    {
        Tensor<double> draws = RandomDraws(2, 50, 4, 8);
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();
        foreach (int parallelism in new[] { 1, 4 })
        {
            Assert.ThrowsAny<OperationCanceledException>(() => DrawMapping.Map(draws, 1, new Nonlinear(), parallelism, canceled.Token));
            Assert.ThrowsAny<OperationCanceledException>(() => DrawMapping.MapRandom(draws, 3, 1, new NoisyMean(), parallelism, canceled.Token));
        }

        // 写像の途中でキャンセルすると、残りの標本は写像しない
        foreach (int parallelism in new[] { 1, 4 })
        {
            using var source = new CancellationTokenSource();
            int calls = 0;
            Assert.ThrowsAny<OperationCanceledException>(() => DrawMapping.Map(draws, 1, (x, y) =>
            {
                if (Interlocked.Increment(ref calls) == 10)
                {
                    source.Cancel();
                }
            }, parallelism, source.Token));
            Assert.InRange(calls, 10, parallelism == 1 ? 10 : 10 + 8 * parallelism);
        }
    }

    [Fact]
    public void MappingExceptionsPropagateWithoutWrapping()
    {
        Tensor<double> draws = RandomDraws(2, 50, 4, 9);
        foreach (int parallelism in new[] { 1, 2, 4, -1 })
        {
            var error = Assert.Throws<InvalidOperationException>(() => DrawMapping.Map(draws, 1, (x, y) =>
            {
                if (x[0] > 1.5)
                {
                    throw new InvalidOperationException("large draw");
                }
            }, parallelism));
            Assert.Equal("large draw", error.Message);
            Assert.Throws<DivideByZeroException>(() => DrawMapping.MapRandom(draws, 1, 3, (x, random, y) =>
            {
                if (random.NextDouble() < 0.1)
                {
                    throw new DivideByZeroException();
                }
            }, parallelism));
        }
    }

    [Fact]
    public void SequentialMappingDoesNotAllocatePerDraw()
    {
        Tensor<double> small = RandomDraws(3, 10, 2, 10), large = RandomDraws(3, 1000, 2, 10);
        var smallOutput = new Tensor<double>(4, 10, 2);
        var largeOutput = new Tensor<double>(4, 1000, 2);
        Assert.Equal(0, Allocated(() => DrawMapping.Map(large, new Nonlinear(), largeOutput)));

        // 乱数を使う写像は呼び出しごとに乱数生成器を 1 つ確保し、標本ごとには確保しない
        long smallBytes = Allocated(() => DrawMapping.MapRandom(small, 1, new NoisyMean(), smallOutput[0..3, .., ..]));
        long largeBytes = Allocated(() => DrawMapping.MapRandom(large, 1, new NoisyMean(), largeOutput[0..3, .., ..]));
        Assert.Equal(smallBytes, largeBytes);
        Assert.InRange(largeBytes, 1, 256);
    }

    /// <summary>
    /// NUTS で当てはめたポアソン回帰の事後標本から、点毎の対数尤度（勾配を記録しない一括評価）と事後予測標本を並列に求め、
    /// 手書きのループとの一致・並列度によらないビット一致・PSIS-LOO と事後予測チェックまで通す
    /// </summary>
    [Fact]
    public void PosteriorDrawsFlowThroughParallelMappingIntoLeaveOneOut()
    {
        var random = new Philox4x32Random(31);
        var x = new double[24];
        var y = new long[24];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = -1 + 2.0 * i / (x.Length - 1);
            y[i] = new PoissonDistribution(Math.Exp(0.6 + 0.9 * x[i])).Sample(random);
        }

        var nuts = new NoUTurnSampler(new NoUTurnSamplerOptions { Seed = 20261204, Draws = 500, Warmup = 500, MaxDegreeOfParallelism = 4 });
        SamplingResult posterior = nuts.Sample(new PoissonRegression(x, y), [0.0, 0.0]);
        Assert.True(posterior.Summarize().MaxRHat < 1.05);

        var expected = new Tensor<double>(x.Length, posterior.DrawCount, posterior.ChainCount);
        for (int c = 0; c < posterior.ChainCount; c++)
        {
            for (int t = 0; t < posterior.DrawCount; t++)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    double rate = Math.Exp(posterior.Draws[0, t, c] + posterior.Draws[1, t, c] * x[i]);
                    expected[i, t, c] = new PoissonDistribution(rate).LogPmf(y[i]);
                }
            }
        }

        Tensor<double> logLikelihood = DrawMapping.Map(posterior.Draws, x.Length, new PoissonLogLikelihood(x, y));
        AssertBitwiseEqual(expected, logLikelihood);
        foreach (int parallelism in new[] { 2, 4, 8 })
        {
            AssertBitwiseEqual(expected, DrawMapping.Map(posterior.Draws, x.Length, new PoissonLogLikelihood(x, y), parallelism));
        }

        LeaveOneOutResult loo = ModelEvaluation.LeaveOneOut(logLikelihood);
        Assert.Empty(loo.HighParetoShapeObservations);
        Assert.Equal(ModelEvaluation.Waic(logLikelihood).ExpectedLogPredictiveDensity, loo.ExpectedLogPredictiveDensity, 0.5);
        Assert.True(double.IsFinite(loo.ExpectedLogPredictiveDensity) && loo.EffectiveParameterCount is > 0 and < 6, $"elpd {loo.ExpectedLogPredictiveDensity}, p_loo {loo.EffectiveParameterCount}");

        // 事後予測標本: 並列度によらず一致し、観測ごとの平均は事後平均の率に、全体の平均は観測の平均に近い
        Tensor<double> replicates = DrawMapping.MapRandom(posterior.Draws, x.Length, posterior.Seed, new PoissonReplicate(x), 4);
        AssertBitwiseEqual(replicates, DrawMapping.MapRandom(posterior.Draws, x.Length, posterior.Seed, new PoissonReplicate(x)));
        Tensor<double> rates = DrawMapping.Map(posterior.Draws, x.Length, new PoissonRate(x), 4);
        PosteriorSummary replicateSummary = PosteriorSummary.Compute(replicates), rateSummary = PosteriorSummary.Compute(rates);
        double total = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double mean = replicateSummary[i].Mean, rate = rateSummary[i].Mean;
            Assert.True(Math.Abs(mean - rate) < 5 * Math.Sqrt(rate / 1000), $"observation {i}: {mean} vs {rate}");
            total += mean;
        }

        Assert.True(Math.Abs(total / x.Length - y.Average()) < 0.15, $"{total / x.Length} vs {y.Average()}");
        Assert.All(replicates.AsTensorSpan().Data.ToArray(), v => Assert.True(v >= 0 && v == Math.Floor(v)));
    }

    private static long Allocated(Action action)
    {
        for (int k = 0; k < 3; k++)
        {
            action();
        }

        // 段階的コンパイルの再最適化に伴う一時的な確保を除くため、3 回計測して最小値を使う
        long allocated = long.MaxValue;
        for (int attempt = 0; attempt < 3; attempt++)
        {
            GC.Collect(0, GCCollectionMode.Forced, blocking: true);
            long before = GC.GetAllocatedBytesForCurrentThread();
            action();
            allocated = Math.Min(allocated, GC.GetAllocatedBytesForCurrentThread() - before);
        }

        return allocated;
    }

    private static Tensor<double> RandomDraws(int dimension, int draws, int chains, ulong seed)
    {
        var tensor = new Tensor<double>(dimension, draws, chains);
        NormalDistribution.Standard.Sample(new Philox4x32Random(seed), tensor.AsTensorSpan().Data);
        return tensor;
    }

    private static void AssertBitwiseEqual(ReadOnlyTensorSpan<double> expected, ReadOnlyTensorSpan<double> actual)
    {
        Assert.Equal(expected.Lengths.ToArray(), actual.Lengths.ToArray());
        for (int c = 0; c < expected.Lengths[2]; c++)
        {
            for (int t = 0; t < expected.Lengths[1]; t++)
            {
                for (int i = 0; i < expected.Lengths[0]; i++)
                {
                    Assert.Equal(BitConverter.DoubleToInt64Bits(expected[i, t, c]), BitConverter.DoubleToInt64Bits(actual[i, t, c]));
                }
            }
        }
    }

    private readonly struct Nonlinear : IDrawMapping
    {
        public void Map(ReadOnlyVectorSpan<double> draw, VectorSpan<double> destination)
        {
            for (int k = 0; k < destination.Length; k++)
            {
                double sum = 0;
                for (int i = 0; i < draw.Length; i++)
                {
                    sum += draw[i] * (i + k + 1);
                }

                destination[k] = Math.Tanh(sum) + double.LogP1(draw[k % draw.Length] * draw[k % draw.Length]);
            }
        }
    }

    private readonly struct FirstPlusLast : IDrawMapping
    {
        public void Map(ReadOnlyVectorSpan<double> draw, VectorSpan<double> destination) => destination[0] = draw[0] + draw[draw.Length - 1];
    }

    private readonly struct Reverse : IDrawMapping
    {
        public void Map(ReadOnlyVectorSpan<double> draw, VectorSpan<double> destination)
        {
            for (int k = 0; k < destination.Length; k++)
            {
                destination[k] = 2 * draw[draw.Length - 1 - k] + draw[k];
            }
        }
    }

    private readonly struct NoisyMean : IRandomDrawMapping
    {
        public void Map(ReadOnlyVectorSpan<double> draw, IRandomSource random, VectorSpan<double> destination)
        {
            for (int k = 0; k < destination.Length; k++)
            {
                destination[k] = draw[k % draw.Length] + NormalDistribution.Standard.Sample(random);
            }
        }
    }

    private readonly struct RawWords : IRandomDrawMapping
    {
        public void Map(ReadOnlyVectorSpan<double> draw, IRandomSource random, VectorSpan<double> destination)
        {
            for (int k = 0; k < destination.Length; k++)
            {
                destination[k] = random.NextUInt32();
            }
        }
    }

    private readonly struct PoissonRegression(double[] x, long[] y) : IDifferentiableLogDensity
    {
        public double LogDensity(ReadOnlyVectorSpan<double> theta, VectorSpan<double> gradient)
        {
            double a = theta[0], b = theta[1];
            double value = -(a * a + b * b) / 50, ga = -a / 25, gb = -b / 25;
            for (int i = 0; i < x.Length; i++)
            {
                double eta = a + b * x[i], rate = Math.Exp(eta);
                value += y[i] * eta - rate;
                ga += y[i] - rate;
                gb += (y[i] - rate) * x[i];
            }

            gradient[0] = ga;
            gradient[1] = gb;
            return value;
        }
    }

    private readonly struct PoissonRate(double[] x) : IDrawMapping
    {
        public void Map(ReadOnlyVectorSpan<double> theta, VectorSpan<double> destination)
        {
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = Math.Exp(theta[0] + theta[1] * x[i]);
            }
        }
    }

    private readonly struct PoissonLogLikelihood(double[] x, long[] y) : IDrawMapping
    {
        public void Map(ReadOnlyVectorSpan<double> theta, VectorSpan<double> destination)
        {
            // 率を出力先に書き込み、同じ領域をパラメータと出力先に指定して点毎の対数確率質量に置き換える
            new PoissonRate(x).Map(theta, destination);
            PoissonDistribution.LogPmfPointwise(destination, y, destination);
        }
    }

    private readonly struct PoissonReplicate(double[] x) : IRandomDrawMapping
    {
        public void Map(ReadOnlyVectorSpan<double> theta, IRandomSource random, VectorSpan<double> destination)
        {
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = new PoissonDistribution(Math.Exp(theta[0] + theta[1] * x[i])).Sample(random);
            }
        }
    }
}
