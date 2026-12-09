using System.Numerics;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.NeuralNetwork.Tests.Training;

/// <summary>
/// 2 次元プーリングの自動微分を、推論の値・定義どおりの勾配・有限差分と比べ、並列数によらず同じビットになることを確かめる
/// </summary>
[Collection(nameof(ParallelismCollection))]
public class PoolingTrainingTests
{
    private static readonly PoolCase[] Cases =
    [
        new(3, 9, 6, 3, 3, 1, 1, 1, 1, new Padding2D(1, 1)),             // 重なる窓
        new(6, 7, 12, 3, 3, 2, 2, 2, 1, new Padding2D(2, 0, 1, 1)),      // ダイレーションと非対称のパディング
        new(37, 10, 8, 3, 3, 2, 2, 1, 1, new Padding2D(1, 0, 0, 2)),     // SIMD のレーンと端数のチャネル
        new(2, 15, 9, 2, 4, 2, 3, 2, 2, default),
    ];

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void ValuesAndGradientsMatchInferenceAndTheDefinition(int index)
    {
        var s = Cases[index];
        int length = s.Channels * s.Width * s.Height;
        Check<float>(s, TestData.To<float>(TestData.Uniform(length, 400)));
        Check<double>(s, TestData.To<double>(TestData.Uniform(length, 400)));
    }

    [Fact]
    public void TiesAndNaNSendTheGradientToTheSelectedElement()
    {
        foreach (int channels in new[] { 19, 1 })
        {
            var s = new PoolCase(channels, 7, 6, 3, 3, 1, 2, 1, 1, new Padding2D(1, 1));
            Check<float>(s, PoolingReference.SpecialValues<float>(channels * 7 * 6, 410));
            Check<double>(s, PoolingReference.SpecialValues<double>(channels * 7 * 6, 411));
        }
    }

    private static void Check<T>(PoolCase s, T[] x) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var input = Tensor<T>.FromColumnMajor([s.Channels, s.Width, s.Height], x);
        var seed = TestData.To<T>(TestData.Uniform(s.Channels * s.OutWidth * s.OutHeight, 401));

        // 最大値プーリング: 値は推論と同じビット、勾配は選ばれた要素に出力位置の順で加えたものと同じビット
        {
            var expected = PoolingReference.Max(x, s, out int[] argmax);
            var tape = new Tape();
            var node = tape.Leaf(input);
            var y = XMath.MaxPool2D(node, s.KernelHeight, s.KernelWidth, s.Padding, s.StrideHeight, s.StrideWidth, s.DilationHeight, s.DilationWidth);
            TestData.Same<T>(Tensor<T>.FromColumnMajor(s.OutputLengths, expected), y.Value);
            TestData.Same<T>(XMath.MaxPool2D(input, s.KernelHeight, s.KernelWidth, s.Padding, s.StrideHeight, s.StrideWidth,
                s.DilationHeight, s.DilationWidth), y.Value);
            tape.Backward(Weighted(tape, y, seed));
            Same(PoolingReference.MaxBackward(seed, argmax, s), tape.GetGradient(node));
        }

        var a = s with { DilationHeight = 1, DilationWidth = 1 };
        if (!a.EveryWindowOverlaps)
        {
            return;
        }

        var averageSeed = TestData.To<T>(TestData.Uniform(a.Channels * a.OutWidth * a.OutHeight, 402));
        foreach (bool countIncludePad in new[] { false, true })
        {
            var tape = new Tape();
            var node = tape.Leaf(input);
            var y = XMath.AveragePool2D(node, a.KernelHeight, a.KernelWidth, a.Padding, a.StrideHeight, a.StrideWidth, countIncludePad);
            TestData.Same<T>(XMath.AveragePool2D(input, a.KernelHeight, a.KernelWidth, a.Padding, a.StrideHeight, a.StrideWidth, countIncludePad),
                y.Value);
            tape.Backward(Weighted(tape, y, averageSeed));
            Same(PoolingReference.AverageBackward(averageSeed, a, countIncludePad), tape.GetGradient(node));
        }

        // 大域プーリング
        {
            var global = new PoolCase(s.Channels, s.Width, s.Height, s.Height, s.Width, 1, 1, 1, 1, default);
            PoolingReference.Max(x, global, out int[] argmax);
            var weights = TestData.To<T>(TestData.Uniform(s.Channels, 403));
            var tape = new Tape();
            var node = tape.Leaf(input);
            var max = XMath.GlobalMaxPool2D(node);
            var mean = XMath.GlobalAveragePool2D(node);
            TestData.Same<T>(Column(XMath.GlobalMaxPool2D(input)), max.AsColumnMatrix().Value);
            TestData.Same<T>(Column(XMath.GlobalAveragePool2D(input)), mean.AsColumnMatrix().Value);
            tape.Backward(XMath.Dot(max, tape.Constant(new LinearAlgebra.Vector<T>(weights))));
            Same(PoolingReference.MaxBackward(weights, argmax, global), tape.GetGradient(node));

            tape = new Tape();
            node = tape.Leaf(input);
            tape.Backward(XMath.Dot(XMath.GlobalAveragePool2D(node), tape.Constant(new LinearAlgebra.Vector<T>(weights))));
            var share = new T[x.Length];
            for (int i = 0; i < share.Length; i++)
            {
                share[i] = weights[i % s.Channels] / T.CreateTruncating(s.Width * s.Height);
            }

            Same(share, tape.GetGradient(node));
        }
    }

    [Fact]
    public void GradientsMatchFiniteDifferences()
    {
        var cases = new[]
        {
            new PoolCase(3, 6, 5, 3, 3, 1, 1, 1, 1, new Padding2D(2, 0, 1, 1)),
            new PoolCase(2, 7, 6, 2, 2, 1, 2, 2, 1, new Padding2D(1, 1, 0, 1)),
        };
        foreach (var s in cases)
        {
            var x = TestData.Uniform(s.Channels * s.Width * s.Height, 420);
            var seed = TestData.Uniform(s.Channels * s.OutWidth * s.OutHeight, 421);
            FiniteDifferences(x, s, seed, (t, n) => XMath.MaxPool2D(n, s.KernelHeight, s.KernelWidth, s.Padding, s.StrideHeight, s.StrideWidth,
                s.DilationHeight, s.DilationWidth), v => XMath.MaxPool2D(v, s.KernelHeight, s.KernelWidth, s.Padding, s.StrideHeight, s.StrideWidth,
                s.DilationHeight, s.DilationWidth));
            foreach (bool countIncludePad in new[] { false, true })
            {
                var a = s with { DilationHeight = 1, DilationWidth = 1 };
                var averageSeed = TestData.Uniform(a.Channels * a.OutWidth * a.OutHeight, 422);
                FiniteDifferences(x, a, averageSeed,
                    (t, n) => XMath.AveragePool2D(n, a.KernelHeight, a.KernelWidth, a.Padding, a.StrideHeight, a.StrideWidth, countIncludePad),
                    v => XMath.AveragePool2D(v, a.KernelHeight, a.KernelWidth, a.Padding, a.StrideHeight, a.StrideWidth, countIncludePad));
            }
        }
    }

    private static void FiniteDifferences(double[] x, PoolCase s, double[] seed,
        Func<Tape, TensorNode<double>, TensorNode<double>> record, Func<Tensor<double>, Tensor<double>> evaluate)
    {
        var input = Tensor<double>.FromColumnMajor([s.Channels, s.Width, s.Height], x);
        var tape = new Tape();
        var node = tape.Leaf(input);
        tape.Backward(Weighted(tape, record(tape, node), seed));
        var gradient = tape.GetGradient(node).ToTensor().AsSpan().ToArray();
        const double step = 1e-6;
        var data = input.AsSpan();
        for (int i = 0; i < data.Length; i++)
        {
            double saved = data[i];
            data[i] = saved + step;
            double plus = Loss(evaluate(input), seed);
            data[i] = saved - step;
            double minus = Loss(evaluate(input), seed);
            data[i] = saved;
            Assert.True(Math.Abs((plus - minus) / (2 * step) - gradient[i]) <= 1e-7, $"element {i}: {(plus - minus) / (2 * step)} != {gradient[i]}");
        }

        static double Loss(Tensor<double> y, double[] seed)
        {
            var values = y.AsSpan();
            double sum = 0;
            for (int i = 0; i < values.Length; i++)
            {
                sum += values[i] * seed[i];
            }

            return sum;
        }
    }

    [Fact]
    public void LargeWindowsStoreWiderPositions()
    {
        // 窓内の通し番号が 8 ビット（255）、16 ビット（399 と 288）、32 ビット（89999）で保存される最大値の位置
        Last(3, 16, 16);
        Last(3, 20, 20);
        Last(5, 17, 17);
        Last(2, 300, 300);
    }

    // 窓が特徴マップ全体を覆う MaxPool2D と GlobalMaxPool2D の勾配が、どちらも最後の位置の最大値に届く
    private static void Last(int channels, int width, int height)
    {
        var x = TestData.To<float>(TestData.Uniform(channels * width * height, 430));
        for (int c = 0; c < channels; c++)
        {
            x[c + channels * (width * height - 1)] = 10 + c;
        }

        var input = Tensor<float>.FromColumnMajor([channels, width, height], x);
        var weights = TestData.To<float>(TestData.Uniform(channels, 431));
        var tape = new Tape();
        var node = tape.Leaf(input);
        var pooled = XMath.MaxPool2D(node, height, width, default, 1, 1);
        Assert.Equal((channels, 1, 1), (pooled.Rows, pooled.Columns, pooled.MatrixCount));
        var w = tape.Constant(new LinearAlgebra.Vector<float>(weights));
        tape.Backward(XMath.Dot(XMath.GlobalMaxPool2D(node), w) + XMath.Dot(XMath.RowSums(pooled.ToMatrix()), w));
        var gradient = tape.GetGradient(node).ToTensor().AsSpan().ToArray();
        for (int i = 0; i < gradient.Length; i++)
        {
            Assert.Equal(i / channels == width * height - 1 ? 2 * weights[i % channels] : 0, gradient[i]);
        }
    }

    [Fact]
    public void GradientsDoNotDependOnDegreeOfParallelism()
    {
        // 入力の行のブロックで分ける場合（重なる窓）と、行が少なくチャネルを分ける場合
        var square = new PoolCase(64, 48, 48, 3, 3, 1, 1, 1, 1, new Padding2D(1, 1));
        var flat = new PoolCase(2048, 64, 2, 2, 2, 1, 1, 1, 1, default);
        foreach (var s in new[] { square, flat })
        {
            var x = Tensor<float>.FromColumnMajor([s.Channels, s.Width, s.Height],
                TestData.To<float>(TestData.Uniform(s.Channels * s.Width * s.Height, 440)));
            var seed = TestData.To<float>(TestData.Uniform(s.Channels * s.OutWidth * s.OutHeight, 441));
            SameForAllThreads(x, seed, (t, n) => XMath.MaxPool2D(n, s.KernelHeight, s.KernelWidth, s.Padding, s.StrideHeight, s.StrideWidth));
            SameForAllThreads(x, seed, (t, n) => XMath.AveragePool2D(n, s.KernelHeight, s.KernelWidth, s.Padding, s.StrideHeight, s.StrideWidth, true));
            SameForAllThreads(x, seed, (t, n) => XMath.AveragePool2D(n, s.KernelHeight, s.KernelWidth, s.Padding, s.StrideHeight, s.StrideWidth, false));
        }
    }

    private static void SameForAllThreads(Tensor<float> x, float[] seed, Func<Tape, TensorNode<float>, TensorNode<float>> record)
    {
        (float[] Value, float[] Gradient) Run()
        {
            var tape = new Tape();
            var node = tape.Leaf(x);
            var y = record(tape, node);
            var value = y.Value.ToTensor().AsSpan().ToArray();
            tape.Backward(Weighted(tape, y, seed));
            return (value, tape.GetGradient(node).ToTensor().AsSpan().ToArray());
        }

        var expected = TestData.WithThreads(1, Run);
        foreach (int threads in new[] { 2, 3, 4, 8 })
        {
            var actual = TestData.WithThreads(threads, Run);
            Assert.Equal(expected.Value.Select(BitConverter.SingleToInt32Bits), actual.Value.Select(BitConverter.SingleToInt32Bits));
            Assert.Equal(expected.Gradient.Select(BitConverter.SingleToInt32Bits), actual.Gradient.Select(BitConverter.SingleToInt32Bits));
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void PoolingTrainingReusesItsBuffers(int degree)
    {
        int saved = LinearAlgebraSettings.MaxDegreeOfParallelism;
        try
        {
            LinearAlgebraSettings.MaxDegreeOfParallelism = degree;
            var tape = new Tape();
            var x = new Tensor<float>(64, 33, 31);
            var data = x.AsSpan();
            for (int i = 0; i < data.Length; i++)
            {
                data[i] = (i * 7 % 23 - 11) * 0.125f;
            }

            for (int i = 0; i < 4; i++)
            {
                Step();
            }

            long bytes = -1;
            for (int window = 0; window < 3 && bytes != 0; window++)
            {
                GC.Collect(0, GCCollectionMode.Forced, blocking: true);
                long before = GC.GetAllocatedBytesForCurrentThread();
                for (int i = 0; i < 5; i++)
                {
                    Step();
                }

                bytes = GC.GetAllocatedBytesForCurrentThread() - before;
            }

            Assert.Equal(0, bytes);

            void Step()
            {
                tape.Reset();
                var input = tape.Leaf(x);
                var max = XMath.MaxPool2D(input, 3, 3, new Padding2D(1, 1), 2, 2);
                var average = XMath.AveragePool2D(max, 3, 3, new Padding2D(1, 1), 1, 1, false);
                var loss = XMath.Sum(XMath.GlobalMaxPool2D(average)) + XMath.Sum(XMath.GlobalAveragePool2D(max));
                tape.Backward(loss);
            }
        }
        finally
        {
            LinearAlgebraSettings.MaxDegreeOfParallelism = saved;
        }
    }

    [Fact]
    public void ConstantsSlicesAndAccumulationWork()
    {
        var values = TestData.Uniform(4 * 6 * 5, 450);
        var x = Tensor<double>.FromColumnMajor([4, 6, 5], values);
        var padding = new Padding2D(1, 1);
        var expected = XMath.MaxPool2D(x, 3, 3, padding, 1, 1);

        // 定数の入力は勾配を必要とせず、値だけを計算する
        {
            var tape = new Tape();
            var y = XMath.MaxPool2D(tape.Constant(x), 3, 3, padding, 1, 1);
            Assert.False(y.RequiresGradient);
            TestData.Same<double>(expected, y.Value);
            Assert.False(XMath.GlobalMaxPool2D(tape.Constant(x)).RequiresGradient);
        }

        // 同じ入力を 2 つのプーリングに使うと勾配が加算される
        var s = new PoolCase(4, 6, 5, 3, 3, 1, 1, 1, 1, padding);
        PoolingReference.Max(values, s, out int[] argmax);
        var ones = Enumerable.Repeat(1.0, 4 * 6 * 5).ToArray();
        var sum = PoolingReference.MaxBackward(ones, argmax, s).Zip(PoolingReference.AverageBackward(ones, s, true), (p, q) => p + q).ToArray();
        {
            var tape = new Tape();
            var node = tape.Leaf(x);
            var loss = XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(XMath.MaxPool2D(node, 3, 3, padding, 1, 1)))) +
                XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(XMath.AveragePool2D(node, 3, 3, padding, 1, 1, true))));
            tape.Backward(loss);
            TestData.Close<double>(sum, tape.GetGradient(node), 1e-14);
        }

        // 高さ方向のスライスとチャネル方向が連続しない転置ビュー
        {
            var padded = new Tensor<double>(4, 6, 7);
            x.AsTensorSpan().CopyTo(padded[.., .., 1..6]);
            var swapped = new Tensor<double>(6, 4, 5);
            x.AsTensorSpan().CopyTo(swapped.T);
            var tape = new Tape();
            var full = tape.Leaf(padded);
            var transposed = tape.Leaf(swapped);
            var y = XMath.MaxPool2D(full[.., .., 1..6], 3, 3, padding, 1, 1);
            var z = XMath.MaxPool2D(transposed.T, 3, 3, padding, 1, 1);
            TestData.Same<double>(expected, y.Value);
            TestData.Same<double>(expected, z.Value);
            tape.Backward(XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(y))) + XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(z))));
            var reference = PoolingReference.MaxBackward(ones, argmax, s);
            var fullGradient = tape.GetGradient(full);
            Assert.All(fullGradient.GetMatrix(0).ToMatrix().AsSpan().ToArray(), v => Assert.Equal(0.0, v));
            Assert.All(fullGradient.GetMatrix(6).ToMatrix().AsSpan().ToArray(), v => Assert.Equal(0.0, v));
            Assert.Equal(reference, fullGradient[.., .., 1..6].ToTensor().AsSpan().ToArray());
            Assert.Equal(reference, tape.GetGradient(transposed).T.ToTensor().AsSpan().ToArray());
        }
    }

    [Fact]
    public void EmptyOutputsAndInvalidArgumentsAreHandled()
    {
        var tape = new Tape();
        var small = tape.Leaf(new Tensor<double>(2, 2, 2));
        var y = XMath.MaxPool2D(small, 3, 3, default, 1, 1);
        Assert.Equal((2, 0, 0), (y.Rows, y.Columns, y.MatrixCount));
        var z = XMath.AveragePool2D(small, 3, 3, default, 1, 1, true);
        Assert.Equal((2, 0, 0), (z.Rows, z.Columns, z.MatrixCount));
        var none = tape.Leaf(new Tensor<double>(0, 3, 3));
        Assert.Equal(0, XMath.GlobalMaxPool2D(none).Length);
        Assert.Equal(0, XMath.GlobalAveragePool2D(none).Length);
        tape.Backward(XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(y))) + XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(z))));
        Assert.All(tape.GetGradient(small).ToTensor().AsSpan().ToArray(), v => Assert.Equal(0.0, v));

        tape = new Tape();
        var x = tape.Leaf(new Tensor<double>(2, 4, 4));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.MaxPool2D(x, 0, 2, default, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.MaxPool2D(x, 2, 2, default, 1, 1, dilationWidth: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.AveragePool2D(x, 2, 2, new Padding2D(0, -1), 1, 1, true));
        Assert.Throws<ArgumentException>(() => XMath.MaxPool2D(x, 1, 1, new Padding2D(1, 0), 1, 1));
        Assert.Throws<ArgumentException>(() => XMath.AveragePool2D(x, 1, 1, new Padding2D(0, 1), 1, 1, false));
        Assert.Throws<ArgumentException>(() => XMath.GlobalMaxPool2D(tape.Leaf(new Tensor<double>(2, 0, 3))));
        Assert.Throws<ArgumentException>(() => XMath.GlobalAveragePool2D(tape.Leaf(new Tensor<double>(2, 3, 0))));
        Assert.Throws<InvalidOperationException>(() => XMath.MaxPool2D(default(TensorNode<double>), 1, 1, default, 1, 1));
    }

    [Fact]
    public void EmptyOutputAxesAndOverflowingSumsMatchInference()
    {
        // 片方の軸だけが 0 の出力は空
        var tape = new Tape();
        var x = tape.Leaf(new Tensor<double>(1, 1, 1));
        var wide = XMath.MaxPool2D(x, 2, 1, new Padding2D(0, 0, 1, 0), 1, 1);
        var tall = XMath.AveragePool2D(x, 1, 2, new Padding2D(1, 0, 0, 0), 1, 1, false);
        Assert.Equal((1, 2, 0), (wide.Rows, wide.Columns, wide.MatrixCount));
        Assert.Equal((1, 0, 2), (tall.Rows, tall.Columns, tall.MatrixCount));
        tape.Backward(XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(wide))) + XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(tall))));
        Assert.Equal(0.0, tape.GetGradient(x)[0, 0, 0]);

        // チャネル数が 0 の出力 [0, 2, 1] も空
        tape = new Tape();
        var none = tape.Leaf(new Tensor<double>(0, 1, 1));
        var noneMax = XMath.MaxPool2D(none, 1, 1, new Padding2D(0, 0, 1, 0), 1, 1);
        var noneMean = XMath.AveragePool2D(none, 1, 1, new Padding2D(0, 0, 1, 0), 1, 1, true);
        Assert.Equal((0, 2, 1), (noneMax.Rows, noneMax.Columns, noneMax.MatrixCount));
        Assert.Equal((0, 2, 1), (noneMean.Rows, noneMean.Columns, noneMean.MatrixCount));
        tape.Backward(XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(noneMax))) + XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(noneMean))));

        // テープのノードは特徴マップを [チャネル × (幅 * 高さ)] の行列として持つため、幅×高さが int に収まらなければ
        // チャネル数が 0 でも OverflowException（TensorNode<T>.Record・ToMatrix と同じ扱い）
        tape = new Tape();
        var huge = tape.Leaf(new Tensor<double>(0, 46_341, 46_341));
        Assert.Throws<OverflowException>(() => XMath.MaxPool2D(huge, 1, 1, default, 1, 1));
        Assert.Throws<OverflowException>(() => XMath.AveragePool2D(huge, 1, 1, default, 1, 1, true));
        Assert.Throws<OverflowException>(() => XMath.GlobalMaxPool2D(huge));
        Assert.Throws<OverflowException>(() => XMath.GlobalAveragePool2D(huge));

        // 1 チャネル以上でも、ブロードキャストしたノードは行列化に必要な列数（[1, 2, 2^30] の幅×高さ）や
        // 要素数（[2, 1, 2^30]）が int に収まらなければ OverflowException。ストライドで出力を 1 位置にしても同じ
        foreach (var (rows, columns) in new[] { (1, 2), (2, 1) })
        {
            tape = new Tape();
            var broadcast = tape.Leaf(new Matrix<double>(rows, columns)).Broadcast(1 << 30);
            Assert.Throws<OverflowException>(() => XMath.GlobalMaxPool2D(broadcast));
            Assert.Throws<OverflowException>(() => XMath.GlobalAveragePool2D(broadcast));
            Assert.Throws<OverflowException>(() => XMath.MaxPool2D(broadcast, 1, 1, default, 1 << 30, 2));
            Assert.Throws<OverflowException>(() => XMath.AveragePool2D(broadcast, 1, 1, default, 1 << 30, 2, true));
        }

        // 途中の和がオーバーフローしても推論と同じ有限な平均になり、勾配は窓内の要素に均等に分かれる
        tape = new Tape();
        var pair = tape.Leaf(Tensor<float>.FromColumnMajor([1, 2, 1], [float.MaxValue, float.MaxValue]));
        var mean = XMath.AveragePool2D(pair, 1, 2, default, 1, 1, false);
        Assert.Equal(float.MaxValue, mean.Value[0, 0, 0]);
        tape.Backward(Weighted(tape, mean, [3f]));
        Assert.Equal([1.5f, 1.5f], tape.GetGradient(pair).ToTensor().AsSpan().ToArray());

        // 縮尺を戻してから割るので 16ε / 5 は 3ε になり、2^-4 倍した時点で 0 に丸められる 5ε は寄与しない（推論と同じ仕様）
        foreach (var (multiple, expected) in new[] { (16, 3 * double.Epsilon), (5, 0.0) })
        {
            tape = new Tape();
            var subnormal = tape.Leaf(Tensor<double>.FromColumnMajor([1, 5, 1],
                [double.MaxValue, double.MaxValue, -double.MaxValue, -double.MaxValue, multiple * double.Epsilon]));
            Assert.Equal(expected, XMath.AveragePool2D(subnormal, 1, 5, default, 1, 1, false).Value[0, 0, 0]);
            Assert.Equal(expected, XMath.GlobalAveragePool2D(subnormal).Value[0]);
        }
    }

    private static ScalarNode Weighted<T>(Tape tape, TensorNode<T> y, T[] seed) where T : unmanaged, IFloatingPointIeee754<T> =>
        XMath.Sum(XMath.ColumnSums(XMath.Hadamard(y.ToMatrix(), tape.Constant(Matrix<T>.FromColumnMajor(y.Rows, y.Columns * y.MatrixCount, seed)))));

    private static void Same<T>(T[] expected, ReadOnlyTensorSpan<T> actual) where T : unmanaged, IFloatingPointIeee754<T> =>
        TestData.Same<T>(Tensor<T>.FromColumnMajor(actual.Lengths, expected), actual);

    private static Matrix<T> Column<T>(LinearAlgebra.Vector<T> v) where T : unmanaged, INumberBase<T> =>
        Matrix<T>.FromColumnMajor(v.Length, 1, v.AsSpan());
}
