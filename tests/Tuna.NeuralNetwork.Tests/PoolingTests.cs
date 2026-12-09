using System.Numerics;

namespace Tuna.NeuralNetwork.Tests;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;

/// <summary>
/// 2 次元プーリングを定義どおりの基準と比べ、ビュー・チャネル数（SIMD と端数）・出力先によらず同じビットになることを確かめる
/// </summary>
public class PoolingTests
{
    public static TheoryData<int, int, int, int, int, int, int, int, int> Cases => new()
    {
        // channels, width, height, kh, kw, sh, sw, dh, dw
        { 1, 1, 1, 1, 1, 1, 1, 1, 1 },
        { 3, 9, 6, 3, 3, 1, 1, 1, 1 },     // 重なる窓
        { 4, 17, 3, 1, 3, 1, 2, 1, 1 },
        { 6, 7, 12, 3, 3, 2, 2, 2, 1 },    // 高さ方向のダイレーション
        { 2, 15, 9, 2, 4, 2, 3, 2, 2 },
        { 37, 10, 8, 3, 3, 2, 2, 1, 1 },   // SIMD のレーンと端数のチャネル
        { 64, 5, 4, 3, 1, 1, 1, 1, 1 },
    };

    // 対称・非対称のパディング。窓が入力と重ならない組み合わせは例外になることを確かめる
    private static readonly Padding2D[] Paddings = [default, new(1, 1), new(1, 0, 0, 2), new(2, 0, 1, 3)];

    [Theory]
    [MemberData(nameof(Cases))]
    public void PoolingMatchesDefinition(int channels, int width, int height, int kh, int kw, int sh, int sw, int dh, int dw)
    {
        Check<float>(channels, width, height, kh, kw, sh, sw, dh, dw);
        Check<double>(channels, width, height, kh, kw, sh, sw, dh, dw);
    }

    private static void Check<T>(int channels, int width, int height, int kh, int kw, int sh, int sw, int dh, int dw)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        var values = TestData.Rounded<T>(TestData.Uniform(channels * width * height, 300));
        var x = TestData.To<T>(values);
        var input = Tensor<T>.FromColumnMajor([channels, width, height], x);
        foreach (var padding in Paddings)
        {
            var s = new PoolCase(channels, width, height, kh, kw, sh, sw, dh, dw, padding);
            if (!s.EveryWindowOverlaps)
            {
                Assert.Throws<ArgumentException>(() => XMath.MaxPool2D(input, kh, kw, padding, sh, sw, dh, dw));
            }
            else
            {
                var expected = Tensor<T>.FromColumnMajor(s.OutputLengths, PoolingReference.Max(x, s, out _));
                var actual = XMath.MaxPool2D(input, kh, kw, padding, sh, sw, dh, dw);
                Assert.Equal(s.OutputLengths, actual.Lengths.ToArray());
                TestData.Same<T>(expected, actual);
                var destination = new Tensor<T>(s.OutputLengths);
                XMath.MaxPool2D(input, kh, kw, padding, sh, sw, dh, dw, destination);
                TestData.Same<T>(expected, destination);
                if (dh == 1 && dw == 1)
                {
                    TestData.Same<T>(expected, XMath.MaxPool2D(input, kh, kw, padding, sh, sw));
                }
            }

            var a = s with { DilationHeight = 1, DilationWidth = 1 };
            if (!a.EveryWindowOverlaps)
            {
                Assert.Throws<ArgumentException>(() => XMath.AveragePool2D(input, kh, kw, padding, sh, sw, true));
                continue;
            }

            foreach (bool countIncludePad in new[] { false, true })
            {
                var expected = Tensor<T>.FromColumnMajor(a.OutputLengths, PoolingReference.Average(x, a, countIncludePad));
                var actual = XMath.AveragePool2D(input, kh, kw, padding, sh, sw, countIncludePad);
                Assert.Equal(a.OutputLengths, actual.Lengths.ToArray());
                TestData.Same<T>(expected, actual);
                TestData.Close<T>(PoolingReference.Average(values, a, countIncludePad), actual, TestData.Tolerance<T>());
                var destination = new Tensor<T>(a.OutputLengths);
                XMath.AveragePool2D(input, kh, kw, padding, sh, sw, countIncludePad, destination);
                TestData.Same<T>(expected, destination);
            }
        }
    }

    [Fact]
    public void AllNegativeInputsAreNotClampedByThePadding()
    {
        var x = new Tensor<double>(2, 4, 3);
        var data = x.AsSpan();
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = -1 - i;
        }

        var padding = new Padding2D(1, 1);
        var max = XMath.MaxPool2D(x, 3, 3, padding, 1, 1);
        Assert.All(max.AsSpan().ToArray(), v => Assert.True(v < 0));
        Assert.Equal(-1, max[0, 0, 0]);
        Assert.Equal(-2, max[1, 0, 0]);

        // 左上の窓は (w, h) ∈ {0, 1} × {0, 1} の 4 要素と、パディングの 5 要素
        double sum = x[0, 0, 0] + x[0, 1, 0] + x[0, 0, 1] + x[0, 1, 1];
        Assert.Equal(sum / 4, XMath.AveragePool2D(x, 3, 3, padding, 1, 1, false)[0, 0, 0], 15);
        Assert.Equal(sum / 9, XMath.AveragePool2D(x, 3, 3, padding, 1, 1, true)[0, 0, 0], 15);
        Assert.Equal(-1, XMath.GlobalMaxPool2D(x)[0]);
    }

    [Fact]
    public void TiesNaNAndSignedZerosFollowIndexOfMax()
    {
        Special<float>();
        Special<double>();
    }

    private static void Special<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        // SIMD の 2 本分と端数のチャネル、および 1 チャネル（スカラー経路）
        foreach (int channels in new[] { 2 * System.Numerics.Vector<T>.Count + 3, 1 })
        {
            const int width = 7, height = 6;
            var x = PoolingReference.SpecialValues<T>(channels * width * height, 310 + channels);
            var input = Tensor<T>.FromColumnMajor([channels, width, height], x);
            var s = new PoolCase(channels, width, height, 3, 3, 1, 2, 1, 1, new Padding2D(1, 1));
            TestData.Same<T>(Tensor<T>.FromColumnMajor(s.OutputLengths, PoolingReference.Max(x, s, out _)),
                XMath.MaxPool2D(input, 3, 3, s.Padding, 1, 2));

            var global = new PoolCase(channels, width, height, height, width, 1, 1, 1, 1, default);
            var expected = PoolingReference.Max(x, global, out _);
            TestData.Same<T>(Matrix<T>.FromColumnMajor(channels, 1, expected), Column(XMath.GlobalMaxPool2D(input)));
        }
    }

    [Fact]
    public void ViewsAndDestinationsGiveTheSameBits()
    {
        Views<float>();
        Views<double>();
    }

    private static void Views<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        const int channels = 21, width = 9, height = 8;
        var input = Tensor<T>.FromColumnMajor([channels, width, height], TestData.To<T>(TestData.Uniform(channels * width * height, 320)));
        var padding = new Padding2D(1, 0, 1, 1);
        var max = XMath.MaxPool2D(input, 3, 2, padding, 2, 1, 1, 2);
        var average = XMath.AveragePool2D(input, 3, 2, padding, 2, 1, true);
        var globalMax = Column(XMath.GlobalMaxPool2D(input));
        var globalAverage = Column(XMath.GlobalAveragePool2D(input));

        // 大きなテンソルの一部（チャネル方向は連続、位置の間隔が大きい）
        var larger = new Tensor<T>(channels + 3, width + 2, height + 1);
        var part = larger[1..(channels + 1), 2..(width + 2), 1..];
        input.AsTensorSpan().CopyTo(part);
        TestData.Same<T>(max, XMath.MaxPool2D(part, 3, 2, padding, 2, 1, 1, 2));
        TestData.Same<T>(average, XMath.AveragePool2D(part, 3, 2, padding, 2, 1, true));
        TestData.Same<T>(globalMax, Column(XMath.GlobalMaxPool2D(part)));
        TestData.Same<T>(globalAverage, Column(XMath.GlobalAveragePool2D(part)));

        // チャネル方向が連続しない入力と出力先（行と列を入れ替えたテンソルの転置ビュー）
        var swapped = new Tensor<T>(width, channels, height);
        input.AsTensorSpan().CopyTo(swapped.T);
        var destination = new Tensor<T>((int)max.Lengths[1], channels, (int)max.Lengths[2]);
        XMath.MaxPool2D(swapped.T, 3, 2, padding, 2, 1, 1, 2, destination.T);
        TestData.Same<T>(max, destination.T);
        var averageDestination = new Tensor<T>((int)average.Lengths[1], channels, (int)average.Lengths[2]);
        XMath.AveragePool2D(swapped.T, 3, 2, padding, 2, 1, true, averageDestination.T);
        TestData.Same<T>(average, averageDestination.T);

        // 間隔のあるベクトルの出力先（行列の 1 行）
        var rows = new Matrix<T>(3, channels);
        XMath.GlobalMaxPool2D(swapped.T, rows.Row(1));
        TestData.Same<T>(globalMax, Column(rows.Row(1).ToVector()));
        XMath.GlobalAveragePool2D(swapped.T, rows.Row(2));
        TestData.Same<T>(globalAverage, Column(rows.Row(2).ToVector()));
    }

    [Fact]
    public void VectorLanesAndTheScalarTailGiveTheSameBits()
    {
        Lanes<float>();
        Lanes<double>();
    }

    // 多チャネル（SIMD と端数）の結果の各チャネルが、1 チャネルずつ（スカラー経路）計算した結果と同じビットになる
    private static void Lanes<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        const int channels = 37, width = 11, height = 7;
        var input = Tensor<T>.FromColumnMajor([channels, width, height], TestData.To<T>(TestData.Uniform(channels * width * height, 330)));
        var padding = new Padding2D(1, 1);
        var max = XMath.MaxPool2D(input, 3, 3, padding, 1, 2);
        var average = XMath.AveragePool2D(input, 3, 3, padding, 1, 2, false);
        var included = XMath.AveragePool2D(input, 3, 3, padding, 1, 2, true);
        for (int c = 0; c < channels; c++)
        {
            var single = input[c..(c + 1), .., ..];
            TestData.Same<T>(max[c..(c + 1), .., ..], XMath.MaxPool2D(single, 3, 3, padding, 1, 2));
            TestData.Same<T>(average[c..(c + 1), .., ..], XMath.AveragePool2D(single, 3, 3, padding, 1, 2, false));
            TestData.Same<T>(included[c..(c + 1), .., ..], XMath.AveragePool2D(single, 3, 3, padding, 1, 2, true));
        }
    }

    [Fact]
    public void GlobalPoolingMatchesAFullWindowAndRowMeans()
    {
        Global<float>();
        Global<double>();
    }

    private static void Global<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        const int channels = 19, width = 13, height = 5;
        var values = TestData.Rounded<T>(TestData.Uniform(channels * width * height, 340));
        var input = Tensor<T>.FromColumnMajor([channels, width, height], TestData.To<T>(values));
        TestData.Same<T>(XMath.MaxPool2D(input, height, width, default, 1, 1).AsMatrix(), Column(XMath.GlobalMaxPool2D(input)));
        TestData.Same<T>(Column(XMath.RowMeans(input.AsMatrix())), Column(XMath.GlobalAveragePool2D(input)));

        var mean = new double[channels];
        for (int i = 0; i < values.Length; i++)
        {
            mean[i % channels] += values[i] / (width * height);
        }

        TestData.Close<T>(mean, Column(XMath.GlobalAveragePool2D(input)), TestData.Tolerance<T>());
    }

    [Fact]
    public void EmptyOutputsHaveTheExpectedShape()
    {
        var noChannels = new Tensor<float>(0, 4, 4);
        Assert.Equal(new nint[] { 0, 2, 2 }, XMath.MaxPool2D(noChannels, 2, 2, default, 2, 2).Lengths.ToArray());
        Assert.Equal(new nint[] { 0, 2, 2 }, XMath.AveragePool2D(noChannels, 2, 2, default, 2, 2, true).Lengths.ToArray());
        Assert.Equal(0, XMath.GlobalMaxPool2D(noChannels).Length);
        Assert.Equal(0, XMath.GlobalAveragePool2D(noChannels).Length);

        // 窓が入力とパディングより大きい場合は出力の幅と高さが 0
        var small = new Tensor<double>(2, 2, 2);
        Assert.Equal(new nint[] { 2, 0, 0 }, XMath.MaxPool2D(small, 3, 3, default, 1, 1).Lengths.ToArray());
        Assert.Equal(new nint[] { 2, 0, 0 }, XMath.AveragePool2D(small, 3, 3, default, 1, 1, false).Lengths.ToArray());
    }

    [Fact]
    public void EmptyOutputsSkipTheWindowCheck()
    {
        // 片方の軸だけが 0 の出力 [1, 2, 0] と [1, 0, 2] は空なので、もう一方の軸の窓が入力と重ならなくても例外にしない
        var x = new Tensor<float>(1, 1, 1);
        var wide = new Padding2D(0, 0, 1, 0);
        var tall = new Padding2D(1, 0, 0, 0);
        nint[] wideShape = [1, 2, 0], tallShape = [1, 0, 2];
        Assert.Equal(wideShape, XMath.MaxPool2D(x, 2, 1, wide, 1, 1).Lengths.ToArray());
        Assert.Equal(tallShape, XMath.MaxPool2D(x, 1, 2, tall, 1, 1, 1, 1).Lengths.ToArray());
        XMath.MaxPool2D(x, 2, 1, wide, 1, 1, new Tensor<float>(wideShape));
        XMath.MaxPool2D(x, 1, 2, tall, 1, 1, 1, 1, new Tensor<float>(tallShape));
        foreach (bool countIncludePad in new[] { false, true })
        {
            Assert.Equal(wideShape, XMath.AveragePool2D(x, 2, 1, wide, 1, 1, countIncludePad).Lengths.ToArray());
            Assert.Equal(tallShape, XMath.AveragePool2D(x, 1, 2, tall, 1, 1, countIncludePad).Lengths.ToArray());
            XMath.AveragePool2D(x, 2, 1, wide, 1, 1, countIncludePad, new Tensor<float>(wideShape));
            XMath.AveragePool2D(x, 1, 2, tall, 1, 1, countIncludePad, new Tensor<float>(tallShape));
        }

        // チャネル数が 0 の出力 [0, 2, 1] も空なので、重ならない窓があっても例外にしない
        var none = new Tensor<float>(0, 1, 1);
        nint[] noneShape = [0, 2, 1];
        Assert.Equal(noneShape, XMath.MaxPool2D(none, 1, 1, wide, 1, 1).Lengths.ToArray());
        Assert.Equal(noneShape, XMath.MaxPool2D(none, 1, 1, wide, 1, 1, 1, 1).Lengths.ToArray());
        XMath.MaxPool2D(none, 1, 1, wide, 1, 1, new Tensor<float>(noneShape));
        foreach (bool countIncludePad in new[] { false, true })
        {
            Assert.Equal(noneShape, XMath.AveragePool2D(none, 1, 1, wide, 1, 1, countIncludePad).Lengths.ToArray());
            XMath.AveragePool2D(none, 1, 1, wide, 1, 1, countIncludePad, new Tensor<float>(noneShape));
        }

        // 出力が空でなければ、重ならない窓は従来どおり例外
        Assert.Throws<ArgumentException>(() => XMath.MaxPool2D(new Tensor<float>(1, 1, 2), 2, 1, wide, 1, 1));
        Assert.Throws<ArgumentException>(() => XMath.MaxPool2D(new Tensor<float>(1, 1, 1), 1, 1, wide, 1, 1));
    }

    [Fact]
    public void EmptyOutputsDoNotOverflowWhenWidthTimesHeightExceedsInt32()
    {
        // チャネル数が 0 なら、幅×高さ（46341² > int.MaxValue）が int に収まらなくても要素数は 0 なので空の結果を返す
        var x = new Tensor<float>(0, 46_341, 46_341);
        nint[] shape = [0, 46_341, 46_341];
        Assert.Equal(shape, XMath.MaxPool2D(x, 1, 1, default, 1, 1).Lengths.ToArray());
        Assert.Equal(shape, XMath.MaxPool2D(x, 1, 1, default, 1, 1, 2, 2).Lengths.ToArray());
        XMath.MaxPool2D(x, 1, 1, default, 1, 1, new Tensor<float>(shape));
        foreach (bool countIncludePad in new[] { false, true })
        {
            Assert.Equal(shape, XMath.AveragePool2D(x, 1, 1, default, 1, 1, countIncludePad).Lengths.ToArray());
            XMath.AveragePool2D(x, 1, 1, default, 1, 1, countIncludePad, new Tensor<float>(shape));
        }

        Assert.Equal(0, XMath.GlobalMaxPool2D(x).Length);
        Assert.Equal(0, XMath.GlobalAveragePool2D(x).Length);
    }

    [Fact]
    public void AnOverflowingWindowSumStillGivesAFiniteMean()
    {
        Overflow<float>();
        Overflow<double>();
    }

    // 有限な入力の途中の和だけがオーバーフローしても、XMath.Mean・GlobalAveragePool2D と同じく有限な平均を返す
    private static void Overflow<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        T max = typeof(T) == typeof(float) ? (T)(object)float.MaxValue : (T)(object)double.MaxValue;
        var pair = Tensor<T>.FromColumnMajor([1, 2, 1], [max, max]);
        Assert.Equal(max, XMath.AveragePool2D(pair, 1, 2, default, 1, 1, false)[0, 0, 0]);
        Assert.Equal(max, XMath.GlobalAveragePool2D(pair)[0]);
        Assert.Equal(-max, XMath.AveragePool2D(Tensor<T>.FromColumnMajor([1, 2, 1], [-max, -max]), 1, 2, default, 1, 1, true)[0, 0, 0]);

        // パディングを分母に含めると 2/3 倍
        var third = XMath.AveragePool2D(pair, 1, 3, new Padding2D(0, 0, 1, 0), 1, 1, true)[0, 0, 0];
        Assert.True(Math.Abs(double.CreateTruncating(third) / (double.CreateTruncating(max) / 3 * 2) - 1) <= TestData.Tolerance<T>());

        // SIMD のレーンと端数のチャネルに、オーバーフローする窓・しない窓・∞・NaN を混ぜても基準とビット単位で一致する
        int channels = 2 * System.Numerics.Vector<T>.Count + 3;
        const int width = 3, height = 2;
        var values = TestData.Uniform(channels * width * height, 350, -1, 1);
        var x = values.Select(v => T.CreateTruncating(v) * max).ToArray();
        x[0] = T.PositiveInfinity;
        x[channels] = T.NegativeInfinity;
        x[1 + channels] = T.NaN;
        var input = Tensor<T>.FromColumnMajor([channels, width, height], x);
        foreach (bool countIncludePad in new[] { false, true })
        {
            var s = new PoolCase(channels, width, height, 2, 2, 1, 1, 1, 1, new Padding2D(1, 1));
            var expected = PoolingReference.Average(x, s, countIncludePad);
            TestData.Same<T>(Tensor<T>.FromColumnMajor(s.OutputLengths, expected), XMath.AveragePool2D(input, 2, 2, s.Padding, 1, 1, countIncludePad));
            Assert.Contains(expected, v => !T.IsFinite(v));
            Assert.All(expected.Where((_, i) => i % channels >= 2), v => Assert.True(T.IsFinite(v)));
        }
    }

    [Fact]
    public void RescalingKeepsTheMeanFiniteAndMayRoundTinyElements()
    {
        Subnormal<float>();
        Subnormal<double>();
    }

    // 途中の和だけがオーバーフローし、平均が非正規化数になる窓（n = 5 なので要素を 2^-4 倍して足し直す）。
    // 縮尺を戻した和を割るので 16ε / 5 は 3ε になる。縮尺の時点で非正規化数付近の要素は丸められる仕様なので、
    // 12ε は ε·2^4 = 16ε として（真の平均 2.4ε に対して 3ε）、5ε と 7ε は 0 として（真の平均 ε に対して 0）扱われる
    private static void Subnormal<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        T max = typeof(T) == typeof(float) ? (T)(object)float.MaxValue : (T)(object)double.MaxValue;
        (T[] Window, T Mean)[] cases =
        [
            ([max, max, -max, -max, Tiny(16)], Tiny(3)),
            ([max, max, -max, -max, Tiny(12)], Tiny(3)),
            ([max, max, -max, -max, Tiny(5)], T.Zero),
            ([max, Tiny(7), max, -max, -max], T.Zero),
            ([T.One, T.CreateTruncating(2), T.CreateTruncating(3), T.CreateTruncating(4), T.CreateTruncating(5)], T.CreateTruncating(3)),
        ];
        foreach (var (window, expected) in cases)
        {
            var single = Tensor<T>.FromColumnMajor([1, 5, 1], window);
            Assert.Equal(expected, XMath.AveragePool2D(single, 1, 5, default, 1, 1, false)[0, 0, 0]);
            Assert.Equal(expected, XMath.GlobalAveragePool2D(single)[0]);
        }

        // パディングを分母に含めると 6 で割る（16ε / 6 → 3ε）
        var padding = new Padding2D(0, 0, 0, 1);
        Assert.Equal(Tiny(3), XMath.AveragePool2D(Tensor<T>.FromColumnMajor([1, 5, 1], cases[0].Window), 1, 6, padding, 1, 1, true)[0, 0, 0]);

        // SIMD のレーンと端数のチャネルに、上の窓を順に割り当てる
        int channels = System.Numerics.Vector<T>.Count + 3;
        var x = new T[channels * 5];
        for (int w = 0; w < 5; w++)
        {
            for (int c = 0; c < channels; c++)
            {
                x[c + channels * w] = cases[c % cases.Length].Window[w];
            }
        }

        var y = XMath.AveragePool2D(Tensor<T>.FromColumnMajor([channels, 5, 1], x), 1, 5, default, 1, 1, false);
        for (int c = 0; c < channels; c++)
        {
            Assert.Equal(cases[c % cases.Length].Mean, y[c, 0, 0]);
        }

        static T Tiny(int multiple) => T.CreateTruncating(multiple) * T.Epsilon;
    }

    [Fact]
    public void InvalidArgumentsThrow()
    {
        var x = new Tensor<float>(2, 4, 4);
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.MaxPool2D(x, 0, 2, default, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.MaxPool2D(x, 2, 2, default, 1, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.MaxPool2D(x, 2, 2, default, 1, 1, 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.MaxPool2D(x, 2, 2, new Padding2D(-1, 0), 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.AveragePool2D(x, 2, -1, default, 1, 1, true));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.AveragePool2D(x, 2, 2, default, 0, 1, true));

        // パディングだけの窓（1×1 の窓とパディング 1）、ダイレーションで入力を飛び越える窓
        Assert.Throws<ArgumentException>(() => XMath.MaxPool2D(x, 1, 1, new Padding2D(1, 0), 1, 1));
        Assert.Throws<ArgumentException>(() => XMath.AveragePool2D(x, 1, 1, new Padding2D(0, 0, 0, 1), 1, 1, false));
        Assert.Throws<ArgumentException>(() => XMath.MaxPool2D(new Tensor<float>(1, 1, 1), 2, 1, new Padding2D(1, 1, 0, 0), 1, 1, 2, 1));

        Assert.Throws<ArgumentException>(() => XMath.GlobalMaxPool2D(new Tensor<float>(2, 0, 3)));
        Assert.Throws<ArgumentException>(() => XMath.GlobalAveragePool2D(new Tensor<float>(2, 3, 0)));

        // 出力先の形状と重なり
        Assert.Throws<ArgumentException>(() => XMath.MaxPool2D(x, 2, 2, default, 2, 2, new Tensor<float>(2, 2, 3)));
        Assert.Throws<ArgumentException>(() => XMath.AveragePool2D(x, 2, 2, default, 2, 2, true, new Tensor<float>(1, 2, 2)));
        Assert.Throws<ArgumentException>(() => XMath.MaxPool2D(x, 1, 1, default, 1, 1, x));
        Assert.Throws<ArgumentException>(() => XMath.GlobalMaxPool2D(x, new LinearAlgebra.Vector<float>(3)));
        Assert.Throws<ArgumentException>(() => XMath.GlobalAveragePool2D(x, x.AsMatrix().Column(0)));

        Assert.Throws<NotSupportedException>(() => XMath.MaxPool2D(new Tensor<Half>(1, 2, 2), 2, 2, default, 1, 1));
        Assert.Throws<NotSupportedException>(() => XMath.GlobalAveragePool2D(new Tensor<Half>(1, 2, 2)));
    }

    private static Matrix<T> Column<T>(LinearAlgebra.Vector<T> v) where T : unmanaged, INumberBase<T> =>
        Matrix<T>.FromColumnMajor(v.Length, 1, v.AsSpan());
}
