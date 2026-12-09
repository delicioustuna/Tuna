using System.Numerics;
using System.Runtime.InteropServices;
using Tuna.LinearAlgebra;

namespace Tuna.NeuralNetwork.Tests;

/// <summary>
/// Dropout を定義どおりの基準と比べ、ベクトル・行列・テンソル、ビューのストライド、出力先、SIMD の端数によらず同じビットになることを確かめる
/// </summary>
public class DropoutTests
{
    // SIMD のレーン（float 8・double 4 の 2 本分）と端数、生成単位（1024 語）の前後、ブロック（4 語）の端数
    private static readonly int[] Lengths = [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 1023, 1024, 1025, 2051, 4100];

    private static readonly double[] Probabilities = [0.1, 0.5, 0.9];

    [Fact]
    public void VectorsMatchTheDefinition()
    {
        foreach (int length in Lengths)
        {
            foreach (double p in Probabilities)
            {
                CheckVector<float>(length, p, 11, 3);
                CheckVector<double>(length, p, 12, 4);
            }
        }
    }

    private static void CheckVector<T>(int length, double p, ulong seed, ulong streamId) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var x = TestData.To<T>(TestData.Uniform(length, 500 + length));
        var expected = DropoutReference.Forward(x, p, seed, streamId);
        var input = new LinearAlgebra.Vector<T>(x);
        Same(expected, Values(XMath.Dropout(input, p, seed, streamId)));
        var destination = new LinearAlgebra.Vector<T>(length);
        XMath.Dropout(input, p, seed, streamId, destination);
        Same(expected, Values(destination));
        var inPlace = new LinearAlgebra.Vector<T>(x);
        XMath.InPlace.Dropout(inPlace, p, seed, streamId);
        Same(expected, Values(inPlace));
    }

    [Fact]
    public void MatricesAndTensorsUseTheColumnMajorPosition()
    {
        // 行数が SIMD のレーンや 4 語のブロックで割り切れない形も含め、列優先に並べたベクトルと同じマスクになる
        foreach (var (rows, columns, count) in new[] { (1, 1, 1), (3, 5, 7), (8, 4, 2), (37, 10, 8), (1, 300, 5), (300, 1, 5), (64, 33, 3), (0, 4, 2), (4, 0, 2), (4, 2, 0) })
        {
            CheckShapes<float>(rows, columns, count, 0.3, 21, 5);
            CheckShapes<double>(rows, columns, count, 0.7, 22, 6);
        }
    }

    private static void CheckShapes<T>(int rows, int columns, int count, double p, ulong seed, ulong streamId) where T : unmanaged, IFloatingPointIeee754<T>
    {
        int length = rows * columns * count;
        var x = TestData.To<T>(TestData.Uniform(length, 510 + length));
        var expected = DropoutReference.Forward(x, p, seed, streamId);
        var tensor = Tensor<T>.FromColumnMajor([rows, columns, count], x);
        Same(expected, Values(XMath.Dropout(tensor, p, seed, streamId)));
        var matrix = Matrix<T>.FromColumnMajor(rows, columns * count, x);
        Same(expected, Values(XMath.Dropout(matrix, p, seed, streamId)));

        var tensorOut = new Tensor<T>(rows, columns, count);
        XMath.Dropout(tensor, p, seed, streamId, tensorOut);
        Same(expected, Values(tensorOut));
        var matrixOut = new Matrix<T>(rows, columns * count);
        XMath.Dropout(matrix, p, seed, streamId, matrixOut);
        Same(expected, Values(matrixOut));

        XMath.InPlace.Dropout(tensor, p, seed, streamId);
        Same(expected, Values(tensor));
        XMath.InPlace.Dropout(matrix, p, seed, streamId);
        Same(expected, Values(matrix));
    }

    [Fact]
    public void StridedViewsMatchContiguousCopies()
    {
        CheckViews<float>(0.4);
        CheckViews<double>(0.6);
    }

    private static void CheckViews<T>(double p) where T : unmanaged, IFloatingPointIeee754<T>
    {
        const ulong seed = 31, streamId = 7;

        // 間隔のあるベクトル（行列の 1 行）
        var grid = Matrix<T>.FromColumnMajor(5, 41, TestData.To<T>(TestData.Uniform(5 * 41, 520)));
        var row = grid.Row(2);
        var rowValues = Values(row.AsReadOnly());
        var rowOut = new Matrix<T>(3, 41);
        XMath.Dropout(row, p, seed, streamId, rowOut.Row(1));
        Same(DropoutReference.Forward(rowValues, p, seed, streamId), Values(rowOut.Row(1).AsReadOnly()));
        Same(DropoutReference.Forward(rowValues, p, seed, streamId), Values(XMath.Dropout(row, p, seed, streamId)));

        // 部分行列（列ストライドが行数と異なる）と転置（行ストライドが 1 でない）
        var source = Matrix<T>.FromColumnMajor(40, 30, TestData.To<T>(TestData.Uniform(40 * 30, 521)));
        var views = new Func<Matrix<T>, MatrixSpan<T>>[] { m => m[3..20, 2..29], m => m.T, m => m[5..6, ..], m => m.T[1..29, 4..9] };
        foreach (var select in views)
        {
            var view = select(source).AsReadOnly();
            var values = Values(view);
            var expected = DropoutReference.Forward(values, p, seed, streamId);
            Same(expected, Values(XMath.Dropout(view, p, seed, streamId)));

            // 出力先も入力と異なるストライドのビュー
            var wide = new Matrix<T>(view.Columns, view.Rows + 3);
            XMath.Dropout(view, p, seed, streamId, wide[..view.Columns, 1..(view.Rows + 1)].T);
            Same(expected, Values(wide[..view.Columns, 1..(view.Rows + 1)].T.AsReadOnly()));

            // 同じ領域へのインプレース
            var target = select(source.AsMatrixSpan().ToMatrix());
            XMath.Dropout(target.AsReadOnly(), p, seed, streamId, target);
            Same(expected, Values(target.AsReadOnly()));
            target = select(source.AsMatrixSpan().ToMatrix());
            XMath.InPlace.Dropout(target, p, seed, streamId);
            Same(expected, Values(target.AsReadOnly()));
        }

        // 高さ方向のスライス・転置・チャネルの一部を切り出したテンソル（行列としてまとめられない配置を含む）
        var feature = Tensor<T>.FromColumnMajor([6, 7, 9], TestData.To<T>(TestData.Uniform(6 * 7 * 9, 522)));
        var tensors = new Func<Tensor<T>, TensorSpan<T>>[] { f => f[.., .., 2..8], f => f.T, f => f[1..5, .., ..], f => f[.., 2..5, 1..9] };
        foreach (var select in tensors)
        {
            var view = select(feature).AsReadOnly();
            var values = Values(view);
            var expected = DropoutReference.Forward(values, p, seed, streamId);
            Same(expected, Values(XMath.Dropout(view, p, seed, streamId)));
            var lengths = view.Lengths;
            var output = new Tensor<T>((int)lengths[1], (int)lengths[0], (int)lengths[2]);
            XMath.Dropout(view, p, seed, streamId, output.T);
            Same(expected, Values(output.T.AsReadOnly()));
            var target = select(feature.AsTensorSpan().ToTensor());
            XMath.InPlace.Dropout(target, p, seed, streamId);
            Same(expected, Values(target.AsReadOnly()));
        }
    }

    [Fact]
    public void DroppedNaNAndInfinityBecomePositiveZero()
    {
        foreach (int length in new[] { 7, 64, 1031 })
        {
            CheckSpecial<float>(length, [float.NaN, float.PositiveInfinity, float.NegativeInfinity, -0f, float.MaxValue, -float.Epsilon]);
            CheckSpecial<double>(length, [double.NaN, double.PositiveInfinity, double.NegativeInfinity, -0.0, double.MaxValue, -double.Epsilon]);
        }
    }

    private static void CheckSpecial<T>(int length, T[] specials) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var x = Enumerable.Range(0, length).Select(i => specials[i % specials.Length]).ToArray();
        var y = Values(XMath.Dropout(new LinearAlgebra.Vector<T>(x), 0.5, 41, 0));
        var keep = DropoutReference.Keep(length, 0.5, 41, 0);
        Assert.Contains(false, keep);
        Assert.Contains(true, keep);
        for (int k = 0; k < length; k++)
        {
            if (keep[k])
            {
                // 2 倍は最大値をオーバーフローさせ、−0 と負の非正規化数の符号を保つ
                Assert.Equal(Bits(x[k] * T.CreateTruncating(2)), Bits(y[k]));
            }
            else
            {
                Assert.Equal(0L, Bits(y[k]));
            }
        }
    }

    [Fact]
    public void ZeroProbabilityCopiesTheInput()
    {
        // NaN の符号やペイロード、−0 もそのまま写す
        var x = new[] { float.NaN, -float.NaN, BitConverter.Int32BitsToSingle(0x7FC0_1234), -0f, 1.5f, float.NegativeInfinity, 3f, -2f, 7f };
        foreach (double zero in new[] { 0.0, -0.0 })
        {
            var input = new LinearAlgebra.Vector<float>(x);
            var y = XMath.Dropout(input, zero, 1, 2);
            Same(x, Values(y));
            var matrix = Matrix<float>.FromColumnMajor(3, 3, x);
            Same(x, Values(XMath.Dropout(matrix, zero, 1, 2)));
            var tensor = Tensor<float>.FromColumnMajor([3, 1, 3], x);
            Same(x, Values(XMath.Dropout(tensor, zero, 1, 2)));
            var output = new LinearAlgebra.Vector<float>(x.Length);
            XMath.Dropout(input, zero, 1, 2, output);
            Same(x, Values(output));
            XMath.InPlace.Dropout(input, zero, 1, 2);
            Same(x, Values(input));
            XMath.Dropout(tensor, zero, 1, 2, tensor);
            Same(x, Values(tensor));
        }
    }

    [Fact]
    public void InvalidArgumentsThrow()
    {
        var x = new LinearAlgebra.Vector<double>(8);
        var m = new Matrix<double>(3, 4);
        var t = new Tensor<double>(2, 3, 4);
        foreach (double p in new[] { -0.1, -double.Epsilon, 1.0, 1.5, double.NaN, double.PositiveInfinity, double.NegativeInfinity })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Dropout(x, p, 0, 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Dropout(x, p, 0, 0, new LinearAlgebra.Vector<double>(8)));
            Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Dropout(m, p, 0, 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Dropout(t, p, 0, 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => XMath.InPlace.Dropout(x, p, 0, 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => XMath.InPlace.Dropout(m, p, 0, 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => XMath.InPlace.Dropout(t, p, 0, 0));
        }

        // 1 未満で最大の値は有効
        Assert.Equal(8, XMath.Dropout(x, Math.BitDecrement(1.0), 0, 0).Length);

        Assert.Throws<ArgumentException>(() => XMath.Dropout(x, 0.5, 0, 0, new LinearAlgebra.Vector<double>(7)));
        Assert.Throws<ArgumentException>(() => XMath.Dropout(m, 0.5, 0, 0, new Matrix<double>(4, 3)));
        Assert.Throws<ArgumentException>(() => XMath.Dropout(t, 0.5, 0, 0, new Tensor<double>(2, 4, 3)));
        Assert.Throws<ArgumentException>(() => XMath.Dropout(x, 0, 0, 0, new LinearAlgebra.Vector<double>(9)));

        // 部分的な重なりは拒否し、完全に同じ領域は許す
        var buffer = new LinearAlgebra.Vector<double>(16);
        Assert.Throws<ArgumentException>(() => XMath.Dropout(buffer[0..8], 0.5, 0, 0, buffer[4..12]));
        XMath.Dropout(buffer[0..8], 0.5, 0, 0, buffer[8..16]);
        XMath.Dropout(buffer[0..8], 0.5, 0, 0, buffer[0..8]);
        var grid = new Matrix<double>(4, 4);
        Assert.Throws<ArgumentException>(() => XMath.Dropout(grid[0..2, ..], 0.5, 0, 0, grid[1..3, ..]));
        Assert.Throws<ArgumentException>(() => XMath.Dropout(grid, 0.5, 0, 0, grid.T));
        var cube = new Tensor<double>(2, 3, 4);
        Assert.Throws<ArgumentException>(() => XMath.Dropout(cube[.., .., 0..2], 0.5, 0, 0, cube[.., .., 1..3]));
        Assert.Throws<ArgumentException>(() => XMath.Dropout(cube[.., .., 0..2], 0, 0, 0, cube[.., .., 1..3]));

        Assert.Throws<NotSupportedException>(() => XMath.Dropout(new LinearAlgebra.Vector<Half>(4), 0.5, 0, 0));
        Assert.Throws<NotSupportedException>(() => XMath.InPlace.Dropout(new Tensor<Half>(1, 1, 1), 0.5, 0, 0));
    }

    [Fact]
    public void MisalignedViewsAreRejectedOnlyIfTheyShareBytes()
    {
        // 基点の差が要素サイズの倍数でないビューは、各要素が占めるバイトで重なりを判定する。オフセット 0 のビューはバイト [0, 4)・[12, 16)、
        // オフセット 5 のビューは [5, 9)・[17, 21) で共有するバイトがなく、オフセット 2 のビュー [2, 6)・[14, 18) はオフセット 0 のビューと重なる
        var bytes = new byte[24];
        var words = MemoryMarshal.Cast<byte, float>(bytes.AsSpan(0, 16));
        words[0] = 1.5f;
        words[3] = -2.5f;
        foreach (double p in new[] { 0.0, 0.5 })
        {
            // 各オーバーロードの前に出力先を NaN にし、それぞれが書き込んだことを確かめる
            var expected = DropoutReference.Forward([1.5f, -2.5f], p, 3, 4);
            Clear(bytes);
            XMath.Dropout(Vector(bytes, 0), p, 3, 4, Vector(bytes, 5));
            Same(expected, Values(Vector(bytes, 5).AsReadOnly()));
            Clear(bytes);
            XMath.Dropout(Matrix(bytes, 0), p, 3, 4, Matrix(bytes, 5));
            Same(expected, Values(Matrix(bytes, 5).AsReadOnly()));
            Clear(bytes);
            XMath.Dropout(Tensor(bytes, 0), p, 3, 4, Tensor(bytes, 5));
            Same(expected, Values(Tensor(bytes, 5).AsReadOnly()));

            Assert.Throws<ArgumentException>(() => XMath.Dropout(Vector(bytes, 0), p, 3, 4, Vector(bytes, 2)));
            Assert.Throws<ArgumentException>(() => XMath.Dropout(Matrix(bytes, 0), p, 3, 4, Matrix(bytes, 2)));
            Assert.Throws<ArgumentException>(() => XMath.Dropout(Tensor(bytes, 0), p, 3, 4, Tensor(bytes, 2)));
            Assert.Equal([1.5f, -2.5f], Values(Vector(bytes, 0).AsReadOnly()));
        }

        static void Clear(byte[] bytes)
        {
            var output = MemoryMarshal.Cast<byte, float>(bytes.AsSpan(5, 16));
            output[0] = float.NaN;
            output[3] = float.NaN;
        }

        static VectorSpan<float> Vector(byte[] bytes, int offset) => new(MemoryMarshal.Cast<byte, float>(bytes.AsSpan(offset, 16)), new nint[] { 2 }, new nint[] { 3 });

        static MatrixSpan<float> Matrix(byte[] bytes, int offset) => new(MemoryMarshal.Cast<byte, float>(bytes.AsSpan(offset, 16)), new nint[] { 2, 1 }, new nint[] { 3, 0 });

        static TensorSpan<float> Tensor(byte[] bytes, int offset) =>
            new(MemoryMarshal.Cast<byte, float>(bytes.AsSpan(offset, 16)), new nint[] { 2, 1, 1 }, new nint[] { 3, 0, 0 });
    }

    [Theory]
    [InlineData(0.1)]
    [InlineData(0.3)]
    [InlineData(0.5)]
    [InlineData(0.8)]
    public void DropRateMeanAndVarianceAreStatisticallyValid(double p)
    {
        // x = 1 なら y は確率 p で 0、確率 1 − p で s = 1 / (1 − p)。E[y] = 1、Var[y] = p / (1 − p)
        const int length = 1 << 20;
        var y = XMath.Dropout(LinearAlgebra.Vector<double>.Generate(length, _ => 1.0), p, 2026, 12).AsSpan().ToArray();
        double dropped = y.Count(v => v == 0) / (double)length;
        Assert.True(Math.Abs(dropped - p) <= 5 * Math.Sqrt(p * (1 - p) / length), $"drop rate {dropped} for p = {p}");
        double variance = p / (1 - p);
        double mean = y.Average();
        Assert.True(Math.Abs(mean - 1) <= 5 * Math.Sqrt(variance / length), $"mean {mean} for p = {p}");
        double sampleVariance = y.Sum(v => (v - mean) * (v - mean)) / (length - 1);
        Assert.True(Math.Abs(sampleVariance - variance) <= 0.02 * variance, $"variance {sampleVariance} != {variance}");

        // 一定の値の要素だけを s 倍し、残りは 0（float でも同じマスク）
        var single = XMath.Dropout(LinearAlgebra.Vector<float>.Generate(length, _ => 1f), p, 2026, 12).AsSpan().ToArray();
        float scale = (float)(1 / (1 - p));
        for (int k = 0; k < length; k++)
        {
            Assert.Equal(y[k] == 0 ? 0f : scale, single[k]);
        }
    }

    [Fact]
    public void StreamsAndSeedsGiveIndependentMasks()
    {
        const int length = 1 << 18;
        const double p = 0.5;
        var ones = LinearAlgebra.Vector<double>.Generate(length, _ => 1.0);
        var baseline = Kept(XMath.Dropout(ones, p, 9, 100));

        // 同じ引数なら完全に同じ
        Assert.Equal(baseline, Kept(XMath.Dropout(ones, p, 9, 100)));

        // 隣のストリーム・遠いストリーム・別のシードとは、一致する割合が独立な場合の p² + (1 − p)² に近い
        foreach (var (seed, streamId) in new[] { (9UL, 101UL), (9UL, 100UL + (1UL << 32)), (9UL, 100UL ^ (1UL << 63)), (10UL, 100UL) })
        {
            var other = Kept(XMath.Dropout(ones, p, seed, streamId));
            double agree = baseline.Zip(other, (a, b) => a == b).Count(e => e) / (double)length;
            double expected = p * p + (1 - p) * (1 - p);
            Assert.True(Math.Abs(agree - expected) <= 5 * Math.Sqrt(expected * (1 - expected) / length), $"({seed}, {streamId}): {agree}");
        }

        // 1 つのストリームの中で隣り合う要素の組も独立（4 語のブロックの中と境界）
        for (int lag = 1; lag <= 4; lag++)
        {
            int agree = 0;
            for (int k = lag; k < length; k++)
            {
                agree += baseline[k] == baseline[k - lag] ? 1 : 0;
            }

            double rate = agree / (double)(length - lag);
            Assert.True(Math.Abs(rate - 0.5) <= 5 * Math.Sqrt(0.25 / length), $"lag {lag}: {rate}");
        }

        static bool[] Kept(LinearAlgebra.Vector<double> y) => y.AsSpan().ToArray().Select(v => v != 0).ToArray();
    }

    [Fact]
    public void WordsEqualToTheThresholdAreKept()
    {
        foreach (var (streamId, position, word) in DropoutReference.BoundaryWords)
        {
            Assert.Equal(word, DropoutReference.Word(DropoutReference.BoundarySeed, streamId, position));

            // u·2⁻³² < p のときだけ落とすので、p = u·2⁻³² とその直前では残し、直後では落とす（u = 0 は正の最小値で落とす）
            double at = word / 4294967296.0;
            var cases = at == 0
                ? new[] { (double.Epsilon, false) }
                : new[] { (Math.BitDecrement(at), true), (at, true), (Math.BitIncrement(at), false) };
            foreach (var (p, kept) in cases)
            {
                CheckWord<float>(p, streamId, position, kept);
                CheckWord<double>(p, streamId, position, kept);
            }
        }
    }

    // 連続したベクトル（SIMD 経路）と間隔のあるベクトル（スカラー経路）の両方で、境界の語の位置を確かめる
    private static void CheckWord<T>(double p, ulong streamId, int position, bool kept) where T : unmanaged, IFloatingPointIeee754<T>
    {
        const int length = 64;
        var x = TestData.To<T>(TestData.Uniform(length, 530));
        var expected = DropoutReference.Forward(x, p, DropoutReference.BoundarySeed, streamId);
        Assert.Equal(kept, expected[position] != T.Zero);

        Same(expected, Values(XMath.Dropout(new LinearAlgebra.Vector<T>(x), p, DropoutReference.BoundarySeed, streamId)));
        var grid = Matrix<T>.FromColumnMajor(3, length, [.. x.SelectMany(v => new[] { T.NaN, v, T.NaN })]);
        Same(expected, Values(XMath.Dropout(grid.Row(1), p, DropoutReference.BoundarySeed, streamId)));
    }

    [Fact]
    public void TinyAndLargeProbabilitiesFollowThe32BitResolution()
    {
        // u·2⁻³² < p なので、2⁻³² 以下の正の p では u = 0 の要素だけを落とし、1 − 2⁻³² より大きい p ではすべての要素を落とす
        const int length = 4096;
        var x = LinearAlgebra.Vector<double>.Generate(length, i => i + 1.0);
        foreach (double p in new[] { double.Epsilon, 1e-300, Math.Pow(2, -32), Math.Pow(2, -32) * 1.5, 0.25, Math.BitDecrement(1.0) })
        {
            var expected = DropoutReference.Forward(x.AsSpan().ToArray(), p, 77, 1);
            Same(expected, Values(XMath.Dropout(x, p, 77, 1)));
        }

        Assert.All(Values(XMath.Dropout(x, Math.BitDecrement(1.0), 77, 1)), v => Assert.Equal(0.0, v));
    }

    [Fact]
    public void EmptyContainersAreAccepted()
    {
        Assert.Equal(0, XMath.Dropout(new LinearAlgebra.Vector<float>(0), 0.5, 1, 1).Length);
        var matrix = XMath.Dropout(new Matrix<double>(0, 3), 0.5, 1, 1);
        Assert.Equal((0, 3), (matrix.Rows, matrix.Columns));
        var empty = XMath.Dropout(new Tensor<double>(2, 0, 3), 0.5, 1, 1);
        Assert.Equal([2, 0, 3], empty.Lengths.ToArray());
        XMath.InPlace.Dropout(new Tensor<float>(0, 0, 0), 0.5, 1, 1);
    }

    private static T[] Values<T>(ReadOnlyVectorSpan<T> x) where T : unmanaged, INumberBase<T> => x.ToVector().AsSpan().ToArray();

    private static T[] Values<T>(ReadOnlyMatrixSpan<T> x) where T : unmanaged, INumberBase<T> => x.ToMatrix().AsSpan().ToArray();

    private static T[] Values<T>(ReadOnlyTensorSpan<T> x) where T : unmanaged, INumberBase<T> => x.ToTensor().AsSpan().ToArray();

    private static T[] Values<T>(LinearAlgebra.Vector<T> x) where T : unmanaged, INumberBase<T> => x.AsSpan().ToArray();

    private static T[] Values<T>(Matrix<T> x) where T : unmanaged, INumberBase<T> => x.AsSpan().ToArray();

    private static T[] Values<T>(Tensor<T> x) where T : unmanaged, INumberBase<T> => x.AsSpan().ToArray();

    private static void Same<T>(T[] expected, T[] actual) where T : unmanaged
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int k = 0; k < expected.Length; k++)
        {
            Assert.True(Bits(expected[k]) == Bits(actual[k]), $"element {k}: {expected[k]} != {actual[k]}");
        }
    }

    private static long Bits<T>(T value) where T : unmanaged =>
        typeof(T) == typeof(float) ? BitConverter.SingleToInt32Bits((float)(object)value) : BitConverter.DoubleToInt64Bits((double)(object)value);
}
