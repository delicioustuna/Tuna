using System.Runtime.InteropServices;
using Tuna.LinearAlgebra;
using Complex = System.Numerics.Complex;

namespace Tuna.Tests.LinearAlgebra;

/// <summary>
/// <c>XMath.Embedding</c> が列 <c>i</c> に <c>table</c> の列 <c>indices[i]</c> をビット単位でそのままコピーすること。
/// 添字の重複・空・範囲外、転置や部分行列のビュー、出力先の形状と重なりの検査を確かめる。
/// </summary>
[Trait("LinearAlgebra", "XMath")]
public class EmbeddingTests
{
    [Fact]
    public void EmbeddingCopiesTheIndexedColumnsForEveryElementType()
    {
        var random = new Random(20261226);
        foreach ((int rows, int columns) in new[] { (1, 1), (3, 5), (8, 4), (17, 9) })
        {
            int[] indices = [.. Enumerable.Range(0, columns + 3).Select(_ => random.Next(columns))];
            double[] values = [.. Enumerable.Range(0, rows * columns).Select(_ => random.NextDouble() - 0.5)];
            // NaN のペイロードや -0 もそのままコピーする
            values[0] = BitConverter.Int64BitsToDouble(unchecked((long)0xFFF4_0000_0000_0001UL));
            values[^1] = -0.0;
            CheckBits(rows, columns, values, indices);
            CheckBits(rows, columns, [.. values.Select(v => (float)v)], indices);
            CheckBits(rows, columns, [.. values.Select(v => (Half)v)], indices);
            CheckBits(rows, columns, [.. Enumerable.Range(0, rows * columns).Select(i => i * 7 - 3)], indices);
            CheckBits(rows, columns, [.. values.Select((v, i) => new Complex(v, -i))], indices);
        }
    }

    private static void CheckBits<T>(int rows, int columns, T[] values, int[] indices) where T : unmanaged, System.Numerics.INumberBase<T>
    {
        var table = Matrix<T>.FromColumnMajor(rows, columns, values);
        T[] expected = [.. indices.SelectMany(j => Enumerable.Range(0, rows).Select(i => values[i + j * rows]))];
        var result = XMath.Embedding(table, indices);
        Assert.Equal(rows, result.Rows);
        Assert.Equal(indices.Length, result.Columns);
        Assert.Equal(Bytes(expected), Bytes(result.AsSpan().ToArray()));
        var destination = new Matrix<T>(rows, indices.Length);
        Assert.Same(destination, XMath.Embedding(table, indices, destination));
        Assert.Equal(Bytes(expected), Bytes(destination.AsSpan().ToArray()));
    }

    private static byte[] Bytes<T>(T[] values) where T : unmanaged => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    [Fact]
    public void EmbeddingReadsAndWritesStridedViews()
    {
        var storage = Matrix<double>.Generate(5, 6, (i, j) => 10 * i + j);
        // 転置ビューの列は元の行列の行、部分行列の列は元の列の一部
        Assert.Equal([30.0, 31, 32, 33, 34, 35, 10, 11, 12, 13, 14, 15], XMath.Embedding(storage.T, [3, 1]).AsSpan().ToArray());
        Assert.Equal([14.0, 24, 34, 12, 22, 32, 14, 24, 34], XMath.Embedding(storage[1..4, 2..5], [2, 0, 2]).AsSpan().ToArray());

        double[] target = new double[12];
        target.AsSpan().Fill(-1);
        // 出力先は 3 × 2 の部分行列（列の間隔は 4）
        var destination = new MatrixSpan<double>(target, [3, 2], [1, 4]);
        XMath.Embedding(storage[1..4, ..], [5, 0], destination);
        Assert.Equal([15.0, 25, 35, -1, 10, 20, 30, -1, -1, -1, -1, -1], target);
    }

    [Fact]
    public void EmptyIndicesAndEmptyTablesGiveEmptyResults()
    {
        var table = Matrix<double>.Generate(3, 2, (i, j) => i + j);
        var none = XMath.Embedding(table, []);
        Assert.Equal((3, 0), (none.Rows, none.Columns));
        var noRows = XMath.Embedding(new Matrix<float>(0, 4), [3, 0, 3]);
        Assert.Equal((0, 3), (noRows.Rows, noRows.Columns));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Embedding(new Matrix<double>(2, 0), [0]));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Embedding(new Matrix<double>(0, 0), [0]));
    }

    [Fact]
    public void OutOfRangeIndicesThrowBeforeAnyWrite()
    {
        var table = Matrix<double>.Generate(2, 5, (i, j) => i + 10 * j);
        foreach (int count in new[] { 1, 3, 4, 8, 9, 17 })
        {
            for (int position = 0; position < count; position++)
            {
                foreach (int bad in new[] { -1, int.MinValue, int.MaxValue, 5 })
                {
                    int[] indices = [.. Enumerable.Range(0, count).Select(i => i % 5)];
                    indices[position] = bad;
                    var destination = new Matrix<double>(2, count);
                    destination.AsSpan().Fill(double.NaN);
                    var exception = Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Embedding(table, indices, destination));
                    Assert.Equal("indices", exception.ParamName);
                    Assert.All(destination.AsSpan().ToArray(), v => Assert.True(double.IsNaN(v)));
                }
            }
        }
    }

    [Fact]
    public void OutOfRangeIndicesThrowBeforeTheResultIsAllocated()
    {
        // 出力の要素数が int を超える場合も、範囲外の添字は ArgumentOutOfRangeException（OverflowException ではない）
        var tall = new Matrix<double>(65_536, 1);
        int[] many = new int[32_768];
        many[0] = -1;
        Assert.Equal("indices", Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Embedding(tall, many)).ParamName);
        many[0] = 0;
        many[^1] = 1;
        Assert.Equal("indices", Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Embedding(tall, many)).ParamName);

        // 4,096 行 × 1,024 列（32 MiB）の結果を割り当てる前に例外になる
        var table = new Matrix<double>(4_096, 2);
        int[] indices = new int[1_024];
        indices[0] = 2;
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Embedding(table, indices));
        long before = GC.GetAllocatedBytesForCurrentThread();
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Embedding(table, indices));
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.True(allocated < 1 << 20, $"allocated {allocated} bytes before rejecting the indices");
    }

    [Fact]
    public void DestinationShapeMustMatch()
    {
        var table = Matrix<double>.Generate(3, 4, (i, j) => i + j);
        Assert.Equal("destination", Assert.Throws<ArgumentException>(() => XMath.Embedding(table, [0, 1], new Matrix<double>(3, 3))).ParamName);
        Assert.Equal("destination", Assert.Throws<ArgumentException>(() => XMath.Embedding(table, [0, 1], new Matrix<double>(2, 2))).ParamName);
        Assert.Throws<ArgumentException>(() => XMath.Embedding(table, [], new Matrix<double>(3, 1)));
    }

    [Fact]
    public void DestinationMustNotOverlapTheInputs()
    {
        var storage = Matrix<double>.Generate(2, 6, (i, j) => i + 10 * j);
        var before = storage.AsSpan().ToArray();
        // 完全一致（恒等写像でも不可）と部分的な重なり
        AssertOverlapRejected(() => XMath.Embedding(storage, [0, 1, 2, 3, 4, 5], storage));
        AssertOverlapRejected(() => XMath.Embedding(storage[.., 0..3], [2, 1], storage[.., 2..4]));
        Assert.Equal(before, storage.AsSpan().ToArray());

        // 同じ行列でも要素を共有しなければよい
        XMath.Embedding(storage[.., 0..3], [2, 0], storage[.., 4..6]);
        Assert.Equal([0.0, 1, 10, 11, 20, 21, 30, 31, 20, 21, 0, 1], storage.AsSpan().ToArray());

        // 添字のバイトと重なる出力先も拒否する
        AssertOverlapRejected(() => EmbedIntoTheIndexBytes(new double[2]));
    }

    private static void EmbedIntoTheIndexBytes(double[] values)
    {
        var indices = MemoryMarshal.Cast<double, int>(values.AsSpan())[..2];
        indices[0] = 1;
        indices[1] = 0;
        XMath.Embedding(Matrix<double>.FromColumnMajor(1, 2, [5, 6]), indices, new MatrixSpan<double>(values, 1, 2));
    }

    private static void AssertOverlapRejected(Action action) =>
        Assert.Equal("destination", Assert.Throws<ArgumentException>(action).ParamName);
}
