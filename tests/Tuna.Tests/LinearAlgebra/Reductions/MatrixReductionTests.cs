using System.Numerics;
using System.Runtime.InteropServices;
using Tuna.LinearAlgebra;
using Complex = System.Numerics.Complex;

namespace Tuna.Tests.LinearAlgebra;

/// <summary>
/// 行列全体の <c>XMath.Sum</c>・<c>SumOfSquares</c>・<c>Mean</c> が、要素を列優先に並べたベクトルの縮約とビット単位で一致すること。
/// 連続な行列はベクトルとしてそのまま縮約し、転置・部分行列・ブロードキャストのビューは 1,024 要素ずつ並べ直して縮約するため、
/// その境界の前後の要素数と、行・列の長さが 1 のビューを含める。
/// </summary>
[Trait("LinearAlgebra", "XMath")]
public class MatrixReductionTests
{
    // (行数, 列数)。要素数 1,023・1,024・1,025・1,056 と、並べ直す単位（1,024 要素）を 2・3・17 回以上またぐ形状を含む
    private static readonly (int Rows, int Columns)[] Shapes =
    [
        (0, 0), (0, 3), (3, 0), (1, 1), (1, 7), (7, 1), (3, 5), (33, 31), (64, 16), (25, 41), (32, 33), (65, 32), (63, 49), (128, 129), (1, 2049), (2049, 1),
    ];

    [Fact]
    public void ReductionsMatchTheColumnMajorVectorForEveryLayout()
    {
        int seed = 0;
        foreach (var (rows, columns) in Shapes)
        {
            seed++;
            CheckLayouts(rows, columns, Values(rows * columns * 4 + 8, seed, v => v));
            CheckLayouts(rows, columns, Values(rows * columns * 4 + 8, seed, v => (float)v));
            CheckLayouts(rows, columns, Values(rows * columns * 4 + 8, seed, v => (Half)(v / 64)));
            CheckLayouts(rows, columns, Values(rows * columns * 4 + 8, seed, v => new Complex(v, 1 - v)));
            CheckLayouts(rows, columns, Values(rows * columns * 4 + 8, seed, v => (int)Math.Round(v * 1000)));
        }
    }

    /// <summary>符号と大きさ（2⁻²⁰〜2²⁰）を混ぜた値。加算の順序が変われば末尾の桁が変わる</summary>
    private static T[] Values<T>(int length, int seed, Func<double, T> convert)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, length).Select(_ => convert((random.NextDouble() * 2 - 1) * Math.ScaleB(1, random.Next(-20, 21))))];
    }

    private static void CheckLayouts<T>(int rows, int columns, T[] storage) where T : unmanaged, INumberBase<T>
    {
        // 連続な行列、転置ビュー、部分行列（列の間に隙間）、行の間隔が 2 のビュー、2 種類のブロードキャストビュー
        CheckMatrix($"{rows}x{columns} contiguous", new ReadOnlyMatrixSpan<T>(storage.AsSpan(0, rows * columns), rows, columns));
        CheckMatrix($"{rows}x{columns} transposed", new ReadOnlyMatrixSpan<T>(storage.AsSpan(0, rows * columns), columns, rows).T);
        CheckMatrix($"{rows}x{columns} submatrix", new ReadOnlyMatrixSpan<T>(storage, [rows, columns], [1, rows + 3]));
        CheckMatrix($"{rows}x{columns} row stride", new ReadOnlyMatrixSpan<T>(storage, [rows, columns], [2, 2 * rows + 1]));
        CheckMatrix($"{rows}x{columns} broadcast rows", new ReadOnlyMatrixSpan<T>(storage, [rows, columns], [0, 1]));
        CheckMatrix($"{rows}x{columns} broadcast columns", new ReadOnlyMatrixSpan<T>(storage, [rows, columns], [1, 0]));
    }

    private static void CheckMatrix<T>(string name, ReadOnlyMatrixSpan<T> x) where T : unmanaged, INumberBase<T>
    {
        var copy = x.ToMatrix();
        var logical = new ReadOnlyVectorSpan<T>(copy.AsSpan());
        T[] values = copy.AsSpan().ToArray();
        AssertBits($"{name} Sum", ReferenceSum(values.Length, i => values[i]), XMath.Sum(x));
        AssertBits($"{name} Sum", XMath.Sum(logical), XMath.Sum(x));
        AssertBits($"{name} SumOfSquares", XMath.SumOfSquares(logical), XMath.SumOfSquares(x));
        if (typeof(T) != typeof(int) || logical.Length > 0)
        {
            AssertBits($"{name} Mean", XMath.Mean(logical), XMath.Mean(x));
        }
    }

    // 固定構造のペアワイズ加算の木（64 要素ずつ順に加算し、ブロックの和を二分木状に結合する）をライブラリを使わずに再実装したもの
    private static T ReferenceSum<T>(int length, Func<int, T> term) where T : INumberBase<T>
    {
        var partial = new T[32];
        int depth = 0;
        for (int start = 0, block = 0; start < length; block++)
        {
            int end = Math.Min(length, start + 64);
            T sum = T.Zero;
            for (int i = start; i < end; i++)
            {
                sum = unchecked(sum + term(i));
            }

            for (int k = block; (k & 1) != 0; k >>= 1)
            {
                sum = unchecked(partial[--depth] + sum);
            }

            partial[depth++] = sum;
            start = end;
        }

        if (depth == 0)
        {
            return T.Zero;
        }

        T result = partial[--depth];
        while (depth > 0)
        {
            result = unchecked(partial[--depth] + result);
        }

        return result;
    }

    private static void AssertBits<T>(string name, T expected, T actual) where T : unmanaged
    {
        byte[] e = MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in expected)).ToArray();
        byte[] a = MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in actual)).ToArray();
        Assert.True(e.AsSpan().SequenceEqual(a), $"{name}: expected {expected}, actual {actual}");
    }

    [Fact]
    public void ContainersAndWritableViewsUseTheSameReductions()
    {
        var matrix = Matrix<double>.Generate(37, 41, (i, j) => Math.Sin(i * 41 + j) * Math.ScaleB(1, (i + j) % 30 - 15));
        double sum = XMath.Sum((ReadOnlyMatrixSpan<double>)matrix);
        Assert.Equal(sum, XMath.Sum(matrix));
        Assert.Equal(sum, XMath.Sum((MatrixSpan<double>)matrix));
        Assert.Equal(XMath.Sum(matrix.T.ToMatrix()), XMath.Sum(matrix.T));
        Assert.Equal(XMath.SumOfSquares(new ReadOnlyVectorSpan<double>(matrix.AsSpan())), XMath.SumOfSquares(matrix));
        Assert.Equal(XMath.Mean(new ReadOnlyVectorSpan<double>(matrix.AsSpan())), XMath.Mean(matrix));
        // 和の木は要素数だけで決まるため、転置ビューは転置を詰めた行列と一致するが、元の行列の和とは一般に一致しない
        Assert.NotEqual(BitConverter.DoubleToInt64Bits(sum), BitConverter.DoubleToInt64Bits(XMath.Sum(matrix.T)));
    }

    [Fact]
    public void EmptyMatricesFollowTheVectorRules()
    {
        Assert.Equal(0.0, XMath.Sum(new Matrix<double>(0, 4)));
        Assert.Equal(0.0, XMath.SumOfSquares(new Matrix<double>(3, 0)));
        Assert.True(double.IsNaN(XMath.Mean(new Matrix<double>(0, 0))));
        Assert.True(float.IsNaN(XMath.Mean(new Matrix<float>(2, 0))));
        Assert.Throws<DivideByZeroException>(() => XMath.Mean(new Matrix<int>(0, 2)));
    }

    [Fact]
    public void MeanOfOverflowingSumsStaysFiniteInEveryLayout()
    {
        double[] storage = [.. Enumerable.Range(0, 64 * 40).Select(i => double.MaxValue * (0.5 + (i % 7) / 16.0))];
        var transposed = new ReadOnlyMatrixSpan<double>(storage, 40, 64).T;
        double mean = XMath.Mean(transposed);
        Assert.True(double.IsFinite(mean));
        Assert.Equal(BitConverter.DoubleToInt64Bits(XMath.Mean(new ReadOnlyVectorSpan<double>(transposed.ToMatrix().AsSpan()))), BitConverter.DoubleToInt64Bits(mean));
        Assert.Equal(double.PositiveInfinity, XMath.Sum(transposed));

        float[] single = [.. storage.Select(v => float.MaxValue * (float)(v / double.MaxValue))];
        var part = new ReadOnlyMatrixSpan<float>(single, [30, 50], [1, 40]);
        Assert.True(float.IsFinite(XMath.Mean(part)));
        Assert.Equal(XMath.Mean(new ReadOnlyVectorSpan<float>(part.ToMatrix().AsSpan())), XMath.Mean(part));
    }

    [Fact]
    public void NonFiniteValuesPropagate()
    {
        var matrix = Matrix<double>.Generate(40, 30, (i, j) => i - j);
        matrix[17, 21] = double.NaN;
        Assert.True(double.IsNaN(XMath.Sum(matrix.T)));
        Assert.True(double.IsNaN(XMath.Mean(matrix[1.., 3..])));
        Assert.True(double.IsNaN(XMath.SumOfSquares(matrix.T[2.., ..])));
        matrix[17, 21] = double.NegativeInfinity;
        Assert.Equal(double.NegativeInfinity, XMath.Sum(matrix.T));
        Assert.Equal(double.PositiveInfinity, XMath.SumOfSquares(matrix.T));
    }

    [Fact]
    public void FloatSumsAccumulateInFloat()
    {
        // 2²⁴ を超えると float の和は 1 を加えても変わらない（double で加算してから丸めた値とは異なる）
        float[] storage = [16777216f, .. Enumerable.Repeat(1f, 63), .. Enumerable.Repeat(1f, 64)];
        var x = new ReadOnlyMatrixSpan<float>(storage, 64, 2).T;
        Assert.Equal(XMath.Sum(new ReadOnlyVectorSpan<float>(x.ToMatrix().AsSpan())), XMath.Sum(x));
        Assert.NotEqual((float)storage.Sum(v => (double)v), XMath.Sum(x));
    }

    [Fact]
    public void ElementCountsBeyondInt32Throw()
    {
        double[] one = [1];
        Assert.Throws<OverflowException>(() => XMath.Sum(new ReadOnlyMatrixSpan<double>(one, [65536, 65536], [0, 0])));
        Assert.Throws<OverflowException>(() => XMath.SumOfSquares(new ReadOnlyMatrixSpan<double>(one, [65536, 65536], [0, 0])));
        Assert.Throws<OverflowException>(() => XMath.Mean(new ReadOnlyMatrixSpan<double>(one, [65536, 65536], [0, 0])));
    }
}
