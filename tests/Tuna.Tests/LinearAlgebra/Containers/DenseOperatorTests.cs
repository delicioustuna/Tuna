using System.Numerics;
using Tuna.LinearAlgebra;

namespace Tuna.Tests.LinearAlgebra;

public class DenseOperatorTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(63)]
    [InlineData(64)]
    [InlineData(65)]
    [InlineData(257)]
    public void OperatorsMatchScalarArithmeticAcrossVectorWidths(int count)
    {
        Check<double>(count);
        Check<float>(count);
        Check<int>(count);
        Check<uint>(count);
        Check<byte>(count);
        Check<sbyte>(count);
        Check<short>(count);
        Check<ushort>(count);
        Check<long>(count);
        Check<ulong>(count);
        Check<Half>(count);
        Check<Int128>(count);
        Check<decimal>(count);
    }

    private static void Check<T>(int count) where T : unmanaged, INumberBase<T>
    {
        var a = Enumerable.Range(0, count).Select(i => T.CreateTruncating(i - 17)).ToArray();
        var b = Enumerable.Range(0, count).Select(i => T.CreateTruncating(23 - i)).ToArray();
        T scale = T.CreateChecked(3);
        var x = a.ToVector();
        var y = b.ToVector();
        var matrixA = x.AsMatrix(1, count);
        var matrixB = y.AsMatrix(1, count);
        var sum = a.Zip(b, (v, w) => unchecked(v + w)).ToArray();
        var difference = a.Zip(b, (v, w) => unchecked(v - w)).ToArray();
        var product = a.Select(v => unchecked(v * scale)).ToArray();
        Assert.Equal(sum, (x + y).ToArray());
        Assert.Equal(difference, (x - y).ToArray());
        Assert.Equal(product, (scale * x).ToArray());
        Assert.Equal(sum, (matrixA + matrixB).AsSpan().ToArray());
        Assert.Equal(difference, (matrixA - matrixB).AsSpan().ToArray());
        Assert.Equal(product, (matrixA * scale).AsSpan().ToArray());
        Assert.Equal(a, x.ToArray());
        Assert.Equal(b, y.ToArray());
    }

    [Fact]
    public void FloatingPointOperatorsPreserveSpecialValuesAndSignedZero()
    {
        double[] values = [0.0, -0.0, double.PositiveInfinity, double.NegativeInfinity,
            double.NaN, double.Epsilon, -double.Epsilon, double.MaxValue, -double.MaxValue];
        var a = values.SelectMany(x => values.Select(_ => x)).ToArray();
        var b = values.SelectMany(_ => values).ToArray();
        var x = a.ToVector();
        var y = b.ToVector();
        AssertBits(a.Zip(b, (v, w) => v + w).ToArray(), (x + y).ToArray());
        AssertBits(a.Zip(b, (v, w) => v - w).ToArray(), (x - y).ToArray());
        foreach (double scale in values)
        {
            AssertBits(a.Select(v => v * scale).ToArray(), (scale * x).ToArray());
        }
    }

    [Fact]
    public void ScalarAdditionAndSubtractionMatchElementwiseArithmetic()
    {
        ScalarOperators<double>();
        ScalarOperators<float>();
        ScalarOperators<int>();
        ScalarOperators<byte>();
        ScalarOperators<long>();
        ScalarOperators<Half>();
        ScalarOperators<decimal>();
        ScalarOperators<Complex>();
    }

    private static void ScalarOperators<T>() where T : unmanaged, INumberBase<T>
    {
        foreach (var (rows, columns) in new[] { (0, 0), (1, 1), (3, 0), (1, 7), (5, 7), (33, 3), (2, 129) })
        {
            int count = rows * columns;
            var a = Enumerable.Range(0, count).Select(i => T.CreateTruncating(i * 7 % 41 - 17)).ToArray();
            T s = T.CreateTruncating(5);
            var x = a.ToVector();
            var m = Matrix<T>.FromColumnMajor(rows, columns, a);
            // s - x と x - s は符号が逆になる（交換できない）
            T[] plus = [.. a.Select(v => unchecked(v + s))];
            T[] minus = [.. a.Select(v => unchecked(v - s))];
            T[] reversed = [.. a.Select(v => unchecked(s - v))];
            Assert.Equal(plus, (x + s).ToArray());
            Assert.Equal(plus, (s + x).ToArray());
            Assert.Equal(minus, (x - s).ToArray());
            Assert.Equal(reversed, (s - x).ToArray());
            Assert.Equal(plus, (m + s).AsSpan().ToArray());
            Assert.Equal(plus, (s + m).AsSpan().ToArray());
            Assert.Equal(minus, (m - s).AsSpan().ToArray());
            Assert.Equal(reversed, (s - m).AsSpan().ToArray());
            Assert.Equal((rows, columns), ((s - m).Rows, (s - m).Columns));
            Assert.Equal(a, x.ToArray());
            Assert.Equal(a, m.AsSpan().ToArray());

            // 複合代入は同じインスタンスをインプレースで更新する
            var vector = x;
            vector += s;
            Assert.Same(x, vector);
            Assert.Equal(plus, x.ToArray());
            vector -= s;
            vector -= s;
            Assert.Same(x, vector);
            Assert.Equal(minus, x.ToArray());
            var matrix = m;
            matrix += s;
            Assert.Same(m, matrix);
            Assert.Equal(plus, m.AsSpan().ToArray());
            matrix -= s;
            matrix -= s;
            Assert.Same(m, matrix);
            Assert.Equal(minus, m.AsSpan().ToArray());
        }

        Tuna.LinearAlgebra.Vector<T> missingVector = null!;
        Matrix<T> missingMatrix = null!;
        T one = T.One;
        Assert.Throws<ArgumentNullException>(() => missingVector + one);
        Assert.Throws<ArgumentNullException>(() => one - missingVector);
        Assert.Throws<ArgumentNullException>(() => missingMatrix - one);
        Assert.Throws<ArgumentNullException>(() => one + missingMatrix);
    }

    [Fact]
    public void ScalarSubtractionFromAScalarPreservesSpecialValuesAndSignedZero()
    {
        double[] values = [0.0, -0.0, double.PositiveInfinity, double.NegativeInfinity,
            double.NaN, double.Epsilon, -double.Epsilon, double.MaxValue, -double.MaxValue, 1.5];
        var x = values.ToVector();
        var m = Matrix<double>.FromColumnMajor(2, 5, values);
        foreach (double s in values)
        {
            AssertBits([.. values.Select(v => v + s)], (x + s).ToArray());
            AssertBits([.. values.Select(v => s + v)], (s + x).ToArray());
            AssertBits([.. values.Select(v => v - s)], (x - s).ToArray());
            AssertBits([.. values.Select(v => s - v)], (s - x).ToArray());
            AssertBits([.. values.Select(v => s - v)], (s - m).AsSpan().ToArray());
            AssertBits([.. values.Select(v => v - s)], (m - s).AsSpan().ToArray());
        }

        float[] singles = [0f, -0f, float.PositiveInfinity, float.NegativeInfinity, 2.5f];
        var y = singles.ToVector();
        foreach (float s in singles)
        {
            Assert.Equal(singles.Select(v => BitConverter.SingleToInt32Bits(s - v)), (s - y).ToArray().Select(BitConverter.SingleToInt32Bits));
            Assert.Equal(singles.Select(v => BitConverter.SingleToInt32Bits(v + s)), (y + s).ToArray().Select(BitConverter.SingleToInt32Bits));
        }
    }

    private static void AssertBits(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (double.IsNaN(expected[i]))
            {
                Assert.True(double.IsNaN(actual[i]));
            }
            else
            {
                Assert.Equal(BitConverter.DoubleToInt64Bits(expected[i]), BitConverter.DoubleToInt64Bits(actual[i]));
            }
        }
    }

    [Fact]
    public void ComplexAdditionAndSubtractionDoNotMixRealAndImaginaryParts()
    {
        Complex[] a = Enumerable.Range(0, 33).Select(i => new Complex(i, -2 * i)).ToArray();
        Complex[] b = Enumerable.Range(0, 33).Select(i => new Complex(-3 * i, i)).ToArray();
        a[0] = new Complex(double.PositiveInfinity, 2);
        b[0] = new Complex(1, double.PositiveInfinity);
        a[1] = new Complex(4, double.NaN);
        var x = a.ToVector();
        var y = b.ToVector();
        Assert.Equal(a.Zip(b, (v, w) => v + w), (x + y).ToArray());
        Assert.Equal(a.Zip(b, (v, w) => v - w), (x - y).ToArray());
        Assert.Equal(a.Zip(b, (v, w) => v + w), (x.AsMatrix(3, 11) + y.AsMatrix(3, 11)).AsSpan().ToArray());
        Assert.Equal(a.Zip(b, (v, w) => v - w), (x.AsMatrix(3, 11) - y.AsMatrix(3, 11)).AsSpan().ToArray());
        var finite = a.Skip(2).ToArray().ToVector();
        var scalar = new Complex(2, -1);
        Assert.Equal(finite.ToArray().Select(v => v * scalar), (finite * scalar).ToArray());
        Assert.Equal(finite.ToArray().Select(v => v * scalar), (finite.AsMatrix(1, finite.Length) * scalar).AsSpan().ToArray());
    }
}
