using System.Numerics;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;
using static Tuna.Tests.Differentiation.ElementwiseOperations;

namespace Tuna.Tests.Differentiation;

/// <summary>
/// 行列ノードの行・列・主対角成分・要素（<see cref="MatrixNode{T}.Row(int)"/>・<see cref="MatrixNode{T}.Column(int)"/>・
/// <see cref="MatrixNode{T}.Diagonal"/>・インデクサー）。値は同じビューの行列の行・列・対角成分と同じビット。
/// 要素が連続して並ぶものは元のノードのビュー（同じスロット）、ほかは記録したコピーで、勾配はどちらも元の位置へ加算する。
/// </summary>
public class MatrixLineTests
{
    // 置き方。葉、転置、部分行列の転置、列のブロードキャスト、行のブロードキャスト、1 列、1 行、学習パラメーター、
    // 1 行だけの葉とその転置・部分行列（行と転置の列は格納行数を超える 1 列のビューになる）。
    private static readonly string[] Arrangements =
        ["Leaf", "Transposed", "SliceTransposed", "Columns", "Rows", "OneColumn", "OneRow", "Parameter", "SingleRowLeaf", "SingleRowTransposed", "SingleRowSlice"];

    public static TheoryData<string> ArrangementCases() => new(Arrangements);

    [Theory]
    [MemberData(nameof(ArrangementCases))]
    public void ValuesMatchTheMatrixLinesBitForBit(string arrangement)
    {
        Values<double>(arrangement);
        Values<float>(arrangement);
    }

    [Theory]
    [MemberData(nameof(ArrangementCases))]
    public void GradientsAddIntoTheSourcePositions(string arrangement)
    {
        Gradients<double>(arrangement);
        Gradients<float>(arrangement);
    }

    [Fact]
    public void ConsecutiveLinesShareTheSourceStorage()
    {
        // 列優先の列、転置の行、1 行だけの配列の行とその転置の列、ブロードキャストの元のベクトルと同じ向きの行・列と対角成分、
        // 要素数が 1 以下の行・列・対角成分はコピーしない。
        var tape = new Tape();
        var leaf = tape.Leaf(Data<double>(5, 4, 1));
        var v = tape.Leaf(new LinearAlgebra.Vector<double>([1.0, 2, 3]));
        AssertShared(leaf, leaf.Column(2), true);
        AssertShared(leaf, leaf.Row(1), false);
        AssertShared(leaf, leaf.Diagonal(), false);
        AssertShared(leaf, leaf.T.Row(3), true);
        AssertShared(leaf, leaf.T.Column(0), false);
        AssertShared(leaf, leaf[1..4, 2..3].Row(1), true);
        AssertShared(leaf, leaf[1..3, 2..3].T.Column(1), true);
        AssertShared(leaf, leaf[2..3, 1..2].Diagonal(), true);
        AssertShared(v, v.Broadcast(4).Column(3), true);
        AssertShared(v, v.Broadcast(4).Row(0), false);
        AssertShared(v, v.Broadcast(4).Diagonal(), true);
        AssertShared(v, v.BroadcastRows(4).Row(2), true);
        AssertShared(v, v.BroadcastRows(4).Column(0), false);
        AssertShared(v, v.BroadcastRows(2).Diagonal(), true);
        var single = tape.Leaf(Data<double>(1, 5, 2));
        AssertShared(single, single.Row(0), true);
        AssertShared(single, single.T.Column(0), true);
        AssertShared(single, single[.., 1..4].Row(0), true);
        AssertShared(single, single[.., 1..4].T.Column(0), true);
        AssertShared(single, single.Diagonal(), true);
        AssertShared(leaf, leaf[2..3, ..].Row(0), false);
        AssertShared(leaf, leaf[2..3, ..].T.Column(0), false);
        var wide = tape.Leaf(new Matrix<double>(3, 0));
        var tall = tape.Leaf(new Matrix<double>(0, 3));
        AssertShared(wide, wide.Row(1), true);
        AssertShared(wide, wide.Diagonal(), true);
        AssertShared(tall, tall.T.Row(2), true);
        AssertShared(tall, tall.T.Diagonal(), true);

        static void AssertShared(object source, VectorNode<double> line, bool shared)
        {
            int slot = source is MatrixNode<double> m ? m.View.Slot : ((VectorNode<double>)source).View.Slot;
            Assert.Equal(shared, line.View.Slot == slot);
        }
    }

    [Fact]
    public void EmptyLinesHaveNoContribution()
    {
        var tape = new Tape();
        var wide = tape.Leaf(new Matrix<double>(3, 0));
        var tall = tape.Leaf(new Matrix<double>(0, 3));
        var v = tape.Leaf(new LinearAlgebra.Vector<double>(0));
        Assert.Equal(0, wide.Row(2).Length);
        Assert.Equal(0, wide.Diagonal().Length);
        Assert.Equal(0, tall.Column(1).Length);
        Assert.Equal(0, tall.T.Row(1).Length);
        Assert.Equal(0, v.Broadcast(3).Column(0).Length);
        Assert.Equal(0, v.BroadcastRows(3).Row(0).Length);
        Assert.Equal(0, v.Broadcast(3).Diagonal().Length);
        var loss = XMath.Sum(wide.Row(2)) + XMath.Sum(tall.Column(1)) + XMath.Sum(v.Broadcast(3).Column(0)) + XMath.Sum(wide.Diagonal());
        tape.Backward(loss);
        Assert.Equal((3, 0), (tape.GetGradient(wide).Rows, tape.GetGradient(wide).Columns));
        Assert.Equal(0, tape.GetGradient(v).Length);
    }

    [Fact]
    public void InvalidIndicesAndStaleNodesThrow()
    {
        var tape = new Tape();
        var x = tape.Leaf(new Matrix<double>(3, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => x.Row(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => x.Row(3));
        Assert.Throws<ArgumentOutOfRangeException>(() => x.Column(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => x.Column(2));
        Assert.Throws<ArgumentOutOfRangeException>(() => x[-1, 0]);
        Assert.Throws<ArgumentOutOfRangeException>(() => x[3, 0]);
        Assert.Throws<ArgumentOutOfRangeException>(() => x[0, -1]);
        Assert.Throws<ArgumentOutOfRangeException>(() => x[0, 2]);
        Assert.Throws<ArgumentOutOfRangeException>(() => x.T.Row(2));
        Assert.Throws<InvalidOperationException>(() => default(MatrixNode<double>).Row(0));
        Assert.Throws<InvalidOperationException>(() => default(MatrixNode<double>).Diagonal());
        Assert.Throws<InvalidOperationException>(() => default(MatrixNode<double>)[0, 0]);
        tape.Reset();
        Assert.Throws<InvalidOperationException>(() => x.Column(0));
        Assert.Throws<InvalidOperationException>(() => x.Diagonal());
        Assert.Throws<InvalidOperationException>(() => x[0, 0]);
    }

    [Fact]
    public void ConstantsDoNotRecordAndRecordingAfterBackwardThrows()
    {
        var tape = new Tape();
        var data = Data<double>(3, 3, 2);
        var x = tape.Leaf(data);
        var c = tape.Constant(data);
        Assert.False(c.Row(1).RequiresGradient);
        Assert.False(c.Column(1).RequiresGradient);
        Assert.False(c.Diagonal().RequiresGradient);
        Assert.False(c[1, 2].RequiresGradient);
        Assert.True(x.Row(1).RequiresGradient);
        Assert.True(x[1, 2].RequiresGradient);

        // 逆伝播の後は、コピーを記録する行・対角成分・要素は例外、定数は値を返す。
        tape.Backward(XMath.Sum(x.Column(0)));
        Assert.Throws<InvalidOperationException>(() => x.Row(1));
        Assert.Throws<InvalidOperationException>(() => x.Diagonal());
        Assert.Throws<InvalidOperationException>(() => x[1, 2]);
        Assert.Equal(data[2, 1], c.Row(2).Value[1]);
        Assert.Equal(data[1, 1], c.Diagonal().Value[1]);
        Assert.Equal(data[0, 2], c[0, 2].Value);
    }

    [Fact]
    public void LinesWithoutCopiesCanBeTakenAfterBackward()
    {
        var tape = new Tape();
        var data = Data<double>(1, 5, 4);
        var single = tape.Leaf(data);
        var square = tape.Leaf(Data<double>(3, 3, 5));
        var wide = tape.Leaf(new Matrix<double>(3, 0));
        var tall = tape.Leaf(new Matrix<double>(0, 3));
        tape.Backward(XMath.Sum(single.Row(0)) + XMath.Sum(square.Column(0)));

        // コピーを記録しない行・列・対角成分は、逆伝播の後も同じテープから取得でき、勾配は変わらない。
        Assert.Equal(data.AsSpan().ToArray(), single.Row(0).Value.ToArray());
        Assert.Equal(data.AsSpan().ToArray(), single.T.Column(0).Value.ToArray());
        Assert.Equal(data.AsSpan()[1..4].ToArray(), single[.., 1..4].Row(0).Value.ToArray());
        Assert.Equal([data[0, 0]], single.Diagonal().Value.ToArray());
        Assert.Equal(square.Value.Column(2).ToArray(), square.Column(2).Value.ToArray());
        Assert.Equal(square.Value.Column(1).ToArray(), square.T.Row(1).Value.ToArray());
        Assert.Equal(0, wide.Row(2).Length);
        Assert.Equal(0, wide.Diagonal().Length);
        Assert.Equal(0, tall.Column(1).Length);
        Assert.Equal(0, tall.Diagonal().Length);
        Assert.Equal(0, wide.T.Column(1).Length);
        Assert.All(tape.GetGradient(single).Row(0).ToArray(), g => Assert.Equal(1.0, g));

        // コピーが必要な行・列・対角成分は例外。
        Assert.Throws<InvalidOperationException>(() => square.Row(1));
        Assert.Throws<InvalidOperationException>(() => square.T.Column(1));
        Assert.Throws<InvalidOperationException>(() => square.Diagonal());
        Assert.Throws<InvalidOperationException>(() => square[1..2, ..].Row(0));
    }

    // 1 行だけの葉の行（格納行数を超える 1 列のビュー）を行列積・行列とベクトルの積の両側で使っても、
    // 同じ値のベクトルの葉を使った場合と値・勾配がビット単位で一致する。
    [Fact]
    public void SingleRowLinesWorkInMatrixProducts()
    {
        Products<double>();
        Products<float>();
    }

    private static void Products<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        var data = Data<T>(1, 4, 6);
        var b = Data<T>(4, 3, 7);
        var c = Data<T>(2, 4, 8);
        var (values, gradient) = Evaluate(singleRow: true);
        var (expectedValues, expectedGradient) = Evaluate(singleRow: false);
        AssertSameBits<T>(expectedValues, values, $"{typeof(T).Name} values");
        AssertSameBits<T>(expectedGradient, gradient, $"{typeof(T).Name} gradient");

        (T[] Values, T[] Gradient) Evaluate(bool singleRow)
        {
            var tape = new Tape();
            var leaf = tape.Leaf(data);
            var vector = tape.Leaf(new LinearAlgebra.Vector<T>(data.AsSpan().ToArray()));
            var r = singleRow ? leaf.Row(0) : vector;
            var left = r.BroadcastRows(1) * tape.Constant(b);
            var right = tape.Constant(c) * r.Broadcast(1);
            var product = XMath.Multiply(r.Broadcast(1), tape.Constant(new LinearAlgebra.Vector<T>([T.CreateTruncating(1.5)])));
            tape.Backward(XMath.Sum(left.Row(0)) + XMath.Sum(right.Column(0)) + XMath.SumOfSquares(product));
            T[] values = [.. left.Value.Row(0).ToArray(), .. right.Value.Column(0).ToArray(), .. product.Value.ToArray()];
            return (values, singleRow ? tape.GetGradient(leaf).Row(0).ToArray() : tape.GetGradient(vector).ToArray());
        }
    }

    private static void Values<T>(string arrangement) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var tape = new Tape();
        var (x, expected, _, _) = Arrange<T>(tape, arrangement);
        string context = $"{arrangement} {typeof(T).Name}";
        for (int i = 0; i < expected.Rows; i++)
        {
            AssertSameBits<T>(expected.Row(i).ToArray(), x.Row(i).Value.ToArray(), $"{context} row {i}");
        }

        for (int j = 0; j < expected.Columns; j++)
        {
            AssertSameBits<T>(expected.Column(j).ToArray(), x.Column(j).Value.ToArray(), $"{context} column {j}");
            for (int i = 0; i < expected.Rows; i++)
            {
                AssertSameBits<double>([double.CreateTruncating(expected[i, j])], [x[i, j].Value], $"{context} [{i}, {j}]");
            }
        }

        AssertSameBits<T>(expected.Diagonal().ToArray(), x.Diagonal().Value.ToArray(), $"{context} diagonal");
    }

    // 損失は Σ 行・wᵢ + Σ 列・uⱼ + 対角成分・z + Σ cᵢⱼ·x[i, j]。係数は小さい整数なので、加算の順序によらず勾配は厳密に一致する。
    private static void Gradients<T>(string arrangement) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var tape = new Tape();
        var (x, values, source, parameter) = Arrange<T>(tape, arrangement);
        int rows = values.Rows, columns = values.Columns;
        var expected = new Matrix<double>(rows, columns);
        ScalarNode loss = 0;
        for (int i = 0; i < rows; i++)
        {
            var w = Coefficients(columns, i + 1);
            loss += XMath.Dot(x.Row(i), tape.Constant(w.ConvertChecked<T>()));
            for (int j = 0; j < columns; j++)
            {
                expected[i, j] += w[j];
            }
        }

        for (int j = 0; j < columns; j++)
        {
            var u = Coefficients(rows, j + 7);
            loss += XMath.Dot(x.Column(j), tape.Constant(u.ConvertChecked<T>()));
            for (int i = 0; i < rows; i++)
            {
                expected[i, j] += u[i];
                double c = (i + 2 * j) % 5 - 2;
                loss += c * x[i, j];
                expected[i, j] += c;
            }
        }

        var z = Coefficients(Math.Min(rows, columns), 13);
        loss += XMath.Dot(x.Diagonal(), tape.Constant(z.ConvertChecked<T>()));
        for (int k = 0; k < z.Length; k++)
        {
            expected[k, k] += z[k];
        }

        tape.Backward(loss);
        string context = $"{arrangement} {typeof(T).Name}";
        if (source is not { } vector)
        {
            AssertSameBits<double>(expected.AsSpan(), ToDouble(tape.GetGradient(x)).AsSpan(), $"{context} view");
        }
        else
        {
            // 列のブロードキャストは行ごとの和、行のブロードキャストは列ごとの和が元のベクトルの勾配になる。
            var sums = new LinearAlgebra.Vector<double>(vector.Length);
            if (arrangement == "Columns")
            {
                XMath.RowSums(expected, sums);
            }
            else
            {
                XMath.ColumnSums(expected, sums);
            }

            AssertSameBits<double>(sums.AsSpan(), ToDouble(tape.GetGradient(vector).Broadcast(1)).AsSpan(), $"{context} vector");
        }

        if (parameter is not null)
        {
            var gradient = new double[parameter.Length];
            for (int k = 0; k < gradient.Length; k++)
            {
                gradient[k] = double.CreateTruncating(parameter.Gradient[k]);
            }

            AssertSameBits<double>(expected.AsSpan(), gradient, $"{context} parameter");
        }
    }

    private static (MatrixNode<T> Node, Matrix<T> Values, VectorNode<T>? Source, Parameter<T>? Parameter) Arrange<T>(Tape tape, string arrangement)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        var data = Data<T>(5, 4, 3);
        var vector = new LinearAlgebra.Vector<T>(data.AsMatrixSpan().Column(1).ToArray());
        switch (arrangement)
        {
            case "Leaf":
                return (tape.Leaf(data), data, null, null);
            case "Transposed":
                return (tape.Leaf(data).T, data.AsMatrixSpan().T.ToMatrix(), null, null);
            case "SliceTransposed":
                return (tape.Leaf(data)[1..5, 1..4].T, data.AsMatrixSpan()[1..5, 1..4].T.ToMatrix(), null, null);
            case "Columns":
                {
                    var v = tape.Leaf(vector);
                    return (v.Broadcast(3), vector.AsVectorSpan().Broadcast(3).ToMatrix(), v, null);
                }

            case "Rows":
                {
                    var v = tape.Leaf(vector);
                    return (v.BroadcastRows(6), vector.AsVectorSpan().BroadcastRows(6).ToMatrix(), v, null);
                }

            case "OneColumn":
                return (tape.Leaf(data)[.., 2..3], data.AsMatrixSpan()[.., 2..3].ToMatrix(), null, null);
            case "OneRow":
                return (tape.Leaf(data)[3..4, ..], data.AsMatrixSpan()[3..4, ..].ToMatrix(), null, null);
            case "SingleRowLeaf":
                {
                    var row = Data<T>(1, 4, 9);
                    return (tape.Leaf(row), row, null, null);
                }

            case "SingleRowTransposed":
                {
                    var row = Data<T>(1, 4, 10);
                    return (tape.Leaf(row).T, row.AsMatrixSpan().T.ToMatrix(), null, null);
                }

            case "SingleRowSlice":
                {
                    var row = Data<T>(1, 6, 11);
                    return (tape.Leaf(row)[.., 1..5], row.AsMatrixSpan()[.., 1..5].ToMatrix(), null, null);
                }

            default:
                {
                    var parameter = Parameter<T>.Matrix(5, 4);
                    data.AsSpan().CopyTo(parameter.Value);
                    return (tape.UseMatrix(parameter), data, null, parameter);
                }
        }
    }

    private static Matrix<T> Data<T>(int rows, int columns, int seed) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var random = new Random(seed);
        var result = new Matrix<T>(rows, columns);
        var span = result.AsSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = T.CreateTruncating(4 * random.NextDouble() - 2);
        }

        return result;
    }

    private static LinearAlgebra.Vector<double> Coefficients(int length, int seed)
    {
        var result = new LinearAlgebra.Vector<double>(length);
        for (int i = 0; i < length; i++)
        {
            result[i] = (seed + 3 * i) % 7 - 3;
        }

        return result;
    }

    private static Matrix<double> ToDouble<T>(ReadOnlyMatrixSpan<T> values) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var result = new Matrix<double>(values.Rows, values.Columns);
        for (int j = 0; j < values.Columns; j++)
        {
            for (int i = 0; i < values.Rows; i++)
            {
                result[i, j] = double.CreateTruncating(values[i, j]);
            }
        }

        return result;
    }
}
