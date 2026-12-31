using System.Numerics;
using System.Runtime.CompilerServices;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.Tests.Differentiation;

/// <summary>
/// 通常型の API（行列全体の縮約・<c>Embedding</c>・損失・スカラー加減算の演算子）が、同じ名前の自動微分の API と同じビットの値を返すこと。
/// 自動微分のスカラーノードの値は <see langword="double"/> なので、float の通常の結果は double へ拡大変換してから比べる。
/// 入力は連続な行列・転置ビュー・部分行列・ブロードキャストビューと、NaN・±∞・±0 を含む値。
/// </summary>
public class OrdinaryCounterpartTests
{
    private static readonly (int Rows, int Columns)[] Shapes = [(0, 0), (0, 3), (4, 0), (1, 1), (1, 9), (9, 1), (5, 7), (33, 31), (64, 17), (65, 33)];

    [Fact]
    public void MatrixReductionsMatchTheNodeReductions()
    {
        MatrixReductions<double>();
        MatrixReductions<float>();
    }

    private static void MatrixReductions<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        int seed = 0;
        foreach (var (rows, columns) in Shapes)
        {
            int size = Math.Max(rows, columns);
            var storage = Values<T>(new Random(++seed), size + 2, size + 3, special: false);
            var tape = new Tape();
            foreach (var source in new[] { tape.Constant(storage), tape.Leaf(storage) })
            {
                // 部分行列、転置した部分行列、列・行をブロードキャストしたビュー
                MatrixNode<T>[] views =
                [
                    source[1..(rows + 1), 2..(columns + 2)],
                    source[1..(columns + 1), 2..(rows + 2)].T,
                    source.Column(1)[..rows].Broadcast(columns),
                    source.Row(1)[..columns].BroadcastRows(rows),
                ];
                foreach (var x in views)
                {
                    string context = $"{typeof(T).Name} {rows}x{columns}";
                    EqualBits(XMath.Sum(x.Value), XMath.Sum(x), context + " Sum");
                    EqualBits(XMath.Mean(x.Value), XMath.Mean(x), context + " Mean");
                    EqualBits(XMath.SumOfSquares(x.Value), XMath.SumOfSquares(x), context + " SumOfSquares");
                    EqualBits(XMath.Sum(x.Value.ToMatrix()), XMath.Sum(x), context + " Sum of a copy");
                }
            }
        }
    }

    [Fact]
    public void EmbeddingMatchesTheNodeEmbedding()
    {
        var random = new Random(11);
        var table = Values<double>(random, 6, 9, special: true);
        int[] indices = [8, 0, 3, 3, 8, 1];
        var tape = new Tape();
        foreach (var node in new[] { tape.Constant(table), tape.Leaf(table) })
        {
            AssertSameBits(XMath.Embedding(table, indices), XMath.Embedding(node, indices).Value);
            AssertSameBits(XMath.Embedding(table.T, [5, 0, 2]), XMath.Embedding(node.T, [5, 0, 2]).Value);
            AssertSameBits(XMath.Embedding(table[1..5, 2..], [6, 0]), XMath.Embedding(node[1..5, 2..], [6, 0]).Value);
        }

        var single = Values<float>(random, 3, 4, special: true);
        AssertSameBits(XMath.Embedding(single, [2, 2, 0]), XMath.Embedding(tape.Leaf(single), [2, 2, 0]).Value);
    }

    [Fact]
    public void LossesMatchTheNodeLosses()
    {
        Losses<double>();
        Losses<float>();
    }

    private static void Losses<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        int seed = 100;
        foreach (var (rows, columns) in Shapes)
        {
            foreach (bool special in new[] { false, true })
            {
                var random = new Random(++seed);
                var z = Values<T>(random, rows, columns, special);
                var t = Values<T>(random, rows, columns, special: false);
                var y = Values<T>(random, rows, columns, special: false);
                for (int i = 0; i < y.Rows; i++)
                {
                    for (int j = 0; j < y.Columns; j++)
                    {
                        // 目標値は確率と 0・1（厳密に 0 の項は 0 とする扱いを通す）
                        y[i, j] = (i + j) % 3 == 0 ? T.Zero : (i + j) % 3 == 1 ? T.One : T.Abs(y[i, j]) / (T.One + T.Abs(y[i, j]));
                        t[i, j] = (i * j) % 4 == 0 ? T.Zero : T.Abs(t[i, j]);
                    }
                }

                int[] labels = [.. Enumerable.Range(0, columns).Select(_ => rows == 0 ? 0 : random.Next(rows))];
                string context = $"{typeof(T).Name} {rows}x{columns} special={special}";
                var tape = new Tape();
                foreach (bool leaf in new[] { false, true })
                {
                    var zn = leaf ? tape.Leaf(z) : tape.Constant(z);
                    var tn = leaf ? tape.Leaf(t) : tape.Constant(t);
                    var yn = leaf ? tape.Leaf(y) : tape.Constant(y);
                    if (rows > 0)
                    {
                        EqualBits(XMath.SoftmaxCrossEntropy(z, labels), XMath.SoftmaxCrossEntropy(zn, labels), context + " labels");
                    }

                    EqualBits(XMath.SoftmaxCrossEntropy(z, t), XMath.SoftmaxCrossEntropy(zn, tn), context + " targets");
                    EqualBits(XMath.LogisticCrossEntropy(z, y), XMath.LogisticCrossEntropy(zn, yn), context + " logistic");
                    // 転置ビューは転置を詰めた行列と同じ値
                    EqualBits(XMath.SoftmaxCrossEntropy(z.T, t.T), XMath.SoftmaxCrossEntropy(zn.T, tn.T), context + " transposed targets");
                    EqualBits(XMath.LogisticCrossEntropy(z.T, y.T), XMath.LogisticCrossEntropy(zn.T, yn.T), context + " transposed logistic");
                    EqualBits(XMath.SoftmaxCrossEntropy(z.T.ToMatrix(), t.T.ToMatrix()), XMath.SoftmaxCrossEntropy(zn.T, tn.T), context + " packed targets");
                    if (columns > 0)
                    {
                        var zc = z.Column(0);
                        var tc = t.Column(0);
                        var yc = y.Column(0);
                        var znc = zn.Column(0);
                        var tnc = tn.Column(0);
                        var ync = yn.Column(0);
                        if (rows > 0)
                        {
                            EqualBits(XMath.SoftmaxCrossEntropy(zc, labels[0]), XMath.SoftmaxCrossEntropy(znc, labels[0]), context + " vector label");
                        }

                        EqualBits(XMath.SoftmaxCrossEntropy(zc, tc), XMath.SoftmaxCrossEntropy(znc, tnc), context + " vector targets");
                        EqualBits(XMath.LogisticCrossEntropy(zc, yc), XMath.LogisticCrossEntropy(znc, ync), context + " vector logistic");
                    }

                    if (rows > 0)
                    {
                        // 転置ビューの行（ストライド付きのベクトル）
                        EqualBits(XMath.LogisticCrossEntropy(z.Row(0), y.Row(0)), XMath.LogisticCrossEntropy(zn.Row(0), yn.Row(0)), context + " strided logistic");
                        EqualBits(XMath.SoftmaxCrossEntropy(z.Row(0), t.Row(0)), XMath.SoftmaxCrossEntropy(zn.Row(0), tn.Row(0)), context + " strided targets");
                    }
                }
            }
        }
    }

    [Fact]
    public void LossesRejectTheSameArgumentsAsTheNodeLosses()
    {
        var x = new Matrix<double>(3, 2);
        var v = new LinearAlgebra.Vector<double>(3);
        AssertParameter<ArgumentException>("labels", () => XMath.SoftmaxCrossEntropy(x, [0]));
        AssertParameter<ArgumentOutOfRangeException>("labels", () => XMath.SoftmaxCrossEntropy(x, [0, 3]));
        AssertParameter<ArgumentOutOfRangeException>("labels", () => XMath.SoftmaxCrossEntropy(x, [-1, 0]));
        AssertParameter<ArgumentOutOfRangeException>("labels", () => XMath.SoftmaxCrossEntropy(new Matrix<double>(0, 1), [0]));
        AssertParameter<ArgumentOutOfRangeException>("label", () => XMath.SoftmaxCrossEntropy(v, 3));
        AssertParameter<ArgumentOutOfRangeException>("label", () => XMath.SoftmaxCrossEntropy(v, -1));
        AssertParameter<ArgumentException>("targets", () => XMath.SoftmaxCrossEntropy(x, x.T));
        AssertParameter<ArgumentException>("targets", () => XMath.SoftmaxCrossEntropy(v, v[1..]));
        AssertParameter<ArgumentException>("targets", () => XMath.LogisticCrossEntropy(x, x.T));
        AssertParameter<ArgumentException>("targets", () => XMath.LogisticCrossEntropy(v, v[1..]));

        // 空の入力は +0
        Assert.Equal(0L, BitConverter.DoubleToInt64Bits(XMath.SoftmaxCrossEntropy(new Matrix<double>(3, 0), [])));
        Assert.Equal(0L, BitConverter.DoubleToInt64Bits(XMath.SoftmaxCrossEntropy(new Matrix<double>(0, 4), new Matrix<double>(0, 4))));
        Assert.Equal(0, BitConverter.SingleToInt32Bits(XMath.LogisticCrossEntropy(new LinearAlgebra.Vector<float>(0), new LinearAlgebra.Vector<float>(0))));
    }

    [Fact]
    public void EmbeddingRejectsTheSameIndicesAsTheNodeEmbedding()
    {
        // 出力の要素数が int を超える形状でも、どちらも割り当ての前に添字を検証する
        var table = new Matrix<double>(65_536, 1);
        int[] indices = new int[32_768];
        var tape = new Tape();
        foreach (var (position, bad) in new[] { (0, -1), (32_767, 1), (100, int.MinValue) })
        {
            indices[position] = bad;
            AssertParameter<ArgumentOutOfRangeException>("indices", () => XMath.Embedding(table, indices));
            AssertParameter<ArgumentOutOfRangeException>("indices", () => XMath.Embedding(tape.Constant(table), indices));
            AssertParameter<ArgumentOutOfRangeException>("indices", () => XMath.Embedding(tape.Leaf(table), indices));
            indices[position] = 0;
        }
    }

    [Fact]
    public void EmptyLossesOfManyColumnsAreZeroWithoutColumnWorkspaces()
    {
        EmptyLosses<double>();
        EmptyLosses<float>();
    }

    private static void EmptyLosses<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        // 格納する要素は 0 個だが、列数分の作業領域を借りると例外になる形状
        var x = new Matrix<T>(0, int.MaxValue);
        Assert.Equal(0L, Bits(XMath.SoftmaxCrossEntropy(x, x)));
        Assert.Equal(0L, Bits(XMath.LogisticCrossEntropy(x, x)));
        var tape = new Tape();
        var logits = tape.Leaf(x);
        var targets = tape.Leaf(x);
        ScalarNode softmax = XMath.SoftmaxCrossEntropy(logits, targets);
        ScalarNode logistic = XMath.LogisticCrossEntropy(logits, targets);
        DifferentiationAssert.EqualBits(0.0, softmax.Value, "softmax");
        DifferentiationAssert.EqualBits(0.0, logistic.Value, "logistic");
        tape.Backward(softmax + logistic);
        Assert.Equal((0, int.MaxValue), (tape.GetGradient(logits).Rows, tape.GetGradient(logits).Columns));
        Assert.Equal((0, int.MaxValue), (tape.GetGradient(targets).Rows, tape.GetGradient(targets).Columns));
        var constant = new Tape().Constant(x);
        DifferentiationAssert.EqualBits(0.0, XMath.SoftmaxCrossEntropy(constant, constant).Value, "constant softmax");

        // 整数ラベルは要素が 0 個でも範囲を検証する（クラスが 0 個ならどのラベルも範囲外）
        var noClasses = new Matrix<T>(0, 3);
        AssertParameter<ArgumentOutOfRangeException>("labels", () => XMath.SoftmaxCrossEntropy(noClasses, [0, 0, 0]));
        AssertParameter<ArgumentOutOfRangeException>("labels", () => XMath.SoftmaxCrossEntropy(new Tape().Leaf(noClasses), [0, 0, 0]));
    }

    [Fact]
    public void ContiguousLossInputsAreNotCopied()
    {
        // 連続した 2 本の入力はコピーせず、損失の項の 8 MiB だけを借りる（入力ごとの作業領域を合わせると 3 倍の長さになる）
        const int Length = 1 << 20;
        var logits = new Tuna.LinearAlgebra.Vector<double>(Length);
        var targets = new Tuna.LinearAlgebra.Vector<double>(Length);
        for (int i = 0; i < Length; i++)
        {
            logits[i] = (i % 17) - 8.0;
            targets[i] = (i % 3) / 2.0;
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        double loss = XMath.LogisticCrossEntropy(logits, targets);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.True(allocated < 12 << 20, $"allocated {allocated} bytes");
        var tape = new Tape();
        EqualBits(loss, XMath.LogisticCrossEntropy(tape.Constant(logits), tape.Constant(targets)), "logistic");
    }

    [Fact]
    public void ScalarOperatorsMatchTheNodeOperators()
    {
        ScalarOperators<double>();
        ScalarOperators<float>();
    }

    private static void ScalarOperators<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        var random = new Random(23);
        var m = Values<T>(random, 7, 5, special: true);
        var v = m.Column(1).ToVector();
        var tape = new Tape();
        var mn = tape.Leaf(m);
        var vn = tape.Leaf(v);
        foreach (T s in new[] { T.CreateTruncating(0.75), T.Zero, T.NegativeZero, T.PositiveInfinity, T.NegativeInfinity, T.CreateTruncating(-3.5e3) })
        {
            ScalarNode node = double.CreateTruncating(s);
            string context = $"{typeof(T).Name} s={s}";
            AssertSameBits(v + s, (vn + node).Value, context + " v + s");
            AssertSameBits(s + v, (node + vn).Value, context + " s + v");
            AssertSameBits(v - s, (vn - node).Value, context + " v - s");
            AssertSameBits(s - v, (node - vn).Value, context + " s - v");
            AssertSameBits(m + s, (mn + node).Value, context + " m + s");
            AssertSameBits(s + m, (node + mn).Value, context + " s + m");
            AssertSameBits(m - s, (mn - node).Value, context + " m - s");
            AssertSameBits(s - m, (node - mn).Value, context + " s - m");
        }
    }

    // special なら NaN・±∞・±0・非常に大きい値・非常に小さい値をところどころに置く
    private static Matrix<T> Values<T>(Random random, int rows, int columns, bool special) where T : unmanaged, IFloatingPointIeee754<T>
    {
        T[] specials = [T.NaN, T.PositiveInfinity, T.NegativeInfinity, T.Zero, T.NegativeZero, T.CreateTruncating(1e30), T.CreateTruncating(-1e30), T.CreateTruncating(1e-30)];
        var matrix = new Matrix<T>(rows, columns);
        for (int j = 0; j < columns; j++)
        {
            for (int i = 0; i < rows; i++)
            {
                matrix[i, j] = special && random.Next(5) == 0
                    ? specials[random.Next(specials.Length)]
                    : T.CreateTruncating((random.NextDouble() * 2 - 1) * Math.ScaleB(1, random.Next(-8, 9)));
            }
        }

        return matrix;
    }

    private static void EqualBits<T>(T expected, ScalarNode actual, string context) where T : unmanaged, IFloatingPointIeee754<T> =>
        DifferentiationAssert.EqualBits(double.CreateTruncating(expected), actual.Value, context);

    private static void AssertSameBits<T>(ReadOnlyMatrixSpan<T> expected, ReadOnlyMatrixSpan<T> actual) where T : unmanaged, IFloatingPointIeee754<T> =>
        AssertSameBits(expected, actual, "matrix");

    private static void AssertSameBits<T>(ReadOnlyMatrixSpan<T> expected, ReadOnlyMatrixSpan<T> actual, string context) where T : unmanaged, IFloatingPointIeee754<T>
    {
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));
        for (int j = 0; j < expected.Columns; j++)
        {
            for (int i = 0; i < expected.Rows; i++)
            {
                Assert.True(Bits(expected[i, j]) == Bits(actual[i, j]), $"{context} [{i}, {j}]: expected {expected[i, j]}, actual {actual[i, j]}");
            }
        }
    }

    private static void AssertSameBits<T>(ReadOnlyVectorSpan<T> expected, ReadOnlyVectorSpan<T> actual, string context) where T : unmanaged, IFloatingPointIeee754<T>
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Bits(expected[i]) == Bits(actual[i]), $"{context} [{i}]: expected {expected[i]}, actual {actual[i]}");
        }
    }

    private static long Bits<T>(T value) where T : unmanaged =>
        Unsafe.SizeOf<T>() == sizeof(double) ? Unsafe.BitCast<T, long>(value) : Unsafe.BitCast<T, int>(value);

    private static void AssertParameter<TException>(string name, Action action) where TException : ArgumentException
    {
        var exception = Record.Exception(action);
        Assert.True(exception?.GetType() == typeof(TException), $"{name}: expected {typeof(TException).Name}, actual {exception?.ToString() ?? "no exception"}");
        Assert.Equal(name, ((ArgumentException)exception!).ParamName);
    }
}
