using System.Numerics;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.NeuralNetwork.Tests.Training;

/// <summary>
/// Dropout の自動微分を、推論の値・定義どおりの勾配・有限差分と比べ、並列数によらず同じビットになり、テープにマスクを保存しないことを確かめる
/// </summary>
[Collection(nameof(ParallelismCollection))]
public class DropoutTrainingTests
{
    [Theory]
    [InlineData(1, 1, 1)]
    [InlineData(37, 10, 8)]   // SIMD のレーンと端数
    [InlineData(64, 17, 3)]
    [InlineData(5, 300, 2)]
    public void ValuesAndGradientsMatchInferenceAndTheDefinition(int rows, int columns, int count)
    {
        Check<float>(rows, columns, count, 0.3);
        Check<double>(rows, columns, count, 0.6);
    }

    private static void Check<T>(int rows, int columns, int count, double p) where T : unmanaged, IFloatingPointIeee754<T>
    {
        const ulong seed = 123, streamId = 45;
        int length = rows * columns * count;
        var x = TestData.To<T>(TestData.Uniform(length, 600 + length));
        var weights = TestData.To<T>(TestData.Uniform(length, 601 + length));
        var expected = DropoutReference.Forward(x, p, seed, streamId);
        var gradient = DropoutReference.Backward(new T[length], weights, p, seed, streamId);

        // テンソル
        {
            var input = Tensor<T>.FromColumnMajor([rows, columns, count], x);
            var tape = new Tape();
            var node = tape.Leaf(input);
            var y = XMath.Dropout(node, p, seed, streamId);
            TestData.Same<T>(XMath.Dropout(input, p, seed, streamId), y.Value);
            Same(expected, Values(y.Value));
            tape.Backward(Weighted(tape, y.ToMatrix(), weights));
            Same(gradient, Values(tape.GetGradient(node)));
        }

        // 行列
        {
            var input = Matrix<T>.FromColumnMajor(rows, columns * count, x);
            var tape = new Tape();
            var node = tape.Leaf(input);
            var y = XMath.Dropout(node, p, seed, streamId);
            TestData.Same<T>(XMath.Dropout(input, p, seed, streamId), y.Value);
            tape.Backward(Weighted(tape, y, weights));
            Same(gradient, Values(tape.GetGradient(node)));
        }

        // ベクトル
        {
            var input = new LinearAlgebra.Vector<T>(x);
            var tape = new Tape();
            var node = tape.Leaf(input);
            var y = XMath.Dropout(node, p, seed, streamId);
            Same(Values(XMath.Dropout(input, p, seed, streamId)), Values(y.Value));
            tape.Backward(XMath.Dot(y, tape.Constant(new LinearAlgebra.Vector<T>(weights))));
            Same(gradient, Values(tape.GetGradient(node)));
        }
    }

    [Fact]
    public void GradientsMatchFiniteDifferences()
    {
        const int rows = 4, columns = 5, count = 3, length = rows * columns * count;
        const double p = 0.4;
        var x = TestData.Uniform(length, 610);
        var weights = TestData.Uniform(length, 611);
        var input = Tensor<double>.FromColumnMajor([rows, columns, count], x);
        var tape = new Tape();
        var node = tape.Leaf(input);
        tape.Backward(Weighted(tape, XMath.Dropout(node, p, 5, 6).ToMatrix(), weights));
        var analytic = Values(tape.GetGradient(node));
        Assert.Contains(0.0, analytic);
        Assert.Contains(analytic, g => g != 0);

        const double step = 1e-6;
        var data = input.AsSpan();
        for (int i = 0; i < length; i++)
        {
            double saved = data[i];
            data[i] = saved + step;
            double plus = Loss(XMath.Dropout(input, p, 5, 6));
            data[i] = saved - step;
            double minus = Loss(XMath.Dropout(input, p, 5, 6));
            data[i] = saved;
            Assert.True(Math.Abs((plus - minus) / (2 * step) - analytic[i]) <= 1e-8, $"element {i}: {(plus - minus) / (2 * step)} != {analytic[i]}");
        }

        double Loss(Tensor<double> y) => y.AsSpan().ToArray().Zip(weights, (a, b) => a * b).Sum();
    }

    [Fact]
    public void DroppedElementsReceiveNoGradientEvenIfTheAdjointIsNaN()
    {
        // 落とした位置の出力勾配が NaN でも、入力の勾配には何も加えない（0 · NaN を作らない）。入力の NaN・無限大も落とせば 0
        const int length = 257;
        const double p = 0.5;
        var keep = DropoutReference.Keep(length, p, 8, 9);
        var x = Enumerable.Range(0, length).Select(i => i % 5 == 0 ? float.NaN : i % 7 == 0 ? float.PositiveInfinity : i * 0.25f).ToArray();
        var weights = Enumerable.Range(0, length).Select(i => keep[i] ? 1f + i : float.NaN).ToArray();
        var tape = new Tape();
        var node = tape.Leaf(new LinearAlgebra.Vector<float>(x));
        var y = XMath.Dropout(node, p, 8, 9);
        var values = Values(y.Value);
        tape.Backward(XMath.Dot(y, tape.Constant(new LinearAlgebra.Vector<float>(weights))));
        var gradient = Values(tape.GetGradient(node));
        for (int i = 0; i < length; i++)
        {
            if (keep[i])
            {
                Assert.Equal(2 * x[i], values[i]);
                Assert.Equal(2 * weights[i], gradient[i]);
            }
            else
            {
                Assert.Equal(0, BitConverter.SingleToInt32Bits(values[i]));
                Assert.Equal(0f, gradient[i]);
            }
        }
    }

    [Fact]
    public void GradientsFollowTheMaskAtTheThresholdWords()
    {
        // p = u·2⁻³² では語 u の要素を残して勾配を渡し、そのすぐ上の p では落とす（u = 0 は正の最小値で落とす）
        foreach (var (streamId, position, word) in DropoutReference.BoundaryWords)
        {
            double at = word / 4294967296.0;
            var cases = at == 0 ? new[] { (double.Epsilon, false) } : new[] { (at, true), (Math.BitIncrement(at), false) };
            foreach (var (p, kept) in cases)
            {
                CheckThreshold<float>(p, streamId, position, kept);
                CheckThreshold<double>(p, streamId, position, kept);
            }
        }
    }

    private static void CheckThreshold<T>(double p, ulong streamId, int position, bool kept) where T : unmanaged, IFloatingPointIeee754<T>
    {
        const int length = 64;
        var weights = TestData.To<T>(TestData.Uniform(length, 640));
        var expected = DropoutReference.Backward(new T[length], weights, p, DropoutReference.BoundarySeed, streamId);
        Assert.Equal(kept, expected[position] != T.Zero);

        var tape = new Tape();
        var node = tape.Leaf(new LinearAlgebra.Vector<T>(TestData.To<T>(TestData.Uniform(length, 641))));
        var y = XMath.Dropout(node, p, DropoutReference.BoundarySeed, streamId);
        tape.Backward(XMath.Dot(y, tape.Constant(new LinearAlgebra.Vector<T>(weights))));
        Same(expected, Values(tape.GetGradient(node)));
    }

    [Fact]
    public void GradientsAccumulateAndViewsMatchContiguousNodes()
    {
        const double p = 0.35;
        var x = Tensor<double>.FromColumnMajor([6, 5, 4], TestData.Uniform(6 * 5 * 4, 620));
        var values = x.AsSpan().ToArray();
        var ones = Enumerable.Repeat(1.0, values.Length).ToArray();

        // 同じ入力を別のストリームで 2 回落とすと、勾配はそれぞれの寄与の和
        {
            var tape = new Tape();
            var node = tape.Leaf(x);
            var loss = Sum(XMath.Dropout(node, p, 1, 1).ToMatrix()) + Sum(XMath.Dropout(node, p, 1, 2).ToMatrix());
            tape.Backward(loss);
            var expected = DropoutReference.Backward(DropoutReference.Backward(new double[values.Length], ones, p, 1, 1), ones, p, 1, 2);
            Same(expected, Values(tape.GetGradient(node)));
        }

        // 転置したテンソルノードと高さ方向のスライス（テープ上で行列に並べ直す）は、連続したノードと同じ値と勾配
        {
            var padded = new Tensor<double>(6, 5, 6);
            x.AsTensorSpan().CopyTo(padded[.., .., 1..5]);
            var swapped = new Tensor<double>(5, 6, 4);
            x.AsTensorSpan().CopyTo(swapped.T);
            var tape = new Tape();
            var full = tape.Leaf(padded);
            var transposed = tape.Leaf(swapped);
            var a = XMath.Dropout(full[.., .., 1..5], p, 2, 3);
            var b = XMath.Dropout(transposed.T, p, 2, 3);
            var expected = DropoutReference.Forward(values, p, 2, 3);
            Same(expected, Values(a.Value));
            Same(expected, Values(b.Value));
            tape.Backward(Sum(a.ToMatrix()) + Sum(b.ToMatrix()));
            var reference = DropoutReference.Backward(new double[values.Length], ones, p, 2, 3);
            var fullGradient = tape.GetGradient(full);
            Assert.All(Values(fullGradient[.., .., 0..1]), v => Assert.Equal(0.0, v));
            Assert.All(Values(fullGradient[.., .., 5..6]), v => Assert.Equal(0.0, v));
            Same(reference, Values(fullGradient[.., .., 1..5]));
            Same(reference, Values(tape.GetGradient(transposed).T));
        }

        // 部分行列のノード
        {
            var source = Matrix<double>.FromColumnMajor(9, 8, TestData.Uniform(72, 621));
            var tape = new Tape();
            var node = tape.Leaf(source);
            var y = XMath.Dropout(node[2..7, 1..6], p, 4, 4);
            Same(Values(XMath.Dropout(source[2..7, 1..6], p, 4, 4)), Values(y.Value));
            tape.Backward(Sum(y));
            var gradient = tape.GetGradient(node);
            var expected = DropoutReference.Backward(new double[25], Enumerable.Repeat(1.0, 25).ToArray(), p, 4, 4);
            Same(expected, Values(gradient[2..7, 1..6]));
            Assert.Equal(expected.Sum(), Values(gradient).Sum());
        }
    }

    [Fact]
    public void ZeroProbabilityAndConstantsRecordNothing()
    {
        var tape = new Tape();
        var vector = tape.Leaf(new LinearAlgebra.Vector<double>([1, 2, 3]));
        var matrix = tape.Leaf(new Matrix<double>(2, 3));
        var tensor = tape.Leaf(new Tensor<double>(2, 3, 4));

        // 0 なら入力のノードそのもの
        foreach (double zero in new[] { 0.0, -0.0 })
        {
            Assert.True(XMath.Dropout(vector, zero, 1, 1).Equals(vector));
            Assert.True(XMath.Dropout(matrix, zero, 1, 1).Equals(matrix));
            Assert.True(XMath.Dropout(tensor, zero, 1, 1).Equals(tensor));
        }

        // 定数の入力は勾配を必要とせず、値だけを計算する
        var constant = Matrix<float>.FromColumnMajor(3, 4, TestData.To<float>(TestData.Uniform(12, 630)));
        var y = XMath.Dropout(tape.Constant(constant), 0.5, 7, 7);
        Assert.False(y.RequiresGradient);
        TestData.Same<float>(XMath.Dropout(constant, 0.5, 7, 7), y.Value);
    }

    [Fact]
    public void InvalidArgumentsThrow()
    {
        var tape = new Tape();
        var vector = tape.Leaf(new LinearAlgebra.Vector<double>(4));
        var matrix = tape.Leaf(new Matrix<double>(2, 2));
        var tensor = tape.Leaf(new Tensor<double>(2, 2, 2));
        foreach (double p in new[] { -0.5, 1.0, 2.0, double.NaN, double.NegativeInfinity })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Dropout(vector, p, 0, 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Dropout(matrix, p, 0, 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Dropout(tensor, p, 0, 0));
        }

        Assert.Throws<InvalidOperationException>(() => XMath.Dropout(default(VectorNode<double>), 0.5, 0, 0));
        Assert.Throws<InvalidOperationException>(() => XMath.Dropout(default(MatrixNode<double>), 0, 0, 0));
        Assert.Throws<InvalidOperationException>(() => XMath.Dropout(default(TensorNode<double>), 0.5, 0, 0));

        // 空のノード
        var empty = XMath.Dropout(tape.Leaf(new Tensor<double>(3, 0, 2)), 0.5, 0, 0);
        Assert.Equal((3, 0, 2), (empty.Rows, empty.Columns, empty.MatrixCount));
        Assert.Equal(0, XMath.Dropout(tape.Leaf(new LinearAlgebra.Vector<double>(0)), 0.5, 0, 0).Length);
    }

    [Fact]
    public void GradientsDoNotDependOnDegreeOfParallelism()
    {
        // 並列化される大きさ（連続した特徴マップと、列ごとに分かれる部分行列）
        var x = Tensor<float>.FromColumnMajor([64, 48, 40], TestData.To<float>(TestData.Uniform(64 * 48 * 40, 640)));
        var weights = TestData.To<float>(TestData.Uniform(64 * 48 * 40, 641));
        var expected = TestData.WithThreads(1, Run);
        foreach (int threads in new[] { 2, 3, 4, 8 })
        {
            var actual = TestData.WithThreads(threads, Run);
            Assert.Equal(expected.Value.Select(BitConverter.SingleToInt32Bits), actual.Value.Select(BitConverter.SingleToInt32Bits));
            Assert.Equal(expected.Gradient.Select(BitConverter.SingleToInt32Bits), actual.Gradient.Select(BitConverter.SingleToInt32Bits));
            Assert.Equal(expected.Slice.Select(BitConverter.SingleToInt32Bits), actual.Slice.Select(BitConverter.SingleToInt32Bits));
        }

        (float[] Value, float[] Gradient, float[] Slice) Run()
        {
            var tape = new Tape();
            var node = tape.Leaf(x);
            var y = XMath.Dropout(node, 0.25, 99, 1);
            var matrix = node.ToMatrix();
            var z = XMath.Dropout(matrix[3..61, ..], 0.75, 99, 2);
            tape.Backward(Weighted(tape, y.ToMatrix(), weights) + Sum(z));
            return (Values(y.Value), Values(tape.GetGradient(node)), Values(z.Value));
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void DropoutTrainingReusesItsBuffers(int degree)
    {
        int saved = LinearAlgebraSettings.MaxDegreeOfParallelism;
        try
        {
            LinearAlgebraSettings.MaxDegreeOfParallelism = degree;
            var tape = new Tape();
            var x = Tensor<float>.FromColumnMajor([64, 33, 31], TestData.To<float>(TestData.Uniform(64 * 33 * 31, 650)));
            var w = Matrix<float>.FromColumnMajor(64, 64, TestData.To<float>(TestData.Uniform(64 * 64, 651, 0.1)));
            ulong step = 0;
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
                // 反復ごとにストリームを変える（記録の形は同じ）
                tape.Reset();
                step++;
                var input = tape.Leaf(x);
                var dropped = XMath.Dropout(input, 0.2, 7, step);
                var hidden = XMath.Linear(tape.Leaf(w), dropped.ToMatrix());
                var vector = XMath.Dropout(XMath.GlobalAveragePool2D(input), 0.5, 7, step | (1UL << 63));
                tape.Backward(Sum(XMath.Dropout(hidden, 0.1, 8, step)) + XMath.Sum(vector));
            }
        }
        finally
        {
            LinearAlgebraSettings.MaxDegreeOfParallelism = saved;
        }
    }

    [Fact]
    public void TheTapeStoresNoMask()
    {
        // 新しいテープで記録と逆伝播に確保する量が、何も保存しない恒等演算と比べてマスク 1 ビット分（要素数 / 8 バイト）より少ない
        const int length = 1 << 20;
        TestData.WithThreads(1, () =>
        {
            var x = LinearAlgebra.Vector<float>.Generate(length, i => i % 13 - 6f);
            var weights = new LinearAlgebra.Vector<float>(TestData.To<float>(TestData.Uniform(length, 660)));
            long identity = Allocated(tape => VectorNode<float>.Record(new Identity<float>(), [tape.Leaf(x).AsColumnMatrix()], length));
            long dropout = Allocated(tape => XMath.Dropout(tape.Leaf(x), 0.5, 3, 4));
            Assert.True(dropout - identity < length / 16, $"dropout {dropout} bytes, identity {identity} bytes");
            return 0;

            long Allocated(Func<Tape, VectorNode<float>> record)
            {
                // 型ごとの初回の確保を除くため、同じ記録を別のテープで 1 度行ってから計測する
                Run(record);
                GC.Collect(0, GCCollectionMode.Forced, blocking: true);
                long before = GC.GetAllocatedBytesForCurrentThread();
                Run(record);
                return GC.GetAllocatedBytesForCurrentThread() - before;
            }

            void Run(Func<Tape, VectorNode<float>> record)
            {
                var tape = new Tape();
                var y = record(tape);
                tape.Backward(XMath.Dot(y, tape.Constant(weights)));
            }
        });
    }

    // 値を写し、勾配をそのまま加える演算（保存する値はない）
    private readonly struct Identity<T> : IDifferentiableOperation<T> where T : unmanaged, IFloatingPointIeee754<T>
    {
        public void Forward(DifferentiableOperationContext<T> context, MatrixSpan<T> destination) => context[0].CopyTo(destination);

        public void PullBack(DifferentiableOperationContext<T> context, ReadOnlyMatrixSpan<T> output, ReadOnlyMatrixSpan<T> outputGradient)
        {
            var gradient = context.GetGradient(0);
            for (int j = 0; j < gradient.Columns; j++)
            {
                for (int i = 0; i < gradient.Rows; i++)
                {
                    gradient[i, j] += outputGradient[i, j];
                }
            }
        }
    }

    private static ScalarNode Weighted<T>(Tape tape, MatrixNode<T> y, T[] weights) where T : unmanaged, IFloatingPointIeee754<T> =>
        XMath.Sum(XMath.ColumnSums(XMath.Hadamard(y, tape.Constant(Matrix<T>.FromColumnMajor(y.Rows, y.Columns, weights)))));

    private static ScalarNode Weighted<T>(Tape tape, MatrixNode<T> y, double[] weights) where T : unmanaged, IFloatingPointIeee754<T> =>
        Weighted(tape, y, TestData.To<T>(weights));

    private static ScalarNode Sum<T>(MatrixNode<T> y) where T : unmanaged, IFloatingPointIeee754<T> => XMath.Sum(XMath.ColumnSums(y));

    private static T[] Values<T>(ReadOnlyVectorSpan<T> x) where T : unmanaged, INumberBase<T> => x.ToVector().AsSpan().ToArray();

    private static T[] Values<T>(ReadOnlyMatrixSpan<T> x) where T : unmanaged, INumberBase<T> => x.ToMatrix().AsSpan().ToArray();

    private static T[] Values<T>(ReadOnlyTensorSpan<T> x) where T : unmanaged, INumberBase<T> => x.ToTensor().AsSpan().ToArray();

    private static T[] Values<T>(LinearAlgebra.Vector<T> x) where T : unmanaged, INumberBase<T> => x.AsSpan().ToArray();

    private static T[] Values<T>(Matrix<T> x) where T : unmanaged, INumberBase<T> => x.AsSpan().ToArray();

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
