using System.Numerics;
using Tuna.Differentiation;

namespace Tuna.Tests.Differentiation;

using Tuna.LinearAlgebra;

/// <summary>
/// <c>XMath.Gather</c>（<see cref="VectorNode{T}"/>）の順伝播がコアの <c>XMath.Gather</c> とビット単位で一致し、
/// 逆伝播が <c>dx[indices[i]] += dy[i]</c> を指定順に加算した値と一致すること。重複した添字は <c>XMath.Embedding</c> と同じく指定順に加算する。
/// </summary>
[Collection(nameof(ParallelismCollection))]
public class GatherNodeTests
{
    [Fact]
    public void ForwardMatchesTheCoreGather()
    {
        CheckForward<double>();
        CheckForward<float>();
    }

    private static void CheckForward<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        var values = Vector<T>.Generate(9, i => T.CreateChecked(Math.Sin(i + 0.5)));
        values[3] = T.NegativeZero;
        values[4] = T.NaN;
        int[] indices = [8, 0, 3, 3, 4, 1, 8];
        var tape = new Tape();
        var gathered = XMath.Gather(tape.Leaf(values), indices);

        Assert.Equal(indices.Length, gathered.Length);
        Assert.True(gathered.RequiresGradient);
        Assert.Equal(Bits(XMath.Gather(values, indices).ToArray()), Bits(gathered.Value.ToArray()));
    }

    [Fact]
    public void BackwardAccumulatesRepeatedIndicesInIndexOrder()
    {
        CheckBackward<double>(1);
        CheckBackward<double>(4);
        CheckBackward<float>(1);
        CheckBackward<float>(4);
    }

    private static void CheckBackward<T>(int degree) where T : unmanaged, IFloatingPointIeee754<T>
    {
        int previous = LinearAlgebraSettings.MaxDegreeOfParallelism;
        try
        {
            LinearAlgebraSettings.MaxDegreeOfParallelism = degree;
            const int length = 37;
            var random = new Random(7);
            int[] indices = [.. Enumerable.Range(0, 4099).Select(_ => random.Next(length))];
            // 丸め誤差が出る値で、加算順の違いがビットに現れるようにする
            var weights = Vector<T>.Generate(indices.Length, _ => T.CreateChecked(random.NextDouble() * 3 - 1));
            var tape = new Tape();
            var x = tape.Leaf(new Vector<T>(length));
            tape.Backward(XMath.Dot(XMath.Gather(x, indices), tape.Constant(weights)));

            var expected = new T[length];
            for (int i = 0; i < indices.Length; i++)
            {
                expected[indices[i]] += weights[i];
            }

            Assert.Equal(Bits(expected), Bits(tape.GetGradient(x).ToArray()));
        }
        finally
        {
            LinearAlgebraSettings.MaxDegreeOfParallelism = previous;
        }
    }

    [Fact]
    public void GradientMatchesTheScalarElementAndFiniteDifferences()
    {
        var values = new Vector<double>([0.3, -1.2, 2.5, 0.7, -0.4]);
        int[] indices = [2, 0, 2, 4, 1, 2];
        var weights = new Vector<double>([1.5, -0.25, 2, 0.75, -1, 0.5]);

        var tape = new Tape();
        var x = tape.Leaf(values);
        tape.Backward(Loss(tape, XMath.Gather(x, indices)));
        double[] gradient = tape.GetGradient(x).ToArray();

        // 要素ごとのスカラーノードで組み立てた同じ関数の勾配
        tape.Reset();
        var y = tape.Leaf(values);
        ScalarNode scalarLoss = 0;
        for (int i = 0; i < indices.Length; i++)
        {
            scalarLoss += weights[i] * XMath.Exp(y[indices[i]]);
        }

        tape.Backward(scalarLoss);
        double[] scalarGradient = tape.GetGradient(y).ToArray();
        for (int j = 0; j < values.Length; j++)
        {
            DifferentiationAssert.Close(scalarGradient[j], gradient[j], 1e-15, 0, $"x[{j}]");
            double reference = DifferentiationAssert.Richardson(t =>
            {
                double[] shifted = values.ToArray();
                shifted[j] = t;
                return Enumerable.Range(0, indices.Length).Sum(i => weights[i] * Math.Exp(shifted[indices[i]]));
            }, values[j]);
            DifferentiationAssert.Close(reference, gradient[j], 1e-9, 1e-12, $"x[{j}]");
        }

        // 一度も参照しない要素の勾配は 0
        Assert.Equal(0.0, gradient[3]);

        ScalarNode Loss(Tape t, VectorNode<double> gathered) => XMath.Dot(XMath.Exp(gathered), t.Constant(weights));
    }

    [Fact]
    public void GradientAddsToOtherContributionsAndSourceSlices()
    {
        var tape = new Tape();
        var x = tape.Leaf(new Vector<float>([1, 2, 3, 4, 5, 6]));
        // x[1..5] の添字 0, 3 は x[1], x[4] を指す
        var gathered = XMath.Gather(x[1..5], [3, 0, 3]);
        Assert.Equal([5f, 2f, 5f], gathered.Value.ToArray());
        tape.Backward(XMath.Sum(x) + XMath.Dot(gathered, tape.Constant(new Vector<float>([2, 10, 0.5f]))));
        Assert.Equal([1f, 11f, 1f, 1f, 3.5f, 1f], tape.GetGradient(x).ToArray());
    }

    [Fact]
    public void ParameterGradientsAccumulateAcrossRecordings()
    {
        var parameter = Parameter<double>.Vector(3);
        new Vector<double>([1, 2, 3]).AsSpan().CopyTo(parameter.Value);
        var tape = new Tape();
        for (int step = 0; step < 2; step++)
        {
            tape.Reset();
            var theta = tape.UseVector(parameter);
            tape.Backward(XMath.Sum(XMath.Gather(theta, [2, 2, 0])));
        }

        Assert.Equal([2.0, 0, 4], parameter.Gradient.ToArray());
    }

    [Fact]
    public void IndicesAreCopiedWhenRecorded()
    {
        var tape = new Tape();
        var x = tape.Leaf(new Vector<double>([1, 2, 3]));
        int[] indices = [0, 1];
        var gathered = XMath.Gather(x, indices);
        indices[0] = 2;
        indices[1] = 2;
        tape.Backward(XMath.Dot(gathered, tape.Constant(new Vector<double>([3, 5]))));
        Assert.Equal([3.0, 5, 0], tape.GetGradient(x).ToArray());
    }

    [Fact]
    public void EmptyIndicesAndConstantsRecordNothing()
    {
        var tape = new Tape();
        var x = tape.Leaf(new Vector<double>([1, 2]));
        var constant = tape.Constant(new Vector<double>([4, 5]));
        var empty = XMath.Gather(x, []);
        var fromConstant = XMath.Gather(constant, [1, 1]);
        Assert.Equal(0, empty.Length);
        Assert.False(fromConstant.RequiresGradient);
        Assert.Equal([5.0, 5], fromConstant.Value.ToArray());
        Assert.Equal(0, XMath.Gather(tape.Leaf(new Vector<double>(0)), []).Length);

        tape.Backward(XMath.Sum(empty) + XMath.Dot(XMath.Gather(x, [1]), XMath.Gather(constant, [0])));
        Assert.Equal([0.0, 4], tape.GetGradient(x).ToArray());

        // 逆伝播の完了後も定数どうしの演算は評価できる
        Assert.Equal([4.0], XMath.Gather(constant, [0]).Value.ToArray());
        Assert.Throws<InvalidOperationException>(() => XMath.Gather(x, [0]));
    }

    [Fact]
    public void InvalidIndicesDoNotChangeTheRecording()
    {
        var tape = new Tape();
        var x = tape.Leaf(new Vector<double>([1, 2, 3]));
        var foreign = new Tape().Leaf(new Vector<double>(3));
        int slots = tape.Store<double>().SlotCount;
        Assert.Throws<ArgumentOutOfRangeException>("indices", () => XMath.Gather(x, [0, -1]));
        Assert.Throws<ArgumentOutOfRangeException>("indices", () => XMath.Gather(x, [3]));
        Assert.Throws<ArgumentOutOfRangeException>("indices", () => XMath.Gather(x[..0], [0]));
        Assert.Throws<InvalidOperationException>(() => XMath.Gather(default(VectorNode<double>), [0]));
        // 例外の前に出力や添字のスロットを追加しない
        Assert.Equal(slots, tape.Store<double>().SlotCount);

        // 例外の後も同じテープで記録と逆伝播を続けられ、別のテープのノードは影響を受けない
        tape.Backward(XMath.Sum(XMath.Gather(x, [2, 2])));
        Assert.Equal([0.0, 0, 2], tape.GetGradient(x).ToArray());
        Assert.Equal([0.0, 0], XMath.Gather(foreign, [1, 2]).Value.ToArray());
    }

    private static long[] Bits<T>(T[] values) where T : unmanaged, IFloatingPointIeee754<T> =>
        [.. values.Select(v => typeof(T) == typeof(double) ? BitConverter.DoubleToInt64Bits(double.CreateTruncating(v)) : BitConverter.SingleToInt32Bits(float.CreateTruncating(v)))];
}
