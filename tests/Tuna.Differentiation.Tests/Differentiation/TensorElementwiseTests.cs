using System.Numerics;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;
using static Tuna.Tests.Differentiation.ElementwiseOperations;

namespace Tuna.Tests.Differentiation;

/// <summary>
/// テンソルノードの要素ごとの演算（和・差・アダマール積・商・符号反転・スカラー倍・スカラーでの除算）と演算子。
/// 値は XMath のテンソルの演算と同じビット。勾配は、同じ演算を各行列の行列ノードで記録した勾配と同じビット。
/// 転置・部分的なスライス・行列のブロードキャストの入力も同じ。
/// </summary>
public class TensorElementwiseTests
{
    private static readonly string[] Names = ["Add", "Subtract", "Hadamard", "Divide", "Negate", "MultiplyScalar", "DivideScalar", "ScalarMultiply"];

    // 入力の置き方。葉、転置、行列方向のスライス、行列のブロードキャスト。
    private static readonly string[] Inputs = ["Leaf", "Transposed", "Slice", "Broadcast"];

    public static TheoryData<string> Cases() => new(Names);

    [Theory]
    [MemberData(nameof(Cases))]
    public void ValuesMatchXMathBitForBit(string name)
    {
        foreach (string input in Inputs)
        {
            Values<double>(name, input);
            Values<float>(name, input);
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void GradientsMatchTheMatrixNodesBitForBit(string name)
    {
        foreach (string input in Inputs)
        {
            Gradients<double>(name, input);
            Gradients<float>(name, input);
        }
    }

    [Fact]
    public void ScalarGradientsMatchTheAnalyticSums()
    {
        // スカラーの勾配は Σ x ∘ dz（積）と −Σ x ∘ dz / s²（商）。dz は損失の重み。
        var data = Data<double>(2, 3, 4, 5);
        var weights = Data<double>(2, 3, 4, 6);
        foreach (bool divide in new[] { false, true })
        {
            var tape = new Tape();
            var x = tape.Constant(data);
            var s = tape.Leaf(1.25);
            var z = divide ? x / s : s * x;
            tape.Backward(Weighted(tape, z, weights));
            double expected = 0;
            for (int i = 0; i < data.AsSpan().Length; i++)
            {
                expected += data.AsSpan()[i] * weights.AsSpan()[i];
            }

            expected = divide ? -expected / (1.25 * 1.25) : expected;
            DifferentiationAssert.Close(expected, tape.GetGradient(s), 1e-14, 1e-14, divide ? "divide" : "multiply");
        }
    }

    [Fact]
    public void OperatorsMatchTheXMathMethods()
    {
        var tape = new Tape();
        var x = tape.Leaf(Data<double>(2, 3, 4, 7));
        var y = tape.Leaf(Data<double>(2, 3, 4, 8));
        ScalarNode s = 0.75;
        AssertSameBits<double>(XMath.Add(x, y).Value.Data, (x + y).Value.Data, "+");
        AssertSameBits<double>(XMath.Subtract(x, y).Value.Data, (x - y).Value.Data, "-");
        AssertSameBits<double>(XMath.Negate(x).Value.Data, (-x).Value.Data, "unary -");
        AssertSameBits<double>(XMath.Multiply(x, s).Value.Data, (x * s).Value.Data, "x * s");
        AssertSameBits<double>(XMath.Multiply(x, s).Value.Data, (s * x).Value.Data, "s * x");
        AssertSameBits<double>(XMath.Divide(x, s).Value.Data, (x / s).Value.Data, "x / s");
        Assert.Equal((2, 3, 4), ((x + y).Rows, (x + y).Columns, (x + y).MatrixCount));
    }

    [Fact]
    public void InvalidInputsThrowWithoutRecording()
    {
        var tape = new Tape();
        var other = new Tape();
        var x = tape.Leaf(Data<double>(2, 3, 4, 9));
        var transposed = tape.Leaf(Data<double>(3, 2, 4, 10));
        var fewer = tape.Leaf(Data<double>(2, 3, 3, 11));
        var foreign = other.Leaf(Data<double>(2, 3, 4, 12));
        var foreignScalar = other.Leaf(2.0);
        Assert.Throws<ArgumentException>(() => x + transposed);
        Assert.Throws<ArgumentException>(() => XMath.Hadamard(x, fewer));
        Assert.Throws<ArgumentException>(() => XMath.Divide(x, transposed));
        Assert.Throws<InvalidOperationException>(() => x - foreign);
        Assert.Throws<InvalidOperationException>(() => x * foreignScalar);
        Assert.Throws<InvalidOperationException>(() => x / foreignScalar);
        Assert.Throws<InvalidOperationException>(() => -default(TensorNode<double>));
        Assert.Throws<InvalidOperationException>(() => default(TensorNode<double>) + x);

        // 例外の後も、同じテープで記録と逆伝播を続けられる。
        var sum = x.T + transposed;
        tape.Backward(Weighted(tape, sum, Data<double>(3, 2, 4, 13)));
        Assert.Equal((2, 3, 4), (tape.GetGradient(x).Lengths[0], tape.GetGradient(x).Lengths[1], tape.GetGradient(x).Lengths[2]));
        tape.Reset();
        Assert.Throws<InvalidOperationException>(() => x + x);
    }

    [Fact]
    public void EmptyTensorsKeepTheirShape()
    {
        var tape = new Tape();
        var x = tape.Leaf(new Tensor<double>(2, 3, 0));
        var y = tape.Leaf(new Tensor<double>(0, 3, 2));
        Assert.Equal((2, 3, 0), ((x + x).Rows, (x + x).Columns, (x + x).MatrixCount));
        Assert.Equal((0, 3, 2), ((-y).Rows, (-y).Columns, (-y).MatrixCount));
        var z = XMath.Hadamard(y, y) * 2.0;
        tape.Backward(XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(z))));
        Assert.True(tape.GetGradient(y).IsEmpty);
    }

    private static TensorNode<T> Apply<T>(string name, TensorNode<T> x, TensorNode<T> y, ScalarNode s) where T : unmanaged, IFloatingPointIeee754<T> => name switch
    {
        "Add" => XMath.Add(x, y),
        "Subtract" => XMath.Subtract(x, y),
        "Hadamard" => XMath.Hadamard(x, y),
        "Divide" => XMath.Divide(x, y),
        "Negate" => XMath.Negate(x),
        "MultiplyScalar" => XMath.Multiply(x, s),
        "DivideScalar" => XMath.Divide(x, s),
        _ => s * x,
    };

    private static MatrixNode<T> Apply<T>(string name, MatrixNode<T> x, MatrixNode<T> y, ScalarNode s) where T : unmanaged, IFloatingPointIeee754<T> => name switch
    {
        "Add" => XMath.Add(x, y),
        "Subtract" => XMath.Subtract(x, y),
        "Hadamard" => XMath.Hadamard(x, y),
        "Divide" => XMath.Divide(x, y),
        "Negate" => XMath.Negate(x),
        "MultiplyScalar" or "ScalarMultiply" => x * s,
        _ => x / s,
    };

    private static void Values<T>(string name, string input) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var tape = new Tape();
        var (x, xValues) = Arrange<T>(tape, input, 21);
        var (y, yValues) = Arrange<T>(tape, "Leaf", 22);
        T s = T.CreateTruncating(-1.375);
        Tensor<T> expected = name switch
        {
            "Add" => XMath.Add(xValues, yValues),
            "Subtract" => XMath.Subtract(xValues, yValues),
            "Hadamard" => XMath.Hadamard(xValues, yValues),
            "Divide" => XMath.Divide(xValues, yValues),
            "Negate" => XMath.Negate(xValues),
            "DivideScalar" => XMath.Divide(xValues, s),
            _ => XMath.Multiply(xValues, s),
        };
        var z = Apply(name, x, y, double.CreateTruncating(s));
        Assert.Equal((2, 3, 4), (z.Rows, z.Columns, z.MatrixCount));
        AssertSameBits<T>(expected.AsSpan(), z.Value.Data, $"{name} {input} {typeof(T).Name}");
    }

    // 同じ値の葉を2本のテープに置き、テンソルの演算と、各行列の行列ノードでの同じ演算の勾配を比べる。
    private static void Gradients<T>(string name, string input) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var weights = Data<T>(2, 3, 4, 31);
        var tensorTape = new Tape();
        var (x, _) = Arrange<T>(tensorTape, input, 21);
        var (y, _) = Arrange<T>(tensorTape, "Leaf", 22);
        var s = tensorTape.Leaf(-1.375);
        tensorTape.Backward(Weighted(tensorTape, Apply(name, x, y, s), weights));

        var matrixTape = new Tape();
        var (u, _) = Arrange<T>(matrixTape, input, 21);
        var (v, _) = Arrange<T>(matrixTape, "Leaf", 22);
        var r = matrixTape.Leaf(-1.375);
        ScalarNode loss = 0;
        for (int k = 0; k < 4; k++)
        {
            var product = XMath.Hadamard(Apply(name, u.GetMatrix(k), v.GetMatrix(k), r), matrixTape.Constant(weights.AsTensorSpan().GetMatrix(k)));
            loss += XMath.Sum(XMath.ColumnSums(product));
        }

        matrixTape.Backward(loss);
        string context = $"{name} {input} {typeof(T).Name}";
        AssertSameBits<T>(Flatten(matrixTape.GetGradient(v)), Flatten(tensorTape.GetGradient(y)), $"{context} y");
        if (input != "Broadcast")
        {
            AssertSameBits<T>(Flatten(matrixTape.GetGradient(u)), Flatten(tensorTape.GetGradient(x)), $"{context} x");
            return;
        }

        // 並べた行列の勾配は、コピーしたテンソルを葉にしたときの勾配の行列方向の和（GetGradient はそれを並べたもの）。
        var materializedTape = new Tape();
        var (_, values) = Arrange<T>(materializedTape, input, 21);
        var leaf = materializedTape.Leaf(values);
        var (w, _) = Arrange<T>(materializedTape, "Leaf", 22);
        materializedTape.Backward(Weighted(materializedTape, Apply(name, leaf, w, materializedTape.Leaf(-1.375)), weights));
        var sum = XMath.SumMatrices(materializedTape.GetGradient(leaf));
        AssertSameBits<T>(Flatten(sum.AsMatrixSpan().Broadcast(4)), Flatten(tensorTape.GetGradient(x)), $"{context} x");
    }

    // 2 × 3 × 4 のテンソルノードと、その値。転置は 3 × 2 × 4 の転置、スライスは 2 × 3 × 6 の 2..6、ブロードキャストは 2 × 3 の行列を 4 回並べる。
    private static (TensorNode<T> Node, Tensor<T> Values) Arrange<T>(Tape tape, string input, int seed) where T : unmanaged, IFloatingPointIeee754<T>
    {
        switch (input)
        {
            case "Leaf":
                {
                    var data = Data<T>(2, 3, 4, seed);
                    return (tape.Leaf(data), data);
                }

            case "Transposed":
                {
                    var data = Data<T>(3, 2, 4, seed);
                    return (tape.Leaf(data).T, data.AsTensorSpan().T.ToTensor());
                }

            case "Slice":
                {
                    var data = Data<T>(2, 3, 6, seed);
                    return (tape.Leaf(data)[.., .., 2..6], data.AsTensorSpan()[.., .., 2..6].ToTensor());
                }

            default:
                {
                    var data = Data<T>(2, 3, 1, seed).AsTensorSpan().GetMatrix(0).ToMatrix();
                    return (tape.Leaf(data).Broadcast(4), data.AsMatrixSpan().Broadcast(4).ToTensor());
                }
        }
    }

    // 損失は Σ z ∘ w。
    private static ScalarNode Weighted<T>(Tape tape, TensorNode<T> z, Tensor<T> weights) where T : unmanaged, IFloatingPointIeee754<T>
        => XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(XMath.Hadamard(z, tape.Constant(weights)))));

    private static T[] Flatten<T>(ReadOnlyTensorSpan<T> values) where T : unmanaged, IFloatingPointIeee754<T> => values.ToTensor().AsSpan().ToArray();

    // 商の分母が 0 に近づかないよう、絶対値を [0.5, 2] に置き、符号は乱数で決める。
    private static Tensor<T> Data<T>(int rows, int columns, int count, int seed) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var random = new Random(seed);
        var result = new Tensor<T>(rows, columns, count);
        var span = result.AsSpan();
        for (int i = 0; i < span.Length; i++)
        {
            double magnitude = 0.5 + 1.5 * random.NextDouble();
            span[i] = T.CreateTruncating(random.Next(2) == 0 ? magnitude : -magnitude);
        }

        return result;
    }
}
