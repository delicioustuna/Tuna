using System.Numerics;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;
using static Tuna.Tests.Differentiation.ElementwiseOperations;

namespace Tuna.Tests.Differentiation;

/// <summary>
/// ノルム・1 ノルム・分散・標準偏差の配列ノードの微分できない点と数値の端、および行列全体の総和・平均・2乗和。
/// ユークリッドノルムの勾配は原点で 0、無限大が 1 つならその符号、2 つ以上か NaN を含めば NaN で、ノルムがオーバーフロー・非正規化数になる
/// 有限の入力でもスケールを正規化して単位ベクトルを返す。1 ノルムの ±0 での勾配は +1。標準偏差はすべての要素が等しいと勾配 0、
/// 要素数が補正以下なら値も勾配も NaN。行列全体の縮約は論理的な列優先の並びに XMath の縮約を使ったものと同じビット。
/// </summary>
public class NormAndDispersionTests
{
    private static readonly double Inf = double.PositiveInfinity;
    private static readonly double NaN = double.NaN;

    // ユークリッドノルムの勾配の境界。値は double で書き、float では同じ倍率で丸めたものを使う。
    private static readonly (double[] X, double[] Expected)[] NormBoundaries =
    [
        ([0, -0.0, 0], [0, 0, 0]),
        ([3, 4], [0.6, 0.8]),
        ([Inf, 1, -2], [1, 0, 0]),
        ([3, -Inf, 0], [0, -1, 0]),
        ([Inf, -Inf, 1], [NaN, NaN, NaN]),
        ([NaN, 1], [NaN, NaN]),
        ([NaN, Inf], [NaN, NaN]),
    ];

    [Fact]
    public void NormGradientsFollowTheBoundaryRules()
    {
        foreach (var (x, expected) in NormBoundaries)
        {
            NormGradients<double>(x, expected, 1e-15);
            NormGradients<float>(x, expected, 1e-7);
        }
    }

    [Fact]
    public void NormGradientsAreUnitVectorsWhenTheNormOverflowsOrIsSubnormal()
    {
        // ‖x‖₂ が ∞ に丸まる最大値付近と、非正規化数になる最小値付近。勾配は 3:4 と 1:−1 の単位ベクトル。
        Extremes<double>(1e-15);
        Extremes<float>(1e-7);

        static void Extremes<T>(double tolerance) where T : unmanaged, IFloatingPointIeee754<T>, IMinMaxValue<T>
        {
            double max = double.CreateTruncating(T.MaxValue), tiny = double.CreateTruncating(T.Epsilon);
            NormGradients<T>([0.75 * max, max], [0.6, 0.8], tolerance);
            NormGradients<T>([max, -max], [Math.Sqrt(0.5), -Math.Sqrt(0.5)], tolerance);
            NormGradients<T>([3 * tiny, -4 * tiny], [0.6, -0.8], tolerance);
            NormGradients<T>([tiny, tiny], [Math.Sqrt(0.5), Math.Sqrt(0.5)], tolerance);
        }
    }

    [Fact]
    public void Norm1GradientsAreTheSignsWithPlusOneAtZero()
    {
        double[] x = [0, -0.0, 2, -3, Inf, -Inf, NaN, 5e-324];
        double[] expected = [1, 1, 1, -1, 1, -1, NaN, 1];
        Gradients<double>(x, expected, t => XMath.Norm1(t), 0, "Norm1 double");
        Gradients<float>(x, expected, t => XMath.Norm1(t), 0, "Norm1 float");
    }

    [Fact]
    public void DispersionGradientsAtTheBoundaries()
    {
        foreach (int correction in new[] { 0, 1 })
        {
            // すべての要素が等しい: 分散・標準偏差は 0、勾配はどちらも 0（標準偏差はノルム最小の劣勾配）。
            double[] equal = [2.5, 2.5, 2.5];
            Gradients<double>(equal, [0, 0, 0], t => XMath.Variance(t, correction), 0, $"Variance equal {correction}");
            Gradients<double>(equal, [0, 0, 0], t => XMath.StandardDeviation(t, correction), 0, $"StandardDeviation equal {correction}");
            Gradients<float>(equal, [0, 0, 0], t => XMath.StandardDeviation(t, correction), 0, $"StandardDeviation equal {correction}");
        }

        // 要素数が補正以下: 値と勾配は NaN。
        Gradients<double>([1.5], [NaN], t => XMath.Variance(t, 1), 0, "Variance n = 1");
        Gradients<double>([1.5], [NaN], t => XMath.StandardDeviation(t, 1), 0, "StandardDeviation n = 1");
        Gradients<float>([1.5, 2], [NaN, NaN], t => XMath.StandardDeviation(t, 2), 0, "StandardDeviation n = 2");

        // 偏差のノルムがオーバーフローしても、標準偏差の勾配は (x − 平均) / (n σ) = ±1/2。
        double max = double.MaxValue;
        Gradients<double>([max, -max], [0.5, -0.5], t => XMath.StandardDeviation(t, 0), 1e-15, "StandardDeviation overflow");
        Gradients<float>([float.MaxValue, -float.MaxValue], [0.5, -0.5], t => XMath.StandardDeviation(t, 0), 1e-7, "StandardDeviation overflow");

        // 丸めた平均が要素と一致しなくても、すべて等しい要素の勾配は 0、共通の定数を加えても勾配は変わらない（偏差の平均を引いて補正する）。
        Gradients<float>([0.1, 0.1, 0.1], [0, 0, 0], t => XMath.StandardDeviation(t, 0), 0, "StandardDeviation float equal");
        Gradients<float>([0.1, 0.1, 0.1], [0, 0, 0], t => XMath.Variance(t, 0), 0, "Variance float equal");
        Gradients<float>([16777216, 16777218], [-0.5, 0.5], t => XMath.StandardDeviation(t, 0), 1e-7, "StandardDeviation float offset");
        Gradients<float>([16777216, 16777218], [-1, 1], t => XMath.Variance(t, 0), 0, "Variance float offset");

        // 2 倍するとオーバーフローする入力は 2 のべき乗でスケーリングして偏差を求める。標準偏差の勾配は (2, −1, −1) / (3√2)、
        // 分散の勾配は 2g(x − 平均) / n で、小さな随伴なら表現できる。
        double m = double.MaxValue, tiny = Math.ScaleB(1.0, -1000);
        double third = Math.Sqrt(2.0) / 3;
        Gradients<double>([m, -m, -m], [third, -third / 2, -third / 2], t => XMath.StandardDeviation(t, 0), 1e-15, "StandardDeviation huge");
        Gradients<float>([float.MaxValue, -float.MaxValue, -float.MaxValue], [third, -third / 2, -third / 2], t => XMath.StandardDeviation(t, 0), 1e-6,
            "StandardDeviation float huge");
        double scaled = Math.ScaleB(m, -1000);
        Gradients<double>([m, -m, -m], [8 * scaled / 9, -4 * scaled / 9, -4 * scaled / 9], t => tiny * XMath.Variance(t, 0), 1e-15, "Variance huge");

        // 大きな随伴は 2 倍する前に自由度で割る。補正 1 では係数 2g が表せなくても、勾配 ±g/2 は表せる。
        Gradients<double>([-0.25, 0.25], [-m / 2, m / 2], t => m * XMath.Variance(t, 1), 0, "Variance large adjoint");

        // 微小な随伴は 2 のべき乗で正規化してから自由度で割るため、g / (n − correction) が 0 に丸められても勾配 ±g·a は表せる。
        double floatA = Math.ScaleB(1.0, 60);
        Gradients<float>([-floatA, floatA], [-Math.ScaleB(1.0, -89), Math.ScaleB(1.0, -89)], t => float.Epsilon * XMath.Variance(t, 0), 0,
            "Variance float tiny adjoint");

        // 偏差が非正規化数になる極小の入力は 2 のべき乗で拡大してから中心化する。2 要素の母標準偏差の勾配は ±1/2、
        // 母分散の勾配は x − 平均 = ±1.5ε（float に丸めると偶数側の ±2ε）。
        double floatMin = Math.ScaleB(1.0, -126), floatEpsilon = float.Epsilon;
        Gradients<float>([floatMin, floatMin + 3 * floatEpsilon], [-0.5, 0.5], t => XMath.StandardDeviation(t, 0), 1e-7, "StandardDeviation float tiny");
        Gradients<float>([floatMin, floatMin + 3 * floatEpsilon], [-1.5 * floatEpsilon, 1.5 * floatEpsilon], t => XMath.Variance(t, 0), 0,
            "Variance float tiny");
    }

    [Fact]
    public void ColumnAndRowReductionsFollowTheVectorBoundaries()
    {
        // 列ごと・行ごとの縮約の 1 本に境界の入力を置き、ほかの列・行は有限の乱数にする。その列・行の勾配はベクトルの縮約と同じ。
        foreach (var (x, _) in NormBoundaries)
        {
            Lines(x, XMath.Norm, XMath.ColumnNorms, XMath.RowNorms, "Norm");
        }

        Lines([2.5, 2.5, 2.5], v => XMath.StandardDeviation(v, 1), m => XMath.ColumnStandardDeviations(m, 1), m => XMath.RowStandardDeviations(m, 1), "equal");
        Lines([2.5, -1, 4], v => XMath.Variance(v, 0), m => XMath.ColumnVariances(m, 0), m => XMath.RowVariances(m, 0), "variance");
        Lines([1.5], v => XMath.Variance(v, 1), m => XMath.ColumnVariances(m, 1), m => XMath.RowVariances(m, 1), "n = 1");
        Lines([double.MaxValue, -double.MaxValue], v => XMath.StandardDeviation(v, 0), m => XMath.ColumnStandardDeviations(m, 0),
            m => XMath.RowStandardDeviations(m, 0), "overflow");
        Lines([3 * double.Epsilon, 4 * double.Epsilon], XMath.Norm, XMath.ColumnNorms, XMath.RowNorms, "subnormal");
        Lines([0.1, 0.1, 0.1], v => XMath.StandardDeviation(v, 0), m => XMath.ColumnStandardDeviations(m, 0), m => XMath.RowStandardDeviations(m, 0),
            "rounded mean");
        Lines([1e16, 1e16 + 2, 1e16 + 6], v => XMath.Variance(v, 0), m => XMath.ColumnVariances(m, 0), m => XMath.RowVariances(m, 0), "offset");
        double max = double.MaxValue;
        Lines([max, -max, -max], v => XMath.StandardDeviation(v, 0), m => XMath.ColumnStandardDeviations(m, 0), m => XMath.RowStandardDeviations(m, 0),
            "huge");
        Lines([max, -max, -max], v => Math.ScaleB(1.0, -1000) * XMath.Variance(v, 0), m => Math.ScaleB(1.0, -1000) * XMath.ColumnVariances(m, 0),
            m => Math.ScaleB(1.0, -1000) * XMath.RowVariances(m, 0), "huge variance");
        Lines([-0.25, 0.25], v => max * XMath.Variance(v, 1), m => max * XMath.ColumnVariances(m, 1), m => max * XMath.RowVariances(m, 1), "large adjoint");
        double tiny = Math.ScaleB(1.0, -1022);
        Lines([tiny, tiny + 3 * double.Epsilon, tiny + double.Epsilon], v => XMath.StandardDeviation(v, 1), m => XMath.ColumnStandardDeviations(m, 1),
            m => XMath.RowStandardDeviations(m, 1), "tiny spread");
        Lines([-Math.ScaleB(1.0, 500), Math.ScaleB(1.0, 500)], v => double.Epsilon * XMath.Variance(v, 1), m => double.Epsilon * XMath.ColumnVariances(m, 1),
            m => double.Epsilon * XMath.RowVariances(m, 1), "tiny adjoint");
    }

    [Fact]
    public void NormAndDispersionGradientsMatchCentralDifferences()
    {
        var random = new Random(91);
        var point = new LinearAlgebra.Vector<double>(9);
        for (int i = 0; i < point.Length; i++)
        {
            point[i] = 4 * random.NextDouble() - 2;
        }

        // 補正 0・2 の分散・標準偏差と、部分ベクトルのノルム。
        ArrayElementwiseGradientTests.AssertMatchesCentralDifferences(point, (tape, v) => XMath.Variance(v, 0) + 0.5 * XMath.StandardDeviation(v, 2)
            + XMath.Norm(v[1..7]) * XMath.Norm1(v[2..]) + XMath.StandardDeviation(v[3..], 0), 1e-7);

        var matrix = new Matrix<double>(4, 5);
        for (int i = 0; i < matrix.AsSpan().Length; i++)
        {
            matrix.AsSpan()[i] = 4 * random.NextDouble() - 2;
        }

        // 補正 0・2 の列・行ごとの分散・標準偏差を転置のビューに通す。
        ArrayActivationTests.AssertMatrixMatchesCentralDifferences(matrix, (tape, m) =>
        {
            var x = m.T;
            var w = tape.Constant(new LinearAlgebra.Vector<double>([0.5, -1, 2, 0.25, 1.5]));
            var u = tape.Constant(new LinearAlgebra.Vector<double>([1.0, -0.5, 0.75, 2]));
            return XMath.Dot(XMath.ColumnVariances(x, 0), u) + XMath.Dot(XMath.RowVariances(x, 2), w) + XMath.Dot(XMath.ColumnStandardDeviations(x, 2), u)
                + XMath.Dot(XMath.RowStandardDeviations(x, 0), w) + XMath.Sum(XMath.ColumnNorms(m) * XMath.Mean(m));
        }, 1e-7);
    }

    [Fact]
    public void NegativeCorrectionsThrowWithoutRecording()
    {
        var tape = new Tape();
        var v = tape.Leaf(new LinearAlgebra.Vector<double>([1.0, 2, 4]));
        var m = tape.Leaf(new Matrix<double>(2, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Variance(v, -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.StandardDeviation(v, -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.ColumnVariances(m, -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.RowVariances(m, -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.ColumnStandardDeviations(m, -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.RowStandardDeviations(m, -1));
        var loss = XMath.Variance(v, 1);
        tape.Backward(loss);
        DifferentiationAssert.Close(7.0 / 3, loss.Value, 1e-15, 0, "value");
        double[] expected = [-4.0 / 3, -1.0 / 3, 5.0 / 3];
        for (int i = 0; i < expected.Length; i++)
        {
            DifferentiationAssert.Close(expected[i], tape.GetGradient(v)[i], 1e-15, 0, $"gradient[{i}]");
        }
    }

    [Fact]
    public void MatrixReductionsMatchTheFlattenedVectorBitForBit()
    {
        foreach (string name in new[] { "Sum", "Mean", "SumOfSquares" })
        {
            MatrixReductions<double>(name);
            MatrixReductions<float>(name);
        }
    }

    [Fact]
    public void MatrixReductionGradientsMatchCentralDifferences()
    {
        var random = new Random(92);
        var matrix = new Matrix<double>(4, 5);
        for (int i = 0; i < matrix.AsSpan().Length; i++)
        {
            matrix.AsSpan()[i] = 4 * random.NextDouble() - 2;
        }

        ArrayActivationTests.AssertMatrixMatchesCentralDifferences(matrix, (tape, m) =>
            XMath.Sum(m[1.., 1..4].T) * XMath.Mean(m) + XMath.SumOfSquares(m.T) + XMath.Mean(XMath.Exp(m[..2, ..])), 1e-7);
    }

    [Fact]
    public void SteadyStateRecordingDoesNotAllocate()
    {
        var model = new AllocationModel();
        var tape = new Tape();
        for (int i = 0; i < 3; i++)
        {
            model.Run(tape);
        }

        GC.Collect(0, GCCollectionMode.Forced, blocking: true);
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 5; i++)
        {
            model.Run(tape);
        }

        Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - before);
    }

    private static void NormGradients<T>(double[] x, double[] expected, double tolerance) where T : unmanaged, IFloatingPointIeee754<T>
        => Gradients<T>(x, expected, t => XMath.Norm(t), tolerance, $"Norm {typeof(T).Name} [{string.Join(", ", x)}]");

    // 逆伝播の随伴は 1。勾配が厳密な値になる入力は tolerance を 0 にして同じ数（NaN 同士を含む）かを確かめる。
    private static void Gradients<T>(double[] x, double[] expected, Func<VectorNode<T>, ScalarNode> reduce, double tolerance, string context)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        var tape = new Tape();
        var v = tape.Leaf(new LinearAlgebra.Vector<double>(x).ConvertChecked<T>());
        tape.Backward(reduce(v));
        var gradient = tape.GetGradient(v);
        for (int i = 0; i < x.Length; i++)
        {
            double actual = double.CreateTruncating(gradient[i]);
            if (tolerance == 0 || double.IsNaN(expected[i]))
            {
                DifferentiationAssert.SameNumber(double.CreateTruncating(T.CreateTruncating(expected[i])), actual, $"{context}[{i}]");
            }
            else
            {
                DifferentiationAssert.Close(expected[i], actual, tolerance, tolerance, $"{context}[{i}]");
            }
        }
    }

    // 境界の入力を 3 列の行列の第 2 列（列ごと）と、その転置の第 2 行（行ごと）に置き、ベクトルの縮約と値・勾配を比べる。
    private static void Lines(double[] x, Func<VectorNode<double>, ScalarNode> vector, Func<MatrixNode<double>, VectorNode<double>> columns,
        Func<MatrixNode<double>, VectorNode<double>> rows, string context)
    {
        var tape = new Tape();
        var v = tape.Leaf(new LinearAlgebra.Vector<double>(x));
        var s = vector(v);
        tape.Backward(s);
        double value = s.Value;
        double[] expected = tape.GetGradient(v).ToArray();

        var random = new Random(x.Length);
        var data = new Matrix<double>(x.Length, 3);
        for (int i = 0; i < x.Length; i++)
        {
            data[i, 0] = 2 * random.NextDouble() - 1;
            data[i, 1] = x[i];
            data[i, 2] = 2 * random.NextDouble() - 1;
        }

        var weights = new LinearAlgebra.Vector<double>([0.5, 1, -0.25]);
        foreach (bool byColumns in new[] { true, false })
        {
            tape.Reset();
            var m = byColumns ? tape.Leaf(data) : tape.Leaf(data.AsMatrixSpan().T);
            var reduced = byColumns ? columns(m) : rows(m);
            tape.Backward(XMath.Dot(reduced, tape.Constant(weights)));
            DifferentiationAssert.SameNumber(value, reduced.Value[1], $"{context} value");
            var gradient = tape.GetGradient(m);
            for (int i = 0; i < x.Length; i++)
            {
                DifferentiationAssert.SameNumber(expected[i], byColumns ? gradient[i, 1] : gradient[1, i], $"{context} {(byColumns ? "column" : "row")}[{i}]");
            }
        }
    }

    // 行列全体の総和・平均・2乗和を、葉、部分行列の転置、定数、列・行のブロードキャストに通す。値は論理的な列優先の並びの縮約と同じビット。
    // 勾配は総和が g、平均が g / n（double で割ってから丸める）、2乗和が 2g·x で、2 回使うと寄与を足す。
    private static void MatrixReductions<T>(string name) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var random = new Random(93);
        var storage = new Matrix<T>(7, 6);
        for (int i = 0; i < storage.AsSpan().Length; i++)
        {
            storage.AsSpan()[i] = T.CreateTruncating(6 * random.NextDouble() - 3);
        }

        var vector = new LinearAlgebra.Vector<T>(storage.AsMatrixSpan().Column(2).ToArray());
        foreach (string arrangement in new[] { "Leaf", "View", "Constant", "Columns", "Rows" })
        {
            foreach (bool twice in new[] { false, true })
            {
                var tape = new Tape();
                var leaf = tape.Leaf(storage);
                var v = tape.Leaf(vector);
                var (x, values) = arrangement switch
                {
                    "Leaf" => (leaf, storage),
                    "View" => (leaf[1..6, 2..5].T, storage.AsMatrixSpan()[1..6, 2..5].T.ToMatrix()),
                    "Constant" => (tape.Constant(storage), storage),
                    "Columns" => (v.Broadcast(4), vector.AsVectorSpan().Broadcast(4).ToMatrix()),
                    _ => (v.BroadcastRows(3), vector.AsVectorSpan().BroadcastRows(3).ToMatrix()),
                };
                string context = $"{name} {typeof(T).Name} {arrangement} twice {twice}";
                ReadOnlyVectorSpan<T> flat = values.AsSpan();
                T expectedValue = name switch
                {
                    "Sum" => XMath.Sum(flat),
                    "Mean" => XMath.Mean(flat),
                    _ => XMath.SumOfSquares(flat),
                };
                var s = Reduce(name, x);
                AssertSameBits<double>([double.CreateTruncating(expectedValue)], [s.Value], context);
                Assert.Equal(arrangement != "Constant", s.RequiresGradient);
                if (arrangement == "Constant")
                {
                    continue;
                }

                tape.Backward(twice ? 0.3 * s + 0.3 * Reduce(name, x) : 0.3 * s);
                T g = T.CreateTruncating(0.3);
                var contribution = new Matrix<T>(values.Rows, values.Columns);
                for (int k = 0; k < flat.Length; k++)
                {
                    T c = name switch
                    {
                        "Sum" => g,
                        "Mean" => T.CreateTruncating(double.CreateTruncating(g) / flat.Length),
                        _ => (g + g) * flat[k],
                    };
                    contribution.AsSpan()[k] = twice ? c + c : c;
                }

                if (arrangement is "Leaf" or "View")
                {
                    AssertSameBits<T>(contribution.AsSpan(), tape.GetGradient(x).ToMatrix().AsSpan(), context);
                    continue;
                }

                var sums = new LinearAlgebra.Vector<T>(vector.Length);
                if (arrangement == "Columns")
                {
                    XMath.RowSums(contribution, sums);
                }
                else
                {
                    XMath.ColumnSums(contribution, sums);
                }

                AssertSameBits<T>(sums.AsSpan(), tape.GetGradient(v).ToArray(), $"{context} vector");
            }
        }

        static ScalarNode Reduce(string name, MatrixNode<T> x) => name switch
        {
            "Sum" => XMath.Sum(x),
            "Mean" => XMath.Mean(x),
            _ => XMath.SumOfSquares(x),
        };
    }

    // トラック 2-A で追加した演算をすべて通すモデル。行・列・対角成分（ビューとコピー）、要素、テンソルの要素演算、
    // 行列全体・列・行ごとの縮約、ノルム・分散・標準偏差と、ParameterSet<T> のフラットなベクトルとの往復を含める。
    private sealed class AllocationModel
    {
        private readonly Matrix<double> data = new(5, 4);
        private readonly Tensor<double> tensor = new(2, 3, 4);
        private readonly Parameter<double> weight = Parameter<double>.Matrix(4, 3);
        private readonly Parameter<double> bias = Parameter<double>.Vector(3);
        private readonly ParameterSet<double> parameters;
        private readonly double[] flat;

        public AllocationModel()
        {
            var random = new Random(94);
            Fill(data.AsSpan());
            Fill(tensor.AsSpan());
            Fill(weight.Value);
            Fill(bias.Value);

            parameters = new ParameterSet<double>(weight, bias);
            flat = new double[parameters.Length];

            void Fill(Span<double> span)
            {
                for (int i = 0; i < span.Length; i++)
                {
                    span[i] = 2 * random.NextDouble() - 1;
                }
            }
        }

        public void Run(Tape tape)
        {
            tape.Reset();
            parameters.ZeroGradients();
            var x = tape.Leaf(data);
            var w = tape.UseMatrix(weight);
            var b = tape.UseVector(bias);
            var t = tape.Leaf(tensor);
            var y = x * w + b.BroadcastRows(5);
            var z = (t + t.T.T) * 0.5 - XMath.Hadamard(t, t) / tape.Leaf(2.0);
            ScalarNode loss = XMath.Sum(y.Row(1)) + XMath.Dot(y.Column(2), x.Column(0)) + XMath.Norm(y.Diagonal()) + y[4, 2] + x.T.Row(3)[0]
                + XMath.Sum(XMath.ColumnSums(XMath.SumMatrices(-z))) + XMath.Mean(y) + XMath.SumOfSquares(y.T) + XMath.Sum(x[1.., ..])
                + XMath.Norm1(x.Column(1)) + XMath.Variance(y.Row(0), 1) + XMath.StandardDeviation(y.Column(1), 0)
                + XMath.Sum(XMath.ColumnNorms(y)) + XMath.Sum(XMath.RowNorms(x)) + XMath.Sum(XMath.ColumnVariances(x, 1))
                + XMath.Sum(XMath.RowVariances(y, 0)) + XMath.Sum(XMath.ColumnStandardDeviations(y, 1)) + XMath.Sum(XMath.RowStandardDeviations(x.T, 1));
            tape.Backward(loss);
            parameters.CopyGradientsTo(flat);
            parameters.CopyGradientsFrom(flat);
            parameters.CopyValuesTo(flat);
            parameters.CopyValuesFrom(flat);
        }
    }
}
