using Tuna.LinearAlgebra;
using Tuna.Optimization;
using static Tuna.Tests.Optimization.GradientTestFunctions;

namespace Tuna.Tests.Optimization;

[Trait("Optimization", "Gradient")]
public class GradientHelperTests
{
    // ---------- 差分 ----------

    [Fact]
    public void CentralDifferencesMatchTheAnalyticGradient()
    {
        var f = new Rosenbrock();
        var numeric = new FiniteDifferenceGradient(f, 5);
        double[] x = [-1.2, 1.0, 0.3, 2.5, -40.0];
        var expected = new double[5];
        var actual = new double[5];
        double value = numeric.Evaluate(x, actual);
        Assert.Equal(f.Evaluate(x, expected), value);
        for (int i = 0; i < 5; i++)
        {
            Assert.True(Math.Abs(actual[i] - expected[i]) <= 1e-8 * Math.Max(1, Math.Abs(expected[i])), $"component {i}");
        }

        Assert.Equal(11, numeric.FunctionEvaluations);   // 2n + 1
        Assert.Equal(value, numeric.Evaluate(x));
        Assert.Equal(12, numeric.FunctionEvaluations);
    }

    [Fact]
    public void DelegateAndInterfaceGiveTheSameDifferences()
    {
        var f = new Rosenbrock();
        double[] x = [0.5, -0.5, 1.5];
        var a = new double[3];
        var b = new double[3];
        new FiniteDifferenceGradient(f, 3).Evaluate(x, a);
        new FiniteDifferenceGradient(p => f.Evaluate(p), 3).Evaluate(x, b);
        Assert.Equal(a, b);
    }

    [Fact]
    public void DifferencesStayInsideTheBounds()
    {
        // 範囲の外では NaN を返す関数（√x と √(1 − y) を含む）でも、境界の上と近くで勾配が求まる
        double Function(ReadOnlyVectorSpan<double> p)
        {
            if (p[0] < 0 || p[1] > 1 || p[2] < 2 || p[2] > 2 + 1e-9)
            {
                return double.NaN;
            }

            return Math.Sqrt(p[0] + 1) + Math.Sqrt(2 - p[1]) + p[2] * p[2];
        }

        var numeric = new FiniteDifferenceGradient(Function, 4, [0.0, double.NegativeInfinity, 2.0, 3.0], [double.PositiveInfinity, 1.0, 2 + 1e-9, 3.0]);
        var gradient = new double[4];
        foreach (double[] x in new[] { new[] { 0.0, 1.0, 2.0, 3.0 }, new[] { 1e-9, 1 - 1e-9, 2 + 1e-9, 3.0 } })
        {
            numeric.Evaluate(x, gradient);
            Assert.Equal(0.5 / Math.Sqrt(x[0] + 1), gradient[0], 1e-7);    // 片側差分
            Assert.Equal(-0.5 / Math.Sqrt(2 - x[1]), gradient[1], 1e-7);
            Assert.Equal(4.0, gradient[2], 1e-5);                            // 幅 1e-9 の割線
            Assert.Equal(0.0, gradient[3]);                                  // 固定された変数
        }
    }

    [Theory]
    [InlineData(-1.0, 0.0)]
    [InlineData(2.0, 0.0)]
    [InlineData(double.NaN, 0.0)]
    [InlineData(0.5, double.PositiveInfinity)]
    [InlineData(0.5, double.NaN)]
    public void InvalidEvaluationPointsAreNotPassedToTheObjective(double x0, double x1)
    {
        int calls = 0;
        double Function(ReadOnlyVectorSpan<double> p)
        {
            calls++;
            return p[0] + p[1];
        }

        double[] x = [x0, x1];
        foreach (var numeric in new[]
        {
            new FiniteDifferenceGradient(Function, 2, [0.0, double.NegativeInfinity], [1.0, double.PositiveInfinity]),
            new FiniteDifferenceGradient(new Counted(Function), 2, [0.0, double.NegativeInfinity], [1.0, double.PositiveInfinity]),
        })
        {
            double[] gradient = [42.0, -42.0];
            Assert.True(double.IsNaN(numeric.Evaluate(x)));
            Assert.True(double.IsNaN(numeric.Evaluate(x, gradient)));
            Assert.Equal([42.0, -42.0], gradient);
            Assert.Equal(0, numeric.FunctionEvaluations);
        }

        Assert.Equal(0, calls);

        // 範囲制約がなくても、有限でない点では呼び出さない
        if (!double.IsFinite(x0) || !double.IsFinite(x1))
        {
            var unbounded = new FiniteDifferenceGradient(Function, 2);
            double[] gradient = [42.0, -42.0];
            Assert.True(double.IsNaN(unbounded.Evaluate(x)));
            Assert.True(double.IsNaN(unbounded.Evaluate(x, gradient)));
            Assert.Equal([42.0, -42.0], gradient);
            Assert.Equal(0, unbounded.FunctionEvaluations);
            Assert.Equal(0, calls);
        }
    }

    [Theory]
    [InlineData(double.MaxValue, false)]
    [InlineData(double.MaxValue, true)]
    [InlineData(-double.MaxValue, false)]
    [InlineData(-double.MaxValue, true)]
    [InlineData(double.MaxValue / 2, false)]
    public void HugeEvaluationPointsUseTheFiniteSide(double x0, bool infiniteBounds)
    {
        // 差分の評価点がオーバーフローしないよう、有限に取れる側だけで実際の刻みから傾きを求める
        double Function(ReadOnlyVectorSpan<double> p)
        {
            Assert.True(double.IsFinite(p[0]), $"evaluated at {p[0]}");
            return p[0] / 4;
        }

        var numeric = infiniteBounds
            ? new FiniteDifferenceGradient(Function, 1, [double.NegativeInfinity], [double.PositiveInfinity])
            : new FiniteDifferenceGradient(Function, 1);
        var gradient = new double[1];
        Assert.Equal(x0 / 4, numeric.Evaluate(new[] { x0 }, gradient));
        Assert.Equal(0.25, gradient[0]);
        Assert.Equal(x0 == double.MaxValue / 2 ? 3 : 2, numeric.FunctionEvaluations);
    }

    [Fact]
    public void FunctionEvaluationsCountEveryCallToTheObjective()
    {
        // 固定された変数は 0 回、幅 1e-9 の割線と中心差分は 2 回、片側差分は 1 回
        var numeric = new FiniteDifferenceGradient(p => p[0] + p[1] + p[2] + p[3], 4,
            [3.0, 2.0, 0.0, double.NegativeInfinity], [3.0, 2 + 1e-9, double.PositiveInfinity, double.PositiveInfinity]);
        var gradient = new double[4];
        numeric.Evaluate(new[] { 3.0, 2.0, 0.0, 0.0 }, gradient);
        Assert.Equal(1 + 0 + 2 + 1 + 2, numeric.FunctionEvaluations);
        Assert.Equal(0.0, gradient[0]);
        Assert.Equal(1.0, gradient[1], 1e-6);
        Assert.Equal(1.0, gradient[2], 1e-7);
        Assert.Equal(1.0, gradient[3], 1e-9);

        // 例外をスローした呼び出しも数え、次の評価は元の点から始める
        int calls = 0;
        var throwing = new FiniteDifferenceGradient(
            p =>
            {
                if (++calls == 3)
                {
                    throw new InvalidOperationException();
                }

                return p[0] * p[0] + p[1];
            },
            2);
        double[] x = [1.0, 2.0];
        var pair = new double[2];
        Assert.Throws<InvalidOperationException>(() => throwing.Evaluate(x, pair));
        Assert.Equal(3, throwing.FunctionEvaluations);
        Assert.Equal(3.0, throwing.Evaluate(x, pair));
        Assert.Equal(8, throwing.FunctionEvaluations);
        Assert.Equal(2.0, pair[0], 1e-9);
        Assert.Equal(1.0, pair[1], 1e-9);
    }

    [Fact]
    public void FiniteDifferenceRejectsInvalidArguments()
    {
        Assert.Throws<ArgumentNullException>(() => new FiniteDifferenceGradient((Func<ReadOnlyVectorSpan<double>, double>)null!, 2));
        Assert.Throws<ArgumentNullException>(() => new FiniteDifferenceGradient((IObjectiveFunction)null!, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => new FiniteDifferenceGradient(_ => 0, 0));
        Assert.Throws<ArgumentException>(() => new FiniteDifferenceGradient(_ => 0, 2, [0.0], []));
        Assert.Throws<ArgumentException>(() => new FiniteDifferenceGradient(_ => 0, 1, [1.0], [0.0]));
        var numeric = new FiniteDifferenceGradient(_ => 0, 2);
        Assert.Throws<ArgumentException>(() => numeric.Evaluate(new double[3]));
        Assert.Throws<ArgumentException>(() => numeric.Evaluate(new double[2], new double[1]));
    }

    // ---------- 勾配の検査 ----------

    [Fact]
    public void GradientCheckSeparatesCorrectAndWrongGradients()
    {
        double[] x = [-1.2, 1.0, 0.8];
        Assert.True(GradientCheck.MaximumError(new Rosenbrock(), x) < 1e-8);

        // 1成分だけ符号を誤った勾配
        var f = new Rosenbrock();
        double wrong = GradientCheck.MaximumError(
            (p, g) =>
            {
                double value = f.Evaluate(p, g);
                g[1] = -g[1];
                return value;
            },
            x);
        Assert.True(wrong > 1e-2, $"error {wrong}");
        Assert.Throws<ArgumentException>(() => GradientCheck.MaximumError(new Rosenbrock(), []));
    }

    [Fact]
    public void GradientCheckOfADelegateAllocatesLinearlyInTheDimension()
    {
        // 値だけの評価ごとに勾配の作業配列を確保すると、n = 2048 で約 67 MB になる
        static double HalfSquares(ReadOnlyVectorSpan<double> p, VectorSpan<double> g)
        {
            double sum = 0;
            for (int i = 0; i < p.Length; i++)
            {
                sum += 0.5 * p[i] * p[i];
                g[i] = p[i];
            }

            return sum;
        }

        Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> objective = HalfSquares;
        Assert.True(GradientCheck.MaximumError(objective, [1.0, -2.0]) < 1e-8);
        const int n = 2048;
        var x = new double[n];
        for (int i = 0; i < n; i++)
        {
            x[i] = Math.Sin(i);
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        double error = GradientCheck.MaximumError(objective, x);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.True(error < 1e-8, $"error {error}");
        Assert.True(allocated < 8L * sizeof(double) * n, $"allocated {allocated} bytes");
    }

    private sealed class Counted(Func<ReadOnlyVectorSpan<double>, double> function) : IObjectiveFunction
    {
        public double Evaluate(ReadOnlyVectorSpan<double> x) => function(x);
    }
}
