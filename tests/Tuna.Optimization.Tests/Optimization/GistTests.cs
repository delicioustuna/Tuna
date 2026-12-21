using Tuna.LinearAlgebra;
using Tuna.Optimization;
using Tuna.Optimization.Proximal;
using static Tuna.Tests.Optimization.GradientTestFunctions;

namespace Tuna.Tests.Optimization;

[Trait("Optimization", "Proximal")]
public class GistTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    public void GistMatchesFistaOnTheL1Problem(int memory)
    {
        const int m = 40, n = 60;
        const double lambda = 0.5;
        var (a, b) = FistaAdmmTests.SparseRegression(m, n, seed: 21);
        var f = new LeastSquaresObjective(a, b);
        var reference = new Fista(new FistaOptions { GradientTolerance = 1e-11, MaxIterations = 100000 }).Minimize(f, new L1Penalty(lambda), new double[n]);
        var result = new Gist(new GistOptions { GradientTolerance = 1e-10, NonmonotoneMemory = memory }).Minimize(f, new L1Penalty(lambda), new double[n]);
        Assert.Equal(MinimizationTermination.GradientTolerance, result.Termination);
        Assert.True(MaxAbsDifference(result.Point, reference.Point) < 1e-8, $"difference {MaxAbsDifference(result.Point, reference.Point)}");
        Assert.Equal(reference.Value, result.Value, 1e-10);
        Assert.Equal(f.Evaluate(result.Point) + new L1Penalty(lambda).Evaluate(result.Point), result.Value, 1e-12);
    }

    public static TheoryData<string, int> NonconvexPenalties => new()
    {
        { "Mcp", 1 }, { "Mcp", 5 }, { "Scad", 1 }, { "Scad", 5 }, { "CappedL1", 1 }, { "CappedL1", 5 },
    };

    [Theory]
    [MemberData(nameof(NonconvexPenalties))]
    public void GistReachesAStationaryPointAndRecoversTheSupport(string name, int memory)
    {
        // ½‖Ax − b‖² + Σ ρ(|xᵢ|)。停留点の条件は、非零の成分で ∂f/∂xᵢ + ρ'(|xᵢ|) sign(xᵢ) = 0、零の成分で |∂f/∂xᵢ| ≤ ρ'(0⁺) = λ
        const int m = 80, n = 120;
        const double lambda = 0.15;
        var (a, b, truth) = Regression(m, n, seed: 7);
        var f = new LeastSquaresObjective(a, b);
        var (h, derivative) = Penalty(name, lambda);
        var result = new Gist(new GistOptions { GradientTolerance = 1e-10, NonmonotoneMemory = memory }).Minimize(f, h, new double[n]);
        Assert.Equal(MinimizationTermination.GradientTolerance, result.Termination);
        Assert.Equal(f.Evaluate(result.Point) + h.Evaluate(result.Point), result.Value, 1e-12);

        var gradient = new double[n];
        f.Evaluate(result.Point, gradient);
        for (int i = 0; i < n; i++)
        {
            double x = result.Point[i];
            if (x == 0)
            {
                Assert.True(Math.Abs(gradient[i]) <= lambda + 1e-9, $"{name}: component {i}: {gradient[i]}");
            }
            else
            {
                Assert.Equal(0.0, gradient[i] + Math.Sign(x) * derivative(Math.Abs(x)), 1e-8);
            }

            // 真の非零成分（|β| ≥ 1）と零成分を取り違えない
            Assert.Equal(truth[i] != 0, x != 0);
        }

        // 非凸罰則は大きな係数を縮めないので、Lasso より真の係数に近い
        var lasso = new Fista(new FistaOptions { GradientTolerance = 1e-10, MaxIterations = 100000 }).Minimize(f, new L1Penalty(lambda), new double[n]);
        Assert.True(MaxAbsDifference(result.Point, truth) < MaxAbsDifference(lasso.Point, truth),
            $"{name}: {MaxAbsDifference(result.Point, truth)} vs lasso {MaxAbsDifference(lasso.Point, truth)}");
    }

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    public void TheReturnedPointIsStationaryAfterLongBarzilaiBorweinSteps(int memory)
    {
        // h = 0 では劣勾配の要素は ∇f(x⁺) そのもの。BB 法の長いステップの直後でも、返した点で勾配が許容誤差以下になっている
        var result = new Gist(new GistOptions { GradientTolerance = 1e-9, NonmonotoneMemory = memory }).Minimize(new Rosenbrock(), new ZeroFunction(), new double[6]);
        Assert.Equal(MinimizationTermination.GradientTolerance, result.Termination);
        var gradient = new double[6];
        new Rosenbrock().Evaluate(result.Point, gradient);
        double norm = gradient.Max(Math.Abs);
        Assert.True(norm <= 1e-9, $"gradient {norm}");
        Assert.Equal(norm, result.GradientNorm, 1e-11);
        Assert.True(MaxAbsDifference(result.Point, Enumerable.Repeat(1.0, 6).ToArray()) < 1e-8);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    public void GistStartsFromAnInfeasiblePoint(int memory)
    {
        // 初期点が非負象限の外（h(x₀) = +∞）でも、有限な値の点から履歴を始めて非負最小二乗の解に収束する
        const int m = 30, n = 12;
        var f = new LeastSquaresObjective(ProximalOperatorTests.RandomMatrix(m, n, 31), RandomVector(m, 32, scale: 3));
        var start = Enumerable.Repeat(-5.0, n).ToArray();
        var reference = new Fista(new FistaOptions { GradientTolerance = 1e-11 }).Minimize(f, new NonNegativeConstraint(), new double[n]);
        var result = new Gist(new GistOptions { GradientTolerance = 1e-10, NonmonotoneMemory = memory }).Minimize(f, new NonNegativeConstraint(), start);
        Assert.Equal(MinimizationTermination.GradientTolerance, result.Termination);
        Assert.True(double.IsFinite(result.Value));
        Assert.True(MaxAbsDifference(result.Point, reference.Point) < 1e-8, $"difference {MaxAbsDifference(result.Point, reference.Point)}");

        // 1 歩も進めずに終わったときは初期点と +∞ を返す
        var stopped = new Gist(new GistOptions { MaxEvaluations = 1 }).Minimize(f, new NonNegativeConstraint(), start);
        Assert.Equal(MinimizationTermination.MaxEvaluations, stopped.Termination);
        Assert.Equal(double.PositiveInfinity, stopped.Value);
        Assert.Equal(start, stopped.Point.ToArray());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    public void GistDoesNotStallWhenValuesDifferOnlyByRounding(int memory)
    {
        // 大きな定数を多数の項に分けて足した目的関数では、最適解の近くで値の差が丸め誤差に埋もれる（丸め誤差を考慮しない
        // Armijo 条件では直線探索が失敗する）。丸め誤差の許容と勾配の差による判定で、許容誤差まで収束する
        const int m = 2000, n = 20;
        var a = ProximalOperatorTests.RandomMatrix(m, n, 41);
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < m; i++)
            {
                a[i, j] *= Math.Pow(1e-2, (double)j / (n - 1));
            }
        }

        var f = new OffsetLeastSquares(a, RandomVector(m, 42), offset: 1e6);
        var result = new Gist(new GistOptions { GradientTolerance = 1e-9, NonmonotoneMemory = memory }).Minimize(f, new McpPenalty(2, 3), new double[n]);
        Assert.Equal(MinimizationTermination.GradientTolerance, result.Termination);
    }

    [Theory]
    [InlineData(1e3, 1e-14)]
    [InlineData(1e9, 1e-9)]
    public void GistDoesNotReportFalseConvergenceWhenStepsAreLostToRounding(double shift, double tolerance)
    {
        // 原点から遠い点では x − t∇f(x) が丸めで x に戻ることがある。劣勾配の要素は 0 にならず、返した点の実際の勾配と一致する
        var f = new ShiftedRosenbrock(shift);
        var result = new Gist(new GistOptions { GradientTolerance = tolerance }).Minimize(f, new ZeroFunction(), Enumerable.Repeat(shift, 6).ToArray());
        Assert.Equal(MinimizationTermination.LineSearchFailed, result.Termination);
        var gradient = new double[6];
        f.Evaluate(result.Point, gradient);
        double norm = gradient.Max(Math.Abs);
        Assert.True(norm > tolerance);
        Assert.Equal(norm, result.GradientNorm, 1e-6 * norm);
    }

    [Theory]
    [InlineData("L1", 1.0)]
    [InlineData("ElasticNet", 1.5)]
    [InlineData("Mcp", 2.0 / 3.0)]
    [InlineData("Scad", 1.0)]
    [InlineData("CappedL1", 1.0)]
    [InlineData("Opaque", double.NaN)]
    public void GistRechecksStationarityWhenTheShrinkageRoundsAway(string name, double residual)
    {
        // 第 1 成分の曲率 1e18 でステップ幅が約 1e-18 になり、第 2 成分の縮小 tρ'(1) が 1 の丸めに埋もれて x⁺ = v となる。
        // 組み込みの罰則では −∇f(x⁺) から劣微分までの距離 ρ'(1) を、それ以外では丸め誤差の許容量（約 1e-16/1e-18）を含めた値を返す
        IProximalOperator penalty = name switch
        {
            "L1" => new L1Penalty(1),
            "ElasticNet" => new ElasticNetPenalty(1, 0.5),
            "Mcp" => new McpPenalty(1, 3),
            "Scad" => new ScadPenalty(1, 3.7),
            "CappedL1" => new CappedL1Penalty(1, 2),
            _ => new Opaque(new CappedL1Penalty(1, 2)),
        };
        var result = new Gist().Minimize((x, g) =>
        {
            g[0] = 1e18 * x[0];
            g[1] = 0;
            return 5e17 * x[0] * x[0];
        }, penalty, [1, 1]);

        Assert.Equal(1.0, result.Point[1]);
        Assert.Equal(MinimizationTermination.LineSearchFailed, result.Termination);
        if (double.IsNaN(residual))
        {
            Assert.True(result.GradientNorm > 1, $"{result.GradientNorm}");
        }
        else
        {
            Assert.Equal(residual, result.GradientNorm, 1e-15);
        }
    }

    [Fact]
    public void GistConvergesWithAProximalOperatorOutsideTheLibrary()
    {
        // 閉形式の劣微分を持たない近接写像でも、通常のステップ幅では丸め誤差の許容量は小さく、組み込みの罰則と同じ点に収束する
        var (a, b, _) = Regression(40, 12, 5);
        var f = new LeastSquaresObjective(a, b);
        var builtIn = new Gist().Minimize(f, new McpPenalty(0.5, 3), new double[12]);
        var opaque = new Gist().Minimize(f, new Opaque(new McpPenalty(0.5, 3)), new double[12]);
        Assert.Equal(MinimizationTermination.GradientTolerance, opaque.Termination);
        for (int i = 0; i < 12; i++)
        {
            Assert.Equal(builtIn.Point[i], opaque.Point[i], 1e-6);
        }
    }

    [Fact]
    public void GistComputesTheBarzilaiBorweinStepWhenOtherComponentsOfTheGradientDifferenceAreHuge()
    {
        // f(x) = m·x₀(1 + x₁) + c·x₁²/2（m = 2¹⁰⁰⁰、c = 2⁻⁸⁰）を箱 [0, 1] × [−1, 1] で最小化する。x₀ は下限に留まり、
        // 1 回目の反復で x₁ が 0.5 から 0.5(1 − 2⁻¹⁰) へ進むと BB ステップ幅は 1/c = 2⁸⁰ になり、2 回目の反復で x₁ = 0 に達する。
        // 勾配の差を最大の成分 m·Δx₁ で正規化すると x₁ 方向の積 c·Δx₁² が 0 に丸められ、曲率が求められずにステップ幅が更新されない
        double m = Math.ScaleB(1.0, 1000), c = Math.ScaleB(1.0, -80);
        var result = new Gist(new GistOptions { InitialStep = Math.ScaleB(1.0, 70), MaxIterations = 2, GradientTolerance = 0 }).Minimize(
            (ReadOnlyVectorSpan<double> x, VectorSpan<double> g) =>
            {
                g[0] = m * (1 + x[1]);
                g[1] = m * x[0] + c * x[1];
                return m * x[0] * (1 + x[1]) + 0.5 * c * x[1] * x[1];
            },
            new BoxConstraint([0d, -1d], [1d, 1d]), [0, 0.5]);
        Assert.Equal(2, result.Iterations);
        Assert.Equal(0.0, result.Point[0]);
        Assert.Equal(0.0, result.Point[1]);
    }

    [Fact]
    public void GistComputesTheBarzilaiBorweinStepWhenTheCurvatureIsTheSmallestNormalNumber()
    {
        // f(x) = x₀²/2 + 3.5d·x₁（d = 2⁻⁵¹¹）。1 回目の変位 (−d, −1.75d) と勾配の差 (−d, 0) の内積は最小の正規化数 d² で、
        // BB ステップ幅は 4.0625d²/d² = 4.0625 になる。二乗和を内積でそのまま割ると途中でオーバーフローし、ステップ幅が上限まで伸びる
        double d = Math.ScaleB(1.0, -511);
        var result = new Gist(new GistOptions { InitialStep = 0.5, MaxIterations = 2, MaxEvaluations = 3, GradientTolerance = 0 }).Minimize(
            (ReadOnlyVectorSpan<double> x, VectorSpan<double> g) =>
            {
                g[0] = x[0];
                g[1] = 3.5 * d;
                return 0.5 * x[0] * x[0] + 3.5 * d * x[1];
            },
            new BoxConstraint([-1d, -1d], [1d, 1d]), [2 * d, 0]);
        Assert.Equal(MinimizationTermination.MaxIterations, result.Termination);
        Assert.Equal(2, result.Iterations);
        Assert.Equal(-3.0625 * d, result.Point[0]);
        Assert.Equal(-15.96875 * d, result.Point[1]);
    }

    [Theory]
    [InlineData(1L)]
    [InlineData(2L)]
    [InlineData(3L)]
    [InlineData(7L)]
    public void GistNeverExceedsTheEvaluationBudget(long budget)
    {
        int calls = 0;
        var result = new Gist(new GistOptions { MaxEvaluations = budget, GradientTolerance = 0 }).Minimize(
            (ReadOnlyVectorSpan<double> x, VectorSpan<double> g) =>
            {
                calls++;
                g[0] = Math.Sinh(x[0] - 2);
                return Math.Cosh(x[0] - 2);
            },
            new ScadPenalty(0.1, 3.7), [1.0]);
        Assert.True(calls <= budget, $"budget={budget}, calls={calls}");
        Assert.Equal(calls, result.Evaluations);
        Assert.Equal(MinimizationTermination.MaxEvaluations, result.Termination);
    }

    [Fact]
    public void GistStopsAndReportsWhy()
    {
        var f = new LeastSquaresObjective(ProximalOperatorTests.RandomMatrix(10, 5, 1), RandomVector(10, 2));
        var limited = new Gist(new GistOptions { GradientTolerance = 0, MaxIterations = 3 }).Minimize(f, new McpPenalty(0.1, 3), new double[5]);
        Assert.Equal(MinimizationTermination.MaxIterations, limited.Termination);
        Assert.Equal(3, limited.Iterations);
        Assert.False(limited.Converged);

        var nonFinite = new Gist().Minimize((x, g) => double.NaN, new ZeroFunction(), [1.0]);
        Assert.Equal(MinimizationTermination.NonFiniteValue, nonFinite.Termination);
        Assert.Equal(0, nonFinite.Iterations);
        Assert.True(double.IsNaN(nonFinite.GradientNorm));

        // 原点以外で値が有限でない関数では、試行点を棄却し続けて直線探索が失敗する
        var failed = new Gist(new GistOptions { MinStep = 1e-6 }).Minimize(
            (x, g) =>
            {
                g[0] = 1;
                return x[0] == 1 ? 0 : double.PositiveInfinity;
            },
            new ZeroFunction(), [1.0]);
        Assert.Equal(MinimizationTermination.LineSearchFailed, failed.Termination);
        Assert.Equal(1.0, failed.Point[0]);

        // 初期のステップ幅を与えても同じ解に収束する
        var given = new Gist(new GistOptions { InitialStep = 10 }).Minimize(f, new ScadPenalty(0.1, 3.7), new double[5]);
        var estimated = new Gist().Minimize(f, new ScadPenalty(0.1, 3.7), new double[5]);
        Assert.True(given.Converged && estimated.Converged);
        Assert.True(MaxAbsDifference(given.Point, estimated.Point) < 1e-5);

        using var canceled = new CancellationTokenSource();
        canceled.Cancel();
        Assert.Throws<OperationCanceledException>(() => new Gist().Minimize(f, new McpPenalty(0.1, 3), new double[5], canceled.Token));
    }

    [Fact]
    public void GistValidatesArguments()
    {
        var f = new LeastSquaresObjective(ProximalOperatorTests.RandomMatrix(10, 5, 1), RandomVector(10, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { GradientTolerance = -1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { GradientTolerance = double.NaN }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { MaxIterations = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { MaxEvaluations = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { InitialStep = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { MinStep = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { MinStep = 2, MaxStep = 1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { MaxStep = double.PositiveInfinity }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { BacktrackingFactor = 1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { SufficientDecrease = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { SufficientDecrease = 1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Gist(new GistOptions { NonmonotoneMemory = 0 }));
        Assert.Throws<ArgumentException>(() => new Gist().Minimize(f, new McpPenalty(0.1, 3), Array.Empty<double>()));
        Assert.Throws<ArgumentException>(() => new Gist().Minimize(f, new McpPenalty(0.1, 3), [double.NaN, 0, 0, 0, 0]));
        Assert.Throws<ArgumentNullException>(() => new Gist().Minimize(f, (IProximalOperator)null!, new double[5]));
        Assert.Throws<ArgumentNullException>(() => new Gist().Minimize(null!, new ZeroFunction(), new double[5]));
    }

    // ---------- 補助 ----------

    private static (IProximalOperator Operator, Func<double, double> Derivative) Penalty(string name, double lambda) => name switch
    {
        "Mcp" => (new McpPenalty(lambda, 3), z => Math.Max(lambda - z / 3, 0)),
        "Scad" => (new ScadPenalty(lambda, 3.7), z => z <= lambda ? lambda : Math.Max(3.7 * lambda - z, 0) / 2.7),
        "CappedL1" => (new CappedL1Penalty(lambda, 0.5), z => z < 0.5 ? lambda : 0),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    // 真の係数が 10 個だけ非零（絶対値 1〜3）で、小さな雑音を含む回帰の問題
    private static (Matrix<double> A, Vector<double> B, double[] Truth) Regression(int m, int n, int seed)
    {
        var a = ProximalOperatorTests.RandomMatrix(m, n, seed);
        var random = new Random(seed + 1);
        var truth = new double[n];
        for (int k = 0; k < 10; k++)
        {
            truth[k * (n / 10) + random.Next(n / 10)] = (random.Next(2) == 0 ? 1 : -1) * (1 + 2 * random.NextDouble());
        }

        var b = new Vector<double>(m);
        for (int i = 0; i < m; i++)
        {
            double sum = 0.01 * (2 * random.NextDouble() - 1);
            for (int j = 0; j < n; j++)
            {
                sum += a[i, j] * truth[j];
            }

            b[i] = sum;
        }

        return (a, b, truth);
    }

    // 拡張 Rosenbrock 関数を全成分 shift だけ平行移動したもの（最小点は全成分 shift + 1）
    // ライブラリ外の近接写像として扱わせるためのラッパー
    private sealed class Opaque(IProximalOperator inner) : IProximalOperator
    {
        public bool IsConvex => inner.IsConvex;

        public void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination) => inner.Apply(v, step, destination);

        public double Evaluate(ReadOnlyVectorSpan<double> x) => inner.Evaluate(x);
    }

    private sealed class ShiftedRosenbrock(double shift) : IDifferentiableObjectiveFunction
    {
        public double Evaluate(ReadOnlyVectorSpan<double> x, VectorSpan<double> gradient)
        {
            var shifted = new double[x.Length];
            for (int i = 0; i < x.Length; i++)
            {
                shifted[i] = x[i] - shift;
            }

            return new Rosenbrock().Evaluate(shifted, gradient);
        }
    }

    // Σᵢ [c + ½(aᵢᵀx − bᵢ)²]。値は大きな定数を含むが、勾配は ½‖Ax − b‖² と同じ
    private sealed class OffsetLeastSquares(Matrix<double> a, Vector<double> b, double offset) : IDifferentiableObjectiveFunction
    {
        public double Evaluate(ReadOnlyVectorSpan<double> x, VectorSpan<double> gradient)
        {
            for (int j = 0; j < x.Length; j++)
            {
                gradient[j] = 0;
            }

            double value = 0;
            for (int i = 0; i < a.Rows; i++)
            {
                double r = -b[i];
                for (int j = 0; j < x.Length; j++)
                {
                    r += a[i, j] * x[j];
                }

                value += offset + 0.5 * r * r;
                for (int j = 0; j < x.Length; j++)
                {
                    gradient[j] += r * a[i, j];
                }
            }

            return value;
        }
    }
}
