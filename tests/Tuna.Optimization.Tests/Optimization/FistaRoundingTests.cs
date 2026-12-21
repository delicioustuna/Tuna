using Tuna.LinearAlgebra;
using Tuna.Optimization;
using Tuna.Optimization.Proximal;

namespace Tuna.Tests.Optimization;

/// <summary>
/// Fista の丸め誤差による偽収束・有限精度での停滞と、値・変位の二乗和のオーバーフロー。
/// </summary>
[Trait("Optimization", "Proximal")]
public class FistaRoundingTests
{
    [Theory]
    [InlineData("Quadratic", 1e6, MinimizationTermination.GradientTolerance)]
    [InlineData("Quadratic", 1e9, MinimizationTermination.LineSearchFailed)]
    [InlineData("Quadratic", 1e12, MinimizationTermination.LineSearchFailed)]
    [InlineData("Rosenbrock", 1e6, MinimizationTermination.LineSearchFailed)]
    [InlineData("Rosenbrock", 1e9, MinimizationTermination.LineSearchFailed)]
    public void FistaDoesNotReportFalseConvergenceWhenStepsAreLostToRounding(string name, double shift, MinimizationTermination expected)
    {
        // 原点から遠い点では y − t∇f(y) が丸めで y に戻る。勾配写像は 0 にならず、返した点の実際の勾配と一致する。
        // 許容誤差 1e-6 まで下げられるなら収束し、下げられないまま点が動かなくなったら LineSearchFailed で止まる
        Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> f = name == "Quadratic" ? TranslatedQuadratic(shift) : ShiftedRosenbrock(shift);
        int n = name == "Quadratic" ? 3 : 6;
        var result = new Fista(new FistaOptions { MaxIterations = 100000 }).Minimize(f, new ZeroFunction(), Enumerable.Repeat(shift, n).ToArray());
        Assert.Equal(expected, result.Termination);
        var gradient = new double[n];
        f(result.Point, gradient);
        double norm = gradient.Max(Math.Abs);
        Assert.Equal(norm, result.GradientNorm, 1e-12 * norm);
        Assert.Equal(expected == MinimizationTermination.GradientTolerance, norm <= 1e-6);
    }

    [Theory]
    [InlineData("L1", 1.0)]
    [InlineData("ElasticNet", 1.5)]
    [InlineData("Opaque", double.NaN)]
    public void FistaRechecksStationarityWhenTheShrinkageRoundsAway(string name, double residual)
    {
        // 第 1 成分の曲率 1e18 でステップ幅が約 1e-18 になり、第 2 成分の縮小 tρ'(1) が 1 の丸めに埋もれて x⁺ = v となる。
        // 組み込みの罰則では −∇f(y) から劣微分までの距離 ρ'(1) を、それ以外では丸め誤差の許容量（約 1e-16/1e-18）を含めた値を返す
        IProximalOperator penalty = name switch
        {
            "L1" => new L1Penalty(1),
            "ElasticNet" => new ElasticNetPenalty(1, 0.5),
            _ => new Opaque(new L1Penalty(1)),
        };
        var result = new Fista().Minimize((x, g) =>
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
    public void FistaRejectsAnIncreaseWhenTheSumOfValuesOverflows()
    {
        // f(x) = C + x²/2（C = 1.7e308）では |f(y)| + |f(x⁺)| がオーバーフローする。ステップ幅 2.2 と 1.1 は 1/L = 1 より長く
        // 二次上界の条件を満たさないので棄却し、0.55 で値が減る点 0.45·10¹⁵⁰ を採用する
        const double c = 1.7e308;
        var fista = new Fista(new FistaOptions { InitialStep = 2.2, MaxIterations = 1 });
        var result = fista.Minimize((x, g) =>
        {
            g[0] = x[0];
            return c + 0.5 * x[0] * x[0];
        }, new ZeroFunction(), [1e150]);

        Assert.Equal(1, result.Iterations);
        Assert.Equal(0.55, fista.LastStep, 1e-15);
        Assert.Equal(0.45e150, result.Point[0], 1e135);
        Assert.True(result.Value < c + 0.5e300, $"F = {result.Value:R}");
    }

    [Fact]
    public void FistaRejectsAnIncreaseWhenTheSquaredDisplacementOverflows()
    {
        // f(x) = 10⁻³⁰⁰·x²/2（L = 10⁻³⁰⁰）で x = 10¹⁵⁵ から長さ 2.2·10³⁰⁰ のステップを試すと ‖x⁺ − y‖² ≈ 4.8·10³¹⁰ がオーバーフローする。
        // 二次上界の項を ∞ にせずに比べ、値が増えるステップを棄却する
        var fista = new Fista(new FistaOptions { InitialStep = 2.2e300, MaxIterations = 1 });
        var result = fista.Minimize((x, g) =>
        {
            g[0] = 1e-300 * x[0];
            return 0.5e-300 * x[0] * x[0];
        }, new ZeroFunction(), [1e155]);

        Assert.Equal(1, result.Iterations);
        Assert.Equal(0.55e300, fista.LastStep, 1e285);
        Assert.Equal(0.45e155, result.Point[0], 1e141);
        Assert.True(result.Value < 0.5e10, $"F = {result.Value:R}");
    }

    [Fact]
    public void FistaAcceptsAValidStepWhenTheNormalizedInnerProductWouldOverflow()
    {
        // f(x) = L·x²/2（L = 1.5·2¹⁰²³）で、非正規化数のステップ幅 t = 2⁻¹⁰²⁴ は tL = 0.75 < 1 なので二次上界の条件を満たし、x = 1 から 0.25 へ進む。
        // 変位 −0.75 だけを 2 のべき乗で正規化すると ∇f(y) との積 L·(−1.5) がオーバーフローするが、元の内積 −1.125·2¹⁰²³ は有限
        double lipschitz = Math.ScaleB(1.5, 1023);
        double step = Math.ScaleB(1.0, -1024);
        var fista = new Fista(new FistaOptions { InitialStep = step, MaxIterations = 1 });
        var result = fista.Minimize((x, g) =>
        {
            g[0] = lipschitz * x[0];
            return 0.5 * lipschitz * x[0] * x[0];
        }, new ZeroFunction(), [1.0]);

        Assert.Equal(1, result.Iterations);
        Assert.Equal(step, fista.LastStep);
        Assert.Equal(0.25, result.Point[0]);
    }

    [Fact]
    public void FistaRejectsAnInvalidStepWhenOtherComponentsOfTheGradientAreHuge()
    {
        // f(x) = m·x₀ + 1.25·x₁²（m = 2¹⁰⁰⁰）を箱 [0, 1] × [−1, 1] で最小化する。x₀ は下限に留まるので変位は x₁ だけで、
        // 曲率 2.5 の方向では t = 1 と 0.5 が二次上界の条件を満たさず、t = 0.25 で x₁ = a から 0.375a へ進む。
        // 勾配全体を最大の成分 m で正規化すると x₁ 方向の内積 2.5a·Δx₁ が 0 に丸められ、条件を満たさない t = 1 を受理してしまう
        double m = Math.ScaleB(1.0, 1000);
        double a = Math.ScaleB(1.0, -100);
        double Objective(double x0, double x1) => m * x0 + 1.25 * x1 * x1;
        var fista = new Fista(new FistaOptions { InitialStep = 1, MaxIterations = 1, GradientTolerance = 0 });
        var result = fista.Minimize((x, g) =>
        {
            g[0] = m;
            g[1] = 2.5 * x[1];
            return Objective(x[0], x[1]);
        }, new BoxConstraint([0d, -1d], [1d, 1d]), [0, a]);

        Assert.Equal(0.25, fista.LastStep);
        Assert.Equal(0.0, result.Point[0]);
        Assert.Equal(0.375 * a, result.Point[1]);
        Assert.True(Objective(result.Point[0], result.Point[1]) < Objective(0, a));
    }

    // ½Σλᵢ(xᵢ − cᵢ)²。中心は表現できる点の間にあり、曲率の大きい成分では最も近い点でも勾配が残る
    private static Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> TranslatedQuadratic(double shift)
    {
        double[] curvature = [1, 100, 1e4];
        double[] center = [shift + 0.3, shift - 0.7, shift + 0.123456789];
        return (x, g) =>
        {
            double value = 0;
            for (int i = 0; i < x.Length; i++)
            {
                double d = x[i] - center[i];
                g[i] = curvature[i] * d;
                value += 0.5 * curvature[i] * d * d;
            }

            return value;
        };
    }

    private static Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> ShiftedRosenbrock(double shift) => (x, g) =>
    {
        double value = 0;
        for (int i = 0; i < x.Length; i++)
        {
            g[i] = 0;
        }

        for (int i = 0; i + 1 < x.Length; i++)
        {
            double a = x[i] - shift, b = x[i + 1] - shift;
            double t1 = b - a * a, t2 = 1 - a;
            value += 100 * t1 * t1 + t2 * t2;
            g[i] += -400 * a * t1 - 2 * t2;
            g[i + 1] += 200 * t1;
        }

        return value;
    };

    // 組み込みの型であることを隠し、閉形式の劣微分を使わせない
    private sealed class Opaque(IProximalOperator inner) : IProximalOperator
    {
        public bool IsConvex => inner.IsConvex;

        public void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination) => inner.Apply(v, step, destination);

        public double Evaluate(ReadOnlyVectorSpan<double> x) => inner.Evaluate(x);
    }
}
