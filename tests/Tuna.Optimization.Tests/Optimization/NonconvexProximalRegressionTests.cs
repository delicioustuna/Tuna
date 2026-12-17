using Tuna.Optimization;
using Tuna.Optimization.Proximal;
using Xunit;

namespace Tuna.Tests.Optimization;

[Trait("Optimization", "Proximal")]
public class NonconvexProximalRegressionTests
{
    [Fact]
    public void GistChecksStationarityWhenTheProximalShrinkageRoundsAway()
    {
        // 第 1 成分の曲率でステップ幅が約 1e-18 になる。第 2 成分は 0 < y < 2 なら偏微分が常に 1。
        var result = new Gist().Minimize((x, g) =>
        {
            g[0] = 1e18 * x[0];
            g[1] = 0;
            return 5e17 * x[0] * x[0];
        }, new CappedL1Penalty(1, 2), [1, 1]);

        Assert.True(double.IsFinite(result.Value));
        double y = result.Point[1];
        Assert.True(double.IsFinite(y));
        if (Math.Abs(y) is > 0 and < 2)
        {
            Assert.NotEqual(MinimizationTermination.GradientTolerance, result.Termination);
            Assert.True(result.GradientNorm >= 1 || double.IsNaN(result.GradientNorm));
        }
    }

    [Fact]
    public void SecondStepMustDecreaseAfterProjectionFromAnInfeasiblePoint()
    {
        // 初期点 -1 からの最初の試行点は 0。次のステップ幅 0.5 では目的値が 0 から 12 に増える。
        var solver = new Gist(new GistOptions { InitialStep = 0.5, MaxIterations = 2, NonmonotoneMemory = 5 });
        var result = solver.Minimize((x, g) =>
        {
            double z = Math.Max(0, x[0]);
            g[0] = 100 * z - 1;
            return 50 * z * z - x[0];
        }, new NonNegativeConstraint(), [-1.0]);

        Assert.Equal(2, result.Iterations);
        Assert.True(result.Value < 0, $"F = {result.Value}");
    }

    [Theory]
    [InlineData("Mcp", 3, 3)]
    [InlineData("Mcp", 12, 6)]
    [InlineData("Scad", 6, 6)]
    [InlineData("CappedL1", 18, 36)]
    [InlineData("Mcp", 2, 2)]
    [InlineData("CappedL1", 2, 2)]
    public void HardThresholdSelectsZeroExactlyThroughTheTie(string name, double step, double threshold)
    {
        IProximalOperator penalty = name switch
        {
            "Mcp" => new McpPenalty(1, step == 2 ? 2 : 3),
            "Scad" => new ScadPenalty(1, 5),
            "CappedL1" when step == 2 => new CappedL1Penalty(1, 1),
            "CappedL1" => new CappedL1Penalty(6, 6),
            _ => throw new ArgumentOutOfRangeException(nameof(name)),
        };

        // しきい値は厳密に表現可能な整数。平方根の積で期待値を計算すると丸め誤差を見逃す。
        double below = Math.BitDecrement(threshold), above = Math.BitIncrement(threshold);
        double[] v = [below, threshold, above, -below, -threshold, -above, 0, above, threshold];
        var actual = new double[v.Length];
        penalty.Apply(v, step, actual);
        Assert.Equal([0.0, 0.0, above, 0.0, 0.0, -above, 0.0, above, 0.0], actual);
    }

    [Fact]
    public void ScadAtTheUpperEndpointEqualsTheFiniteCap()
    {
        var penalty = new ScadPenalty(1, 1e200);
        Assert.Equal(5e199, penalty.Evaluate(new[] { 1e200 }), 1e185);
    }

    [Theory]
    [InlineData(0.0, 0.0)]
    [InlineData(0.5, 1e308)]
    public void CappedL1KeepsTheWeightedSumFinite(double lambda, double expected)
    {
        var penalty = new CappedL1Penalty(lambda, 1e308);
        Assert.Equal(expected, penalty.Evaluate(new[] { 1e308, 1e308 }));
    }

    [Fact]
    public void GistKeepsTheBarzilaiBorweinStepFiniteForLargeDisplacements()
    {
        // f(x) = x²/2 なので、変位がどれだけ大きくても BB ステップ幅は 1。
        var result = new Gist(new GistOptions { InitialStep = 1.8 }).Minimize((x, g) =>
        {
            g[0] = x[0];
            return 0.5 * x[0] * x[0];
        }, new McpPenalty(1, 3), [1.6e154]);

        Assert.True(double.IsFinite(result.Value));
        Assert.True(double.IsFinite(result.Point[0]));
    }

    [Fact]
    public void NonmonotoneMemoryAllowsAStepThatTheMonotoneSearchRejects()
    {
        // 1 歩目の目的値は 0.13012。2 歩目の BB ステップではこれを上回り、初期値 0.50032 を下回る。
        static double AfterTwoSteps(int memory)
        {
            var solver = new Gist(new GistOptions { InitialStep = 0.5, MaxIterations = 2, NonmonotoneMemory = memory });
            var result = solver.Minimize((x, g) =>
            {
                g[0] = x[0];
                g[1] = 10 * x[1];
                return 0.5 * (x[0] * x[0] + 10 * x[1] * x[1]);
            }, new ZeroFunction(), [1, 0.008]);
            Assert.Equal(2, result.Iterations);
            return result.Value;
        }

        Assert.True(AfterTwoSteps(1) < 0.13012);
        double value = AfterTwoSteps(5);
        Assert.True(value > 0.13012 && value < 0.50032, $"F = {value}");
    }

    [Fact]
    public void McpDoesNotExceedItsCapJustBelowTheEdge()
    {
        double gamma = double.Epsilon;
        var h = new McpPenalty(6, gamma);
        Assert.Equal(18 * gamma, h.Evaluate(new[] { 6 * gamma }));
        // ρ(5γ) = 17.5γ は最近接偶数丸めで 18γ になる。
        Assert.Equal(18 * gamma, h.Evaluate(new[] { 5 * gamma }));
    }

    [Fact]
    public void ArmijoRejectsAnEqualValueWhenTwiceTheStepOverflows()
    {
        double step = Math.ScaleB(1.0, 1023);
        double start = Math.ScaleB(1.0, 512);
        var solver = new Gist(new GistOptions
        {
            InitialStep = step,
            MaxStep = step,
            NonmonotoneMemory = 1,
            MaxIterations = 1,
            GradientTolerance = 0,
        });

        // f(x) = 2⁻¹⁰²³ x²。最初の試行点は -start、ステップ幅を半減すると 0 に到達する。
        var result = solver.Minimize((x, g) =>
        {
            g[0] = Math.ScaleB(x[0], -1022);
            return Math.ScaleB(x[0], -1023) * x[0];
        }, new ZeroFunction(), [start]);

        Assert.Equal(0.0, result.Point[0]);
        Assert.Equal(0.0, result.Value);
    }

    [Fact]
    public void MonotoneSearchRejectsAnIncreaseWhenTheSumOfValuesOverflows()
    {
        double start = 1.3e154;
        var solver = new Gist(new GistOptions { InitialStep = 2.2, NonmonotoneMemory = 1, MaxIterations = 1 });
        var result = solver.Minimize((x, g) =>
        {
            g[0] = x[0];
            return 0.5 * x[0] * x[0];
        }, new ZeroFunction(), [start]);
        Assert.Equal(1, result.Iterations);
        Assert.True(result.Value < 0.5 * start * start, $"F = {result.Value:R}");
    }

    [Fact]
    public void McpCapStaysPositiveForTheSmallestGamma()
    {
        var h = new McpPenalty(Math.ScaleB(1.0, 537), double.Epsilon);
        Assert.Equal(0.5, h.Evaluate(new[] { Math.ScaleB(1.0, -537) }));
        Assert.Equal(0.5, h.Evaluate(new[] { 1.0 }));
    }

    [Fact]
    public void ScadHandlesLargeCurvatureDenominator()
    {
        double a = Math.ScaleB(1.0, 1023);
        var h = new ScadPenalty(1, a);
        Assert.Equal(0.5 * a, h.Evaluate(new[] { a }));
    }

    [Fact]
    public void ScadHandlesLargeLinearTerm()
    {
        double lambda = Math.ScaleB(1.25, 511);
        var h = new ScadPenalty(lambda, 3);
        Assert.Equal(2 * lambda * lambda, h.Evaluate(new[] { 3 * lambda }));
    }
}
