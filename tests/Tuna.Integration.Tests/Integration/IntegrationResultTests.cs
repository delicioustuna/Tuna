using System.Globalization;
using Tuna.Integration;
using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Tests.Integration;

/// <summary>積分の結果型（IntegrationResult・QuasiMonteCarloResult）の既定値と等価比較</summary>
public class IntegrationResultTests
{
    private static readonly QuasiMonteCarloOptions SmallQmc = new() { Replicates = 4, InitialPoints = 64, MaxEvaluations = 4 * 64 };

    [Fact]
    public void DefaultResultsHaveNotTerminatedAndHaveNotConverged()
    {
        Assert.Equal(0, (int)IntegrationTermination.None);

        var deterministic = default(IntegrationResult);
        Assert.Equal(IntegrationTermination.None, deterministic.Termination);
        Assert.False(deterministic.Converged);

        var quasi = default(QuasiMonteCarloResult);
        Assert.Equal(IntegrationTermination.None, quasi.Termination);
        Assert.False(quasi.Converged);
    }

    [Fact]
    public void ZeroWidthIntegralConvergesAndDiffersFromTheDefault()
    {
        // 零幅の積分も評価回数は 0 だが、Tolerance で収束するので既定値とは区別できる
        var empty = Quadrature.Integrate(_ => throw new InvalidOperationException(), 1.0, 1.0);
        Assert.Equal(0, empty.Evaluations);
        Assert.True(empty.Converged);
        Assert.True(empty != default);
        Assert.False(empty.Equals(default(IntegrationResult)));
    }

    [Fact]
    public void IntegrationResultsCompareEveryProperty()
    {
        var a = Quadrature.Integrate(Math.Exp, 0, 1);
        var b = Quadrature.Integrate(Math.Exp, 0, 1);
        Assert.True(a == b);
        Assert.False(a != b);
        Assert.True(a.Equals((object)b));
        Assert.Equal(a.GetHashCode(), b.GetHashCode());

        var c = Quadrature.Integrate(Math.Exp, 0, 2);
        Assert.True(a != c);
        Assert.False(a.Equals((object?)null));
        Assert.False(a.Equals((object)c.Value));

        // NaN を含む結果どうしも double.Equals で比べるので等しい
        var nan = Quadrature.Integrate(_ => double.NaN, 0, 1);
        var nanAgain = Quadrature.Integrate(_ => double.NaN, 0, 1);
        Assert.Equal(IntegrationTermination.NonFiniteValue, nan.Termination);
        Assert.True(nan == nanAgain);
        Assert.Equal(nan.GetHashCode(), nanAgain.GetHashCode());
    }

    [Fact]
    public void QuasiMonteCarloResultsCompareEveryProperty()
    {
        static double F(ReadOnlyVectorSpan<double> x) => x[0] * x[1];
        var a = QuasiMonteCarlo.Integrate(F, 2, new Philox4x32Random(1), SmallQmc);
        var b = QuasiMonteCarlo.Integrate(F, 2, new Philox4x32Random(1), SmallQmc);
        Assert.True(a == b);
        Assert.False(a != b);
        Assert.True(a.Equals((object)b));
        Assert.Equal(a.GetHashCode(), b.GetHashCode());

        var c = QuasiMonteCarlo.Integrate(F, 2, new Philox4x32Random(2), SmallQmc);
        Assert.True(a != c);
        Assert.False(a.Equals((object?)null));

        var nan = QuasiMonteCarlo.Integrate(_ => double.NaN, 2, new Philox4x32Random(1), SmallQmc);
        var nanAgain = QuasiMonteCarlo.Integrate(_ => double.NaN, 2, new Philox4x32Random(1), SmallQmc);
        Assert.Equal(IntegrationTermination.NonFiniteValue, nan.Termination);
        Assert.True(nan == nanAgain);
        Assert.Equal(nan.GetHashCode(), nanAgain.GetHashCode());
    }

    [Fact]
    public void ToStringListsThePropertiesWithTheInvariantCulture()
    {
        var r = Quadrature.Integrate(x => x, 0, 1);
        var previous = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");
            string expected = string.Create(CultureInfo.InvariantCulture,
                $"IntegrationResult {{ Value = {r.Value}, ErrorEstimate = {r.ErrorEstimate}, Evaluations = {r.Evaluations}, Termination = Tolerance }}");
            Assert.Equal(expected, r.ToString());
            Assert.Equal(
                "QuasiMonteCarloResult { Value = 0, StandardError = 0, Replicates = 0, PointsPerReplicate = 0, Evaluations = 0, Termination = None }",
                default(QuasiMonteCarloResult).ToString());
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }
}
