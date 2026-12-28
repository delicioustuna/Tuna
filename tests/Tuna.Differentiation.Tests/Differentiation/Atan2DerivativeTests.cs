using System.Numerics;
using Tuna.Differentiation;

namespace Tuna.Tests.Differentiation;

using Tuna.LinearAlgebra;

// atan2(y, x) の偏微分 ∂/∂y = x/(x² + y²)、∂/∂x = -y/(x² + y²) と、原点・無限大・NaN での扱い。
public class Atan2DerivativeTests
{
    [Theory]
    [InlineData(4e200, 3e200, 1.2e-201, -1.6e-201)]
    [InlineData(-4e-200, 3e-200, 1.2e199, 1.6e199)]
    [InlineData(1e-160, 1e-160, 5e159, -5e159)]
    [InlineData(double.MaxValue, -double.MaxValue, -0.5 / double.MaxValue, -0.5 / double.MaxValue)]
    [InlineData(double.Epsilon, -double.Epsilon, double.NegativeInfinity, double.NegativeInfinity)]
    [InlineData(2.0, 0.0, 0.0, -0.5)]
    [InlineData(0.0, 0.0, 0.0, 0.0)]
    [InlineData(double.PositiveInfinity, 2.0, 0.0, 0.0)]
    [InlineData(2.0, double.NegativeInfinity, 0.0, 0.0)]
    [InlineData(double.PositiveInfinity, double.NegativeInfinity, 0.0, 0.0)]
    [InlineData(double.NaN, 2.0, double.NaN, double.NaN)]
    [InlineData(double.PositiveInfinity, double.NaN, double.NaN, double.NaN)]
    [InlineData(0.0, double.NaN, double.NaN, double.NaN)]
    public void ScalarPartialsFollowTheBoundaryRules(double a, double b, double dy, double dx)
    {
        var tape = new Tape();
        var y = tape.Leaf(a);
        var x = tape.Leaf(b);
        var result = XMath.Atan2(y, x);
        DifferentiationAssert.SameNumber(XMath.Atan2(a, b), result.Value);

        tape.Backward(result);
        AssertPartial(dy, tape.GetGradient(y), 1e-15);
        AssertPartial(dx, tape.GetGradient(x), 1e-15);
    }

    [Fact]
    public void ScalarPartialsOnNegativeXAxisFollowContinuousBranch()
    {
        // 主値は y = +0 で +π、y = -0 で -π と不連続だが、どちらも局所的に連続につないだ勾配 (-1, 0) になる。
        foreach ((double a, double expectedValue) in new[] { (0.0, Math.PI), (-0.0, -Math.PI) })
        {
            var tape = new Tape();
            var y = tape.Leaf(a);
            var x = tape.Leaf(-1.0);
            var result = XMath.Atan2(y, x);
            DifferentiationAssert.SameNumber(expectedValue, result.Value);

            tape.Backward(result);
            AssertPartial(-1.0, tape.GetGradient(y), 1e-15);
            Assert.Equal(0.0, tape.GetGradient(x));
        }
    }

    [Theory]
    [InlineData(3, 4)]
    [InlineData(-1.25, 0.625)]
    [InlineData(0.5, -3)]
    [InlineData(-2, -0.5)]
    public void ScalarPartialsMatchFiniteDifferencesWithMixedOperands(double y, double x)
    {
        double dy = DifferentiationAssert.Gradient(a => XMath.Atan2(a, x), y);
        double dx = DifferentiationAssert.Gradient(b => XMath.Atan2(y, b), x);
        double expectedY = DifferentiationAssert.Richardson(a => Math.Atan2(a, x), y);
        double expectedX = DifferentiationAssert.Richardson(b => Math.Atan2(y, b), x);
        DifferentiationAssert.Close(expectedY, dy, 2e-10, 2e-10);
        DifferentiationAssert.Close(expectedX, dx, 2e-10, 2e-10);
    }

    [Fact]
    public void ArrayPartialsFollowTheBoundaryRulesInSimdAndScalarTails()
    {
        CheckArrayPartials<double>(700, 1e-15);
        CheckArrayPartials<float>(90, 2e-7);
    }

    private static void CheckArrayPartials<T>(int exponent, double tolerance)
        where T : unmanaged, IFloatingPointIeee754<T>, IMinMaxValue<T>
    {
        T three = T.CreateChecked(3), four = T.CreateChecked(4);
        double large = Math.ScaleB(1.0, -exponent) / 25, small = Math.ScaleB(1.0, exponent) / 25;
        var cases = new (T Y, T X, double Dy, double Dx)[]
        {
            (T.ScaleB(four, exponent), T.ScaleB(three, exponent), 3 * large, -4 * large),
            (T.ScaleB(-four, -exponent), T.ScaleB(three, -exponent), 3 * small, 4 * small),
            (four, -three, -0.12, -0.16),
            (T.NegativeZero, T.Zero, 0, 0),
            (T.PositiveInfinity, three, 0, 0),
            (four, T.NegativeInfinity, 0, 0),
            (T.NegativeInfinity, T.PositiveInfinity, 0, 0),
            (T.NaN, T.PositiveInfinity, double.NaN, double.NaN),
            (T.Zero, T.NaN, double.NaN, double.NaN),
        };
        const int length = 49;
        var a = Vector<T>.Generate(length, i => cases[i % cases.Length].Y);
        var b = Vector<T>.Generate(length, i => cases[i % cases.Length].X);
        var tape = new Tape();
        var y = tape.Leaf(a);
        var x = tape.Leaf(b);
        tape.Backward(XMath.Sum(XMath.Atan2(y, x)));
        var dy = tape.GetGradient(y);
        var dx = tape.GetGradient(x);
        var single = new Tape();
        for (int i = 0; i < length; i++)
        {
            var expected = cases[i % cases.Length];
            AssertPartial(expected.Dy, double.CreateChecked(dy[i]), tolerance);
            AssertPartial(expected.Dx, double.CreateChecked(dx[i]), tolerance);

            // 1 要素だけの入力（スカラーの端数の経路）と同じビットになる。
            single.Reset();
            var ys = single.Leaf(a[i..(i + 1)]);
            var xs = single.Leaf(b[i..(i + 1)]);
            single.Backward(XMath.Sum(XMath.Atan2(ys, xs)));
            Assert.Equal(dy[i], single.GetGradient(ys)[0]);
            Assert.Equal(dx[i], single.GetGradient(xs)[0]);
        }
    }

    [Fact]
    public void ScalarOnEitherSideWorksForVectorsAndMatrices()
    {
        CheckScalarOnEitherSide<float>();
        CheckScalarOnEitherSide<double>();
    }

    private static void CheckScalarOnEitherSide<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        T four = T.CreateChecked(4);
        var a = new Vector<T>([T.CreateChecked(3), -T.One]);
        var tape = new Tape();
        var v = tape.Leaf(a);
        var s = tape.Leaf(4.0);
        var withY = XMath.Atan2(s, v);
        var withX = XMath.Atan2(v.AsColumnMatrix(), s);
        Assert.Equal(XMath.Atan2(four, a).ToArray(), withY.Value.ToArray());

        // atan2(4, v) の ∂/∂v は -4/(v² + 16)、∂/∂s は v/(v² + 16)。atan2(v, 4) の ∂/∂v は 4/(v² + 16)、∂/∂s は -v/(v² + 16)。
        tape.Backward(XMath.Sum(withY) + 2 * XMath.Sum(XMath.ColumnSums(withX)));
        var grad = tape.GetGradient(v);
        DifferentiationAssert.Close(4.0 / 25, double.CreateChecked(grad[0]), 1e-6, 0);
        DifferentiationAssert.Close(4.0 / 17, double.CreateChecked(grad[1]), 1e-6, 0);
        DifferentiationAssert.Close(-3.0 / 25 + 1.0 / 17, tape.GetGradient(s), 1e-6, 0);
    }

    [Fact]
    public void ZeroAdjointsAndPartialsSuppressNonFiniteContributions()
    {
        var tape = new Tape();
        var y = tape.Leaf(new Vector<double>([double.NaN, 0, 4]));
        var x = tape.Leaf(new Vector<double>([1, 0, 3]));
        var weights = tape.Constant(new Vector<double>([0, double.PositiveInfinity, 2]));
        tape.Backward(XMath.Dot(XMath.Atan2(y, x), weights));
        Assert.Equal(new double[] { 0, 0, 0.24 }, tape.GetGradient(y).ToArray());
        Assert.Equal(new double[] { 0, 0, -0.32 }, tape.GetGradient(x).ToArray());
    }

    private static void AssertPartial(double expected, double actual, double tolerance)
    {
        if (expected == 0 || !double.IsFinite(expected))
        {
            DifferentiationAssert.SameNumber(expected, actual);
        }
        else
        {
            DifferentiationAssert.Close(expected, actual, tolerance, tolerance * Math.Abs(expected));
        }
    }
}
