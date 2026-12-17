using Tuna.Differentiation;
using Tuna.LinearAlgebra;
using Xunit;

namespace Tuna.Tests.Differentiation;

/// <summary>
/// 分散・標準偏差の勾配の回帰テスト。ベクトル・列ごと・行ごとの縮約で、丸めた平均・極端に大きな有限入力・極小の偏差・
/// 大きな随伴・微小な随伴でも解析解に一致する。
/// </summary>
public class DispersionGradientRegressionTests
{
    public enum Axis { Vector, Column, Row }

    [Theory]
    [InlineData(Axis.Vector)]
    [InlineData(Axis.Column)]
    [InlineData(Axis.Row)]
    public void ConstantInputHasZeroSubgradient(Axis axis)
    {
        var (value, gradient) = Evaluate(axis, [0.1, 0.1, 0.1], variance: false);
        Assert.Equal(0.0, value);
        Assert.All(gradient, g => Assert.Equal(0.0, g));
    }

    [Theory]
    [InlineData(Axis.Vector, false)]
    [InlineData(Axis.Column, false)]
    [InlineData(Axis.Row, false)]
    [InlineData(Axis.Vector, true)]
    [InlineData(Axis.Column, true)]
    [InlineData(Axis.Row, true)]
    public void CommonOffsetPreservesGradient(Axis axis, bool variance)
    {
        var (value, gradient) = Evaluate(axis, [1e16, 1e16 + 2], variance);
        Assert.Equal(1.0, value);
        double expected = variance ? 1.0 : 0.5;
        Assert.Equal(-expected, gradient[0], 14);
        Assert.Equal(expected, gradient[1], 14);
    }

    [Theory]
    [InlineData(Axis.Vector)]
    [InlineData(Axis.Column)]
    [InlineData(Axis.Row)]
    public void StandardDeviationGradientIsInvariantUnderPositiveScaling(Axis axis)
    {
        const double m = double.MaxValue;
        var (value, gradient) = Evaluate(axis, [m, -m, -m], variance: false);
        Assert.True(double.IsFinite(value));
        double expected = Math.Sqrt(2.0) / 3.0;
        Assert.Equal(expected, gradient[0], 14);
        Assert.Equal(-expected / 2, gradient[1], 14);
        Assert.Equal(-expected / 2, gradient[2], 14);
    }

    [Theory]
    [InlineData(Axis.Vector)]
    [InlineData(Axis.Column)]
    [InlineData(Axis.Row)]
    public void VarianceWithLargeAdjointKeepsRepresentableGradient(Axis axis)
    {
        const double g = double.MaxValue;
        var (value, gradient) = Evaluate(axis, [-0.25, 0.25], variance: true, scale: g);
        Assert.Equal(g / 16, value);
        Assert.Equal(-g / 4, gradient[0]);
        Assert.Equal(g / 4, gradient[1]);
    }

    [Theory]
    [InlineData(Axis.Vector)]
    [InlineData(Axis.Column)]
    [InlineData(Axis.Row)]
    public void VarianceWithTinyAdjointKeepsRepresentableGradient(Axis axis)
    {
        double a = Math.ScaleB(1.0, 500);
        var (value, gradient) = Evaluate(axis, [-a, a], variance: true, scale: double.Epsilon);
        Assert.Equal(Math.ScaleB(1.0, -74), value);
        double expected = Math.ScaleB(1.0, -574);
        Assert.Equal(-expected, gradient[0]);
        Assert.Equal(expected, gradient[1]);
    }

    [Theory]
    [InlineData(Axis.Vector)]
    [InlineData(Axis.Column)]
    [InlineData(Axis.Row)]
    public void StandardDeviationWithTinySpreadKeepsGradient(Axis axis)
    {
        double a = Math.ScaleB(1.0, -1022);
        var (_, gradient) = Evaluate(axis, [a, a + 3 * double.Epsilon], variance: false);
        Assert.Equal(-0.5, gradient[0], 14);
        Assert.Equal(0.5, gradient[1], 14);
    }

    private static (double Value, double[] Gradient) Evaluate(Axis axis, double[] data, bool variance, double scale = 1)
    {
        var tape = new Tape();
        var matrix = new Matrix<double>(data.Length, 1);
        data.AsSpan().CopyTo(matrix.AsSpan());
        var x = tape.Leaf(matrix);
        ScalarNode result = axis switch
        {
            Axis.Vector => variance ? XMath.Variance(x.Column(0), 0) : XMath.StandardDeviation(x.Column(0), 0),
            Axis.Column => variance ? XMath.ColumnVariances(x, 0)[0] : XMath.ColumnStandardDeviations(x, 0)[0],
            _ => variance ? XMath.RowVariances(x.T, 0)[0] : XMath.RowStandardDeviations(x.T, 0)[0],
        };
        var loss = scale * result;
        tape.Backward(loss);
        return (loss.Value, tape.GetGradient(x).Column(0).ToArray());
    }
}
