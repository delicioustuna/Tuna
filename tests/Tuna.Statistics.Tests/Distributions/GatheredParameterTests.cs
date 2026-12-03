using Tuna.Differentiation;
using Tuna.LinearAlgebra;
using Tuna.Statistics.Distributions;

namespace Tuna.Tests.Statistics;

/// <summary>
/// 階層モデルの群ごとの効果を <c>XMath.Gather</c> で観測ごとのパラメータへ展開して一括 API に渡した結果が、
/// 単一点の API を観測ごとに呼んで合算した値と勾配に一致すること。
/// </summary>
public class GatheredParameterTests
{
    [Fact]
    public void GatheredGroupEffectsMatchScalarLogDensities()
    {
        double[] effects = [-0.8, 0.3, 1.7, 0.05];
        int[] groups = [2, 0, 0, 3, 1, 2, 2, 3, 0, 1, 2];
        var observations = new Vector<double>([1.2, -0.5, -1.1, 0.4, 0.2, 2.3, 1.5, -0.3, -0.9, 0.6, 1.9]);
        const double scale = 0.7;

        var tape = new Tape();
        var theta = tape.Leaf(new Vector<double>(effects));
        var sigma = tape.Leaf(scale);
        var batch = NormalDistribution.LogPdf(XMath.Gather(theta, groups), sigma, observations);
        tape.Backward(batch);
        double value = batch.Value;
        double[] thetaGradient = tape.GetGradient(theta).ToArray();
        double sigmaGradient = tape.GetGradient(sigma);

        tape.Reset();
        var scalarTheta = Enumerable.Range(0, effects.Length).Select(j => tape.Leaf(effects[j])).ToArray();
        var scalarSigma = tape.Leaf(scale);
        ScalarNode sum = 0;
        for (int i = 0; i < groups.Length; i++)
        {
            sum += NormalDistribution.LogPdf(scalarTheta[groups[i]], scalarSigma, observations[i]);
        }

        tape.Backward(sum);
        Close(sum.Value, value);
        Close(tape.GetGradient(scalarSigma), sigmaGradient);
        for (int j = 0; j < effects.Length; j++)
        {
            Close(tape.GetGradient(scalarTheta[j]), thetaGradient[j]);
        }
    }

    private static void Close(double expected, double actual) =>
        Assert.True(Math.Abs(actual - expected) <= 1e-14 * Math.Max(1, Math.Abs(expected)), $"expected {expected:R}, actual {actual:R}");
}
