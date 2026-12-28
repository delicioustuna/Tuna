using Tuna.Differentiation;
using Tuna.LinearAlgebra;
using Tuna.Statistics.Distributions;
using Tuna.Tests.ReferenceData;
using Xunit.Abstractions;

namespace Tuna.Tests.Statistics;

// Value は裾の対数。Scale は各項の絶対値の和（値では |Value|）に max(1, |小さい側の裾の対数|) を掛けた値。裾の値の対数の丸め誤差が、
// 大きい側の裾の値と微分の相対誤差になるため。t 分布では、中心付近で 1 に近い不完全ベータ関数の補数も小さい側の裾に含める。
internal readonly record struct TailShapeGradientCase(string Distribution, bool Upper, double[] Parameters, double X, double Value,
    double ValueScale, double[] Expected, double[] Scale);

public class TailShapeGradientReferenceTests(ITestOutputHelper output)
{
    public static TheoryData<string> Distributions => ["Beta", "StudentT", "F", "NegativeBinomial"];

    [Theory]
    [MemberData(nameof(Distributions))]
    public void ShapeGradientsOfTheLogTailsMatchMpmath(string distribution)
    {
        var tape = new Tape();
        var failures = new List<string>();
        double maxScaled = 0;
        int count = 0;
        foreach (var sample in TailShapeGradients.Cases.Where(c => c.Distribution == distribution))
        {
            tape.Reset();
            ScalarNode[] parameters = [.. sample.Parameters.Select(v => (ScalarNode)tape.Leaf(v))];
            var singleNode = Single(sample, parameters);
            double singleValue = singleNode.Value;
            tape.Backward(singleNode);
            double[] single = [.. sample.Expected.Select((_, i) => tape.GetGradient(parameters[i]))];

            // 一括合計・観測ごとの値・区間確率（台の端までの区間は裾と同じ）の API は、単一観測の API と同じ局所微分を使う。
            ScalarNode[] shared = [];
            foreach (var form in (BatchForm[])[BatchForm.Pointwise, BatchForm.IntervalSum, BatchForm.IntervalPointwise, BatchForm.Sum])
            {
                tape.Reset();
                shared = [.. sample.Parameters.Select(v => (ScalarNode)tape.Leaf(v))];
                if (Batch(sample, [.. shared.Select(static v => (ScalarSetNode<double>)v)], form) is not { } batch)
                {
                    continue;
                }

                Assert.Equal(singleValue, batch.Value);
                tape.Backward(batch);
                if (form != BatchForm.Sum)
                {
                    for (int i = 0; i < sample.Expected.Length; i++)
                    {
                        Assert.Equal(single[i], tape.GetGradient(shared[i]));
                    }
                }
            }

            count++;
            if (!(double.IsFinite(sample.Value)
                ? Accepts(sample.Value, singleValue, sample.ValueScale, ref maxScaled)
                : singleValue.Equals(sample.Value)))
            {
                failures.Add(FormattableString.Invariant(
                    $"{Name(sample)} value: expected {sample.Value:R}, actual {singleValue:R}, scale {sample.ValueScale:R}"));
            }

            for (int i = 0; i < sample.Expected.Length; i++)
            {
                Assert.Equal(single[i], tape.GetGradient(shared[i]));
                double expected = sample.Expected[i], actual = single[i];
                count++;
                bool accepted = double.IsFinite(expected)
                    ? Accepts(expected, actual, sample.Scale[i], ref maxScaled)
                    : actual.Equals(expected);
                if (!accepted)
                {
                    failures.Add(FormattableString.Invariant(
                        $"{Name(sample)} argument {i}: expected {expected:R}, actual {actual:R}, scale {sample.Scale[i]:R}"));
                }
            }
        }

        output.WriteLine(FormattableString.Invariant($"{distribution}: N={count}, max |error|/scale={maxScaled:E3}"));
        Assert.True(count > 0);
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    /// <summary>
    /// I_{1/2}(a, a) = 1/2 なので LogCdf(a, a, 1/2) の勾配は α が負、β が同じ大きさの正で、LogSf では入れ替わる。
    /// 連分数から求積への切り替え（形状 100）と a + b のオーバーフローをまたいで確かめる。a が大きいと α の勾配は -1/√(πa) に近づく。
    /// </summary>
    [Theory]
    [InlineData(0.5)]
    [InlineData(3.0)]
    [InlineData(99.5)]
    [InlineData(100.0)]
    [InlineData(100.5)]
    [InlineData(1e5)]
    [InlineData(1e100)]
    [InlineData(2e306)]
    [InlineData(1e308)]
    [InlineData(1.7e308)]
    public void SymmetricBetaCenterShapeGradientsHaveOppositeSigns(double shape)
    {
        var tape = new Tape();
        ScalarNode alpha = tape.Leaf(shape), beta = tape.Leaf(shape);
        tape.Backward(BetaDistribution.LogCdf(alpha, beta, 0.5));
        double da = tape.GetGradient(alpha), db = tape.GetGradient(beta);
        Assert.True(da < 0, $"{da:R}");
        Assert.Equal(-da, db, 1e-14 * db);
        if (shape >= 1e100)
        {
            Assert.Equal(-1, da * Math.Sqrt(Math.PI) * Math.Sqrt(shape), 1e-13);
        }

        tape.Reset();
        alpha = tape.Leaf(shape);
        beta = tape.Leaf(shape);
        tape.Backward(BetaDistribution.LogSf(alpha, beta, new Vector<double>([0.5, 0.5])));
        Assert.Equal(2 * db, tape.GetGradient(alpha), 1e-14 * db);
        Assert.Equal(2 * da, tape.GetGradient(beta), -1e-14 * da);
    }

    [Fact]
    public void BulkTailShapeGradientsDoNotAllocate()
    {
        const int length = 4096;
        var unit = Vector<double>.Generate(length, static i => (i + 0.5) / length);
        var real = Vector<double>.Generate(length, static i => (i - length / 2) / 128.0);
        var positive = Vector<double>.Generate(length, static i => i / 256.0);
        var counts = Vector<long>.Generate(length, static i => i % 64);

        long minimum = long.MaxValue;
        for (int round = 0; round < 5 && minimum > 0; round++)
        {
            var tape = new Tape();
            Evaluate(tape, 1);
            long before = GC.GetAllocatedBytesForCurrentThread();
            Evaluate(tape, length);
            minimum = Math.Min(minimum, GC.GetAllocatedBytesForCurrentThread() - before);
        }

        Assert.Equal(0, minimum);

        // 両形状が 100 以上は求積、それ以外は級数と連分数の経路を通る。
        void Evaluate(Tape tape, int count)
        {
            tape.Reset();
            ScalarNode small = tape.Leaf(0.7), large = tape.Leaf(250), nu = tape.Leaf(4.5), location = tape.Leaf(0.2),
                scale = tape.Leaf(1.3), d1 = tape.Leaf(3.5), d2 = tape.Leaf(7.25), r = tape.Leaf(2.4), p = tape.Leaf(0.35);
            var x = unit.AsSpan()[..count];
            var t = real.AsSpan()[..count];
            var f = positive.AsSpan()[..count];
            var k = counts.AsSpan()[..count];
            var value = BetaDistribution.LogCdf(small, large, x) + BetaDistribution.LogSf(large, large, x)
                + StudentTDistribution.LogCdf(nu, location, scale, t) + StudentTDistribution.LogSf(nu, location, scale, t)
                + FDistribution.LogCdf(d1, d2, f) + FDistribution.LogSf(d1, d2, f)
                + NegativeBinomialDistribution.LogCdf(r, p, k) + NegativeBinomialDistribution.LogSf(r, p, k);
            tape.Backward(value);
        }
    }

    private static string Name(TailShapeGradientCase sample) => FormattableString.Invariant(
        $"{(sample.Upper ? "LogSf" : "LogCdf")}([{string.Join(", ", sample.Parameters)}], {sample.X:R})");

    private static bool Accepts(double expected, double actual, double scale, ref double maxScaled)
    {
        double error = Math.Abs(actual - expected);
        if (error <= ReferencePrecision.SixteenEpsilon * Math.Abs(expected) || ReferencePrecision.UlpDistance(actual, expected) <= 4)
        {
            return true;
        }

        double scaled = error / scale;
        maxScaled = Math.Max(maxScaled, scaled);
        return scaled <= 64 * ReferencePrecision.Epsilon;
    }

    private static ScalarNode Single(TailShapeGradientCase sample, ScalarNode[] p) => (sample.Distribution, sample.Upper) switch
    {
        ("Beta", false) => BetaDistribution.LogCdf(p[0], p[1], sample.X),
        ("Beta", true) => BetaDistribution.LogSf(p[0], p[1], sample.X),
        ("StudentT", false) => StudentTDistribution.LogCdf(p[0], p[1], p[2], sample.X),
        ("StudentT", true) => StudentTDistribution.LogSf(p[0], p[1], p[2], sample.X),
        ("F", false) => FDistribution.LogCdf(p[0], p[1], sample.X),
        ("F", true) => FDistribution.LogSf(p[0], p[1], sample.X),
        ("NegativeBinomial", false) => NegativeBinomialDistribution.LogCdf(p[0], p[1], (long)sample.X),
        ("NegativeBinomial", true) => NegativeBinomialDistribution.LogSf(p[0], p[1], (long)sample.X),
        _ => throw new ArgumentOutOfRangeException(nameof(sample)),
    };

    private enum BatchForm
    {
        Sum,
        Pointwise,
        IntervalSum,
        IntervalPointwise,
    }

    // 観測 1 件の一括 API の目的関数。区間は台の端から X まで（LogCdf）または X から台の端まで（LogSf）で、
    // 負の二項分布と X が台の端の場合は null。
    private static ScalarNode? Batch(TailShapeGradientCase sample, ScalarSetNode<double>[] p, BatchForm form)
    {
        var x = new Vector<double>([sample.X]);
        var k = new Vector<long>([(long)sample.X]);
        if (form is BatchForm.Sum or BatchForm.Pointwise)
        {
            bool pointwise = form == BatchForm.Pointwise;
            return (sample.Distribution, sample.Upper) switch
            {
                ("Beta", false) => pointwise ? Total(BetaDistribution.LogCdfPointwise(p[0], p[1], x)) : BetaDistribution.LogCdf(p[0], p[1], x),
                ("Beta", true) => pointwise ? Total(BetaDistribution.LogSfPointwise(p[0], p[1], x)) : BetaDistribution.LogSf(p[0], p[1], x),
                ("StudentT", false) => pointwise
                    ? Total(StudentTDistribution.LogCdfPointwise(p[0], p[1], p[2], x)) : StudentTDistribution.LogCdf(p[0], p[1], p[2], x),
                ("StudentT", true) => pointwise
                    ? Total(StudentTDistribution.LogSfPointwise(p[0], p[1], p[2], x)) : StudentTDistribution.LogSf(p[0], p[1], p[2], x),
                ("F", false) => pointwise ? Total(FDistribution.LogCdfPointwise(p[0], p[1], x)) : FDistribution.LogCdf(p[0], p[1], x),
                ("F", true) => pointwise ? Total(FDistribution.LogSfPointwise(p[0], p[1], x)) : FDistribution.LogSf(p[0], p[1], x),
                ("NegativeBinomial", false) => pointwise
                    ? Total(NegativeBinomialDistribution.LogCdfPointwise(p[0], p[1], k)) : NegativeBinomialDistribution.LogCdf(p[0], p[1], k),
                ("NegativeBinomial", true) => pointwise
                    ? Total(NegativeBinomialDistribution.LogSfPointwise(p[0], p[1], k)) : NegativeBinomialDistribution.LogSf(p[0], p[1], k),
                _ => throw new ArgumentOutOfRangeException(nameof(sample)),
            };
        }

        var (lowerEnd, upperEnd) = sample.Distribution switch
        {
            "Beta" => (0.0, 1.0),
            "F" => (0.0, double.PositiveInfinity),
            "StudentT" => (double.NegativeInfinity, double.PositiveInfinity),
            _ => (double.NaN, double.NaN),
        };
        if (double.IsNaN(lowerEnd) || sample.X == lowerEnd || sample.X == upperEnd)
        {
            return null;
        }

        var lower = new Vector<double>([sample.Upper ? sample.X : lowerEnd]);
        var upper = new Vector<double>([sample.Upper ? upperEnd : sample.X]);
        bool intervalPointwise = form == BatchForm.IntervalPointwise;
        return sample.Distribution switch
        {
            "Beta" => intervalPointwise
                ? Total(BetaDistribution.LogIntervalProbabilityPointwise(p[0], p[1], lower, upper))
                : BetaDistribution.LogIntervalProbability(p[0], p[1], lower, upper),
            "StudentT" => intervalPointwise
                ? Total(StudentTDistribution.LogIntervalProbabilityPointwise(p[0], p[1], p[2], lower, upper))
                : StudentTDistribution.LogIntervalProbability(p[0], p[1], p[2], lower, upper),
            _ => intervalPointwise
                ? Total(FDistribution.LogIntervalProbabilityPointwise(p[0], p[1], lower, upper))
                : FDistribution.LogIntervalProbability(p[0], p[1], lower, upper),
        };

        static ScalarNode Total(VectorNode<double> values) => XMath.Sum(values);
    }
}
