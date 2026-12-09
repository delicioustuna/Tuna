using System.Text.Json;
using System.Text.Json.Serialization;
using CsCheck;
using Tuna.LinearAlgebra;
using Tuna.Probabilistic.Inference;
using Tuna.RandomSource;
using Tuna.Statistics.Distributions;

namespace Tuna.Tests.Probabilistic;

/// <summary>
/// 最高密度区間（HDI）・複数の確率の分位点・標本テンソルの一括計算と、信用区間を指定した事後要約を確かめる
/// </summary>
[Trait("Probabilistic", "Mcmc")]
public class PosteriorIntervalTests
{
    private static readonly double[] Probabilities = [0, 0.025, 0.05, 0.123456789, 0.25, 0.5, 0.75, 0.95, 0.975, 1];

    [Theory]
    [InlineData("Independent")]
    [InlineData("HeavyTails")]
    [InlineData("Ties")]
    [InlineData("OddLength")]
    [InlineData("Short")]
    public void QuantilesMatchTheSingleQuantileBitwise(string name)
    {
        Matrix<double> draws = ConvergenceDiagnosticsTests.Generate(name);
        Vector<double> quantiles = ConvergenceDiagnostics.Quantiles(draws, Probabilities);
        var pooled = new Vector<double>(draws.AsSpan().ToArray());
        for (int k = 0; k < Probabilities.Length; k++)
        {
            AssertBitwise(ConvergenceDiagnostics.Quantile(draws, Probabilities[k]), quantiles[k]);
            AssertBitwise(XMath.Quantile(pooled, Probabilities[k]), quantiles[k]);
        }

        // ストライド付きの書き込み先、および確率の列と同じ領域への書き込み
        var wide = new Matrix<double>(3, Probabilities.Length);
        ConvergenceDiagnostics.Quantiles(draws, Probabilities, wide.Row(1));
        double[] inPlace = (double[])Probabilities.Clone();
        ConvergenceDiagnostics.Quantiles(draws, inPlace, inPlace);
        for (int k = 0; k < Probabilities.Length; k++)
        {
            AssertBitwise(quantiles[k], wide[1, k]);
            AssertBitwise(quantiles[k], inPlace[k]);
            Assert.Equal(0, wide[0, k]);
        }

        Assert.Equal(0, ConvergenceDiagnostics.Quantiles(draws, []).Length);
    }

    [Fact]
    public void TensorResultsMatchEachParameterBitwise()
    {
        // 連続でない標本ビュー（パラメータ・反復の一部を切り出したもの）と、パラメータごとの計算を比べる
        string[] names = ["Independent", "Autocorrelated", "HeavyTails", "Ties"];
        Matrix<double>[] parameters = names.Select(ConvergenceDiagnosticsTests.Generate).Select(x => x[..400, ..4].ToMatrix()).ToArray();
        var full = new Tensor<double>(names.Length + 1, 403, 4);
        for (int i = 0; i < names.Length; i++)
        {
            for (int c = 0; c < 4; c++)
            {
                for (int t = 0; t < 400; t++)
                {
                    full[i + 1, t + 3, c] = parameters[i][t, c];
                }
            }
        }

        ReadOnlyTensorSpan<double> draws = full.AsTensorSpan()[1.., 3.., ..];
        Matrix<double> quantiles = ConvergenceDiagnostics.Quantiles(draws, Probabilities);
        Matrix<double> intervals = ConvergenceDiagnostics.HighestDensityIntervals(draws, 0.9);
        Assert.Equal(names.Length, quantiles.Rows);
        Assert.Equal(Probabilities.Length, quantiles.Columns);
        Assert.Equal(2, intervals.Columns);
        for (int i = 0; i < names.Length; i++)
        {
            Vector<double> expected = ConvergenceDiagnostics.Quantiles(parameters[i], Probabilities);
            for (int k = 0; k < Probabilities.Length; k++)
            {
                AssertBitwise(expected[k], quantiles[i, k]);
            }

            (double lower, double upper) = ConvergenceDiagnostics.HighestDensityInterval(parameters[i], 0.9);
            AssertBitwise(lower, intervals[i, 0]);
            AssertBitwise(upper, intervals[i, 1]);
        }

        // 次元 0 や確率 0 個は空の結果になる
        Assert.Equal(0, ConvergenceDiagnostics.Quantiles(new Tensor<double>(0, 10, 2), Probabilities).Rows);
        Assert.Equal(0, ConvergenceDiagnostics.HighestDensityIntervals(new Tensor<double>(0, 10, 2), 0.5).Rows);
        Assert.Equal(0, ConvergenceDiagnostics.Quantiles(draws, []).Columns);
    }

    [Fact]
    public void TensorResultsReadAllDrawsBeforeWritingAnOverlappingDestination()
    {
        // 標本 [2, 6, 1] の第 0 パラメータは 0〜5、第 1 パラメータは 10〜15。書き込み先の要素 (r, c) は第 1 パラメータの
        // 第 r + 2c 反復と同じ位置にあり、第 0 パラメータの結果を先に書き込むと第 1 パラメータの標本が変わってしまう
        static Tensor<double> Draws()
        {
            var draws = new Tensor<double>(2, 6, 1);
            for (int t = 0; t < 6; t++)
            {
                draws[0, t, 0] = t;
                draws[1, t, 0] = 10 + t;
            }

            return draws;
        }

        static double[] Parameter(Tensor<double> draws, int index) => Enumerable.Range(0, 6).Select(t => draws[index, t, 0]).ToArray();

        Tensor<double> draws = Draws();
        var intervals = new MatrixSpan<double>(draws.AsSpan()[1..], [2, 2], [2, 4]);
        ConvergenceDiagnostics.HighestDensityIntervals(draws, 0.5, intervals);
        Assert.Equal(new double[] { 0, 3, 10, 13 }, new[] { intervals[0, 0], intervals[0, 1], intervals[1, 0], intervals[1, 1] });
        Assert.Equal(new double[] { 0, 10, 3, 13, 14, 15 }, Parameter(draws, 1));

        draws = Draws();
        var quantiles = new MatrixSpan<double>(draws.AsSpan()[1..], [2, 3], [2, 4]);
        ConvergenceDiagnostics.Quantiles(draws, [0, 0.5, 1], quantiles);
        Assert.Equal(new[] { 0, 2.5, 5, 10, 12.5, 15 }, new[] { quantiles[0, 0], quantiles[0, 1], quantiles[0, 2], quantiles[1, 0], quantiles[1, 1], quantiles[1, 2] });
        Assert.Equal(new[] { 0, 10, 2.5, 12.5, 5, 15 }, Parameter(draws, 1));
        Assert.Equal(new double[] { 0, 1, 2, 3, 4, 5 }, Parameter(draws, 0));
    }

    [Fact]
    public void HighestDensityIntervalIsTheShortestIntervalWithEnoughDraws()
    {
        // 標本 S 個のうち k + 1 個（k = ⌊mass·S⌋）以上を含む区間のうち最短で、同じ幅なら下端が最小のものを、すべての標本の組から総当たりで求めて比べる
        var values = Gen.Int[-12, 12].Select(v => v * 0.5).Array[1, 40];
        Gen.Select(values, Gen.Int[1, 3], Gen.Double[0.001, 0.999], Gen.Int[-50, 50]).Sample((sample, chains, mass, shift) =>
        {
            int rows = (sample.Length + chains - 1) / chains;
            var draws = new Matrix<double>(rows, chains);
            for (int i = 0; i < rows * chains; i++)
            {
                draws[i % rows, i / rows] = sample[i % sample.Length];
            }

            double[] all = draws.AsSpan().ToArray();
            int required = (int)Math.Floor(mass * all.Length) + 1;
            double bestWidth = double.PositiveInfinity, bestLower = double.NaN;
            foreach (double a in all)
            {
                foreach (double b in all)
                {
                    if (b >= a && all.Count(v => v >= a && v <= b) >= required && (b - a < bestWidth || (b - a == bestWidth && a < bestLower)))
                    {
                        bestWidth = b - a;
                        bestLower = a;
                    }
                }
            }

            (double lower, double upper) = ConvergenceDiagnostics.HighestDensityInterval(draws, mass);
            Assert.Equal(bestLower, lower);
            Assert.Equal(bestLower + bestWidth, upper);

            // 整数の平行移動では区間も同じだけ平行移動する
            Matrix<double> shifted = draws.Clone();
            foreach (ref double v in shifted.AsSpan())
            {
                v += shift;
            }

            Assert.Equal((lower + shift, upper + shift), ConvergenceDiagnostics.HighestDensityInterval(shifted, mass));
        }, iter: 500, seed: "89abcdef0123");
    }

    public static TheoryData<string> Distributions() => ["Normal", "LogNormal", "Exponential", "Uniform"];

    [Theory]
    [MemberData(nameof(Distributions))]
    public void HighestDensityIntervalApproachesTheTrueIntervalForUnimodalDistributions(string name)
    {
        IContinuousDistribution distribution = name switch
        {
            "Normal" => NormalDistribution.Standard,
            "LogNormal" => new LogNormalDistribution(0, 1),
            "Exponential" => new ExponentialDistribution(1),
            _ => new UniformDistribution(0, 1),
        };

        const double mass = 0.95;
        var draws = new Matrix<double>(10_000, 4);
        distribution.Sample(new Philox4x32Random(17), draws.AsSpan());
        (double lower, double upper) = ConvergenceDiagnostics.HighestDensityInterval(draws, mass);

        // 母集団の確率で測った被覆率は mass に近い（標本 40,000 個の被覆率の標準誤差は約 0.0011）
        Assert.InRange(distribution.Cdf(upper) - distribution.Cdf(lower), mass - 0.005, mass + 0.005);

        // 真の HDI は幅 Q(α + mass) − Q(α) を最小にする α で決まる（単峰の分布では α の凸関数）
        double alpha = MinimizeWidth(distribution, mass);
        double trueLower = distribution.InverseCdf(alpha), trueUpper = distribution.InverseCdf(alpha + mass);
        double tolerance = 0.03 * (trueUpper - trueLower);
        Assert.InRange(upper - lower, trueUpper - trueLower - tolerance, trueUpper - trueLower + tolerance);
        if (name != "Uniform")
        {
            Assert.InRange(lower, trueLower - tolerance, trueLower + tolerance);
            Assert.InRange(upper, trueUpper - tolerance, trueUpper + tolerance);
        }

        // 歪んだ分布では HDI が等裾区間より短い
        Vector<double> equalTailed = ConvergenceDiagnostics.Quantiles(draws, [0.025, 0.975]);
        if (name is "LogNormal" or "Exponential")
        {
            Assert.True(upper - lower < 0.9 * (equalTailed[1] - equalTailed[0]));
            Assert.True(lower < equalTailed[0]);
        }
    }

    [Fact]
    public void HighestDensityIntervalOfBimodalDrawsStaysInOneModeForSmallMass()
    {
        // 0.5 N(−3, 1) + 0.5 N(3, 1)。質量 0.3 の最短区間は一方の峰の中心にあり、その峰の確率 0.6 を含む幅 2 · Φ⁻¹(0.8)
        var random = new Philox4x32Random(23);
        var draws = new Matrix<double>(10_000, 4);
        Span<double> values = draws.AsSpan();
        NormalDistribution.Standard.Sample(random, values);
        foreach (ref double v in values)
        {
            v += random.NextDouble() < 0.5 ? -3 : 3;
        }

        double MixtureCdf(double x) => 0.5 * (XMath.Special.NormalCdf(x + 3) + XMath.Special.NormalCdf(x - 3));

        (double lower, double upper) = ConvergenceDiagnostics.HighestDensityInterval(draws, 0.3);
        Assert.True(Math.Sign(lower) == Math.Sign(upper));
        Assert.InRange(upper - lower, 2 * 0.8416 - 0.06, 2 * 0.8416 + 0.06);
        Assert.InRange(MixtureCdf(upper) - MixtureCdf(lower), 0.295, 0.305);

        // 質量 0.95 では 1 つの区間が峰の間の低密度領域を含み、被覆率は質量に近い
        (lower, upper) = ConvergenceDiagnostics.HighestDensityInterval(draws, 0.95);
        Assert.True(lower < -3 && upper > 3);
        Assert.InRange(MixtureCdf(upper) - MixtureCdf(lower), 0.945, 0.955);
    }

    [Fact]
    public void HandlesSmallConstantAndNonFiniteDraws()
    {
        // 標本 1 個・2 個・すべて同じ値
        var single = new Matrix<double>(1, 1);
        single[0, 0] = 2.5;
        Assert.Equal((2.5, 2.5), ConvergenceDiagnostics.HighestDensityInterval(single, 0.95));
        Assert.All(ConvergenceDiagnostics.Quantiles(single, Probabilities).AsSpan().ToArray(), q => Assert.Equal(2.5, q));
        Matrix<double> two = Column(3, 1);
        Assert.Equal((1.0, 1.0), ConvergenceDiagnostics.HighestDensityInterval(two, 0.4));
        Assert.Equal((1.0, 3.0), ConvergenceDiagnostics.HighestDensityInterval(two, 0.5));
        var constant = new Matrix<double>(50, 2);
        constant.AsSpan().Fill(-4);
        Assert.Equal((-4.0, -4.0), ConvergenceDiagnostics.HighestDensityInterval(constant, 0.9));

        // NaN を含むパラメータは区間・分位点ともに NaN（テンソルでは他のパラメータに影響しない）
        Matrix<double> withNaN = Column(1, double.NaN, 2, 3);
        Assert.True(double.IsNaN(ConvergenceDiagnostics.HighestDensityInterval(withNaN, 0.5).Lower));
        Assert.True(double.IsNaN(ConvergenceDiagnostics.HighestDensityInterval(withNaN, 0.5).Upper));
        Assert.True(double.IsNaN(ConvergenceDiagnostics.Quantile(withNaN, 0)));
        Assert.All(ConvergenceDiagnostics.Quantiles(withNaN, Probabilities).AsSpan().ToArray(), q => Assert.True(double.IsNaN(q)));
        var tensor = new Tensor<double>(2, 4, 1);
        tensor[0, 1, 0] = double.NaN;
        tensor[1, 0, 0] = 1;
        tensor[1, 1, 0] = 2;
        Matrix<double> intervals = ConvergenceDiagnostics.HighestDensityIntervals(tensor, 0.5);
        Assert.True(double.IsNaN(intervals[0, 0]) && double.IsNaN(intervals[0, 1]));
        Assert.Equal(0, intervals[1, 0]);
        Assert.Equal(1, intervals[1, 1]);

        // 無限大: 片端が無限大の区間は幅 ∞、同じ無限大どうしの区間は幅 0
        Assert.Equal((1.0, 3.0), ConvergenceDiagnostics.HighestDensityInterval(Column(double.NegativeInfinity, 1, 2, 3, double.PositiveInfinity), 0.5));
        Assert.Equal(
            (double.NegativeInfinity, double.NegativeInfinity),
            ConvergenceDiagnostics.HighestDensityInterval(Column(0, double.NegativeInfinity, 1, double.NegativeInfinity, double.NegativeInfinity), 0.5));
        Assert.Equal(
            (double.NegativeInfinity, 0.0),
            ConvergenceDiagnostics.HighestDensityInterval(Column(double.NegativeInfinity, double.NegativeInfinity, 0, double.PositiveInfinity, double.PositiveInfinity), 0.5));
        Assert.Equal(2, ConvergenceDiagnostics.Quantile(Column(1, 2, double.PositiveInfinity), 0.5));
        Assert.Equal(double.PositiveInfinity, ConvergenceDiagnostics.Quantile(Column(1, 2, double.PositiveInfinity), 0.75));
        Assert.Equal(double.NegativeInfinity, ConvergenceDiagnostics.Quantile(Column(double.NegativeInfinity, 0), 0.25));

        // 有限な標本の範囲が double.MaxValue を超えても幅を正しく比べる（そのまま引くと両方 ∞ になり、先頭の区間を選んでしまう）
        Assert.Equal((-1e308, 1.5e308), ConvergenceDiagnostics.HighestDensityInterval(Column(-1.6e308, -1e308, 1e308, 1.5e308), 0.5));
        Assert.Equal((-1.5e308, 1e308), ConvergenceDiagnostics.HighestDensityInterval(Column(-1.5e308, -1e308, 1e308, 1.6e308), 0.5));

        // 範囲がオーバーフローしても、差が有限な区間は元の幅で比べる（半分にすると double.Epsilon / 2 が 0 に丸められ、幅 0 の区間と区別できない）
        double max = double.MaxValue, epsilon = double.Epsilon;
        Assert.Equal((epsilon, epsilon), ConvergenceDiagnostics.HighestDensityInterval(Column(-max, 0, epsilon, epsilon, max), 0.3));
        Assert.Equal((0.0, epsilon), ConvergenceDiagnostics.HighestDensityInterval(Column(-max, 0, epsilon, 2 * epsilon, max), 0.3));

        // 差がオーバーフローする区間は、その半分の幅より広い有限な幅の区間よりも広い（1.8e308 > 1e308 > 0.9e308）
        Assert.Equal((1e307, 1.1e308), ConvergenceDiagnostics.HighestDensityInterval(Column(-1.79e308, 1e307, 1.1e308), 0.5));
        Assert.Equal((-1.1e308, -1e307), ConvergenceDiagnostics.HighestDensityInterval(Column(-1.1e308, -1e307, 1.79e308), 0.5));

        // 差がオーバーフローする有限な区間どうしは半分の幅で比べ、端点が無限大の区間はそれらより広い
        Assert.Equal((-1e308, 1.6e308), ConvergenceDiagnostics.HighestDensityInterval(Column(double.NegativeInfinity, -1.7e308, -1e308, 1e308, 1.6e308), 0.5));
        Assert.Equal((-1.6e308, 1e308), ConvergenceDiagnostics.HighestDensityInterval(Column(-1.6e308, -1e308, 1e308, 1.7e308, double.PositiveInfinity), 0.5));
    }

    [Fact]
    public void ValidatesArguments()
    {
        Matrix<double> draws = ConvergenceDiagnosticsTests.Generate("Short");
        var tensor = new Tensor<double>(2, 10, 2);
        foreach (double mass in new[] { 0, 1, -0.5, 1.5, double.NaN, double.PositiveInfinity })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => ConvergenceDiagnostics.HighestDensityInterval(draws, mass));
            Assert.Throws<ArgumentOutOfRangeException>(() => ConvergenceDiagnostics.HighestDensityIntervals(tensor, mass));
            Assert.Throws<ArgumentOutOfRangeException>(() => PosteriorSummary.Compute(tensor, mass));
        }

        foreach (double p in new[] { -0.1, 1.1, double.NaN })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => ConvergenceDiagnostics.Quantiles(draws, [0.5, p]));
            Assert.Throws<ArgumentOutOfRangeException>(() => ConvergenceDiagnostics.Quantiles(tensor, [p]));
        }

        Assert.Throws<ArgumentException>(() => ConvergenceDiagnostics.Quantiles(draws, [0.5], new Vector<double>(2)));
        Assert.Throws<ArgumentException>(() => ConvergenceDiagnostics.Quantiles(tensor, [0.5], new Matrix<double>(2, 2)));
        Assert.Throws<ArgumentException>(() => ConvergenceDiagnostics.Quantiles(tensor, [0.5], new Matrix<double>(1, 1)));
        Assert.Throws<ArgumentException>(() => ConvergenceDiagnostics.HighestDensityIntervals(tensor, 0.5, new Matrix<double>(2, 3)));
        Assert.Throws<ArgumentException>(() => ConvergenceDiagnostics.Quantiles(new Matrix<double>(0, 2), [0.5]));
        Assert.Throws<ArgumentException>(() => ConvergenceDiagnostics.HighestDensityInterval(new Matrix<double>(3, 0), 0.5));
        Assert.Throws<ArgumentException>(() => ConvergenceDiagnostics.Quantiles(new Tensor<double>(2, 0, 2), [0.5]));
        Assert.Throws<ArgumentException>(() => ConvergenceDiagnostics.HighestDensityIntervals(new Tensor<double>(2, 3, 0), 0.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => PosteriorSummary.Compute(tensor, 0.9, (CredibleIntervalKind)2));
        Assert.Throws<ArgumentNullException>(() => PosteriorSummary.Compute(null!, 0.9));
    }

    [Fact]
    public void SummaryReportsTheRequestedCredibleInterval()
    {
        Matrix<double> a = ConvergenceDiagnosticsTests.Generate("Autocorrelated"), b = ConvergenceDiagnosticsTests.Generate("HeavyTails");
        Tensor<double> draws = Stack(a, b);

        // 既定は 5% と 95% の分位点を両端とする 90% 等裾区間で、表の列も従来どおり
        PosteriorSummary summary = PosteriorSummary.Compute(draws);
        Assert.Equal(0.9, summary.IntervalMass);
        Assert.Equal(CredibleIntervalKind.EqualTailed, summary.IntervalKind);
        AssertBitwise(ConvergenceDiagnostics.Quantile(a, 0.05), summary[0].Quantile5);
        AssertBitwise(ConvergenceDiagnostics.Quantile(a, 0.95), summary[0].Quantile95);
        for (int i = 0; i < 2; i++)
        {
            AssertBitwise(summary[i].Quantile5, summary.Intervals[i].Lower);
            AssertBitwise(summary[i].Quantile95, summary.Intervals[i].Upper);
        }

        string[] header = Header(summary);
        Assert.Equal(["mean", "sd", "mcse", "5%", "50%", "95%", "ess_bulk", "ess_tail", "r_hat"], header);

        // 95% 等裾区間（下側の確率を小数点以下 15 桁に丸めるため、0.025 と 0.975 になる）。行は既定と同じ
        PosteriorSummary equalTailed = PosteriorSummary.Compute(draws, 0.95, names: ["a", "b"]);
        Vector<double> bounds = ConvergenceDiagnostics.Quantiles(b, [0.025, 0.975]);
        Assert.Equal("b", equalTailed[1].Name);
        AssertBitwise(bounds[0], equalTailed.Intervals[1].Lower);
        AssertBitwise(bounds[1], equalTailed.Intervals[1].Upper);
        Assert.Equal(summary[1] with { Name = "b" }, equalTailed[1]);
        Assert.Equal(["mean", "sd", "mcse", "2.5%", "50%", "97.5%", "ess_bulk", "ess_tail", "r_hat"], Header(equalTailed));

        // 89% HDI
        PosteriorSummary highestDensity = PosteriorSummary.Compute(draws, 0.89, CredibleIntervalKind.HighestDensity);
        Assert.Equal(CredibleIntervalKind.HighestDensity, highestDensity.IntervalKind);
        for (int i = 0; i < 2; i++)
        {
            (double lower, double upper) = ConvergenceDiagnostics.HighestDensityInterval(i == 0 ? a : b, 0.89);
            Assert.Equal((lower, upper), highestDensity.Intervals[i]);
            Assert.Equal(summary[i], highestDensity[i]);
        }

        Assert.Equal(["mean", "sd", "mcse", "hdi_5.5%", "50%", "hdi_94.5%", "ess_bulk", "ess_tail", "r_hat"], Header(highestDensity));

        // 89% 等裾区間は 0.055 と 0.945 の分位点
        PosteriorSummary equalTailed89 = PosteriorSummary.Compute(draws, 0.89);
        bounds = ConvergenceDiagnostics.Quantiles(a, [0.055, 0.945]);
        AssertBitwise(bounds[0], equalTailed89.Intervals[0].Lower);
        AssertBitwise(bounds[1], equalTailed89.Intervals[0].Upper);
        Assert.Equal(["mean", "sd", "mcse", "5.5%", "50%", "94.5%", "ess_bulk", "ess_tail", "r_hat"], Header(equalTailed89));
    }

    [Fact]
    public void ExplicitNinetyPercentIntervalMatchesTheDefault()
    {
        // 確率 (1 − 0.9) / 2 は double では 0.04999999999999999 になり、-1e16 と 0 の間を補間すると約 -2.22 になってしまう
        double[] values = [-1e16, .. Enumerable.Range(0, 20).Select(t => (double)t)];
        Assert.Equal(-2.220446049250313, ConvergenceDiagnostics.Quantile(Column(values), (1 - 0.9) / 2));
        var draws = new Tensor<double>(1, 21, 1);
        values.CopyTo(draws.AsSpan());

        PosteriorSummary summary = PosteriorSummary.Compute(draws), explicitMass = PosteriorSummary.Compute(draws, 0.9);
        Assert.Equal((0.0, 18.0), summary.Intervals[0]);
        Assert.Equal((0.0, 18.0), explicitMass.Intervals[0]);
        Assert.Equal(summary[0], explicitMass[0]);
        Assert.Equal(summary.ToString(), explicitMass.ToString());
    }

    // 期待値は下側の確率 (1 − mass)/2 を小数点以下 15 桁に丸めた値と、1 からそれを引いた値
    [Theory]
    [InlineData(0.9, 0.05, 0.95)]
    [InlineData(0.95, 0.025, 0.975)]
    [InlineData(0.89, 0.055, 0.945)]
    [InlineData(0.94, 0.03, 0.97)]
    [InlineData(0.5, 0.25, 0.75)]
    [InlineData(0.1, 0.45, 0.55)]
    [InlineData(0.7, 0.15, 0.85)]
    [InlineData(0.99999, 5e-06, 0.999995)]
    [InlineData(0.6826894921370859, 0.158655253931457, 0.841344746068543)]
    [InlineData(0.9999999999999999, 0.0, 1.0)]
    [InlineData(5.551115123125783e-17, 0.5, 0.5)]
    [InlineData(5e-324, 0.5, 0.5)]
    public void EqualTailedProbabilitiesAreRoundedToFifteenDecimalPlaces(double mass, double lower, double upper)
    {
        // 標本 [0, 1] の分位点は確率そのものになる
        var draws = new Tensor<double>(1, 2, 1);
        draws[0, 1, 0] = 1;
        PosteriorSummary summary = PosteriorSummary.Compute(draws, mass);
        AssertBitwise(lower, summary.Intervals[0].Lower);
        AssertBitwise(upper, summary.Intervals[0].Upper);
    }

    [Fact]
    public void SummaryRowsKeepTheirValueSemantics()
    {
        // 区間は要約が保持し、行のレコードは位置引数の 10 個の値だけを持つ
        Assert.Equal(
            ["Name", "Mean", "StandardDeviation", "MeanStandardError", "Quantile5", "Median", "Quantile95", "BulkEffectiveSampleSize", "TailEffectiveSampleSize", "RHat"],
            typeof(ParameterSummary).GetProperties().Select(property => property.Name));

        Tensor<double> draws = Stack(ConvergenceDiagnosticsTests.Generate("Autocorrelated"), ConvergenceDiagnosticsTests.Generate("HeavyTails"));
        var options = new JsonSerializerOptions { NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals };
        foreach (PosteriorSummary summary in new[]
        {
            PosteriorSummary.Compute(draws), PosteriorSummary.Compute(draws, 0.95), PosteriorSummary.Compute(draws, 0.5, CredibleIntervalKind.HighestDensity),
        })
        {
            foreach (ParameterSummary row in summary)
            {
                var positional = new ParameterSummary(
                    row.Name, row.Mean, row.StandardDeviation, row.MeanStandardError, row.Quantile5, row.Median, row.Quantile95,
                    row.BulkEffectiveSampleSize, row.TailEffectiveSampleSize, row.RHat);
                ParameterSummary restored = JsonSerializer.Deserialize<ParameterSummary>(JsonSerializer.Serialize(row, options), options)!;
                Assert.True(row == positional);
                Assert.True(row == restored);
                Assert.Equal(row.GetHashCode(), restored.GetHashCode());
                Assert.True(row with { Quantile5 = -2 } == restored with { Quantile5 = -2 });
            }
        }

        // 区間の一覧は読み取り専用
        PosteriorSummary interval = PosteriorSummary.Compute(draws, 0.95);
        Assert.Equal(2, interval.Intervals.Count);
        Assert.Throws<NotSupportedException>(() => ((IList<(double Lower, double Upper)>)interval.Intervals)[0] = (0, 0));
    }

    [Fact]
    public void DestinationOverloadsDoNotAllocateAfterWarmUp()
    {
        Matrix<double> draws = ConvergenceDiagnosticsTests.Generate("Independent");
        Tensor<double> tensor = Stack(draws, ConvergenceDiagnosticsTests.Generate("Autocorrelated"));
        var quantiles = new Vector<double>(Probabilities.Length);
        var tensorQuantiles = new Matrix<double>(2, Probabilities.Length);
        var intervals = new Matrix<double>(2, 2);
        double sink = 0;
        Assert.Equal(0, Allocated(() => ConvergenceDiagnostics.Quantiles(draws, Probabilities, quantiles)));
        Assert.Equal(0, Allocated(() => sink += ConvergenceDiagnostics.Quantile(draws, 0.3)));
        Assert.Equal(0, Allocated(() => sink += ConvergenceDiagnostics.HighestDensityInterval(draws, 0.8).Lower));
        Assert.Equal(0, Allocated(() => ConvergenceDiagnostics.Quantiles(tensor, Probabilities, tensorQuantiles)));
        Assert.Equal(0, Allocated(() => ConvergenceDiagnostics.HighestDensityIntervals(tensor, 0.8, intervals)));
        Assert.True(double.IsFinite(sink));
    }

    private static Matrix<double> Column(params double[] values)
    {
        var matrix = new Matrix<double>(values.Length, 1);
        values.CopyTo(matrix.AsSpan());
        return matrix;
    }

    private static Tensor<double> Stack(params Matrix<double>[] parameters)
    {
        int n = parameters[0].Rows, m = parameters[0].Columns;
        var draws = new Tensor<double>(parameters.Length, n, m);
        for (int i = 0; i < parameters.Length; i++)
        {
            for (int c = 0; c < m; c++)
            {
                for (int t = 0; t < n; t++)
                {
                    draws[i, t, c] = parameters[i][t, c];
                }
            }
        }

        return draws;
    }

    private static string[] Header(PosteriorSummary summary) =>
        summary.ToString().Split(Environment.NewLine)[0].Split(' ', StringSplitOptions.RemoveEmptyEntries);

    // 黄金分割探索で幅 Q(α + mass) − Q(α) を最小にする α ∈ [0, 1 − mass] を求める
    private static double MinimizeWidth(IContinuousDistribution distribution, double mass)
    {
        double Width(double alpha) => distribution.InverseCdf(alpha + mass) - distribution.InverseCdf(alpha);
        double ratio = (Math.Sqrt(5) - 1) / 2, low = 0, high = 1 - mass;
        for (int k = 0; k < 100; k++)
        {
            double left = high - ratio * (high - low), right = low + ratio * (high - low);
            if (Width(left) <= Width(right))
            {
                high = right;
            }
            else
            {
                low = left;
            }
        }

        return (low + high) / 2;
    }

    private static void AssertBitwise(double expected, double actual) =>
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(actual));

    private static long Allocated(Action action)
    {
        for (int k = 0; k < 3; k++)
        {
            action();
        }

        // 段階的コンパイルの再最適化に伴う一時的な確保を除くため、3 回計測して最小値を使う
        long allocated = long.MaxValue;
        for (int attempt = 0; attempt < 3; attempt++)
        {
            GC.Collect(0, GCCollectionMode.Forced, blocking: true);
            long before = GC.GetAllocatedBytesForCurrentThread();
            action();
            allocated = Math.Min(allocated, GC.GetAllocatedBytesForCurrentThread() - before);
        }

        return allocated;
    }
}
