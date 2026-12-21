using CsCheck;
using Tuna.RandomSource;
using Tuna.Statistics.Distributions;

namespace Tuna.Tests.Statistics;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;

// 連続・離散の各分布について、ランダムに生成したパラメータ（極端な尺度・形状を含む）で数値恒等式を確かめる。
// 逆関数は生成した裾の対数確率と結果を組にして確かめ、逆関数によらない内点（標本）からは確率を経由して元の点に戻ることを確かめる。
// 許容誤差は参照値テストと同じく問題の条件数 κ に比例させる。恒等式は複数の関数を組み合わせるので、参照値テストの 64ε(1 + κ) を
// 関数の数（最大 4）倍にした 256ε を単位にする。κ はパラメータと評価点を相対 2⁻²⁰ ずらした差分で見積もる（連続分布の逆関数の結果では、評価点の感度の代わりに
// 結果を相対 256ε だけ広げた点で確かめる）。
// ベータ分布・F 分布の形状は 2⁶⁰ まで、負の二項分布の r は受け付ける上限の 2⁵² まで生成する。
[Trait("Category", "Property")]
public class DistributionPropertyTests
{
    private const double Epsilon = 2.220446049250313e-16;
    private const double Unit = 256 * Epsilon;
    private const double MinNormal = 2.2250738585072014e-308;

    // 結果が非正規化数になる値は相対精度を持たないので、最小の非正規化数の 64 倍までの絶対誤差を認める
    private const double SubnormalSlack = 64 * double.Epsilon;
    private const double Step = 1.0 / (1 << 20);
    private const int Iterations = 3000;
    private const int BatchIterations = 500;
    private const string Seed = "20261218d001";

    private delegate (Vector<double> LogPdf, Vector<double> LogCdf, Vector<double> LogSf) ContinuousBatch(double[][] parameters, double[] x);

    private delegate (Vector<double> LogPmf, Vector<double> LogCdf, Vector<double> LogSf) DiscreteBatch(double[][] parameters, long[] k);

    private sealed record ContinuousCase(Gen<double[]> Parameters, Func<double[], IContinuousDistribution> Create, ContinuousBatch Batch);

    private sealed record DiscreteCase(Gen<double[]> Parameters, Func<double[], IDiscreteDistribution> Create, DiscreteBatch? Batch);

    private static readonly Gen<double[]> LocationScale = Gen.Select(Gen.Double[-1020, 1020], Gen.Int[0, 3], Gen.Double[-3, 3], Gen.Double[-300, 300], Gen.Double[-10, 10])
        .Select((exponent, kind, relative, absolute, plain) =>
        {
            double scale = Math.Pow(2, exponent);
            double location = kind switch
            {
                0 => 0,
                1 => Math.Min(scale * Math.Pow(10, Math.Abs(relative)), double.MaxValue) * Math.Sign(relative),
                2 => Math.Pow(10, Math.Abs(absolute)) * Math.Sign(absolute),
                _ => plain,
            };
            return new[] { location, scale };
        });

    // 0 と 1 の近く（相対・絶対とも 2⁻¹⁰⁰⁰ まで）と中央を混ぜた確率
    private static readonly Gen<double> Probability = Gen.Select(Gen.Int[0, 4], Gen.Double[-1000, 0], Gen.Double[-52, -1], Gen.Double[0, 1])
        .Select((kind, tiny, nearOne, uniform) => kind switch
        {
            0 => Math.Pow(2, tiny),
            1 => 1 - Math.Pow(2, nearOne),
            2 => uniform,
            3 => uniform < 0.3 ? 1 : uniform,
            _ => Math.Pow(2, tiny * 0.06),
        });

    // 幾何分布・負の二項分布の成功確率は (0, 1]
    private static readonly Gen<double> SuccessProbability = Probability.Where(p => p > 0);

    private static readonly Dictionary<string, ContinuousCase> Continuous = new()
    {
        ["Normal"] = new(LocationScale, static p => new NormalDistribution(p[0], p[1]),
            static (p, x) => (NormalDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), NormalDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                NormalDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
        ["LogNormal"] = new(Gen.Select(Gen.Double[-700, 700], Gen.Double[-30, 5]).Select((mu, e) => new[] { mu, Math.Pow(2, e) }),
            static p => new LogNormalDistribution(p[0], p[1]),
            static (p, x) => (LogNormalDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), LogNormalDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                LogNormalDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
        ["Exponential"] = new(Powers(-1020, 1020), static p => new ExponentialDistribution(p[0]),
            static (p, x) => (ExponentialDistribution.LogPdfPointwise(Set(p[0]), x), ExponentialDistribution.LogCdfPointwise(Set(p[0]), x),
                ExponentialDistribution.LogSfPointwise(Set(p[0]), x))),
        ["Uniform"] = new(LocationScale.Select(p =>
            {
                double lower = Math.Min(p[0], Math.BitDecrement(double.MaxValue));
                double upper = lower + p[1];
                return new[] { lower, upper > lower && double.IsFinite(upper) ? upper : Math.BitIncrement(lower) };
            }),
            static p => new UniformDistribution(p[0], p[1]),
            static (p, x) => (UniformDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), UniformDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                UniformDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
        ["Cauchy"] = new(LocationScale, static p => new CauchyDistribution(p[0], p[1]),
            static (p, x) => (CauchyDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), CauchyDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                CauchyDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
        ["Laplace"] = new(LocationScale, static p => new LaplaceDistribution(p[0], p[1]),
            static (p, x) => (LaplaceDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), LaplaceDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                LaplaceDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
        ["Logistic"] = new(LocationScale, static p => new LogisticDistribution(p[0], p[1]),
            static (p, x) => (LogisticDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), LogisticDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                LogisticDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
        ["Gumbel"] = new(LocationScale, static p => new GumbelDistribution(p[0], p[1]),
            static (p, x) => (GumbelDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), GumbelDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                GumbelDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
        ["Gamma"] = new(Powers((-30, 30), (-500, 500)), static p => new GammaDistribution(p[0], p[1]),
            static (p, x) => (GammaDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), GammaDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                GammaDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
        ["ChiSquared"] = new(Powers(-20, 30), static p => new ChiSquaredDistribution(p[0]),
            static (p, x) => (ChiSquaredDistribution.LogPdfPointwise(Set(p[0]), x), ChiSquaredDistribution.LogCdfPointwise(Set(p[0]), x),
                ChiSquaredDistribution.LogSfPointwise(Set(p[0]), x))),
        ["Beta"] = new(Powers((-20, 60), (-20, 60)), static p => new BetaDistribution(p[0], p[1]),
            static (p, x) => (BetaDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), BetaDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                BetaDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
        ["StudentT"] = new(Gen.Select(Gen.Double[-10, 41], LocationScale)
                .Select((e, p) => new[] { e > 40 ? double.PositiveInfinity : Math.Pow(2, e), p[0], p[1] }),
            static p => new StudentTDistribution(p[0], p[1], p[2]),
            static (p, x) => (StudentTDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), Set(p[2]), x),
                StudentTDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), Set(p[2]), x), StudentTDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), Set(p[2]), x))),
        ["Weibull"] = new(Powers((-6, 6), (-500, 500)), static p => new WeibullDistribution(p[0], p[1]),
            static (p, x) => (WeibullDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), WeibullDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                WeibullDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
        ["InverseGamma"] = new(Powers((-30, 30), (-500, 500)), static p => new InverseGammaDistribution(p[0], p[1]),
            static (p, x) => (InverseGammaDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), InverseGammaDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                InverseGammaDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
        ["F"] = new(Powers((-10, 60), (-10, 60)), static p => new FDistribution(p[0], p[1]),
            static (p, x) => (FDistribution.LogPdfPointwise(Set(p[0]), Set(p[1]), x), FDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), x),
                FDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), x))),
    };

    private static readonly Dictionary<string, DiscreteCase> Discrete = new()
    {
        ["Bernoulli"] = new(Probability.Select(p => new[] { p }), static p => new BernoulliDistribution(p[0]),
            static (p, k) => (BernoulliDistribution.LogPmfPointwise(Set(p[0]), k), BernoulliDistribution.LogCdfPointwise(Set(p[0]), k),
                BernoulliDistribution.LogSfPointwise(Set(p[0]), k))),
        ["Binomial"] = new(Gen.Select(Gen.Double[0, 50], Probability).Select((e, p) => new[] { Math.Floor(Math.Pow(2, e)), p }),
            static p => new BinomialDistribution((long)p[0], p[1]),
            static (p, k) => (BinomialDistribution.LogPmfPointwise(Counts(p[0]), Set(p[1]), k), BinomialDistribution.LogCdfPointwise(Counts(p[0]), Set(p[1]), k),
                BinomialDistribution.LogSfPointwise(Counts(p[0]), Set(p[1]), k))),
        ["Poisson"] = new(Powers(-1000, 59), static p => new PoissonDistribution(p[0]),
            static (p, k) => (PoissonDistribution.LogPmfPointwise(Set(p[0]), k), PoissonDistribution.LogCdfPointwise(Set(p[0]), k),
                PoissonDistribution.LogSfPointwise(Set(p[0]), k))),
        ["Geometric"] = new(SuccessProbability.Select(p => new[] { p }), static p => new GeometricDistribution(p[0]),
            static (p, k) => (GeometricDistribution.LogPmfPointwise(Set(p[0]), k), GeometricDistribution.LogCdfPointwise(Set(p[0]), k),
                GeometricDistribution.LogSfPointwise(Set(p[0]), k))),
        ["NegativeBinomial"] = new(Gen.Select(Gen.Double[-30, 52], SuccessProbability)
                .Select((e, p) => new[] { Math.Pow(2, e), p }),
            static p => new NegativeBinomialDistribution(p[0], p[1]),
            static (p, k) => (NegativeBinomialDistribution.LogPmfPointwise(Set(p[0]), Set(p[1]), k), NegativeBinomialDistribution.LogCdfPointwise(Set(p[0]), Set(p[1]), k),
                NegativeBinomialDistribution.LogSfPointwise(Set(p[0]), Set(p[1]), k))),
        ["DiscreteUniform"] = new(Gen.Select(Gen.Double[-1, 1], Gen.Double[0, 62], Gen.Double[0, 62]).Select((sign, e, w) =>
            {
                long lower = (long)Math.Round(sign * Math.Pow(2, e));
                long width = (long)Math.Pow(2, w);
                long upper = lower + width < lower ? long.MaxValue : lower + width;
                return new double[] { lower, upper };
            }),
            static p => new DiscreteUniformDistribution((long)p[0], (long)p[1]),
            static (p, k) => (DiscreteUniformDistribution.LogPmfPointwise(Counts(p[0]), Counts(p[1]), k), DiscreteUniformDistribution.LogCdfPointwise(Counts(p[0]), Counts(p[1]), k),
                DiscreteUniformDistribution.LogSfPointwise(Counts(p[0]), Counts(p[1]), k))),
        ["Categorical"] = new(Gen.Select(Gen.Int[0, 3], Gen.Double[-1000, 1000]).Array[1, 7]
                .Select(weights => weights.Any(w => w.Item1 > 0) ? weights.Select(w => w.Item1 == 0 ? 0 : Math.Pow(2, w.Item2)).ToArray() : [1.0]),
            static p => new CategoricalDistribution(p), null),
    };

    public static TheoryData<string> ContinuousNames => [.. Continuous.Keys];

    public static TheoryData<string> DiscreteNames => [.. Discrete.Keys];

    [Theory]
    [MemberData(nameof(ContinuousNames))]
    public void ContinuousIdentitiesHold(string name)
    {
        var c = Continuous[name];
        SampleFixed(Gen.Select(c.Parameters, LogProbabilities, Gen.ULong), Iterations, sample =>
        {
            var (parameters, logProbabilities, seed) = sample;
            var d = c.Create(parameters);
            var sensitivity = new Sensitivity<IContinuousDistribution, double>(parameters, c.Create, Scale);
            string context = DistributionCatalog.Describe(name, parameters);

            // 生成した対数確率と逆関数の結果を組にして確かめる。確率が正規化数なら確率を受け取る逆関数も確かめる
            var points = new List<double> { d.Median };
            foreach (var (logProbability, lower) in logProbabilities)
            {
                double y = lower ? d.InverseLogCdf(logProbability) : d.InverseLogSf(logProbability);
                CheckQuantile(d, sensitivity, logProbability, lower, y, $"{context}: {(lower ? "InverseLogCdf" : "InverseLogSf")}({logProbability:R}) = {y:R}");
                points.Add(y);
                double probability = Math.Exp(logProbability);
                if (probability >= MinNormal && probability < 1)
                {
                    y = lower ? d.InverseCdf(probability) : d.InverseSf(probability);
                    CheckQuantile(d, sensitivity, Math.Log(probability), lower, y, $"{context}: {(lower ? "InverseCdf" : "InverseSf")}({probability:R}) = {y:R}");
                    points.Add(y);
                }
            }

            // 逆関数によらない内点（標本）では、確率から逆関数で元の点に戻る
            var random = new Pcg64DxsmRandom(seed);
            for (int i = 0; i < 3; i++)
            {
                double x = d.Sample(random);
                if (double.IsFinite(x))
                {
                    CheckRecovery(d, sensitivity, x, $"{context} at sample x = {x:R}");
                    points.Add(x);
                }
            }

            points.RemoveAll(x => !double.IsFinite(x));
            points.Sort();
            double previousLogCdf = double.NegativeInfinity, previousLogSf = 0, previousTolerance = 0;
            foreach (double x in points)
            {
                string at = $"{context} at x = {x:R}";
                double logPdf = d.LogPdf(x), logCdf = d.LogCdf(x), logSf = d.LogSf(x);
                double pdf = d.Pdf(x), cdf = d.Cdf(x), sf = d.Sf(x);
                Assert.False(double.IsNaN(logPdf) || double.IsNaN(logCdf) || double.IsNaN(logSf) || double.IsNaN(pdf) || double.IsNaN(cdf) || double.IsNaN(sf),
                    $"{at}: NaN (LogPdf {logPdf:R}, LogCdf {logCdf:R}, LogSf {logSf:R}, Pdf {pdf:R}, Cdf {cdf:R}, Sf {sf:R})");
                double kPdf = sensitivity.Of(static (e, v) => e.LogPdf(v), x);
                double kCdf = sensitivity.Of(static (e, v) => e.LogCdf(v), x);
                double kSf = sensitivity.Of(static (e, v) => e.LogSf(v), x);

                CheckComplement(logCdf, logSf, kCdf, kSf, at);
                CheckExponential(pdf, logPdf, kPdf, $"{at}: Pdf and LogPdf");
                CheckExponential(cdf, logCdf, kCdf, $"{at}: Cdf and LogCdf");
                CheckExponential(sf, logSf, kSf, $"{at}: Sf and LogSf");

                // 単調性（丸めによる前後の入れ替わりは許容誤差の範囲で認める）
                double tolerance = Unit * (1 + Math.Abs(logCdf) + Math.Abs(logSf) + kCdf + kSf);
                if (double.IsFinite(tolerance) && double.IsFinite(previousTolerance))
                {
                    Assert.True(logCdf >= previousLogCdf - tolerance - previousTolerance, $"{at}: LogCdf {logCdf:R} decreased from {previousLogCdf:R}");
                    Assert.True(logSf <= previousLogSf + tolerance + previousTolerance, $"{at}: LogSf {logSf:R} increased from {previousLogSf:R}");
                }

                (previousLogCdf, previousLogSf, previousTolerance) = (logCdf, logSf, tolerance);
            }
        });
    }

    // ベータ分布 (1, 100) の上側の裾 ln q = −200 の分位点は 1 − e⁻² で、台の端 1 では評価点の感度が無限大になる。一様分布では台の端がパラメータなので、
    // 端の近くでパラメータをずらすと評価点が台の外に出る。どちらも端の誤答は内側の点の不等式で、台の外の誤答は台の範囲の確認で拒否し、
    // 真の分位点が端へ丸められる場合は受理する
    [Theory]
    [InlineData("Beta", 1, 100, -200, false, 0.8646647167633873, true)]
    [InlineData("Beta", 1, 100, -4000, false, 1, true)]
    [InlineData("Beta", 1, 1, -800, true, 0, true)]
    [InlineData("Beta", 1, 100, -200, false, 1, false)]
    [InlineData("Beta", 1, 100, -200, false, 0.86466471676, false)]
    [InlineData("Beta", 1, 1, -10, true, 0, false)]
    [InlineData("Uniform", 0, 1, -10, false, 0.9999546000702375, true)]
    [InlineData("Uniform", 0, 1, -800, false, 1, true)]
    [InlineData("Uniform", 0, 1, -10, false, 1, false)]
    [InlineData("Uniform", 0, 1, -10, false, 1.00000001, false)]
    [InlineData("Uniform", 1, 2, -10, true, 1.0000453999297625, true)]
    [InlineData("Uniform", 1, 2, -800, true, 1, true)]
    [InlineData("Uniform", 1, 2, -10, true, 1, false)]
    [InlineData("Uniform", 1, 2, -10, true, 0.99999999, false)]
    public void TheQuantileCheckRejectsAWrongEndpointAndAcceptsRoundingToIt(string name, double first, double second, double logProbability, bool lower,
        double y, bool accepted)
    {
        var c = Continuous[name];
        double[] parameters = [first, second];
        var sensitivity = new Sensitivity<IContinuousDistribution, double>(parameters, c.Create, Scale);
        void Check() => CheckQuantile(c.Create(parameters), sensitivity, logProbability, lower, y, DistributionCatalog.Describe(name, parameters));
        if (accepted)
        {
            Check();
        }
        else
        {
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(Check);
        }
    }

    [Theory]
    [MemberData(nameof(DiscreteNames))]
    public void DiscreteIdentitiesHold(string name)
    {
        var c = Discrete[name];
        SampleFixed(Gen.Select(c.Parameters, LogProbabilities, Gen.ULong), Iterations, sample =>
        {
            var (parameters, logProbabilities, seed) = sample;
            var d = c.Create(parameters);
            var sensitivity = new Sensitivity<IDiscreteDistribution, long>(parameters, c.Create, null);
            string context = DistributionCatalog.Describe(name, parameters);

            // 生成した対数確率と逆関数の結果を組にして確かめる。確率が正規化数なら確率を受け取る逆関数も確かめる
            var points = new SortedSet<long>();
            foreach (var (logProbability, lower) in logProbabilities)
            {
                long k = lower ? d.InverseLogCdf(logProbability) : d.InverseLogSf(logProbability);
                CheckQuantile(d, sensitivity, logProbability, lower, k, $"{context}: {(lower ? "InverseLogCdf" : "InverseLogSf")}({logProbability:R}) = {k}");
                points.Add(k);
                points.Add(k == long.MinValue ? k : k - 1);
                points.Add(k == long.MaxValue ? k : k + 1);
                double probability = Math.Exp(logProbability);
                if (probability >= MinNormal && probability < 1)
                {
                    k = lower ? d.InverseCdf(probability) : d.InverseSf(probability);
                    CheckQuantile(d, sensitivity, Math.Log(probability), lower, k, $"{context}: {(lower ? "InverseCdf" : "InverseSf")}({probability:R}) = {k}");
                    points.Add(k);
                }
            }

            // 逆関数によらない内点（標本）も評価点に加え、下の検査で確率から逆関数で元の点に戻ることを確かめる
            var random = new Pcg64DxsmRandom(seed);
            for (int i = 0; i < 3; i++)
            {
                points.Add(d.Sample(random));
            }

            double previousLogCdf = double.NegativeInfinity, previousTolerance = 0;
            foreach (long k in points)
            {
                string at = $"{context} at k = {k}";
                double logPmf = d.LogPmf(k), logCdf = d.LogCdf(k), logSf = d.LogSf(k);
                double pmf = d.Pmf(k), cdf = d.Cdf(k), sf = d.Sf(k);
                Assert.False(double.IsNaN(logPmf) || double.IsNaN(logCdf) || double.IsNaN(logSf) || double.IsNaN(pmf) || double.IsNaN(cdf) || double.IsNaN(sf),
                    $"{at}: NaN (LogPmf {logPmf:R}, LogCdf {logCdf:R}, LogSf {logSf:R}, Pmf {pmf:R}, Cdf {cdf:R}, Sf {sf:R})");
                double kPmf = sensitivity.Of(static (e, j) => e.LogPmf(j), k);
                double kCdf = sensitivity.Of(static (e, j) => e.LogCdf(j), k);
                double kSf = sensitivity.Of(static (e, j) => e.LogSf(j), k);

                CheckComplement(logCdf, logSf, kCdf, kSf, at);
                CheckExponential(pmf, logPmf, kPmf, $"{at}: Pmf and LogPmf");
                CheckExponential(cdf, logCdf, kCdf, $"{at}: Cdf and LogCdf");
                CheckExponential(sf, logSf, kSf, $"{at}: Sf and LogSf");

                // F(k) = F(k - 1) + p(k)、S(k - 1) = S(k) + p(k)
                if (k > d.SupportMinimum && k <= d.SupportMaximum)
                {
                    double previousCdf = d.LogCdf(k - 1), previousSf = d.LogSf(k - 1);
                    double kPrevious = sensitivity.Of(static (e, j) => e.LogCdf(j - 1), k) + sensitivity.Of(static (e, j) => e.LogSf(j - 1), k);
                    CheckRoundTrip(XMath.LogAddExp(previousCdf, logPmf), logCdf, Unit * (1 + Math.Abs(logCdf) + kCdf + kPmf + kPrevious),
                        $"{at}: LogAddExp(LogCdf(k - 1) = {previousCdf:R}, LogPmf(k)) and LogCdf(k)");
                    CheckRoundTrip(XMath.LogAddExp(logSf, logPmf), previousSf, Unit * (1 + Math.Abs(previousSf) + kSf + kPmf + kPrevious),
                        $"{at}: LogAddExp(LogSf(k), LogPmf(k)) and LogSf(k - 1) = {previousSf:R}");
                }

                // 逆関数は定義の不等式を満たす最小の整数を返す（境界の 1 つ手前は許容誤差の範囲で不等式を満たさない）
                if (logCdf < 0 && logCdf > double.NegativeInfinity)
                {
                    double tolerance = Unit * (1 + Math.Abs(logCdf) + kCdf);
                    long j = d.InverseLogCdf(logCdf);
                    Assert.True(d.LogCdf(j) >= logCdf - tolerance && (j == d.SupportMinimum || d.LogCdf(j - 1) < logCdf + tolerance),
                        $"{at}: InverseLogCdf({logCdf:R}) = {j} with LogCdf {d.LogCdf(j):R}");
                }

                if (logSf < 0 && logSf > double.NegativeInfinity)
                {
                    double tolerance = Unit * (1 + Math.Abs(logSf) + kSf);
                    long j = d.InverseLogSf(logSf);
                    Assert.True(d.LogSf(j) <= logSf + tolerance && (j == d.SupportMinimum || d.LogSf(j - 1) > logSf - tolerance),
                        $"{at}: InverseLogSf({logSf:R}) = {j} with LogSf {d.LogSf(j):R}");
                }

                if (cdf > 0 && cdf < 1 && sf > 0 && sf < 1)
                {
                    double tolerance = Unit * (1 + kCdf) * cdf + SubnormalSlack;
                    long j = d.InverseCdf(cdf);
                    Assert.True(d.Cdf(j) >= cdf - tolerance && (j == d.SupportMinimum || d.Cdf(j - 1) < cdf + tolerance),
                        $"{at}: InverseCdf({cdf:R}) = {j} with Cdf {d.Cdf(j):R}");
                    double upperTolerance = Unit * (1 + kSf) * sf + SubnormalSlack;
                    long u = d.InverseSf(sf);
                    Assert.True(d.Sf(u) <= sf + upperTolerance && (u == d.SupportMinimum || d.Sf(u - 1) > sf - upperTolerance),
                        $"{at}: InverseSf({sf:R}) = {u} with Sf {d.Sf(u):R}");
                }

                double monotone = Unit * (1 + Math.Abs(logCdf) + kCdf);
                if (double.IsFinite(monotone) && double.IsFinite(previousTolerance))
                {
                    Assert.True(logCdf >= previousLogCdf - monotone - previousTolerance, $"{at}: LogCdf {logCdf:R} decreased from {previousLogCdf:R}");
                }

                (previousLogCdf, previousTolerance) = (logCdf, monotone);
            }
        });
    }

    [Theory]
    [MemberData(nameof(ContinuousNames))]
    public void ContinuousBatchesWithVaryingParametersMatchSinglePoints(string name)
    {
        var c = Continuous[name];
        SampleFixed(Gen.Select(c.Parameters, Gen.Double[-40, 6.6], Gen.Bool).Array[1, 8], BatchIterations, elements =>
        {
            var distributions = elements.Select(e => c.Create(e.Item1)).ToArray();
            double[] x = [.. elements.Select((e, i) => e.Item3 ? distributions[i].InverseLogCdf(-Math.Exp(e.Item2)) : distributions[i].InverseLogSf(-Math.Exp(e.Item2)))];
            var (logPdf, logCdf, logSf) = c.Batch(Columns(elements.Select(e => e.Item1).ToArray()), x);
            for (int i = 0; i < x.Length; i++)
            {
                string at = $"{DistributionCatalog.Describe(name, elements[i].Item1)} at x = {x[i]:R} (element {i})";
                EqualBits(distributions[i].LogPdf(x[i]), logPdf[i], $"{at}: LogPdf");
                EqualBits(distributions[i].LogCdf(x[i]), logCdf[i], $"{at}: LogCdf");
                EqualBits(distributions[i].LogSf(x[i]), logSf[i], $"{at}: LogSf");
            }
        });
    }

    [Theory]
    [MemberData(nameof(DiscreteNames))]
    public void DiscreteBatchesWithVaryingParametersMatchSinglePoints(string name)
    {
        var c = Discrete[name];
        if (c.Batch is null)
        {
            return;
        }

        SampleFixed(Gen.Select(c.Parameters, Gen.Double[-40, 6.6], Gen.Bool, Gen.Int[-1, 1]).Array[1, 8], BatchIterations, elements =>
        {
            var distributions = elements.Select(e => c.Create(e.Item1)).ToArray();
            long[] k = [.. elements.Select((e, i) =>
            {
                long quantile = e.Item3 ? distributions[i].InverseLogCdf(-Math.Exp(e.Item2)) : distributions[i].InverseLogSf(-Math.Exp(e.Item2));
                return e.Item4 < 0 && quantile > long.MinValue || e.Item4 > 0 && quantile < long.MaxValue ? quantile + e.Item4 : quantile;
            })];
            var (logPmf, logCdf, logSf) = c.Batch(Columns(elements.Select(e => e.Item1).ToArray()), k);
            for (int i = 0; i < k.Length; i++)
            {
                string at = $"{DistributionCatalog.Describe(name, elements[i].Item1)} at k = {k[i]} (element {i})";
                EqualBits(distributions[i].LogPmf(k[i]), logPmf[i], $"{at}: LogPmf");
                EqualBits(distributions[i].LogCdf(k[i]), logCdf[i], $"{at}: LogCdf");
                EqualBits(distributions[i].LogSf(k[i]), logSf[i], $"{at}: LogSf");
            }
        });
    }

    // CsCheck の seed: は最初の反復にしか使われず、2 回目以降の入力は実行ごとに変わる。固定のシードから反復ごとのシードを作り、
    // 毎回同じ入力を確かめる（失敗時のメッセージに出るシードを seed: に渡すと、その反復だけを再現できる）
    private static void SampleFixed<T>(Gen<T> gen, int iterations, Action<T> assert)
    {
        var master = PCG.Parse(Seed);
        for (int i = 0; i < iterations; i++)
        {
            gen.Sample(assert, iter: 1, threads: 1, seed: new PCG(master.Stream, master.Next64()).ToString());
        }
    }

    // 裾の対数確率 -e^u（u ∈ [-40, 6.6]、約 -4e-18〜-735）と、下側・上側のどちらから評価点を求めるか
    private static Gen<(double, bool)[]> LogProbabilities => Gen.Select(Gen.Double[-40, 6.6].Select(u => -Math.Exp(u)), Gen.Bool).Array[6];

    private static Gen<double[]> Powers(double minimum, double maximum) => Gen.Double[minimum, maximum].Select(e => new[] { Math.Pow(2, e) });

    private static Gen<double[]> Powers((double Minimum, double Maximum) first, (double Minimum, double Maximum) second) =>
        Gen.Select(Gen.Double[first.Minimum, first.Maximum], Gen.Double[second.Minimum, second.Maximum]).Select((a, b) => new[] { Math.Pow(2, a), Math.Pow(2, b) });

    private static ScalarSet<double> Set(double[] values) => (ReadOnlyVectorSpan<double>)values;

    private static ScalarSet<long> Counts(double[] values) => (ReadOnlyVectorSpan<long>)values.Select(v => (long)v).ToArray();

    private static double[][] Columns(double[][] rows) =>
        [.. Enumerable.Range(0, rows[0].Length).Select(j => rows.Select(row => row[j]).ToArray())];

    private static double Scale(double x, double factor) => x * factor;

    private static void CheckComplement(double logCdf, double logSf, double kCdf, double kSf, string context)
    {
        double total = XMath.LogAddExp(logCdf, logSf);
        double weighted = Weighted(Math.Exp(logCdf), kCdf) + Weighted(Math.Exp(logSf), kSf);
        if (total == 0 || !double.IsFinite(weighted))
        {
            return;
        }

        Assert.True(Math.Abs(total) <= Unit * (1 + weighted), $"{context}: LogAddExp(LogCdf {logCdf:R}, LogSf {logSf:R}) = {total:R}");
    }

    private static double Weighted(double probability, double sensitivity) => probability == 0 ? 0 : probability * sensitivity;

    private static void CheckExponential(double value, double log, double sensitivity, string context)
    {
        double expected = Math.Exp(log);
        if (value.Equals(expected) || !double.IsFinite(sensitivity))
        {
            return;
        }

        double tolerance = Unit * (1 + Math.Abs(log) + 2 * sensitivity) * expected + SubnormalSlack;
        Assert.True(Math.Abs(value - expected) <= tolerance, $"{context}: {value:R} and exp({log:R}) = {expected:R} differ by more than {tolerance:R}");
    }

    private static void CheckRoundTrip(double actual, double expected, double tolerance, string context)
    {
        if (actual.Equals(expected) || double.IsNaN(tolerance) || double.IsPositiveInfinity(tolerance))
        {
            return;
        }

        Assert.True(Math.Abs(actual - expected) <= tolerance, $"{context}: {actual:R} and {expected:R} differ by more than {tolerance:R}");
    }

    // 逆関数の結果 y が台の範囲内にあり（台の外では両側の点で裾確率が飽和し、パラメータの感度も求められない）、
    // y を相対 Unit（と非正規化数の刻み）だけ外側へ広げた点 y⁻・y⁺ での裾確率が、元の対数確率を許容誤差の範囲で挟むことを確かめる
    // （下側は LogCdf(y⁻) ≤ ln p ≤ LogCdf(y⁺)、上側は LogSf(y⁺) ≤ ln q ≤ LogSf(y⁻)）。評価点の丸めは点の幅で、対数確率とパラメータの丸めは
    // それぞれの点での許容誤差で見込み、2 つの不等式は別々に確かめる。y が台の端なら外側の不等式は自明に成り立ち、内側の点で真の分位点が端の近くにあることを確かめる。
    // 端の近くでは評価点の感度が無限大に近づくので、感度を対数確率の許容誤差に換算すると検査が成り立たなくなる。y = ±∞ なら真の分位点が有限な範囲の外にあることの確認になる
    private static void CheckQuantile(IContinuousDistribution d, Sensitivity<IContinuousDistribution, double> sensitivity, double logProbability, bool lower,
        double y, string context)
    {
        Assert.False(double.IsNaN(y), $"{context}: NaN");
        Assert.True(y >= d.SupportMinimum && y <= d.SupportMaximum, $"{context}: outside the support [{d.SupportMinimum:R}, {d.SupportMaximum:R}]");
        Func<IContinuousDistribution, double, double> tail = lower ? static (e, v) => e.LogCdf(v) : static (e, v) => e.LogSf(v);
        double width = Unit * Math.Abs(y) + SubnormalSlack;
        double below = double.IsFinite(y) ? y - width : Math.BitDecrement(y), above = double.IsFinite(y) ? y + width : Math.BitIncrement(y);
        foreach (bool atMost in (ReadOnlySpan<bool>)[true, false])
        {
            double point = atMost == lower ? below : above, value = tail(d, point);
            double tolerance = Unit * (1 + Math.Abs(logProbability) + sensitivity.OfParameters(tail, point));
            if (tolerance < double.PositiveInfinity)
            {
                Assert.True(atMost ? value <= logProbability + tolerance : value >= logProbability - tolerance,
                    $"{context}: the tail at {point:R} is {value:R}, which is not {(atMost ? "at most" : "at least")} {logProbability:R} within {tolerance:R}");
            }
        }
    }

    // 逆関数の結果 k が台の範囲内にあり、元の対数確率について定義の不等式を許容誤差の範囲で満たす最小の整数であることを確かめる
    // （下側は LogCdf(k) ≥ ln p > LogCdf(k - 1)、上側は LogSf(k) ≤ ln q < LogSf(k - 1)）。許容誤差はそれぞれの点で求め、台の端では片側だけを確かめる
    private static void CheckQuantile(IDiscreteDistribution d, Sensitivity<IDiscreteDistribution, long> sensitivity, double logProbability, bool lower,
        long k, string context)
    {
        Assert.True(k >= d.SupportMinimum && k <= d.SupportMaximum, $"{context}: outside the support [{d.SupportMinimum}, {d.SupportMaximum}]");
        Func<IDiscreteDistribution, long, double> tail = lower ? static (e, j) => e.LogCdf(j) : static (e, j) => e.LogSf(j);
        double at = tail(d, k), tolerance = Unit * (1 + Math.Abs(logProbability) + sensitivity.Of(tail, k));
        bool reaches = k == d.SupportMaximum || !(tolerance < double.PositiveInfinity)
            || (lower ? at >= logProbability - tolerance : at <= logProbability + tolerance);
        Assert.True(reaches, $"{context}: the tail at k is {at:R}, which does not reach {logProbability:R} within {tolerance:R}");
        if (k > d.SupportMinimum)
        {
            double previous = tail(d, k - 1), previousTolerance = Unit * (1 + Math.Abs(logProbability) + sensitivity.Of(tail, k - 1));
            bool smallest = !(previousTolerance < double.PositiveInfinity)
                || (lower ? previous < logProbability + previousTolerance : previous > logProbability - previousTolerance);
            Assert.True(smallest, $"{context}: the tail at k - 1 is {previous:R}, which already reaches {logProbability:R} within {previousTolerance:R}");
        }
    }

    // 内点 x の裾確率（対数と確率の両方）から逆関数で x に戻ることを、逆関数の条件数 (1 + κ_θ)/κ_x に比例する相対誤差で確かめる。
    // κ_x は評価点、κ_θ はパラメータに対する対数確率の感度。確率が 0・1 に飽和する側や κ_x = 0 の点は省く
    private static void CheckRecovery(IContinuousDistribution d, Sensitivity<IContinuousDistribution, double> sensitivity, double x, string context)
    {
        foreach (bool lower in (ReadOnlySpan<bool>)[true, false])
        {
            Func<IContinuousDistribution, double, double> tail = lower ? static (e, v) => e.LogCdf(v) : static (e, v) => e.LogSf(v);
            double logProbability = tail(d, x);
            double kPoint = sensitivity.OfPoint(tail, x);
            double relative = Unit * (1 + (1 + sensitivity.OfParameters(tail, x)) / kPoint);
            if (!(logProbability < 0) || double.IsNegativeInfinity(logProbability) || !(relative < double.PositiveInfinity))
            {
                continue;
            }

            double tolerance = relative * Math.Abs(x) + SubnormalSlack;
            double y = lower ? d.InverseLogCdf(logProbability) : d.InverseLogSf(logProbability);
            Assert.True(Math.Abs(y - x) <= tolerance,
                $"{context}: {(lower ? "InverseLogCdf" : "InverseLogSf")}({logProbability:R}) = {y:R} differs by more than {tolerance:R}");
            double probability = Math.Exp(logProbability);
            if (probability >= MinNormal)
            {
                y = lower ? d.InverseCdf(probability) : d.InverseSf(probability);
                Assert.True(Math.Abs(y - x) <= tolerance,
                    $"{context}: {(lower ? "InverseCdf" : "InverseSf")}({probability:R}) = {y:R} differs by more than {tolerance:R}");
            }
        }
    }

    private static void EqualBits(double expected, double actual, string context) =>
        Assert.True(BitConverter.DoubleToInt64Bits(expected) == BitConverter.DoubleToInt64Bits(actual), $"{context}: single {expected:R}, batch {actual:R}");

    // 対数確率 F の感度 |x ∂F/∂x| + Σ|θ ∂F/∂θ| を、評価点とパラメータを相対 2⁻²⁰ ずらした中心差分で見積もる。
    // パラメータの範囲外になる向きのずれや、評価点が台の外に出るパラメータのずれは片側差分にし、評価できなければ ∞（その検査を省く）とする
    private sealed class Sensitivity<TDistribution, TValue>
        where TDistribution : class
    {
        private readonly TDistribution center;
        private readonly List<(TDistribution Lower, TDistribution Upper, double Width)> shifted = [];
        private readonly Func<TValue, double, TValue>? scale;

        public Sensitivity(double[] parameters, Func<double[], TDistribution> create, Func<TValue, double, TValue>? scale)
        {
            center = create(parameters);
            this.scale = scale;
            for (int i = 0; i < parameters.Length; i++)
            {
                if (parameters[i] == 0 || !double.IsFinite(parameters[i]))
                {
                    continue;
                }

                TDistribution? lower = TryCreate(parameters, i, 1 - Step, create);
                TDistribution? upper = TryCreate(parameters, i, 1 + Step, create);
                double width = (lower is null ? 0 : Step) + (upper is null ? 0 : Step);
                if (width > 0)
                {
                    shifted.Add((lower ?? center, upper ?? center, width));
                }
            }
        }

        public double Of(Func<TDistribution, TValue, double> function, TValue x) => OfPoint(function, x) + OfParameters(function, x);

        // 評価点に対する感度 |x ∂F/∂x|
        public double OfPoint(Func<TDistribution, TValue, double> function, TValue x)
        {
            if (scale is null)
            {
                return 0;
            }

            double below = function(center, scale(x, 1 - Step)), above = function(center, scale(x, 1 + Step));
            double result = below.Equals(above) ? 0 : Math.Abs((above - below) / (2 * Step));
            return double.IsNaN(result) ? double.PositiveInfinity : result;
        }

        // パラメータに対する感度 Σ|θ ∂F/∂θ|。台の端を動かすパラメータでは、ずらした一方で評価点が台の外に出て対数確率が −∞ になるので、
        // 評価点が台の内側にあれば中心と有限な側の片側差分にする
        public double OfParameters(Func<TDistribution, TValue, double> function, TValue x)
        {
            double total = 0, value = function(center, x);
            foreach (var (lower, upper, width) in shifted)
            {
                double low = function(lower, x), high = function(upper, x);
                if (low.Equals(high))
                {
                    continue;
                }

                if (double.IsFinite(low) && double.IsFinite(high))
                {
                    total += Math.Abs((high - low) / width);
                }
                else if (width == 2 * Step && double.IsFinite(value) && (double.IsNegativeInfinity(low) ? double.IsFinite(high) : double.IsNegativeInfinity(high) && double.IsFinite(low)))
                {
                    total += Math.Abs(((double.IsFinite(low) ? low : high) - value) / Step);
                }
                else
                {
                    return double.PositiveInfinity;
                }
            }

            return double.IsNaN(total) ? double.PositiveInfinity : total;
        }

        private static TDistribution? TryCreate(double[] parameters, int index, double factor, Func<double[], TDistribution> create)
        {
            var copy = (double[])parameters.Clone();
            copy[index] *= factor;
            try
            {
                return create(copy);
            }
            catch (ArgumentException)
            {
                return null;
            }
        }
    }
}
