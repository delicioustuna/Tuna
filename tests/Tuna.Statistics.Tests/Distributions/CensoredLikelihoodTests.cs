using System.Globalization;
using Numerics = System.Numerics;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;
using Tuna.Statistics.Distributions;

namespace Tuna.Tests.Statistics;

// 打ち切りデータ向けの一括 LogCdf・LogSf と区間確率の対数のテスト。区間確率の参照値は
// tools/DistributionReferences/generate_interval_references.py が IntervalReferences.Generated.cs に書き出す。
public class CensoredLikelihoodTests
{
    private static readonly double[] RealLimits = [double.NegativeInfinity, -double.MaxValue, double.NaN, double.MaxValue, double.PositiveInfinity];
    private static readonly double[] PositiveLimits = [-1, 0, double.NaN, double.Epsilon, double.PositiveInfinity];
    private static readonly double[] UnitLimits = [-1, 0, double.NaN, 1, 2];
    private static readonly long[] CountLimits = [long.MinValue, 0, 1, 9, long.MaxValue];

    private static readonly Dictionary<string, ContinuousCase> Continuous = new()
    {
        [nameof(NormalDistribution)] = new([-0.4, 1.2], 0, [-2.5, -0.3, 0.4, 3.1], RealLimits, static p => new NormalDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? NormalDistribution.LogSf(p[0], p[1], x) : NormalDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? NormalDistribution.LogSf(p[0], p[1], x) : NormalDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? NormalDistribution.LogSfPointwise(p[0], p[1], x) : NormalDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => NormalDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => NormalDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => NormalDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new NormalDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new NormalDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new NormalDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
        [nameof(StudentTDistribution)] = new([4.3, -0.4, 1.2], 1, [-2.5, -0.3, 0.4, 3.1], RealLimits, static p => new StudentTDistribution(p[0], p[1], p[2]),
            static (p, x, upper) => upper ? StudentTDistribution.LogSf(p[0], p[1], p[2], x) : StudentTDistribution.LogCdf(p[0], p[1], p[2], x),
            static (p, x, upper) => upper ? StudentTDistribution.LogSf(p[0], p[1], p[2], x) : StudentTDistribution.LogCdf(p[0], p[1], p[2], x),
            static (p, x, upper) => upper ? StudentTDistribution.LogSfPointwise(p[0], p[1], p[2], x) : StudentTDistribution.LogCdfPointwise(p[0], p[1], p[2], x),
            new(static (p, l, u) => StudentTDistribution.LogIntervalProbability(p[0], p[1], p[2], l, u),
                static (p, l, u) => StudentTDistribution.LogIntervalProbability(p[0], p[1], p[2], l, u),
                static (p, l, u) => StudentTDistribution.LogIntervalProbabilityPointwise(p[0], p[1], p[2], l, u),
                static (p, l, u) => new StudentTDistribution(p[0], p[1], p[2]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new StudentTDistribution(p[0], p[1], p[2]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new StudentTDistribution(p[0], p[1], p[2]).LogIntervalProbability(l, u))),
        [nameof(CauchyDistribution)] = new([-0.4, 1.2], 0, [-2.5, -0.3, 0.4, 3.1], RealLimits, static p => new CauchyDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? CauchyDistribution.LogSf(p[0], p[1], x) : CauchyDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? CauchyDistribution.LogSf(p[0], p[1], x) : CauchyDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? CauchyDistribution.LogSfPointwise(p[0], p[1], x) : CauchyDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => CauchyDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => CauchyDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => CauchyDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new CauchyDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new CauchyDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new CauchyDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
        [nameof(GammaDistribution)] = new([1.4, 1.2], 0, [0.2, 0.9, 1.6, 4.5], PositiveLimits, static p => new GammaDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? GammaDistribution.LogSf(p[0], p[1], x) : GammaDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? GammaDistribution.LogSf(p[0], p[1], x) : GammaDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? GammaDistribution.LogSfPointwise(p[0], p[1], x) : GammaDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => GammaDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => GammaDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => GammaDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new GammaDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new GammaDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new GammaDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
        [nameof(InverseGammaDistribution)] = new([1.4, 1.2], 0, [0.2, 0.9, 1.6, 4.5], PositiveLimits, static p => new InverseGammaDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? InverseGammaDistribution.LogSf(p[0], p[1], x) : InverseGammaDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? InverseGammaDistribution.LogSf(p[0], p[1], x) : InverseGammaDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? InverseGammaDistribution.LogSfPointwise(p[0], p[1], x) : InverseGammaDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => InverseGammaDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => InverseGammaDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => InverseGammaDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new InverseGammaDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new InverseGammaDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new InverseGammaDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
        [nameof(ChiSquaredDistribution)] = new([3.4], 0, [0.5, 2.0, 3.5, 9.0], PositiveLimits, static p => new ChiSquaredDistribution(p[0]),
            static (p, x, upper) => upper ? ChiSquaredDistribution.LogSf(p[0], x) : ChiSquaredDistribution.LogCdf(p[0], x),
            static (p, x, upper) => upper ? ChiSquaredDistribution.LogSf(p[0], x) : ChiSquaredDistribution.LogCdf(p[0], x),
            static (p, x, upper) => upper ? ChiSquaredDistribution.LogSfPointwise(p[0], x) : ChiSquaredDistribution.LogCdfPointwise(p[0], x),
            new(static (p, l, u) => ChiSquaredDistribution.LogIntervalProbability(p[0], l, u),
                static (p, l, u) => ChiSquaredDistribution.LogIntervalProbability(p[0], l, u),
                static (p, l, u) => ChiSquaredDistribution.LogIntervalProbabilityPointwise(p[0], l, u),
                static (p, l, u) => new ChiSquaredDistribution(p[0]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new ChiSquaredDistribution(p[0]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new ChiSquaredDistribution(p[0]).LogIntervalProbability(l, u))),
        [nameof(BetaDistribution)] = new([1.4, 2.2], 3, [0.05, 0.3, 0.55, 0.9], UnitLimits, static p => new BetaDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? BetaDistribution.LogSf(p[0], p[1], x) : BetaDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? BetaDistribution.LogSf(p[0], p[1], x) : BetaDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? BetaDistribution.LogSfPointwise(p[0], p[1], x) : BetaDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => BetaDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => BetaDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => BetaDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new BetaDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new BetaDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new BetaDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
        [nameof(ExponentialDistribution)] = new([1.4], 0, [0.1, 0.4, 0.9, 2.5], PositiveLimits, static p => new ExponentialDistribution(p[0]),
            static (p, x, upper) => upper ? ExponentialDistribution.LogSf(p[0], x) : ExponentialDistribution.LogCdf(p[0], x),
            static (p, x, upper) => upper ? ExponentialDistribution.LogSf(p[0], x) : ExponentialDistribution.LogCdf(p[0], x),
            static (p, x, upper) => upper ? ExponentialDistribution.LogSfPointwise(p[0], x) : ExponentialDistribution.LogCdfPointwise(p[0], x),
            new(static (p, l, u) => ExponentialDistribution.LogIntervalProbability(p[0], l, u),
                static (p, l, u) => ExponentialDistribution.LogIntervalProbability(p[0], l, u),
                static (p, l, u) => ExponentialDistribution.LogIntervalProbabilityPointwise(p[0], l, u),
                static (p, l, u) => new ExponentialDistribution(p[0]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new ExponentialDistribution(p[0]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new ExponentialDistribution(p[0]).LogIntervalProbability(l, u))),
        [nameof(LogisticDistribution)] = new([-0.4, 1.2], 0, [-2.5, -0.3, 0.4, 3.1], RealLimits, static p => new LogisticDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? LogisticDistribution.LogSf(p[0], p[1], x) : LogisticDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? LogisticDistribution.LogSf(p[0], p[1], x) : LogisticDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? LogisticDistribution.LogSfPointwise(p[0], p[1], x) : LogisticDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => LogisticDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => LogisticDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => LogisticDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new LogisticDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new LogisticDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new LogisticDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
        [nameof(LaplaceDistribution)] = new([-0.4, 1.2], 0, [-2.5, -0.3, 0.4, 3.1], RealLimits, static p => new LaplaceDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? LaplaceDistribution.LogSf(p[0], p[1], x) : LaplaceDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? LaplaceDistribution.LogSf(p[0], p[1], x) : LaplaceDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? LaplaceDistribution.LogSfPointwise(p[0], p[1], x) : LaplaceDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => LaplaceDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => LaplaceDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => LaplaceDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new LaplaceDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new LaplaceDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new LaplaceDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
        [nameof(GumbelDistribution)] = new([-0.4, 1.2], 0, [-2.5, -0.3, 0.4, 3.1], RealLimits, static p => new GumbelDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? GumbelDistribution.LogSf(p[0], p[1], x) : GumbelDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? GumbelDistribution.LogSf(p[0], p[1], x) : GumbelDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? GumbelDistribution.LogSfPointwise(p[0], p[1], x) : GumbelDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => GumbelDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => GumbelDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => GumbelDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new GumbelDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new GumbelDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new GumbelDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
        [nameof(WeibullDistribution)] = new([1.4, 1.2], 0, [0.2, 0.9, 1.6, 4.5], PositiveLimits, static p => new WeibullDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? WeibullDistribution.LogSf(p[0], p[1], x) : WeibullDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? WeibullDistribution.LogSf(p[0], p[1], x) : WeibullDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? WeibullDistribution.LogSfPointwise(p[0], p[1], x) : WeibullDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => WeibullDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => WeibullDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => WeibullDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new WeibullDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new WeibullDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new WeibullDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
        [nameof(UniformDistribution)] = new([0, 1], 0, [0.1, 0.35, 0.6, 0.85], UnitLimits, static p => new UniformDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? UniformDistribution.LogSf(p[0], p[1], x) : UniformDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? UniformDistribution.LogSf(p[0], p[1], x) : UniformDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? UniformDistribution.LogSfPointwise(p[0], p[1], x) : UniformDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => UniformDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => UniformDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => UniformDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new UniformDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new UniformDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new UniformDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
        [nameof(LogNormalDistribution)] = new([-0.4, 1.2], 0, [0.2, 0.9, 1.6, 4.5], PositiveLimits, static p => new LogNormalDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? LogNormalDistribution.LogSf(p[0], p[1], x) : LogNormalDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? LogNormalDistribution.LogSf(p[0], p[1], x) : LogNormalDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? LogNormalDistribution.LogSfPointwise(p[0], p[1], x) : LogNormalDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => LogNormalDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => LogNormalDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => LogNormalDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new LogNormalDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new LogNormalDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new LogNormalDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
        [nameof(FDistribution)] = new([3.4, 5.2], 3, [0.2, 0.9, 1.6, 4.5], PositiveLimits, static p => new FDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? FDistribution.LogSf(p[0], p[1], x) : FDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? FDistribution.LogSf(p[0], p[1], x) : FDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? FDistribution.LogSfPointwise(p[0], p[1], x) : FDistribution.LogCdfPointwise(p[0], p[1], x),
            new(static (p, l, u) => FDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => FDistribution.LogIntervalProbability(p[0], p[1], l, u),
                static (p, l, u) => FDistribution.LogIntervalProbabilityPointwise(p[0], p[1], l, u),
                static (p, l, u) => new FDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (p, l, u, destination) => new FDistribution(p[0], p[1]).LogIntervalProbability(l, u, destination),
                static (p, l, u) => new FDistribution(p[0], p[1]).LogIntervalProbability(l, u))),
    };

    private static readonly Dictionary<string, DiscreteCase> Discrete = new()
    {
        [nameof(BernoulliDistribution)] = new([0.4], 0, [0, 1, 0, 1], CountLimits, static p => new BernoulliDistribution(p[0]),
            static (p, x, upper) => upper ? BernoulliDistribution.LogSf(p[0], x) : BernoulliDistribution.LogCdf(p[0], x),
            static (p, x, upper) => upper ? BernoulliDistribution.LogSf(p[0], x) : BernoulliDistribution.LogCdf(p[0], x),
            static (p, x, upper) => upper ? BernoulliDistribution.LogSfPointwise(p[0], x) : BernoulliDistribution.LogCdfPointwise(p[0], x)),
        [nameof(PoissonDistribution)] = new([2.4], 0, [0, 2, 3, 6], CountLimits, static p => new PoissonDistribution(p[0]),
            static (p, x, upper) => upper ? PoissonDistribution.LogSf(p[0], x) : PoissonDistribution.LogCdf(p[0], x),
            static (p, x, upper) => upper ? PoissonDistribution.LogSf(p[0], x) : PoissonDistribution.LogCdf(p[0], x),
            static (p, x, upper) => upper ? PoissonDistribution.LogSfPointwise(p[0], x) : PoissonDistribution.LogCdfPointwise(p[0], x)),
        [nameof(GeometricDistribution)] = new([0.4], 0, [0, 2, 3, 6], CountLimits, static p => new GeometricDistribution(p[0]),
            static (p, x, upper) => upper ? GeometricDistribution.LogSf(p[0], x) : GeometricDistribution.LogCdf(p[0], x),
            static (p, x, upper) => upper ? GeometricDistribution.LogSf(p[0], x) : GeometricDistribution.LogCdf(p[0], x),
            static (p, x, upper) => upper ? GeometricDistribution.LogSfPointwise(p[0], x) : GeometricDistribution.LogCdfPointwise(p[0], x)),
        [nameof(BinomialDistribution)] = new([0.4], 0, [0, 2, 3, 6], CountLimits, static p => new BinomialDistribution(9, p[0]),
            static (p, x, upper) => upper ? BinomialDistribution.LogSf(9, p[0], x) : BinomialDistribution.LogCdf(9, p[0], x),
            static (p, x, upper) => upper ? BinomialDistribution.LogSf(9, p[0], x) : BinomialDistribution.LogCdf(9, p[0], x),
            static (p, x, upper) => upper ? BinomialDistribution.LogSfPointwise(9, p[0], x) : BinomialDistribution.LogCdfPointwise(9, p[0], x)),
        [nameof(NegativeBinomialDistribution)] = new([2.4, 0.4], 1, [0, 2, 3, 6], CountLimits, static p => new NegativeBinomialDistribution(p[0], p[1]),
            static (p, x, upper) => upper ? NegativeBinomialDistribution.LogSf(p[0], p[1], x) : NegativeBinomialDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? NegativeBinomialDistribution.LogSf(p[0], p[1], x) : NegativeBinomialDistribution.LogCdf(p[0], p[1], x),
            static (p, x, upper) => upper ? NegativeBinomialDistribution.LogSfPointwise(p[0], p[1], x) : NegativeBinomialDistribution.LogCdfPointwise(p[0], p[1], x)),
    };

    public static TheoryData<string> ContinuousNames => [.. Continuous.Keys];

    public static TheoryData<string, bool> ContinuousTails() => Tails(Continuous.Keys);

    public static TheoryData<string, bool> DiscreteTails() => Tails(Discrete.Keys);

    public static TheoryData<int, string> References()
    {
        var data = new TheoryData<int, string>();
        for (int i = 0; i < IntervalReferences.Cases.Length; i++)
        {
            var c = IntervalReferences.Cases[i];
            string limits = string.Create(CultureInfo.InvariantCulture, $"({c.Lower:R}, {c.Upper:R})");
            data.Add(i, $"{DistributionCatalog.Describe(c.Distribution, c.Parameters)}.LogIntervalProbability{limits}");
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(ContinuousTails))]
    public void ContinuousTailBatchesMatchSingleObservations(string name, bool upper)
    {
        var c = Continuous[name];
        int last = c.Parameters.Length - 1;
        (double[] Data, int Shared, bool FiniteDifferences)[] runs =
            [(c.Points, -1, true), (c.Points, last, false), (c.Boundaries, -1, false), (c.Boundaries, last, false)];
        foreach (var (data, shared, finiteDifferences) in runs)
        {
            var observations = new Vector<double>(data);
            CheckBatch(c.Parameters, c.Constants, data.Length, shared, finiteDifferences,
                (nodes, i) => c.Single(nodes, data[i], upper),
                (p, i) => Tail(c.Create(p), data[i], upper),
                inputs => c.Sum(inputs, observations, upper),
                inputs => c.Pointwise(inputs, observations, upper));
        }

        var tape = new Tape();
        ScalarNode[] constants = [.. c.Parameters.Select(static v => (ScalarNode)v)];
        foreach (double x in c.Points)
        {
            tape.Reset();
            var variate = tape.Leaf(x);
            tape.Backward(c.Single(constants, variate, upper));
            CheckFiniteDifference(v => c.Single(constants, v, upper).Value, x, tape.GetGradient(variate));
        }

        var points = new Vector<double>(c.Points);
        CheckRules(c.Parameters, c.Constants, points.Length,
            (inputs, empty) => c.Sum(inputs, empty ? default(ReadOnlyVectorSpan<double>) : points, upper),
            (inputs, empty) => c.Pointwise(inputs, empty ? default(ReadOnlyVectorSpan<double>) : points, upper));
    }

    [Theory]
    [MemberData(nameof(DiscreteTails))]
    public void DiscreteTailBatchesMatchSingleObservations(string name, bool upper)
    {
        var c = Discrete[name];
        int last = c.Parameters.Length - 1;
        (long[] Data, int Shared, bool FiniteDifferences)[] runs =
            [(c.Points, -1, true), (c.Points, last, false), (c.Boundaries, -1, false), (c.Boundaries, last, false)];
        foreach (var (data, shared, finiteDifferences) in runs)
        {
            var observations = new Vector<long>(data);
            CheckBatch(c.Parameters, c.Constants, data.Length, shared, finiteDifferences,
                (nodes, i) => c.Single(nodes, data[i], upper),
                (p, i) => Tail(c.Create(p), data[i], upper),
                inputs => c.Sum(inputs, observations, upper),
                inputs => c.Pointwise(inputs, observations, upper));
        }

        var points = new Vector<long>(c.Points);
        CheckRules(c.Parameters, c.Constants, points.Length,
            (inputs, empty) => c.Sum(inputs, empty ? default(ReadOnlyVectorSpan<long>) : points, upper),
            (inputs, empty) => c.Pointwise(inputs, empty ? default(ReadOnlyVectorSpan<long>) : points, upper));
    }

    [Theory]
    [MemberData(nameof(ContinuousNames))]
    public void IntervalBatchesMatchSingleIntervals(string name)
    {
        var c = Continuous[name];
        double[] x = c.Points, b = c.Boundaries;
        const double Infinity = double.PositiveInfinity;
        (double Lower, double Upper)[] smooth = [(x[0], x[1]), (x[1], x[2]), (x[2], x[3]), (x[0], x[3]), (-Infinity, x[1]), (x[2], Infinity)];
        (double Lower, double Upper)[] edges = [(-Infinity, Infinity), (x[1], x[1]), (b[0], x[2]), (x[1], b[^1]), (b[0], b[1]), (b[^2], b[^1])];
        (double Lower, double Upper)[] invalid = [(x[2], x[1]), (double.NaN, x[1]), (x[0], double.NaN), (double.NaN, double.NaN)];
        int last = c.Parameters.Length - 1;
        foreach (var (intervals, finiteDifferences) in new[] { (smooth, true), (edges, false), (invalid, false) })
        {
            CheckIntervals(c, intervals, shared: -1, finiteDifferences);
            CheckIntervals(c, intervals, shared: last, finiteDifferences: false);
        }

        // 区間の端点についての微分（一括 API の端点は定数なので単点 API で確かめる）。
        var tape = new Tape();
        ScalarNode[] constants = [.. c.Parameters.Select(static v => (ScalarNode)v)];
        foreach (var (l, u) in smooth)
        {
            tape.Reset();
            var lower = tape.Leaf(l);
            var upper = tape.Leaf(u);
            tape.Backward(c.Interval.Single(constants, lower, upper));
            CheckFiniteDifference(v => c.Interval.Plain(c.Parameters, v, u), l, tape.GetGradient(lower));
            CheckFiniteDifference(v => c.Interval.Plain(c.Parameters, l, v), u, tape.GetGradient(upper));
        }

        var lowerLimits = new Vector<double>([.. smooth.Select(static v => v.Lower)]);
        var upperLimits = new Vector<double>([.. smooth.Select(static v => v.Upper)]);
        CheckRules(c.Parameters, c.Constants, smooth.Length,
            (inputs, empty) => empty ? c.Interval.Sum(inputs, default, default) : c.Interval.Sum(inputs, lowerLimits, upperLimits),
            (inputs, empty) => empty ? c.Interval.Pointwise(inputs, default, default) : c.Interval.Pointwise(inputs, lowerLimits, upperLimits));
    }

    [Theory]
    [MemberData(nameof(ContinuousNames))]
    public void IntervalLimitsReduceToTheTails(string name)
    {
        var c = Continuous[name];
        double[] p = c.Parameters;
        var distribution = c.Create(p);
        foreach (double x in c.Points.Concat(c.Boundaries))
        {
            Close(distribution.LogCdf(x), c.Interval.Plain(p, double.NegativeInfinity, x), 1e-15);
            Close(distribution.LogSf(x), c.Interval.Plain(p, x, double.PositiveInfinity), 1e-15);
            Assert.Equal(double.IsNaN(x) ? double.NaN : double.NegativeInfinity, c.Interval.Plain(p, x, x));
            Assert.Equal(double.NaN, c.Interval.Plain(p, double.NaN, x));
            Assert.Equal(double.NaN, c.Interval.Plain(p, x, double.NaN));
        }

        Assert.Equal(0, c.Interval.Plain(p, double.NegativeInfinity, double.PositiveInfinity));
        Assert.Equal(double.NaN, c.Interval.Plain(p, c.Points[2], c.Points[1]));

        // 片側が無限大の区間は、値も勾配も対応する裾と一致する。
        var tape = new Tape();
        foreach (double x in c.Points)
        {
            tape.Reset();
            ScalarNode[] nodes = [.. p.Select((v, j) => IsConstant(c.Constants, j) ? (ScalarNode)v : tape.Leaf(v))];
            var variate = tape.Leaf(x);
            var lowerTail = c.Interval.Single(nodes, double.NegativeInfinity, variate) - c.Single(nodes, variate, false);
            var upperTail = c.Interval.Single(nodes, variate, double.PositiveInfinity) - c.Single(nodes, variate, true);
            var whole = c.Interval.Single(nodes, double.NegativeInfinity, double.PositiveInfinity);
            Close(0, lowerTail.Value);
            Close(0, upperTail.Value);
            Assert.Equal(0, whole.Value);
            tape.Backward(lowerTail + 2 * upperTail + 3 * whole);
            Close(0, tape.GetGradient(variate));
            for (int j = 0; j < nodes.Length; j++)
            {
                if (!IsConstant(c.Constants, j))
                {
                    Close(0, tape.GetGradient(nodes[j]));
                }
            }
        }

        // 空の区間は勾配が 0、NaN の端点や l > u の区間は値も勾配も NaN になる。
        tape.Reset();
        ScalarNode[] leaves = [.. p.Select((v, j) => IsConstant(c.Constants, j) ? (ScalarNode)v : tape.Leaf(v))];
        var point = tape.Leaf(c.Points[1]);
        var empty = c.Interval.Single(leaves, point, point);
        Assert.Equal(double.NegativeInfinity, empty.Value);
        if (empty.RequiresGradient)
        {
            tape.Backward(empty);
            Assert.Equal(0, tape.GetGradient(point));
            Assert.All(leaves.Where((_, j) => !IsConstant(c.Constants, j)), leaf => Assert.Equal(0, tape.GetGradient(leaf)));
        }

        tape.Reset();
        leaves = [.. p.Select((v, j) => IsConstant(c.Constants, j) ? (ScalarNode)v : tape.Leaf(v))];
        var reversed = c.Interval.Single(leaves, tape.Leaf(c.Points[2]), tape.Leaf(c.Points[1]));
        Assert.Equal(double.NaN, reversed.Value);
        if (reversed.RequiresGradient)
        {
            tape.Backward(reversed);
            Assert.All(leaves.Where((_, j) => !IsConstant(c.Constants, j)), leaf => Assert.Equal(double.NaN, tape.GetGradient(leaf)));
        }
    }

    [Theory]
    [MemberData(nameof(ContinuousNames))]
    public void PlainIntervalBatchesMatchSingleIntervals(string name)
    {
        var c = Continuous[name];
        double[] p = c.Parameters, x = c.Points;
        var lower = new Vector<double>([x[0], x[1], double.NegativeInfinity, x[2], double.NaN, x[3], c.Boundaries[0]]);
        var upper = new Vector<double>([x[1], x[3], x[1], double.PositiveInfinity, x[3], x[0], c.Boundaries[^1]]);
        double[] expected = [.. Enumerable.Range(0, lower.Length).Select(i => c.Interval.Plain(p, lower[i], upper[i]))];
        Assert.Equal(expected, c.Interval.PlainCreate(p, lower, upper).ToArray());
        var destination = new Vector<double>(lower.Length);
        c.Interval.PlainInto(p, lower, upper, destination);
        Assert.Equal(expected, destination.ToArray());
        var inPlace = new Vector<double>(lower.ToArray());
        c.Interval.PlainInto(p, inPlace, upper, inPlace);
        Assert.Equal(expected, inPlace.ToArray());
        Assert.Empty(c.Interval.PlainCreate(p, default, default).ToArray());

        var storage = new Vector<double>([.. lower.ToArray(), 0]);
        Assert.Throws<ArgumentException>("destination", () => c.Interval.PlainInto(p, storage.AsSpan()[..^1], upper, storage.AsSpan()[1..]));
        var shortUpper = new Vector<double>([x[1], x[3]]);
        Assert.Throws<ArgumentException>("upperLimits", () => c.Interval.PlainCreate(p, lower, shortUpper));
        Assert.Throws<ArgumentException>("upperLimits", () => c.Interval.PlainInto(p, lower, shortUpper, destination));
        Assert.Throws<ArgumentException>("destination", () => c.Interval.PlainInto(p, lower, upper, new Vector<double>(2)));

        var tape = new Tape();
        ScalarSetNode<double>[] inputs = [.. p.Select(static v => (ScalarSetNode<double>)v)];
        inputs[0] = Node(tape, c.Constants, 0, Vector<double>.Generate(lower.Length, _ => p[0]));
        Assert.Throws<ArgumentException>("upperLimits", () => c.Interval.Sum(inputs, lower, shortUpper));
        Assert.Throws<ArgumentException>("upperLimits", () => c.Interval.Pointwise(inputs, lower, shortUpper));
        var values = c.Interval.Pointwise(inputs, lower, upper);
        Assert.Equal(expected, values.Value.ToArray());

        ScalarSetNode<double>[] scalars = [.. p.Select(static v => (ScalarSetNode<double>)v)];
        Assert.Throws<ArgumentException>(() => c.Interval.Pointwise(scalars, lower, upper));
        Assert.Throws<ArgumentException>(() => c.Pointwise(scalars, lower, false));

        // 端点が NaN や l > u でも、分布パラメータは検証する。
        ScalarNode[] invalid = [.. p.Select(static v => (ScalarNode)v)];
        invalid[0] = double.NaN;
        Assert.Throws<DistributionParameterOutOfRangeException>(() => c.Interval.Single(invalid, double.NaN, double.NaN));
        Assert.Throws<DistributionParameterOutOfRangeException>(() => c.Interval.Single(invalid, x[2], x[1]));
        Assert.Throws<DistributionParameterOutOfRangeException>(() => c.Interval.Single(invalid, x[1], x[1]));
    }

    [Theory]
    [MemberData(nameof(References))]
    public void IntervalsMatchMpmathReferences(int index, string description)
    {
        var c = IntervalReferences.Cases[index];
        var apis = Continuous[c.Distribution + "Distribution"].Interval;
        double actual = apis.Plain(c.Parameters, c.Lower, c.Upper);
        DistributionAssert.Close(c.Expected, actual, c.Tolerance, description);
        ScalarNode[] constants = [.. c.Parameters.Select(static v => (ScalarNode)v)];
        Assert.Equal(actual, apis.Single(constants, c.Lower, c.Upper).Value);
    }

    [Fact]
    public void FarTailIntervalGradientsMatchFiniteDifferences()
    {
        (string Name, double[] Parameters, double Lower, double Upper)[] cases =
        [
            (nameof(NormalDistribution), [0, 1], 40, 41), (nameof(NormalDistribution), [0, 1], -41, -40),
            (nameof(NormalDistribution), [0.3, 2], -2000, -1990), (nameof(GumbelDistribution), [0, 1], -7, -6.8),
            (nameof(GumbelDistribution), [0, 1], 800, 900), (nameof(LogisticDistribution), [0, 1], -800, -750),
            (nameof(LaplaceDistribution), [0, 1], 750, 800), (nameof(ExponentialDistribution), [1.4], 600, 650),
            (nameof(GammaDistribution), [1.4, 1.2], 1000, 1100), (nameof(InverseGammaDistribution), [2, 1], 1e-3, 1.2e-3),
            (nameof(StudentTDistribution), [4.3, 0, 1], 1e80, 1e81), (nameof(StudentTDistribution), [4.3, 0, 1], -1e81, -1e80),
            (nameof(BetaDistribution), [1.4, 2.2], 1e-300, 2e-300), (nameof(WeibullDistribution), [1.4, 1.2], 300, 310),
            (nameof(LogNormalDistribution), [-0.4, 1.2], 1e20, 1e21), (nameof(FDistribution), [3.4, 5.2], 1e150, 1e151),
        ];
        var tape = new Tape();
        foreach (var (name, p, l, u) in cases)
        {
            var c = Continuous[name];
            double value = c.Interval.Plain(p, l, u);
            Assert.True(double.IsFinite(value), $"{name} ({l}, {u}): {value}");
            tape.Reset();
            ScalarNode[] nodes = [.. p.Select((v, j) => IsConstant(c.Constants, j) ? (ScalarNode)v : tape.Leaf(v))];
            var lower = tape.Leaf(l);
            var upper = tape.Leaf(u);
            var interval = c.Interval.Single(nodes, lower, upper);
            Assert.Equal(value, interval.Value);
            tape.Backward(interval);
            CheckFiniteDifference(v => c.Interval.Plain(p, v, u), l, tape.GetGradient(lower), value);
            CheckFiniteDifference(v => c.Interval.Plain(p, l, v), u, tape.GetGradient(upper), value);
            for (int j = 0; j < p.Length; j++)
            {
                if (!IsConstant(c.Constants, j))
                {
                    int index = j;
                    CheckFiniteDifference(v => c.Interval.Plain([.. p.Select((w, k) => k == index ? v : w)], l, u), p[j], tape.GetGradient(nodes[j]), value);
                }
            }
        }

        // F(l)/F(u) がアンダーフローする区間は、ln F(u) とその勾配に一致する。
        tape.Reset();
        var mean = tape.Leaf(0.0);
        var scale = tape.Leaf(1.0);
        var left = tape.Leaf(-1000.0);
        var right = tape.Leaf(-999.0);
        var far = NormalDistribution.LogIntervalProbability(mean, scale, left, right);
        var tail = NormalDistribution.LogCdf(mean, scale, right);
        Assert.Equal(tail.Value, far.Value);
        tape.Backward(far - tail);
        Close(0, tape.GetGradient(mean));
        Close(0, tape.GetGradient(scale));
        Close(0, tape.GetGradient(right));
        Assert.InRange(tape.GetGradient(left), -double.Epsilon, 0);
    }

    [Fact]
    public void CauchyAndStudentTTailGradientsFollowTheAsymptotes()
    {
        var tape = new Tape();
        foreach (double magnitude in (double[])[1e200, double.MaxValue])
        {
            foreach (bool upper in (bool[])[false, true])
            {
                double x = upper ? magnitude : -magnitude;
                tape.Reset();
                var location = tape.Leaf(0.0);
                var scale = tape.Leaf(1.0);
                var variate = tape.Leaf(x);
                var cauchy = upper ? CauchyDistribution.LogSf(location, scale, variate) : CauchyDistribution.LogCdf(location, scale, variate);
                Assert.Equal(Tail(new CauchyDistribution(0, 1), x, upper), cauchy.Value);
                tape.Backward(cauchy);
                CloseRelative(-1 / x, tape.GetGradient(variate), 1e-14);
                CloseRelative(1 / x, tape.GetGradient(location), 1e-14);
                CloseRelative(1, tape.GetGradient(scale), 1e-14);
            }
        }

        foreach (double magnitude in (double[])[1e100, 1e300])
        {
            foreach (bool upper in (bool[])[false, true])
            {
                double x = upper ? magnitude : -magnitude;
                tape.Reset();
                var location = tape.Leaf(0.0);
                var scale = tape.Leaf(1.0);
                var variate = tape.Leaf(x);
                var student = upper ? StudentTDistribution.LogSf(4.3, location, scale, variate) : StudentTDistribution.LogCdf(4.3, location, scale, variate);
                Assert.Equal(Tail(new StudentTDistribution(4.3, 0, 1), x, upper), student.Value);
                tape.Backward(student);
                CloseRelative(-4.3 / x, tape.GetGradient(variate), 1e-12);
                CloseRelative(4.3 / x, tape.GetGradient(location), 1e-12);
                CloseRelative(4.3, tape.GetGradient(scale), 1e-12);
            }
        }

        // 自由度が無限大の t 分布の裾は正規分布の裾と一致する。
        foreach (double x in (double[])[-30, -2, 0.5, 3, 40])
        {
            foreach (bool upper in (bool[])[false, true])
            {
                tape.Reset();
                var location = tape.Leaf(0.4);
                var scale = tape.Leaf(1.7);
                var variate = tape.Leaf(x);
                var student = upper
                    ? StudentTDistribution.LogSf(double.PositiveInfinity, location, scale, variate)
                    : StudentTDistribution.LogCdf(double.PositiveInfinity, location, scale, variate);
                var normal = upper ? NormalDistribution.LogSf(location, scale, variate) : NormalDistribution.LogCdf(location, scale, variate);
                Close(normal.Value, student.Value);
                tape.Backward(student - normal);
                Close(0, tape.GetGradient(location));
                Close(0, tape.GetGradient(scale));
                Close(0, tape.GetGradient(variate));
            }
        }
    }

    // 標準化した値だけがオーバーフローする有限の評価点と端点。参照値は mpmath（80 桁）で、t 分布の裾は 2F1 の級数から求めた。
    [Fact]
    public void TailsStayFiniteWhenOnlyTheStandardizationOverflows()
    {
        (string Name, double[] Parameters, double X, bool Upper, double Value, double Location, double Scale, double Variate)[] tails =
        [
            (nameof(CauchyDistribution), [0, 1e-300], 1e10, false, -3.1830988618379068e-311, -3.1830988618379068e-321, -3.1830988618379067e-11, 3.1830988618379068e-321),
            (nameof(CauchyDistribution), [0, 1e-300], 1e10, true, -714.94610871400356, 1e-10, 9.9999999999999997e+299, -1e-10),
            (nameof(CauchyDistribution), [0, 1e-300], -1e10, false, -714.94610871400356, -1e-10, 9.9999999999999997e+299, 1e-10),
            (nameof(CauchyDistribution), [0, 1e-300], -1e10, true, -3.1830988618379068e-311, 3.1830988618379068e-321, -3.1830988618379067e-11, -3.1830988618379068e-321),
            (nameof(CauchyDistribution), [0, 1e-310], 1, false, -3.183098861837897e-311, -3.183098861837897e-311, -0.31830988618379067, 3.183098861837897e-311),
            (nameof(StudentTDistribution), [1, 0, 1e-310], 1, false, -3.183098861837897e-311, -3.183098861837897e-311, -0.31830988618379067, 3.183098861837897e-311),
            (nameof(StudentTDistribution), [0.5, 0, 1e-300], 1e10, false, -3.207009754142229e-156, -1.6035048770711145e-166, -1.6035048770711145e+144, 1.6035048770711145e-166),
            (nameof(StudentTDistribution), [0.5, 0, 1e-300], 1e10, true, -358.0379355448486, 5e-11, 4.9999999999999999e+299, -5e-11),
            (nameof(StudentTDistribution), [0.5, 0, 1e-300], -1e10, false, -358.0379355448486, -5e-11, 4.9999999999999999e+299, 5e-11),
            (nameof(StudentTDistribution), [0.5, 0, 1e-300], -1e10, true, -3.207009754142229e-156, 1.6035048770711145e-166, -1.6035048770711145e+144, -1.6035048770711145e-166),
            (nameof(StudentTDistribution), [3, 0, 1e-300], 1e10, true, -2141.3064130454179, 3e-10, 2.9999999999999999e+300, -3e-10),
            (nameof(StudentTDistribution), [3, 0, 1e-300], -1e10, false, -2141.3064130454179, -3e-10, 2.9999999999999999e+300, 3e-10),
            (nameof(StudentTDistribution), [1e-3, 0, 1e-300], 1e10, false, -0.27954996163100464, -3.2253448712436525e-14, -3.2253448712436524e+296, 3.2253448712436525e-14),
            (nameof(StudentTDistribution), [1e-3, 0, 1e-300], 1e10, true, -1.4110951732749114, 1e-13, 1e+297, -1e-13),
            (nameof(StudentTDistribution), [1e-3, 0, 1e-300], -1e10, false, -1.4110951732749114, -1e-13, 1e+297, 1e-13),
            (nameof(StudentTDistribution), [1e-3, 0, 1e-300], -1e10, true, -0.27954996163100464, 3.2253448712436525e-14, -3.2253448712436524e+296, -3.2253448712436525e-14),
        ];
        var tape = new Tape();
        foreach (var (name, p, x, upper, value, location, scale, variate) in tails)
        {
            var c = Continuous[name];
            var distribution = c.Create(p);
            double plain = Tail(distribution, x, upper);
            CloseRelative(value, plain, 1e-12);
            CloseRelative(Math.Exp(value), upper ? distribution.Sf(x) : distribution.Cdf(x), 1e-12);
            tape.Reset();
            ScalarNode[] nodes = [.. p.Select((v, j) => IsConstant(c.Constants, j) ? (ScalarNode)v : tape.Leaf(v))];
            var point = tape.Leaf(x);
            var tail = c.Single(nodes, point, upper);
            Assert.Equal(plain, tail.Value);
            tape.Backward(tail);
            CloseRelative(location, tape.GetGradient(nodes[^2]), 1e-12);
            CloseRelative(scale, tape.GetGradient(nodes[^1]), 1e-12);
            CloseRelative(variate, tape.GetGradient(point), 1e-12);
        }

        (string Name, double[] Parameters, double Lower, double Upper, double Value, double Location, double Scale, double LowerGradient,
            double UpperGradient)[] intervals =
        [
            (nameof(CauchyDistribution), [0, 1e-20], 1e308, 1.5e308, -757.49125267656449, 1.6666666666666666e-308, 1.0000000000000001e+20, -3e-308, 1.3333333333333333e-308),
            (nameof(CauchyDistribution), [0, 1e-20], -1.5e308, -1e308, -757.49125267656449, -1.6666666666666666e-308, 1.0000000000000001e+20, -1.3333333333333333e-308, 3e-308),
            (nameof(StudentTDistribution), [1, 0, 1e-20], 1e308, 1.5e308, -757.49125267656449, 1.6666666666666666e-308, 1.0000000000000001e+20, -3e-308, 1.3333333333333333e-308),
            (nameof(StudentTDistribution), [3, 0, 1e-20], 1e308, 1.5e308, -2265.9974059539342, 3.4210526315789473e-308, 3.0000000000000002e+20, -4.2631578947368421e-308, 8.4210526315789473e-309),
            (nameof(StudentTDistribution), [3, 0, 1e-20], -1.5e308, -1e308, -2265.9974059539342, -3.4210526315789473e-308, 3.0000000000000002e+20, -8.4210526315789473e-309, 4.2631578947368421e-308),
            (nameof(StudentTDistribution), [1e-3, 0, 1e-300], -1e10, 1e10, -0.66894659265951122, 0, -9.5217979659305336e+296, -4.7608989829652669e-14, 4.7608989829652669e-14),
        ];
        foreach (var (name, p, l, u, value, location, scale, lowerGradient, upperGradient) in intervals)
        {
            var c = Continuous[name];
            CloseRelative(value, c.Interval.Plain(p, l, u), 1e-14);
            foreach (var (actual, gradients) in IntervalGradients(c, p, l, u))
            {
                Assert.Equal(c.Interval.Plain(p, l, u), actual);
                // 位置の勾配は両端点の勾配の和の符号を反転したものなので、端点の勾配の大きさを基準に比べる。
                double reference = Math.Max(Math.Abs(location), Math.Abs(lowerGradient));
                Assert.InRange(gradients[p.Length - 2], location - 1e-12 * reference, location + 1e-12 * reference);
                CloseRelative(scale, gradients[p.Length - 1], 1e-12);
                if (gradients.Length > p.Length)
                {
                    CloseRelative(lowerGradient, gradients[^2], 1e-12);
                    CloseRelative(upperGradient, gradients[^1], 1e-12);
                }
            }
        }
    }

    // 尺度が非正規化数だと各裾の位置の勾配はオーバーフローするが、2 つの裾を合成した区間確率の位置の勾配は有限になる。
    // 参照値は mpmath で求めた。尺度と端点の勾配の参照値は倍精度の範囲を超える。
    [Theory]
    [InlineData(nameof(NormalDistribution), -0.37819469741226361, 3.5318012401906941e+306)]
    [InlineData(nameof(CauchyDistribution), -0.68998494927011259, 3.1571846053262263e+306)]
    [InlineData(nameof(LogisticDistribution), -0.76770106901740101, 1.9615706088525731e+306)]
    [InlineData(nameof(LaplaceDistribution), -0.45578394643987764, 2.8870234565554819e+306)]
    [InlineData(nameof(GumbelDistribution), -0.46401995346445459, -1.1715777166176513e+308)]
    [InlineData(nameof(StudentTDistribution), -0.49256839857945909, 3.3749231505543361e+306)]
    public void TinyScaleIntervalLocationGradientsMatchReferences(string name, double value, double location)
    {
        var c = Continuous[name];
        double[] p = name == nameof(StudentTDistribution) ? [3, 0, 1e-309] : [0, 1e-309];
        foreach (var (actual, gradients) in IntervalGradients(c, p, -1e-309, 1.01e-309))
        {
            Assert.Equal(c.Interval.Plain(p, -1e-309, 1.01e-309), actual);
            CloseRelative(value, actual, 1e-14);
            CloseRelative(location, gradients[p.Length - 2], 1e-12);
            Assert.Equal(double.NegativeInfinity, gradients[p.Length - 1]);
            if (gradients.Length > p.Length)
            {
                Assert.Equal(double.NegativeInfinity, gradients[^2]);
                Assert.Equal(double.PositiveInfinity, gradients[^1]);
            }
        }
    }

    // 自由度が大きいと ln f と ln P がともに O(ν) になる。ν = 10³⁰⁸ では t² だけがオーバーフローし、t²/ν は有限になる。
    // 参照値は mpmath で 2F1 の級数から求めた（ν = 10³⁰⁸ は ln Γ の桁落ちを避けるため 420 桁）。
    [Theory]
    [InlineData(1e20, 1e9, true, -4.9751654265840416e+17, 990099009.9009901, 9.900990099009901e+17, -4.9751654265840414e+17)]
    [InlineData(1e20, -1e9, false, -4.9751654265840416e+17, -990099009.9009901, 9.900990099009901e+17, -4.9751654265840414e+17)]
    [InlineData(1e20, 1e8, true, -4999750016665436.1, 99990000.99990002, 9999000099990002.0, -4999750016665417.7)]
    [InlineData(1e20, 3e9, true, -4.3088848120526166e+18, 2752293577.9816514, 8.2568807339449541e+18, -4.3088848120526166e+18)]
    [InlineData(1e20, 1.5, true, -2.7059444008238898, 1.9386771666225432, 2.9080157499338148, -2.0439385332046727)]
    [InlineData(1e20, -1.5, false, -2.7059444008238898, -1.9386771666225432, 2.9080157499338148, -2.0439385332046727)]
    [InlineData(1e308, 1.5e154, true, -5.8932749817082312e+307, 4.6153846153846153e+153, 6.9230769230769235e+307, -5.8932749817082312e+307)]
    [InlineData(1e308, -1.5e154, false, -5.8932749817082312e+307, -4.6153846153846153e+153, 6.9230769230769235e+307, -5.8932749817082312e+307)]
    public void LargeDegreesOfFreedomTailGradientsMatchReferences(double degreesOfFreedom, double x, bool upper, double value, double location,
        double scale, double density)
    {
        var distribution = new StudentTDistribution(degreesOfFreedom, 0, 1);
        CloseRelative(density, distribution.LogPdf(x), 1e-14);
        var tape = new Tape();
        var center = tape.Leaf(0.0);
        var width = tape.Leaf(1.0);
        var point = tape.Leaf(x);
        var tail = upper
            ? StudentTDistribution.LogSf(degreesOfFreedom, center, width, point)
            : StudentTDistribution.LogCdf(degreesOfFreedom, center, width, point);
        Assert.Equal(Tail(distribution, x, upper), tail.Value);
        CloseRelative(value, tail.Value, 1e-14);
        tape.Backward(tail);
        CloseRelative(location, tape.GetGradient(center), 1e-12);
        CloseRelative(scale, tape.GetGradient(width), 1e-12);
        CloseRelative(-location, tape.GetGradient(point), 1e-12);
    }

    [Fact]
    public void ShapeParametersOfTheTailsMustBeConstants()
    {
        foreach (var (name, c) in Continuous.Where(static entry => entry.Value.Constants != 0))
        {
            var tape = new Tape();
            var points = new Vector<double>(c.Points);
            for (int j = 0; j < c.Parameters.Length; j++)
            {
                if (!IsConstant(c.Constants, j))
                {
                    continue;
                }

                ScalarNode[] nodes = [.. c.Parameters.Select(static v => (ScalarNode)v)];
                nodes[j] = tape.Leaf(c.Parameters[j]);
                Assert.Throws<NotSupportedException>(() => c.Single(nodes, c.Points[0], false));
                Assert.Throws<NotSupportedException>(() => c.Single(nodes, c.Points[0], true));
                Assert.Throws<NotSupportedException>(() => c.Interval.Single(nodes, c.Points[0], c.Points[1]));
                foreach (var input in (ScalarSetNode<double>[])[tape.Leaf(c.Parameters[j]), tape.Leaf(Vector<double>.Generate(points.Length, _ => c.Parameters[j]))])
                {
                    ScalarSetNode<double>[] inputs = [.. c.Parameters.Select(static v => (ScalarSetNode<double>)v)];
                    inputs[j] = input;
                    foreach (bool upper in (bool[])[false, true])
                    {
                        Assert.Throws<NotSupportedException>(() => c.Sum(inputs, points, upper));
                        Assert.Throws<NotSupportedException>(() => c.Pointwise(inputs, points, upper));
                    }

                    Assert.Throws<NotSupportedException>(() => c.Interval.Sum(inputs, points, points));
                    Assert.Throws<NotSupportedException>(() => c.Interval.Pointwise(inputs, points, points));
                }
            }
        }

        var negativeBinomial = Discrete[nameof(NegativeBinomialDistribution)];
        var counts = new Vector<long>(negativeBinomial.Points);
        var reference = new Tape();
        ScalarNode[] successes = [reference.Leaf(2.4), 0.4];
        Assert.Throws<NotSupportedException>(() => negativeBinomial.Single(successes, 2, false));
        Assert.Throws<NotSupportedException>(() => negativeBinomial.Single(successes, 2, true));
        ScalarSetNode<double>[] shared = [reference.Leaf(2.4), 0.4];
        Assert.Throws<NotSupportedException>(() => negativeBinomial.Sum(shared, counts, false));
        Assert.Throws<NotSupportedException>(() => negativeBinomial.Pointwise(shared, counts, true));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BinomialTailsUseOneTrialCountPerObservation(bool upper)
    {
        long[] trials = [1, 5, 10, 40];
        long[] counts = [0, 2, 4, 17];
        double[] probabilities = [0.3, 0.4, 0.7, 0.5];
        double[] upstream = [2, -3, 0.5, 1];
        var reference = new Tape();
        double[] values = new double[counts.Length], derivatives = new double[counts.Length];
        for (int i = 0; i < counts.Length; i++)
        {
            reference.Reset();
            var probability = reference.Leaf(probabilities[i]);
            var value = upper ? BinomialDistribution.LogSf(trials[i], probability, counts[i]) : BinomialDistribution.LogCdf(trials[i], probability, counts[i]);
            Assert.Equal(Tail(new BinomialDistribution(trials[i], probabilities[i]), counts[i], upper), value.Value);
            reference.Backward(value);
            values[i] = value.Value;
            derivatives[i] = reference.GetGradient(probability);
        }

        var tape = new Tape();
        var p = tape.Leaf(new Vector<double>(probabilities));
        var observations = new Vector<long>(counts);
        var trialCounts = new Vector<long>(trials);
        var pointwise = upper ? BinomialDistribution.LogSfPointwise(trialCounts, p, observations) : BinomialDistribution.LogCdfPointwise(trialCounts, p, observations);
        var sum = upper ? BinomialDistribution.LogSf(trialCounts, p, observations) : BinomialDistribution.LogCdf(trialCounts, p, observations);
        Assert.Equal(values, pointwise.Value.ToArray());
        Assert.Equal(values.Sum(), sum.Value);
        tape.Backward(sum + XMath.Dot(pointwise, tape.Constant(new Vector<double>(upstream))));
        for (int i = 0; i < counts.Length; i++)
        {
            Close((1 + upstream[i]) * derivatives[i], tape.GetGradient(p)[i]);
        }

        tape.Reset();
        var shared = tape.Leaf(0.6);
        var shortTrials = new Vector<long>([1, 5]);
        Assert.Throws<ArgumentException>(() => upper ? BinomialDistribution.LogSf(shortTrials, shared, observations) : BinomialDistribution.LogCdf(shortTrials, shared, observations));
        trialCounts[3] = BinomialDistribution.MaxTrials + 1;
        Assert.Throws<ArgumentOutOfRangeException>(() => upper
            ? BinomialDistribution.LogSfPointwise(trialCounts, shared, observations)
            : BinomialDistribution.LogCdfPointwise(trialCounts, shared, observations));
        Assert.Throws<ArgumentOutOfRangeException>("trials", () => upper
            ? BinomialDistribution.LogSf(-1, shared, observations)
            : BinomialDistribution.LogCdf(-1, shared, observations));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CategoricalTailsMatchSingleObservations(bool upper)
    {
        var storage = new Matrix<double>(new double[,] { { 2, 3, 4 }, { 5, 1, 0.5 }, { 1, 6, 2 }, { 7, 8, 9 } });
        var observations = new Vector<long>([1, 0, 1]);
        double[] upstream = [2, -3, 0.5];
        var reference = new Tape();
        double[] values = new double[observations.Length];
        double[][] derivatives = new double[observations.Length][];
        for (int i = 0; i < observations.Length; i++)
        {
            reference.Reset();
            var weights = reference.Leaves(new Vector<double>(storage.Row(i).ToArray()));
            var value = upper ? CategoricalDistribution.LogSf(weights, observations[i]) : CategoricalDistribution.LogCdf(weights, observations[i]);
            Assert.Equal(Tail(new CategoricalDistribution(storage.Row(i).ToArray()), observations[i], upper), value.Value);
            reference.Backward(value);
            values[i] = value.Value;
            derivatives[i] = [.. weights.ToArray().Select(reference.GetGradient)];
        }

        var tape = new Tape();
        var leaf = tape.Leaf(storage);
        var columns = leaf.T[.., ..3];
        var pointwise = upper ? CategoricalDistribution.LogSfPointwise(columns, observations) : CategoricalDistribution.LogCdfPointwise(columns, observations);
        var sum = upper ? CategoricalDistribution.LogSf(columns, observations) : CategoricalDistribution.LogCdf(columns, observations);
        Assert.Equal(values, pointwise.Value.ToArray());
        Assert.Equal(values.Sum(), sum.Value);
        tape.Backward(sum + XMath.Dot(pointwise, tape.Constant(new Vector<double>(upstream))));
        var gradient = tape.GetGradient(leaf);
        for (int i = 0; i < observations.Length; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                Close((1 + upstream[i]) * derivatives[i][j], gradient[i, j]);
            }

            Assert.Equal(0, gradient[3, i]);
        }

        // 共通の重みでは、合計の勾配は観測ごとの勾配の和、観測ごとの値の勾配は上流の重みを掛けた和になる。
        double[] point = storage.Row(0).ToArray();
        reference.Reset();
        var scalarWeights = reference.Leaves(new Vector<double>(point));
        double[] sharedValues = new double[observations.Length];
        double[][] sharedDerivatives = new double[observations.Length][];
        for (int i = 0; i < observations.Length; i++)
        {
            reference.Reset();
            scalarWeights = reference.Leaves(new Vector<double>(point));
            var value = upper ? CategoricalDistribution.LogSf(scalarWeights, observations[i]) : CategoricalDistribution.LogCdf(scalarWeights, observations[i]);
            reference.Backward(value);
            sharedValues[i] = value.Value;
            sharedDerivatives[i] = [.. scalarWeights.ToArray().Select(reference.GetGradient)];
        }

        foreach (bool asPointwise in (bool[])[false, true])
        {
            tape.Reset();
            var weights = tape.Leaf(new Vector<double>(point));
            if (asPointwise)
            {
                var result = upper ? CategoricalDistribution.LogSfPointwise(weights, observations) : CategoricalDistribution.LogCdfPointwise(weights, observations);
                Assert.Equal(sharedValues, result.Value.ToArray());
                tape.Backward(XMath.Dot(result, tape.Constant(new Vector<double>(upstream))));
            }
            else
            {
                var result = upper ? CategoricalDistribution.LogSf(weights, observations) : CategoricalDistribution.LogCdf(weights, observations);
                Assert.Equal(sharedValues.Sum(), result.Value);
                tape.Backward(result);
            }

            var sharedGradient = tape.GetGradient(weights);
            for (int j = 0; j < point.Length; j++)
            {
                double expected = 0;
                for (int i = 0; i < observations.Length; i++)
                {
                    expected += (asPointwise ? upstream[i] : 1) * sharedDerivatives[i][j];
                }

                Close(expected, sharedGradient[j]);
            }
        }
    }

    [Fact]
    public void UntypedDefaultObservationsSelectTheBatchOverloads()
    {
        var tape = new Tape();
        var p = tape.Constant(new Vector<double>(0));
        ScalarNode[] sums =
        [
            NormalDistribution.LogCdf(p, 1, default), NormalDistribution.LogSf(p, 1, default),
            NormalDistribution.LogIntervalProbability(p, 1, default, default), StudentTDistribution.LogCdf(p, 1, 1, default),
            StudentTDistribution.LogSf(p, 1, 1, default), StudentTDistribution.LogIntervalProbability(p, 1, 1, default, default),
            CauchyDistribution.LogCdf(p, 1, default), CauchyDistribution.LogSf(p, 1, default),
            CauchyDistribution.LogIntervalProbability(p, 1, default, default), GammaDistribution.LogCdf(p, 1, default),
            GammaDistribution.LogSf(p, 1, default), GammaDistribution.LogIntervalProbability(p, 1, default, default),
            InverseGammaDistribution.LogCdf(p, 1, default), InverseGammaDistribution.LogSf(p, 1, default),
            InverseGammaDistribution.LogIntervalProbability(p, 1, default, default), ChiSquaredDistribution.LogCdf(p, default),
            ChiSquaredDistribution.LogSf(p, default), ChiSquaredDistribution.LogIntervalProbability(p, default, default),
            BetaDistribution.LogCdf(p, 1, default), BetaDistribution.LogSf(p, 1, default),
            BetaDistribution.LogIntervalProbability(p, 1, default, default), ExponentialDistribution.LogCdf(p, default),
            ExponentialDistribution.LogSf(p, default), ExponentialDistribution.LogIntervalProbability(p, default, default),
            LogisticDistribution.LogCdf(p, 1, default), LogisticDistribution.LogSf(p, 1, default),
            LogisticDistribution.LogIntervalProbability(p, 1, default, default), LaplaceDistribution.LogCdf(p, 1, default),
            LaplaceDistribution.LogSf(p, 1, default), LaplaceDistribution.LogIntervalProbability(p, 1, default, default),
            GumbelDistribution.LogCdf(p, 1, default), GumbelDistribution.LogSf(p, 1, default),
            GumbelDistribution.LogIntervalProbability(p, 1, default, default), WeibullDistribution.LogCdf(p, 1, default),
            WeibullDistribution.LogSf(p, 1, default), WeibullDistribution.LogIntervalProbability(p, 1, default, default),
            UniformDistribution.LogCdf(p, 1, default), UniformDistribution.LogSf(p, 1, default),
            UniformDistribution.LogIntervalProbability(p, 1, default, default), LogNormalDistribution.LogCdf(p, 1, default),
            LogNormalDistribution.LogSf(p, 1, default), LogNormalDistribution.LogIntervalProbability(p, 1, default, default),
            FDistribution.LogCdf(p, 1, default), FDistribution.LogSf(p, 1, default),
            FDistribution.LogIntervalProbability(p, 1, default, default), BernoulliDistribution.LogCdf(p, default),
            BernoulliDistribution.LogSf(p, default), PoissonDistribution.LogCdf(p, default),
            PoissonDistribution.LogSf(p, default), GeometricDistribution.LogCdf(p, default),
            GeometricDistribution.LogSf(p, default), BinomialDistribution.LogCdf(9, p, default),
            BinomialDistribution.LogSf(9, p, default), NegativeBinomialDistribution.LogCdf(2, p, default),
            NegativeBinomialDistribution.LogSf(2, p, default),
        ];
        VectorNode<double>[] pointwise =
        [
            NormalDistribution.LogCdfPointwise(p, 1, default), NormalDistribution.LogSfPointwise(p, 1, default),
            NormalDistribution.LogIntervalProbabilityPointwise(p, 1, default, default), StudentTDistribution.LogCdfPointwise(p, 1, 1, default),
            StudentTDistribution.LogSfPointwise(p, 1, 1, default), StudentTDistribution.LogIntervalProbabilityPointwise(p, 1, 1, default, default),
            CauchyDistribution.LogCdfPointwise(p, 1, default), CauchyDistribution.LogSfPointwise(p, 1, default),
            CauchyDistribution.LogIntervalProbabilityPointwise(p, 1, default, default), GammaDistribution.LogCdfPointwise(p, 1, default),
            GammaDistribution.LogSfPointwise(p, 1, default), GammaDistribution.LogIntervalProbabilityPointwise(p, 1, default, default),
            InverseGammaDistribution.LogCdfPointwise(p, 1, default), InverseGammaDistribution.LogSfPointwise(p, 1, default),
            InverseGammaDistribution.LogIntervalProbabilityPointwise(p, 1, default, default), ChiSquaredDistribution.LogCdfPointwise(p, default),
            ChiSquaredDistribution.LogSfPointwise(p, default), ChiSquaredDistribution.LogIntervalProbabilityPointwise(p, default, default),
            BetaDistribution.LogCdfPointwise(p, 1, default), BetaDistribution.LogSfPointwise(p, 1, default),
            BetaDistribution.LogIntervalProbabilityPointwise(p, 1, default, default), ExponentialDistribution.LogCdfPointwise(p, default),
            ExponentialDistribution.LogSfPointwise(p, default), ExponentialDistribution.LogIntervalProbabilityPointwise(p, default, default),
            LogisticDistribution.LogCdfPointwise(p, 1, default), LogisticDistribution.LogSfPointwise(p, 1, default),
            LogisticDistribution.LogIntervalProbabilityPointwise(p, 1, default, default), LaplaceDistribution.LogCdfPointwise(p, 1, default),
            LaplaceDistribution.LogSfPointwise(p, 1, default), LaplaceDistribution.LogIntervalProbabilityPointwise(p, 1, default, default),
            GumbelDistribution.LogCdfPointwise(p, 1, default), GumbelDistribution.LogSfPointwise(p, 1, default),
            GumbelDistribution.LogIntervalProbabilityPointwise(p, 1, default, default), WeibullDistribution.LogCdfPointwise(p, 1, default),
            WeibullDistribution.LogSfPointwise(p, 1, default), WeibullDistribution.LogIntervalProbabilityPointwise(p, 1, default, default),
            UniformDistribution.LogCdfPointwise(p, 1, default), UniformDistribution.LogSfPointwise(p, 1, default),
            UniformDistribution.LogIntervalProbabilityPointwise(p, 1, default, default), LogNormalDistribution.LogCdfPointwise(p, 1, default),
            LogNormalDistribution.LogSfPointwise(p, 1, default), LogNormalDistribution.LogIntervalProbabilityPointwise(p, 1, default, default),
            FDistribution.LogCdfPointwise(p, 1, default), FDistribution.LogSfPointwise(p, 1, default),
            FDistribution.LogIntervalProbabilityPointwise(p, 1, default, default), BernoulliDistribution.LogCdfPointwise(p, default),
            BernoulliDistribution.LogSfPointwise(p, default), PoissonDistribution.LogCdfPointwise(p, default),
            PoissonDistribution.LogSfPointwise(p, default), GeometricDistribution.LogCdfPointwise(p, default),
            GeometricDistribution.LogSfPointwise(p, default), BinomialDistribution.LogCdfPointwise(9, p, default),
            BinomialDistribution.LogSfPointwise(9, p, default), NegativeBinomialDistribution.LogCdfPointwise(2, p, default),
            NegativeBinomialDistribution.LogSfPointwise(2, p, default),
        ];
        Assert.Equal(3 * Continuous.Count + 2 * Discrete.Count, sums.Length);
        Assert.Equal(sums.Length, pointwise.Length);
        Assert.All(sums, static sum => Assert.Equal(0, sum.Value));
        Assert.All(pointwise, static values => Assert.Equal(0, values.Length));
    }

    [Fact]
    public void RepeatedCensoredBatchesReuseTapeStorage()
    {
        var tape = new Tape();
        var effects = Parameter<double>.Vector(64);
        for (int i = 0; i < effects.Value.Length; i++)
        {
            effects.Value[i] = 0.1 * i - 3;
        }

        var observations = Vector<double>.Generate(64, static i => 0.05 * i - 1);
        var lower = Vector<double>.Generate(64, static i => 0.1 + 0.05 * i);
        var upper = Vector<double>.Generate(64, static i => i % 5 == 0 ? double.PositiveInfinity : 0.4 + 0.05 * i);
        var counts = new Vector<long>([.. Enumerable.Range(0, 64).Select(static i => (long)(i % 7))]);
        var weights = Vector<double>.Generate(64, static i => 1 + 0.01 * i);
        var destination = new Vector<double>(64);
        var gamma = new GammaDistribution(2, 1.5);
        for (int i = 0; i < 8; i++)
        {
            Evaluate();
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 4; i++)
        {
            Evaluate();
        }

        Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - before);

        void Evaluate()
        {
            tape.Reset();
            var theta = tape.UseVector(effects);
            var tau = tape.Leaf(1.3);
            var sum = NormalDistribution.LogCdf(theta, tau, observations) + StudentTDistribution.LogSf(4, theta, tau, observations)
                + GammaDistribution.LogIntervalProbability(2, tau, lower, upper) + PoissonDistribution.LogSf(tau, counts);
            var intervals = CauchyDistribution.LogIntervalProbabilityPointwise(theta, tau, lower, upper);
            var tails = LogisticDistribution.LogCdfPointwise(0, tau, observations);
            tape.Backward(sum + XMath.Dot(tails, tape.Constant(weights)) + XMath.Sum(intervals));
            gamma.LogIntervalProbability(lower, upper, destination);
        }
    }

    private static TheoryData<string, bool> Tails(IEnumerable<string> names)
    {
        var data = new TheoryData<string, bool>();
        foreach (string name in names)
        {
            data.Add(name, false);
            data.Add(name, true);
        }

        return data;
    }

    private static double Tail<T>(IUnivariateDistribution<T> distribution, T x, bool upper)
        where T : struct => upper ? distribution.LogSf(x) : distribution.LogCdf(x);

    // 単一区間・総和・区間ごとの各 API で、区間確率の対数とパラメータの勾配を求める。単一区間では端点の勾配も末尾に加える。
    private static (double Value, double[] Gradients)[] IntervalGradients(ContinuousCase c, double[] p, double l, double u)
    {
        var results = new (double Value, double[] Gradients)[3];
        var tape = new Tape();
        var lowerLimits = new Vector<double>([l]);
        var upperLimits = new Vector<double>([u]);
        for (int api = 0; api < results.Length; api++)
        {
            tape.Reset();
            ScalarNode[] nodes = [.. p.Select((v, j) => IsConstant(c.Constants, j) ? (ScalarNode)v : tape.Leaf(v))];
            ScalarSetNode<double>[] inputs = [.. nodes.Select(static node => (ScalarSetNode<double>)node)];
            ScalarNode[] limits = api == 0 ? [tape.Leaf(l), tape.Leaf(u)] : [];
            var objective = api switch
            {
                0 => c.Interval.Single(nodes, limits[0], limits[1]),
                1 => c.Interval.Sum(inputs, lowerLimits, upperLimits),
                _ => XMath.Dot(c.Interval.Pointwise(inputs, lowerLimits, upperLimits), tape.Constant(new Vector<double>([1.0]))),
            };
            tape.Backward(objective);
            results[api] = (objective.Value,
                [.. nodes.Select((node, j) => IsConstant(c.Constants, j) ? double.NaN : tape.GetGradient(node)), .. limits.Select(tape.GetGradient)]);
        }

        return results;
    }

    private static bool IsConstant(int constants, int parameter) => ((constants >> parameter) & 1) != 0;

    private static VectorNode<double> Node(Tape tape, int constants, int parameter, Vector<double> values) =>
        IsConstant(constants, parameter) ? tape.Constant(values) : tape.Leaf(values);

    private static void CheckIntervals(ContinuousCase c, (double Lower, double Upper)[] intervals, int shared, bool finiteDifferences)
    {
        var lower = new Vector<double>([.. intervals.Select(static v => v.Lower)]);
        var upper = new Vector<double>([.. intervals.Select(static v => v.Upper)]);
        CheckBatch(c.Parameters, c.Constants, intervals.Length, shared, finiteDifferences,
            (nodes, i) => c.Interval.Single(nodes, lower[i], upper[i]),
            (p, i) => c.Interval.Plain(p, lower[i], upper[i]),
            inputs => c.Interval.Sum(inputs, lower, upper),
            inputs => c.Interval.Pointwise(inputs, lower, upper));
    }

    // 単点 API の値・勾配を基準に、パラメータを観測ごとに少しずつずらした一括 API の合計と点ごとの値・勾配を確かめる。
    private static void CheckBatch(double[] baseParameters, int constants, int count, int shared, bool finiteDifferences,
        Func<ScalarNode[], int, ScalarNode> single, Func<double[], int, double> plain,
        Func<ScalarSetNode<double>[], ScalarNode> sum, Func<ScalarSetNode<double>[], VectorNode<double>> pointwise)
    {
        double[][] parameters = [.. baseParameters.Select((p, j) => Enumerable.Range(0, count).Select(i => j == shared ? p : p + 0.05 * (i % 3 - 1)).ToArray())];
        bool allConstant = Enumerable.Range(0, parameters.Length).All(j => IsConstant(constants, j));
        var weights = Vector<double>.Generate(count, static i => i == 2 ? 0 : 0.5 - i);
        var referenceTape = new Tape();
        double[][] derivatives = [.. parameters.Select(p => new double[p.Length])];
        double[] expectedValues = new double[count];
        double expectedSum = 0;
        for (int i = 0; i < count; i++)
        {
            referenceTape.Reset();
            double[] values = [.. parameters.Select(p => p[i])];
            ScalarNode[] nodes = [.. values.Select((v, j) => IsConstant(constants, j) ? (ScalarNode)v : referenceTape.Leaf(v))];
            var reference = single(nodes, i);
            Assert.Equal(plain(values, i), reference.Value);
            expectedValues[i] = reference.Value;
            expectedSum += reference.Value;
            Assert.Equal(!allConstant, reference.RequiresGradient);
            if (allConstant)
            {
                continue;
            }

            referenceTape.Backward(reference);
            for (int j = 0; j < nodes.Length; j++)
            {
                if (IsConstant(constants, j))
                {
                    continue;
                }

                derivatives[j][i] = referenceTape.GetGradient(nodes[j]);
                if (finiteDifferences && double.IsFinite(reference.Value))
                {
                    int index = j, observation = i;
                    CheckFiniteDifference(v =>
                    {
                        ScalarNode[] shifted = [.. values.Select((w, k) => (ScalarNode)(k == index ? v : w))];
                        return single(shifted, observation).Value;
                    }, values[j], derivatives[j][i]);
                }
            }
        }

        var tape = new Tape();
        foreach (bool asPointwise in (bool[])[false, true])
        {
            tape.Reset();
            var inputs = new ScalarSetNode<double>[parameters.Length];
            var vectors = new VectorNode<double>[parameters.Length];
            var scalars = new ScalarNode[parameters.Length];
            for (int j = 0; j < inputs.Length; j++)
            {
                if (j == shared)
                {
                    scalars[j] = IsConstant(constants, j) ? parameters[j][0] : tape.Leaf(parameters[j][0]);
                    inputs[j] = scalars[j];
                }
                else
                {
                    vectors[j] = Node(tape, constants, j, new Vector<double>(parameters[j]));
                    inputs[j] = vectors[j];
                }
            }

            ScalarNode objective;
            if (asPointwise)
            {
                var result = pointwise(inputs);
                Assert.Equal(expectedValues, result.Value.ToArray());
                Assert.Equal(!allConstant, result.RequiresGradient);
                objective = XMath.Dot(result, tape.Constant(weights));
            }
            else
            {
                var result = sum(inputs);
                Assert.Equal(expectedSum, result.Value);
                Assert.Equal(!allConstant, result.RequiresGradient);
                objective = result;
            }

            if (allConstant)
            {
                continue;
            }

            tape.Backward(objective);
            for (int j = 0; j < inputs.Length; j++)
            {
                if (IsConstant(constants, j))
                {
                    continue;
                }

                double expectedGradient = 0;
                for (int i = 0; i < count; i++)
                {
                    double local = derivatives[j][i];
                    double contribution = asPointwise ? (weights[i] == 0 || local == 0 ? 0 : weights[i] * local) : local;
                    if (j == shared)
                    {
                        expectedGradient += contribution;
                    }
                    else
                    {
                        Close(contribution, tape.GetGradient(vectors[j])[i]);
                    }
                }

                if (j == shared)
                {
                    Close(expectedGradient, tape.GetGradient(scalars[j]));
                }
            }
        }
    }

    // 長さの合わないパラメータや定義域外のパラメータを、空の一括入力でも検出することを確かめる。
    private static void CheckRules(double[] parameters, int constants, int count,
        Func<ScalarSetNode<double>[], bool, ScalarNode> sum, Func<ScalarSetNode<double>[], bool, VectorNode<double>> pointwise)
    {
        var tape = new Tape();
        ScalarSetNode<double>[] inputs = [.. parameters.Select(static v => (ScalarSetNode<double>)v)];
        double first = parameters[0];
        inputs[0] = Node(tape, constants, 0, Vector<double>.Generate(count, i => i == 1 ? double.NaN : first));
        Assert.Throws<DistributionParameterOutOfRangeException>(() => sum(inputs, false));
        Assert.Throws<DistributionParameterOutOfRangeException>(() => pointwise(inputs, false));
        inputs[0] = Node(tape, constants, 0, new Vector<double>(0));
        Assert.Throws<ArgumentException>(() => sum(inputs, false));
        Assert.Throws<ArgumentException>(() => pointwise(inputs, false));
        Assert.Equal(0, sum(inputs, true).Value);
        Assert.Equal(0, pointwise(inputs, true).Length);

        tape.Reset();
        inputs = [.. parameters.Select((_, j) => (ScalarSetNode<double>)Node(tape, constants, j, new Vector<double>(0)))];
        for (int j = 0; j < inputs.Length; j++)
        {
            var previous = inputs[j];
            inputs[j] = IsConstant(constants, j) ? double.NaN : tape.Leaf(double.NaN);
            Assert.Throws<DistributionParameterOutOfRangeException>(() => sum(inputs, true));
            Assert.Throws<DistributionParameterOutOfRangeException>(() => pointwise(inputs, true));
            inputs[j] = previous;
        }
    }

    // 中心差分と比べる。value を渡した場合は相対誤差で比べ、丸め誤差の目安として ε|value|/h 程度の差も許す。
    private static void CheckFiniteDifference(Func<double, double> f, double x, double derivative, double? value = null)
    {
        if (!double.IsFinite(x))
        {
            Assert.Equal(0, derivative);
            return;
        }

        double h = 1e-5 * (x == 0 ? 1 : Math.Abs(x));
        double expected = (f(x + h) - f(x - h)) / (2 * h);
        double bound = value is double v ? 1e-6 * Math.Abs(expected) + 1e-12 * Math.Abs(v) / h : 3e-8 * Math.Max(1, Math.Abs(expected));
        Assert.True(Math.Abs(derivative - expected) <= bound, $"x = {x:R}: expected {expected:R}, actual {derivative:R}");
    }

    // 非正規化数の参照値では、最下位桁の量子化も許す。
    private static void CloseRelative(double expected, double actual, double tolerance) =>
        Assert.True(Math.Abs(actual - expected) <= tolerance * Math.Abs(expected) + double.Epsilon, $"expected {expected:R}, actual {actual:R}");

    private static void Close(double expected, double actual, double tolerance = 3e-13)
    {
        if (!double.IsFinite(expected))
        {
            Assert.Equal(expected, actual);
            return;
        }

        double error = tolerance * Math.Max(1, Math.Abs(expected));
        Assert.InRange(actual, expected - error, expected + error);
    }

    private delegate ScalarNode TailSingle<TX>(ReadOnlySpan<ScalarNode> parameters, TX x, bool upper);

    private delegate ScalarNode TailSum<T>(ReadOnlySpan<ScalarSetNode<double>> parameters, ReadOnlyVectorSpan<T> observations, bool upper)
        where T : unmanaged, Numerics.INumberBase<T>;

    private delegate VectorNode<double> TailPointwise<T>(ReadOnlySpan<ScalarSetNode<double>> parameters, ReadOnlyVectorSpan<T> observations, bool upper)
        where T : unmanaged, Numerics.INumberBase<T>;

    private delegate ScalarNode IntervalSingle(ReadOnlySpan<ScalarNode> parameters, ScalarNode lowerLimit, ScalarNode upperLimit);

    private delegate ScalarNode IntervalSum(ReadOnlySpan<ScalarSetNode<double>> parameters, ReadOnlyVectorSpan<double> lowerLimits,
        ReadOnlyVectorSpan<double> upperLimits);

    private delegate VectorNode<double> IntervalPointwise(ReadOnlySpan<ScalarSetNode<double>> parameters, ReadOnlyVectorSpan<double> lowerLimits,
        ReadOnlyVectorSpan<double> upperLimits);

    private delegate double PlainInterval(double[] parameters, double lowerLimit, double upperLimit);

    private delegate void PlainIntervalInto(double[] parameters, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits,
        VectorSpan<double> destination);

    private delegate Vector<double> PlainIntervals(double[] parameters, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits);

    private sealed record IntervalApis(IntervalSingle Single, IntervalSum Sum, IntervalPointwise Pointwise, PlainInterval Plain,
        PlainIntervalInto PlainInto, PlainIntervals PlainCreate);

    private sealed record ContinuousCase(double[] Parameters, int Constants, double[] Points, double[] Boundaries,
        Func<double[], IContinuousDistribution> Create, TailSingle<ScalarNode> Single, TailSum<double> Sum, TailPointwise<double> Pointwise,
        IntervalApis Interval);

    private sealed record DiscreteCase(double[] Parameters, int Constants, long[] Points, long[] Boundaries,
        Func<double[], IDiscreteDistribution> Create, TailSingle<long> Single, TailSum<long> Sum, TailPointwise<long> Pointwise);
}
