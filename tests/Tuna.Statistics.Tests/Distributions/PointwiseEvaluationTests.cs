using System.Numerics;
using System.Runtime.InteropServices;
using Tuna.Differentiation;
using Tuna.Statistics.Distributions;

namespace Tuna.Tests.Statistics;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;

// 勾配を記録しない一括評価のテスト。各要素が単点評価とビット単位で一致すること、例外時に出力先を変更しないこと、
// 出力先を受け取るオーバーロードがアロケーションしないことを確かめる。
public partial class PointwiseEvaluationTests
{
    private const double Sentinel = 42;

    // Linux 以外で基準値と比べるときの許容幅（ε × max(1, |基準値|) の倍数）。C ライブラリの exp・log・pow などの結果を 1 ulp ずらすと、
    // 条件数の大きい点（F 分布 (10, 2.5) の x = 0.5、負の二項分布 (10, 0.9) の k = long.MaxValue）で差が ε の 14 倍程度になる。
    private const double ReferenceTolerance = 64 * 2.220446049250313e-16;

    // 要素 1 個のバッファをストライド 0 で並べ、結果を割り当てると OutOfMemoryException になる長さのビューを作る。
    private static readonly nint[] HugeLength = [(nint)Array.MaxLength + 1];
    private static readonly nint[] Broadcast = [0];

    private static readonly double[] RealLimits = [double.NegativeInfinity, -double.MaxValue, double.NaN, double.MaxValue, double.PositiveInfinity];
    private static readonly double[] PositiveLimits = [-1, 0, double.NaN, double.Epsilon, double.MaxValue, double.PositiveInfinity];
    private static readonly double[] UnitLimits = [-1, 0, double.NaN, double.Epsilon, 1, 2];
    private static readonly long[] CountLimits = [long.MinValue, -1, 0, 1, 2, 9, long.MaxValue];

    private delegate void Into<TValue>(Arguments arguments, ReadOnlyVectorSpan<TValue> x, VectorSpan<double> destination)
        where TValue : unmanaged, INumberBase<TValue>;

    private delegate Vector<double> Allocate<TValue>(Arguments arguments, ReadOnlyVectorSpan<TValue> x)
        where TValue : unmanaged, INumberBase<TValue>;

    private delegate void InstanceInto<TValue>(ReadOnlyVectorSpan<TValue> x, VectorSpan<double> destination)
        where TValue : unmanaged, INumberBase<TValue>;

    private delegate Vector<double> InstanceAllocate<TValue>(ReadOnlyVectorSpan<TValue> x)
        where TValue : unmanaged, INumberBase<TValue>;

    private delegate void IntervalInto(Arguments arguments, ReadOnlyVectorSpan<double> lower, ReadOnlyVectorSpan<double> upper,
        VectorSpan<double> destination);

    private delegate Vector<double> IntervalAllocate(Arguments arguments, ReadOnlyVectorSpan<double> lower, ReadOnlyVectorSpan<double> upper);

    private static readonly Dictionary<string, Case<double>> Continuous = new()
    {
        [nameof(BetaDistribution)] = new(["alpha", "beta"], [[1.4, 2.2], [0.5, 0.5], [3, 1.2], [2, 5], [0.8, 1.7]], [0.05, 0.3, double.NaN, 0.9, 1.5], UnitLimits, 0, -1, true,
            static p => new BetaDistribution(p[0], p[1]),
            static p =>
            {
                var d = new BetaDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => BetaDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => BetaDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => BetaDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => BetaDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => BetaDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => BetaDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new BetaDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => BetaDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => BetaDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
        [nameof(CauchyDistribution)] = new(["location", "scale"], [[-0.4, 1.2], [0.3, 0.5], [1.1, 2], [-2, 0.7], [0, 0.001]], [-2.5, -0.3, double.NaN, 3.1, 1e+300], RealLimits, 1, 0, true,
            static p => new CauchyDistribution(p[0], p[1]),
            static p =>
            {
                var d = new CauchyDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => CauchyDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => CauchyDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => CauchyDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => CauchyDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => CauchyDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => CauchyDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new CauchyDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => CauchyDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => CauchyDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
        [nameof(ChiSquaredDistribution)] = new(["degreesOfFreedom"], [[3.4], [1], [0.5], [10], [2]], [0.5, 2, double.NaN, 9, -1], PositiveLimits, 0, -1, true,
            static p => new ChiSquaredDistribution(p[0]),
            static p =>
            {
                var d = new ChiSquaredDistribution(p[0]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => ChiSquaredDistribution.LogPdfPointwise(a.Real(0), x, d), static (a, x, d) => ChiSquaredDistribution.LogCdfPointwise(a.Real(0), x, d),
                static (a, x, d) => ChiSquaredDistribution.LogSfPointwise(a.Real(0), x, d)],
            [static (a, x) => ChiSquaredDistribution.LogPdfPointwise(a.Real(0), x), static (a, x) => ChiSquaredDistribution.LogCdfPointwise(a.Real(0), x),
                static (a, x) => ChiSquaredDistribution.LogSfPointwise(a.Real(0), x)],
            new(static (p, l, u) => new ChiSquaredDistribution(p[0]).LogIntervalProbability(l, u),
                static (a, l, u, d) => ChiSquaredDistribution.LogIntervalProbabilityPointwise(a.Real(0), l, u, d),
                static (a, l, u) => ChiSquaredDistribution.LogIntervalProbabilityPointwise(a.Real(0), l, u))),
        [nameof(ExponentialDistribution)] = new(["rate"], [[1.3], [0.2], [5], [1], [0.001]], [0.5, 2, double.NaN, 9, -1], PositiveLimits, 0, 0, true,
            static p => new ExponentialDistribution(p[0]),
            static p =>
            {
                var d = new ExponentialDistribution(p[0]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => ExponentialDistribution.LogPdfPointwise(a.Real(0), x, d), static (a, x, d) => ExponentialDistribution.LogCdfPointwise(a.Real(0), x, d),
                static (a, x, d) => ExponentialDistribution.LogSfPointwise(a.Real(0), x, d)],
            [static (a, x) => ExponentialDistribution.LogPdfPointwise(a.Real(0), x), static (a, x) => ExponentialDistribution.LogCdfPointwise(a.Real(0), x),
                static (a, x) => ExponentialDistribution.LogSfPointwise(a.Real(0), x)],
            new(static (p, l, u) => new ExponentialDistribution(p[0]).LogIntervalProbability(l, u),
                static (a, l, u, d) => ExponentialDistribution.LogIntervalProbabilityPointwise(a.Real(0), l, u, d),
                static (a, l, u) => ExponentialDistribution.LogIntervalProbabilityPointwise(a.Real(0), l, u))),
        [nameof(FDistribution)] = new(["numeratorDegreesOfFreedom", "denominatorDegreesOfFreedom"], [[3, 7], [1, 1], [10, 2.5], [5, 30], [2, 4]], [0.5, 2, double.NaN, 9, -1], PositiveLimits, 1, -1, true,
            static p => new FDistribution(p[0], p[1]),
            static p =>
            {
                var d = new FDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => FDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => FDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => FDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => FDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => FDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => FDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new FDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => FDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => FDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
        [nameof(GammaDistribution)] = new(["shape", "scale"], [[1.4, 1.2], [0.5, 2], [3, 0.5], [10, 1], [1, 1]], [0.2, 0.9, double.NaN, 4.5, -1], PositiveLimits, 0, 0, true,
            static p => new GammaDistribution(p[0], p[1]),
            static p =>
            {
                var d = new GammaDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => GammaDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => GammaDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => GammaDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => GammaDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => GammaDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => GammaDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new GammaDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => GammaDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => GammaDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
        [nameof(GumbelDistribution)] = new(["location", "scale"], [[-0.4, 1.2], [0.3, 0.5], [1.1, 2], [-2, 0.7], [0, 3]], [-2.5, -0.3, double.NaN, 3.1, -50], RealLimits, 1, -1, true,
            static p => new GumbelDistribution(p[0], p[1]),
            static p =>
            {
                var d = new GumbelDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => GumbelDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => GumbelDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => GumbelDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => GumbelDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => GumbelDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => GumbelDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new GumbelDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => GumbelDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => GumbelDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
        [nameof(InverseGammaDistribution)] = new(["shape", "scale"], [[1.4, 1.2], [0.5, 2], [3, 0.5], [10, 1], [1, 1]], [0.2, 0.9, double.NaN, 4.5, -1], PositiveLimits, 1, 0, true,
            static p => new InverseGammaDistribution(p[0], p[1]),
            static p =>
            {
                var d = new InverseGammaDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => InverseGammaDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => InverseGammaDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => InverseGammaDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => InverseGammaDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => InverseGammaDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => InverseGammaDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new InverseGammaDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => InverseGammaDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => InverseGammaDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
        [nameof(LaplaceDistribution)] = new(["location", "scale"], [[-0.4, 1.2], [0.3, 0.5], [1.1, 2], [-2, 0.7], [0, 0.001]], [-2.5, -0.3, double.NaN, 3.1, 0], RealLimits, 1, 0, true,
            static p => new LaplaceDistribution(p[0], p[1]),
            static p =>
            {
                var d = new LaplaceDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => LaplaceDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => LaplaceDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => LaplaceDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => LaplaceDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => LaplaceDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => LaplaceDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new LaplaceDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => LaplaceDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => LaplaceDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
        [nameof(LogNormalDistribution)] = new(["mu", "sigma"], [[-0.4, 1.2], [0.3, 0.5], [1.1, 2], [-2, 0.7], [0, 1]], [0.2, 0.9, double.NaN, 4.5, -1], PositiveLimits, 1, -0.5, true,
            static p => new LogNormalDistribution(p[0], p[1]),
            static p =>
            {
                var d = new LogNormalDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => LogNormalDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => LogNormalDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => LogNormalDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => LogNormalDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => LogNormalDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => LogNormalDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new LogNormalDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => LogNormalDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => LogNormalDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
        [nameof(LogisticDistribution)] = new(["location", "scale"], [[-0.4, 1.2], [0.3, 0.5], [1.1, 2], [-2, 0.7], [0, 0.001]], [-2.5, -0.3, double.NaN, 3.1, 800], RealLimits, 0, double.NaN, true,
            static p => new LogisticDistribution(p[0], p[1]),
            static p =>
            {
                var d = new LogisticDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => LogisticDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => LogisticDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => LogisticDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => LogisticDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => LogisticDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => LogisticDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new LogisticDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => LogisticDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => LogisticDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
        [nameof(NormalDistribution)] = new(["mean", "standardDeviation"], [[-0.4, 1.2], [0.3, 0.5], [1.1, 2], [-2, 0.7], [0, 0.001]], [-2.5, -0.3, double.NaN, 3.1, 40], RealLimits, 1, 0, true,
            static p => new NormalDistribution(p[0], p[1]),
            static p =>
            {
                var d = new NormalDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => NormalDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => NormalDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => NormalDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => NormalDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => NormalDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => NormalDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new NormalDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => NormalDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => NormalDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
        [nameof(StudentTDistribution)] = new(["degreesOfFreedom", "location", "scale"], [[4.3, -0.4, 1.2], [1, 0.3, 0.5], [0.5, 1.1, 2], [double.PositiveInfinity, -2, 0.7], [30, 0, 1]], [-2.5, -0.3, double.NaN, 3.1, 10000000000.0], RealLimits, 2, 0, true,
            static p => new StudentTDistribution(p[0], p[1], p[2]),
            static p =>
            {
                var d = new StudentTDistribution(p[0], p[1], p[2]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => StudentTDistribution.LogPdfPointwise(a.Real(0), a.Real(1), a.Real(2), x, d), static (a, x, d) => StudentTDistribution.LogCdfPointwise(a.Real(0), a.Real(1), a.Real(2), x, d),
                static (a, x, d) => StudentTDistribution.LogSfPointwise(a.Real(0), a.Real(1), a.Real(2), x, d)],
            [static (a, x) => StudentTDistribution.LogPdfPointwise(a.Real(0), a.Real(1), a.Real(2), x), static (a, x) => StudentTDistribution.LogCdfPointwise(a.Real(0), a.Real(1), a.Real(2), x),
                static (a, x) => StudentTDistribution.LogSfPointwise(a.Real(0), a.Real(1), a.Real(2), x)],
            new(static (p, l, u) => new StudentTDistribution(p[0], p[1], p[2]).LogIntervalProbability(l, u),
                static (a, l, u, d) => StudentTDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), a.Real(2), l, u, d),
                static (a, l, u) => StudentTDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), a.Real(2), l, u))),
        [nameof(UniformDistribution)] = new(["lower", "upper"], [[-5, 5], [0, 1], [0.5, 0.75], [-3, -2], [0, 0.001]], [-0.5, 0.5, double.NaN, 0.6, -2.5], RealLimits, 1, double.NaN, true,
            static p => new UniformDistribution(p[0], p[1]),
            static p =>
            {
                var d = new UniformDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => UniformDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => UniformDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => UniformDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => UniformDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => UniformDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => UniformDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new UniformDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => UniformDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => UniformDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
        [nameof(WeibullDistribution)] = new(["shape", "scale"], [[1.4, 1.2], [0.5, 2], [1, 0.5], [3, 1], [1, 1]], [0.2, 0, 0, 4.5, double.NaN], PositiveLimits, 0, -1, true,
            static p => new WeibullDistribution(p[0], p[1]),
            static p =>
            {
                var d = new WeibullDistribution(p[0], p[1]);
                return new([d.LogPdf, d.LogCdf, d.LogSf], [d.LogPdf, d.LogCdf, d.LogSf]);
            },
            [static (a, x, d) => WeibullDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x, d), static (a, x, d) => WeibullDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x, d),
                static (a, x, d) => WeibullDistribution.LogSfPointwise(a.Real(0), a.Real(1), x, d)],
            [static (a, x) => WeibullDistribution.LogPdfPointwise(a.Real(0), a.Real(1), x), static (a, x) => WeibullDistribution.LogCdfPointwise(a.Real(0), a.Real(1), x),
                static (a, x) => WeibullDistribution.LogSfPointwise(a.Real(0), a.Real(1), x)],
            new(static (p, l, u) => new WeibullDistribution(p[0], p[1]).LogIntervalProbability(l, u),
                static (a, l, u, d) => WeibullDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u, d),
                static (a, l, u) => WeibullDistribution.LogIntervalProbabilityPointwise(a.Real(0), a.Real(1), l, u))),
    };

    private static readonly Dictionary<string, Case<long>> Discrete = new()
    {
        [nameof(BernoulliDistribution)] = new(["probability"], [[0.3], [0], [1], [0.7], [0.5]], [0, 1, 0, 2, -1], CountLimits, 0, 1.5, true,
            static p => new BernoulliDistribution(p[0]),
            static p =>
            {
                var d = new BernoulliDistribution(p[0]);
                return new([d.LogPmf, d.LogCdf, d.LogSf], [d.LogPmf, d.LogCdf, d.LogSf]);
            },
            [static (a, k, d) => BernoulliDistribution.LogPmfPointwise(a.Real(0), k, d), static (a, k, d) => BernoulliDistribution.LogCdfPointwise(a.Real(0), k, d),
                static (a, k, d) => BernoulliDistribution.LogSfPointwise(a.Real(0), k, d)],
            [static (a, k) => BernoulliDistribution.LogPmfPointwise(a.Real(0), k), static (a, k) => BernoulliDistribution.LogCdfPointwise(a.Real(0), k),
                static (a, k) => BernoulliDistribution.LogSfPointwise(a.Real(0), k)],
            null),
        [nameof(BinomialDistribution)] = new(["trials", "probability"], [[10, 0.3], [0, 0.5], [5, 1], [20, 0.9], [1099511627776, 0.5]], [3, 0, 5, 25, -1], CountLimits, 1, 1.5, true,
            static p => new BinomialDistribution((long)p[0], p[1]),
            static p =>
            {
                var d = new BinomialDistribution((long)p[0], p[1]);
                return new([d.LogPmf, d.LogCdf, d.LogSf], [d.LogPmf, d.LogCdf, d.LogSf]);
            },
            [static (a, k, d) => BinomialDistribution.LogPmfPointwise(a.Integer(0), a.Real(1), k, d), static (a, k, d) => BinomialDistribution.LogCdfPointwise(a.Integer(0), a.Real(1), k, d),
                static (a, k, d) => BinomialDistribution.LogSfPointwise(a.Integer(0), a.Real(1), k, d)],
            [static (a, k) => BinomialDistribution.LogPmfPointwise(a.Integer(0), a.Real(1), k), static (a, k) => BinomialDistribution.LogCdfPointwise(a.Integer(0), a.Real(1), k),
                static (a, k) => BinomialDistribution.LogSfPointwise(a.Integer(0), a.Real(1), k)],
            null),
        [nameof(GeometricDistribution)] = new(["probability"], [[0.3], [1], [0.05], [0.9], [0.5]], [0, 3, 10, 1, -2], CountLimits, 0, 0, true,
            static p => new GeometricDistribution(p[0]),
            static p =>
            {
                var d = new GeometricDistribution(p[0]);
                return new([d.LogPmf, d.LogCdf, d.LogSf], [d.LogPmf, d.LogCdf, d.LogSf]);
            },
            [static (a, k, d) => GeometricDistribution.LogPmfPointwise(a.Real(0), k, d), static (a, k, d) => GeometricDistribution.LogCdfPointwise(a.Real(0), k, d),
                static (a, k, d) => GeometricDistribution.LogSfPointwise(a.Real(0), k, d)],
            [static (a, k) => GeometricDistribution.LogPmfPointwise(a.Real(0), k), static (a, k) => GeometricDistribution.LogCdfPointwise(a.Real(0), k),
                static (a, k) => GeometricDistribution.LogSfPointwise(a.Real(0), k)],
            null),
        [nameof(NegativeBinomialDistribution)] = new(["successes", "probability"], [[2.5, 0.3], [1, 1], [0.5, 0.05], [10, 0.9], [3, 0.5]], [0, 3, 10, 1, -2], CountLimits, 0, 0, true,
            static p => new NegativeBinomialDistribution(p[0], p[1]),
            static p =>
            {
                var d = new NegativeBinomialDistribution(p[0], p[1]);
                return new([d.LogPmf, d.LogCdf, d.LogSf], [d.LogPmf, d.LogCdf, d.LogSf]);
            },
            [static (a, k, d) => NegativeBinomialDistribution.LogPmfPointwise(a.Real(0), a.Real(1), k, d), static (a, k, d) => NegativeBinomialDistribution.LogCdfPointwise(a.Real(0), a.Real(1), k, d),
                static (a, k, d) => NegativeBinomialDistribution.LogSfPointwise(a.Real(0), a.Real(1), k, d)],
            [static (a, k) => NegativeBinomialDistribution.LogPmfPointwise(a.Real(0), a.Real(1), k), static (a, k) => NegativeBinomialDistribution.LogCdfPointwise(a.Real(0), a.Real(1), k),
                static (a, k) => NegativeBinomialDistribution.LogSfPointwise(a.Real(0), a.Real(1), k)],
            null),
        [nameof(PoissonDistribution)] = new(["rate"], [[3.2], [0], [0.01], [50], [1]], [3, 0, 0, 60, -1], CountLimits, 0, -1, true,
            static p => new PoissonDistribution(p[0]),
            static p =>
            {
                var d = new PoissonDistribution(p[0]);
                return new([d.LogPmf, d.LogCdf, d.LogSf], [d.LogPmf, d.LogCdf, d.LogSf]);
            },
            [static (a, k, d) => PoissonDistribution.LogPmfPointwise(a.Real(0), k, d), static (a, k, d) => PoissonDistribution.LogCdfPointwise(a.Real(0), k, d),
                static (a, k, d) => PoissonDistribution.LogSfPointwise(a.Real(0), k, d)],
            [static (a, k) => PoissonDistribution.LogPmfPointwise(a.Real(0), k), static (a, k) => PoissonDistribution.LogCdfPointwise(a.Real(0), k),
                static (a, k) => PoissonDistribution.LogSfPointwise(a.Real(0), k)],
            null),
        [nameof(DiscreteUniformDistribution)] = new(["lower", "upper"], [[0, 10], [3, 3], [-5, 5], [-1000000000000000.0, 1000000000000000.0], [0, 1]], [5, 3, -6, 0, 2], CountLimits, 1, -1, false,
            static p => new DiscreteUniformDistribution((long)p[0], (long)p[1]),
            static p =>
            {
                var d = new DiscreteUniformDistribution((long)p[0], (long)p[1]);
                return new([d.LogPmf, d.LogCdf, d.LogSf], [d.LogPmf, d.LogCdf, d.LogSf]);
            },
            [static (a, k, d) => DiscreteUniformDistribution.LogPmfPointwise(a.Integer(0), a.Integer(1), k, d), static (a, k, d) => DiscreteUniformDistribution.LogCdfPointwise(a.Integer(0), a.Integer(1), k, d),
                static (a, k, d) => DiscreteUniformDistribution.LogSfPointwise(a.Integer(0), a.Integer(1), k, d)],
            [static (a, k) => DiscreteUniformDistribution.LogPmfPointwise(a.Integer(0), a.Integer(1), k), static (a, k) => DiscreteUniformDistribution.LogCdfPointwise(a.Integer(0), a.Integer(1), k),
                static (a, k) => DiscreteUniformDistribution.LogSfPointwise(a.Integer(0), a.Integer(1), k)],
            null),
    };

    public static TheoryData<string> ContinuousNames => [.. Continuous.Keys];

    public static TheoryData<string> DiscreteNames => [.. Discrete.Keys];

    [Theory]
    [MemberData(nameof(ContinuousNames))]
    public void ContinuousInstanceMethodsMatchSinglePoints(string name) => InstanceMethodsMatchSinglePoints(name, Continuous[name]);

    [Theory]
    [MemberData(nameof(DiscreteNames))]
    public void DiscreteInstanceMethodsMatchSinglePoints(string name) => InstanceMethodsMatchSinglePoints(name, Discrete[name]);

    [Theory]
    [MemberData(nameof(ContinuousNames))]
    public void ContinuousInstanceMethodsWorkInPlace(string name)
    {
        var c = Continuous[name];
        double[] grid = [.. c.X, .. c.Limits];
        var distribution = c.Create(c.Points[0]);
        var methods = c.Instance(c.Points[0]);
        for (int f = 0; f < 3; f++)
        {
            double[] expected = [.. grid.Select(x => Single(distribution, f, x))];
            var buffer = new Vector<double>(grid);
            methods.Into[f](buffer, buffer);
            Same(expected, buffer, $"{name} in place {f}");
        }
    }

    [Theory]
    [MemberData(nameof(ContinuousNames))]
    public void ContinuousStaticMethodsMatchSinglePoints(string name) => StaticMethodsMatchSinglePoints(name, Continuous[name]);

    [Theory]
    [MemberData(nameof(DiscreteNames))]
    public void DiscreteStaticMethodsMatchSinglePoints(string name) => StaticMethodsMatchSinglePoints(name, Discrete[name]);

    [Theory]
    [MemberData(nameof(ContinuousNames))]
    public void IntervalProbabilitiesMatchSinglePoints(string name)
    {
        var c = Continuous[name];
        var interval = c.Interval!;
        double[] upper = c.X;
        double[] lower = [.. upper.Select(x => x - 0.25 * Math.Abs(x) - 0.1)];
        foreach (var (mask, stride) in Layouts(c.Points[0].Length))
        {
            var arguments = new Arguments(c.Points, mask, stride);
            double[] expected = [.. Enumerable.Range(0, upper.Length).Select(i => interval.Single(arguments.Point(i), lower[i], upper[i]))];
            var destination = Filled(upper.Length);
            interval.Into(arguments, lower, upper, destination);
            Same(expected, destination, $"{name} interval mask {mask} stride {stride}");
            Same(expected, interval.Allocate(arguments, lower, upper), $"{name} new interval mask {mask} stride {stride}");
        }

        var limits = new Arguments(c.Points, 0);
        Assert.Throws<ArgumentException>(() => interval.Allocate(limits, lower, upper[1..]));
        Assert.Throws<ArgumentException>("destination", () => interval.Into(limits, lower, upper, Filled(upper.Length - 1)));
    }

    [Theory]
    [MemberData(nameof(ContinuousNames))]
    public void ContinuousParametersAreValidatedBeforeWriting(string name) => ParametersAreValidatedBeforeWriting(name, Continuous[name]);

    [Theory]
    [MemberData(nameof(DiscreteNames))]
    public void DiscreteParametersAreValidatedBeforeWriting(string name) => ParametersAreValidatedBeforeWriting(name, Discrete[name]);

    [Theory]
    [MemberData(nameof(ContinuousNames))]
    public void ContinuousLengthsMustMatch(string name) => LengthsMustMatch(Continuous[name]);

    [Theory]
    [MemberData(nameof(DiscreteNames))]
    public void DiscreteLengthsMustMatch(string name) => LengthsMustMatch(Discrete[name]);

    [Fact]
    public void SinglePointMethodsAcceptExplicitlyTypedArguments()
    {
        // 一括評価のオーバーロードがある単点のメソッドは、引数の型を明示した default と、型を明示したデリゲートで受けられる。
        {
            var d = new BetaDistribution(1.4, 2.2);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(BetaDistribution));
        }

        {
            var d = new CauchyDistribution(-0.4, 1.2);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(CauchyDistribution));
        }

        {
            var d = new ChiSquaredDistribution(3.4);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(ChiSquaredDistribution));
        }

        {
            var d = new ExponentialDistribution(1.3);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(ExponentialDistribution));
        }

        {
            var d = new FDistribution(3, 7);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(FDistribution));
        }

        {
            var d = new GammaDistribution(1.4, 1.2);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(GammaDistribution));
        }

        {
            var d = new GumbelDistribution(-0.4, 1.2);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(GumbelDistribution));
        }

        {
            var d = new InverseGammaDistribution(1.4, 1.2);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(InverseGammaDistribution));
        }

        {
            var d = new LaplaceDistribution(-0.4, 1.2);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(LaplaceDistribution));
        }

        {
            var d = new LogNormalDistribution(-0.4, 1.2);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(LogNormalDistribution));
        }

        {
            var d = new LogisticDistribution(-0.4, 1.2);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(LogisticDistribution));
        }

        {
            var d = new NormalDistribution(-0.4, 1.2);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(NormalDistribution));
        }

        {
            var d = new StudentTDistribution(4.3, -0.4, 1.2);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(StudentTDistribution));
        }

        {
            var d = new UniformDistribution(-5, 5);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(UniformDistribution));
        }

        {
            var d = new WeibullDistribution(1.4, 1.2);
            Func<double, double> logPdf = d.LogPdf;
            Func<double, double> logCdf = d.LogCdf;
            Func<double, double> logSf = d.LogSf;
            Func<double, double, double> interval = d.LogIntervalProbability;
            Same([logPdf(0), logCdf(0), logSf(0), interval(0, 1)],
                [d.LogPdf(default(double)), d.LogCdf(default(double)), d.LogSf(default(double)), d.LogIntervalProbability(default(double), 1)],
                nameof(WeibullDistribution));
        }

        {
            var d = new BernoulliDistribution(0.3);
            Func<long, double> logPmf = d.LogPmf;
            Func<long, double> logCdf = d.LogCdf;
            Func<long, double> logSf = d.LogSf;
            Same([logPmf(0), logCdf(0), logSf(0)], [d.LogPmf(default(long)), d.LogCdf(default(long)), d.LogSf(default(long))], nameof(BernoulliDistribution));
        }

        {
            var d = new BinomialDistribution(10, 0.3);
            Func<long, double> logPmf = d.LogPmf;
            Func<long, double> logCdf = d.LogCdf;
            Func<long, double> logSf = d.LogSf;
            Same([logPmf(0), logCdf(0), logSf(0)], [d.LogPmf(default(long)), d.LogCdf(default(long)), d.LogSf(default(long))], nameof(BinomialDistribution));
        }

        {
            var d = new GeometricDistribution(0.3);
            Func<long, double> logPmf = d.LogPmf;
            Func<long, double> logCdf = d.LogCdf;
            Func<long, double> logSf = d.LogSf;
            Same([logPmf(0), logCdf(0), logSf(0)], [d.LogPmf(default(long)), d.LogCdf(default(long)), d.LogSf(default(long))], nameof(GeometricDistribution));
        }

        {
            var d = new NegativeBinomialDistribution(2.5, 0.3);
            Func<long, double> logPmf = d.LogPmf;
            Func<long, double> logCdf = d.LogCdf;
            Func<long, double> logSf = d.LogSf;
            Same([logPmf(0), logCdf(0), logSf(0)], [d.LogPmf(default(long)), d.LogCdf(default(long)), d.LogSf(default(long))], nameof(NegativeBinomialDistribution));
        }

        {
            var d = new PoissonDistribution(3.2);
            Func<long, double> logPmf = d.LogPmf;
            Func<long, double> logCdf = d.LogCdf;
            Func<long, double> logSf = d.LogSf;
            Same([logPmf(0), logCdf(0), logSf(0)], [d.LogPmf(default(long)), d.LogCdf(default(long)), d.LogSf(default(long))], nameof(PoissonDistribution));
        }

        {
            var d = new DiscreteUniformDistribution(0, 10);
            Func<long, double> logPmf = d.LogPmf;
            Func<long, double> logCdf = d.LogCdf;
            Func<long, double> logSf = d.LogSf;
            Same([logPmf(0), logCdf(0), logSf(0)], [d.LogPmf(default(long)), d.LogCdf(default(long)), d.LogSf(default(long))], nameof(DiscreteUniformDistribution));
        }
    }

    [Fact]
    public void ArgumentsAreValidatedBeforeTheResultIsAllocated()
    {
        double[] one = [0.5];
        long[] count = [1];
        Assert.Throws<ArgumentOutOfRangeException>("standardDeviation", () => NormalDistribution.LogPdfPointwise(0, -1, Huge(one)));
        Assert.Throws<ArgumentOutOfRangeException>("mean", () => NormalDistribution.LogPdfPointwise(Huge([double.NaN]), 1, Huge(one)));
        Assert.Throws<ArgumentException>("standardDeviation", () => NormalDistribution.LogCdfPointwise(0, new Vector<double>(2), Huge(one)));
        Assert.Throws<ArgumentException>("upperLimits", () => NormalDistribution.LogIntervalProbabilityPointwise(0, 1, Huge(one), one));
        Assert.Throws<ArgumentException>("upperLimits", () => new NormalDistribution(0, 1).LogIntervalProbability(Huge(one), one));
        Assert.Throws<ArgumentOutOfRangeException>("shape", () => GammaDistribution.LogIntervalProbabilityPointwise(-1, 1, Huge(one), Huge(one)));
        Assert.Throws<ArgumentException>("scale", () =>
            GammaDistribution.LogIntervalProbabilityPointwise(1, new Vector<double>(2), Huge(one), Huge(one)));
        Assert.Throws<ArgumentOutOfRangeException>("rate", () => PoissonDistribution.LogPmfPointwise(-1, Huge(count)));
        Assert.Throws<ArgumentOutOfRangeException>("trials", () => BinomialDistribution.LogSfPointwise(Huge([-1L]), 0.5, Huge(count)));
        Assert.Throws<ArgumentException>("weights", () => CategoricalDistribution.LogPmfPointwise(new Matrix<double>(3, 2), Huge(count)));
        double[] negative = [1, -1];
        Assert.Throws<ArgumentOutOfRangeException>("weights", () =>
            CategoricalDistribution.LogCdfPointwise(new ReadOnlyMatrixSpan<double>(negative, [2, HugeLength[0]], [1, 0]), Huge(count)));
    }

    [Fact]
    public void OverlapChecksUseTheBytesEachElementOccupies()
    {
        // 間隔 3 の long の入力はバイト 0–7 と 24–31、9 バイト目から始まる間隔 3 の double の出力は 9–16 と 33–40 を参照し、重ならない。
        byte[] buffer = new byte[64];
        var counts = new ReadOnlyVectorSpan<long>(MemoryMarshal.Cast<byte, long>(buffer.AsSpan()), [2], [3]);
        var output = new VectorSpan<double>(MemoryMarshal.Cast<byte, double>(buffer.AsSpan(9)), [2], [3]);
        new PoissonDistribution(2).LogPmf(counts, output);
        Same([-2.0, -2.0], [output[0], output[1]], "disjoint integer layout");
        Assert.Equal(0, counts[1]);

        // 出力の間隔を 1 にするとバイト 9–24 を参照し、入力の 24 バイト目と重なる。
        Assert.Throws<ArgumentException>("destination", () => new PoissonDistribution(2).LogPmf(
            new ReadOnlyVectorSpan<long>(MemoryMarshal.Cast<byte, long>(buffer.AsSpan()), [2], [3]),
            new VectorSpan<double>(MemoryMarshal.Cast<byte, double>(buffer.AsSpan(9)), [2], [1])));

        // 同じ要素型でも、先頭のずれが要素の大きさの倍数でない配置は参照するバイト範囲で判定する。
        buffer.AsSpan().Clear();
        var points = new ReadOnlyVectorSpan<double>(MemoryMarshal.Cast<byte, double>(buffer.AsSpan()), [2], [3]);
        new NormalDistribution(0, 1).LogPdf(points, output);
        double density = new NormalDistribution(0, 1).LogPdf(0);
        Same([density, density], [output[0], output[1]], "disjoint real layout");
        Assert.Throws<ArgumentException>("destination", () => new NormalDistribution(0, 1).LogPdf(
            new ReadOnlyVectorSpan<double>(MemoryMarshal.Cast<byte, double>(buffer.AsSpan()), [2], [3]),
            new VectorSpan<double>(MemoryMarshal.Cast<byte, double>(buffer.AsSpan(9)), [2], [1])));
    }

    [Fact]
    public void ExactAliasesAreAllowedAndPartialOverlapsAreRejected()
    {
        double[] means = [-0.4, 0.3, 1.1, -2.0];
        double[] x = [-2.5, -0.3, 0.4, 3.1];
        double[] expected = [.. means.Select((mean, i) => new NormalDistribution(mean, 1.5).LogPdf(x[i]))];

        var meanBuffer = new Vector<double>(means);
        NormalDistribution.LogPdfPointwise(meanBuffer, 1.5, x, meanBuffer);
        Same(expected, meanBuffer, "parameter alias");

        var pointBuffer = new Vector<double>(x);
        NormalDistribution.LogPdfPointwise(new Vector<double>(means), 1.5, pointBuffer, pointBuffer);
        Same(expected, pointBuffer, "observation alias");

        var storage = new Vector<double>([.. x, 0]);
        Assert.Throws<ArgumentException>("destination", () => NormalDistribution.LogPdfPointwise(0, 1.5, storage[..4], storage[1..]));
        Assert.Throws<ArgumentException>("destination", () => NormalDistribution.LogPdfPointwise(storage[..4], 1.5, x, storage[1..]));
        Assert.Throws<ArgumentException>("destination", () => new NormalDistribution(0, 1.5).LogPdf(storage[..4], storage[1..]));
        Assert.Throws<ArgumentException>("destination", () => new NormalDistribution(0, 1.5).LogSf(storage[1..], storage[..4]));

        var lower = new Vector<double>([-1.0, 0, 1, 2]);
        double[] upper = [0.5, 1, 2, 3];
        double[] intervals = [.. upper.Select((u, i) => new NormalDistribution(means[i], 1.5).LogIntervalProbability(lower[i], u))];
        NormalDistribution.LogIntervalProbabilityPointwise(new Vector<double>(means), 1.5, lower, upper, lower);
        Same(intervals, lower, "interval alias");
        Assert.Throws<ArgumentException>("destination", () =>
            NormalDistribution.LogIntervalProbabilityPointwise(new Vector<double>(means), 1.5, storage[1..], upper, storage[..4]));
    }

    [Fact]
    public void DiscreteDestinationsMustNotOverlapIntegerInputs()
    {
        long[] k = [3, 0, 5, 7];
        Assert.Throws<ArgumentException>("destination", () =>
            new PoissonDistribution(2).LogPmf(k, MemoryMarshal.Cast<long, double>(k.AsSpan())));
        Assert.Throws<ArgumentException>("destination", () =>
            PoissonDistribution.LogPmfPointwise(2, k, MemoryMarshal.Cast<long, double>(k.AsSpan())));

        long[] trials = [10, 0, 5, 9];
        Assert.Throws<ArgumentException>("destination", () =>
            BinomialDistribution.LogCdfPointwise(new ReadOnlyVectorSpan<long>(trials), 0.3, k, MemoryMarshal.Cast<long, double>(trials.AsSpan())));

        double[] probabilities = [0.3, 0.5, 1, 0.9];
        double[] expected = [.. probabilities.Select((p, i) => new BinomialDistribution(trials[i], p).LogSf(k[i]))];
        var buffer = new Vector<double>(probabilities);
        BinomialDistribution.LogSfPointwise(new ReadOnlyVectorSpan<long>(trials), buffer, k, buffer);
        Same(expected, buffer, "probability alias");
    }

    [Fact]
    public void ConstantArgumentsSelectTheOverloadsWithoutGradients()
    {
        var x = new Vector<double>([0.5, 2]);
        var k = new Vector<long>([1, 3]);
        Vector<double> normal = NormalDistribution.LogPdfPointwise(0, 1, x);
        Vector<double> binomial = BinomialDistribution.LogPmfPointwise(10, 0.3, k);
        Vector<double> interval = GammaDistribution.LogIntervalProbabilityPointwise(2, 1, x, x);
        Vector<double> categorical = CategoricalDistribution.LogPmfPointwise(Matrix<double>.FromColumnMajor(4, 2, [1, 2, 3, 4, 4, 3, 2, 1]), k);
        Same([new NormalDistribution(0, 1).LogPdf(0.5), new NormalDistribution(0, 1).LogPdf(2)], normal, "normal");
        Same([new BinomialDistribution(10, 0.3).LogPmf(1), new BinomialDistribution(10, 0.3).LogPmf(3)], binomial, "binomial");
        Same([double.NegativeInfinity, double.NegativeInfinity], interval, "interval");
        Same([Math.Log(0.2), Math.Log(0.1)], categorical, "categorical");

        var tape = new Tape();
        VectorNode<double> normalNodes = NormalDistribution.LogPdfPointwise(tape.Leaf(0.0), 1, x);
        VectorNode<double> binomialNodes = BinomialDistribution.LogPmfPointwise(10, tape.Leaf(0.3), k);
        Assert.True(normalNodes.RequiresGradient);
        Assert.True(binomialNodes.RequiresGradient);
    }

    [Fact]
    public void CategoricalMethodsMatchSinglePoints()
    {
        double[][] columns = [[1, 2, 3], [0, 5, 1e-3], [1e6, 1, 1], [0.2, 0.2, 0.6], [3, 0, 0]];
        long[] k = [0, 1, 0, 2, -1];
        long[] grid = [.. k, .. CountLimits, 3];
        var weights = Matrix<double>.FromColumnMajor(3, columns.Length, [.. columns.SelectMany(column => column)]);
        var transposed = Matrix<double>.FromRowMajor(columns.Length, 3, [.. columns.SelectMany(column => column)]);
        for (int f = 0; f < 3; f++)
        {
            foreach (double[] column in columns)
            {
                var distribution = new CategoricalDistribution(column);
                double[] single = [.. grid.Select(value => Single(distribution, f, value))];
                var destination = Filled(grid.Length);
                InstanceInto<long>[] into = [distribution.LogPmf, distribution.LogCdf, distribution.LogSf];
                InstanceAllocate<long>[] allocate = [distribution.LogPmf, distribution.LogCdf, distribution.LogSf];
                into[f](grid, destination);
                Same(single, destination, $"categorical instance {f}");
                Same(single, allocate[f](grid), $"categorical new instance {f}");
            }

            double[] expected = [.. columns.Select((column, i) => Single(new CategoricalDistribution(column), f, k[i]))];
            Same(expected, CategoricalStatic(f, weights, k), $"categorical static {f}");
            Same(expected, CategoricalStatic(f, transposed.T, k), $"categorical strided {f}");
        }
    }

    [Fact]
    public void CategoricalWeightsAreValidatedBeforeWriting()
    {
        long[] k = [0, 1];
        Matrix<double>[] invalid =
        [
            Matrix<double>.FromColumnMajor(2, 2, [1, 1, 1, -1]),
            Matrix<double>.FromColumnMajor(2, 2, [1, 1, 0, 0]),
            Matrix<double>.FromColumnMajor(2, 2, [1, 1, double.NaN, 1]),
            Matrix<double>.FromColumnMajor(2, 2, [1, 1, double.MaxValue, double.MaxValue]),
        ];
        foreach (var weights in invalid)
        {
            var destination = Filled(2);
            Assert.Throws<ArgumentOutOfRangeException>("weights", () => CategoricalDistribution.LogPmfPointwise(weights, k, destination));
            Assert.Throws<ArgumentOutOfRangeException>("weights", () => CategoricalDistribution.LogCdfPointwise(weights, k));
            Assert.All(destination.ToArray(), value => Assert.Equal(Sentinel, value));
        }

        var valid = Matrix<double>.FromColumnMajor(2, 2, [1, 1, 1, 3]);
        Assert.Throws<ArgumentException>("weights", () => CategoricalDistribution.LogSfPointwise(valid, new ReadOnlyVectorSpan<long>((long[])[0, 1, 1])));
        Assert.Throws<ArgumentException>("weights", () => CategoricalDistribution.LogPmfPointwise(new Matrix<double>(0, 2), k));
        Assert.Throws<ArgumentException>("destination", () => CategoricalDistribution.LogPmfPointwise(valid, k, Filled(3)));
        Assert.Empty(CategoricalDistribution.LogPmfPointwise(new Matrix<double>(0, 0), default).ToArray());
        Assert.Empty(CategoricalDistribution.LogPmfPointwise(new Matrix<double>(3, 0), default).ToArray());

        var storage = Matrix<double>.FromColumnMajor(2, 2, [1, 1, 1, 3]);
        Assert.Throws<ArgumentException>("destination", () => CategoricalDistribution.LogPmfPointwise(storage, k, storage.Column(1)));
        Assert.Throws<ArgumentException>("destination", () =>
            CategoricalDistribution.LogPmfPointwise(valid, k, MemoryMarshal.Cast<long, double>(k.AsSpan())));
    }

    [Fact]
    public void DestinationOverloadsDoNotAllocate()
    {
        var continuous = Continuous.Values.Select(c => Prepare(c, includeInterval: true)).ToArray();
        var discrete = Discrete.Values.Select(c => Prepare(c, includeInterval: false)).ToArray();
        var weights = Matrix<double>.FromColumnMajor(3, 4, [1, 2, 3, 0, 5, 1e-3, 1e6, 1, 1, 0.2, 0.2, 0.6]);
        long[] categories = [0, 1, 0, 2];
        var categorical = new CategoricalDistribution(1, 2, 3);
        var output = new Vector<double>(categories.Length);
        for (int i = 0; i < 4; i++)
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
            foreach (var run in continuous)
            {
                run();
            }

            foreach (var run in discrete)
            {
                run();
            }

            categorical.LogCdf(categories, output);
            CategoricalDistribution.LogSfPointwise(weights, categories, output);
        }
    }

    private static Action Prepare<TValue>(Case<TValue> c, bool includeInterval)
        where TValue : unmanaged, INumberBase<TValue>
    {
        var methods = c.Instance(c.Points[0]);
        int all = (1 << c.Points[0].Length) - 1;
        Arguments[] layouts = [new(c.Points, 0), new(c.Points, all), new(c.Points, 1, stride: 2)];
        var destination = new Vector<double>(c.X.Length);
        double[] lower = [.. c.X.Select(x => double.CreateTruncating(x) - 1)];
        double[] upper = [.. c.X.Select(x => double.CreateTruncating(x))];
        return () =>
        {
            for (int f = 0; f < 3; f++)
            {
                methods.Into[f](c.X, destination);
                foreach (var arguments in layouts)
                {
                    c.Static[f](arguments, c.X, destination);
                }
            }

            if (includeInterval)
            {
                foreach (var arguments in layouts)
                {
                    c.Interval!.Into(arguments, lower, upper, destination);
                }
            }
        };
    }

    private static void InstanceMethodsMatchSinglePoints<TValue>(string name, Case<TValue> c)
        where TValue : unmanaged, INumberBase<TValue>
    {
        TValue[] grid = [.. c.X, .. c.Limits];
        for (int point = 0; point < c.Points.Length; point++)
        {
            double[] p = c.Points[point];
            var distribution = c.Create(p);
            var methods = c.Instance(p);
            for (int f = 0; f < 3; f++)
            {
                double[] expected = [.. grid.Select(x => Single(distribution, f, x))];
                if (f == 0)
                {
                    SameAsReference(Reference(name, point), expected, $"{name}({string.Join(", ", p)}) single");
                }

                var destination = Filled(grid.Length);
                methods.Into[f](grid, destination);
                Same(expected, destination, $"{name}({string.Join(", ", p)}) {f}");
                Same(expected, methods.Allocate[f](grid), $"{name}({string.Join(", ", p)}) new {f}");
            }

            Assert.Empty(methods.Allocate[0](default).ToArray());
            Assert.Throws<ArgumentException>("destination", () => methods.Into[1](grid, Filled(grid.Length + 1)));
        }
    }

    private static void StaticMethodsMatchSinglePoints<TValue>(string name, Case<TValue> c)
        where TValue : unmanaged, INumberBase<TValue>
    {
        foreach (var (mask, stride) in Layouts(c.Points[0].Length))
        {
            var arguments = new Arguments(c.Points, mask, stride);
            for (int f = 0; f < 3; f++)
            {
                double[] expected = [.. Enumerable.Range(0, c.X.Length).Select(i => Single(c.Create(arguments.Point(i)), f, c.X[i]))];
                var destination = Filled(c.X.Length);
                c.Static[f](arguments, c.X, destination);
                Same(expected, destination, $"{name} {f} mask {mask} stride {stride}");
                Same(expected, c.StaticNew[f](arguments, c.X), $"{name} new {f} mask {mask} stride {stride}");
                if (f == 0 && mask == (1 << c.Points[0].Length) - 1)
                {
                    double[] references = [.. Enumerable.Range(0, c.X.Length).Select(i => Reference(name, i)[i])];
                    SameAsReference(references, destination, $"{name} reference stride {stride}");
                }
            }
        }
    }

    private static void ParametersAreValidatedBeforeWriting<TValue>(string name, Case<TValue> c)
        where TValue : unmanaged, INumberBase<TValue>
    {
        int count = c.Points[0].Length;
        int all = (1 << count) - 1;
        double[][] points = [.. c.Points.Select(p => (double[])p.Clone())];
        points[^1][c.InvalidIndex] = c.InvalidValue;
        foreach (int mask in (int[])[all, 1 << c.InvalidIndex])
        {
            var arguments = new Arguments(points, mask);
            for (int f = 0; f < 3; f++)
            {
                var destination = Filled(c.X.Length);
                Assert.Throws<ArgumentOutOfRangeException>(() => c.Static[f](arguments, c.X, destination));
                Assert.All(destination.ToArray(), value => Assert.Equal(Sentinel, value));
            }

            if (c.Interval is { } interval)
            {
                var destination = Filled(c.X.Length);
                double[] limits = [.. c.X.Select(x => double.CreateTruncating(x))];
                Assert.Throws<ArgumentOutOfRangeException>(() => interval.Into(arguments, limits, limits, destination));
                Assert.All(destination.ToArray(), value => Assert.Equal(Sentinel, value));
            }
        }

        double[][] invalidFirst = [points[^1], .. points[..^1]];
        Assert.Throws<ArgumentOutOfRangeException>(() => c.StaticNew[0](new Arguments(invalidFirst, 0), c.X));
        Assert.Throws<ArgumentOutOfRangeException>(() => c.StaticNew[0](new Arguments(invalidFirst, 0), default));

        // 点が 0 個でも、共通のパラメータは自動微分側と同じく検証する。
        var empty = new Arguments(invalidFirst, all & ~(1 << c.InvalidIndex), length: 0);
        if (c.ValidatesAlone)
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => c.StaticNew[1](empty, default));
            if (c.Interval is { } interval)
            {
                Assert.Throws<ArgumentOutOfRangeException>(() => interval.Allocate(empty, default, default));
            }
        }
        else
        {
            Assert.Empty(c.StaticNew[1](empty, default).ToArray());
        }

        Assert.Empty(c.StaticNew[2](new Arguments(c.Points, all, length: 0), default).ToArray());
        _ = name;
    }

    private static void LengthsMustMatch<TValue>(Case<TValue> c)
        where TValue : unmanaged, INumberBase<TValue>
    {
        int count = c.Points[0].Length;
        for (int j = 0; j < count; j++)
        {
            var shorter = new Arguments(c.Points, 1 << j, length: c.X.Length - 1);
            Assert.Throws<ArgumentException>(c.Names[j], () => c.StaticNew[0](shorter, c.X));
            Assert.Throws<ArgumentException>(c.Names[j], () => c.Static[1](shorter, c.X, Filled(c.X.Length)));
        }

        Assert.Throws<ArgumentException>("destination", () => c.Static[2](new Arguments(c.Points, 0), c.X, Filled(c.X.Length - 1)));
        Assert.Throws<ArgumentException>("destination", () => c.Static[2](new Arguments(c.Points, 1), c.X, Filled(c.X.Length + 1)));
    }

    private static IEnumerable<(int Mask, int Stride)> Layouts(int count)
    {
        int all = (1 << count) - 1;
        yield return (0, 1);
        yield return (all, 1);
        yield return (all, 2);
        if (count > 1)
        {
            for (int j = 0; j < count; j++)
            {
                yield return (1 << j, 1);
                yield return (all & ~(1 << j), 2);
            }
        }
    }

    private static Vector<double> CategoricalStatic(int f, ReadOnlyMatrixSpan<double> weights, long[] k)
    {
        var destination = Filled(k.Length);
        switch (f)
        {
            case 0:
                CategoricalDistribution.LogPmfPointwise(weights, k, destination);
                Same(destination.ToArray(), CategoricalDistribution.LogPmfPointwise(weights, k), "categorical new 0");
                break;
            case 1:
                CategoricalDistribution.LogCdfPointwise(weights, k, destination);
                Same(destination.ToArray(), CategoricalDistribution.LogCdfPointwise(weights, k), "categorical new 1");
                break;
            default:
                CategoricalDistribution.LogSfPointwise(weights, k, destination);
                Same(destination.ToArray(), CategoricalDistribution.LogSfPointwise(weights, k), "categorical new 2");
                break;
        }

        return destination;
    }

    private static double Single<TValue>(IUnivariateDistribution<TValue> distribution, int function, TValue x) => function switch
    {
        0 => distribution is IContinuousDistribution continuous
            ? continuous.LogPdf((double)(object)x!)
            : ((IDiscreteDistribution)distribution).LogPmf((long)(object)x!),
        1 => distribution.LogCdf(x),
        _ => distribution.LogSf(x),
    };

    private static double[] Reference(string name, int point) => [.. DensityReferences[name][point].Select(BitConverter.UInt64BitsToDouble)];

    private static ReadOnlyVectorSpan<T> Huge<T>(T[] value)
        where T : unmanaged, INumberBase<T> => new(value, HugeLength, Broadcast);

    private static Vector<double> Filled(int length)
    {
        var vector = new Vector<double>(length);
        vector.AsSpan().Fill(Sentinel);
        return vector;
    }

    private static void Same(double[] expected, Vector<double> actual, string context) => Same(expected, actual.ToArray(), context);

    private static void Same(double[] expected, double[] actual, string context)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double value = actual[i];
            bool same = double.IsNaN(expected[i])
                ? double.IsNaN(value)
                : BitConverter.DoubleToInt64Bits(expected[i]) == BitConverter.DoubleToInt64Bits(value);
            Assert.True(same, $"{context}, element {i}: expected {expected[i]:R}, actual {value:R}");
        }
    }

    private static void SameAsReference(double[] expected, Vector<double> actual, string context) => SameAsReference(expected, actual.ToArray(), context);

    // 基準値は Linux（glibc）で生成した。Math.Exp・Math.Log・Math.Pow などは OS の C ライブラリを呼ぶので、真値が丸めの境目に近い入力では
    // C ライブラリごとに末尾のビットが変わる（逆ガンマ分布 (1.4, 1.2) の x = 0.9 で使う Math.Pow(4/3, 1.4) は境目から 0.0003 ulp）。
    // Linux ではビット単位で比べ、それ以外では有限の値に ReferenceTolerance × max(1, |基準値|) までの差を許容する。
    private static void SameAsReference(double[] expected, double[] actual, string context)
    {
        if (OperatingSystem.IsLinux())
        {
            Same(expected, actual, context);
            return;
        }

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double value = actual[i];
            bool close = double.IsFinite(expected[i])
                ? Math.Abs(value - expected[i]) <= ReferenceTolerance * Math.Max(1, Math.Abs(expected[i]))
                : double.IsNaN(expected[i]) ? double.IsNaN(value) : value == expected[i];
            Assert.True(close, $"{context}, element {i}: expected {expected[i]:R}, actual {value:R}");
        }
    }

    private sealed record InstanceMethods<TValue>(InstanceInto<TValue>[] Into, InstanceAllocate<TValue>[] Allocate)
        where TValue : unmanaged, INumberBase<TValue>;

    private sealed record IntervalCase(Func<double[], double, double, double> Single, IntervalInto Into, IntervalAllocate Allocate);

    private sealed record Case<TValue>(string[] Names, double[][] Points, TValue[] X, TValue[] Limits, int InvalidIndex, double InvalidValue,
        bool ValidatesAlone, Func<double[], IUnivariateDistribution<TValue>> Create, Func<double[], InstanceMethods<TValue>> Instance,
        Into<TValue>[] Static, Allocate<TValue>[] StaticNew, IntervalCase? Interval)
        where TValue : unmanaged, INumberBase<TValue>;

    // パラメータを、mask のビットが立つものは点ごとのベクトル（間隔 stride）、それ以外は先頭の点の値を全点で共通に使う形で渡す。
    private sealed class Arguments
    {
        private readonly double[][] points;
        private readonly int perPoint;
        private readonly nint[] lengths;
        private readonly nint[] strides;
        private readonly double[][] reals;
        private readonly long[][] integers;

        internal Arguments(double[][] points, int perPoint, int stride = 1, int length = -1)
        {
            this.points = points;
            this.perPoint = perPoint;
            lengths = [length < 0 ? points.Length : length];
            strides = [stride];
            int count = points[0].Length;
            reals = new double[count][];
            integers = new long[count][];
            for (int j = 0; j < count; j++)
            {
                reals[j] = new double[points.Length * stride];
                integers[j] = new long[points.Length * stride];
                for (int i = 0; i < points.Length; i++)
                {
                    reals[j][i * stride] = points[i][j];
                    integers[j][i * stride] = (long)points[i][j];
                }
            }
        }

        internal ScalarSet<double> Real(int index) =>
            IsPerPoint(index) ? new ReadOnlyVectorSpan<double>(reals[index], lengths, strides) : points[0][index];

        internal ScalarSet<long> Integer(int index) =>
            IsPerPoint(index) ? new ReadOnlyVectorSpan<long>(integers[index], lengths, strides) : (long)points[0][index];

        internal double[] Point(int i) => [.. points[0].Select((value, j) => IsPerPoint(j) ? points[i][j] : value)];

        private bool IsPerPoint(int index) => (perPoint & (1 << index)) != 0;
    }
}
