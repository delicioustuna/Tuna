using System.Runtime.CompilerServices;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;
using Tuna.Probabilistic.Inference;
using Tuna.RandomSource;
using Tuna.Statistics.Distributions;

namespace Tuna.Tests.Probabilistic;

[Trait("Probabilistic", "Mcmc")]
public class BijectorRecordingTests
{
    private static readonly double[] Responses = [0.3, -1.2, 2.1, 0.8, -0.4, 1.7];
    private static readonly Vector<double> Concentration = new([1.5, 2.0, 0.7]);

    [Fact]
    public void CompositeBijectorExposesPartsAndRanges()
    {
        CompositeBijector composite = MixedBijector();
        Assert.Equal((20, 21), (composite.UnconstrainedDimension, composite.ConstrainedDimension));
        Assert.Equal(7, composite.Parts.Count);
        Assert.IsType<SimplexBijector>(composite.Parts[2]);
        Assert.IsType<IdentityBijector>(composite.Parts[3]);
        Assert.Equal(0..1, composite.GetUnconstrainedRange(0));
        Assert.Equal(2..4, composite.GetUnconstrainedRange(2));
        Assert.Equal(2..5, composite.GetConstrainedRange(2));
        Assert.Equal(11..17, composite.GetUnconstrainedRange(5));
        Assert.Equal(12..18, composite.GetConstrainedRange(5));
        Assert.Equal(17..20, composite.GetUnconstrainedRange(6));
        Assert.Equal(18..21, composite.GetConstrainedRange(6));
        Assert.Throws<ArgumentOutOfRangeException>(() => composite.GetUnconstrainedRange(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => composite.GetConstrainedRange(7));

        // 恒等変換の部分は、上下限が無限大の BoxBijector と同じ値・勾配になる
        double[] theta = RandomPoint(composite.UnconstrainedDimension, 3);
        var expectedValues = new double[21];
        var actualValues = new double[21];
        Assert.Equal(ReferenceBijector().Forward(theta, expectedValues), composite.Forward(theta, actualValues));
        Assert.Equal(expectedValues, actualValues);
        var recovered = new double[theta.Length];
        composite.Inverse(actualValues, recovered);
        for (int i = 0; i < theta.Length; i++)
        {
            Assert.Equal(theta[i], recovered[i], 1e-12);
        }

        double[] constrainedGradient = RandomPoint(21, 4);
        var expectedGradient = new double[theta.Length];
        var actualGradient = new double[theta.Length];
        ReferenceBijector().PullBack(theta, constrainedGradient, expectedGradient);
        composite.PullBack(theta, constrainedGradient, actualGradient);
        Assert.Equal(expectedGradient, actualGradient);

        var identity = new IdentityBijector(3);
        var x = new double[3];
        Assert.Equal(0, identity.Forward(new double[] { 1, -2, 3 }, x));
        Assert.Equal([1.0, -2, 3], x);
        identity.Inverse(new double[] { 4, 5, 6 }, x);
        Assert.Equal([4.0, 5, 6], x);
        identity.PullBack(new double[3], new double[] { 7, 8, 9 }, x);
        Assert.Equal([7.0, 8, 9], x);
        Assert.Throws<ArgumentException>(() => identity.Forward(new double[2], new double[3]));
        Assert.Throws<ArgumentException>(() => identity.PullBack(new double[3], new double[3], new double[2]));
        Assert.Equal("dimension", Assert.Throws<ArgumentOutOfRangeException>(() => new IdentityBijector(0)).ParamName);
        Assert.Equal("parts", Assert.Throws<ArgumentException>(() => new CompositeBijector(new IdentityBijector(int.MaxValue), new IdentityBijector(1))).ParamName);
        Assert.Throws<ArgumentException>(() => new CompositeBijector(new IdentityBijector(int.MaxValue - 1), new SimplexBijector(3)));
    }

    [Fact]
    public void RecordedTransformMatchesTheHandWrittenTransformedDensity()
    {
        CompositeBijector composite = MixedBijector();
        var constrained = LogDensities.FromAutomaticDifferentiation((tape, x) =>
            MixedModel(tape, x[0], x[1], x[2..5], x[5..9], x[9..12], x[12..18], x[18..21]));
        var expected = new TransformedDifferentiableLogDensity<IDifferentiableLogDensity, CompositeBijector>(constrained, ReferenceBijector());
        IDifferentiableLogDensity whole = WholeDensity(composite);
        IDifferentiableLogDensity parts = PartsDensity(composite);
        var expectedGradient = new double[composite.UnconstrainedDimension];
        var wholeGradient = new double[composite.UnconstrainedDimension];
        var partsGradient = new double[composite.UnconstrainedDimension];
        for (ulong seed = 0; seed < 8; seed++)
        {
            double[] theta = RandomPoint(composite.UnconstrainedDimension, seed);
            double value = expected.LogDensity(theta, expectedGradient);
            Assert.True(double.IsFinite(value));
            Assert.Equal(value, whole.LogDensity(theta, wholeGradient));
            Assert.Equal(value, parts.LogDensity(theta, partsGradient));
            Assert.Equal(value, parts.LogDensity(theta));
            Assert.Equal(expectedGradient, wholeGradient);
            Assert.Equal(expectedGradient, partsGradient);
            Assert.InRange(LogDensities.GradientError(parts, theta), 0, 1e-6);
        }
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(1.0)]
    [InlineData(2.5)]
    [InlineData(-1.5)]
    public void GradientScalesTheLogJacobianByItsAdjoint(double weight)
    {
        CompositeBijector composite = MixedBijector();
        var constrained = LogDensities.FromAutomaticDifferentiation((tape, x) =>
            MixedModel(tape, x[0], x[1], x[2..5], x[5..9], x[9..12], x[12..18], x[18..21]));
        // 制約なしの値を直接使う項も加え、変換を通る勾配と足し合わされることを確かめる
        var whole = LogDensities.FromAutomaticDifferentiation((tape, theta) =>
        {
            (VectorNode<double> x, ScalarNode logJacobian) = LogDensities.RecordTransform(composite, theta);
            return MixedModel(tape, x[0], x[1], x[2..5], x[5..9], x[9..12], x[12..18], x[18..21]) + weight * logJacobian
                - 0.05 * XMath.SumOfSquares(theta);
        });
        var parts = LogDensities.FromAutomaticDifferentiation((tape, theta) =>
        {
            TransformedPartNodes p = LogDensities.RecordTransformParts(composite, theta);
            return MixedModel(tape, p[0][0], p[1][0], p[2], p[3], p[4], p[5], p[6]) + weight * p.LogJacobian
                - 0.05 * XMath.SumOfSquares(theta);
        });
        var values = new double[composite.ConstrainedDimension];
        for (ulong seed = 10; seed < 14; seed++)
        {
            double[] theta = RandomPoint(composite.UnconstrainedDimension, seed);
            double logJacobian = composite.Forward(theta, values);
            double penalty = 0.05 * theta.Sum(v => v * v);
            Assert.Equal(constrained.LogDensity(values) + weight * logJacobian - penalty, parts.LogDensity(theta), 1e-12);
            Assert.Equal(parts.LogDensity(theta), whole.LogDensity(theta), 1e-12);
            Assert.InRange(LogDensities.GradientError(whole, theta), 0, 1e-6);
            Assert.InRange(LogDensities.GradientError(parts, theta), 0, 1e-6);
        }

        // 残りの組み込みの変換、随伴の補正を通る利用者定義の変換、およびそれらを含む複合変換
        var other = new CompositeBijector(
            BoxBijector.Uniform(1, double.NegativeInfinity, 2),
            MatrixBijectors.Covariance(2),
            MatrixBijectors.CorrelationCholesky(3),
            new ExternalBijector(new SimplexBijector(3)),
            new ExternalBijector(new OrderedBijector(3)),
            new CompositeBijector(BoxBijector.Positive(1), new ExternalBijector(new OrderedBijector(2))));
        var otherDensity = LogDensities.FromAutomaticDifferentiation((tape, theta) =>
        {
            TransformedPartNodes p = LogDensities.RecordTransformParts(other, theta);
            return NormalDistribution.LogPdf(1, 2, p[0][0]) + NormalDistribution.LogPdf(0.4, 1, p[1])
                + NormalDistribution.LogPdf(0.2, 0.5, p[2]) + XMath.Dot(XMath.Log(p[3]), tape.Constant(Concentration))
                + NormalDistribution.LogPdf(0, 2, p[4]) + NormalDistribution.LogPdf(0, 1.5, p[5]) + weight * p.LogJacobian;
        });
        var external = new ExternalBijector(new SimplexBijector(4));
        var externalDensity = LogDensities.FromAutomaticDifferentiation((tape, theta) =>
        {
            (VectorNode<double> x, ScalarNode logJacobian) = LogDensities.RecordTransform(external, theta);
            return XMath.Dot(XMath.Log(x), tape.Constant(new Vector<double>([1.5, 2.0, 0.7, 1.2]))) + weight * logJacobian;
        });
        for (ulong seed = 20; seed < 24; seed++)
        {
            Assert.InRange(LogDensities.GradientError(otherDensity, RandomPoint(other.UnconstrainedDimension, seed)), 0, 1e-6);
            Assert.InRange(LogDensities.GradientError(externalDensity, RandomPoint(external.UnconstrainedDimension, seed)), 0, 1e-6);
        }
    }

    [Fact]
    public void UnusedPartsWithOverflowingValuesKeepTheJacobianGradient()
    {
        var composite = new CompositeBijector(
            BoxBijector.Positive(1),
            BoxBijector.Positive(1),
            BoxBijector.Uniform(1, double.NegativeInfinity, 2),
            new OrderedBijector(2),
            MatrixBijectors.Covariance(1),
            MatrixBijectors.CovarianceCholesky(1));
        var parts = LogDensities.FromAutomaticDifferentiation((_, theta) =>
        {
            TransformedPartNodes p = LogDensities.RecordTransformParts(composite, theta);
            return p[0][0] + p.LogJacobian;
        });
        var whole = LogDensities.FromAutomaticDifferentiation((_, theta) =>
        {
            (VectorNode<double> x, ScalarNode logJacobian) = LogDensities.RecordTransform(composite, theta);
            return x[0] + logJacobian;
        });
        double[] theta = [0, 710, 710, 0, 710, 710, 710];
        foreach (IDifferentiableLogDensity density in new[] { parts, whole })
        {
            var gradient = new double[theta.Length];
            Assert.Equal(1 + 6 * 710 + Math.Log(2), density.LogDensity(theta, gradient), 1e-9);
            Assert.Equal([2.0, 1, 1, 0, 1, 2, 1], gradient);
        }
    }

    [Fact]
    public void ConstrainedValuesKeepSmallGradientsWithoutTheLogJacobian()
    {
        var composite = new CompositeBijector(BoxBijector.Positive(1), new OrderedBijector(2), MatrixBijectors.CovarianceCholesky(1));
        var tape = new Tape();
        var gradient = new double[composite.UnconstrainedDimension];
        VectorNode<double> x = LogDensities.RecordTransform(composite, tape.Leaf(new ReadOnlyVectorSpan<double>([-40.0, 0, -40, -40]))).Constrained;
        tape.Gradient(x[0] + x[2] + x[3], new VectorSpan<double>(gradient));
        double small = Math.Exp(-40);
        Assert.Equal(small, gradient[0], small * 1e-15);
        Assert.Equal(1, gradient[1]);
        Assert.Equal(small, gradient[2], small * 1e-15);
        Assert.Equal(small, gradient[3], small * 1e-15);

        // θ = 10¹⁷s − 40 と合成しても、s = 0 での勾配 10¹⁷e⁻⁴⁰ ≈ 0.425 を保つ。複合変換の成分にも随伴が届く
        var composed = new double[1];
        tape.Reset();
        VectorNode<double> s = tape.Leaf(new ReadOnlyVectorSpan<double>([0.0]));
        tape.Gradient(LogDensities.RecordTransform(BoxBijector.Positive(1), 1e17 * s - 40).Constrained[0], new VectorSpan<double>(composed));
        Assert.Equal(1e17 * small, composed[0], 1e-15);

        var pair = new CompositeBijector(BoxBijector.Positive(1), BoxBijector.Uniform(1, -1, 1));
        var whole = LogDensities.FromAutomaticDifferentiation((_, theta) => LogDensities.RecordTransform(pair, theta * 1e17 - 40).Constrained[0]);
        var parts = LogDensities.FromAutomaticDifferentiation((_, theta) => LogDensities.RecordTransformParts(pair, theta * 1e17 - 40)[0][0]);
        foreach (IDifferentiableLogDensity density in new[] { whole, parts })
        {
            var pairGradient = new double[2];
            density.LogDensity(new double[] { 0, 4e-16 }, pairGradient);
            Assert.Equal(1e17 * small, pairGradient[0], 1e-15);
            Assert.Equal(0, pairGradient[1]);
        }
    }

    [Fact]
    public void PartNodesExposeConstrainedValues()
    {
        CompositeBijector composite = MixedBijector();
        double[] theta = RandomPoint(composite.UnconstrainedDimension, 21);
        var values = new double[composite.ConstrainedDimension];
        double logJacobian = composite.Forward(theta, values);
        var tape = new Tape();
        VectorNode<double> leaf = tape.Leaf(new ReadOnlyVectorSpan<double>(theta));
        TransformedPartNodes parts = LogDensities.RecordTransformParts(composite, leaf);
        (VectorNode<double> whole, ScalarNode wholeJacobian) = LogDensities.RecordTransform(composite, leaf);
        Assert.Equal(7, parts.Count);
        Assert.True(parts.LogJacobian.RequiresGradient);
        Assert.Equal(logJacobian, parts.LogJacobian.Value);
        Assert.Equal(logJacobian, wholeJacobian.Value);
        Assert.Equal(values, whole.Value.ToArray());
        for (int i = 0; i < parts.Count; i++)
        {
            Assert.Equal(values[composite.GetConstrainedRange(i)], parts[i].Value.ToArray());
        }

        // 定数の入力では値だけを記録する
        tape.Reset();
        VectorNode<double> constant = tape.Constant(new ReadOnlyVectorSpan<double>(theta));
        TransformedPartNodes fixedParts = LogDensities.RecordTransformParts(composite, constant);
        Assert.False(fixedParts.LogJacobian.RequiresGradient);
        Assert.False(LogDensities.RecordTransform(composite, constant).LogJacobian.RequiresGradient);
        Assert.Equal(logJacobian, fixedParts.LogJacobian.Value);
        Assert.Equal(values[2..5], fixedParts[2].Value.ToArray());

        // 恒等変換の部分は、制約なし側の位置で入力と同じ領域を参照する
        var simplexFirst = new CompositeBijector(new SimplexBijector(2), new IdentityBijector(2));
        tape.Reset();
        VectorNode<double> shared = tape.Leaf(new ReadOnlyVectorSpan<double>([0.3, 1.0, 2.0]));
        ReadOnlyVectorSpan<double> view = LogDensities.RecordTransformParts(simplexFirst, shared)[1].Value;
        ReadOnlyVectorSpan<double> source = shared.Value;
        Assert.Equal(2, view.Length);
        Assert.True(Unsafe.AreSame(ref Unsafe.AsRef(in view[0]), ref Unsafe.AsRef(in source[1])));
        Assert.True(Unsafe.AreSame(ref Unsafe.AsRef(in view[1]), ref Unsafe.AsRef(in source[2])));

        // 恒等変換だけの複合変換は何も記録せず、各部分は入力のビューになる
        var identities = new CompositeBijector(new IdentityBijector(2), new IdentityBijector(1));
        tape.Reset();
        VectorNode<double> input = tape.Leaf(new ReadOnlyVectorSpan<double>([1.0, 2.0, 3.0]));
        TransformedPartNodes views = LogDensities.RecordTransformParts(identities, input);
        Assert.Equal(0, views.LogJacobian.Value);
        Assert.False(views.LogJacobian.RequiresGradient);
        Assert.Equal([1.0, 2.0], views[0].Value.ToArray());
        var gradient = new double[3];
        tape.Gradient(XMath.Sum(views[0]) + 4 * views[1][0], new VectorSpan<double>(gradient));
        Assert.Equal([1.0, 1, 4], gradient);
    }

    [Fact]
    public void ZeroDimensionalPartsAreEmptyViews()
    {
        var tape = new Tape();
        foreach (CompositeBijector composite in new[]
        {
            new CompositeBijector(new IdentityBijector(1), new EmptyBijector()),
            new CompositeBijector(BoxBijector.Positive(1), new EmptyBijector(), new IdentityBijector(1)),
        })
        {
            tape.Reset();
            int n = composite.UnconstrainedDimension;
            VectorNode<double> theta = tape.Leaf(new ReadOnlyVectorSpan<double>(n == 1 ? [42.0] : [0.0, 42.0]));
            TransformedPartNodes parts = LogDensities.RecordTransformParts(composite, theta);
            (VectorNode<double> x, ScalarNode logJacobian) = LogDensities.RecordTransform(composite, theta);
            Assert.Equal(composite.GetConstrainedRange(1).Start, composite.GetConstrainedRange(1).End);
            Assert.Equal(0, parts[1].Length);
            Assert.Equal(0, x[composite.GetConstrainedRange(1)].Length);
            int identity = composite.Parts[0] is IdentityBijector ? 0 : parts.Count - 1;
            Assert.Equal(42.0, parts[identity].Value[0]);
            Assert.Equal(42.0, x[^1].Value);
            Assert.Equal(logJacobian.Value, parts.LogJacobian.Value);

            var gradient = new double[n];
            tape.Gradient(3 * parts[identity][0] + 2 * x[^1] + parts.LogJacobian, new VectorSpan<double>(gradient));
            Assert.Equal(5.0, gradient[^1]);
        }
    }

    [Fact]
    public void TransformedDensitySupportsParallelEvaluation()
    {
        CompositeBijector composite = MixedBijector();
        IDifferentiableLogDensity density = PartsDensity(composite);
        const int count = 64;
        var expectedValues = new double[count];
        var expectedGradients = new double[count][];
        for (int i = 0; i < count; i++)
        {
            expectedGradients[i] = new double[composite.UnconstrainedDimension];
            expectedValues[i] = density.LogDensity(RandomPoint(composite.UnconstrainedDimension, (ulong)i + 100), expectedGradients[i]);
        }

        Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = 8 }, i =>
        {
            var gradient = new double[composite.UnconstrainedDimension];
            Assert.Equal(expectedValues[i], density.LogDensity(RandomPoint(composite.UnconstrainedDimension, (ulong)i + 100), gradient));
            Assert.Equal(expectedGradients[i], gradient);
        });
    }

    [Fact]
    public void RecordingOnAReusedTapeDoesNotAllocate()
    {
        CompositeBijector composite = MixedBijector();
        var large = new CompositeBijector(
            BoxBijector.Positive(300),
            new SimplexBijector(300),
            new OrderedBijector(300),
            new CompositeBijector(BoxBijector.Positive(1), new ExternalBijector(new SimplexBijector(300))),
            new IdentityBijector(1));
        var tape = new Tape();
        double[] theta = RandomPoint(composite.UnconstrainedDimension, 30);
        double[] largeTheta = RandomPoint(large.UnconstrainedDimension, 31);
        var gradient = new double[theta.Length];
        var largeGradient = new double[largeTheta.Length];
        IDifferentiableLogDensity density = PartsDensity(composite);
        for (int k = 0; k < 8; k++)
        {
            Evaluate();
        }

        // 計測スレッドの既存アロケーション領域を空にしてから計測する。Tiered Compilation による初回のみのアロケーションを避けるため最大 3 回まで再試行する
        long allocated = 0;
        for (int attempt = 0; attempt < 3 && (attempt == 0 || allocated != 0); attempt++)
        {
            GC.Collect(0, GCCollectionMode.Forced, blocking: true);
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int k = 0; k < 4; k++)
            {
                Evaluate();
            }

            allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        }

        Assert.Equal(0, allocated);

        void Evaluate()
        {
            foreach (double weight in (ReadOnlySpan<double>)[1.0, 2.0])
            {
                tape.Reset();
                TransformedPartNodes p = LogDensities.RecordTransformParts(composite, tape.Leaf(new ReadOnlyVectorSpan<double>(theta)));
                ScalarNode value = MixedModel(tape, p[0][0], p[1][0], p[2], p[3], p[4], p[5], p[6]);
                tape.Gradient(value + weight * p.LogJacobian, new VectorSpan<double>(gradient));

                tape.Reset();
                (VectorNode<double> x, ScalarNode logJacobian) = LogDensities.RecordTransform(composite, tape.Leaf(new ReadOnlyVectorSpan<double>(theta)));
                value = MixedModel(tape, x[0], x[1], x[2..5], x[5..9], x[9..12], x[12..18], x[18..21]);
                tape.Gradient(value + weight * logJacobian, new VectorSpan<double>(gradient));

                tape.Reset();
                TransformedPartNodes q = LogDensities.RecordTransformParts(large, tape.Leaf(new ReadOnlyVectorSpan<double>(largeTheta)));
                ScalarNode largeValue = NormalDistribution.LogPdf(q[4][0], 3, q[0]) + NormalDistribution.LogPdf(0, 1, q[1])
                    + NormalDistribution.LogPdf(0, 30, q[2]) + NormalDistribution.LogPdf(0, 1, q[3]);
                tape.Gradient(largeValue + weight * q.LogJacobian, new VectorSpan<double>(largeGradient));
            }

            density.LogDensity(theta, gradient);
        }
    }

    [Fact]
    public void RecordingValidatesArgumentsAndNodes()
    {
        CompositeBijector composite = MixedBijector();
        var tape = new Tape();
        VectorNode<double> shortLeaf = tape.Leaf(new ReadOnlyVectorSpan<double>(new double[19]));
        Assert.Throws<ArgumentNullException>(() => LogDensities.RecordTransform(null!, shortLeaf));
        Assert.Throws<ArgumentNullException>(() => LogDensities.RecordTransformParts(null!, shortLeaf));
        Assert.Equal("unconstrained", Assert.Throws<ArgumentException>(() => LogDensities.RecordTransform(composite, shortLeaf)).ParamName);
        Assert.Equal("unconstrained", Assert.Throws<ArgumentException>(() => LogDensities.RecordTransformParts(composite, shortLeaf)).ParamName);
        Assert.Throws<InvalidOperationException>(() => LogDensities.RecordTransform(composite, default));
        Assert.Throws<InvalidOperationException>(() => LogDensities.RecordTransformParts(composite, default));
        Assert.Equal(0, default(TransformedPartNodes).Count);
        Assert.Throws<InvalidOperationException>(() => default(TransformedPartNodes)[0]);

        TransformedPartNodes parts = LogDensities.RecordTransformParts(composite, tape.Leaf(new ReadOnlyVectorSpan<double>(RandomPoint(20, 1))));
        Assert.Equal("index", Assert.Throws<ArgumentOutOfRangeException>(() => parts[7]).ParamName);
        Assert.Throws<ArgumentOutOfRangeException>(() => parts[-1]);

        tape.Reset();
        Assert.Throws<InvalidOperationException>(() => parts[3].Value.ToArray());
        Assert.Throws<InvalidOperationException>(() => parts[2].Value.ToArray());

        var identities = new CompositeBijector(new IdentityBijector(2));
        VectorNode<double> stale = tape.Leaf(new ReadOnlyVectorSpan<double>([1.0, 2.0]));
        tape.Reset();
        Assert.Throws<InvalidOperationException>(() => LogDensities.RecordTransformParts(identities, stale));
        Assert.Throws<InvalidOperationException>(() => LogDensities.RecordTransform(identities, stale));

        IDifferentiableLogDensity density = PartsDensity(composite);
        Assert.Throws<ArgumentException>(() => density.LogDensity(new double[19], new double[19]));
    }

    [Fact]
    public void HierarchicalPoissonModelWithIndividualAndPlaceEffectsSamplesThroughTheParts()
    {
        const int places = 8, perPlace = 6, count = places * perPlace;
        var random = new Pcg64DxsmRandom(20261203);
        var standardNormal = new NormalDistribution(0, 1);
        var groups = new int[count];
        var counts = new long[count];
        var placeEffects = new double[places];
        for (int j = 0; j < places; j++)
        {
            placeEffects[j] = 0.8 * standardNormal.Sample(random);
        }

        for (int i = 0; i < count; i++)
        {
            groups[i] = i % places;
            double logRate = 1.2 + 0.5 * standardNormal.Sample(random) + placeEffects[groups[i]];
            counts[i] = new PoissonDistribution(Math.Exp(logRate)).Sample(random);
        }

        // β、s、sₚ、個体差 z、場所差 zₚ の順
        var composite = new CompositeBijector(
            new IdentityBijector(1), BoxBijector.Positive(1), BoxBijector.Positive(1), new IdentityBijector(count), new IdentityBijector(places));
        var density = LogDensities.FromAutomaticDifferentiation((_, theta) =>
        {
            TransformedPartNodes p = LogDensities.RecordTransformParts(composite, theta);
            ScalarNode beta = p[0][0], s = p[1][0], sp = p[2][0];
            VectorNode<double> z = p[3], zp = p[4];
            VectorNode<double> logRate = beta + s * z + XMath.Gather(sp * zp, groups);
            return NormalDistribution.LogPdf(0, 3, beta) + ExponentialDistribution.LogPdf(1, s) + ExponentialDistribution.LogPdf(1, sp)
                + NormalDistribution.LogPdf(0, 1, z) + NormalDistribution.LogPdf(0, 1, zp)
                + PoissonDistribution.LogPmf(XMath.Exp(logRate), counts) + p.LogJacobian;
        });
        var handWritten = LogDensities.FromAutomaticDifferentiation(theta =>
        {
            ScalarNode beta = theta[0], s = XMath.Exp(theta[1]), sp = XMath.Exp(theta[2]);
            ScalarNode value = NormalDistribution.LogPdf(0, 3, beta) + ExponentialDistribution.LogPdf(1, s) + ExponentialDistribution.LogPdf(1, sp)
                + theta[1] + theta[2];
            for (int j = 0; j < places; j++)
            {
                value += NormalDistribution.LogPdf(0, 1, theta[3 + count + j]);
            }

            for (int i = 0; i < count; i++)
            {
                ScalarNode z = theta[3 + i];
                value += NormalDistribution.LogPdf(0, 1, z)
                    + PoissonDistribution.LogPmf(XMath.Exp(beta + s * z + sp * theta[3 + count + groups[i]]), counts[i]);
            }

            return value;
        });
        AssertSameDensity(handWritten, density, composite.UnconstrainedDimension, 1e-11);

        var sampler = new NoUTurnSampler(new() { Chains = 4, Warmup = 300, Draws = 250, Seed = 41, MaxDegreeOfParallelism = 4 });
        HamiltonianSamplingResult result = sampler.Sample(density, new double[composite.UnconstrainedDimension]);
        SamplingResult constrained = result.Transform(composite);
        PosteriorSummary summary = constrained.Summarize();
        Assert.Equal(composite.ConstrainedDimension, summary.Count);
        Assert.InRange(summary.MaxRHat, 0, 1.05);
        Assert.InRange(result.DivergenceCount, 0, 10);
        Assert.InRange(summary[composite.GetConstrainedRange(0).Start.Value].Mean, 0.5, 1.6);
        Assert.InRange(summary[composite.GetConstrainedRange(1).Start.Value].Mean, 0.2, 0.9);
        Assert.InRange(summary[composite.GetConstrainedRange(2).Start.Value].Mean, 0.3, 1.5);

        // 制約なし・制約付きの標本も、同じ範囲で部分ごとに切り出せる
        ReadOnlyTensorSpan<double> s = constrained.Draws[composite.GetConstrainedRange(1), .., ..];
        ReadOnlyTensorSpan<double> logS = result.Draws[composite.GetUnconstrainedRange(1), .., ..];
        ReadOnlyTensorSpan<double> zp = constrained.Draws[composite.GetConstrainedRange(4), .., ..];
        ReadOnlyTensorSpan<double> rawZp = result.Draws[composite.GetUnconstrainedRange(4), .., ..];
        Assert.Equal(new nint[] { places, 250, 4 }, zp.Lengths.ToArray());
        for (int c = 0; c < 4; c++)
        {
            for (int t = 0; t < 250; t++)
            {
                Assert.True(s[0, t, c] > 0);
                Assert.Equal(Math.Exp(logS[0, t, c]), s[0, t, c]);
                for (int j = 0; j < places; j++)
                {
                    Assert.Equal(rawZp[j, t, c], zp[j, t, c]);
                }
            }
        }
    }

    [Fact]
    public void RandomWalkModelSamplesThroughTheRecordedTransform()
    {
        const int sites = 24;
        var random = new Pcg64DxsmRandom(1203);
        var standardNormal = new NormalDistribution(0, 1);
        var counts = new long[sites];
        double level = 0;
        for (int j = 0; j < sites; j++)
        {
            level += j == 0 ? 0 : 0.3 * standardNormal.Sample(random);
            counts[j] = new PoissonDistribution(Math.Exp(2 + level)).Sample(random);
        }

        // 増分の標準偏差 s と、各地点の対数強度 r の順
        var composite = new CompositeBijector(BoxBijector.Positive(1), new IdentityBijector(sites));
        Range rRange = composite.GetConstrainedRange(1);
        var density = LogDensities.FromAutomaticDifferentiation((_, theta) =>
        {
            (VectorNode<double> x, ScalarNode logJacobian) = LogDensities.RecordTransform(composite, theta);
            ScalarNode s = x[0];
            VectorNode<double> r = x[rRange];
            return ExponentialDistribution.LogPdf(2, s) + NormalDistribution.LogPdf(2, 2, r[0])
                + NormalDistribution.LogPdf(0, s, r[1..] - r[..^1])
                + PoissonDistribution.LogPmf(XMath.Exp(r), counts) + logJacobian;
        });
        var handWritten = LogDensities.FromAutomaticDifferentiation(theta =>
        {
            ScalarNode s = XMath.Exp(theta[0]);
            ScalarNode value = ExponentialDistribution.LogPdf(2, s) + theta[0] + NormalDistribution.LogPdf(2, 2, theta[1]);
            for (int j = 0; j < sites; j++)
            {
                if (j > 0)
                {
                    value += NormalDistribution.LogPdf(theta[j], s, theta[j + 1]);
                }

                value += PoissonDistribution.LogPmf(XMath.Exp(theta[j + 1]), counts[j]);
            }

            return value;
        });
        AssertSameDensity(handWritten, density, composite.UnconstrainedDimension, 1e-11);

        var sampler = new NoUTurnSampler(new() { Chains = 4, Warmup = 400, Draws = 250, Seed = 17, TargetAcceptance = 0.95, MaxDegreeOfParallelism = 4 });
        var initial = new double[composite.UnconstrainedDimension];
        initial.AsSpan(composite.GetUnconstrainedRange(0))[0] = Math.Log(0.3);
        initial.AsSpan(composite.GetUnconstrainedRange(1)).Fill(2);
        HamiltonianSamplingResult result = sampler.Sample(density, initial);
        SamplingResult constrained = result.Transform(composite);
        PosteriorSummary summary = constrained.Summarize();
        Assert.InRange(summary.MaxRHat, 0, 1.05);
        Assert.InRange(result.DivergenceCount, 0, 10);
        // 対数リンクのポアソン回帰では、期待度数の合計の事後平均が観測の合計に近い
        ReadOnlyTensorSpan<double> r = constrained.Draws[rRange, .., ..];
        double expectedTotal = 0;
        for (int c = 0; c < 4; c++)
        {
            for (int t = 0; t < 250; t++)
            {
                for (int j = 0; j < sites; j++)
                {
                    Assert.Equal(result.Draws[1 + j, t, c], r[j, t, c]);
                    expectedTotal += Math.Exp(r[j, t, c]);
                }
            }
        }

        Assert.InRange(expectedTotal / 1000 / counts.Sum(), 0.97, 1.03);
    }

    private static CompositeBijector MixedBijector() => new(
        new IdentityBijector(1),
        BoxBijector.Positive(1),
        new SimplexBijector(3),
        new IdentityBijector(4),
        new OrderedBijector(3),
        BoxBijector.Uniform(6, -1, 2),
        MatrixBijectors.CovarianceCholesky(2));

    private static CompositeBijector ReferenceBijector() => new(
        BoxBijector.Uniform(1, double.NegativeInfinity, double.PositiveInfinity),
        BoxBijector.Positive(1),
        new SimplexBijector(3),
        BoxBijector.Uniform(4, double.NegativeInfinity, double.PositiveInfinity),
        new OrderedBijector(3),
        BoxBijector.Uniform(6, -1, 2),
        MatrixBijectors.CovarianceCholesky(2));

    private static IDifferentiableLogDensity PartsDensity(CompositeBijector composite) =>
        LogDensities.FromAutomaticDifferentiation((tape, theta) =>
        {
            TransformedPartNodes p = LogDensities.RecordTransformParts(composite, theta);
            return MixedModel(tape, p[0][0], p[1][0], p[2], p[3], p[4], p[5], p[6]) + p.LogJacobian;
        });

    private static IDifferentiableLogDensity WholeDensity(CompositeBijector composite) =>
        LogDensities.FromAutomaticDifferentiation((tape, theta) =>
        {
            (VectorNode<double> x, ScalarNode logJacobian) = LogDensities.RecordTransform(composite, theta);
            return MixedModel(tape, x[0], x[1], x[2..5], x[5..9], x[9..12], x[12..18], x[18..21]) + logJacobian;
        });

    private static ScalarNode MixedModel(Tape tape, ScalarNode mu, ScalarNode sigma, VectorNode<double> p, VectorNode<double> z,
        VectorNode<double> cut, VectorNode<double> w, VectorNode<double> l)
    {
        ScalarNode value = NormalDistribution.LogPdf(0, 3, mu) + ExponentialDistribution.LogPdf(1, sigma)
            + NormalDistribution.LogPdf(mu, sigma, z)
            + XMath.Dot(XMath.Log(p), tape.Constant(Concentration))
            + NormalDistribution.LogPdf(0, 2, cut)
            + NormalDistribution.LogPdf(0.5, 1, w)
            + NormalDistribution.LogPdf(0, 1, l);
        for (int i = 0; i < Responses.Length; i++)
        {
            value += NormalDistribution.LogPdf(z[i % 4] + w[i] * cut[i % 3] + l[i % 3] * p[i % 3], sigma, Responses[i]);
        }

        return value;
    }

    // 組み込みの変換を公開メンバーだけで呼び出すラッパー。利用者定義の変換と同じく、随伴の補正を通る
    private sealed class ExternalBijector(IBijector inner) : IBijector
    {
        public int UnconstrainedDimension => inner.UnconstrainedDimension;
        public int ConstrainedDimension => inner.ConstrainedDimension;

        public double Forward(ReadOnlyVectorSpan<double> unconstrained, VectorSpan<double> constrained) => inner.Forward(unconstrained, constrained);

        public void Inverse(ReadOnlyVectorSpan<double> constrained, VectorSpan<double> unconstrained) => inner.Inverse(constrained, unconstrained);

        public void PullBack(ReadOnlyVectorSpan<double> unconstrained, ReadOnlyVectorSpan<double> constrainedGradient, VectorSpan<double> unconstrainedGradient)
            => inner.PullBack(unconstrained, constrainedGradient, unconstrainedGradient);
    }

    // 制約なし・制約付きともに 0 次元の利用者定義の変換
    private sealed class EmptyBijector : IBijector
    {
        public int UnconstrainedDimension => 0;
        public int ConstrainedDimension => 0;

        public double Forward(ReadOnlyVectorSpan<double> unconstrained, VectorSpan<double> constrained) => 0;

        public void Inverse(ReadOnlyVectorSpan<double> constrained, VectorSpan<double> unconstrained)
        {
        }

        public void PullBack(ReadOnlyVectorSpan<double> unconstrained, ReadOnlyVectorSpan<double> constrainedGradient, VectorSpan<double> unconstrainedGradient)
        {
        }
    }

    private static double[] RandomPoint(int dimension, ulong seed)
    {
        var random = new Pcg64DxsmRandom(seed + 7919);
        var normal = new NormalDistribution(0, 0.7);
        var point = new double[dimension];
        for (int i = 0; i < dimension; i++)
        {
            point[i] = normal.Sample(random);
        }

        return point;
    }

    private static void AssertSameDensity(IDifferentiableLogDensity expected, IDifferentiableLogDensity actual, int dimension, double tolerance)
    {
        var expectedGradient = new double[dimension];
        var actualGradient = new double[dimension];
        for (ulong seed = 50; seed < 54; seed++)
        {
            double[] theta = RandomPoint(dimension, seed);
            double value = expected.LogDensity(theta, expectedGradient);
            Assert.Equal(value, actual.LogDensity(theta, actualGradient), tolerance * Math.Max(1, Math.Abs(value)));
            for (int i = 0; i < dimension; i++)
            {
                Assert.Equal(expectedGradient[i], actualGradient[i], tolerance * Math.Max(1, Math.Abs(expectedGradient[i])));
            }

            Assert.InRange(LogDensities.GradientError(actual, theta), 0, 1e-6);
        }
    }
}
