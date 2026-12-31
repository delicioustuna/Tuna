using Tuna.LinearAlgebra;
using Tuna.Statistics.Distributions;

namespace Tuna.Statistics.Tests.Distributions;

public class DistributionExceptionClassificationTests
{
    [Fact]
    public void ContinuousAndMatrixParameterDomainViolationsThrowDistributionParameterOutOfRangeException()
    {
        AssertExact<DistributionParameterOutOfRangeException>(() => new NormalDistribution(0, -1));
        AssertExact<DistributionParameterOutOfRangeException>(() => new NormalDistribution(double.NaN, 1));
        AssertExact<DistributionParameterOutOfRangeException>(() => new UniformDistribution(2, 1));
        AssertExact<DistributionParameterOutOfRangeException>(() => new BernoulliDistribution(1.2));
        AssertExact<DistributionParameterOutOfRangeException>(() => new GeometricDistribution(0.0));
        AssertExact<DistributionParameterOutOfRangeException>(() => new NegativeBinomialDistribution(0.0, 0.5));
        AssertExact<DistributionParameterOutOfRangeException>(() => new NegativeBinomialDistribution(NegativeBinomialDistribution.MaxSuccesses * 2, 0.5));
        AssertExact<DistributionParameterOutOfRangeException>(() => new PoissonDistribution(PoissonDistribution.MaxRate * 2));
        AssertExact<DistributionParameterOutOfRangeException>(() => new BinomialDistribution(5, 1.2));
        AssertExact<DistributionParameterOutOfRangeException>(() => new CategoricalDistribution(-0.1, 1.0));
        AssertExact<DistributionParameterOutOfRangeException>(() => new CategoricalDistribution(0.0, 0.0));
        AssertExact<DistributionParameterOutOfRangeException>(() => CategoricalDistribution.FromLogWeights([double.NegativeInfinity, double.NegativeInfinity]));
        AssertExact<DistributionParameterOutOfRangeException>(() => new LocationScaleDistribution<NormalDistribution>(new NormalDistribution(0, 1), 0, -1));
        AssertExact<DistributionParameterOutOfRangeException>(() => new TruncatedDistribution<NormalDistribution>(new NormalDistribution(0, 1), 2, 1));

        // Pointwise parameter domain violations
        AssertExact<DistributionParameterOutOfRangeException>(() => NormalDistribution.LogPdfPointwise(0.0, -1.0, new Vector<double>([0.0])));
        AssertExact<DistributionParameterOutOfRangeException>(() => BernoulliDistribution.LogPmfPointwise(1.2, new Vector<long>([0])));
        AssertExact<DistributionParameterOutOfRangeException>(() => CategoricalDistribution.LogPmfPointwise(Matrix<double>.FromColumnMajor(2, 1, [-1.0, 1.0]), new Vector<long>([0])));

        // Multivariate continuous / matrix / simplex parameter domain violations
        var nonPd = Matrix<double>.FromColumnMajor(2, 2, [1.0, 2.0, 2.0, 1.0]);
        var asymmetric = Matrix<double>.FromColumnMajor(2, 2, [1.0, 0.0, 0.5, 1.0]);
        var zero2 = new Matrix<double>(2, 2);
        var identity2 = Matrix<double>.Identity(2);
        var mean2 = new Vector<double>([0.0, 0.0]);

        AssertExact<DistributionParameterOutOfRangeException>(() => new WishartDistribution(5.0, nonPd));
        AssertExact<DistributionParameterOutOfRangeException>(() => new WishartDistribution(5.0, zero2));
        AssertExact<DistributionParameterOutOfRangeException>(() => new WishartDistribution(5.0, asymmetric));
        AssertExact<DistributionParameterOutOfRangeException>(() => new WishartDistribution(1.0, identity2));
        AssertExact<DistributionParameterOutOfRangeException>(() => new InverseWishartDistribution(5.0, nonPd));
        AssertExact<DistributionParameterOutOfRangeException>(() => new InverseWishartDistribution(1.0, identity2));
        AssertExact<DistributionParameterOutOfRangeException>(() => new MultivariateNormalDistribution(mean2, nonPd));
        AssertExact<DistributionParameterOutOfRangeException>(() => new MultivariateNormalDistribution(mean2, asymmetric));
        AssertExact<DistributionParameterOutOfRangeException>(() => MultivariateNormalDistribution.FromCholeskyFactor(mean2, Matrix<double>.FromColumnMajor(2, 2, [-1.0, 0.0, 0.0, 1.0])));
        AssertExact<DistributionParameterOutOfRangeException>(() => new MultivariateStudentTDistribution(3.0, mean2, nonPd));
        AssertExact<DistributionParameterOutOfRangeException>(() => new MatrixNormalDistribution(identity2, nonPd, identity2));
        AssertExact<DistributionParameterOutOfRangeException>(() => new DirichletDistribution(double.MaxValue, double.MaxValue));
        AssertExact<DistributionParameterOutOfRangeException>(() => new DirichletMultinomialDistribution(5, double.MaxValue, double.MaxValue));
        AssertExact<DistributionParameterOutOfRangeException>(() => new MultinomialDistribution(5, 0.5, 0.1));
        AssertExact<DistributionParameterOutOfRangeException>(() => new NegativeMultinomialDistribution(1.0, 0.5, 0.2));
        AssertExact<DistributionParameterOutOfRangeException>(() => new NegativeMultinomialDistribution(NegativeMultinomialDistribution.MaxSuccesses * 2, 0.5, 0.5));
        AssertExact<DistributionParameterOutOfRangeException>(() => new LkjCorrelationDistribution(2, 0.0));
    }

    [Fact]
    public void EvaluationArgumentsAndIntegerParametersThrowBaseArgumentOutOfRangeException()
    {
        // Evaluation probability arguments on discrete and continuous distributions
        var bernoulli = new BernoulliDistribution(0.5);
        AssertExact<ArgumentOutOfRangeException>(() => bernoulli.InverseCdf(1.2));
        AssertExact<ArgumentOutOfRangeException>(() => bernoulli.InverseCdf(-0.1));
        AssertExact<ArgumentOutOfRangeException>(() => bernoulli.InverseSf(1.2));
        AssertExact<ArgumentOutOfRangeException>(() => bernoulli.InverseLogCdf(0.1));
        AssertExact<ArgumentOutOfRangeException>(() => bernoulli.InverseLogSf(0.1));

        var poisson = new PoissonDistribution(3.0);
        AssertExact<ArgumentOutOfRangeException>(() => poisson.InverseCdf(1.2));
        AssertExact<ArgumentOutOfRangeException>(() => poisson.InverseSf(-0.1));

        // Continuous InverseCdf returns NaN for out-of-range probabilities (does not throw)
        var normal = new NormalDistribution(0, 1);
        Assert.True(double.IsNaN(normal.InverseCdf(1.2)));
        Assert.True(double.IsNaN(normal.InverseSf(-0.1)));

        // Integer-valued distribution parameters and sample counts
        AssertExact<ArgumentOutOfRangeException>(() => new DiscreteUniformDistribution(1, 0));
        AssertExact<ArgumentOutOfRangeException>(() => new BinomialDistribution(-1, 0.5));
        AssertExact<ArgumentOutOfRangeException>(() => new BinomialDistribution(BinomialDistribution.MaxTrials + 1, 0.5));
        AssertExact<ArgumentOutOfRangeException>(() => new MultinomialDistribution(-1, 0.5, 0.5));
        AssertExact<ArgumentOutOfRangeException>(() => new DirichletMultinomialDistribution(-1, 1.0, 1.0));
        AssertExact<ArgumentOutOfRangeException>(() => new LkjCorrelationDistribution(1, 1.0));
        AssertExact<ArgumentOutOfRangeException>(() => BinomialDistribution.LogPmfPointwise(-1L, 0.5, new Vector<long>([0])));

        var rng = new Tuna.RandomSource.Pcg64DxsmRandom(1);
        var mvn = new MultivariateNormalDistribution(new Vector<double>([0.0, 0.0]), Matrix<double>.Identity(2));
        AssertExact<ArgumentOutOfRangeException>(() => mvn.Sample(rng, -1));
    }

    [Fact]
    public void StructuralViolationsThrowBaseArgumentExceptionAndOutOfSupportObservationsReturnNegativeInfinity()
    {
        var identity2 = Matrix<double>.Identity(2);
        var rect = new Matrix<double>(2, 3);
        var emptyMatrix = new Matrix<double>(0, 0);
        var mean2 = new Vector<double>([0.0, 0.0]);

        // Structural violations throw base ArgumentException
        AssertExact<ArgumentException>(() => new WishartDistribution(5.0, rect));
        AssertExact<ArgumentException>(() => new WishartDistribution(5.0, emptyMatrix));
        AssertExact<ArgumentException>(() => new MultivariateNormalDistribution(mean2, new Matrix<double>(3, 3)));
        AssertExact<ArgumentException>(() => new DirichletDistribution(1.0));
        AssertExact<ArgumentException>(() => new CategoricalDistribution());
        AssertExact<ArgumentException>(() => new MultinomialDistribution(5));

        var wishart = new WishartDistribution(5.0, identity2);
        AssertExact<ArgumentException>(() => wishart.LogPdf(new Matrix<double>(3, 3)));

        // Out-of-support observations keep returning -Infinity (not throwing)
        Assert.Equal(double.NegativeInfinity, wishart.LogPdf(new Matrix<double>(2, 2)));
        Assert.Equal(0.0, wishart.Pdf(new Matrix<double>(2, 2)));

        var dirichlet = new DirichletDistribution(1.5, 2.5);
        Assert.Equal(double.NegativeInfinity, dirichlet.LogPdf(new Vector<double>([0.3, 0.3])));
        Assert.Equal(double.NegativeInfinity, dirichlet.LogPdf(new Vector<double>([-0.1, 1.1])));
        Assert.Equal(0.0, dirichlet.Pdf(new Vector<double>([0.3, 0.3])));
    }

    [Fact]
    public void DerivedDistributionParametersReportOriginalParameterNameAndValue()
    {
        var chiCtor = Assert.Throws<DistributionParameterOutOfRangeException>(() => new ChiSquaredDistribution(double.Epsilon));
        Assert.Equal("degreesOfFreedom", chiCtor.ParamName);
        Assert.Equal(double.Epsilon, chiCtor.ActualValue);

        var chiBatch = Assert.Throws<DistributionParameterOutOfRangeException>(() =>
            ChiSquaredDistribution.LogPdfPointwise(double.Epsilon, new Vector<double>([1.0])));
        Assert.Equal("degreesOfFreedom", chiBatch.ParamName);
        Assert.Equal(double.Epsilon, chiBatch.ActualValue);

        var tape = new Tuna.Differentiation.Tape();
        var dfNode = tape.Leaf(double.Epsilon);
        var chiAd = Assert.Throws<DistributionParameterOutOfRangeException>(() => _ = ChiSquaredDistribution.LogPdf(dfNode, 1.0));
        Assert.Equal("degreesOfFreedom", chiAd.ParamName);
        Assert.Equal(double.Epsilon, chiAd.ActualValue);

        var nb = Assert.Throws<DistributionParameterOutOfRangeException>(() => NegativeBinomialDistribution.FromMean(1e200, 1e-200));
        Assert.Equal("mean", nb.ParamName);
        Assert.Equal(1e200, nb.ActualValue);

        var exp = Assert.Throws<DistributionParameterOutOfRangeException>(() => ExponentialDistribution.FromScale(double.Epsilon));
        Assert.Equal("scale", exp.ParamName);
        Assert.Equal(double.Epsilon, exp.ActualValue);

        var gamma = Assert.Throws<DistributionParameterOutOfRangeException>(() => GammaDistribution.FromShapeRate(1.0, double.Epsilon));
        Assert.Equal("rate", gamma.ParamName);
        Assert.Equal(double.Epsilon, gamma.ActualValue);
    }

    private static void AssertExact<TException>(Action action)
        where TException : Exception
    {
        var exception = Assert.ThrowsAny<Exception>(action);
        Assert.IsType<TException>(exception);
    }
}
