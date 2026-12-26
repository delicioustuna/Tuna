using Tuna.LinearAlgebra;
using static Tuna.Tests.LinearAlgebra.LinearAlgebraTestUtilities;

namespace Tuna.Tests.LinearAlgebra;

// 二段階の縮約（密行列 → 帯幅 64 の帯行列 → 三重・二重対角行列）を強制し、
// 一段階の縮約と同じ判定比で分解を確かめ、固有値・特異値が一段階の縮約の結果と一致することを確かめる。
// 帯幅をまたぐ大きさ（端数のパネル、最後のスイープが短い場合）と、バルジ追跡が並列になる大きさを含める。
[Trait("LinearAlgebra", "TwoStage")]
[Collection(nameof(ParallelismCollection))]
public class TwoStageReductionTests
{
    public static TheoryData<int> Sizes => new() { 129, 130, 193, 300 };

    /// <summary>対称行列の固有値分解（固有ベクトルあり・なし）</summary>
    [Theory]
    [MemberData(nameof(Sizes))]
    public void DecomposesSymmetricMatrix(int n)
    {
        var a = RandomSymmetric(n, 900 + n);
        var reference = WithTwoStageReduction("Never", () => a.SymmetricEigen());
        var eig = WithTwoStageReduction("Always", () => a.SymmetricEigen());
        var values = WithTwoStageReduction("Always", () => SymmetricEigenDecomposition.Compute(a, computeVectors: false));
        Assert.Null(values.Vectors);
        double norm = Norm(a);
        AssertClose(reference.Values, eig.Values, norm, n);
        AssertClose(reference.Values, values.Values, norm, n);

        var v = eig.Vectors!;
        AssertRatio(Difference(MultiplyNaive(a, v), MultiplyNaive(v, Matrix<double>.FromDiagonal(eig.Values))), norm, n, "AV - VΛ");
        AssertRatio(OrthogonalityError(v), 1, n, "VᵀV - I");
    }

    /// <summary>特異値分解（正方・縦長・QR を先に行う縦長・横長、特異ベクトルあり・なし）</summary>
    [Theory]
    [InlineData(130, 130)]
    [InlineData(300, 300)]
    [InlineData(350, 300)]
    [InlineData(600, 300)]
    [InlineData(260, 330)]
    public void DecomposesGeneralMatrix(int m, int n)
    {
        var a = Random(m, n, 7 * m + n);
        var reference = WithTwoStageReduction("Never", () => a.Svd());
        var svd = WithTwoStageReduction("Always", () => a.Svd());
        var values = WithTwoStageReduction("Always", () => SingularValueDecomposition.Compute(a, computeVectors: false));
        Assert.Null(values.U);
        double norm = Norm(a);
        int dim = Math.Max(m, n);
        AssertClose(reference.Values, svd.Values, norm, dim);
        AssertClose(reference.Values, values.Values, norm, dim);
        for (int i = 1; i < svd.Values.Length; i++)
        {
            Assert.True(svd.Values[i - 1] >= svd.Values[i] && svd.Values[i] >= 0);
        }

        var usv = MultiplyNaive(MultiplyNaive(svd.U!, Matrix<double>.FromDiagonal(svd.Values)), svd.V!, transposeB: true);
        AssertRatio(Difference(a, usv), norm, dim, "A - UΣVᵀ");
        AssertRatio(OrthogonalityError(svd.U!), 1, m, "UᵀU - I");
        AssertRatio(OrthogonalityError(svd.V!), 1, n, "VᵀV - I");
    }

    /// <summary>重複した固有値・特異値とランク落ち（帯行列の一部が0になる、反射の係数が0になる）</summary>
    [Fact]
    public void HandlesRankDeficientMatrix()
    {
        int n = 200;
        var spectrum = new double[n];
        for (int i = 0; i < n; i++)
        {
            spectrum[i] = i < n / 2 ? 0 : (i % 3) + 1;
        }

        var s = SymmetricWithSpectrum(spectrum, 77);
        var eig = WithTwoStageReduction("Always", () => s.SymmetricEigen());
        Array.Sort(spectrum);
        AssertClose(spectrum, eig.Values, Norm(s), n);
        AssertRatio(OrthogonalityError(eig.Vectors!), 1, n, "VᵀV - I");

        var a = Random(220, 200, 78);
        for (int i = 0; i < a.Rows; i++)
        {
            a[i, 3] = 0;
            a[i, 150] = a[i, 10];
        }

        var svd = WithTwoStageReduction("Always", () => a.Svd());
        var usv = MultiplyNaive(MultiplyNaive(svd.U!, Matrix<double>.FromDiagonal(svd.Values)), svd.V!, transposeB: true);
        AssertRatio(Difference(a, usv), Norm(a), 220, "A - UΣVᵀ");
        Assert.True(svd.Values[^1] <= 30 * 220 * Epsilon * svd.Values[0]);
        Assert.True(svd.Values[^2] <= 30 * 220 * Epsilon * svd.Values[0]);
    }

    /// <summary>
    /// バルジ追跡を複数のスレッドで進める大きさで、1スレッドと全コアの固有値・特異値が一致する（既定で二段階になる大きさ）
    /// </summary>
    [Fact]
    public void ParallelBulgeChasingMatchesSequential()
    {
        const int n = 2048;
        var s = RandomSymmetric(n, 5);
        var a = Random(n, n, 6);
        int saved = TunaSettings.MaxDegreeOfParallelism;
        try
        {
            TunaSettings.MaxDegreeOfParallelism = 1;
            var eigOne = SymmetricEigenDecomposition.Compute(s, computeVectors: false);
            var svdOne = SingularValueDecomposition.Compute(a, computeVectors: false);
            TunaSettings.MaxDegreeOfParallelism = Math.Max(2, Environment.ProcessorCount);
            var eigMany = SymmetricEigenDecomposition.Compute(s, computeVectors: false);
            var svdMany = SingularValueDecomposition.Compute(a, computeVectors: false);
            var eigReference = WithTwoStageReduction("Never", () => SymmetricEigenDecomposition.Compute(s, computeVectors: false));
            var svdReference = WithTwoStageReduction("Never", () => SingularValueDecomposition.Compute(a, computeVectors: false));

            Assert.Equal(eigOne.Values, eigMany.Values);
            Assert.Equal(svdOne.Values, svdMany.Values);
            Assert.NotEqual(eigReference.Values, eigMany.Values);
            Assert.NotEqual(svdReference.Values, svdMany.Values);
            AssertClose(eigReference.Values, eigMany.Values, Norm(s), n);
            AssertClose(svdReference.Values, svdMany.Values, Norm(a), n);
        }
        finally
        {
            TunaSettings.MaxDegreeOfParallelism = saved;
        }
    }

    /// <summary>既定では小さい行列とベクトルを求める分解に一段階縮約を使い、切替を設定すると実際に二段階縮約へ切り替わる</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DefaultUsesOneStageForSmallMatrices(bool vectors)
    {
        const int n = 300;
        var s = RandomSymmetric(n, 91);
        var a = Random(n, n, 92);
        double[] Eigenvalues() => SymmetricEigenDecomposition.Compute(s, vectors).Values;
        double[] SingularValues() => SingularValueDecomposition.Compute(a, vectors).Values;

        // 縮約の方式が違えば丸め誤差も違うので、どちらの経路を通ったかは固有値・特異値のビットで分かる
        Assert.Equal(WithTwoStageReduction("Never", Eigenvalues), Eigenvalues());
        Assert.NotEqual(WithTwoStageReduction("Always", Eigenvalues), Eigenvalues());
        Assert.Equal(WithTwoStageReduction("Never", SingularValues), SingularValues());
        Assert.NotEqual(WithTwoStageReduction("Always", SingularValues), SingularValues());
    }

    private static void AssertClose(double[] expected, double[] actual, double scale, int n)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            AssertRatio(Math.Abs(expected[i] - actual[i]), scale, n, $"value[{i}]");
        }
    }
}
