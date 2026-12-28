using Tuna.Differentiation;
using Tuna.LinearAlgebra;
using static Tuna.Tests.Differentiation.LinearAlgebraTests;

namespace Tuna.Tests.Differentiation;

/// <summary>
/// 行列ノードの分解の拡張メソッド（<c>Cholesky</c>・<c>Lu</c>・<c>Qr</c>・<c>Svd</c>・<c>SymmetricEigen</c>）が、分解ノードの <c>Compute</c> と
/// 通常の行列の同じ名前の拡張メソッドと同じビットの値を返し、勾配と引数・状態の検査も <c>Compute</c> と同じであること。
/// </summary>
public class DecompositionExtensionTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(9)]
    public void ExtensionsMatchComputeAndTheOrdinaryDecompositions(int n)
    {
        var random = new Random(n + 3000);
        var spd = SymmetricPositiveDefinite(random, n + 2, garbleUpper: false);
        var symmetric = OrthogonalDecompositionTests.SymmetricMatrix(random, n + 2, garbleUpper: true);
        var general = RandomMatrix(random, n + 3, n + 4);
        var tape = new Tape();
        foreach (bool transposed in new[] { false, true })
        {
            // 主小行列（対称性を保つ）と一般の部分行列、およびそれらの転置のビュー
            ReadOnlyMatrixSpan<double> spdPart = ((ReadOnlyMatrixSpan<double>)spd)[1..(n + 1), 1..(n + 1)];
            ReadOnlyMatrixSpan<double> symmetricPart = ((ReadOnlyMatrixSpan<double>)symmetric)[1..(n + 1), 1..(n + 1)];
            ReadOnlyMatrixSpan<double> square = ((ReadOnlyMatrixSpan<double>)general)[1..(n + 1), 2..(n + 2)];
            ReadOnlyMatrixSpan<double> tall = ((ReadOnlyMatrixSpan<double>)general)[1..(n + 3), 2..(n + 2)];
            if (transposed)
            {
                spdPart = spdPart.T;
                symmetricPart = symmetricPart.T;
                square = square.T;
                tall = tall.T;
            }

            var cholesky = spdPart.Cholesky();
            var lu = square.Lu();
            var qr = tall.Qr();
            var svd = tall.Svd();
            var eigen = symmetricPart.SymmetricEigen();
            foreach (bool leaf in new[] { false, true })
            {
                var spdNode = leaf ? tape.Leaf(spd) : tape.Constant(spd);
                var symmetricNode = leaf ? tape.Leaf(symmetric) : tape.Constant(symmetric);
                var generalNode = leaf ? tape.Leaf(general) : tape.Constant(general);
                var spdView = spdNode[1..(n + 1), 1..(n + 1)];
                var symmetricView = symmetricNode[1..(n + 1), 1..(n + 1)];
                var squareView = generalNode[1..(n + 1), 2..(n + 2)];
                var tallView = generalNode[1..(n + 3), 2..(n + 2)];
                if (transposed)
                {
                    (spdView, symmetricView, squareView, tallView) = (spdView.T, symmetricView.T, squareView.T, tallView.T);
                }

                string context = $"n={n} transposed={transposed} leaf={leaf}";
                var choleskyNode = spdView.Cholesky();
                AssertBits(cholesky.L, choleskyNode.L.Value, context + " Cholesky L");
                AssertBits(CholeskyDecompositionNode.Compute(spdView).L.Value, choleskyNode.L.Value, context + " Cholesky Compute");
                DifferentiationAssert.EqualBits(cholesky.LogDeterminant, choleskyNode.LogDeterminant.Value, context + " Cholesky log determinant");

                var luNode = squareView.Lu();
                Assert.Equal(lu.DeterminantSign, luNode.DeterminantSign);
                DifferentiationAssert.EqualBits(lu.LogAbsDeterminant, luNode.LogAbsDeterminant.Value, context + " LU");
                DifferentiationAssert.EqualBits(LuDecompositionNode.Compute(squareView).LogAbsDeterminant.Value, luNode.LogAbsDeterminant.Value, context + " LU Compute");

                var qrNode = tallView.Qr();
                AssertBits(qr.Q, qrNode.Q.Value, context + " Q");
                AssertBits(qr.R, qrNode.R.Value, context + " R");
                AssertBits(QrDecompositionNode.Compute(tallView).R.Value, qrNode.R.Value, context + " QR Compute");

                var svdNode = tallView.Svd();
                AssertBits(new ReadOnlyVectorSpan<double>(svd.Values), svdNode.Values.Value, context + " singular values");
                AssertBits(svd.U!, svdNode.U.Value, context + " U");
                AssertBits(svd.V!, svdNode.V.Value, context + " V");
                AssertBits(SingularValueDecompositionNode.Compute(tallView).V.Value, svdNode.V.Value, context + " SVD Compute");

                var eigenNode = symmetricView.SymmetricEigen();
                AssertBits(new ReadOnlyVectorSpan<double>(eigen.Values), eigenNode.Values.Value, context + " eigenvalues");
                AssertBits(eigen.Vectors!, eigenNode.Vectors.Value, context + " eigenvectors");
                AssertBits(SymmetricEigenDecompositionNode.Compute(symmetricView).Vectors.Value, eigenNode.Vectors.Value, context + " eigen Compute");
            }
        }
    }

    [Fact]
    public void GradientsMatchCentralDifferences()
    {
        const int n = 4;
        var random = new Random(3100);
        var spd = SymmetricPositiveDefinite(random, n + 1, garbleUpper: false);
        var symmetric = OrthogonalDecompositionTests.SymmetricMatrix(random, n, garbleUpper: true);
        var general = RandomMatrix(random, n + 2, n + 1);
        var gq = RandomMatrix(random, n + 1, n);
        var c = RandomVector(random, n);
        var b = RandomVector(random, n);
        // 主小行列の転置、部分行列の転置など、ビューを経由した分解の勾配
        AssertGradients([spd], [b], (tape, m, v) =>
        {
            var cholesky = m[0][1.., 1..].T.Cholesky();
            return cholesky.InverseQuadraticForm(v[0]) + cholesky.LogDeterminant;
        }, 1e-7);
        AssertGradients([general], [b], (tape, m, v) =>
        {
            var lu = m[0][1..(n + 1), ..n].T.Lu();
            return XMath.Dot(tape.Constant(c), lu.Solve(v[0])) + lu.LogAbsDeterminant;
        }, 1e-7);
        AssertGradients([general], [], (tape, m, v) => Pair(tape, m[0][1.., ..n].Qr().Q, gq), 1e-7);
        AssertGradients([general], [], (tape, m, v) => XMath.Dot(tape.Constant(c), m[0][1.., 1..].T.Svd().Values), 1e-7);
        AssertGradients([symmetric.T.ToMatrix()], [], (tape, m, v) => XMath.Dot(tape.Constant(c), m[0].T.SymmetricEigen().Values), 1e-7);
    }

    [Fact]
    public void InvalidArgumentsAndStatesAreRejected()
    {
        var random = new Random(3200);
        var tape = new Tape();
        var rectangular = tape.Leaf(new Matrix<double>(3, 2));
        var spd = SymmetricPositiveDefinite(random, 3, garbleUpper: false);
        var indefinite = spd.Clone();
        indefinite[1, 1] = -1;
        DifferentiationAssert.Throws<ArgumentException>(() => rectangular.Cholesky(), "Cholesky of a rectangular matrix");
        DifferentiationAssert.Throws<ArgumentException>(() => rectangular.Lu(), "LU of a rectangular matrix");
        DifferentiationAssert.Throws<ArgumentException>(() => rectangular.SymmetricEigen(), "symmetric eigen of a rectangular matrix");

        // 正定値でない行列は何も記録せず、同じテープでそのまま分解を続けられる
        var bad = tape.Leaf(indefinite);
        DifferentiationAssert.Throws<ArgumentException>(() => bad.Cholesky(), "Cholesky of an indefinite matrix");
        var good = tape.Leaf(spd);
        var cholesky = good.Cholesky();
        tape.Backward(cholesky.LogDeterminant * 1.0);
        Assert.Equal(0, XMath.NormInfinity(tape.GetGradient(bad).ToMatrix().AsVector()));
        var reference = new Tape();
        var referenceLeaf = reference.Leaf(spd);
        reference.Backward(CholeskyDecompositionNode.Compute(referenceLeaf).LogDeterminant * 1.0);
        AssertBits(reference.GetGradient(referenceLeaf), tape.GetGradient(good), "gradient after a failed Cholesky");

        // 特異な行列の LU 分解は例外にせず、特異であることを返す
        tape.Reset();
        var singular = new Matrix<double>(3, 3);
        singular[0, 0] = 1;
        singular[1, 1] = 2;
        var lu = tape.Leaf(singular).Lu();
        Assert.True(lu.IsSingular);
        Assert.Equal(0, lu.DeterminantSign);

        // 初期化していないノード、別のテープ、古い世代
        DifferentiationAssert.Throws<InvalidOperationException>(() => default(MatrixNode<double>).Cholesky(), "an uninitialized node");
        DifferentiationAssert.Throws<InvalidOperationException>(() => default(MatrixNode<double>).Svd(), "an uninitialized node");
        var other = new Tape();
        var foreign = other.Constant(new LinearAlgebra.Vector<double>(3));
        var square = tape.Leaf(spd);
        DifferentiationAssert.Throws<InvalidOperationException>(() => square.Cholesky().Solve(foreign), "a right-hand side of another tape");
        DifferentiationAssert.Throws<InvalidOperationException>(() => square.Lu().Solve(foreign), "a right-hand side of another tape");
        DifferentiationAssert.Throws<InvalidOperationException>(() => square.Svd().Solve(foreign), "a right-hand side of another tape");
        var qr = square.Qr();
        var eigen = square.SymmetricEigen();
        tape.Reset();
        DifferentiationAssert.Throws<InvalidOperationException>(() => square.Cholesky(), "a node before Reset");
        DifferentiationAssert.Throws<InvalidOperationException>(() => square.Lu(), "a node before Reset");
        DifferentiationAssert.Throws<InvalidOperationException>(() => square.Qr(), "a node before Reset");
        DifferentiationAssert.Throws<InvalidOperationException>(() => square.Svd(), "a node before Reset");
        DifferentiationAssert.Throws<InvalidOperationException>(() => square.SymmetricEigen(), "a node before Reset");
        DifferentiationAssert.Throws<InvalidOperationException>(() => _ = qr.R, "a decomposition before Reset");
        DifferentiationAssert.Throws<InvalidOperationException>(() => _ = eigen.Values, "a decomposition before Reset");

        // 逆伝播を終えたテープには記録できない
        var after = tape.Leaf(spd);
        tape.Backward(after.Cholesky().LogDeterminant * 1.0);
        DifferentiationAssert.Throws<InvalidOperationException>(() => after.Qr(), "recording after the backward pass");
    }

    [Fact]
    public void OrdinaryMatricesAndNodesBindToTheirOwnDecompositions()
    {
        var random = new Random(3300);
        var a = SymmetricPositiveDefinite(random, 3, garbleUpper: false);
        var tape = new Tape();
        var node = tape.Leaf(a);
        // 両方の名前空間を参照していても、行列は通常の分解、ノードは分解ノードに解決される
        CholeskyDecomposition ordinary = a.Cholesky();
        CholeskyDecompositionNode differentiable = node.Cholesky();
        LuDecomposition ordinaryLu = node.Value.Lu();
        LuDecompositionNode differentiableLu = node.Lu();
        SingularValueDecomposition ordinarySvd = a.Svd();
        SingularValueDecompositionNode differentiableSvd = node.Svd();
        SymmetricEigenDecomposition ordinaryEigen = a.SymmetricEigen();
        SymmetricEigenDecompositionNode differentiableEigen = node.SymmetricEigen();
        QrDecomposition ordinaryQr = a.Qr();
        QrDecompositionNode differentiableQr = node.Qr();
        AssertBits(ordinary.L, differentiable.L.Value, "Cholesky");
        DifferentiationAssert.EqualBits(ordinaryLu.LogAbsDeterminant, differentiableLu.LogAbsDeterminant.Value, "LU");
        AssertBits(new ReadOnlyVectorSpan<double>(ordinarySvd.Values), differentiableSvd.Values.Value, "SVD");
        AssertBits(new ReadOnlyVectorSpan<double>(ordinaryEigen.Values), differentiableEigen.Values.Value, "eigen");
        AssertBits(ordinaryQr.R, differentiableQr.R.Value, "QR");
    }

    private static void AssertBits(ReadOnlyMatrixSpan<double> expected, ReadOnlyMatrixSpan<double> actual, string context)
    {
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));
        for (int j = 0; j < expected.Columns; j++)
        {
            for (int i = 0; i < expected.Rows; i++)
            {
                DifferentiationAssert.EqualBits(expected[i, j], actual[i, j], $"{context} [{i}, {j}]");
            }
        }
    }

    private static void AssertBits(ReadOnlyVectorSpan<double> expected, ReadOnlyVectorSpan<double> actual, string context)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            DifferentiationAssert.EqualBits(expected[i], actual[i], $"{context} [{i}]");
        }
    }
}
