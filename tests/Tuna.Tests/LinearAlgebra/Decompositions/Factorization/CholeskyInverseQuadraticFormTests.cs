using Tuna.LinearAlgebra;
using static Tuna.Tests.LinearAlgebra.LinearAlgebraTestUtilities;

namespace Tuna.Tests.LinearAlgebra;

[Trait("LinearAlgebra", "Cholesky")]
public class CholeskyInverseQuadraticFormTests
{
    /// <summary>乱数の正定値行列で <c>xᵀA⁻¹x</c> が <c>xᵀ(A⁻¹x)</c>（求解経由）と相対誤差 <c>30nε</c> 以内で一致する</summary>
    [Theory]
    [MemberData(nameof(Sizes), MemberType = typeof(LinearAlgebraTestUtilities))]
    public void MatchesTheSolutionOfTheLinearSystem(int n)
    {
        var a = RandomPositiveDefinite(n, 200 + n);
        var chol = a.Cholesky();
        var x = Random(n, 5, 300 + n);
        var values = chol.InverseQuadraticForm(x);
        for (int j = 0; j < x.Columns; j++)
        {
            double expected = Dot(x.Column(j), chol.Solve(x.Column(j)));
            AssertClose(expected, chol.InverseQuadraticForm(x.Column(j)), n);
            AssertClose(expected, values[j], n);
        }
    }

    /// <summary>
    /// 対角が 2⁰〜2⁻⁴⁰ の因子（<c>A = LLᵀ</c> の条件数は約 2⁸⁰）でも、<c>x = Lz</c> から <c>‖z‖²</c> を丸め誤差なしで求める
    /// （逆行列を経由すると条件数が二乗され、有効桁が残らない）
    /// </summary>
    [Fact]
    public void IllConditionedMatricesKeepFullAccuracy()
    {
        const int n = 6;
        var factor = new Matrix<double>(n, n);
        var z = new Matrix<double>(n, 2);
        for (int j = 0; j < n; j++)
        {
            for (int i = j; i < n; i++)
            {
                factor[i, j] = (i == j ? 1 : (i + 2 * j) % 5 - 2) * Math.ScaleB(1, -8 * j);
            }

            z[j, 0] = j + 1;
            z[j, 1] = 3 - 2 * j;
        }

        // 各項の 2 のべき指数の幅は 40 程度なので、x = Lz は倍精度で正確に表せる
        var x = MultiplyNaive(factor, z);
        var chol = CholeskyDecomposition.FromFactor(factor);
        var values = chol.InverseQuadraticForm(x);
        for (int j = 0; j < 2; j++)
        {
            double expected = 0;
            for (int i = 0; i < n; i++)
            {
                expected += z[i, j] * z[i, j];
            }

            Assert.Equal(expected, chol.InverseQuadraticForm(x.Column(j)));
            Assert.Equal(expected, values[j]);
        }
    }

    /// <summary>
    /// 各成分の 2 乗が非正規化数の範囲でアンダーフローする大きさでも、2 乗の和を正確に求めてから 1 回だけ丸める
    /// （<c>A = I₄</c>・<c>x = (3, 5, 1, 1)·2⁻⁵³⁸</c> の正確な値は <c>9·2⁻¹⁰⁷⁴</c> で、各項を丸めてから足すと <c>8·2⁻¹⁰⁷⁴</c> になる）
    /// </summary>
    [Fact]
    public void TinyVectorsDoNotUnderflow()
    {
        const int n = 4;
        var identity = new Matrix<double>(n, n);
        var doubled = new Matrix<double>(n, n);
        for (int i = 0; i < n; i++)
        {
            identity[i, i] = 1;
            doubled[i, i] = 2;
        }

        double[] digits = [3, 5, 1, 1];
        var x = new Matrix<double>(n, 3);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = Math.ScaleB(1.0, -538);
            x[i, 1] = Math.ScaleB(digits[i], -538);
            x[i, 2] = Math.ScaleB(digits[i], -537);
        }

        var chol = CholeskyDecomposition.Compute(identity);
        double[] expected = [double.Epsilon, Math.ScaleB(9.0, -1074)];
        Assert.Equal(expected[0], chol.InverseQuadraticForm(x.Column(0)));
        Assert.Equal(expected[1], chol.InverseQuadraticForm(x.Column(1)));
        Assert.Equal(expected, chol.InverseQuadraticForm(x[.., 0..2]).ToArray());

        // L = 2I なら z = x / 2 なので、x = (3, 5, 1, 1)·2⁻⁵³⁷ でも同じ値。2⁻⁵³⁸ 倍の列の正確な値 2.25·2⁻¹⁰⁷⁴ は 2·2⁻¹⁰⁷⁴ に丸める
        var halved = CholeskyDecomposition.FromFactor(doubled);
        Assert.Equal(expected[1], halved.InverseQuadraticForm(x.Column(2)));
        Assert.Equal([Math.ScaleB(2.0, -1074), expected[1]], halved.InverseQuadraticForm(x[.., 1..3]).ToArray());
    }

    /// <summary>列のブロックの境界をまたいでも、各列の値は一緒に計算する列の範囲によらずビット単位で同じ</summary>
    [Fact]
    public void ColumnValuesDoNotDependOnTheOtherColumns()
    {
        int n = 520;
        var chol = RandomPositiveDefinite(n, 400).Cholesky();
        var x = Random(n, 1100, 401);
        var all = chol.InverseQuadraticForm(x);
        var middle = chol.InverseQuadraticForm(x[.., 480..620]);
        Assert.Equal(all.AsSpan()[480..620].ToArray(), middle.ToArray());
        var pair = chol.InverseQuadraticForm(x[.., 1098..1100]);
        Assert.Equal(all.AsSpan()[1098..1100].ToArray(), pair.ToArray());

        // 1 列だけならベクトルのオーバーロードと同じ計算
        Assert.Equal(chol.InverseQuadraticForm(x.Column(7)), chol.InverseQuadraticForm(x[.., 7..8])[0]);
    }

    /// <summary>ストライド付きのビュー（転置・列の間引き）でも連続した行列と同じ値になる</summary>
    [Fact]
    public void AcceptsStridedViews()
    {
        int n = 40;
        var chol = RandomPositiveDefinite(n, 500).Cholesky();
        var stored = Random(30, n, 501);
        ReadOnlyMatrixSpan<double> transposed = stored.T;
        var contiguous = stored.T.ToMatrix();
        Assert.Equal(chol.InverseQuadraticForm(contiguous).ToArray(), chol.InverseQuadraticForm(transposed).ToArray());
        Assert.Equal(chol.InverseQuadraticForm(contiguous.Column(3)), chol.InverseQuadraticForm(stored.Row(3)));

        var wide = Random(n, 9, 502);
        var destination = new Vector<double>(10);
        chol.InverseQuadraticForm(wide[.., 0..9], destination[1..]);
        Assert.Equal(0.0, destination[0]);
        Assert.Equal(chol.InverseQuadraticForm(wide).ToArray(), destination.AsSpan()[1..].ToArray());
    }

    [Fact]
    public void HandlesEmptyShapes()
    {
        var empty = CholeskyDecomposition.Compute(new Matrix<double>(0, 0));
        Assert.Equal(0.0, empty.InverseQuadraticForm(new Vector<double>(0)));
        Assert.Equal(new double[] { 0, 0, 0 }, empty.InverseQuadraticForm(new Matrix<double>(0, 3)).ToArray());
        Assert.Empty(RandomPositiveDefinite(4, 600).Cholesky().InverseQuadraticForm(new Matrix<double>(4, 0)).ToArray());
    }

    [Fact]
    public void RejectsInvalidArguments()
    {
        int n = 5;
        var chol = RandomPositiveDefinite(n, 700).Cholesky();
        Assert.Throws<ArgumentException>(() => chol.InverseQuadraticForm(new Vector<double>(n + 1)));
        Assert.Throws<ArgumentException>(() => chol.InverseQuadraticForm(new Matrix<double>(n - 1, 2)));
        Assert.Throws<ArgumentException>(() => { chol.InverseQuadraticForm(new Matrix<double>(n, 2), new Vector<double>(3)); });

        // 出力先は入力とも因子とも重なってはならない
        var x = Random(n, n, 701);
        Assert.Throws<ArgumentException>(() => { chol.InverseQuadraticForm(x, x.Row(0)); });
        Assert.Throws<ArgumentException>(() => { chol.InverseQuadraticForm(x, chol.L.Column(n - 1)); });

        // 再計算に失敗した分解では例外
        var notPositiveDefinite = new Matrix<double>(n, n);
        Assert.False(chol.TryRecompute(notPositiveDefinite));
        Assert.Throws<InvalidOperationException>(() => chol.InverseQuadraticForm(x.Column(0)));
        Assert.Throws<InvalidOperationException>(() => chol.InverseQuadraticForm(x));
    }

    /// <summary>結果を新規に割り当てるオーバーロードは、割り当てる前に分解の状態と入力の形状を検証する</summary>
    [Fact]
    public void AllocatingOverloadsValidateBeforeAllocating()
    {
        // 結果の要素数（2³⁰ × 2）が int に収まらない形状でも、OverflowException ではなく形状の不一致として扱う
        var empty = BatchCholeskyDecomposition.Compute(new Tensor<double>(0, 0, 2));
        var ex = Assert.Throws<ArgumentException>(() => empty.InverseQuadraticForm(new Tensor<double>(0, 1 << 30, 1)));
        Assert.Equal("x", ex.ParamName);
        ex = Assert.Throws<ArgumentException>(() => empty.InverseQuadraticForm(new Matrix<double>(0, 3)));
        Assert.Equal("x", ex.ParamName);

        // 不正な入力では長さ 2²⁰（8 MiB）の結果を割り当てない
        int n = 5;
        var chol = RandomPositiveDefinite(n, 1200).Cholesky();
        var wide = new Matrix<double>(0, 1 << 20);
        long before = GC.GetAllocatedBytesForCurrentThread();
        ex = Assert.Throws<ArgumentException>(() => chol.InverseQuadraticForm(wide));
        Assert.Equal("x", ex.ParamName);
        Assert.True(GC.GetAllocatedBytesForCurrentThread() - before < 1 << 20);

        Assert.False(chol.TryRecompute(new Matrix<double>(n, n)));
        before = GC.GetAllocatedBytesForCurrentThread();
        Assert.Throws<InvalidOperationException>(() => chol.InverseQuadraticForm(wide));
        Assert.True(GC.GetAllocatedBytesForCurrentThread() - before < 1 << 20);
    }

    /// <summary>バッチの各要素は 1 行列のコレスキー分解と同じ値になり、正定値でない行列は NaN</summary>
    [Theory]
    [InlineData(1, 4)]
    [InlineData(5, 50)]
    [InlineData(40, 9)]
    [InlineData(130, 3)]
    public void BatchMatchesSingleMatrixDecompositions(int n, int count)
    {
        var matrices = new Matrix<double>[count];
        for (int k = 0; k < count; k++)
        {
            matrices[k] = RandomPositiveDefinite(n, 800 + n + k);
        }

        var a = Tensor<double>.FromMatrices(matrices);
        a[0, 0, count - 1] = -1;
        Assert.False(BatchCholeskyDecomposition.TryCompute(a, out var chol));
        var x = Random(n, count, 900 + n);
        var xs = Tensor<double>.FromColumnMajor([n, 3, count], Random(n, 3 * count, 901 + n).AsSpan());
        var single = Tensor<double>.FromColumnMajor([n, 1, count], x.AsSpan());
        var values = chol.InverseQuadraticForm(x);
        var forms = chol.InverseQuadraticForm(xs);
        var columns = chol.InverseQuadraticForm(single);
        Assert.Equal((3, count), (forms.Rows, forms.Columns));
        for (int k = 0; k < count - 1; k++)
        {
            var reference = matrices[k].Cholesky();
            Assert.Equal(reference.InverseQuadraticForm(x.Column(k)), values[k]);
            Assert.Equal(values[k], columns[0, k]);
            Assert.Equal(reference.InverseQuadraticForm(xs.GetMatrix(k)).ToArray(), forms.Column(k).ToArray());
        }

        Assert.True(double.IsNaN(values[count - 1]));
        Assert.All(forms.Column(count - 1).ToArray(), v => Assert.True(double.IsNaN(v)));
    }

    /// <summary>同じベクトルを全行列にブロードキャストした入力と、ストライド付きの出力先を受け付ける</summary>
    [Fact]
    public void BatchAcceptsBroadcastInputsAndStridedDestinations()
    {
        int n = 7;
        int count = 4;
        var matrices = new Matrix<double>[count];
        for (int k = 0; k < count; k++)
        {
            matrices[k] = RandomPositiveDefinite(n, 1000 + k);
        }

        var chol = BatchCholeskyDecomposition.Compute(Tensor<double>.FromMatrices(matrices));
        var points = Random(n, 2, 1001);
        var broadcast = points.Broadcast(count);
        var destination = new Matrix<double>(count, 2);
        chol.InverseQuadraticForm(broadcast, destination.T);
        for (int k = 0; k < count; k++)
        {
            Assert.Equal(matrices[k].Cholesky().InverseQuadraticForm(points).ToArray(), destination.Row(k).ToArray());
        }

        var strided = new Matrix<double>(2, count);
        chol.InverseQuadraticForm(points.Column(0).Broadcast(count), strided.Row(1));
        Assert.Equal(destination.Column(0).ToArray(), strided.Row(1).ToArray());
        Assert.Equal(new double[count], strided.Row(0).ToArray());
    }

    [Fact]
    public void BatchHandlesEmptyShapes()
    {
        var chol = BatchCholeskyDecomposition.Compute(new Tensor<double>(0, 0, 3));
        Assert.Equal(new double[] { 0, 0, 0 }, chol.InverseQuadraticForm(new Matrix<double>(0, 3)).ToArray());
        Assert.Equal(new double[2, 3], chol.InverseQuadraticForm(new Tensor<double>(0, 2, 3)).ToArray());
        var none = BatchCholeskyDecomposition.Compute(new Tensor<double>(4, 4, 0));
        Assert.Empty(none.InverseQuadraticForm(new Matrix<double>(4, 0)).ToArray());
        Assert.Equal((5, 0), (none.InverseQuadraticForm(new Tensor<double>(4, 5, 0)).Rows, none.InverseQuadraticForm(new Tensor<double>(4, 5, 0)).Columns));
    }

    [Fact]
    public void BatchRejectsInvalidArguments()
    {
        int n = 4;
        int count = 3;
        var chol = BatchCholeskyDecomposition.Compute(Tensor<double>.FromMatrices(
            RandomPositiveDefinite(n, 1100), RandomPositiveDefinite(n, 1101), RandomPositiveDefinite(n, 1102)));
        Assert.Throws<ArgumentException>(() => chol.InverseQuadraticForm(new Matrix<double>(n + 1, count)));
        Assert.Throws<ArgumentException>(() => chol.InverseQuadraticForm(new Matrix<double>(n, count + 1)));
        Assert.Throws<ArgumentException>(() => chol.InverseQuadraticForm(new Tensor<double>(n, 2, count + 1)));
        Assert.Throws<ArgumentException>(() => { chol.InverseQuadraticForm(new Matrix<double>(n, count), new Vector<double>(count + 1)); });
        Assert.Throws<ArgumentException>(() => { chol.InverseQuadraticForm(new Tensor<double>(n, 2, count), new Matrix<double>(count, 2)); });

        // 出力先は入力とも因子とも重なってはならない（第 0 行を Order × BatchCount の行列として見たビュー）
        var x = new Tensor<double>(n, n, count);
        Assert.Throws<ArgumentException>(() => { chol.InverseQuadraticForm(x, MatrixSpan<double>.Create(ref x.AsSpan()[0], [n, count], [n, n * n])); });
        Assert.Throws<ArgumentException>(() => { chol.InverseQuadraticForm(x, MatrixSpan<double>.Create(ref chol.L.AsSpan()[0], [n, count], [n, n * n])); });
        var vectors = new Matrix<double>(n, count);
        Assert.Throws<ArgumentException>(() => { chol.InverseQuadraticForm(vectors, vectors.Row(0)); });
        Assert.Throws<ArgumentException>(() => { chol.InverseQuadraticForm(vectors, chol.L.GetMatrix(1).Column(0)[0..count]); });
    }

    private static double Dot(ReadOnlyVectorSpan<double> x, ReadOnlyVectorSpan<double> y)
    {
        double sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            sum += x[i] * y[i];
        }

        return sum;
    }

    private static void AssertClose(double expected, double actual, int n)
    {
        double tolerance = Threshold * Math.Max(n, 1) * Epsilon * Math.Abs(expected);
        Assert.True(Math.Abs(actual - expected) <= tolerance, $"expected {expected:R}, actual {actual:R}");
    }
}
