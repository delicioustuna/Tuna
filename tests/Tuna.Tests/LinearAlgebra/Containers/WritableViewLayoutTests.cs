using Tuna.LinearAlgebra;

namespace Tuna.Tests.LinearAlgebra;

/// <summary>
/// 書き込み可能な行列ビューが受け付けるストライドを、実際の重複・重複はないが入れ子でない配置・空軸・パディング付きに分けて固定する。
/// </summary>
public class WritableViewLayoutTests
{
    [Fact]
    public void AliasingStridesAreRejected()
    {
        var data = new double[8];
        // 行のストライド 0（ブロードキャスト）と、(1, 0) と (0, 1) が同じ要素になる配置
        AssertNotNested(() => new MatrixSpan<double>(data, [2, 3], [0, 2]));
        AssertNotNested(() => new MatrixSpan<double>(data, [2, 2], [1, 1]));
        AssertNotNested(() => MatrixSpan<double>.Create(ref data[0], [3, 2], [0, 1]));
        AssertNotNested(() => new TensorSpan<double>(data, [2, 2, 2], [1, 1, 4]));

        // ベクトルではストライド 0 だけが重複になる
        var ex = Assert.Throws<ArgumentException>(() => new VectorSpan<double>(data, [3], [0]));
        Assert.Contains("same element", ex.Message);

        // 読み取り専用のビューでは受け付ける
        data[2] = 7;
        Assert.Equal(new double[,] { { 0, 7, 0 }, { 0, 7, 0 } }, new ReadOnlyMatrixSpan<double>(data, [2, 3], [0, 2]).ToArray());
    }

    [Fact]
    public void NonNestedStridesAreRejectedEvenWithoutAliasing()
    {
        // 形状 [3, 2]・ストライド [2, 3] のオフセットは 0, 2, 4, 3, 5, 7 で重複しないが、
        // 小さいストライドの軸の広がり (3 - 1) × 2 = 4 が次のストライド 3 以上なので入れ子配置ではない
        double[] data = [0, 1, 2, 3, 4, 5, 6, 7];
        var readOnly = new ReadOnlyMatrixSpan<double>(data, [3, 2], [2, 3]);
        Assert.Equal(new double[,] { { 0, 3 }, { 2, 5 }, { 4, 7 } }, readOnly.ToArray());
        AssertNotNested(() => new MatrixSpan<double>(data, [3, 2], [2, 3]));
        AssertNotNested(() => MatrixSpan<double>.Create(ref data[0], [3, 2], [2, 3]));
        AssertNotNested(() => new MatrixSpan<double>(data, [2, 3], [3, 2]));
        AssertNotNested(() => new TensorSpan<double>(data, [3, 2, 1], [2, 3, 0]));
    }

    [Fact]
    public void EmptyAndLengthOneAxesIgnoreTheirStrides()
    {
        var data = new double[6];
        Assert.True(new MatrixSpan<double>(data, [0, 3], [0, 0]).IsEmpty);
        Assert.True(MatrixSpan<double>.Create(ref data[0], [3, 0], [1, 1]).IsEmpty);

        var row = new MatrixSpan<double>(data, [1, 3], [0, 2]);
        row[0, 2] = 5;
        Assert.Equal(5.0, data[4]);
        Assert.Equal(0, row.Strides[0]);
    }

    [Fact]
    public void PaddedLayoutsAreAccepted()
    {
        // 列の間隔 5 の列優先 3 × 2 と、行の間隔 4 の行優先 3 × 2
        var data = new double[12];
        var columnMajor = new MatrixSpan<double>(data, [3, 2], [1, 5]);
        columnMajor[2, 1] = 1;
        Assert.Equal(1.0, data[7]);
        var rowMajor = MatrixSpan<double>.Create(ref data[0], [3, 2], [4, 1]);
        rowMajor[2, 1] = 2;
        Assert.Equal(2.0, data[9]);

        // 列の間隔 4・行列の間隔 9 の 3 × 2 × 2
        var padded = new double[16];
        var batch = new TensorSpan<double>(padded, [3, 2, 2], [1, 4, 9]);
        batch[2, 1, 1] = 3;
        Assert.Equal(3.0, padded[15]);
    }

    private static void AssertNotNested(Action create)
    {
        var ex = Assert.Throws<ArgumentException>(create);
        Assert.Contains("nested layout", ex.Message);
        Assert.Equal("strides", ex.ParamName);
    }
}
