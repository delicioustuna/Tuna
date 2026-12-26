using System.Globalization;
using Complex = System.Numerics.Complex;

namespace Tuna.Tests.LinearAlgebra;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む
using Tuna.LinearAlgebra;

// ToString は先頭 8 要素（行列は 8 × 8、テンソルは先頭 3 個の行列）だけを、有効数字 6 桁・幅 14 の右揃えで並べる。
public class StringRepresentationTests
{
    private static string Row(params string[] cells) => string.Concat(cells.Select(cell => cell.PadLeft(14)));

    private static string Lines(params string[] lines) => string.Join(Environment.NewLine, lines);

    private static Matrix<double> Sample() => Matrix<double>.FromRowMajor(3, 4,
    [
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
    ]);

    [Fact]
    public void VectorShowsItsLengthAndElements()
    {
        var x = new Vector<double>([0.5, 1.25, Math.PI]);
        Assert.Equal(Lines("Vector<Double> [3]", Row("0.5", "1.25", "3.14159")), x.ToString());
        Assert.Equal("Vector<Double> [0]", new Vector<double>(0).ToString());
    }

    [Fact]
    public void LongVectorShowsOnlyTheLeadingEightElements()
    {
        var x = Vector<double>.Generate(1_000_000, i => i);
        Assert.Equal(
            Lines("Vector<Double> [1000000]", Row("0", "1", "2", "3", "4", "5", "6", "7") + " ..."),
            x.ToString());
    }

    [Fact]
    public void MatrixShowsItsDimensionsAndRows()
    {
        Assert.Equal(
            Lines("Matrix<Double> 3x4", Row("1", "2", "3", "4"), Row("5", "6", "7", "8"), Row("9", "10", "11", "12")),
            Sample().ToString());
        Assert.Equal("Matrix<Double> 0x0", new Matrix<double>(0, 0).ToString());
        Assert.Equal("Matrix<Double> 3x0", new Matrix<double>(3, 0).ToString());
    }

    [Fact]
    public void LargeMatrixShowsOnlyTheLeadingEightByEightElements()
    {
        var a = Matrix<double>.Generate(20, 30, (i, j) => i + 100 * j);
        string[] lines = a.ToString().Split(Environment.NewLine);
        Assert.Equal(1 + 8 + 1, lines.Length);
        Assert.Equal("Matrix<Double> 20x30", lines[0]);
        Assert.Equal(Row("7", "107", "207", "307", "407", "507", "607", "707") + " ...", lines[8]);
        Assert.Equal(" ...", lines[9]);
    }

    [Fact]
    public void TensorShowsTheLeadingThreeMatrices()
    {
        var t = Tensor<double>.FromColumnMajor([2, 2, 4], Enumerable.Range(1, 16).Select(i => (double)i).ToArray());
        Assert.Equal(
            Lines(
                "Tensor<Double> [2, 2, 4]",
                "[:, :, 0]", Row("1", "3"), Row("2", "4"),
                "[:, :, 1]", Row("5", "7"), Row("6", "8"),
                "[:, :, 2]", Row("9", "11"), Row("10", "12"),
                "..."),
            t.ToString());
        Assert.Equal("Tensor<Double> [2, 0, 4]", new Tensor<double>(2, 0, 4).ToString());
    }

    [Fact]
    public void LargeTensorStaysWithinAFewDozenLines()
    {
        string[] lines = new Tensor<double>(100, 100, 100).ToString().Split(Environment.NewLine);
        Assert.Equal(1 + 3 * (1 + 8 + 1) + 1, lines.Length);
        Assert.All(lines, line => Assert.True(line.Length <= 8 * 14 + 4, line));
    }

    [Fact]
    public void ViewsShowTheElementsTheyReference()
    {
        var a = Sample();
        Assert.Equal(Lines("VectorSpan<Double> [4]", Row("5", "6", "7", "8")), a.Row(1).ToString());
        ReadOnlyVectorSpan<double> column = a.Column(2);
        Assert.Equal(Lines("ReadOnlyVectorSpan<Double> [3]", Row("3", "7", "11")), column.ToString());

        Assert.Equal(
            Lines("MatrixSpan<Double> 4x3", Row("1", "5", "9"), Row("2", "6", "10"), Row("3", "7", "11"), Row("4", "8", "12")),
            a.T.ToString());
        ReadOnlyMatrixSpan<double> block = a[1.., 2..];
        Assert.Equal(Lines("ReadOnlyMatrixSpan<Double> 2x2", Row("7", "8"), Row("11", "12")), block.ToString());

        var t = Tensor<double>.FromColumnMajor([2, 1, 3], [1, 2, 3, 4, 5, 6]);
        Assert.Equal(
            Lines("TensorSpan<Double> [1, 1, 2]", "[:, :, 0]", Row("4"), "[:, :, 1]", Row("6")),
            t[1.., .., 1..].ToString());
        ReadOnlyTensorSpan<double> all = t;
        Assert.StartsWith(Lines("ReadOnlyTensorSpan<Double> [2, 1, 3]", "[:, :, 0]", Row("1"), Row("2")), all.ToString());

        Assert.Equal("VectorSpan<Double> [0]", default(VectorSpan<double>).ToString());
        Assert.Equal("ReadOnlyVectorSpan<Double> [0]", default(ReadOnlyVectorSpan<double>).ToString());
        Assert.Equal("MatrixSpan<Double> 0x0", default(MatrixSpan<double>).ToString());
        Assert.Equal("ReadOnlyMatrixSpan<Double> 0x0", default(ReadOnlyMatrixSpan<double>).ToString());
        Assert.Equal("TensorSpan<Double> [0, 0, 0]", default(TensorSpan<double>).ToString());
        Assert.Equal("ReadOnlyTensorSpan<Double> [0, 0, 0]", default(ReadOnlyTensorSpan<double>).ToString());
    }

    [Fact]
    public void ElementsAreFormattedWithTheInvariantCulture()
    {
        var previous = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");
            Assert.Equal(Lines("Vector<Double> [2]", Row("0.5", "-1.5E+10")), new Vector<double>([0.5, -1.5e10]).ToString());
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }

    [Fact]
    public void ElementsWiderThanTheColumnStaySeparated()
    {
        var z = new Vector<Complex>([new(1, 2), new(-1.234567e-100, 3)]);
        Assert.Equal(Lines("Vector<Complex> [2]", Row("<1; 2>") + " <-1.23457E-100; 3>"), z.ToString());
    }
}
