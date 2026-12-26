using System.Globalization;
using System.Numerics;
using System.Text;

namespace Tuna.LinearAlgebra;

internal static class DenseFormatting
{
    private const int ShownElements = 8;
    private const int ShownMatrices = 3;

    internal static string Format<T>(string typeName, ReadOnlyVectorSpan<T> vector)
        where T : unmanaged, INumberBase<T>
    {
        var sb = new StringBuilder();
        sb.Append(CultureInfo.InvariantCulture, $"{typeName}<{typeof(T).Name}> [{vector.Length}]");
        if (!vector.IsEmpty)
        {
            sb.AppendLine();
            AppendRow(sb, vector);
        }

        return sb.ToString();
    }

    internal static string Format<T>(string typeName, ReadOnlyMatrixSpan<T> matrix)
        where T : unmanaged, INumberBase<T>
    {
        var sb = new StringBuilder();
        sb.Append(CultureInfo.InvariantCulture, $"{typeName}<{typeof(T).Name}> {matrix.Rows}x{matrix.Columns}");
        AppendMatrix(sb, matrix);
        return sb.ToString();
    }

    internal static string Format<T>(string typeName, ReadOnlyTensorSpan<T> tensor)
        where T : unmanaged, INumberBase<T>
    {
        var sb = new StringBuilder();
        sb.Append(CultureInfo.InvariantCulture, $"{typeName}<{typeof(T).Name}> [{tensor.Rows}, {tensor.Columns}, {tensor.MatrixCount}]");
        if (tensor.IsEmpty)
        {
            return sb.ToString();
        }

        int shown = Math.Min(tensor.MatrixCount, ShownMatrices);
        for (int k = 0; k < shown; k++)
        {
            sb.AppendLine().Append(CultureInfo.InvariantCulture, $"[:, :, {k}]");
            AppendMatrix(sb, tensor.GetMatrix(k));
        }

        if (shown < tensor.MatrixCount)
        {
            sb.AppendLine().Append("...");
        }

        return sb.ToString();
    }

    private static void AppendMatrix<T>(StringBuilder sb, ReadOnlyMatrixSpan<T> matrix)
        where T : unmanaged, INumberBase<T>
    {
        if (matrix.IsEmpty)
        {
            return;
        }

        int shownRows = Math.Min(matrix.Rows, ShownElements);
        for (int i = 0; i < shownRows; i++)
        {
            sb.AppendLine();
            AppendRow(sb, matrix.Row(i));
        }

        if (shownRows < matrix.Rows)
        {
            sb.AppendLine().Append(" ...");
        }
    }

    private static void AppendRow<T>(StringBuilder sb, ReadOnlyVectorSpan<T> row)
        where T : unmanaged, INumberBase<T>
    {
        int shown = Math.Min(row.Length, ShownElements);
        for (int j = 0; j < shown; j++)
        {
            // 幅 13 を超える要素（複素数など）でも隣の要素と区切れるよう、空白を必ず 1 文字入れる。
            sb.Append(' ').Append(CultureInfo.InvariantCulture, $"{row[j],13:G6}");
        }

        if (shown < row.Length)
        {
            sb.Append(" ...");
        }
    }
}
