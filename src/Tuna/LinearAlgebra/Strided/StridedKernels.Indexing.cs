using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Tuna.LinearAlgebra;

// 添字による要素収集。読み出し位置が任意のため、出力先と入力（値・添字）の重なりはすべて拒否する。
internal static partial class StridedKernels
{
    internal static void Gather<T>(ReadOnlyVectorSpan<T> x, ReadOnlySpan<int> indices, VectorSpan<T> destination)
        where T : unmanaged, INumberBase<T>
    {
        RequireLength(destination, indices.Length);
        RequireDisjoint(x.AsMatrix(), destination.AsMatrix());
        var output = destination.AsMatrix().AsReadOnly();
        if (StridedLayout.OverlapsAcrossTypes(
            in MemoryMarshal.GetReference(indices), indices.Length, 1, 1, 0,
            in output.Reference, output.Rows, output.Columns, output.RowStride, output.ColumnStride))
        {
            throw new ArgumentException("The destination must not overlap the inputs.", nameof(destination));
        }

        RequireIndices(indices, x.Length);
        if (indices.IsEmpty)
        {
            return;
        }

        ref readonly T source = ref x.Reference;
        ref T target = ref Unsafe.AsRef(in output.Reference);
        int sourceStride = x.Stride;
        int targetStride = output.RowStride;
        if (sourceStride == 1 && targetStride == 1)
        {
            for (int i = 0; i < indices.Length; i++)
            {
                Unsafe.Add(ref target, i) = Unsafe.Add(ref Unsafe.AsRef(in source), indices[i]);
            }

            return;
        }

        for (int i = 0; i < indices.Length; i++)
        {
            Unsafe.Add(ref target, (nint)i * targetStride) = Unsafe.Add(ref Unsafe.AsRef(in source), (nint)indices[i] * sourceStride);
        }
    }

    internal static void Embedding<T>(ReadOnlyMatrixSpan<T> table, ReadOnlySpan<int> indices, MatrixSpan<T> destination)
        where T : unmanaged, INumberBase<T>
    {
        if (destination.Rows != table.Rows || destination.Columns != indices.Length)
        {
            throw new ArgumentException("The destination must have the rows of the table and one column per index.", nameof(destination));
        }

        RequireDisjoint(table, destination);
        var output = destination.AsReadOnly();
        if (StridedLayout.OverlapsAcrossTypes(
            in MemoryMarshal.GetReference(indices), indices.Length, 1, 1, 0,
            in output.Reference, output.Rows, output.Columns, output.RowStride, output.ColumnStride))
        {
            throw new ArgumentException("The destination must not overlap the inputs.", nameof(destination));
        }

        RequireEmbeddingIndices(indices, table.Columns);
        EmbeddingColumns(table, indices, destination);
    }

    // 出力を割り当てる前に添字を検証する（範囲外の添字では、出力の大きさによらず ArgumentOutOfRangeException にする）
    internal static Matrix<T> Embedding<T>(ReadOnlyMatrixSpan<T> table, ReadOnlySpan<int> indices)
        where T : unmanaged, INumberBase<T>
    {
        RequireEmbeddingIndices(indices, table.Columns);
        var result = Matrix<T>.Uninitialized(table.Rows, indices.Length);
        EmbeddingColumns(table, indices, result);
        return result;
    }

    internal static void RequireEmbeddingIndices(ReadOnlySpan<int> indices, int columns) =>
        RequireIndices(indices, columns, "An embedding index is outside the table.");

    // indices は検証済みで、destination は table・indices と重ならないこと
    internal static void EmbeddingColumns<T>(ReadOnlyMatrixSpan<T> table, ReadOnlySpan<int> indices, MatrixSpan<T> destination)
        where T : unmanaged, INumberBase<T>
    {
        if (table.Rows == 0)
        {
            return;
        }

        for (int i = 0; i < indices.Length; i++)
        {
            Copy(table.Column(indices[i]).AsMatrix(), destination.Column(i).AsMatrix());
        }
    }

    // 符号なし比較で負の添字も範囲外として検出する。例外の前に出力先へ書き込まないよう、収集の前に全件を検証する。
    private static void RequireIndices(ReadOnlySpan<int> indices, int length, string message = "An index is outside the source vector.")
    {
        ref int first = ref MemoryMarshal.GetReference(indices);
        int i = 0;
        bool outside = false;
        if (Vector256.IsHardwareAccelerated && indices.Length >= Vector256<int>.Count)
        {
            var limit = Vector256.Create((uint)length);
            var found = Vector256<uint>.Zero;
            for (; i <= indices.Length - Vector256<int>.Count; i += Vector256<int>.Count)
            {
                found |= Vector256.GreaterThanOrEqual(Vector256.LoadUnsafe(ref first, (nuint)i).AsUInt32(), limit);
            }

            outside = found != Vector256<uint>.Zero;
        }
        else if (Vector128.IsHardwareAccelerated && indices.Length >= Vector128<int>.Count)
        {
            var limit = Vector128.Create((uint)length);
            var found = Vector128<uint>.Zero;
            for (; i <= indices.Length - Vector128<int>.Count; i += Vector128<int>.Count)
            {
                found |= Vector128.GreaterThanOrEqual(Vector128.LoadUnsafe(ref first, (nuint)i).AsUInt32(), limit);
            }

            outside = found != Vector128<uint>.Zero;
        }

        for (; i < indices.Length && !outside; i++)
        {
            outside = (uint)Unsafe.Add(ref first, i) >= (uint)length;
        }

        if (outside)
        {
            throw new ArgumentOutOfRangeException(nameof(indices), message);
        }
    }
}
