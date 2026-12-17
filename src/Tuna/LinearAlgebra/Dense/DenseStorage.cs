using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Tuna.LinearAlgebra;

// 公開コンテナの形状検証と要素型変換（演算カーネル非依存）。
internal static class DenseStorage
{
    internal static int Length(int rows, int columns)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        ArgumentOutOfRangeException.ThrowIfNegative(columns);
        return checked(rows * columns);
    }

    internal static int Length(int d0, int d1, int d2)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(d0);
        ArgumentOutOfRangeException.ThrowIfNegative(d1);
        ArgumentOutOfRangeException.ThrowIfNegative(d2);
        return d0 == 0 || d1 == 0 || d2 == 0 ? 0 : checked(checked(d0 * d1) * d2);
    }

    // 列優先バッチの行列間隔（行列が 1 つ以下なら未使用のため 0）。
    internal static int MatrixStride(int rows, int columns, int count) =>
        count > 1 && rows > 0 && columns > 0 ? checked(rows * columns) : 0;

    internal static void RequireLength(int expected, int actual)
    {
        if (expected != actual)
        {
            throw new ArgumentException("The element count must match the shape.");
        }
    }

    // 配列と List<T> は列挙せずに格納領域をそのまま参照する。
    internal static bool TryGetSpan<T>(IEnumerable<T> values, out ReadOnlySpan<T> span)
    {
        switch (values)
        {
            case T[] array:
                span = array;
                return true;
            case List<T> list:
                span = CollectionsMarshal.AsSpan(list);
                return true;
            default:
                span = default;
                return false;
        }
    }

    // 列挙せずに要素数が分かるシーケンスは、格納領域を確保する前に照合する。
    internal static void RequireKnownCount<T>(IEnumerable<T> values, int length, string name)
    {
        if (values.TryGetNonEnumeratedCount(out int count) && count != length)
        {
            throw new ArgumentException("The element count must match the shape.", name);
        }
    }

    // 列挙した要素を destination へ列優先順に書き込む（報告された要素数と実際の列挙数が違う場合も ArgumentException）。
    internal static void CopyExactly<T>(IEnumerable<T> values, MatrixSpan<T> destination, string name)
        where T : unmanaged, INumberBase<T>
    {
        long length = destination.FlattenedLength;
        int rows = destination.Rows;
        long written = 0;
        int row = 0;
        int column = 0;
        foreach (T value in values)
        {
            if (written == length)
            {
                throw new ArgumentException("The sequence has more elements than the shape.", name);
            }

            destination[row, column] = value;
            written++;
            if (++row == rows)
            {
                row = 0;
                column++;
            }
        }

        if (written != length)
        {
            throw new ArgumentException("The sequence has fewer elements than the shape.", name);
        }
    }

    // 列挙の開始前または終了後に Current を読んだ場合（ArraySegment<T>.Enumerator と同じ例外）。
    [DoesNotReturn]
    internal static void ThrowEnumerationNotInProgress() =>
        throw new InvalidOperationException("Enumeration has either not started or has already finished.");

    internal static void CheckIndex(int index, int length, string name)
    {
        if ((uint)index >= (uint)length)
        {
            throw new ArgumentOutOfRangeException(name);
        }
    }

    internal static T[] Allocate<T>(int length) where T : unmanaged, INumberBase<T>
    {
        var data = new T[length];
        // INumberBase does not require default(T) to be the additive identity.
        if (T.Zero != default(T))
        {
            data.AsSpan().Fill(T.Zero);
        }

        return data;
    }

    internal static TTo[] ConvertChecked<T, TTo>(ReadOnlySpan<T> source)
        where T : unmanaged, INumberBase<T>
        where TTo : unmanaged, INumberBase<TTo>
    {
        var result = new TTo[source.Length];
        for (int i = 0; i < source.Length; i++)
        {
            result[i] = TTo.CreateChecked(source[i]);
        }

        return result;
    }
}
