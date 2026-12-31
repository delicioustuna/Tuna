using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Tuna.LinearAlgebra;

// 要素型を変換する単項演算子（Complex -> double など）。
internal interface IConvertingOperator<TSource, TResult>
{
    TResult Invoke(TSource x);
}

internal readonly struct RealPartOperator : IConvertingOperator<Complex, double>
{
    public double Invoke(Complex x) => x.Real;
}

internal readonly struct ImaginaryPartOperator : IConvertingOperator<Complex, double>
{
    public double Invoke(Complex x) => x.Imaginary;
}

internal readonly struct MagnitudeOperator : IConvertingOperator<Complex, double>
{
    public double Invoke(Complex x) => x.Magnitude;
}

internal readonly struct PhaseOperator : IConvertingOperator<Complex, double>
{
    public double Invoke(Complex x) => DenseElementwise.Atan2(x.Imaginary, x.Real);
}

internal static partial class StridedKernels
{
    internal static void MapTo<TSource, TResult, TOperator>(ReadOnlyVectorSpan<TSource> x, VectorSpan<TResult> destination, TOperator op)
        where TSource : unmanaged, INumberBase<TSource>
        where TResult : unmanaged, INumberBase<TResult>
        where TOperator : IConvertingOperator<TSource, TResult>
    {
        RequireDestinationLength(destination, x.Length);
        MapTo(x.AsMatrix(), destination.AsMatrix(), op);
    }

    // 要素型が異なる要素ごと演算（インプレース不可のため領域共有はすべて例外）。
    internal static void MapTo<TSource, TResult, TOperator>(ReadOnlyMatrixSpan<TSource> x, MatrixSpan<TResult> destination, TOperator op)
        where TSource : unmanaged, INumberBase<TSource>
        where TResult : unmanaged, INumberBase<TResult>
        where TOperator : IConvertingOperator<TSource, TResult>
    {
        RequireDestinationShape(destination, x.Rows, x.Columns);

        var output = destination.AsReadOnly();
        if (StridedLayout.OverlapsAcrossTypes(
            in x.Reference, x.Rows, x.Columns, x.RowStride, x.ColumnStride,
            in output.Reference, output.Rows, output.Columns, output.RowStride, output.ColumnStride))
        {
            throw new ArgumentException("The destination must not overlap the input.", nameof(destination));
        }

        if (x.TryGetContiguousSpan(out var xs) && destination.TryGetContiguousSpan(out var ds))
        {
            if (typeof(TOperator) == typeof(MagnitudeOperator))
            {
                DenseElementwise.Magnitude(MemoryMarshal.Cast<TSource, Complex>(xs), MemoryMarshal.Cast<TResult, double>(ds));
                return;
            }

            if (typeof(TOperator) == typeof(PhaseOperator))
            {
                DenseElementwise.Phase(MemoryMarshal.Cast<TSource, Complex>(xs), MemoryMarshal.Cast<TResult, double>(ds));
                return;
            }

            for (int i = 0; i < ds.Length; i++)
            {
                ds[i] = op.Invoke(xs[i]);
            }

            return;
        }

        // Magnitude・Phase は列連続なら列単位で SIMD 実装を使う（1 要素ずつの計算とビット単位で一致）
        if ((typeof(TOperator) == typeof(MagnitudeOperator) || typeof(TOperator) == typeof(PhaseOperator)) && x.Rows > 1 && x.RowStride == 1 && output.RowStride == 1)
        {
            for (int j = 0; j < x.Columns; j++)
            {
                var column = MemoryMarshal.Cast<TSource, Complex>(MemoryMarshal.CreateReadOnlySpan(in x.ElementAt(0, j), x.Rows));
                var target = MemoryMarshal.Cast<TResult, double>(MemoryMarshal.CreateSpan(ref Unsafe.AsRef(in output.ElementAt(0, j)), x.Rows));
                if (typeof(TOperator) == typeof(MagnitudeOperator))
                {
                    DenseElementwise.Magnitude(column, target);
                }
                else
                {
                    DenseElementwise.Phase(column, target);
                }
            }

            return;
        }

        for (int j = 0; j < x.Columns; j++)
        {
            for (int i = 0; i < x.Rows; i++)
            {
                Unsafe.AsRef(in output.ElementAt(i, j)) = op.Invoke(x.ElementAt(i, j));
            }
        }
    }
}
