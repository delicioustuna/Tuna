using System.Numerics;
using System.Runtime.CompilerServices;

namespace Tuna.Statistics.Distributions;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;

// 勾配を記録しない一括評価の共通処理。点ごとのパラメータは書き込みの前にすべて検証し、例外時に出力先を変更しない。
internal static class PointwiseEvaluation
{
    internal static void Evaluate<TValue, TOperator>(ReadOnlyVectorSpan<TValue> x, VectorSpan<double> destination, TOperator op)
        where TValue : unmanaged, INumberBase<TValue>
        where TOperator : IPointOperator<TValue>
    {
        RequireDestination(destination, x.Length, "the evaluation points");
        RequireElementwiseAlias(x, destination);
        Fill(x, destination, op);
    }

    internal static Vector<double> Evaluate<TValue, TOperator>(ReadOnlyVectorSpan<TValue> x, TOperator op)
        where TValue : unmanaged, INumberBase<TValue>
        where TOperator : IPointOperator<TValue>
    {
        var result = Vector<double>.Uninitialized(x.Length);
        Fill(x, result, op);
        return result;
    }

    internal static void Evaluate<TDistribution, TFamily, TValue, TFirst, TSecond, TThird>(LogProbability kind,
        ScalarSet<TFirst> first, ScalarSet<TSecond> second, ScalarSet<TThird> third, ReadOnlyVectorSpan<TValue> x, VectorSpan<double> destination,
        string firstName, string secondName = "", string thirdName = "")
        where TDistribution : IPointwiseDistribution<TValue>
        where TFamily : IDistributionFamily<TDistribution, TFirst, TSecond, TThird>
        where TValue : unmanaged, INumberBase<TValue>
        where TFirst : unmanaged, INumberBase<TFirst>
        where TSecond : unmanaged, INumberBase<TSecond>
        where TThird : unmanaged, INumberBase<TThird>
    {
        int length = x.Length;
        RequireParameters(first, second, third, length, firstName, secondName, thirdName);
        RequireDestination(destination, length, "the evaluation points");
        if (IsShared(first, second, third))
        {
            TFamily.Create(first.SharedValue, second.SharedValue, third.SharedValue).Evaluate(kind, x, destination);
            return;
        }

        RequireElementwiseAlias(x, destination);
        RequireParameterAlias(first, second, third, destination);
        if (ValidatePoints<TDistribution, TFamily, TFirst, TSecond, TThird>(first, second, third, length))
        {
            FillPoints<TDistribution, TFamily, TValue, TFirst, TSecond, TThird>(kind, first, second, third, x, destination);
        }
    }

    // 結果を割り当てる前に、長さとパラメータをすべて検証する。
    internal static Vector<double> Evaluate<TDistribution, TFamily, TValue, TFirst, TSecond, TThird>(LogProbability kind,
        ScalarSet<TFirst> first, ScalarSet<TSecond> second, ScalarSet<TThird> third, ReadOnlyVectorSpan<TValue> x,
        string firstName, string secondName = "", string thirdName = "")
        where TDistribution : IPointwiseDistribution<TValue>
        where TFamily : IDistributionFamily<TDistribution, TFirst, TSecond, TThird>
        where TValue : unmanaged, INumberBase<TValue>
        where TFirst : unmanaged, INumberBase<TFirst>
        where TSecond : unmanaged, INumberBase<TSecond>
        where TThird : unmanaged, INumberBase<TThird>
    {
        int length = x.Length;
        RequireParameters(first, second, third, length, firstName, secondName, thirdName);
        if (IsShared(first, second, third))
        {
            var distribution = TFamily.Create(first.SharedValue, second.SharedValue, third.SharedValue);
            var shared = Vector<double>.Uninitialized(length);
            distribution.Evaluate(kind, x, shared);
            return shared;
        }

        if (!ValidatePoints<TDistribution, TFamily, TFirst, TSecond, TThird>(first, second, third, length))
        {
            return Vector<double>.Uninitialized(0);
        }

        var result = Vector<double>.Uninitialized(length);
        FillPoints<TDistribution, TFamily, TValue, TFirst, TSecond, TThird>(kind, first, second, third, x, result);
        return result;
    }

    internal static void EvaluateInterval<TDistribution, TFamily, TFirst, TSecond, TThird>(
        ScalarSet<TFirst> first, ScalarSet<TSecond> second, ScalarSet<TThird> third,
        ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination,
        string firstName, string secondName = "", string thirdName = "")
        where TDistribution : struct, IContinuousDistribution
        where TFamily : IDistributionFamily<TDistribution, TFirst, TSecond, TThird>
        where TFirst : unmanaged, INumberBase<TFirst>
        where TSecond : unmanaged, INumberBase<TSecond>
        where TThird : unmanaged, INumberBase<TThird>
    {
        IntervalLogProbability.RequireLengths(lowerLimits, upperLimits);
        int length = lowerLimits.Length;
        RequireParameters(first, second, third, length, firstName, secondName, thirdName);
        RequireDestination(destination, length, "the lower limits");
        if (IsShared(first, second, third))
        {
            IntervalLogProbability.Evaluate(TFamily.Create(first.SharedValue, second.SharedValue, third.SharedValue),
                lowerLimits, upperLimits, destination);
            return;
        }

        RequireElementwiseAlias(lowerLimits, destination);
        RequireElementwiseAlias(upperLimits, destination);
        RequireParameterAlias(first, second, third, destination);
        if (ValidatePoints<TDistribution, TFamily, TFirst, TSecond, TThird>(first, second, third, length))
        {
            FillIntervals<TDistribution, TFamily, TFirst, TSecond, TThird>(first, second, third, lowerLimits, upperLimits, destination);
        }
    }

    // 結果を割り当てる前に、長さとパラメータをすべて検証する。
    internal static Vector<double> EvaluateInterval<TDistribution, TFamily, TFirst, TSecond, TThird>(
        ScalarSet<TFirst> first, ScalarSet<TSecond> second, ScalarSet<TThird> third,
        ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits,
        string firstName, string secondName = "", string thirdName = "")
        where TDistribution : struct, IContinuousDistribution
        where TFamily : IDistributionFamily<TDistribution, TFirst, TSecond, TThird>
        where TFirst : unmanaged, INumberBase<TFirst>
        where TSecond : unmanaged, INumberBase<TSecond>
        where TThird : unmanaged, INumberBase<TThird>
    {
        IntervalLogProbability.RequireLengths(lowerLimits, upperLimits);
        int length = lowerLimits.Length;
        RequireParameters(first, second, third, length, firstName, secondName, thirdName);
        if (IsShared(first, second, third))
        {
            return IntervalLogProbability.Evaluate(TFamily.Create(first.SharedValue, second.SharedValue, third.SharedValue),
                lowerLimits, upperLimits);
        }

        if (!ValidatePoints<TDistribution, TFamily, TFirst, TSecond, TThird>(first, second, third, length))
        {
            return Vector<double>.Uninitialized(0);
        }

        var result = Vector<double>.Uninitialized(length);
        FillIntervals<TDistribution, TFamily, TFirst, TSecond, TThird>(first, second, third, lowerLimits, upperLimits, result);
        return result;
    }

    internal static void RequireDestination(VectorSpan<double> destination, int length, string input)
    {
        if (destination.Length != length)
        {
            throw new ArgumentException($"The destination must have the same length as {input}.", nameof(destination));
        }
    }

    // 同じ要素型の入力は完全一致の別名（インプレース）だけを許し、要素型が異なる入力とは重なりをすべて拒否する。
    internal static void RequireElementwiseAlias<TValue>(ReadOnlyVectorSpan<TValue> input, VectorSpan<double> destination)
        where TValue : unmanaged, INumberBase<TValue>
    {
        var output = destination.AsMatrix().AsReadOnly();
        if (typeof(TValue) == typeof(double))
        {
            ref readonly double source = ref Unsafe.As<TValue, double>(ref Unsafe.AsRef(in input.Reference));
            if (StridedLayout.Overlaps(
                in source, input.Length, 1, input.Stride, 0,
                in output.Reference, output.Rows, output.Columns, output.RowStride, output.ColumnStride, out bool exact) && !exact)
            {
                throw new ArgumentException("The destination partially overlaps an input. Only an exact alias is allowed.", nameof(destination));
            }

            return;
        }

        if (StridedLayout.OverlapsAcrossTypes(
            in input.Reference, input.Length, 1, input.Stride, 0,
            in output.Reference, output.Rows, output.Columns, output.RowStride, output.ColumnStride))
        {
            throw new ArgumentException("The destination must not overlap the inputs.", nameof(destination));
        }
    }

    private static void Fill<TValue, TOperator>(ReadOnlyVectorSpan<TValue> x, VectorSpan<double> destination, TOperator op)
        where TValue : unmanaged, INumberBase<TValue>
        where TOperator : IPointOperator<TValue>
    {
        for (int i = 0; i < x.Length; i++)
        {
            destination[i] = op.Invoke(x[i]);
        }
    }

    private static bool IsShared<TFirst, TSecond, TThird>(ScalarSet<TFirst> first, ScalarSet<TSecond> second, ScalarSet<TThird> third)
        where TFirst : unmanaged, INumberBase<TFirst>
        where TSecond : unmanaged, INumberBase<TSecond>
        where TThird : unmanaged, INumberBase<TThird> =>
        first.IsShared && second.IsShared && third.IsShared;

    private static void FillPoints<TDistribution, TFamily, TValue, TFirst, TSecond, TThird>(LogProbability kind,
        ScalarSet<TFirst> first, ScalarSet<TSecond> second, ScalarSet<TThird> third, ReadOnlyVectorSpan<TValue> x, VectorSpan<double> destination)
        where TDistribution : IPointwiseDistribution<TValue>
        where TFamily : IDistributionFamily<TDistribution, TFirst, TSecond, TThird>
        where TValue : unmanaged, INumberBase<TValue>
        where TFirst : unmanaged, INumberBase<TFirst>
        where TSecond : unmanaged, INumberBase<TSecond>
        where TThird : unmanaged, INumberBase<TThird>
    {
        for (int i = 0; i < x.Length; i++)
        {
            destination[i] = TFamily.Create(first[i], second[i], third[i]).Evaluate(kind, x[i]);
        }
    }

    private static void FillIntervals<TDistribution, TFamily, TFirst, TSecond, TThird>(
        ScalarSet<TFirst> first, ScalarSet<TSecond> second, ScalarSet<TThird> third,
        ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)
        where TDistribution : struct, IContinuousDistribution
        where TFamily : IDistributionFamily<TDistribution, TFirst, TSecond, TThird>
        where TFirst : unmanaged, INumberBase<TFirst>
        where TSecond : unmanaged, INumberBase<TSecond>
        where TThird : unmanaged, INumberBase<TThird>
    {
        for (int i = 0; i < lowerLimits.Length; i++)
        {
            destination[i] = IntervalLogProbability.Value(TFamily.Create(first[i], second[i], third[i]), lowerLimits[i], upperLimits[i]);
        }
    }

    private static void RequireParameters<TFirst, TSecond, TThird>(ScalarSet<TFirst> first, ScalarSet<TSecond> second, ScalarSet<TThird> third,
        int length, string firstName, string secondName, string thirdName)
        where TFirst : unmanaged, INumberBase<TFirst>
        where TSecond : unmanaged, INumberBase<TSecond>
        where TThird : unmanaged, INumberBase<TThird>
    {
        RequireParameter(first, length, firstName);
        RequireParameter(second, length, secondName);
        RequireParameter(third, length, thirdName);
    }

    private static void RequireParameter<T>(ScalarSet<T> parameter, int length, string name)
        where T : unmanaged, INumberBase<T>
    {
        if (!parameter.IsShared && parameter.Values.Length != length)
        {
            throw new ArgumentException("The vector length must match the number of points.", name);
        }
    }

    private static void RequireParameterAlias<TFirst, TSecond, TThird>(ScalarSet<TFirst> first, ScalarSet<TSecond> second, ScalarSet<TThird> third,
        VectorSpan<double> destination)
        where TFirst : unmanaged, INumberBase<TFirst>
        where TSecond : unmanaged, INumberBase<TSecond>
        where TThird : unmanaged, INumberBase<TThird>
    {
        if (!first.IsShared)
        {
            RequireElementwiseAlias(first.Values, destination);
        }

        if (!second.IsShared)
        {
            RequireElementwiseAlias(second.Values, destination);
        }

        if (!third.IsShared)
        {
            RequireElementwiseAlias(third.Values, destination);
        }
    }

    // 点が 0 個のときは共通のパラメータだけを検証し、false を返す。
    private static bool ValidatePoints<TDistribution, TFamily, TFirst, TSecond, TThird>(
        ScalarSet<TFirst> first, ScalarSet<TSecond> second, ScalarSet<TThird> third, int length)
        where TFamily : IDistributionFamily<TDistribution, TFirst, TSecond, TThird>
        where TFirst : unmanaged, INumberBase<TFirst>
        where TSecond : unmanaged, INumberBase<TSecond>
        where TThird : unmanaged, INumberBase<TThird>
    {
        if (length == 0)
        {
            TFamily.ValidateShared(first.Shared, second.Shared, third.Shared);
            return false;
        }

        for (int i = 0; i < length; i++)
        {
            _ = TFamily.Create(first[i], second[i], third[i]);
        }

        return true;
    }
}

internal interface IPointOperator<TValue>
{
    double Invoke(TValue x);
}

internal interface IPointwiseDistribution<TValue>
    where TValue : unmanaged, INumberBase<TValue>
{
    double Evaluate(LogProbability kind, TValue x);

    void Evaluate(LogProbability kind, ReadOnlyVectorSpan<TValue> x, VectorSpan<double> destination);
}

internal interface IDistributionFamily<TDistribution, TFirst, TSecond, TThird>
    where TFirst : unmanaged, INumberBase<TFirst>
    where TSecond : unmanaged, INumberBase<TSecond>
    where TThird : unmanaged, INumberBase<TThird>
{
    static abstract TDistribution Create(TFirst first, TSecond second, TThird third);

    static abstract void ValidateShared(TFirst? first, TSecond? second, TThird? third);
}

internal readonly struct DensityOperator<TDistribution>(TDistribution distribution) : IPointOperator<double>
    where TDistribution : IContinuousDistribution
{
    public double Invoke(double x) => distribution.LogPdf(x);
}

internal readonly struct MassOperator<TDistribution>(TDistribution distribution) : IPointOperator<long>
    where TDistribution : IDiscreteDistribution
{
    public double Invoke(long x) => distribution.LogPmf(x);
}

internal readonly struct LowerTailOperator<TDistribution, TValue>(TDistribution distribution) : IPointOperator<TValue>
    where TDistribution : IUnivariateDistribution<TValue>
{
    public double Invoke(TValue x) => distribution.LogCdf(x);
}

internal readonly struct UpperTailOperator<TDistribution, TValue>(TDistribution distribution) : IPointOperator<TValue>
    where TDistribution : IUnivariateDistribution<TValue>
{
    public double Invoke(TValue x) => distribution.LogSf(x);
}
