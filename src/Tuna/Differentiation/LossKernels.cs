using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Tuna.Differentiation;

// The forward functions are shared by the XMath losses and the tape records so that both produce the same bits.
internal static class LossKernels<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    public static void ValidateLabels(ReadOnlySpan<int> labels, int classes, string parameterName)
    {
        foreach (int label in labels)
        {
            if ((uint)label >= (uint)classes)
            {
                throw new ArgumentOutOfRangeException(parameterName, label, "Each label must be at least 0 and less than the number of classes.");
            }
        }
    }

    // Returns Σₙ −L[labels[n], n] with L = ColumnLogSoftmax(z), leaving L in logSoftmax (Rows·Columns) and the per-column losses in losses (Columns).
    public static T SoftmaxCrossEntropy(LinearAlgebra.ReadOnlyMatrixSpan<T> z, ReadOnlySpan<int> labels, Span<T> logSoftmax, Span<T> losses)
    {
        int classes = z.Rows, samples = z.Columns;
        XMath.ColumnLogSoftmax(z, new LinearAlgebra.MatrixSpan<T>(logSoftmax, classes, samples));
        LabelLosses(logSoftmax, labels, classes, losses);
        return XMath.Sum(new LinearAlgebra.ReadOnlyVectorSpan<T>(losses));
    }

    // Returns Σₙ Σₖ −T[k, n]·L[k, n] (exact-zero targets contribute 0); targets holds the column-major target values and terms is Rows·Columns scratch.
    public static T SoftmaxCrossEntropy(LinearAlgebra.ReadOnlyMatrixSpan<T> z, ReadOnlySpan<T> targets, Span<T> logSoftmax, Span<T> terms, Span<T> losses)
    {
        int classes = z.Rows, samples = z.Columns;
        XMath.ColumnLogSoftmax(z, new LinearAlgebra.MatrixSpan<T>(logSoftmax, classes, samples));
        TargetTerms(targets, logSoftmax, terms);
        XMath.ColumnSums(new LinearAlgebra.ReadOnlyMatrixSpan<T>(terms, classes, samples), new LinearAlgebra.VectorSpan<T>(losses));
        return XMath.Sum(new LinearAlgebra.ReadOnlyVectorSpan<T>(losses));
    }

    // logits and targets hold rows × columns column-major values; a matrix sums each column into sums (columns) before the total.
    public static T LogisticCrossEntropy(ReadOnlySpan<T> logits, ReadOnlySpan<T> targets, int rows, int columns, bool matrix, Span<T> losses, Span<T> sums)
    {
        NegatedMagnitudes(logits, losses);
        var vector = new LinearAlgebra.VectorSpan<T>(losses);
        XMath.Softplus(vector.AsReadOnly(), vector);
        LogisticLosses(logits, targets, losses);
        if (!matrix)
        {
            return XMath.Sum(vector.AsReadOnly());
        }

        XMath.ColumnSums(new LinearAlgebra.ReadOnlyMatrixSpan<T>(losses, rows, columns), new LinearAlgebra.VectorSpan<T>(sums));
        return XMath.Sum(new LinearAlgebra.ReadOnlyVectorSpan<T>(sums));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void NegatedMagnitudes(ReadOnlySpan<T> x, Span<T> d)
    {
        int n = d.Length;
        x = x[..n];
        int i = 0;
        if (Vector.IsHardwareAccelerated && Vector<T>.IsSupported)
        {
            ref T px = ref MemoryMarshal.GetReference(x);
            ref T pd = ref MemoryMarshal.GetReference(d);
            var sign = new Vector<T>(T.NegativeZero);
            int last = n - Vector<T>.Count;
            for (; i <= last; i += Vector<T>.Count)
            {
                (Vector.LoadUnsafe(ref px, (nuint)i) | sign).StoreUnsafe(ref pd, (nuint)i);
            }
        }

        for (; i < n; i++)
        {
            d[i] = -T.Abs(x[i]);
        }
    }

    // Expects s = softplus(-|logits|) on entry and overwrites s with y*softplus(-logits) + (1 - y)*softplus(logits), zeroing exact-zero target terms.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LogisticLosses(ReadOnlySpan<T> logits, ReadOnlySpan<T> targets, Span<T> s)
    {
        int n = s.Length;
        logits = logits[..n];
        targets = targets[..n];
        int i = 0;
        if (Vector.IsHardwareAccelerated && Vector<T>.IsSupported)
        {
            ref T px = ref MemoryMarshal.GetReference(logits);
            ref T py = ref MemoryMarshal.GetReference(targets);
            ref T ps = ref MemoryMarshal.GetReference(s);
            int last = n - Vector<T>.Count;
            for (; i <= last; i += Vector<T>.Count)
            {
                var x = Vector.LoadUnsafe(ref px, (nuint)i);
                var softplus = Vector.LoadUnsafe(ref ps, (nuint)i);
                var y = Vector.LoadUnsafe(ref py, (nuint)i);
                var complement = Vector<T>.One - y;
                var nonnegative = Vector.GreaterThanOrEqual(x, Vector<T>.Zero);
                var positive = Vector.ConditionalSelect(nonnegative, x + softplus, softplus);
                var negative = Vector.ConditionalSelect(nonnegative, softplus, softplus - x);
                var first = Vector.ConditionalSelect(Vector.Equals(y, Vector<T>.Zero), Vector<T>.Zero, y * negative);
                var second = Vector.ConditionalSelect(Vector.Equals(complement, Vector<T>.Zero), Vector<T>.Zero, complement * positive);
                (first + second).StoreUnsafe(ref ps, (nuint)i);
            }
        }

        for (; i < n; i++)
        {
            T x = logits[i], softplus = s[i], y = targets[i], complement = T.One - y;
            bool nonnegative = x >= T.Zero;
            T positive = nonnegative ? x + softplus : softplus;
            T negative = nonnegative ? softplus : softplus - x;
            s[i] = (T.IsZero(y) ? T.Zero : y * negative) + (T.IsZero(complement) ? T.Zero : complement * positive);
        }
    }

    // Expects p = sigma(-|logits|) on entry and overwrites p with (1 - y)*sigma(logits) - y*sigma(-logits) to preserve accuracy in the tails.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LogisticDerivatives(ReadOnlySpan<T> logits, ReadOnlySpan<T> targets, Span<T> p)
    {
        int n = p.Length;
        logits = logits[..n];
        targets = targets[..n];
        int i = 0;
        if (Vector.IsHardwareAccelerated && Vector<T>.IsSupported)
        {
            ref T px = ref MemoryMarshal.GetReference(logits);
            ref T py = ref MemoryMarshal.GetReference(targets);
            ref T pp = ref MemoryMarshal.GetReference(p);
            int last = n - Vector<T>.Count;
            for (; i <= last; i += Vector<T>.Count)
            {
                var x = Vector.LoadUnsafe(ref px, (nuint)i);
                var logistic = Vector.LoadUnsafe(ref pp, (nuint)i);
                var y = Vector.LoadUnsafe(ref py, (nuint)i);
                var complement = Vector<T>.One - logistic;
                var nonnegative = Vector.GreaterThanOrEqual(x, Vector<T>.Zero);
                var positive = Vector.ConditionalSelect(nonnegative, complement, logistic);
                var negative = Vector.ConditionalSelect(nonnegative, logistic, complement);
                ((Vector<T>.One - y) * positive - y * negative).StoreUnsafe(ref pp, (nuint)i);
            }
        }

        for (; i < n; i++)
        {
            T x = logits[i], logistic = p[i], y = targets[i], complement = T.One - logistic;
            bool nonnegative = x >= T.Zero;
            T positive = nonnegative ? complement : logistic;
            T negative = nonnegative ? logistic : complement;
            p[i] = (T.One - y) * positive - y * negative;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TargetTerms(ReadOnlySpan<T> targets, ReadOnlySpan<T> logSoftmax, Span<T> terms)
    {
        int n = terms.Length;
        targets = targets[..n];
        logSoftmax = logSoftmax[..n];
        int i = 0;
        if (Vector.IsHardwareAccelerated && Vector<T>.IsSupported)
        {
            ref T pt = ref MemoryMarshal.GetReference(targets);
            ref T pl = ref MemoryMarshal.GetReference(logSoftmax);
            ref T pd = ref MemoryMarshal.GetReference(terms);
            int last = n - Vector<T>.Count;
            for (; i <= last; i += Vector<T>.Count)
            {
                var t = Vector.LoadUnsafe(ref pt, (nuint)i);
                var term = Vector<T>.Zero - t * Vector.LoadUnsafe(ref pl, (nuint)i);
                Vector.ConditionalSelect(Vector.Equals(t, Vector<T>.Zero), Vector<T>.Zero, term).StoreUnsafe(ref pd, (nuint)i);
            }
        }

        for (; i < n; i++)
        {
            T t = targets[i];
            terms[i] = T.IsZero(t) ? T.Zero : T.Zero - t * logSoftmax[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LabelLosses(ReadOnlySpan<T> logSoftmax, ReadOnlySpan<int> labels, int classes, Span<T> losses)
    {
        for (int n = 0; n < losses.Length; n++)
        {
            losses[n] = T.Zero - logSoftmax[labels[n] + n * classes];
        }
    }

    // Expects losses[n] = −L[labels[n], n]. Once P = exp(L) > 1/2 rounds toward 1, P − 1 loses the small gradient to cancellation,
    // so those entries take expm1(L) instead (columns repaired by the limit weights keep L = NaN and fall back to P − 1).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SubtractLabels(Span<T> weights, ReadOnlySpan<int> labels, ReadOnlySpan<T> losses, int classes)
    {
        T threshold = -XMath.Constants<T>.Ln2;
        for (int n = 0; n < labels.Length; n++)
        {
            int index = labels[n] + n * classes;
            T logP = T.Zero - losses[n];
            weights[index] = logP > threshold ? XMath.Expm1(logP) : weights[index] - T.One;
        }
    }

    // Overwrites P·s − T with Σ_{j≠i} T[j] + s·expm1(L) for entries with P > 1/2 and a nonzero target (s − T[i] is the sum of the other
    // targets), which keeps the relative accuracy that P·s − T loses once P rounds toward 1. Columns with a non-finite target sum keep P·s − T.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RefineDominantTargets(ReadOnlySpan<T> logSoftmax, LinearAlgebra.ReadOnlyMatrixSpan<T> targets, ReadOnlySpan<T> sums, Span<T> factor)
    {
        int classes = targets.Rows;
        T threshold = -XMath.Constants<T>.Ln2;
        for (int n = 0; n < targets.Columns; n++)
        {
            T s = sums[n];
            if (!T.IsFinite(s))
            {
                continue;
            }

            for (int i = 0; i < classes; i++)
            {
                int index = i + n * classes;
                T logP = logSoftmax[index];
                if (!(logP > threshold) || T.IsZero(targets[i, n]))
                {
                    continue;
                }

                T others = T.Zero;
                for (int j = 0; j < classes; j++)
                {
                    if (j != i)
                    {
                        others += targets[j, n];
                    }
                }

                T refined = others + s * XMath.Expm1(logP);
                if (T.IsFinite(refined))
                {
                    factor[index] = refined;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static bool ContainsNaN(ReadOnlySpan<T> x)
    {
        int n = x.Length;
        int i = 0;
        if (Vector.IsHardwareAccelerated && Vector<T>.IsSupported)
        {
            ref T px = ref MemoryMarshal.GetReference(x);
            var found = Vector<T>.Zero;
            int last = n - Vector<T>.Count;
            for (; i <= last; i += Vector<T>.Count)
            {
                var v = Vector.LoadUnsafe(ref px, (nuint)i);
                found |= ~Vector.Equals(v, v);
            }

            if (Vector.AsVectorByte(found) != Vector<byte>.Zero)
            {
                return true;
            }
        }

        for (; i < n; i++)
        {
            if (T.IsNaN(x[i]))
            {
                return true;
            }
        }

        return false;
    }
}
