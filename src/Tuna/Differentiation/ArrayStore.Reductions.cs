using System.Numerics;
using Tuna.LinearAlgebra;

namespace Tuna.Differentiation;

internal sealed partial class ArrayStore<T>
{
    private void ReductionBackward(in ArrayRecord record, double[] adjoints)
    {
        ArrayOperation operation = record.Operation;
        ArrayView x = record.Left;
        if (operation <= ArrayOperation.LogSumExp)
        {
            VectorReductionBackward(record, adjoints[record.Output]);
            return;
        }

        int output = record.Output;
        if (!Touched(output) || !RequiresGradient(x.Slot))
        {
            return;
        }

        if (operation >= ArrayOperation.ColumnSoftmax)
        {
            SoftmaxBackward(operation, x, output);
            return;
        }

        bool columns = ArrayOperations.ReducesColumns(operation);
        ReadOnlySpan<T> d = gradients[output].AsSpan(0, columns ? x.Columns : x.Rows);
        switch (operation)
        {
            case ArrayOperation.ColumnSums:
            case ArrayOperation.RowSums:
                AddRepeated(x, d, columns);
                break;
            case ArrayOperation.ColumnSumsOfSquares:
            case ArrayOperation.RowSumsOfSquares:
                {
                    Span<T> twice = Scratch(ReducedValues, d.Length);
                    for (int i = 0; i < d.Length; i++)
                    {
                        twice[i] = d[i] + d[i];
                    }

                    AddHadamard(x, MatrixView(x), Repeat(twice, columns, x.Rows, x.Columns));
                    break;
                }

            case ArrayOperation.ColumnMeans:
            case ArrayOperation.RowMeans:
                {
                    Span<T> shares = Scratch(ReducedValues, d.Length);
                    int count = columns ? x.Rows : x.Columns;
                    for (int i = 0; i < d.Length; i++)
                    {
                        shares[i] = Share(d[i], count);
                    }

                    AddRepeated(x, shares, columns);
                    break;
                }

            case ArrayOperation.ColumnLogSumExp:
            case ArrayOperation.RowLogSumExp:
                {
                    var weights = new MatrixSpan<T>(Scratch(LeftDerivative, x.Length), x.Rows, x.Columns);
                    SoftmaxWeights(MatrixView(x), weights, columns);
                    AddHadamard(x, weights.AsReadOnly(), Repeat(d, columns, x.Rows, x.Columns));
                    break;
                }

            case ArrayOperation.ColumnNorms:
            case ArrayOperation.RowNorms:
                {
                    var weights = new MatrixSpan<T>(Scratch(Contribution, x.Length), x.Rows, x.Columns);
                    NormGradients(MatrixView(x), Values(output).Slice(0, d.Length), weights, columns);
                    XMath.Hadamard(weights.AsReadOnly(), Repeat(d, columns, x.Rows, x.Columns), weights);
                    AddGradient(x, Scratch(Contribution, x.Length), negate: false);
                    break;
                }

            default:
                DispersionsBackward(operation, x, d, (int)record.Scalar, columns);
                break;
        }
    }

    private void VectorReductionBackward(in ArrayRecord record, double adjoint)
    {
        T g = FromDouble(adjoint);
        ArrayView x = record.Left;
        if (T.IsZero(g) || !RequiresGradient(x.Slot))
        {
            return;
        }

        int n = x.Length;
        switch (record.Operation)
        {
            case ArrayOperation.SumOfSquares:
                AddScaledValues(x, g + g);
                break;
            case ArrayOperation.Mean:
                AddUniform(x, Share(g, n));
                break;
            case ArrayOperation.Norm:
                {
                    Span<T> weights = Scratch(Contribution, n);
                    NormGradient(VectorView(x), FromDouble(record.Scalar), new VectorSpan<T>(weights));
                    AddScaled(x, g, weights);
                    break;
                }

            case ArrayOperation.Norm1:
                {
                    Span<T> weights = Scratch(Contribution, n);
                    ElementwiseKernels<T>.Map<AbsDerivative<T>>(Values(x.Slot).Slice(Offset(x), n), weights);
                    AddScaled(x, g, weights);
                    break;
                }

            case ArrayOperation.Variance:
            case ArrayOperation.StandardDeviation:
                {
                    bool variance = record.Operation == ArrayOperation.Variance;
                    Span<T> weights = Scratch(LeftDerivative, n);
                    int exponent = Deviations(VectorView(x), new VectorSpan<T>(weights));
                    if (!variance)
                    {
                        var deviations = new ReadOnlyVectorSpan<T>(weights);
                        weights = Scratch(Contribution, n);
                        NormGradient(deviations, XMath.Norm(deviations), new VectorSpan<T>(weights));
                    }

                    AddScaled(x, DispersionFactor(new VectorSpan<T>(weights), g, n, (int)record.Scalar, exponent, variance), weights);
                    break;
                }

            default:
                {
                    Span<T> weights = Scratch(LeftDerivative, n);
                    SoftmaxWeights(MatrixView(x), new MatrixSpan<T>(weights, n, 1), columns: true);
                    AddScaled(x, g, weights);
                    break;
                }
        }
    }

    // Variance: 2g(x - mean) / (n - c). Standard deviation: g(x - mean) / (‖x - mean‖₂·√(n - c)), whose deviation projection is
    // omitted because the corrected deviations sum to zero up to rounding. Both are NaN when n <= c, matching the forward value.
    private void DispersionsBackward(ArrayOperation operation, in ArrayView x, ReadOnlySpan<T> d, int correction, bool columns)
    {
        int count = columns ? x.Rows : x.Columns;
        bool variance = operation is ArrayOperation.ColumnVariances or ArrayOperation.RowVariances;
        ReadOnlyMatrixSpan<T> values = MatrixView(x);
        var deviations = new MatrixSpan<T>(Scratch(variance ? Contribution : LeftDerivative, x.Length), x.Rows, x.Columns);
        Span<T> reduced = Scratch(ReducedValues, d.Length);
        for (int i = 0; i < d.Length; i++)
        {
            VectorSpan<T> slice = columns ? deviations.Column(i) : deviations.Row(i);
            int exponent = Deviations(columns ? values.Column(i) : values.Row(i), slice);
            if (variance)
            {
                reduced[i] = DispersionFactor(slice, d[i], count, correction, exponent, variance: true);
            }
        }

        MatrixSpan<T> weights = deviations;
        if (!variance)
        {
            weights = new MatrixSpan<T>(Scratch(Contribution, x.Length), x.Rows, x.Columns);
            if (columns)
            {
                XMath.ColumnNorms(deviations.AsReadOnly(), new VectorSpan<T>(reduced));
            }
            else
            {
                XMath.RowNorms(deviations.AsReadOnly(), new VectorSpan<T>(reduced));
            }

            NormGradients(deviations.AsReadOnly(), reduced, weights, columns);
            for (int i = 0; i < d.Length; i++)
            {
                reduced[i] = DispersionFactor(columns ? weights.Column(i) : weights.Row(i), d[i], count, correction, 0, variance: false);
            }
        }

        XMath.Hadamard(weights.AsReadOnly(), Repeat(reduced, columns, x.Rows, x.Columns), weights);
        AddGradient(x, Scratch(Contribution, x.Length), negate: false);
    }

    // Writes (x - mean(x))·2^-exponent and returns the exponent. When twice the largest magnitude overflows, the elements are halved
    // (exponent 1) so that no deviation overflows while normal elements keep full precision. When the largest magnitude is below
    // 2^(minimum normal exponent + p + ⌊log₂n⌋ + 1), so that a deviation or the mean correction could round in the subnormal range,
    // the elements are scaled exactly so that it lies in [1, 2). Subtracting the mean of the computed deviations removes the rounding
    // error of the mean (corrected two-pass), and identical finite elements give exact zeros.
    private static int Deviations(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)
    {
        int n = x.Length;
        if (n == 0)
        {
            return 0;
        }

        T first = x[0], largest = T.Zero;
        bool constant = true;
        for (int i = 0; i < n; i++)
        {
            largest = T.Max(largest, T.Abs(x[i]));
            constant &= x[i] == first;
        }

        if (constant && T.IsFinite(first))
        {
            destination.Fill(T.Zero);
            return 0;
        }

        int exponent = !T.IsFinite(largest) ? 0
            : !T.IsFinite(largest + largest) ? 1
            : T.ILogB(largest) < SmallestUnscaledExponent + 32 - BitOperations.LeadingZeroCount((uint)n) ? T.ILogB(largest)
            : 0;
        T factor = T.ScaleB(T.One, -exponent);
        if (exponent == 0)
        {
            x.CopyTo(destination);
        }
        else if (T.IsFinite(factor))
        {
            XMath.Multiply(x, factor, destination);
        }
        else
        {
            // 2^-exponent for a subnormal largest magnitude overflows, so it is applied as two exact enlargements.
            XMath.Multiply(x, T.ScaleB(T.One, -exponent / 2), destination);
            XMath.Multiply(destination.AsReadOnly(), T.ScaleB(T.One, -exponent + exponent / 2), destination);
        }

        ReadOnlyVectorSpan<T> deviations = destination.AsReadOnly();
        XMath.Subtract(deviations, XMath.Mean(deviations), destination);
        XMath.Subtract(deviations, XMath.Mean(deviations), destination);
        return exponent;
    }

    // Minimum normal exponent + p (double: -969, float: -102), from the exponent of the smallest subnormal (double: -1074, float: -149).
    private static readonly int SmallestUnscaledExponent = T.ILogB(T.Epsilon) + 2 * (1 - T.ILogB(T.BitIncrement(T.One) - T.One)) - 1;

    // Returns the factor to multiply the weights by: 2g / (n - c) for the variance (the weights are deviations·2^-exponent) and
    // g / √(n - c) for the standard deviation, divided in double before rounding to T; NaN when n <= c, matching the forward value.
    // When g / divisor is not a normal number, twice it overflows, or the deviations are scaled, the weights are scaled in place
    // instead and the factor is 1.
    private static T DispersionFactor(VectorSpan<T> weights, T g, int count, int correction, int exponent, bool variance)
    {
        if (count <= correction)
        {
            return T.NaN;
        }

        double degrees = count - correction, divisor = variance ? degrees : Math.Sqrt(degrees);
        T share = FromDouble(double.CreateTruncating(g) / divisor);
        T factor = variance ? share + share : share;
        if (!T.IsFinite(g) || T.IsZero(g) || (T.IsNormal(share) && T.IsFinite(factor) && (!variance || exponent == 0)))
        {
            return factor;
        }

        ScaleWeights(weights, g, divisor, variance ? exponent + 1 : 0);
        return T.One;
    }

    // weights[i]·(g / divisor)·2^exponent. g is normalized to [1, 2) before the division so that the quotient keeps full precision, and
    // all exponents are applied with one ScaleB per element, so only the final result can overflow or round into the subnormal range.
    // A product that overflows before the scaling is recomputed from weights[i]/4, which is exact because such a finite weight exceeds
    // half the largest finite value (non-finite weights stay non-finite).
    private static void ScaleWeights(VectorSpan<T> weights, T g, double divisor, int exponent)
    {
        int shift = T.ILogB(g);
        T normalized = FromDouble(double.CreateTruncating(T.ScaleB(g, -shift)) / divisor);
        shift += exponent;
        for (int i = 0; i < weights.Length; i++)
        {
            T product = normalized * weights[i];
            weights[i] = T.IsFinite(product) ? T.ScaleB(product, shift) : T.ScaleB(normalized * T.ScaleB(weights[i], -2), shift + 2);
        }
    }

    private static void NormGradients(ReadOnlyMatrixSpan<T> x, ReadOnlySpan<T> norms, MatrixSpan<T> weights, bool columns)
    {
        XMath.Divide(x, Repeat(norms, columns, x.Rows, x.Columns), weights);
        for (int i = 0; i < norms.Length; i++)
        {
            if (!T.IsNormal(norms[i]))
            {
                NormGradient(columns ? x.Column(i) : x.Row(i), norms[i], columns ? weights.Column(i) : weights.Row(i));
            }
        }
    }

    // Follows the Hypot derivative: 0 at the origin, the sign of a single infinite element, and NaN for several infinities or any NaN.
    // A norm that overflowed or became subnormal is recomputed after scaling by the largest magnitude so each quotient stays exact to rounding.
    private static void NormGradient(ReadOnlyVectorSpan<T> x, T norm, VectorSpan<T> destination)
    {
        if (T.IsNormal(norm))
        {
            XMath.Divide(x, norm, destination);
            return;
        }

        if (T.IsNaN(norm) || T.IsZero(norm))
        {
            destination.Fill(T.IsNaN(norm) ? T.NaN : T.Zero);
            return;
        }

        int infinities = 0;
        T largest = T.Zero;
        for (int i = 0; i < x.Length; i++)
        {
            T magnitude = T.Abs(x[i]);
            infinities += T.IsInfinity(magnitude) ? 1 : 0;
            largest = T.Max(largest, magnitude);
        }

        if (infinities > 0)
        {
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = infinities > 1 ? T.NaN : T.IsInfinity(x[i]) ? T.CopySign(T.One, x[i]) : T.Zero;
            }

            return;
        }

        int exponent = T.ILogB(largest);
        T sum = T.Zero;
        for (int i = 0; i < x.Length; i++)
        {
            T scaled = T.ScaleB(x[i], -exponent);
            sum += scaled * scaled;
        }

        T scaledNorm = T.Sqrt(sum);
        for (int i = 0; i < x.Length; i++)
        {
            destination[i] = T.ScaleB(x[i], -exponent) / scaledNorm;
        }
    }

    private void AddUniform(in ArrayView target, T value)
    {
        if (IsContiguous(target))
        {
            Span<T> destination = BeginGradient(target, out bool overwrite).Slice(Offset(target), target.Length);
            if (overwrite)
            {
                destination.Fill(value);
            }
            else
            {
                XMath.Add(new ReadOnlyVectorSpan<T>(destination), value, new VectorSpan<T>(destination));
            }

            return;
        }

        Span<T> contribution = Scratch(Contribution, target.Length);
        contribution.Fill(value);
        AddGradient(target, contribution, negate: false);
    }

    private void AddScaledValues(in ArrayView target, T scale)
    {
        if (IsContiguous(target))
        {
            int offset = Offset(target);
            Span<T> destination = BeginGradient(target, out bool overwrite).Slice(offset, target.Length);
            ElementwiseKernels<T>.AddScaled(Values(target.Slot).Slice(offset, target.Length), scale, destination, overwrite);
            return;
        }

        Span<T> contribution = Scratch(Contribution, target.Length);
        XMath.Multiply(MatrixView(target), scale, new MatrixSpan<T>(contribution, target.Rows, target.Columns));
        AddGradient(target, contribution, negate: false);
    }

    private void SoftmaxBackward(ArrayOperation operation, in ArrayView x, int output)
    {
        int rowCount = x.Rows, columnCount = x.Columns, n = x.Length;
        bool columns = operation is ArrayOperation.ColumnSoftmax or ArrayOperation.ColumnLogSoftmax;
        var y = new ReadOnlyMatrixSpan<T>(Values(output).Slice(0, n), rowCount, columnCount);
        var dy = new ReadOnlyMatrixSpan<T>(gradients[output].AsSpan(0, n), rowCount, columnCount);
        Span<T> sums = Scratch(ReducedValues, columns ? columnCount : rowCount);
        Span<T> scratch = Scratch(Contribution, n);
        var contribution = new MatrixSpan<T>(scratch, rowCount, columnCount);
        ReadOnlyMatrixSpan<T> repeated = Repeat(sums, columns, rowCount, columnCount);
        if (operation is ArrayOperation.ColumnSoftmax or ArrayOperation.RowSoftmax)
        {
            XMath.Hadamard(y, dy, contribution);
            Sums(contribution.AsReadOnly(), sums, columns);
            XMath.Subtract(dy, repeated, contribution);
            AddHadamard(x, y, contribution.AsReadOnly());
            return;
        }

        Sums(dy, sums, columns);
        XMath.Exp(y, contribution);
        XMath.Hadamard(contribution.AsReadOnly(), repeated, contribution);
        XMath.Subtract(dy, contribution.AsReadOnly(), contribution);
        AddGradient(x, scratch, negate: false);
    }

    // Non-finite slice maxima or NaN entries make every output weight in that slice NaN, so checking index 0 suffices.
    private static void SoftmaxWeights(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> weights, bool columns)
    {
        if (columns)
        {
            XMath.ColumnSoftmax(x, weights);
            for (int j = 0; x.Rows > 0 && j < x.Columns; j++)
            {
                if (T.IsNaN(weights[0, j]))
                {
                    LimitWeights(x.Column(j), weights.Column(j));
                }
            }
        }
        else
        {
            XMath.RowSoftmax(x, weights);
            for (int i = 0; x.Columns > 0 && i < x.Rows; i++)
            {
                if (T.IsNaN(weights[i, 0]))
                {
                    LimitWeights(x.Row(i), weights.Row(i));
                }
            }
        }
    }

    private static void LimitWeights(ReadOnlyVectorSpan<T> x, VectorSpan<T> weights)
    {
        int infinities = 0;
        for (int i = 0; i < x.Length; i++)
        {
            T value = x[i];
            if (T.IsNaN(value))
            {
                weights.Fill(T.NaN);
                return;
            }

            if (T.IsPositiveInfinity(value))
            {
                infinities++;
            }
        }

        T share = FromDouble(1.0 / (infinities > 0 ? infinities : x.Length));
        for (int i = 0; i < x.Length; i++)
        {
            weights[i] = infinities == 0 || T.IsPositiveInfinity(x[i]) ? share : T.Zero;
        }
    }

    // Divides in double before rounding to T so large n values that are not exact in float incur only a single rounding.
    private static T Share(T g, int n) => FromDouble(double.CreateTruncating(g) / n);

    private static void Sums(ReadOnlyMatrixSpan<T> x, Span<T> destination, bool columns)
    {
        if (columns)
        {
            XMath.ColumnSums(x, new VectorSpan<T>(destination));
        }
        else
        {
            XMath.RowSums(x, new VectorSpan<T>(destination));
        }
    }

    private static ReadOnlyMatrixSpan<T> Repeat(ReadOnlySpan<T> v, bool columns, int rows, int columnCount)
        => columns ? new ReadOnlyVectorSpan<T>(v).BroadcastRows(rows) : new ReadOnlyVectorSpan<T>(v).Broadcast(columnCount);

    private void AddRepeated(in ArrayView target, ReadOnlySpan<T> v, bool columns)
    {
        ReadOnlyMatrixSpan<T> repeated = Repeat(v, columns, target.Rows, target.Columns);
        Span<T> gradient = BeginGradient(target, out bool overwrite);
        if (target.Broadcast)
        {
            Span<T> contribution = Scratch(Contribution, target.Length);
            repeated.CopyTo(new MatrixSpan<T>(contribution, target.Rows, target.Columns));
            AddReduced(target, gradient, contribution, overwrite, negate: false);
            return;
        }

        MatrixSpan<T> view = WritableMatrixOf(gradient, target);
        if (overwrite)
        {
            repeated.CopyTo(view);
        }
        else
        {
            XMath.Add(view.AsReadOnly(), repeated, view);
        }
    }

    // right may alias the Contribution scratch buffer (overwritten in place by XMath.Hadamard).
    private void AddHadamard(in ArrayView target, ReadOnlyMatrixSpan<T> left, ReadOnlyMatrixSpan<T> right)
    {
        Span<T> gradient = BeginGradient(target, out bool overwrite);
        if (overwrite && !target.Broadcast)
        {
            XMath.Hadamard(left, right, WritableMatrixOf(gradient, target));
            return;
        }

        Span<T> contribution = Scratch(Contribution, target.Length);
        var product = new MatrixSpan<T>(contribution, target.Rows, target.Columns);
        XMath.Hadamard(left, right, product);
        if (target.Broadcast)
        {
            AddReduced(target, gradient, contribution, overwrite, negate: false);
            return;
        }

        MatrixSpan<T> view = WritableMatrixOf(gradient, target);
        XMath.Add(view.AsReadOnly(), product.AsReadOnly(), view);
    }
}
