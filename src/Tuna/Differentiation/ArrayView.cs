namespace Tuna.Differentiation;

// Contiguous submatrix view into a column-major slot (vectors are 1-column).
// RowStart/ColumnStart/RowCount/ColumnCount are in storage coordinates; Transposed swaps logical rows/columns.
// Broadcast repeats a vector slice along ColumnCount columns (stride 0) when count > 1 (or rows when Transposed).
internal readonly struct ArrayView(int slot, int rowStart, int columnStart, int rowCount, int columnCount, bool transposed, bool broadcast = false)
{
    public readonly int Slot = slot;
    public readonly int RowStart = rowStart;
    public readonly int ColumnStart = columnStart;
    public readonly int RowCount = rowCount;
    public readonly int ColumnCount = columnCount;
    public readonly bool Transposed = transposed;
    public readonly bool Broadcast = broadcast;

    public int Rows => Transposed ? ColumnCount : RowCount;

    public int Columns => Transposed ? RowCount : ColumnCount;

    public int Length => RowCount * ColumnCount;

    public int StorageLength => Broadcast ? RowCount : RowCount * ColumnCount;

    public static ArrayView Whole(int slot, int rows, int columns) => new(slot, 0, 0, rows, columns, false);

    public ArrayView Transpose() => new(Slot, RowStart, ColumnStart, RowCount, ColumnCount, !Transposed, Broadcast);

    public ArrayView Slice(Range rows, Range columns)
    {
        var (row, rowCount) = rows.GetOffsetAndLength(Rows);
        var (column, columnCount) = columns.GetOffsetAndLength(Columns);
        if (Broadcast)
        {
            // Storage rows index vector elements and storage columns hold the repeat count.
            return Transposed
                ? Repeat(RowStart + column, columnCount, rowCount, true)
                : Repeat(RowStart + row, rowCount, columnCount, false);
        }

        return Transposed
            ? new(Slot, RowStart + column, ColumnStart + row, columnCount, rowCount, true)
            : new(Slot, RowStart + row, ColumnStart + column, rowCount, columnCount, false);
    }

    public ArrayView Slice(Range range)
    {
        var (start, length) = range.GetOffsetAndLength(RowCount);
        return new(Slot, RowStart + start, ColumnStart, length, 1, false);
    }

    public ArrayView Repeat(int count, bool asRows) => Repeat(RowStart, RowCount, count, asRows);

    // Vector views of a logical row, column, or main diagonal, valid when the elements are consecutive in storage
    // (storageRows is the row count of the slot). A line through a one-row slot extends past the stored rows and is addressed
    // by its offset alone; empty lines are always valid because empty views are clamped to offset 0.
    public bool TryRow(int row, int storageRows, out ArrayView line)
    {
        if (Broadcast)
        {
            // Every logical row of a row-broadcast view is the source vector.
            line = Line(RowStart, ColumnStart, RowCount);
            return Transposed;
        }

        line = Transposed ? Line(RowStart, ColumnStart + row, RowCount) : Line(RowStart + row, ColumnStart, ColumnCount);
        return Transposed || line.RowCount <= 1 || storageRows == 1;
    }

    public bool TryColumn(int column, int storageRows, out ArrayView line)
    {
        if (Broadcast)
        {
            line = Line(RowStart, ColumnStart, RowCount);
            return !Transposed;
        }

        line = Transposed ? Line(RowStart + column, ColumnStart, ColumnCount) : Line(RowStart, ColumnStart + column, RowCount);
        return !Transposed || line.RowCount <= 1 || storageRows == 1;
    }

    public bool TryDiagonal(out ArrayView line)
    {
        // Element (k, k) of a broadcast view is element k of the source vector in either orientation.
        line = Line(RowStart, ColumnStart, Math.Min(Rows, Columns));
        return Broadcast || line.RowCount <= 1;
    }

    public ArrayView Element(int row, int column)
    {
        ArrayView element = Slice(row..(row + 1), column..(column + 1));
        return Line(element.RowStart, element.ColumnStart, 1);
    }

    private ArrayView Line(int rowStart, int columnStart, int length) => new(Slot, rowStart, columnStart, length, 1, false);

    private ArrayView Repeat(int start, int length, int count, bool asRows) => new(Slot, start, ColumnStart, length, count, asRows, count > 1);
}

// Enum ordering is relied upon by range-based dispatch in ArrayStore:
// unary, activations, binary, array-scalar, reductions, softmax, losses, linear algebra.
// Column and row reductions alternate so parity selects the axis.
internal enum ArrayOperation : byte
{
    MatrixMultiply,
    MatrixVectorMultiply,
    Outer,
    Cross,
    Wedge,
    Sum,
    Dot,
    Trace,

    Negate,
    Exp,
    Log,
    Sqrt,
    Square,
    Abs,
    Expm1,
    Log1p,
    Sin,
    Cos,
    Tan,
    Atan,
    Tanh,
    Logistic,
    LogLogistic,
    Logit,
    Softplus,
    Log1mExp,
    Reciprocal,

    Relu,
    LeakyRelu,
    Elu,
    Selu,
    Gelu,
    GeluTanh,
    Silu,

    Add,
    Subtract,
    Hadamard,
    Divide,
    Min,
    Max,
    Pow,
    Hypot,
    Atan2,
    LogAddExp,
    LogSubExp,

    AddScalar,
    SubtractScalar,
    MultiplyScalar,
    DivideScalar,
    MinScalar,
    MaxScalar,
    PowScalar,
    HypotScalar,
    Atan2Scalar,
    ScalarAtan2,
    LogAddExpScalar,
    LogSubExpScalar,
    ScalarSubtract,

    SumOfSquares,
    Mean,
    Norm,
    Norm1,
    Variance,
    StandardDeviation,
    LogSumExp,

    ColumnSums,
    RowSums,
    ColumnSumsOfSquares,
    RowSumsOfSquares,
    ColumnMeans,
    RowMeans,
    ColumnLogSumExp,
    RowLogSumExp,
    ColumnNorms,
    RowNorms,
    ColumnVariances,
    RowVariances,
    ColumnStandardDeviations,
    RowStandardDeviations,

    ColumnSoftmax,
    RowSoftmax,
    ColumnLogSoftmax,
    RowLogSoftmax,

    // Loss records store a scratch-slot index in ScalarInput (P - onehot for labels, log-softmax L for targets, -1 for logistic).
    SoftmaxCrossEntropyLabels,
    SoftmaxCrossEntropyTargets,
    LogisticCrossEntropy,

    // Linear algebra records (double only) store a DecompositionPool index in ScalarInput (-1 for triangular solves).
    // Multi-output decompositions store the primary slot in Output and auxiliary slots in DecompositionInfo.Second/Third.
    LuSolveVector,
    LuSolveMatrix,
    LuSolveTransposedVector,
    LuSolveTransposedMatrix,
    LuLogAbsDeterminant,
    SolveLowerTriangularVector,
    SolveLowerTriangularMatrix,
    SolveUpperTriangularVector,
    SolveUpperTriangularMatrix,
    Cholesky,
    CholeskyLogDeterminant,
    CholeskySolveVector,
    CholeskySolveMatrix,
    CholeskyInverseQuadraticForm,
    Qr,
    SymmetricEigen,
    SingularValueDecomposition,
    SvdSolve,
    SvdPseudoInverse,

    // ScalarInput is the index of the user operation in ArrayStore.
    UserOperation,

    // ScalarInput holds the slot containing the copied indices.
    Embedding,
    Gather,

    PointwiseSum,
    PointwiseVector,
}

internal static class ArrayOperations
{
    public static bool ReducesColumns(ArrayOperation operation) => operation is ArrayOperation.ColumnSums or ArrayOperation.ColumnSumsOfSquares
        or ArrayOperation.ColumnMeans or ArrayOperation.ColumnLogSumExp or ArrayOperation.ColumnNorms or ArrayOperation.ColumnVariances
        or ArrayOperation.ColumnStandardDeviations;
}

// Position is the scalar nodeCount when recorded; backward processes this record before scalar node Position - 1.
// Scalar holds the unrounded parameter (e.g. a scalar operand, activation parameter, retained SVD rank, stored Euclidean norm, or
// degrees-of-freedom correction). ScalarInput holds either
// a scalar node index (-1 if constant), a cached forward slot (losses) or a decomposition or user-operation index.
internal struct ArrayRecord
{
    public ArrayOperation Operation;
    public bool Single;
    public int Position;
    public int Output;
    public int ScalarInput;
    public double Scalar;
    public ArrayView Left;
    public ArrayView Right;
}

internal readonly struct ArrayLeaf(bool single, int slot, bool transposed, int columnsPerMatrix)
{
    public readonly bool Single = single;
    public readonly int Slot = slot;
    public readonly bool Transposed = transposed;
    public readonly int ColumnsPerMatrix = columnsPerMatrix;
}
