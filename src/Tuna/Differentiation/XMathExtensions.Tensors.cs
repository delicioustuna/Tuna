using System.Numerics;
using Tuna.LinearAlgebra;

namespace Tuna.Differentiation;

public static partial class XMathExtensions
{
    // ブロードキャスト随伴の一時テンソル上限（float で 16 MiB、double で 32 MiB）。これを超えるバッチはチャンク分割で集約する。
    internal const int MaxBroadcastScratchElements = 1 << 22;

    extension(XMath)
    {
        /// <summary>
        /// Records the batched product of the matrices at matching indices.
        /// <para>インデックスが一致する行列ごとの積を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The element type, either float or double. / 要素型。float または double。</typeparam>
        /// <param name="a">The left operand. / 左辺のテンソル。</param>
        /// <param name="b">The right operand. / 右辺のテンソル。</param>
        /// <returns>The differentiable batch of products. / 行列積のバッチを表す微分可能なノード。</returns>
        /// <remarks>
        /// <para>The forward pass uses the tensor overload of <see cref="XMath.Multiply{T}(ReadOnlyTensorSpan{T}, ReadOnlyTensorSpan{T})"/>. Backpropagation sums the contributions to a broadcast operand over the matrix axis.</para>
        /// <para>順伝播ではテンソルを受け取る <see cref="XMath.Multiply{T}(ReadOnlyTensorSpan{T}, ReadOnlyTensorSpan{T})"/> を使用します。逆伝播ではブロードキャストされた入力への寄与を行列軸に沿って合計します。</para>
        /// </remarks>
        /// <exception cref="ArgumentException">The inner dimensions or matrix counts do not match. / 積の内側の次元または行列数が一致しない場合。</exception>
        /// <exception cref="OverflowException">The output element count or flattened column count exceeds <see cref="int.MaxValue"/>. / 出力の要素数またはフラットな列数が <see cref="int.MaxValue"/> を超える場合。</exception>
        /// <exception cref="InvalidOperationException">An input is invalid for the tape or recording requires a reset. / 入力がテープで無効、または記録にリセットが必要な場合。</exception>
        public static TensorNode<T> Multiply<T>(TensorNode<T> a, TensorNode<T> b)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            _ = Owner(a.Storage.Tape, a.Storage.Generation, b.Storage.Tape, b.Storage.Generation);
            if (a.Columns != b.Rows || a.MatrixCount != b.MatrixCount)
            {
                throw new ArgumentException("The inner dimensions and matrix counts must match.", nameof(b));
            }

            var output = TensorView.Whole(a.Rows, b.Columns, a.MatrixCount);
            var node = MatrixNode<T>.Record(new BatchProduct<T>(a.View, b.View, output), [a.Storage, b.Storage],
                output.Rows, output.FlatColumns);
            return new(node, output);
        }

        /// <summary>
        /// Records the sum over the matrix index axis of a tensor.
        /// <para>テンソルの行列インデックス軸に沿う総和を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The element type, either float or double. / 要素型。float または double。</typeparam>
        /// <param name="x">The input tensor node. / 入力のテンソルノード。</param>
        /// <returns>The matrix of sums, or a zero matrix for an empty batch. / 総和の行列。バッチが空の場合はゼロ行列。</returns>
        /// <exception cref="InvalidOperationException">The node is invalid or recording requires a reset. / ノードが無効、または記録にリセットが必要な場合。</exception>
        public static MatrixNode<T> SumMatrices<T>(TensorNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => MatrixNode<T>.Record(new BatchSum<T>(x.View), [x.Storage], x.Rows, x.Columns);

        /// <summary>
        /// Records the elementwise sum <c>x + y</c>.
        /// <para>要素ごとの和 <c>x + y</c> を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The element type, either float or double. / 要素型。float または double。</typeparam>
        /// <param name="x">The left operand. / 左辺のテンソル。</param>
        /// <param name="y">The right operand. / 右辺のテンソル。</param>
        /// <returns>A tensor node holding <c>x + y</c>. / <c>x + y</c> を格納したテンソルノード。</returns>
        /// <remarks>
        /// <para>Values and local derivatives match the matrix-node overload of <c>XMath.Add</c>. Inputs that are not consecutive column-major matrices (transposes, partial slices, and broadcast views) are first copied into tape storage.</para>
        /// <para>値と局所微分は、行列ノードを受け取る <c>XMath.Add</c> と同じです。列優先の行列が連続して並んでいない入力（転置、部分的なスライス、ブロードキャストビュー）は、先にテープの領域へコピーします。</para>
        /// </remarks>
        /// <exception cref="ArgumentException">The shapes of <paramref name="x"/> and <paramref name="y"/> differ. / 形状が一致しない場合。</exception>
        /// <exception cref="OverflowException">The flattened column count <c>Columns * MatrixCount</c> or the element count exceeds <see cref="int.MaxValue"/>. / フラットな列数 <c>Columns * MatrixCount</c> または要素数が <see cref="int.MaxValue"/> を超える場合。</exception>
        /// <exception cref="InvalidOperationException">A node is uninitialized or stale, the nodes belong to different tapes, or recording requires a reset. / ノードが未初期化または古い世代の場合、異なるテープに属する場合、または記録にリセットが必要な場合。</exception>
        public static TensorNode<T> Add<T>(TensorNode<T> x, TensorNode<T> y) where T : unmanaged, IFloatingPointIeee754<T>
            => TensorBinary(x, y, ArrayOperation.Add);

        /// <summary>
        /// Records the elementwise difference <c>x - y</c>.
        /// <para>要素ごとの差 <c>x - y</c> を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The element type, either float or double. / 要素型。float または double。</typeparam>
        /// <param name="x">The left operand. / 左辺のテンソル。</param>
        /// <param name="y">The right operand. / 右辺のテンソル。</param>
        /// <returns>A tensor node holding <c>x - y</c>. / <c>x - y</c> を格納したテンソルノード。</returns>
        /// <remarks>
        /// <para>Values and local derivatives match the matrix-node overload of <c>XMath.Subtract</c>. Inputs that are not consecutive column-major matrices (transposes, partial slices, and broadcast views) are first copied into tape storage.</para>
        /// <para>値と局所微分は、行列ノードを受け取る <c>XMath.Subtract</c> と同じです。列優先の行列が連続して並んでいない入力（転置、部分的なスライス、ブロードキャストビュー）は、先にテープの領域へコピーします。</para>
        /// </remarks>
        /// <exception cref="ArgumentException">The shapes of <paramref name="x"/> and <paramref name="y"/> differ. / 形状が一致しない場合。</exception>
        /// <exception cref="OverflowException">The flattened column count <c>Columns * MatrixCount</c> or the element count exceeds <see cref="int.MaxValue"/>. / フラットな列数 <c>Columns * MatrixCount</c> または要素数が <see cref="int.MaxValue"/> を超える場合。</exception>
        /// <exception cref="InvalidOperationException">A node is uninitialized or stale, the nodes belong to different tapes, or recording requires a reset. / ノードが未初期化または古い世代の場合、異なるテープに属する場合、または記録にリセットが必要な場合。</exception>
        public static TensorNode<T> Subtract<T>(TensorNode<T> x, TensorNode<T> y) where T : unmanaged, IFloatingPointIeee754<T>
            => TensorBinary(x, y, ArrayOperation.Subtract);

        /// <summary>
        /// Records the elementwise (Hadamard) product <c>x ∘ y</c>.
        /// <para>要素ごとの積（アダマール積）<c>x ∘ y</c> を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The element type, either float or double. / 要素型。float または double。</typeparam>
        /// <param name="x">The left operand. / 左辺のテンソル。</param>
        /// <param name="y">The right operand. / 右辺のテンソル。</param>
        /// <returns>A tensor node holding <c>x ∘ y</c>. / <c>x ∘ y</c> を格納したテンソルノード。</returns>
        /// <remarks>
        /// <para>Values and local derivatives match the matrix-node overload of <c>XMath.Hadamard</c>. Inputs that are not consecutive column-major matrices (transposes, partial slices, and broadcast views) are first copied into tape storage.</para>
        /// <para>値と局所微分は、行列ノードを受け取る <c>XMath.Hadamard</c> と同じです。列優先の行列が連続して並んでいない入力（転置、部分的なスライス、ブロードキャストビュー）は、先にテープの領域へコピーします。</para>
        /// </remarks>
        /// <exception cref="ArgumentException">The shapes of <paramref name="x"/> and <paramref name="y"/> differ. / 形状が一致しない場合。</exception>
        /// <exception cref="OverflowException">The flattened column count <c>Columns * MatrixCount</c> or the element count exceeds <see cref="int.MaxValue"/>. / フラットな列数 <c>Columns * MatrixCount</c> または要素数が <see cref="int.MaxValue"/> を超える場合。</exception>
        /// <exception cref="InvalidOperationException">A node is uninitialized or stale, the nodes belong to different tapes, or recording requires a reset. / ノードが未初期化または古い世代の場合、異なるテープに属する場合、または記録にリセットが必要な場合。</exception>
        public static TensorNode<T> Hadamard<T>(TensorNode<T> x, TensorNode<T> y) where T : unmanaged, IFloatingPointIeee754<T>
            => TensorBinary(x, y, ArrayOperation.Hadamard);

        /// <summary>
        /// Records the elementwise quotient <c>x / y</c>.
        /// <para>要素ごとの商 <c>x / y</c> を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The element type, either float or double. / 要素型。float または double。</typeparam>
        /// <param name="x">The left operand. / 左辺のテンソル。</param>
        /// <param name="y">The right operand. / 右辺のテンソル。</param>
        /// <returns>A tensor node holding <c>x / y</c>. / <c>x / y</c> を格納したテンソルノード。</returns>
        /// <remarks>
        /// <para>Values and local derivatives match the matrix-node overload of <c>XMath.Divide</c>. Inputs that are not consecutive column-major matrices (transposes, partial slices, and broadcast views) are first copied into tape storage.</para>
        /// <para>値と局所微分は、行列ノードを受け取る <c>XMath.Divide</c> と同じです。列優先の行列が連続して並んでいない入力（転置、部分的なスライス、ブロードキャストビュー）は、先にテープの領域へコピーします。</para>
        /// </remarks>
        /// <exception cref="ArgumentException">The shapes of <paramref name="x"/> and <paramref name="y"/> differ. / 形状が一致しない場合。</exception>
        /// <exception cref="OverflowException">The flattened column count <c>Columns * MatrixCount</c> or the element count exceeds <see cref="int.MaxValue"/>. / フラットな列数 <c>Columns * MatrixCount</c> または要素数が <see cref="int.MaxValue"/> を超える場合。</exception>
        /// <exception cref="InvalidOperationException">A node is uninitialized or stale, the nodes belong to different tapes, or recording requires a reset. / ノードが未初期化または古い世代の場合、異なるテープに属する場合、または記録にリセットが必要な場合。</exception>
        public static TensorNode<T> Divide<T>(TensorNode<T> x, TensorNode<T> y) where T : unmanaged, IFloatingPointIeee754<T>
            => TensorBinary(x, y, ArrayOperation.Divide);

        /// <summary>
        /// Records the elementwise negation <c>-x</c>.
        /// <para>各要素の符号を反転した <c>-x</c> を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The element type, either float or double. / 要素型。float または double。</typeparam>
        /// <param name="x">The input tensor node. / 入力テンソルノード。</param>
        /// <returns>A tensor node holding <c>-x</c>. / <c>-x</c> を格納したテンソルノード。</returns>
        /// <remarks>
        /// <para>Values and local derivatives match the matrix-node overload of <c>XMath.Negate</c>. Inputs that are not consecutive column-major matrices (transposes, partial slices, and broadcast views) are first copied into tape storage.</para>
        /// <para>値と局所微分は、行列ノードを受け取る <c>XMath.Negate</c> と同じです。列優先の行列が連続して並んでいない入力（転置、部分的なスライス、ブロードキャストビュー）は、先にテープの領域へコピーします。</para>
        /// </remarks>
        /// <exception cref="OverflowException">The flattened column count <c>Columns * MatrixCount</c> or the element count exceeds <see cref="int.MaxValue"/>. / フラットな列数 <c>Columns * MatrixCount</c> または要素数が <see cref="int.MaxValue"/> を超える場合。</exception>
        /// <exception cref="InvalidOperationException">The node is uninitialized or stale, or recording requires a reset. / ノードが未初期化または古い世代の場合、または記録にリセットが必要な場合。</exception>
        public static TensorNode<T> Negate<T>(TensorNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => FromFlat(UnaryCore(x.ToMatrix(), ArrayOperation.Negate, approximate: false), x);

        /// <summary>
        /// Records the product <c>s·x</c> of each element and a scalar.
        /// <para>各要素とスカラーの積 <c>s·x</c> を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The element type, either float or double. / 要素型。float または double。</typeparam>
        /// <param name="x">The input tensor node. / 入力テンソルノード。</param>
        /// <param name="scalar">The scalar node or constant <c>s</c>. / 各要素に掛けるスカラー <c>s</c>（ノードまたは定数）。</param>
        /// <returns>A tensor node holding <c>s·x</c>. / <c>s·x</c> を格納したテンソルノード。</returns>
        /// <remarks>
        /// <para>Values and local derivatives match the matrix-node overload of <c>XMath.Multiply</c>. Inputs that are not consecutive column-major matrices (transposes, partial slices, and broadcast views) are first copied into tape storage.</para>
        /// <para>値と局所微分は、行列ノードを受け取る <c>XMath.Multiply</c> と同じです。列優先の行列が連続して並んでいない入力（転置、部分的なスライス、ブロードキャストビュー）は、先にテープの領域へコピーします。</para>
        /// </remarks>
        /// <exception cref="OverflowException">The flattened column count <c>Columns * MatrixCount</c> or the element count exceeds <see cref="int.MaxValue"/>. / フラットな列数 <c>Columns * MatrixCount</c> または要素数が <see cref="int.MaxValue"/> を超える場合。</exception>
        /// <exception cref="InvalidOperationException">A node is uninitialized or stale, the nodes belong to different tapes, or recording requires a reset. / ノードが未初期化または古い世代の場合、異なるテープに属する場合、または記録にリセットが必要な場合。</exception>
        public static TensorNode<T> Multiply<T>(TensorNode<T> x, ScalarNode scalar) where T : unmanaged, IFloatingPointIeee754<T>
        {
            _ = ScalarInput(x.Storage.Owner(), scalar);
            return FromFlat(ScalarCore(x.ToMatrix(), scalar, ArrayOperation.MultiplyScalar), x);
        }

        /// <summary>
        /// Records the quotient <c>x / s</c> of each element and a scalar.
        /// <para>各要素をスカラーで割った <c>x / s</c> を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The element type, either float or double. / 要素型。float または double。</typeparam>
        /// <param name="x">The input tensor node. / 入力テンソルノード。</param>
        /// <param name="scalar">The divisor scalar node or constant <c>s</c>. / 除数となるスカラー <c>s</c>（ノードまたは定数）。</param>
        /// <returns>A tensor node holding <c>x / s</c>. / <c>x / s</c> を格納したテンソルノード。</returns>
        /// <remarks>
        /// <para>Values and local derivatives match the matrix-node overload of <c>XMath.Divide</c>. Inputs that are not consecutive column-major matrices (transposes, partial slices, and broadcast views) are first copied into tape storage.</para>
        /// <para>値と局所微分は、行列ノードを受け取る <c>XMath.Divide</c> と同じです。列優先の行列が連続して並んでいない入力（転置、部分的なスライス、ブロードキャストビュー）は、先にテープの領域へコピーします。</para>
        /// </remarks>
        /// <exception cref="OverflowException">The flattened column count <c>Columns * MatrixCount</c> or the element count exceeds <see cref="int.MaxValue"/>. / フラットな列数 <c>Columns * MatrixCount</c> または要素数が <see cref="int.MaxValue"/> を超える場合。</exception>
        /// <exception cref="InvalidOperationException">A node is uninitialized or stale, the nodes belong to different tapes, or recording requires a reset. / ノードが未初期化または古い世代の場合、異なるテープに属する場合、または記録にリセットが必要な場合。</exception>
        public static TensorNode<T> Divide<T>(TensorNode<T> x, ScalarNode scalar) where T : unmanaged, IFloatingPointIeee754<T>
        {
            _ = ScalarInput(x.Storage.Owner(), scalar);
            return FromFlat(ScalarCore(x.ToMatrix(), scalar, ArrayOperation.DivideScalar), x);
        }
    }

    private static TensorNode<T> TensorBinary<T>(TensorNode<T> x, TensorNode<T> y, ArrayOperation operation)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        _ = Owner(x.Storage.Tape, x.Storage.Generation, y.Storage.Tape, y.Storage.Generation);
        if (x.Rows != y.Rows || x.Columns != y.Columns || x.MatrixCount != y.MatrixCount)
        {
            throw new ArgumentException("The tensors must have the same shape.", nameof(y));
        }

        return FromFlat(BinaryCore(x.ToMatrix(), y.ToMatrix(), operation), x);
    }

    private static TensorNode<T> FromFlat<T>(MatrixNode<T> flat, TensorNode<T> shape) where T : unmanaged, IFloatingPointIeee754<T>
        => new(flat, TensorView.Whole(shape.Rows, shape.Columns, shape.MatrixCount));

    private readonly struct BatchProduct<T>(TensorView a, TensorView b, TensorView output) : IDifferentiableOperation<T>
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        public void Forward(DifferentiableOperationContext<T> context, MatrixSpan<T> destination)
            => XMath.Multiply(a.Read(context[0]), b.Read(context[1]), output.Write(destination));

        public void PullBack(DifferentiableOperationContext<T> context, ReadOnlyMatrixSpan<T> value, ReadOnlyMatrixSpan<T> gradient)
        {
            if (output.IsEmpty)
            {
                return;
            }

            var dy = output.Read(gradient);
            if (!a.IsEmpty && context.RequiresGradient(0))
            {
                AddBatchProduct(context, 0, a, dy, b.Read(context[1]).T);
            }

            if (!b.IsEmpty && context.RequiresGradient(1))
            {
                AddBatchProduct(context, 1, b, a.Read(context[0]).T, dy);
            }
        }
    }

    private readonly struct BatchSum<T>(TensorView x) : IDifferentiableOperation<T>
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        public void Forward(DifferentiableOperationContext<T> context, MatrixSpan<T> destination)
            => XMath.SumMatrices(x.Read(context[0]), destination);

        public void PullBack(DifferentiableOperationContext<T> context, ReadOnlyMatrixSpan<T> value, ReadOnlyMatrixSpan<T> gradient)
        {
            if (!x.IsEmpty)
            {
                bool allowOverwrite = x.IsWhole || x.CoversRepeatedSource;
                var storage = context.GetGradient(0, allowOverwrite, out bool overwrite);
                AddBatchGradient(context.Store, x, storage, gradient.Broadcast(x.Count), overwrite);
            }
        }
    }

    internal static MatrixNode<T> PackMatrices<T>(TensorNode<T> x, int columns) where T : unmanaged, IFloatingPointIeee754<T>
        => MatrixNode<T>.Record(new PackMatricesOperation<T>(x.View), [x.Storage], x.Rows, columns);

    private readonly struct PackMatricesOperation<T>(TensorView source) : IDifferentiableOperation<T>
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        public void Forward(DifferentiableOperationContext<T> context, MatrixSpan<T> destination)
            => source.Read(context[0]).CopyTo(new TensorSpan<T>(destination.Data, source.Rows, source.Columns, source.Count));

        public void PullBack(DifferentiableOperationContext<T> context, ReadOnlyMatrixSpan<T> output, ReadOnlyMatrixSpan<T> gradient)
        {
            if (!source.IsEmpty)
            {
                var dy = new ReadOnlyTensorSpan<T>(gradient.Data, source.Rows, source.Columns, source.Count);
                bool allowOverwrite = source.IsWhole || source.CoversRepeatedSource;
                var storage = context.GetGradient(0, allowOverwrite, out bool overwrite);
                AddBatchGradient(context.Store, source, storage, dy, overwrite);
            }
        }
    }

    private static void AddBatchProduct<T>(DifferentiableOperationContext<T> context, int inputIndex, TensorView target,
        ReadOnlyTensorSpan<T> a, ReadOnlyTensorSpan<T> b)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        var store = context.Store;
        if (!target.Repeated)
        {
            var storage = context.GetGradient(inputIndex, target.IsWhole, out bool overwrite);
            if (overwrite)
            {
                XMath.Multiply(a, b, target.Write(storage));
                return;
            }

            int length = checked(target.Rows * target.Columns * target.Count);
            var product = new TensorSpan<T>(store.Scratch(ArrayStore<T>.MatrixContribution, length), target.Rows, target.Columns, target.Count);
            XMath.Multiply(a, b, product);
            var destination = target.Write(storage);
            XMath.Add(destination.AsReadOnly(), product.AsReadOnly(), destination);
            return;
        }

        var targetStorage = context.GetGradient(inputIndex, target.CoversRepeatedSource, out bool overwriteRepeated);
        var repeatedDestination = target.RepeatedSource(targetStorage);
        int matrixLength = checked(target.Rows * target.Columns);
        int chunkSize = Math.Max(1, MaxBroadcastScratchElements / matrixLength);
        if (chunkSize >= target.Count)
        {
            int length = checked(matrixLength * target.Count);
            var product = new TensorSpan<T>(store.Scratch(ArrayStore<T>.MatrixContribution, length), target.Rows, target.Columns, target.Count);
            XMath.Multiply(a, b, product);
            AddRepeatedSum(store, repeatedDestination, product.AsReadOnly(), matrixLength, overwriteRepeated);
            return;
        }

        for (int start = 0; start < target.Count; start += chunkSize)
        {
            int count = Math.Min(chunkSize, target.Count - start);
            var range = start..(start + count);
            var product = new TensorSpan<T>(store.Scratch(ArrayStore<T>.MatrixContribution, checked(matrixLength * count)),
                target.Rows, target.Columns, count);
            XMath.Multiply(a[.., .., range], b[.., .., range], product);
            AddRepeatedSum(store, repeatedDestination, product.AsReadOnly(), matrixLength, overwriteRepeated && start == 0);
        }
    }

    private static void AddBatchGradient<T>(ArrayStore<T> store, TensorView target, MatrixSpan<T> storage,
        ReadOnlyTensorSpan<T> gradient, bool overwrite)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        if (!target.Repeated)
        {
            var destination = target.Write(storage);
            if (overwrite)
            {
                gradient.CopyTo(destination);
            }
            else
            {
                XMath.Add(destination.AsReadOnly(), gradient, destination);
            }

            return;
        }

        int matrixLength = checked(target.Rows * target.Columns);
        AddRepeatedSum(store, target.RepeatedSource(storage), gradient, matrixLength, overwrite);
    }

    private static void AddRepeatedSum<T>(ArrayStore<T> store, MatrixSpan<T> destination, ReadOnlyTensorSpan<T> gradient,
        int matrixLength, bool overwrite)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        if (overwrite)
        {
            XMath.SumMatrices(gradient, destination);
            return;
        }

        var sum = new MatrixSpan<T>(store.Scratch(ArrayStore<T>.ReducedValues, matrixLength), destination.Rows, destination.Columns);
        XMath.SumMatrices(gradient, sum);
        XMath.Add(destination.AsReadOnly(), sum.AsReadOnly(), destination);
    }
}
