using System.Numerics;
using Tuna.LinearAlgebra;

namespace Tuna.Differentiation;

public static partial class XMathExtensions
{
    internal static ScalarNode ElementAt<T>(VectorNode<T> vector, int index) where T : unmanaged, IFloatingPointIeee754<T>
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, vector.Length);
        Tape tape = vector.Owner();
        var store = tape.Store<T>();
        double value = double.CreateTruncating(store.VectorView(vector.View)[index]);
        if (!store.RequiresGradient(vector.View.Slot))
        {
            return value;
        }

        // 1 要素の平均の逆伝播は、同じ要素に随伴を加える。
        var view = vector[index..(index + 1)].View;
        return RecordScalar<T>(tape, ArrayOperation.Mean, value, view, default);
    }

    extension(XMath)
    {
        /// <summary>
        /// Computes the sum of the main diagonal of a matrix node.
        /// <para>行列ノードの主対角成分の和を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The element type (<see langword="float"/> or <see langword="double"/>). / 要素型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A scalar node holding the diagonal sum widened to <see langword="double"/>, or zero for an empty matrix. / 主対角成分の和を <see langword="double"/> に拡大変換したスカラーノード。空行列の場合は 0。</returns>
        /// <remarks>
        /// <para>Backpropagation adds the scalar adjoint to each main diagonal entry of the input gradient.</para>
        /// <para>逆伝播では入力の勾配の主対角成分にスカラーの随伴を加算します。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">The node is uninitialized or stale, or recording requires a reset. / ノードが未初期化、世代が古い、または記録を続けるためにテープのリセットが必要な場合。</exception>
        public static ScalarNode Trace<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
        {
            Tape tape = x.Owner();
            var store = tape.Store<T>();
            double value = double.CreateTruncating(XMath.Trace(store.MatrixView(x.View)));
            return store.RequiresGradient(x.View.Slot) ? RecordScalar<T>(tape, ArrayOperation.Trace, value, x.View, default) : new(value);
        }

        /// <summary>
        /// Computes the sum of squares <c>Σ x[i]²</c>.
        /// <para>2 乗和 <c>Σ x[i]²</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input vector node. / 入力ベクトルノード。</param>
        /// <returns>A scalar node holding the sum of squares widened to <see langword="double"/>. / 2 乗和を <see langword="double"/> に拡大変換したスカラーノード。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>2x</c>.</para>
        /// <para>局所微分は <c>2x</c> とします。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static ScalarNode SumOfSquares<T>(VectorNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
        {
            Tape tape = x.Owner();
            var store = tape.Store<T>();
            double value = double.CreateTruncating(XMath.SumOfSquares(store.VectorView(x.View)));
            return store.RequiresGradient(x.View.Slot) ? RecordScalar<T>(tape, ArrayOperation.SumOfSquares, value, x.View, default) : new(value);
        }

        /// <summary>
        /// Computes the arithmetic mean <c>Σ x[i] / n</c>.
        /// <para>算術平均 <c>Σ x[i] / n</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input vector node. / 入力ベクトルノード。</param>
        /// <returns>A scalar node holding the mean widened to <see langword="double"/>, or <c>NaN</c> if <paramref name="x"/> is empty. / 平均を <see langword="double"/> に拡大変換したスカラーノード。入力が空の場合は <c>NaN</c>。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>1/n</c> for each element.</para>
        /// <para>各要素に対する局所微分は <c>1/n</c> とします。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static ScalarNode Mean<T>(VectorNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
        {
            Tape tape = x.Owner();
            var store = tape.Store<T>();
            double value = double.CreateTruncating(XMath.Mean(store.VectorView(x.View)));
            return store.RequiresGradient(x.View.Slot) ? RecordScalar<T>(tape, ArrayOperation.Mean, value, x.View, default) : new(value);
        }

        /// <summary>
        /// Computes the log-sum-exp <c>ln Σ exp(x[i])</c>.
        /// <para>指数の総和の対数 <c>ln Σ exp(x[i])</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input vector node. / 入力ベクトルノード。</param>
        /// <returns>A scalar node holding <c>ln Σ exp(x[i])</c> widened to <see langword="double"/>, or <c>-∞</c> if <paramref name="x"/> is empty. / 指数の総和の対数を <see langword="double"/> に拡大変換したスカラーノード。入力が空の場合は <c>-∞</c>。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>softmax(x)</c>. When the maximum is non-finite, weights follow the scalar <c>LogSumExp</c> limit rules (equal share among <c>+∞</c> entries, equal share across all entries if all are <c>-∞</c>, and <c>NaN</c> if any entry is <c>NaN</c>).</para>
        /// <para>局所微分は <c>softmax(x)</c> とします。最大値が有限でない場合は <c>LogSumExp(ReadOnlySpan&lt;ScalarNode&gt;)</c> と同じ極限の扱い（<c>+∞</c> がある場合はその要素のみで等分、すべて <c>-∞</c> なら全要素で等分、<c>NaN</c> を含む場合はすべて <c>NaN</c>）に従います。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static ScalarNode LogSumExp<T>(VectorNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
        {
            Tape tape = x.Owner();
            var store = tape.Store<T>();
            double value = double.CreateTruncating(XMath.LogSumExp(store.VectorView(x.View)));
            return store.RequiresGradient(x.View.Slot) ? RecordScalar<T>(tape, ArrayOperation.LogSumExp, value, x.View, default) : new(value);
        }

        /// <summary>
        /// Computes the sum of all elements of a matrix node.
        /// <para>行列ノードの全要素の総和を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A scalar node holding the sum widened to <see langword="double"/>, or zero for an empty matrix. / 総和を <see langword="double"/> に拡大変換したスカラーノード。空行列の場合は 0。</returns>
        /// <remarks>
        /// <para>Sums the elements in column-major order with the same pairwise summation as the vector overload, so the value does not depend on whether <paramref name="x"/> is a transpose, a slice, or a broadcast view. The local derivative is 1 for every element.</para>
        /// <para>要素を列優先順に並べ、ベクトルのオーバーロードと同じペアワイズ加算で合計します。そのため、値は <paramref name="x"/> が転置・スライス・ブロードキャストビューのいずれであっても変わりません。各要素に対する局所微分は 1 とします。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static ScalarNode Sum<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => MatrixScalarCore(x, ArrayOperation.Sum);

        /// <summary>
        /// Computes the arithmetic mean of all elements of a matrix node.
        /// <para>行列ノードの全要素の算術平均を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A scalar node holding the mean widened to <see langword="double"/>, or <c>NaN</c> for an empty matrix. / 平均を <see langword="double"/> に拡大変換したスカラーノード。空行列の場合は <c>NaN</c>。</returns>
        /// <remarks>
        /// <para>Equals the vector overload applied to the elements in column-major order. The local derivative is <c>1/n</c> for each element, where <c>n = x.Rows * x.Columns</c>.</para>
        /// <para>値は、要素を列優先順に並べてベクトルのオーバーロードを適用した結果と一致します。各要素に対する局所微分は <c>1/n</c>（<c>n = x.Rows * x.Columns</c>）とします。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static ScalarNode Mean<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => MatrixScalarCore(x, ArrayOperation.Mean);

        /// <summary>
        /// Computes the sum of squares of all elements of a matrix node.
        /// <para>行列ノードの全要素の 2 乗和を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A scalar node holding the sum of squares widened to <see langword="double"/>. / 2 乗和を <see langword="double"/> に拡大変換したスカラーノード。</returns>
        /// <remarks>
        /// <para>Equals the vector overload applied to the elements in column-major order. The local derivative is <c>2x</c>.</para>
        /// <para>値は、要素を列優先順に並べてベクトルのオーバーロードを適用した結果と一致します。局所微分は <c>2x</c> とします。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static ScalarNode SumOfSquares<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => MatrixScalarCore(x, ArrayOperation.SumOfSquares);

        /// <summary>
        /// Computes the Euclidean (L2) norm <c>‖x‖₂</c>.
        /// <para>ユークリッドノルム <c>‖x‖₂</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input vector node. / 入力ベクトルノード。</param>
        /// <returns>A scalar node holding the norm widened to <see langword="double"/>, or <c>NaN</c> if any element is <c>NaN</c>. / ノルムを <see langword="double"/> に拡大変換したスカラーノード。<c>NaN</c> を含む場合は <c>NaN</c>。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>x / ‖x‖₂</c>, rescaled when the norm overflows or is subnormal. At the origin every partial is 0 (the subgradient of minimum norm). If exactly one element is infinite, its partial is its sign and the others are 0. Two or more infinite elements, or any <c>NaN</c>, yield <c>NaN</c> partials.</para>
        /// <para>局所微分は <c>x / ‖x‖₂</c> とし、ノルムがオーバーフローする場合や非正規化数の場合はスケールを正規化して求めます。原点ではすべての偏微分を 0（ノルム最小の劣勾配）とします。無限大の要素が 1 つだけの場合、その要素の偏微分は符号、ほかは 0 とします。無限大の要素が 2 つ以上ある場合や <c>NaN</c> を含む場合は、すべての偏微分を <c>NaN</c> とします。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static ScalarNode Norm<T>(VectorNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
        {
            Tape tape = x.Owner();
            var store = tape.Store<T>();
            double value = double.CreateTruncating(XMath.Norm(store.VectorView(x.View)));
            return store.RequiresGradient(x.View.Slot) ? RecordScalarWithConstant<T>(tape, ArrayOperation.Norm, value, x.View, value) : new(value);
        }

        /// <summary>
        /// Computes the L1 norm <c>Σ |x[i]|</c>.
        /// <para>1 ノルム <c>Σ |x[i]|</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input vector node. / 入力ベクトルノード。</param>
        /// <returns>A scalar node holding the norm widened to <see langword="double"/>. / ノルムを <see langword="double"/> に拡大変換したスカラーノード。</returns>
        /// <remarks>
        /// <para>The local derivative follows elementwise <c>Abs</c>: <c>-1</c> for negative elements, <c>+1</c> for positive elements and <c>±0</c> (right-hand derivative), and <c>NaN</c> for <c>NaN</c>.</para>
        /// <para>局所微分は要素ごとの <c>Abs</c> と同じく、負の要素で <c>-1</c>、正の要素および <c>±0</c>（右側微分）で <c>+1</c>、<c>NaN</c> では <c>NaN</c> とします。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static ScalarNode Norm1<T>(VectorNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
        {
            Tape tape = x.Owner();
            var store = tape.Store<T>();
            double value = double.CreateTruncating(XMath.Norm1(store.VectorView(x.View)));
            return store.RequiresGradient(x.View.Slot) ? RecordScalar<T>(tape, ArrayOperation.Norm1, value, x.View, default) : new(value);
        }

        /// <summary>
        /// Computes the variance <c>Σ(x[i] - mean)² / (n - correction)</c>.
        /// <para>分散 <c>Σ(x[i] - mean)² / (n - correction)</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input vector node. / 入力ベクトルノード。</param>
        /// <param name="correction">The degrees-of-freedom correction (0 for population variance, 1 for unbiased sample variance). / 自由度の補正（母分散は 0、不偏分散は 1）。</param>
        /// <returns>A scalar node holding the variance widened to <see langword="double"/>, or <c>NaN</c> if <c>n</c> is at most <paramref name="correction"/> or any element is <c>NaN</c>. / 分散を <see langword="double"/> に拡大変換したスカラーノード。<c>n</c> が <paramref name="correction"/> 以下の場合や <c>NaN</c> を含む場合は <c>NaN</c>。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>2(x[i] - mean) / (n - correction)</c>, or <c>NaN</c> for every element when <c>n</c> is at most <paramref name="correction"/>.</para>
        /// <para>局所微分は <c>2(x[i] - mean) / (n - correction)</c> とし、<c>n</c> が <paramref name="correction"/> 以下の場合はすべての要素で <c>NaN</c> とします。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="correction"/> is negative. / <paramref name="correction"/> が負の場合。</exception>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static ScalarNode Variance<T>(VectorNode<T> x, int correction) where T : unmanaged, IFloatingPointIeee754<T>
            => DispersionCore(x, correction, ArrayOperation.Variance);

        /// <summary>
        /// Computes the standard deviation <c>√(Σ(x[i] - mean)² / (n - correction))</c>.
        /// <para>標準偏差 <c>√(Σ(x[i] - mean)² / (n - correction))</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input vector node. / 入力ベクトルノード。</param>
        /// <param name="correction">The degrees-of-freedom correction (0 for population, 1 for sample). / 自由度の補正（母標準偏差は 0、標本標準偏差は 1）。</param>
        /// <returns>A scalar node holding the standard deviation widened to <see langword="double"/>, or <c>NaN</c> if <c>n</c> is at most <paramref name="correction"/> or any element is <c>NaN</c>. / 標準偏差を <see langword="double"/> に拡大変換したスカラーノード。<c>n</c> が <paramref name="correction"/> 以下の場合や <c>NaN</c> を含む場合は <c>NaN</c>。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>(x[i] - mean) / ((n - correction)·σ)</c>, evaluated as the deviations divided by their Euclidean norm and by <c>√(n - correction)</c>, so it follows the rules of <c>Norm</c> when the norm overflows or is subnormal. When all elements are equal, every partial is 0 (the subgradient of minimum norm). Every partial is <c>NaN</c> when <c>n</c> is at most <paramref name="correction"/>.</para>
        /// <para>局所微分は <c>(x[i] - mean) / ((n - correction)·σ)</c> とし、平均からの偏差をそのユークリッドノルムと <c>√(n - correction)</c> で割って求めます。そのため、ノルムがオーバーフローする場合や非正規化数の場合は <c>Norm</c> と同じ扱いになります。すべての要素が等しい場合は、すべての偏微分を 0（ノルム最小の劣勾配）とします。<c>n</c> が <paramref name="correction"/> 以下の場合は、すべての偏微分を <c>NaN</c> とします。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="correction"/> is negative. / <paramref name="correction"/> が負の場合。</exception>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static ScalarNode StandardDeviation<T>(VectorNode<T> x, int correction) where T : unmanaged, IFloatingPointIeee754<T>
            => DispersionCore(x, correction, ArrayOperation.StandardDeviation);

        /// <summary>
        /// Computes the sum of each column.
        /// <para>各列の総和を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A vector node of length <c>x.Columns</c> holding each column sum. / 各列の総和を格納した長さ <c>x.Columns</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>Backpropagation accumulates <c>dX[i, j] += ds[j]</c>.</para>
        /// <para>逆伝播では <c>dX[i, j] += ds[j]</c> を加算します。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> ColumnSums<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ReductionCore(x, ArrayOperation.ColumnSums);

        /// <summary>
        /// Computes the sum of each row.
        /// <para>各行の総和を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A vector node of length <c>x.Rows</c> holding each row sum. / 各行の総和を格納した長さ <c>x.Rows</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>Backpropagation accumulates <c>dX[i, j] += ds[i]</c>.</para>
        /// <para>逆伝播では <c>dX[i, j] += ds[i]</c> を加算します。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> RowSums<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ReductionCore(x, ArrayOperation.RowSums);

        /// <summary>
        /// Computes the sum of squares of each column.
        /// <para>各列の 2 乗和を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A vector node of length <c>x.Columns</c> holding each column's sum of squares. / 各列の 2 乗和を格納した長さ <c>x.Columns</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>2X</c>.</para>
        /// <para>局所微分は <c>2X</c> とします。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> ColumnSumsOfSquares<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ReductionCore(x, ArrayOperation.ColumnSumsOfSquares);

        /// <summary>
        /// Computes the sum of squares of each row.
        /// <para>各行の 2 乗和を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A vector node of length <c>x.Rows</c> holding each row's sum of squares. / 各行の 2 乗和を格納した長さ <c>x.Rows</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>2X</c>.</para>
        /// <para>局所微分は <c>2X</c> とします。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> RowSumsOfSquares<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ReductionCore(x, ArrayOperation.RowSumsOfSquares);

        /// <summary>
        /// Computes the arithmetic mean of each column.
        /// <para>各列の算術平均を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A vector node of length <c>x.Columns</c> holding each column mean (<c>NaN</c> for empty columns). / 各列の平均を格納した長さ <c>x.Columns</c> のベクトルノード（要素が空の列は <c>NaN</c>）。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>1 / x.Rows</c>.</para>
        /// <para>局所微分は <c>1 / x.Rows</c> とします。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> ColumnMeans<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ReductionCore(x, ArrayOperation.ColumnMeans);

        /// <summary>
        /// Computes the arithmetic mean of each row.
        /// <para>各行の算術平均を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A vector node of length <c>x.Rows</c> holding each row mean (<c>NaN</c> for empty rows). / 各行の平均を格納した長さ <c>x.Rows</c> のベクトルノード（要素が空の行は <c>NaN</c>）。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>1 / x.Columns</c>.</para>
        /// <para>局所微分は <c>1 / x.Columns</c> とします。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> RowMeans<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ReductionCore(x, ArrayOperation.RowMeans);

        /// <summary>
        /// Computes <c>ln Σ exp</c> for each column.
        /// <para>各列の <c>ln Σ exp</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A vector node of length <c>x.Columns</c> holding each column's log-sum-exp. / 各列の <c>ln Σ exp</c> を格納した長さ <c>x.Columns</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>ColumnSoftmax(X)</c>, using the same non-finite limit weights as vector <c>LogSumExp</c>.</para>
        /// <para>局所微分は <c>ColumnSoftmax(X)</c> とし、最大値が有限でない列には <c>LogSumExp(VectorNode&lt;T&gt;)</c> と同じ極限重みを適用します。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> ColumnLogSumExp<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ReductionCore(x, ArrayOperation.ColumnLogSumExp);

        /// <summary>
        /// Computes <c>ln Σ exp</c> for each row.
        /// <para>各行の <c>ln Σ exp</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A vector node of length <c>x.Rows</c> holding each row's log-sum-exp. / 各行の <c>ln Σ exp</c> を格納した長さ <c>x.Rows</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>The local derivative is <c>RowSoftmax(X)</c>, using the same non-finite limit weights as vector <c>LogSumExp</c>.</para>
        /// <para>局所微分は <c>RowSoftmax(X)</c> とし、最大値が有限でない行には <c>LogSumExp(VectorNode&lt;T&gt;)</c> と同じ極限重みを適用します。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> RowLogSumExp<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ReductionCore(x, ArrayOperation.RowLogSumExp);

        /// <summary>
        /// Computes the Euclidean (L2) norm of each column.
        /// <para>各列のユークリッドノルムを計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A vector node of length <c>x.Columns</c> holding each column norm. / 各列のユークリッドノルムを格納した長さ <c>x.Columns</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>Each column follows the derivative rules of vector <c>Norm</c>.</para>
        /// <para>各列の局所微分はベクトルの <c>Norm</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> ColumnNorms<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ReductionCore(x, ArrayOperation.ColumnNorms);

        /// <summary>
        /// Computes the Euclidean (L2) norm of each row.
        /// <para>各行のユークリッドノルムを計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A vector node of length <c>x.Rows</c> holding each row norm. / 各行のユークリッドノルムを格納した長さ <c>x.Rows</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>Each row follows the derivative rules of vector <c>Norm</c>.</para>
        /// <para>各行の局所微分はベクトルの <c>Norm</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> RowNorms<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ReductionCore(x, ArrayOperation.RowNorms);

        /// <summary>
        /// Computes the variance of each column.
        /// <para>各列の分散を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <param name="correction">The degrees-of-freedom correction (0 for population variance, 1 for unbiased sample variance). / 自由度の補正（母分散は 0、不偏分散は 1）。</param>
        /// <returns>A vector node of length <c>x.Columns</c> holding each column variance. / 各列の分散を格納した長さ <c>x.Columns</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>Each column follows the derivative rules of vector <c>Variance</c>.</para>
        /// <para>各列の局所微分はベクトルの <c>Variance</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="correction"/> is negative. / <paramref name="correction"/> が負の場合。</exception>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> ColumnVariances<T>(MatrixNode<T> x, int correction) where T : unmanaged, IFloatingPointIeee754<T>
        {
            ArgumentOutOfRangeException.ThrowIfNegative(correction);
            return ReductionCore(x, ArrayOperation.ColumnVariances, correction);
        }

        /// <summary>
        /// Computes the variance of each row.
        /// <para>各行の分散を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <param name="correction">The degrees-of-freedom correction (0 for population variance, 1 for unbiased sample variance). / 自由度の補正（母分散は 0、不偏分散は 1）。</param>
        /// <returns>A vector node of length <c>x.Rows</c> holding each row variance. / 各行の分散を格納した長さ <c>x.Rows</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>Each row follows the derivative rules of vector <c>Variance</c>.</para>
        /// <para>各行の局所微分はベクトルの <c>Variance</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="correction"/> is negative. / <paramref name="correction"/> が負の場合。</exception>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> RowVariances<T>(MatrixNode<T> x, int correction) where T : unmanaged, IFloatingPointIeee754<T>
        {
            ArgumentOutOfRangeException.ThrowIfNegative(correction);
            return ReductionCore(x, ArrayOperation.RowVariances, correction);
        }

        /// <summary>
        /// Computes the standard deviation of each column.
        /// <para>各列の標準偏差を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <param name="correction">The degrees-of-freedom correction (0 for population, 1 for sample). / 自由度の補正（母標準偏差は 0、標本標準偏差は 1）。</param>
        /// <returns>A vector node of length <c>x.Columns</c> holding each column standard deviation. / 各列の標準偏差を格納した長さ <c>x.Columns</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>Each column follows the derivative rules of vector <c>StandardDeviation</c>.</para>
        /// <para>各列の局所微分はベクトルの <c>StandardDeviation</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="correction"/> is negative. / <paramref name="correction"/> が負の場合。</exception>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> ColumnStandardDeviations<T>(MatrixNode<T> x, int correction) where T : unmanaged, IFloatingPointIeee754<T>
        {
            ArgumentOutOfRangeException.ThrowIfNegative(correction);
            return ReductionCore(x, ArrayOperation.ColumnStandardDeviations, correction);
        }

        /// <summary>
        /// Computes the standard deviation of each row.
        /// <para>各行の標準偏差を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <param name="correction">The degrees-of-freedom correction (0 for population, 1 for sample). / 自由度の補正（母標準偏差は 0、標本標準偏差は 1）。</param>
        /// <returns>A vector node of length <c>x.Rows</c> holding each row standard deviation. / 各行の標準偏差を格納した長さ <c>x.Rows</c> のベクトルノード。</returns>
        /// <remarks>
        /// <para>Each row follows the derivative rules of vector <c>StandardDeviation</c>.</para>
        /// <para>各行の局所微分はベクトルの <c>StandardDeviation</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="correction"/> is negative. / <paramref name="correction"/> が負の場合。</exception>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> RowStandardDeviations<T>(MatrixNode<T> x, int correction) where T : unmanaged, IFloatingPointIeee754<T>
        {
            ArgumentOutOfRangeException.ThrowIfNegative(correction);
            return ReductionCore(x, ArrayOperation.RowStandardDeviations, correction);
        }

        /// <summary>
        /// Computes the softmax transformation <c>exp(x[i]) / Σ exp(x[k])</c> over the vector.
        /// <para>ベクトル全体のソフトマックス変換 <c>exp(x[i]) / Σ exp(x[k])</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input vector node. / 入力ベクトルノード。</param>
        /// <returns>A vector node of the same length holding the softmax probabilities. / ソフトマックス確率を格納した同じ長さのベクトルノード。</returns>
        /// <remarks>
        /// <para>Backpropagation computes <c>dx += y ∘ (dy - Σ y[k]·dy[k])</c> from the forward output <c>y</c>.</para>
        /// <para>逆伝播では出力 <c>y</c> から <c>dx += y ∘ (dy - Σ y[k]·dy[k])</c> を計算します。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> Softmax<T>(VectorNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => SoftmaxCore(x, ArrayOperation.ColumnSoftmax);

        /// <summary>
        /// Computes the log-softmax transformation <c>x - ln Σ exp(x[k])</c> over the vector.
        /// <para>ベクトル全体の対数ソフトマックス変換 <c>x - ln Σ exp(x[k])</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input vector node. / 入力ベクトルノード。</param>
        /// <returns>A vector node of the same length holding the log-softmax values. / 対数ソフトマックス値を格納した同じ長さのベクトルノード。</returns>
        /// <remarks>
        /// <para>Backpropagation computes <c>dx += dz - exp(z)·Σ dz[k]</c> from the forward output <c>z</c>.</para>
        /// <para>逆伝播では出力 <c>z</c> から <c>dx += dz - exp(z)·Σ dz[k]</c> を計算します。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> LogSoftmax<T>(VectorNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => SoftmaxCore(x, ArrayOperation.ColumnLogSoftmax);

        /// <summary>
        /// Computes the softmax transformation along each column.
        /// <para>各列に対してソフトマックス変換を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A matrix node of the same shape holding column-wise softmax probabilities. / 列ごとのソフトマックス確率を格納した同じ形状の行列ノード。</returns>
        /// <remarks>
        /// <para>Backpropagation computes <c>dX += Y ∘ (dY - Σᵢ Y[i, j]·dY[i, j])</c> per column from the forward output <c>Y</c>.</para>
        /// <para>逆伝播では出力 <c>Y</c> から列ごとに <c>dX += Y ∘ (dY - Σᵢ Y[i, j]·dY[i, j])</c> を計算します。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static MatrixNode<T> ColumnSoftmax<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => SoftmaxCore(x, ArrayOperation.ColumnSoftmax);

        /// <summary>
        /// Computes the softmax transformation along each row.
        /// <para>各行に対してソフトマックス変換を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A matrix node of the same shape holding row-wise softmax probabilities. / 行ごとのソフトマックス確率を格納した同じ形状の行列ノード。</returns>
        /// <remarks>
        /// <para>Backpropagation computes <c>dX += Y ∘ (dY - Σⱼ Y[i, j]·dY[i, j])</c> per row from the forward output <c>Y</c>.</para>
        /// <para>逆伝播では出力 <c>Y</c> から行ごとに <c>dX += Y ∘ (dY - Σⱼ Y[i, j]·dY[i, j])</c> を計算します。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static MatrixNode<T> RowSoftmax<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => SoftmaxCore(x, ArrayOperation.RowSoftmax);

        /// <summary>
        /// Computes the log-softmax transformation along each column.
        /// <para>各列に対して対数ソフトマックス変換を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A matrix node of the same shape holding column-wise log-softmax values. / 列ごとの対数ソフトマックス値を格納した同じ形状の行列ノード。</returns>
        /// <remarks>
        /// <para>Backpropagation computes <c>dX += dZ - exp(Z)·Σᵢ dZ[i, j]</c> per column from the forward output <c>Z</c>.</para>
        /// <para>逆伝播では出力 <c>Z</c> から列ごとに <c>dX += dZ - exp(Z)·Σᵢ dZ[i, j]</c> を計算します。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static MatrixNode<T> ColumnLogSoftmax<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => SoftmaxCore(x, ArrayOperation.ColumnLogSoftmax);

        /// <summary>
        /// Computes the log-softmax transformation along each row.
        /// <para>各行に対して対数ソフトマックス変換を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力行列ノード。</param>
        /// <returns>A matrix node of the same shape holding row-wise log-softmax values. / 行ごとの対数ソフトマックス値を格納した同じ形状の行列ノード。</returns>
        /// <remarks>
        /// <para>Backpropagation computes <c>dX += dZ - exp(Z)·Σⱼ dZ[i, j]</c> per row from the forward output <c>Z</c>.</para>
        /// <para>逆伝播では出力 <c>Z</c> から行ごとに <c>dX += dZ - exp(Z)·Σⱼ dZ[i, j]</c> を計算します。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static MatrixNode<T> RowLogSoftmax<T>(MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => SoftmaxCore(x, ArrayOperation.RowLogSoftmax);
    }

    private static ScalarNode MatrixScalarCore<T>(MatrixNode<T> x, ArrayOperation operation) where T : unmanaged, IFloatingPointIeee754<T>
    {
        Tape tape = x.Owner();
        var store = tape.Store<T>();

        // Reducing the logical column-major sequence keeps the pairwise summation order independent of the view layout.
        ReadOnlyVectorSpan<T> values = store.LogicalVector(x.View);
        T result = operation switch
        {
            ArrayOperation.Sum => XMath.Sum(values),
            ArrayOperation.Mean => XMath.Mean(values),
            _ => XMath.SumOfSquares(values),
        };

        double value = double.CreateTruncating(result);
        return store.RequiresGradient(x.View.Slot) ? RecordScalar<T>(tape, operation, value, x.View, default) : new(value);
    }

    private static ScalarNode DispersionCore<T>(VectorNode<T> x, int correction, ArrayOperation operation) where T : unmanaged, IFloatingPointIeee754<T>
    {
        ArgumentOutOfRangeException.ThrowIfNegative(correction);
        Tape tape = x.Owner();
        var store = tape.Store<T>();
        ReadOnlyVectorSpan<T> values = store.VectorView(x.View);
        T result = operation == ArrayOperation.Variance ? XMath.Variance(values, correction) : XMath.StandardDeviation(values, correction);
        double value = double.CreateTruncating(result);
        return store.RequiresGradient(x.View.Slot) ? RecordScalarWithConstant<T>(tape, operation, value, x.View, correction) : new(value);
    }

    private static VectorNode<T> ReductionCore<T>(MatrixNode<T> x, ArrayOperation operation, int correction = 0) where T : unmanaged, IFloatingPointIeee754<T>
    {
        Tape tape = x.Owner();
        var store = tape.Store<T>();
        bool record = store.RequiresGradient(x.View.Slot);
        tape.EnsureCanApply(record);

        bool columns = ArrayOperations.ReducesColumns(operation);
        int length = columns ? x.Columns : x.Rows;
        int slot = store.AddPooled(length, 1, record);
        ReadOnlyMatrixSpan<T> values = store.MatrixView(x.View);
        VectorSpan<T> destination = store.WritableVector(slot);
        switch (operation)
        {
            case ArrayOperation.ColumnSums:
                XMath.ColumnSums(values, destination);
                break;
            case ArrayOperation.RowSums:
                XMath.RowSums(values, destination);
                break;
            case ArrayOperation.ColumnSumsOfSquares:
                XMath.ColumnSumsOfSquares(values, destination);
                break;
            case ArrayOperation.RowSumsOfSquares:
                XMath.RowSumsOfSquares(values, destination);
                break;
            case ArrayOperation.ColumnMeans:
                XMath.ColumnMeans(values, destination);
                break;
            case ArrayOperation.RowMeans:
                XMath.RowMeans(values, destination);
                break;
            case ArrayOperation.ColumnLogSumExp:
                XMath.ColumnLogSumExp(values, destination);
                break;
            case ArrayOperation.RowLogSumExp:
                XMath.RowLogSumExp(values, destination);
                break;
            case ArrayOperation.ColumnNorms:
                XMath.ColumnNorms(values, destination);
                break;
            case ArrayOperation.RowNorms:
                XMath.RowNorms(values, destination);
                break;
            case ArrayOperation.ColumnVariances:
                XMath.ColumnVariances(values, correction, destination);
                break;
            case ArrayOperation.RowVariances:
                XMath.RowVariances(values, correction, destination);
                break;
            case ArrayOperation.ColumnStandardDeviations:
                XMath.ColumnStandardDeviations(values, correction, destination);
                break;
            default:
                XMath.RowStandardDeviations(values, correction, destination);
                break;
        }

        if (record)
        {
            tape.AppendArrayRecord<T>(operation, slot, x.View, default, correction, -1);
        }

        return new(tape, ArrayView.Whole(slot, length, 1));
    }

    private static VectorNode<T> SoftmaxCore<T>(VectorNode<T> x, ArrayOperation operation) where T : unmanaged, IFloatingPointIeee754<T>
    {
        Tape tape = x.Owner();
        var store = tape.Store<T>();
        bool record = store.RequiresGradient(x.View.Slot);
        tape.EnsureCanApply(record);

        int slot = store.AddPooled(x.Length, 1, record);
        if (operation == ArrayOperation.ColumnSoftmax)
        {
            XMath.Softmax(store.VectorView(x.View), store.WritableVector(slot));
        }
        else
        {
            XMath.LogSoftmax(store.VectorView(x.View), store.WritableVector(slot));
        }

        if (record)
        {
            tape.AppendArrayRecord<T>(operation, slot, x.View, default);
        }

        return new(tape, ArrayView.Whole(slot, x.Length, 1));
    }

    private static MatrixNode<T> SoftmaxCore<T>(MatrixNode<T> x, ArrayOperation operation) where T : unmanaged, IFloatingPointIeee754<T>
    {
        Tape tape = x.Owner();
        var store = tape.Store<T>();
        bool record = store.RequiresGradient(x.View.Slot);
        tape.EnsureCanApply(record);

        int slot = store.AddPooled(x.Rows, x.Columns, record);
        ReadOnlyMatrixSpan<T> values = store.MatrixView(x.View);
        MatrixSpan<T> destination = store.WritableMatrix(slot);
        switch (operation)
        {
            case ArrayOperation.ColumnSoftmax:
                XMath.ColumnSoftmax(values, destination);
                break;
            case ArrayOperation.RowSoftmax:
                XMath.RowSoftmax(values, destination);
                break;
            case ArrayOperation.ColumnLogSoftmax:
                XMath.ColumnLogSoftmax(values, destination);
                break;
            default:
                XMath.RowLogSoftmax(values, destination);
                break;
        }

        if (record)
        {
            tape.AppendArrayRecord<T>(operation, slot, x.View, default);
        }

        return new(tape, ArrayView.Whole(slot, x.Rows, x.Columns));
    }
}
