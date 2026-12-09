using System.Numerics;
using Tuna.RandomSource;

namespace Tuna.NeuralNetwork;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;

public static partial class XMathExtensions
{
    extension(XMath)
    {
        /// <summary>
        /// Applies inverted dropout with a mask determined by a counter-based random stream and returns a new vector.
        /// <para>カウンタ方式の乱数ストリームで決まるマスクにより Inverted Dropout を適用し、新しいベクトルとして返します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input vector. / 入力ベクトル。</param>
        /// <param name="dropProbability">The probability of setting each element to 0 (at least 0 and less than 1). / 各要素を 0 にする確率（0 以上 1 未満）。</param>
        /// <param name="seed">The seed of the random stream. / 乱数ストリームのシード。</param>
        /// <param name="streamId">The identifier of the random stream. Use a different value for each layer and step. / 乱数ストリームの識別子。層や反復ごとに異なる値を指定します。</param>
        /// <returns>A new vector with the same length as <paramref name="x"/>. / <paramref name="x"/> と同じ長さの新しいベクトル。</returns>
        /// <remarks>
        /// <para>Let <c>u</c> be the <c>k</c>-th value (counting from 0) returned by <see cref="RandomGenerator.NextUInt32()"/> of <c>new Philox4x32Random(seed, streamId)</c> and <c>p</c> be <paramref name="dropProbability"/>. Element <c>k</c> becomes <c>+0</c> if <c>u·2⁻³² &lt; p</c>, and <c>x[k] * s</c> otherwise, where <c>s</c> is <c>1 / (1 - p)</c> computed in <see cref="double"/> and rounded to <typeparamref name="T"/>. Dropped elements are <c>+0</c> even if they are <c>NaN</c> or infinite. If <paramref name="dropProbability"/> is 0, the result is a copy of <paramref name="x"/>.</para>
        /// <para>Each value is computed directly from <see cref="Philox4x32Random.GenerateBlock(ulong, ulong, ulong)"/> at the element position, without a generator state, so the same arguments always give the same result regardless of the degree of parallelism and the strides of the views. Different stream identifiers give independent masks.</para>
        /// <para><c>new Philox4x32Random(seed, streamId)</c> の <see cref="RandomGenerator.NextUInt32()"/> が（0 から数えて）<c>k</c> 番目に返す値を <c>u</c>、<paramref name="dropProbability"/> を <c>p</c> とすると、要素 <c>k</c> は <c>u·2⁻³² &lt; p</c> なら <c>+0</c>、それ以外なら <c>x[k] * s</c> になります。ここで <c>s</c> は <c>1 / (1 - p)</c> を <see cref="double"/> で計算して <typeparamref name="T"/> に丸めた値です。0 にする要素は <c>NaN</c> や無限大でも <c>+0</c> になります。<paramref name="dropProbability"/> が 0 の場合は <paramref name="x"/> のコピーを返します。</para>
        /// <para>各値は乱数生成器の状態を使わず、要素の位置から <see cref="Philox4x32Random.GenerateBlock(ulong, ulong, ulong)"/> で直接求めます。そのため、同じ引数からは並列数やビューのストライドによらず常に同じ結果が得られます。ストリーム識別子が異なれば、独立なマスクになります。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="dropProbability"/> is negative, 1 or greater, or <c>NaN</c>. / <paramref name="dropProbability"/> が負、1 以上、または <c>NaN</c> の場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        /// <seealso href="https://jmlr.org/papers/v15/srivastava14a.html">Dropout: A Simple Way to Prevent Neural Networks from Overfitting (2014)</seealso>
        [InferenceOverloads]
        public static Vector<T> Dropout<T>(ReadOnlyVectorSpan<T> x, double dropProbability, ulong seed, ulong streamId)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var mask = DropoutMask.Create(dropProbability, seed, streamId);
            var result = Vector<T>.Uninitialized(x.Length);
            DropoutKernels.Forward(DropoutKernels.AsTensor(x), DropoutKernels.AsTensor((VectorSpan<T>)result), mask);
            return result;
        }

        /// <summary>
        /// Applies inverted dropout with a mask determined by a counter-based random stream and writes the result into <paramref name="destination"/>.
        /// <para>カウンタ方式の乱数ストリームで決まるマスクにより Inverted Dropout を適用し、結果を <paramref name="destination"/> に書き込みます。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input vector. / 入力ベクトル。</param>
        /// <param name="dropProbability">The probability of setting each element to 0 (at least 0 and less than 1). / 各要素を 0 にする確率（0 以上 1 未満）。</param>
        /// <param name="seed">The seed of the random stream. / 乱数ストリームのシード。</param>
        /// <param name="streamId">The identifier of the random stream. Use a different value for each layer and step. / 乱数ストリームの識別子。層や反復ごとに異なる値を指定します。</param>
        /// <param name="destination">The output vector span with the same length as <paramref name="x"/>. / <paramref name="x"/> と同じ長さの出力先。</param>
        /// <returns><paramref name="destination"/>. / <paramref name="destination"/>。</returns>
        /// <remarks>
        /// <para>Computes the same values as <see cref="Dropout{T}(ReadOnlyVectorSpan{T}, double, ulong, ulong)"/>. <paramref name="destination"/> may identically alias <paramref name="x"/> (in-place); partial overlap throws.</para>
        /// <para><see cref="Dropout{T}(ReadOnlyVectorSpan{T}, double, ulong, ulong)"/> と同じ値を計算します。<paramref name="destination"/> は <paramref name="x"/> と完全に同一の領域（インプレース）を指定できます。部分的な重なりは例外となります。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="dropProbability"/> is negative, 1 or greater, or <c>NaN</c>. / <paramref name="dropProbability"/> が負、1 以上、または <c>NaN</c> の場合。</exception>
        /// <exception cref="ArgumentException">The length of <paramref name="destination"/> does not match, or <paramref name="destination"/> partially overlaps <paramref name="x"/>. / <paramref name="destination"/> の長さが一致しない場合、または <paramref name="x"/> と部分的に重なる場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static VectorSpan<T> Dropout<T>(ReadOnlyVectorSpan<T> x, double dropProbability, ulong seed, ulong streamId, VectorSpan<T> destination)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var mask = DropoutMask.Create(dropProbability, seed, streamId);
            Guard.RequireLength(x.Length, destination.Length, nameof(destination));
            DropoutKernels.RequireAlias(DropoutKernels.AsTensor(x), DropoutKernels.AsTensor(destination));
            DropoutKernels.Forward(DropoutKernels.AsTensor(x), DropoutKernels.AsTensor(destination), mask);
            return destination;
        }

        /// <summary>
        /// Applies inverted dropout with a mask determined by a counter-based random stream and returns a new matrix.
        /// <para>カウンタ方式の乱数ストリームで決まるマスクにより Inverted Dropout を適用し、新しい行列として返します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input matrix. / 入力行列。</param>
        /// <param name="dropProbability">The probability of setting each element to 0 (at least 0 and less than 1). / 各要素を 0 にする確率（0 以上 1 未満）。</param>
        /// <param name="seed">The seed of the random stream. / 乱数ストリームのシード。</param>
        /// <param name="streamId">The identifier of the random stream. Use a different value for each layer and step. / 乱数ストリームの識別子。層や反復ごとに異なる値を指定します。</param>
        /// <returns>A new matrix with the same shape as <paramref name="x"/>. / <paramref name="x"/> と同じ形状の新しい行列。</returns>
        /// <remarks>
        /// <para>Element <c>(i, j)</c> is treated as element <c>i + rows * j</c> of <see cref="Dropout{T}(ReadOnlyVectorSpan{T}, double, ulong, ulong)"/>, so the result equals that of the elements arranged in column-major order.</para>
        /// <para>要素 <c>(i, j)</c> を <see cref="Dropout{T}(ReadOnlyVectorSpan{T}, double, ulong, ulong)"/> の要素 <c>i + 行数 * j</c> として扱います。そのため、結果は要素を列優先に並べたベクトルに適用した場合と同じです。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="dropProbability"/> is negative, 1 or greater, or <c>NaN</c>. / <paramref name="dropProbability"/> が負、1 以上、または <c>NaN</c> の場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static Matrix<T> Dropout<T>(ReadOnlyMatrixSpan<T> x, double dropProbability, ulong seed, ulong streamId)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var mask = DropoutMask.Create(dropProbability, seed, streamId);
            var result = Matrix<T>.Uninitialized(x.Rows, x.Columns);
            DropoutKernels.Forward(DropoutKernels.AsTensor(x), DropoutKernels.AsTensor((MatrixSpan<T>)result), mask);
            return result;
        }

        /// <summary>
        /// Applies inverted dropout with a mask determined by a counter-based random stream and writes the result into <paramref name="destination"/>.
        /// <para>カウンタ方式の乱数ストリームで決まるマスクにより Inverted Dropout を適用し、結果を <paramref name="destination"/> に書き込みます。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input matrix. / 入力行列。</param>
        /// <param name="dropProbability">The probability of setting each element to 0 (at least 0 and less than 1). / 各要素を 0 にする確率（0 以上 1 未満）。</param>
        /// <param name="seed">The seed of the random stream. / 乱数ストリームのシード。</param>
        /// <param name="streamId">The identifier of the random stream. Use a different value for each layer and step. / 乱数ストリームの識別子。層や反復ごとに異なる値を指定します。</param>
        /// <param name="destination">The output matrix span with the same shape as <paramref name="x"/>. / <paramref name="x"/> と同じ形状の出力先。</param>
        /// <returns><paramref name="destination"/>. / <paramref name="destination"/>。</returns>
        /// <remarks>
        /// <para>Computes the same values as <see cref="Dropout{T}(ReadOnlyMatrixSpan{T}, double, ulong, ulong)"/>. <paramref name="destination"/> may identically alias <paramref name="x"/> (in-place); partial overlap throws.</para>
        /// <para><see cref="Dropout{T}(ReadOnlyMatrixSpan{T}, double, ulong, ulong)"/> と同じ値を計算します。<paramref name="destination"/> は <paramref name="x"/> と完全に同一の領域（インプレース）を指定できます。部分的な重なりは例外となります。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="dropProbability"/> is negative, 1 or greater, or <c>NaN</c>. / <paramref name="dropProbability"/> が負、1 以上、または <c>NaN</c> の場合。</exception>
        /// <exception cref="ArgumentException">The shape of <paramref name="destination"/> does not match, or <paramref name="destination"/> partially overlaps <paramref name="x"/>. / <paramref name="destination"/> の形状が一致しない場合、または <paramref name="x"/> と部分的に重なる場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static MatrixSpan<T> Dropout<T>(ReadOnlyMatrixSpan<T> x, double dropProbability, ulong seed, ulong streamId, MatrixSpan<T> destination)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var mask = DropoutMask.Create(dropProbability, seed, streamId);
            var d = destination.AsReadOnly();
            Guard.RequireShape(x.Rows, x.Columns, d.Rows, d.Columns, nameof(destination));
            DropoutKernels.RequireAlias(DropoutKernels.AsTensor(x), DropoutKernels.AsTensor(destination));
            DropoutKernels.Forward(DropoutKernels.AsTensor(x), DropoutKernels.AsTensor(destination), mask);
            return destination;
        }

        /// <summary>
        /// Applies inverted dropout with a mask determined by a counter-based random stream and returns a new tensor.
        /// <para>カウンタ方式の乱数ストリームで決まるマスクにより Inverted Dropout を適用し、新しいテンソルとして返します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input tensor, such as a feature map of shape <c>[channels, width, height]</c>. / 入力テンソル（形状 <c>[チャネル, 幅, 高さ]</c> の特徴マップなど）。</param>
        /// <param name="dropProbability">The probability of setting each element to 0 (at least 0 and less than 1). / 各要素を 0 にする確率（0 以上 1 未満）。</param>
        /// <param name="seed">The seed of the random stream. / 乱数ストリームのシード。</param>
        /// <param name="streamId">The identifier of the random stream. Use a different value for each layer and step. / 乱数ストリームの識別子。層や反復ごとに異なる値を指定します。</param>
        /// <returns>A new tensor with the same shape as <paramref name="x"/>. / <paramref name="x"/> と同じ形状の新しいテンソル。</returns>
        /// <remarks>
        /// <para>Element <c>(i, j, m)</c> is treated as element <c>i + rows * (j + columns * m)</c> of <see cref="Dropout{T}(ReadOnlyVectorSpan{T}, double, ulong, ulong)"/>, so the result equals that of the elements arranged in column-major order. Each element is dropped independently; whole channels are not dropped together.</para>
        /// <para>要素 <c>(i, j, m)</c> を <see cref="Dropout{T}(ReadOnlyVectorSpan{T}, double, ulong, ulong)"/> の要素 <c>i + 行数 * (j + 列数 * m)</c> として扱います。そのため、結果は要素を列優先に並べたベクトルに適用した場合と同じです。要素ごとに独立に 0 にし、チャネル単位ではまとめて 0 にしません。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="dropProbability"/> is negative, 1 or greater, or <c>NaN</c>. / <paramref name="dropProbability"/> が負、1 以上、または <c>NaN</c> の場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static Tensor<T> Dropout<T>(ReadOnlyTensorSpan<T> x, double dropProbability, ulong seed, ulong streamId)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var mask = DropoutMask.Create(dropProbability, seed, streamId);
            var result = Tensor<T>.Uninitialized(x.Rows, x.Columns, x.MatrixCount);
            DropoutKernels.Forward(x, result, mask);
            return result;
        }

        /// <summary>
        /// Applies inverted dropout with a mask determined by a counter-based random stream and writes the result into <paramref name="destination"/>.
        /// <para>カウンタ方式の乱数ストリームで決まるマスクにより Inverted Dropout を適用し、結果を <paramref name="destination"/> に書き込みます。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input tensor, such as a feature map of shape <c>[channels, width, height]</c>. / 入力テンソル（形状 <c>[チャネル, 幅, 高さ]</c> の特徴マップなど）。</param>
        /// <param name="dropProbability">The probability of setting each element to 0 (at least 0 and less than 1). / 各要素を 0 にする確率（0 以上 1 未満）。</param>
        /// <param name="seed">The seed of the random stream. / 乱数ストリームのシード。</param>
        /// <param name="streamId">The identifier of the random stream. Use a different value for each layer and step. / 乱数ストリームの識別子。層や反復ごとに異なる値を指定します。</param>
        /// <param name="destination">The output tensor span with the same shape as <paramref name="x"/>. / <paramref name="x"/> と同じ形状の出力先。</param>
        /// <returns><paramref name="destination"/>. / <paramref name="destination"/>。</returns>
        /// <remarks>
        /// <para>Computes the same values as <see cref="Dropout{T}(ReadOnlyTensorSpan{T}, double, ulong, ulong)"/>. <paramref name="destination"/> may identically alias <paramref name="x"/> (in-place); partial overlap throws.</para>
        /// <para><see cref="Dropout{T}(ReadOnlyTensorSpan{T}, double, ulong, ulong)"/> と同じ値を計算します。<paramref name="destination"/> は <paramref name="x"/> と完全に同一の領域（インプレース）を指定できます。部分的な重なりは例外となります。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="dropProbability"/> is negative, 1 or greater, or <c>NaN</c>. / <paramref name="dropProbability"/> が負、1 以上、または <c>NaN</c> の場合。</exception>
        /// <exception cref="ArgumentException">The shape of <paramref name="destination"/> does not match, or <paramref name="destination"/> partially overlaps <paramref name="x"/>. / <paramref name="destination"/> の形状が一致しない場合、または <paramref name="x"/> と部分的に重なる場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static TensorSpan<T> Dropout<T>(ReadOnlyTensorSpan<T> x, double dropProbability, ulong seed, ulong streamId, TensorSpan<T> destination)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var mask = DropoutMask.Create(dropProbability, seed, streamId);
            DropoutKernels.RequireShape(x, destination);
            DropoutKernels.RequireAlias(x, destination);
            DropoutKernels.Forward(x, destination, mask);
            return destination;
        }
    }
}
