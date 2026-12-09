using System.Numerics;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.NeuralNetwork;

public static partial class XMathDifferentiationExtensions
{
    extension(XMath)
    {
        /// <summary>
        /// Records inverted dropout with a mask determined by a counter-based random stream.
        /// <para>カウンタ方式の乱数ストリームで決まるマスクによる Inverted Dropout を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input vector node. / 入力のベクトルノード。</param>
        /// <param name="dropProbability">The probability of setting each element to 0 (at least 0 and less than 1). / 各要素を 0 にする確率（0 以上 1 未満）。</param>
        /// <param name="seed">The seed of the random stream. / 乱数ストリームのシード。</param>
        /// <param name="streamId">The identifier of the random stream. Use a different value for each layer and step. / 乱数ストリームの識別子。層や反復ごとに異なる値を指定します。</param>
        /// <returns>The output node with the same length as <paramref name="x"/>, or <paramref name="x"/> itself if <paramref name="dropProbability"/> is 0. / <paramref name="x"/> と同じ長さの出力ノード。<paramref name="dropProbability"/> が 0 の場合は <paramref name="x"/> 自身。</returns>
        /// <remarks>
        /// <para>The forward values are bitwise identical to <see cref="XMathExtensions.Dropout{T}(ReadOnlyVectorSpan{T}, double, ulong, ulong)"/>. The pullback adds <c>dy * s</c> only to the gradients of the kept elements, where <c>s</c> is the same factor as in the forward pass. The mask is generated again from <paramref name="seed"/> and <paramref name="streamId"/> in the pullback, so the tape stores no mask. Gradients are bitwise identical regardless of the degree of parallelism. If <paramref name="dropProbability"/> is 0, nothing is recorded.</para>
        /// <para>順伝播の値は <see cref="XMathExtensions.Dropout{T}(ReadOnlyVectorSpan{T}, double, ulong, ulong)"/> とビット単位で一致します。逆伝播では、残した要素の勾配にだけ <c>dy * s</c> を加えます（<c>s</c> は順伝播と同じ倍率）。マスクは逆伝播で <paramref name="seed"/> と <paramref name="streamId"/> から生成し直すため、テープにマスクを保存しません。勾配は並列数によらずビット単位で一致します。<paramref name="dropProbability"/> が 0 の場合は何も記録しません。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="dropProbability"/> is negative, 1 or greater, or <c>NaN</c>. / <paramref name="dropProbability"/> が負、1 以上、または <c>NaN</c> の場合。</exception>
        /// <exception cref="InvalidOperationException">The node is uninitialized or stale, or the tape cannot record the operation. / ノードが未初期化または古い世代の場合、またはテープが演算を記録できない場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        /// <seealso href="https://jmlr.org/papers/v15/srivastava14a.html">Dropout: A Simple Way to Prevent Neural Networks from Overfitting (2014)</seealso>
        public static VectorNode<T> Dropout<T>(VectorNode<T> x, double dropProbability, ulong seed, ulong streamId)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            _ = x.RequiresGradient;
            var mask = DropoutMask.Create(dropProbability, seed, streamId);
            return mask.IsIdentity ? x : VectorNode<T>.Record(new DropoutOperation<T>(mask), [x.AsColumnMatrix()], x.Length);
        }

        /// <summary>
        /// Records inverted dropout with a mask determined by a counter-based random stream.
        /// <para>カウンタ方式の乱数ストリームで決まるマスクによる Inverted Dropout を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input matrix node. / 入力の行列ノード。</param>
        /// <param name="dropProbability">The probability of setting each element to 0 (at least 0 and less than 1). / 各要素を 0 にする確率（0 以上 1 未満）。</param>
        /// <param name="seed">The seed of the random stream. / 乱数ストリームのシード。</param>
        /// <param name="streamId">The identifier of the random stream. Use a different value for each layer and step. / 乱数ストリームの識別子。層や反復ごとに異なる値を指定します。</param>
        /// <returns>The output node with the same shape as <paramref name="x"/>, or <paramref name="x"/> itself if <paramref name="dropProbability"/> is 0. / <paramref name="x"/> と同じ形状の出力ノード。<paramref name="dropProbability"/> が 0 の場合は <paramref name="x"/> 自身。</returns>
        /// <remarks>
        /// <para>The forward values are bitwise identical to <see cref="XMathExtensions.Dropout{T}(ReadOnlyMatrixSpan{T}, double, ulong, ulong)"/>. The pullback is the same as that of <see cref="Dropout{T}(VectorNode{T}, double, ulong, ulong)"/>.</para>
        /// <para>順伝播の値は <see cref="XMathExtensions.Dropout{T}(ReadOnlyMatrixSpan{T}, double, ulong, ulong)"/> とビット単位で一致します。逆伝播は <see cref="Dropout{T}(VectorNode{T}, double, ulong, ulong)"/> と同じです。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="dropProbability"/> is negative, 1 or greater, or <c>NaN</c>. / <paramref name="dropProbability"/> が負、1 以上、または <c>NaN</c> の場合。</exception>
        /// <exception cref="InvalidOperationException">The node is uninitialized or stale, or the tape cannot record the operation. / ノードが未初期化または古い世代の場合、またはテープが演算を記録できない場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        public static MatrixNode<T> Dropout<T>(MatrixNode<T> x, double dropProbability, ulong seed, ulong streamId)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            _ = x.RequiresGradient;
            var mask = DropoutMask.Create(dropProbability, seed, streamId);
            return mask.IsIdentity ? x : MatrixNode<T>.Record(new DropoutOperation<T>(mask), [x], x.Rows, x.Columns);
        }

        /// <summary>
        /// Records inverted dropout with a mask determined by a counter-based random stream.
        /// <para>カウンタ方式の乱数ストリームで決まるマスクによる Inverted Dropout を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input tensor node, such as a feature map of shape <c>[channels, width, height]</c>. / 入力のテンソルノード（形状 <c>[チャネル, 幅, 高さ]</c> の特徴マップなど）。</param>
        /// <param name="dropProbability">The probability of setting each element to 0 (at least 0 and less than 1). / 各要素を 0 にする確率（0 以上 1 未満）。</param>
        /// <param name="seed">The seed of the random stream. / 乱数ストリームのシード。</param>
        /// <param name="streamId">The identifier of the random stream. Use a different value for each layer and step. / 乱数ストリームの識別子。層や反復ごとに異なる値を指定します。</param>
        /// <returns>The output node with the same shape as <paramref name="x"/>, or <paramref name="x"/> itself if <paramref name="dropProbability"/> is 0. / <paramref name="x"/> と同じ形状の出力ノード。<paramref name="dropProbability"/> が 0 の場合は <paramref name="x"/> 自身。</returns>
        /// <remarks>
        /// <para>The forward values are bitwise identical to <see cref="XMathExtensions.Dropout{T}(ReadOnlyTensorSpan{T}, double, ulong, ulong)"/>. The pullback is the same as that of <see cref="Dropout{T}(VectorNode{T}, double, ulong, ulong)"/>.</para>
        /// <para>順伝播の値は <see cref="XMathExtensions.Dropout{T}(ReadOnlyTensorSpan{T}, double, ulong, ulong)"/> とビット単位で一致します。逆伝播は <see cref="Dropout{T}(VectorNode{T}, double, ulong, ulong)"/> と同じです。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="dropProbability"/> is negative, 1 or greater, or <c>NaN</c>. / <paramref name="dropProbability"/> が負、1 以上、または <c>NaN</c> の場合。</exception>
        /// <exception cref="OverflowException"><paramref name="dropProbability"/> is not 0 and converting <paramref name="x"/> to a <c>[rows × (columns * matrixCount)]</c> matrix as <see cref="TensorNode{T}.ToMatrix"/> does needs more than <see cref="int.MaxValue"/> columns or elements, for example for a broadcast node. / <paramref name="dropProbability"/> が 0 でなく、<see cref="TensorNode{T}.ToMatrix"/> と同じく <paramref name="x"/> を <c>[行数 × (列数 * 行列数)]</c> の行列に変換する際に、列数か要素数が <see cref="int.MaxValue"/> を超える場合（ブロードキャストしたノードなど）。</exception>
        /// <exception cref="InvalidOperationException">The node is uninitialized or stale, or the tape cannot record the operation. / ノードが未初期化または古い世代の場合、またはテープが演算を記録できない場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        public static TensorNode<T> Dropout<T>(TensorNode<T> x, double dropProbability, ulong seed, ulong streamId)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            _ = x.RequiresGradient;
            var mask = DropoutMask.Create(dropProbability, seed, streamId);
            return mask.IsIdentity ? x : TensorNode<T>.Record(new DropoutOperation<T>(mask), [x.ToMatrix()], x.Rows, x.Columns, x.MatrixCount);
        }
    }

    // 保存するのはシード・ストリーム・しきい値・倍率だけで、逆伝播では順伝播と同じ語を生成し直す
    private readonly struct DropoutOperation<T>(DropoutMask mask) : IDifferentiableOperation<T>
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        public void Forward(DifferentiableOperationContext<T> context, MatrixSpan<T> destination) =>
            DropoutKernels.Forward(DropoutKernels.AsTensor(context[0]), DropoutKernels.AsTensor(destination), mask);

        public void PullBack(DifferentiableOperationContext<T> context, ReadOnlyMatrixSpan<T> output, ReadOnlyMatrixSpan<T> outputGradient)
        {
            if (!outputGradient.IsEmpty && context.RequiresGradient(0))
            {
                DropoutKernels.Backward(DropoutKernels.AsTensor(outputGradient), DropoutKernels.AsTensor(context.GetGradient(0)), mask);
            }
        }
    }
}
