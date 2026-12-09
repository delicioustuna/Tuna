using System.Numerics;
using System.Runtime.InteropServices;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.NeuralNetwork;

public static partial class XMathDifferentiationExtensions
{
    extension(XMath)
    {
        /// <summary>
        /// Records 2D max pooling.
        /// <para>2 次元の最大値プーリングを記録します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">Features of shape <c>[channels, width, height]</c>. / 形状 <c>[チャネル, 幅, 高さ]</c> の特徴マップ。</param>
        /// <param name="kernelHeight">The window height. / 窓の高さ。</param>
        /// <param name="kernelWidth">The window width. / 窓の幅。</param>
        /// <param name="padding">The padding on each edge. Padded positions never become the maximum. / 各辺のパディング。パディングの位置が最大値になることはありません。</param>
        /// <param name="strideHeight">The stride along the height axis. / 高さ方向のストライド。</param>
        /// <param name="strideWidth">The stride along the width axis. / 幅方向のストライド。</param>
        /// <param name="dilationHeight">The dilation along the height axis. / 高さ方向のダイレーション。</param>
        /// <param name="dilationWidth">The dilation along the width axis. / 幅方向のダイレーション。</param>
        /// <returns>A tensor node of shape <c>[channels, outputWidth, outputHeight]</c>. / 形状 <c>[チャネル, 出力幅, 出力高さ]</c> のテンソルノード。</returns>
        /// <remarks>
        /// <para>The forward values are bitwise identical to <see cref="XMathExtensions.MaxPool2D{T}(ReadOnlyTensorSpan{T}, int, int, Padding2D, int, int, int, int)"/>. When <paramref name="x"/> requires a gradient, the forward pass saves the position of each maximum as an 8-, 16-, or 32-bit ordinal within its window, and the pullback adds each output gradient to that position only. Gradients are added in output order, so they are bitwise identical regardless of the degree of parallelism.</para>
        /// <para>順伝播の値は <see cref="XMathExtensions.MaxPool2D{T}(ReadOnlyTensorSpan{T}, int, int, Padding2D, int, int, int, int)"/> とビット単位で一致します。<paramref name="x"/> が勾配を必要とする場合、順伝播で各最大値の位置を窓内の通し番号として 8・16・32 ビット整数で保存し、逆伝播では出力の勾配をその位置にだけ加えます。勾配は出力位置の順に加えるため、並列数によらずビット単位で一致します。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException">A kernel size, stride, or dilation is less than 1, or a padding value is negative. / カーネルサイズ、ストライド、ダイレーションのいずれかが 1 未満、またはパディングが負の場合。</exception>
        /// <exception cref="ArgumentException">A pooling window does not overlap the input. / 入力と重ならない窓がある場合。</exception>
        /// <exception cref="OverflowException">The output element count or the output width times height exceeds <see cref="int.MaxValue"/>, or converting <paramref name="x"/> to a <c>[channels × (width * height)]</c> matrix as <see cref="TensorNode{T}.ToMatrix"/> does needs more than <see cref="int.MaxValue"/> columns (width * height) or elements (channels * width * height), for example for a node with no channels or a broadcast node. / 出力の要素数または出力の幅と高さの積が <see cref="int.MaxValue"/> を超える場合。または、<see cref="TensorNode{T}.ToMatrix"/> と同じく <paramref name="x"/> を <c>[チャネル × (幅 * 高さ)]</c> の行列に変換する際に、列数（幅 * 高さ）か要素数（チャネル * 幅 * 高さ）が <see cref="int.MaxValue"/> を超える場合（チャネル数が 0 のノードやブロードキャストしたノードなど）。</exception>
        /// <exception cref="InvalidOperationException">The node is invalid for the tape or recording requires a reset. / ノードがテープで無効、または記録にリセットが必要な場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        public static TensorNode<T> MaxPool2D<T>(TensorNode<T> x, int kernelHeight, int kernelWidth, Padding2D padding,
            int strideHeight, int strideWidth, int dilationHeight = 1, int dilationWidth = 1)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            _ = x.RequiresGradient;
            var shape = PoolingGeometry.Create<T>(x.Rows, x.Columns, x.MatrixCount, kernelHeight, kernelWidth, padding,
                strideHeight, strideWidth, dilationHeight, dilationWidth);
            return TensorNode<T>.Record(new MaxPoolOperation<T>(shape), [x.ToMatrix()], shape.Channels, shape.OutWidth, shape.OutHeight);
        }

        /// <summary>
        /// Records 2D average pooling.
        /// <para>2 次元の平均値プーリングを記録します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">Features of shape <c>[channels, width, height]</c>. / 形状 <c>[チャネル, 幅, 高さ]</c> の特徴マップ。</param>
        /// <param name="kernelHeight">The window height. / 窓の高さ。</param>
        /// <param name="kernelWidth">The window width. / 窓の幅。</param>
        /// <param name="padding">The padding on each edge. / 各辺のパディング。</param>
        /// <param name="strideHeight">The stride along the height axis. / 高さ方向のストライド。</param>
        /// <param name="strideWidth">The stride along the width axis. / 幅方向のストライド。</param>
        /// <param name="countIncludePad"><see langword="true"/> to divide by the full window size including padding; <see langword="false"/> to divide by the number of input elements in the window. / パディングを含む窓全体の大きさで割る場合は <see langword="true"/>、窓内の入力要素の数で割る場合は <see langword="false"/>。</param>
        /// <returns>A tensor node of shape <c>[channels, outputWidth, outputHeight]</c>. / 形状 <c>[チャネル, 出力幅, 出力高さ]</c> のテンソルノード。</returns>
        /// <remarks>
        /// <para>The forward values are bitwise identical to <see cref="XMathExtensions.AveragePool2D{T}(ReadOnlyTensorSpan{T}, int, int, Padding2D, int, int, bool)"/>. The pullback adds each output gradient divided by the same divisor to every input element in the window. Gradients are added in output order, so they are bitwise identical regardless of the degree of parallelism.</para>
        /// <para>順伝播の値は <see cref="XMathExtensions.AveragePool2D{T}(ReadOnlyTensorSpan{T}, int, int, Padding2D, int, int, bool)"/> とビット単位で一致します。逆伝播では、出力の勾配を順伝播と同じ数で割った値を窓内の各入力要素に加えます。勾配は出力位置の順に加えるため、並列数によらずビット単位で一致します。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException">A kernel size or stride is less than 1, or a padding value is negative. / カーネルサイズまたはストライドが 1 未満、あるいはパディングが負の場合。</exception>
        /// <exception cref="ArgumentException">A pooling window does not overlap the input. / 入力と重ならない窓がある場合。</exception>
        /// <exception cref="OverflowException">The output element count or the output width times height exceeds <see cref="int.MaxValue"/>, or converting <paramref name="x"/> to a <c>[channels × (width * height)]</c> matrix as <see cref="TensorNode{T}.ToMatrix"/> does needs more than <see cref="int.MaxValue"/> columns (width * height) or elements (channels * width * height), for example for a node with no channels or a broadcast node. / 出力の要素数または出力の幅と高さの積が <see cref="int.MaxValue"/> を超える場合。または、<see cref="TensorNode{T}.ToMatrix"/> と同じく <paramref name="x"/> を <c>[チャネル × (幅 * 高さ)]</c> の行列に変換する際に、列数（幅 * 高さ）か要素数（チャネル * 幅 * 高さ）が <see cref="int.MaxValue"/> を超える場合（チャネル数が 0 のノードやブロードキャストしたノードなど）。</exception>
        /// <exception cref="InvalidOperationException">The node is invalid for the tape or recording requires a reset. / ノードがテープで無効、または記録にリセットが必要な場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        public static TensorNode<T> AveragePool2D<T>(TensorNode<T> x, int kernelHeight, int kernelWidth, Padding2D padding,
            int strideHeight, int strideWidth, bool countIncludePad)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            _ = x.RequiresGradient;
            var shape = PoolingGeometry.Create<T>(x.Rows, x.Columns, x.MatrixCount, kernelHeight, kernelWidth, padding,
                strideHeight, strideWidth, 1, 1);
            return TensorNode<T>.Record(new AveragePoolOperation<T>(shape, countIncludePad), [x.ToMatrix()],
                shape.Channels, shape.OutWidth, shape.OutHeight);
        }

        /// <summary>
        /// Records the maximum over all spatial positions of each channel.
        /// <para>各チャネルの全空間位置にわたる最大値を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">Features of shape <c>[channels, width, height]</c>. / 形状 <c>[チャネル, 幅, 高さ]</c> の特徴マップ。</param>
        /// <returns>A vector node with one element per channel. / チャネルごとに 1 要素を持つベクトルノード。</returns>
        /// <remarks>
        /// <para>Equivalent to <see cref="MaxPool2D{T}(TensorNode{T}, int, int, Padding2D, int, int, int, int)"/> with a window that covers the whole feature map. The forward values are bitwise identical to <see cref="XMathExtensions.GlobalMaxPool2D{T}(ReadOnlyTensorSpan{T})"/>.</para>
        /// <para>特徴マップ全体を 1 つの窓とする <see cref="MaxPool2D{T}(TensorNode{T}, int, int, Padding2D, int, int, int, int)"/> と同じです。順伝播の値は <see cref="XMathExtensions.GlobalMaxPool2D{T}(ReadOnlyTensorSpan{T})"/> とビット単位で一致します。</para>
        /// </remarks>
        /// <exception cref="ArgumentException"><paramref name="x"/> has a width or height of 0. / <paramref name="x"/> の幅または高さが 0 の場合。</exception>
        /// <exception cref="OverflowException">Converting <paramref name="x"/> to a <c>[channels × (width * height)]</c> matrix as <see cref="TensorNode{T}.ToMatrix"/> does needs more than <see cref="int.MaxValue"/> columns (width * height) or elements (channels * width * height), for example for a node with no channels or a broadcast node. / <see cref="TensorNode{T}.ToMatrix"/> と同じく <paramref name="x"/> を <c>[チャネル × (幅 * 高さ)]</c> の行列に変換する際に、列数（幅 * 高さ）か要素数（チャネル * 幅 * 高さ）が <see cref="int.MaxValue"/> を超える場合（チャネル数が 0 のノードやブロードキャストしたノードなど）。</exception>
        /// <exception cref="InvalidOperationException">The node is invalid for the tape or recording requires a reset. / ノードがテープで無効、または記録にリセットが必要な場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        public static VectorNode<T> GlobalMaxPool2D<T>(TensorNode<T> x)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            _ = x.RequiresGradient;
            var shape = PoolingGeometry.Global(x.Rows, x.Columns, x.MatrixCount);
            return VectorNode<T>.Record(new MaxPoolOperation<T>(shape), [x.ToMatrix()], shape.Channels);
        }

        /// <summary>
        /// Records the mean over all spatial positions of each channel.
        /// <para>各チャネルの全空間位置にわたる平均を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">Features of shape <c>[channels, width, height]</c>. / 形状 <c>[チャネル, 幅, 高さ]</c> の特徴マップ。</param>
        /// <returns>A vector node with one element per channel. / チャネルごとに 1 要素を持つベクトルノード。</returns>
        /// <remarks>
        /// <para>Records <see cref="Differentiation.XMathExtensions.RowMeans{T}(MatrixNode{T})"/> of the feature map viewed as a <c>[channels × (width * height)]</c> matrix, so the forward values are bitwise identical to <see cref="XMathExtensions.GlobalAveragePool2D{T}(ReadOnlyTensorSpan{T})"/>.</para>
        /// <para>特徴マップを <c>[チャネル × (幅 * 高さ)]</c> の行列とみなした <see cref="Differentiation.XMathExtensions.RowMeans{T}(MatrixNode{T})"/> を記録します。そのため、順伝播の値は <see cref="XMathExtensions.GlobalAveragePool2D{T}(ReadOnlyTensorSpan{T})"/> とビット単位で一致します。</para>
        /// </remarks>
        /// <exception cref="ArgumentException"><paramref name="x"/> has a width or height of 0. / <paramref name="x"/> の幅または高さが 0 の場合。</exception>
        /// <exception cref="OverflowException">Converting <paramref name="x"/> to a <c>[channels × (width * height)]</c> matrix as <see cref="TensorNode{T}.ToMatrix"/> does needs more than <see cref="int.MaxValue"/> columns (width * height) or elements (channels * width * height), for example for a node with no channels or a broadcast node. / <see cref="TensorNode{T}.ToMatrix"/> と同じく <paramref name="x"/> を <c>[チャネル × (幅 * 高さ)]</c> の行列に変換する際に、列数（幅 * 高さ）か要素数（チャネル * 幅 * 高さ）が <see cref="int.MaxValue"/> を超える場合（チャネル数が 0 のノードやブロードキャストしたノードなど）。</exception>
        /// <exception cref="InvalidOperationException">The node is invalid for the tape or recording requires a reset. / ノードがテープで無効、または記録にリセットが必要な場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        public static VectorNode<T> GlobalAveragePool2D<T>(TensorNode<T> x)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            _ = x.RequiresGradient;
            _ = PoolingGeometry.Global(x.Rows, x.Columns, x.MatrixCount);
            return XMath.RowMeans(x.ToMatrix());
        }
    }

    // [Channels, Width·Height] の行列として渡された特徴マップを [Channels, Width, Height] のテンソルとして参照する
    private static ReadOnlyTensorSpan<T> PoolingTensor<T>(ReadOnlyMatrixSpan<T> x, int width, int height)
        where T : unmanaged, IFloatingPointIeee754<T> =>
        new(in x.Reference, x.Rows, width, height, x.RowStride, x.ColumnStride, height <= 1 ? 0 : x.ColumnStride * width);

    private static TensorSpan<T> PoolingTensor<T>(MatrixSpan<T> x, int width, int height)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        var view = x.AsReadOnly();
        return new(ref Dense.Ref(x), view.Rows, width, height, view.RowStride, view.ColumnStride,
            height <= 1 ? 0 : view.ColumnStride * width);
    }

    private readonly struct MaxPoolOperation<T>(PoolingGeometry shape) : IDifferentiableOperation<T>
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        public unsafe void Forward(DifferentiableOperationContext<T> context, MatrixSpan<T> destination)
        {
            var x = PoolingTensor(context[0], shape.Width, shape.Height);
            var y = PoolingTensor(destination, shape.OutWidth, shape.OutHeight);
            if (destination.IsEmpty || !context.RequiresGradient(0))
            {
                PoolingKernels.Max<T, NoIndex>(x, shape, y, null);
                return;
            }

            int size = shape.IndexSize;
            long bytes = (long)destination.Rows * destination.Columns * size;
            var saved = MemoryMarshal.AsBytes(context.AllocateSaved(checked((int)((bytes + sizeof(T) - 1) / sizeof(T)))));
            fixed (byte* indices = saved)
            {
                switch (size)
                {
                    case sizeof(byte):
                        PoolingKernels.Max(x, shape, y, indices);
                        break;
                    case sizeof(ushort):
                        PoolingKernels.Max(x, shape, y, (ushort*)indices);
                        break;
                    default:
                        PoolingKernels.Max(x, shape, y, (int*)indices);
                        break;
                }
            }
        }

        public unsafe void PullBack(DifferentiableOperationContext<T> context, ReadOnlyMatrixSpan<T> output, ReadOnlyMatrixSpan<T> dy)
        {
            if (dy.IsEmpty || !context.RequiresGradient(0))
            {
                return;
            }

            var dx = context.GetGradient(0);
            fixed (byte* indices = MemoryMarshal.AsBytes(context.GetSaved(0)))
            {
                switch (shape.IndexSize)
                {
                    case sizeof(byte):
                        PoolingKernels.MaxBackward(dy, shape, indices, dx);
                        break;
                    case sizeof(ushort):
                        PoolingKernels.MaxBackward(dy, shape, (ushort*)indices, dx);
                        break;
                    default:
                        PoolingKernels.MaxBackward(dy, shape, (int*)indices, dx);
                        break;
                }
            }
        }
    }

    private readonly struct AveragePoolOperation<T>(PoolingGeometry shape, bool countIncludePad) : IDifferentiableOperation<T>
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        public void Forward(DifferentiableOperationContext<T> context, MatrixSpan<T> destination) =>
            PoolingKernels.Average(PoolingTensor(context[0], shape.Width, shape.Height), shape, countIncludePad,
                PoolingTensor(destination, shape.OutWidth, shape.OutHeight));

        public void PullBack(DifferentiableOperationContext<T> context, ReadOnlyMatrixSpan<T> output, ReadOnlyMatrixSpan<T> dy)
        {
            if (!dy.IsEmpty && context.RequiresGradient(0))
            {
                PoolingKernels.AverageBackward(dy, shape, countIncludePad, context.GetGradient(0));
            }
        }
    }
}
