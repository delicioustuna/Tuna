using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Tuna.NeuralNetwork;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;

public static partial class XMathExtensions
{
    extension(XMath)
    {
        /// <summary>
        /// Applies 2D max pooling to a feature map and returns a new tensor.
        /// <para>特徴マップに 2 次元の最大値プーリングを適用し、新しいテンソルとして返します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input feature map of shape <c>[channels, width, height]</c>. / 入力特徴マップ <c>[チャネル, 幅, 高さ]</c>。</param>
        /// <param name="kernelHeight">The window height. / 窓の高さ。</param>
        /// <param name="kernelWidth">The window width. / 窓の幅。</param>
        /// <param name="padding">The padding on each edge. Padded positions never become the maximum. / 各辺のパディング。パディングの位置が最大値になることはありません。</param>
        /// <param name="strideHeight">The stride along the height axis. / 高さ方向のストライド。</param>
        /// <param name="strideWidth">The stride along the width axis. / 幅方向のストライド。</param>
        /// <returns>A new tensor of shape <c>[channels, outputWidth, outputHeight]</c>. / 形状 <c>[チャネル, 出力幅, 出力高さ]</c> の新しいテンソル。</returns>
        /// <remarks>
        /// <para>Equivalent to the overload with dilations of 1.</para>
        /// <para>ダイレーションを 1 としたオーバーロードと同じです。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException">A kernel size or stride is less than 1, or a padding value is negative. / カーネルサイズまたはストライドが 1 未満、あるいはパディングが負の場合。</exception>
        /// <exception cref="ArgumentException">A pooling window does not overlap the input. / 入力と重ならない窓がある場合。</exception>
        /// <exception cref="OverflowException">The output element count exceeds <see cref="int.MaxValue"/>. / 出力の要素数が <see cref="int.MaxValue"/> を超える場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static Tensor<T> MaxPool2D<T>(ReadOnlyTensorSpan<T> x, int kernelHeight, int kernelWidth, Padding2D padding,
            int strideHeight, int strideWidth)
            where T : unmanaged, IFloatingPointIeee754<T> =>
            XMath.MaxPool2D(x, kernelHeight, kernelWidth, padding, strideHeight, strideWidth, 1, 1);

        /// <summary>
        /// Applies 2D max pooling with dilation to a feature map and returns a new tensor.
        /// <para>特徴マップにダイレーション付きの 2 次元最大値プーリングを適用し、新しいテンソルとして返します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input feature map of shape <c>[channels, width, height]</c>. / 入力特徴マップ <c>[チャネル, 幅, 高さ]</c>。</param>
        /// <param name="kernelHeight">The window height. / 窓の高さ。</param>
        /// <param name="kernelWidth">The window width. / 窓の幅。</param>
        /// <param name="padding">The padding on each edge. Padded positions never become the maximum. / 各辺のパディング。パディングの位置が最大値になることはありません。</param>
        /// <param name="strideHeight">The stride along the height axis. / 高さ方向のストライド。</param>
        /// <param name="strideWidth">The stride along the width axis. / 幅方向のストライド。</param>
        /// <param name="dilationHeight">The dilation along the height axis. / 高さ方向のダイレーション。</param>
        /// <param name="dilationWidth">The dilation along the width axis. / 幅方向のダイレーション。</param>
        /// <returns>A new tensor of shape <c>[channels, outputWidth, outputHeight]</c>. / 形状 <c>[チャネル, 出力幅, 出力高さ]</c> の新しいテンソル。</returns>
        /// <remarks>
        /// <para>Computes <c>y(c, w, h) = max x(c, w * sw + j * dw - left, h * sh + i * dh - top)</c> over the kernel offsets <c>(i, j)</c> inside the input, so padding acts as −∞ and all-negative inputs are not clamped to 0. The output height is <c>(height + top + bottom - dh * (kernelHeight - 1) - 1) / sh + 1</c>, or 0 if negative, as in <see cref="Convolution2D{T}.OutputHeight(int, Padding2D)"/>; the width is computed likewise. Every window must overlap the input; an output with no channels, zero width, or zero height is empty and is not checked.</para>
        /// <para>Elements are compared in scan order (height outer, width inner) with the ordering of <see cref="XMath.IndexOfMax{T}(ReadOnlyVectorSpan{T})"/>: ties keep the first element, the first <c>NaN</c> propagates, and <c>+0</c> is greater than <c>-0</c>.</para>
        /// <para>入力に重なるカーネル位置 <c>(i, j)</c> について <c>y(c, w, h) = max x(c, w * sw + j * dw - left, h * sh + i * dh - top)</c> を計算します。パディングは −∞ として扱うため、入力がすべて負でも 0 にはなりません。出力の高さは <c>(height + top + bottom - dh * (kernelHeight - 1) - 1) / sh + 1</c>（負なら 0）で、<see cref="Convolution2D{T}.OutputHeight(int, Padding2D)"/> と同じです。幅も同様に求めます。すべての窓が入力と重なる必要があります（出力のチャネル数・幅・高さのいずれかが 0 の場合は空の結果となり、検査しません）。</para>
        /// <para>要素は走査順（高さが外側、幅が内側）に <see cref="XMath.IndexOfMax{T}(ReadOnlyVectorSpan{T})"/> と同じ順序で比較します。同じ値なら先頭の要素を選び、最初の <c>NaN</c> が伝播し、<c>+0</c> は <c>-0</c> より大きいものとして扱います。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException">A kernel size, stride, or dilation is less than 1, or a padding value is negative. / カーネルサイズ、ストライド、ダイレーションのいずれかが 1 未満、またはパディングが負の場合。</exception>
        /// <exception cref="ArgumentException">A pooling window does not overlap the input. / 入力と重ならない窓がある場合。</exception>
        /// <exception cref="OverflowException">The output element count exceeds <see cref="int.MaxValue"/>. / 出力の要素数が <see cref="int.MaxValue"/> を超える場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static Tensor<T> MaxPool2D<T>(ReadOnlyTensorSpan<T> x, int kernelHeight, int kernelWidth, Padding2D padding,
            int strideHeight, int strideWidth, int dilationHeight, int dilationWidth)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var shape = PoolingGeometry.Create<T>(x.Rows, x.Columns, x.MatrixCount, kernelHeight, kernelWidth, padding,
                strideHeight, strideWidth, dilationHeight, dilationWidth);
            var result = new Tensor<T>(shape.Channels, shape.OutWidth, shape.OutHeight);
            MaxPoolCore(x, shape, result);
            return result;
        }

        /// <summary>
        /// Applies 2D max pooling to a feature map and writes the result into <paramref name="destination"/>.
        /// <para>特徴マップに 2 次元の最大値プーリングを適用し、結果を <paramref name="destination"/> に書き込みます。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input feature map of shape <c>[channels, width, height]</c>. / 入力特徴マップ <c>[チャネル, 幅, 高さ]</c>。</param>
        /// <param name="kernelHeight">The window height. / 窓の高さ。</param>
        /// <param name="kernelWidth">The window width. / 窓の幅。</param>
        /// <param name="padding">The padding on each edge. Padded positions never become the maximum. / 各辺のパディング。パディングの位置が最大値になることはありません。</param>
        /// <param name="strideHeight">The stride along the height axis. / 高さ方向のストライド。</param>
        /// <param name="strideWidth">The stride along the width axis. / 幅方向のストライド。</param>
        /// <param name="destination">The output tensor span of shape <c>[channels, outputWidth, outputHeight]</c>. Must not overlap <paramref name="x"/>. / 出力先テンソルスパン <c>[チャネル, 出力幅, 出力高さ]</c>。<paramref name="x"/> と重複してはなりません。</param>
        /// <returns><paramref name="destination"/>. / <paramref name="destination"/>。</returns>
        /// <remarks>
        /// <para>Equivalent to the overload with dilations of 1.</para>
        /// <para>ダイレーションを 1 としたオーバーロードと同じです。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException">A kernel size or stride is less than 1, or a padding value is negative. / カーネルサイズまたはストライドが 1 未満、あるいはパディングが負の場合。</exception>
        /// <exception cref="ArgumentException">A pooling window does not overlap the input, the destination shape does not match, or <paramref name="destination"/> overlaps <paramref name="x"/>. / 入力と重ならない窓がある場合、出力先の形状が一致しない場合、または <paramref name="destination"/> が <paramref name="x"/> と重複する場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static TensorSpan<T> MaxPool2D<T>(ReadOnlyTensorSpan<T> x, int kernelHeight, int kernelWidth, Padding2D padding,
            int strideHeight, int strideWidth, TensorSpan<T> destination)
            where T : unmanaged, IFloatingPointIeee754<T> =>
            XMath.MaxPool2D(x, kernelHeight, kernelWidth, padding, strideHeight, strideWidth, 1, 1, destination);

        /// <summary>
        /// Applies 2D max pooling with dilation to a feature map and writes the result into <paramref name="destination"/>.
        /// <para>特徴マップにダイレーション付きの 2 次元最大値プーリングを適用し、結果を <paramref name="destination"/> に書き込みます。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input feature map of shape <c>[channels, width, height]</c>. / 入力特徴マップ <c>[チャネル, 幅, 高さ]</c>。</param>
        /// <param name="kernelHeight">The window height. / 窓の高さ。</param>
        /// <param name="kernelWidth">The window width. / 窓の幅。</param>
        /// <param name="padding">The padding on each edge. Padded positions never become the maximum. / 各辺のパディング。パディングの位置が最大値になることはありません。</param>
        /// <param name="strideHeight">The stride along the height axis. / 高さ方向のストライド。</param>
        /// <param name="strideWidth">The stride along the width axis. / 幅方向のストライド。</param>
        /// <param name="dilationHeight">The dilation along the height axis. / 高さ方向のダイレーション。</param>
        /// <param name="dilationWidth">The dilation along the width axis. / 幅方向のダイレーション。</param>
        /// <param name="destination">The output tensor span of shape <c>[channels, outputWidth, outputHeight]</c>. Must not overlap <paramref name="x"/>. / 出力先テンソルスパン <c>[チャネル, 出力幅, 出力高さ]</c>。<paramref name="x"/> と重複してはなりません。</param>
        /// <returns><paramref name="destination"/>. / <paramref name="destination"/>。</returns>
        /// <remarks>
        /// <para>Computes the same values as <see cref="MaxPool2D{T}(ReadOnlyTensorSpan{T}, int, int, Padding2D, int, int, int, int)"/>.</para>
        /// <para><see cref="MaxPool2D{T}(ReadOnlyTensorSpan{T}, int, int, Padding2D, int, int, int, int)"/> と同じ値を計算します。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException">A kernel size, stride, or dilation is less than 1, or a padding value is negative. / カーネルサイズ、ストライド、ダイレーションのいずれかが 1 未満、またはパディングが負の場合。</exception>
        /// <exception cref="ArgumentException">A pooling window does not overlap the input, the destination shape does not match, or <paramref name="destination"/> overlaps <paramref name="x"/>. / 入力と重ならない窓がある場合、出力先の形状が一致しない場合、または <paramref name="destination"/> が <paramref name="x"/> と重複する場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static TensorSpan<T> MaxPool2D<T>(ReadOnlyTensorSpan<T> x, int kernelHeight, int kernelWidth, Padding2D padding,
            int strideHeight, int strideWidth, int dilationHeight, int dilationWidth, TensorSpan<T> destination)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var shape = PoolingGeometry.Create<T>(x.Rows, x.Columns, x.MatrixCount, kernelHeight, kernelWidth, padding,
                strideHeight, strideWidth, dilationHeight, dilationWidth);
            RequirePoolingDestination(x, shape, destination);
            MaxPoolCore(x, shape, destination);
            return destination;
        }

        /// <summary>
        /// Applies 2D average pooling to a feature map and returns a new tensor.
        /// <para>特徴マップに 2 次元の平均値プーリングを適用し、新しいテンソルとして返します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input feature map of shape <c>[channels, width, height]</c>. / 入力特徴マップ <c>[チャネル, 幅, 高さ]</c>。</param>
        /// <param name="kernelHeight">The window height. / 窓の高さ。</param>
        /// <param name="kernelWidth">The window width. / 窓の幅。</param>
        /// <param name="padding">The zero-padding on each edge. / 各辺のゼロパディング。</param>
        /// <param name="strideHeight">The stride along the height axis. / 高さ方向のストライド。</param>
        /// <param name="strideWidth">The stride along the width axis. / 幅方向のストライド。</param>
        /// <param name="countIncludePad"><see langword="true"/> to divide by the full window size including padding; <see langword="false"/> to divide by the number of input elements in the window. / パディングを含む窓全体の大きさで割る場合は <see langword="true"/>、窓内の入力要素の数で割る場合は <see langword="false"/>。</param>
        /// <returns>A new tensor of shape <c>[channels, outputWidth, outputHeight]</c>. / 形状 <c>[チャネル, 出力幅, 出力高さ]</c> の新しいテンソル。</returns>
        /// <remarks>
        /// <para>Adds <c>x(c, w * sw + j - left, h * sh + i - top)</c> over the kernel offsets <c>(i, j)</c> inside the input in scan order (height outer, width inner), then divides by <c>kernelHeight * kernelWidth</c> if <paramref name="countIncludePad"/> is <see langword="true"/>, or by the number of those offsets otherwise. The output size follows <see cref="Convolution2D{T}.OutputHeight(int, Padding2D)"/> with dilations of 1. Every window must overlap the input, so the divisor is never 0; an output with no channels, zero width, or zero height is empty and is not checked. For finite inputs whose window sum overflows, the window is summed again with the elements scaled by a power of two, as in <see cref="XMath.Mean{T}(ReadOnlyVectorSpan{T})"/>, so the result stays finite whenever the mean is representable. Because the elements are scaled, tiny elements near the subnormal range may then be rounded or become 0.</para>
        /// <para>入力に重なるカーネル位置 <c>(i, j)</c> について <c>x(c, w * sw + j - left, h * sh + i - top)</c> を走査順（高さが外側、幅が内側）に加え、<paramref name="countIncludePad"/> が <see langword="true"/> なら <c>kernelHeight * kernelWidth</c>、<see langword="false"/> なら重なる位置の数で割ります。出力の大きさはダイレーションを 1 とした <see cref="Convolution2D{T}.OutputHeight(int, Padding2D)"/> と同じです。すべての窓が入力と重なる必要があるため、分母が 0 になることはありません（出力のチャネル数・幅・高さのいずれかが 0 の場合は空の結果となり、検査しません）。窓内の和だけがオーバーフローした場合は <see cref="XMath.Mean{T}(ReadOnlyVectorSpan{T})"/> と同じく要素を 2 のべき乗で縮尺して足し直すため、有限な入力の平均は表現できる限り有限になります。要素を縮尺するため、この場合は非正規化数付近の微小な要素が丸められたり 0 になったりすることがあります。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException">A kernel size or stride is less than 1, or a padding value is negative. / カーネルサイズまたはストライドが 1 未満、あるいはパディングが負の場合。</exception>
        /// <exception cref="ArgumentException">A pooling window does not overlap the input. / 入力と重ならない窓がある場合。</exception>
        /// <exception cref="OverflowException">The output element count exceeds <see cref="int.MaxValue"/>. / 出力の要素数が <see cref="int.MaxValue"/> を超える場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static Tensor<T> AveragePool2D<T>(ReadOnlyTensorSpan<T> x, int kernelHeight, int kernelWidth, Padding2D padding,
            int strideHeight, int strideWidth, bool countIncludePad)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var shape = PoolingGeometry.Create<T>(x.Rows, x.Columns, x.MatrixCount, kernelHeight, kernelWidth, padding,
                strideHeight, strideWidth, 1, 1);
            var result = new Tensor<T>(shape.Channels, shape.OutWidth, shape.OutHeight);
            PoolingKernels.Average(x, shape, countIncludePad, result);
            return result;
        }

        /// <summary>
        /// Applies 2D average pooling to a feature map and writes the result into <paramref name="destination"/>.
        /// <para>特徴マップに 2 次元の平均値プーリングを適用し、結果を <paramref name="destination"/> に書き込みます。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input feature map of shape <c>[channels, width, height]</c>. / 入力特徴マップ <c>[チャネル, 幅, 高さ]</c>。</param>
        /// <param name="kernelHeight">The window height. / 窓の高さ。</param>
        /// <param name="kernelWidth">The window width. / 窓の幅。</param>
        /// <param name="padding">The zero-padding on each edge. / 各辺のゼロパディング。</param>
        /// <param name="strideHeight">The stride along the height axis. / 高さ方向のストライド。</param>
        /// <param name="strideWidth">The stride along the width axis. / 幅方向のストライド。</param>
        /// <param name="countIncludePad"><see langword="true"/> to divide by the full window size including padding; <see langword="false"/> to divide by the number of input elements in the window. / パディングを含む窓全体の大きさで割る場合は <see langword="true"/>、窓内の入力要素の数で割る場合は <see langword="false"/>。</param>
        /// <param name="destination">The output tensor span of shape <c>[channels, outputWidth, outputHeight]</c>. Must not overlap <paramref name="x"/>. / 出力先テンソルスパン <c>[チャネル, 出力幅, 出力高さ]</c>。<paramref name="x"/> と重複してはなりません。</param>
        /// <returns><paramref name="destination"/>. / <paramref name="destination"/>。</returns>
        /// <remarks>
        /// <para>Computes the same values as <see cref="AveragePool2D{T}(ReadOnlyTensorSpan{T}, int, int, Padding2D, int, int, bool)"/>.</para>
        /// <para><see cref="AveragePool2D{T}(ReadOnlyTensorSpan{T}, int, int, Padding2D, int, int, bool)"/> と同じ値を計算します。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException">A kernel size or stride is less than 1, or a padding value is negative. / カーネルサイズまたはストライドが 1 未満、あるいはパディングが負の場合。</exception>
        /// <exception cref="ArgumentException">A pooling window does not overlap the input, the destination shape does not match, or <paramref name="destination"/> overlaps <paramref name="x"/>. / 入力と重ならない窓がある場合、出力先の形状が一致しない場合、または <paramref name="destination"/> が <paramref name="x"/> と重複する場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static TensorSpan<T> AveragePool2D<T>(ReadOnlyTensorSpan<T> x, int kernelHeight, int kernelWidth, Padding2D padding,
            int strideHeight, int strideWidth, bool countIncludePad, TensorSpan<T> destination)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var shape = PoolingGeometry.Create<T>(x.Rows, x.Columns, x.MatrixCount, kernelHeight, kernelWidth, padding,
                strideHeight, strideWidth, 1, 1);
            RequirePoolingDestination(x, shape, destination);
            PoolingKernels.Average(x, shape, countIncludePad, destination);
            return destination;
        }

        /// <summary>
        /// Computes the maximum of each channel over all spatial positions and returns a new vector.
        /// <para>各チャネルの全空間位置にわたる最大値を計算し、新しいベクトルとして返します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input feature map of shape <c>[channels, width, height]</c>. / 入力特徴マップ <c>[チャネル, 幅, 高さ]</c>。</param>
        /// <returns>A new vector of length <c>channels</c>. / 長さがチャネル数の新しいベクトル。</returns>
        /// <remarks>
        /// <para>Returns the same values as <c>MaxPool2D</c> with a window that covers the whole feature map, including the ordering of ties, <c>NaN</c>, and signed zeros.</para>
        /// <para>特徴マップ全体を 1 つの窓とする <c>MaxPool2D</c> と同じ値を返します。同値・<c>NaN</c>・符号付きゼロの扱いも同様です。</para>
        /// </remarks>
        /// <exception cref="ArgumentException"><paramref name="x"/> has a width or height of 0. / <paramref name="x"/> の幅または高さが 0 の場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static Vector<T> GlobalMaxPool2D<T>(ReadOnlyTensorSpan<T> x)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var shape = PoolingGeometry.Global(x.Rows, x.Columns, x.MatrixCount);
            var result = Vector<T>.Uninitialized(shape.Channels);
            MaxPoolCore(x, shape, AsColumnTensor<T>(result));
            return result;
        }

        /// <summary>
        /// Computes the maximum of each channel over all spatial positions and writes the result into <paramref name="destination"/>.
        /// <para>各チャネルの全空間位置にわたる最大値を計算し、<paramref name="destination"/> に書き込みます。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input feature map of shape <c>[channels, width, height]</c>. / 入力特徴マップ <c>[チャネル, 幅, 高さ]</c>。</param>
        /// <param name="destination">The output vector span of length <c>channels</c>. Must not overlap <paramref name="x"/>. / 長さがチャネル数の出力先。<paramref name="x"/> と重複してはなりません。</param>
        /// <returns><paramref name="destination"/>. / <paramref name="destination"/>。</returns>
        /// <remarks>
        /// <para>Computes the same values as <see cref="GlobalMaxPool2D{T}(ReadOnlyTensorSpan{T})"/>.</para>
        /// <para><see cref="GlobalMaxPool2D{T}(ReadOnlyTensorSpan{T})"/> と同じ値を計算します。</para>
        /// </remarks>
        /// <exception cref="ArgumentException"><paramref name="x"/> has a width or height of 0, the length of <paramref name="destination"/> is not <c>channels</c>, or <paramref name="destination"/> overlaps <paramref name="x"/>. / <paramref name="x"/> の幅または高さが 0 の場合、<paramref name="destination"/> の長さがチャネル数と一致しない場合、または <paramref name="destination"/> が <paramref name="x"/> と重複する場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static VectorSpan<T> GlobalMaxPool2D<T>(ReadOnlyTensorSpan<T> x, VectorSpan<T> destination)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var shape = PoolingGeometry.Global(x.Rows, x.Columns, x.MatrixCount);
            RequireGlobalDestination(x, shape, destination);
            MaxPoolCore(x, shape, AsColumnTensor(destination));
            return destination;
        }

        /// <summary>
        /// Computes the mean of each channel over all spatial positions and returns a new vector.
        /// <para>各チャネルの全空間位置にわたる平均を計算し、新しいベクトルとして返します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input feature map of shape <c>[channels, width, height]</c>. / 入力特徴マップ <c>[チャネル, 幅, 高さ]</c>。</param>
        /// <returns>A new vector of length <c>channels</c>. / 長さがチャネル数の新しいベクトル。</returns>
        /// <remarks>
        /// <para>Returns the same values as <see cref="XMath.RowMeans{T}(ReadOnlyMatrixSpan{T})"/> applied to the feature map viewed as a <c>[channels × (width * height)]</c> matrix.</para>
        /// <para>特徴マップを <c>[チャネル × (幅 * 高さ)]</c> の行列とみなして <see cref="XMath.RowMeans{T}(ReadOnlyMatrixSpan{T})"/> を適用した値と一致します。</para>
        /// </remarks>
        /// <exception cref="ArgumentException"><paramref name="x"/> has a width or height of 0. / <paramref name="x"/> の幅または高さが 0 の場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static Vector<T> GlobalAveragePool2D<T>(ReadOnlyTensorSpan<T> x)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var shape = PoolingGeometry.Global(x.Rows, x.Columns, x.MatrixCount);
            var result = Vector<T>.Uninitialized(shape.Channels);
            GlobalAverageCore(x, result);
            return result;
        }

        /// <summary>
        /// Computes the mean of each channel over all spatial positions and writes the result into <paramref name="destination"/>.
        /// <para>各チャネルの全空間位置にわたる平均を計算し、<paramref name="destination"/> に書き込みます。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see cref="float"/> or <see cref="double"/>). / 浮動小数点の要素型（<see cref="float"/> または <see cref="double"/>）。</typeparam>
        /// <param name="x">The input feature map of shape <c>[channels, width, height]</c>. / 入力特徴マップ <c>[チャネル, 幅, 高さ]</c>。</param>
        /// <param name="destination">The output vector span of length <c>channels</c>. Must not overlap <paramref name="x"/>. / 長さがチャネル数の出力先。<paramref name="x"/> と重複してはなりません。</param>
        /// <returns><paramref name="destination"/>. / <paramref name="destination"/>。</returns>
        /// <remarks>
        /// <para>Computes the same values as <see cref="GlobalAveragePool2D{T}(ReadOnlyTensorSpan{T})"/>.</para>
        /// <para><see cref="GlobalAveragePool2D{T}(ReadOnlyTensorSpan{T})"/> と同じ値を計算します。</para>
        /// </remarks>
        /// <exception cref="ArgumentException"><paramref name="x"/> has a width or height of 0, the length of <paramref name="destination"/> is not <c>channels</c>, or <paramref name="destination"/> overlaps <paramref name="x"/>. / <paramref name="x"/> の幅または高さが 0 の場合、<paramref name="destination"/> の長さがチャネル数と一致しない場合、または <paramref name="destination"/> が <paramref name="x"/> と重複する場合。</exception>
        /// <exception cref="NotSupportedException"><typeparamref name="T"/> is neither <see cref="float"/> nor <see cref="double"/>. / <typeparamref name="T"/> が <see cref="float"/> でも <see cref="double"/> でもない場合。</exception>
        [InferenceOverloads]
        public static VectorSpan<T> GlobalAveragePool2D<T>(ReadOnlyTensorSpan<T> x, VectorSpan<T> destination)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            Guard.RequireElementType<T>();
            var shape = PoolingGeometry.Global(x.Rows, x.Columns, x.MatrixCount);
            RequireGlobalDestination(x, shape, destination);
            GlobalAverageCore(x, destination);
            return destination;
        }
    }

    internal static unsafe void MaxPoolCore<T>(ReadOnlyTensorSpan<T> x, in PoolingGeometry shape, TensorSpan<T> destination)
        where T : unmanaged, IFloatingPointIeee754<T> =>
        PoolingKernels.Max<T, NoIndex>(x, shape, destination, null);

    // チャネル方向の要素が連続でないビューや行列として並べられないビューは詰め直してから、密な行列として XMath.RowMeans に渡す
    private static void GlobalAverageCore<T>(ReadOnlyTensorSpan<T> x, VectorSpan<T> destination)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        if (destination.IsEmpty)
        {
            return;
        }

        if (x.TryAsMatrix(out var matrix) && (x.Rows <= 1 || matrix.RowStride == 1))
        {
            XMath.RowMeans(matrix, destination);
            return;
        }

        int columns = x.Columns * x.MatrixCount, length = checked(x.Rows * columns);
        T[] packed = ArrayPool<T>.Shared.Rent(length);
        try
        {
            x.CopyTo(new TensorSpan<T>(packed.AsSpan(0, length), x.Rows, x.Columns, x.MatrixCount));
            XMath.RowMeans(new ReadOnlyMatrixSpan<T>(packed.AsSpan(0, length), x.Rows, columns), destination);
        }
        finally
        {
            ArrayPool<T>.Shared.Return(packed);
        }
    }

    private static void RequirePoolingDestination<T>(ReadOnlyTensorSpan<T> x, in PoolingGeometry shape, TensorSpan<T> destination)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        var d = destination.AsReadOnly();
        if (d.Rows != shape.Channels || d.Columns != shape.OutWidth || d.MatrixCount != shape.OutHeight)
        {
            throw new ArgumentException(
                $"The destination must be [{shape.Channels}, {shape.OutWidth}, {shape.OutHeight}] but is [{d.Rows}, {d.Columns}, {d.MatrixCount}].",
                nameof(destination));
        }

        if (x.Data.Overlaps(d.Data))
        {
            throw new ArgumentException("The destination must not overlap the input.", nameof(destination));
        }
    }

    private static void RequireGlobalDestination<T>(ReadOnlyTensorSpan<T> x, in PoolingGeometry shape, VectorSpan<T> destination)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        Guard.RequireLength(shape.Channels, destination.Length, nameof(destination));
        if (x.Data.Overlaps(destination.AsReadOnly().Data))
        {
            throw new ArgumentException("The destination must not overlap the input.", nameof(destination));
        }
    }

    // 長さ C のベクトルを [C, 1, 1] のテンソルとして参照する
    private static TensorSpan<T> AsColumnTensor<T>(VectorSpan<T> vector)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        var v = vector.AsReadOnly();
        return new TensorSpan<T>(ref Unsafe.AsRef(in v.Reference), v.Length, 1, 1, v.Stride, 0, 0);
    }
}
