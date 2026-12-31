using System.Numerics;
using System.Runtime.CompilerServices;

namespace Tuna.Differentiation;

public static partial class XMathExtensions
{
    extension(XMath)
    {
        /// <summary>
        /// Computes the angle <c>atan2(y, x)</c> and records its partial derivatives.
        /// <para>角度 <c>atan2(y, x)</c> を計算し、偏微分を記録します。</para>
        /// </summary>
        /// <param name="y">The y-coordinate. / y 座標。</param>
        /// <param name="x">The x-coordinate. / x 座標。</param>
        /// <returns>A scalar node holding <c>atan2(y, x)</c>. / <c>atan2(y, x)</c> を格納したスカラーノード。</returns>
        /// <remarks>
        /// <para>
        /// The value follows <c>XMath.Atan2&lt;double&gt;</c>. For finite pairs other than the origin, the partial derivatives are <c>x / (x² + y²)</c> with respect to <paramref name="y"/> and <c>-y / (x² + y²)</c> with respect to <paramref name="x"/>, computed with rescaling so that <c>x² + y²</c> neither overflows nor underflows.
        /// On the negative x-axis (<c>x &lt; 0</c>, <c>y = ±0</c>), where the principal value is discontinuous, the same locally continuous branch gradient <c>(∂/∂y, ∂/∂x) = (1 / x, 0)</c> is used.
        /// Both partials are zero at the origin, where <c>atan2</c> is not differentiable, and when either input is infinite and neither is NaN, where the partials tend to zero. If either input is NaN, both partials are NaN.
        /// </para>
        /// <para>
        /// 値は <c>XMath.Atan2&lt;double&gt;</c> と同じです。原点以外の有限の組では、<paramref name="y"/> についての偏微分は <c>x / (x² + y²)</c>、<paramref name="x"/> についての偏微分は <c>-y / (x² + y²)</c> で、<c>x² + y²</c> がオーバーフロー・アンダーフローしないようにスケールを正規化して計算します。
        /// 角度の主値が不連続になる負の x 軸上（<c>x &lt; 0</c>、<c>y = ±0</c>）でも、角度を局所的に連続につないだ場合の勾配 <c>(∂/∂y, ∂/∂x) = (1 / x, 0)</c> を採用します。
        /// <c>atan2</c> が微分可能でない原点と、どちらかが無限大でどちらも NaN でない組（偏微分は 0 に近づきます）では、両方の偏微分を 0 とします。どちらかが NaN の場合は、両方の偏微分を NaN とします。
        /// </para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if either node belongs to a stale generation, the nodes belong to different tapes, or the tape's backward pass has completed. / 世代が古い、異なるテープに属している、または逆伝播を完了したテープへ記録しようとした場合。</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static ScalarNode Atan2(ScalarNode y, ScalarNode x)
        {
            double a = y.Value, b = x.Value;
            double value = XMath.Atan2(a, b);
            if (y.Tape is null && x.Tape is null)
            {
                return new(value);
            }

            double dy = y.Tape is null ? 0 : Atan2FirstDerivative<double>.Invoke(a, b);
            double dx = x.Tape is null ? 0 : Atan2SecondDerivative<double>.Invoke(a, b);
            return ScalarNode.Binary(value, y, dy, x, dx);
        }

        /// <summary>
        /// Computes <c>atan2(y[i], x[i])</c> elementwise for two vectors.
        /// <para>2 つのベクトルの要素ごとに <c>atan2(y[i], x[i])</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="y">The vector node of y-coordinates. / y 座標のベクトルノード。</param>
        /// <param name="x">The vector node of x-coordinates. / x 座標のベクトルノード。</param>
        /// <returns>A vector node holding the elementwise results. / 各要素の計算結果を格納したベクトルノード。</returns>
        /// <remarks>
        /// <para>Each element follows the derivative rules of <c>Atan2(ScalarNode, ScalarNode)</c>.</para>
        /// <para>各要素の偏微分は <c>Atan2(ScalarNode, ScalarNode)</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="ArgumentException">The input lengths differ. / 入力の長さが一致しない場合。</exception>
        /// <exception cref="InvalidOperationException">Thrown if either node is uninitialized or stale, the nodes belong to different tapes, or the tape's backward pass has completed. / ノードが未初期化または世代が古い、異なるテープに属している、あるいは逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> Atan2<T>(VectorNode<T> y, VectorNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => BinaryCore(y, x, ArrayOperation.Atan2);

        /// <summary>
        /// Computes <c>atan2(y[i,j], x[i,j])</c> elementwise for two matrices.
        /// <para>2 つの行列の要素ごとに <c>atan2(y[i,j], x[i,j])</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="y">The matrix node of y-coordinates. / y 座標の行列ノード。</param>
        /// <param name="x">The matrix node of x-coordinates. / x 座標の行列ノード。</param>
        /// <returns>A matrix node holding the elementwise results. / 各要素の計算結果を格納した行列ノード。</returns>
        /// <remarks>
        /// <para>Each element follows the derivative rules of <c>Atan2(ScalarNode, ScalarNode)</c>.</para>
        /// <para>各要素の偏微分は <c>Atan2(ScalarNode, ScalarNode)</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="ArgumentException">The input shapes differ. / 入力の形状が一致しない場合。</exception>
        /// <exception cref="InvalidOperationException">Thrown if either node is uninitialized or stale, the nodes belong to different tapes, or the tape's backward pass has completed. / ノードが未初期化または世代が古い、異なるテープに属している、あるいは逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static MatrixNode<T> Atan2<T>(MatrixNode<T> y, MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => BinaryCore(y, x, ArrayOperation.Atan2);

        /// <summary>
        /// Computes <c>atan2(y[i], x)</c> for each element of a vector, with a shared x-coordinate.
        /// <para>ベクトルの要素ごとに、共通の x 座標で <c>atan2(y[i], x)</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="y">The vector node of y-coordinates. / y 座標のベクトルノード。</param>
        /// <param name="x">The shared scalar node of the x-coordinate. / 各要素に共通の x 座標のスカラーノード。</param>
        /// <returns>A vector node holding the elementwise results. / 各要素の計算結果を格納したベクトルノード。</returns>
        /// <remarks>
        /// <para>The scalar is rounded to <typeparamref name="T"/> for evaluation. Each element follows the derivative rules of <c>Atan2(ScalarNode, ScalarNode)</c>.</para>
        /// <para>スカラーは <typeparamref name="T"/> へ丸めて評価します。各要素の偏微分は <c>Atan2(ScalarNode, ScalarNode)</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if either node is uninitialized or stale, the nodes belong to different tapes, or the tape's backward pass has completed. / ノードが未初期化または世代が古い、異なるテープに属している、あるいは逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> Atan2<T>(VectorNode<T> y, ScalarNode x) where T : unmanaged, IFloatingPointIeee754<T>
            => ScalarCore(y, x, ArrayOperation.Atan2Scalar);

        /// <summary>
        /// Computes <c>atan2(y[i,j], x)</c> for each element of a matrix, with a shared x-coordinate.
        /// <para>行列の要素ごとに、共通の x 座標で <c>atan2(y[i,j], x)</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="y">The matrix node of y-coordinates. / y 座標の行列ノード。</param>
        /// <param name="x">The shared scalar node of the x-coordinate. / 各要素に共通の x 座標のスカラーノード。</param>
        /// <returns>A matrix node holding the elementwise results. / 各要素の計算結果を格納した行列ノード。</returns>
        /// <remarks>
        /// <para>The scalar is rounded to <typeparamref name="T"/> for evaluation. Each element follows the derivative rules of <c>Atan2(ScalarNode, ScalarNode)</c>.</para>
        /// <para>スカラーは <typeparamref name="T"/> へ丸めて評価します。各要素の偏微分は <c>Atan2(ScalarNode, ScalarNode)</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if either node is uninitialized or stale, the nodes belong to different tapes, or the tape's backward pass has completed. / ノードが未初期化または世代が古い、異なるテープに属している、あるいは逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static MatrixNode<T> Atan2<T>(MatrixNode<T> y, ScalarNode x) where T : unmanaged, IFloatingPointIeee754<T>
            => ScalarCore(y, x, ArrayOperation.Atan2Scalar);

        /// <summary>
        /// Computes <c>atan2(y, x[i])</c> for each element of a vector, with a shared y-coordinate.
        /// <para>ベクトルの要素ごとに、共通の y 座標で <c>atan2(y, x[i])</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="y">The shared scalar node of the y-coordinate. / 各要素に共通の y 座標のスカラーノード。</param>
        /// <param name="x">The vector node of x-coordinates. / x 座標のベクトルノード。</param>
        /// <returns>A vector node holding the elementwise results. / 各要素の計算結果を格納したベクトルノード。</returns>
        /// <remarks>
        /// <para>The scalar is rounded to <typeparamref name="T"/> for evaluation. Each element follows the derivative rules of <c>Atan2(ScalarNode, ScalarNode)</c>.</para>
        /// <para>スカラーは <typeparamref name="T"/> へ丸めて評価します。各要素の偏微分は <c>Atan2(ScalarNode, ScalarNode)</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if either node is uninitialized or stale, the nodes belong to different tapes, or the tape's backward pass has completed. / ノードが未初期化または世代が古い、異なるテープに属している、あるいは逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static VectorNode<T> Atan2<T>(ScalarNode y, VectorNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ScalarCore(x, y, ArrayOperation.ScalarAtan2);

        /// <summary>
        /// Computes <c>atan2(y, x[i,j])</c> for each element of a matrix, with a shared y-coordinate.
        /// <para>行列の要素ごとに、共通の y 座標で <c>atan2(y, x[i,j])</c> を計算します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="y">The shared scalar node of the y-coordinate. / 各要素に共通の y 座標のスカラーノード。</param>
        /// <param name="x">The matrix node of x-coordinates. / x 座標の行列ノード。</param>
        /// <returns>A matrix node holding the elementwise results. / 各要素の計算結果を格納した行列ノード。</returns>
        /// <remarks>
        /// <para>The scalar is rounded to <typeparamref name="T"/> for evaluation. Each element follows the derivative rules of <c>Atan2(ScalarNode, ScalarNode)</c>.</para>
        /// <para>スカラーは <typeparamref name="T"/> へ丸めて評価します。各要素の偏微分は <c>Atan2(ScalarNode, ScalarNode)</c> と同じ定義に従います。</para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">Thrown if either node is uninitialized or stale, the nodes belong to different tapes, or the tape's backward pass has completed. / ノードが未初期化または世代が古い、異なるテープに属している、あるいは逆伝播を完了したテープへ記録しようとした場合。</exception>
        public static MatrixNode<T> Atan2<T>(ScalarNode y, MatrixNode<T> x) where T : unmanaged, IFloatingPointIeee754<T>
            => ScalarCore(x, y, ArrayOperation.ScalarAtan2);
    }
}
