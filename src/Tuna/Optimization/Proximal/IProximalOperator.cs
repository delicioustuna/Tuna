using Tuna.LinearAlgebra;

namespace Tuna.Optimization.Proximal;

/// <summary>
/// Represents a function <c>h</c> with a computable proximal operator, including convex functions, indicator functions of convex sets, and nonconvex penalties.
/// <para>近接写像を計算できる関数 <c>h</c>（凸関数、凸集合の指示関数、および非凸罰則を含む）を表します。</para>
/// </summary>
/// <remarks>
/// <para>The proximal operator is defined as <c>prox_{t·h}(v) = argmin_x [h(x) + ‖x − v‖² / (2t)]</c> for <c>t &gt; 0</c>; for an indicator function it reduces to Euclidean projection onto the set. Implementations must return one global minimizer for every positive finite step, even when <c>h</c> is nonconvex and the minimizer is not unique. <see cref="Apply"/> supports aliasing when <c>v</c> and <c>destination</c> reference the exact same memory region; partially overlapping spans produce undefined results. Implementations that reuse internal scratch buffers are not thread-safe.</para>
/// <para>近接写像は正のステップ幅 <c>t &gt; 0</c> に対して <c>prox_{t·h}(v) = argmin_x [h(x) + ‖x − v‖² / (2t)]</c> で定義され、集合の指示関数ではその集合へのユークリッド射影になります。実装は、<c>h</c> が非凸で最小解が一意でない場合も含め、任意の正の有限なステップ幅に対して大域最小解の 1 つを返す必要があります。<see cref="Apply"/> は入力 <c>v</c> と出力先 <c>destination</c> が完全に同一領域である場合（インプレース）にも対応しますが、部分的な重複時の動作は未定義です。内部の作業用バッファを共有する実装はスレッドセーフではありません。</para>
/// </remarks>
public interface IProximalOperator
{
    /// <summary>
    /// Gets a value indicating whether <c>h</c> is convex.
    /// <para><c>h</c> が凸関数かどうかを取得します。</para>
    /// </summary>
    /// <value><see langword="true"/> (the default) if <c>h</c> is convex; <see langword="false"/> for nonconvex penalties, which <see cref="Fista"/> and <see cref="Admm"/> reject. / <c>h</c> が凸関数の場合は <see langword="true"/>（既定値）。非凸罰則では <see langword="false"/> で、<see cref="Fista"/> と <see cref="Admm"/> はこれを受け付けません。</value>
    /// <remarks>
    /// <para>Use <see cref="Gist"/> to minimize a composite objective whose proximal term is nonconvex.</para>
    /// <para>非凸な近接項を含む複合目的関数の最小化には <see cref="Gist"/> を使用してください。</para>
    /// </remarks>
    bool IsConvex => true;

    /// <summary>
    /// Computes <c>prox_{step·h}(v)</c> and writes the result to <paramref name="destination"/>.
    /// <para><c>prox_{step·h}(v)</c> を計算し、<paramref name="destination"/> に書き込みます。</para>
    /// </summary>
    /// <param name="v">The input point. / 入力点。</param>
    /// <param name="step">The positive finite proximal step parameter <c>t</c>. / 正の有限なステップ幅 <c>t</c>。</param>
    /// <param name="destination">The destination span with the same length as <paramref name="v"/>. / 結果の書き込み先。<paramref name="v"/> と同じ長さ。</param>
    void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination);

    /// <summary>
    /// Evaluates the function <c>h</c> at the specified point.
    /// <para>指定した点で関数 <c>h</c> を評価します。</para>
    /// </summary>
    /// <param name="x">The point to evaluate. / 評価点。</param>
    /// <returns>The value <c>h(x)</c>. For set indicators, returns 0 inside the set (within feasibility tolerance) and <see cref="double.PositiveInfinity"/> outside. / 関数値 <c>h(x)</c>。集合の指示関数の場合は集合内（丸め誤差の許容範囲を含む）で 0、集合外で <see cref="double.PositiveInfinity"/>。</returns>
    double Evaluate(ReadOnlyVectorSpan<double> x);
}
