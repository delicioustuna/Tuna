using System.Numerics;

namespace Tuna;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;

public static partial class XMath
{
    /// <summary>
    /// Returns a new vector containing the elements of <paramref name="x"/> at the specified indices.
    /// <para><paramref name="x"/> から指定したインデックスの要素を集めた新しいベクトルを返します。</para>
    /// </summary>
    /// <typeparam name="T">The element type. / 要素型。</typeparam>
    /// <param name="x">The source vector. / 要素を集める元のベクトル。</param>
    /// <param name="indices">The zero-based indices into <paramref name="x"/> in output order. / 出力順に並べた <paramref name="x"/> の 0 始まりのインデックス。</param>
    /// <returns>A new vector whose element <c>i</c> is <c>x[indices[i]]</c>. / 要素 <c>i</c> が <c>x[indices[i]]</c> である新しいベクトル。</returns>
    /// <remarks>
    /// <para>Indices may repeat and appear in any order. An empty index span returns an empty vector.</para>
    /// <para>インデックスは重複してもよく、順序も任意です。インデックスが空の場合は長さ 0 のベクトルを返します。</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">An index is negative or not less than the length of <paramref name="x"/>. / インデックスが負、または <paramref name="x"/> の長さ以上の場合。</exception>
    [InferenceOverloads]
    public static Vector<T> Gather<T>(ReadOnlyVectorSpan<T> x, ReadOnlySpan<int> indices)
        where T : unmanaged, INumberBase<T>
    {
        var result = Vector<T>.Uninitialized(indices.Length);
        StridedKernels.Gather(x, indices, result);
        return result;
    }

    /// <summary>
    /// Copies the elements of <paramref name="x"/> at the specified indices to <paramref name="destination"/>.
    /// <para><paramref name="x"/> から指定したインデックスの要素を集め、<paramref name="destination"/> に書き込みます。</para>
    /// </summary>
    /// <typeparam name="T">The element type. / 要素型。</typeparam>
    /// <param name="x">The source vector. / 要素を集める元のベクトル。</param>
    /// <param name="indices">The zero-based indices into <paramref name="x"/> in output order. / 出力順に並べた <paramref name="x"/> の 0 始まりのインデックス。</param>
    /// <param name="destination">The destination whose element <c>i</c> receives <c>x[indices[i]]</c>. / 要素 <c>i</c> に <c>x[indices[i]]</c> を書き込む出力先。</param>
    /// <returns><paramref name="destination"/>. / <paramref name="destination"/>。</returns>
    /// <remarks>
    /// <para>Indices may repeat and appear in any order. All arguments are validated before any element is written, so <paramref name="destination"/> is unchanged when an exception is thrown. <paramref name="destination"/> must not overlap <paramref name="x"/> or <paramref name="indices"/>.</para>
    /// <para>インデックスは重複してもよく、順序も任意です。書き込みの前にすべての引数を検証するため、例外時に <paramref name="destination"/> は変更されません。<paramref name="destination"/> は <paramref name="x"/> とも <paramref name="indices"/> とも重なってはいけません。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The length of <paramref name="destination"/> differs from that of <paramref name="indices"/>, or <paramref name="destination"/> overlaps <paramref name="x"/> or <paramref name="indices"/>. / <paramref name="destination"/> の長さが <paramref name="indices"/> と異なる場合、または <paramref name="destination"/> が <paramref name="x"/> か <paramref name="indices"/> と重なる場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">An index is negative or not less than the length of <paramref name="x"/>. / インデックスが負、または <paramref name="x"/> の長さ以上の場合。</exception>
    [InferenceOverloads]
    public static VectorSpan<T> Gather<T>(ReadOnlyVectorSpan<T> x, ReadOnlySpan<int> indices, VectorSpan<T> destination)
        where T : unmanaged, INumberBase<T>
    {
        StridedKernels.Gather(x, indices, destination);
        return destination;
    }
}
