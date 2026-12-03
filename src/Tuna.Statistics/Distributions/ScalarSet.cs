using System.Numerics;

namespace Tuna.Statistics.Distributions;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;

/// <summary>
/// Represents a shared scalar or a read-only vector containing one scalar per point.
/// <para>全点で共通のスカラー、または点ごとのスカラーを格納する読み取り専用ベクトルを表します。</para>
/// </summary>
/// <typeparam name="T">The element type. / 要素型。</typeparam>
/// <remarks>
/// <para>A number is shared by all points, and a vector supplies one element per point in order. The default value represents a shared zero. This is the counterpart of <see cref="Tuna.Differentiation.ScalarSetNode{T}"/> for the batch evaluation methods that do not record gradients.</para>
/// <para>数値を渡すと全点で共通の値として、ベクトルを渡すと入力順に各点へ要素を 1 つずつ対応させて使います。既定値は全点で共通の 0 です。勾配を記録しない一括評価メソッドで、<see cref="Tuna.Differentiation.ScalarSetNode{T}"/> に対応する型です。</para>
/// </remarks>
public readonly ref struct ScalarSet<T> where T : unmanaged, INumberBase<T>
{
    private readonly ReadOnlyVectorSpan<T> values;
    private readonly T shared;
    private readonly bool perPoint;

    private ScalarSet(T value) => shared = value;

    private ScalarSet(ReadOnlyVectorSpan<T> values)
    {
        this.values = values;
        perPoint = true;
    }

    /// <summary>
    /// Uses a value for all points.
    /// <para>全点で共通の値を使います。</para>
    /// </summary>
    /// <param name="value">The shared value. / 共通の値。</param>
    public static implicit operator ScalarSet<T>(T value) => new(value);

    /// <summary>
    /// Uses one element of a read-only vector view per point.
    /// <para>各点に読み取り専用ベクトルビューの要素を 1 つずつ対応させます。</para>
    /// </summary>
    /// <param name="values">The values, one per point. / 点ごとの値。</param>
    public static implicit operator ScalarSet<T>(ReadOnlyVectorSpan<T> values) => new(values);

    /// <summary>
    /// Uses one element of a vector view per point.
    /// <para>各点にベクトルビューの要素を 1 つずつ対応させます。</para>
    /// </summary>
    /// <param name="values">The values, one per point. / 点ごとの値。</param>
    public static implicit operator ScalarSet<T>(VectorSpan<T> values) => new(values.AsReadOnly());

    /// <summary>
    /// Uses one element of a vector per point.
    /// <para>各点にベクトルの要素を 1 つずつ対応させます。</para>
    /// </summary>
    /// <param name="values">The values, one per point. / 点ごとの値。</param>
    /// <exception cref="ArgumentNullException"><paramref name="values"/> is <see langword="null"/>. / <paramref name="values"/> が <see langword="null"/> の場合。</exception>
    public static implicit operator ScalarSet<T>(Vector<T> values) =>
        new((values ?? throw new ArgumentNullException(nameof(values))).AsVectorSpan().AsReadOnly());

    internal bool IsShared => !perPoint;

    internal T SharedValue => shared;

    internal ReadOnlyVectorSpan<T> Values => values;

    internal T? Shared => perPoint ? null : shared;

    internal T this[int index] => perPoint ? values[index] : shared;
}
