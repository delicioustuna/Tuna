using System.Buffers;
using System.Numerics;

namespace Tuna;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;

public static partial class XMath
{
    /// <summary>
    /// Computes the summed softmax cross-entropy loss <c>-Σₙ ln softmax(Z[:, n])[t[n]]</c> for integer class labels.
    /// <para>整数クラスラベルに対するソフトマックス交差エントロピーの総和 <c>-Σₙ ln softmax(Z[:, n])[t[n]]</c> を計算します。</para>
    /// </summary>
    /// <typeparam name="T">The floating-point element type. / 要素の浮動小数点数型。</typeparam>
    /// <param name="logits">The class-score matrix where each column corresponds to one sample. / 各列が 1 標本のクラススコアを表す行列。</param>
    /// <param name="labels">The zero-based class index for each sample. / 各標本の 0 始まりのクラスインデックス。</param>
    /// <returns>The sum of the per-sample losses (<c>+∞</c> if a selected log-softmax is <c>-∞</c>, <c>NaN</c> if it is <c>NaN</c>), or zero if there are no samples. / 全標本の損失の和（選択したクラスの対数ソフトマックスが <c>-∞</c> なら <c>+∞</c>、<c>NaN</c> なら <c>NaN</c>）。標本がない場合は 0。</returns>
    /// <remarks>
    /// <para>Evaluates the same numerically stable expression in the same summation order as the automatic differentiation overload for matrix nodes, so the value matches it bit for bit for <see langword="float"/> and <see langword="double"/>. Use this overload when only the value is needed, such as for evaluation or inference.</para>
    /// <para>行列ノード向けの自動微分のオーバーロードと同じ数値安定な式を同じ加算順で評価するため、<see langword="float"/> と <see langword="double"/> では値がビット単位で一致します。評価や推論など値だけが必要な場合に使用します。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The length of <paramref name="labels"/> does not equal the column count of <paramref name="logits"/>. / <paramref name="labels"/> の長さが <paramref name="logits"/> の列数と一致しない場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException">A label is negative or not less than the row count of <paramref name="logits"/>. / ラベルが負、または <paramref name="logits"/> の行数以上の場合。</exception>
    [InferenceOverloads]
    public static T SoftmaxCrossEntropy<T>(ReadOnlyMatrixSpan<T> logits, ReadOnlySpan<int> labels)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        if (labels.Length != logits.Columns)
        {
            throw new ArgumentException("The number of labels must equal the number of columns of the logits.", nameof(labels));
        }

        Differentiation.LossKernels<T>.ValidateLabels(labels, logits.Rows, nameof(labels));
        return LabelCrossEntropy(logits, labels);
    }

    /// <summary>
    /// Computes the softmax cross-entropy loss <c>-ln softmax(z)[t]</c> for a single sample.
    /// <para>単一標本のソフトマックス交差エントロピー <c>-ln softmax(z)[t]</c> を計算します。</para>
    /// </summary>
    /// <typeparam name="T">The floating-point element type. / 要素の浮動小数点数型。</typeparam>
    /// <param name="logits">The class-score vector of the sample. / 標本のクラススコアを表すベクトル。</param>
    /// <param name="label">The zero-based class index. / 0 始まりのクラスインデックス。</param>
    /// <returns>The loss of the sample. / 標本の損失。</returns>
    /// <remarks>
    /// <para>Produces the same value as <see cref="SoftmaxCrossEntropy{T}(ReadOnlyMatrixSpan{T}, ReadOnlySpan{int})"/> with a single-column matrix.</para>
    /// <para>1 列の行列を渡した <see cref="SoftmaxCrossEntropy{T}(ReadOnlyMatrixSpan{T}, ReadOnlySpan{int})"/> と同じ値を返します。</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="label"/> is negative or not less than the length of <paramref name="logits"/>. / <paramref name="label"/> が負、または <paramref name="logits"/> の要素数以上の場合。</exception>
    [InferenceOverloads]
    public static T SoftmaxCrossEntropy<T>(ReadOnlyVectorSpan<T> logits, int label)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        ReadOnlySpan<int> labels = new(in label);
        Differentiation.LossKernels<T>.ValidateLabels(labels, logits.Length, nameof(label));
        return LabelCrossEntropy(logits.AsMatrix(), labels);
    }

    /// <summary>
    /// Computes the summed softmax cross-entropy loss <c>-Σₙ Σₖ T[k, n]·ln softmax(Z[:, n])[k]</c> against target distributions.
    /// <para>目標分布に対するソフトマックス交差エントロピーの総和 <c>-Σₙ Σₖ T[k, n]·ln softmax(Z[:, n])[k]</c> を計算します。</para>
    /// </summary>
    /// <typeparam name="T">The floating-point element type. / 要素の浮動小数点数型。</typeparam>
    /// <param name="logits">The class-score matrix where each column corresponds to one sample. / 各列が 1 標本のクラススコアを表す行列。</param>
    /// <param name="targets">The target distribution matrix with the same shape as <paramref name="logits"/>. / <paramref name="logits"/> と同じ形状の目標分布の行列。</param>
    /// <returns>The sum of the per-sample losses (entries whose target is exactly 0 contribute 0). / 全標本の損失の和（目標値が厳密に 0 の項は 0 とします）。</returns>
    /// <remarks>
    /// <para>Evaluates the same expression in the same summation order as the automatic differentiation overload for matrix nodes, so the value matches it bit for bit for <see langword="float"/> and <see langword="double"/>.</para>
    /// <para>行列ノード向けの自動微分のオーバーロードと同じ式を同じ加算順で評価するため、<see langword="float"/> と <see langword="double"/> では値がビット単位で一致します。</para>
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="targets"/> does not have the same shape as <paramref name="logits"/>. / <paramref name="logits"/> と <paramref name="targets"/> の形状が一致しない場合。</exception>
    [InferenceOverloads]
    public static T SoftmaxCrossEntropy<T>(ReadOnlyMatrixSpan<T> logits, ReadOnlyMatrixSpan<T> targets)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        if (logits.Rows != targets.Rows || logits.Columns != targets.Columns)
        {
            throw new ArgumentException("The targets must have the same shape as the logits.", nameof(targets));
        }

        return TargetCrossEntropy(logits, targets);
    }

    /// <summary>
    /// Computes the softmax cross-entropy loss <c>-Σₖ t[k]·ln softmax(z)[k]</c> for a single sample against a target distribution.
    /// <para>単一標本における目標分布とのソフトマックス交差エントロピー <c>-Σₖ t[k]·ln softmax(z)[k]</c> を計算します。</para>
    /// </summary>
    /// <typeparam name="T">The floating-point element type. / 要素の浮動小数点数型。</typeparam>
    /// <param name="logits">The class-score vector of the sample. / 標本のクラススコアを表すベクトル。</param>
    /// <param name="targets">The target distribution with the same length as <paramref name="logits"/>. / <paramref name="logits"/> と同じ長さの目標分布。</param>
    /// <returns>The loss of the sample. / 標本の損失。</returns>
    /// <remarks>
    /// <para>Produces the same value as <see cref="SoftmaxCrossEntropy{T}(ReadOnlyMatrixSpan{T}, ReadOnlyMatrixSpan{T})"/> with single-column matrices.</para>
    /// <para>1 列の行列を渡した <see cref="SoftmaxCrossEntropy{T}(ReadOnlyMatrixSpan{T}, ReadOnlyMatrixSpan{T})"/> と同じ値を返します。</para>
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="targets"/> does not have the same length as <paramref name="logits"/>. / <paramref name="logits"/> と <paramref name="targets"/> の要素数が一致しない場合。</exception>
    [InferenceOverloads]
    public static T SoftmaxCrossEntropy<T>(ReadOnlyVectorSpan<T> logits, ReadOnlyVectorSpan<T> targets)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        if (logits.Length != targets.Length)
        {
            throw new ArgumentException("The targets must have the same length as the logits.", nameof(targets));
        }

        return TargetCrossEntropy(logits.AsMatrix(), targets.AsMatrix());
    }

    /// <summary>
    /// Computes the summed logistic (binary) cross-entropy loss <c>Σᵢ [yᵢ·softplus(-ηᵢ) + (1 - yᵢ)·softplus(ηᵢ)]</c>.
    /// <para>ロジスティック交差エントロピーの総和 <c>Σᵢ [yᵢ·softplus(-ηᵢ) + (1 - yᵢ)·softplus(ηᵢ)]</c> を計算します。</para>
    /// </summary>
    /// <typeparam name="T">The floating-point element type. / 要素の浮動小数点数型。</typeparam>
    /// <param name="logits">The per-sample logits <c>η</c>. / 標本ごとのロジット <c>η</c>。</param>
    /// <param name="targets">The target values (0, 1, or probabilities) with the same length as <paramref name="logits"/>. / <paramref name="logits"/> と同じ長さの目標値（0、1、または確率）。</param>
    /// <returns>The sum of the elementwise losses (terms whose target coefficient is exactly 0 contribute 0). / 各要素の損失の和（目標値の係数が厳密に 0 の項は 0 とします）。</returns>
    /// <remarks>
    /// <para>Evaluates the same expression, stable in the tails, in the same summation order as the automatic differentiation overload for vector nodes, so the value matches it bit for bit for <see langword="float"/> and <see langword="double"/>.</para>
    /// <para>ベクトルノード向けの自動微分のオーバーロードと同じく裾の領域でも精度を保つ式を同じ加算順で評価するため、<see langword="float"/> と <see langword="double"/> では値がビット単位で一致します。</para>
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="targets"/> does not have the same length as <paramref name="logits"/>. / <paramref name="logits"/> と <paramref name="targets"/> の要素数が一致しない場合。</exception>
    [InferenceOverloads]
    public static T LogisticCrossEntropy<T>(ReadOnlyVectorSpan<T> logits, ReadOnlyVectorSpan<T> targets)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        if (logits.Length != targets.Length)
        {
            throw new ArgumentException("The targets must have the same length as the logits.", nameof(targets));
        }

        return LogisticCrossEntropyCore(logits.AsMatrix(), targets.AsMatrix(), matrix: false);
    }

    /// <summary>
    /// Computes the summed logistic (binary) cross-entropy loss <c>Σᵢⱼ [Yᵢⱼ·softplus(-Hᵢⱼ) + (1 - Yᵢⱼ)·softplus(Hᵢⱼ)]</c> over a matrix of independent binary logits.
    /// <para>独立な 2 値ロジットの行列に対するロジスティック交差エントロピーの総和 <c>Σᵢⱼ [Yᵢⱼ·softplus(-Hᵢⱼ) + (1 - Yᵢⱼ)·softplus(Hᵢⱼ)]</c> を計算します。</para>
    /// </summary>
    /// <typeparam name="T">The floating-point element type. / 要素の浮動小数点数型。</typeparam>
    /// <param name="logits">The logit matrix where each column corresponds to one sample. / 各列が 1 標本のロジットを表す行列。</param>
    /// <param name="targets">The target values (0, 1, or probabilities) with the same shape as <paramref name="logits"/>. / <paramref name="logits"/> と同じ形状の目標値（0、1、または確率）。</param>
    /// <returns>The sum of the elementwise losses (terms whose target coefficient is exactly 0 contribute 0). / 各要素の損失の和（目標値の係数が厳密に 0 の項は 0 とします）。</returns>
    /// <remarks>
    /// <para>Sums each column first and then the column sums, in the same order as the automatic differentiation overload for matrix nodes, so the value matches it bit for bit for <see langword="float"/> and <see langword="double"/>.</para>
    /// <para>行列ノード向けの自動微分のオーバーロードと同じく、列ごとに和をとってから列の和を合計するため、<see langword="float"/> と <see langword="double"/> では値がビット単位で一致します。</para>
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="targets"/> does not have the same shape as <paramref name="logits"/>. / <paramref name="logits"/> と <paramref name="targets"/> の形状が一致しない場合。</exception>
    [InferenceOverloads]
    public static T LogisticCrossEntropy<T>(ReadOnlyMatrixSpan<T> logits, ReadOnlyMatrixSpan<T> targets)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        if (logits.Rows != targets.Rows || logits.Columns != targets.Columns)
        {
            throw new ArgumentException("The targets must have the same shape as the logits.", nameof(targets));
        }

        return LogisticCrossEntropyCore(logits, targets, matrix: true);
    }

    // 要素が 0 個の入力は、列数分の作業領域を借りずに空の和 +0 を返す（0 行・列数 int.MaxValue の行列でも割り当てない）。
    // 作業領域は用途ごとに別々に借り、列優先で連続な入力はコピーしない（長さを合算すると、要素数が int に収まる入力でもオーバーフローする）
    private static T LabelCrossEntropy<T>(ReadOnlyMatrixSpan<T> logits, ReadOnlySpan<int> labels)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        int length = checked(logits.Rows * logits.Columns);
        if (length == 0)
        {
            return T.Zero;
        }

        T[] logSoftmax = ArrayPool<T>.Shared.Rent(length);
        T[] sums = ArrayPool<T>.Shared.Rent(logits.Columns);
        try
        {
            return Differentiation.LossKernels<T>.SoftmaxCrossEntropy(logits, labels, logSoftmax.AsSpan(0, length), sums.AsSpan(0, logits.Columns));
        }
        finally
        {
            ArrayPool<T>.Shared.Return(sums);
            ArrayPool<T>.Shared.Return(logSoftmax);
        }
    }

    private static T TargetCrossEntropy<T>(ReadOnlyMatrixSpan<T> logits, ReadOnlyMatrixSpan<T> targets)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        int length = checked(logits.Rows * logits.Columns);
        if (length == 0)
        {
            return T.Zero;
        }

        T[]? targetCopy = null;
        T[] logSoftmax = ArrayPool<T>.Shared.Rent(length);
        T[] terms = ArrayPool<T>.Shared.Rent(length);
        T[] sums = ArrayPool<T>.Shared.Rent(logits.Columns);
        try
        {
            ReadOnlySpan<T> values = ColumnMajor(targets, length, ref targetCopy);
            return Differentiation.LossKernels<T>.SoftmaxCrossEntropy(logits, values, logSoftmax.AsSpan(0, length), terms.AsSpan(0, length),
                sums.AsSpan(0, logits.Columns));
        }
        finally
        {
            ArrayPool<T>.Shared.Return(sums);
            ArrayPool<T>.Shared.Return(terms);
            ArrayPool<T>.Shared.Return(logSoftmax);
            ReturnIfRented(targetCopy);
        }
    }

    private static T LogisticCrossEntropyCore<T>(ReadOnlyMatrixSpan<T> logits, ReadOnlyMatrixSpan<T> targets, bool matrix)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        int length = checked(logits.Rows * logits.Columns);
        if (length == 0)
        {
            return T.Zero;
        }

        int columns = matrix ? logits.Columns : 0;
        T[]? logitCopy = null;
        T[]? targetCopy = null;
        T[] losses = ArrayPool<T>.Shared.Rent(length);
        T[]? sums = matrix ? ArrayPool<T>.Shared.Rent(columns) : null;
        try
        {
            ReadOnlySpan<T> eta = ColumnMajor(logits, length, ref logitCopy);
            ReadOnlySpan<T> y = ColumnMajor(targets, length, ref targetCopy);
            return Differentiation.LossKernels<T>.LogisticCrossEntropy(eta, y, logits.Rows, logits.Columns, matrix,
                losses.AsSpan(0, length), sums.AsSpan(0, columns));
        }
        finally
        {
            ReturnIfRented(sums);
            ArrayPool<T>.Shared.Return(losses);
            ReturnIfRented(targetCopy);
            ReturnIfRented(logitCopy);
        }
    }

    // 列優先で連続ならその領域を返す。そうでなければ配列を借りて copy に入れ、列優先に並べた値を返す
    private static ReadOnlySpan<T> ColumnMajor<T>(ReadOnlyMatrixSpan<T> x, int length, ref T[]? copy)
        where T : unmanaged, INumberBase<T>
    {
        if (x.TryGetContiguousSpan(out var span))
        {
            return span;
        }

        copy = ArrayPool<T>.Shared.Rent(length);
        var scratch = copy.AsSpan(0, length);
        x.CopyTo(new MatrixSpan<T>(scratch, x.Rows, x.Columns));
        return scratch;
    }

    private static void ReturnIfRented<T>(T[]? array)
    {
        if (array is not null)
        {
            ArrayPool<T>.Shared.Return(array);
        }
    }
}
