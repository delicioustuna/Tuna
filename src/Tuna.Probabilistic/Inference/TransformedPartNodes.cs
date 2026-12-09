using Tuna.Differentiation;

namespace Tuna.Probabilistic.Inference;

/// <summary>
/// Provides the constrained nodes of the parts of a <see cref="CompositeBijector"/> recorded by <see cref="LogDensities.RecordTransformParts"/>.
/// <para><see cref="LogDensities.RecordTransformParts"/> で記録した <see cref="CompositeBijector"/> の各構成要素の制約付きノードを提供します。</para>
/// </summary>
/// <remarks>
/// <para>The indexer returns a zero-copy view and records nothing. The nodes are valid until the tape is reset.</para>
/// <para>インデクサーはコピーなしのビューを返し、演算を記録しません。各ノードはテープをリセットするまで有効です。</para>
/// </remarks>
public readonly struct TransformedPartNodes
{
    private readonly CompositeBijector? bijector;
    private readonly VectorNode<double> unconstrained;
    private readonly VectorNode<double> transformed;

    internal TransformedPartNodes(CompositeBijector bijector, VectorNode<double> unconstrained, VectorNode<double> transformed, ScalarNode logJacobian)
    {
        this.bijector = bijector;
        this.unconstrained = unconstrained;
        this.transformed = transformed;
        LogJacobian = logJacobian;
    }

    /// <summary>
    /// Gets the total log Jacobian <c>ln|det J_f(y)|</c> of the composite bijector.
    /// <para>複合変換の対数ヤコビアンの合計 <c>ln|det J_f(y)|</c> を取得します。</para>
    /// </summary>
    public ScalarNode LogJacobian { get; }

    /// <summary>
    /// Gets the number of parts.
    /// <para>構成要素の数を取得します。</para>
    /// </summary>
    /// <value>The number of parts of the composite bijector, or 0 for a default instance. / 複合変換の構成要素数。既定のインスタンスでは 0。</value>
    public int Count => bijector?.Parts.Count ?? 0;

    /// <summary>
    /// Gets the constrained node of the specified part.
    /// <para>指定した構成要素の制約付きノードを取得します。</para>
    /// </summary>
    /// <param name="index">The zero-based index of the part. / 0 から始まる構成要素のインデックス。</param>
    /// <returns>A vector node of length <see cref="IBijector.ConstrainedDimension"/> of the part. An <see cref="IdentityBijector"/> part is a view of the unconstrained node. / 対象の構成要素の <see cref="IBijector.ConstrainedDimension"/> の長さを持つベクトルノード。<see cref="IdentityBijector"/> の構成要素は制約なしノードのビューです。</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="index"/> is negative or not less than <see cref="Count"/>. / <paramref name="index"/> が負、または <see cref="Count"/> 以上の場合。</exception>
    /// <exception cref="InvalidOperationException">The instance is default. / 既定のインスタンスの場合。</exception>
    public VectorNode<double> this[int index]
    {
        get
        {
            CompositeBijector composite = bijector ?? throw new InvalidOperationException("The nodes are not initialized. Create them with LogDensities.RecordTransformParts.");
            ArgumentOutOfRangeException.ThrowIfNegative(index);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, composite.Parts.Count);
            int t = composite.TransformedOffset(index);
            return t < 0
                ? unconstrained[composite.GetUnconstrainedRange(index)]
                : transformed[t..(t + composite.Parts[index].ConstrainedDimension)];
        }
    }
}
