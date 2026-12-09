using System.Buffers;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.Probabilistic.Inference;

public static partial class LogDensities
{
    /// <summary>
    /// Records a bijector applied to an unconstrained vector node as one operation.
    /// <para>制約なしベクトルノードに制約変換を適用し、1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="bijector">The transform to the constrained coordinates. / 制約付き座標への変換。</param>
    /// <param name="unconstrained">The unconstrained vector of length <see cref="IBijector.UnconstrainedDimension"/>. / 長さ <see cref="IBijector.UnconstrainedDimension"/> の制約なしベクトルノード。</param>
    /// <returns>The constrained vector <c>f(y)</c> of length <see cref="IBijector.ConstrainedDimension"/> and the log Jacobian <c>ln|det J_f(y)|</c>. / 長さ <see cref="IBijector.ConstrainedDimension"/> の制約付きベクトル <c>f(y)</c> と対数ヤコビアン <c>ln|det J_f(y)|</c>。</returns>
    /// <remarks>
    /// <para>Add <c>LogJacobian</c> to the log density to obtain the density in the unconstrained coordinates. The log Jacobian may also be weighted or left unused: built-in bijectors receive its adjoint directly, so the gradient keeps full precision, while user-defined bijectors are pulled back with <see cref="IBijector.PullBack"/> and corrected for adjoints other than 1. Recording allocates no memory once the tape has been reused. To take the parts of a <see cref="CompositeBijector"/> without copying its <see cref="IdentityBijector"/> parts, use <see cref="RecordTransformParts"/>.</para>
    /// <para>制約なし座標での対数密度を得るには、<c>LogJacobian</c> を対数密度に加算してください。対数ヤコビアンを重み付けしたり参照せずに使ったりしても構いません。組み込みの制約変換は随伴を直接受け取るため勾配の精度が落ちず、ユーザー定義の制約変換は <see cref="IBijector.PullBack"/> で引き戻し、随伴が 1 以外のときは補正します。テープ再利用時はアロケーションが発生しません。<see cref="CompositeBijector"/> の各構成要素を <see cref="IdentityBijector"/> 部分のコピーなしで取り出すには <see cref="RecordTransformParts"/> を使用します。</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException"><paramref name="bijector"/> is <see langword="null"/>. / <paramref name="bijector"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException">The length of <paramref name="unconstrained"/> differs from <see cref="IBijector.UnconstrainedDimension"/>. / <paramref name="unconstrained"/> の長さが <see cref="IBijector.UnconstrainedDimension"/> と異なる場合。</exception>
    /// <exception cref="InvalidOperationException"><paramref name="unconstrained"/> is uninitialized or stale, or its tape cannot record the operation. / <paramref name="unconstrained"/> が未初期化または失効している場合、あるいはテープが演算を記録できない場合。</exception>
    public static (VectorNode<double> Constrained, ScalarNode LogJacobian) RecordTransform(IBijector bijector, VectorNode<double> unconstrained)
    {
        ArgumentNullException.ThrowIfNull(bijector);
        RequireUnconstrained(unconstrained, bijector.UnconstrainedDimension);
        int length = bijector.ConstrainedDimension;
        VectorNode<double> output = VectorNode<double>.Record(new TransformOperation(bijector), [unconstrained], length + 1);
        return (output[..length], output[length]);
    }

    /// <summary>
    /// Records the parts of a composite bijector applied to an unconstrained vector node as one operation.
    /// <para>制約なしベクトルノードに複合変換を適用し、各構成要素を 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="bijector">The composite transform to the constrained coordinates. / 制約付き座標への複合変換。</param>
    /// <param name="unconstrained">The unconstrained vector of length <see cref="CompositeBijector.UnconstrainedDimension"/>. / 長さ <see cref="CompositeBijector.UnconstrainedDimension"/> の制約なしベクトルノード。</param>
    /// <returns>The constrained node of each part and the total log Jacobian. / 各構成要素の制約付きノードと対数ヤコビアンの合計。</returns>
    /// <remarks>
    /// <para>All parts other than <see cref="IdentityBijector"/> are recorded together as one operation. <see cref="IdentityBijector"/> parts are returned as views of <paramref name="unconstrained"/> without copying. If every part is an <see cref="IdentityBijector"/>, nothing is recorded and the log Jacobian is the constant 0. Gradients follow <see cref="RecordTransform"/>.</para>
    /// <para><see cref="IdentityBijector"/> 以外の構成要素をまとめて 1 回の演算として記録し、<see cref="IdentityBijector"/> の構成要素は <paramref name="unconstrained"/> をコピーせずビューとして返します。すべてが <see cref="IdentityBijector"/> の場合は演算を記録せず、対数ヤコビアンは定数 0 になります。勾配の扱いは <see cref="RecordTransform"/> と同じです。</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException"><paramref name="bijector"/> is <see langword="null"/>. / <paramref name="bijector"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException">The length of <paramref name="unconstrained"/> differs from <see cref="CompositeBijector.UnconstrainedDimension"/>. / <paramref name="unconstrained"/> の長さが <see cref="CompositeBijector.UnconstrainedDimension"/> と異なる場合。</exception>
    /// <exception cref="InvalidOperationException"><paramref name="unconstrained"/> is uninitialized or stale, or its tape cannot record the operation. / <paramref name="unconstrained"/> が未初期化または失効している場合、あるいはテープが演算を記録できない場合。</exception>
    public static TransformedPartNodes RecordTransformParts(CompositeBijector bijector, VectorNode<double> unconstrained)
    {
        ArgumentNullException.ThrowIfNull(bijector);
        RequireUnconstrained(unconstrained, bijector.UnconstrainedDimension);
        if (!bijector.HasTransformedParts)
        {
            return new TransformedPartNodes(bijector, unconstrained, default, 0.0);
        }

        // 制約付き次元が 0 の構成要素だけでも記録し、各構成要素を記録出力の空ビューとして返せるようにする
        int length = bijector.TransformedLength;
        VectorNode<double> transformed = VectorNode<double>.Record(new TransformPartsOperation(bijector), [unconstrained], length + 1);
        return new TransformedPartNodes(bijector, unconstrained, transformed, transformed[length]);
    }

    private static void RequireUnconstrained(VectorNode<double> unconstrained, int dimension)
    {
        // 長さを検証する前に、未初期化・失効ノードを InvalidOperationException として検出する
        _ = unconstrained.Value;
        if (unconstrained.Length != dimension)
        {
            throw new ArgumentException($"The unconstrained vector must have length {dimension}.", nameof(unconstrained));
        }
    }

    // 出力は制約付きの値を並べ、末尾に対数ヤコビアンを配置する
    private readonly struct TransformOperation(IBijector bijector) : IDifferentiableOperation<double>
    {
        public void Forward(DifferentiableOperationContext<double> context, MatrixSpan<double> destination)
        {
            VectorSpan<double> output = destination.Column(0);
            int length = bijector.ConstrainedDimension;
            output[length] = bijector.Forward(context[0].Column(0), output[..length]);
        }

        public void PullBack(DifferentiableOperationContext<double> context, ReadOnlyMatrixSpan<double> output, ReadOnlyMatrixSpan<double> outputGradient)
        {
            if (!context.RequiresGradient(0))
            {
                return;
            }

            ReadOnlyVectorSpan<double> gradientOut = outputGradient.Column(0);
            VectorSpan<double> gradient = context.GetGradient(0).Column(0);
            int n = bijector.UnconstrainedDimension, length = bijector.ConstrainedDimension;
            double[]? rented = n > Bijection.StackLimit ? ArrayPool<double>.Shared.Rent(n) : null;
            Span<double> buffer = rented is null ? stackalloc double[n] : rented.AsSpan(0, n);
            try
            {
                var contribution = new VectorSpan<double>(buffer);
                Bijection.PullBack(bijector, context[0].Column(0), gradientOut[..length], gradientOut[length], contribution);
                for (int j = 0; j < n; j++)
                {
                    gradient[j] += contribution[j];
                }
            }
            finally
            {
                if (rented is not null)
                {
                    ArrayPool<double>.Shared.Return(rented);
                }
            }
        }
    }

    // 出力は恒等写像以外の構成要素の制約付きの値を詰めて並べ、末尾に対数ヤコビアンの合計を配置する
    private readonly struct TransformPartsOperation(CompositeBijector bijector) : IDifferentiableOperation<double>
    {
        public void Forward(DifferentiableOperationContext<double> context, MatrixSpan<double> destination)
        {
            VectorSpan<double> output = destination.Column(0);
            int length = bijector.TransformedLength;
            output[length] = bijector.ForwardTransformedParts(context[0].Column(0), output[..length]);
        }

        public void PullBack(DifferentiableOperationContext<double> context, ReadOnlyMatrixSpan<double> output, ReadOnlyMatrixSpan<double> outputGradient)
        {
            if (context.RequiresGradient(0))
            {
                ReadOnlyVectorSpan<double> gradientOut = outputGradient.Column(0);
                int length = bijector.TransformedLength;
                bijector.PullBackTransformedParts(context[0].Column(0), gradientOut[..length], gradientOut[length], context.GetGradient(0).Column(0));
            }
        }
    }

    /// <summary>
    /// Records a constrained log density and the transform's log Jacobian as one operation.
    /// <para>制約付き対数密度と制約変換の対数ヤコビアンを 1 回の演算として記録します。</para>
    /// </summary>
    /// <param name="density">The differentiable density in the constrained coordinates. / 制約付き座標での勾配付き対数密度。</param>
    /// <param name="bijector">The transform to the constrained coordinates. / 制約付き座標への変換。</param>
    /// <param name="unconstrained">The input nodes in the unconstrained coordinates. / 制約のない座標の入力ノード。</param>
    /// <returns>The transformed log density node. / 変換後の対数密度を表すノード。</returns>
    /// <exception cref="ArgumentNullException">The density or bijector is null. / 対数密度または制約変換が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException">The number of nodes does not match the input dimension. / ノードの数が入力次元と一致しない場合。</exception>
    /// <exception cref="InvalidOperationException">A node is stale, belongs to a different tape, or its tape has run backward. / ノードが失効している場合、別のテープに属する場合、またはテープが逆伝播済みの場合。</exception>
    public static ScalarNode RecordTransformed(IDifferentiableLogDensity density, IBijector bijector, ReadOnlySpan<ScalarNode> unconstrained)
    {
        var transformed = new TransformedDifferentiableLogDensity<IDifferentiableLogDensity, IBijector>(density, bijector);
        int count = unconstrained.Length;
        Bijection.RequireLengths(bijector, count, bijector.ConstrainedDimension);
        int length = checked(2 * count);
        double[]? rented = length > Bijection.StackLimit ? ArrayPool<double>.Shared.Rent(length) : null;
        Span<double> working = rented is null ? stackalloc double[length] : rented.AsSpan(0, length);
        try
        {
            bool requiresGradient = false;
            for (int i = 0; i < count; i++)
            {
                working[i] = unconstrained[i].Value;
                requiresGradient |= unconstrained[i].RequiresGradient;
            }

            var point = new ReadOnlyVectorSpan<double>(working[..count]);
            if (!requiresGradient)
            {
                return transformed.LogDensity(point);
            }

            Span<double> gradient = working[count..];
            double value = transformed.LogDensity(point, new VectorSpan<double>(gradient));
            var pairs = ArrayPool<(ScalarNode Input, double Derivative)>.Shared.Rent(count);
            try
            {
                for (int i = 0; i < count; i++)
                {
                    pairs[i] = (unconstrained[i], gradient[i]);
                }

                return ScalarNode.Record(value, pairs.AsSpan(0, count));
            }
            finally
            {
                Array.Clear(pairs, 0, count);
                ArrayPool<(ScalarNode Input, double Derivative)>.Shared.Return(pairs);
            }
        }
        finally
        {
            if (rented is not null)
            {
                ArrayPool<double>.Shared.Return(rented);
            }
        }
    }
}
