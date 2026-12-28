namespace Tuna.Differentiation;

/// <summary>
/// Provides extension methods that compute differentiable matrix decompositions of <see cref="MatrixNode{TElement}"/> values.
/// <para><see cref="MatrixNode{TElement}"/> の微分可能な行列分解を計算する拡張メソッドを提供します。</para>
/// </summary>
/// <remarks>
/// <para>Each method has the same name as the corresponding extension method on <see cref="LinearAlgebra.Matrix{TElement}"/>, so the same expression can be written for ordinary matrices and matrix nodes. Each method is equivalent to the static <c>Compute</c> method of the decomposition node type.</para>
/// <para>各メソッドは <see cref="LinearAlgebra.Matrix{TElement}"/> に対する拡張メソッドと同じ名前を持ち、通常の行列と行列ノードで同じ式を記述できます。各メソッドは分解ノード型の静的メソッド <c>Compute</c> と同じ処理です。</para>
/// </remarks>
public static class MatrixNodeExtensions
{
    /// <summary>
    /// Computes the Cholesky decomposition <c>A = LLᵀ</c> of a symmetric positive-definite matrix node.
    /// <para>対称正定値行列ノードのコレスキー分解 <c>A = LLᵀ</c> を計算します。</para>
    /// </summary>
    /// <param name="matrix">The symmetric positive-definite matrix node (only the lower triangle is read). / 対称正定値行列のノード（下三角部分のみ参照）。</param>
    /// <returns>The Cholesky decomposition node, identical to <see cref="CholeskyDecompositionNode.Compute(MatrixNode{double})"/>. / <see cref="CholeskyDecompositionNode.Compute(MatrixNode{double})"/> と同じコレスキー分解ノード。</returns>
    /// <exception cref="ArgumentException">Thrown if <paramref name="matrix"/> is not square or is not numerically positive definite (nothing is recorded on the tape). / 正方行列でない、または数値的に正定値でない場合（テープには何も記録されません）。</exception>
    /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
    public static CholeskyDecompositionNode Cholesky(this MatrixNode<double> matrix) => CholeskyDecompositionNode.Compute(matrix);

    /// <summary>
    /// Computes the LU decomposition with partial pivoting <c>PA = LU</c> of a square matrix node.
    /// <para>正方行列ノードの部分ピボット付き LU 分解 <c>PA = LU</c> を計算します。</para>
    /// </summary>
    /// <param name="matrix">The square matrix node. / 正方行列ノード。</param>
    /// <returns>The LU decomposition node, identical to <see cref="LuDecompositionNode.Compute(MatrixNode{double})"/> (returned even when the matrix is singular). / <see cref="LuDecompositionNode.Compute(MatrixNode{double})"/> と同じ LU 分解ノード（特異行列の場合も返されます）。</returns>
    /// <exception cref="ArgumentException">Thrown if <paramref name="matrix"/> is not square. / 正方行列でない場合。</exception>
    /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
    public static LuDecompositionNode Lu(this MatrixNode<double> matrix) => LuDecompositionNode.Compute(matrix);

    /// <summary>
    /// Computes the thin QR decomposition <c>A = QR</c> of a matrix node.
    /// <para>行列ノードの薄い QR 分解 <c>A = QR</c> を計算します。</para>
    /// </summary>
    /// <param name="matrix">The input matrix node. / 入力行列ノード。</param>
    /// <returns>The QR decomposition node, identical to <see cref="QrDecompositionNode.Compute(MatrixNode{double})"/>. / <see cref="QrDecompositionNode.Compute(MatrixNode{double})"/> と同じ QR 分解ノード。</returns>
    /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
    public static QrDecompositionNode Qr(this MatrixNode<double> matrix) => QrDecompositionNode.Compute(matrix);

    /// <summary>
    /// Computes the thin singular value decomposition <c>A = UΣVᵀ</c> of a matrix node.
    /// <para>行列ノードの薄い特異値分解 <c>A = UΣVᵀ</c> を計算します。</para>
    /// </summary>
    /// <param name="matrix">The input matrix node. / 入力行列ノード。</param>
    /// <returns>The singular value decomposition node, identical to <see cref="SingularValueDecompositionNode.Compute(MatrixNode{double})"/>. / <see cref="SingularValueDecompositionNode.Compute(MatrixNode{double})"/> と同じ特異値分解ノード。</returns>
    /// <remarks>
    /// <para>Unlike the extension method on <see cref="LinearAlgebra.Matrix{TElement}"/>, there is no option to skip the singular vectors, because backpropagation requires them even for the gradients of the singular values.</para>
    /// <para><see cref="LinearAlgebra.Matrix{TElement}"/> に対する拡張メソッドと異なり、特異ベクトルの計算を省略する引数はありません。特異値の勾配の計算にも特異ベクトルが必要なためです。</para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
    public static SingularValueDecompositionNode Svd(this MatrixNode<double> matrix) => SingularValueDecompositionNode.Compute(matrix);

    /// <summary>
    /// Computes the eigendecomposition <c>A = VΛVᵀ</c> of a real symmetric matrix node.
    /// <para>実対称行列ノードの固有値分解 <c>A = VΛVᵀ</c> を計算します。</para>
    /// </summary>
    /// <param name="matrix">The symmetric matrix node (only the lower triangle is read). / 対称行列ノード（下三角部分のみ参照）。</param>
    /// <returns>The symmetric eigendecomposition node, identical to <see cref="SymmetricEigenDecompositionNode.Compute(MatrixNode{double})"/>. / <see cref="SymmetricEigenDecompositionNode.Compute(MatrixNode{double})"/> と同じ対称固有値分解ノード。</returns>
    /// <remarks>
    /// <para>Unlike the extension method on <see cref="LinearAlgebra.Matrix{TElement}"/>, there is no option to skip the eigenvectors, because backpropagation requires them even for the gradients of the eigenvalues.</para>
    /// <para><see cref="LinearAlgebra.Matrix{TElement}"/> に対する拡張メソッドと異なり、固有ベクトルの計算を省略する引数はありません。固有値の勾配の計算にも固有ベクトルが必要なためです。</para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if <paramref name="matrix"/> is not square. / 正方行列でない場合。</exception>
    /// <exception cref="InvalidOperationException">Thrown if the node is uninitialized, belongs to a stale generation, or the tape's backward pass has completed. / ノードが未初期化、世代が古い、または逆伝播を完了したテープへ記録しようとした場合。</exception>
    public static SymmetricEigenDecompositionNode SymmetricEigen(this MatrixNode<double> matrix) => SymmetricEigenDecompositionNode.Compute(matrix);
}
