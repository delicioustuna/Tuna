# Tuna.LinearAlgebra API リファレンス

[API リファレンス一覧に戻る](README.md)

> `(+N overloads)` は `Vector` / `VectorSpan` / `ReadOnlyVectorSpan` 等のコンテナ・ビュー組み合わせや `double` / `float` 固定型オーバーロードの省略を表します。
> `ReadOnlyVectorSpan<T>`・`ReadOnlyMatrixSpan<T>`・`ReadOnlyTensorSpan<T>`（および書き込み用の `VectorSpan<T>`・`MatrixSpan<T>`・`TensorSpan<T>`）を受け取る引数には、暗黙の型変換により `Vector<T>`・`Matrix<T>`・`Tensor<T>` をそのまま渡せます（ジェネリックメソッドでスカラー引数を併せて渡す場合は、ユーザー定義の暗黙変換から型引数が推論されないため、スカラーの型を要素型に合わせるか型引数を明示してください。例: `XMath.Add(v, 1.0)` または `XMath.Add<double>(v, 1)`）。

## 公開型一覧

- `Tuna.LinearAlgebra` (31 型): [`BatchCholeskyDecomposition`](#class-batchcholeskydecomposition), [`Blas`](#static-class-blas), [`BlasDiagonal`](#enum-blasdiagonal), [`BlasTranspose`](#enum-blastranspose), [`BlasTriangle`](#enum-blastriangle), [`CholeskyDecomposition`](#class-choleskydecomposition), [`DenseExtensions`](#static-class-denseextensions), [`EigenDecomposition`](#class-eigendecomposition), [`LuDecomposition`](#class-ludecomposition), [`Matrix<TElement>`](#class-matrixtelement), [`MatrixSpan<TElement>`](#readonly-ref-struct-matrixspantelement), [`MatrixVectors<TElement>`](#readonly-ref-struct-matrixvectorstelement), [`MatrixVectors<TElement>.Enumerator`](#ref-struct-matrixvectorstelementenumerator), [`QrDecomposition`](#class-qrdecomposition), [`ReadOnlyMatrixSpan<TElement>`](#readonly-ref-struct-readonlymatrixspantelement), [`ReadOnlyMatrixVectors<TElement>`](#readonly-ref-struct-readonlymatrixvectorstelement), [`ReadOnlyMatrixVectors<TElement>.Enumerator`](#ref-struct-readonlymatrixvectorstelementenumerator), [`ReadOnlyTensorMatrices<TElement>`](#readonly-ref-struct-readonlytensormatricestelement), [`ReadOnlyTensorMatrices<TElement>.Enumerator`](#ref-struct-readonlytensormatricestelementenumerator), [`ReadOnlyTensorSpan<TElement>`](#readonly-ref-struct-readonlytensorspantelement), [`ReadOnlyVectorSpan<T>`](#readonly-ref-struct-readonlyvectorspant), [`ReadOnlyVectorSpan<T>.Enumerator`](#ref-struct-readonlyvectorspantenumerator), [`SingularValueDecomposition`](#class-singularvaluedecomposition), [`SymmetricEigenDecomposition`](#class-symmetriceigendecomposition), [`Tensor<TElement>`](#class-tensortelement), [`TensorMatrices<TElement>`](#readonly-ref-struct-tensormatricestelement), [`TensorMatrices<TElement>.Enumerator`](#ref-struct-tensormatricestelementenumerator), [`TensorSpan<TElement>`](#readonly-ref-struct-tensorspantelement), [`Vector<T>`](#class-vectort), [`VectorSpan<T>`](#readonly-ref-struct-vectorspant), [`VectorSpan<T>.Enumerator`](#ref-struct-vectorspantenumerator)

## `class BatchCholeskyDecomposition`

Represents the batched Cholesky decomposition, `A[k] = L[k]L[k]ᵀ`, of a batch of symmetric positive definite matrices of the same order. / 同じ次数の対称正定値行列のバッチに対するコレスキー分解 `A[k] = L[k]L[k]ᵀ` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int BatchCount { get; }` | Gets the number of matrices in the batch. / バッチ内の行列の個数を取得します。 |
| `int FailureCount { get; }` | Gets the number of matrices in the batch that failed factorization because they were not positive definite. / 正定値でなく分解に失敗した行列の個数を取得します。 |
| `Tensor<double> L { get; }` | Gets the batch of lower triangular factors `L[k]` with positive diagonal entries. / 対角成分が正の下三角因子 `L[k]` のバッチを取得します。 |
| `int Order { get; }` | Gets the order `n` of each matrix in the batch. / バッチ内の各行列の次数 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static BatchCholeskyDecomposition Compute(ReadOnlyTensorSpan<double> a)` | Computes the batched Cholesky decomposition of the specified symmetric positive definite matrices. / 指定した対称正定値行列のバッチに対してコレスキー分解を計算します。 |
| `static BatchCholeskyDecomposition Compute(ReadOnlyTensorSpan<double> a, Tensor<double> destination)` | Computes the batched Cholesky decomposition and stores the factor tensor `L` in `destination`. / バッチコレスキー分解を計算し、因子テンソル `L` を `destination` に格納します。 |
| `Vector<double> EstimateReciprocalConditionNumbers()` | Estimates the reciprocal 1-norm condition number, `1 / (‖A[k]‖₁‖A[k]⁻¹‖₁)`, for each matrix in the batch. / バッチ内の各行列の 1-ノルム条件数の逆数 `1 / (‖A[k]‖₁‖A[k]⁻¹‖₁)` を推定します。 |
| `VectorSpan<double> EstimateReciprocalConditionNumbers(VectorSpan<double> destination)` | Estimates the reciprocal 1-norm condition number for each matrix in the batch and writes the results to `destination`. / バッチ内の各行列の 1-ノルム条件数の逆数を推定し、`destination` に書き込みます。 |
| `Tensor<double> Inverse()` | Computes the inverse `A[k]⁻¹` for each matrix in the batch. / バッチ内の各行列の逆行列 `A[k]⁻¹` を計算します。 |
| `TensorSpan<double> Inverse(TensorSpan<double> destination)` | Computes the inverse `A[k]⁻¹` for each matrix in the batch and writes the results to `destination`. / バッチ内の各行列の逆行列 `A[k]⁻¹` を計算し、`destination` に書き込みます。 |
| `Vector<double> InverseQuadraticForm(ReadOnlyMatrixSpan<double> x)` | Computes the inverse quadratic form `x[k]ᵀA[k]⁻¹x[k]` for each matrix in the batch with a single vector per matrix. / バッチ内の各行列について、行列ごとに 1 本のベクトルの二次形式 `x[k]ᵀA[k]⁻¹x[k]` を計算します。 |
| `Matrix<double> InverseQuadraticForm(ReadOnlyTensorSpan<double> x)` | Computes the inverse quadratic forms `x[k]ⱼᵀA[k]⁻¹x[k]ⱼ` for each column `j` of each slice `k`. / 各スライス `k` の各列 `j` について二次形式 `x[k]ⱼᵀA[k]⁻¹x[k]ⱼ` を計算します。 |
| `VectorSpan<double> InverseQuadraticForm(ReadOnlyMatrixSpan<double> x, VectorSpan<double> destination)` | Computes the inverse quadratic form `x[k]ᵀA[k]⁻¹x[k]` for each matrix in the batch and writes the results to `destination`. / バッチ内の各行列について二次形式 `x[k]ᵀA[k]⁻¹x[k]` を計算し、`destination` に書き込みます。 |
| `MatrixSpan<double> InverseQuadraticForm(ReadOnlyTensorSpan<double> x, MatrixSpan<double> destination)` | Computes the inverse quadratic forms `x[k]ⱼᵀA[k]⁻¹x[k]ⱼ` for each column `j` of each slice `k` and writes the results to `destination`. / 各スライス `k` の各列 `j` について二次形式 `x[k]ⱼᵀA[k]⁻¹x[k]ⱼ` を計算し、`destination` に書き込みます。 |
| `bool IsPositiveDefinite(int index)` | Determines whether the matrix at the specified index was numerically positive definite and successfully factored. / 指定したインデックスの行列が数値的に正定値であり、分解に成功したかどうかを返します。 |
| `Vector<double> LogDeterminants()` | Computes the natural logarithm of the determinant, `ln det A[k] = 2 Σ ln lᵢᵢ`, for each matrix in the batch. / バッチ内の各行列の行列式の自然対数 `ln det A[k] = 2 Σ ln lᵢᵢ` を計算します。 |
| `VectorSpan<double> LogDeterminants(VectorSpan<double> destination)` | Computes the natural logarithm of the determinant for each matrix in the batch and writes the results to `destination`. / バッチ内の各行列の行列式の自然対数を計算し、`destination` に書き込みます。 |
| `Matrix<double> Solve(ReadOnlyMatrixSpan<double> b)` | Solves the linear systems `A[k]x[k] = b[k]` for each matrix in the batch with a single right-hand side vector per matrix. / バッチ内の各行列について、単一右辺の連立一次方程式 `A[k]x[k] = b[k]` を解きます。 |
| `Tensor<double> Solve(ReadOnlyTensorSpan<double> b)` | Solves the linear systems `A[k]X[k] = B[k]` for each matrix in the batch with multiple right-hand sides. / バッチ内の各行列について、複数右辺の連立一次方程式 `A[k]X[k] = B[k]` を解きます。 |
| `MatrixSpan<double> Solve(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination)` | Solves the linear systems `A[k]x[k] = b[k]` for each matrix in the batch and writes the solutions to `destination`. / バッチ内の各行列について `A[k]x[k] = b[k]` を解き、解を `destination` に書き込みます。 |
| `TensorSpan<double> Solve(ReadOnlyTensorSpan<double> b, TensorSpan<double> destination)` | Solves the linear systems `A[k]X[k] = B[k]` for each matrix in the batch and writes the solutions to `destination`. / バッチ内の各行列について複数右辺の連立一次方程式 `A[k]X[k] = B[k]` を解き、解を `destination` に書き込みます。 |
| `static bool TryCompute(ReadOnlyTensorSpan<double> a, out BatchCholeskyDecomposition result)` | Attempts to compute the batched Cholesky decomposition of the specified symmetric matrices. / 指定した対称行列のバッチに対してコレスキー分解を試みます。 |
| `static bool TryCompute(ReadOnlyTensorSpan<double> a, Tensor<double> destination, out BatchCholeskyDecomposition result)` | Attempts to compute the batched Cholesky decomposition and stores the factor tensor `L` in `destination`. / バッチコレスキー分解を試み、因子テンソル `L` を `destination` に格納します。 |

## `static class Blas`

Provides Basic Linear Algebra Subprograms (BLAS) Level 1, 2, and 3 routines operating directly on `ReadOnlySpan` and `Span` buffers. / `ReadOnlySpan` および `Span` に対して直接動作する BLAS（Level 1 / 2 / 3）基本線形代数ルーチンを提供します。

**メソッド**

索引: [A-C](#blas-a-c) / [D-G](#blas-d-g) / [H-L](#blas-h-l) / [M-P](#blas-m-p) / [Q-S](#blas-q-s) / [T-Z](#blas-t-z)

### Blas: A-C

| メソッド | 説明 |
| --- | --- |
| `static void Axpy(float alpha, ReadOnlySpan<float> x, Span<float> y)` | Computes `y ← α·x + y` in place (BLAS `saxpy`). / スカラー倍加算 `y ← α·x + y` をインプレースで計算します（BLAS `saxpy`）。 |
| `static void Axpy(double alpha, ReadOnlySpan<double> x, Span<double> y)` | Computes `y ← α·x + y` in place (BLAS `daxpy`). / スカラー倍加算 `y ← α·x + y` をインプレースで計算します（BLAS `daxpy`）。 |
| `static void Axpy(Complex alpha, ReadOnlySpan<Complex> x, Span<Complex> y)` | Computes `y ← α·x + y` in place (BLAS `zaxpy`). / スカラー倍加算 `y ← α·x + y` をインプレースで計算します（BLAS `zaxpy`）。 |
| `static void Copy(ReadOnlySpan<float> x, Span<float> y)` | Copies elements from `x` to `y`: `y ← x` (BLAS `scopy`). / `x` の要素を `y` へコピーします（`y ← x`、BLAS `scopy`）。 |
| `static void Copy(ReadOnlySpan<double> x, Span<double> y)` | Copies elements from `x` to `y`: `y ← x` (BLAS `dcopy`). / `x` の要素を `y` へコピーします（`y ← x`、BLAS `dcopy`）。 |
| `static void Copy(ReadOnlySpan<Complex> x, Span<Complex> y)` | Copies elements from `x` to `y`: `y ← x` (BLAS `zcopy`). / `x` の要素を `y` へコピーします（`y ← x`、BLAS `zcopy`）。 |

### Blas: D-G

| メソッド | 説明 |
| --- | --- |
| `static float Dot(ReadOnlySpan<float> x, ReadOnlySpan<float> y)` | Computes the dot product `Σ x[i]·y[i]` (BLAS `sdot`). / 内積 `Σ x[i]·y[i]` を計算します（BLAS `sdot`）。 |
| `static double Dot(ReadOnlySpan<double> x, ReadOnlySpan<double> y)` | Computes the dot product `Σ x[i]·y[i]` (BLAS `ddot`). / 内積 `Σ x[i]·y[i]` を計算します（BLAS `ddot`）。 |
| `static Complex Dot(ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y)` | Computes the unconjugated complex dot product `Σ x[i]·y[i]` (BLAS `zdotu`). / 共役を取らない複素内積 `Σ x[i]·y[i]` を計算します（BLAS `zdotu`）。 |
| `static Complex DotConjugate(ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y)` | Computes the conjugate complex dot product `Σ conj(x[i])·y[i]` (BLAS `zdotc`). / 共役内積 `Σ conj(x[i])·y[i]` を計算します（BLAS `zdotc`）。 |
| `static void Gemm(BlasTranspose transA, BlasTranspose transB, int m, int n, int k, float alpha, ReadOnlySpan<float> a, int lda, ReadOnlySpan<float> b, int ldb, float beta, Span<float> c, int ldc)` | Computes the general matrix-matrix product `C ← α·op(A)·op(B) + β·C` (BLAS `sgemm`). / 一般行列積 `C ← α·op(A)·op(B) + β·C` を計算します（BLAS `sgemm`）。 |
| `static void Gemm(BlasTranspose transA, BlasTranspose transB, int m, int n, int k, double alpha, ReadOnlySpan<double> a, int lda, ReadOnlySpan<double> b, int ldb, double beta, Span<double> c, int ldc)` | Computes the general matrix-matrix product `C ← α·op(A)·op(B) + β·C` (BLAS `dgemm`). / 一般行列積 `C ← α·op(A)·op(B) + β·C` を計算します（BLAS `dgemm`）。 |
| `static void Gemv(BlasTranspose trans, int m, int n, float alpha, ReadOnlySpan<float> a, int lda, ReadOnlySpan<float> x, float beta, Span<float> y)` | Computes the matrix-vector product `y ← α·op(A)·x + β·y` (BLAS `sgemv`). / 行列ベクトル積 `y ← α·op(A)·x + β·y` を計算します（BLAS `sgemv`）。 |
| `static void Gemv(BlasTranspose trans, int m, int n, double alpha, ReadOnlySpan<double> a, int lda, ReadOnlySpan<double> x, double beta, Span<double> y)` | Computes the matrix-vector product `y ← α·op(A)·x + β·y` (BLAS `dgemv`). / 行列ベクトル積 `y ← α·op(A)·x + β·y` を計算します（BLAS `dgemv`）。 |
| `static void Gemv<T>(BlasTranspose trans, int m, int n, T alpha, ReadOnlySpan<T> a, int lda, ReadOnlySpan<T> x, T beta, Span<T> y)` | Computes the integer matrix-vector product `y ← α·op(A)·x + β·y`. / 整数型の行列ベクトル積 `y ← α·op(A)·x + β·y` を計算します。 |
| `static void Gemv(BlasTranspose trans, int m, int n, Complex alpha, ReadOnlySpan<Complex> a, int lda, ReadOnlySpan<Complex> x, Complex beta, Span<Complex> y)` | Computes the complex matrix-vector product `y ← α·op(A)·x + β·y` (BLAS `zgemv`). / 複素行列ベクトル積 `y ← α·op(A)·x + β·y` を計算します（BLAS `zgemv`）。 |
| `static void Ger(int m, int n, float alpha, ReadOnlySpan<float> x, ReadOnlySpan<float> y, Span<float> a, int lda)` | Performs the rank-1 update `A ← α·x·yᵀ + A` in place (BLAS `sger`). / ランク 1 更新 `A ← α·x·yᵀ + A` をインプレースで実行します（BLAS `sger`）。 |
| `static void Ger(int m, int n, double alpha, ReadOnlySpan<double> x, ReadOnlySpan<double> y, Span<double> a, int lda)` | Performs the rank-1 update `A ← α·x·yᵀ + A` in place (BLAS `dger`). / ランク 1 更新 `A ← α·x·yᵀ + A` をインプレースで実行します（BLAS `dger`）。 |
| `static void Ger<T>(int m, int n, T alpha, ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<T> a, int lda)` | Performs the integer rank-1 update `A ← α·x·yᵀ + A` in place. / 整数型のランク 1 更新 `A ← α·x·yᵀ + A` をインプレースで実行します。 |
| `static void Ger(int m, int n, Complex alpha, ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y, Span<Complex> a, int lda)` | Performs the unconjugated complex rank-1 update `A ← α·x·yᵀ + A` in place (BLAS `zgeru`). / 共役を取らない複素ランク 1 更新 `A ← α·x·yᵀ + A` をインプレースで実行します（BLAS `zgeru`）。 |
| `static void GerConjugate(int m, int n, Complex alpha, ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y, Span<Complex> a, int lda)` | Performs the conjugate complex rank-1 update `A ← α·x·yᴴ + A` in place (BLAS `zgerc`). / 共役を取る複素ランク 1 更新 `A ← α·x·yᴴ + A` をインプレースで実行します（BLAS `zgerc`）。 |

### Blas: H-L

| メソッド | 説明 |
| --- | --- |
| `static void Hemv(BlasTriangle uplo, int n, Complex alpha, ReadOnlySpan<Complex> a, int lda, ReadOnlySpan<Complex> x, Complex beta, Span<Complex> y)` | Computes the Hermitian matrix-vector product `y ← α·A·x + β·y` (BLAS `zhemv`). / エルミート行列ベクトル積 `y ← α·A·x + β·y` を計算します（BLAS `zhemv`）。 |
| `static void Her(BlasTriangle uplo, int n, double alpha, ReadOnlySpan<Complex> x, Span<Complex> a, int lda)` | Performs the Hermitian rank-1 update `A ← α·x·xᴴ + A` in place (BLAS `zher`). / エルミートランク 1 更新 `A ← α·x·xᴴ + A` をインプレースで実行します（BLAS `zher`）。 |
| `static void Her2(BlasTriangle uplo, int n, Complex alpha, ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y, Span<Complex> a, int lda)` | Performs the Hermitian rank-2 update `A ← α·x·yᴴ + conj(α)·y·xᴴ + A` in place (BLAS `zher2`). / エルミートランク 2 更新 `A ← α·x·yᴴ + conj(α)·y·xᴴ + A` をインプレースで実行します（BLAS `zher2`）。 |
| `static int IndexOfMaxAbs(ReadOnlySpan<float> x)` | Finds the zero-based index of the first element with maximum absolute value (BLAS `isamax`). / 絶対値が最大となる最初の要素の 0 始まりのインデックスを返します（BLAS `isamax`）。 |
| `static int IndexOfMaxAbs(ReadOnlySpan<double> x)` | Finds the zero-based index of the first element with maximum absolute value (BLAS `idamax`). / 絶対値が最大となる最初の要素の 0 始まりのインデックスを返します（BLAS `idamax`）。 |
| `static int IndexOfMaxAbs(ReadOnlySpan<Complex> x)` | Finds the zero-based index of the first element with maximum `\|Re\| + \|Im\|` value (BLAS `izamax`). / `\|Re\| + \|Im\|` が最大となる最初の要素の 0 始まりのインデックスを返します（BLAS `izamax`）。 |

### Blas: M-P

| メソッド | 説明 |
| --- | --- |
| `static float Norm2(ReadOnlySpan<float> x)` | Computes the Euclidean norm `‖x‖₂` (BLAS `snrm2`). / ユークリッドノルム `‖x‖₂` を計算します（BLAS `snrm2`）。 |
| `static double Norm2(ReadOnlySpan<double> x)` | Computes the Euclidean norm `‖x‖₂` (BLAS `dnrm2`). / ユークリッドノルム `‖x‖₂` を計算します（BLAS `dnrm2`）。 |
| `static double Norm2(ReadOnlySpan<Complex> x)` | Computes the Euclidean norm `‖x‖₂` of a complex vector (BLAS `dznrm2`). / 複素ベクトルのユークリッドノルム `‖x‖₂` を計算します（BLAS `dznrm2`）。 |

### Blas: Q-S

| メソッド | 説明 |
| --- | --- |
| `static void Rotate(Span<float> x, Span<float> y, float c, float s)` | Applies a plane rotation in place: `(x, y) ← (c·x + s·y, c·y - s·x)` (BLAS `srot`). / 平面回転 `(x, y) ← (c·x + s·y, c·y - s·x)` をインプレースで適用します（BLAS `srot`）。 |
| `static void Rotate(Span<double> x, Span<double> y, double c, double s)` | Applies a plane rotation in place: `(x, y) ← (c·x + s·y, c·y - s·x)` (BLAS `drot`). / 平面回転 `(x, y) ← (c·x + s·y, c·y - s·x)` をインプレースで適用します（BLAS `drot`）。 |
| `static void Rotate(Span<Complex> x, Span<Complex> y, double c, double s)` | Applies a real plane rotation to complex vectors in place: `(x, y) ← (c·x + s·y, c·y - s·x)` (BLAS `zdrot`). / 複素ベクトルに実平面回転 `(x, y) ← (c·x + s·y, c·y - s·x)` をインプレースで適用します（BLAS `zdrot`）。 |
| `static void Scale(float alpha, Span<float> x)` | Scales a vector in place: `x ← α·x` (BLAS `sscal`). / ベクトルをインプレースでスカラー倍します（`x ← α·x`、BLAS `sscal`）。 |
| `static void Scale(double alpha, Span<double> x)` | Scales a vector in place: `x ← α·x` (BLAS `dscal`). / ベクトルをインプレースでスカラー倍します（`x ← α·x`、BLAS `dscal`）。 |
| `static void Scale(Complex alpha, Span<Complex> x)` | Scales a complex vector by a complex scalar in place: `x ← α·x` (BLAS `zscal`). / 複素ベクトルを複素スカラーでインプレースでスカラー倍します（`x ← α·x`、BLAS `zscal`）。 |
| `static void Scale(double alpha, Span<Complex> x)` | Scales a complex vector by a real scalar in place: `x ← α·x` (BLAS `zdscal`). / 複素ベクトルを実数スカラーでインプレースでスカラー倍します（`x ← α·x`、BLAS `zdscal`）。 |
| `static float SumAbs(ReadOnlySpan<float> x)` | Computes the sum of absolute values `Σ \|x[i]\|` (BLAS `sasum`). / 絶対値の和 `Σ \|x[i]\|` を計算します（BLAS `sasum`）。 |
| `static double SumAbs(ReadOnlySpan<double> x)` | Computes the sum of absolute values `Σ \|x[i]\|` (BLAS `dasum`). / 絶対値の和 `Σ \|x[i]\|` を計算します（BLAS `dasum`）。 |
| `static double SumAbs(ReadOnlySpan<Complex> x)` | Computes the sum of real and imaginary magnitudes `Σ (\|Re x[i]\| + \|Im x[i]\|)` (BLAS `dzasum`). / 実部と虚部の絶対値の和 `Σ (\|Re x[i]\| + \|Im x[i]\|)` を計算します（BLAS `dzasum`）。 |
| `static void Swap(Span<float> x, Span<float> y)` | Swaps the elements of `x` and `y` in place (BLAS `sswap`). / `x` と `y` の要素をインプレースで交換します（BLAS `sswap`）。 |
| `static void Swap(Span<double> x, Span<double> y)` | Swaps the elements of `x` and `y` in place (BLAS `dswap`). / `x` と `y` の要素をインプレースで交換します（BLAS `dswap`）。 |
| `static void Swap(Span<Complex> x, Span<Complex> y)` | Swaps the elements of `x` and `y` in place (BLAS `zswap`). / `x` と `y` の要素をインプレースで交換します（BLAS `zswap`）。 |
| `static void Symv(BlasTriangle uplo, int n, float alpha, ReadOnlySpan<float> a, int lda, ReadOnlySpan<float> x, float beta, Span<float> y)` | Computes the symmetric matrix-vector product `y ← α·A·x + β·y` (BLAS `ssymv`). / 対称行列ベクトル積 `y ← α·A·x + β·y` を計算します（BLAS `ssymv`）。 |
| `static void Symv(BlasTriangle uplo, int n, double alpha, ReadOnlySpan<double> a, int lda, ReadOnlySpan<double> x, double beta, Span<double> y)` | Computes the symmetric matrix-vector product `y ← α·A·x + β·y` (BLAS `dsymv`). / 対称行列ベクトル積 `y ← α·A·x + β·y` を計算します（BLAS `dsymv`）。 |
| `static void Symv<T>(BlasTriangle uplo, int n, T alpha, ReadOnlySpan<T> a, int lda, ReadOnlySpan<T> x, T beta, Span<T> y)` | Computes the integer symmetric matrix-vector product `y ← α·A·x + β·y`. / 整数型の対称行列ベクトル積 `y ← α·A·x + β·y` を計算します。 |
| `static void Symv(BlasTriangle uplo, int n, Complex alpha, ReadOnlySpan<Complex> a, int lda, ReadOnlySpan<Complex> x, Complex beta, Span<Complex> y)` | Computes the complex symmetric matrix-vector product `y ← α·A·x + β·y` (LAPACK `zsymv`). / 複素対称行列ベクトル積 `y ← α·A·x + β·y` を計算します（LAPACK `zsymv`）。 |
| `static void Syr(BlasTriangle uplo, int n, float alpha, ReadOnlySpan<float> x, Span<float> a, int lda)` | Performs the symmetric rank-1 update `A ← α·x·xᵀ + A` in place (BLAS `ssyr`). / 対称ランク 1 更新 `A ← α·x·xᵀ + A` をインプレースで実行します（BLAS `ssyr`）。 |
| `static void Syr(BlasTriangle uplo, int n, double alpha, ReadOnlySpan<double> x, Span<double> a, int lda)` | Performs the symmetric rank-1 update `A ← α·x·xᵀ + A` in place (BLAS `dsyr`). / 対称ランク 1 更新 `A ← α·x·xᵀ + A` をインプレースで実行します（BLAS `dsyr`）。 |
| `static void Syr<T>(BlasTriangle uplo, int n, T alpha, ReadOnlySpan<T> x, Span<T> a, int lda)` | Performs the integer symmetric rank-1 update `A ← α·x·xᵀ + A` in place. / 整数型の対称ランク 1 更新 `A ← α·x·xᵀ + A` をインプレースで実行します。 |
| `static void Syr2(BlasTriangle uplo, int n, float alpha, ReadOnlySpan<float> x, ReadOnlySpan<float> y, Span<float> a, int lda)` | Performs the symmetric rank-2 update `A ← α·x·yᵀ + α·y·xᵀ + A` in place (BLAS `ssyr2`). / 対称ランク 2 更新 `A ← α·x·yᵀ + α·y·xᵀ + A` をインプレースで実行します（BLAS `ssyr2`）。 |
| `static void Syr2(BlasTriangle uplo, int n, double alpha, ReadOnlySpan<double> x, ReadOnlySpan<double> y, Span<double> a, int lda)` | Performs the symmetric rank-2 update `A ← α·x·yᵀ + α·y·xᵀ + A` in place (BLAS `dsyr2`). / 対称ランク 2 更新 `A ← α·x·yᵀ + α·y·xᵀ + A` をインプレースで実行します（BLAS `dsyr2`）。 |
| `static void Syr2<T>(BlasTriangle uplo, int n, T alpha, ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<T> a, int lda)` | Performs the integer symmetric rank-2 update `A ← α·x·yᵀ + α·y·xᵀ + A` in place. / 整数型の対称ランク 2 更新 `A ← α·x·yᵀ + α·y·xᵀ + A` をインプレースで実行します。 |

### Blas: T-Z

| メソッド | 説明 |
| --- | --- |
| `static void Trmv(BlasTriangle uplo, BlasTranspose trans, BlasDiagonal diag, int n, ReadOnlySpan<float> a, int lda, Span<float> x)` | Computes the triangular matrix-vector product `x ← op(A)·x` in place (BLAS `strmv`). / 三角行列ベクトル積 `x ← op(A)·x` をインプレースで計算します（BLAS `strmv`）。 |
| `static void Trmv(BlasTriangle uplo, BlasTranspose trans, BlasDiagonal diag, int n, ReadOnlySpan<double> a, int lda, Span<double> x)` | Computes the triangular matrix-vector product `x ← op(A)·x` in place (BLAS `dtrmv`). / 三角行列ベクトル積 `x ← op(A)·x` をインプレースで計算します（BLAS `dtrmv`）。 |
| `static void Trmv<T>(BlasTriangle uplo, BlasTranspose trans, BlasDiagonal diag, int n, ReadOnlySpan<T> a, int lda, Span<T> x)` | Computes the integer triangular matrix-vector product `x ← op(A)·x` in place. / 整数型の三角行列ベクトル積 `x ← op(A)·x` をインプレースで計算します。 |
| `static void Trmv(BlasTriangle uplo, BlasTranspose trans, BlasDiagonal diag, int n, ReadOnlySpan<Complex> a, int lda, Span<Complex> x)` | Computes the complex triangular matrix-vector product `x ← op(A)·x` in place (BLAS `ztrmv`). / 複素三角行列ベクトル積 `x ← op(A)·x` をインプレースで計算します（BLAS `ztrmv`）。 |
| `static void Trsv(BlasTriangle uplo, BlasTranspose trans, BlasDiagonal diag, int n, ReadOnlySpan<float> a, int lda, Span<float> x)` | Solves the triangular linear system `op(A)·x = b` in place (BLAS `strsv`). / 三角連立一次方程式 `op(A)·x = b` をインプレースで解きます（BLAS `strsv`）。 |
| `static void Trsv(BlasTriangle uplo, BlasTranspose trans, BlasDiagonal diag, int n, ReadOnlySpan<double> a, int lda, Span<double> x)` | Solves the triangular linear system `op(A)·x = b` in place (BLAS `dtrsv`). / 三角連立一次方程式 `op(A)·x = b` をインプレースで解きます（BLAS `dtrsv`）。 |
| `static void Trsv(BlasTriangle uplo, BlasTranspose trans, BlasDiagonal diag, int n, ReadOnlySpan<Complex> a, int lda, Span<Complex> x)` | Solves the complex triangular linear system `op(A)·x = b` in place (BLAS `ztrsv`). / 複素三角連立一次方程式 `op(A)·x = b` をインプレースで解きます（BLAS `ztrsv`）。 |

## `enum BlasDiagonal`

Specifies whether a triangular matrix is assumed to have unit diagonal elements (corresponding to the BLAS `DIAG` parameter). / 三角行列の対角要素を 1 とみなすかどうかを指定します（BLAS の `DIAG` 引数に相当）。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `NonUnit` | Uses the stored diagonal elements (`'N'`). / 格納されている対角要素の値をそのまま使用します（`'N'`）。 |
| `Unit` | Assumes all diagonal elements are 1 and does not read the stored diagonal entries (`'U'`). / すべての対角要素を 1 とみなし、格納されている対角要素は参照しません（`'U'`）。 |

## `enum BlasTranspose`

Specifies the transpose operation applied to a matrix in BLAS routines (corresponding to the BLAS `TRANS` parameter). / BLAS ルーチンで行列に適用する転置操作を指定します（BLAS の `TRANS` 引数に相当）。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `None` | Uses the matrix as-is, `A` (`'N'`). / 行列をそのまま `A` として使用します（`'N'`）。 |
| `Transpose` | Uses the transpose `Aᵀ` (`'T'`). / 転置 `Aᵀ` を使用します（`'T'`）。 |
| `ConjugateTranspose` | Uses the conjugate transpose `Aᴴ` (`'C'`). / 共役転置 `Aᴴ` を使用します（`'C'`）。 |

## `enum BlasTriangle`

Specifies which triangular part of a matrix is referenced in BLAS routines (corresponding to the BLAS `UPLO` parameter). / BLAS ルーチンで参照する行列の三角部分を指定します（BLAS の `UPLO` 引数に相当）。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `Upper` | References the upper triangular part (`'U'`). / 上三角部分を参照します（`'U'`）。 |
| `Lower` | References the lower triangular part (`'L'`). / 下三角部分を参照します（`'L'`）。 |

## `class CholeskyDecomposition`

Represents the Cholesky decomposition, `A = LLᵀ`, of a symmetric positive definite matrix. / 対称正定値行列のコレスキー分解 `A = LLᵀ` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Determinant { get; }` | Gets the determinant `det A = Π lᵢᵢ²`, or `double.NaN` if `IsPositiveDefinite` is `false`. / 行列式 `det A = Π lᵢᵢ²` を取得します。`IsPositiveDefinite` が `false` の場合は `double.NaN` を返します。 |
| `bool IsPositiveDefinite { get; }` | Gets a value indicating whether the decomposition currently holds a valid factorization. / 現在有効な分解を保持しているかどうかを示す値を取得します。 |
| `Matrix<double> L { get; }` | Gets the lower triangular factor `L` with positive diagonal entries. / 対角成分が正の下三角因子 `L` を取得します。 |
| `double LogDeterminant { get; }` | Gets the natural logarithm of the determinant, `ln det A = 2 Σ ln lᵢᵢ`, or `double.NaN` if `IsPositiveDefinite` is `false`. / 行列式の自然対数 `ln det A = 2 Σ ln lᵢᵢ` を取得します。`IsPositiveDefinite` が `false` の場合は `double.NaN` を返します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `CholeskyDecomposition Append(ReadOnlyVectorSpan<double> column)` | Returns a new decomposition for the extended matrix `[[A, b], [bᵀ, c]]` obtained by appending one row and column in `O(n²)` time without modifying this instance. / 末尾に 1 行・1 列を追加した拡張行列 `[[A, b], [bᵀ, c]]` のコレスキー分解を `O(n²)` で計算し、新しいインスタンスとして返します（このインスタンスは変更しません）。 |
| `static CholeskyDecomposition Compute(Matrix<double> a)` | Computes the Cholesky decomposition of the specified symmetric positive definite matrix. / 指定した対称正定値行列のコレスキー分解を計算します。 |
| `static CholeskyDecomposition Compute(ReadOnlyMatrixSpan<double> a)` | Computes the Cholesky decomposition of the specified symmetric positive definite matrix view. / 指定した対称正定値行列ビューのコレスキー分解を計算します。 |
| `static CholeskyDecomposition Compute(Matrix<double> a, Matrix<double> destination)` | Computes the Cholesky decomposition and stores the lower triangular factor `L` in `destination`. / コレスキー分解を計算し、下三角因子 `L` を `destination` に格納します。 |
| `static CholeskyDecomposition Compute(ReadOnlyMatrixSpan<double> a, Matrix<double> destination)` | Computes the Cholesky decomposition of a matrix view and stores the lower triangular factor `L` in `destination`. / 行列ビューのコレスキー分解を計算し、下三角因子 `L` を `destination` に格納します。 |
| `double EstimateReciprocalConditionNumber()` | Estimates the reciprocal 1-norm condition number `1 / (‖A‖₁‖A⁻¹‖₁)` in `O(n²)` time. / 1-ノルム条件数の逆数 `1 / (‖A‖₁‖A⁻¹‖₁)` を `O(n²)` で推定します。 |
| `static CholeskyDecomposition FromFactor(ReadOnlyMatrixSpan<double> factor)` | Creates a `CholeskyDecomposition` by copying the lower triangular entries of an existing Cholesky factor `L`. / 既存の下三角因子 `L`（`A = LLᵀ`）の下三角部分をコピーして `CholeskyDecomposition` を生成します。 |
| `Matrix<double> Inverse()` | Computes the symmetric inverse matrix `A⁻¹ = L⁻ᵀL⁻¹`. / 対称な逆行列 `A⁻¹ = L⁻ᵀL⁻¹` を計算します。 |
| `MatrixSpan<double> Inverse(MatrixSpan<double> destination)` | Computes the symmetric inverse matrix `A⁻¹ = L⁻ᵀL⁻¹` and writes it to `destination`. / 対称な逆行列 `A⁻¹ = L⁻ᵀL⁻¹` を計算し、`destination` に書き込みます。 |
| `double InverseQuadraticForm(ReadOnlyVectorSpan<double> x)` | Computes the inverse quadratic form `xᵀA⁻¹x = ‖L⁻¹x‖²`. / 二次形式 `xᵀA⁻¹x = ‖L⁻¹x‖²` を計算します。 |
| `Vector<double> InverseQuadraticForm(ReadOnlyMatrixSpan<double> x)` | Computes the inverse quadratic form `xⱼᵀA⁻¹xⱼ` for each column `xⱼ` of `x`. / `x` の各列 `xⱼ` について二次形式 `xⱼᵀA⁻¹xⱼ` を計算します。 |
| `VectorSpan<double> InverseQuadraticForm(ReadOnlyMatrixSpan<double> x, VectorSpan<double> destination)` | Computes the inverse quadratic form `xⱼᵀA⁻¹xⱼ` for each column `xⱼ` of `x` and writes the results to `destination`. / `x` の各列 `xⱼ` について二次形式 `xⱼᵀA⁻¹xⱼ` を計算し、`destination` に書き込みます。 |
| `void Recompute(ReadOnlyMatrixSpan<double> a)` | Recomputes the Cholesky decomposition for another symmetric matrix `a` of the same order in place, throwing if it is not positive definite. / 同じ次数の別の対称行列 `a` に対してコレスキー分解をインプレースで再計算します。正定値でない場合は例外をスローします。 |
| `double Refine(ReadOnlyMatrixSpan<double> a, ReadOnlyVectorSpan<double> b, VectorSpan<double> x, int maxIterations = 5)` | Improves the solution `x` of `Ax = b` in place using iterative refinement. / 反復改良を用いて連立一次方程式 `Ax = b` の解 `x` をインプレースで高精度化します。 |
| `double Refine(ReadOnlyMatrixSpan<double> a, ReadOnlyMatrixSpan<double> b, MatrixSpan<double> x, int maxIterations = 5)` | Improves the solutions `x` of `AX = B` column by column in place using iterative refinement. / 反復改良を用いて複数右辺の連立一次方程式 `AX = B` の解 `x` を列ごとにインプレースで高精度化します。 |
| `double[] Solve(ReadOnlySpan<double> b)` | Solves the linear system `Ax = b`. / 連立一次方程式 `Ax = b` を解きます。 |
| `Vector<double> Solve(ReadOnlyVectorSpan<double> b)` | Solves the linear system `Ax = b`. / 連立一次方程式 `Ax = b` を解きます。 |
| `Matrix<double> Solve(ReadOnlyMatrixSpan<double> b)` | Solves the linear system `AX = B` with multiple right-hand sides. / 複数右辺の連立一次方程式 `AX = B` を解きます。 |
| `Span<double> Solve(ReadOnlySpan<double> b, Span<double> destination)` | Solves the linear system `Ax = b` and writes the solution to `destination`. / 連立一次方程式 `Ax = b` を解き、解を `destination` に書き込みます。 |
| `VectorSpan<double> Solve(ReadOnlyVectorSpan<double> b, VectorSpan<double> destination)` | Solves the linear system `Ax = b` and writes the solution to `destination`. / 連立一次方程式 `Ax = b` を解き、解を `destination` に書き込みます。 |
| `MatrixSpan<double> Solve(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination)` | Solves the linear system `AX = B` with multiple right-hand sides and writes the solutions to `destination`. / 複数右辺の連立一次方程式 `AX = B` を解き、解を `destination` に書き込みます。 |
| `bool TryAppend(ReadOnlyVectorSpan<double> column, out CholeskyDecomposition result)` | Attempts to compute a new decomposition for the extended matrix `[[A, b], [bᵀ, c]]` by appending one row and column in `O(n²)` time. / 末尾に 1 行・1 列を追加した拡張行列 `[[A, b], [bᵀ, c]]` のコレスキー分解を `O(n²)` で試みます。 |
| `static bool TryCompute(Matrix<double> a, out CholeskyDecomposition result)` | Attempts to compute the Cholesky decomposition of the specified symmetric matrix. / 指定した対称行列のコレスキー分解を試みます。 |
| `static bool TryCompute(ReadOnlyMatrixSpan<double> a, out CholeskyDecomposition result)` | Attempts to compute the Cholesky decomposition of the specified symmetric matrix view. / 指定した対称行列ビューのコレスキー分解を試みます。 |
| `static bool TryCompute(Matrix<double> a, Matrix<double> destination, out CholeskyDecomposition result)` | Attempts to compute the Cholesky decomposition and stores the lower triangular factor `L` in `destination`. / コレスキー分解を試み、下三角因子 `L` を `destination` に格納します。 |
| `static bool TryCompute(ReadOnlyMatrixSpan<double> a, Matrix<double> destination, out CholeskyDecomposition result)` | Attempts to compute the Cholesky decomposition of a matrix view and stores the lower triangular factor `L` in `destination`. / 行列ビューのコレスキー分解を試み、下三角因子 `L` を `destination` に格納します。 |
| `bool TryDowndate(ReadOnlyVectorSpan<double> x)` | Attempts an in-place rank-1 Cholesky downdate for `A ← A − xxᵀ` in `O(n²)` time. / ランク 1 ダウンデート `A ← A − xxᵀ` に合わせて `L` を `O(n²)` でインプレース更新することを試みます。 |
| `bool TryRecompute(ReadOnlyMatrixSpan<double> a)` | Attempts to recompute the Cholesky decomposition for another symmetric matrix `a` of the same order, overwriting `L` in place without allocating. / 同じ次数の別の対称行列 `a` に対してコレスキー分解の再計算を試み、`L` を新規アロケーションなしでインプレース更新します。 |
| `void Update(ReadOnlyVectorSpan<double> x)` | Performs an in-place rank-1 Cholesky update for `A ← A + xxᵀ` in `O(n²)` time. / ランク 1 更新 `A ← A + xxᵀ` に合わせて `L` を `O(n²)` でインプレース更新します。 |

## `static class DenseExtensions`

Provides extension methods for converting arrays and spans to dense containers and computing matrix decompositions. / 配列やスパンから密コンテナへの変換と、行列分解の計算を行う拡張メソッドを提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static CholeskyDecomposition Cholesky(this Matrix<double> matrix)` | Computes the Cholesky decomposition `A = LLᵀ` of the symmetric positive-definite matrix. / 対称正定値行列のコレスキー分解 `A = LLᵀ` を計算します。 |
| `static CholeskyDecomposition Cholesky(this ReadOnlyMatrixSpan<double> matrix)  (+1 overloads)` | Computes the Cholesky decomposition `A = LLᵀ` of the symmetric positive-definite matrix view. / 対称正定値行列ビューのコレスキー分解 `A = LLᵀ` を計算します。 |
| `static EigenDecomposition Eigen(this Matrix<double> matrix, bool computeVectors = true)` | Computes the eigendecomposition `AV = VD` of a general real square matrix. / 一般の実正方行列の固有値分解 `AV = VD` を計算します。 |
| `static EigenDecomposition Eigen(this ReadOnlyMatrixSpan<double> matrix, bool computeVectors = true)  (+1 overloads)` | Computes the eigendecomposition `AV = VD` of a general real square matrix view. / 一般の実正方行列ビューの固有値分解 `AV = VD` を計算します。 |
| `static LuDecomposition Lu(this Matrix<double> matrix)` | Computes the LU decomposition with partial pivoting `PA = LU` of the square matrix. / 正方行列の部分ピボット付き LU 分解 `PA = LU` を計算します。 |
| `static LuDecomposition Lu(this ReadOnlyMatrixSpan<double> matrix)  (+1 overloads)` | Computes the LU decomposition with partial pivoting `PA = LU` of the square matrix view. / 正方行列ビューの部分ピボット付き LU 分解 `PA = LU` を計算します。 |
| `static QrDecomposition Qr(this Matrix<double> matrix)` | Computes the thin QR decomposition `A = QR` of the matrix. / 行列の薄い QR 分解 `A = QR` を計算します。 |
| `static QrDecomposition Qr(this ReadOnlyMatrixSpan<double> matrix)  (+1 overloads)` | Computes the thin QR decomposition `A = QR` of the matrix view. / 行列ビューの薄い QR 分解 `A = QR` を計算します。 |
| `static SingularValueDecomposition Svd(this Matrix<double> matrix, bool computeVectors = true)` | Computes the thin singular value decomposition `A = UΣVᵀ` of the matrix. / 行列の薄い特異値分解 `A = UΣVᵀ` を計算します。 |
| `static SingularValueDecomposition Svd(this ReadOnlyMatrixSpan<double> matrix, bool computeVectors = true)  (+1 overloads)` | Computes the thin singular value decomposition `A = UΣVᵀ` of the matrix view. / 行列ビューの薄い特異値分解 `A = UΣVᵀ` を計算します。 |
| `static SymmetricEigenDecomposition SymmetricEigen(this Matrix<double> matrix, bool computeVectors = true)` | Computes the eigendecomposition `A = VΛVᵀ` of a real symmetric matrix. / 実対称行列の固有値分解 `A = VΛVᵀ` を計算します。 |
| `static SymmetricEigenDecomposition SymmetricEigen(this ReadOnlyMatrixSpan<double> matrix, bool computeVectors = true)  (+1 overloads)` | Computes the eigendecomposition `A = VΛVᵀ` of a real symmetric matrix view. / 実対称行列ビューの固有値分解 `A = VΛVᵀ` を計算します。 |
| `static Matrix<T> ToMatrix<T>(this T[,] values)` | Creates a new `Matrix` by copying the elements of the specified two-dimensional array. / 指定した 2 次元配列の要素をコピーして新しい `Matrix` を作成します。 |
| `static Vector<T> ToVector<T>(this T[] values)` | Creates a new `Vector` by copying the elements of the specified array. / 指定した配列の要素をコピーして新しい `Vector` を作成します。 |
| `static Vector<T> ToVector<T>(this ReadOnlySpan<T> values)` | Creates a new `Vector` by copying the elements of the specified read-only span. / 指定した読み取り専用スパンの要素をコピーして新しい `Vector` を作成します。 |
| `static Vector<T> ToVector<T>(this Span<T> values)` | Creates a new `Vector` by copying the elements of the specified span. / 指定したスパンの要素をコピーして新しい `Vector` を作成します。 |

## `class EigenDecomposition`

Represents the eigendecomposition `AV = VD` of a general real square matrix. / 一般の実正方行列の固有値分解 `AV = VD` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `Complex[] Values { get; }` | Gets the computed complex eigenvalues (complex conjugate pairs appear consecutively with the positive imaginary part first). / 計算された複素固有値を取得します（複素共役対は虚部が正のものが先に連続して並びます）。 |
| `Matrix<double>? Vectors { get; }` | Gets the real-packed eigenvector matrix, or `null` if eigenvectors were not computed. / 実形式で格納された固有ベクトル行列を取得します（固有ベクトルを計算しなかった場合は `null`）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static EigenDecomposition Compute(ReadOnlyMatrixSpan<double> a, bool computeVectors = true)` | Computes the eigendecomposition of a general real square matrix view. / 一般の実正方行列ビューの固有値分解を計算します。 |
| `static EigenDecomposition Compute(Matrix<double> a, bool computeVectors = true, bool overwriteInput = false)` | Computes the eigendecomposition of a general real square matrix. / 一般の実正方行列の固有値分解を計算します。 |
| `Complex[] GetVector(int index)` | Extracts the complex eigenvector corresponding to the eigenvalue at `index`. / `index` 番目の固有値に対応する複素固有ベクトルを取り出します。 |

## `class LuDecomposition`

Represents the LU decomposition with partial pivoting, `PA = LU`, of a square matrix. / 正方行列の部分ピボット付き LU 分解 `PA = LU` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Determinant { get; }` | Gets the determinant `det A = (det P)·Π uᵢᵢ`. / 行列式 `det A = (det P)·Π uᵢᵢ` を取得します。 |
| `int DeterminantSign { get; }` | Gets the sign of the determinant. / 行列式の符号を取得します。 |
| `bool IsSingular { get; }` | Gets a value indicating whether an exact zero pivot was encountered during factorization. / 分解中に厳密に 0 のピボットが発生した（特異である）かどうかを示す値を取得します。 |
| `Matrix<double> L { get; }` | Gets the unit lower triangular factor `L` (`n × n`). / 対角成分が 1 の下三角因子 `L`（`n × n`）を取得します。 |
| `double LogAbsDeterminant { get; }` | Gets the natural logarithm of the absolute determinant, `ln \|det A\| = Σ ln \|uᵢᵢ\|`. / 行列式の絶対値の自然対数 `ln \|det A\| = Σ ln \|uᵢᵢ\|` を取得します。 |
| `int Order { get; }` | Gets the order `n` of the factored matrix. / 分解された行列の次数 `n` を取得します。 |
| `int[] Permutation { get; }` | Gets the row permutation `P` as a new index array. / 行の置換 `P` を新しいインデックス配列として取得します。 |
| `Matrix<double> U { get; }` | Gets the upper triangular factor `U` (`n × n`). / 上三角因子 `U`（`n × n`）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static LuDecomposition Compute(ReadOnlyMatrixSpan<double> a)` | Computes the LU decomposition with partial pivoting of the specified square matrix view. / 指定した正方行列ビューの部分ピボット付き LU 分解を計算します。 |
| `static LuDecomposition Compute(Matrix<double> a, bool overwriteInput = false)` | Computes the LU decomposition with partial pivoting of the specified square matrix. / 指定した正方行列の部分ピボット付き LU 分解を計算します。 |
| `double EstimateReciprocalConditionNumber()` | Estimates the reciprocal 1-norm condition number `1 / (‖A‖₁‖A⁻¹‖₁)` in `O(n²)` time. / 1-ノルム条件数の逆数 `1 / (‖A‖₁‖A⁻¹‖₁)` を `O(n²)` で推定します。 |
| `Matrix<double> Inverse()` | Computes the inverse matrix `A⁻¹`. / 逆行列 `A⁻¹` を計算します。 |
| `MatrixSpan<double> Inverse(MatrixSpan<double> destination)` | Computes the inverse matrix `A⁻¹` and writes it to `destination`. / 逆行列 `A⁻¹` を計算し、`destination` に書き込みます。 |
| `void Recompute(ReadOnlyMatrixSpan<double> a)` | Recomputes the LU decomposition for another square matrix `a` of the same order, overwriting the existing factor storage in place without allocating. / 同じ次数の別の正方行列 `a` に対して LU 分解を再計算し、既存の因子ストレージを新規アロケーションなしでインプレース更新します。 |
| `double Refine(ReadOnlyMatrixSpan<double> a, ReadOnlyVectorSpan<double> b, VectorSpan<double> x, int maxIterations = 5)` | Improves the solution `x` of `Ax = b` in place using iterative refinement. / 反復改良を用いて連立一次方程式 `Ax = b` の解 `x` をインプレースで高精度化します。 |
| `double Refine(ReadOnlyMatrixSpan<double> a, ReadOnlyMatrixSpan<double> b, MatrixSpan<double> x, int maxIterations = 5)` | Improves the solutions `x` of `AX = B` column by column in place using iterative refinement. / 反復改良を用いて複数右辺の連立一次方程式 `AX = B` の解 `x` を列ごとにインプレースで高精度化します。 |
| `Vector<double> Solve(ReadOnlyVectorSpan<double> b)` | Solves the linear system `Ax = b`. / 連立一次方程式 `Ax = b` を解きます。 |
| `Matrix<double> Solve(ReadOnlyMatrixSpan<double> b)` | Solves the linear system `AX = B` with multiple right-hand sides. / 複数右辺の連立一次方程式 `AX = B` を解きます。 |
| `VectorSpan<double> Solve(ReadOnlyVectorSpan<double> b, VectorSpan<double> destination)` | Solves the linear system `Ax = b` and writes the solution to `destination`. / 連立一次方程式 `Ax = b` を解き、解を `destination` に書き込みます。 |
| `MatrixSpan<double> Solve(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination)` | Solves the linear system `AX = B` with multiple right-hand sides and writes the solutions to `destination`. / 複数右辺の連立一次方程式 `AX = B` を解き、解を `destination` に書き込みます。 |
| `Vector<double> SolveTransposed(ReadOnlyVectorSpan<double> b)` | Solves the transposed linear system `Aᵀx = b` using the existing factors. / 既存の因子を用いて転置連立一次方程式 `Aᵀx = b` を解きます。 |
| `Matrix<double> SolveTransposed(ReadOnlyMatrixSpan<double> b)` | Solves the transposed linear system `AᵀX = B` with multiple right-hand sides. / 複数右辺の転置連立一次方程式 `AᵀX = B` を解きます。 |
| `VectorSpan<double> SolveTransposed(ReadOnlyVectorSpan<double> b, VectorSpan<double> destination)` | Solves the transposed linear system `Aᵀx = b` and writes the solution to `destination`. / 転置連立一次方程式 `Aᵀx = b` を解き、解を `destination` に書き込みます。 |
| `MatrixSpan<double> SolveTransposed(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination)` | Solves the transposed linear system `AᵀX = B` with multiple right-hand sides and writes the solutions to `destination`. / 複数右辺の転置連立一次方程式 `AᵀX = B` を解き、解を `destination` に書き込みます。 |

## `class Matrix<TElement>`

Represents a dense column-major two-dimensional numerical matrix. / 列優先レイアウトの 2 次元密行列を表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Matrix(TElement[,] values)` | Initializes a new matrix by copying the elements of a two-dimensional array. / 2 次元配列の要素をコピーして新しい行列を初期化します。 |
| `Matrix(int rows, int columns)` | Initializes a new zero-filled matrix with the specified dimensions. / 指定した行数と列数の零行列を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `TElement this[int row, int column] { get; set; }` | Gets or sets the element at the specified row and column. / 指定した行および列の要素を取得または設定します。 |
| `MatrixSpan<TElement> this[Range rows, Range columns] { get; }` | Gets a zero-copy writable view of the specified submatrix. / 指定した範囲の部分行列を参照する、コピーなしの書き込み可能なビューを取得します。 |
| `MatrixVectors<TElement> ColumnVectors { get; }` | Gets an indexed, allocation-free enumerable view over the columns of this matrix. / この行列の各列に対するインデックスアクセスと、アロケーションなしの列挙を提供するビューを取得します。 |
| `int Columns { get; }` | Gets the number of columns in the matrix. / 行列の列数を取得します。 |
| `bool IsSquare { get; }` | Gets a value indicating whether the matrix is square (`Rows == Columns`). / 行列が正方行列（`Rows == Columns`）かどうかを示す値を取得します。 |
| `int Length { get; }` | Gets the total number of elements (`Rows * Columns`). / 総要素数（`Rows * Columns`）を取得します。 |
| `MatrixVectors<TElement> RowVectors { get; }` | Gets an indexed, allocation-free enumerable view over the rows of this matrix. / この行列の各行に対するインデックスアクセスと、アロケーションなしの列挙を提供するビューを取得します。 |
| `int Rows { get; }` | Gets the number of rows in the matrix. / 行列の行数を取得します。 |
| `MatrixSpan<TElement> T { get; }` | Gets a zero-copy writable view of the transpose `Aᵀ` (without complex conjugation). / 転置 `Aᵀ` を参照するコピーなしの書き込み可能なビューを取得します（複素共役は取りません）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MatrixSpan<TElement> AsMatrixSpan()` | Returns a writable `MatrixSpan` view over the entire matrix. / 行列全体を参照する書き込み可能な `MatrixSpan` ビューを返します。 |
| `Span<TElement> AsSpan()` | Returns a `Span` sharing the underlying column-major contiguous storage. / 内部の列優先連続格納領域を共有する `Span` を返します。 |
| `Vector<TElement> AsVector()` | Reinterprets this matrix as a vector in column-major order sharing the same underlying storage. / 同じ格納領域を共有する列優先順のベクトルとしてこの行列を再解釈します。 |
| `ReadOnlyTensorSpan<TElement> Broadcast(int count)` | Returns a zero-copy read-only rank-3 tensor view that broadcasts this matrix `count` times along the third axis. / この行列を第 3 軸方向に `count` 個ブロードキャストした、コピーなしの読み取り専用 3 階テンソルビューを返します。 |
| `Matrix<TElement> Clone()` | Creates a deep copy of this matrix with independent storage. / 独立した格納領域を持つこの行列の複製を作成します。 |
| `VectorSpan<TElement> Column(int column)` | Returns a zero-copy contiguous writable view of the specified column. / 指定した列を参照するコピーなしの連続した書き込み可能なビューを返します。 |
| `Matrix<TTo> ConvertChecked<TTo>()` | Converts each element to `TTo` using checked numeric conversion (`INumberBase.CreateChecked`). / チェック付きの数値変換（`INumberBase.CreateChecked`）を用いて各要素を `TTo` に変換します。 |
| `VectorSpan<TElement> Diagonal()` | Returns a zero-copy writable view of the main diagonal (length `min(Rows, Columns)`). / 主対角成分を参照するコピーなしの書き込み可能なビュー（長さ `min(Rows, Columns)`）を返します。 |
| `static Matrix<TElement> FromColumnMajor(int rows, int columns, ReadOnlySpan<TElement> values)` | Creates a new matrix by copying elements stored in column-major order. / 列優先順で格納された要素をコピーして新しい行列を作成します。 |
| `static Matrix<TElement> FromColumnMajor(int rows, int columns, IEnumerable<TElement> values)` | Creates a new matrix by copying the elements of a sequence enumerated in column-major order. / 列優先順に列挙されるシーケンスの要素をコピーして新しい行列を作成します。 |
| `static Matrix<TElement> FromDiagonal(ReadOnlySpan<TElement> values)` | Creates a square diagonal matrix with the specified diagonal entries. / 指定した対角成分を持つ正方対角行列を作成します。 |
| `static Matrix<TElement> FromRowMajor(int rows, int columns, ReadOnlySpan<TElement> values)` | Creates a new column-major matrix by copying and reordering elements stored in row-major order. / 行優先順で格納された要素を列優先順に並べ替えてコピーし、新しい行列を作成します。 |
| `static Matrix<TElement> FromRowMajor(int rows, int columns, IEnumerable<TElement> values)` | Creates a new column-major matrix by copying the elements of a sequence enumerated in row-major order. / 行優先順に列挙されるシーケンスの要素を列優先順に並べ替えてコピーし、新しい行列を作成します。 |
| `static Matrix<TElement> Generate<TOperator>(int rows, int columns)` | Creates a new matrix whose elements are computed from their indices using a stateless operator: `result[i, j] = TOperator(i, j)`. / 状態を持たない演算子を用いて添字から各要素を計算した新しい行列（`result[i, j] = TOperator(i, j)`）を作成します。 |
| `static Matrix<TElement> Generate<TOperator>(int rows, int columns, TOperator op)` | Creates a new matrix whose elements are computed from their indices using a stateful operator: `result[i, j] = op(i, j)`. / 状態を持つ演算子を用いて添字から各要素を計算した新しい行列（`result[i, j] = op(i, j)`）を作成します。 |
| `static Matrix<TElement> Generate(int rows, int columns, Func<int, int, TElement> op)` | Creates a new matrix whose elements are computed from their indices using a delegate: `result[i, j] = op(i, j)`. / デリゲートを用いて添字から各要素を計算した新しい行列（`result[i, j] = op(i, j)`）を作成します。 |
| `static Matrix<TElement> GenerateBand<TOperator>(int rows, int columns, int lowerBandwidth, int upperBandwidth)` | Creates a dense band matrix by evaluating `TOperator(i, j)` for `-lowerBandwidth <= j - i <= upperBandwidth` and setting elements outside the band to zero. / `-lowerBandwidth <= j - i <= upperBandwidth` の範囲を状態を持たない演算子 `TOperator(i, j)` で計算し、帯外の要素を 0 とする密行列を作成します。 |
| `static Matrix<TElement> GenerateBand<TOperator>(int rows, int columns, int lowerBandwidth, int upperBandwidth, TOperator op)` | Creates a dense band matrix by evaluating `op(i, j)` for `-lowerBandwidth <= j - i <= upperBandwidth` and setting elements outside the band to zero. / `-lowerBandwidth <= j - i <= upperBandwidth` の範囲を状態を持つ演算子 `op(i, j)` で計算し、帯外の要素を 0 とする密行列を作成します。 |
| `static Matrix<TElement> GenerateBand(int rows, int columns, int lowerBandwidth, int upperBandwidth, Func<int, int, TElement> op)` | Creates a dense band matrix by evaluating `op` inside the band and setting elements outside the band to zero. / 帯内の要素をデリゲート `op` で計算し、帯外の要素を 0 とする密行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric<TOperator>(int order)` | Creates a symmetric matrix by evaluating a stateless operator `TOperator(i, j)` for the lower triangle (`i >= j`) and mirroring it to the upper triangle. / 下三角部分（`i >= j`）を状態を持たない演算子 `TOperator(i, j)` で計算し、上三角部分へ対称にコピーした新しい対称行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric<TOperator>(int order, TOperator op)` | Creates a symmetric matrix by evaluating a stateful operator `op(i, j)` for the lower triangle (`i >= j`) and mirroring it to the upper triangle. / 下三角部分（`i >= j`）を状態を持つ演算子 `op(i, j)` で計算し、上三角部分へ対称にコピーした新しい対称行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric(int order, Func<int, int, TElement> op)` | Creates a symmetric matrix by evaluating `op` for the lower triangle (`i >= j`) and mirroring it to the upper triangle. / 下三角部分（`i >= j`）をデリゲート `op` で計算し、上三角部分へ対称にコピーした新しい対称行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric<TOperator>(int order, int bandwidth)` | Creates a symmetric band matrix by evaluating `TOperator(i, j)` for `0 <= i - j <= bandwidth`, mirroring to the upper triangle, and zeroing elements outside the band. / `0 <= i - j <= bandwidth` の範囲を状態を持たない演算子 `TOperator(i, j)` で計算して上三角へ対称にコピーし、帯外を 0 とする新しい対称帯行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric<TOperator>(int order, int bandwidth, TOperator op)` | Creates a symmetric band matrix by evaluating `op(i, j)` for `0 <= i - j <= bandwidth`, mirroring to the upper triangle, and zeroing elements outside the band. / `0 <= i - j <= bandwidth` の範囲を状態を持つ演算子 `op(i, j)` で計算して上三角へ対称にコピーし、帯外を 0 とする新しい対称帯行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric(int order, int bandwidth, Func<int, int, TElement> op)` | Creates a symmetric band matrix by evaluating `op` for the lower half of the band, mirroring to the upper triangle, and zeroing elements outside the band. / 帯の下半分をデリゲート `op` で計算して上三角へ対称にコピーし、帯外を 0 とする新しい対称帯行列を作成します。 |
| `static Matrix<TElement> Identity(int size)` | Creates an identity matrix of the specified order. / 指定した次数の単位行列を作成します。 |
| `VectorSpan<TElement> Row(int row)` | Returns a zero-copy writable view of the specified row (with stride equal to `Rows`). / 指定した行を参照するコピーなしの書き込み可能なビュー（ストライドは `Rows`）を返します。 |
| `TElement[,] ToArray()` | Copies the elements of this matrix to a new two-dimensional array preserving indices. / 添字を維持してこの行列の要素を新しい 2 次元配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the matrix dimensions and up to the leading 8 × 8 elements. / 行列の形状と先頭 8 × 8 までの要素を含む文字列表現を返します。 |
| `Vector<TElement> ToVector()` | Copies the elements of this matrix in column-major order into a new vector. / この行列の要素を列優先順で新しいベクトルへコピーします。 |
| `TensorSpan<TElement> Unsqueeze(int axis)` | Returns a zero-copy writable rank-3 tensor view with a length-1 axis inserted at `axis`. / 位置 `axis` に長さ 1 の軸を挿入した、コピーなしの書き込み可能な 3 階テンソルビューを返します。 |

**演算子**

`Matrix<TElement> operator +(Matrix<TElement> a, Matrix<TElement> b)` / `Matrix<TElement> operator +(Matrix<TElement> a, TElement scalar)` / `Matrix<TElement> operator +(TElement scalar, Matrix<TElement> a)` / `void operator +=(ReadOnlyMatrixSpan<TElement> other)` / `void operator +=(TElement scalar)` / `Matrix<TElement> operator /(Matrix<TElement> a, TElement scalar)` / `void operator /=(TElement scalar)` / `explicit operator TElement[,](Matrix<TElement> matrix)` / `explicit operator Matrix<TElement>(TElement[,] values)` / `implicit operator MatrixSpan<TElement>(Matrix<TElement> matrix)` / `implicit operator ReadOnlyMatrixSpan<TElement>(Matrix<TElement> matrix)` / `void operator *=(TElement scalar)` / `Matrix<TElement> operator *(Matrix<TElement> a, Matrix<TElement> b)` / `Matrix<TElement> operator *(Matrix<TElement> a, TElement scalar)` / `Matrix<TElement> operator *(TElement scalar, Matrix<TElement> a)` / `Matrix<TElement> operator -(Matrix<TElement> a, Matrix<TElement> b)` / `Matrix<TElement> operator -(Matrix<TElement> a, TElement scalar)` / `Matrix<TElement> operator -(TElement scalar, Matrix<TElement> a)` / `void operator -=(ReadOnlyMatrixSpan<TElement> other)` / `void operator -=(TElement scalar)` / `Matrix<TElement> operator -(Matrix<TElement> a)`

## `readonly ref struct MatrixSpan<TElement>`

Represents a zero-copy, strided writable view over a two-dimensional matrix. / ストライド付きの 2 次元行列を参照する、コピーなしの書き込み可能なビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `MatrixSpan(Span<TElement> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a writable view over the specified span with explicit shape and strides. / 形状とストライドを指定して領域を参照する書き込み可能なビューを初期化します。 |
| `MatrixSpan(Span<TElement> data, int rows, int columns)` | Initializes a writable view over a contiguous column-major span. / 列優先の連続領域を参照する書き込み可能なビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ref TElement this[int row, int column] { get; }` | Gets a writable reference to the element at the specified row and column. / 指定した行および列の要素への書き込み可能な参照を取得します。 |
| `MatrixSpan<TElement> this[Range rows, Range columns] { get; }` | Gets a zero-copy writable view of the specified submatrix. / 指定した範囲の部分行列を参照する書き込み可能なビューを取得します。 |
| `MatrixVectors<TElement> ColumnVectors { get; }` | Gets an indexed, allocation-free enumerable view over the columns of this view. / このビューの各列に対するインデックスアクセスと、アロケーションなしの列挙を提供するビューを取得します。 |
| `int Columns { get; }` | Gets the number of columns in the view. / ビューの列数を取得します。 |
| `Span<TElement> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements (`Rows * Columns`). / 総要素数（`Rows * Columns`）を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[Rows, Columns]` of the view. / ビューの形状 `[Rows, Columns]` を取得します。 |
| `int Rank { get; }` | Gets the number of dimensions, which is always 2. / 次元数（常に 2）を取得します。 |
| `MatrixVectors<TElement> RowVectors { get; }` | Gets an indexed, allocation-free enumerable view over the rows of this view. / このビューの各行に対するインデックスアクセスと、アロケーションなしの列挙を提供するビューを取得します。 |
| `int Rows { get; }` | Gets the number of rows in the view. / ビューの行数を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element strides along each axis (0 for axes of length 0 or 1). / 各軸の要素単位のストライドを取得します（長さが 0 または 1 の軸は 0）。 |
| `MatrixSpan<TElement> T { get; }` | Gets a zero-copy writable view of the transpose `Aᵀ` (swapping strides without copying or conjugating). / 転置 `Aᵀ` の書き込み可能なビューを取得します（ストライドの交換のみでコピーや複素共役は行いません）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<TElement> AsReadOnly()` | Returns a read-only view over the same elements. / 同じ要素を参照する読み取り専用ビューを返します。 |
| `ReadOnlyTensorSpan<TElement> Broadcast(int count)` | Returns a zero-copy read-only `[Rows, Columns, count]` tensor view repeating this matrix `count` times along the third axis. / この行列を第 3 軸方向に `count` 個繰り返す、コピーなしの読み取り専用 `[Rows, Columns, count]` テンソルビューを返します。 |
| `VectorSpan<TElement> Column(int column)` | Returns a zero-copy writable view of the specified column. / 指定した列を参照する書き込み可能なビューを返します。 |
| `void CopyTo(MatrixSpan<TElement> destination)` | Copies the elements of this view into a destination view of the same shape. / このビューの要素を同じ形状の出力先ビューへコピーします。 |
| `static MatrixSpan<TElement> Create(ref TElement reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a writable matrix view from a reference to the first element, shape, and strides. / 先頭要素への参照・形状・ストライドから書き込み可能な行列ビューを作成します。 |
| `VectorSpan<TElement> Diagonal()` | Returns a zero-copy writable view of the main diagonal (length `min(Rows, Columns)`). / 主対角成分を参照する書き込み可能なビュー（長さ `min(Rows, Columns)`）を返します。 |
| `void Fill(TElement value)` | Fills all elements of the matrix view with the specified value. / 行列ビューのすべての要素を指定した値で埋めます。 |
| `VectorSpan<TElement> Row(int row)` | Returns a zero-copy writable view of the specified row. / 指定した行を参照する書き込み可能なビューを返します。 |
| `TElement[,] ToArray()` | Copies the elements of this view into a new two-dimensional array preserving indices. / 添字を維持してこのビューの要素を新しい 2 次元配列へコピーします。 |
| `Matrix<TElement> ToMatrix()` | Copies the elements of this view into a new `Matrix`. / このビューの要素を新しい `Matrix` へコピーします。 |
| `string ToString()` | Returns a string representation containing the view dimensions and up to the leading 8 × 8 elements. / ビューの形状と先頭 8 × 8 までの要素を含む文字列表現を返します。 |
| `bool TryGetContiguousSpan(out Span<TElement> span)` | Attempts to get the elements of this view as a single contiguous column-major `Span` without copying. / このビューの要素を、コピーせずに 1 つの列優先の連続した `Span` として取得することを試みます。 |
| `TensorSpan<TElement> Unsqueeze(int axis)` | Returns a zero-copy writable rank-3 tensor view with a length-1 axis inserted at `axis`. / 位置 `axis` に長さ 1 の軸を挿入した、コピーなしの書き込み可能な 3 階テンソルビューを返します。 |

**演算子**

`Matrix<TElement> operator +(MatrixSpan<TElement> a, MatrixSpan<TElement> b)` / `Matrix<TElement> operator /(MatrixSpan<TElement> a, TElement scalar)` / `implicit operator ReadOnlyMatrixSpan<TElement>(MatrixSpan<TElement> view)` / `Matrix<TElement> operator *(MatrixSpan<TElement> a, MatrixSpan<TElement> b)` / `Matrix<TElement> operator *(MatrixSpan<TElement> a, TElement scalar)` / `Matrix<TElement> operator *(TElement scalar, MatrixSpan<TElement> a)` / `Matrix<TElement> operator -(MatrixSpan<TElement> a, MatrixSpan<TElement> b)` / `Matrix<TElement> operator -(MatrixSpan<TElement> a)`

## `readonly ref struct MatrixVectors<TElement>`

Provides indexed writable access and allocation-free enumeration over the rows or columns of a matrix. / 行列の各行または各列に対する書き込み可能なインデックスアクセスと、アロケーションなしの列挙を提供するビューです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `VectorSpan<TElement> this[int index] { get; }` | Gets a writable view of the vector at the specified index. / 指定したインデックスにあるベクトルの書き込み可能なビューを取得します。 |
| `int Count { get; }` | Gets the number of vectors (rows or columns) in the view. / ビューに含まれるベクトル（行または列）の個数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyMatrixVectors<TElement> AsReadOnly()` | Returns a read-only view over the same vectors. / 同じベクトルを参照する読み取り専用ビューを返します。 |
| `MatrixVectors<TElement>.Enumerator GetEnumerator()` | Returns an enumerator that iterates through the vectors in index order. / ベクトルをインデックス順に反復処理する列挙子を返します。 |

**演算子**

`implicit operator ReadOnlyMatrixVectors<TElement>(MatrixVectors<TElement> vectors)`

### `ref struct MatrixVectors<TElement>.Enumerator`

Enumerates the writable rows or columns of a matrix without allocation. / 行列の書き込み可能な行または列をアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `VectorSpan<TElement> Current { get; }` | Gets the vector at the current position of the enumerator. / 列挙子の現在位置にあるベクトルを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next vector. / 列挙子を次のベクトルへ進めます。 |

## `class QrDecomposition`

Represents the thin QR decomposition `A = QR` of a real matrix. / 実行列の薄い QR 分解 `A = QR` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Columns { get; }` | Gets the number of columns `n` of the original matrix. / 元の行列の列数 `n` を取得します。 |
| `Matrix<double> Q { get; }` | Gets the `m × min(m, n)` matrix `Q` with orthonormal columns. / 正規直交列を持つ `m × min(m, n)` 行列 `Q` を取得します。 |
| `Matrix<double> R { get; }` | Gets the `min(m, n) × n` upper trapezoidal factor `R`. / `min(m, n) × n` の上台形行列 `R` を取得します。 |
| `int Rows { get; }` | Gets the number of rows `m` of the original matrix. / 元の行列の行数 `m` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static QrDecomposition Compute(ReadOnlyMatrixSpan<double> a)` | Computes the QR decomposition of the matrix view `a` and immediately materializes `Q` and `R`. / 行列ビュー `a` の QR 分解を計算し、`Q` および `R` を直ちに生成します。 |
| `static QrDecomposition Compute(Matrix<double> a, bool overwriteInput = false)` | Computes the QR decomposition of `a` and immediately materializes `Q` and `R`. / `a` の QR 分解を計算し、`Q` および `R` を直ちに生成します。 |
| `static QrDecomposition ComputeFactors(ReadOnlyMatrixSpan<double> a)` | Computes only the compact Householder factorization of the matrix view `a`, deferring materialization of `Q` and `R` until accessed. / 行列ビュー `a` のコンパクトなハウスホルダー因子のみを計算し、`Q` と `R` の生成を初回アクセス時まで遅延します。 |
| `static QrDecomposition ComputeFactors(Matrix<double> a, bool overwriteInput = false)` | Computes only the compact Householder factorization, deferring materialization of `Q` and `R` until accessed. / コンパクトなハウスホルダー因子のみを計算し、`Q` と `R` の生成を初回アクセス時まで遅延します。 |
| `void Recompute(ReadOnlyMatrixSpan<double> a)` | Recomputes the QR decomposition in place for another matrix `a` of the same dimensions, reusing existing buffers without heap allocation. / 同じ形状の別の行列 `a` を再分解し、既存の領域とオブジェクトを再利用してインプレースで更新します（追加のヒープアロケーションなし）。 |
| `double[] Solve(ReadOnlySpan<double> b)` | Computes the linear least-squares solution `argmin ‖Ax - b‖₂` assuming `Rows >= Columns` and full column rank. / `Rows >= Columns` かつ列フルランクのもとで最小二乗解 `argmin ‖Ax - b‖₂` を計算します。 |
| `Vector<double> Solve(ReadOnlyVectorSpan<double> b)` | Computes the linear least-squares solution `argmin ‖Ax - b‖₂` assuming `Rows >= Columns` and full column rank. / `Rows >= Columns` かつ列フルランクのもとで最小二乗解 `argmin ‖Ax - b‖₂` を計算します。 |
| `Matrix<double> Solve(ReadOnlyMatrixSpan<double> b)` | Computes the linear least-squares solutions `argmin ‖AX - B‖_F` for multiple right-hand sides assuming `Rows >= Columns` and full column rank. / `Rows >= Columns` かつ列フルランクのもとで、複数右辺に対する最小二乗解 `argmin ‖AX - B‖_F` を計算します。 |
| `Span<double> Solve(ReadOnlySpan<double> b, Span<double> destination)` | Computes the linear least-squares solution `argmin ‖Ax - b‖₂` and writes it into `destination`. / 最小二乗解 `argmin ‖Ax - b‖₂` を計算し、`destination` に書き込みます。 |
| `VectorSpan<double> Solve(ReadOnlyVectorSpan<double> b, VectorSpan<double> destination)` | Computes the linear least-squares solution `argmin ‖Ax - b‖₂` and writes it into `destination`. / 最小二乗解 `argmin ‖Ax - b‖₂` を計算し、`destination` に書き込みます。 |
| `MatrixSpan<double> Solve(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination)` | Computes the linear least-squares solutions `argmin ‖AX - B‖_F` for multiple right-hand sides and writes them into `destination`. / 複数右辺に対する最小二乗解 `argmin ‖AX - B‖_F` を計算し、`destination` に書き込みます。 |

## `readonly ref struct ReadOnlyMatrixSpan<TElement>`

Represents a zero-copy, strided read-only view over a two-dimensional matrix. / ストライド付きの 2 次元行列を参照する、コピーなしの読み取り専用ビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan(ReadOnlySpan<TElement> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a read-only view over the specified span with explicit shape and strides. / 形状とストライドを指定して領域を参照する読み取り専用ビューを初期化します。 |
| `ReadOnlyMatrixSpan(ReadOnlySpan<TElement> data, int rows, int columns)` | Initializes a read-only view over a contiguous column-major span. / 列優先の連続領域を参照する読み取り専用ビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ref readonly TElement this[int row, int column] { get; }` | Gets a read-only reference to the element at the specified row and column. / 指定した行および列の要素への読み取り専用参照を取得します。 |
| `ReadOnlyMatrixSpan<TElement> this[Range rows, Range columns] { get; }` | Gets a zero-copy read-only view of the specified submatrix. / 指定した範囲の部分行列を参照する読み取り専用ビューを取得します。 |
| `ReadOnlyMatrixVectors<TElement> ColumnVectors { get; }` | Gets an indexed, allocation-free enumerable view over the columns of this view. / このビューの各列に対するインデックスアクセスと、アロケーションなしの列挙を提供する読み取り専用ビューを取得します。 |
| `int Columns { get; }` | Gets the number of columns in the view. / ビューの列数を取得します。 |
| `ReadOnlySpan<TElement> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements (`Rows * Columns`). / 総要素数（`Rows * Columns`）を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[Rows, Columns]` of the view. / ビューの形状 `[Rows, Columns]` を取得します。 |
| `int Rank { get; }` | Gets the number of dimensions, which is always 2. / 次元数（常に 2）を取得します。 |
| `ReadOnlyMatrixVectors<TElement> RowVectors { get; }` | Gets an indexed, allocation-free enumerable view over the rows of this view. / このビューの各行に対するインデックスアクセスと、アロケーションなしの列挙を提供する読み取り専用ビューを取得します。 |
| `int Rows { get; }` | Gets the number of rows in the view. / ビューの行数を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element strides along each axis (0 for axes of length 0 or 1). / 各軸の要素単位のストライドを取得します（長さが 0 または 1 の軸は 0）。 |
| `ReadOnlyMatrixSpan<TElement> T { get; }` | Gets a zero-copy read-only view of the transpose `Aᵀ` (swapping strides without copying or conjugating). / 転置 `Aᵀ` の読み取り専用ビューを取得します（ストライドの交換のみでコピーや複素共役は行いません）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyTensorSpan<TElement> Broadcast(int count)` | Returns a zero-copy read-only `[Rows, Columns, count]` tensor view repeating this matrix `count` times along the third axis. / この行列を第 3 軸方向に `count` 個繰り返す、コピーなしの読み取り専用 `[Rows, Columns, count]` テンソルビューを返します。 |
| `ReadOnlyVectorSpan<TElement> Column(int column)` | Returns a zero-copy read-only view of the specified column. / 指定した列を参照する読み取り専用ビューを返します。 |
| `void CopyTo(MatrixSpan<TElement> destination)` | Copies the elements of this view into a destination view of the same shape. / このビューの要素を同じ形状の出力先ビューへコピーします。 |
| `static ReadOnlyMatrixSpan<TElement> Create(ref readonly TElement reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a read-only matrix view from a reference to the first element, shape, and strides. / 先頭要素への参照・形状・ストライドから読み取り専用行列ビューを作成します。 |
| `ReadOnlyVectorSpan<TElement> Diagonal()` | Returns a zero-copy read-only view of the main diagonal (length `min(Rows, Columns)`). / 主対角成分を参照する読み取り専用ビュー（長さ `min(Rows, Columns)`）を返します。 |
| `ReadOnlyVectorSpan<TElement> Row(int row)` | Returns a zero-copy read-only view of the specified row. / 指定した行を参照する読み取り専用ビューを返します。 |
| `TElement[,] ToArray()` | Copies the elements of this view into a new two-dimensional array preserving indices. / 添字を維持してこのビューの要素を新しい 2 次元配列へコピーします。 |
| `Matrix<TElement> ToMatrix()` | Copies the elements of this view into a new `Matrix`. / このビューの要素を新しい `Matrix` へコピーします。 |
| `string ToString()` | Returns a string representation containing the view dimensions and up to the leading 8 × 8 elements. / ビューの形状と先頭 8 × 8 までの要素を含む文字列表現を返します。 |
| `bool TryGetContiguousSpan(out ReadOnlySpan<TElement> span)` | Attempts to get the elements of this view as a single contiguous column-major `ReadOnlySpan` without copying. / このビューの要素を、コピーせずに 1 つの列優先の連続した `ReadOnlySpan` として取得することを試みます。 |
| `ReadOnlyTensorSpan<TElement> Unsqueeze(int axis)` | Returns a zero-copy read-only rank-3 tensor view with a length-1 axis inserted at `axis`. / 位置 `axis` に長さ 1 の軸を挿入した、コピーなしの読み取り専用 3 階テンソルビューを返します。 |

**演算子**

`Matrix<TElement> operator +(ReadOnlyMatrixSpan<TElement> a, ReadOnlyMatrixSpan<TElement> b)` / `Matrix<TElement> operator /(ReadOnlyMatrixSpan<TElement> a, TElement scalar)` / `Matrix<TElement> operator *(ReadOnlyMatrixSpan<TElement> a, ReadOnlyMatrixSpan<TElement> b)` / `Matrix<TElement> operator *(ReadOnlyMatrixSpan<TElement> a, TElement scalar)` / `Matrix<TElement> operator *(TElement scalar, ReadOnlyMatrixSpan<TElement> a)` / `Matrix<TElement> operator -(ReadOnlyMatrixSpan<TElement> a, ReadOnlyMatrixSpan<TElement> b)` / `Matrix<TElement> operator -(ReadOnlyMatrixSpan<TElement> a)`

## `readonly ref struct ReadOnlyMatrixVectors<TElement>`

Provides indexed read-only access and allocation-free enumeration over the rows or columns of a matrix. / 行列の各行または各列に対するインデックスアクセスと、アロケーションなしの列挙を提供する読み取り専用ビューです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyVectorSpan<TElement> this[int index] { get; }` | Gets a read-only view of the vector at the specified index. / 指定したインデックスにあるベクトルの読み取り専用ビューを取得します。 |
| `int Count { get; }` | Gets the number of vectors (rows or columns) in the view. / ビューに含まれるベクトル（行または列）の個数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyMatrixVectors<TElement>.Enumerator GetEnumerator()` | Returns an enumerator that iterates through the vectors in index order. / ベクトルをインデックス順に反復処理する列挙子を返します。 |

### `ref struct ReadOnlyMatrixVectors<TElement>.Enumerator`

Enumerates the read-only rows or columns of a matrix without allocation. / 行列の読み取り専用の行または列をアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyVectorSpan<TElement> Current { get; }` | Gets the vector at the current position of the enumerator. / 列挙子の現在位置にあるベクトルを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next vector. / 列挙子を次のベクトルへ進めます。 |

## `readonly ref struct ReadOnlyTensorMatrices<TElement>`

Provides indexed read-only access and allocation-free enumeration over the matrix slices of a tensor. / テンソル内の各行列スライスに対するインデックスアクセスと、アロケーションなしの列挙を提供する読み取り専用ビューです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<TElement> this[int index] { get; }` | Gets a read-only view of the matrix at the specified index. / 指定したインデックスにある行列の読み取り専用ビューを取得します。 |
| `int Count { get; }` | Gets the number of matrix slices in the tensor. / テンソルに含まれる行列の個数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyTensorMatrices<TElement>.Enumerator GetEnumerator()` | Returns an enumerator that iterates through the matrix slices in index order. / 行列スライスをインデックス順に反復処理する列挙子を返します。 |

### `ref struct ReadOnlyTensorMatrices<TElement>.Enumerator`

Enumerates the read-only matrix slices of a tensor without allocation. / テンソルの読み取り専用行列スライスをアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<TElement> Current { get; }` | Gets the matrix slice at the current position of the enumerator. / 列挙子の現在位置にある行列スライスを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next matrix slice. / 列挙子を次の行列スライスへ進めます。 |

## `readonly ref struct ReadOnlyTensorSpan<TElement>`

Represents a zero-copy, strided read-only view over a rank-3 tensor. / ストライド付きの 3 階テンソルを参照する、コピーなしの読み取り専用ビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ReadOnlyTensorSpan(ReadOnlySpan<TElement> data, params ReadOnlySpan<IntPtr> lengths)` | Initializes a read-only view over a contiguous first-index-fastest span. / 先頭軸が最も速く変化する順の連続領域を参照する読み取り専用ビューを初期化します。 |
| `ReadOnlyTensorSpan(ReadOnlySpan<TElement> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a read-only view over the specified span with explicit shape and strides. / 形状とストライドを指定して領域を参照する読み取り専用ビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ref readonly TElement this[int row, int column, int index] { get; }` | Gets a read-only reference to element `(row, column)` of matrix `index`. / 第 `index` 行列の要素 `(row, column)` への読み取り専用参照を取得します。 |
| `ReadOnlyTensorSpan<TElement> this[Range rows, Range columns, Range indices] { get; }` | Gets a zero-copy read-only view over the specified subrange of rows, columns, and matrix indices. / 指定した行・列・行列インデックスの範囲を参照する読み取り専用ビューを取得します。 |
| `ReadOnlySpan<TElement> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements (the product of `Lengths`). / 総要素数（`Lengths` の積）を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[rows, columns, matrixCount]` of the view. / ビューの形状 `[行数, 列数, 行列数]` を取得します。 |
| `ReadOnlyTensorMatrices<TElement> Matrices { get; }` | Gets an indexed, allocation-free enumerable view over all matrix slices. / すべての行列スライスに対するインデックスアクセスと、アロケーションなしの列挙を提供する読み取り専用ビューを取得します。 |
| `int Rank { get; }` | Gets the rank (number of dimensions) of the view, which is currently always 3. / ビューの階数（次元数、現在は常に 3）を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element strides along each axis (0 for axes of length 0 or 1). / 各軸の要素単位のストライドを取得します（長さが 0 または 1 の軸は 0）。 |
| `ReadOnlyTensorSpan<TElement> T { get; }` | Gets a zero-copy read-only view with each matrix slice transposed: `B[i, j, k] = A[j, i, k]` (swaps axes 0 and 1 without complex conjugation). / 各行列スライスを転置した読み取り専用ビュー（`B[i, j, k] = A[j, i, k]`、第 0・第 1 軸のみ交換し複素共役は取りません）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<TElement> AsMatrix()` | Returns a zero-copy read-only `Lengths[0] × (Lengths[1] * Lengths[2])` matrix view placing all matrices side by side: `[A₀ A₁ …]`. / 各行列を横に並べた `[A₀ A₁ …]` 形式の、コピーなしの読み取り専用 `Lengths[0] × (Lengths[1] * Lengths[2])` 行列ビューを返します。 |
| `void CopyTo(TensorSpan<TElement> destination)` | Copies the elements of this view into a destination view of the same shape. / このビューの要素を同じ形状の出力先ビューへコピーします。 |
| `static ReadOnlyTensorSpan<TElement> Create(ref readonly TElement reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a read-only tensor view from a reference to the first element, shape, and strides. / 先頭要素への参照・形状・ストライドから読み取り専用テンソルビューを作成します。 |
| `ReadOnlyMatrixSpan<TElement> Diagonals()` | Returns a zero-copy read-only `min(Lengths[0], Lengths[1]) × Lengths[2]` matrix view whose column `k` is the main diagonal of matrix `k`. / 第 `k` 列が第 `k` 行列の主対角成分となる、コピーなしの読み取り専用 `min(Lengths[0], Lengths[1]) × Lengths[2]` 行列ビューを返します。 |
| `ReadOnlyMatrixSpan<TElement> GetMatrix(int index)` | Returns a zero-copy read-only view of matrix `index` (`Lengths[0] × Lengths[1]`). / 第 `index` 行列（`Lengths[0] × Lengths[1]`）を参照する読み取り専用ビューを返します。 |
| `ReadOnlyVectorSpan<TElement> GetVector(int column, int index)` | Returns a zero-copy read-only view of column `column` of matrix `index`. / 第 `index` 行列の第 `column` 列を参照する読み取り専用ビューを返します。 |
| `TElement[,,] ToArray()` | Copies the elements of this view into a new three-dimensional array preserving `[row, column, index]` indices. / `[row, column, index]` の添字を維持してこのビューの要素を新しい 3 次元配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the view shape and up to the leading 8 × 8 elements of each of the first 3 matrices. / ビューの形状と、先頭 3 個の行列それぞれの先頭 8 × 8 までの要素を含む文字列表現を返します。 |
| `Tensor<TElement> ToTensor()` | Copies the elements of this view into a new `Tensor`. / このビューの要素を新しい `Tensor` へコピーします。 |
| `bool TryGetContiguousSpan(out ReadOnlySpan<TElement> span)` | Attempts to get the elements of this view as a single contiguous first-index-fastest `ReadOnlySpan` without copying. / このビューの要素を、コピーせずに先頭軸が最も速く変化する順の 1 つの連続した `ReadOnlySpan` として取得することを試みます。 |

**演算子**

`Tensor<TElement> operator +(ReadOnlyTensorSpan<TElement> a, ReadOnlyTensorSpan<TElement> b)` / `Tensor<TElement> operator /(ReadOnlyTensorSpan<TElement> a, TElement scalar)` / `Tensor<TElement> operator *(ReadOnlyTensorSpan<TElement> a, ReadOnlyTensorSpan<TElement> b)` / `Tensor<TElement> operator *(ReadOnlyTensorSpan<TElement> a, TElement scalar)` / `Tensor<TElement> operator *(TElement scalar, ReadOnlyTensorSpan<TElement> a)` / `Tensor<TElement> operator -(ReadOnlyTensorSpan<TElement> a, ReadOnlyTensorSpan<TElement> b)` / `Tensor<TElement> operator -(ReadOnlyTensorSpan<TElement> a)`

## `readonly ref struct ReadOnlyVectorSpan<T>`

Represents a zero-copy, strided read-only view over a one-dimensional vector. / ストライド付きの 1 次元ベクトルを参照する、コピーなしの読み取り専用ビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ReadOnlyVectorSpan(ReadOnlySpan<T> data)` | Initializes a read-only view over a contiguous span of elements. / 連続した領域を参照する読み取り専用ビューを初期化します。 |
| `ReadOnlyVectorSpan(ReadOnlySpan<T> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a read-only view over the specified span with explicit length and stride. / 長さとストライドを指定して領域を参照する読み取り専用ビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ref readonly T this[int index] { get; }` | Gets a read-only reference to the element at the specified index. / 指定した位置の要素への読み取り専用参照を取得します。 |
| `ReadOnlyVectorSpan<T> this[Range range] { get; }` | Gets a zero-copy read-only view of the specified subrange. / 指定した範囲の部分ベクトルを参照する読み取り専用ビューを取得します。 |
| `ReadOnlySpan<T> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements. / 総要素数を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `int Length { get; }` | Gets the number of elements in the vector view. / ベクトルビューの要素数を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[Length]` of the view. / ビューの形状 `[Length]` を取得します。 |
| `int Rank { get; }` | Gets the number of dimensions, which is always 1. / 次元数（常に 1）を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element stride of the view (0 when `Length` is 0 or 1). / 要素単位のストライドを取得します（`Length` が 0 または 1 の場合は 0）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<T> Broadcast(int count)` | Returns a zero-copy read-only `Length × count` matrix view repeating this vector across `count` columns. / このベクトルを `count` 本の列として繰り返す、コピーなしの読み取り専用 `Length × count` 行列ビューを返します。 |
| `ReadOnlyMatrixSpan<T> BroadcastRows(int rows)` | Returns a zero-copy read-only `rows × Length` matrix view repeating this vector across `rows` rows. / このベクトルを `rows` 本の行として繰り返す、コピーなしの読み取り専用 `rows × Length` 行列ビューを返します。 |
| `void CopyTo(VectorSpan<T> destination)` | Copies the elements of this view into a destination view of the same length. / このビューの要素を同じ長さの出力先ビューへコピーします。 |
| `static ReadOnlyVectorSpan<T> Create(ref readonly T reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a read-only view from a reference to the first element, length, and stride. / 先頭要素への参照・長さ・ストライドから読み取り専用ビューを作成します。 |
| `ReadOnlyVectorSpan<T>.Enumerator GetEnumerator()` | Returns an enumerator that iterates through the elements of this view in index order without allocation. / このビューの要素を添字順にアロケーションなしで列挙する列挙子を返します。 |
| `T[] ToArray()` | Copies the elements of this view into a new array. / このビューの要素を新しい配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the view length and up to the leading 8 elements. / ビューの長さと先頭 8 個までの要素を含む文字列表現を返します。 |
| `Vector<T> ToVector()` | Copies the elements of this view into a new `Vector`. / このビューの要素を新しい `Vector` へコピーします。 |
| `bool TryGetContiguousSpan(out ReadOnlySpan<T> span)` | Attempts to get the elements of this view as a single contiguous `ReadOnlySpan` without copying. / このビューの要素を、コピーせずに 1 つの連続した `ReadOnlySpan` として取得することを試みます。 |

**演算子**

`Vector<T> operator +(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)` / `Vector<T> operator /(ReadOnlyVectorSpan<T> x, T scalar)` / `implicit operator ReadOnlyVectorSpan<T>(ReadOnlySpan<T> data)` / `Vector<T> operator *(ReadOnlyMatrixSpan<T> a, ReadOnlyVectorSpan<T> x)` / `Vector<T> operator *(ReadOnlyVectorSpan<T> x, T scalar)` / `Vector<T> operator *(T scalar, ReadOnlyVectorSpan<T> x)` / `Vector<T> operator -(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)` / `Vector<T> operator -(ReadOnlyVectorSpan<T> x)`

### `ref struct ReadOnlyVectorSpan<T>.Enumerator`

Enumerates the elements of a `ReadOnlyVectorSpan` without allocation. / `ReadOnlyVectorSpan` の要素をアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ref readonly T Current { get; }` | Gets a read-only reference to the element at the current position of the enumerator. / 列挙子の現在位置にある要素への読み取り専用参照を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next element. / 列挙子を次の要素へ進めます。 |

## `class SingularValueDecomposition`

Represents the thin singular value decomposition `A = UΣVᵀ` of a real matrix. / 実行列の薄い特異値分解 `A = UΣVᵀ` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double ConditionNumber { get; }` | Gets the 2-norm condition number `σ_max / σ_min` (`double.NaN` for empty matrices). / 2-ノルム条件数 `σ_max / σ_min` を取得します（空行列の場合は `double.NaN`）。 |
| `int Rank { get; }` | Gets the numerical rank, defined as the count of singular values strictly greater than `max(m, n)·ε·σ_max`. / 数値ランク（`σᵢ > max(m, n)·ε·σ_max` を満たす特異値の個数）を取得します。 |
| `Matrix<double>? U { get; }` | Gets the `m × min(m, n)` matrix `U` of left singular vectors, or `null` if singular vectors were not computed. / 左特異ベクトルを列とする `m × min(m, n)` 行列 `U` を取得します（特異ベクトルを計算しなかった場合は `null`）。 |
| `Matrix<double>? V { get; }` | Gets the `n × min(m, n)` matrix `V` of right singular vectors, or `null` if singular vectors were not computed. / 右特異ベクトルを列とする `n × min(m, n)` 行列 `V` を取得します（特異ベクトルを計算しなかった場合は `null`）。 |
| `double[] Values { get; }` | Gets the non-negative singular values in descending order. / 降順に並んだ非負の特異値を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static SingularValueDecomposition Compute(ReadOnlyMatrixSpan<double> a, bool computeVectors = true)` | Computes the thin singular value decomposition of the matrix view `a`. / 行列ビュー `a` の薄い特異値分解を計算します。 |
| `static SingularValueDecomposition Compute(Matrix<double> a, bool computeVectors = true, bool overwriteInput = false)` | Computes the thin singular value decomposition of `a`. / `a` の薄い特異値分解を計算します。 |
| `Matrix<double> PseudoInverse(double? tolerance = default)` | Returns the Moore–Penrose pseudoinverse computed from the retained singular values in a new matrix. / 保持した特異値からムーア・ペンローズ疑似逆行列を求め、新しい行列として返します。 |
| `MatrixSpan<double> PseudoInverse(MatrixSpan<double> destination, double? tolerance = default)` | Stores the Moore–Penrose pseudoinverse computed from the retained singular values in the specified matrix view. / 保持した特異値からムーア・ペンローズ疑似逆行列を求め、指定した行列ビューに格納します。 |
| `void Recompute(ReadOnlyMatrixSpan<double> a)` | Recomputes the singular value decomposition for another matrix `a` of the same dimensions, overwriting `Values`, `U`, and `V` in place. / 同じ形状の別の行列 `a` を再分解し、`Values`・`U`・`V` をインプレースで更新します。 |
| `Vector<double> Solve(ReadOnlyVectorSpan<double> b, double? tolerance = default)` | Returns the minimum-norm least-squares solution to `Ax = b` in a new vector. / `Ax = b` の最小二乗解のうち、ノルムが最小の解を新しいベクトルとして返します。 |
| `Matrix<double> Solve(ReadOnlyMatrixSpan<double> b, double? tolerance = default)` | Returns the minimum-norm least-squares solutions for the columns of `b` in a new matrix. / `b` の列ごとに最小ノルム最小二乗解を求め、新しい行列として返します。 |
| `VectorSpan<double> Solve(ReadOnlyVectorSpan<double> b, VectorSpan<double> destination, double? tolerance = default)` | Stores the minimum-norm least-squares solution to `Ax = b` in the specified vector view. / `Ax = b` の最小ノルム最小二乗解を指定したベクトルビューに格納します。 |
| `MatrixSpan<double> Solve(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination, double? tolerance = default)` | Stores the minimum-norm least-squares solutions for the columns of `b` in the specified matrix view. / `b` の列ごとに最小ノルム最小二乗解を求め、指定した行列ビューに格納します。 |

## `class SymmetricEigenDecomposition`

Represents the eigendecomposition `A = VΛVᵀ` of a real symmetric matrix. / 実対称行列の固有値分解 `A = VΛVᵀ` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double[] Values { get; }` | Gets the eigenvalues in ascending order. / 昇順に並んだ固有値を取得します。 |
| `Matrix<double>? Vectors { get; }` | Gets the orthogonal matrix `V` whose columns are the eigenvectors, or `null` if eigenvectors were not computed. / 固有ベクトルを列とする直交行列 `V` を取得します（固有ベクトルを計算しなかった場合は `null`）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static SymmetricEigenDecomposition Compute(ReadOnlyMatrixSpan<double> a, bool computeVectors = true)` | Computes the eigendecomposition of a real symmetric matrix view. / 実対称行列ビューの固有値分解を計算します。 |
| `static SymmetricEigenDecomposition Compute(Matrix<double> a, bool computeVectors = true, bool overwriteInput = false)` | Computes the eigendecomposition of a real symmetric matrix. / 実対称行列の固有値分解を計算します。 |
| `void Recompute(ReadOnlyMatrixSpan<double> a)` | Recomputes the eigendecomposition for another symmetric matrix `a` of the same order, overwriting `Values` and `Vectors` in place. / 同じ次数の別の対称行列 `a` を再分解し、`Values` と `Vectors` をインプレースで更新します。 |

## `class Tensor<TElement>`

Represents a dense rank-3 multidimensional numerical array storing a batch of column-major matrices. / 列優先行列のバッチを格納する 3 階の密多次元配列（テンソル）を表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Tensor(TElement[,,] values)` | Initializes a new rank-3 tensor by copying the elements of a three-dimensional array indexed as `[row, column, index]`. / `[row, column, index]` 順の 3 次元配列の要素をコピーして新しい 3 階テンソルを初期化します。 |
| `Tensor(params ReadOnlySpan<IntPtr> lengths)` | Initializes a new zero-filled tensor with the specified shape. / 指定した形状の零テンソルを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `TElement this[int row, int column, int index] { get; set; }` | Gets or sets element `(row, column)` of matrix `index`. / 第 `index` 行列の要素 `(row, column)` を取得または設定します。 |
| `TensorSpan<TElement> this[Range rows, Range columns, Range indices] { get; }` | Gets a zero-copy writable view over the specified subrange of rows, columns, and matrix indices. / 指定した行・列・行列インデックスの範囲を参照する、コピーなしの書き込み可能なビューを取得します。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements (the product of `Lengths`). / 総要素数（`Lengths` の積）を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the tensor contains no elements. / テンソルが空かどうかを示す値を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[rows, columns, matrixCount]` of the tensor. / テンソルの形状 `[行数, 列数, 行列数]` を取得します。 |
| `TensorMatrices<TElement> Matrices { get; }` | Gets an indexed, allocation-free enumerable view over all matrix slices in this tensor. / このテンソル内のすべての行列スライスに対するインデックスアクセスと、アロケーションなしの列挙を提供するビューを取得します。 |
| `int Rank { get; }` | Gets the rank (number of dimensions) of the tensor, which is currently always 3. / テンソルの階数（次元数、現在は常に 3）を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element strides along each axis (0 for axes of length 0 or 1). / 各軸の要素単位のストライドを取得します（長さが 0 または 1 の軸は 0）。 |
| `TensorSpan<TElement> T { get; }` | Gets a zero-copy writable view with each matrix slice transposed: `B[i, j, k] = A[j, i, k]` (swaps axes 0 and 1 without complex conjugation). / 各行列スライスを転置したコピーなしの書き込み可能なビュー（`B[i, j, k] = A[j, i, k]`、第 0・第 1 軸のみ交換し複素共役は取りません）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MatrixSpan<TElement> AsMatrix()` | Returns a zero-copy writable `Lengths[0] × (Lengths[1] * Lengths[2])` matrix view placing all matrices side by side: `[A₀ A₁ …]`. / 各行列を横に並べた `[A₀ A₁ …]` 形式の、コピーなしの書き込み可能な `Lengths[0] × (Lengths[1] * Lengths[2])` 行列ビューを返します。 |
| `Span<TElement> AsSpan()` | Returns a `Span` sharing the underlying contiguous first-index-fastest storage. / 先頭軸が最も速く変化する順の内部連続格納領域を共有する `Span` を返します。 |
| `TensorSpan<TElement> AsTensorSpan()` | Returns a writable `TensorSpan` view over the entire tensor. / テンソル全体を参照する書き込み可能な `TensorSpan` ビューを返します。 |
| `Tensor<TElement> Clone()` | Creates a deep copy of this tensor with independent storage. / 独立した格納領域を持つこのテンソルの複製を作成します。 |
| `Tensor<TTo> ConvertChecked<TTo>()` | Converts each element to `TTo` using checked numeric conversion (`INumberBase.CreateChecked`). / チェック付きの数値変換（`INumberBase.CreateChecked`）を用いて各要素を `TTo` に変換します。 |
| `MatrixSpan<TElement> Diagonals()` | Returns a zero-copy writable `min(Lengths[0], Lengths[1]) × Lengths[2]` matrix view whose column `k` is the main diagonal of matrix `k`. / 第 `k` 列が第 `k` 行列の主対角成分となる、コピーなしの書き込み可能な `min(Lengths[0], Lengths[1]) × Lengths[2]` 行列ビューを返します。 |
| `static Tensor<TElement> FromColumnMajor(ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<TElement> values)` | Creates a new tensor by copying elements stored in first-index-fastest (column-major per matrix) order. / 先頭軸が最も速く変化する順（各行列が列優先で番号順に並んだ順）の要素をコピーして新しいテンソルを作成します。 |
| `static Tensor<TElement> FromColumnMajor(ReadOnlySpan<IntPtr> lengths, IEnumerable<TElement> values)` | Creates a new tensor by copying the elements of a sequence enumerated in first-index-fastest (column-major per matrix) order. / 先頭軸が最も速く変化する順（各行列が列優先で番号順に並んだ順）に列挙されるシーケンスの要素をコピーして新しいテンソルを作成します。 |
| `static Tensor<TElement> FromMatrices(params ReadOnlySpan<Matrix<TElement>> matrices)` | Creates a new rank-3 tensor by stacking matrices of identical shape along the third axis. / 同じ形状の行列を第 3 軸に沿って順にコピーし、新しい 3 階テンソルを作成します。 |
| `static Tensor<TElement> FromMatrices(IEnumerable<Matrix<TElement>> matrices)` | Creates a new rank-3 tensor by stacking the matrices of a sequence along the third axis in enumeration order. / シーケンスの行列を列挙順に第 3 軸に沿ってコピーし、新しい 3 階テンソルを作成します。 |
| `static Tensor<TElement> Generate<TOperator>(ReadOnlySpan<IntPtr> lengths)` | Creates a new tensor whose elements are computed from their multi-axis indices using a stateless operator. / 状態を持たない演算子を用いて全軸の添字から各要素を計算した新しいテンソルを作成します。 |
| `static Tensor<TElement> Generate<TOperator>(ReadOnlySpan<IntPtr> lengths, TOperator op)` | Creates a new tensor whose elements are computed from their multi-axis indices using a stateful operator. / 状態を持つ演算子を用いて全軸の添字から各要素を計算した新しいテンソルを作成します。 |
| `static Tensor<TElement> Generate(ReadOnlySpan<IntPtr> lengths, Func<ReadOnlySpan<int>, TElement> op)` | Creates a new tensor whose elements are computed from their multi-axis indices using a delegate. / デリゲートを用いて全軸の添字から各要素を計算した新しいテンソルを作成します。 |
| `MatrixSpan<TElement> GetMatrix(int index)` | Returns a zero-copy contiguous writable view of the matrix at `index`. / 第 `index` 行列（`Lengths[0] × Lengths[1]` の連続領域）を参照する書き込み可能なビューを返します。 |
| `VectorSpan<TElement> GetVector(int column, int index)` | Returns a zero-copy contiguous writable view of column `column` of matrix `index`. / 第 `index` 行列の第 `column` 列（長さ `Lengths[0]` の連続領域）を参照する書き込み可能なビューを返します。 |
| `static Tensor<TElement> Identity(int size, int count)` | Creates a rank-3 tensor consisting of `count` identity matrices of order `size`. / `size` 次の単位行列を `count` 個並べた 3 階テンソルを作成します。 |
| `TElement[,,] ToArray()` | Copies the elements of this tensor into a new three-dimensional array preserving `[row, column, index]` indices. / `[row, column, index]` の添字を維持してこのテンソルの要素を新しい 3 次元配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the tensor shape and up to the leading 8 × 8 elements of each of the first 3 matrices. / テンソルの形状と、先頭 3 個の行列それぞれの先頭 8 × 8 までの要素を含む文字列表現を返します。 |

**演算子**

`Tensor<TElement> operator +(Tensor<TElement> a, Tensor<TElement> b)` / `void operator +=(ReadOnlyTensorSpan<TElement> other)` / `Tensor<TElement> operator /(Tensor<TElement> a, TElement scalar)` / `void operator /=(TElement scalar)` / `implicit operator TensorSpan<TElement>(Tensor<TElement> tensor)` / `implicit operator ReadOnlyTensorSpan<TElement>(Tensor<TElement> tensor)` / `void operator *=(TElement scalar)` / `Tensor<TElement> operator *(TElement scalar, Tensor<TElement> a)` / `Tensor<TElement> operator *(Tensor<TElement> a, TElement scalar)` / `Tensor<TElement> operator *(Tensor<TElement> a, Tensor<TElement> b)` / `Tensor<TElement> operator -(Tensor<TElement> a, Tensor<TElement> b)` / `void operator -=(ReadOnlyTensorSpan<TElement> other)` / `Tensor<TElement> operator -(Tensor<TElement> a)`

## `readonly ref struct TensorMatrices<TElement>`

Provides indexed writable access and allocation-free enumeration over the matrix slices of a tensor. / テンソル内の各行列スライスに対する書き込み可能なインデックスアクセスと、アロケーションなしの列挙を提供するビューです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `MatrixSpan<TElement> this[int index] { get; }` | Gets a writable view of the matrix at the specified index. / 指定したインデックスにある行列の書き込み可能なビューを取得します。 |
| `int Count { get; }` | Gets the number of matrix slices in the tensor. / テンソルに含まれる行列の個数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyTensorMatrices<TElement> AsReadOnly()` | Returns a read-only view over the same matrix slices. / 同じ行列スライスを参照する読み取り専用ビューを返します。 |
| `TensorMatrices<TElement>.Enumerator GetEnumerator()` | Returns an enumerator that iterates through the matrix slices in index order. / 行列スライスをインデックス順に反復処理する列挙子を返します。 |

**演算子**

`implicit operator ReadOnlyTensorMatrices<TElement>(TensorMatrices<TElement> matrices)`

### `ref struct TensorMatrices<TElement>.Enumerator`

Enumerates the writable matrix slices of a tensor without allocation. / テンソルの書き込み可能な行列スライスをアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `MatrixSpan<TElement> Current { get; }` | Gets the matrix slice at the current position of the enumerator. / 列挙子の現在位置にある行列スライスを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next matrix slice. / 列挙子を次の行列スライスへ進めます。 |

## `readonly ref struct TensorSpan<TElement>`

Represents a zero-copy, strided writable view over a rank-3 tensor. / ストライド付きの 3 階テンソルを参照する、コピーなしの書き込み可能なビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `TensorSpan(Span<TElement> data, params ReadOnlySpan<IntPtr> lengths)` | Initializes a writable view over a contiguous first-index-fastest span. / 先頭軸が最も速く変化する順の連続領域を参照する書き込み可能なビューを初期化します。 |
| `TensorSpan(Span<TElement> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a writable view over the specified span with explicit shape and strides. / 形状とストライドを指定して領域を参照する書き込み可能なビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ref TElement this[int row, int column, int index] { get; }` | Gets a writable reference to element `(row, column)` of matrix `index`. / 第 `index` 行列の要素 `(row, column)` への書き込み可能な参照を取得します。 |
| `TensorSpan<TElement> this[Range rows, Range columns, Range indices] { get; }` | Gets a zero-copy writable view over the specified subrange of rows, columns, and matrix indices. / 指定した行・列・行列インデックスの範囲を参照する書き込み可能なビューを取得します。 |
| `Span<TElement> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements (the product of `Lengths`). / 総要素数（`Lengths` の積）を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[rows, columns, matrixCount]` of the view. / ビューの形状 `[行数, 列数, 行列数]` を取得します。 |
| `TensorMatrices<TElement> Matrices { get; }` | Gets an indexed, allocation-free enumerable view over all matrix slices. / すべての行列スライスに対するインデックスアクセスと、アロケーションなしの列挙を提供する書き込み可能なビューを取得します。 |
| `int Rank { get; }` | Gets the rank (number of dimensions) of the view, which is currently always 3. / ビューの階数（次元数、現在は常に 3）を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element strides along each axis (0 for axes of length 0 or 1). / 各軸の要素単位のストライドを取得します（長さが 0 または 1 の軸は 0）。 |
| `TensorSpan<TElement> T { get; }` | Gets a zero-copy writable view with each matrix slice transposed: `B[i, j, k] = A[j, i, k]` (swaps axes 0 and 1 without complex conjugation). / 各行列スライスを転置した書き込み可能なビュー（`B[i, j, k] = A[j, i, k]`、第 0・第 1 軸のみ交換し複素共役は取りません）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MatrixSpan<TElement> AsMatrix()` | Returns a zero-copy writable `Lengths[0] × (Lengths[1] * Lengths[2])` matrix view placing all matrices side by side: `[A₀ A₁ …]`. / 各行列を横に並べた `[A₀ A₁ …]` 形式の、コピーなしの書き込み可能な `Lengths[0] × (Lengths[1] * Lengths[2])` 行列ビューを返します。 |
| `ReadOnlyTensorSpan<TElement> AsReadOnly()` | Returns a read-only view over the same elements. / 同じ要素を参照する読み取り専用ビューを返します。 |
| `void CopyTo(TensorSpan<TElement> destination)` | Copies the elements of this view into a destination view of the same shape. / このビューの要素を同じ形状の出力先ビューへコピーします。 |
| `static TensorSpan<TElement> Create(ref TElement reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a writable tensor view from a reference to the first element, shape, and strides. / 先頭要素への参照・形状・ストライドから書き込み可能なテンソルビューを作成します。 |
| `MatrixSpan<TElement> Diagonals()` | Returns a zero-copy writable `min(Lengths[0], Lengths[1]) × Lengths[2]` matrix view whose column `k` is the main diagonal of matrix `k`. / 第 `k` 列が第 `k` 行列の主対角成分となる、コピーなしの書き込み可能な `min(Lengths[0], Lengths[1]) × Lengths[2]` 行列ビューを返します。 |
| `void Fill(TElement value)` | Fills all elements of the tensor view with the specified value. / テンソルビューのすべての要素を指定した値で埋めます。 |
| `MatrixSpan<TElement> GetMatrix(int index)` | Returns a zero-copy writable view of matrix `index` (`Lengths[0] × Lengths[1]`). / 第 `index` 行列（`Lengths[0] × Lengths[1]`）を参照する書き込み可能なビューを返します。 |
| `VectorSpan<TElement> GetVector(int column, int index)` | Returns a zero-copy writable view of column `column` of matrix `index`. / 第 `index` 行列の第 `column` 列を参照する書き込み可能なビューを返します。 |
| `TElement[,,] ToArray()` | Copies the elements of this view into a new three-dimensional array preserving `[row, column, index]` indices. / `[row, column, index]` の添字を維持してこのビューの要素を新しい 3 次元配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the view shape and up to the leading 8 × 8 elements of each of the first 3 matrices. / ビューの形状と、先頭 3 個の行列それぞれの先頭 8 × 8 までの要素を含む文字列表現を返します。 |
| `Tensor<TElement> ToTensor()` | Copies the elements of this view into a new `Tensor`. / このビューの要素を新しい `Tensor` へコピーします。 |
| `bool TryGetContiguousSpan(out Span<TElement> span)` | Attempts to get the elements of this view as a single contiguous first-index-fastest `Span` without copying. / このビューの要素を、コピーせずに先頭軸が最も速く変化する順の 1 つの連続した `Span` として取得することを試みます。 |

**演算子**

`Tensor<TElement> operator +(TensorSpan<TElement> a, TensorSpan<TElement> b)` / `Tensor<TElement> operator /(TensorSpan<TElement> a, TElement scalar)` / `implicit operator ReadOnlyTensorSpan<TElement>(TensorSpan<TElement> view)` / `Tensor<TElement> operator *(TElement scalar, TensorSpan<TElement> a)` / `Tensor<TElement> operator *(TensorSpan<TElement> a, TElement scalar)` / `Tensor<TElement> operator *(TensorSpan<TElement> a, TensorSpan<TElement> b)` / `Tensor<TElement> operator -(TensorSpan<TElement> a, TensorSpan<TElement> b)` / `Tensor<TElement> operator -(TensorSpan<TElement> a)`

## `class Vector<T>`

Represents a dense one-dimensional numerical vector. / 1 次元の密ベクトルを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Vector(ReadOnlySpan<T> values)` | Initializes a new vector by copying the specified values. / 指定した値をコピーして新しいベクトルを初期化します。 |
| `Vector(int length)` | Initializes a new zero-filled vector of the specified length. / 指定した長さの零ベクトルを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `T this[int index] { get; set; }` | Gets or sets the element at the specified index. / 指定した位置の要素を取得または設定します。 |
| `VectorSpan<T> this[Range range] { get; }` | Gets a zero-copy writable view of the specified subrange of elements. / 指定した範囲の要素を参照する、コピーなしの書き込み可能な部分ベクトルビューを取得します。 |
| `int Length { get; }` | Gets the number of elements in the vector. / ベクトルの要素数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<T> AsMatrix(int rows, int columns)` | Reinterprets this vector as a column-major matrix sharing the same underlying storage. / 同じ格納領域を共有する列優先の行列としてこのベクトルを再解釈します。 |
| `Span<T> AsSpan()` | Returns a `Span` sharing the underlying contiguous storage. / 内部の連続した格納領域を共有する `Span` を返します。 |
| `VectorSpan<T> AsVectorSpan()` | Returns a writable `VectorSpan` view over the entire vector. / ベクトル全体を参照する書き込み可能な `VectorSpan` ビューを返します。 |
| `ReadOnlyMatrixSpan<T> Broadcast(int count)` | Returns a zero-copy read-only matrix view that broadcasts this vector as `count` columns. / このベクトルを `count` 本の列としてブロードキャストした、コピーなしの読み取り専用行列ビューを返します。 |
| `ReadOnlyMatrixSpan<T> BroadcastRows(int rows)` | Returns a zero-copy read-only matrix view that broadcasts this vector as `rows` rows. / このベクトルを `rows` 本の行としてブロードキャストした、コピーなしの読み取り専用行列ビューを返します。 |
| `Vector<T> Clone()` | Creates a deep copy of this vector with independent storage. / 独立した格納領域を持つこのベクトルの複製を作成します。 |
| `Vector<TTo> ConvertChecked<TTo>()` | Converts each element to `TTo` using checked numeric conversion (`INumberBase.CreateChecked`). / チェック付きの数値変換（`INumberBase.CreateChecked`）を用いて各要素を `TTo` に変換します。 |
| `static Vector<T> FromEnumerable(IEnumerable<T> values)` | Creates a new vector by copying the elements of the specified sequence in enumeration order. / 指定したシーケンスの要素を列挙順にコピーして新しいベクトルを作成します。 |
| `static Vector<T> Generate<TOperator>(int length)` | Creates a new vector whose elements are computed from their indices using a stateless operator: `result[i] = TOperator(i)`. / 状態を持たない演算子を用いて添字から各要素を計算した新しいベクトル（`result[i] = TOperator(i)`）を作成します。 |
| `static Vector<T> Generate<TOperator>(int length, TOperator op)` | Creates a new vector whose elements are computed from their indices using a stateful operator: `result[i] = op(i)`. / 状態を持つ演算子を用いて添字から各要素を計算した新しいベクトル（`result[i] = op(i)`）を作成します。 |
| `static Vector<T> Generate(int length, Func<int, T> op)` | Creates a new vector whose elements are computed from their indices using a delegate: `result[i] = op(i)`. / デリゲートを用いて添字から各要素を計算した新しいベクトル（`result[i] = op(i)`）を作成します。 |
| `VectorSpan<T>.Enumerator GetEnumerator()` | Returns an enumerator that iterates through the elements of this vector without allocation. / このベクトルの要素をアロケーションなしで順に列挙する列挙子を返します。 |
| `T[] ToArray()` | Copies the elements of the vector to a new array. / ベクトルの要素を新しい配列へコピーします。 |
| `Matrix<T> ToMatrix(int rows, int columns)` | Copies the elements of this vector into a new column-major matrix with the specified dimensions. / このベクトルの要素を指定した形状の新しい列優先行列へコピーします。 |
| `string ToString()` | Returns a string representation containing the vector length and up to the leading 8 elements. / ベクトルの長さと先頭 8 個までの要素を含む文字列表現を返します。 |

**演算子**

`Vector<T> operator +(T scalar, Vector<T> x)` / `Vector<T> operator +(Vector<T> x, T scalar)` / `Vector<T> operator +(Vector<T> x, Vector<T> y)` / `void operator +=(ReadOnlyVectorSpan<T> other)` / `void operator +=(T scalar)` / `Vector<T> operator /(Vector<T> x, T scalar)` / `void operator /=(T scalar)` / `explicit operator Vector<T>(T[] values)` / `explicit operator T[](Vector<T> vector)` / `implicit operator VectorSpan<T>(Vector<T> vector)` / `implicit operator ReadOnlyVectorSpan<T>(Vector<T> vector)` / `void operator *=(T scalar)` / `Vector<T> operator *(ReadOnlyMatrixSpan<T> a, Vector<T> x)` / `Vector<T> operator *(T scalar, Vector<T> x)` / `Vector<T> operator *(Vector<T> x, T scalar)` / `Vector<T> operator -(T scalar, Vector<T> x)` / `Vector<T> operator -(Vector<T> x, T scalar)` / `Vector<T> operator -(Vector<T> x, Vector<T> y)` / `void operator -=(ReadOnlyVectorSpan<T> other)` / `void operator -=(T scalar)` / `Vector<T> operator -(Vector<T> x)`

## `readonly ref struct VectorSpan<T>`

Represents a zero-copy, strided writable view over a one-dimensional vector. / ストライド付きの 1 次元ベクトルを参照する、コピーなしの書き込み可能なビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `VectorSpan(Span<T> data)` | Initializes a writable view over a contiguous span of elements. / 連続した領域を参照する書き込み可能なビューを初期化します。 |
| `VectorSpan(Span<T> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a writable view over the specified span with explicit length and stride. / 長さとストライドを指定して領域を参照する書き込み可能なビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ref T this[int index] { get; }` | Gets a writable reference to the element at the specified index. / 指定した位置の要素への書き込み可能な参照を取得します。 |
| `VectorSpan<T> this[Range range] { get; }` | Gets a zero-copy writable view of the specified subrange. / 指定した範囲の部分ベクトルを参照する書き込み可能なビューを取得します。 |
| `Span<T> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements. / 総要素数を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `int Length { get; }` | Gets the number of elements in the vector view. / ベクトルビューの要素数を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[Length]` of the view. / ビューの形状 `[Length]` を取得します。 |
| `int Rank { get; }` | Gets the number of dimensions, which is always 1. / 次元数（常に 1）を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element stride of the view (0 when `Length` is 0 or 1). / 要素単位のストライドを取得します（`Length` が 0 または 1 の場合は 0）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyVectorSpan<T> AsReadOnly()` | Returns a read-only view over the same elements. / 同じ要素を参照する読み取り専用ビューを返します。 |
| `ReadOnlyMatrixSpan<T> Broadcast(int count)` | Returns a zero-copy read-only `Length × count` matrix view repeating this vector across `count` columns. / このベクトルを `count` 本の列として繰り返す、コピーなしの読み取り専用 `Length × count` 行列ビューを返します。 |
| `ReadOnlyMatrixSpan<T> BroadcastRows(int rows)` | Returns a zero-copy read-only `rows × Length` matrix view repeating this vector across `rows` rows. / このベクトルを `rows` 本の行として繰り返す、コピーなしの読み取り専用 `rows × Length` 行列ビューを返します。 |
| `void CopyTo(VectorSpan<T> destination)` | Copies the elements of this view into a destination view of the same length. / このビューの要素を同じ長さの出力先ビューへコピーします。 |
| `static VectorSpan<T> Create(ref T reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a writable view from a reference to the first element, length, and stride. / 先頭要素への参照・長さ・ストライドから書き込み可能なビューを作成します。 |
| `void Fill(T value)` | Fills all elements of the vector view with the specified value. / ベクトルビューのすべての要素を指定した値で埋めます。 |
| `VectorSpan<T>.Enumerator GetEnumerator()` | Returns an enumerator that iterates through the elements of this view in index order without allocation. / このビューの要素を添字順にアロケーションなしで列挙する列挙子を返します。 |
| `T[] ToArray()` | Copies the elements of this view into a new array. / このビューの要素を新しい配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the view length and up to the leading 8 elements. / ビューの長さと先頭 8 個までの要素を含む文字列表現を返します。 |
| `Vector<T> ToVector()` | Copies the elements of this view into a new `Vector`. / このビューの要素を新しい `Vector` へコピーします。 |
| `bool TryGetContiguousSpan(out Span<T> span)` | Attempts to get the elements of this view as a single contiguous `Span` without copying. / このビューの要素を、コピーせずに 1 つの連続した `Span` として取得することを試みます。 |

**演算子**

`Vector<T> operator +(VectorSpan<T> x, VectorSpan<T> y)` / `Vector<T> operator /(VectorSpan<T> x, T scalar)` / `implicit operator VectorSpan<T>(Span<T> data)` / `implicit operator ReadOnlyVectorSpan<T>(VectorSpan<T> view)` / `Vector<T> operator *(ReadOnlyMatrixSpan<T> a, VectorSpan<T> x)` / `Vector<T> operator *(T scalar, VectorSpan<T> x)` / `Vector<T> operator *(VectorSpan<T> x, T scalar)` / `Vector<T> operator -(VectorSpan<T> x, VectorSpan<T> y)` / `Vector<T> operator -(VectorSpan<T> x)`

### `ref struct VectorSpan<T>.Enumerator`

Enumerates the elements of a `VectorSpan` without allocation. / `VectorSpan` の要素をアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ref T Current { get; }` | Gets a writable reference to the element at the current position of the enumerator. / 列挙子の現在位置にある要素への書き込み可能な参照を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next element. / 列挙子を次の要素へ進めます。 |

