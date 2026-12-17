using System.Numerics;

namespace Tuna.LinearAlgebra;

/// <summary>
/// Provides indexed read-only access and allocation-free enumeration over the rows or columns of a matrix.
/// <para>行列の各行または各列に対するインデックスアクセスと、アロケーションなしの列挙を提供する読み取り専用ビューです。</para>
/// </summary>
/// <typeparam name="TElement">The element type of the matrix. / 行列の要素型。</typeparam>
/// <remarks>
/// <para>Obtained from <c>ColumnVectors</c> or <c>RowVectors</c> of a matrix or matrix view. Use <c>foreach (var column in matrix.ColumnVectors)</c> to enumerate vector views without heap allocations.</para>
/// <para>行列または行列ビューの <c>ColumnVectors</c> または <c>RowVectors</c> から取得します。<c>foreach (var column in matrix.ColumnVectors)</c> によりヒープ確保なしで各ベクトルビューを列挙できます。</para>
/// </remarks>
public readonly ref struct ReadOnlyMatrixVectors<TElement> where TElement : unmanaged, INumberBase<TElement>
{
    // 列挙するベクトルはこの行列の列（行の列挙には転置ビューを渡す）。
    private readonly ReadOnlyMatrixSpan<TElement> matrix;

    internal ReadOnlyMatrixVectors(ReadOnlyMatrixSpan<TElement> matrix) => this.matrix = matrix;

    /// <summary>
    /// Gets the number of vectors (rows or columns) in the view.
    /// <para>ビューに含まれるベクトル（行または列）の個数を取得します。</para>
    /// </summary>
    public int Count => matrix.Columns;

    /// <summary>
    /// Gets a read-only view of the vector at the specified index.
    /// <para>指定したインデックスにあるベクトルの読み取り専用ビューを取得します。</para>
    /// </summary>
    /// <param name="index">The zero-based row or column index. / 0 から始まる行または列のインデックス。</param>
    /// <value>A read-only vector view sharing the underlying storage. / 元の格納領域を共有する読み取り専用のベクトルビュー。</value>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="index"/> is less than 0 or greater than or equal to <see cref="Count"/>. / <paramref name="index"/> が 0 未満または <see cref="Count"/> 以上の場合。</exception>
    public ReadOnlyVectorSpan<TElement> this[int index] => matrix.Column(index);

    /// <summary>
    /// Returns an enumerator that iterates through the vectors in index order.
    /// <para>ベクトルをインデックス順に反復処理する列挙子を返します。</para>
    /// </summary>
    /// <returns>An enumerator for the vectors. / ベクトルの列挙子。</returns>
    public Enumerator GetEnumerator() => new(matrix);

    /// <summary>
    /// Enumerates the read-only rows or columns of a matrix without allocation.
    /// <para>行列の読み取り専用の行または列をアロケーションなしで列挙する列挙子です。</para>
    /// </summary>
    public ref struct Enumerator
    {
        private readonly ReadOnlyMatrixSpan<TElement> matrix;
        private int index;

        internal Enumerator(ReadOnlyMatrixSpan<TElement> matrix)
        {
            this.matrix = matrix;
            index = -1;
        }

        /// <summary>
        /// Gets the vector at the current position of the enumerator.
        /// <para>列挙子の現在位置にあるベクトルを取得します。</para>
        /// </summary>
        /// <exception cref="InvalidOperationException">The enumerator is positioned before the first vector or after the last vector. / 列挙子が最初のベクトルの前、または最後のベクトルの後にある場合。</exception>
        public readonly ReadOnlyVectorSpan<TElement> Current
        {
            get
            {
                if ((uint)index >= (uint)matrix.Columns)
                {
                    DenseStorage.ThrowEnumerationNotInProgress();
                }

                return matrix.Column(index);
            }
        }

        /// <summary>
        /// Advances the enumerator to the next vector.
        /// <para>列挙子を次のベクトルへ進めます。</para>
        /// </summary>
        /// <returns><see langword="true"/> if the enumerator successfully advanced to the next vector; <see langword="false"/> if the enumerator has passed the end. / 次のベクトルへ進めた場合は <see langword="true"/>、末尾に達した場合は <see langword="false"/>。</returns>
        public bool MoveNext()
        {
            if (index < matrix.Columns)
            {
                index++;
            }

            return index < matrix.Columns;
        }
    }
}

/// <summary>
/// Provides indexed writable access and allocation-free enumeration over the rows or columns of a matrix.
/// <para>行列の各行または各列に対する書き込み可能なインデックスアクセスと、アロケーションなしの列挙を提供するビューです。</para>
/// </summary>
/// <typeparam name="TElement">The element type of the matrix. / 行列の要素型。</typeparam>
/// <remarks>
/// <para>Obtained from <c>ColumnVectors</c> or <c>RowVectors</c> of a matrix or writable matrix view. Use <c>foreach (var column in matrix.ColumnVectors)</c> to enumerate vector views without heap allocations.</para>
/// <para>行列または書き込み可能な行列ビューの <c>ColumnVectors</c> または <c>RowVectors</c> から取得します。<c>foreach (var column in matrix.ColumnVectors)</c> によりヒープ確保なしで各ベクトルビューを列挙できます。</para>
/// </remarks>
public readonly ref struct MatrixVectors<TElement> where TElement : unmanaged, INumberBase<TElement>
{
    private readonly MatrixSpan<TElement> matrix;

    internal MatrixVectors(MatrixSpan<TElement> matrix) => this.matrix = matrix;

    /// <summary>
    /// Gets the number of vectors (rows or columns) in the view.
    /// <para>ビューに含まれるベクトル（行または列）の個数を取得します。</para>
    /// </summary>
    public int Count => matrix.Columns;

    /// <summary>
    /// Gets a writable view of the vector at the specified index.
    /// <para>指定したインデックスにあるベクトルの書き込み可能なビューを取得します。</para>
    /// </summary>
    /// <param name="index">The zero-based row or column index. / 0 から始まる行または列のインデックス。</param>
    /// <value>A writable vector view sharing the underlying storage. / 元の格納領域を共有する書き込み可能なベクトルビュー。</value>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="index"/> is less than 0 or greater than or equal to <see cref="Count"/>. / <paramref name="index"/> が 0 未満または <see cref="Count"/> 以上の場合。</exception>
    public VectorSpan<TElement> this[int index] => matrix.Column(index);

    /// <summary>
    /// Returns an enumerator that iterates through the vectors in index order.
    /// <para>ベクトルをインデックス順に反復処理する列挙子を返します。</para>
    /// </summary>
    /// <returns>An enumerator for the vectors. / ベクトルの列挙子。</returns>
    public Enumerator GetEnumerator() => new(matrix.AsReadOnly());

    /// <summary>
    /// Returns a read-only view over the same vectors.
    /// <para>同じベクトルを参照する読み取り専用ビューを返します。</para>
    /// </summary>
    /// <returns>A read-only vector collection view. / 読み取り専用のベクトルコレクションビュー。</returns>
    public ReadOnlyMatrixVectors<TElement> AsReadOnly() => new(matrix.AsReadOnly());

    /// <summary>
    /// Implicitly converts a writable vector collection view to a read-only view.
    /// <para>書き込み可能なベクトルコレクションビューを読み取り専用ビューへ暗黙的に変換します。</para>
    /// </summary>
    /// <param name="vectors">The writable view to convert. / 変換元の書き込み可能なビュー。</param>
    /// <returns>A read-only view referencing the same matrix. / 同じ行列を参照する読み取り専用ビュー。</returns>
    public static implicit operator ReadOnlyMatrixVectors<TElement>(MatrixVectors<TElement> vectors) => vectors.AsReadOnly();

    /// <summary>
    /// Enumerates the writable rows or columns of a matrix without allocation.
    /// <para>行列の書き込み可能な行または列をアロケーションなしで列挙する列挙子です。</para>
    /// </summary>
    public ref struct Enumerator
    {
        private readonly ReadOnlyMatrixSpan<TElement> matrix;
        private int index;

        internal Enumerator(ReadOnlyMatrixSpan<TElement> matrix)
        {
            this.matrix = matrix;
            index = -1;
        }

        /// <summary>
        /// Gets the vector at the current position of the enumerator.
        /// <para>列挙子の現在位置にあるベクトルを取得します。</para>
        /// </summary>
        /// <exception cref="InvalidOperationException">The enumerator is positioned before the first vector or after the last vector. / 列挙子が最初のベクトルの前、または最後のベクトルの後にある場合。</exception>
        public readonly VectorSpan<TElement> Current
        {
            get
            {
                if ((uint)index >= (uint)matrix.Columns)
                {
                    DenseStorage.ThrowEnumerationNotInProgress();
                }

                return VectorSpan<TElement>.Writable(matrix.Column(index));
            }
        }

        /// <summary>
        /// Advances the enumerator to the next vector.
        /// <para>列挙子を次のベクトルへ進めます。</para>
        /// </summary>
        /// <returns><see langword="true"/> if the enumerator successfully advanced to the next vector; <see langword="false"/> if the enumerator has passed the end. / 次のベクトルへ進めた場合は <see langword="true"/>、末尾に達した場合は <see langword="false"/>。</returns>
        public bool MoveNext()
        {
            if (index < matrix.Columns)
            {
                index++;
            }

            return index < matrix.Columns;
        }
    }
}
