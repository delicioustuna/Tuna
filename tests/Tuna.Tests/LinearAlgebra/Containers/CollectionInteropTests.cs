using System.Collections;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Tuna.LinearAlgebra;
using DoubleVector = Tuna.LinearAlgebra.Vector<double>;

namespace Tuna.Tests.LinearAlgebra;

/// <summary>コンテナ・ビューと .NET のコレクション（foreach・IEnumerable からの生成・連続スパンの取り出し）との接続。</summary>
[Trait("LinearAlgebra", "Containers")]
public class CollectionInteropTests
{
    private static Matrix<double> Indexed(int rows, int columns) =>
        Matrix<double>.Generate(rows, columns, (i, j) => 10 * i + j);

    private static Tensor<double> IndexedTensor(int rows, int columns, int count) =>
        Tensor<double>.Generate([rows, columns, count], index => 100 * index[2] + 10 * index[0] + index[1]);

    /// <summary>列挙中に要素数を報告しないシーケンス（TryGetNonEnumeratedCount が false）。</summary>
    private static IEnumerable<T> Yield<T>(params T[] values)
    {
        foreach (var value in values)
        {
            yield return value;
        }
    }

    /// <summary>Count が実際の列挙数と食い違うコレクション（要素数の事前検査と列挙後の検査の確認用）。</summary>
    private sealed class MiscountedCollection(int count, params double[] values) : ICollection<double>
    {
        public int Count => count;

        public bool IsReadOnly => true;

        public IEnumerator<double> GetEnumerator() => ((IEnumerable<double>)values).GetEnumerator();

        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

        public void Add(double item) => throw new NotSupportedException();

        public void Clear() => throw new NotSupportedException();

        public bool Contains(double item) => values.Contains(item);

        public void CopyTo(double[] array, int arrayIndex) => values.CopyTo(array, arrayIndex);

        public bool Remove(double item) => throw new NotSupportedException();
    }

    [Fact]
    public void VectorsAndVectorViewsEnumerateElementsInIndexOrder()
    {
        var vector = new DoubleVector([1.0, 2.0, 3.0, 4.0]);
        var visited = new List<double>();
        foreach (double x in vector)
        {
            visited.Add(x);
        }

        Assert.Equal([1.0, 2.0, 3.0, 4.0], visited);

        // 行はストライド付きのビュー（ストライド = 行数）
        var a = Indexed(3, 4);
        visited.Clear();
        foreach (ref readonly double x in a.Row(1).AsReadOnly())
        {
            visited.Add(x);
        }

        Assert.Equal([10.0, 11.0, 12.0, 13.0], visited);

        visited.Clear();
        foreach (double x in a.AsMatrixSpan().Diagonal()[1..])
        {
            visited.Add(x);
        }

        Assert.Equal([11.0, 22.0], visited);

        foreach (double x in default(VectorSpan<double>))
        {
            Assert.Fail($"An empty view enumerated {x}.");
        }

        foreach (double x in new DoubleVector(0))
        {
            Assert.Fail($"An empty vector enumerated {x}.");
        }
    }

    [Fact]
    public void WritableEnumeratorsUpdateElementsInPlace()
    {
        var vector = new DoubleVector([1.0, 2.0, 3.0]);
        foreach (ref double x in vector)
        {
            x *= 2;
        }

        Assert.Equal([2.0, 4.0, 6.0], vector.ToArray());

        var a = Indexed(3, 4);
        foreach (ref double x in a.Row(2))
        {
            x = -x;
        }

        Assert.Equal([-20.0, -21.0, -22.0, -23.0], a.Row(2).ToArray());
        Assert.Equal([10.0, 11.0, 12.0, 13.0], a.Row(1).ToArray());
    }

    [Fact]
    public void ColumnAndRowVectorsIndexAndEnumerateTheSameViewsAsColumnAndRow()
    {
        var a = Indexed(3, 4);
        Assert.Equal(4, a.ColumnVectors.Count);
        Assert.Equal(3, a.RowVectors.Count);
        Assert.Equal(a.Column(2).ToArray(), a.ColumnVectors[2].ToArray());
        Assert.Equal(a.Row(1).ToArray(), a.RowVectors[1].ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => { _ = a.ColumnVectors[4]; });
        Assert.Throws<ArgumentOutOfRangeException>(() => { _ = a.RowVectors[-1]; });
        Assert.Throws<ArgumentOutOfRangeException>(() => { _ = ((ReadOnlyMatrixSpan<double>)a).RowVectors[3]; });

        int j = 0;
        foreach (var column in a.ColumnVectors)
        {
            Assert.Equal(a.Column(j).ToArray(), column.ToArray());
            j++;
        }

        Assert.Equal(4, j);

        int i = 0;
        foreach (var row in ((ReadOnlyMatrixSpan<double>)a).RowVectors)
        {
            Assert.Equal(a.Row(i).ToArray(), row.ToArray());
            i++;
        }

        Assert.Equal(3, i);

        // 書き込み可能なビューの列挙は元の領域に書き込む
        foreach (var column in a.ColumnVectors)
        {
            column[0] = -1;
        }

        foreach (var row in a.RowVectors)
        {
            row[3] = -2;
        }

        Assert.Equal([-1.0, -1.0, -1.0, -2.0], a.Row(0).ToArray());
        Assert.Equal([-2.0, -2.0, -2.0], a.Column(3).ToArray());

        // 転置・部分行列のビューでも Row / Column と同じ
        var view = a.AsMatrixSpan()[1..3, 1..4].T;
        ReadOnlyMatrixVectors<double> readOnly = view.RowVectors;
        Assert.Equal(3, readOnly.Count);
        Assert.Equal(view.Row(2).ToArray(), readOnly[2].ToArray());
        Assert.Equal(view.Column(1).ToArray(), view.ColumnVectors.AsReadOnly()[1].ToArray());
    }

    [Fact]
    public void ColumnAndRowVectorsOfEmptyMatricesYieldEmptyVectors()
    {
        var wide = new Matrix<double>(0, 3);
        Assert.Equal(3, wide.ColumnVectors.Count);
        Assert.Equal(0, wide.RowVectors.Count);
        int count = 0;
        foreach (var column in wide.ColumnVectors)
        {
            Assert.Equal(0, column.Length);
            count++;
        }

        Assert.Equal(3, count);
        foreach (var row in wide.RowVectors)
        {
            Assert.Fail($"A matrix without rows enumerated a row of length {row.Length}.");
        }

        Assert.Equal(0, new Matrix<double>(2, 0).ColumnVectors.Count);
        Assert.Equal(2, new Matrix<double>(2, 0).RowVectors.Count);
    }

    /// <summary>列挙子を直接使い、開始前・終了後・空・default の位置で Current を読むと例外になる（ビュー外の要素を参照しない）。</summary>
    [Fact]
    public void EnumeratorCurrentThrowsOutsideTheEnumeration()
    {
        var a = Indexed(3, 4);
        var vector = new DoubleVector([1.0, 2.0]);
        var t = IndexedTensor(2, 2, 3);
        var empty = new DoubleVector(0);

        // ReadOnlyVectorSpan<T>.Enumerator（ストライド付きの行）
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = a.Row(1).AsReadOnly().GetEnumerator();
            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = a.Row(1).AsReadOnly().GetEnumerator();
            while (e.MoveNext())
            {
            }

            Assert.False(e.MoveNext());
            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = empty.AsVectorSpan().AsReadOnly().GetEnumerator();
            _ = e.MoveNext();
            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = default(ReadOnlyVectorSpan<double>.Enumerator);
            _ = e.Current;
        });

        // VectorSpan<T>.Enumerator（Vector<T> も同じ列挙子）。書き込み可能な参照も返さない
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = vector.GetEnumerator();
            e.Current = -1;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = a.Column(1).GetEnumerator();
            while (e.MoveNext())
            {
            }

            e.Current = -1;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = empty.GetEnumerator();
            _ = e.MoveNext();
            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = default(VectorSpan<double>.Enumerator);
            _ = e.Current;
        });
        Assert.Equal([1.0, 2.0], vector.ToArray());
        Assert.Equal([1.0, 11.0, 21.0], a.Column(1).ToArray());

        // MatrixVectors<T>.Enumerator / ReadOnlyMatrixVectors<T>.Enumerator
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = a.ColumnVectors.GetEnumerator();
            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = a.RowVectors.GetEnumerator();
            while (e.MoveNext())
            {
            }

            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = ((ReadOnlyMatrixSpan<double>)a).RowVectors.GetEnumerator();
            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = new Matrix<double>(2, 0).ColumnVectors.AsReadOnly().GetEnumerator();
            _ = e.MoveNext();
            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = default(MatrixVectors<double>.Enumerator);
            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = default(ReadOnlyMatrixVectors<double>.Enumerator);
            _ = e.Current;
        });

        // TensorMatrices<T>.Enumerator / ReadOnlyTensorMatrices<T>.Enumerator
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = t.Matrices.GetEnumerator();
            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = t.Matrices.AsReadOnly().GetEnumerator();
            while (e.MoveNext())
            {
            }

            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = new Tensor<double>(2, 2, 0).Matrices.GetEnumerator();
            _ = e.MoveNext();
            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = default(TensorMatrices<double>.Enumerator);
            _ = e.Current;
        });
        Assert.Throws<InvalidOperationException>(() =>
        {
            var e = default(ReadOnlyTensorMatrices<double>.Enumerator);
            _ = e.Current;
        });
    }

    [Fact]
    public void EnumeratorsDoNotAllocate()
    {
        var vector = new DoubleVector(64);
        vector.AsSpan().Fill(1);
        var a = Indexed(8, 8);
        double Sum()
        {
            double sum = 0;
            foreach (double x in vector)
            {
                sum += x;
            }

            foreach (double x in a.Row(3))
            {
                sum += x;
            }

            foreach (var column in a.ColumnVectors)
            {
                sum += column[0];
            }

            foreach (var row in ((ReadOnlyMatrixSpan<double>)a).RowVectors)
            {
                foreach (ref readonly double x in row)
                {
                    sum += x;
                }
            }

            return sum;
        }

        double expected = Sum();
        double total = 0;
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int k = 0; k < 64; k++)
        {
            total += Sum();
        }

        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(0L, allocated);
        Assert.Equal(64 * expected, total);
    }

    [Fact]
    public void VectorFromEnumerableCopiesEverySequenceKind()
    {
        double[] array = [1, 2, 3];
        var fromArray = DoubleVector.FromEnumerable(array);
        array[0] = 99;
        Assert.Equal([1.0, 2.0, 3.0], fromArray.ToArray());

        var list = new List<double> { 4, 5 };
        var fromList = DoubleVector.FromEnumerable(list);
        list[0] = 99;
        Assert.Equal([4.0, 5.0], fromList.ToArray());

        Assert.Equal([0.0, 2.0, 4.0], DoubleVector.FromEnumerable(Enumerable.Range(0, 3).Select(i => 2.0 * i)).ToArray());
        Assert.Equal([7.0, 8.0], DoubleVector.FromEnumerable(Yield(7.0, 8.0)).ToArray());
        Assert.Equal([1.5, 2.5], DoubleVector.FromEnumerable(new SortedSet<double> { 2.5, 1.5 }).ToArray());
        Assert.Equal(0, DoubleVector.FromEnumerable(Yield<double>()).Length);
        Assert.Throws<ArgumentNullException>(() => DoubleVector.FromEnumerable(null!));
    }

    [Fact]
    public void MatrixFactoriesAcceptSequencesInEitherLayout()
    {
        double[] columnMajor = [1, 4, 2, 5, 3, 6];
        double[] rowMajor = [1, 2, 3, 4, 5, 6];
        var expected = new double[,] { { 1, 2, 3 }, { 4, 5, 6 } };

        Assert.Equal(expected, Matrix<double>.FromColumnMajor(2, 3, columnMajor.ToList()).ToArray());
        Assert.Equal(expected, Matrix<double>.FromColumnMajor(2, 3, Yield(columnMajor)).ToArray());
        Assert.Equal(expected, Matrix<double>.FromColumnMajor(2, 3, (IEnumerable<double>)columnMajor).ToArray());
        Assert.Equal(expected, Matrix<double>.FromRowMajor(2, 3, rowMajor.ToList()).ToArray());
        Assert.Equal(expected, Matrix<double>.FromRowMajor(2, 3, Yield(rowMajor)).ToArray());
        Assert.Equal(expected, Matrix<double>.FromRowMajor(2, 3, rowMajor.Select(x => x)).ToArray());

        // 1 行・1 列・空の形状
        Assert.Equal([1.0, 2.0, 3.0], Matrix<double>.FromRowMajor(1, 3, Yield(1.0, 2.0, 3.0)).AsSpan().ToArray());
        Assert.Equal([1.0, 2.0, 3.0], Matrix<double>.FromRowMajor(3, 1, Yield(1.0, 2.0, 3.0)).AsSpan().ToArray());
        Assert.Equal((0, 4), (Matrix<double>.FromRowMajor(0, 4, Yield<double>()).Rows, Matrix<double>.FromColumnMajor(0, 4, Yield<double>()).Columns));
    }

    [Fact]
    public void MatrixFactoriesRejectSequencesOfTheWrongLength()
    {
        Assert.Throws<ArgumentException>(() => Matrix<double>.FromColumnMajor(2, 2, Yield(1.0, 2.0, 3.0)));
        Assert.Throws<ArgumentException>(() => Matrix<double>.FromColumnMajor(2, 2, Yield(1.0, 2.0, 3.0, 4.0, 5.0)));
        Assert.Throws<ArgumentException>(() => Matrix<double>.FromRowMajor(2, 2, new List<double> { 1, 2, 3 }));
        Assert.Throws<ArgumentException>(() => Matrix<double>.FromRowMajor(0, 2, Yield(1.0)));
        Assert.Throws<ArgumentException>(() => Matrix<double>.FromRowMajor(2, 0, Yield(1.0)));

        // 要素数を列挙せずに分かるシーケンスは、列挙する前に拒否する
        Assert.Throws<ArgumentException>(() => Matrix<double>.FromColumnMajor(2, 2, new HashSet<double> { 1, 2, 3 }));
        Assert.Throws<ArgumentException>(() => Matrix<double>.FromColumnMajor(2, 2, new MiscountedCollection(3, 1, 2, 3, 4)));

        // 報告された要素数が正しくても、実際の列挙数が違えば拒否する
        Assert.Throws<ArgumentException>(() => Matrix<double>.FromColumnMajor(2, 2, new MiscountedCollection(4, 1, 2, 3)));
        Assert.Throws<ArgumentException>(() => Matrix<double>.FromRowMajor(1, 2, new MiscountedCollection(2, 1, 2, 3)));

        Assert.Throws<ArgumentNullException>(() => Matrix<double>.FromColumnMajor(2, 2, (IEnumerable<double>)null!));
        Assert.Throws<ArgumentNullException>(() => Matrix<double>.FromRowMajor(2, 2, (IEnumerable<double>)null!));
        Assert.Throws<ArgumentOutOfRangeException>(() => Matrix<double>.FromRowMajor(-1, 2, Yield<double>()));
        Assert.Throws<OverflowException>(() => Matrix<double>.FromColumnMajor(65536, 65536, Yield<double>()));
    }

    /// <summary>列挙せずに要素数が分かるシーケンスの不一致は、結果の格納領域を確保する前に検出する。</summary>
    [Fact]
    public void FactoriesRejectKnownCountMismatchesBeforeAllocating()
    {
        IEnumerable<double> single = new HashSet<double> { 1 };

        // 確保すると int.MaxValue 要素（約 16 GB）になる形状でも、OutOfMemoryException ではなく ArgumentException になる
        Assert.Throws<ArgumentException>(() => Matrix<double>.FromColumnMajor(1, int.MaxValue, single));
        Assert.Throws<ArgumentException>(() => Matrix<double>.FromRowMajor(1, int.MaxValue, single));
        Assert.Throws<ArgumentException>(() => Tensor<double>.FromColumnMajor([1, int.MaxValue, 1], single));

        const int n = 1_000_000;
        foreach (var create in new Action[]
        {
            () => Matrix<double>.FromColumnMajor(1, n, single),
            () => Matrix<double>.FromRowMajor(1, n, single),
            () => Tensor<double>.FromColumnMajor([1, n, 1], single),
        })
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            try
            {
                create();
                Assert.Fail("A sequence with a mismatched count was accepted.");
            }
            catch (ArgumentException)
            {
            }

            Assert.True(GC.GetAllocatedBytesForCurrentThread() - before < 1 << 20, "The result storage was allocated before the count check.");
        }
    }

    [Fact]
    public void TensorFactoriesAcceptSequences()
    {
        var expected = IndexedTensor(2, 3, 4);
        double[] values = expected.AsSpan().ToArray();
        Assert.Equal(expected.ToArray(), Tensor<double>.FromColumnMajor([2, 3, 4], values.ToList()).ToArray());
        Assert.Equal(expected.ToArray(), Tensor<double>.FromColumnMajor([2, 3, 4], Yield(values)).ToArray());
        Assert.Throws<ArgumentException>(() => Tensor<double>.FromColumnMajor([2, 3, 4], Yield(values[1..])));
        Assert.Throws<ArgumentException>(() => Tensor<double>.FromColumnMajor([2, 3, 4], values.Append(0)));
        Assert.Throws<NotSupportedException>(() => Tensor<double>.FromColumnMajor([2, 12], Yield(values)));
        Assert.Throws<ArgumentNullException>(() => Tensor<double>.FromColumnMajor([2, 3, 4], (IEnumerable<double>)null!));
        Assert.True(Tensor<double>.FromColumnMajor([2, 0, 4], Yield<double>()).IsEmpty);

        var matrices = Enumerable.Range(0, 4).Select(k => expected.GetMatrix(k).ToMatrix());
        Assert.Equal(expected.ToArray(), Tensor<double>.FromMatrices(matrices).ToArray());
        Assert.Equal(expected.ToArray(), Tensor<double>.FromMatrices(matrices.ToList()).ToArray());
        Assert.Equal(expected.ToArray(), Tensor<double>.FromMatrices(Yield(matrices.ToArray())).ToArray());
        Assert.Throws<ArgumentException>(() => Tensor<double>.FromMatrices(Yield<Matrix<double>>()));
        Assert.Throws<ArgumentException>(() => Tensor<double>.FromMatrices(Yield(new Matrix<double>(2, 3), new Matrix<double>(3, 2))));
        Assert.Throws<ArgumentNullException>(() => Tensor<double>.FromMatrices(Yield(new Matrix<double>(2, 3), null!)));
        Assert.Throws<ArgumentNullException>(() => Tensor<double>.FromMatrices((IEnumerable<Matrix<double>>)null!));
    }

    [Fact]
    public void ContiguousVectorViewsExposeTheirElements()
    {
        var a = Indexed(3, 4);
        Assert.True(a.Column(2).TryGetContiguousSpan(out Span<double> column));
        Assert.Equal([2.0, 12.0, 22.0], column.ToArray());
        column[1] = -1;
        Assert.Equal(-1.0, a[1, 2]);

        // 行はストライド 3 なので連続でない（Data はストライド間の要素も含む）
        Assert.False(a.Row(1).TryGetContiguousSpan(out Span<double> row));
        Assert.True(row.IsEmpty);
        Assert.Equal(10, a.Row(1).Data.Length);

        // 長さ 1 以下はストライドによらず連続
        Assert.True(a.AsMatrixSpan()[2..3, ..].Row(0)[1..2].AsReadOnly().TryGetContiguousSpan(out ReadOnlySpan<double> single));
        Assert.Equal([21.0], single.ToArray());
        Assert.True(a.Row(0)[4..].TryGetContiguousSpan(out Span<double> empty));
        Assert.True(empty.IsEmpty);
        Assert.True(default(ReadOnlyVectorSpan<double>).TryGetContiguousSpan(out ReadOnlySpan<double> none));
        Assert.True(none.IsEmpty);
    }

    [Fact]
    public void ContiguousMatrixViewsAreColumnMajorWithoutGaps()
    {
        var a = Indexed(3, 4);
        ReadOnlyMatrixSpan<double> full = a;
        Assert.True(full.TryGetContiguousSpan(out ReadOnlySpan<double> all));
        Assert.True(all.SequenceEqual(a.AsSpan()));

        Assert.True(a.AsMatrixSpan()[.., 1..3].TryGetContiguousSpan(out Span<double> columns));
        Assert.Equal([1.0, 11.0, 21.0, 2.0, 12.0, 22.0], columns.ToArray());
        columns[0] = -5;
        Assert.Equal(-5.0, a[0, 1]);

        Assert.True(a.AsMatrixSpan()[1..3, 2..3].TryGetContiguousSpan(out Span<double> part));
        Assert.Equal([12.0, 22.0], part.ToArray());

        // 転置・行の部分範囲・1 行のスライス（列ストライドが行数でない）は連続でない
        Assert.False(a.T.TryGetContiguousSpan(out Span<double> transposed));
        Assert.True(transposed.IsEmpty);
        Assert.False(full[0..2, ..].TryGetContiguousSpan(out _));
        Assert.False(full[1..2, ..].TryGetContiguousSpan(out _));

        // 1 列の行列の転置（1 × n）は列優先でも連続
        var single = Indexed(3, 1);
        Assert.True(single.T.TryGetContiguousSpan(out Span<double> row));
        Assert.Equal([0.0, 10.0, 20.0], row.ToArray());

        // ブロードキャストは、繰り返しがない場合だけ連続
        var v = new DoubleVector([1.0, 2.0, 3.0]);
        Assert.False(v.Broadcast(2).TryGetContiguousSpan(out _));
        Assert.False(v.BroadcastRows(2).TryGetContiguousSpan(out _));
        Assert.True(v.Broadcast(1).TryGetContiguousSpan(out ReadOnlySpan<double> once));
        Assert.Equal(3, once.Length);
        Assert.True(v.BroadcastRows(1).TryGetContiguousSpan(out _));

        // 空のビューはストライドによらず連続で、空のスパンを返す
        Assert.True(full[0..0, ..].TryGetContiguousSpan(out ReadOnlySpan<double> noRows));
        Assert.True(noRows.IsEmpty);
        Assert.True(a.T[.., 0..0].TryGetContiguousSpan(out Span<double> noColumns));
        Assert.True(noColumns.IsEmpty);
        Assert.True(v[0..0].Broadcast(5).TryGetContiguousSpan(out _));
        Assert.True(new Matrix<double>(0, 3).AsMatrixSpan().TryGetContiguousSpan(out _));
    }

    [Fact]
    public void ContiguousTensorViewsAreStoredAsInTensor()
    {
        var t = IndexedTensor(2, 3, 4);
        ReadOnlyTensorSpan<double> full = t;
        Assert.True(full.TryGetContiguousSpan(out ReadOnlySpan<double> all));
        Assert.True(all.SequenceEqual(t.AsSpan()));

        Assert.True(t[.., .., 1..3].TryGetContiguousSpan(out Span<double> middle));
        Assert.True(middle.SequenceEqual(t.AsSpan()[6..18]));
        middle[0] = -1;
        Assert.Equal(-1.0, t[0, 0, 1]);

        // 行・列の部分範囲、転置、行列のブロードキャストは連続でない
        Assert.False(full[0..1, .., ..].TryGetContiguousSpan(out ReadOnlySpan<double> rowSlice));
        Assert.True(rowSlice.IsEmpty);
        Assert.False(full[.., 0..2, ..].TryGetContiguousSpan(out _));
        Assert.False(full.T.TryGetContiguousSpan(out _));
        var m = Indexed(2, 3);
        Assert.False(m.Broadcast(3).TryGetContiguousSpan(out _));
        Assert.True(m.Broadcast(1).TryGetContiguousSpan(out ReadOnlySpan<double> once));
        Assert.True(once.SequenceEqual(m.AsSpan()));

        // 各列を 1 列の行列とみなす Unsqueeze(1) は、元の行列と同じ並びで連続
        Assert.True(m.Unsqueeze(1).TryGetContiguousSpan(out Span<double> columns));
        Assert.True(columns.SequenceEqual(m.AsSpan()));

        // 1 行・1 列の行列が並ぶ場合も連続
        var rows = IndexedTensor(1, 3, 2);
        Assert.True(rows.AsTensorSpan().TryGetContiguousSpan(out Span<double> flat));
        Assert.True(flat.SequenceEqual(rows.AsSpan()));
        Assert.True(IndexedTensor(3, 1, 2).AsTensorSpan().TryGetContiguousSpan(out _));

        // 空のビューは連続で、空のスパンを返す
        Assert.True(full[.., .., 0..0].TryGetContiguousSpan(out ReadOnlySpan<double> none));
        Assert.True(none.IsEmpty);
        Assert.True(new Tensor<double>(0, 3, 4).AsTensorSpan().TryGetContiguousSpan(out _));
    }

    [Fact]
    public void ContiguousSpanLookupDoesNotAllocate()
    {
        var a = Indexed(4, 4);
        var t = IndexedTensor(2, 2, 3);
        int Count()
        {
            int contiguous = 0;
            contiguous += a.Column(1).TryGetContiguousSpan(out Span<double> _) ? 1 : 0;
            contiguous += a.AsMatrixSpan().TryGetContiguousSpan(out Span<double> _) ? 1 : 0;
            contiguous += a.T.TryGetContiguousSpan(out Span<double> _) ? 1 : 0;
            contiguous += t.AsTensorSpan().TryGetContiguousSpan(out Span<double> _) ? 1 : 0;
            return contiguous;
        }

        Assert.Equal(3, Count());
        int total = 0;
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int k = 0; k < 64; k++)
        {
            total += Count();
        }

        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(0L, allocated);
        Assert.Equal(64 * 3, total);
    }

    /// <summary>
    /// 配列やコレクション式はスパンを受け取るオーバーロードに、それ以外のシーケンスは IEnumerable を受け取るオーバーロードに解決される。
    /// C# 13 でもあいまいにならず、コンテナは IEnumerable を実装しないので LINQ の拡張メソッドは適用されない。
    /// </summary>
    [Theory]
    [InlineData(LanguageVersion.CSharp13)]
    [InlineData(LanguageVersion.CSharp14)]
    public void ArraysBindToSpanOverloadsAndContainersStayOutOfLinq(LanguageVersion version)
    {
        const string source = """
            using System.Collections.Generic;
            using System.Linq;
            using Tuna.LinearAlgebra;
            public static class Consumer
            {
                public static void Run(double[] array, List<double> list, Matrix<double>[] matrices, List<Matrix<double>> matrixList)
                {
                    Matrix<double>.FromColumnMajor(2, 2, array);
                    Matrix<double>.FromRowMajor(2, 2, [1.0, 2.0, 3.0, 4.0]);
                    Tensor<double>.FromColumnMajor([1, 2, 2], array);
                    Tensor<double>.FromMatrices(matrices);
                    Tensor<double>.FromMatrices(matrices[0], matrices[1]);
                    Matrix<double>.FromColumnMajor(2, 2, list);
                    Matrix<double>.FromRowMajor(2, 2, array.Select(x => x));
                    Tensor<double>.FromColumnMajor([1, 2, 2], list);
                    Tensor<double>.FromMatrices(matrixList);
                }
            }
            """;
        var tree = CSharpSyntaxTree.ParseText(source, new CSharpParseOptions(version));
        var compilation = CreateCompilation(tree);
        Assert.Empty(compilation.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));

        var model = compilation.GetSemanticModel(tree);
        string[] parameterTypes = tree.GetRoot().DescendantNodes().OfType<InvocationExpressionSyntax>()
            .Select(invocation => (IMethodSymbol)model.GetSymbolInfo(invocation).Symbol!)
            .Where(method => method.ContainingType.Name is "Matrix" or "Tensor")
            .Select(method => method.Parameters[^1].Type.Name)
            .ToArray();
        Assert.Equal(
            ["ReadOnlySpan", "ReadOnlySpan", "ReadOnlySpan", "ReadOnlySpan", "ReadOnlySpan", "IEnumerable", "IEnumerable", "IEnumerable", "IEnumerable"],
            parameterTypes);

        const string linq = """
            using System.Linq;
            using Tuna.LinearAlgebra;
            public static class Consumer
            {
                public static double Run(Vector<double> v) => v.Sum();
            }
            """;
        var rejected = CreateCompilation(CSharpSyntaxTree.ParseText(linq, new CSharpParseOptions(version)));
        Assert.Contains(rejected.GetDiagnostics(), d => d.Id is "CS1061" or "CS1929");
    }

    private static CSharpCompilation CreateCompilation(SyntaxTree tree)
    {
        var references = AppDomain.CurrentDomain.GetAssemblies()
            .Where(a => !a.IsDynamic && a.Location.Length > 0 && !a.GetName().Name!.StartsWith("Tuna", StringComparison.Ordinal))
            .Select(a => a.Location)
            .Append(typeof(XMath).Assembly.Location)
            .Distinct()
            .Select(location => MetadataReference.CreateFromFile(location));
        return CSharpCompilation.Create("User", [tree], references, new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
    }
}
