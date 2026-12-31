using System.Runtime.InteropServices;
using Tuna.LinearAlgebra;
using Complex = System.Numerics.Complex;

namespace Tuna.Tests.LinearAlgebra;

/// <summary>
/// <c>XMath.Gather</c> が <c>result[i] = x[indices[i]]</c> をビット単位でそのままコピーすること。
/// 添字の検証は 8 要素（256 ビット幅）・4 要素（128 ビット幅）の SIMD 本体と端数のスカラー経路に分かれるため、
/// 範囲外の添字をあらゆる位置に置いて、どの経路でも書き込み前に検出することを確かめる。
/// 出力先は入力（値・添字）のどちらとも重なってはならない（完全一致も不可）。
/// </summary>
[Trait("LinearAlgebra", "XMath")]
public class GatherTests
{
    private static readonly int[] Lengths = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 1000];

    private static int[] RandomIndices(Random random, int count, int length) =>
        [.. Enumerable.Range(0, count).Select(_ => random.Next(length))];

    [Fact]
    public void GatherCopiesTheIndexedBitsForEveryElementType()
    {
        var random = new Random(20261129);
        foreach (int length in Lengths.Where(n => n > 0))
        {
            int[] indices = RandomIndices(random, length + 3, length);
            double[] source = [.. Enumerable.Range(0, length).Select(_ => random.NextDouble() - 0.5)];
            // NaN のペイロードや -0 もそのままコピーする
            source[0] = BitConverter.Int64BitsToDouble(unchecked((long)0xFFF4_0000_0000_0001UL));
            if (length > 1)
            {
                source[1] = -0.0;
            }

            CheckBits(source, indices);
            CheckBits([.. source.Select(v => (float)v)], indices);
            CheckBits([.. source.Select(v => (Half)v)], indices);
            CheckBits([.. Enumerable.Range(0, length).Select(i => i * 7 - 3)], indices);
            CheckBits([.. source.Select((v, i) => new Complex(v, -i))], indices);
        }
    }

    private static void CheckBits<T>(T[] source, int[] indices) where T : unmanaged, System.Numerics.INumberBase<T>
    {
        T[] expected = [.. indices.Select(i => source[i])];
        var x = new Vector<T>(source);
        Assert.Equal(Bytes(expected), Bytes(XMath.Gather(x, indices).ToArray()));
        var destination = new Vector<T>(indices.Length);
        Assert.Same(destination, XMath.Gather(x, indices, destination));
        Assert.Equal(Bytes(expected), Bytes(destination.ToArray()));
    }

    private static byte[] Bytes<T>(T[] values) where T : unmanaged => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    [Fact]
    public void GatherReadsAndWritesStridedViews()
    {
        double[] storage = [.. Enumerable.Range(0, 30).Select(i => (double)i)];
        // x = storage[1], storage[4], ..., storage[28]（10 要素）
        var x = new ReadOnlyVectorSpan<double>(storage.AsSpan(1), [10], [3]);
        int[] indices = [9, 0, 4, 4, 7];
        double[] target = new double[11];
        target.AsSpan().Fill(-1);
        var destination = new VectorSpan<double>(target, [5], [2]);

        XMath.Gather(x, indices, destination);

        Assert.Equal([28.0, -1, 1, -1, 13, -1, 13, -1, 22, -1, -1], target);
        var matrix = Matrix<double>.Generate(4, 3, (i, j) => 10 * i + j);
        Assert.Equal([21.0, 20, 22, 21], XMath.Gather(matrix.Row(2), [1, 0, 2, 1]).ToArray());
        var broadcast = new ReadOnlyVectorSpan<double>(storage.AsSpan(5), [6], [0]);
        Assert.Equal([5.0, 5, 5], XMath.Gather(broadcast, [5, 0, 3]).ToArray());
    }

    [Fact]
    public void EmptyIndicesReturnEmptyResults()
    {
        Assert.Equal(0, XMath.Gather(new Vector<double>(0), []).Length);
        Assert.Equal(0, XMath.Gather(new Vector<double>([1, 2]), []).Length);
        var destination = new Vector<float>(0);
        Assert.Same(destination, XMath.Gather(new Vector<float>(3), [], destination));
        Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Gather(new Vector<double>(0), [0]));
    }

    [Fact]
    public void OutOfRangeIndicesThrowBeforeAnyWriteOnEveryPath()
    {
        int[] invalid = [-1, int.MinValue, int.MaxValue];
        foreach (int count in Enumerable.Range(1, 40))
        {
            const int length = 5;
            var x = Vector<double>.Generate(length, i => i + 1);
            for (int position = 0; position < count; position++)
            {
                foreach (int bad in invalid.Append(length))
                {
                    int[] indices = [.. Enumerable.Range(0, count).Select(i => i % length)];
                    indices[position] = bad;
                    var destination = new Vector<double>(count);
                    destination.AsSpan().Fill(double.NaN);
                    var exception = Assert.Throws<ArgumentOutOfRangeException>(() => XMath.Gather(x, indices, destination));
                    Assert.Equal("indices", exception.ParamName);
                    Assert.All(destination.ToArray(), v => Assert.True(double.IsNaN(v)));
                }
            }
        }
    }

    [Fact]
    public void DestinationLengthMustMatchTheIndices()
    {
        var x = new Vector<double>([1, 2, 3]);
        var exception = Assert.Throws<ArgumentException>(() => XMath.Gather(x, [0, 1], new Vector<double>(3)));
        Assert.Equal("destination", exception.ParamName);
        Assert.Throws<ArgumentException>(() => XMath.Gather(x, [], new Vector<double>(1)));
    }

    [Fact]
    public void DestinationMustNotOverlapTheSource()
    {
        double[] storage = [0, 1, 2, 3, 4, 5, 6, 7];
        double[] before = (double[])storage.Clone();
        // 完全一致（添字が恒等写像でも不可）、部分的な重なり、ストライドの交差
        AssertOverlapRejected(() => XMath.Gather(new ReadOnlyVectorSpan<double>(storage), [0, 1, 2, 3, 4, 5, 6, 7], new VectorSpan<double>(storage)));
        AssertOverlapRejected(() => XMath.Gather(new ReadOnlyVectorSpan<double>(storage.AsSpan(0, 4)), [3, 2], new VectorSpan<double>(storage.AsSpan(3, 2))));
        AssertOverlapRejected(() => XMath.Gather(
            new ReadOnlyVectorSpan<double>(storage, [4], [2]), [0, 1, 2], new VectorSpan<double>(storage.AsSpan(2), [3], [2])));
        Assert.Equal(before, storage);

        // 同じ配列でも要素を共有しなければよい（偶数番目から読み、奇数番目へ書き込む）
        XMath.Gather(new ReadOnlyVectorSpan<double>(storage, [4], [2]), [3, 0, 1], new VectorSpan<double>(storage.AsSpan(1), [3], [2]));
        Assert.Equal([0.0, 6, 2, 0, 4, 2, 6, 7], storage);
    }

    [Fact]
    public void DestinationMustNotOverlapTheIndices()
    {
        int[] storage = [2, 0, 1, 2, 9, 9, 9];
        var x = new Vector<int>([10, 11, 12]);
        AssertOverlapRejected(() => XMath.Gather(x, storage.AsSpan(0, 3), new VectorSpan<int>(storage.AsSpan(0, 3))));
        AssertOverlapRejected(() => XMath.Gather(x, storage.AsSpan(0, 3), new VectorSpan<int>(storage.AsSpan(2, 3))));
        Assert.Equal([2, 0, 1, 2, 9, 9, 9], storage);

        // 異なる型でもバイトが重なれば拒否する
        AssertOverlapRejected(() => GatherIntoTheIndexBytes([1, 2]));

        // 読み取り専用の入力どうし（値と添字）は重なってよい
        int[] target = new int[4];
        XMath.Gather(new ReadOnlyVectorSpan<int>(storage.AsSpan(0, 4)), storage.AsSpan(0, 4), target);
        Assert.Equal([1, 2, 0, 1], target);
    }

    private static void GatherIntoTheIndexBytes(double[] values)
    {
        var indices = MemoryMarshal.Cast<double, int>(values.AsSpan())[..2];
        indices[0] = 1;
        indices[1] = 0;
        XMath.Gather(new Vector<double>([5, 6]), indices, new VectorSpan<double>(values));
    }

    /// <summary>出力先の要素より小さい添字は、ストライド付きの出力先の要素の間に置けること（要素のバイト範囲で判定する）</summary>
    [Fact]
    public void IndicesMayLieBetweenStridedDestinationElements()
    {
        CheckIndicesBetweenDestinationElements<double>();
        CheckIndicesBetweenDestinationElements<long>();
        CheckIndicesBetweenDestinationElements<Complex>();
    }

    private static void CheckIndicesBetweenDestinationElements<T>() where T : unmanaged, System.Numerics.INumberBase<T>
    {
        var storage = new T[3];
        GatherWithIndicesAt(storage, 1);
        Assert.Equal([T.CreateChecked(6), default, T.CreateChecked(5)], [storage[0], default, storage[2]]);
        Assert.Equal([1, 0], MemoryMarshal.Cast<T, int>(storage.AsSpan(1, 1))[..2].ToArray());

        // 出力先の要素に重なる位置の添字は拒否する
        AssertOverlapRejected(() => GatherWithIndicesAt(new T[3], 0));
        AssertOverlapRejected(() => GatherWithIndicesAt(new T[3], 2));
    }

    // storage[element] のバイトに添字 [1, 0] を置き、storage[0] と storage[2] を出力先にして [5, 6] から集める
    private static void GatherWithIndicesAt<T>(T[] storage, int element) where T : unmanaged, System.Numerics.INumberBase<T>
    {
        var indices = MemoryMarshal.Cast<T, int>(storage.AsSpan(element, 1))[..2];
        indices[0] = 1;
        indices[1] = 0;
        XMath.Gather(new Vector<T>([T.CreateChecked(5), T.CreateChecked(6)]), indices, new VectorSpan<T>(storage, [2], [2]));
    }

    /// <summary>
    /// 出力先の要素（storage[0] と storage[3]、バイト [0, 8) と [24, 32)）の間に未整列の添字（8 バイト）を置く。
    /// 隙間に収まる位置は受け付け、どちらかの要素と 1 バイトでも重なる位置は拒否すること。
    /// </summary>
    [Theory]
    [InlineData(8, true)]
    [InlineData(9, true)]
    [InlineData(13, true)]
    [InlineData(16, true)]
    [InlineData(1, false)]
    [InlineData(7, false)]
    [InlineData(17, false)]
    [InlineData(23, false)]
    public void UnalignedIndicesAreCheckedByTheBytesTheyOccupy(int byteOffset, bool accepted)
    {
        var storage = new double[4];
        if (!accepted)
        {
            AssertOverlapRejected(() => GatherWithIndicesAtByte(storage, byteOffset));
            return;
        }

        GatherWithIndicesAtByte(storage, byteOffset);
        Assert.Equal(6.0, storage[0]);
        Assert.Equal(5.0, storage[3]);
        Assert.Equal([1, 0], MemoryMarshal.Cast<byte, int>(MemoryMarshal.AsBytes(storage.AsSpan()).Slice(byteOffset, 8)).ToArray());
    }

    private static void GatherWithIndicesAtByte(double[] storage, int byteOffset)
    {
        var indices = MemoryMarshal.Cast<byte, int>(MemoryMarshal.AsBytes(storage.AsSpan()).Slice(byteOffset, 8));
        indices[0] = 1;
        indices[1] = 0;
        XMath.Gather(new Vector<double>([5, 6]), indices, new VectorSpan<double>(storage, [2], [3]));
    }

    // 長さの不一致ではなく重なりの検査で拒否されたことを確かめる
    private static void AssertOverlapRejected(Action gather)
    {
        var exception = Assert.Throws<ArgumentException>(gather);
        Assert.Equal("destination", exception.ParamName);
        Assert.Contains("overlap", exception.Message);
    }

    [Fact]
    public void InferenceOverloadsAcceptContainersAndWritableViews()
    {
        var x = new Vector<double>([1, 2, 3]);
        Matrix<double> matrix = Matrix<double>.Generate(3, 2, (i, j) => i + 10 * j);
        Vector<double> result = XMath.Gather(x, new[] { 2, 2, 0 });
        Assert.Equal([3.0, 3, 1], result.ToArray());
        VectorSpan<double> column = matrix.Column(1);
        Assert.Equal([12.0, 10], XMath.Gather(column, [2, 0]).ToArray());
        var destination = new Vector<double>(2);
        Assert.Same(destination, XMath.Gather(x, [1, 0], destination));
        Assert.Same(destination, XMath.Gather(matrix.Column(0), [1, 2], destination));
        Assert.Equal([1.0, 2], destination.ToArray());
    }

    [Fact]
    public void GatherWithDestinationDoesNotAllocate()
    {
        var x = Vector<double>.Generate(257, i => i);
        int[] indices = RandomIndices(new Random(3), 1000, 257);
        var destination = new Vector<double>(indices.Length);
        for (int i = 0; i < 64; i++)
        {
            XMath.Gather(x, indices, destination);
        }

        long minimum = long.MaxValue;
        for (int round = 0; round < 5; round++)
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 64; i++)
            {
                XMath.Gather(x, indices, destination);
            }

            minimum = Math.Min(minimum, GC.GetAllocatedBytesForCurrentThread() - before);
        }

        Assert.Equal(0L, minimum);
    }
}
