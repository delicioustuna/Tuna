using System.Numerics;
using System.Runtime.CompilerServices;
using Tuna.RandomSource;

namespace Tuna.NeuralNetwork;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;
using Lanes = System.Numerics.Vector;

// 列優先の通し番号 k の要素に、ストリーム (Seed, StreamId) の第 k 語 u（ブロック k / 4 の語 k % 4）を割り当て、u·2⁻³² < p なら落とす。
// 整数 u について u < p·2³² ⇔ u > ⌈p·2³²⌉ − 1 なので、残すのは u が Threshold = ⌈p·2³²⌉ − 1 より大きい要素
internal readonly record struct DropoutMask(ulong Seed, ulong StreamId, uint Threshold, double Scale, bool IsIdentity)
{
    internal static DropoutMask Create(double dropProbability, ulong seed, ulong streamId)
    {
        if (!(dropProbability >= 0 && dropProbability < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(dropProbability), dropProbability, "The drop probability must be at least 0 and less than 1.");
        }

        if (dropProbability == 0)
        {
            return new(seed, streamId, 0, 1, IsIdentity: true);
        }

        // p·2³² は 2 のべき乗倍なので丸めなしで求まり、0 < p < 1 から ⌈p·2³²⌉ − 1 は 0 以上 2³² − 1 以下になる
        return new(seed, streamId, (uint)(Math.Ceiling(dropProbability * 4294967296.0) - 1), 1 / (1 - dropProbability), IsIdentity: false);
    }
}

// 語は要素の通し番号だけで決まり、落とす要素は 0、残す要素は x·scale（逆伝播は dx + dy·scale）をレーンごとに独立に求めるため、
// ビューのストライド、並列の分割、SIMD の幅によらず同じビットになる。
internal static unsafe class DropoutKernels
{
    // 1 回に生成する語数（ブロックの語数 4 と SIMD のレーン数の倍数）。区切りを通し番号の倍数に揃え、ブロックを重複して生成しない
    private const int Tile = 1024;

    // 1 要素あたりの演算量の目安（Parallelism.Grain と同じ単位）
    private const double Cost = 24;

    // y = 残す ? x·scale : +0
    internal static void Forward<T>(ReadOnlyTensorSpan<T> x, TensorSpan<T> y, in DropoutMask mask)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        if (mask.IsIdentity)
        {
            x.CopyTo(y);
            return;
        }

        Run(x, y, mask, accumulate: false);
    }

    // dx += 残す ? dy·scale : （加えない）
    internal static void Backward<T>(ReadOnlyTensorSpan<T> dy, TensorSpan<T> dx, in DropoutMask mask)
        where T : unmanaged, IFloatingPointIeee754<T> =>
        Run(dy, dx, mask, accumulate: true);

    internal static void RequireShape<T>(ReadOnlyTensorSpan<T> x, TensorSpan<T> destination) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var d = destination.AsReadOnly();
        if (d.Rows != x.Rows || d.Columns != x.Columns || d.MatrixCount != x.MatrixCount)
        {
            throw new ArgumentException(
                $"The destination must be [{x.Rows}, {x.Columns}, {x.MatrixCount}] but is [{d.Rows}, {d.Columns}, {d.MatrixCount}].",
                nameof(destination));
        }
    }

    // 要素ごとの演算なので、入力と完全に同じ領域（インプレース）は許し、部分的な重なりだけを拒否する
    internal static void RequireAlias<T>(ReadOnlyTensorSpan<T> x, TensorSpan<T> destination) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var d = destination.AsReadOnly();
        if (StridedBatchLayout.Overlaps(in x.Reference, x.Rows, x.Columns, x.MatrixCount, x.RowStride, x.ColumnStride, x.MatrixStride,
                in d.Reference, d.Rows, d.Columns, d.MatrixCount, d.RowStride, d.ColumnStride, d.MatrixStride, out bool exact) && !exact)
        {
            throw new ArgumentException("The destination partially overlaps the input. Only an exact alias is allowed.", nameof(destination));
        }
    }

    internal static ReadOnlyTensorSpan<T> AsTensor<T>(ReadOnlyVectorSpan<T> x) where T : unmanaged, IFloatingPointIeee754<T> =>
        new(in x.Reference, x.Length, 1, 1, x.Stride, 0, 0);

    internal static TensorSpan<T> AsTensor<T>(VectorSpan<T> x) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var view = x.AsReadOnly();
        return new(ref Unsafe.AsRef(in view.Reference), view.Length, 1, 1, view.Stride, 0, 0);
    }

    internal static ReadOnlyTensorSpan<T> AsTensor<T>(ReadOnlyMatrixSpan<T> x) where T : unmanaged, IFloatingPointIeee754<T> =>
        new(in x.Reference, x.Rows, x.Columns, 1, x.RowStride, x.ColumnStride, 0);

    internal static TensorSpan<T> AsTensor<T>(MatrixSpan<T> x) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var view = x.AsReadOnly();
        return new(ref Dense.Ref(x), view.Rows, view.Columns, 1, view.RowStride, view.ColumnStride, 0);
    }

    private static void Run<T>(ReadOnlyTensorSpan<T> x, TensorSpan<T> y, in DropoutMask mask, bool accumulate)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        long length = (long)x.Rows * x.Columns * x.MatrixCount;
        if (length == 0)
        {
            return;
        }

        var output = y.AsReadOnly();
        var work = new Work<T>
        {
            Rows = x.Rows,
            Columns = x.Columns,
            Length = length,
            XRowStride = x.RowStride,
            XColumnStride = x.ColumnStride,
            XMatrixStride = x.MatrixStride,
            YRowStride = output.RowStride,
            YColumnStride = output.ColumnStride,
            YMatrixStride = output.MatrixStride,
            Seed = mask.Seed,
            StreamId = mask.StreamId,
            Threshold = mask.Threshold,
            Scale = T.CreateChecked(mask.Scale),
            Accumulate = accumulate,
        };

        // 両方が列優先で詰まっていれば 1 本の連続した列として扱う
        if (Packed(x.Rows, x.Columns, x.MatrixCount, x.RowStride, x.ColumnStride, x.MatrixStride) &&
            Packed(output.Rows, output.Columns, output.MatrixCount, output.RowStride, output.ColumnStride, output.MatrixStride) &&
            length <= int.MaxValue)
        {
            work.Rows = (int)length;
            work.Columns = 1;
            work.XRowStride = work.YRowStride = 1;
        }

        int tiles = checked((int)((length + Tile - 1) / Tile));
        int threads = Split.Threads(length * Cost);
        int chunks = Split.Chunks(tiles, threads, 1);
        fixed (T* px = &Unsafe.AsRef(in x.Reference), py = &Unsafe.AsRef(in output.Reference))
        {
            work.X = px;
            work.Y = py;
            Split.For(tiles, chunks, threads, ref work);
        }
    }

    private static bool Packed(int rows, int columns, int count, int rowStride, int columnStride, int matrixStride) =>
        (rows <= 1 || rowStride == 1) && (columns <= 1 || columnStride == rows) && (count <= 1 || matrixStride == (long)rows * columns);

    private struct Work<T> : Split.IRangeWork
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        public T* X;
        public T* Y;
        public int Rows;
        public int Columns;
        public long Length;
        public nint XRowStride;
        public nint XColumnStride;
        public nint XMatrixStride;
        public nint YRowStride;
        public nint YColumnStride;
        public nint YMatrixStride;
        public ulong Seed;
        public ulong StreamId;
        public uint Threshold;
        public T Scale;
        public bool Accumulate;

        public readonly void Invoke(int start, int end)
        {
            uint* words = stackalloc uint[Tile];
            for (int tile = start; tile < end; tile++)
            {
                long first = (long)tile * Tile;
                int count = (int)Math.Min(Tile, Length - first);
                Philox4x32Random.GenerateBlocks(Seed, StreamId, (ulong)first / 4, new Span<uint>(words, (count + 3) & ~3));

                // 通し番号 first の要素の位置 (i, j, m) から、列ごとの区間に分けて処理する
                long column = first / Rows;
                int i = (int)(first - column * Rows);
                int j = (int)(column % Columns);
                long m = column / Columns;
                for (int done = 0; done < count;)
                {
                    int run = Math.Min(Rows - i, count - done);
                    T* x = X + i * XRowStride + j * XColumnStride + (nint)m * XMatrixStride;
                    T* y = Y + i * YRowStride + j * YColumnStride + (nint)m * YMatrixStride;
                    Segment(x, XRowStride, y, YRowStride, words + done, run);
                    done += run;
                    i = 0;
                    if (++j == Columns)
                    {
                        j = 0;
                        m++;
                    }
                }
            }
        }

        private readonly void Segment(T* x, nint xStride, T* y, nint yStride, uint* words, int length)
        {
            int k = 0;
            if (xStride == 1 && yStride == 1 && Lanes.IsHardwareAccelerated)
            {
                k = typeof(T) == typeof(float)
                    ? Single((float*)x, (float*)y, words, length, Threshold, float.CreateTruncating(Scale), Accumulate)
                    : Double((double*)x, (double*)y, words, length, Threshold, double.CreateTruncating(Scale), Accumulate);
            }

            for (; k < length; k++)
            {
                T* target = y + k * yStride;
                if (words[k] > Threshold)
                {
                    T value = x[k * xStride] * Scale;
                    *target = Accumulate ? *target + value : value;
                }
                else if (!Accumulate)
                {
                    *target = T.Zero;
                }
            }
        }
    }

    // 処理した要素数を返し、残りはスカラー経路に任せる
    private static int Single(float* x, float* y, uint* words, int length, uint threshold, float scale, bool accumulate)
    {
        int width = System.Numerics.Vector<float>.Count;
        var limit = new System.Numerics.Vector<uint>(threshold);
        var factor = new System.Numerics.Vector<float>(scale);
        int k = 0;
        for (; k <= length - width; k += width)
        {
            var keep = Lanes.AsVectorSingle(Lanes.GreaterThan(Lanes.Load(words + k), limit));
            var value = Lanes.Load(x + k) * factor;
            if (accumulate)
            {
                var sum = Lanes.Load(y + k);
                Lanes.ConditionalSelect(keep, sum + value, sum).Store(y + k);
            }
            else
            {
                (value & keep).Store(y + k);
            }
        }

        return k;
    }

    // 32 ビットの語の比較結果を符号拡張して 64 ビットのレーンのマスクにする
    private static int Double(double* x, double* y, uint* words, int length, uint threshold, double scale, bool accumulate)
    {
        int width = System.Numerics.Vector<double>.Count;
        var limit = new System.Numerics.Vector<uint>(threshold);
        var factor = new System.Numerics.Vector<double>(scale);
        int k = 0;
        for (; k <= length - 2 * width; k += 2 * width)
        {
            var keep = Lanes.AsVectorInt32(Lanes.GreaterThan(Lanes.Load(words + k), limit));
            Lanes.Widen(keep, out var low, out var high);
            Store(x + k, y + k, Lanes.AsVectorDouble(low), factor, accumulate);
            Store(x + k + width, y + k + width, Lanes.AsVectorDouble(high), factor, accumulate);
        }

        return k;

        static void Store(double* x, double* y, System.Numerics.Vector<double> keep, System.Numerics.Vector<double> factor, bool accumulate)
        {
            var value = Lanes.Load(x) * factor;
            if (accumulate)
            {
                var sum = Lanes.Load(y);
                Lanes.ConditionalSelect(keep, sum + value, sum).Store(y);
            }
            else
            {
                (value & keep).Store(y);
            }
        }
    }
}
