using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Tuna.NeuralNetwork;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;
using Lanes = System.Numerics.Vector;

// 最大値の位置を保存しない場合の型引数
internal struct NoIndex;

// 特徴マップ [Channels, Width, Height] に対するプーリングの窓の配置
internal readonly record struct PoolingGeometry(
    int Channels, int Width, int Height, int OutWidth, int OutHeight,
    int KernelHeight, int KernelWidth, int StrideHeight, int StrideWidth, int DilationHeight, int DilationWidth, Padding2D Padding)
{
    internal static PoolingGeometry Create<T>(int channels, int width, int height, int kernelHeight, int kernelWidth, Padding2D padding,
        int strideHeight, int strideWidth, int dilationHeight, int dilationWidth)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        Guard.RequirePositive(kernelHeight, nameof(kernelHeight));
        Guard.RequirePositive(kernelWidth, nameof(kernelWidth));
        Guard.RequirePositive(strideHeight, nameof(strideHeight));
        Guard.RequirePositive(strideWidth, nameof(strideWidth));
        Guard.RequirePositive(dilationHeight, nameof(dilationHeight));
        Guard.RequirePositive(dilationWidth, nameof(dilationWidth));
        Convolution2D<T>.RequirePadding(padding);
        int outWidth = Convolution2D<T>.OutputLength(width, padding.Left, padding.Right, kernelWidth, strideWidth, dilationWidth);
        int outHeight = Convolution2D<T>.OutputLength(height, padding.Top, padding.Bottom, kernelHeight, strideHeight, dilationHeight);
        var shape = new PoolingGeometry(channels, width, height, outWidth, outHeight,
            kernelHeight, kernelWidth, strideHeight, strideWidth, dilationHeight, dilationWidth, padding);
        if (channels == 0 || outWidth == 0 || outHeight == 0)
        {
            return shape;
        }

        _ = checked(channels * checked(outWidth * outHeight));
        for (int ow = 0; ow < outWidth; ow++)
        {
            shape.Columns(ow, out int first, out int last);
            RequireOverlap(first, last);
        }

        for (int oh = 0; oh < outHeight; oh++)
        {
            shape.Rows(oh, out int first, out int last);
            RequireOverlap(first, last);
        }

        return shape;
    }

    // 空間全体を 1 つの窓とする配置
    internal static PoolingGeometry Global(int channels, int width, int height)
    {
        if (width == 0 || height == 0)
        {
            throw new ArgumentException("Global pooling needs a feature map with at least one spatial position.", "x");
        }

        return new(channels, width, height, 1, 1, height, width, 1, 1, 1, 1, default);
    }

    internal int Positions => OutWidth * OutHeight;

    // 窓内で入力に重なる要素の数の上限から、最大値の位置（窓内の通し番号）を保存する整数のバイト数を決める
    internal int IndexSize
    {
        get
        {
            long rows = Math.Min(KernelHeight, ((long)Height + DilationHeight - 1) / DilationHeight);
            long columns = Math.Min(KernelWidth, ((long)Width + DilationWidth - 1) / DilationWidth);
            long count = rows * columns;
            return count <= 1 << 8 ? sizeof(byte) : count <= 1 << 16 ? sizeof(ushort) : sizeof(int);
        }
    }

    // 出力の高さ方向の位置 oh の窓のうち、入力に重なるカーネル行の範囲 [first, last]
    internal void Rows(int oh, out int first, out int last) =>
        Window(oh, StrideHeight, Padding.Top, KernelHeight, DilationHeight, Height, out first, out last);

    // 出力の幅方向の位置 ow の窓のうち、入力に重なるカーネル列の範囲 [first, last]
    internal void Columns(int ow, out int first, out int last) =>
        Window(ow, StrideWidth, Padding.Left, KernelWidth, DilationWidth, Width, out first, out last);

    // 入力の行 [h0, h1) に重なりうる出力の行の範囲 [first, last]
    internal void OutputRows(int h0, int h1, out int first, out int last)
    {
        long low = (long)h0 + Padding.Top - (long)(KernelHeight - 1) * DilationHeight;
        long high = (long)h1 - 1 + Padding.Top;
        first = low <= 0 ? 0 : (int)Math.Min(OutHeight, (low + StrideHeight - 1) / StrideHeight);
        last = high < 0 ? -1 : (int)Math.Min(OutHeight - 1, high / StrideHeight);
    }

    // 窓の先頭の入力座標 start = o·stride − before から、0 ≤ start + k·dilation < length を満たす k の範囲を求める（空なら first > last）
    private static void Window(int o, int stride, int before, int kernel, int dilation, int length, out int first, out int last)
    {
        long start = (long)o * stride - before;
        first = start >= 0 ? 0 : (int)Math.Min(kernel, (-start + dilation - 1) / dilation);
        long room = length - 1 - start;
        last = room < 0 ? -1 : (int)Math.Min(kernel - 1, room / dilation);
    }

    private static void RequireOverlap(int first, int last)
    {
        if (first > last)
        {
            throw new ArgumentException("Every pooling window must overlap the input. Reduce the padding or the dilation.", "padding");
        }
    }
}

// 2 次元プーリングの順伝播・逆伝播。チャネル（連続な軸）を SIMD のレーンに割り当てる。
// 最大値の選択と比較による置き換え、窓内の順次加算と除算はレーンごとに独立なので、SIMD の幅やチャネルの分割によらず同じビットになる。
internal static unsafe class PoolingKernels
{
    // 出力位置や入力行の分割が並列数に足りない場合にチャネルを分ける単位
    private const int ChannelTile = 64;

    internal static void Max<T, TIndex>(ReadOnlyTensorSpan<T> x, in PoolingGeometry shape, TensorSpan<T> destination, TIndex* indices)
        where T : unmanaged, IFloatingPointIeee754<T>
        where TIndex : unmanaged =>
        Forward(x, shape, average: false, countIncludePad: false, destination, indices);

    internal static void Average<T>(ReadOnlyTensorSpan<T> x, in PoolingGeometry shape, bool countIncludePad, TensorSpan<T> destination)
        where T : unmanaged, IFloatingPointIeee754<T> =>
        Forward<T, NoIndex>(x, shape, average: true, countIncludePad, destination, null);

    // dx（[Channels, Width·Height]）に最大値の位置へ dy を加える
    internal static void MaxBackward<T, TIndex>(ReadOnlyMatrixSpan<T> dy, in PoolingGeometry shape, TIndex* indices, MatrixSpan<T> dx)
        where T : unmanaged, IFloatingPointIeee754<T>
        where TIndex : unmanaged =>
        Backward(dy, shape, average: false, countIncludePad: false, indices, dx);

    // dx（[Channels, Width·Height]）に窓内の各入力へ dy / 要素数 を加える
    internal static void AverageBackward<T>(ReadOnlyMatrixSpan<T> dy, in PoolingGeometry shape, bool countIncludePad, MatrixSpan<T> dx)
        where T : unmanaged, IFloatingPointIeee754<T> =>
        Backward<T, NoIndex>(dy, shape, average: true, countIncludePad, null, dx);

    private static void Forward<T, TIndex>(ReadOnlyTensorSpan<T> x, in PoolingGeometry shape, bool average, bool countIncludePad,
        TensorSpan<T> destination, TIndex* indices)
        where T : unmanaged, IFloatingPointIeee754<T>
        where TIndex : unmanaged
    {
        if (destination.IsEmpty)
        {
            return;
        }

        int channels = shape.Channels, positions = shape.Positions;
        T[]? packedInput = null, packedOutput = null;
        try
        {
            var input = x;
            if (channels > 1 && x.RowStride != 1)
            {
                int length = checked(channels * shape.Width * shape.Height);
                packedInput = ArrayPool<T>.Shared.Rent(length);
                var buffer = new TensorSpan<T>(packedInput.AsSpan(0, length), channels, shape.Width, shape.Height);
                x.CopyTo(buffer);
                input = buffer.AsReadOnly();
            }

            var target = destination;
            if (channels > 1 && destination.AsReadOnly().RowStride != 1)
            {
                int length = channels * positions;
                packedOutput = ArrayPool<T>.Shared.Rent(length);
                target = new TensorSpan<T>(packedOutput.AsSpan(0, length), channels, shape.OutWidth, shape.OutHeight);
            }

            var y = target.AsReadOnly();
            double window = average ? (double)shape.KernelHeight * shape.KernelWidth : 2.0 * shape.KernelHeight * shape.KernelWidth;
            int threads = Split.Threads((double)channels * positions * window);
            int tiles = Tiles(positions, channels, threads, out int tileWidth);
            int units = positions * tiles;
            fixed (T* px = &Unsafe.AsRef(in input.Reference), py = &Unsafe.AsRef(in y.Reference))
            {
                var work = new ForwardWork<T, TIndex>
                {
                    X = px,
                    Y = py,
                    Indices = indices,
                    Shape = shape,
                    XColumnStride = input.ColumnStride,
                    XMatrixStride = input.MatrixStride,
                    YColumnStride = y.ColumnStride,
                    YMatrixStride = y.MatrixStride,
                    Tiles = tiles,
                    TileWidth = tileWidth,
                    Average = average,
                    CountIncludePad = countIncludePad,
                };
                Split.For(units, threads <= 1 ? 1 : Math.Min(units, 2 * threads), threads, ref work);
            }

            if (packedOutput is not null)
            {
                target.CopyTo(destination);
            }
        }
        finally
        {
            Dense.Return(packedInput);
            Dense.Return(packedOutput);
        }
    }

    // 入力の行をブロックに分けて各ブロックが自分の行への寄与だけを加える。
    // どの入力要素にも出力位置の順（高さ、幅の順）に加えるため、分割の仕方や並列数によらず同じビットになる。
    private static void Backward<T, TIndex>(ReadOnlyMatrixSpan<T> dy, in PoolingGeometry shape, bool average, bool countIncludePad,
        TIndex* indices, MatrixSpan<T> dx)
        where T : unmanaged, IFloatingPointIeee754<T>
        where TIndex : unmanaged
    {
        if (shape.Channels == 0 || shape.OutWidth == 0 || shape.OutHeight == 0)
        {
            return;
        }

        int channels = shape.Channels, positions = shape.Positions;

        T[]? packedGradient = null, packedTarget = null;
        try
        {
            var g = Dense.Columns(dy, ref packedGradient);
            var target = dx;
            bool direct = channels <= 1 || dx.AsReadOnly().RowStride == 1;
            if (!direct)
            {
                int length = channels * shape.Width * shape.Height;
                packedTarget = ArrayPool<T>.Shared.Rent(length);
                packedTarget.AsSpan(0, length).Clear();
                target = new MatrixSpan<T>(packedTarget.AsSpan(0, length), channels, shape.Width * shape.Height);
            }

            double work = average ? (double)channels * positions * shape.KernelHeight * shape.KernelWidth : 4.0 * channels * positions;
            int threads = Split.Threads(work);
            int blocks = threads <= 1 ? 1 : Math.Min(shape.Height, 2 * threads);
            int tiles = Tiles(blocks, channels, threads, out int tileWidth);
            int units = blocks * tiles;
            fixed (T* pg = &Dense.Ref(g), pdx = &Dense.Ref(target))
            {
                var job = new BackwardWork<T, TIndex>
                {
                    Dy = pg,
                    Dx = pdx,
                    Indices = indices,
                    Shape = shape,
                    DyStride = g.ColumnStride,
                    DxStride = target.AsReadOnly().ColumnStride,
                    Blocks = blocks,
                    Tiles = tiles,
                    TileWidth = tileWidth,
                    Average = average,
                    CountIncludePad = countIncludePad,
                };
                Split.For(units, units, threads, ref job);
            }

            if (!direct)
            {
                XMath.Add(dx, target, dx);
            }
        }
        finally
        {
            Dense.Return(packedGradient);
            Dense.Return(packedTarget);
        }
    }

    // count 個の作業単位では並列数に足りない場合、チャネルを SIMD 幅の倍数のタイルに分ける
    private static int Tiles(int count, int channels, int threads, out int width)
    {
        width = channels;
        if (threads <= 1 || count >= 2 * threads || channels <= ChannelTile)
        {
            return 1;
        }

        int tiles = Math.Min((2 * threads + count - 1) / count, (channels + ChannelTile - 1) / ChannelTile);
        width = (channels + tiles - 1) / tiles;
        width = (width + 15) & ~15;
        return (channels + width - 1) / width;
    }

    private struct ForwardWork<T, TIndex> : Split.IRangeWork
        where T : unmanaged, IFloatingPointIeee754<T>
        where TIndex : unmanaged
    {
        internal T* X, Y;
        internal TIndex* Indices;
        internal PoolingGeometry Shape;
        internal nint XColumnStride, XMatrixStride, YColumnStride, YMatrixStride;
        internal int Tiles, TileWidth;
        internal bool Average, CountIncludePad;

        public readonly void Invoke(int start, int end)
        {
            var s = Shape;
            for (int unit = start; unit < end; unit++)
            {
                int p = unit / Tiles, c0 = (unit - p * Tiles) * TileWidth;
                int c1 = Math.Min(s.Channels, c0 + TileWidth);
                int oh = p / s.OutWidth, ow = p - oh * s.OutWidth;
                s.Rows(oh, out int i0, out int i1);
                s.Columns(ow, out int j0, out int j1);
                nint ih = (nint)oh * s.StrideHeight - s.Padding.Top + (nint)i0 * s.DilationHeight;
                nint iw = (nint)ow * s.StrideWidth - s.Padding.Left + (nint)j0 * s.DilationWidth;
                T* first = X + ih * XMatrixStride + iw * XColumnStride;
                nint rowStep = s.DilationHeight * XMatrixStride, columnStep = s.DilationWidth * XColumnStride;
                T* y = Y + ow * YColumnStride + oh * YMatrixStride;
                int rows = i1 - i0 + 1, columns = j1 - j0 + 1;
                if (Average)
                {
                    long count = CountIncludePad ? (long)s.KernelHeight * s.KernelWidth : (long)rows * columns;
                    AveragePosition(first, rowStep, columnStep, rows, columns, T.CreateTruncating(count), c0, c1, y);
                }
                else
                {
                    MaxPosition(first, rowStep, columnStep, rows, columns, c0, c1, y,
                        Indices == null ? null : Indices + (nint)p * s.Channels);
                }
            }
        }
    }

    private struct BackwardWork<T, TIndex> : Split.IRangeWork
        where T : unmanaged, IFloatingPointIeee754<T>
        where TIndex : unmanaged
    {
        internal T* Dy, Dx;
        internal TIndex* Indices;
        internal PoolingGeometry Shape;
        internal nint DyStride, DxStride;
        internal int Blocks, Tiles, TileWidth;
        internal bool Average, CountIncludePad;

        public readonly void Invoke(int start, int end)
        {
            var s = Shape;
            for (int unit = start; unit < end; unit++)
            {
                int block = unit / Tiles, c0 = (unit - block * Tiles) * TileWidth;
                int c1 = Math.Min(s.Channels, c0 + TileWidth);
                var (h0, h1) = Split.Range(s.Height, Blocks, block);
                if (c0 >= c1 || h0 >= h1)
                {
                    continue;
                }

                s.OutputRows(h0, h1, out int first, out int last);
                for (int oh = first; oh <= last; oh++)
                {
                    s.Rows(oh, out int i0, out int i1);
                    nint top = (nint)oh * s.StrideHeight - s.Padding.Top;
                    for (int ow = 0; ow < s.OutWidth; ow++)
                    {
                        s.Columns(ow, out int j0, out int j1);
                        nint left = (nint)ow * s.StrideWidth - s.Padding.Left;
                        nint p = (nint)oh * s.OutWidth + ow;
                        T* g = Dy + p * DyStride;
                        if (Average)
                        {
                            long count = CountIncludePad ? (long)s.KernelHeight * s.KernelWidth : (long)(i1 - i0 + 1) * (j1 - j0 + 1);
                            AverageScatter(s, g, T.CreateTruncating(count), top, left, i0, i1, j0, j1, h0, h1, c0, c1);
                        }
                        else
                        {
                            MaxScatter(s, g, Indices + p * s.Channels, top, left, i0, j0, j1, h0, h1, c0, c1);
                        }
                    }
                }
            }
        }

        private readonly void MaxScatter(in PoolingGeometry s, T* g, TIndex* index, nint top, nint left,
            int i0, int j0, int j1, int h0, int h1, int c0, int c1)
        {
            int columns = j1 - j0 + 1;
            for (int c = c0; c < c1; c++)
            {
                int i = Math.DivRem(ReadIndex(index + c), columns, out int j);
                nint ih = top + (nint)(i0 + i) * s.DilationHeight;
                if (ih < h0 || ih >= h1)
                {
                    continue;
                }

                nint iw = left + (nint)(j0 + j) * s.DilationWidth;
                Dx[(iw + ih * s.Width) * DxStride + c] += g[c];
            }
        }

        private readonly void AverageScatter(in PoolingGeometry s, T* g, T divisor, nint top, nint left,
            int i0, int i1, int j0, int j1, int h0, int h1, int c0, int c1)
        {
            int c = c0;
            if (Lanes.IsHardwareAccelerated)
            {
                int lanes = System.Numerics.Vector<T>.Count;
                var d = new System.Numerics.Vector<T>(divisor);
                for (; c <= c1 - lanes; c += lanes)
                {
                    var share = Load(g + c) / d;
                    for (int i = i0; i <= i1; i++)
                    {
                        nint ih = top + (nint)i * s.DilationHeight;
                        if (ih < h0 || ih >= h1)
                        {
                            continue;
                        }

                        for (int j = j0; j <= j1; j++)
                        {
                            T* t = Dx + (left + (nint)j * s.DilationWidth + ih * s.Width) * DxStride + c;
                            Store(Load(t) + share, t);
                        }
                    }
                }
            }

            for (; c < c1; c++)
            {
                T share = g[c] / divisor;
                for (int i = i0; i <= i1; i++)
                {
                    nint ih = top + (nint)i * s.DilationHeight;
                    if (ih < h0 || ih >= h1)
                    {
                        continue;
                    }

                    for (int j = j0; j <= j1; j++)
                    {
                        Dx[(left + (nint)j * s.DilationWidth + ih * s.Width) * DxStride + c] += share;
                    }
                }
            }
        }
    }

    // 窓内の入力要素を走査順（高さが外側、幅が内側）に比べ、最初の最大値とその通し番号を書き込む。
    private static void MaxPosition<T, TIndex>(T* first, nint rowStep, nint columnStep, int rows, int columns,
        int c0, int c1, T* y, TIndex* indices)
        where T : unmanaged, IFloatingPointIeee754<T>
        where TIndex : unmanaged
    {
        bool track = typeof(TIndex) != typeof(NoIndex);
        int c = c0;
        if (Lanes.IsHardwareAccelerated)
        {
            int lanes = System.Numerics.Vector<T>.Count;
            for (; c <= c1 - lanes; c += lanes)
            {
                T* origin = first + c;
                var m = Load(origin);
                var at = System.Numerics.Vector<T>.Zero;
                int k = 0;
                for (int i = 0; i < rows; i++)
                {
                    T* row = origin + i * rowStep;
                    for (int j = i == 0 ? 1 : 0; j < columns; j++)
                    {
                        k++;
                        var v = Load(row + j * columnStep);
                        var update = Replaces(v, m);
                        m = Lanes.ConditionalSelect(update, v, m);
                        if (track)
                        {
                            at = Lanes.ConditionalSelect(update, Ordinal<T>(k), at);
                        }
                    }
                }

                Store(m, y + c);
                if (track)
                {
                    for (int lane = 0; lane < lanes; lane++)
                    {
                        WriteIndex(indices + c + lane, OrdinalAt(at, lane));
                    }
                }
            }
        }

        for (; c < c1; c++)
        {
            T* origin = first + c;
            T m = *origin;
            int at = 0, k = 0;
            for (int i = 0; i < rows; i++)
            {
                T* row = origin + i * rowStep;
                for (int j = i == 0 ? 1 : 0; j < columns; j++)
                {
                    k++;
                    T v = row[j * columnStep];
                    if (Replaces(v, m))
                    {
                        m = v;
                        at = k;
                    }
                }
            }

            y[c] = m;
            if (track)
            {
                WriteIndex(indices + c, at);
            }
        }
    }

    // 窓内の入力要素を走査順に加え、divisor で割る。有限でない平均が出たら AverageWithRescaling で求め直す
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AveragePosition<T>(T* first, nint rowStep, nint columnStep, int rows, int columns, T divisor,
        int c0, int c1, T* y)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        int c = c0;
        int lanes = System.Numerics.Vector<T>.Count;
        if (Lanes.IsHardwareAccelerated && c1 - c0 >= lanes)
        {
            var d = new System.Numerics.Vector<T>(divisor);
            // 平均がすべて有限なら mean - mean の和は 0 のままで、∞・NaN が 1 つでもあれば NaN になる
            var checks = System.Numerics.Vector<T>.Zero;
            for (; c <= c1 - lanes; c += lanes)
            {
                var mean = WindowSum<T>(first + c, rowStep, columnStep, rows, columns) / d;
                checks += mean - mean;
                Store(mean, y + c);
            }

            if (!Lanes.EqualsAll(checks, System.Numerics.Vector<T>.Zero))
            {
                AverageWithRescaling(first, rowStep, columnStep, rows, columns, divisor, c0, c1, y);
                return;
            }
        }

        for (; c < c1; c++)
        {
            T mean = ScalarWindowSum<T>(first + c, rowStep, columnStep, rows, columns) / divisor;
            if (!T.IsFinite(mean))
            {
                AverageWithRescaling(first, rowStep, columnStep, rows, columns, divisor, c, c1, y);
                return;
            }

            y[c] = mean;
        }
    }

    // 途中の和だけがオーバーフローした場合は XMath.Mean と同じく要素を 2^-k 倍（2^k ≥ 2n）して足し直すので、
    // 有限な入力の平均は表現できる限り有限になる。縮尺を戻した和が有限なら割る前に戻し、
    // 縮尺したままの商が非正規化数の範囲で丸められるのを避ける。入力に ∞・NaN があれば足し直しても同じ ∞・NaN になる。
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void AverageWithRescaling<T>(T* first, nint rowStep, nint columnStep, int rows, int columns, T divisor,
        int c0, int c1, T* y)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        int k = 65 - BitOperations.LeadingZeroCount((ulong)rows * (ulong)columns);
        T down = T.CreateTruncating(Math.ScaleB(1.0, -k)), up = T.CreateTruncating(Math.ScaleB(1.0, k));
        for (int c = c0; c < c1; c++)
        {
            T mean = ScalarWindowSum<T>(first + c, rowStep, columnStep, rows, columns) / divisor;
            if (!T.IsFinite(mean))
            {
                T sum = ScalarWindowSum(first + c, rowStep, columnStep, rows, columns, down);
                T restored = sum * up;
                mean = T.IsFinite(restored) ? restored / divisor : sum / divisor * up;
            }

            y[c] = mean;
        }
    }

    // 窓内の要素を走査順に加える
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static System.Numerics.Vector<T> WindowSum<T>(T* origin, nint rowStep, nint columnStep, int rows, int columns)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        var sum = Load(origin);
        for (int i = 0; i < rows; i++)
        {
            T* row = origin + i * rowStep;
            for (int j = i == 0 ? 1 : 0; j < columns; j++)
            {
                sum += Load(row + j * columnStep);
            }
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T ScalarWindowSum<T>(T* origin, nint rowStep, nint columnStep, int rows, int columns)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        T sum = *origin;
        for (int i = 0; i < rows; i++)
        {
            T* row = origin + i * rowStep;
            for (int j = i == 0 ? 1 : 0; j < columns; j++)
            {
                sum += row[j * columnStep];
            }
        }

        return sum;
    }

    // 窓内の要素を scale 倍して走査順に加える
    private static T ScalarWindowSum<T>(T* origin, nint rowStep, nint columnStep, int rows, int columns, T scale)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        T sum = *origin * scale;
        for (int i = 0; i < rows; i++)
        {
            T* row = origin + i * rowStep;
            for (int j = i == 0 ? 1 : 0; j < columns; j++)
            {
                sum += row[j * columnStep] * scale;
            }
        }

        return sum;
    }

    // v が現在の最大値 m を置き換えるかどうか（XMath.IndexOfMax と同じ順序）。
    // m が NaN なら置き換えず、v が NaN、v > m、または v = +0 かつ m = −0 なら置き換える。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool Replaces<T>(T v, T m) where T : IFloatingPointIeee754<T> =>
        !T.IsNaN(m) && (!(v <= m) || (v == m && T.IsNegative(m) && !T.IsNegative(v)));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static System.Numerics.Vector<T> Replaces<T>(System.Numerics.Vector<T> v, System.Numerics.Vector<T> m)
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        var larger = Lanes.AndNot(Lanes.Equals(m, m), Lanes.LessThanOrEqual(v, m));
        System.Numerics.Vector<T> signs;
        if (typeof(T) == typeof(float))
        {
            var bits = Lanes.AsVectorInt32(m) & ~Lanes.AsVectorInt32(v);
            signs = Lanes.As<int, T>(Lanes.LessThan(bits, System.Numerics.Vector<int>.Zero));
        }
        else
        {
            var bits = Lanes.AsVectorInt64(m) & ~Lanes.AsVectorInt64(v);
            signs = Lanes.As<long, T>(Lanes.LessThan(bits, System.Numerics.Vector<long>.Zero));
        }

        return larger | (Lanes.Equals(v, m) & signs);
    }

    // 通し番号 k をレーンと同じ幅の整数として格納したベクトル
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static System.Numerics.Vector<T> Ordinal<T>(int k) where T : unmanaged =>
        typeof(T) == typeof(float)
            ? Lanes.As<int, T>(new System.Numerics.Vector<int>(k))
            : Lanes.As<long, T>(new System.Numerics.Vector<long>(k));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int OrdinalAt<T>(System.Numerics.Vector<T> ordinals, int lane) where T : unmanaged =>
        typeof(T) == typeof(float) ? Lanes.As<T, int>(ordinals)[lane] : (int)Lanes.As<T, long>(ordinals)[lane];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WriteIndex<TIndex>(TIndex* p, int k) where TIndex : unmanaged
    {
        if (typeof(TIndex) == typeof(byte))
        {
            *(byte*)p = (byte)k;
        }
        else if (typeof(TIndex) == typeof(ushort))
        {
            *(ushort*)p = (ushort)k;
        }
        else if (typeof(TIndex) == typeof(int))
        {
            *(int*)p = k;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ReadIndex<TIndex>(TIndex* p) where TIndex : unmanaged =>
        typeof(TIndex) == typeof(byte) ? *(byte*)p : typeof(TIndex) == typeof(ushort) ? *(ushort*)p : *(int*)p;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static System.Numerics.Vector<T> Load<T>(T* p) where T : unmanaged => Unsafe.ReadUnaligned<System.Numerics.Vector<T>>(p);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store<T>(System.Numerics.Vector<T> v, T* p) where T : unmanaged => Unsafe.WriteUnaligned(p, v);
}
