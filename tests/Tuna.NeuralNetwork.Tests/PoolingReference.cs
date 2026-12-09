using System.Numerics;

namespace Tuna.NeuralNetwork.Tests;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;

/// <summary>2 次元プーリングの窓の配置（配列は列優先 [チャネル, 幅, 高さ]）</summary>
internal readonly record struct PoolCase(int Channels, int Width, int Height, int KernelHeight, int KernelWidth,
    int StrideHeight, int StrideWidth, int DilationHeight, int DilationWidth, Padding2D Padding)
{
    public int OutWidth => Length(Width, Padding.Left, Padding.Right, KernelWidth, StrideWidth, DilationWidth);

    public int OutHeight => Length(Height, Padding.Top, Padding.Bottom, KernelHeight, StrideHeight, DilationHeight);

    public nint[] OutputLengths => [Channels, OutWidth, OutHeight];

    /// <summary>出力の各行・各列の窓が入力と重なるか（軸ごとに判定する。出力が空なら検査しない）</summary>
    public bool EveryWindowOverlaps
    {
        get
        {
            if (Channels == 0 || OutWidth == 0 || OutHeight == 0)
            {
                return true;
            }

            var s = this;
            bool columns = Enumerable.Range(0, OutWidth).All(ow =>
                Enumerable.Range(0, s.KernelWidth).Select(j => s.InputColumn(ow, j)).Any(w => w >= 0 && w < s.Width));
            bool rows = Enumerable.Range(0, OutHeight).All(oh =>
                Enumerable.Range(0, s.KernelHeight).Select(i => s.InputRow(oh, i)).Any(h => h >= 0 && h < s.Height));
            return columns && rows;
        }
    }

    /// <summary>窓 (ow, oh) のうち入力に重なる位置を走査順（高さが外側、幅が内側）に並べる</summary>
    public List<(int W, int H)> Window(int ow, int oh)
    {
        var positions = new List<(int W, int H)>();
        for (int i = 0; i < KernelHeight; i++)
        {
            int h = InputRow(oh, i);
            if (h < 0 || h >= Height)
            {
                continue;
            }

            for (int j = 0; j < KernelWidth; j++)
            {
                int w = InputColumn(ow, j);
                if (w >= 0 && w < Width)
                {
                    positions.Add((w, h));
                }
            }
        }

        return positions;
    }

    public int Index(int c, int w, int h) => c + Channels * (w + Width * h);

    private int InputRow(int oh, int i) => oh * StrideHeight + i * DilationHeight - Padding.Top;

    private int InputColumn(int ow, int j) => ow * StrideWidth + j * DilationWidth - Padding.Left;

    private static int Length(int length, int before, int after, int kernel, int stride, int dilation)
    {
        int span = length + before + after - dilation * (kernel - 1) - 1;
        return span < 0 ? 0 : span / stride + 1;
    }
}

/// <summary>
/// 定義どおりに書いた 2 次元プーリングの基準。最大値は窓の値を走査順に並べて XMath.IndexOfMax で選び、
/// 平均と逆伝播は要素型 T のまま実装と同じ順（窓内は走査順、勾配は出力位置の順）に加える
/// </summary>
internal static class PoolingReference
{
    public static T[] Max<T>(T[] x, PoolCase s, out int[] argmax) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var y = new T[s.Channels * s.OutWidth * s.OutHeight];
        argmax = new int[y.Length];
        var values = new T[s.KernelHeight * s.KernelWidth];
        for (int oh = 0; oh < s.OutHeight; oh++)
        {
            for (int ow = 0; ow < s.OutWidth; ow++)
            {
                var window = s.Window(ow, oh);
                for (int c = 0; c < s.Channels; c++)
                {
                    for (int k = 0; k < window.Count; k++)
                    {
                        values[k] = x[s.Index(c, window[k].W, window[k].H)];
                    }

                    int best = XMath.IndexOfMax(new ReadOnlyVectorSpan<T>(values.AsSpan(0, window.Count)));
                    int output = c + s.Channels * (ow + s.OutWidth * oh);
                    argmax[output] = s.Index(c, window[best].W, window[best].H);
                    y[output] = x[argmax[output]];
                }
            }
        }

        return y;
    }

    public static T[] Average<T>(T[] x, PoolCase s, bool countIncludePad) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var y = new T[s.Channels * s.OutWidth * s.OutHeight];
        for (int oh = 0; oh < s.OutHeight; oh++)
        {
            for (int ow = 0; ow < s.OutWidth; ow++)
            {
                var window = s.Window(ow, oh);
                T divisor = T.CreateTruncating(countIncludePad ? s.KernelHeight * s.KernelWidth : window.Count);
                for (int c = 0; c < s.Channels; c++)
                {
                    T mean = Sum(c, T.One) / divisor;
                    if (!T.IsFinite(mean))
                    {
                        // 途中の和だけがオーバーフローした場合は、XMath.Mean と同じく要素を 2^-e 倍（2^e ≥ 2n）して足し直し、
                        // 縮尺を戻した和が有限なら割る前に戻す
                        int e = 65 - BitOperations.LeadingZeroCount((ulong)window.Count);
                        T scaled = Sum(c, T.ScaleB(T.One, -e));
                        T restored = T.ScaleB(scaled, e);
                        mean = T.IsFinite(restored) ? restored / divisor : scaled / divisor * T.ScaleB(T.One, e);
                    }

                    y[c + s.Channels * (ow + s.OutWidth * oh)] = mean;
                }

                T Sum(int c, T scale)
                {
                    T sum = T.Zero;
                    for (int k = 0; k < window.Count; k++)
                    {
                        T v = x[s.Index(c, window[k].W, window[k].H)];
                        v = scale == T.One ? v : v * scale;
                        sum = k == 0 ? v : sum + v;
                    }

                    return sum;
                }
            }
        }

        return y;
    }

    public static T[] MaxBackward<T>(T[] dy, int[] argmax, PoolCase s) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var dx = new T[s.Channels * s.Width * s.Height];
        for (int p = 0; p < dy.Length; p++)
        {
            dx[argmax[p]] += dy[p];
        }

        return dx;
    }

    public static T[] AverageBackward<T>(T[] dy, PoolCase s, bool countIncludePad) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var dx = new T[s.Channels * s.Width * s.Height];
        for (int oh = 0; oh < s.OutHeight; oh++)
        {
            for (int ow = 0; ow < s.OutWidth; ow++)
            {
                var window = s.Window(ow, oh);
                T divisor = T.CreateTruncating(countIncludePad ? s.KernelHeight * s.KernelWidth : window.Count);
                for (int c = 0; c < s.Channels; c++)
                {
                    T share = dy[c + s.Channels * (ow + s.OutWidth * oh)] / divisor;
                    foreach (var (w, h) in window)
                    {
                        dx[s.Index(c, w, h)] += share;
                    }
                }
            }
        }

        return dx;
    }

    /// <summary>同じ値・NaN（ペイロードの異なる 2 種類）・符号付きゼロ・無限大を多く含む入力</summary>
    public static T[] SpecialValues<T>(int length, int seed) where T : unmanaged, IFloatingPointIeee754<T>
    {
        T[] candidates =
        [
            T.NegativeZero, T.Zero, T.One, T.One, Nan<T>(1), Nan<T>(2), T.NegativeInfinity, -T.One, T.CreateTruncating(2), T.PositiveInfinity,
        ];
        var random = new Random(seed);
        return Enumerable.Range(0, length).Select(_ => candidates[random.Next(candidates.Length)]).ToArray();
    }

    private static T Nan<T>(int payload) where T : unmanaged =>
        typeof(T) == typeof(float)
            ? (T)(object)BitConverter.Int32BitsToSingle(0x7FC00000 | payload)
            : (T)(object)BitConverter.Int64BitsToDouble(0x7FF8000000000000 | (uint)payload);
}
