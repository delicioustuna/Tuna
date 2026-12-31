using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Tuna.LinearAlgebra;

// float の Pow と Log。double の中間値を float の精度に合わせた次数で評価し、誤差の範囲で丸め先が変わらない場合だけ採用する。
// それ以外は double の Pow・Log に任せるため、SIMD 幅や FMA の有無で中間値が変わっても結果のビット列は変わらない。
internal static partial class DenseElementwise
{
    private const uint SingleMinNormalBits = 0x0080_0000;
    private const uint SinglePositiveNormalRange = 0x7F00_0000; // 正の正規化数は (bits - SingleMinNormalBits) がこれ未満
    private const uint SingleMantissaMask = 0x007F_FFFF;
    private const uint SingleLog2Offset = 0x3F30_0000;          // LogOffset と同じ 11/16 のビット列
    private const double SinglePowLimit = 125 * 128;            // |t| がこれ以下なら 2^(t/128) は float の正規化範囲に収まる
    private const int SinglePowMargin = 1 << 17;                // 丸めの中点の前後で採用しない幅（double の刻み）
    private const int SingleLogMargin = 1 << 11;
    private const ulong WidenedLog2Offset = unchecked(LogOffset - (1UL << 62)); // k + 1024 を負にせず、論理シフトで取り出す
    private const ulong WidenedLog2ShiftBits = (ulong)DoubleShiftBits - (1UL << 17);

    private static double SingleLog2A1 => BitConverter.UInt64BitsToDouble(SingleLog2A1Bits);
    private static double SingleLog2A2 => BitConverter.UInt64BitsToDouble(SingleLog2A2Bits);
    private static double SingleLog2A3 => BitConverter.UInt64BitsToDouble(SingleLog2A3Bits);
    private static double SingleLog2A4 => BitConverter.UInt64BitsToDouble(SingleLog2A4Bits);
    private static double SingleLog2A5 => BitConverter.UInt64BitsToDouble(SingleLog2A5Bits);
    private static double SingleExp2C0 => BitConverter.UInt64BitsToDouble(SingleExp2C0Bits);
    private static double SingleExp2C1 => BitConverter.UInt64BitsToDouble(SingleExp2C1Bits);
    private static double SingleExp2C2 => BitConverter.UInt64BitsToDouble(SingleExp2C2Bits);
    private static double SingleExp2C3 => BitConverter.UInt64BitsToDouble(SingleExp2C3Bits);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float PowSingle(float x, float y)
    {
        uint ix = BitConverter.SingleToUInt32Bits(x);
        // 0 と ±1、2、1/2 はすべて仮数部の下位 23 ビットが 0。一般の指数では個々の比較を省く。
        if ((BitConverter.SingleToUInt32Bits(y) & SingleMantissaMask) == 0 && !float.IsNaN(x))
        {
            if (y == 2)
            {
                return x * x;
            }

            if (y == 1)
            {
                return x;
            }

            if (y == 0)
            {
                return 1;
            }

            if (y == -1)
            {
                return 1 / x;
            }

            if (y == 0.5f && x > 0)
            {
                return MathF.Sqrt(x);
            }
        }

        if (ix - SingleMinNormalBits < SinglePositiveNormalRange)
        {
            double t = y * SingleLog2(ix);
            // y が無限大や NaN の場合もここで除かれる。
            if (Math.Abs(t) <= SinglePowLimit)
            {
                double value = SingleExp2(t);
                if (IsSafelyRounded(value, SinglePowMargin))
                {
                    return (float)value;
                }
            }
        }

        return PowSingleSlow(x, y);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static float PowSingleSlow(float x, float y)
    {
        // 負の底の整数乗は、絶対値のべき乗に符号を付ける。
        if (x < 0 && float.IsFinite(x) && float.IsInteger(y))
        {
            float magnitude = PowSingle(-x, y);
            return float.IsOddInteger(y) ? -magnitude : magnitude;
        }

        return (float)Pow((double)x, (double)y);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float LogSingle(float x)
    {
        uint ix = BitConverter.SingleToUInt32Bits(x);
        if (ix - SingleMinNormalBits < SinglePositiveNormalRange)
        {
            double value = SingleLog2(ix) * ExpLn2HiN;
            if (IsSafelyRounded(value, SingleLogMargin))
            {
                return (float)value;
            }
        }

        return LogSingleSlow(x);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static float LogSingleSlow(float x) => (float)Log((double)x);

    // 正の正規化数 x = 2^k·z のビット列から 128·log2(x) を求める。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SingleLog2(uint ix)
    {
        uint tmp = ix - SingleLog2Offset;
        double z = BitConverter.UInt32BitsToSingle(ix - (tmp & ~SingleMantissaMask));
        // 1 要素 16 バイトの表を、z の区間番号 i から直接求めたバイト位置で引く。
        ref ulong entry = ref Unsafe.AddByteOffset(ref MemoryMarshal.GetReference(SingleLog2TableBits), (nint)((tmp >> 12) & 0x7F0));
        // z と表の値はどちらも 24 ビットなので、r は丸めなしで求まる。
        double r = double.MultiplyAddEstimate(z, BitConverter.UInt64BitsToDouble(entry), -1);
        double head = ((int)tmp >> 16) + BitConverter.UInt64BitsToDouble(Unsafe.Add(ref entry, 1));
        double r2 = r * r;
        double a = double.MultiplyAddEstimate(SingleLog2A1, r, head);
        double b = double.MultiplyAddEstimate(SingleLog2A3, r, SingleLog2A2);
        double c = double.MultiplyAddEstimate(SingleLog2A5, r, SingleLog2A4);
        return double.MultiplyAddEstimate(double.MultiplyAddEstimate(c, r2, b), r2, a);
    }

    // |t| ≤ SinglePowLimit に対して 2^(t/128) を求める。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SingleExp2(double t)
    {
        double shifted = t + ExpShift;
        ulong k = BitConverter.DoubleToUInt64Bits(shifted);
        double r = t - (shifted - ExpShift);
        ulong scale = Unsafe.Add(ref MemoryMarshal.GetReference(SingleExp2TableBits), (int)k & ExpTableMask) + (k << 45);
        double a = double.MultiplyAddEstimate(SingleExp2C1, r, SingleExp2C0);
        double b = double.MultiplyAddEstimate(SingleExp2C3, r, SingleExp2C2);
        return double.MultiplyAddEstimate(b, r * r, a) * BitConverter.UInt64BitsToDouble(scale);
    }

    // float の隣接値は double の 2^29 刻み。下位 29 ビットを上へ詰めると中点が符号付き整数の下端に来るので、
    // 前後 margin 刻みに入るかを比較 1 回で判定できる。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsSafelyRounded(double value, int margin) =>
        unchecked(((int)BitConverter.DoubleToInt64Bits(value) << 3) + (margin << 3)) > int.MinValue + (margin << 4);

    // ---------- SIMD ----------

    // double に拡大変換した float のレーンに対する表引きとビット操作。
    private interface IWidenedLanes<TSelf> : ILanes<TSelf> where TSelf : struct, IWidenedLanes<TSelf>
    {
        static abstract TSelf Load(ref float source);
        static abstract void Store(TSelf value, ref float destination);
        static abstract TSelf Truncate(TSelf x);
        static abstract TSelf MultiplyAdd(TSelf x, TSelf y, TSelf z);
        static abstract TSelf SplitSingleLog2(TSelf x, out TSelf inverse, out TSelf head);
        static abstract TSelf SingleExp2Scale(TSelf shifted);
        static abstract TSelf IsSafelyRounded(TSelf value, int margin);
    }

    private readonly partial struct Lanes128 : IWidenedLanes<Lanes128>
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes128 Load(ref float source) => new(Vector128.WidenLower(Vector64.LoadUnsafe(ref source).ToVector128Unsafe()));
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void Store(Lanes128 value, ref float destination) => Vector128.Narrow(value.Value, value.Value).GetLower().StoreUnsafe(ref destination);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes128 Truncate(Lanes128 x) => new(Vector128.Truncate(x.Value));
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes128 MultiplyAdd(Lanes128 x, Lanes128 y, Lanes128 z) => new(Vector128.MultiplyAddEstimate(x.Value, y.Value, z.Value));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes128 SplitSingleLog2(Lanes128 x, out Lanes128 inverse, out Lanes128 head)
        {
            var tmp = x.Value.AsUInt64() - Vector128.Create(WidenedLog2Offset);
            var position = Vector128.ShiftRightLogical(tmp, 45);
            var index = (position & Vector128.Create(LogTableMask)) << 1;
            inverse = new(Gather(SingleLog2TableBits, index).AsDouble());
            head = new((position + Vector128.Create(WidenedLog2ShiftBits)).AsDouble() - Vector128.Create(ExpShift)
                + Gather(SingleLog2TableBits, index + Vector128<ulong>.One).AsDouble());
            return new(((tmp & Vector128.Create(MinNormalBits - 1)) + Vector128.Create(LogOffset)).AsDouble());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes128 SingleExp2Scale(Lanes128 shifted)
        {
            var k = shifted.Value.AsUInt64();
            return new((Gather(SingleExp2TableBits, k & Vector128.Create((ulong)ExpTableMask)) + (k << 45)).AsDouble());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes128 IsSafelyRounded(Lanes128 value, int margin) =>
            new(Vector128.GreaterThan((value.Value.AsInt64() << 35) + Vector128.Create((long)margin << 35), Vector128.Create(long.MinValue + ((long)margin << 36))).AsDouble());
    }

    private readonly partial struct Lanes256 : IWidenedLanes<Lanes256>
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes256 Load(ref float source) => new(Vector256.WidenLower(Vector128.LoadUnsafe(ref source).ToVector256Unsafe()));
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void Store(Lanes256 value, ref float destination) => Vector256.Narrow(value.Value, value.Value).GetLower().StoreUnsafe(ref destination);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes256 Truncate(Lanes256 x) => new(Vector256.Truncate(x.Value));
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes256 MultiplyAdd(Lanes256 x, Lanes256 y, Lanes256 z) => new(Vector256.MultiplyAddEstimate(x.Value, y.Value, z.Value));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes256 SplitSingleLog2(Lanes256 x, out Lanes256 inverse, out Lanes256 head)
        {
            var tmp = x.Value.AsUInt64() - Vector256.Create(WidenedLog2Offset);
            var position = Vector256.ShiftRightLogical(tmp, 45);
            var index = (position & Vector256.Create(LogTableMask)) << 1;
            inverse = new(Gather(SingleLog2TableBits, index).AsDouble());
            head = new((position + Vector256.Create(WidenedLog2ShiftBits)).AsDouble() - Vector256.Create(ExpShift)
                + Gather(SingleLog2TableBits, index + Vector256<ulong>.One).AsDouble());
            return new(((tmp & Vector256.Create(MinNormalBits - 1)) + Vector256.Create(LogOffset)).AsDouble());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes256 SingleExp2Scale(Lanes256 shifted)
        {
            var k = shifted.Value.AsUInt64();
            return new((Gather(SingleExp2TableBits, k & Vector256.Create((ulong)ExpTableMask)) + (k << 45)).AsDouble());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes256 IsSafelyRounded(Lanes256 value, int margin) =>
            new(Vector256.GreaterThan((value.Value.AsInt64() << 35) + Vector256.Create((long)margin << 35), Vector256.Create(long.MinValue + ((long)margin << 36))).AsDouble());
    }

    private readonly partial struct Lanes512 : IWidenedLanes<Lanes512>
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes512 Load(ref float source) => new(Vector512.WidenLower(Vector256.LoadUnsafe(ref source).ToVector512Unsafe()));
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void Store(Lanes512 value, ref float destination) => Vector512.Narrow(value.Value, value.Value).GetLower().StoreUnsafe(ref destination);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes512 Truncate(Lanes512 x) => new(Vector512.Truncate(x.Value));
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes512 MultiplyAdd(Lanes512 x, Lanes512 y, Lanes512 z) => new(Vector512.MultiplyAddEstimate(x.Value, y.Value, z.Value));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes512 SplitSingleLog2(Lanes512 x, out Lanes512 inverse, out Lanes512 head)
        {
            var tmp = x.Value.AsUInt64() - Vector512.Create(WidenedLog2Offset);
            var position = Vector512.ShiftRightLogical(tmp, 45);
            var index = (position & Vector512.Create(LogTableMask)) << 1;
            inverse = new(Gather(SingleLog2TableBits, index).AsDouble());
            head = new((position + Vector512.Create(WidenedLog2ShiftBits)).AsDouble() - Vector512.Create(ExpShift)
                + Gather(SingleLog2TableBits, index + Vector512<ulong>.One).AsDouble());
            return new(((tmp & Vector512.Create(MinNormalBits - 1)) + Vector512.Create(LogOffset)).AsDouble());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes512 SingleExp2Scale(Lanes512 shifted)
        {
            var k = shifted.Value.AsUInt64();
            return new((Gather(SingleExp2TableBits, k & Vector512.Create((ulong)ExpTableMask)) + (k << 45)).AsDouble());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Lanes512 IsSafelyRounded(Lanes512 value, int margin) =>
            new(Vector512.GreaterThan((value.Value.AsInt64() << 35) + Vector512.Create((long)margin << 35), Vector512.Create(long.MinValue + ((long)margin << 36))).AsDouble());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TLanes SingleLog2<TLanes>(TLanes x) where TLanes : struct, IWidenedLanes<TLanes>
    {
        var z = TLanes.SplitSingleLog2(x, out var inverse, out var head);
        var r = TLanes.MultiplyAdd(z, inverse, TLanes.Create(-1));
        var r2 = r * r;
        var a = TLanes.MultiplyAdd(TLanes.Create(SingleLog2A1), r, head);
        var b = TLanes.MultiplyAdd(TLanes.Create(SingleLog2A3), r, TLanes.Create(SingleLog2A2));
        var c = TLanes.MultiplyAdd(TLanes.Create(SingleLog2A5), r, TLanes.Create(SingleLog2A4));
        return TLanes.MultiplyAdd(TLanes.MultiplyAdd(c, r2, b), r2, a);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TLanes SingleExp2<TLanes>(TLanes t) where TLanes : struct, IWidenedLanes<TLanes>
    {
        var shifted = t + TLanes.Create(ExpShift);
        var r = t - (shifted - TLanes.Create(ExpShift));
        var a = TLanes.MultiplyAdd(TLanes.Create(SingleExp2C1), r, TLanes.Create(SingleExp2C0));
        var b = TLanes.MultiplyAdd(TLanes.Create(SingleExp2C3), r, TLanes.Create(SingleExp2C2));
        return TLanes.MultiplyAdd(b, r * r, a) * TLanes.SingleExp2Scale(shifted);
    }

    // 丸める前の x^y。log は 128·log2|x|、valid は誤差の評価が成り立つレーン。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TLanes PowSingleCore<TLanes>(TLanes x, TLanes y, out TLanes log, out TLanes valid) where TLanes : struct, IWidenedLanes<TLanes>
    {
        var zero = TLanes.Create(0);
        var magnitude = TLanes.Abs(x);
        log = SingleLog2(magnitude);
        var t = y * log;
        var value = SingleExp2(t);
        valid = TLanes.LessThanOrEqual(TLanes.Abs(t), TLanes.Create(SinglePowLimit))
            & TLanes.GreaterThan(magnitude, zero) & TLanes.LessThan(magnitude, TLanes.Create(double.PositiveInfinity));
        if (TLanes.AllTrue(TLanes.GreaterThanOrEqual(x, zero)))
        {
            return value;
        }

        var half = y * TLanes.Create(0.5);
        var odd = TLanes.Select(TLanes.Equal(TLanes.Truncate(y), y), -value, TLanes.Create(double.NaN));
        return TLanes.Select(TLanes.LessThan(x, zero), TLanes.Select(TLanes.Equal(TLanes.Truncate(half), half), value, odd), value);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TLanes PowSingle<TLanes>(TLanes x, TLanes y) where TLanes : struct, IWidenedLanes<TLanes>
    {
        var value = PowSingleCore(x, y, out _, out var valid);
        var safe = valid & TLanes.IsSafelyRounded(value, SinglePowMargin);
        return TLanes.AllTrue(safe) ? value : PowSingleFallback(x, y, value, safe);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static TLanes PowSingleFallback<TLanes>(TLanes x, TLanes y, TLanes value, TLanes safe) where TLanes : struct, IWidenedLanes<TLanes>
    {
        for (int i = 0; i < Unsafe.SizeOf<TLanes>() / sizeof(double); i++)
        {
            if (BitConverter.DoubleToInt64Bits(Lane(ref safe, i)) == 0)
            {
                Lane(ref value, i) = PowSingle((float)Lane(ref x, i), (float)Lane(ref y, i));
            }
        }

        return value;
    }

    private static ref double Lane<TLanes>(ref TLanes lanes, int i) where TLanes : struct =>
        ref Unsafe.Add(ref Unsafe.As<TLanes, double>(ref lanes), i);

    private static void MapPowSingle(ref float x, int xStride, ref float destination, int destinationStride, int length, int count, float y)
    {
        if (y == 2)
        {
            MapWidened(ref x, xStride, ref destination, destinationStride, length, count, default(LanesKernel<PowTwoFunction>));
        }
        else if (y == -1)
        {
            MapWidened(ref x, xStride, ref destination, destinationStride, length, count, default(LanesKernel<PowMinusOneFunction>));
        }
        else
        {
            ZipScalarLinesCore<float, PowSingleKernel>(ref x, xStride, ref y, 0, ref destination, destinationStride, length, count);
        }
    }

    // NaN のビット列をスカラーの Pow に合わせる。
    private readonly struct PowTwoFunction : ILanesFunction
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TLanes Invoke<TLanes>(TLanes x) where TLanes : struct, ILanes<TLanes> =>
            TLanes.Select(TLanes.Equal(x, x), x * x, TLanes.Create(double.NaN));
    }

    private readonly struct PowMinusOneFunction : ILanesFunction
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TLanes Invoke<TLanes>(TLanes x) where TLanes : struct, ILanes<TLanes> =>
            TLanes.Select(TLanes.Equal(x, x), TLanes.Create(1) / x, TLanes.Create(double.NaN));
    }

    private readonly struct PowSingleKernel : IExactBinaryKernel<float>
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public float Invoke(float x, float y) => PowSingle(x, y);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector128<float> Invoke(Vector128<float> x, Vector128<float> y)
        {
            var (xLower, xUpper) = Vector128.Widen(x);
            var (yLower, yUpper) = Vector128.Widen(y);
            return Vector128.Narrow(PowSingle(new Lanes128(xLower), new Lanes128(yLower)).Value, PowSingle(new Lanes128(xUpper), new Lanes128(yUpper)).Value);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector256<float> Invoke(Vector256<float> x, Vector256<float> y)
        {
            var (xLower, xUpper) = Vector256.Widen(x);
            var (yLower, yUpper) = Vector256.Widen(y);
            return Vector256.Narrow(PowSingle(new Lanes256(xLower), new Lanes256(yLower)).Value, PowSingle(new Lanes256(xUpper), new Lanes256(yUpper)).Value);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x, Vector512<float> y)
        {
            var (xLower, xUpper) = Vector512.Widen(x);
            var (yLower, yUpper) = Vector512.Widen(y);
            return Vector512.Narrow(PowSingle(new Lanes512(xLower), new Lanes512(yLower)).Value, PowSingle(new Lanes512(xUpper), new Lanes512(yUpper)).Value);
        }
    }

    // ---------- 逆伝播 ----------

    // 最大 64 要素の局所微分 dx = y·x^(y-1)、dy = x^y·ln x を float に丸めて格納する。不要な側には空のスパンを渡す。
    // 丸め先を確定できない要素は、戻り値の対応するビットを 1 にして呼び出し側に任せる。y の長さは x と同じか 1。
    internal static ulong PowDerivativesSingle(ReadOnlySpan<float> x, ReadOnlySpan<float> y, Span<float> dx, Span<float> dy)
    {
        ulong pending = 0;
        int i = 0;
        if (Vector512.IsHardwareAccelerated)
        {
            i = PowDerivativesSingle<Lanes512>(x, y, dx, dy, i, ref pending);
        }

        if (Vector256.IsHardwareAccelerated)
        {
            i = PowDerivativesSingle<Lanes256>(x, y, dx, dy, i, ref pending);
        }

        if (Vector128.IsHardwareAccelerated)
        {
            i = PowDerivativesSingle<Lanes128>(x, y, dx, dy, i, ref pending);
        }

        return i < x.Length ? pending | (ulong.MaxValue >> (64 - (x.Length - i)) << i) : pending;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int PowDerivativesSingle<TLanes>(ReadOnlySpan<float> x, ReadOnlySpan<float> y, Span<float> dx, Span<float> dy, int start, ref ulong pending)
        where TLanes : struct, IWidenedLanes<TLanes>
    {
        int width = Unsafe.SizeOf<TLanes>() / sizeof(double), i = start;
        bool broadcast = y.Length != x.Length;
        ref float xs = ref MemoryMarshal.GetReference(x);
        ref float ys = ref MemoryMarshal.GetReference(y);
        var minNormal = TLanes.Create(1.1754943508222875E-38);
        for (; i <= x.Length - width; i += width)
        {
            var a = TLanes.Load(ref Unsafe.Add(ref xs, i));
            var b = broadcast ? TLanes.Create(ys) : TLanes.Load(ref Unsafe.Add(ref ys, i));
            var value = PowSingleCore(a, b, out var log, out var safe);
            if (!dx.IsEmpty)
            {
                var derivative = b * value / a;
                safe &= TLanes.IsSafelyRounded(derivative, SinglePowMargin) & TLanes.GreaterThan(TLanes.Abs(derivative), minNormal);
                TLanes.Store(derivative, ref Unsafe.Add(ref MemoryMarshal.GetReference(dx), i));
            }

            if (!dy.IsEmpty)
            {
                var derivative = value * (log * TLanes.Create(ExpLn2HiN));
                safe &= TLanes.IsSafelyRounded(derivative, SinglePowMargin) & TLanes.GreaterThan(TLanes.Abs(derivative), minNormal)
                    & TLanes.GreaterThan(a, TLanes.Create(0));
                TLanes.Store(derivative, ref Unsafe.Add(ref MemoryMarshal.GetReference(dy), i));
            }

            if (!TLanes.AllTrue(safe))
            {
                for (int j = 0; j < width; j++)
                {
                    pending |= BitConverter.DoubleToInt64Bits(Lane(ref safe, j)) == 0 ? 1UL << (i + j) : 0;
                }
            }
        }

        return i;
    }
}
