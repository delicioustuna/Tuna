using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Tuna.LinearAlgebra;

// 指数関数（Tang 1989 テーブル法）および対数関数（区間中心 c での分解法）の SIMD 実装。
// スカラーと全 SIMD 幅で同一の演算順序（FMA 含む）を用い、レイアウトや ISA に依存せずビット単位で再現する。
internal static partial class DenseElementwise
{
    private const double ExpShift = 6755399441055744.0; // 0x1.8p52。足すと最近接の整数に丸まり、下位のビットに整数が入る
    private const double ExpExactLimit = 708;           // |x| ≤ 708 なら e^x は正規化数で、表引きの式がそのまま使える
    private const double ExpZeroBelow = -746;           // x ≤ -746 なら e^x < 2^-1075 で、0 に丸まる
    private const double ExpInfinityAbove = 710;        // x ≥ 710 なら e^x は double の最大値を超える
    private const int ExpTableMask = 127;
    private const ulong LogOffset = 0x3FE6000000000000; // z の範囲 [0x1.6p-1, 0x1.6p0) の下端
    private const ulong LogTableMask = 127;
    private const ulong MinNormalBits = 0x0010000000000000;
    private const ulong PositiveNormalRange = 0x7FE0000000000000; // 正の正規化数は (bits - MinNormalBits) がこれ未満
    private const long DoubleShiftBits = 0x4338000000000000;     // 0x1.8p52 のビット列。整数を足して引き戻すと double になる
    private const ulong QuietBit = 1UL << 51;                    // NaN を quiet NaN にするビット

    private const double TwoPow54 = 18014398509481984.0;          // 2^54。非正規化数を正規化数へ誤差なく移す
    private const double TwoPow53 = 9007199254740992.0;           // 2^53。これ以上の有限 double はすべて偶数整数

    // e^r - 1 ≈ r + r²·(1/2 + r/6 + r²/24 + r³/120 + r⁴/720)。|r| ≤ ln2/256 で打ち切り誤差は 2^-68 未満
    private const double ExpC2 = 0.5, ExpC3 = 1.0 / 6, ExpC4 = 1.0 / 24, ExpC5 = 1.0 / 120, ExpC6 = 1.0 / 720;

    // ln(1 + r) - r ≈ r²·(-1/2 + r/3 - r²/4 + … + r⁷/9)。|r| ≤ 2^-7 で打ち切り誤差は相対 2^-66 未満
    private const double LogA2 = -0.5, LogA3 = 1.0 / 3, LogA4 = -0.25, LogA5 = 0.2, LogA6 = -1.0 / 6, LogA7 = 1.0 / 7, LogA8 = -0.125, LogA9 = 1.0 / 9;

    // AggressiveOptimization のメソッドは再コンパイルされない。静的初期化の前に JIT されても定数に畳み込まれるよう、フィールドに置かない。
    private static double Ln2Hi => BitConverter.UInt64BitsToDouble(Ln2HiBits);
    private static double Ln2Lo => BitConverter.UInt64BitsToDouble(Ln2LoBits);
    private static double ExpLn2HiN => BitConverter.UInt64BitsToDouble(ExpLn2HiNBits);
    private static double ExpLn2LoN => BitConverter.UInt64BitsToDouble(ExpLn2LoNBits);
    private static double ExpInvLn2N => BitConverter.UInt64BitsToDouble(ExpInvLn2NBits);

    // ---------- 指数関数 ----------

    // float・double はベクトル実装とビット一致する e^x を返し、それ以外の型は T.Exp に委譲する（縮約との整合性維持）。
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static T Exp<T>(T x) where T : IExponentialFunctions<T>
    {
        if (typeof(T) == typeof(double))
        {
            double y = Exp(Unsafe.As<T, double>(ref x));
            return Unsafe.As<double, T>(ref y);
        }

        if (typeof(T) == typeof(float))
        {
            float y = (float)Exp((double)Unsafe.As<T, float>(ref x));
            return Unsafe.As<float, T>(ref y);
        }

        return T.Exp(x);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static double Exp(double x)
    {
        if (x <= ExpZeroBelow)
        {
            return 0;
        }

        if (x >= ExpInfinityAbove)
        {
            return double.PositiveInfinity;
        }

        if (double.IsNaN(x))
        {
            return Quiet(x);
        }

        if (!(Math.Abs(x) <= ExpExactLimit))
        {
            return ExpEdge(x);
        }

        return ExpNormal(x);
    }

    // |x| ∈ (708, 746) の非正規化数・オーバーフロー境界領域。正規化数のまま e^(x - m ln 2) を評価し Math.ScaleB で 1 回だけスケーリングする。
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static double ExpEdge(double x) => ExpDoubleDoubleScaled(x, 0);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ExpDoubleDoubleScaled(double hi, double lo)
    {
        double z = FusedMultiplyAdd(hi, ExpInvLn2N, ExpShift);
        double kd = z - ExpShift;
        long k = BitConverter.DoubleToInt64Bits(z) - DoubleShiftBits;
        double r = FusedMultiplyAdd(kd, -ExpLn2HiN, hi);
        r = FusedMultiplyAdd(kd, -ExpLn2LoN, r) + lo;
        int j = (int)(k & ExpTableMask);
        int m = (int)(k >> 7);
        ref ulong table = ref MemoryMarshal.GetReference(ExpTableBits);
        double scale0 = BitConverter.UInt64BitsToDouble(Unsafe.Add(ref table, 2 * j) + ((ulong)j << 45));
        double tail = BitConverter.UInt64BitsToDouble(Unsafe.Add(ref table, 2 * j + 1));
        double r2 = r * r;
        double q = FusedMultiplyAdd(FusedMultiplyAdd(FusedMultiplyAdd(FusedMultiplyAdd(ExpC6, r, ExpC5), r, ExpC4), r, ExpC3), r, ExpC2);
        double p = FusedMultiplyAdd(r2, q, r);
        double t = tail + p;
        double sHi = FusedMultiplyAdd(scale0, t, scale0);
        if (m > -1022 || (m == -1022 && sHi >= 1.0))
        {
            return Math.ScaleB(sHi, m);
        }

        if (m < -1076)
        {
            return 0.0;
        }

        // 非正規化領域では mantissa の丸めと ScaleB の二重丸めを避け、2^-1074 単位で 1 回だけ最近接偶数へ丸める。
        double sLo = FusedMultiplyAdd(scale0, t, scale0 - sHi);
        double uHi = Math.ScaleB(sHi, m + 1074);
        double uLo = Math.ScaleB(sLo, m + 1074);
        double n = Math.Floor(uHi);
        double frac = (uHi - n) + uLo;
        if (frac > 0.5 || (frac == 0.5 && ((long)n & 1L) != 0))
        {
            n += 1.0;
        }
        else if (frac < -0.5 || (frac == -0.5 && ((long)n & 1L) != 0))
        {
            n -= 1.0;
        }

        return Math.ScaleB(n, -1074);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ExpNormal(double x)
    {
        double z = FusedMultiplyAdd(x, ExpInvLn2N, ExpShift);
        double kd = z - ExpShift;
        ulong ki = BitConverter.DoubleToUInt64Bits(z);
        double r = FusedMultiplyAdd(kd, -ExpLn2HiN, x);
        r = FusedMultiplyAdd(kd, -ExpLn2LoN, r);
        int j = (int)ki & ExpTableMask;
        ref ulong table = ref MemoryMarshal.GetReference(ExpTableBits);
        double scale = BitConverter.UInt64BitsToDouble(Unsafe.Add(ref table, 2 * j) + (ki << 45));
        double tail = BitConverter.UInt64BitsToDouble(Unsafe.Add(ref table, 2 * j + 1));
        double r2 = r * r;
        double q = FusedMultiplyAdd(FusedMultiplyAdd(FusedMultiplyAdd(FusedMultiplyAdd(ExpC6, r, ExpC5), r, ExpC4), r, ExpC3), r, ExpC2);
        double p = FusedMultiplyAdd(r2, q, r);
        return FusedMultiplyAdd(scale, tail + p, scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector128<double> Exp(Vector128<double> x)
    {
        if (!(Fma.IsSupported || AdvSimd.Arm64.IsSupported))
        {
            return Vector128.Create(Exp(x.GetElement(0)), Exp(x.GetElement(1)));
        }

        var y = ExpNormal(x);
        var outside = ~Vector128.LessThanOrEqual(Vector128.Abs(x), Vector128.Create(ExpExactLimit));
        if (Vector128.EqualsAll(outside.AsUInt64(), Vector128<ulong>.Zero))
        {
            return y;
        }

        y = Vector128.ConditionalSelect(Vector128.LessThanOrEqual(x, Vector128.Create(ExpZeroBelow)), Vector128<double>.Zero, y);
        y = Vector128.ConditionalSelect(Vector128.GreaterThanOrEqual(x, Vector128.Create(ExpInfinityAbove)), Vector128.Create(double.PositiveInfinity), y);
        var nan = ~Vector128.Equals(x, x);
        y = Vector128.ConditionalSelect(nan, (x.AsUInt64() | Vector128.Create(QuietBit)).AsDouble(), y);
        var special = outside
            & Vector128.GreaterThan(x, Vector128.Create(ExpZeroBelow)) & Vector128.LessThan(x, Vector128.Create(ExpInfinityAbove));
        return Vector128.EqualsAll(special.AsUInt64(), Vector128<ulong>.Zero) ? y : FallbackLanes<MathExp>(x, y, special);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<double> ExpNormal(Vector128<double> x)
    {
        if (!(Fma.IsSupported || AdvSimd.Arm64.IsSupported))
        {
            return Vector128.Create(ExpNormal(x.GetElement(0)), ExpNormal(x.GetElement(1)));
        }

        var z = Vector128.FusedMultiplyAdd(x, Vector128.Create(ExpInvLn2N), Vector128.Create(ExpShift));
        var kd = z - Vector128.Create(ExpShift);
        var ki = z.AsUInt64();
        var r = Vector128.FusedMultiplyAdd(kd, Vector128.Create(-ExpLn2HiN), x);
        r = Vector128.FusedMultiplyAdd(kd, Vector128.Create(-ExpLn2LoN), r);
        var index = (ki & Vector128.Create((ulong)ExpTableMask)) << 1;
        var scale = (Gather(ExpTableBits, index) + (ki << 45)).AsDouble();
        var tail = Gather(ExpTableBits, index + Vector128<ulong>.One).AsDouble();
        var r2 = r * r;
        var q = Vector128.FusedMultiplyAdd(Vector128.FusedMultiplyAdd(Vector128.FusedMultiplyAdd(Vector128.FusedMultiplyAdd(
            Vector128.Create(ExpC6), r, Vector128.Create(ExpC5)), r, Vector128.Create(ExpC4)), r, Vector128.Create(ExpC3)), r, Vector128.Create(ExpC2));
        var p = Vector128.FusedMultiplyAdd(r2, q, r);
        return Vector128.FusedMultiplyAdd(scale, tail + p, scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<double> Exp(Vector256<double> x)
    {
        var y = ExpNormal(x);
        var outside = ~Vector256.LessThanOrEqual(Vector256.Abs(x), Vector256.Create(ExpExactLimit));
        if (Vector256.EqualsAll(outside.AsUInt64(), Vector256<ulong>.Zero))
        {
            return y;
        }

        y = Vector256.ConditionalSelect(Vector256.LessThanOrEqual(x, Vector256.Create(ExpZeroBelow)), Vector256<double>.Zero, y);
        y = Vector256.ConditionalSelect(Vector256.GreaterThanOrEqual(x, Vector256.Create(ExpInfinityAbove)), Vector256.Create(double.PositiveInfinity), y);
        var nan = ~Vector256.Equals(x, x);
        y = Vector256.ConditionalSelect(nan, (x.AsUInt64() | Vector256.Create(QuietBit)).AsDouble(), y);
        var special = outside
            & Vector256.GreaterThan(x, Vector256.Create(ExpZeroBelow)) & Vector256.LessThan(x, Vector256.Create(ExpInfinityAbove));
        return Vector256.EqualsAll(special.AsUInt64(), Vector256<ulong>.Zero) ? y : FallbackLanes<MathExp>(x, y, special);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> ExpNormal(Vector256<double> x)
    {
        var z = Vector256.FusedMultiplyAdd(x, Vector256.Create(ExpInvLn2N), Vector256.Create(ExpShift));
        var kd = z - Vector256.Create(ExpShift);
        var ki = z.AsUInt64();
        var r = Vector256.FusedMultiplyAdd(kd, Vector256.Create(-ExpLn2HiN), x);
        r = Vector256.FusedMultiplyAdd(kd, Vector256.Create(-ExpLn2LoN), r);
        var index = (ki & Vector256.Create((ulong)ExpTableMask)) << 1;
        var scale = (Gather(ExpTableBits, index) + (ki << 45)).AsDouble();
        var tail = Gather(ExpTableBits, index + Vector256<ulong>.One).AsDouble();
        var r2 = r * r;
        var q = Vector256.FusedMultiplyAdd(Vector256.FusedMultiplyAdd(Vector256.FusedMultiplyAdd(Vector256.FusedMultiplyAdd(
            Vector256.Create(ExpC6), r, Vector256.Create(ExpC5)), r, Vector256.Create(ExpC4)), r, Vector256.Create(ExpC3)), r, Vector256.Create(ExpC2));
        var p = Vector256.FusedMultiplyAdd(r2, q, r);
        return Vector256.FusedMultiplyAdd(scale, tail + p, scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector512<double> Exp(Vector512<double> x)
    {
        var y = ExpNormal(x);
        var outside = ~Vector512.LessThanOrEqual(Vector512.Abs(x), Vector512.Create(ExpExactLimit));
        if (Vector512.EqualsAll(outside.AsUInt64(), Vector512<ulong>.Zero))
        {
            return y;
        }

        y = Vector512.ConditionalSelect(Vector512.LessThanOrEqual(x, Vector512.Create(ExpZeroBelow)), Vector512<double>.Zero, y);
        y = Vector512.ConditionalSelect(Vector512.GreaterThanOrEqual(x, Vector512.Create(ExpInfinityAbove)), Vector512.Create(double.PositiveInfinity), y);
        var nan = ~Vector512.Equals(x, x);
        y = Vector512.ConditionalSelect(nan, (x.AsUInt64() | Vector512.Create(QuietBit)).AsDouble(), y);
        var special = outside
            & Vector512.GreaterThan(x, Vector512.Create(ExpZeroBelow)) & Vector512.LessThan(x, Vector512.Create(ExpInfinityAbove));
        return Vector512.EqualsAll(special.AsUInt64(), Vector512<ulong>.Zero) ? y : FallbackLanes<MathExp>(x, y, special);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> ExpNormal(Vector512<double> x)
    {
        var z = Vector512.FusedMultiplyAdd(x, Vector512.Create(ExpInvLn2N), Vector512.Create(ExpShift));
        var kd = z - Vector512.Create(ExpShift);
        var ki = z.AsUInt64();
        var r = Vector512.FusedMultiplyAdd(kd, Vector512.Create(-ExpLn2HiN), x);
        r = Vector512.FusedMultiplyAdd(kd, Vector512.Create(-ExpLn2LoN), r);
        var index = (ki & Vector512.Create((ulong)ExpTableMask)) << 1;
        var scale = (Gather(ExpTableBits, index) + (ki << 45)).AsDouble();
        var tail = Gather(ExpTableBits, index + Vector512<ulong>.One).AsDouble();
        var r2 = r * r;
        var q = Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(
            Vector512.Create(ExpC6), r, Vector512.Create(ExpC5)), r, Vector512.Create(ExpC4)), r, Vector512.Create(ExpC3)), r, Vector512.Create(ExpC2));
        var p = Vector512.FusedMultiplyAdd(r2, q, r);
        return Vector512.FusedMultiplyAdd(scale, tail + p, scale);
    }

    // ---------- 対数関数 ----------

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T Log<T>(T x) where T : ILogarithmicFunctions<T>
    {
        if (typeof(T) == typeof(double))
        {
            return Unsafe.BitCast<double, T>(Log(Unsafe.BitCast<T, double>(x)));
        }

        if (typeof(T) == typeof(float))
        {
            return Unsafe.BitCast<float, T>(LogSingle(Unsafe.BitCast<T, float>(x)));
        }

        return T.Log(x);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static double Log(double x)
    {
        ulong ix = BitConverter.DoubleToUInt64Bits(x);
        if (x == 0)
        {
            return double.NegativeInfinity;
        }

        if (x == double.PositiveInfinity)
        {
            return double.PositiveInfinity;
        }

        if (x < 0)
        {
            return double.NaN;
        }

        if (double.IsNaN(x))
        {
            return Quiet(x);
        }

        if (ix - MinNormalBits >= PositiveNormalRange)
        {
            return LogSubnormal(x);
        }

        return LogNormalCore(ix, 0);
    }

    // 正の非正規化数を 2^54 倍して正規化数へ移し、指数 k から 54 を差し引くことで通常の表引き式と同じ精度を保つ。
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static double LogSubnormal(double x) =>
        LogNormalCore(BitConverter.DoubleToUInt64Bits(x * TwoPow54), -54);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double LogNormalCore(ulong ix, long exponentOffset)
    {
        ulong tmp = ix - LogOffset;
        int i = (int)((tmp >> 45) & LogTableMask);
        long k = ((long)tmp >> 52) + exponentOffset;
        double z = BitConverter.UInt64BitsToDouble(ix - (tmp & (0xFFFUL << 52)));
        double invc = BitConverter.UInt64BitsToDouble(Unsafe.Add(ref MemoryMarshal.GetReference(LogInverseCenterBits), i));
        double chi = BitConverter.UInt64BitsToDouble(Unsafe.Add(ref MemoryMarshal.GetReference(LogCenterHighBits), i));
        double clo = BitConverter.UInt64BitsToDouble(Unsafe.Add(ref MemoryMarshal.GetReference(LogCenterLowBits), i));
        double kd = BitConverter.Int64BitsToDouble(k + DoubleShiftBits) - ExpShift;

        // z/c - 1 = (p - 1) + pLo を丸めなしで持つ（p - 1 は Sterbenz の補題で厳密、pLo は積の丸め誤差）
        double p = z * invc;
        double pLo = FusedMultiplyAdd(z, invc, -p);
        double r = p - 1;
        // w = k·Ln2Hi + ln c の上位は丸めなし。hi + lo = w + r は丸めなしの分解（|w| ≥ |r| か w = 0）
        double w = FusedMultiplyAdd(kd, Ln2Hi, chi);
        double hi = w + r;
        double lo = w - hi + r;
        double r2 = r * r;
        double q = FusedMultiplyAdd(FusedMultiplyAdd(FusedMultiplyAdd(FusedMultiplyAdd(FusedMultiplyAdd(FusedMultiplyAdd(
            FusedMultiplyAdd(LogA9, r, LogA8), r, LogA7), r, LogA6), r, LogA5), r, LogA4), r, LogA3), r, LogA2);
        // ln(1 + r + pLo) ≈ ln(1 + r) + pLo·(1 - r)。|pLo| ≤ 2^-53 なので、pLo·r を落とすと最大 0.25 ulp の誤差になる
        double low = lo + (FusedMultiplyAdd(-pLo, r, pLo) + FusedMultiplyAdd(kd, Ln2Lo, clo));
        return hi + FusedMultiplyAdd(r2, q, low);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector128<double> Log(Vector128<double> x)
    {
        if (!(Fma.IsSupported || AdvSimd.Arm64.IsSupported))
        {
            return Vector128.Create(Log(x.GetElement(0)), Log(x.GetElement(1)));
        }

        var ix = x.AsUInt64();
        var tmp = ix - Vector128.Create(LogOffset);
        var i = Vector128.ShiftRightLogical(tmp, 45) & Vector128.Create(LogTableMask);
        var k = Vector128.ShiftRightArithmetic(tmp.AsInt64(), 52);
        var z = (ix - (tmp & Vector128.Create(0xFFFUL << 52))).AsDouble();
        var invc = Gather(LogInverseCenterBits, i).AsDouble();
        var chi = Gather(LogCenterHighBits, i).AsDouble();
        var clo = Gather(LogCenterLowBits, i).AsDouble();
        var kd = (k + Vector128.Create(DoubleShiftBits)).AsDouble() - Vector128.Create(ExpShift);
        var p = z * invc;
        var pLo = Vector128.FusedMultiplyAdd(z, invc, -p);
        var r = p - Vector128<double>.One;
        var w = Vector128.FusedMultiplyAdd(kd, Vector128.Create(Ln2Hi), chi);
        var hi = w + r;
        var lo = w - hi + r;
        var r2 = r * r;
        var q = Vector128.FusedMultiplyAdd(Vector128.FusedMultiplyAdd(Vector128.FusedMultiplyAdd(Vector128.FusedMultiplyAdd(
            Vector128.FusedMultiplyAdd(Vector128.FusedMultiplyAdd(Vector128.FusedMultiplyAdd(
            Vector128.Create(LogA9), r, Vector128.Create(LogA8)), r, Vector128.Create(LogA7)), r, Vector128.Create(LogA6)), r, Vector128.Create(LogA5)),
            r, Vector128.Create(LogA4)), r, Vector128.Create(LogA3)), r, Vector128.Create(LogA2));
        var low = lo + (Vector128.FusedMultiplyAdd(-pLo, r, pLo) + Vector128.FusedMultiplyAdd(kd, Vector128.Create(Ln2Lo), clo));
        var y = hi + Vector128.FusedMultiplyAdd(r2, q, low);
        y = Vector128.ConditionalSelect(Vector128.Equals(x, Vector128<double>.Zero), Vector128.Create(double.NegativeInfinity), y);
        var infinite = Vector128.Equals(x, Vector128.Create(double.PositiveInfinity));
        y = Vector128.ConditionalSelect(infinite, x, y);
        var negative = Vector128.LessThan(x, Vector128<double>.Zero);
        var nan = ~Vector128.Equals(x, x);
        y = Vector128.ConditionalSelect(negative, Vector128.Create(double.NaN), y);
        y = Vector128.ConditionalSelect(nan, (ix | Vector128.Create(QuietBit)).AsDouble(), y);
        var special = Vector128.GreaterThanOrEqual(ix - Vector128.Create(MinNormalBits), Vector128.Create(PositiveNormalRange)).AsDouble()
            & ~(Vector128.Equals(x, Vector128<double>.Zero) | infinite | negative | nan);
        return Vector128.EqualsAll(special.AsUInt64(), Vector128<ulong>.Zero) ? y : FallbackLanes<MathLog>(x, y, special);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<double> Log(Vector256<double> x)
    {
        var ix = x.AsUInt64();
        var tmp = ix - Vector256.Create(LogOffset);
        var i = Vector256.ShiftRightLogical(tmp, 45) & Vector256.Create(LogTableMask);
        var k = Vector256.ShiftRightArithmetic(tmp.AsInt64(), 52);
        var z = (ix - (tmp & Vector256.Create(0xFFFUL << 52))).AsDouble();
        var invc = Gather(LogInverseCenterBits, i).AsDouble();
        var chi = Gather(LogCenterHighBits, i).AsDouble();
        var clo = Gather(LogCenterLowBits, i).AsDouble();
        var kd = (k + Vector256.Create(DoubleShiftBits)).AsDouble() - Vector256.Create(ExpShift);
        var p = z * invc;
        var pLo = Vector256.FusedMultiplyAdd(z, invc, -p);
        var r = p - Vector256<double>.One;
        var w = Vector256.FusedMultiplyAdd(kd, Vector256.Create(Ln2Hi), chi);
        var hi = w + r;
        var lo = w - hi + r;
        var r2 = r * r;
        var q = Vector256.FusedMultiplyAdd(Vector256.FusedMultiplyAdd(Vector256.FusedMultiplyAdd(Vector256.FusedMultiplyAdd(
            Vector256.FusedMultiplyAdd(Vector256.FusedMultiplyAdd(Vector256.FusedMultiplyAdd(
            Vector256.Create(LogA9), r, Vector256.Create(LogA8)), r, Vector256.Create(LogA7)), r, Vector256.Create(LogA6)), r, Vector256.Create(LogA5)),
            r, Vector256.Create(LogA4)), r, Vector256.Create(LogA3)), r, Vector256.Create(LogA2));
        var low = lo + (Vector256.FusedMultiplyAdd(-pLo, r, pLo) + Vector256.FusedMultiplyAdd(kd, Vector256.Create(Ln2Lo), clo));
        var y = hi + Vector256.FusedMultiplyAdd(r2, q, low);
        y = Vector256.ConditionalSelect(Vector256.Equals(x, Vector256<double>.Zero), Vector256.Create(double.NegativeInfinity), y);
        var infinite = Vector256.Equals(x, Vector256.Create(double.PositiveInfinity));
        y = Vector256.ConditionalSelect(infinite, x, y);
        var negative = Vector256.LessThan(x, Vector256<double>.Zero);
        var nan = ~Vector256.Equals(x, x);
        y = Vector256.ConditionalSelect(negative, Vector256.Create(double.NaN), y);
        y = Vector256.ConditionalSelect(nan, (ix | Vector256.Create(QuietBit)).AsDouble(), y);
        var special = Vector256.GreaterThanOrEqual(ix - Vector256.Create(MinNormalBits), Vector256.Create(PositiveNormalRange)).AsDouble()
            & ~(Vector256.Equals(x, Vector256<double>.Zero) | infinite | negative | nan);
        return Vector256.EqualsAll(special.AsUInt64(), Vector256<ulong>.Zero) ? y : FallbackLanes<MathLog>(x, y, special);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector512<double> Log(Vector512<double> x)
    {
        var ix = x.AsUInt64();
        var tmp = ix - Vector512.Create(LogOffset);
        var i = Vector512.ShiftRightLogical(tmp, 45) & Vector512.Create(LogTableMask);
        var k = Vector512.ShiftRightArithmetic(tmp.AsInt64(), 52);
        var z = (ix - (tmp & Vector512.Create(0xFFFUL << 52))).AsDouble();
        var invc = Gather(LogInverseCenterBits, i).AsDouble();
        var chi = Gather(LogCenterHighBits, i).AsDouble();
        var clo = Gather(LogCenterLowBits, i).AsDouble();
        var kd = (k + Vector512.Create(DoubleShiftBits)).AsDouble() - Vector512.Create(ExpShift);
        var p = z * invc;
        var pLo = Vector512.FusedMultiplyAdd(z, invc, -p);
        var r = p - Vector512<double>.One;
        var w = Vector512.FusedMultiplyAdd(kd, Vector512.Create(Ln2Hi), chi);
        var hi = w + r;
        var lo = w - hi + r;
        var r2 = r * r;
        var q = Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(
            Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(
            Vector512.Create(LogA9), r, Vector512.Create(LogA8)), r, Vector512.Create(LogA7)), r, Vector512.Create(LogA6)), r, Vector512.Create(LogA5)),
            r, Vector512.Create(LogA4)), r, Vector512.Create(LogA3)), r, Vector512.Create(LogA2));
        var low = lo + (Vector512.FusedMultiplyAdd(-pLo, r, pLo) + Vector512.FusedMultiplyAdd(kd, Vector512.Create(Ln2Lo), clo));
        var y = hi + Vector512.FusedMultiplyAdd(r2, q, low);
        y = Vector512.ConditionalSelect(Vector512.Equals(x, Vector512<double>.Zero), Vector512.Create(double.NegativeInfinity), y);
        var infinite = Vector512.Equals(x, Vector512.Create(double.PositiveInfinity));
        y = Vector512.ConditionalSelect(infinite, x, y);
        var negative = Vector512.LessThan(x, Vector512<double>.Zero);
        var nan = ~Vector512.Equals(x, x);
        y = Vector512.ConditionalSelect(negative, Vector512.Create(double.NaN), y);
        y = Vector512.ConditionalSelect(nan, (ix | Vector512.Create(QuietBit)).AsDouble(), y);
        var special = Vector512.GreaterThanOrEqual(ix - Vector512.Create(MinNormalBits), Vector512.Create(PositiveNormalRange)).AsDouble()
            & ~(Vector512.Equals(x, Vector512<double>.Zero) | infinite | negative | nan);
        return Vector512.EqualsAll(special.AsUInt64(), Vector512<ulong>.Zero) ? y : FallbackLanes<MathLog>(x, y, special);
    }

    // ---------- 冪乗 ----------

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T Pow<T>(T x, T y) where T : IPowerFunctions<T>
    {
        if (typeof(T) == typeof(double))
        {
            return Unsafe.BitCast<double, T>(Pow(Unsafe.BitCast<T, double>(x), Unsafe.BitCast<T, double>(y)));
        }

        if (typeof(T) == typeof(float))
        {
            return Unsafe.BitCast<float, T>(PowSingle(Unsafe.BitCast<T, float>(x), Unsafe.BitCast<T, float>(y)));
        }

        return T.Pow(x, y);
    }

    // IEEE 754-2008 / C99 pow の特殊値規則に従い、既存の対数・指数テーブルの倍々精度評価で OS・libm に依存しない x^y を求める。
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static double Pow(double x, double y)
    {
        if (y == 0)
        {
            return 1;
        }

        if (x == 1)
        {
            return 1;
        }

        if (double.IsNaN(x) || double.IsNaN(y))
        {
            return double.NaN;
        }

        if (y == 1)
        {
            return x;
        }

        if (x == 0)
        {
            bool oddNegativeZero = double.IsNegative(x) && IsOddInteger(y);
            if (y < 0)
            {
                return oddNegativeZero ? double.NegativeInfinity : double.PositiveInfinity;
            }

            return oddNegativeZero ? -0.0 : 0.0;
        }

        if (double.IsInfinity(x))
        {
            if (x > 0)
            {
                return y > 0 ? double.PositiveInfinity : 0.0;
            }

            bool odd = IsOddInteger(y);
            if (y > 0)
            {
                return odd ? double.NegativeInfinity : double.PositiveInfinity;
            }

            return odd ? -0.0 : 0.0;
        }

        if (double.IsInfinity(y))
        {
            double absX = Math.Abs(x);
            if (absX == 1)
            {
                return 1;
            }

            return (absX > 1) == (y > 0) ? double.PositiveInfinity : 0.0;
        }

        if (x < 0)
        {
            if (y != Math.Truncate(y))
            {
                return double.NaN;
            }

            double magnitude = PowPositive(-x, y);
            return IsOddInteger(y) ? -magnitude : magnitude;
        }

        return PowPositive(x, y);
    }

    private static bool IsOddInteger(double y) =>
        double.IsFinite(y) && Math.Abs(y) < TwoPow53 && y == Math.Truncate(y) && ((long)y & 1L) != 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double PowPositive(double x, double y)
    {
        if (x == 1)
        {
            return 1;
        }

        if (y == 2)
        {
            return x * x;
        }

        if (y == -1)
        {
            return 1 / x;
        }

        if (y == 0.5)
        {
            return Math.Sqrt(x);
        }

        ulong ix = BitConverter.DoubleToUInt64Bits(x);
        bool isPowerOfTwo = ix >= MinNormalBits ? (ix & 0x000F_FFFF_FFFF_FFFFUL) == 0 : BitOperations.IsPow2(ix);
        if (isPowerOfTwo && Math.Abs(y) <= 4096 && y == Math.Truncate(y))
        {
            long exponent = (long)Math.ILogB(x) * (long)y;
            if (exponent > 1023)
            {
                return double.PositiveInfinity;
            }

            if (exponent < -1075)
            {
                return 0.0;
            }

            return Math.ScaleB(1.0, (int)exponent);
        }

        (double logHi, double logLo) = LogDoubleDouble(x, ix);
        double pHi = y * logHi;
        if (pHi >= ExpInfinityAbove)
        {
            return double.PositiveInfinity;
        }

        if (pHi <= ExpZeroBelow)
        {
            return 0.0;
        }

        double pLo = FusedMultiplyAdd(y, logHi, -pHi) + y * logLo;
        return ExpDoubleDoubleScaled(pHi, pLo);
    }

    // 正の有限 x に対する ln x を倍々精度 (Hi, Lo) で求める。
    private static (double Hi, double Lo) LogDoubleDouble(double x, ulong ix)
    {
        long exponentOffset = 0;
        if (ix < MinNormalBits)
        {
            ix = BitConverter.DoubleToUInt64Bits(x * TwoPow54);
            exponentOffset = -54;
        }

        ulong tmp = ix - LogOffset;
        int i = (int)((tmp >> 45) & LogTableMask);
        long k = ((long)tmp >> 52) + exponentOffset;
        double z = BitConverter.UInt64BitsToDouble(ix - (tmp & (0xFFFUL << 52)));
        double invc = BitConverter.UInt64BitsToDouble(Unsafe.Add(ref MemoryMarshal.GetReference(LogInverseCenterBits), i));
        double chi = BitConverter.UInt64BitsToDouble(Unsafe.Add(ref MemoryMarshal.GetReference(LogCenterHighBits), i));
        double clo = BitConverter.UInt64BitsToDouble(Unsafe.Add(ref MemoryMarshal.GetReference(LogCenterLowBits), i));
        double kd = BitConverter.Int64BitsToDouble(k + DoubleShiftBits) - ExpShift;

        double p = z * invc;
        double pLo = FusedMultiplyAdd(z, invc, -p);
        double r = p - 1;
        double w = FusedMultiplyAdd(kd, Ln2Hi, chi);

        double sHi = w + r;
        double sv = sHi - w;
        double sLo = (w - (sHi - sv)) + (r - sv);

        double r2 = r * r;
        double r2Lo = FusedMultiplyAdd(r, r, -r2);
        double halfR2 = -0.5 * r2;
        double halfR2Lo = -0.5 * r2Lo;

        double qTail = FusedMultiplyAdd(FusedMultiplyAdd(FusedMultiplyAdd(FusedMultiplyAdd(
            FusedMultiplyAdd(FusedMultiplyAdd(LogA9, r, LogA8), r, LogA7), r, LogA6), r, LogA5), r, LogA4), r, LogA3);
        double pLoCorrection = FusedMultiplyAdd(pLo, FusedMultiplyAdd(r, r, -r), pLo);
        double tail = FusedMultiplyAdd(r2 * r, qTail, halfR2Lo + pLoCorrection + FusedMultiplyAdd(kd, Ln2Lo, clo));

        double tHi = sHi + halfR2;
        double tv = tHi - sHi;
        double tLo = sLo + ((sHi - (tHi - tv)) + (halfR2 - tv)) + tail;

        double hi = tHi + tLo;
        double lo = (tHi - hi) + tLo;
        return (hi, lo);
    }

    // ---------- FMA ----------

    // FMA 命令がない場合は、C ランタイムの実装より速いソフトウェアの計算に切り替える。そのとき Vector128 の関数は 1 要素ずつスカラーで計算する。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double FusedMultiplyAdd(double x, double y, double z) => Fma.IsSupported || AdvSimd.Arm64.IsSupported
        ? Math.FusedMultiplyAdd(x, y, z)
        : SoftwareFusedMultiplyAdd.Invoke(x, y, z);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float FusedMultiplyAdd(float x, float y, float z) => Fma.IsSupported || AdvSimd.Arm64.IsSupported
        ? MathF.FusedMultiplyAdd(x, y, z)
        : SoftwareFusedMultiplyAdd.Invoke(x, y, z);

    // ---------- 特殊入力 ----------

    private static double Quiet(double x) => BitConverter.UInt64BitsToDouble(BitConverter.DoubleToUInt64Bits(x) | QuietBit);

    private interface IMathFunction
    {
        static abstract double Invoke(double x);
    }

    private readonly struct MathExp : IMathFunction
    {
        public static double Invoke(double x) => ExpEdge(x);
    }

    private readonly struct MathLog : IMathFunction
    {
        public static double Invoke(double x) => LogSubnormal(x);
    }

    // テーブルの直接評価が使えない有限入力（非正規化領域・オーバーフロー境界付近）のレーンのみ自前の境界関数へフォールバックする。
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector128<double> FallbackLanes<TMath>(Vector128<double> x, Vector128<double> y, Vector128<double> special) where TMath : IMathFunction
    {
        Span<double> result = stackalloc double[Vector128<double>.Count];
        y.CopyTo(result);
        for (uint mask = special.ExtractMostSignificantBits(); mask != 0; mask &= mask - 1)
        {
            int i = BitOperations.TrailingZeroCount(mask);
            result[i] = TMath.Invoke(x.GetElement(i));
        }

        return Vector128.Create<double>(result);
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector256<double> FallbackLanes<TMath>(Vector256<double> x, Vector256<double> y, Vector256<double> special) where TMath : IMathFunction
    {
        Span<double> result = stackalloc double[Vector256<double>.Count];
        y.CopyTo(result);
        for (uint mask = special.ExtractMostSignificantBits(); mask != 0; mask &= mask - 1)
        {
            int i = BitOperations.TrailingZeroCount(mask);
            result[i] = TMath.Invoke(x.GetElement(i));
        }

        return Vector256.Create<double>(result);
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static Vector512<double> FallbackLanes<TMath>(Vector512<double> x, Vector512<double> y, Vector512<double> special) where TMath : IMathFunction
    {
        Span<double> result = stackalloc double[Vector512<double>.Count];
        y.CopyTo(result);
        for (ulong mask = special.ExtractMostSignificantBits(); mask != 0; mask &= mask - 1)
        {
            int i = BitOperations.TrailingZeroCount(mask);
            result[i] = TMath.Invoke(x.GetElement(i));
        }

        return Vector512.Create<double>(result);
    }

    // ---------- テーブル参照 ----------

    // インデックスは呼び出し側でマスク済み。AVX2 gather 非対応時はスカラー読み込みにフォールバックする。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector128<ulong> Gather(ReadOnlySpan<ulong> table, Vector128<ulong> index)
    {
        if (Avx2.IsSupported)
        {
            fixed (ulong* p = &MemoryMarshal.GetReference(table))
            {
                return Avx2.GatherVector128(p, index.AsInt64(), 8);
            }
        }

        ref ulong t = ref MemoryMarshal.GetReference(table);
        return Vector128.Create(Unsafe.Add(ref t, (nint)index.GetElement(0)), Unsafe.Add(ref t, (nint)index.GetElement(1)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<ulong> Gather(ReadOnlySpan<ulong> table, Vector256<ulong> index)
    {
        if (Avx2.IsSupported)
        {
            fixed (ulong* p = &MemoryMarshal.GetReference(table))
            {
                return Avx2.GatherVector256(p, index.AsInt64(), 8);
            }
        }

        return Vector256.Create(Gather(table, index.GetLower()), Gather(table, index.GetUpper()));
    }

    // .NET 10 では AVX-512 gather が未提供のため AVX2 gather を 2 回に分けて実行する
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<ulong> Gather(ReadOnlySpan<ulong> table, Vector512<ulong> index) =>
        Vector512.Create(Gather(table, index.GetLower()), Gather(table, index.GetUpper()));
}
