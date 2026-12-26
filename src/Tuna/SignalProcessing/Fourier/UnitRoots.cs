using System.Numerics;

namespace Tuna.SignalProcessing;

// 1 の冪根 exp(-2πi·k/n) を整数演算で八分円 [0, π/4] に還元して評価する。
// 角 2πk/n の丸め誤差や漸化式の誤差蓄積を避け、n/8 の倍数での厳密値と共役対称性を保つ。
internal static class UnitRoots
{
    internal static Complex Root(long k, long n)
    {
        k %= n;
        if (k < 0)
        {
            k += n;
        }

        // 2πk/n = (π/4)·(o + r/n), o ∈ [0, 7], 0 ≤ r < n
        long eightK = 8 * k;
        long o = eightK / n;
        long r = eightK - o * n;

        double c, s;
        if ((o & 1) == 0)
        {
            if (r == 0)
            {
                (c, s) = (1, 0);
            }
            else
            {
                (s, c) = SinCosOctant(Math.PI / 4 * ((double)r / n));
            }
        }
        else
        {
            // cos(π/2 − φ′) = sin(φ′) を利用して [0, π/4] で評価する
            if (r == 0)
            {
                (c, s) = (XMath.Constants.OneOverSqrt2, XMath.Constants.OneOverSqrt2);
            }
            else
            {
                (c, s) = SinCosOctant(Math.PI / 4 * ((double)(n - r) / n));
            }
        }

        (c, s) = (o >> 1) switch
        {
            0 => (c, s),
            1 => (-s, c),
            2 => (-c, -s),
            _ => (s, -c),
        };

        // -0.0 を +0.0 に正規化する
        return new Complex(c + 0.0, 0.0 - s);
    }

    // [0, π/4] 上の sin・cos を FMA とテイラー展開で評価する（最大誤差 1 ulp 未満、OS の libm に依存しない）。
    private static (double Sin, double Cos) SinCosOctant(double x)
    {
        const double SinC3Hi = -0.16666666666666666;
        const double SinC3Lo = -9.25185853854297e-18;
        const double SinC5 = 0.008333333333333333;
        const double SinC7 = -0.0001984126984126984;
        const double SinC9 = 2.7557319223985893e-06;
        const double SinC11 = -2.505210838544172e-08;
        const double SinC13 = 1.6059043836821613e-10;
        const double SinC15 = -7.647163731819816e-13;
        const double SinC17 = 2.8114572543455206e-15;

        const double CosC4Hi = 0.041666666666666664;
        const double CosC4Lo = 2.3129646346357427e-18;
        const double CosC6 = -0.001388888888888889;
        const double CosC8 = 2.48015873015873e-05;
        const double CosC10 = -2.755731922398589e-07;
        const double CosC12 = 2.08767569878681e-09;
        const double CosC14 = -1.1470745597729725e-11;
        const double CosC16 = 4.779477332387385e-14;

        double x2 = x * x;
        double x2Lo = Math.FusedMultiplyAdd(x, x, -x2);

        double x3 = x * x2;
        double x3Lo = Math.FusedMultiplyAdd(x, x2, -x3) + x * x2Lo;
        double sp = Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(
            Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(SinC17, x2, SinC15), x2, SinC13), x2, SinC11), x2, SinC9), x2, SinC7), x2, SinC5);
        double st = Math.FusedMultiplyAdd(sp, x2, SinC3Lo);
        double sHi = Math.FusedMultiplyAdd(x3, SinC3Hi, x);
        double sLo = Math.FusedMultiplyAdd(x3, SinC3Hi, x - sHi);
        double sin = sHi + (sLo + Math.FusedMultiplyAdd(x3, st, x3Lo * SinC3Hi));

        double halfX2 = 0.5 * x2;
        double halfX2Lo = 0.5 * x2Lo;
        double cHi = 1.0 - halfX2;
        double cLo = (1.0 - cHi) - halfX2 - halfX2Lo;
        double x4 = x2 * x2;
        double x4Lo = Math.FusedMultiplyAdd(x2, x2, -x4) + 2.0 * x2 * x2Lo;
        double cp = Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(
            Math.FusedMultiplyAdd(CosC16, x2, CosC14), x2, CosC12), x2, CosC10), x2, CosC8), x2, CosC6);
        double ct = Math.FusedMultiplyAdd(cp, x2, CosC4Lo);
        double cos = cHi + (cLo + Math.FusedMultiplyAdd(x4, CosC4Hi, Math.FusedMultiplyAdd(x4, ct, x4Lo * CosC4Hi)));

        return (sin, cos);
    }

    // 回転数 turns ∈ [-0.5, 0.5] に対する exp(2πi·turns) を八分円還元と SinCosOctant で評価する。
    internal static Complex UnitTurn(double turns)
    {
        turns -= Math.Round(turns);
        if (turns == 0)
        {
            return Complex.One;
        }

        double absTurns = Math.Abs(turns);
        double scaled = 8 * absTurns;
        int octant = (int)scaled;
        double frac = scaled - octant;
        double c, s;
        if ((octant & 1) == 0)
        {
            (s, c) = frac == 0 ? (0.0, 1.0) : SinCosOctant(Math.PI / 4 * frac);
        }
        else
        {
            (c, s) = frac == 0
                ? (XMath.Constants.OneOverSqrt2, XMath.Constants.OneOverSqrt2)
                : SinCosOctant(Math.PI / 4 * (1 - frac));
        }

        (c, s) = (octant >> 1) switch
        {
            0 => (c, s),
            1 => (-s, c),
            2 => (-c, -s),
            _ => (s, -c),
        };

        return new Complex(c, turns < 0 ? -s : s);
    }

    // 2/π の 2 進展開（1280 bit = 32-bit ワード 40 個）。最大有限倍精度 double.MaxValue までの Payne-Hanek 還元に用いる。
    private static ReadOnlySpan<uint> TwoOverPiWords =>
    [
        0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u,
        0xDB629599u, 0x3C439041u, 0xFE5163ABu, 0xDEBBC561u,
        0xB7246E3Au, 0x424DD2E0u, 0x06492EEAu, 0x09D1921Cu,
        0xFE1DEB1Cu, 0xB129A73Eu, 0xE88235F5u, 0x2EBB4484u,
        0xE99C7026u, 0xB45F7E41u, 0x3991D639u, 0x835339F4u,
        0x9C845F8Bu, 0xBDF9283Bu, 0x1FF897FFu, 0xDE05980Fu,
        0xEF2F118Bu, 0x5A0A6D1Fu, 0x6D367ECFu, 0x27CB09B7u,
        0x4F463F66u, 0x9E5FEA2Du, 0x7527BAC7u, 0xEBE5F17Bu,
        0x3D0739F7u, 0x8A5292EAu, 0x6BFB5FB1u, 0x1F8D5D08u,
        0x56033046u, 0xFC7B6BABu, 0xF0CFBC20u, 0x9AF4361Du,
    ];

    // 有限角 x に対する (sin x, cos x) を評価する。|x| < 2^20 は 3 分割 π/2 還元、それ以上の大角度は Payne-Hanek 還元を用いる。
    internal static (double Sin, double Cos) SinCos(double x)
    {
        const double InvPiOver2 = 2 / Math.PI;
        const double PiOver2Hi = 1.5707963267948966;
        const double PiOver2Mid = 6.123233995736766e-17;
        const double PiOver2Lo = -1.4973849048591698e-33;

        if (!double.IsFinite(x))
        {
            return (double.NaN, double.NaN);
        }

        long q;
        double r;
        bool flipSign = false;
        double absX = Math.Abs(x);
        if (absX < (1 << 20))
        {
            double kd = Math.Round(x * InvPiOver2);
            q = (long)kd;
            double kp1 = kd * PiOver2Hi;
            double kp1Lo = Math.FusedMultiplyAdd(kd, PiOver2Hi, -kp1);
            r = (x - kp1) - kp1Lo;
            r = Math.FusedMultiplyAdd(kd, -PiOver2Mid, r);
            r = Math.FusedMultiplyAdd(kd, -PiOver2Lo, r);
        }
        else
        {
            (q, r) = ReducePayneHanek(absX);
            flipSign = x < 0;
        }

        (double s, double c) = SinCosOctant(Math.Abs(r));
        if (r < 0)
        {
            s = -s;
        }

        (double sin, double cos) = (q & 3) switch
        {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        };

        return flipSign ? (-sin, cos) : (sin, cos);
    }

    // |x| >= 2^20 の有限倍精度入力を 2/π の多倍長積により mod 4 象限 q と剰余 r ∈ [-π/4, π/4] へ厳密還元する。
    private static (long Quadrant, double Remainder) ReducePayneHanek(double absX)
    {
        const double PiOver2Hi = 1.5707963267948966;
        const double PiOver2Mid = 6.123233995736766e-17;

        ulong bits = BitConverter.DoubleToUInt64Bits(absX);
        int e = (int)(bits >> 52) - 1075;
        ulong m = (bits & 0x000F_FFFF_FFFF_FFFFUL) | 0x0010_0000_0000_0000UL;
        int startWord = e >= 34 ? (e - 2) >> 5 : 0;

        ReadOnlySpan<uint> words = TwoOverPiWords;
        Span<uint> limbs = stackalloc uint[9];
        ulong carry = 0;
        for (int k = 6; k >= 0; k--)
        {
            UInt128 product = (UInt128)m * words[startWord + k] + carry;
            limbs[6 - k] = (uint)product;
            carry = (ulong)(product >> 32);
        }

        limbs[7] = (uint)carry;
        limbs[8] = (uint)(carry >> 32);

        int fracBits = 32 * (startWord + 7) - e;
        int lowBit = fracBits - 128;
        long q = ReadWord(limbs, fracBits) & 3U;
        ulong fracLo = ReadWord(limbs, lowBit) | ((ulong)ReadWord(limbs, lowBit + 32) << 32);
        ulong fracHi = ReadWord(limbs, lowBit + 64) | ((ulong)ReadWord(limbs, lowBit + 96) << 32);
        UInt128 frac = new(fracHi, fracLo);

        bool negative = false;
        if (frac >= ((UInt128)1 << 127))
        {
            q = (q + 1) & 3;
            frac = UInt128.Zero - frac;
            negative = true;
        }

        if (frac == UInt128.Zero)
        {
            return (q, 0.0);
        }

        int lz = (int)UInt128.LeadingZeroCount(frac);
        UInt128 norm = frac << lz;
        ulong hi53 = (ulong)(norm >> 75);
        ulong lo53 = (ulong)((norm << 53) >> 75);
        double fHi = Math.ScaleB(hi53, -(53 + lz));
        double fLo = Math.ScaleB(lo53, -(106 + lz));
        double r = Math.FusedMultiplyAdd(fHi, PiOver2Hi, Math.FusedMultiplyAdd(fHi, PiOver2Mid, fLo * PiOver2Hi));
        return (q, negative ? -r : r);

        static uint ReadWord(ReadOnlySpan<uint> p, int bitPos)
        {
            int w = bitPos >> 5;
            int b = bitPos & 31;
            uint lo = w < p.Length ? p[w] : 0;
            if (b == 0)
            {
                return lo;
            }

            uint hi = w + 1 < p.Length ? p[w + 1] : 0;
            return (lo >> b) | (hi << (32 - b));
        }
    }

    // OS の libm に依存しない atan2(y, x)（有限・非零複素数の偏角用）。
    internal static double Atan2(double y, double x)
    {
        if (double.IsNaN(x) || double.IsNaN(y))
        {
            return double.NaN;
        }

        if (y == 0)
        {
            return x >= 0 && !double.IsNegative(x) ? Math.CopySign(0, y) : Math.CopySign(Math.PI, y);
        }

        if (x == 0)
        {
            return Math.CopySign(XMath.Constants.PiOver2, y);
        }

        double ay = Math.Abs(y);
        double ax = Math.Abs(x);
        double angle = ay <= ax
            ? AtanUnit(ay / ax)
            : XMath.Constants.PiOver2 - AtanUnit(ax / ay);

        if (x < 0)
        {
            angle = Math.PI - angle;
        }

        return y < 0 ? -angle : angle;
    }

    // t ∈ [0, 1] に対する atan(t) を 5 中心（0, 1/4, 1/2, 3/4, 1）への還元（|u| ≤ 1/8）と 17 次テイラー展開で評価する。
    private static double AtanUnit(double t)
    {
        double center, atanHi, atanLo;
        if (t <= 0.125)
        {
            center = 0;
            atanHi = 0;
            atanLo = 0;
        }
        else if (t <= 0.375)
        {
            center = 0.25;
            atanHi = 0.24497866312686414;
            atanLo = 1.0698755618734451e-17;
        }
        else if (t <= 0.625)
        {
            center = 0.5;
            atanHi = 0.4636476090008061;
            atanLo = 2.2698777452961687e-17;
        }
        else if (t <= 0.875)
        {
            center = 0.75;
            atanHi = 0.6435011087932844;
            atanLo = 1.5834785051444286e-17;
        }
        else
        {
            center = 1.0;
            atanHi = 0.7853981633974483;
            atanLo = 3.061616997868383e-17;
        }

        double u = center == 0 ? t : (t - center) / Math.FusedMultiplyAdd(t, center, 1.0);
        double u2 = u * u;
        double poly = Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(
            Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(Math.FusedMultiplyAdd(
                1.0 / 17, u2, -1.0 / 15), u2, 1.0 / 13), u2, -1.0 / 11), u2, 1.0 / 9), u2, -1.0 / 7), u2, 1.0 / 5), u2, -1.0 / 3);
        double atanU = Math.FusedMultiplyAdd(u * u2, poly, u);
        return atanHi + (atanLo + atanU);
    }
}
