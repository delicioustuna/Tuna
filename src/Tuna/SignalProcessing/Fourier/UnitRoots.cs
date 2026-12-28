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
}
