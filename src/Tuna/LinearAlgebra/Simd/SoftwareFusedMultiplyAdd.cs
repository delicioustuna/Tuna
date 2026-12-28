using System.Runtime.CompilerServices;

namespace Tuna.LinearAlgebra;

// FMA 命令を使わずに x·y + z を 1 回の丸めで求める。結果は Math・MathF の FusedMultiplyAdd とビット単位で一致する。
// FMA 命令のない CPU で Math.FusedMultiplyAdd が呼ぶ C ランタイムの実装は、丸めモードの切り替えなどのために数十倍以上遅いことがある。
internal static class SoftwareFusedMultiplyAdd
{
    // 積と和を誤差なしの変換で 3 項に分け、下位の和を奇数丸めにしてから最後に 1 回だけ最近接丸めをする。
    // Boldo, Melquiond, "Emulation of a FMA and Correctly Rounded Sums: Proved Algorithms Using Rounding to Odd" (2008).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double Invoke(double x, double y, double z)
    {
        int xExponent = Exponent(x), yExponent = Exponent(y);

        // 途中の計算にオーバーフローもアンダーフローも生じない範囲に限る。x と y は 2^900 未満の正規化数、x·y は 2^±900 程度の範囲、|z| は 2^900 未満。
        if ((uint)(xExponent - 1) >= 1922 || (uint)(yExponent - 1) >= 1922 || (uint)(xExponent + yExponent - 1146) > 1800 || Exponent(z) >= 1923)
        {
            return Edge(x, y, z);
        }

        double product = x * y;
        Split(x, out double xHigh, out double xLow);
        Split(y, out double yHigh, out double yLow);
        double productLow = xLow * yLow - (product - xHigh * yHigh - xLow * yHigh - xHigh * yLow);

        double sum = TwoSum(z, productLow, out double sumLow);
        double high = TwoSum(product, sum, out double middle);
        return high + AddRoundingToOdd(sumLow, middle);
    }

    // float の積は double で正確に求まる。和を double で奇数丸めにすると、float への丸めは 1 回だけ丸めた値と一致する。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Invoke(float x, float y, float z)
    {
        double product = (double)x * y;
        return double.IsFinite(product + z) ? (float)AddRoundingToOdd(product, z) : (float)(product + z);
    }

    // 有限の x と y の和が double で表せなければ、和を挟む 2 つの値のうち仮数が奇数の方を返す。
    // 誤差の有無と向きは予測できないので、分岐せずに整数演算で隣の値へ動かす。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double AddRoundingToOdd(double x, double y)
    {
        double sum = TwoSum(x, y, out double error);
        long bits = BitConverter.DoubleToInt64Bits(sum), errorBits = BitConverter.DoubleToInt64Bits(error);
        long magnitude = errorBits & long.MaxValue;
        long inexact = -magnitude >>> 63;
        long direction = ((errorBits ^ bits) >> 63) | 1;
        return BitConverter.Int64BitsToDouble(bits + (direction & -(inexact & ~bits)));
    }

    // 片方が 0 なら積は正確なので、和の丸めだけで済む。
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static double Edge(double x, double y, double z) => x == 0 || y == 0 ? x * y + z : Math.FusedMultiplyAdd(x, y, z);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Exponent(double x) => (int)(BitConverter.DoubleToUInt64Bits(x) >> 52) & 0x7FF;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Split(double x, out double high, out double low)
    {
        double scaled = 134217729.0 * x; // 2^27 + 1
        high = scaled - (scaled - x);
        low = x - high;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double TwoSum(double x, double y, out double error)
    {
        double sum = x + y;
        double virtualY = sum - x;
        error = x - (sum - virtualY) + (y - virtualY);
        return sum;
    }
}
