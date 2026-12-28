using System.Reflection;

namespace Tuna.Tests.LinearAlgebra.Elementwise;

public class SoftwareFusedMultiplyAddTests
{
    // FMA 命令のない CPU でだけ使う非公開の計算を、命令のある環境でも直接検証する。
    private static readonly Func<double, double, double, double> InvokeDouble = Method<double>();
    private static readonly Func<float, float, float, float> InvokeSingle = Method<float>();

    private static readonly double[] SpecialValues =
    [
        0.0, -0.0, 1, -1, double.Epsilon, -double.Epsilon, 2.2250738585072014e-308, 1e-300, 1e300, double.MaxValue, double.MinValue,
        double.PositiveInfinity, double.NegativeInfinity, double.NaN,
    ];

    // 0x007FFFFF は最大の非正規化数、0x00800000 は最小の正規化数
    private static readonly float[] SingleSpecialValues =
    [
        0f, -0f, 1, -1, 1.5f, MathF.BitIncrement(1f), float.Epsilon, -float.Epsilon,
        BitConverter.UInt32BitsToSingle(0x007FFFFF), BitConverter.UInt32BitsToSingle(0x807FFFFF),
        BitConverter.UInt32BitsToSingle(0x00800000), BitConverter.UInt32BitsToSingle(0x80800000),
        float.MaxValue, float.MinValue, float.PositiveInfinity, float.NegativeInfinity, float.NaN,
    ];

    [Fact]
    public void SpecialValuesMatchTheRuntimeImplementation()
    {
        foreach (double x in SpecialValues)
        {
            foreach (double y in SpecialValues)
            {
                foreach (double z in SpecialValues)
                {
                    AssertMatches(x, y, z);
                }
            }
        }
    }

    [Fact]
    public void SingleSpecialValuesMatchTheRuntimeImplementation()
    {
        foreach (float x in SingleSpecialValues)
        {
            foreach (float y in SingleSpecialValues)
            {
                foreach (float z in SingleSpecialValues)
                {
                    AssertMatches(x, y, z);
                }
            }
        }
    }

    [Fact]
    public void SingleResultIsNotRoundedTwice()
    {
        // 積は float の丸めの中点にあり、z はそれをわずかに下回らせる。和を double に最近接丸めすると中点に戻り、上の値に丸まってしまう。
        float x = 1.5f, y = MathF.BitIncrement(1f), z = -float.Epsilon;
        Assert.Equal(0x3FC00002u, BitConverter.SingleToUInt32Bits((float)((double)x * y + z)));
        Assert.Equal(0x3FC00001u, BitConverter.SingleToUInt32Bits(InvokeSingle(x, y, z)));
    }

    [Fact]
    public void RandomValuesMatchTheRuntimeImplementation()
    {
        var random = new Random(276);
        for (int i = 0; i < 200_000; i++)
        {
            double x = Next(-60, 60), y = Next(-60, 60), product = x * y;
            AssertMatches(x, y, Next(-120, 120));

            // 丸めの誤りが表れやすい、積の打ち消しと、和が丸めの中点の近くになる場合
            AssertMatches(x, y, -product);
            AssertMatches(x, y, -Math.BitIncrement(product));
            AssertMatches(x, y, -Math.FusedMultiplyAdd(x, y, -product));
            AssertMatches(x, y, Math.ScaleB(random.Next(2) == 0 ? 1 : -1, Math.ILogB(product) + random.Next(50, 110)));
            AssertMatches(x, y, Math.ScaleB(random.Next(2) == 0 ? 1 : -1, Math.ILogB(product) - random.Next(50, 110)));

            // 途中の計算の適用範囲の外と境界
            AssertMatches(Next(-1074, 1023), Next(-1074, 1023), Next(-1074, 1023));
        }

        double Next(int minExponent, int maxExponent)
        {
            // 下位のビットが 0 の値も混ぜ、積や和がちょうど丸めの中点になるようにする。
            double significand = 1 + random.NextDouble();
            if (random.Next(2) == 0)
            {
                significand = Math.ScaleB(Math.Round(Math.ScaleB(significand, random.Next(1, 30))), -30);
            }

            return Math.ScaleB(random.Next(2) == 0 ? significand : -significand, random.Next(minExponent, maxExponent));
        }
    }

    [Fact]
    public void RandomSingleValuesMatchTheRuntimeImplementation()
    {
        var random = new Random(277);
        for (int i = 0; i < 500_000; i++)
        {
            float x = Next(), y = Next(), product = x * y;
            AssertMatches(x, y, Next());
            AssertMatches(x, y, -product);
            AssertMatches(x, y, -MathF.FusedMultiplyAdd(x, y, -product));

            // 積に比べて非常に小さい値や大きい値を加え、和が float の丸めの中点のすぐ隣になる場合を通す。
            AssertMatches(x, y, MathF.ScaleB(random.Next(2) == 0 ? 1 : -1, MathF.ILogB(product) + random.Next(-90, 91)));
        }

        // 下位のビットが 0 の値を混ぜ、非正規化数とオーバーフローも含める。
        float Next() => BitConverter.Int32BitsToSingle(
            (int)random.NextInt64(int.MinValue, 1L + int.MaxValue) & (random.Next(2) == 0 ? -1 : -1 << random.Next(1, 23)));
    }

    private static Func<T, T, T, T> Method<T>() => typeof(XMath).Assembly
        .GetType("Tuna.LinearAlgebra.SoftwareFusedMultiplyAdd", throwOnError: true)!
        .GetMethod("Invoke", BindingFlags.Static | BindingFlags.NonPublic, [typeof(T), typeof(T), typeof(T)])!
        .CreateDelegate<Func<T, T, T, T>>();

    private static void AssertMatches(float x, float y, float z)
    {
        float expected = MathF.FusedMultiplyAdd(x, y, z), actual = InvokeSingle(x, y, z);
        Assert.True(
            BitConverter.SingleToInt32Bits(expected) == BitConverter.SingleToInt32Bits(actual) || (float.IsNaN(expected) && float.IsNaN(actual)),
            $"{x:R} * {y:R} + {z:R}: expected {expected:R}, actual {actual:R}");
    }

    private static void AssertMatches(double x, double y, double z)
    {
        double expected = Math.FusedMultiplyAdd(x, y, z), actual = InvokeDouble(x, y, z);
        Assert.True(
            BitConverter.DoubleToInt64Bits(expected) == BitConverter.DoubleToInt64Bits(actual) || (double.IsNaN(expected) && double.IsNaN(actual)),
            $"{x:R} * {y:R} + {z:R}: expected {expected:R}, actual {actual:R}");
    }
}
