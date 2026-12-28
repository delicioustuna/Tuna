using System.Numerics;
using CsCheck;

namespace Tuna.Tests.Properties;

[Trait("Category", "Property")]
public class TrigonometricPropertyTests
{
    [Fact]
    public void SymmetryAndIdentitiesHoldForAnyMagnitude()
    {
        CheckProperties<double>(1000);
        CheckProperties<float>(120);
    }

    private static void CheckProperties<T>(int maxExponent) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var significand = Gen.Double[1, 2];
        Gen.Select(significand, Gen.Int[-40, maxExponent], Gen.Bool).Sample((m, exponent, negative) =>
        {
            T x = T.ScaleB(T.CreateTruncating(negative ? -m : m), exponent);
            T sin = XMath.Sin(x), cos = XMath.Cos(x), tan = XMath.Tan(x);
            Assert.Equal(-sin, XMath.Sin(-x));
            Assert.Equal(cos, XMath.Cos(-x));
            Assert.Equal(-tan, XMath.Tan(-x));
            Assert.InRange(sin, -T.One, T.One);
            Assert.InRange(cos, -T.One, T.One);

            T epsilon = T.BitIncrement(T.One) - T.One;
            T two = T.One + T.One;
            Assert.InRange(sin * sin + cos * cos - T.One, -two * epsilon, two * epsilon);

            // 正弦・余弦・商の丸め誤差（各 1 ulp 未満）の範囲で一致する。
            T quotient = sin / cos;
            Assert.InRange(tan - quotient, -T.Abs(quotient) * two * epsilon, T.Abs(quotient) * two * epsilon);
        }, iter: 2_000, seed: "176001760017");
    }
}
