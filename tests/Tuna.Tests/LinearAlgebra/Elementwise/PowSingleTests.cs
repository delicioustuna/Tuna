using Tuna.LinearAlgebra;
using static Tuna.XMath;

namespace Tuna.Tests.LinearAlgebra;

[Trait("LinearAlgebra", "XMath")]
public class PowSingleTests
{
    [Fact]
    public void PowRoundsMidpointsToEvenInBothDirections()
    {
        // 2^24 と 2^25 の間の奇数は、隣接する float のちょうど中点になる。
        Assert.Equal(17_373_980f, Pow(259f, 3f)); // 259³ = 17,373,979
        Assert.Equal(17_779_580f, Pow(261f, 3f)); // 261³ = 17,779,581
        Assert.Equal(-17_373_980f, Pow(-259f, 3f));
        Assert.Equal(0u, BitConverter.SingleToUInt32Bits(Pow(2f, -150f)));
        Assert.Equal(0x8000_0000u, BitConverter.SingleToUInt32Bits(Pow(-2f, -151f)));
    }

    [Fact]
    public void PowMatchesHighPrecisionReferencesAtReductionAndRangeBoundaries()
    {
        // mpmath の 100 桁の計算結果に最も近い float のビット列。
        (float X, float Y, uint Expected)[] cases =
        [
            (float.BitIncrement(1), 500_000_000, 0x6A7E76E6),
            (float.BitDecrement(1), 1_000_000_000, 0x1480C590),
            (1.0078125f, 144, 0x40444621),
            (0.6875f, 12.25f, 0x3C265866),
            (float.BitDecrement(1.375f), -7.25f, 0x3DCB888C),
            (1.375f, -7.25f, 0x3DCB8884),
            (float.MaxValue, -0.25f, 0x2F800000),
            (float.Epsilon, 0.5f, 0x1A3504F3),
            (2, -149.5f, 0x00000001),
            (2, -126.5f, 0x005A827A),
            (2, -125.5f, 0x00B504F3),
            (2, 125.5f, 0x7E3504F3),
            (2, float.BitDecrement(128), 0x7F7FFFA7),
            (2, 128, 0x7F800000),
        ];

        var x = new Vector<float>(cases.Select(c => c.X).ToArray());
        var y = new Vector<float>(cases.Select(c => c.Y).ToArray());
        var result = Pow(x, y);
        Pow(x, y, x);
        for (int i = 0; i < cases.Length; i++)
        {
            var (a, b, expected) = cases[i];
            Assert.Equal(expected, BitConverter.SingleToUInt32Bits(Pow(a, b)));
            Assert.Equal(expected, BitConverter.SingleToUInt32Bits(result[i]));
            Assert.Equal(expected, BitConverter.SingleToUInt32Bits(x[i]));
        }
    }

    [Fact]
    public void PowPreservesSpecialValuesAndSignsForScalarAndMatrixExponents()
    {
        float[] values =
        [
            float.NegativeInfinity, -float.MaxValue, -3, -2, -1, -0.5f, -float.Epsilon, -0f, 0f, float.Epsilon,
            0.5f, 1, 2, 3, 16_777_215, 16_777_216, float.MaxValue, float.PositiveInfinity, float.NaN,
            BitConverter.UInt32BitsToSingle(0x7FC12345),
        ];
        var inputs = Matrix<float>.FromColumnMajor(2, values.Length / 2, values);
        var output = new Matrix<float>(values.Length / 2, 2);
        foreach (float y in values)
        {
            Pow(inputs.T, y, output);
            for (int i = 0; i < values.Length; i++)
            {
                float x = values[i];
                uint expected = BitConverter.SingleToUInt32Bits((float)Pow((double)x, (double)y));
                Assert.Equal(expected, BitConverter.SingleToUInt32Bits(Pow(x, y)));
                Assert.Equal(expected, BitConverter.SingleToUInt32Bits(output[i / 2, i % 2]));
            }
        }
    }

    [Fact]
    public void PowAgreesWithDoubleEvaluationAcrossLogTableIntervals()
    {
        // z の 128 区間の両端とその隣の float を、異なる二進指数で検証する。
        foreach (int k in new[] { -145, -126, -1, 0, 1, 127 })
        {
            for (uint i = 0; i <= 128; i++)
            {
                float edge = float.ScaleB(BitConverter.UInt32BitsToSingle(0x3F30_0000 + (i << 16)), k);
                foreach (float x in new[] { float.BitDecrement(edge), edge, float.BitIncrement(edge) })
                {
                    foreach (float y in new[] { -3.25f, -0.875f, 0.375f, 1.25f, 63.5f })
                    {
                        float expected = (float)Pow((double)x, (double)y);
                        Assert.Equal(BitConverter.SingleToUInt32Bits(expected), BitConverter.SingleToUInt32Bits(Pow(x, y)));
                    }
                }
            }
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(16)]
    [InlineData(67)]
    [InlineData(1_000)]
    public void VectorizedPowMatchesTheScalarDefinitionForEveryLayout(int length)
    {
        var random = new Random(272 + length);
        for (int sample = 0; sample < 40; sample++)
        {
            var bases = new Vector<float>(length);
            var exponents = new Vector<float>(length);
            var strided = new Matrix<float>(3, length);
            for (int i = 0; i < length; i++)
            {
                (bases[i], exponents[i]) = Pair(random, (sample + i) % 5);
                strided[1, i] = bases[i];
            }

            float exponent = exponents[length / 2];
            var pairwise = Pow(bases, exponents);
            var constant = Pow(bases, exponent);
            Pow(strided.Row(1), exponent, strided.Row(2));
            for (int i = 0; i < length; i++)
            {
                AssertBits(Reference(bases[i], exponents[i]), Pow(bases[i], exponents[i]), bases[i], exponents[i]);
                AssertBits(Reference(bases[i], exponents[i]), pairwise[i], bases[i], exponents[i]);
                AssertBits(Reference(bases[i], exponent), constant[i], bases[i], exponent);
                AssertBits(Reference(bases[i], exponent), strided[2, i], bases[i], exponent);
            }
        }
    }

    [Fact]
    public void LogMatchesTheDoubleEvaluationAcrossTheEntireRange()
    {
        // 2^32 通りのビット列を素数の間隔で抽出し、1 の近傍と対数表の区間の境界は連続して調べる。
        for (ulong bits = 0; bits <= uint.MaxValue; bits += 40_009)
        {
            Check((uint)bits);
        }

        for (uint offset = 0; offset < 20_000; offset++)
        {
            Check(0x3F80_0000 - 10_000 + offset);
        }

        for (uint i = 0; i <= 128; i++)
        {
            Check(0x3F30_0000 + (i << 16) - 1);
            Check(0x3F30_0000 + (i << 16));
        }

        Check(0x7F7F_FFFF);
        Check(0x7F80_0000);
        Check(0xFF80_0000);
        Check(0x8000_0000);

        static void Check(uint bits)
        {
            float x = BitConverter.UInt32BitsToSingle(bits);
            AssertBits((float)Log((double)x), Log(x), x, 0);
        }
    }

    private static (float X, float Y) Pair(Random random, int kind) => kind switch
    {
        0 => (0.25f + 3.75f * random.NextSingle(), 8 * random.NextSingle() - 4),
        1 => (1 + (random.NextSingle() - 0.5f) / 64, 4_000 * random.NextSingle() - 2_000),
        2 => (40 * random.NextSingle() - 20, random.Next(-12, 13)),
        3 => (random.Next(4_096) * 0.25f, random.Next(-6, 7) * 0.5f), // 厳密な値と丸めの中点を多く含む
        _ => (BitConverter.Int32BitsToSingle(random.Next(int.MinValue, int.MaxValue)), 4 * random.NextSingle() - 2),
    };

    private static float Reference(float x, float y) => (float)Pow((double)x, (double)y);

    private static void AssertBits(float expected, float actual, float x, float y) =>
        Assert.True(BitConverter.SingleToUInt32Bits(expected) == BitConverter.SingleToUInt32Bits(actual) || (float.IsNaN(expected) && float.IsNaN(actual)),
            $"x={x:R}, y={y:R}: expected {expected:R}, actual {actual:R}");
}
