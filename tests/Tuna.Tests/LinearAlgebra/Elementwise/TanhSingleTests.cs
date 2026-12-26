using static Tuna.XMath;

namespace Tuna.Tests.LinearAlgebra;

[Trait("LinearAlgebra", "XMath")]
public class TanhSingleTests
{
    // 真値が丸めの中点に近く、軽い評価式の値をそのまま丸めると隣の float になる入力。期待値は mpmath（200 ビット）で求めた。
    [Theory]
    [InlineData(0x3D83_0593u, 0x3D82_D7E4u)]
    [InlineData(0x3DD6_8F69u, 0x3DD5_C755u)]
    [InlineData(0x3E57_5471u, 0x3E54_360Cu)]
    [InlineData(0x3F03_F9E4u, 0x3EF2_D01Fu)]
    [InlineData(0x3F97_FBC7u, 0x3F54_6B44u)]
    [InlineData(0xBD87_0EACu, 0xBD86_DCA3u)]
    [InlineData(0xBEE2_A7CDu, 0xBED4_ECC1u)]
    public void TanhRoundsCorrectlyNearMidpoints(uint x, uint expected) =>
        Assert.Equal(expected, BitConverter.SingleToUInt32Bits(Tanh(BitConverter.UInt32BitsToSingle(x))));

    [Theory]
    [InlineData(0x33FF_FFD9u, 0x3F00_0000u)]
    [InlineData(0x3903_6000u, 0x3F00_020Du)]
    [InlineData(0xBBBE_34A3u, 0x3EFF_41CBu)]
    [InlineData(0xBF44_5C3Fu, 0x3EA2_5DBCu)]
    [InlineData(0xC152_B7EFu, 0x35FF_F8B7u)]
    [InlineData(0xC1CA_E048u, 0x2D2A_89F7u)]
    [InlineData(0xC2A8_AB5Bu, 0x02A0_FC04u)]
    public void LogisticRoundsCorrectlyNearMidpoints(uint x, uint expected) =>
        Assert.Equal(expected, BitConverter.SingleToUInt32Bits(Logistic(BitConverter.UInt32BitsToSingle(x))));

    [Fact]
    public void ScalarCallsMatchTheDoubleEvaluationAcrossTheEntireRange()
    {
        // 2^32 通りのビット列を素数の間隔で抽出し、式が切り替わる境界の前後と特殊値は個別に調べる。
        for (ulong bits = 0; bits <= uint.MaxValue; bits += 40_009)
        {
            Check((uint)bits);
        }

        // 2^-12、1/16、|t| の上限（Tanh は約 43.3、Logistic は約 86.6）、Logistic の結果が非正規化数になる約 87.3 と 0 になる約 104
        foreach (float boundary in (ReadOnlySpan<float>)[1f / 4096, 1f / 16, 43.321698f, 86.643396f, 87.33655f, 103.97208f])
        {
            uint center = BitConverter.SingleToUInt32Bits(boundary);
            for (uint bits = center - 500; bits <= center + 500; bits++)
            {
                Check(bits);
                Check(bits | 0x8000_0000);
            }
        }

        foreach (uint bits in (ReadOnlySpan<uint>)[0x8000_0000, 1, 0x8000_0001, 0x007F_FFFF, 0x0080_0000, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0001, 0xFFC0_0001])
        {
            Check(bits);
        }

        static void Check(uint bits)
        {
            float x = BitConverter.UInt32BitsToSingle(bits);
            AssertBits((float)Tanh((double)x), Tanh(x), x);
            AssertBits((float)Logistic((double)x), Logistic(x), x);
        }
    }

    private static void AssertBits(float expected, float actual, float x) =>
        Assert.True(BitConverter.SingleToInt32Bits(expected) == BitConverter.SingleToInt32Bits(actual), $"x={x:R} expected={expected:R} actual={actual:R}");
}
