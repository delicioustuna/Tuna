using System.Numerics;
using static Tuna.XMath;

namespace Tuna.Tests.LinearAlgebra;

// System.Numerics.Vector<T> より Tuna.LinearAlgebra.Vector<T> を優先させるため、名前空間の内側で取り込む。
using Tuna.LinearAlgebra;

// 逆正接 Atan、2 引数の逆正接 Atan2 と偏角 Phase の精度、特別な入力、計算の経路が違う要素の混在。
// 配置と命令セットによらずビット単位で一致することは TranscendentalSimdTests で検証する。
[Trait("LinearAlgebra", "XMath")]
public class InverseTrigonometricTests
{
    private const double Saturation = 1152921504606846976; // 2^60

    // mpmath（1400 ビット）で求めた値を、最近接の double と残りの和で表したもの。
    // 入力は 0 の近く、表の刻みの中点 (2j+1)/128 とその逆数の前後、1 の前後、2^60 の前後、double の最大値、乱数。
    private static readonly (ulong X, ulong High, ulong Low)[] AtanReferences =
    [
        (0x01A56E1FC2F8F359, 0x01A56E1FC2F8F359, 0x0000000000000000), (0xBE10000000000000, 0xBE10000000000000, 0x3A35555555555555),
        (0x3E45798EE2308C3A, 0x3E45798EE2308C3A, 0xBAD9CA58CCE0BE35), (0x3FB999999999999A, 0x3FB983E282E2CC4D, 0xBC57EFE2835189C4),
        (0xBFD0000000000000, 0xBFCF5B75F92C80DD, 0xBC68AB6E3CF7AFBD), (0x3FE0000000000000, 0x3FDDAC670561BB4F, 0x3C7A2B7F222F65E2),
        (0x3FF0000000000000, 0x3FE921FB54442D18, 0x3C81A62633145C07), (0xBFF0000000000000, 0xBFE921FB54442D18, 0xBC81A62633145C07),
        (0x3FF0000000000001, 0x3FE921FB54442D19, 0x3C81A62633145C05), (0x3FEFFFFFFFFFFFFF, 0x3FE921FB54442D18, 0xBC7CB3B399D747F3),
        (0x4000000000000000, 0x3FF1B6E192EBBE44, 0x3C9B1B466A88828E), (0xC008000000000000, 0xBFF3FC176B7A8560, 0x3C4441A3BD3F1083),
        (0x4024000000000000, 0x3FF789BD2C160054, 0xBC9F45503CCAD255), (0x4059000000000000, 0x3FF8F905EB2DEF22, 0xBC9D048CEBC585FE),
        (0xC0F86A0000000000, 0xBFF921F0D7E968A8, 0xBC726EF92E389B82), (0x3F80000000000000, 0x3F7FFFD555BBBA97, 0x3C068062351FBBE6),
        (0x3F7FFFFFFFFFFFFF, 0x3F7FFFD555BBBA96, 0x3C0682622D1FDBE6), (0x3F80000000000001, 0x3F7FFFD555BBBA99, 0x3C067C62451F7BE7),
        (0x3F98000000000000, 0x3F97FEE0184A5C36, 0xBC343189FC0A354B), (0x3F98000000000001, 0x3F97FEE0184A5C37, 0xBC343A88B837BEE4),
        (0x3FEFC00000000000, 0x3FE901DB3EEEF187, 0x3C868665E5603C8F), (0x3FEFBFFFFFFFFFFF, 0x3FE901DB3EEEF187, 0xBC7373B4343D84E2),
        (0x4060000000000000, 0x3FF901FB7EEE715E, 0xBC942519FE0633D7), (0x405FFFFFFFFFFFFF, 0x3FF901FB7EEE715E, 0xBC946518FE0A33C7),
        (0x4045555555555555, 0x3FF8C1FFD3E303A7, 0x3C9B96F9D91EC92A), (0xBFF0204081020408, 0xBFE9421B699968A9, 0xBC718BDD21B0F6BC),
        (0x4340000000000000, 0x3FF921FB54442D18, 0xBC8CB3B399D747F2), (0x43B0000000000000, 0x3FF921FB54442D18, 0x3C91662633145C07),
        (0x43AFFFFFFFFFFFFF, 0x3FF921FB54442D18, 0x3C91662633145C07), (0x43B0000000000001, 0x3FF921FB54442D18, 0x3C91662633145C07),
        (0x7E37E43C8800759C, 0x3FF921FB54442D18, 0x3C91A62633145C07), (0xFFEFFFFFFFFFFFFF, 0xBFF921FB54442D18, 0xBC91A62633145C07),
        (0x3FE6A09E667F3BCD, 0x3FE3B2028082E8D4, 0x3C4564A834CD440F), (0x3FF6A09E667F3BCD, 0x3FEE91F42805715D, 0x3C6C73C7F47C50FB),
        (0x0010000000000000, 0x0010000000000000, 0x0000000000000000), (0x0000000000000063, 0x0000000000000063, 0x0000000000000000),
        (0xBFEE756D955E6A28, 0xBFE857DE4D60A592, 0xBC61E9E86F369465), (0xC0013BE5980F2760, 0xBFF22DDD020AC4A7, 0x3C8A8D9B702EDA11),
        (0xC0055FA780C8B14C, 0xBFF366FF6E5664F5, 0x3C8526E2A869E776), (0x400A7C3F3B15C50A, 0x3FF4707602B6AD2F, 0x3C955F2C380DEE9F),
        (0x3FE3F3CFDCAF68F0, 0x3FE1D74679E9B67F, 0xBC7AFA97CAA7EEF9), (0x3FF8564454890AFC, 0x3FEFA79F29013E2F, 0xBC855BBADE3D0D7A),
        (0x3FDB2A9C91B6DD80, 0x3FD9B0F90D782936, 0xBC69D6D15F1CEC2E), (0xBFEDD00E64BCB738, 0xBFE800394A68A6F4, 0xBC89E831A677644A),
        (0xC119B0C02B506805, 0xBFF921F8D684E7C7, 0x3C9E9C788A23F22F), (0xBFAF6AAB057E7A5C, 0xBFAF6098CD923780, 0x3C4FEF1A7598FDDF),
        (0xC1F428A4D81BA78F, 0xBFF921FB54377A1A, 0xBC80B92EF110EF24), (0x3E8E1001BB6C7484, 0x3E8E1001BB6C73F6, 0x3B2F9BDD4075E300),
        (0xBE5ABF38617350DA, 0xBE5ABF38617350D8, 0xBAFC56FCF4B73D7A), (0xBFA6F918C8B111FF, 0xBFA6F527A5E3BEDF, 0x3C2125AB7407F147),
        (0x415941BA5ECDC1E5, 0x3FF921FB2BB9029D, 0xBC9F0CA3385EEE7B), (0xBE2874121AE195C1, 0xBE2874121AE195C1, 0x3A830A1FBA85DA94),
    ];

    // atan2(y, x)（Phase は atan2(Im z, Re z)）。結果が非正規化数になる入力もあるので、残りは正しく丸めた値の ulp を単位とする。
    // 入力は各象限、|y| と |x| が近い組、大きさが 2^1000 を超える組や 2^-900 を下回る組、比が非常に小さい組、乱数。
    private static readonly (ulong Y, ulong X, ulong High, double LowUlps)[] PhaseReferences =
    [
        (0x4010000000000000, 0x4008000000000000, 0x3FEDAC670561BB4F, 0.4089048227156963), (0xC010000000000000, 0x4008000000000000, 0xBFEDAC670561BB4F, -0.4089048227156963),
        (0x4010000000000000, 0xC008000000000000, 0x4001B6E192EBBE44, 0.42353973773610043), (0xC010000000000000, 0xC008000000000000, 0xC001B6E192EBBE44, -0.42353973773610043),
        (0x3FF0000000000000, 0x3FF0000000000000, 0x3FE921FB54442D18, 0.27576594341502453), (0x3FF0000000000001, 0x3FF0000000000000, 0x3FE921FB54442D19, 0.2757659434150244),
        (0x3FF0000000000000, 0x3FF0000000000001, 0x3FE921FB54442D17, 0.27576594341502464), (0xC004000000000000, 0xC004000000000001, 0xC002D97C7F3321D2, -0.4068244575612684),
        (0x01A56E1FC2F8F359, 0x7E37E43C8800759C, 0x0000000000000000, 2.0240225330731062e-277), (0x81A56E1FC2F8F359, 0xFE37E43C8800759C, 0xC00921FB54442D18, -0.27576594341502453),
        (0x7E37E43C8800759C, 0x01A56E1FC2F8F359, 0x3FF921FB54442D18, 0.27576594341502453), (0x7FEAB36D48E1ACF0, 0x7FEE42D130773B76, 0x3FE722A598D15D3A, -0.12543377606813294),
        (0x800012688B70E62B, 0x000001D74124E3D1, 0xBFF789BD2C16006A, 0.458171313239157), (0x00000000000017B8, 0x01A56E1FC2F8F359, 0x3BE1B56BDDCE572C, -0.007714609495797996),
        (0x00000000000007E8, 0xC01C000000000000, 0x400921FB54442D18, 0.27576594341502453), (0x0000000000000001, 0x3FF0000000000000, 0x0000000000000001, 0.0),
        (0x16687E92154EF7AC, 0x54B249AD2594C37D, 0x01A56E1FC2F8F359, -0.3550572655210653), (0x7E64E7B4F70066E8, 0xFE67E43C8800759C, 0x400361D162E61B8B, 0.41895474505996944),
        (0x1EB67E9C127B6E74, 0x5D00CB70D24B7379, 0x01A56E1FC2F8F358, 0.4226944521669065), (0x0000000000004000, 0x0170000000000000, 0x3C30000000000000, -1.1293772630057337e-21),
        (0x3FB999999999999A, 0xBC670EF54646D497, 0x3FF921FB54442D19, -0.2738740938479259), (0xC05EC00000000000, 0x3D719799812DEA11, 0xBFF921FB54442CF4, 0.33886517341827554),
        (0xC0065DF9A15A6B2C, 0xBFDFC339ABFFD840, 0xBFFBF18E9876127A, 0.2796189627552159), (0x3FF1AD411ACC4FC0, 0xC023422C3C6193D8, 0x40083807BAF507D2, 0.15910872048149421),
        (0xC0200D6D486F138E, 0xC01C834E5B1C8A47, 0xC0026045736A8038, -0.350735261092576), (0x4020087887E66804, 0xC019C7D42176F6E3, 0x4001FBD24726455D, -0.41448889290895646),
        (0xC012ACD026D26E72, 0xC015F97FA1CD0E64, 0xC0037F5C1E11569A, -0.29752136219211966), (0xC022F4FB4EF57ED5, 0x3FF8E472E7489B20, 0xBFF6879DD3B155D6, -0.3319435078892996),
        (0xBFF4D53EF47D2130, 0x4017BA95F0771C2A, 0xBFCBA7FB5FD3CBF1, 0.3341843944008728), (0xC021B4518C7E2FE9, 0xC000166A8514F400, 0xBFFCB4F07D1C27DC, -0.02335278690234565),
    ];

    // 符号付きゼロ・無限大の組み合わせ 22 通りの (y, x, atan2(y, x))。IEEE 754 の定義（Math.Atan2 と同じ）に従う。
    private static readonly (double Y, double X, double Expected)[] Atan2SpecialCases =
    [
        (0, 0, 0), (-0.0, 0, -0.0), (0, -0.0, Math.PI), (-0.0, -0.0, -Math.PI), (0, 3, 0), (-0.0, 3, -0.0), (0, -3, Math.PI), (-0.0, -3, -Math.PI),
        (2, 0, Math.PI / 2), (2, -0.0, Math.PI / 2), (-2, 0, -Math.PI / 2), (-2, -0.0, -Math.PI / 2),
        (0, double.PositiveInfinity, 0), (-5, double.PositiveInfinity, -0.0), (5, double.NegativeInfinity, Math.PI), (-0.0, double.NegativeInfinity, -Math.PI),
        (double.PositiveInfinity, 5, Math.PI / 2), (double.NegativeInfinity, -5, -Math.PI / 2),
        (double.PositiveInfinity, double.PositiveInfinity, Math.PI / 4), (double.NegativeInfinity, double.PositiveInfinity, -Math.PI / 4),
        (double.PositiveInfinity, double.NegativeInfinity, 2.356194490192345), (double.NegativeInfinity, double.NegativeInfinity, -2.356194490192345),
    ];

    private static double Ulp(double value) => Math.ScaleB(1.0, Math.Max(value == 0 ? -1074 : Math.ILogB(value) - 52, -1074));

    private static void AssertBits(double expected, double actual, string context) =>
        Assert.True(BitConverter.DoubleToInt64Bits(expected) == BitConverter.DoubleToInt64Bits(actual),
            $"{context}: expected {expected:R}, actual {actual:R}");

    [Fact]
    public void AtanIsCorrectlyRoundedForReferenceInputs()
    {
        double[] x = AtanReferences.Select(r => BitConverter.UInt64BitsToDouble(r.X)).ToArray();
        var vector = Atan(new Vector<double>(x));
        int rows = x.Length / 2;
        var matrix = Atan(Matrix<double>.FromColumnMajor(rows, 2, x).T);
        for (int i = 0; i < x.Length; i++)
        {
            double high = BitConverter.UInt64BitsToDouble(AtanReferences[i].High), low = BitConverter.UInt64BitsToDouble(AtanReferences[i].Low);
            double error = Math.Abs((vector[i] - high - low) / Ulp(high));
            Assert.True(error < 0.5001, $"Atan({x[i]:R}) = {vector[i]:R}, reference {high:R} + {low:R}, error {error:F4} ulp");
            AssertBits(vector[i], Atan(x[i]), $"scalar Atan({x[i]:R})");
            AssertBits(vector[i], matrix[i / rows, i % rows], $"transposed matrix Atan({x[i]:R})");
        }
    }

    [Fact]
    public void SingleAtanRoundsTheDoubleResult()
    {
        var random = new Random(23);
        float[] x = Enumerable.Range(0, 20_000).Select(_ => (float)(200 * random.NextDouble() - 100))
            .Concat(Enumerable.Range(0, 20_000).Select(_ => BitConverter.Int32BitsToSingle(random.Next()))).Where(float.IsFinite)
            .Concat([float.MaxValue, float.MinValue, float.Epsilon, -float.Epsilon, 1, -1, MathF.BitIncrement(1), 128, (float)Saturation])
            .ToArray();
        var result = Atan(new Vector<float>(x));
        for (int i = 0; i < x.Length; i++)
        {
            float expected = (float)Atan((double)x[i]);
            Assert.True(BitConverter.SingleToInt32Bits(expected) == BitConverter.SingleToInt32Bits(result[i]),
                $"Atan({x[i]:R}f): expected {expected:R}, actual {result[i]:R}");
            Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(Atan(x[i])));
        }
    }

    [Fact]
    public void AtanSpecialInputsFollowIeee754()
    {
        Check<double>();
        Check<float>();

        static void Check<T>() where T : unmanaged, IFloatingPointIeee754<T>, IMinMaxValue<T>
        {
            // 7 要素にして、SIMD の本体と端数の両方で特別な入力を通す。
            T halfPi = T.CreateTruncating(Math.PI / 2);
            var cases = new (T X, T Expected)[]
            {
                (T.Zero, T.Zero), (T.NegativeZero, T.NegativeZero), (T.Epsilon, T.Epsilon), (-T.Epsilon, -T.Epsilon),
                (T.PositiveInfinity, halfPi), (T.NegativeInfinity, -halfPi), (T.CreateTruncating(Saturation), halfPi),
                (T.MaxValue, halfPi), (T.MinValue, -halfPi), (T.One, T.CreateTruncating(Math.PI / 4)), (-T.One, -T.CreateTruncating(Math.PI / 4)),
            };
            foreach (var (x, expected) in cases)
            {
                Assert.All(Atan(new Vector<T>(Enumerable.Repeat(x, 7).ToArray())).ToArray().Append(Atan(x)), y =>
                {
                    Assert.Equal(expected, y);
                    Assert.Equal(T.IsNegative(expected), T.IsNegative(y));
                });
            }

            Assert.True(T.IsNaN(Atan(T.NaN)));
            Assert.All(Atan(new Vector<T>(Enumerable.Repeat(T.NaN, 7).ToArray())).ToArray(), y => Assert.True(T.IsNaN(y)));
        }
    }

    // NaN・無限大・2^60 を超える値と、表引きの式で計算する値が同じ SIMD レジスタに入っても、要素ごとの結果は変わらない。
    [Fact]
    public void AtanElementsAreIndependentAcrossInputKinds()
    {
        double[] values =
        [
            0.5, -1, Saturation, Math.BitIncrement(Saturation), -1e300, double.PositiveInfinity, double.NaN, -0.0,
            double.Epsilon, 1.0 / 128, 3, double.MinValue, 1e-310,
        ];
        for (int start = 0; start < values.Length; start++)
        {
            for (int length = 1; length <= 19; length++)
            {
                double[] x = Enumerable.Range(0, length).Select(i => values[(start + 3 * i) % values.Length]).ToArray();
                var result = Atan(new Vector<double>(x));
                var single = Atan(new Vector<float>(x.Select(v => (float)v).ToArray()));
                for (int i = 0; i < length; i++)
                {
                    AssertBits(Atan(x[i]), result[i], $"Atan({x[i]:R}) length {length} [{i}]");
                    Assert.Equal(BitConverter.SingleToInt32Bits(Atan((float)x[i])), BitConverter.SingleToInt32Bits(single[i]));
                }
            }
        }
    }

    [Fact]
    public void OtherElementTypesUseTheirOwnAtan()
    {
        Half[] x = [(Half)0.5, (Half)(-3.25), Half.NegativeZero, Half.MaxValue];
        Half[] expected = x.Select(Half.Atan).ToArray();
        Assert.Equal(expected, Atan(new Vector<Half>(x)).ToArray());
        Assert.Equal(expected, x.Select(v => Atan(v)));
    }

    // 2 つのベクトル・転置した行列・片方をスカラーにしたオーバーロード・値を 1 組渡すオーバーロードが、同じビットになる。
    [Fact]
    public void Atan2IsCorrectlyRoundedForReferenceInputs()
    {
        double[] y = PhaseReferences.Select(r => BitConverter.UInt64BitsToDouble(r.Y)).ToArray();
        double[] x = PhaseReferences.Select(r => BitConverter.UInt64BitsToDouble(r.X)).ToArray();
        var vector = Atan2(new Vector<double>(y), new Vector<double>(x));
        int rows = y.Length / 2;
        var matrix = Atan2(Matrix<double>.FromColumnMajor(rows, 2, y).T, Matrix<double>.FromColumnMajor(rows, 2, x).T);
        for (int i = 0; i < y.Length; i++)
        {
            double high = BitConverter.UInt64BitsToDouble(PhaseReferences[i].High);
            double error = Math.Abs((vector[i] - high) / Ulp(high) - PhaseReferences[i].LowUlps);
            Assert.True(error < 0.5001, $"Atan2({y[i]:R}, {x[i]:R}) = {vector[i]:R}, reference {high:R}, error {error:F4} ulp");
            AssertBits(vector[i], Atan2(y[i], x[i]), $"scalar Atan2({y[i]:R}, {x[i]:R})");
            AssertBits(vector[i], matrix[i / rows, i % rows], $"transposed matrix Atan2({y[i]:R}, {x[i]:R})");
            AssertBits(vector[i], Atan2(new Vector<double>(Enumerable.Repeat(y[i], 11).ToArray()), x[i])[10], $"Atan2(vector, {x[i]:R})");
            AssertBits(vector[i], Atan2(y[i], new Vector<double>(Enumerable.Repeat(x[i], 11).ToArray()))[10], $"Atan2({y[i]:R}, vector)");
        }
    }

    [Fact]
    public void Atan2SpecialInputsFollowIeee754()
    {
        Check<double>();
        Check<float>();

        static void Check<T>() where T : unmanaged, IFloatingPointIeee754<T>
        {
            // 19 要素にして、SIMD の本体と端数の両方で特別な入力を通す。
            foreach (var (yValue, xValue, expectedValue) in Atan2SpecialCases)
            {
                T y = T.CreateTruncating(yValue), x = T.CreateTruncating(xValue), expected = T.CreateTruncating(expectedValue);
                Assert.Equal(expectedValue, Math.Atan2(yValue, xValue));
                var ys = new Vector<T>(Enumerable.Repeat(y, 19).ToArray());
                var xs = new Vector<T>(Enumerable.Repeat(x, 19).ToArray());
                var results = Atan2(ys, xs).ToArray().Concat(Atan2(ys, x).ToArray()).Concat(Atan2(y, xs).ToArray()).Append(Atan2(y, x));
                Assert.All(results, z =>
                {
                    Assert.Equal(expected, z);
                    Assert.Equal(T.IsNegative(expected), T.IsNegative(z));
                });
            }

            T one = T.One, inf = T.PositiveInfinity, nan = T.NaN;
            foreach (var (y, x) in new[] { (nan, one), (one, nan), (inf, nan), (nan, inf), (nan, T.Zero), (nan, nan) })
            {
                var ys = new Vector<T>(Enumerable.Repeat(y, 19).ToArray());
                var xs = new Vector<T>(Enumerable.Repeat(x, 19).ToArray());
                Assert.All(Atan2(ys, xs).ToArray().Append(Atan2(y, x)), z => Assert.True(T.IsNaN(z), $"Atan2({y}, {x})"));
            }
        }
    }

    [Fact]
    public void SingleAtan2RoundsTheDoubleResult()
    {
        var random = new Random(31);
        float Draw() => random.Next(3) switch
        {
            0 => (float)(200 * random.NextDouble() - 100),
            1 => (float)((random.Next(2) == 0 ? -1 : 1) * Math.Pow(10, 80 * random.NextDouble() - 40)),
            _ => BitConverter.Int32BitsToSingle(random.Next() * (random.Next(2) == 0 ? -1 : 1)),
        };
        var pairs = Enumerable.Range(0, 20_000).Select(_ => (Y: Draw(), X: Draw())).Where(p => float.IsFinite(p.Y) && float.IsFinite(p.X))
            .Concat(new (float Y, float X)[] { (float.MaxValue, float.Epsilon), (float.Epsilon, float.MaxValue), (-float.Epsilon, -float.MaxValue), (1, MathF.BitIncrement(1)), (float.MaxValue, float.MaxValue) })
            .ToArray();
        var y = new Vector<float>(pairs.Select(p => p.Y).ToArray());
        var x = new Vector<float>(pairs.Select(p => p.X).ToArray());
        var result = Atan2(y, x);
        for (int i = 0; i < pairs.Length; i++)
        {
            float expected = (float)Atan2((double)y[i], (double)x[i]);
            Assert.True(BitConverter.SingleToInt32Bits(expected) == BitConverter.SingleToInt32Bits(result[i]),
                $"Atan2({y[i]:R}f, {x[i]:R}f): expected {expected:R}, actual {result[i]:R}");
            Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(Atan2(y[i], x[i])));
        }
    }

    // 倍率を掛けて計算する組・特別な入力と、表引きの式で計算する組が同じ SIMD レジスタに入っても、要素ごとの結果は変わらない。
    // 片方をスカラーにしたオーバーロード、列が連続しない行列（1 要素ずつの経路）、インプレース操作、演算子構造体とも一致する。
    [Fact]
    public void Atan2ElementsAreIndependentAcrossInputKinds()
    {
        (double Y, double X)[] values =
        [
            (4, 3), (1e-300, 1e305), (1e-310, -1e-300), (-0.0, 0), (0, -0.0), (1, double.NaN), (1e-20, -2),
            (double.PositiveInfinity, double.NegativeInfinity), (-1.7e308, 1.5e308), (-7, -7), (1, 5e-324), (1e-300, 1), (3e-280, 2e-280),
        ];
        for (int start = 0; start < values.Length; start++)
        {
            for (int length = 1; length <= 19; length++)
            {
                var pairs = Enumerable.Range(0, length).Select(i => values[(start + 3 * i) % values.Length]).ToArray();
                double[] y = pairs.Select(p => p.Y).ToArray(), x = pairs.Select(p => p.X).ToArray();
                var result = Atan2(new Vector<double>(y), new Vector<double>(x));
                var single = Atan2(new Vector<float>(y.Select(v => (float)v).ToArray()), new Vector<float>(x.Select(v => (float)v).ToArray()));
                var operatorResult = Zip<double, Operators.Atan2<double>>(new Vector<double>(y), new Vector<double>(x));
                var storage = new Matrix<double>(4, length);
                for (int j = 0; j < length; j++)
                {
                    storage[1, j] = y[j];
                    storage[3, j] = x[j];
                }

                var strided = Atan2(((ReadOnlyMatrixSpan<double>)storage).Row(1), ((ReadOnlyMatrixSpan<double>)storage).Row(3));
                var withX = Atan2(new Vector<double>(y), x[0]);
                var withY = Atan2(y[0], new Vector<double>(x));
                var inPlaceWithX = new Vector<double>(y);
                InPlace.Atan2(inPlaceWithX, x[0]);
                var inPlaceWithY = new Vector<double>(x);
                InPlace.Atan2(y[0], inPlaceWithY);
                for (int i = 0; i < length; i++)
                {
                    double expected = Atan2(y[i], x[i]);
                    AssertBits(expected, result[i], $"Atan2({y[i]:R}, {x[i]:R}) length {length} [{i}]");
                    AssertBits(expected, operatorResult[i], $"Zip Atan2({y[i]:R}, {x[i]:R}) length {length} [{i}]");
                    AssertBits(expected, strided[i], $"strided Atan2({y[i]:R}, {x[i]:R}) length {length} [{i}]");
                    AssertBits(Atan2(y[i], x[0]), withX[i], $"Atan2({y[i]:R}, scalar {x[0]:R}) length {length} [{i}]");
                    AssertBits(Atan2(y[i], x[0]), inPlaceWithX[i], $"InPlace.Atan2({y[i]:R}, scalar {x[0]:R}) length {length} [{i}]");
                    AssertBits(Atan2(y[0], x[i]), withY[i], $"Atan2(scalar {y[0]:R}, {x[i]:R}) length {length} [{i}]");
                    AssertBits(Atan2(y[0], x[i]), inPlaceWithY[i], $"InPlace.Atan2(scalar {y[0]:R}, {x[i]:R}) length {length} [{i}]");
                    Assert.Equal(BitConverter.SingleToInt32Bits(Atan2((float)y[i], (float)x[i])), BitConverter.SingleToInt32Bits(single[i]));
                }
            }
        }
    }

    [Fact]
    public void OtherElementTypesUseTheirOwnAtan2()
    {
        Half[] y = [(Half)0.5, (Half)(-3.25), Half.NegativeZero, Half.MaxValue];
        Half[] x = [(Half)2, (Half)(-1), (Half)(-1), Half.Epsilon];
        Half[] expected = y.Zip(x, Half.Atan2).ToArray();
        Assert.Equal(expected, Atan2(new Vector<Half>(y), new Vector<Half>(x)).ToArray());
        Assert.Equal(expected, y.Zip(x, (a, b) => Atan2(a, b)));
    }

    [Fact]
    public void PhaseIsCorrectlyRoundedForReferenceInputs()
    {
        var z = PhaseReferences.Select(r => new Complex(BitConverter.UInt64BitsToDouble(r.X), BitConverter.UInt64BitsToDouble(r.Y))).ToArray();
        var result = Phase(new Vector<Complex>(z));
        for (int i = 0; i < z.Length; i++)
        {
            double high = BitConverter.UInt64BitsToDouble(PhaseReferences[i].High);
            double error = Math.Abs((result[i] - high) / Ulp(high) - PhaseReferences[i].LowUlps);
            Assert.True(error < 0.5001, $"Phase({z[i]}) = {result[i]:R}, reference {high:R}, error {error:F4} ulp");
        }
    }

    // 実部と虚部の符号付きゼロ・無限大・NaN の組み合わせは、IEEE 754 の atan2 の定義（Complex.Phase と同じ）に従う。
    [Fact]
    public void PhaseSpecialInputsFollowIeee754()
    {
        double pi = Math.PI, half = Math.PI / 2, quarter = Math.PI / 4, threeQuarters = 2.356194490192345;
        double inf = double.PositiveInfinity;
        var cases = new (double Real, double Imaginary, double Expected)[]
        {
            (0, 0, 0), (0, -0.0, -0.0), (-0.0, 0, pi), (-0.0, -0.0, -pi), (3, 0, 0), (3, -0.0, -0.0), (-3, 0, pi), (-3, -0.0, -pi),
            (0, 2, half), (-0.0, 2, half), (0, -2, -half), (-0.0, -2, -half),
            (inf, 0, 0), (inf, -5, -0.0), (-inf, 5, pi), (-inf, -0.0, -pi), (5, inf, half), (-5, -inf, -half),
            (inf, inf, quarter), (inf, -inf, -quarter), (-inf, inf, threeQuarters), (-inf, -inf, -threeQuarters),
        };
        foreach (var (real, imaginary, expected) in cases)
        {
            var z = new Complex(real, imaginary);
            AssertBits(expected, z.Phase, $"Complex.Phase({z})");
            Assert.All(Phase(new Vector<Complex>(Enumerable.Repeat(z, 19).ToArray())).ToArray(), y => AssertBits(expected, y, $"Phase({z})"));
        }

        foreach (var z in new[] { new Complex(double.NaN, 1), new Complex(1, double.NaN), new Complex(inf, double.NaN), new Complex(double.NaN, double.NaN) })
        {
            Assert.All(Phase(new Vector<Complex>(Enumerable.Repeat(z, 19).ToArray())).ToArray(), y => Assert.True(double.IsNaN(y), $"Phase({z})"));
        }
    }

    // 有限の入力では Complex.Phase（Math.Atan2）と最後の 1 ビットまでしか違わない。
    [Fact]
    public void PhaseStaysWithinOneUlpOfComplexPhase()
    {
        var random = new Random(29);
        double Draw() => random.Next(3) switch
        {
            0 => 200 * random.NextDouble() - 100,
            1 => (random.Next(2) == 0 ? -1 : 1) * Math.Pow(10, 600 * random.NextDouble() - 300),
            _ => BitConverter.Int64BitsToDouble(random.NextInt64()),
        };
        var z = Enumerable.Range(0, 20_000).Select(_ => new Complex(Draw(), Draw())).Where(c => double.IsFinite(c.Real) && double.IsFinite(c.Imaginary)).ToArray();
        var result = Phase(new Vector<Complex>(z));
        int same = 0;
        for (int i = 0; i < z.Length; i++)
        {
            double expected = z[i].Phase;
            long distance = Math.Abs(BitConverter.DoubleToInt64Bits(expected) - BitConverter.DoubleToInt64Bits(result[i]));
            Assert.True(distance <= 1 && double.IsNegative(expected) == double.IsNegative(result[i]),
                $"Phase({z[i]}): Complex.Phase {expected:R}, actual {result[i]:R}");
            same += distance == 0 ? 1 : 0;
        }

        Assert.True(same >= 0.99 * z.Length, $"only {same} of {z.Length} results equal Complex.Phase");
    }

    // 倍率を掛けて計算する組・特別な入力と、表引きの式で計算する組が同じ SIMD レジスタに入っても、要素ごとの結果は変わらない。
    // 列が連続しない行列（1 要素ずつの経路）とも一致する。
    [Fact]
    public void PhaseElementsAreIndependentAcrossInputKinds()
    {
        Complex[] values =
        [
            new(3, 4), new(1e305, 1e-300), new(-1e-300, 1e-310), new(0, -0.0), new(-0.0, 0), new(double.NaN, 1), new(-2, 1e-20),
            new(double.NegativeInfinity, double.PositiveInfinity), new(1.5e308, -1.7e308), new(-7, -7), new(5e-324, 1), new(1, 1e-300), new(2e-280, 3e-280),
        ];
        for (int start = 0; start < values.Length; start++)
        {
            for (int length = 1; length <= 19; length++)
            {
                var z = Enumerable.Range(0, length).Select(i => values[(start + 3 * i) % values.Length]).ToArray();
                var result = Phase(new Vector<Complex>(z));
                var storage = new Matrix<Complex>(2, length);
                for (int j = 0; j < length; j++)
                {
                    storage[1, j] = z[j];
                }

                var strided = Phase(((ReadOnlyMatrixSpan<Complex>)storage).Row(1));
                for (int i = 0; i < length; i++)
                {
                    double expected = Phase(new Vector<Complex>([z[i]]))[0];
                    AssertBits(expected, result[i], $"Phase({z[i]}) length {length} [{i}]");
                    AssertBits(expected, strided[i], $"strided Phase({z[i]}) length {length} [{i}]");
                }
            }
        }
    }
}
