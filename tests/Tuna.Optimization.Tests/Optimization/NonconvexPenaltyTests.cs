using System.Numerics;
using Tuna.LinearAlgebra;
using Tuna.Optimization.Proximal;
using static Tuna.Tests.Optimization.GradientTestFunctions;

namespace Tuna.Tests.Optimization;

[Trait("Optimization", "Proximal")]
public class NonconvexPenaltyTests
{
    // 各罰則と、近接写像の場合分けの境界（MCP は t = γ、SCAD は t = a − 1 と a + 1、Capped L1 は tλ = 2θ）とその前後を含むステップ幅
    public static TheoryData<string, double> PenaltySteps
    {
        get
        {
            var data = new TheoryData<string, double>();
            foreach (double t in new[] { 0.05, 0.3, 1.0, 2.4999, Math.BitDecrement(2.5), 2.5, 2.5001, 4.0, 30.0 })
            {
                data.Add("Mcp", t);
            }

            foreach (double t in new[] { 0.05, 0.2, 1.0, 2.6999, Math.BitDecrement(2.7), 2.7, 2.7001, 3.5, 4.6999, 4.7, 4.7001, 6.0, 40.0 })
            {
                data.Add("Scad", t);
            }

            foreach (double t in new[] { 0.05, 0.5, 2.0, 4.7999, 4.8, 4.8001, 10.0, 50.0 })
            {
                data.Add("CappedL1", t);
            }

            return data;
        }
    }

    private static (IProximalOperator Operator, Func<double, double> Rho) Penalty(string name) => name switch
    {
        // λ = 0.8, γ = 2.5
        "Mcp" => (new McpPenalty(0.8, 2.5), z => z <= 2.0 ? 0.8 * z - z * z / 5.0 : 0.8),

        // λ = 0.6, a = 3.7（ρ は Fan & Li の式そのもの）
        "Scad" => (new ScadPenalty(0.6, 3.7), z => z <= 0.6 ? 0.6 * z
            : z <= 3.7 * 0.6 ? (2 * 3.7 * 0.6 * z - z * z - 0.36) / (2 * 2.7)
            : 4.7 * 0.36 / 2),

        // λ = 0.5, θ = 1.2
        "CappedL1" => (new CappedL1Penalty(0.5, 1.2), z => 0.5 * Math.Min(z, 1.2)),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    [Theory]
    [MemberData(nameof(PenaltySteps))]
    public void ProximalPointIsAGlobalMinimizerOfTheScalarProblem(string name, double t)
    {
        // 1 次元の φ(x) = ρ(|x|) + (x − v)²/(2t) を格子で総当たりし、最良の格子点の近くをさらに細かい格子で探して、
        // 近接写像の値がどの点より小さいかを確かめる。大域最小値との一致は丸め誤差の範囲（相対 1e-12）で求める。
        // t → γ⁻ や t → (a − 1)⁻ のほぼ垂直なランプでは φ がほぼ平らになり、最小解の位置そのものは丸めで大きく動きうるため、位置は比べない
        var (h, rho) = Penalty(name);
        var random = new Random(name.Length * 1000 + (int)(t * 100));
        var v = Enumerable.Range(0, 80).Select(_ => 12 * random.NextDouble() - 6).ToArray();
        var p = new double[v.Length];
        h.Apply(v, t, p);
        for (int k = 0; k < v.Length; k++)
        {
            double Phi(double x) => rho(Math.Abs(x)) + (x - v[k]) * (x - v[k]) / (2 * t);
            double best = Phi(p[k]);
            double range = Math.Abs(v[k]) + 1, width = 2 * range / 2000, center = 0;
            for (int i = 0; i <= 2000; i++)
            {
                double x = -range + i * width;
                center = Phi(x) < Phi(center) ? x : center;
                Assert.True(best <= Phi(x) + 1e-12 * (1 + Math.Abs(best)), $"{name}, t={t}, v={v[k]}: prox {p[k]} (φ={best}) loses to {x} (φ={Phi(x)})");
            }

            for (int i = 0; i <= 2000; i++)
            {
                double x = center + (i - 1000) * width / 500;
                Assert.True(best <= Phi(x) + 1e-12 * (1 + Math.Abs(best)), $"{name}, t={t}, v={v[k]}: prox {p[k]} (φ={best}) loses to {x} (φ={Phi(x)})");
            }

            // 近接写像は符号を保ち、絶対値を縮める
            Assert.True(p[k] * v[k] >= 0 && Math.Abs(p[k]) <= Math.Abs(v[k]), $"{name}, t={t}, v={v[k]}: prox {p[k]}");
        }
    }

    [Theory]
    [InlineData("Mcp")]
    [InlineData("Scad")]
    [InlineData("CappedL1")]
    public void EvaluateMatchesTheDefinition(string name)
    {
        var (h, rho) = Penalty(name);
        var x = RandomVector(41, 3, scale: 5).ToArray();
        x[0] = 0;
        x[1] = double.PositiveInfinity;
        double expected = x.Sum(a => rho(Math.Abs(a)));
        Assert.Equal(expected, h.Evaluate(x), 1e-12 * expected);

        // 1 つおきに並べたビューでも同じ値
        var strided = new double[2 * x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            strided[2 * i] = x[i];
            strided[2 * i + 1] = double.NaN;
        }

        Assert.Equal(h.Evaluate(x), h.Evaluate(new ReadOnlyVectorSpan<double>(strided, [(nint)x.Length], [(nint)2])));
        Assert.True(double.IsNaN(h.Evaluate(new[] { 1.0, double.NaN })));
        Assert.False(h.IsConvex);
    }

    [Fact]
    public void ClosedFormsAndTiesTakeTheSparseSide()
    {
        // しきい値ちょうどの点では、最小解が 2 つになるときに絶対値の小さい方を返す
        var mcp = new McpPenalty(1, 3);
        Assert.Equal([0.0, 1.5, -1.5, 4.0], Prox(mcp, 1, [0.5, 2, -2, 4]));
        var hardMcp = new McpPenalty(1, 4);
        Assert.Equal([0.0, 0.0, 4.5, 0.0, 6.5], Prox(hardMcp, 4, [3, -4, 4.5, 0, 6.5]));   // t = γ: しきい値 4
        Assert.Equal([0.0, 0.0, 6.000000000000001], Prox(hardMcp, 9, [5.9, 6, 6.000000000000001]));   // しきい値 λ√(tγ) = 6

        var scad = new ScadPenalty(1, 3.7);
        Assert.Equal([0.0, 0.5, 4.4 / 1.7, 5.0], Prox(scad, 1, [0.5, 1.5, 3, 5]), new ToleranceComparer(1e-15));
        Assert.Equal([0.5, 0.85, 3.9, -0.85], Prox(scad, 3, [3.5, 3.85, 3.9, -3.85]), new ToleranceComparer(1e-15));   // 不連続点 (a + 1 + t)λ/2 = 3.85
        Assert.Equal([0.0, 0.0, 8.5], Prox(new ScadPenalty(1, 3), 16, [7.5, 8, 8.5]));   // しきい値 λ√((a + 1)t) = 8

        // t = a − 1 の直前ではランプ ((1 + t)λ, aλ] がほぼ垂直になる。(1 + t)λ が丸めで aλ = 3 になっても、ランプ上端の v = 3 は 3 のまま
        double nearlyVertical = Math.BitDecrement(2.0);
        Assert.Equal([3.0, -3.0, 3.5, 0.9999999999999998], Prox(new ScadPenalty(1, 3), nearlyVertical, [3, -3, 3.5, 2.9999999999999996]));   // 3 − 2⁻⁵¹ は (1 + t)λ = 3 − 2⁻⁵² より小さいので軟しきい値

        var capped = new CappedL1Penalty(1, 2);
        Assert.Equal([0.0, 1.0, 1.5, 2.6], Prox(capped, 1, [0.7, 2, 2.5, 2.6]));   // 不連続点 θ + tλ/2 = 2.5
        Assert.Equal([0.0, 0.0, 6.5], Prox(capped, 9, [5.5, 6, 6.5]));   // しきい値 √(2tλθ) = 6

        // λ = 0 は恒等写像
        foreach (IProximalOperator h in new IProximalOperator[] { new McpPenalty(0, 2), new ScadPenalty(0, 3), new CappedL1Penalty(0, 1) })
        {
            foreach (double t in new[] { 0.1, 1.5, 100.0 })
            {
                Assert.Equal([-3.0, 0.0, 1e-300, 7.0], Prox(h, t, [-3, 0, 1e-300, 7]));
            }
        }
    }

    [Fact]
    public void SimdAndScalarPathsAgreeBitForBit()
    {
        // 連続領域（SIMD の本体と端数）と 1 つおきのビュー（スカラー）、インプレースでビット単位に一致する。しきい値ちょうどの値と特殊値も混ぜる
        var penalties = new (IProximalOperator Operator, double[] Steps, double[] Edges)[]
        {
            (new McpPenalty(0.8, 2.5), [0.3, 2.5, 2.5 - 1e-12, 9.0], [0.24, 2.0, 0.8 * Math.Sqrt(9.0 * 2.5)]),
            (new ScadPenalty(0.6, 3.7), [0.2, 2.7 - 1e-13, 2.7, 3.5, 4.7, 9.0], [0.12, 0.72, 2.22, 0.5 * (4.7 + 3.5) * 0.6]),
            (new CappedL1Penalty(0.5, 1.2), [0.5, 4.8, 9.0], [0.25, 1.45, Math.Sqrt(9.0) * Math.Sqrt(0.5) * Math.Sqrt(2.4)]),
        };
        double[] specials = [0.0, -0.0, double.PositiveInfinity, double.NegativeInfinity, double.NaN, double.Epsilon, -double.Epsilon, double.MaxValue, -double.MaxValue, 1e-310];
        var random = new Random(17);
        foreach (var (h, steps, edges) in penalties)
        {
            foreach (int n in new[] { 1, 3, 8, 37, 103 })
            {
                var v = Enumerable.Range(0, n).Select(_ => 10 * random.NextDouble() - 5).ToArray();
                for (int k = 0; k < n; k += 3)
                {
                    v[k] = random.Next(3) switch
                    {
                        0 => specials[random.Next(specials.Length)],
                        1 => (random.Next(2) == 0 ? 1 : -1) * edges[random.Next(edges.Length)],
                        _ => (random.Next(2) == 0 ? 1 : -1) * double.BitIncrement(edges[random.Next(edges.Length)]),
                    };
                }

                foreach (double t in steps)
                {
                    var dense = new double[n];
                    h.Apply(v, t, dense);
                    var source = new double[2 * n];
                    var target = new double[2 * n];
                    for (int i = 0; i < n; i++)
                    {
                        source[2 * i] = v[i];
                    }

                    h.Apply(new ReadOnlyVectorSpan<double>(source, [(nint)n], [(nint)2]), t, new VectorSpan<double>(target, [(nint)n], [(nint)2]));
                    var inPlace = (double[])v.Clone();
                    h.Apply(inPlace, t, inPlace);
                    for (int i = 0; i < n; i++)
                    {
                        Assert.Equal(BitConverter.DoubleToInt64Bits(dense[i]), BitConverter.DoubleToInt64Bits(target[2 * i]));
                        Assert.Equal(BitConverter.DoubleToInt64Bits(dense[i]), BitConverter.DoubleToInt64Bits(inPlace[i]));
                        Assert.True(double.IsNaN(v[i]) ? double.IsNaN(dense[i]) : Math.Abs(dense[i]) <= Math.Abs(v[i]), $"{h.GetType().Name}, t={t}, v={v[i]}: {dense[i]}");
                    }
                }
            }
        }
    }

    [Fact]
    public void ConvexityIsReportedAndSolversForConvexProblemsRejectNonconvexPenalties()
    {
        Assert.True(((IProximalOperator)new L1Penalty(1)).IsConvex);
        Assert.True(((IProximalOperator)new BoxConstraint([0.0], [1.0])).IsConvex);
        Assert.False(new McpPenalty(1, 3).IsConvex);
        Assert.False(new ScadPenalty(1, 3.7).IsConvex);
        Assert.False(new CappedL1Penalty(1, 1).IsConvex);

        var f = new LeastSquaresObjective(ProximalOperatorTests.RandomMatrix(6, 3, 1), RandomVector(6, 2));
        var mcp = new McpPenalty(0.1, 3);
        Assert.Throws<ArgumentException>("proximal", () => new Fista().Minimize(f, mcp, new double[3]));
        Assert.Throws<ArgumentException>("proximal", () => new Fista().Minimize((x, g) => 0, new ScadPenalty(0.1, 3.7), new double[3]));
        Assert.Throws<ArgumentException>("g", () => new Admm().Minimize(f, mcp, new double[3]));
        Assert.Throws<ArgumentException>("f", () => new Admm().Minimize(new CappedL1Penalty(0.1, 1), new L1Penalty(0.1), new double[3]));
        var subproblem = new QuadraticAdmmSubproblem(Matrix<double>.Identity(3), new double[3], Matrix<double>.Identity(3));
        Assert.Throws<ArgumentException>("g", () => new Admm().Minimize(subproblem, mcp, new double[3]));
    }

    [Fact]
    public void ConstructorsAndApplyValidateArguments()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new McpPenalty(-1, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => new McpPenalty(1, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new McpPenalty(1, double.PositiveInfinity));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ScadPenalty(double.NaN, 3.7));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ScadPenalty(1, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ScadPenalty(1, double.PositiveInfinity));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CappedL1Penalty(1, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CappedL1Penalty(double.PositiveInfinity, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new McpPenalty(1, 3).Apply(new double[2], 0, new double[2]));
        foreach (IProximalOperator h in new IProximalOperator[] { new McpPenalty(0, 3), new ScadPenalty(0, 3.7), new CappedL1Penalty(0, 1), new L1Penalty(1), new NonNegativeConstraint() })
        {
            Assert.Throws<ArgumentOutOfRangeException>("step", () => h.Apply(new double[2], double.PositiveInfinity, new double[2]));
            Assert.Throws<ArgumentOutOfRangeException>("step", () => h.Apply(new double[2], double.NaN, new double[2]));
        }

        Assert.Throws<ArgumentException>(() => new ScadPenalty(1, 3.7).Apply(new double[2], 1, new double[3]));

        var scad = new ScadPenalty(0.5, 3.7);
        Assert.Equal((0.5, 3.7), (scad.Lambda, scad.A));
        var mcp = new McpPenalty(0.5, 3);
        Assert.Equal((0.5, 3.0), (mcp.Lambda, mcp.Gamma));
        var capped = new CappedL1Penalty(0.5, 2);
        Assert.Equal((0.5, 2.0), (capped.Lambda, capped.Theta));
    }

    [Fact]
    public void ExtremeMagnitudesScaleExactly()
    {
        // ρ(c·z) は λ（Capped L1 では θ も）を c 倍した罰則で c² 倍になるので、prox(c·v) = c·prox(v)。c が 2 の偶数乗なら丸めも含めて厳密に成り立つ。
        // 極大・極小の値でもしきい値の計算がオーバーフローやアンダーフローで崩れないことを確かめる
        var v = RandomVector(64, 23, scale: 6).ToArray();
        foreach (int exponent in new[] { 1000, -1000 })
        {
            double c = Math.ScaleB(1, exponent);
            var scaled = v.Select(a => a * c).ToArray();
            var cases = new (IProximalOperator Plain, IProximalOperator Scaled)[]
            {
                (new McpPenalty(0.8, 2.5), new McpPenalty(0.8 * c, 2.5)),
                (new ScadPenalty(0.6, 3.7), new ScadPenalty(0.6 * c, 3.7)),
                (new CappedL1Penalty(0.5, 1.2), new CappedL1Penalty(0.5 * c, 1.2 * c)),
            };
            foreach (var (plain, large) in cases)
            {
                foreach (double t in new[] { 0.3, Math.BitDecrement(2.5), 2.6, Math.BitDecrement(2.7), 3.5, 5.0, 40.0 })
                {
                    var expected = Prox(plain, t, v).Select(a => a * c).ToArray();
                    Assert.Equal(expected, Prox(large, t, scaled));
                }
            }
        }

        // θ > MaxValue / 2 や tλ のオーバーフローでも分岐を誤らない
        double max = double.MaxValue;
        Assert.Equal([2.0, -2.0, max], Prox(new CappedL1Penalty(1, max), 1, [3, -3, max]));
        Assert.Equal([0.0, 0.5 * max], Prox(new CappedL1Penalty(max, max), 0.5, [0.25 * max, max]));
        Assert.Equal([0.0, 0.0], Prox(new CappedL1Penalty(max, max), 1.5, [1, max]));
        Assert.Equal([0.0, 0.0], Prox(new CappedL1Penalty(max, max), 2, [1, max]));   // しきい値 √(2tλθ) = 2·MaxValue
        Assert.Equal([0.0, 4e4, 1e100, max], Prox(new CappedL1Penalty(max, 1e-300), 4, [3e4, 4e4, 1e100, max]));   // しきい値 √(2tλθ) ≈ 3.79e4
        Assert.Equal([0.0, 1e300], Prox(new CappedL1Penalty(max, 1e-300), max, [1e150, 1e300]));   // しきい値 √(2tλθ) ≈ 2.54e158

        // γ や a が極大でも、ランプの傾き γ/(γ − t)、(a − 1)/(a − 1 − t) の計算がオーバーフローしない
        Assert.Equal([2.0, 9999999999.0, max], Prox(new McpPenalty(1, 1e300), 1, [3, 1e10, max]));
        Assert.Equal([0.0, 2e4, 1e150, max], Prox(new McpPenalty(1e-300, 1e300), max, [1e4, 2e4, 1e150, max]));   // しきい値 λ√(tγ) ≈ 1.34e4
        Assert.Equal([0.5, 2.0, 1e300, max], Prox(new ScadPenalty(1, max), 1, [1.5, 3, 1e300, max]));
        Assert.Equal([0.0, 2e8, max], Prox(new ScadPenalty(1e-300, max), max, [1e8, 2e8, max]));   // しきい値 λ√((a + 1)t) ≈ 1.80e8
    }

    [Fact]
    public void ApplyAndEvaluateDoNotAllocate()
    {
        // 連続・インプレース・1 つおきのビューのどの経路でも、Apply と Evaluate はヒープに割り当てない
        var penalties = new IProximalOperator[] { new McpPenalty(0.8, 2.5), new ScadPenalty(0.6, 3.7), new CappedL1Penalty(0.5, 1.2) };
        double[] steps = [0.3, 3.0, 40.0];
        var v = RandomVector(103, 29, scale: 6).ToArray();
        var destination = new double[v.Length];
        var strided = new double[2 * v.Length];
        for (int i = 0; i < v.Length; i++)
        {
            strided[2 * i] = v[i];
        }

        double sum = Run(penalties, steps, v, destination, strided);
        long before = GC.GetAllocatedBytesForCurrentThread();
        sum += Run(penalties, steps, v, destination, strided);
        Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - before);
        Assert.True(double.IsFinite(sum));

        static double Run(IProximalOperator[] penalties, double[] steps, double[] v, double[] destination, double[] strided)
        {
            var source = new ReadOnlyVectorSpan<double>(strided, [(nint)v.Length], [(nint)2]);
            var target = new VectorSpan<double>(strided, [(nint)v.Length], [(nint)2]);
            double sum = 0;
            foreach (var h in penalties)
            {
                foreach (double t in steps)
                {
                    h.Apply(v, t, destination);
                    h.Apply(destination, t, destination);
                    h.Apply(source, t, target);
                    sum += h.Evaluate(v) + h.Evaluate(source);
                }
            }

            return sum;
        }
    }

    [Fact]
    public void ThresholdDecisionsMatchExactRationalArithmetic()
    {
        // 0 にするか、軟しきい値か、恒等写像かの判定を、近似したしきい値の前後 ±4 ulp の入力について、BigInteger による厳密な不等式と照合する。
        // パラメータは小さな 2 進有理数（しきい値がちょうど double になりタイが起きる）と、広い範囲の乱数の両方から選ぶ
        var random = new Random(41);
        for (int trial = 0; trial < 2000; trial++)
        {
            double lambda = Draw(random), t = Draw(random), gamma = Draw(random), theta = Draw(random), a = Math.Max(2 + Draw(random), Math.BitIncrement(2.0));
            if (random.Next(4) == 0)
            {
                // SCAD の領域の境界 t = a ± 1 とその前後
                t = Math.Max(Step(a + (random.Next(2) == 0 ? 1 : -1), random.Next(-2, 3)), double.Epsilon);
            }

            var (l, tt, g, th, aa) = (Dyadic.Of(lambda), Dyadic.Of(t), Dyadic.Of(gamma), Dyadic.Of(theta), Dyadic.Of(a));
            var one = Dyadic.Of(1);
            var tl = tt * l;

            var mcp = new McpPenalty(lambda, gamma);
            if (t >= gamma)
            {
                CheckEdge(mcp, t, lambda * Math.Sqrt(t * gamma), m => (m * m).CompareTo(l * l * tt * g) <= 0 ? Kind.Zero : Kind.Identity);
            }
            else
            {
                CheckEdge(mcp, t, t * lambda, m => m.CompareTo(tl) <= 0 ? Kind.Zero : Kind.Other);
            }

            var scad = new ScadPenalty(lambda, a);
            if ((tt + one).CompareTo(aa) < 0)
            {
                CheckEdge(scad, t, t * lambda, m => m.CompareTo(tl) <= 0 ? Kind.Zero : Kind.Other);
            }
            else if (tt.CompareTo(aa + one) < 0)
            {
                var jump = ((aa + one + tt) * l).Half;
                Kind Middle(Dyadic m) => m.CompareTo(tl) <= 0 ? Kind.Zero : m.CompareTo(jump) <= 0 ? Kind.Soft : Kind.Identity;
                CheckEdge(scad, t, t * lambda, Middle);
                CheckEdge(scad, t, 0.5 * (a + 1 + t) * lambda, Middle);
            }
            else
            {
                CheckEdge(scad, t, lambda * Math.Sqrt((a + 1) * t), m => (m * m).CompareTo(l * l * tt * (aa + one)) <= 0 ? Kind.Zero : Kind.Identity);
            }

            var capped = new CappedL1Penalty(lambda, theta);
            if (tl.Half.CompareTo(th) < 0)
            {
                var jump = th + tl.Half;
                Kind Soft(Dyadic m) => m.CompareTo(tl) <= 0 ? Kind.Zero : m.CompareTo(jump) <= 0 ? Kind.Soft : Kind.Identity;
                CheckEdge(capped, t, t * lambda, Soft);
                CheckEdge(capped, t, theta + 0.5 * t * lambda, Soft);
            }
            else
            {
                var bound = tl * th + tl * th;
                CheckEdge(capped, t, Math.Sqrt(2 * t * lambda * theta), m => (m * m).CompareTo(bound) <= 0 ? Kind.Zero : Kind.Identity);
            }
        }

        static double Draw(Random random) => random.Next(3) switch
        {
            0 => random.Next(1, 65) / 8.0,
            1 => Math.ScaleB(1 + random.NextDouble(), random.Next(-30, 31)),
            _ => Math.ScaleB(1 + random.NextDouble(), random.Next(-300, 301)),
        };

        static double Step(double x, int ulps)
        {
            for (; ulps > 0; ulps--)
            {
                x = Math.BitIncrement(x);
            }

            for (; ulps < 0; ulps++)
            {
                x = Math.BitDecrement(x);
            }

            return x;
        }

        static void CheckEdge(IProximalOperator h, double t, double approximate, Func<Dyadic, Kind> expected)
        {
            if (!(approximate > 0 && double.IsFinite(approximate)))
            {
                return;
            }

            var v = new double[9];
            for (int k = 0; k < v.Length; k++)
            {
                v[k] = Step(approximate, k - 4);
            }

            var actual = Prox(h, t, v);
            for (int k = 0; k < v.Length; k++)
            {
                double m = v[k];
                if (!(m > 0 && double.IsFinite(m)))
                {
                    continue;
                }

                // 軟しきい値の値 m − tλ が丸めで m に戻るときは恒等写像と区別できないので、0 < 結果 < m だけを確かめる
                var kind = expected(Dyadic.Of(m));
                double lambda = h switch { McpPenalty p => p.Lambda, ScadPenalty p => p.Lambda, CappedL1Penalty p => p.Lambda, _ => 0 };
                bool ok = kind switch
                {
                    Kind.Zero => actual[k] == 0,
                    Kind.Identity => actual[k] == m,
                    Kind.Soft => (actual[k] > 0 && actual[k] < m) || m - t * lambda == m,
                    _ => actual[k] != 0,
                };
                string name = h switch
                {
                    McpPenalty p => $"McpPenalty({p.Lambda:R}, {p.Gamma:R})",
                    ScadPenalty p => $"ScadPenalty({p.Lambda:R}, {p.A:R})",
                    CappedL1Penalty p => $"CappedL1Penalty({p.Lambda:R}, {p.Theta:R})",
                    _ => h.GetType().Name,
                };
                Assert.True(ok, $"{name}, t = {t:R}, v = {m:R}: expected {kind}, got {actual[k]:R}");
            }
        }
    }

    private enum Kind
    {
        Zero,
        Soft,
        Identity,
        Other,
    }

    // 2 進有理数 Mantissa·2^Exponent。double の積と和を丸めずに表す
    private readonly record struct Dyadic(BigInteger Mantissa, int Exponent)
    {
        public Dyadic Half => new(Mantissa, Exponent - 1);

        public static Dyadic Of(double value)
        {
            long bits = BitConverter.DoubleToInt64Bits(Math.Abs(value));
            int exponent = (int)(bits >> 52);
            long fraction = bits & ((1L << 52) - 1);
            var mantissa = exponent == 0 ? new BigInteger(fraction) : new BigInteger(fraction | (1L << 52));
            return new(value < 0 ? -mantissa : mantissa, exponent == 0 ? -1074 : exponent - 1075);
        }

        public static Dyadic operator *(Dyadic x, Dyadic y) => new(x.Mantissa * y.Mantissa, x.Exponent + y.Exponent);

        public static Dyadic operator +(Dyadic x, Dyadic y)
        {
            int e = Math.Min(x.Exponent, y.Exponent);
            return new((x.Mantissa << (x.Exponent - e)) + (y.Mantissa << (y.Exponent - e)), e);
        }

        public int CompareTo(Dyadic other)
        {
            int e = Math.Min(Exponent, other.Exponent);
            return ((Mantissa << (Exponent - e)) - (other.Mantissa << (other.Exponent - e))).Sign;
        }
    }

    private static double[] Prox(IProximalOperator h, double t, double[] v)
    {
        var result = new double[v.Length];
        h.Apply(v, t, result);
        return result;
    }

    private sealed class ToleranceComparer(double tolerance) : IEqualityComparer<double>
    {
        public bool Equals(double x, double y) => Math.Abs(x - y) <= tolerance * Math.Max(1, Math.Abs(x));

        public int GetHashCode(double obj) => 0;
    }
}
