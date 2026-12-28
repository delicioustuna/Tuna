using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Tuna.LinearAlgebra;

// 正弦・余弦・正接の共通実装。|x| = k·(π/2) + r（|r| ≤ π/4）に還元し、sin r と cos r を上位と下位の和で求めて k mod 4 で選ぶ。
// k の丸めで |r| が π/4 を最大 7e-8 ほど超えるため、多項式は |r| ≤ π/4·(1 + 2^-20) での相対誤差に対するミニマックス近似とする。
internal static partial class DenseElementwise
{
    private const double TwoOverPi = 0.6366197723675814;

    // π/2 = PiOver2High + PiOver2Middle + PiOver2Low（それぞれ残りを最近接の double に丸めた値）
    private const double PiOver2High = 1.5707963267948966;
    private const double PiOver2Middle = 6.123233995736766e-17;
    private const double PiOver2Low = -1.4973849048591698e-33;

    // これ以下の |x| では k が正確な整数で求まり、|x| - k·PiOver2High にも丸め誤差が生じない。超える引数は Payne-Hanek 法で還元する。
    private const double TrigonometricReductionLimit = 1073741824; // 2^30

    // sin r ≈ r + r³·(SinS3 + SinS3Low) + r⁵·(SinS5 + … + SinS15·r¹⁰)、相対誤差 2^-62 未満
    private const double SinS3 = -1.0 / 6, SinS3Low = -9.25185853854297e-18;
    private const double SinS5 = 0.00833333333333333, SinS7 = -0.00019841269841260967, SinS9 = 2.755731921675236e-06;
    private const double SinS11 = -2.5052105488218666e-08, SinS13 = 1.6058431559662327e-10, SinS15 = -7.581591533058255e-13;

    // cos r ≈ 1 - r²/2 + r⁴·(CosC4 + … + CosC14·r¹⁰)、相対誤差 2^-59 未満
    private const double CosC4 = 0.041666666666666595, CosC6 = -0.0013888888888873056, CosC8 = 2.4801587288851555e-05;
    private const double CosC10 = -2.7557314179256945e-07, CosC12 = 2.0875700836885216e-09, CosC14 = -1.1358536269432205e-11;

    // float の入力向けの低次の多項式。相対誤差は sin が 2^-47 未満、cos が 2^-43 未満
    private const double SinSingleS3 = -0.1666666666663035, SinSingleS5 = 0.008333333325077606, SinSingleS7 = -0.0001984126372854539;
    private const double SinSingleS9 = 2.7555339637937404e-06, SinSingleS11 = -2.4760453237342576e-08;
    private const double CosSingleC2 = -0.49999999999489375, CosSingleC4 = 0.0416666665534264, CosSingleC6 = -0.001388888065937231;
    private const double CosSingleC8 = 2.479896072203859e-05, CosSingleC10 = -2.7174788982330665e-07;

    // float・double はベクトルや行列の要素別演算とビット単位で一致する。それ以外の型は .NET の実装に委譲する。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T Sin<T>(T x) where T : ITrigonometricFunctions<T>
    {
        if (typeof(T) == typeof(double))
        {
            double y = Sin(Unsafe.As<T, double>(ref x));
            return Unsafe.As<double, T>(ref y);
        }

        if (typeof(T) == typeof(float))
        {
            float y = Sin(Unsafe.As<T, float>(ref x));
            return Unsafe.As<float, T>(ref y);
        }

        return T.Sin(x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T Cos<T>(T x) where T : ITrigonometricFunctions<T>
    {
        if (typeof(T) == typeof(double))
        {
            double y = Cos(Unsafe.As<T, double>(ref x));
            return Unsafe.As<double, T>(ref y);
        }

        if (typeof(T) == typeof(float))
        {
            float y = Cos(Unsafe.As<T, float>(ref x));
            return Unsafe.As<float, T>(ref y);
        }

        return T.Cos(x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T Tan<T>(T x) where T : ITrigonometricFunctions<T>
    {
        if (typeof(T) == typeof(double))
        {
            double y = Tan(Unsafe.As<T, double>(ref x));
            return Unsafe.As<double, T>(ref y);
        }

        if (typeof(T) == typeof(float))
        {
            float y = Tan(Unsafe.As<T, float>(ref x));
            return Unsafe.As<float, T>(ref y);
        }

        return T.Tan(x);
    }

    internal static double Sin(double x) => InvokeScalar<SinFunction>(x);

    internal static double Cos(double x) => InvokeScalar<CosFunction>(x);

    internal static double Tan(double x) => InvokeScalar<TanFunction>(x);

    internal static float Sin(float x) => (float)InvokeScalar<SinSingleFunction>(Widen(x));

    internal static float Cos(float x) => (float)InvokeScalar<CosSingleFunction>(Widen(x));

    internal static float Tan(float x) => (float)InvokeScalar<TanSingleFunction>(Widen(x));

    // 呼び出し元へインライン展開すると JIT の展開量の上限に達し、ILanes の演算が関数呼び出しのまま残ることがあるため、独立したメソッドとして最適化する。
    // 1 要素でも SIMD レジスタの上で計算すると、符号と象限をビット演算で選ぶ際に整数レジスタとの往復が生じない。
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static double InvokeScalar<TFunction>(double x) where TFunction : ILanesFunction => Fma.IsSupported || AdvSimd.Arm64.IsSupported
        ? TFunction.Invoke(new Lanes128(Vector128.CreateScalar(x))).Value.ToScalar()
        : TFunction.Invoke(new ScalarLanes(x)).Value;

    // 変換命令のスカラー形式は宛先レジスタの上位を保持するので、直前の要素の計算が終わるまで待たされる。SIMD の形式で変換して依存を断つ。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Widen(float x) => Vector128.IsHardwareAccelerated ? Vector128.WidenLower(Vector128.CreateScalar(x)).ToScalar() : x;

    // FMA 命令がなければ FMA の回数が所要時間を決めるため、使わないレーンの計算を省けるスカラーで処理する。
    private readonly struct TrigonometricKernel<TFunction> : IExactUnaryKernel<double> where TFunction : ILanesFunction
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public double Invoke(double x) => InvokeScalar<TFunction>(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector128<double> Invoke(Vector128<double> x) => Fma.IsSupported || AdvSimd.Arm64.IsSupported
            ? TFunction.Invoke(new Lanes128(x)).Value
            : Vector128.Create(InvokeScalar<TFunction>(x.GetElement(0)), InvokeScalar<TFunction>(x.GetElement(1)));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector256<double> Invoke(Vector256<double> x) => TFunction.Invoke(new Lanes256(x)).Value;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<double> Invoke(Vector512<double> x) => TFunction.Invoke(new Lanes512(x)).Value;
    }

    private readonly struct SinFunction : ILanesFunction, IMathFunction
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TLanes Invoke<TLanes>(TLanes x) where TLanes : struct, ILanes<TLanes>
        {
            var magnitude = TLanes.Abs(x);
            var quadrant = ReduceQuadrant(magnitude, out var r, out var rLow);
            var y = Combine(quadrant, r, rLow, x);
            var inside = TLanes.LessThanOrEqual(magnitude, TLanes.Create(TrigonometricReductionLimit));
            return TLanes.AllTrue(inside) ? y : TLanes.Fallback<SinFunction>(x, y, inside);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public static double Invoke(double x) => double.IsFinite(x)
            ? Combine(ReducePayneHanek(x, out var r, out var rLow), r, rLow, new ScalarLanes(x)).Value
            : NonFinite(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TLanes Combine<TLanes>(TLanes quadrant, TLanes r, TLanes rLow, TLanes x) where TLanes : struct, ILanes<TLanes>
        {
            SinCosCore(r, rLow, out var sin, out var sinLow, out var cos, out var cosLow);
            var odd = TLanes.TestBit(quadrant, 0);
            var y = Choose(odd, cos, sin) + Choose(odd, cosLow, sinLow);
            return y ^ ((TLanes.TestBit(quadrant, 1) ^ x) & TLanes.Create(-0.0));
        }
    }

    private readonly struct CosFunction : ILanesFunction, IMathFunction
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TLanes Invoke<TLanes>(TLanes x) where TLanes : struct, ILanes<TLanes>
        {
            var magnitude = TLanes.Abs(x);
            var quadrant = ReduceQuadrant(magnitude, out var r, out var rLow);
            var y = Combine(quadrant, r, rLow);
            var inside = TLanes.LessThanOrEqual(magnitude, TLanes.Create(TrigonometricReductionLimit));
            return TLanes.AllTrue(inside) ? y : TLanes.Fallback<CosFunction>(x, y, inside);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public static double Invoke(double x) => double.IsFinite(x)
            ? Combine(ReducePayneHanek(x, out var r, out var rLow), r, rLow).Value
            : NonFinite(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TLanes Combine<TLanes>(TLanes quadrant, TLanes r, TLanes rLow) where TLanes : struct, ILanes<TLanes>
        {
            SinCosCore(r, rLow, out var sin, out var sinLow, out var cos, out var cosLow);
            var odd = TLanes.TestBit(quadrant, 0);
            var y = Choose(odd, sin, cos) + Choose(odd, sinLow, cosLow);
            return y ^ ((TLanes.TestBit(quadrant, 1) ^ odd) & TLanes.Create(-0.0));
        }
    }

    private readonly struct TanFunction : ILanesFunction, IMathFunction
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TLanes Invoke<TLanes>(TLanes x) where TLanes : struct, ILanes<TLanes>
        {
            var magnitude = TLanes.Abs(x);
            var quadrant = ReduceQuadrant(magnitude, out var r, out var rLow);
            var y = Combine(quadrant, r, rLow, x);
            var inside = TLanes.LessThanOrEqual(magnitude, TLanes.Create(TrigonometricReductionLimit));
            return TLanes.AllTrue(inside) ? y : TLanes.Fallback<TanFunction>(x, y, inside);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public static double Invoke(double x) => double.IsFinite(x)
            ? Combine(ReducePayneHanek(x, out var r, out var rLow), r, rLow, new ScalarLanes(x)).Value
            : NonFinite(x);

        // k が偶数なら sin r / cos r、奇数なら -cos r / sin r。上位と下位の和を正規化してから割り、商の丸め誤差を剰余で補正する。
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TLanes Combine<TLanes>(TLanes quadrant, TLanes r, TLanes rLow, TLanes x) where TLanes : struct, ILanes<TLanes>
        {
            SinCosCore(r, rLow, out var sin, out var sinLow, out var cos, out var cosLow);
            var odd = TLanes.TestBit(quadrant, 0);
            var sum = sin + sinLow;
            sinLow = sin - sum + sinLow;
            sin = sum;
            sum = cos + cosLow;
            cosLow = cos - sum + cosLow;
            cos = sum;
            var numerator = Choose(odd, cos, sin);
            var numeratorLow = Choose(odd, cosLow, sinLow);
            var denominator = Choose(odd, sin, cos);
            var denominatorLow = Choose(odd, sinLow, cosLow);
            var inverse = TLanes.Create(1) / denominator;
            var q = numerator * inverse;
            var remainder = TLanes.FusedMultiplyAdd(-q, denominator, numerator) + TLanes.FusedMultiplyAdd(-q, denominatorLow, numeratorLow);
            var y = TLanes.FusedMultiplyAdd(remainder, inverse, q);
            return y ^ ((odd ^ x) & TLanes.Create(-0.0));
        }
    }

    private readonly struct SinSingleFunction : ILanesFunction, IMathFunction
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TLanes Invoke<TLanes>(TLanes x) where TLanes : struct, ILanes<TLanes>
        {
            var magnitude = TLanes.Abs(x);
            var quadrant = ReduceQuadrantSingle(magnitude, out var r);
            var y = Combine(quadrant, r, x);
            var inside = TLanes.LessThanOrEqual(magnitude, TLanes.Create(TrigonometricReductionLimit));
            return TLanes.AllTrue(inside) ? y : TLanes.Fallback<SinSingleFunction>(x, y, inside);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public static double Invoke(double x) => double.IsFinite(x)
            ? Combine(ReducePayneHanekSingle(x, out var r), r, new ScalarLanes(x)).Value
            : NonFinite(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TLanes Combine<TLanes>(TLanes quadrant, TLanes r, TLanes x) where TLanes : struct, ILanes<TLanes>
        {
            SinCosSingleCore(r, out var sin, out var cos);
            return Choose(TLanes.TestBit(quadrant, 0), cos, sin) ^ ((TLanes.TestBit(quadrant, 1) ^ x) & TLanes.Create(-0.0));
        }
    }

    private readonly struct CosSingleFunction : ILanesFunction, IMathFunction
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TLanes Invoke<TLanes>(TLanes x) where TLanes : struct, ILanes<TLanes>
        {
            var magnitude = TLanes.Abs(x);
            var quadrant = ReduceQuadrantSingle(magnitude, out var r);
            var y = Combine(quadrant, r);
            var inside = TLanes.LessThanOrEqual(magnitude, TLanes.Create(TrigonometricReductionLimit));
            return TLanes.AllTrue(inside) ? y : TLanes.Fallback<CosSingleFunction>(x, y, inside);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public static double Invoke(double x) => double.IsFinite(x)
            ? Combine(ReducePayneHanekSingle(x, out var r), r).Value
            : NonFinite(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TLanes Combine<TLanes>(TLanes quadrant, TLanes r) where TLanes : struct, ILanes<TLanes>
        {
            SinCosSingleCore(r, out var sin, out var cos);
            var odd = TLanes.TestBit(quadrant, 0);
            return Choose(odd, sin, cos) ^ ((TLanes.TestBit(quadrant, 1) ^ odd) & TLanes.Create(-0.0));
        }
    }

    private readonly struct TanSingleFunction : ILanesFunction, IMathFunction
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TLanes Invoke<TLanes>(TLanes x) where TLanes : struct, ILanes<TLanes>
        {
            var magnitude = TLanes.Abs(x);
            var quadrant = ReduceQuadrantSingle(magnitude, out var r);
            var y = Combine(quadrant, r, x);
            var inside = TLanes.LessThanOrEqual(magnitude, TLanes.Create(TrigonometricReductionLimit));
            return TLanes.AllTrue(inside) ? y : TLanes.Fallback<TanSingleFunction>(x, y, inside);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public static double Invoke(double x) => double.IsFinite(x)
            ? Combine(ReducePayneHanekSingle(x, out var r), r, new ScalarLanes(x)).Value
            : NonFinite(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TLanes Combine<TLanes>(TLanes quadrant, TLanes r, TLanes x) where TLanes : struct, ILanes<TLanes>
        {
            SinCosSingleCore(r, out var sin, out var cos);
            var odd = TLanes.TestBit(quadrant, 0);
            return Choose(odd, cos, sin) / Choose(odd, sin, cos) ^ ((odd ^ x) & TLanes.Create(-0.0));
        }
    }

    // sin x と cos x を同時に求める。それぞれ Sin・Cos とビット単位で一致する。
    internal static (double Sin, double Cos) SinCos(double x)
    {
        double magnitude = Math.Abs(x);
        ScalarLanes quadrant, r, rLow;
        if (magnitude <= TrigonometricReductionLimit)
        {
            quadrant = ReduceQuadrant(new ScalarLanes(magnitude), out r, out rLow);
        }
        else if (double.IsFinite(x))
        {
            quadrant = ReducePayneHanek(x, out r, out rLow);
        }
        else
        {
            double nan = NonFinite(x);
            return (nan, nan);
        }

        SinCosCore(r, rLow, out var sinHigh, out var sinLow, out var cosHigh, out var cosLow);
        double sin = sinHigh.Value + sinLow.Value;
        double cos = cosHigh.Value + cosLow.Value;
        return (BitConverter.DoubleToUInt64Bits(quadrant.Value) & 3) switch
        {
            0 => (x < 0 || double.IsNegative(x) ? -sin : sin, cos),
            1 => (x < 0 ? -cos : cos, -sin),
            2 => (x < 0 ? sin : -sin, -cos),
            _ => (x < 0 ? cos : -cos, sin),
        };
    }

    // 象限は予測しにくいので、スカラーでも分岐せずにビット演算で選ぶ。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TLanes Choose<TLanes>(TLanes mask, TLanes ifTrue, TLanes ifFalse) where TLanes : struct, ILanes<TLanes> =>
        ifFalse ^ ((ifTrue ^ ifFalse) & mask);

    private static double NonFinite(double x) => double.IsNaN(x) ? Quiet(x) : double.NaN;

    // 0 ≤ magnitude ≤ TrigonometricReductionLimit を還元し、下位 2 ビットに k mod 4 を持つ値と剰余 r + rLow を返す。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TLanes ReduceQuadrant<TLanes>(TLanes magnitude, out TLanes r, out TLanes rLow) where TLanes : struct, ILanes<TLanes>
    {
        var shifted = TLanes.FusedMultiplyAdd(magnitude, TLanes.Create(TwoOverPi), TLanes.Create(ExpShift));
        var k = shifted - TLanes.Create(ExpShift);

        // first は 2^-53 の倍数で |first| < 1 なので丸め誤差がない。second の ulp はそれより細かいため、first - second の誤差は大小によらず Fast2Sum で求まる。
        var first = TLanes.FusedMultiplyAdd(k, TLanes.Create(-PiOver2High), magnitude);
        var second = k * TLanes.Create(PiOver2Middle);
        var secondLow = TLanes.FusedMultiplyAdd(k, TLanes.Create(PiOver2Middle), -second);
        r = first - second;
        rLow = TLanes.FusedMultiplyAdd(k, TLanes.Create(-PiOver2Low), first - r - second - secondLow);
        return shifted;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TLanes ReduceQuadrantSingle<TLanes>(TLanes magnitude, out TLanes r) where TLanes : struct, ILanes<TLanes>
    {
        var shifted = TLanes.FusedMultiplyAdd(magnitude, TLanes.Create(TwoOverPi), TLanes.Create(ExpShift));
        var k = shifted - TLanes.Create(ExpShift);
        r = TLanes.FusedMultiplyAdd(k, TLanes.Create(-PiOver2High), magnitude);
        r = TLanes.FusedMultiplyAdd(k, TLanes.Create(-PiOver2Middle), r);
        return shifted;
    }

    // sin(r + rLow)・cos(r + rLow) を、上位と下位の未評価の和で求める。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SinCosCore<TLanes>(TLanes r, TLanes rLow, out TLanes sin, out TLanes sinLow, out TLanes cos, out TLanes cosLow)
        where TLanes : struct, ILanes<TLanes>
    {
        var square = r * r;
        var squareLow = TLanes.FusedMultiplyAdd(r, r, -square);
        var cube = square * r;
        var cubeLow = TLanes.FusedMultiplyAdd(squareLow, r, TLanes.FusedMultiplyAdd(square, r, -cube));

        var one = TLanes.Create(1);
        var half = TLanes.Create(0.5) * square;
        cos = one - half;

        var s = TLanes.FusedMultiplyAdd(TLanes.Create(SinS15), square, TLanes.Create(SinS13));
        s = TLanes.FusedMultiplyAdd(s, square, TLanes.Create(SinS11));
        s = TLanes.FusedMultiplyAdd(s, square, TLanes.Create(SinS9));
        s = TLanes.FusedMultiplyAdd(s, square, TLanes.Create(SinS7));
        s = TLanes.FusedMultiplyAdd(s, square, TLanes.Create(SinS5));
        s = TLanes.FusedMultiplyAdd(s, square, TLanes.Create(SinS3Low));
        var third = TLanes.Create(SinS3);
        sin = TLanes.FusedMultiplyAdd(cube, third, r);
        var sinRounding = TLanes.FusedMultiplyAdd(cube, third, r - sin);
        var correction = TLanes.FusedMultiplyAdd(cubeLow, third, TLanes.FusedMultiplyAdd(rLow, cos, sinRounding));
        sinLow = TLanes.FusedMultiplyAdd(s, cube, correction);

        var c = TLanes.FusedMultiplyAdd(TLanes.Create(CosC14), square, TLanes.Create(CosC12));
        c = TLanes.FusedMultiplyAdd(c, square, TLanes.Create(CosC10));
        c = TLanes.FusedMultiplyAdd(c, square, TLanes.Create(CosC8));
        c = TLanes.FusedMultiplyAdd(c, square, TLanes.Create(CosC6));
        c = TLanes.FusedMultiplyAdd(c, square, TLanes.Create(CosC4));
        var cosRounding = one - cos - half;
        // square の丸め誤差 squareLow の寄与は、-r²/2 と r⁴/24 の両方から差し引く。
        var squareWeight = TLanes.FusedMultiplyAdd(square, TLanes.Create(1.0 / 12), TLanes.Create(-0.5));
        correction = TLanes.FusedMultiplyAdd(squareLow, squareWeight, TLanes.FusedMultiplyAdd(-sin, rLow, cosRounding));
        cosLow = TLanes.FusedMultiplyAdd(square * square, c, correction);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SinCosSingleCore<TLanes>(TLanes r, out TLanes sin, out TLanes cos) where TLanes : struct, ILanes<TLanes>
    {
        var square = r * r;
        var s = TLanes.FusedMultiplyAdd(TLanes.Create(SinSingleS11), square, TLanes.Create(SinSingleS9));
        s = TLanes.FusedMultiplyAdd(s, square, TLanes.Create(SinSingleS7));
        s = TLanes.FusedMultiplyAdd(s, square, TLanes.Create(SinSingleS5));
        s = TLanes.FusedMultiplyAdd(s, square, TLanes.Create(SinSingleS3));
        sin = TLanes.FusedMultiplyAdd(square * r, s, r);

        var c = TLanes.FusedMultiplyAdd(TLanes.Create(CosSingleC10), square, TLanes.Create(CosSingleC8));
        c = TLanes.FusedMultiplyAdd(c, square, TLanes.Create(CosSingleC6));
        c = TLanes.FusedMultiplyAdd(c, square, TLanes.Create(CosSingleC4));
        c = TLanes.FusedMultiplyAdd(c, square, TLanes.Create(CosSingleC2));
        cos = TLanes.FusedMultiplyAdd(c, square, TLanes.Create(1));
    }

    // 2/π の 2 進展開（1280 ビット）。double.MaxValue までの還元に足りる。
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

    // |x| ≥ 2^20 の有限値を、2/π の多倍長の積で還元する（Payne-Hanek 法）。戻り値と剰余の形式は ReduceQuadrant と同じ。
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static ScalarLanes ReducePayneHanek(double x, out ScalarLanes remainder, out ScalarLanes remainderLow)
    {
        ulong bits = BitConverter.DoubleToUInt64Bits(Math.Abs(x));
        int e = (int)(bits >> 52) - 1075;
        ulong m = (bits & 0x000F_FFFF_FFFF_FFFFUL) | 0x0010_0000_0000_0000UL;

        // 4 の倍数だけに寄与する上位のワードを飛ばす。残り 7 ワードとの積で、小数部は 2^-138 未満の誤差で求まる。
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

        int fractionBits = 32 * (startWord + 7) - e;
        ulong quadrant = ReadWord(limbs, fractionBits) & 3U;
        ulong fractionLow = ReadWord(limbs, fractionBits - 128) | ((ulong)ReadWord(limbs, fractionBits - 96) << 32);
        ulong fractionHigh = ReadWord(limbs, fractionBits - 64) | ((ulong)ReadWord(limbs, fractionBits - 32) << 32);
        UInt128 fraction = new(fractionHigh, fractionLow);
        bool negative = fraction >= (UInt128)1 << 127;
        if (negative)
        {
            quadrant = (quadrant + 1) & 3;
            fraction = UInt128.Zero - fraction;
        }

        // 有限の double は π/2 の倍数と一致しないので fraction は 0 にならない（最小でも 2^-62 程度）。
        int zeros = (int)UInt128.LeadingZeroCount(fraction);
        UInt128 normalized = fraction << zeros;
        double high = Math.ScaleB((ulong)(normalized >> 75), -(53 + zeros));
        double low = Math.ScaleB((ulong)((normalized << 53) >> 75), -(106 + zeros));
        if (negative)
        {
            high = -high;
            low = -low;
        }

        double p = high * PiOver2High;
        double pLow = FusedMultiplyAdd(high, PiOver2High, -p) + FusedMultiplyAdd(high, PiOver2Middle, low * PiOver2High);
        double r = p + pLow;
        remainder = new ScalarLanes(r);
        remainderLow = new ScalarLanes(p - r + pLow);
        return new ScalarLanes(BitConverter.UInt64BitsToDouble(quadrant));

        static uint ReadWord(ReadOnlySpan<uint> limbs, int position)
        {
            int word = position >> 5;
            int shift = position & 31;
            uint low = word < limbs.Length ? limbs[word] : 0;
            if (shift == 0)
            {
                return low;
            }

            uint high = word + 1 < limbs.Length ? limbs[word + 1] : 0;
            return (low >> shift) | (high << (32 - shift));
        }
    }

    // 2^30 < |x| の float の値を還元する。仮数が 24 ビットなので、2/π の 128 ビットとの積だけで小数部が 2^-102 未満の誤差で求まる。
    // 戻り値の形式は ReduceQuadrantSingle と同じ。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ScalarLanes ReducePayneHanekSingle(double x, out ScalarLanes remainder)
    {
        // |x| = m·2^e（m は 24 ビットの整数、7 ≤ e ≤ 104）
        ulong bits = BitConverter.DoubleToUInt64Bits(Math.Abs(x));
        int e = (int)(bits >> 52) - 1046;
        ulong m = ((bits >> 29) & 0x7F_FFFF) | 0x80_0000;

        // 4 の倍数だけに寄与する上位の e - 2 ビットを飛ばす。
        int word = (e - 2) >> 5;
        int shift = (e - 2) & 31;
        ReadOnlySpan<uint> words = TwoOverPiWords.Slice(word, 5);
        ulong first = ((ulong)words[0] << 32) | words[1];
        ulong second = ((ulong)words[2] << 32) | words[3];
        ulong third = (ulong)words[4] << 32;
        ulong high = (first << shift) | (second >> 1 >> (63 - shift));
        ulong low = (second << shift) | (third >> 1 >> (63 - shift));

        // 積の上位 2 ビットが象限、残りが小数部。小数部を [-1/2, 1/2) の符号付きの値に直し、象限を最近接の整数へ丸める。
        ulong productHigh = Math.BigMul(m, low, out ulong productLow) + m * high;
        ulong quadrant = (productHigh >> 62) + ((productHigh >> 61) & 1);
        long fractionHigh = (long)((productHigh << 2) | (productLow >> 62));
        long fractionLow = (long)(productLow << 2 >> 11);

        // 2^-64·(π/2)、2^-117·(π/2)
        const double HighScale = PiOver2High / 18446744073709551616.0, LowScale = HighScale / 9007199254740992.0;
        remainder = new ScalarLanes(FusedMultiplyAdd(fractionHigh, HighScale, fractionLow * LowScale));
        return new ScalarLanes(BitConverter.UInt64BitsToDouble(quadrant));
    }
}
