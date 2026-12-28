using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Tuna.LinearAlgebra;

// 逆正接 atan(x) と atan2(y, x) の共通実装。0 ≤ p ≤ q に並べた atan(p/q) ∈ [0, π/4] を、c = j/64 を p/q の最近接の刻みとして
// atan(c) + atan(v)、v = (p - c·q)/(q + c·p)（|v| ≤ 2^-7）に分け、表の atan(c) と v の奇関数の多項式を、上位と下位の 2 つの double の和として加算する。
// 最後に基点の 0・π/2・π と加減算し、丸めは 1 回だけにする。
internal static partial class DenseElementwise
{
    private const double AtanSteps = 64;
    private const double PiHigh = 2 * PiOver2High;
    private const double PiLow = 2 * PiOver2Middle;

    // |x| > 2^60 では π/2 - atan(1/|x|) の最近接丸めが π/2 の最近接丸めと一致するので、|x| を 2^60 に置き換えて ∞ も同じ式で扱う。
    private const double AtanSaturation = 1152921504606846976; // 2^60

    // atan2 で表引きの式をそのまま使える範囲。外れたレーンは Atan2Edge で倍率を掛けてから同じ式で計算する。
    private const double Atan2LargeLimit = 1.0715086071862673e301;  // 2^1000。q + c·p と 1/(q + c·p) が正規化数に収まる
    private const double Atan2SmallLimit = 1.1830521861667747e-271; // 2^-900。c·p と c·q の丸め誤差が FMA で正確に求まる
    private const double Atan2TinyLimit = 1.0261342003245941e-289;  // 2^-960。商の剰余とその補正が正規化数に収まる

    // atan v ≈ v + v³·(C3 + C5·v² + C7·v⁴ + C9·v⁶)。|v| ≤ 2^-7 で打ち切り誤差は相対 2^-73 未満
    private const double AtanC3 = -1.0 / 3, AtanC5 = 0.2, AtanC7 = -1.0 / 7, AtanC9 = 1.0 / 9;

    // float・double はベクトルや行列の要素別演算とビット単位で一致する。それ以外の型は .NET の実装に委譲する。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T Atan<T>(T x) where T : ITrigonometricFunctions<T>
    {
        if (typeof(T) == typeof(double))
        {
            double y = Atan(Unsafe.As<T, double>(ref x));
            return Unsafe.As<double, T>(ref y);
        }

        if (typeof(T) == typeof(float))
        {
            float y = Atan(Unsafe.As<T, float>(ref x));
            return Unsafe.As<float, T>(ref y);
        }

        return T.Atan(x);
    }

    // 値を 1 つ渡す場合は大きさで分岐する。|x| ≤ 1 では比 p/q が |x| そのものなので、表の添字を求める除算と π/2 からの引き算を省ける。
    // 各経路の演算は AtanFunction と同じ順序なので、配列の結果とビット単位で一致する。
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    internal static double Atan(double x)
    {
        double magnitude = Math.Abs(x);
        if (magnitude <= 1)
        {
            var high = AtanCore(new ScalarLanes(magnitude), new ScalarLanes(1), new ScalarLanes(magnitude), out var low);
            return Math.CopySign(high.Value + low.Value, x);
        }

        if (magnitude >= AtanSaturation)
        {
            return Math.CopySign(PiOver2High, x);
        }

        if (double.IsNaN(x))
        {
            return Quiet(x);
        }

        var reciprocal = AtanCore(new ScalarLanes(1), new ScalarLanes(magnitude), new ScalarLanes(1 / magnitude), out var reciprocalLow);
        double sum = PiOver2High - reciprocal.Value;
        return Math.CopySign(sum + (PiOver2High - sum - reciprocal.Value + (PiOver2Middle - reciprocalLow.Value)), x);
    }

    internal static float Atan(float x) => (float)Atan(Widen(x));

    // float・double はベクトルや行列の要素別演算とビット単位で一致する。それ以外の型は .NET の実装に委譲する。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T Atan2<T>(T y, T x) where T : IFloatingPointIeee754<T>
    {
        if (typeof(T) == typeof(double))
        {
            return Unsafe.BitCast<double, T>(Atan2(Unsafe.BitCast<T, double>(y), Unsafe.BitCast<T, double>(x)));
        }

        if (typeof(T) == typeof(float))
        {
            return Unsafe.BitCast<float, T>(Atan2(Unsafe.BitCast<T, float>(y), Unsafe.BitCast<T, float>(x)));
        }

        return T.Atan2(y, x);
    }

    // atan2(y, x)。Math.Atan2 と同じく、符号付きゼロと無限大の組み合わせを IEEE 754 の定義どおりに扱う。
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    internal static double Atan2(double y, double x)
    {
        if (Fma.IsSupported || AdvSimd.Arm64.IsSupported)
        {
            var result = Atan2Lanes(new Lanes128(Vector128.CreateScalar(y)), new Lanes128(Vector128.CreateScalar(x)), out var inside);
            return inside.Value.AsUInt64().ToScalar() != 0 ? result.Value.ToScalar() : Atan2Edge(y, x);
        }

        var value = Atan2Lanes(new ScalarLanes(y), new ScalarLanes(x), out var insideScalar);
        return ScalarLanes.AllTrue(insideScalar) ? value.Value : Atan2Edge(y, x);
    }

    internal static float Atan2(float y, float x) => (float)Atan2(Widen(y), Widen(x));

    // 複素数の偏角 atan2(Im z, Re z)。実部と虚部をそれぞれ 1 本のベクトルに集めて計算する。
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Phase(ReadOnlySpan<Complex> x, Span<double> destination)
    {
        DenseStorage.RequireLength(x.Length, destination.Length);
        // 2³⁰ 要素以上では double の要素数が int に収まらないので、スパンを変換せずに参照だけを取り、位置は nuint で求める。
        ref double a = ref Unsafe.As<Complex, double>(ref MemoryMarshal.GetReference(x));
        ref double c = ref MemoryMarshal.GetReference(destination);
        int n = x.Length;
        int i = 0;
        if (Vector512.IsHardwareAccelerated)
        {
            var order = Vector512.Create(0L, 2, 4, 6, 1, 3, 5, 7);
            for (int width = Vector512<double>.Count; i <= n - width; i += width)
            {
                var first = Vector512.Shuffle(Vector512.LoadUnsafe(ref a, 2 * (nuint)i), order);
                var second = Vector512.Shuffle(Vector512.LoadUnsafe(ref a, 2 * (nuint)i + (nuint)width), order);
                var real = Vector512.Create(first.GetLower(), second.GetLower());
                var imaginary = Vector512.Create(first.GetUpper(), second.GetUpper());
                var result = Atan2Lanes(new Lanes512(imaginary), new Lanes512(real), out var inside);
                var y = Lanes512.AllTrue(inside) ? result.Value : Atan2Fallback(imaginary, real, result.Value, ~inside.Value);
                y.StoreUnsafe(ref c, (nuint)i);
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            var order = Vector256.Create(0L, 2, 1, 3);
            for (int width = Vector256<double>.Count; i <= n - width; i += width)
            {
                var first = Vector256.Shuffle(Vector256.LoadUnsafe(ref a, 2 * (nuint)i), order);
                var second = Vector256.Shuffle(Vector256.LoadUnsafe(ref a, 2 * (nuint)i + (nuint)width), order);
                var real = Vector256.Create(first.GetLower(), second.GetLower());
                var imaginary = Vector256.Create(first.GetUpper(), second.GetUpper());
                var result = Atan2Lanes(new Lanes256(imaginary), new Lanes256(real), out var inside);
                var y = Lanes256.AllTrue(inside) ? result.Value : Atan2Fallback(imaginary, real, result.Value, ~inside.Value);
                y.StoreUnsafe(ref c, (nuint)i);
            }
        }
        else if (Vector128.IsHardwareAccelerated && (Fma.IsSupported || AdvSimd.Arm64.IsSupported))
        {
            for (int width = Vector128<double>.Count; i <= n - width; i += width)
            {
                var first = Vector128.LoadUnsafe(ref a, 2 * (nuint)i);
                var second = Vector128.LoadUnsafe(ref a, 2 * (nuint)i + (nuint)width);
                var real = Vector128.Create(first.ToScalar(), second.ToScalar());
                var imaginary = Vector128.Create(first.GetElement(1), second.GetElement(1));
                var result = Atan2Lanes(new Lanes128(imaginary), new Lanes128(real), out var inside);
                var y = Lanes128.AllTrue(inside) ? result.Value : Atan2Fallback(imaginary, real, result.Value, ~inside.Value);
                y.StoreUnsafe(ref c, (nuint)i);
            }
        }

        for (; i < n; i++)
        {
            destination[i] = Atan2(x[i].Imaginary, x[i].Real);
        }
    }

    // float は 1 本のベクトルを double の 2 本に広げて式を 2 回通すので、呼び出し元に展開すると最適化が効かずに遅くなる。幅ごとに別のメソッドにする。
    private readonly struct AtanKernel : IExactUnaryKernel<double>
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public double Invoke(double x) => Atan(x);

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public Vector128<double> Invoke(Vector128<double> x) => Fma.IsSupported || AdvSimd.Arm64.IsSupported
            ? AtanFunction.Invoke(new Lanes128(x)).Value
            : Vector128.Create(Atan(x.GetElement(0)), Atan(x.GetElement(1)));

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public Vector256<double> Invoke(Vector256<double> x) => AtanFunction.Invoke(new Lanes256(x)).Value;

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public Vector512<double> Invoke(Vector512<double> x) => AtanFunction.Invoke(new Lanes512(x)).Value;
    }

    // 引数の順序は (y, x)。AtanKernel と同じく、FMA 命令がない場合の Vector128 は 1 要素ずつ計算する。
    private readonly struct Atan2Kernel : IExactBinaryKernel<double>
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public double Invoke(double y, double x) => Atan2(y, x);

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public Vector128<double> Invoke(Vector128<double> y, Vector128<double> x)
        {
            if (!Fma.IsSupported && !AdvSimd.Arm64.IsSupported)
            {
                return Vector128.Create(Atan2(y.GetElement(0), x.GetElement(0)), Atan2(y.GetElement(1), x.GetElement(1)));
            }

            var result = Atan2Lanes(new Lanes128(y), new Lanes128(x), out var inside);
            return Lanes128.AllTrue(inside) ? result.Value : Atan2Fallback(y, x, result.Value, ~inside.Value);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public Vector256<double> Invoke(Vector256<double> y, Vector256<double> x)
        {
            var result = Atan2Lanes(new Lanes256(y), new Lanes256(x), out var inside);
            return Lanes256.AllTrue(inside) ? result.Value : Atan2Fallback(y, x, result.Value, ~inside.Value);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public Vector512<double> Invoke(Vector512<double> y, Vector512<double> x)
        {
            var result = Atan2Lanes(new Lanes512(y), new Lanes512(x), out var inside);
            return Lanes512.AllTrue(inside) ? result.Value : Atan2Fallback(y, x, result.Value, ~inside.Value);
        }
    }

    // x を共通の値にした atan2(y, x)（Atan2Scalar）。
    private readonly struct Atan2WithXKernel(double x) : IExactUnaryKernel<double>
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public double Invoke(double y) => Atan2(y, x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector128<double> Invoke(Vector128<double> y) => default(Atan2Kernel).Invoke(y, Vector128.Create(x));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector256<double> Invoke(Vector256<double> y) => default(Atan2Kernel).Invoke(y, Vector256.Create(x));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<double> Invoke(Vector512<double> y) => default(Atan2Kernel).Invoke(y, Vector512.Create(x));
    }

    // y を共通の値にした atan2(y, x)（ScalarAtan2）。
    private readonly struct Atan2WithYKernel(double y) : IExactUnaryKernel<double>
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public double Invoke(double x) => Atan2(y, x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector128<double> Invoke(Vector128<double> x) => default(Atan2Kernel).Invoke(Vector128.Create(y), x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector256<double> Invoke(Vector256<double> x) => default(Atan2Kernel).Invoke(Vector256.Create(y), x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<double> Invoke(Vector512<double> x) => default(Atan2Kernel).Invoke(Vector512.Create(y), x);
    }

    private readonly struct AtanFunction : ILanesFunction, IMathFunction
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TLanes Invoke<TLanes>(TLanes x) where TLanes : struct, ILanes<TLanes>
        {
            var one = TLanes.Create(1);
            var saturation = TLanes.Create(AtanSaturation);
            var magnitude = TLanes.Abs(x);

            // |x| ≤ 1 なら atan(|x|/1)、|x| > 1 なら π/2 - atan(1/|x|)。NaN のレーンは p = q = 1 として表の範囲内に留める。
            var large = TLanes.GreaterThan(magnitude, one);
            var p = TLanes.Select(TLanes.LessThanOrEqual(magnitude, one), magnitude, one);
            var q = TLanes.Select(large, TLanes.Select(TLanes.LessThanOrEqual(magnitude, saturation), magnitude, saturation), one);
            var high = AtanCore(p, q, p / q, out var low);
            var y = AddAngle(large & TLanes.Create(PiOver2High), large & TLanes.Create(PiOver2Middle), large, high, low) ^ (x & TLanes.Create(-0.0));
            var number = TLanes.Equal(x, x);
            return TLanes.AllTrue(number) ? y : TLanes.Fallback<AtanFunction>(x, y, number);
        }

        // NaN のレーンだけがここに来る。
        public static double Invoke(double x) => Quiet(x);
    }

    // 0 ≤ p ≤ q の atan(p/q) を上位と下位の和で返す。ratio は p/q を正しく丸めた値。
    // q = 1 か、Atan2SmallLimit ≤ q ≤ Atan2LargeLimit かつ p = 0 または p と ratio がともに Atan2TinyLimit 以上であること。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TLanes AtanCore<TLanes>(TLanes p, TLanes q, TLanes ratio, out TLanes low) where TLanes : struct, ILanes<TLanes>
    {
        // j ≥ 1 なら c と p/q の比は 2/3 以上 2 以下になり、p - c·q は丸めなしで求まる（Sterbenz の補題）。
        var shift = TLanes.Create(ExpShift);
        var shifted = ratio * TLanes.Create(AtanSteps) + shift;
        var index = shifted & TLanes.Create(BitConverter.UInt64BitsToDouble(127));
        var c = (shifted - shift) * TLanes.Create(1 / AtanSteps);
        var cq = c * q;
        var numerator = p - cq;
        var numeratorLow = TLanes.FusedMultiplyAdd(-c, q, cq);
        var cp = c * p;
        var denominator = q + cp;
        var denominatorLow = q - denominator + cp + TLanes.FusedMultiplyAdd(c, p, -cp);

        // 商の丸め誤差を剰余で補正し、v を上位と下位の和で持つ。
        var inverse = TLanes.Create(1) / denominator;
        var v = numerator * inverse;
        var vLow = (TLanes.FusedMultiplyAdd(-v, denominator, numerator) + (numeratorLow - v * denominatorLow)) * inverse;

        var square = v * v;
        var poly = TLanes.FusedMultiplyAdd(TLanes.Create(AtanC9), square, TLanes.Create(AtanC7));
        poly = TLanes.FusedMultiplyAdd(poly, square, TLanes.Create(AtanC5));
        poly = TLanes.FusedMultiplyAdd(poly, square, TLanes.Create(AtanC3));
        var tableHigh = TLanes.Lookup(AtanHighBits, index);
        var high = tableHigh + v;
        low = tableHigh - high + v + (TLanes.Lookup(AtanLowBits, index) + vLow + v * square * poly);
        return high;
    }

    // baseHigh + baseLow（0・π/2・π）に high + low を加算する（negate のレーンでは減算する）。|high| ≤ π/4 なので上位どうしの和の誤差は Fast2Sum で求まる。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TLanes AddAngle<TLanes>(TLanes baseHigh, TLanes baseLow, TLanes negate, TLanes high, TLanes low) where TLanes : struct, ILanes<TLanes>
    {
        var sign = negate & TLanes.Create(-0.0);
        high ^= sign;
        var sum = baseHigh + high;
        return sum + (baseHigh - sum + high + (baseLow + (low ^ sign)));
    }

    // 有限で大きさが表引きの範囲に収まるレーンの atan2(y, x)。範囲外のレーンは inside が 0 になり、値は使えない。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TLanes Atan2Lanes<TLanes>(TLanes y, TLanes x, out TLanes inside) where TLanes : struct, ILanes<TLanes>
    {
        var ay = TLanes.Abs(y);
        var ax = TLanes.Abs(x);
        var swap = TLanes.GreaterThan(ay, ax);
        var p = TLanes.Select(swap, ax, ay);
        var q = TLanes.Select(swap, ay, ax);
        var ratio = p / q;
        var tiny = TLanes.Create(Atan2TinyLimit);
        inside = TLanes.LessThanOrEqual(q, TLanes.Create(Atan2LargeLimit)) & TLanes.GreaterThanOrEqual(q, TLanes.Create(Atan2SmallLimit))
            & ((TLanes.GreaterThanOrEqual(p, tiny) & TLanes.GreaterThanOrEqual(ratio, tiny)) | TLanes.Equal(p, TLanes.Create(0)));

        // 範囲外のレーンは p = 0、q = 1 に置き換え、表の範囲外を読まないようにする。
        var high = AtanCore(inside & p, TLanes.Select(inside, q, TLanes.Create(1)), inside & ratio, out var low);
        return Atan2Finish(high, low, swap, x, y);
    }

    // atan(p/q) から、x の符号と |y| > |x| かどうかで偏角を組み立て、y の符号を付ける。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TLanes Atan2Finish<TLanes>(TLanes high, TLanes low, TLanes swap, TLanes x, TLanes y) where TLanes : struct, ILanes<TLanes>
    {
        // |y| ≤ |x| で x ≥ 0 なら θ、x < 0 なら π - θ。|y| > |x| で x ≥ 0 なら π/2 - θ、x < 0 なら π/2 + θ。
        var negative = TLanes.LessThan(x, TLanes.Create(0));
        var baseHigh = TLanes.Select(swap, TLanes.Create(PiOver2High), negative & TLanes.Create(PiHigh));
        var baseLow = TLanes.Select(swap, TLanes.Create(PiOver2Middle), negative & TLanes.Create(PiLow));
        return AddAngle(baseHigh, baseLow, swap ^ negative, high, low) ^ (y & TLanes.Create(-0.0));
    }

    // NaN・無限大・ゼロ同士と、大きさが表引きの範囲を外れる有限の組。
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static double Atan2Edge(double y, double x)
    {
        if (double.IsNaN(x) || double.IsNaN(y))
        {
            return y + x;
        }

        double ay = Math.Abs(y), ax = Math.Abs(x);
        bool negative = double.IsNegative(x);
        double angle;
        if (double.IsInfinity(ay) || double.IsInfinity(ax) || (ay == 0 && ax == 0))
        {
            // 両方が無限大なら π/4・3π/4、片方だけなら 0・π/2・π。ゼロ同士は x の符号で 0 か π。
            angle = double.IsInfinity(ay)
                ? double.IsInfinity(ax) ? negative ? 3 * PiOver2High / 2 : PiOver2High / 2 : PiOver2High
                : negative ? PiHigh : 0;
            return Math.CopySign(angle, y);
        }

        bool swap = ay > ax;
        double p = swap ? ax : ay, q = swap ? ay : ax;
        var signs = new ScalarLanes(BitConverter.UInt64BitsToDouble(swap ? ulong.MaxValue : 0));
        int exponent = Math.ILogB(q);
        if (Math.ScaleB(p, -exponent) < Atan2TinyLimit)
        {
            // p/q < 2^-960 では atan(p/q) と p/q の差が 2^-2880 未満なので、商を近似値として使う。
            // 商がちょうど非正規化数の丸めの中点になる場合だけ、正しく丸めた値と 1 つずれる（Math.Atan2 と同じ値になる）。
            return Atan2Finish(new ScalarLanes(p / q), new ScalarLanes(0), signs, new ScalarLanes(x), new ScalarLanes(y)).Value;
        }

        // q を [1, 2) に移す。p は 2^-960 以上の正規化数になるので、倍率を掛けても丸めは生じない。
        double scaledP = Math.ScaleB(p, -exponent), scaledQ = Math.ScaleB(q, -exponent);
        var high = AtanCore(new ScalarLanes(scaledP), new ScalarLanes(scaledQ), new ScalarLanes(scaledP / scaledQ), out var low);
        return Atan2Finish(high, low, signs, new ScalarLanes(x), new ScalarLanes(y)).Value;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Vector128<double> Atan2Fallback(Vector128<double> y, Vector128<double> x, Vector128<double> result, Vector128<double> outside)
    {
        Span<double> values = stackalloc double[Vector128<double>.Count];
        result.CopyTo(values);
        for (uint mask = outside.ExtractMostSignificantBits(); mask != 0; mask &= mask - 1)
        {
            int i = BitOperations.TrailingZeroCount(mask);
            values[i] = Atan2Edge(y.GetElement(i), x.GetElement(i));
        }

        return Vector128.Create<double>(values);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Vector256<double> Atan2Fallback(Vector256<double> y, Vector256<double> x, Vector256<double> result, Vector256<double> outside)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        result.CopyTo(values);
        for (uint mask = outside.ExtractMostSignificantBits(); mask != 0; mask &= mask - 1)
        {
            int i = BitOperations.TrailingZeroCount(mask);
            values[i] = Atan2Edge(y.GetElement(i), x.GetElement(i));
        }

        return Vector256.Create<double>(values);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Vector512<double> Atan2Fallback(Vector512<double> y, Vector512<double> x, Vector512<double> result, Vector512<double> outside)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        result.CopyTo(values);
        for (ulong mask = outside.ExtractMostSignificantBits(); mask != 0; mask &= mask - 1)
        {
            int i = BitOperations.TrailingZeroCount(mask);
            values[i] = Atan2Edge(y.GetElement(i), x.GetElement(i));
        }

        return Vector512.Create<double>(values);
    }

    // 小さな表の参照。gather 命令は CPU によって個別の読み込みより大幅に遅いため使わない。
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<ulong> LoadLanes(ReadOnlySpan<ulong> table, Vector128<ulong> index)
    {
        ref ulong t = ref MemoryMarshal.GetReference(table);
        return Vector128.Create(Unsafe.Add(ref t, (nint)index.GetElement(0)), Unsafe.Add(ref t, (nint)index.GetElement(1)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<ulong> LoadLanes(ReadOnlySpan<ulong> table, Vector256<ulong> index)
    {
        ref ulong t = ref MemoryMarshal.GetReference(table);
        return Vector256.Create(
            Unsafe.Add(ref t, (nint)index.GetElement(0)), Unsafe.Add(ref t, (nint)index.GetElement(1)),
            Unsafe.Add(ref t, (nint)index.GetElement(2)), Unsafe.Add(ref t, (nint)index.GetElement(3)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<ulong> LoadLanes(ReadOnlySpan<ulong> table, Vector512<ulong> index) =>
        Vector512.Create(LoadLanes(table, index.GetLower()), LoadLanes(table, index.GetUpper()));
}
