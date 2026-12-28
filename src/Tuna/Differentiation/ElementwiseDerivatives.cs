using System.Numerics;
using System.Runtime.CompilerServices;

namespace Tuna.Differentiation;

internal readonly struct HypotDerivative<T> : ITernaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x, T y, T norm)
    {
        if (T.IsNormal(norm))
        {
            return x / norm;
        }

        bool xInfinite = T.IsInfinity(x), yInfinite = T.IsInfinity(y);
        if (xInfinite)
        {
            return yInfinite ? T.NaN : T.CopySign(T.One, x);
        }

        if (yInfinite)
        {
            return T.Zero;
        }

        if (T.IsNaN(norm))
        {
            return T.NaN;
        }

        T scale = T.Max(T.Abs(x), T.Abs(y));
        if (T.IsZero(scale))
        {
            return T.Zero;
        }

        // At least one scaled component has magnitude 1, even if the stored norm overflowed or rounded to a subnormal.
        T a = x / scale, b = y / scale;
        return a / T.Sqrt(a * a + b * b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x, Vector<T> y, Vector<T> norm)
    {
        var normal = Vector.IsNormal(norm);
        var zero = Vector<T>.Zero;
        var quotient = x / norm;
        if (!Vector.EqualsAny(normal, zero))
        {
            return quotient;
        }

        var scale = Vector.Max(Vector.Abs(x), Vector.Abs(y));
        var a = x / scale;
        var b = y / scale;
        var derivative = Vector.ConditionalSelect(Vector.Equals(scale, zero), zero, a / Vector.SquareRoot(a * a + b * b));
        var xInfinite = Vector.IsInfinity(x);
        var yInfinite = Vector.IsInfinity(y);
        derivative = Vector.ConditionalSelect(yInfinite, zero, derivative);
        derivative = Vector.ConditionalSelect(xInfinite, Vector.CopySign(Vector<T>.One, x), derivative);
        derivative = Vector.ConditionalSelect((xInfinite & yInfinite) | Vector.IsNaN(norm), new Vector<T>(T.NaN), derivative);
        return Vector.ConditionalSelect(normal, quotient, derivative);
    }
}

internal readonly struct HypotSecondDerivative<T> : ITernaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x, T y, T norm) => HypotDerivative<T>.Invoke(y, x, norm);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x, Vector<T> y, Vector<T> norm) => HypotDerivative<T>.Invoke(y, x, norm);
}

// ∂atan2(y, x)/∂y = x/(x² + y²)。2 乗の和がオーバーフロー・アンダーフローしないよう、大きい方の絶対値 s で割った値で計算する。
// 原点と、無限大を含み NaN を含まない組では 0（無限遠では偏微分が 0 に近づく）、NaN を含む組では NaN とする。
internal readonly struct Atan2FirstDerivative<T> : IBinaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T y, T x) => Atan2Partials<T>.Invoke(y, x, first: true);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> y, Vector<T> x) => Atan2Partials<T>.Invoke(y, x, first: true);
}

// ∂atan2(y, x)/∂x = -y/(x² + y²)。扱いは Atan2FirstDerivative と同じ。
internal readonly struct Atan2SecondDerivative<T> : IBinaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T y, T x) => Atan2Partials<T>.Invoke(y, x, first: false);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> y, Vector<T> x) => Atan2Partials<T>.Invoke(y, x, first: false);
}

// スカラーとベクトルで演算の順序をそろえ、ビット単位で一致させる。
internal static class Atan2Partials<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T y, T x, bool first)
    {
        if (T.IsNaN(y) || T.IsNaN(x))
        {
            return T.NaN;
        }

        T ay = T.Abs(y), ax = T.Abs(x);
        T scale = ay > ax ? ay : ax;
        if (T.IsZero(scale) || T.IsInfinity(scale))
        {
            return T.Zero;
        }

        T a = x / scale, b = y / scale;
        return (first ? a : -b) / (a * a + b * b) / scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> y, Vector<T> x, bool first)
    {
        var ay = Vector.Abs(y);
        var ax = Vector.Abs(x);
        var scale = Vector.ConditionalSelect(Vector.GreaterThan(ay, ax), ay, ax);
        var a = x / scale;
        var b = y / scale;
        var derivative = (first ? a : -b) / (a * a + b * b) / scale;
        derivative = Vector.ConditionalSelect(Vector.Equals(scale, Vector<T>.Zero) | Vector.IsInfinity(scale), Vector<T>.Zero, derivative);
        return Vector.ConditionalSelect(Vector.IsNaN(y) | Vector.IsNaN(x), new Vector<T>(T.NaN), derivative);
    }
}

// 引数の順序を入れ替えて TKernel を呼び出す（スカラーが第 1 引数の演算で、ベクトルを第 1 引数として受け取るため）。
internal readonly struct SwappedArguments<T, TKernel> : IBinaryKernel<T>
    where T : unmanaged, IFloatingPointIeee754<T>
    where TKernel : IBinaryKernel<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x, T y) => TKernel.Invoke(y, x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x, Vector<T> y) => TKernel.Invoke(y, x);
}

internal readonly struct LogDerivative<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x) => T.IsZero(x) ? T.PositiveInfinity : x < T.Zero ? T.NaN : T.One / x;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x)
    {
        var r = Vector.ConditionalSelect(Vector.Equals(x, Vector<T>.Zero), new Vector<T>(T.PositiveInfinity), Vector<T>.One / x);
        return Vector.ConditionalSelect(Vector.LessThan(x, Vector<T>.Zero), new Vector<T>(T.NaN), r);
    }
}

internal readonly struct SqrtDerivative<T> : IBinaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    private static T Half
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => T.One / (T.One + T.One);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x, T y) => T.IsZero(x) ? T.PositiveInfinity : Half / y;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x, Vector<T> y)
        => Vector.ConditionalSelect(Vector.Equals(x, Vector<T>.Zero), new Vector<T>(T.PositiveInfinity), new Vector<T>(Half) / y);
}

internal readonly struct TwiceKernel<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x) => x + x;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x) => x + x;
}

internal readonly struct AbsDerivative<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x) => T.IsNaN(x) ? T.NaN : x < T.Zero ? T.NegativeOne : T.One;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x)
    {
        var r = Vector.ConditionalSelect(Vector.LessThan(x, Vector<T>.Zero), new Vector<T>(T.NegativeOne), Vector<T>.One);
        return Vector.ConditionalSelect(ElementwiseKernels<T>.IsNaN(x), new Vector<T>(T.NaN), r);
    }
}

internal readonly struct Log1pDerivative<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x) => x < T.NegativeOne ? T.NaN : T.One / (T.One + x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x)
        => Vector.ConditionalSelect(Vector.LessThan(x, new Vector<T>(T.NegativeOne)), new Vector<T>(T.NaN), Vector<T>.One / (Vector<T>.One + x));
}

// Evaluates 1 + tan²(x) from the output y = tan(x).
internal readonly struct TanDerivative<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T y) => T.One + y * y;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> y) => Vector<T>.One + y * y;
}

// Evaluates 1/(1 + x²), switching to r²/(1 + r²) with r = 1/x for |x| > 1 so that x² cannot overflow.
internal readonly struct AtanDerivative<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x)
    {
        if (T.Abs(x) <= T.One)
        {
            return T.One / (T.One + x * x);
        }

        T reciprocal = T.One / x;
        T square = reciprocal * reciprocal;
        return square / (T.One + square);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x)
    {
        var reciprocal = Vector<T>.One / x;
        var square = reciprocal * reciprocal;
        return Vector.ConditionalSelect(Vector.LessThanOrEqual(Vector.Abs(x), Vector<T>.One), Vector<T>.One / (Vector<T>.One + x * x), square / (Vector<T>.One + square));
    }
}

internal readonly struct NegativeAbsKernel<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x) => -T.Abs(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x) => -Vector.Abs(x);
}

// Squaring only after computing sech(x) from t = exp(-|x|) preserves subnormal tail derivatives.
internal readonly struct TanhDerivativeFromExp<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T t)
    {
        T sech = (t + t) / (T.One + t * t);
        return sech * sech;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> t)
    {
        var sech = (t + t) / (Vector<T>.One + t * t);
        return sech * sech;
    }
}

// Computes sigma(x)*sigma(-x) as t/(1 + t)^2 from t = exp(-|x|) to preserve positive-tail accuracy.
internal readonly struct LogisticDerivativeFromExp<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T t)
    {
        T denominator = T.One + t;
        return t / (denominator * denominator);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> t)
    {
        var denominator = Vector<T>.One + t;
        return t / (denominator * denominator);
    }
}

internal readonly struct LogitDerivative<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T p)
    {
        if (!(p >= T.Zero && p <= T.One))
        {
            return T.NaN;
        }

        return T.IsZero(p) || p == T.One ? T.PositiveInfinity : T.One / (p * (T.One - p));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> p)
    {
        var r = Vector<T>.One / (p * (Vector<T>.One - p));
        r = Vector.ConditionalSelect(Vector.Equals(p, Vector<T>.Zero) | Vector.Equals(p, Vector<T>.One), new Vector<T>(T.PositiveInfinity), r);
        var inside = Vector.GreaterThanOrEqual(p, Vector<T>.Zero) & Vector.LessThanOrEqual(p, Vector<T>.One);
        return Vector.ConditionalSelect(inside, r, new Vector<T>(T.NaN));
    }
}

// Uses t = exp(x) for x < -ln 2 and m = expm1(-x) otherwise to avoid cancellation and overflow.
internal readonly struct Log1mExpDerivative<T> : ITernaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    private static T NegativeLn2 => -XMath.Constants<T>.Ln2;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x, T t, T m)
    {
        if (T.IsNaN(x) || x > T.Zero)
        {
            return T.NaN;
        }

        if (T.IsZero(x))
        {
            return T.NegativeInfinity;
        }

        return x < NegativeLn2 ? -t / (T.One - t) : T.NegativeOne / m;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x, Vector<T> t, Vector<T> m)
    {
        var r = Vector.ConditionalSelect(Vector.LessThan(x, new Vector<T>(NegativeLn2)), -t / (Vector<T>.One - t), new Vector<T>(T.NegativeOne) / m);
        r = Vector.ConditionalSelect(Vector.Equals(x, Vector<T>.Zero), new Vector<T>(T.NegativeInfinity), r);
        return Vector.ConditionalSelect(Vector.GreaterThan(x, Vector<T>.Zero) | ElementwiseKernels<T>.IsNaN(x), new Vector<T>(T.NaN), r);
    }
}

internal readonly struct InverseKernel<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x) => T.One / x;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x) => Vector<T>.One / x;
}

// Computes -1/x^2 from y = 1/x as -(y*y) to avoid premature x^2 overflow.
internal readonly struct ReciprocalDerivative<T> : IUnaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T y) => -(y * y);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> y) => -(y * y);
}

internal readonly struct MinLeftDerivative<T> : IBinaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x, T y) => T.IsNaN(x) || T.IsNaN(y) ? T.NaN : x <= y ? T.One : T.Zero;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x, Vector<T> y)
        => SelectNaN(x, y, Vector.ConditionalSelect(Vector.LessThanOrEqual(x, y), Vector<T>.One, Vector<T>.Zero));

    internal static Vector<T> SelectNaN(Vector<T> x, Vector<T> y, Vector<T> r)
        => Vector.ConditionalSelect(ElementwiseKernels<T>.IsNaN(x) | ElementwiseKernels<T>.IsNaN(y), new Vector<T>(T.NaN), r);
}

internal readonly struct MinRightDerivative<T> : IBinaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x, T y) => T.IsNaN(x) || T.IsNaN(y) ? T.NaN : x <= y ? T.Zero : T.One;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x, Vector<T> y)
        => MinLeftDerivative<T>.SelectNaN(x, y, Vector.ConditionalSelect(Vector.LessThanOrEqual(x, y), Vector<T>.Zero, Vector<T>.One));
}

internal readonly struct MaxLeftDerivative<T> : IBinaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x, T y) => T.IsNaN(x) || T.IsNaN(y) ? T.NaN : x >= y ? T.One : T.Zero;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x, Vector<T> y)
        => MinLeftDerivative<T>.SelectNaN(x, y, Vector.ConditionalSelect(Vector.GreaterThanOrEqual(x, y), Vector<T>.One, Vector<T>.Zero));
}

internal readonly struct MaxRightDerivative<T> : IBinaryKernel<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Invoke(T x, T y) => T.IsNaN(x) || T.IsNaN(y) ? T.NaN : x >= y ? T.Zero : T.One;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Invoke(Vector<T> x, Vector<T> y)
        => MinLeftDerivative<T>.SelectNaN(x, y, Vector.ConditionalSelect(Vector.GreaterThanOrEqual(x, y), Vector<T>.Zero, Vector<T>.One));
}
