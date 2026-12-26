using System.Numerics;
using System.Runtime.CompilerServices;

namespace Tuna.LinearAlgebra;

// float の Tanh と Logistic。Pow と同じ指数カーネルで評価し、丸め先を確定できない入力だけを double の計算に任せる。
internal static partial class DenseElementwise
{
    private const float SingleTanhIdentityLimit = 1f / 4096;  // これ未満（0 と非正規化数を含む）では |x|³/3 が半 ulp に届かず、x に丸まる
    private const float SingleTanhPolynomialLimit = 1f / 16;  // これ以上では 1 - e^(-2x) の桁落ちが 4 ビット未満に収まる
    private const int SingleTanhMargin = 1 << 15;
    private const int SingleLogisticMargin = 1 << 12;

    // tanh(x)/x のべき級数の係数
    private const double TanhC3 = -1.0 / 3, TanhC5 = 2.0 / 15, TanhC7 = -17.0 / 315, TanhC9 = 62.0 / 2835;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T Tanh<T>(T x) where T : IHyperbolicFunctions<T>
    {
        if (typeof(T) == typeof(double))
        {
            return Unsafe.BitCast<double, T>(Tanh(Unsafe.BitCast<T, double>(x)));
        }

        if (typeof(T) == typeof(float))
        {
            return Unsafe.BitCast<float, T>(TanhSingle(Unsafe.BitCast<T, float>(x)));
        }

        return T.Tanh(x);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float TanhSingle(float x)
    {
        float magnitude = MathF.Abs(x);
        double value;
        if (magnitude < SingleTanhPolynomialLimit)
        {
            if (magnitude < SingleTanhIdentityLimit)
            {
                return x;
            }

            double v = x;
            double z = v * v;
            double p = double.MultiplyAddEstimate(double.MultiplyAddEstimate(double.MultiplyAddEstimate(TanhC9, z, TanhC7), z, TanhC5), z, TanhC3);
            value = double.MultiplyAddEstimate(v * z, p, v);
        }
        else
        {
            // tanh(x) = (1 - e^(-2x)) / (1 + e^(-2x))
            double t = -x * (2 * ExpInvLn2N);
            // NaN もここで除かれる。
            if (!(Math.Abs(t) <= SinglePowLimit))
            {
                return TanhSingleSlow(x);
            }

            double e = SingleExp2(t);
            value = (1 - e) / (1 + e);
        }

        return IsSafelyRounded(value, SingleTanhMargin) ? (float)value : TanhSingleSlow(x);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static float TanhSingleSlow(float x) => (float)Tanh((double)x);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float LogisticSingle(float x)
    {
        // x < 0 でも |t| の上限までは e^(-x) がオーバーフローしないので、符号で式を分けない。
        double t = -x * ExpInvLn2N;
        if (Math.Abs(t) <= SinglePowLimit)
        {
            double value = 1 / (1 + SingleExp2(t));
            if (IsSafelyRounded(value, SingleLogisticMargin))
            {
                return (float)value;
            }
        }

        return LogisticSingleSlow(x);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static float LogisticSingleSlow(float x) => (float)XMath.LogisticOf(x);
}
