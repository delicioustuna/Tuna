using Tuna.LinearAlgebra;

namespace Tuna.Optimization.Proximal;

internal static class ProximalSteps
{
    // Exponent(0, scale) の値。有限な値の指数（2 のべき乗の正規化を含めて ±数千）より十分小さい
    private const int NoExponent = -100_000;

    public static double EvaluateWithGradient<TSmooth>(TSmooth smooth, double[] x, double[] gradient, ref long evaluations)
        where TSmooth : IDifferentiableObjectiveFunction
    {
        Array.Clear(gradient);
        evaluations++;
        return smooth.Evaluate(x, gradient);
    }

    // 勾配の向きに少し動かした点との勾配の差から L ≈ ‖Δ∇f‖/‖Δx‖ を見積もり、1/L を返す
    public static double EstimateStep<TSmooth>(TSmooth smooth, double[] x, double[] gradient, double[] probe, double[] probeGradient, ref long evaluations)
        where TSmooth : IDifferentiableObjectiveFunction
    {
        double gnorm = Blas.Norm2(gradient), xnorm = Blas.Norm2(x);
        if (!(gnorm > 0))
        {
            return 1;
        }

        double h = 1e-4 * Math.Max(1, xnorm) / gnorm;
        for (int i = 0; i < x.Length; i++)
        {
            probe[i] = x[i] - h * gradient[i];
        }

        EvaluateWithGradient(smooth, probe, probeGradient, ref evaluations);
        double change = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double d = probeGradient[i] - gradient[i];
            change += d * d;
        }

        double lipschitz = Math.Sqrt(change) / (h * gnorm);
        return lipschitz > 0 && double.IsFinite(lipschitz) ? 1 / lipschitz : 1;
    }

    public static bool AllFinite(double[] values)
    {
        foreach (double v in values)
        {
            if (!double.IsFinite(v))
            {
                return false;
            }
        }

        return true;
    }

    // 2 のべき乗による正規化の指数: max|aᵢ − bᵢ| ∈ [2^k, 2^(k+1))。差がすべて 0 なら 0、有限でなければ int.MaxValue。
    // 2^-k が正規化数に収まるよう [−1000, 1000] に制限する
    public static int DifferenceExponent(double[] a, double[] b)
    {
        double max = 0;
        for (int i = 0; i < a.Length; i++)
        {
            max = Math.Max(max, Math.Abs(a[i] - b[i]));
        }

        return !double.IsFinite(max) ? int.MaxValue : max == 0 ? 0 : Math.Clamp(Math.ILogB(max), -1000, 1000);
    }

    // Σ ((aᵢ − bᵢ)·2^-k)((cᵢ − dᵢ)·2^-j)
    public static double ScaledDot(double[] a, double[] b, int k, double[] c, double[] d, int j)
    {
        double sk = Math.ScaleB(1.0, -k), sj = Math.ScaleB(1.0, -j), sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            sum += ((a[i] - b[i]) * sk) * ((c[i] - d[i]) * sj);
        }

        return sum;
    }

    // Σ (aᵢ − bᵢ)(cᵢ − dᵢ)（d が null なら Σ (aᵢ − bᵢ)cᵢ）を sum·2^exponent（sum は 0 か 1 ≤ |sum| < 2）の形で返し、
    // 呼び出し側の除算や比較が途中でオーバーフローしないようにする。どの積もオーバーフロー・アンダーフローしなければそのままの和を、
    // そうでなければ各積を仮数と指数に分けて最も大きい積の指数にそろえた和を正規化する。
    // 全体の最大値で一律に正規化すると、別の成分の大きな値に合わせた倍率で小さな成分どうしの積が 0 に丸められるため、積ごとに指数を求める。
    // 差が有限でなければ NaN を返す
    public static double ScaledDot(double[] a, double[] b, double[] c, double[]? d, out int exponent)
    {
        exponent = 0;
        double sum = 0;
        bool underflow = false;
        for (int i = 0; i < a.Length; i++)
        {
            double u = a[i] - b[i], v = d is null ? c[i] : c[i] - d[i], product = u * v;
            underflow |= Math.Abs(product) < NumericConstants.MinNormal && u != 0 && v != 0;
            sum += product;
        }

        if (double.IsFinite(sum) && !underflow)
        {
            return Normalize(sum, 0, out exponent);
        }

        int largest = NoExponent;
        for (int i = 0; i < a.Length; i++)
        {
            double u = a[i] - b[i], v = d is null ? c[i] : c[i] - d[i];
            if (!double.IsFinite(u) || !double.IsFinite(v))
            {
                return double.NaN;
            }

            if (u != 0 && v != 0)
            {
                largest = Math.Max(largest, Math.ILogB(u) + Math.ILogB(v));
            }
        }

        sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double u = a[i] - b[i], v = d is null ? c[i] : c[i] - d[i];
            if (u != 0 && v != 0)
            {
                int eu = Math.ILogB(u), ev = Math.ILogB(v);
                sum += Math.ScaleB(Math.ScaleB(u, -eu) * Math.ScaleB(v, -ev), eu + ev - largest);
            }
        }

        return Normalize(sum, largest, out exponent);
    }

    // value·2^scale を、0 か 1 ≤ |mantissa| < 2 の mantissa·2^exponent の形に正規化する
    private static double Normalize(double value, int scale, out int exponent)
    {
        if (value == 0)
        {
            exponent = 0;
            return 0;
        }

        int shift = Math.ILogB(value);
        exponent = scale + shift;
        return Math.ScaleB(value, -shift);
    }

    // 有限な value·2^scale の指数。0 には NoExponent を返し、指数をそろえる比較で無視されるようにする
    public static int Exponent(double value, int scale) => value == 0 ? NoExponent : Math.ILogB(value) + scale;

    // a·2^i ≤ b·2^j を、大きい方の指数にそろえて途中のオーバーフローなしに判定する
    public static bool ScaledLessOrEqual(double a, int i, double b, int j)
    {
        int common = Math.Max(Exponent(a, i), Exponent(b, j));
        return Math.ScaleB(a, i - common) <= Math.ScaleB(b, j - common);
    }
}
