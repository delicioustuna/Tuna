using Tuna.LinearAlgebra;

namespace Tuna.Optimization.Proximal;

internal static class ProximalSteps
{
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

    // (a − b)ᵀ(x − y)
    public static double Curvature(double[] a, double[] b, double[] x, double[] y)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            sum += (a[i] - b[i]) * (x[i] - y[i]);
        }

        return sum;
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
}
