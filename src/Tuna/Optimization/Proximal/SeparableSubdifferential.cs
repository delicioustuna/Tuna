namespace Tuna.Optimization.Proximal;

// Built-in separable functions whose (limiting) subdifferential has a closed form. Gist confirms stationarity with the residual
// max_i dist(−gᵢ, ∂hᵢ(xᵢ)), because the subgradient element computed from a proximal step misses a shrinkage below the rounding of v = x − t∇f(x).
internal interface ISeparableSubdifferential
{
    double StationarityResidual(ReadOnlySpan<double> x, ReadOnlySpan<double> gradient);
}

internal static class Subdifferentials
{
    // dist(−g, ∂ρ(x)) for ρ(x) = r(|x|) with r'(0⁺) = slope and r'(|x|) = derivative at x ≠ 0. NaN propagates.
    public static double Symmetric(double x, double g, double slope, double derivative)
        => x == 0 ? Math.Max(Math.Abs(g) - slope, 0) : Math.Abs(x > 0 ? g + derivative : g - derivative);

    // dist(−g, N(x)) for the indicator of [lower, upper]; +∞ outside the interval.
    public static double Interval(double x, double g, double lower, double upper)
    {
        if (!(x >= lower && x <= upper))
        {
            return double.IsNaN(g) || double.IsNaN(x) ? double.NaN : double.PositiveInfinity;
        }

        if (lower == upper)
        {
            return double.IsNaN(g) ? double.NaN : 0;
        }

        return x == lower ? Math.Max(-g, 0) : x == upper ? Math.Max(g, 0) : Math.Abs(g);
    }
}
