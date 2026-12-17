namespace Tuna.Optimization.Proximal;

// Edges of the nonconvex thresholding rules. Each edge is the largest double not exceeding a real threshold (+∞ when the threshold
// exceeds MaxValue), so the kernel's single comparison m ≤ edge decides m ≤ threshold exactly, including the ties at hard thresholds and jumps.
// A threshold is a sum of products of the parameters, or the square root of a product. Every factor is normalized to [1, 2) by a power of two
// and the sum is held as a nonoverlapping expansion (Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric
// Predicates", 1997), so no intermediate overflows or underflows.
internal static class ThresholdEdges
{
    // Positive terms more than 2^-300 below the next larger term are dropped. The kept terms are products of two normalized factors, so their sum
    // is a multiple of about 2^-106 times its smallest term, and a smaller positive addend cannot move it past the next double.
    private const int TermGap = 300;

    // In FloorSqrt the low part of a + 1 is kept down to 2^-300 relative; below that, c² − (high part) is either 0 or at least 2^-208 relative,
    // so only its sign matters.
    private const int LowPartLimit = -300;

    // Largest double ≤ 2^scale·(x₁y₁ + x₂y₂ + x₃y₃) for non-negative finite arguments, or +∞ when the sum exceeds MaxValue.
    public static double FloorOfSum(int scale, double x1, double y1, double x2 = 0, double y2 = 0, double x3 = 0, double y3 = 0)
    {
        Span<double> first = stackalloc double[3];
        Span<double> second = stackalloc double[3];
        Span<int> exponents = stackalloc int[3];
        int count = 0;
        Add(x1, y1, first, second, exponents, ref count);
        Add(x2, y2, first, second, exponents, ref count);
        Add(x3, y3, first, second, exponents, ref count);
        if (count == 0)
        {
            return 0;
        }

        // 指数の降順に並べ、間隔が TermGap を超えたところから先を捨てる
        for (int i = 1; i < count; i++)
        {
            for (int j = i; j > 0 && exponents[j] > exponents[j - 1]; j--)
            {
                (first[j], first[j - 1]) = (first[j - 1], first[j]);
                (second[j], second[j - 1]) = (second[j - 1], second[j]);
                (exponents[j], exponents[j - 1]) = (exponents[j - 1], exponents[j]);
            }
        }

        int kept = 1;
        while (kept < count && exponents[kept - 1] - exponents[kept] <= TermGap)
        {
            kept++;
        }

        int top = exponents[0];
        Span<double> sum = stackalloc double[2 * 3];
        int length = 0;
        for (int i = 0; i < kept; i++)
        {
            double factor = Math.ScaleB(1.0, exponents[i] - top);
            var (high, low) = TwoProduct(first[i], second[i]);
            length = Grow(sum, length, low * factor);
            length = Grow(sum, length, high * factor);
        }

        return FloorBy(Math.ScaleB(Approximate(sum[..length]), top + scale), sum[..length], top + scale);
    }

    // Largest double c with c² ≤ 2^scale·x₁·x₂·x₃·(high + low) for non-negative finite factors and high + low > 0 with |low| ≤ ulp(high),
    // or +∞ when the square root exceeds MaxValue.
    public static double FloorSqrt(int scale, double x1, double x2, double x3, double high, double low = 0)
    {
        if (x1 == 0 || x2 == 0 || x3 == 0)
        {
            return 0;
        }

        int e1 = Math.ILogB(x1), e2 = Math.ILogB(x2), e3 = Math.ILogB(x3), eh = Math.ILogB(high);
        double n1 = Math.ScaleB(x1, -e1), n2 = Math.ScaleB(x2, -e2), n3 = Math.ScaleB(x3, -e3), nh = Math.ScaleB(high, -eh);
        int total = e1 + e2 + e3 + eh + scale, half = total >> 1;
        double parity = total - 2 * half == 0 ? 1.0 : 2.0;

        // c² ≤ 2^(2·half)·Q を、正規化した積 Q の展開と c' = c·2^-half で判定する
        Span<double> pair = stackalloc double[2];
        Span<double> four = stackalloc double[4];
        Span<double> product = stackalloc double[8];
        Span<double> lowProduct = stackalloc double[8];
        (pair[1], pair[0]) = TwoProduct(n1 * parity, n2);
        Scale(pair, n3, four);
        Scale(four, nh, product);
        int lowLength = 0, tie = 0;
        double nl = 0;
        if (low != 0)
        {
            if (Math.ILogB(low) - eh >= LowPartLimit)
            {
                nl = Math.ScaleB(low, -eh);
                Scale(four, nl, lowProduct);
                lowLength = 8;
            }
            else
            {
                tie = low > 0 ? 1 : -1;
            }
        }

        // Q = 2^s·n₁n₂n₃(nₕ + nₗ) ∈ [1, 33)
        Span<double> bound = stackalloc double[16];
        product.CopyTo(bound);
        int length = 8;
        foreach (double term in lowProduct[..lowLength])
        {
            length = Grow(bound, length, term);
        }

        double estimate = Math.ScaleB(Math.Sqrt(parity * n1 * n2 * n3 * (nh + nl)), half);
        return FloorBy(estimate, bound[..length], half, squared: true, tie);
    }

    // x·y as its rounded value and rounding error (0 when the product is not finite).
    public static (double High, double Low) Product(double x, double y)
    {
        double p = x * y;
        return (p, double.IsFinite(p) ? Math.FusedMultiplyAdd(x, y, -p) : 0);
    }

    // 2^scale·x·y·z for non-negative finite factors with a single final rounding of the exponent, so no intermediate overflows or underflows
    // (used for the saturation values of the penalties).
    public static double ScaledProduct(int scale, double x, double y, double z)
    {
        if (x == 0 || y == 0 || z == 0)
        {
            return 0;
        }

        int ex = Math.ILogB(x), ey = Math.ILogB(y), ez = Math.ILogB(z);
        return Math.ScaleB(Math.ScaleB(x, -ex) * Math.ScaleB(y, -ey) * Math.ScaleB(z, -ez), ex + ey + ez + scale);
    }

    // Sign of x + y + z, computed exactly.
    public static int SignOfSum(double x, double y, double z)
    {
        Span<double> sum = stackalloc double[3];
        sum[0] = x;
        int length = Grow(sum, 1, y);
        length = Grow(sum, length, z);
        return Sign(sum[..length]);
    }

    // x + y + z rounded from the exact sum (the sign is always correct).
    public static double RoundedSum(double x, double y, double z)
    {
        Span<double> sum = stackalloc double[3];
        sum[0] = x;
        int length = Grow(sum, 1, y);
        length = Grow(sum, length, z);
        return Approximate(sum[..length]);
    }

    // Sign of 2^scale·x·y − z for non-negative finite arguments, computed exactly.
    public static int SignOfProductMinus(int scale, double x, double y, double z)
    {
        if (x == 0 || y == 0)
        {
            return z > 0 ? -1 : 0;
        }

        if (z == 0)
        {
            return 1;
        }

        int ex = Math.ILogB(x), ey = Math.ILogB(y), ez = Math.ILogB(z);
        int gap = ex + ey + scale - ez;
        if (gap >= 2)
        {
            return 1;
        }

        if (gap <= -3)
        {
            return -1;
        }

        double factor = Math.ScaleB(1.0, gap);
        var (high, low) = TwoProduct(Math.ScaleB(x, -ex), Math.ScaleB(y, -ey));
        Span<double> sum = stackalloc double[3];
        sum[0] = low * factor;
        sum[1] = high * factor;
        int length = Grow(sum, 2, -Math.ScaleB(z, -ez));
        return Sign(sum[..length]);
    }

    private static void Add(double x, double y, Span<double> first, Span<double> second, Span<int> exponents, ref int count)
    {
        if (x == 0 || y == 0)
        {
            return;
        }

        int ex = Math.ILogB(x), ey = Math.ILogB(y);
        first[count] = Math.ScaleB(x, -ex);
        second[count] = Math.ScaleB(y, -ey);
        exponents[count] = ex + ey;
        count++;
    }

    // Largest double c with c ≤ 2^exponent·X (or c² ≤ 2^(2·exponent)·X when squared) for the expansion X in [1, 12) (in [1, 33) when squared).
    // At equality the infinitesimal tie (the sign of a dropped term) decides. Returns +∞ when MaxValue is below the bound.
    private static double FloorBy(double estimate, ReadOnlySpan<double> expansion, int exponent, bool squared = false, int tie = 0)
    {
        double c = double.IsFinite(estimate) ? estimate : double.MaxValue;
        if (Compare(c, expansion, exponent, squared, tie) > 0)
        {
            do
            {
                c = Math.BitDecrement(c);
            }
            while (Compare(c, expansion, exponent, squared, tie) > 0);
            return c;
        }

        while (c < double.MaxValue)
        {
            double next = Math.BitIncrement(c);
            if (Compare(next, expansion, exponent, squared, tie) > 0)
            {
                return c;
            }

            c = next;
        }

        return Compare(double.MaxValue, expansion, exponent, squared, tie) < 0 ? double.PositiveInfinity : double.MaxValue;
    }

    // Sign of c − 2^exponent·X, or of c² − 2^(2·exponent)·(X + tie·δ) for an infinitesimal δ > 0 when squared.
    private static int Compare(double c, ReadOnlySpan<double> expansion, int exponent, bool squared, int tie)
    {
        double scaled = Math.ScaleB(c, -exponent);
        if (scaled >= (squared ? 8 : 16))
        {
            return 1;
        }

        if (scaled < 0.5)
        {
            return -1;
        }

        Span<double> difference = stackalloc double[expansion.Length + 2];
        for (int i = 0; i < expansion.Length; i++)
        {
            difference[i] = -expansion[i];
        }

        int length = expansion.Length;
        if (squared)
        {
            var (high, low) = TwoProduct(scaled, scaled);
            length = Grow(difference, length, low);
            length = Grow(difference, length, high);
        }
        else
        {
            length = Grow(difference, length, scaled);
        }

        int sign = Sign(difference[..length]);
        return sign != 0 ? sign : -tie;
    }

    private static int Sign(ReadOnlySpan<double> expansion)
    {
        for (int i = expansion.Length - 1; i >= 0; i--)
        {
            if (expansion[i] != 0)
            {
                return expansion[i] > 0 ? 1 : -1;
            }
        }

        return 0;
    }

    private static double Approximate(ReadOnlySpan<double> expansion)
    {
        double sum = 0;
        foreach (double term in expansion)
        {
            sum += term;
        }

        return sum;
    }

    // Adds b to the nonoverlapping expansion e[0..length) (increasing magnitude); the result occupies e[0..length + 1).
    private static int Grow(Span<double> e, int length, double b)
    {
        double q = b;
        for (int i = 0; i < length; i++)
        {
            (q, e[i]) = TwoSum(q, e[i]);
        }

        e[length] = q;
        return length + 1;
    }

    // h = e·b for a nonoverlapping expansion e; h has twice the length of e.
    private static void Scale(ReadOnlySpan<double> e, double b, Span<double> h)
    {
        var (q, low) = TwoProduct(e[0], b);
        h[0] = low;
        for (int i = 1; i < e.Length; i++)
        {
            var (high, small) = TwoProduct(e[i], b);
            (q, h[2 * i - 1]) = TwoSum(q, small);
            (q, h[2 * i]) = TwoSum(high, q);
        }

        h[2 * e.Length - 1] = q;
    }

    private static (double Sum, double Error) TwoSum(double a, double b)
    {
        double s = a + b;
        double bb = s - a;
        return (s, (a - (s - bb)) + (b - bb));
    }

    private static (double Product, double Error) TwoProduct(double a, double b)
    {
        double p = a * b;
        return (p, Math.FusedMultiplyAdd(a, b, -p));
    }
}
