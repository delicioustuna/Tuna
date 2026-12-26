using Tuna.RandomSource;

namespace Tuna.Statistics.Distributions;

// 64 ビット乱数から層番号（下位 8 ビット）、符号（第 8 ビット）、層内一様乱数（上位 53 ビット）を独立に取り、Doornik (2005) の相関を避ける。
// 裾は正規分布で Marsaglia (1964) の棄却法、指数分布で無記憶性を用いる。
internal static partial class Ziggurat
{
    private const double Unit53 = 1.0 / (1UL << 53);

    internal static double StandardNormal(IRandomSource random)
    {
        Table table = NormalTable;
        while (true)
        {
            ulong bits = random.NextUInt64();
            int i = (int)(bits & 0xFF);
            bool negative = (bits & 0x100) != 0;
            double x = (bits >> 11) * Unit53 * table.X[i];
            if (x < table.X[i + 1])
            {
                return negative ? -x : x;
            }

            if (i == 0)
            {
                // 裾 x > r: 指数分布2つによる棄却法（Marsaglia 1964）
                double a, b;
                do
                {
                    a = StandardExponential(random) / table.R;
                    b = StandardExponential(random);
                }
                while (b + b < a * a);

                x = table.R + a;
                return negative ? -x : x;
            }

            double y = table.F[i] + random.NextDouble() * (table.F[i + 1] - table.F[i]);
            if (y < LinearAlgebra.DenseElementwise.Exp(-0.5 * x * x))
            {
                return negative ? -x : x;
            }
        }
    }

    internal static double StandardExponential(IRandomSource random)
    {
        Table table = ExponentialTable;
        double offset = 0;
        while (true)
        {
            ulong bits = random.NextUInt64();
            int i = (int)(bits & 0xFF);
            double x = (bits >> 11) * Unit53 * table.X[i];
            if (x < table.X[i + 1])
            {
                return offset + x;
            }

            if (i == 0)
            {
                // 裾 x > r: 無記憶性により r + (指数分布)
                offset += table.R;
                continue;
            }

            double y = table.F[i] + random.NextDouble() * (table.F[i + 1] - table.F[i]);
            if (y < LinearAlgebra.DenseElementwise.Exp(-x))
            {
                return offset + x;
            }
        }
    }

    // 層の右端 X[i]（X[0] は最下層の等面積長方形幅、X[1] = r、X[256] = 0）と密度 F[i] = f(X[i])
    private sealed class Table(double r, double[] x, double[] f)
    {
        internal readonly double[] X = x;
        internal readonly double[] F = f;
        internal readonly double R = r;
    }
}
