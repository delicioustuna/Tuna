using static Tuna.NumericConstants;

namespace Tuna;

public static partial class XMath
{
    public static partial class Special
    {
        // min(a, b) がこの値以上なら求積を使う。連分数の反復回数は中心付近で min(a, b)^(1/3) に比例して増える。
        private const double IncompleteBetaShapeQuadratureMin = 100;

        // 求積の打ち切り点では被積分関数が最大値の e⁻⁴⁶ 未満になる。
        private const double IncompleteBetaShapeQuadratureDepth = 46;

        private static readonly (double[] Nodes, double[] Weights) IncompleteBetaShapeRule = CreateGaussLegendreRule(16);

        // 求積区間を打ち切り点に対するこの比で 3 つに分ける（被積分関数の減衰が速い原点の近くを細かくする）。
        private static readonly double[] IncompleteBetaShapePanels = [0.1, 0.35, 1];

        // ψ(z) の漸近展開の係数 B₂ₖ/(2k)（k = 1, …, 8）
        private static readonly double[] DigammaShiftCoefficients =
        [
            1.0 / 12, -1.0 / 120, 1.0 / 252, -1.0 / 240, 1.0 / 132, -691.0 / 32760, 1.0 / 12, -3617.0 / 8160,
        ];

        // (∂ln T/∂a, ∂ln T/∂b)（T = Iₓ(a, b)、upper = true なら T = 1 - Iₓ(a, b)）。
        // 直接計算する側の裾を微分し、もう一方は ∂ln(1 - T) = -T/(1 - T) ∂ln T で求める。
        internal static (double A, double B) LogRegularizedIncompleteBetaShapeDerivatives(double a, double b, double x, bool upper)
        {
            if (TryIncompleteBetaSpecialCase(a, b, x, out double i, out _))
            {
                if (double.IsNaN(i))
                {
                    return (double.NaN, double.NaN);
                }

                // 端点では裾の対数の極限の微分を返す（Iₓ ≈ xᵃ/(a B(a, b)) と対称性から）。
                bool zero = i == 0;
                if (zero == upper)
                {
                    return (0, 0);
                }

                return zero ? (double.NegativeInfinity, DigammaShift(b, a)) : (DigammaShift(a, b), double.NegativeInfinity);
            }

            double y = 1 - x;
            double lambda = -IncompleteBetaCenterDeviation(a, b, x, y);
            bool directUpper = Math.Min(a, b) > 1 ? lambda < 0 : !UseIncompleteBetaLowerFraction(a, b, x);
            var (first, second) = directUpper
                ? LowerBetaShapeDerivatives(b, a, y, x, -lambda)
                : LowerBetaShapeDerivatives(a, b, x, y, lambda);
            var (da, db) = directUpper ? (second, first) : (first, second);
            if (directUpper == upper)
            {
                return (da, db);
            }

            LogIncompleteBetaCore(a, b, x, y, out double logI, out double logComplement);
            double logRatio = directUpper ? logComplement - logI : logI - logComplement;
            return directUpper
                ? (ComplementBetaShapeDerivative(logRatio, da, a), ComplementBetaShapeDerivative(logRatio, db, a + b))
                : (ComplementBetaShapeDerivative(logRatio, da, a + b), ComplementBetaShapeDerivative(logRatio, db, b));
        }

        // x = e^logX が正規化数未満なら、値の計算（LogRegularizedIncompleteBetaBelowMinNormal）と同じ式を微分する。
        internal static (double A, double B) LogRegularizedIncompleteBetaShapeDerivativesFromLog(double a, double b, double logX, bool upper) =>
            LogRegularizedIncompleteBetaShapeDerivativesFromLog(a, b, logX, Math.Exp(Math.Log(b) + logX), upper);

        // v = bx は呼び出し側が x を経由せずに求めた値。
        internal static (double A, double B) LogRegularizedIncompleteBetaShapeDerivativesFromLog(double a, double b, double logX, double v,
            bool upper)
        {
            if (logX >= Math.Log(MinNormal))
            {
                return LogRegularizedIncompleteBetaShapeDerivatives(a, b, Math.Exp(logX), upper);
            }

            double da, db, logI;
            if (v >= MachineEpsilon)
            {
                // Iₓ(a, b) = K P(a, v) の ∂v/∂b = v/b から、∂ln I/∂b = ∂ln K/∂b + vᵃe⁻ᵛ/(Γ(a) P(a, v))/b。
                double logP = LogRegularizedGammaP(a, v);
                var (logK, shapeA, shapeB) = LogLargeGammaShiftRatio(b, a);
                var (mantissa, exponent) = ScaledGammaTailPrefixRatio(a, v, logP, upper: false);
                da = shapeA + LogRegularizedGammaPShapeDerivative(a, v);
                // b の指数を先に外し、正規化数未満になりうる R/b の丸めを最後の 1 回にする。
                int scale = Math.ILogB(b);
                db = shapeB + Math.ScaleB(mantissa / Math.ScaleB(b, -scale), (int)Math.Clamp(exponent - scale, int.MinValue, int.MaxValue));
                logI = double.IsNegativeInfinity(logP) ? logP : logK + logP;
            }
            else
            {
                da = logX + NextDigammaDifference(a, b);
                db = DigammaShift(b, a);
                logI = LogRegularizedIncompleteBetaLeadingTerm(a, b, logX);
            }

            if (!upper)
            {
                return (da, db);
            }

            double logRatio = logI - Log1mExp(logI);
            return (ComplementBetaShapeDerivative(logRatio, da, a + b), ComplementBetaShapeDerivative(logRatio, db, b));
        }

        // 下側の裾 I_z(p, q) の形状微分（w = 1 - z、λ = p - (p + q)z）。呼び出し側は小さい方の裾、
        // または min(p, q) ≤ 1 で連分数の収束域の側を選ぶ。
        private static (double P, double Q) LowerBetaShapeDerivatives(double p, double q, double z, double w, double lambda)
        {
            if (p <= 1)
            {
                return LowerBetaShapeSeries(p, q, z);
            }

            return Math.Min(p, q) >= IncompleteBetaShapeQuadratureMin
                ? LowerBetaShapeQuadrature(p, q, z, w, lambda)
                : LowerBetaShapeFraction(p, q, z, w, lambda);
        }

        // べき級数 I_z(p, q) = zᵖ/(p B(p, q)) · S、S = 1 + p Σⱼ cⱼ zʲ/(p + j)（cⱼ = (1 - q)ⱼ/j!）。
        // ∂S/∂q には p が掛かるので、p が小さくても ∂ln I/∂q = ψ(p + q) - ψ(q) + ∂ln S/∂q は桁落ちしない。
        private static (double P, double Q) LowerBetaShapeSeries(double p, double q, double z)
        {
            double term = 1;
            double termDerivative = 0;
            double sum = 0;
            double shapeSum = 0;
            double otherSum = 0;
            for (int j = 1; j < MaxIterations; j++)
            {
                double ratio = (j - q) * z / j;
                termDerivative = termDerivative * ratio - term * z / j;
                term *= ratio;
                double inverse = 1 / (p + j);
                double value = term * inverse;
                double shape = value * j * inverse;
                double other = termDerivative * inverse;
                sum += value;
                shapeSum += shape;
                otherSum += other;

                // j > qz の後は |ratio| < 1 で項の絶対値が単調に減る。
                if (j > q * z && Math.Abs(value) <= MachineEpsilon * Math.Abs(sum)
                    && Math.Abs(shape) <= MachineEpsilon * Math.Abs(shapeSum) && Math.Abs(other) <= MachineEpsilon * Math.Abs(otherSum))
                {
                    break;
                }
            }

            double series = 1 + p * sum;
            double logPrefix = q >= 1 ? LogCoordinateDigammaShift(z, p + 1, q - 1) : Math.Log(z) - DigammaShift(p + q, 1 - q);
            return (logPrefix + shapeSum / series, DigammaShift(q, p) + p * (otherSum / series));
        }

        // BFRAC（I_z(p, q) = zᵖ wᑫ/B(p, q) · R）を前進モードで微分する。
        // ln z - ψ(p) + ψ(p + q) ≤ 0 と ∂ln R/∂p ≤ 0（q 側はともに非負）は同符号なので、和は桁落ちしない。
        private static (double P, double Q) LowerBetaShapeFraction(double p, double q, double z, double w, double lambda)
        {
            var (prefixP, prefixQ) = BetaShapePrefixDerivatives(p, q, z, w, lambda);
            double c = 1 + lambda;
            double first = p + 1;
            double scale = 1 + 1 / p;

            // 初期値 (aₙ, bₙ, aₙ₊₁, bₙ₊₁) = (0, 1, 1, pc/(p + 1)) を bₙ₊₁ で割っておく（λ が大きいと pc がオーバーフローする）
            var initial = new ShapeDual(1, 0, 0) / new ShapeDual(c / scale, c / first / first + w / scale, -z / scale);
            var previousNumerator = new ShapeDual(0, 0, 0);
            var previousDenominator = initial;
            var numerator = initial;
            var denominator = new ShapeDual(1, 0, 0);
            var fraction = initial;
            for (int iteration = 1; iteration < MaxIterations; iteration++)
            {
                double n = iteration;
                double s = p + 2 * n - 1;
                double shifted = p + n - 1;
                double total = q + shifted;
                double ratio = shifted / s;

                // α = (p + n - 1)(p + q + n - 1) n (q - n) z²/(p + 2n - 1)²。
                // λ ≥ 0（(p + q)z ≤ p）で有界な (p + q + n - 1)z/s と (q - n)z の積としてオーバーフローを避ける。
                double qz = (q - n) * z;
                double alpha = ratio * (total * z / s) * n * qz;
                // q が大きいと 2q や (p + q + n - 1)s がオーバーフローするので、先に z や片方の因子で割る。
                double alphaP = alpha * (n / shifted / s + (n - q) / total / s);
                double alphaQ = ratio * (n * z / s) * ((p - 1) * z + 2 * (q * z));
                double weight = (p + n) / (s + 2);
                double offset = c + n * (1 + w);
                double beta = n + n * qz / s + weight * offset;
                double betaP = -n * qz / (s * s) + (n + 1) / ((s + 2) * (s + 2)) * offset + weight * w;
                double betaQ = n * z / s - weight * z;
                var alphaDual = new ShapeDual(alpha, alphaP, alphaQ);
                var betaDual = new ShapeDual(beta, betaP, betaQ);

                var nextNumerator = alphaDual * previousNumerator + betaDual * numerator;
                var nextDenominator = alphaDual * previousDenominator + betaDual * denominator;
                var previous = fraction;
                fraction = nextNumerator / nextDenominator;
                if (Math.Abs(fraction.Value - previous.Value) <= MachineEpsilon * fraction.Value
                    && Math.Abs(fraction.P - previous.P) <= MachineEpsilon * (Math.Abs(fraction.P) + Math.Abs(prefixP) * fraction.Value)
                    && Math.Abs(fraction.Q - previous.Q) <= MachineEpsilon * (Math.Abs(fraction.Q) + Math.Abs(prefixQ) * fraction.Value))
                {
                    break;
                }

                // 分母で割って正規化する。導関数も一緒に割るので、漸化式の大きさに比例した丸め誤差が蓄積しない。
                previousNumerator = numerator / nextDenominator;
                previousDenominator = denominator / nextDenominator;
                numerator = fraction;
                denominator = new ShapeDual(1, 0, 0);
            }

            return (prefixP + fraction.P / fraction.Value, prefixQ + fraction.Q / fraction.Value);
        }

        // ∂ln I/∂p = ln z - ψ(p) + ψ(p + q) - E[v]、∂ln I/∂q = ln w - ψ(q) + ψ(p + q) + E[g]。
        // E は t = z e⁻ᵛ（v ≥ 0）と変数変換した条件付き分布 ∝ e^h(v)、h(v) = -pv + (q - 1)g(v)、g(v) = ln((1 - t)/w) の期待値。
        // h は λ ≥ 0 で h'(0) < 0 の凹関数なので、e^h(v) が e⁻⁴⁶ まで減る区間をガウス・ルジャンドル則で積分する。
        private static (double P, double Q) LowerBetaShapeQuadrature(double p, double q, double z, double w, double lambda)
        {
            var (prefixP, prefixQ) = BetaShapePrefixDerivatives(p, q, z, w, lambda);
            double slope = (lambda + z) / w;
            double ratio = z / w;
            // 平方根を分けて 92(q - 1) のオーバーフローを避ける。
            double curvature = Math.Sqrt(2 * IncompleteBetaShapeQuadratureDepth) * Math.Sqrt(q - 1) * Math.Sqrt(z) / w;
            double limit = 2 * IncompleteBetaShapeQuadratureDepth / (slope + double.Hypot(slope, curvature));
            if (!(limit > 0))
            {
                return (prefixP, prefixQ);
            }

            for (int iteration = 0; iteration < 64; iteration++)
            {
                // h'(v) = -s - (q - 1)r(e⁻ᵛu/(1 + u) + 1 - e⁻ᵛ) は負の項の和なので、p と (q - 1)r の打ち消しが起きない
                double fraction = -Expm1(-limit);
                double u = ratio * fraction;
                double derivative = -slope - (q - 1) * ratio * ((1 - fraction) * u / (1 + u) + fraction);
                double step = (BetaShapeQuadratureExponent(limit, slope, ratio, q, out _) + IncompleteBetaShapeQuadratureDepth) / derivative;
                limit -= step;
                if (Math.Abs(step) <= 1e-3 * limit)
                {
                    break;
                }
            }

            var (nodes, weights) = IncompleteBetaShapeRule;
            double mass = 0, logShift = 0, logGap = 0;
            double start = 0;
            foreach (double end in IncompleteBetaShapePanels)
            {
                double half = 0.5 * (end - start) * limit, middle = 0.5 * (end + start) * limit;
                for (int k = 0; k < nodes.Length; k++)
                {
                    for (int side = -1; side <= 1; side += 2)
                    {
                        double v = middle + side * half * nodes[k];
                        double density = weights[k] * half * Math.Exp(BetaShapeQuadratureExponent(v, slope, ratio, q, out double gap));
                        mass += density;
                        logShift += density * v;
                        logGap += density * gap;
                    }
                }

                start = end;
            }

            return (prefixP - logShift / mass, prefixQ + logGap / mass);
        }

        // h(v) = -sv + (q - 1)(g(v) - rv)（s = -h'(0)、r = z/w）を、g(v) - rv = Log1pmx(u) + r((1 - e⁻ᵛ) - v)（u = r(1 - e⁻ᵛ)）
        // の 2 次以上の項から求める。gap に g(v) を返す。
        private static double BetaShapeQuadratureExponent(double v, double slope, double ratio, double q, out double gap)
        {
            double fraction = -Expm1(-v);
            double u = ratio * fraction;
            gap = Log1p(u);
            return -slope * v + (q - 1) * (Log1pmx(u) + ratio * OneMinusExpMinusSelf(v));
        }

        // (1 - e⁻ᵛ) - v（v ≥ 0）
        private static double OneMinusExpMinusSelf(double v)
        {
            if (v >= 0.5)
            {
                return -Expm1(-v) - v;
            }

            double term = -0.5 * v * v;
            double sum = term;
            for (int k = 3; k < 40; k++)
            {
                term *= -v / k;
                sum += term;
                if (Math.Abs(term) <= MachineEpsilon * Math.Abs(sum))
                {
                    break;
                }
            }

            return sum;
        }

        // (ln z - ψ(p) + ψ(p + q), ln w - ψ(q) + ψ(p + q))。中心 z ≈ p/(p + q) の付近では
        // ln(z(p + q)/p) = ln(1 - λ/p) と ψ(p + q) - ψ(p) - ln((p + q)/p) に分けて大きな項の打ち消しを避ける。
        private static (double P, double Q) BetaShapePrefixDerivatives(double p, double q, double z, double w, double lambda)
        {
            double first = Math.Abs(lambda) < 0.5 * p
                ? Log1p(-lambda / p) + DigammaShift(p, q, excess: true)
                : LogCoordinateDigammaShift(z, p, q);
            double second = Math.Abs(lambda) < 0.5 * q
                ? Log1p(lambda / q) + DigammaShift(q, p, excess: true)
                : z < 0.5 ? Log1p(-z) + DigammaShift(q, p) : LogCoordinateDigammaShift(w, q, p);
            return (first, second);
        }

        // ln z + ψ(s + h) - ψ(s)。z が小さく h が大きいと 2 項が打ち消し合う（z = 5e-309、h = 1e308 で約 709）ので、
        // z(s + h)/s が正規化数なら ln(z(s + h)/s) と ψ(s + h) - ψ(s) - ln((s + h)/s) に分ける。
        private static double LogCoordinateDigammaShift(double z, double s, double h)
        {
            double scaled = (h / s + 1) * z;
            return scaled >= MinNormal && double.IsFinite(scaled)
                ? Math.Log(scaled) + DigammaShift(s, h, excess: true)
                : Math.Log(z) + DigammaShift(s, h);
        }

        // ψ(p + q) - ψ(p + 1)
        private static double NextDigammaDifference(double p, double q) =>
            q >= 1 ? DigammaShift(p + 1, q - 1) : -DigammaShift(p + q, 1 - q);

        // ψ(z + h) - ψ(z)（z > 0、h ≥ 0）。excess = true なら ln((z + h)/z) を除いた残りを返す。
        // z ≥ 10 まで漸化式で進め、ψ の漸近展開の差を (1 + h/z)^(-2k) - 1 = expm1(-2k ln(1 + h/z)) で桁落ちなく求める。
        private static double DigammaShift(double z, double h, bool excess = false)
        {
            double start = z;
            double sum = 0;
            while (z < 10)
            {
                sum += h / (z + h) / z;
                z++;
            }

            double logRatio = Log1p(h / z);
            double inverseSquare = 1 / (z * z);
            double power = inverseSquare;
            double correction = 0;
            for (int k = 0; k < DigammaShiftCoefficients.Length; k++)
            {
                correction += DigammaShiftCoefficients[k] * power * Expm1(-2 * (k + 1) * logRatio);
                power *= inverseSquare;
            }

            double remainder = h / (z + h) / (2 * z) - correction;
            if (!excess)
            {
                return sum + logRatio + remainder;
            }

            // ln((z + h)/z) - ln((start + h)/start) = ln(1 + r)、r = -(z - start)/z · h/(start + h)。h が大きいときの
            // 2 つの対数の打ち消しを避ける。start が小さく r が -1 に近いときは ln(start/z) + ln((z + h)/(start + h)) とする。
            double shift = -(z - start) / z * (h / (start + h));
            double logShift = shift > -0.5 ? Log1p(shift) : Math.Log(start / z) + Log1p((z - start) / (start + h));
            return z == start ? remainder : sum + logShift + remainder;
        }

        // ∂ln(1 - T) = -e^logRatio ∂ln T（logRatio = ln T - ln(1 - T)）。比がオーバーフロー・アンダーフローしても積は表現できることがある。
        // 有限の入力で ∂ln T が無限大になるのは、ψ の極による 1/pole（直接計算した枠の q、または p + q）が
        // オーバーフローするとき（pole < 1/MaxValue）だけなので、|∂ln T| = 1/pole として掛ける。
        private static double ComplementBetaShapeDerivative(double logRatio, double derivative, double pole)
        {
            if (Math.Abs(logRatio) <= 700 && double.IsFinite(derivative))
            {
                return -Math.Exp(logRatio) * derivative;
            }

            double logMagnitude = double.IsFinite(derivative) ? Math.Log(Math.Abs(derivative)) : -Math.Log(pole);
            return Math.CopySign(Math.Exp(logRatio + logMagnitude), -derivative);
        }

        // (値, ∂/∂p, ∂/∂q) の組で前進モードの微分を表す。
        private readonly record struct ShapeDual(double Value, double P, double Q)
        {
            public static ShapeDual operator +(ShapeDual left, ShapeDual right) =>
                new(left.Value + right.Value, left.P + right.P, left.Q + right.Q);

            public static ShapeDual operator *(ShapeDual left, ShapeDual right) =>
                new(left.Value * right.Value, left.P * right.Value + left.Value * right.P, left.Q * right.Value + left.Value * right.Q);

            public static ShapeDual operator /(ShapeDual left, ShapeDual right)
            {
                double quotient = left.Value / right.Value;
                return new(quotient, (left.P - quotient * right.P) / right.Value, (left.Q - quotient * right.Q) / right.Value);
            }
        }
    }
}
