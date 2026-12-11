using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.Statistics.Distributions;

// ln(F(u) - F(l)) を、区間が下側に寄るときは ln F(u) + ln(1 - F(l)/F(u))、上側に寄るときは ln S(l) + ln(1 - S(u)/S(l)) として求める。
// 同じ裾の 2 つの対数確率の差だけを ln(1 - eʳ) に渡すので、両端が遠い裾にあって F や S がアンダーフローしても有限の値を保つ。
internal static class IntervalLogProbability
{
    internal static double Value<T>(T distribution, double lower, double upper)
        where T : struct, IContinuousDistribution =>
        Combine(lower, upper, new DistributionTails<T>(distribution), gradients: false).Value;

    internal static void Evaluate<T>(T distribution, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits,
        VectorSpan<double> destination)
        where T : struct, IContinuousDistribution
    {
        RequireLengths(lowerLimits, upperLimits);
        if (destination.Length != lowerLimits.Length)
        {
            throw new ArgumentException("The destination must have the same length as the lower limits.", nameof(destination));
        }

        XMath.Zip(lowerLimits, upperLimits, new IntervalOperator<T>(distribution), destination);
    }

    internal static Vector<double> Evaluate<T>(T distribution, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)
        where T : struct, IContinuousDistribution
    {
        RequireLengths(lowerLimits, upperLimits);
        var result = Vector<double>.Uninitialized(lowerLimits.Length);
        XMath.Zip(lowerLimits, upperLimits, new IntervalOperator<T>(distribution), result);
        return result;
    }

    internal static IntervalEvaluation Evaluate(double lower, double upper, double first, double second, double third,
        LikelihoodGradients gradients, EvaluateTail<double> evaluate) =>
        Combine(lower, upper, new RecordedTails(evaluate, first, second, third, gradients), gradients != LikelihoodGradients.None);

    internal static ScalarNode Record(ScalarNode first, ScalarNode second, ScalarNode third, ScalarNode lower, ScalarNode upper,
        EvaluateTail<double> evaluate, LikelihoodGradients constants = LikelihoodGradients.None)
    {
        var gradients = ScalarDistributionLogProbability.RequiredGradients(first, second, third,
            lower.RequiresGradient || upper.RequiresGradient, constants);
        var interval = Evaluate(lower.Value, upper.Value, first.Value, second.Value, third.Value, gradients, evaluate);
        return gradients == LikelihoodGradients.None
            ? interval.Value
            : ScalarNode.Record(interval.Value, [(first, interval.First.Value), (second, interval.Second.Value), (third, interval.Third.Value),
                (lower, interval.Lower.Value), (upper, interval.Upper.Value)]);
    }

    internal static void RequireLengths(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)
    {
        if (upperLimits.Length != lowerLimits.Length)
        {
            throw new ArgumentException("The upper limits must have the same length as the lower limits.", nameof(upperLimits));
        }
    }

    private static IntervalEvaluation Combine<TTails>(double lower, double upper, TTails tails, bool gradients)
        where TTails : ITailSource
    {
        // 端点が NaN や l > u でも分布パラメータの検証を省かないよう、最初の裾は常に評価する。
        var upperCdf = tails.Evaluate(upper, LogProbability.LowerTail);
        if (double.IsNaN(lower) || double.IsNaN(upper) || lower > upper)
        {
            var nan = new ScaledDerivative(double.NaN);
            return gradients ? new(double.NaN, nan, nan, nan, nan, nan) : new(double.NaN);
        }

        if (lower == upper)
        {
            return new(double.NegativeInfinity);
        }

        var major = upperCdf;
        bool upperTail = false;
        if (upperCdf.Value > -XMath.Constants.Ln2)
        {
            var lowerSf = tails.Evaluate(lower, LogProbability.UpperTail);
            if (lowerSf.Value < upperCdf.Value)
            {
                major = lowerSf;
                upperTail = true;
            }
        }

        var minor = upperTail ? tails.Evaluate(upper, LogProbability.UpperTail) : tails.Evaluate(lower, LogProbability.LowerTail);
        double difference = minor.Value - major.Value;
        if (double.IsNegativeInfinity(major.Value) || difference >= 0)
        {
            // 端点が台の外にあるか、2 つの裾の値が丸め誤差の範囲で一致して区間確率が 0 になる場合。
            return new(double.NegativeInfinity);
        }

        double value = major.Value + XMath.Special.Log1mExp(difference);
        if (!gradients)
        {
            return new(value);
        }

        // ∂ln D = w₁ ∂ln P₁ - w₂ ∂ln P₂（w₁ = 1/(1 - eʳ)、w₂ = eʳ/(1 - eʳ)、r = ln P₂ - ln P₁）。
        double majorWeight = -1 / XMath.Special.Expm1(difference);
        var minorWeight = MinorWeight(difference);
        var lowerDerivative = upperTail ? Scale(major.X, majorWeight) : -Scale(minor.X, minorWeight);
        var upperDerivative = upperTail ? -Scale(minor.X, minorWeight) : Scale(major.X, majorWeight);
        return new(value,
            Difference(Scale(major.First, majorWeight), Scale(minor.First, minorWeight)),
            Difference(Scale(major.Second, majorWeight), Scale(minor.Second, minorWeight)),
            Difference(Scale(major.Third, majorWeight), Scale(minor.Third, minorWeight)),
            lowerDerivative, upperDerivative);
    }

    // eʳ/(1 - eʳ)（r < 0）。eʳ がアンダーフローする範囲では 2 の冪の指数を分けて保つ。
    private static ScaledDerivative MinorWeight(double r)
    {
        if (r > -600)
        {
            return new(1 / XMath.Special.Expm1(-r));
        }

        if (r < -1e5)
        {
            return default;
        }

        int exponent = (int)Math.Round(r / XMath.Constants.Ln2);
        double reduced = Math.FusedMultiplyAdd(-exponent, XMath.Constants.Ln2, r) - exponent * NumericConstants.Ln2Lo;
        return new(Math.Exp(reduced), exponent);
    }

    private static ScaledDerivative Scale(ScaledDerivative derivative, double weight)
    {
        int exponent = Math.ILogB(weight);
        return new(derivative.Mantissa * Math.ScaleB(weight, -exponent), derivative.Exponent + exponent);
    }

    private static ScaledDerivative Scale(ScaledDerivative derivative, ScaledDerivative weight) =>
        weight.Mantissa == 0 ? default : Scale(new(derivative.Mantissa, derivative.Exponent + weight.Exponent), weight.Mantissa);

    private static ScaledDerivative Difference(ScaledDerivative left, ScaledDerivative right)
    {
        if (!double.IsFinite(left.Mantissa) || !double.IsFinite(right.Mantissa))
        {
            return new((double.IsFinite(left.Mantissa) ? 0 : left.Mantissa) - (double.IsFinite(right.Mantissa) ? 0 : right.Mantissa));
        }

        return ScaledDerivativeSum.Merge(left, -right);
    }

    private interface ITailSource
    {
        LikelihoodEvaluation Evaluate(double x, LogProbability kind);
    }

    private readonly struct DistributionTails<T>(T distribution) : ITailSource
        where T : struct, IContinuousDistribution
    {
        public LikelihoodEvaluation Evaluate(double x, LogProbability kind) =>
            new(kind == LogProbability.LowerTail ? distribution.LogCdf(x) : distribution.LogSf(x));
    }

    private readonly struct RecordedTails(EvaluateTail<double> evaluate, double first, double second, double third,
        LikelihoodGradients gradients) : ITailSource
    {
        public LikelihoodEvaluation Evaluate(double x, LogProbability kind) => evaluate(x, first, second, third, gradients, kind);
    }

    private readonly struct IntervalOperator<T>(T distribution) : IStatefulBinaryOperator<double>
        where T : struct, IContinuousDistribution
    {
        public double Invoke(double x, double y) => Combine(x, y, new DistributionTails<T>(distribution), gradients: false).Value;
    }
}

internal readonly record struct IntervalEvaluation(double Value, ScaledDerivative First = default, ScaledDerivative Second = default,
    ScaledDerivative Third = default, ScaledDerivative Lower = default, ScaledDerivative Upper = default);
