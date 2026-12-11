using System.Numerics;
using System.Runtime.CompilerServices;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.Statistics.Distributions;

internal static class PointwiseLogLikelihood
{
    internal static ScalarNode RecordSum<T>(ReadOnlyVectorSpan<T> observations, EvaluateLikelihood<T> evaluate, ValidateLikelihood validate,
        ScalarSetNode<double> first, ScalarSetNode<double> second = default, ScalarSetNode<double> third = default,
        [CallerArgumentExpression(nameof(first))] string firstName = "",
        [CallerArgumentExpression(nameof(second))] string secondName = "",
        [CallerArgumentExpression(nameof(third))] string thirdName = "")
        where T : unmanaged, INumberBase<T> =>
        RecordSum(observations, default, null, new DirectEvaluator<T>(evaluate, validate), first, second, third, LikelihoodGradients.None,
            firstName, secondName, thirdName);

    internal static VectorNode<double> RecordVector<T>(ReadOnlyVectorSpan<T> observations, EvaluateLikelihood<T> evaluate, ValidateLikelihood validate,
        ScalarSetNode<double> first, ScalarSetNode<double> second = default, ScalarSetNode<double> third = default, Tape? tape = null,
        [CallerArgumentExpression(nameof(first))] string firstName = "",
        [CallerArgumentExpression(nameof(second))] string secondName = "",
        [CallerArgumentExpression(nameof(third))] string thirdName = "")
        where T : unmanaged, INumberBase<T> =>
        RecordVector(observations, default, tape, new DirectEvaluator<T>(evaluate, validate), first, second, third, LikelihoodGradients.None,
            firstName, secondName, thirdName);

    internal static ScalarNode RecordSum<T, TEvaluator>(ReadOnlyVectorSpan<T> observations, TEvaluator evaluate,
        ScalarSetNode<double> first, ScalarSetNode<double> second = default, ScalarSetNode<double> third = default,
        LikelihoodGradients constants = LikelihoodGradients.None,
        [CallerArgumentExpression(nameof(first))] string firstName = "",
        [CallerArgumentExpression(nameof(second))] string secondName = "",
        [CallerArgumentExpression(nameof(third))] string thirdName = "")
        where T : unmanaged, INumberBase<T>
        where TEvaluator : ILikelihoodEvaluator<T>, allows ref struct =>
        RecordSum(observations, default, null, evaluate, first, second, third, constants, firstName, secondName, thirdName);

    internal static VectorNode<double> RecordVector<T, TEvaluator>(ReadOnlyVectorSpan<T> observations, TEvaluator evaluate,
        ScalarSetNode<double> first, ScalarSetNode<double> second = default, ScalarSetNode<double> third = default, Tape? tape = null,
        LikelihoodGradients constants = LikelihoodGradients.None,
        [CallerArgumentExpression(nameof(first))] string firstName = "",
        [CallerArgumentExpression(nameof(second))] string secondName = "",
        [CallerArgumentExpression(nameof(third))] string thirdName = "")
        where T : unmanaged, INumberBase<T>
        where TEvaluator : ILikelihoodEvaluator<T>, allows ref struct =>
        RecordVector(observations, default, tape, evaluate, first, second, third, constants, firstName, secondName, thirdName);

    internal static ScalarNode RecordTailSum<T>(ReadOnlyVectorSpan<T> observations, LogProbability kind, EvaluateTail<T> evaluate,
        ValidateLikelihood validate, ScalarSetNode<double> first, ScalarSetNode<double> second = default, ScalarSetNode<double> third = default,
        LikelihoodGradients constants = LikelihoodGradients.None,
        [CallerArgumentExpression(nameof(first))] string firstName = "",
        [CallerArgumentExpression(nameof(second))] string secondName = "",
        [CallerArgumentExpression(nameof(third))] string thirdName = "")
        where T : unmanaged, INumberBase<T> =>
        RecordSum(observations, default, null, new TailEvaluator<T>(evaluate, validate, kind), first, second, third, constants,
            firstName, secondName, thirdName);

    internal static VectorNode<double> RecordTailVector<T>(ReadOnlyVectorSpan<T> observations, LogProbability kind, EvaluateTail<T> evaluate,
        ValidateLikelihood validate, ScalarSetNode<double> first, ScalarSetNode<double> second = default, ScalarSetNode<double> third = default,
        Tape? tape = null, LikelihoodGradients constants = LikelihoodGradients.None,
        [CallerArgumentExpression(nameof(first))] string firstName = "",
        [CallerArgumentExpression(nameof(second))] string secondName = "",
        [CallerArgumentExpression(nameof(third))] string thirdName = "")
        where T : unmanaged, INumberBase<T> =>
        RecordVector(observations, default, tape, new TailEvaluator<T>(evaluate, validate, kind), first, second, third, constants,
            firstName, secondName, thirdName);

    internal static ScalarNode RecordIntervalSum(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits,
        EvaluateTail<double> evaluate, ValidateLikelihood validate,
        ScalarSetNode<double> first, ScalarSetNode<double> second = default, ScalarSetNode<double> third = default,
        LikelihoodGradients constants = LikelihoodGradients.None,
        [CallerArgumentExpression(nameof(first))] string firstName = "",
        [CallerArgumentExpression(nameof(second))] string secondName = "",
        [CallerArgumentExpression(nameof(third))] string thirdName = "") =>
        RecordSum(lowerLimits, default, null, IntervalEvaluator.Create(lowerLimits, upperLimits, evaluate, validate),
            first, second, third, constants, firstName, secondName, thirdName);

    internal static VectorNode<double> RecordIntervalVector(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits,
        EvaluateTail<double> evaluate, ValidateLikelihood validate,
        ScalarSetNode<double> first, ScalarSetNode<double> second = default, ScalarSetNode<double> third = default, Tape? tape = null,
        LikelihoodGradients constants = LikelihoodGradients.None,
        [CallerArgumentExpression(nameof(first))] string firstName = "",
        [CallerArgumentExpression(nameof(second))] string secondName = "",
        [CallerArgumentExpression(nameof(third))] string thirdName = "") =>
        RecordVector(lowerLimits, default, tape, IntervalEvaluator.Create(lowerLimits, upperLimits, evaluate, validate),
            first, second, third, constants, firstName, secondName, thirdName);

    internal static ScalarNode RecordSum(VectorNode<double> points, EvaluateLikelihood<double> evaluate, ValidateLikelihood validate,
        ScalarSetNode<double> first, ScalarSetNode<double> second = default, ScalarSetNode<double> third = default,
        [CallerArgumentExpression(nameof(first))] string firstName = "",
        [CallerArgumentExpression(nameof(second))] string secondName = "",
        [CallerArgumentExpression(nameof(third))] string thirdName = "")
    {
        Tape? tape = null;
        var x = PointwiseInput.BindPoints(points, ref tape);
        return RecordSum(x.Values, x.Input, tape, new DirectEvaluator<double>(evaluate, validate), first, second, third, LikelihoodGradients.None,
            firstName, secondName, thirdName);
    }

    internal static VectorNode<double> RecordVector(VectorNode<double> points, EvaluateLikelihood<double> evaluate, ValidateLikelihood validate,
        ScalarSetNode<double> first, ScalarSetNode<double> second = default, ScalarSetNode<double> third = default,
        [CallerArgumentExpression(nameof(first))] string firstName = "",
        [CallerArgumentExpression(nameof(second))] string secondName = "",
        [CallerArgumentExpression(nameof(third))] string thirdName = "")
    {
        Tape? tape = null;
        var x = PointwiseInput.BindPoints(points, ref tape);
        return RecordVector(x.Values, x.Input, tape, new DirectEvaluator<double>(evaluate, validate), first, second, third, LikelihoodGradients.None,
            firstName, secondName, thirdName);
    }

    private static ScalarNode RecordSum<T, TEvaluator>(ReadOnlyVectorSpan<T> observations, PointwiseInput points, Tape? tape, TEvaluator evaluate,
        ScalarSetNode<double> first, ScalarSetNode<double> second, ScalarSetNode<double> third, LikelihoodGradients constants,
        string firstName, string secondName, string thirdName)
        where T : unmanaged, INumberBase<T>
        where TEvaluator : ILikelihoodEvaluator<T>, allows ref struct
    {
        int length = observations.Length;
        var a = first.Bind(length, ref tape, firstName);
        var b = second.Bind(length, ref tape, secondName);
        var c = third.Bind(length, ref tape, thirdName);
        RequireConstants(constants, a.Input, b.Input, c.Input);
        if (length == 0)
        {
            evaluate.ValidateShared(a.SharedValue, b.SharedValue, c.SharedValue);
        }

        var operation = new LikelihoodOperation<T, TEvaluator>(observations, evaluate, a, b, c);
        return tape is null
            ? operation.Forward(new(sum: true))
            : tape.RecordPointwiseSum<double, LikelihoodOperation<T, TEvaluator>>(length, [a.Input, b.Input, c.Input, points], operation);
    }

    private static VectorNode<double> RecordVector<T, TEvaluator>(ReadOnlyVectorSpan<T> observations, PointwiseInput points, Tape? tape, TEvaluator evaluate,
        ScalarSetNode<double> first, ScalarSetNode<double> second, ScalarSetNode<double> third, LikelihoodGradients constants,
        string firstName, string secondName, string thirdName)
        where T : unmanaged, INumberBase<T>
        where TEvaluator : ILikelihoodEvaluator<T>, allows ref struct
    {
        int length = observations.Length;
        var a = first.Bind(length, ref tape, firstName);
        var b = second.Bind(length, ref tape, secondName);
        var c = third.Bind(length, ref tape, thirdName);
        RequireConstants(constants, a.Input, b.Input, c.Input);
        if (length == 0)
        {
            evaluate.ValidateShared(a.SharedValue, b.SharedValue, c.SharedValue);
        }

        if (tape is null)
        {
            throw new ArgumentException("Supply a tape when all parameters are scalar constants.", nameof(tape));
        }

        var operation = new LikelihoodOperation<T, TEvaluator>(observations, evaluate, a, b, c);
        return tape.RecordPointwiseVector<double, LikelihoodOperation<T, TEvaluator>>(length, [a.Input, b.Input, c.Input, points], operation);
    }

    internal static LikelihoodEvaluation Density<T>(T distribution, double observation, LikelihoodGradients gradients,
        Func<T, double, double, LogProbability, (double First, double Second, double X)> gradient)
        where T : struct, IContinuousDistribution
    {
        double value = distribution.LogPdf(observation);
        if (gradients == LikelihoodGradients.None)
        {
            return new(value);
        }

        var (first, second, x) = gradient(distribution, observation, value, LogProbability.Density);
        return new(value, new(first), new(second), X: new(x));
    }

    internal static LikelihoodEvaluation Tail<T>(T distribution, double observation, LikelihoodGradients gradients, LogProbability kind,
        Func<T, double, double, LogProbability, (double First, double Second, double X)> gradient)
        where T : struct, IContinuousDistribution
    {
        double value = kind == LogProbability.LowerTail ? distribution.LogCdf(observation) : distribution.LogSf(observation);
        if (gradients == LikelihoodGradients.None)
        {
            return new(value);
        }

        var (first, second, x) = gradient(distribution, observation, value, kind);
        return new(value, new(first), new(second), X: new(x));
    }

    // 位置尺度族の裾。評価点・位置・尺度を 2ᵏ 倍しても標準化した値は変わらず、それらに関する微分は 2⁻ᵏ 倍になる。
    // 尺度が小さく微分がオーバーフローした成分は、尺度を 1 付近へ拡大した引数で求めて指数に k を加え、区間確率の合成で打ち消し合えるようにする。
    internal static LikelihoodEvaluation LocationScaleTail(EvaluateTail<double> evaluate, double observation, double first, double second,
        double third, LikelihoodGradients gradients, LogProbability kind, bool leadingShape = false)
    {
        var result = evaluate(observation, first, second, third, gradients, kind);
        double location = leadingShape ? second : first;
        double scale = leadingShape ? third : second;
        if (!(scale < 1) || (IsFinite(result.First) && IsFinite(result.Second) && IsFinite(result.Third) && IsFinite(result.X)))
        {
            return result;
        }

        double magnitude = Math.Max(Math.Abs(location), double.IsFinite(observation) ? Math.Abs(observation) : 0);
        int power = Math.Min(-Math.ILogB(scale), magnitude == 0 ? int.MaxValue : 1021 - Math.ILogB(magnitude));
        if (power <= 0)
        {
            return result;
        }

        double x = Math.ScaleB(observation, power);
        (location, scale) = (Math.ScaleB(location, power), Math.ScaleB(scale, power));
        if (leadingShape)
        {
            var shape = evaluate(x, first, location, scale, gradients, kind);
            return new(result.Value, result.First, Rescaled(result.Second, shape.Second, power), Rescaled(result.Third, shape.Third, power),
                Rescaled(result.X, shape.X, power));
        }

        var scaled = evaluate(x, location, scale, third, gradients, kind);
        return new(result.Value, Rescaled(result.First, scaled.First, power), Rescaled(result.Second, scaled.Second, power), result.Third,
            Rescaled(result.X, scaled.X, power));
    }

    private static bool IsFinite(ScaledDerivative derivative) => double.IsFinite(derivative.Mantissa);

    private static ScaledDerivative Rescaled(ScaledDerivative original, ScaledDerivative scaled, int power) =>
        IsFinite(original) ? original : new(scaled.Mantissa, scaled.Exponent + power);

    internal static LikelihoodEvaluation Mass<T>(T distribution, long observation, LikelihoodGradients gradients,
        Func<T, long, double, LogProbability, (double First, double Second)> gradient, LogProbability kind = LogProbability.Density)
        where T : struct, IDiscreteDistribution
    {
        double value = kind switch
        {
            LogProbability.Density => distribution.LogPmf(observation),
            LogProbability.LowerTail => distribution.LogCdf(observation),
            _ => distribution.LogSf(observation),
        };
        if (gradients == LikelihoodGradients.None)
        {
            return new(value);
        }

        var (first, second) = gradient(distribution, observation, value, kind);
        return new(value, new(first), new(second));
    }

    internal static void RequireConstants(LikelihoodGradients constants, PointwiseInput first, PointwiseInput second, PointwiseInput third)
    {
        if (((constants & LikelihoodGradients.First) != 0 && first.RequiresGradient)
            || ((constants & LikelihoodGradients.Second) != 0 && second.RequiresGradient)
            || ((constants & LikelihoodGradients.Third) != 0 && third.RequiresGradient))
        {
            throw new NotSupportedException("The log tail derivatives with respect to the shape parameters are unavailable.");
        }
    }

    private readonly struct TailEvaluator<T>(EvaluateTail<T> evaluate, ValidateLikelihood validate, LogProbability kind) : ILikelihoodEvaluator<T>
    {
        public LikelihoodEvaluation Evaluate(int index, T observation, double first, double second, double third, LikelihoodGradients gradients) =>
            evaluate(observation, first, second, third, gradients, kind);

        public void ValidateShared(double? first, double? second, double? third) => validate(first, second, third);
    }

    private readonly ref struct IntervalEvaluator(ReadOnlyVectorSpan<double> upperLimits, EvaluateTail<double> evaluate, ValidateLikelihood validate)
        : ILikelihoodEvaluator<double>
    {
        private readonly ReadOnlyVectorSpan<double> upper = upperLimits;

        internal static IntervalEvaluator Create(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits,
            EvaluateTail<double> evaluate, ValidateLikelihood validate)
        {
            IntervalLogProbability.RequireLengths(lowerLimits, upperLimits);
            return new(upperLimits, evaluate, validate);
        }

        public LikelihoodEvaluation Evaluate(int index, double observation, double first, double second, double third, LikelihoodGradients gradients)
        {
            var interval = IntervalLogProbability.Evaluate(observation, upper[index], first, second, third, gradients & ~LikelihoodGradients.X, evaluate);
            return new(interval.Value, interval.First, interval.Second, interval.Third);
        }

        public void ValidateShared(double? first, double? second, double? third) => validate(first, second, third);
    }

    private readonly struct DirectEvaluator<T>(EvaluateLikelihood<T> evaluate, ValidateLikelihood validate) : ILikelihoodEvaluator<T>
    {
        public LikelihoodEvaluation Evaluate(int index, T observation, double first, double second, double third, LikelihoodGradients gradients) =>
            evaluate(observation, first, second, third, gradients);

        public void ValidateShared(double? first, double? second, double? third) => validate(first, second, third);
    }

    private readonly ref struct LikelihoodOperation<T, TEvaluator>(ReadOnlyVectorSpan<T> observations, TEvaluator evaluate,
        BoundScalarSet<double> first, BoundScalarSet<double> second, BoundScalarSet<double> third) : IPointwiseOperation<double>
        where T : unmanaged, INumberBase<T>
        where TEvaluator : ILikelihoodEvaluator<T>, allows ref struct
    {
        private readonly ReadOnlyVectorSpan<T> points = observations;
        private readonly TEvaluator evaluator = evaluate;
        private readonly BoundScalarSet<double> firstParameter = first;
        private readonly BoundScalarSet<double> secondParameter = second;
        private readonly BoundScalarSet<double> thirdParameter = third;

        public double Forward(scoped PointwiseOutput<double> output)
        {
            Span<double> values = output.Values;
            var a = new SavedDerivative(output.Derivatives(0), output.Sum && firstParameter.SharedValue.HasValue);
            var b = new SavedDerivative(output.Derivatives(1), output.Sum && secondParameter.SharedValue.HasValue);
            var c = new SavedDerivative(output.Derivatives(2), output.Sum && thirdParameter.SharedValue.HasValue);
            var x = new SavedDerivative(output.Derivatives(3), reduce: false);
            LikelihoodGradients gradients = LikelihoodGradients.None;
            if (a.Required)
            {
                gradients |= LikelihoodGradients.First;
            }

            if (b.Required)
            {
                gradients |= LikelihoodGradients.Second;
            }

            if (c.Required)
            {
                gradients |= LikelihoodGradients.Third;
            }

            if (x.Required)
            {
                gradients |= LikelihoodGradients.X;
            }

            double sum = 0;
            for (int i = 0; i < points.Length; i++)
            {
                var point = evaluator.Evaluate(i, points[i], firstParameter[i], secondParameter[i], thirdParameter[i], gradients);
                if (output.Sum)
                {
                    sum += point.Value;
                }
                else
                {
                    values[i] = point.Value;
                }

                a.Add(i, point.First);
                b.Add(i, point.Second);
                c.Add(i, point.Third);
                x.Add(i, point.X);
            }

            a.Complete();
            b.Complete();
            c.Complete();
            return sum;
        }
    }

    private ref struct SavedDerivative(Span<double> values, bool reduce)
    {
        private readonly Span<double> buffer = values;
        private ScaledDerivativeSum sum;

        internal readonly bool Required => !buffer.IsEmpty;

        internal void Add(int index, ScaledDerivative derivative)
        {
            if (!Required)
            {
                return;
            }

            if (reduce)
            {
                sum.Add(derivative);
            }
            else
            {
                buffer[index] = derivative.Value;
            }
        }

        internal readonly void Complete()
        {
            if (reduce && Required)
            {
                buffer[0] = sum.Value;
            }
        }
    }
}

internal delegate LikelihoodEvaluation EvaluateLikelihood<T>(T observation, double first, double second, double third, LikelihoodGradients gradients);

internal delegate LikelihoodEvaluation EvaluateTail<T>(T observation, double first, double second, double third, LikelihoodGradients gradients,
    LogProbability kind);

internal delegate void ValidateLikelihood(double? first, double? second, double? third);

internal interface ILikelihoodEvaluator<T>
{
    LikelihoodEvaluation Evaluate(int index, T observation, double first, double second, double third, LikelihoodGradients gradients);

    void ValidateShared(double? first, double? second, double? third);
}

[Flags]
internal enum LikelihoodGradients
{
    None = 0,
    First = 1,
    Second = 2,
    Third = 4,
    X = 8,
}

internal readonly record struct LikelihoodEvaluation(double Value, ScaledDerivative First = default, ScaledDerivative Second = default,
    ScaledDerivative Third = default, ScaledDerivative X = default);
