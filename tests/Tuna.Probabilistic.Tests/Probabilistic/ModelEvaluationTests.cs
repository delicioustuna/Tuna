using Tuna.LinearAlgebra;
using Tuna.Probabilistic.Inference;
using Tuna.Statistics.Distributions;

namespace Tuna.Tests.Probabilistic;

/// <summary>
/// PSIS・PSIS-LOO・WAIC・モデル比較を ArviZ と定義どおりの計算の値（tools/ModelEvaluationReferences が生成）と照合し、
/// 境界（空、観測 1 つ、短い標本、有限でない値、重みが有界な比）、定数のずれへの不変性、影響の大きい観測の検出、事後標本からの一連の流れを確かめる
/// </summary>
[Trait("Probabilistic", "ModelEvaluation")]
public class ModelEvaluationTests
{
    private static (string Name, ulong Seed, int Chains, int Draws, double Phi, string Kind) Case(string name) =>
        ModelEvaluationReferences.Cases.Single(x => x.Name == name);

    /// <summary>参照値の生成と同じ手順でパラメータの標本 <c>反復 × チェーン</c> を作る（線形合同法と四則演算だけなので Python と丸めまで一致する）</summary>
    internal static Matrix<double> Parameter(string name)
    {
        var c = Case(name);
        var x = new Matrix<double>(c.Draws, c.Chains);
        ulong state = c.Seed;
        double Uniform()
        {
            state = unchecked(state * 6364136223846793005UL + 1442695040888963407UL);
            return ((state >> 11) + 0.5) * Math.Pow(2, -53);
        }

        for (int m = 0; m < c.Chains; m++)
        {
            double value = 0;
            for (int t = 0; t < c.Draws; t++)
            {
                double e;
                if (c.Kind == "ratio")
                {
                    double u1 = Uniform();
                    double u2 = Uniform();
                    e = (u1 - 0.5) / u2;
                }
                else
                {
                    double u1 = Uniform();
                    double u2 = Uniform();
                    double u3 = Uniform();
                    double u4 = Uniform();
                    e = u1 + u2 + u3 + u4 - 2.0;
                }

                value = c.Phi * value + e;
                x[t, m] = c.Kind == "ties" ? Math.Floor(value * 2.0) / 2.0 : value;
            }
        }

        return x;
    }

    private static double LogLikelihood(double x, (double Center, double Weight, double Mean) o) =>
        o.Center - 0.5 * o.Weight * (x - o.Mean) * (x - o.Mean);

    /// <summary>形状 <c>[観測, 反復, チェーン]</c> の対数尤度</summary>
    internal static Tensor<double> LogLikelihood(string name)
    {
        Matrix<double> x = Parameter(name);
        var observations = ModelEvaluationReferences.Observations;
        var result = new Tensor<double>(observations.Length, x.Rows, x.Columns);
        for (int c = 0; c < x.Columns; c++)
        {
            for (int t = 0; t < x.Rows; t++)
            {
                for (int i = 0; i < observations.Length; i++)
                {
                    result[i, t, c] = LogLikelihood(x[t, c], observations[i]);
                }
            }
        }

        return result;
    }

    private static double LogSumExp(double[] values)
    {
        double max = values.Max();
        return max + Math.Log(values.Sum(v => Math.Exp(v - max)));
    }

    private static void AssertClose(double expected, double actual)
    {
        if (double.IsNaN(expected))
        {
            Assert.True(double.IsNaN(actual), $"expected NaN, actual {actual}");
            return;
        }

        // 値が 0 に近い場合（k̂ や観測ごとの有効パラメータ数）は 10⁻³ を尺度とする絶対誤差で比べる
        double scale = Math.Max(Math.Abs(expected), 1e-3);
        Assert.True(Math.Abs(actual - expected) <= ModelEvaluationReferences.Tolerance * scale, $"expected {expected:R}, actual {actual:R}");
    }

    public static TheoryData<string> CaseNames()
    {
        var data = new TheoryData<string>();
        foreach (var c in ModelEvaluationReferences.Cases)
        {
            data.Add(c.Name);
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void LeaveOneOutMatchesArviZ(string name)
    {
        LeaveOneOutResult result = ModelEvaluation.LeaveOneOut(LogLikelihood(name));
        var rows = ModelEvaluationReferences.LeaveOneOut.Where(r => r.Case == name).ToArray();
        Assert.NotEmpty(rows);
        foreach (var r in rows)
        {
            AssertClose(r.RelativeEffectiveSampleSize, result.RelativeEffectiveSampleSizes[r.Observation]);
            AssertClose(r.Elpd, result.PointwiseExpectedLogPredictiveDensity[r.Observation]);
            AssertClose(r.ParetoShape, result.ParetoShapes[r.Observation]);
            AssertClose(r.EffectiveParameterCount, result.PointwiseEffectiveParameterCount[r.Observation]);
        }

        var c = Case(name);
        Assert.Equal(ModelEvaluationReferences.Observations.Length, result.ObservationCount);
        Assert.Equal(c.Draws * c.Chains, result.SampleCount);
        Assert.Equal(Math.Min(1 - 1 / Math.Log10(c.Draws * c.Chains), 0.7), result.ParetoShapeThreshold);
        int[] high = Enumerable.Range(0, result.ObservationCount).Where(i => !(result.ParetoShapes[i] <= result.ParetoShapeThreshold)).ToArray();
        Assert.Equal(high, result.HighParetoShapeObservations);
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void WaicMatchesDefinition(string name)
    {
        WaicResult result = ModelEvaluation.Waic(LogLikelihood(name));
        foreach (var r in ModelEvaluationReferences.Waic.Where(r => r.Case == name))
        {
            AssertClose(r.Elpd, result.PointwiseExpectedLogPredictiveDensity[r.Observation]);
            AssertClose(r.EffectiveParameterCount, result.PointwiseEffectiveParameterCount[r.Observation]);
        }
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void TotalsMatchReferences(string name)
    {
        var totals = ModelEvaluationReferences.Totals.Where(r => r.Case == name).ToArray();
        if (totals.Length == 0)
        {
            return;
        }

        var t = totals[0];
        Tensor<double> logLikelihood = LogLikelihood(name);
        LeaveOneOutResult loo = ModelEvaluation.LeaveOneOut(logLikelihood);
        AssertClose(t.LooElpd, loo.ExpectedLogPredictiveDensity);
        AssertClose(t.LooStandardError, loo.StandardError);
        AssertClose(t.LooEffectiveParameterCount, loo.EffectiveParameterCount);
        WaicResult waic = ModelEvaluation.Waic(logLikelihood);
        AssertClose(t.WaicElpd, waic.ExpectedLogPredictiveDensity);
        AssertClose(t.WaicStandardError, waic.StandardError);
        AssertClose(t.WaicEffectiveParameterCount, waic.EffectiveParameterCount);
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void SmoothingMatchesArviZ(string name)
    {
        Matrix<double> x = Parameter(name);
        int size = x.Rows * x.Columns;
        var pooled = new double[size];
        for (int c = 0; c < x.Columns; c++)
        {
            for (int t = 0; t < x.Rows; t++)
            {
                pooled[c * x.Rows + t] = x[t, c];
            }
        }

        foreach (var r in ModelEvaluationReferences.Smoothing.Where(r => r.Case == name))
        {
            var o = ModelEvaluationReferences.Observations[r.Observation];
            var logRatios = new double[size];
            for (int s = 0; s < size; s++)
            {
                logRatios[s] = o.Center - LogLikelihood(pooled[s], o);
            }

            Vector<double> logWeights = ParetoSmoothedImportanceSampling.Smooth(logRatios, out double shape);
            AssertClose(r.ParetoShape, shape);
            AssertClose(r.MaxLogWeight, logWeights.ToArray().Max());
            double mean = 0;
            for (int s = 0; s < size; s++)
            {
                mean += Math.Exp(logWeights[s]) * pooled[s];
            }

            AssertClose(r.WeightedMean, mean);
        }
    }

    [Fact]
    public void ComparisonMatchesDefinition()
    {
        foreach (var r in ModelEvaluationReferences.Comparisons)
        {
            LeaveOneOutResult first = ModelEvaluation.LeaveOneOut(LogLikelihood(r.First));
            LeaveOneOutResult second = ModelEvaluation.LeaveOneOut(LogLikelihood(r.Second));
            ModelComparison comparison = ModelEvaluation.Compare(first, second);
            AssertClose(r.Difference, comparison.Difference);
            AssertClose(r.StandardError, comparison.StandardError);
            ModelComparison reversed = ModelEvaluation.Compare(second, first);
            Assert.Equal(-comparison.Difference, reversed.Difference);
            Assert.Equal(comparison.StandardError, reversed.StandardError);
        }
    }

    [Fact]
    public void WaicComparisonUsesPointwiseDifferences()
    {
        WaicResult first = ModelEvaluation.Waic(LogLikelihood("Independent"));
        WaicResult second = ModelEvaluation.Waic(LogLikelihood("Antithetic"));
        ModelComparison comparison = ModelEvaluation.Compare(first, second);
        double[] differences = Enumerable.Range(0, first.ObservationCount)
            .Select(i => first.PointwiseExpectedLogPredictiveDensity[i] - second.PointwiseExpectedLogPredictiveDensity[i]).ToArray();
        Assert.Equal(differences.Sum(), comparison.Difference, 12);
        double mean = differences.Average();
        double variance = differences.Sum(d => (d - mean) * (d - mean)) / (differences.Length - 1);
        Assert.Equal(Math.Sqrt(differences.Length * variance), comparison.StandardError, 12);
    }

    [Fact]
    public void ExplicitRelativeEfficienciesMatchComputedOnes()
    {
        Tensor<double> logLikelihood = LogLikelihood("Autocorrelated");
        LeaveOneOutResult computed = ModelEvaluation.LeaveOneOut(logLikelihood);
        LeaveOneOutResult explicitly = ModelEvaluation.LeaveOneOut(logLikelihood, computed.RelativeEffectiveSampleSizes.ToVector());
        Assert.Equal(computed.PointwiseExpectedLogPredictiveDensity.ToArray(), explicitly.PointwiseExpectedLogPredictiveDensity.ToArray());
        Assert.Equal(computed.ParetoShapes.ToArray(), explicitly.ParetoShapes.ToArray());

        // 独立な標本とみなす（R_eff = 1）と裾が短くなり、k̂ が変わる
        var ones = new Vector<double>((int)logLikelihood.Lengths[0]);
        ones.AsSpan().Fill(1);
        LeaveOneOutResult independent = ModelEvaluation.LeaveOneOut(logLikelihood, ones);
        Assert.Equal(ones.ToArray(), independent.RelativeEffectiveSampleSizes.ToArray());
        Assert.NotEqual(computed.ParetoShapes.ToArray(), independent.ParetoShapes.ToArray());
    }

    [Fact]
    public void ConstantShiftOfLogLikelihoodShiftsOnlyPointwiseValues()
    {
        Tensor<double> logLikelihood = LogLikelihood("Independent");
        int observations = (int)logLikelihood.Lengths[0], draws = (int)logLikelihood.Lengths[1], chains = (int)logLikelihood.Lengths[2];
        var shifted = new Tensor<double>(observations, draws, chains);
        double[] shifts = [1e3, -1e3, 0.5, 700, -745, 3, -2.25, 40];
        for (int c = 0; c < chains; c++)
        {
            for (int t = 0; t < draws; t++)
            {
                for (int i = 0; i < observations; i++)
                {
                    shifted[i, t, c] = logLikelihood[i, t, c] + shifts[i];
                }
            }
        }

        LeaveOneOutResult a = ModelEvaluation.LeaveOneOut(logLikelihood), b = ModelEvaluation.LeaveOneOut(shifted);
        WaicResult wa = ModelEvaluation.Waic(logLikelihood), wb = ModelEvaluation.Waic(shifted);
        for (int i = 0; i < observations; i++)
        {
            double tolerance = 1e-12 * Math.Max(1, Math.Abs(shifts[i]));
            Assert.Equal(a.PointwiseExpectedLogPredictiveDensity[i] + shifts[i], b.PointwiseExpectedLogPredictiveDensity[i], tolerance);
            Assert.Equal(a.PointwiseEffectiveParameterCount[i], b.PointwiseEffectiveParameterCount[i], tolerance);
            Assert.Equal(a.ParetoShapes[i], b.ParetoShapes[i], 1e-9);
            Assert.Equal(a.RelativeEffectiveSampleSizes[i], b.RelativeEffectiveSampleSizes[i], 1e-9);
            Assert.Equal(wa.PointwiseExpectedLogPredictiveDensity[i] + shifts[i], wb.PointwiseExpectedLogPredictiveDensity[i], 1e-9);
        }

        Assert.Equal(a.HighParetoShapeObservations, b.HighParetoShapeObservations);
    }

    // 1 本のチェーンの対数尤度 values[観測][反復] からテンソルを作る
    private static Tensor<double> SingleChain(params double[][] values)
    {
        var tensor = new Tensor<double>(values.Length, values[0].Length, 1);
        for (int i = 0; i < values.Length; i++)
        {
            for (int t = 0; t < values[i].Length; t++)
            {
                tensor[i, t, 0] = values[i][t];
            }
        }

        return tensor;
    }

    [Fact]
    public void ComparisonSumsPointwiseDifferencesInsteadOfSubtractingTotals()
    {
        // 合計 −1e16 − 1 と −1e16 は丸めると等しいが、観測ごとの差は [0, −1]
        Tensor<double> first = SingleChain([-1e16, -1e16], [-1, -1]), second = SingleChain([-1e16, -1e16], [0, 0]);
        ModelComparison loo = ModelEvaluation.Compare(ModelEvaluation.LeaveOneOut(first), ModelEvaluation.LeaveOneOut(second));
        ModelComparison waic = ModelEvaluation.Compare(ModelEvaluation.Waic(first), ModelEvaluation.Waic(second));
        foreach (ModelComparison comparison in new[] { loo, waic })
        {
            Assert.Equal(-1, comparison.Difference, 1e-12);
            Assert.Equal(1, comparison.StandardError, 1e-12);
        }
    }

    [Fact]
    public void EffectiveParameterCountsAreStableUnderLargeCommonOffsets()
    {
        // 標本間の差は 2^40 の定数を加えても正確に表せるので、p_loo・p_waic はビット単位で変わらない
        double offset = -Math.Pow(2, 40), a = Math.Pow(2, -8), b = Math.Pow(2, -12);
        LeaveOneOutResult loo = ModelEvaluation.LeaveOneOut(SingleChain([0, a]));
        LeaveOneOutResult looShifted = ModelEvaluation.LeaveOneOut(SingleChain([offset, offset + a]));
        double exact = double.LogP1(Math.Pow(Math.Sinh(a / 2), 2));   // 2 標本で平滑化しない場合の log((1 + cosh a) / 2)
        Assert.Equal(exact, loo.EffectiveParameterCount, exact * 1e-9);
        Assert.Equal(loo.EffectiveParameterCount, looShifted.EffectiveParameterCount);
        Assert.Equal(loo.ExpectedLogPredictiveDensity + offset, looShifted.ExpectedLogPredictiveDensity);

        WaicResult waic = ModelEvaluation.Waic(SingleChain([0, 0, b]));
        WaicResult waicShifted = ModelEvaluation.Waic(SingleChain([offset, offset, offset + b]));
        Assert.Equal(b * b / 3, waic.EffectiveParameterCount, 1e-22);
        Assert.Equal(waic.EffectiveParameterCount, waicShifted.EffectiveParameterCount);

        // 有限の定数列は和がオーバーフローしても分散 0
        WaicResult extreme = ModelEvaluation.Waic(SingleChain([-1e308, -1e308]));
        Assert.Equal(0, extreme.EffectiveParameterCount);
        Assert.Equal(-1e308, extreme.ExpectedLogPredictiveDensity);
        LeaveOneOutResult extremeLoo = ModelEvaluation.LeaveOneOut(SingleChain([-1e308, -1e308]));
        Assert.Equal(0, extremeLoo.EffectiveParameterCount, 1e-15);
        Assert.Equal(-1e308, extremeLoo.ExpectedLogPredictiveDensity);
    }

    [Fact]
    public void StandardErrorsAreStableUnderLargeCommonOffsets()
    {
        // 点毎の値 [b, b + 2^-12]（b = −3 · 2^39）は正確に返り、2 観測の標準誤差は差の絶対値 2^-12 になる
        double b = -3 * Math.Pow(2, 39), d = Math.Pow(2, -12);
        Tensor<double> logLikelihood = SingleChain([b, b], [b + d, b + d]);
        LeaveOneOutResult loo = ModelEvaluation.LeaveOneOut(logLikelihood);
        WaicResult waic = ModelEvaluation.Waic(logLikelihood);
        foreach (PredictiveAccuracyResult result in new PredictiveAccuracyResult[] { loo, waic })
        {
            Assert.Equal(new[] { b, b + d }, result.PointwiseExpectedLogPredictiveDensity.ToArray());
            Assert.Equal(d, result.StandardError);
        }

        // 比較の差 [0, 2^-12] でも同じ
        Assert.Equal(d, ModelEvaluation.Compare(loo, ModelEvaluation.LeaveOneOut(SingleChain([b, b], [b, b]))).StandardError);
    }

    [Fact]
    public void WideFiniteRangesKeepRepresentableResults()
    {
        // 最大値との差 −2e308 はオーバーフローするが、平滑化しない elpd は倍精度で −1e308、標本分散は +∞
        Tensor<double> wide = SingleChain([-1e308, 1e308]);
        LeaveOneOutResult loo = ModelEvaluation.LeaveOneOut(wide);
        Assert.Equal(-1e308, loo.PointwiseExpectedLogPredictiveDensity[0]);
        Assert.Equal(double.PositiveInfinity, loo.PointwiseEffectiveParameterCount[0]);
        WaicResult waic = ModelEvaluation.Waic(wide);
        Assert.Equal(double.PositiveInfinity, waic.PointwiseEffectiveParameterCount[0]);
        Assert.Equal(double.NegativeInfinity, waic.PointwiseExpectedLogPredictiveDensity[0]);

        // 合計 0 の 2 モデルで、観測ごとの差 [1e308, 1e308, −1e308, −1e308] を順に足すと途中でオーバーフローする
        double[] values = [5e307, 5e307, -5e307, -5e307];
        Tensor<double> first = SingleChain([.. values.Select(v => new[] { v, v })]);
        Tensor<double> second = SingleChain([.. values.Select(v => new[] { -v, -v })]);
        LeaveOneOutResult firstLoo = ModelEvaluation.LeaveOneOut(first), secondLoo = ModelEvaluation.LeaveOneOut(second);
        WaicResult firstWaic = ModelEvaluation.Waic(first), secondWaic = ModelEvaluation.Waic(second);
        Assert.Equal(values, firstLoo.PointwiseExpectedLogPredictiveDensity.ToArray());
        Assert.Equal(values, firstWaic.PointwiseExpectedLogPredictiveDensity.ToArray());
        foreach (ModelComparison comparison in new[] { ModelEvaluation.Compare(firstLoo, secondLoo), ModelEvaluation.Compare(firstWaic, secondWaic) })
        {
            Assert.Equal(0, comparison.Difference);
            Assert.Equal(double.PositiveInfinity, comparison.StandardError);
        }

        Assert.Equal(0, firstLoo.ExpectedLogPredictiveDensity);
        Assert.Equal(double.PositiveInfinity, ModelEvaluation.Compare(ModelEvaluation.Waic(SingleChain([1e308, 1e308], [1e308, 1e308])), ModelEvaluation.Waic(SingleChain([-1e308, -1e308], [-1e308, -1e308]))).Difference);
    }

    [Fact]
    public void UnrepresentableSampleCountThrowsOverflow()
    {
        // 1 要素を参照するブロードキャストのビュー（反復数 × チェーン数が int を超える、または作業領域 2S が配列の上限を超える）
        static LeaveOneOutResult Loo(nint draws, nint chains) =>
            ModelEvaluation.LeaveOneOut(new ReadOnlyTensorSpan<double>([-1.0], [1, draws, chains], [0, 0, 0]));
        static LeaveOneOutResult LooWithEfficiencies(nint draws, nint chains) =>
            ModelEvaluation.LeaveOneOut(new ReadOnlyTensorSpan<double>([-1.0], [1, draws, chains], [0, 0, 0]), new Vector<double>(1));
        static WaicResult Waic(nint draws, nint chains) =>
            ModelEvaluation.Waic(new ReadOnlyTensorSpan<double>([-1.0], [1, draws, chains], [0, 0, 0]));
        Assert.Throws<OverflowException>(() => Loo(65536, 65536));
        Assert.Throws<OverflowException>(() => LooWithEfficiencies(65536, 65536));
        Assert.Throws<OverflowException>(() => Waic(65536, 65536));
        Assert.Throws<OverflowException>(() => Loo(32768, 32768));
        Assert.Throws<OverflowException>(() => ParetoSmoothedImportanceSampling.Smooth(new ReadOnlyVectorSpan<double>([0.0], [1 << 30], [0]), out _));
    }

    [Fact]
    public void EmptyLogLikelihoodThrows()
    {
        Assert.Throws<ArgumentException>(() => ModelEvaluation.LeaveOneOut(new Tensor<double>(0, 10, 2)));
        Assert.Throws<ArgumentException>(() => ModelEvaluation.LeaveOneOut(new Tensor<double>(3, 0, 2)));
        Assert.Throws<ArgumentException>(() => ModelEvaluation.LeaveOneOut(new Tensor<double>(3, 10, 0)));
        Assert.Throws<ArgumentException>(() => ModelEvaluation.LeaveOneOut(new Tensor<double>(0, 10, 2), new Vector<double>(0)));
        Assert.Throws<ArgumentException>(() => ModelEvaluation.Waic(new Tensor<double>(0, 10, 2)));
        Assert.Throws<ArgumentException>(() => ModelEvaluation.Waic(new Tensor<double>(3, 0, 2)));
    }

    [Fact]
    public void InvalidRelativeEfficienciesThrow()
    {
        Tensor<double> logLikelihood = LogLikelihood("Small");
        int n = (int)logLikelihood.Lengths[0];
        Assert.Throws<ArgumentException>(() => ModelEvaluation.LeaveOneOut(logLikelihood, new Vector<double>(n - 1)));
        foreach (double invalid in new[] { 0.0, -1.0, double.NaN, double.PositiveInfinity })
        {
            var values = new Vector<double>(n);
            values.AsSpan().Fill(1);
            values[n - 1] = invalid;
            Assert.Throws<ArgumentOutOfRangeException>(() => ModelEvaluation.LeaveOneOut(logLikelihood, values));
        }
    }

    [Fact]
    public void SingleObservationHasUndefinedStandardError()
    {
        Tensor<double> logLikelihood = LogLikelihood("Independent");
        var single = new Tensor<double>(1, logLikelihood.Lengths[1], logLikelihood.Lengths[2]);
        for (int c = 0; c < (int)logLikelihood.Lengths[2]; c++)
        {
            for (int t = 0; t < (int)logLikelihood.Lengths[1]; t++)
            {
                single[0, t, c] = logLikelihood[2, t, c];
            }
        }

        LeaveOneOutResult all = ModelEvaluation.LeaveOneOut(logLikelihood), one = ModelEvaluation.LeaveOneOut(single);
        Assert.Equal(1, one.ObservationCount);
        Assert.Equal(all.PointwiseExpectedLogPredictiveDensity[2], one.ExpectedLogPredictiveDensity);
        Assert.Equal(all.PointwiseEffectiveParameterCount[2], one.EffectiveParameterCount);
        Assert.Equal(all.ParetoShapes[2], one.ParetoShapes[0]);
        Assert.True(double.IsNaN(one.StandardError));
        WaicResult waic = ModelEvaluation.Waic(single);
        Assert.True(double.IsNaN(waic.StandardError));
        ModelComparison comparison = ModelEvaluation.Compare(one, one);
        Assert.Equal(0, comparison.Difference);
        Assert.True(double.IsNaN(comparison.StandardError));
    }

    [Fact]
    public void NonFiniteLogLikelihoodMakesOnlyThatObservationNaN()
    {
        foreach (double bad in new[] { double.NaN, double.PositiveInfinity, double.NegativeInfinity })
        {
            Tensor<double> logLikelihood = LogLikelihood("Independent");
            LeaveOneOutResult clean = ModelEvaluation.LeaveOneOut(logLikelihood);
            logLikelihood[3, 17, 2] = bad;
            LeaveOneOutResult loo = ModelEvaluation.LeaveOneOut(logLikelihood);
            Assert.True(double.IsNaN(loo.PointwiseExpectedLogPredictiveDensity[3]));
            Assert.True(double.IsNaN(loo.PointwiseEffectiveParameterCount[3]));
            Assert.True(double.IsNaN(loo.ParetoShapes[3]));
            Assert.True(double.IsNaN(loo.RelativeEffectiveSampleSizes[3]));
            Assert.Contains(3, loo.HighParetoShapeObservations);
            Assert.True(double.IsNaN(loo.ExpectedLogPredictiveDensity));
            Assert.True(double.IsNaN(loo.StandardError));
            Assert.True(double.IsNaN(loo.EffectiveParameterCount));
            for (int i = 0; i < loo.ObservationCount; i++)
            {
                if (i != 3)
                {
                    Assert.Equal(clean.PointwiseExpectedLogPredictiveDensity[i], loo.PointwiseExpectedLogPredictiveDensity[i]);
                    Assert.Equal(clean.ParetoShapes[i], loo.ParetoShapes[i]);
                }
            }

            var ones = new Vector<double>(loo.ObservationCount);
            ones.AsSpan().Fill(1);
            Assert.Equal(1, ModelEvaluation.LeaveOneOut(logLikelihood, ones).RelativeEffectiveSampleSizes[3]);

            WaicResult waic = ModelEvaluation.Waic(logLikelihood);
            Assert.True(double.IsNaN(waic.PointwiseExpectedLogPredictiveDensity[3]));
            Assert.True(double.IsNaN(waic.PointwiseEffectiveParameterCount[3]));
            Assert.False(double.IsNaN(waic.PointwiseExpectedLogPredictiveDensity[2]));
        }
    }

    [Fact]
    public void ConstantLikelihoodIsExactWithBoundedRatios()
    {
        var logLikelihood = new Tensor<double>(2, 300, 3);
        Matrix<double> x = Parameter("Independent");
        for (int c = 0; c < 3; c++)
        {
            for (int t = 0; t < 300; t++)
            {
                logLikelihood[0, t, c] = -1.5;
                logLikelihood[1, t, c] = -0.5 * x[t, c] * x[t, c];
            }
        }

        LeaveOneOutResult loo = ModelEvaluation.LeaveOneOut(logLikelihood);
        Assert.Equal(-1.5, loo.PointwiseExpectedLogPredictiveDensity[0], 14);
        Assert.Equal(0, loo.PointwiseEffectiveParameterCount[0], 14);
        Assert.Equal(double.NegativeInfinity, loo.ParetoShapes[0]);
        Assert.Equal(1, loo.RelativeEffectiveSampleSizes[0]);
        Assert.DoesNotContain(0, loo.HighParetoShapeObservations);
        WaicResult waic = ModelEvaluation.Waic(logLikelihood);
        Assert.Equal(-1.5, waic.PointwiseExpectedLogPredictiveDensity[0], 14);
        Assert.Equal(0, waic.PointwiseEffectiveParameterCount[0]);
    }

    [Fact]
    public void FewDrawsGiveUnavailableParetoShape()
    {
        // S = 24 では裾が 4 個で当てはめられない。重みは平滑化せず正規化だけ行う
        var logLikelihood = new Tensor<double>(1, 12, 2);
        Matrix<double> x = Parameter("Independent");
        var ratios = new double[24];
        for (int c = 0; c < 2; c++)
        {
            for (int t = 0; t < 12; t++)
            {
                logLikelihood[0, t, c] = -x[t, c] * x[t, c];
                ratios[c * 12 + t] = x[t, c] * x[t, c];
            }
        }

        LeaveOneOutResult loo = ModelEvaluation.LeaveOneOut(logLikelihood);
        Assert.True(double.IsNaN(loo.ParetoShapes[0]));
        Assert.Equal(new[] { 0 }, loo.HighParetoShapeObservations);
        double sum = ratios.Sum(Math.Exp);
        Assert.Equal(Math.Log(24 / sum), loo.ExpectedLogPredictiveDensity, 12);

        Vector<double> weights = ParetoSmoothedImportanceSampling.Smooth(ratios, out double shape);
        Assert.True(double.IsNaN(shape));
        for (int s = 0; s < 24; s++)
        {
            Assert.Equal(ratios[s] - Math.Log(sum), weights[s], 12);
        }
    }

    [Fact]
    public void SmoothedWeightsAreNormalizedAndBoundedByLargestRawRatio()
    {
        Matrix<double> x = Parameter("SingleChain");
        var ratios = new double[x.Rows];
        for (int t = 0; t < x.Rows; t++)
        {
            ratios[t] = 2.5 * x[t, 0] * x[t, 0] + 123.0;
        }

        Vector<double> weights = ParetoSmoothedImportanceSampling.Smooth(ratios, out double shape);
        Assert.True(shape > 0.7);
        double logSum = LogSumExp(weights.ToArray());
        Assert.Equal(0, logSum, 13);
        double rawMax = ratios.Max() - LogSumExp(ratios);
        Assert.True(weights.ToArray().Max() <= rawMax + Math.Max(-logSum, 0) + 1e-12);

        // 平滑化は順位を保つ（同じ比は同じ重み、大きい比は小さくない重み）
        int[] order = Enumerable.Range(0, ratios.Length).OrderBy(s => ratios[s]).ToArray();
        for (int k = 1; k < order.Length; k++)
        {
            Assert.True(weights[order[k]] >= weights[order[k - 1]]);
        }

        // 定数を加えても重みと k̂ は変わらない
        Vector<double> shifted = ParetoSmoothedImportanceSampling.Smooth(ratios.Select(r => r - 1e4).ToArray(), out double shiftedShape);
        Assert.Equal(shape, shiftedShape, 1e-10);
        for (int s = 0; s < ratios.Length; s++)
        {
            Assert.Equal(weights[s], shifted[s], 1e-10);
        }
    }

    [Fact]
    public void SmoothingHandlesBoundaryInputs()
    {
        Assert.True(double.IsNaN(ParetoSmoothedImportanceSampling.Smooth(ReadOnlySpan<double>.Empty, Span<double>.Empty)));
        Assert.Equal(0, ParetoSmoothedImportanceSampling.Smooth(ReadOnlySpan<double>.Empty, out double emptyShape).Length);
        Assert.True(double.IsNaN(emptyShape));

        var constant = new double[100];
        constant.AsSpan().Fill(3.25);
        Vector<double> uniform = ParetoSmoothedImportanceSampling.Smooth(constant, out double constantShape);
        Assert.Equal(double.NegativeInfinity, constantShape);
        Assert.All(uniform.ToArray(), w => Assert.Equal(-Math.Log(100), w, 14));

        Matrix<double> x = Parameter("Independent");
        var ratios = new double[400];
        for (int s = 0; s < 400; s++)
        {
            ratios[s] = x[s, 0] * x[s, 0];
        }

        // −∞ の比は重み 0 になり、残りの比だけを平滑化した結果と一致する
        double[] withZero = [.. ratios, double.NegativeInfinity];
        var destination = new double[withZero.Length];
        double shapeWithZero = ParetoSmoothedImportanceSampling.Smooth(withZero, destination);
        Assert.Equal(double.NegativeInfinity, destination[^1]);
        Assert.True(double.IsFinite(shapeWithZero));

        foreach (double bad in new[] { double.NaN, double.PositiveInfinity })
        {
            double[] invalid = [.. ratios];
            invalid[7] = bad;
            Vector<double> result = ParetoSmoothedImportanceSampling.Smooth(invalid, out double badShape);
            Assert.True(double.IsNaN(badShape));
            Assert.All(result.ToArray(), w => Assert.True(double.IsNaN(w)));
        }

        double[] allZeroWeights = [double.NegativeInfinity, double.NegativeInfinity];
        Vector<double> none = ParetoSmoothedImportanceSampling.Smooth(allZeroWeights, out double noneShape);
        Assert.True(double.IsNaN(noneShape));
        Assert.All(none.ToArray(), w => Assert.True(double.IsNaN(w)));
    }

    [Fact]
    public void ZeroRatiosStayOutOfTheTail()
    {
        // S = 40、R_eff = 1 では裾が 8 個だが、有限の比は 7 個しかない。−∞ の比を裾に入れると分位点で置き換えられて正の重みを持つ
        double[] ratios = [.. Enumerable.Repeat(double.NegativeInfinity, 33), -1.5, -1.25, -1, -0.75, -0.5, -0.25, 0];
        var destination = new Vector<double>(ratios.Length);
        double shape = ParetoSmoothedImportanceSampling.Smooth(new ReadOnlyVectorSpan<double>(ratios), destination);
        Vector<double> allocated = ParetoSmoothedImportanceSampling.Smooth(new ReadOnlyVectorSpan<double>(ratios), out double allocatedShape);
        Assert.Equal(destination.ToArray(), allocated.ToArray());
        Assert.Equal(shape, allocatedShape);
        Assert.True(double.IsFinite(shape));
        for (int s = 0; s < 33; s++)
        {
            Assert.Equal(double.NegativeInfinity, destination[s]);
        }

        Assert.Equal(1, Enumerable.Range(33, 7).Sum(s => Math.Exp(destination[s])), 1e-14);

        // 有限の比 −1e308 も最大値 1e308 を引くと −∞（重み 0）になる。元から −∞ の比と同じ順位で裾に選ばれないこと
        double[] wide = [-1e308, -1e308, -1e308, .. Enumerable.Repeat(double.NegativeInfinity, 30), .. Enumerable.Repeat(1e308, 7)];
        var wideDestination = new Vector<double>(wide.Length);
        double wideShape = ParetoSmoothedImportanceSampling.Smooth(new ReadOnlyVectorSpan<double>(wide), wideDestination);
        Vector<double> wideAllocated = ParetoSmoothedImportanceSampling.Smooth(new ReadOnlyVectorSpan<double>(wide), out double wideAllocatedShape);
        Assert.Equal(wideDestination.ToArray(), wideAllocated.ToArray());
        Assert.Equal(wideShape, wideAllocatedShape);
        for (int s = 0; s < 33; s++)
        {
            Assert.Equal(double.NegativeInfinity, wideDestination[s]);
        }

        for (int s = 33; s < 40; s++)
        {
            Assert.Equal(-Math.Log(7), wideDestination[s], 1e-15);
        }
    }

    [Fact]
    public void SmoothingSupportsInPlaceAndValidatesArguments()
    {
        Matrix<double> x = Parameter("Antithetic");
        var ratios = new double[x.Rows];
        for (int t = 0; t < x.Rows; t++)
        {
            ratios[t] = 1.4 * x[t, 0] * x[t, 0];
        }

        Vector<double> expected = ParetoSmoothedImportanceSampling.Smooth(ratios, out double expectedShape, 0.6);
        double[] inPlace = [.. ratios];
        Assert.Equal(expectedShape, ParetoSmoothedImportanceSampling.Smooth(inPlace, inPlace, 0.6));
        Assert.Equal(expected.ToArray(), inPlace);

        // 間隔 2 のビューと、1 要素ずれて重なる出力先
        var strided = new double[2 * ratios.Length];
        for (int s = 0; s < ratios.Length; s++)
        {
            strided[2 * s] = ratios[s];
        }

        var view = new ReadOnlyVectorSpan<double>(strided, [ratios.Length], [2]);
        var output = new VectorSpan<double>(strided.AsSpan(1), [ratios.Length], [2]);
        Assert.Equal(expectedShape, ParetoSmoothedImportanceSampling.Smooth(view, output, 0.6));
        for (int s = 0; s < ratios.Length; s++)
        {
            Assert.Equal(expected[s], strided[2 * s + 1]);
        }

        var overlapped = new double[ratios.Length + 1];
        ratios.CopyTo(overlapped, 0);
        ParetoSmoothedImportanceSampling.Smooth(overlapped.AsSpan(0, ratios.Length), overlapped.AsSpan(1, ratios.Length), 0.6);
        Assert.Equal(expected.ToArray(), overlapped[1..]);

        Assert.Throws<ArgumentException>(() => ParetoSmoothedImportanceSampling.Smooth(ratios, new double[ratios.Length - 1]));
        foreach (double invalid in new[] { 0.0, -0.5, double.NaN, double.PositiveInfinity })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => ParetoSmoothedImportanceSampling.Smooth(ratios, new double[ratios.Length], invalid));
            Assert.Throws<ArgumentOutOfRangeException>(() => ParetoSmoothedImportanceSampling.Smooth(ratios, out _, invalid));
        }
    }

    [Fact]
    public void LongTailUsesPooledFitWorkspace()
    {
        // R_eff が小さいと裾が S/5 個になり、格子点数 30 + ⌊√M⌋ が作業領域の上限を超える
        const int size = 300_000;
        var ratios = new double[size];
        ulong state = 11;
        for (int s = 0; s < size; s++)
        {
            state = unchecked(state * 6364136223846793005UL + 1442695040888963407UL);
            double u = ((state >> 11) + 0.5) * Math.Pow(2, -53);
            ratios[s] = -0.5 * Math.Log(u);
        }

        Vector<double> weights = ParetoSmoothedImportanceSampling.Smooth(ratios, out double shape, 1e-6);

        // 比は u^(−1/2) なので裾の指数は 2、形状は 1/2
        Assert.Equal(0.5, shape, 0.02);
        Assert.Equal(0, LogSumExp(weights.ToArray()), 12);
    }

    [Fact]
    public void ParetoShapeThresholdDependsOnSampleSize()
    {
        Assert.Equal(double.NegativeInfinity, ParetoSmoothedImportanceSampling.ParetoShapeThreshold(1));
        Assert.Equal(0, ParetoSmoothedImportanceSampling.ParetoShapeThreshold(10), 15);
        Assert.Equal(0.5, ParetoSmoothedImportanceSampling.ParetoShapeThreshold(100), 15);
        Assert.Equal(2.0 / 3, ParetoSmoothedImportanceSampling.ParetoShapeThreshold(1000), 15);
        Assert.Equal(0.7, ParetoSmoothedImportanceSampling.ParetoShapeThreshold(4000));
        Assert.Throws<ArgumentOutOfRangeException>(() => ParetoSmoothedImportanceSampling.ParetoShapeThreshold(0));
    }

    [Fact]
    public void SmoothingWithDestinationDoesNotAllocate()
    {
        Matrix<double> x = Parameter("Independent");
        var ratios = new double[x.Rows];
        for (int t = 0; t < x.Rows; t++)
        {
            ratios[t] = 2.0 * x[t, 1] * x[t, 1];
        }

        var destination = new double[ratios.Length];
        for (int k = 0; k < 3; k++)
        {
            ParetoSmoothedImportanceSampling.Smooth(ratios, destination);
        }

        // 測るスレッドの使いかけの割り当て領域を空にしてから数える（残りが増分に入ることがある）。
        // 段階的コンパイルが最適化し直すときの一度きりの確保もあるので、窓は 3 回まで測り、どれかが 0 なら確保しないとみなす
        long allocated = 0;
        for (int attempt = 0; attempt < 3 && (attempt == 0 || allocated != 0); attempt++)
        {
            GC.Collect(0, GCCollectionMode.Forced, blocking: true);
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int k = 0; k < 10; k++)
            {
                ParetoSmoothedImportanceSampling.Smooth(ratios, destination);
            }

            allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        }

        Assert.Equal(0, allocated);
    }

    [Fact]
    public void ComparisonValidatesArguments()
    {
        LeaveOneOutResult a = ModelEvaluation.LeaveOneOut(LogLikelihood("Independent"));
        LeaveOneOutResult b = ModelEvaluation.LeaveOneOut(new Tensor<double>(3, 100, 1));
        Assert.Throws<ArgumentException>(() => ModelEvaluation.Compare(a, b));
        Assert.Throws<ArgumentNullException>(() => ModelEvaluation.Compare(a, null!));
        Assert.Throws<ArgumentNullException>(() => ModelEvaluation.Compare(null!, a));
        WaicResult w = ModelEvaluation.Waic(LogLikelihood("Independent"));
        Assert.Throws<ArgumentNullException>(() => ModelEvaluation.Compare(w, null!));
        Assert.Throws<ArgumentException>(() => ModelEvaluation.Compare(w, ModelEvaluation.Waic(new Tensor<double>(3, 100, 1))));
    }

    private readonly struct NormalMeanModel(double[] y, double priorScale) : IDifferentiableLogDensity
    {
        public double LogDensity(ReadOnlyVectorSpan<double> p, VectorSpan<double> g)
        {
            double mu = p[0];
            double value = -0.5 * mu * mu / (priorScale * priorScale);
            double gradient = -mu / (priorScale * priorScale);
            foreach (double v in y)
            {
                value -= 0.5 * (v - mu) * (v - mu);
                gradient += v - mu;
            }

            g[0] = gradient;
            return value;
        }
    }

    /// <summary>
    /// NUTS の事後標本から勾配を記録しない一括評価（<see cref="NormalDistribution.LogPdf(ReadOnlyVectorSpan{double}, VectorSpan{double})"/>）で点毎の対数尤度を求め、
    /// 共役な正規モデルの厳密な一個抜き予測密度と比べる。外れ値は k̂ がしきい値を超える
    /// </summary>
    [Fact]
    public void PosteriorDrawsFromSamplerMatchExactLeaveOneOut()
    {
        double[] y =
        [
            0.31, -1.22, 0.87, 0.05, -0.43, 1.61, -0.78, 0.24, -0.11, 0.92,
            -1.47, 0.36, 0.58, -0.29, 1.08, -0.64, 0.15, -0.96, 0.71, 20.0,
        ];
        const double priorScale = 10;
        var nuts = new NoUTurnSampler(new NoUTurnSamplerOptions { Seed = 20261201, Draws = 1000 });
        SamplingResult posterior = nuts.Sample(new NormalMeanModel(y, priorScale), [0.0]);
        var logLikelihood = new Tensor<double>(y.Length, posterior.DrawCount, posterior.ChainCount);
        for (int c = 0; c < posterior.ChainCount; c++)
        {
            for (int t = 0; t < posterior.DrawCount; t++)
            {
                new NormalDistribution(posterior.Draws[0, t, c], 1).LogPdf(y, logLikelihood.GetVector(t, c));
            }
        }

        LeaveOneOutResult loo = ModelEvaluation.LeaveOneOut(logLikelihood);
        double total = y.Sum(), priorPrecision = 1 / (priorScale * priorScale);
        var errors = new double[y.Length - 1];
        for (int i = 0; i < y.Length - 1; i++)
        {
            double precision = y.Length - 1 + priorPrecision;
            double mean = (total - y[i]) / precision;
            double exact = new NormalDistribution(mean, Math.Sqrt(1 + 1 / precision)).LogPdf(y[i]);
            errors[i] = loo.PointwiseExpectedLogPredictiveDensity[i] - exact;
            Assert.True(loo.ParetoShapes[i] < 0.5, $"observation {i}: k̂ = {loo.ParetoShapes[i]}");
        }

        // 誤差は事後標本のモンテカルロ誤差（観測ごとにおおよそ 0.01）で、同じ標本を使うので観測間で相関する
        Assert.True(errors.Max(Math.Abs) < 0.05, string.Join(", ", errors));
        Assert.True(loo.ParetoShapes[^1] > loo.ParetoShapeThreshold, $"k̂ = {loo.ParetoShapes[^1]}");

        Assert.Equal(new[] { y.Length - 1 }, loo.HighParetoShapeObservations);
        Assert.True(loo.EffectiveParameterCount > 1);

        // 裾の重い t 分布の誤差は、尺度の狭い正規分布の誤差より期待対数予測密度が高い（差は外れ値でほぼ決まるので標準誤差は大きい）
        var narrow = new Tensor<double>(y.Length, posterior.DrawCount, posterior.ChainCount);
        var wide = new Tensor<double>(y.Length, posterior.DrawCount, posterior.ChainCount);
        for (int c = 0; c < posterior.ChainCount; c++)
        {
            for (int t = 0; t < posterior.DrawCount; t++)
            {
                double mu = posterior.Draws[0, t, c];
                NormalDistribution.LogPdfPointwise(mu, 0.5, y, narrow.GetVector(t, c));
                new StudentTDistribution(2, mu, 1).LogPdf(y, wide.GetVector(t, c));
            }
        }

        LeaveOneOutResult wideLoo = ModelEvaluation.LeaveOneOut(wide), narrowLoo = ModelEvaluation.LeaveOneOut(narrow);
        ModelComparison comparison = ModelEvaluation.Compare(wideLoo, narrowLoo);
        Assert.Equal(wideLoo.ExpectedLogPredictiveDensity - narrowLoo.ExpectedLogPredictiveDensity, comparison.Difference, 1e-9);
        Assert.True(comparison.Difference > 0, $"{comparison}");
        Assert.True(double.IsFinite(comparison.StandardError) && comparison.StandardError > 0, $"{comparison}");
    }
}
