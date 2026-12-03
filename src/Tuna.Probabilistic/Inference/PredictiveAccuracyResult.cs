using Tuna.LinearAlgebra;

namespace Tuna.Probabilistic.Inference;

/// <summary>
/// Represents an estimate of the expected log pointwise predictive density (elpd) of a model for new data.
/// <para>モデルの新しいデータに対する期待対数点毎予測密度（elpd）の推定値を表します。</para>
/// </summary>
/// <remarks>
/// <para>See <see cref="LeaveOneOutResult"/> and <see cref="WaicResult"/>. Use <see cref="ModelEvaluation"/> to compute and compare estimates.</para>
/// <para><see cref="LeaveOneOutResult"/> と <see cref="WaicResult"/> を参照してください。推定値の計算と比較には <see cref="ModelEvaluation"/> を使います。</para>
/// </remarks>
public abstract class PredictiveAccuracyResult
{
    private readonly double[] pointwise;
    private readonly double[] pointwiseEffectiveParameterCount;

    private protected PredictiveAccuracyResult(double[] pointwise, double[] pointwiseEffectiveParameterCount)
    {
        this.pointwise = pointwise;
        this.pointwiseEffectiveParameterCount = pointwiseEffectiveParameterCount;
        ExpectedLogPredictiveDensity = ModelEvaluation.Sum(pointwise);
        StandardError = ModelEvaluation.StandardErrorOfSum(pointwise);
        EffectiveParameterCount = ModelEvaluation.Sum(pointwiseEffectiveParameterCount);
    }

    /// <summary>
    /// Gets the number of observations.
    /// <para>観測数を取得します。</para>
    /// </summary>
    public int ObservationCount => pointwise.Length;

    /// <summary>
    /// Gets the estimated expected log pointwise predictive density, summed over observations.
    /// <para>観測について合計した期待対数点毎予測密度の推定値を取得します。</para>
    /// </summary>
    /// <value>The sum of <see cref="PointwiseExpectedLogPredictiveDensity"/>, or <see cref="double.NaN"/> if any observation is <see cref="double.NaN"/>. / <see cref="PointwiseExpectedLogPredictiveDensity"/> の合計。<see cref="double.NaN"/> の観測がある場合は <see cref="double.NaN"/>。</value>
    public double ExpectedLogPredictiveDensity { get; }

    /// <summary>
    /// Gets the standard error of <see cref="ExpectedLogPredictiveDensity"/>, <c>√(n · V)</c> where <c>V</c> is the unbiased sample variance of the pointwise values.
    /// <para><see cref="ExpectedLogPredictiveDensity"/> の標準誤差 <c>√(n · V)</c>（<c>V</c> は観測ごとの値の不偏標本分散）を取得します。</para>
    /// </summary>
    /// <value>The standard error, or <see cref="double.NaN"/> for a single observation or when any observation is <see cref="double.NaN"/>. / 標準誤差。観測が 1 つの場合や <see cref="double.NaN"/> の観測がある場合は <see cref="double.NaN"/>。</value>
    public double StandardError { get; }

    /// <summary>
    /// Gets the estimated effective number of parameters, summed over observations.
    /// <para>観測について合計した有効パラメータ数の推定値を取得します。</para>
    /// </summary>
    /// <value>The sum of <see cref="PointwiseEffectiveParameterCount"/>. / <see cref="PointwiseEffectiveParameterCount"/> の合計。</value>
    public double EffectiveParameterCount { get; }

    /// <summary>
    /// Gets the estimated expected log predictive density of each observation.
    /// <para>観測ごとの期待対数予測密度の推定値を取得します。</para>
    /// </summary>
    /// <value>A read-only view of length <see cref="ObservationCount"/>; an observation whose log-likelihood contains a non-finite value is <see cref="double.NaN"/>. / 長さ <see cref="ObservationCount"/> の読み取り専用ビュー。対数尤度に有限でない値を含む観測は <see cref="double.NaN"/>。</value>
    public ReadOnlyVectorSpan<double> PointwiseExpectedLogPredictiveDensity => new(pointwise);

    /// <summary>
    /// Gets the estimated effective number of parameters of each observation.
    /// <para>観測ごとの有効パラメータ数の推定値を取得します。</para>
    /// </summary>
    /// <value>A read-only view of length <see cref="ObservationCount"/>. / 長さ <see cref="ObservationCount"/> の読み取り専用ビュー。</value>
    public ReadOnlyVectorSpan<double> PointwiseEffectiveParameterCount => new(pointwiseEffectiveParameterCount);
}

/// <summary>
/// Represents the result of Pareto smoothed importance sampling leave-one-out cross-validation (PSIS-LOO).
/// <para>パレート平滑化重要度サンプリングによる一個抜き交差検証（PSIS-LOO）の結果を表します。</para>
/// </summary>
/// <remarks>
/// <para>
/// <see cref="PredictiveAccuracyResult.EffectiveParameterCount"/> is <c>p_loo</c>, the difference between the log pointwise predictive density of the posterior and <see cref="PredictiveAccuracyResult.ExpectedLogPredictiveDensity"/>.
/// The estimate for an observation whose <see cref="ParetoShapes"/> value exceeds <see cref="ParetoShapeThreshold"/> is unreliable; <see cref="HighParetoShapeObservations"/> lists such observations.
/// </para>
/// <para>
/// <see cref="PredictiveAccuracyResult.EffectiveParameterCount"/> は <c>p_loo</c>（事後分布による対数点毎予測密度と <see cref="PredictiveAccuracyResult.ExpectedLogPredictiveDensity"/> の差）です。
/// <see cref="ParetoShapes"/> の値が <see cref="ParetoShapeThreshold"/> を超える観測の推定値は信頼できません。該当する観測は <see cref="HighParetoShapeObservations"/> で確認できます。
/// </para>
/// </remarks>
public sealed class LeaveOneOutResult : PredictiveAccuracyResult
{
    private readonly double[] paretoShapes;
    private readonly double[] relativeEffectiveSampleSizes;
    private readonly int[] highParetoShapeObservations;

    internal LeaveOneOutResult(double[] pointwise, double[] pointwiseEffectiveParameterCount, double[] paretoShapes, double[] relativeEffectiveSampleSizes, int sampleCount)
        : base(pointwise, pointwiseEffectiveParameterCount)
    {
        this.paretoShapes = paretoShapes;
        this.relativeEffectiveSampleSizes = relativeEffectiveSampleSizes;
        SampleCount = sampleCount;
        ParetoShapeThreshold = ParetoSmoothedImportanceSampling.ParetoShapeThreshold(sampleCount);
        var high = new List<int>();
        for (int i = 0; i < paretoShapes.Length; i++)
        {
            if (!(paretoShapes[i] <= ParetoShapeThreshold))
            {
                high.Add(i);
            }
        }

        highParetoShapeObservations = [.. high];
    }

    /// <summary>
    /// Gets the total number of posterior draws <c>S</c> (draws per chain times chains).
    /// <para>事後標本の総数 <c>S</c>（チェーンごとの標本数とチェーン数の積）を取得します。</para>
    /// </summary>
    public int SampleCount { get; }

    /// <summary>
    /// Gets the estimated Pareto shape <c>k̂</c> of the importance ratios of each observation.
    /// <para>観測ごとの重要度比のパレート形状の推定値 <c>k̂</c> を取得します。</para>
    /// </summary>
    /// <value>A read-only view of length <see cref="PredictiveAccuracyResult.ObservationCount"/>; see <see cref="ParetoSmoothedImportanceSampling.Smooth(ReadOnlyVectorSpan{double}, VectorSpan{double}, double)"/> for the values <see cref="double.NegativeInfinity"/> and <see cref="double.NaN"/>. / 長さ <see cref="PredictiveAccuracyResult.ObservationCount"/> の読み取り専用ビュー。<see cref="double.NegativeInfinity"/> と <see cref="double.NaN"/> の意味は <see cref="ParetoSmoothedImportanceSampling.Smooth(ReadOnlyVectorSpan{double}, VectorSpan{double}, double)"/> を参照してください。</value>
    public ReadOnlyVectorSpan<double> ParetoShapes => new(paretoShapes);

    /// <summary>
    /// Gets the relative effective sample size <c>R_eff</c> used for the importance ratios of each observation.
    /// <para>観測ごとの重要度比に使った相対有効標本数 <c>R_eff</c> を取得します。</para>
    /// </summary>
    /// <value>A read-only view of length <see cref="PredictiveAccuracyResult.ObservationCount"/>. / 長さ <see cref="PredictiveAccuracyResult.ObservationCount"/> の読み取り専用ビュー。</value>
    public ReadOnlyVectorSpan<double> RelativeEffectiveSampleSizes => new(relativeEffectiveSampleSizes);

    /// <summary>
    /// Gets the threshold <c>min(1 − 1 / log₁₀ S, 0.7)</c> above which the Pareto shape indicates an unreliable estimate.
    /// <para>パレート形状がこれを超えると推定値が信頼できないと判断するしきい値 <c>min(1 − 1 / log₁₀ S, 0.7)</c> を取得します。</para>
    /// </summary>
    public double ParetoShapeThreshold { get; }

    /// <summary>
    /// Gets the indices of observations whose Pareto shape exceeds <see cref="ParetoShapeThreshold"/> or could not be estimated.
    /// <para>パレート形状が <see cref="ParetoShapeThreshold"/> を超える観測、または推定できなかった観測の添字を取得します。</para>
    /// </summary>
    /// <value>The zero-based observation indices in ascending order. / 0 から始まる観測の添字（昇順）。</value>
    public IReadOnlyList<int> HighParetoShapeObservations => highParetoShapeObservations;
}

/// <summary>
/// Represents the result of the widely applicable information criterion (WAIC) on the elpd scale.
/// <para>elpd の尺度で表した広く使える情報量規準（WAIC）の結果を表します。</para>
/// </summary>
/// <remarks>
/// <para>
/// <see cref="PredictiveAccuracyResult.EffectiveParameterCount"/> is <c>p_waic</c>, the sum over observations of the posterior sample variance of the log-likelihood.
/// WAIC is provided as a supplement; prefer <see cref="ModelEvaluation.LeaveOneOut(ReadOnlyTensorSpan{double})"/>, whose Pareto shape diagnoses when the estimate is unreliable.
/// </para>
/// <para>
/// <see cref="PredictiveAccuracyResult.EffectiveParameterCount"/> は <c>p_waic</c>（対数尤度の事後標本分散の観測についての合計）です。
/// WAIC は補助として提供しています。推定値が信頼できない場合をパレート形状で診断できる <see cref="ModelEvaluation.LeaveOneOut(ReadOnlyTensorSpan{double})"/> の利用を推奨します。
/// </para>
/// </remarks>
public sealed class WaicResult : PredictiveAccuracyResult
{
    internal WaicResult(double[] pointwise, double[] pointwiseEffectiveParameterCount)
        : base(pointwise, pointwiseEffectiveParameterCount)
    {
    }
}

/// <summary>
/// Represents the difference in expected log pointwise predictive density between two models and its standard error.
/// <para>2 つのモデルの期待対数点毎予測密度の差とその標準誤差を表します。</para>
/// </summary>
/// <param name="Difference">The sum of the pointwise elpd differences (<c>first − second</c>); positive values favor the first model. / 観測ごとの elpd の差（<c>first − second</c>）の合計。正なら 1 つ目のモデルの予測性能が高いことを示します。</param>
/// <param name="StandardError">The standard error <c>√(n · V)</c> of the difference, where <c>V</c> is the unbiased sample variance of the pointwise differences. / 差の標準誤差 <c>√(n · V)</c>（<c>V</c> は観測ごとの差の不偏標本分散）。</param>
public readonly record struct ModelComparison(double Difference, double StandardError);
