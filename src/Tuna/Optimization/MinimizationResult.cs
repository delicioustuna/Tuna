using System.Globalization;
using Tuna.LinearAlgebra;

namespace Tuna.Optimization;

/// <summary>
/// Specifies the reason a gradient-based or proximal minimization terminated.
/// <para>勾配法または近接最適化手法の終了理由を表します。</para>
/// </summary>
public enum MinimizationTermination
{
    /// <summary>
    /// The optimizer has not terminated yet.
    /// <para>まだ終了していません。</para>
    /// </summary>
    None,

    /// <summary>
    /// The infinity norm of the gradient (or projected gradient for bound-constrained problems) fell within tolerance.
    /// For proximal methods, the measured quantity is the gradient mapping (<see cref="Proximal.Fista"/>) or the stationarity residual (<see cref="Proximal.Gist"/>).
    /// <para>勾配（範囲制約付き問題では射影勾配）の最大ノルムが許容誤差以下になりました。近接勾配法では、勾配写像の最大ノルム（<see cref="Proximal.Fista"/>）または停留残差（<see cref="Proximal.Gist"/>）で判定します。</para>
    /// </summary>
    GradientTolerance,

    /// <summary>
    /// The relative decrease in the objective value over one iteration fell within tolerance.
    /// <para>1反復あたりの目的関数値の相対的な減少量が許容誤差以下になりました。</para>
    /// </summary>
    FunctionTolerance,

    /// <summary>
    /// The relative step size between consecutive iterates fell within tolerance.
    /// <para>1 反復あたりの点の相対移動量が許容誤差以下になりました。</para>
    /// </summary>
    StepTolerance,

    /// <summary>
    /// Both primal and dual residuals of ADMM fell within tolerance.
    /// <para>ADMM の主残差と双対残差がともに許容誤差以下になりました。</para>
    /// </summary>
    ResidualTolerance,

    /// <summary>
    /// The maximum number of iterations was reached.
    /// <para>反復回数が上限に達しました。</para>
    /// </summary>
    MaxIterations,

    /// <summary>
    /// The maximum number of objective evaluations was reached.
    /// <para>目的関数の評価回数が上限に達しました。</para>
    /// </summary>
    MaxEvaluations,

    /// <summary>
    /// Line search failed to find a step length satisfying the acceptance conditions (including finite-precision stagnation or gradient inconsistency).
    /// <para>直線探索が条件を満たすステップ幅を見つけられませんでした（有限精度での停滞や、勾配と関数値変化の不整合を含みます）。</para>
    /// </summary>
    LineSearchFailed,

    /// <summary>
    /// An objective value, gradient, or intermediate evaluation was non-finite.
    /// <para>目的関数値や勾配などの評価値が有限値ではありませんでした。</para>
    /// </summary>
    NonFiniteValue,
}

/// <summary>
/// Represents the result of a minimization run.
/// <para>最小化の実行結果を表します。</para>
/// </summary>
public sealed class MinimizationResult
{
    internal MinimizationResult(
        Vector<double> point, double value, double gradientNorm, int iterations, long evaluations, MinimizationTermination termination)
    {
        Point = point;
        Value = value;
        GradientNorm = gradientNorm;
        Iterations = iterations;
        Evaluations = evaluations;
        Termination = termination;
    }

    /// <summary>
    /// Gets the solution point.
    /// <para>解の点を取得します。</para>
    /// </summary>
    /// <remarks>
    /// <para>Returned as an independent vector snapshot decoupled from the solver's internal buffers. For monotone line-search methods this is the last accepted iterate (best evaluated); for proximal methods (<c>Fista</c> / <c>Gist</c>) it is the last accepted iterate; for deterministic stochastic-gradient runs it is the iterate that satisfied the gradient tolerance, or the best evaluated point otherwise.</para>
    /// <para>ソルバー内部のバッファから独立したベクトルとして返されます。単調直線探索手法では最後に採用した反復点（評価した中で最良）、近接勾配法（<c>Fista</c> / <c>Gist</c>）では最後に採用した反復点、確率的勾配法の決定的な最小化では勾配許容誤差を満たした反復点（未達時は評価した中で最小値の点）です。</para>
    /// </remarks>
    public Vector<double> Point { get; }

    /// <summary>
    /// Gets the objective value at <see cref="Point"/>.
    /// <para><see cref="Point"/> における目的関数値を取得します。</para>
    /// </summary>
    public double Value { get; }

    /// <summary>
    /// Gets the infinity norm of the gradient (or projected gradient for bound-constrained problems) at <see cref="Point"/>; for <see cref="Proximal.Fista"/> the gradient mapping, and for <see cref="Proximal.Gist"/> the stationarity residual.
    /// <para><see cref="Point"/> における勾配（範囲制約付き問題では射影勾配）の最大ノルムを取得します。<see cref="Proximal.Fista"/> では勾配写像の最大ノルム、<see cref="Proximal.Gist"/> では停留残差です。</para>
    /// </summary>
    public double GradientNorm { get; }

    /// <summary>
    /// Gets the number of completed iterations (accepted steps).
    /// <para>反復回数（採用したステップ数）を取得します。</para>
    /// </summary>
    public int Iterations { get; }

    /// <summary>
    /// Gets the total number of objective evaluations.
    /// <para>目的関数の評価回数を取得します。</para>
    /// </summary>
    public long Evaluations { get; }

    /// <summary>
    /// Gets the reason minimization terminated.
    /// <para>終了理由を取得します。</para>
    /// </summary>
    public MinimizationTermination Termination { get; }

    /// <summary>
    /// Gets a value indicating whether minimization terminated by satisfying a convergence tolerance.
    /// <para>収束許容誤差の条件を満たして終了したかどうかを取得します。</para>
    /// </summary>
    /// <value><see langword="true"/> if minimization satisfied a convergence tolerance; otherwise, <see langword="false"/>. / 収束許容誤差の条件を満たして終了した場合は <see langword="true"/>、それ以外は <see langword="false"/>。</value>
    public bool Converged => Termination is MinimizationTermination.GradientTolerance
        or MinimizationTermination.FunctionTolerance or MinimizationTermination.StepTolerance or MinimizationTermination.ResidualTolerance;

    /// <summary>
    /// Returns a string containing the objective value, gradient norm, iteration and evaluation counts, and termination reason.
    /// <para>目的関数値、勾配ノルム、反復回数、評価回数、および終了理由を含む文字列を返します。</para>
    /// </summary>
    /// <returns>A string describing this result. / 結果を表す文字列。</returns>
    public override string ToString() => string.Create(CultureInfo.InvariantCulture,
        $"MinimizationResult {{ Value = {Value}, GradientNorm = {GradientNorm}, Iterations = {Iterations}, Evaluations = {Evaluations}, Termination = {Termination} }}");
}
