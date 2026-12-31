using System.Diagnostics.CodeAnalysis;
using System.Globalization;

namespace Tuna.Integration;

/// <summary>
/// Specifies the reason why numerical integration terminated.
/// <para>数値積分の終了理由を表します。</para>
/// </summary>
public enum IntegrationTermination
{
    /// <summary>
    /// Integration has not terminated yet.
    /// <para>まだ終了していません。</para>
    /// </summary>
    /// <remarks>
    /// <para>Only a default-initialized <see cref="IntegrationResult"/> or <see cref="QuasiMonteCarloResult"/> has this value; integration methods never return it.</para>
    /// <para>既定値で初期化した <see cref="IntegrationResult"/> または <see cref="QuasiMonteCarloResult"/> だけがこの値を持ち、積分メソッドがこの値を返すことはありません。</para>
    /// </remarks>
    None,

    /// <summary>
    /// The error estimate (or standard error for quasi-Monte Carlo integration) met the requested tolerance.
    /// <para>誤差見積もり（準モンテカルロ積分では標準誤差）が許容誤差以下になりました。</para>
    /// </summary>
    Tolerance,

    /// <summary>
    /// The maximum number of integrand evaluations was reached.
    /// <para>被積分関数の評価回数が上限に達しました。</para>
    /// </summary>
    MaxEvaluations,

    /// <summary>
    /// Rounding error prevented the requested tolerance from being reached.
    /// <para>丸め誤差により許容誤差に到達できませんでした。</para>
    /// </summary>
    /// <remarks>
    /// <para>This can occur when positive and negative contributions largely cancel or when the relative tolerance is close to machine precision.</para>
    /// <para>被積分関数の正負の寄与が大きく相殺される場合や、相対許容誤差が計算機イプシロンに近い場合に発生します。</para>
    /// </remarks>
    RoundoffLimited,

    /// <summary>
    /// The interval or region with the largest error could no longer be subdivided.
    /// <para>誤差の大きい区間または領域をこれ以上分割できませんでした。</para>
    /// </summary>
    /// <remarks>
    /// <para>This can occur near singularities or discontinuities that were not provided as breakpoints.</para>
    /// <para>区切り点として指定していない特異点や不連続点の近傍で発生することがあります。</para>
    /// </remarks>
    IntervalTooSmall,

    /// <summary>
    /// The integrand returned a non-finite value or an intermediate sum became non-finite.
    /// <para>被積分関数の戻り値または積分の途中結果が有限値でなくなりました。</para>
    /// </summary>
    /// <remarks>
    /// <para>Both the integral value and the error estimate (or standard error) are <see cref="double.NaN"/>.</para>
    /// <para>積分値および誤差見積もり（準モンテカルロ積分では標準誤差）はいずれも <see cref="double.NaN"/> になります。</para>
    /// </remarks>
    NonFiniteValue,
}

/// <summary>
/// Represents the result of deterministic numerical integration (<see cref="Quadrature"/> or <see cref="Cubature"/>).
/// <para>決定的な数値積分（<see cref="Quadrature"/> または <see cref="Cubature"/>）の結果を表します。</para>
/// </summary>
/// <remarks>
/// <para>A default-initialized instance has <see cref="Termination"/> equal to <see cref="IntegrationTermination.None"/>. Equality compares all properties, and floating-point properties are compared with <see cref="double.Equals(double)"/>, so <see cref="double.NaN"/> values are equal to each other.</para>
/// <para>既定値で初期化したインスタンスの <see cref="Termination"/> は <see cref="IntegrationTermination.None"/> です。等価比較はすべてのプロパティを比較し、浮動小数点数のプロパティは <see cref="double.Equals(double)"/> で比較するため、<see cref="double.NaN"/> 同士も等しいと判定します。</para>
/// </remarks>
public readonly struct IntegrationResult : IEquatable<IntegrationResult>
{
    internal IntegrationResult(double value, double errorEstimate, long evaluations, IntegrationTermination termination)
    {
        Value = value;
        ErrorEstimate = errorEstimate;
        Evaluations = evaluations;
        Termination = termination;
    }

    /// <summary>
    /// Gets the computed integral value.
    /// <para>計算された積分値を取得します。</para>
    /// </summary>
    public double Value { get; }

    /// <summary>
    /// Gets the estimated absolute error summed over all subregions; this is not a strict upper bound.
    /// <para>絶対誤差の見積もり（全小区間または小領域の見積もりの和）を取得します。厳密な上界ではありません。</para>
    /// </summary>
    public double ErrorEstimate { get; }

    /// <summary>
    /// Gets the total number of integrand evaluations performed.
    /// <para>被積分関数を評価した総回数を取得します。</para>
    /// </summary>
    public long Evaluations { get; }

    /// <summary>
    /// Gets the reason integration terminated.
    /// <para>積分の終了理由を取得します。</para>
    /// </summary>
    public IntegrationTermination Termination { get; }

    /// <summary>
    /// Gets a value indicating whether integration converged within the requested tolerance.
    /// <para>積分が許容誤差内に収束したかどうかを取得します。</para>
    /// </summary>
    /// <value><see langword="true"/> if <see cref="Termination"/> is <see cref="IntegrationTermination.Tolerance"/>; otherwise, <see langword="false"/>. / <see cref="Termination"/> が <see cref="IntegrationTermination.Tolerance"/> の場合は <see langword="true"/>、それ以外は <see langword="false"/>。</value>
    public bool Converged => Termination == IntegrationTermination.Tolerance;

    /// <summary>
    /// Determines whether two results are equal.
    /// <para>2 つの結果が等しいかどうかを判定します。</para>
    /// </summary>
    /// <param name="left">The first result to compare. / 比較する 1 つ目の結果。</param>
    /// <param name="right">The second result to compare. / 比較する 2 つ目の結果。</param>
    /// <returns><see langword="true"/> if all properties are equal; otherwise, <see langword="false"/>. / すべてのプロパティが等しい場合は <see langword="true"/>、それ以外は <see langword="false"/>。</returns>
    public static bool operator ==(IntegrationResult left, IntegrationResult right) => left.Equals(right);

    /// <summary>
    /// Determines whether two results are not equal.
    /// <para>2 つの結果が等しくないかどうかを判定します。</para>
    /// </summary>
    /// <param name="left">The first result to compare. / 比較する 1 つ目の結果。</param>
    /// <param name="right">The second result to compare. / 比較する 2 つ目の結果。</param>
    /// <returns><see langword="true"/> if any property differs; otherwise, <see langword="false"/>. / いずれかのプロパティが異なる場合は <see langword="true"/>、それ以外は <see langword="false"/>。</returns>
    public static bool operator !=(IntegrationResult left, IntegrationResult right) => !left.Equals(right);

    /// <summary>
    /// Determines whether this result is equal to another result by comparing all properties (treating <see cref="double.NaN"/> values as equal).
    /// <para>すべてのプロパティを比較して別の結果と等しいかどうかを判定します（<see cref="double.NaN"/> 同士も等しいと判定します）。</para>
    /// </summary>
    /// <param name="other">The result to compare with this instance. / このインスタンスと比較する結果。</param>
    /// <returns><see langword="true"/> if all properties are equal; otherwise, <see langword="false"/>. / すべてのプロパティが等しい場合は <see langword="true"/>、それ以外は <see langword="false"/>。</returns>
    public bool Equals(IntegrationResult other) =>
        Value.Equals(other.Value) && ErrorEstimate.Equals(other.ErrorEstimate) && Evaluations == other.Evaluations && Termination == other.Termination;

    /// <summary>
    /// Determines whether this result is equal to the specified object.
    /// <para>指定したオブジェクトと等しいかどうかを判定します。</para>
    /// </summary>
    /// <param name="obj">The object to compare with this instance. / このインスタンスと比較するオブジェクト。</param>
    /// <returns><see langword="true"/> if <paramref name="obj"/> is an <see cref="IntegrationResult"/> equal to this instance; otherwise, <see langword="false"/>. / <paramref name="obj"/> がこのインスタンスと等しい <see cref="IntegrationResult"/> の場合は <see langword="true"/>、それ以外は <see langword="false"/>。</returns>
    public override bool Equals([NotNullWhen(true)] object? obj) => obj is IntegrationResult other && Equals(other);

    /// <summary>
    /// Returns the hash code for this result.
    /// <para>結果のハッシュコードを返します。</para>
    /// </summary>
    /// <returns>A 32-bit signed integer hash code. / 32 ビット符号付き整数のハッシュコード。</returns>
    public override int GetHashCode() => HashCode.Combine(Value, ErrorEstimate, Evaluations, Termination);

    /// <summary>
    /// Returns a string containing the integral value, error estimate, evaluation count, and termination reason.
    /// <para>積分値、誤差の見積もり、評価回数、および終了理由を含む文字列を返します。</para>
    /// </summary>
    /// <returns>A string describing this result. / 結果を表す文字列。</returns>
    public override string ToString() => string.Create(CultureInfo.InvariantCulture,
        $"IntegrationResult {{ Value = {Value}, ErrorEstimate = {ErrorEstimate}, Evaluations = {Evaluations}, Termination = {Termination} }}");
}
