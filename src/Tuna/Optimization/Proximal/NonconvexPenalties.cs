using Tuna.LinearAlgebra;

namespace Tuna.Optimization.Proximal;

/// <summary>
/// Represents the minimax concave penalty (MCP) <c>h(x) = Σ ρ(|xᵢ|)</c> with <c>ρ(z) = λz − z² / (2γ)</c> for <c>z ≤ γλ</c> and <c>γλ² / 2</c> otherwise (Zhang 2010).
/// <para>Minimax Concave Penalty（MCP）<c>h(x) = Σ ρ(|xᵢ|)</c> を表します。<c>z ≤ γλ</c> で <c>ρ(z) = λz − z² / (2γ)</c>、それ以外で <c>γλ² / 2</c> です（Zhang 2010）。</para>
/// </summary>
/// <remarks>
/// <para>The penalty is nonconvex, so <see cref="IsConvex"/> is <see langword="false"/>; minimize composite objectives with <see cref="Gist"/>. Its proximal operator is firm thresholding for <c>t &lt; γ</c> and hard thresholding at <c>λ√(tγ)</c> for <c>t ≥ γ</c>. Thresholds are compared without rounding, and at a hard threshold, where two minimizers tie, it returns 0.</para>
/// <para>非凸罰則のため <see cref="IsConvex"/> は <see langword="false"/> です。複合目的関数の最小化には <see cref="Gist"/> を使用してください。近接写像は <c>t &lt; γ</c> で firm しきい値処理、<c>t ≥ γ</c> でしきい値 <c>λ√(tγ)</c> のハードしきい値処理です。しきい値との比較は丸めずに行い、最小解が 2 つになるハードしきい値上では 0 を返します。</para>
/// </remarks>
public sealed class McpPenalty : IProximalOperator, ISeparableSubdifferential
{
    /// <summary>
    /// Initializes a minimax concave penalty with the specified regularization strength and concavity.
    /// <para>指定した正則化係数と凹性パラメータで MCP を初期化します。</para>
    /// </summary>
    /// <param name="lambda">The regularization strength λ (non-negative and finite). / 正則化係数 λ（0 以上の有限値）。</param>
    /// <param name="gamma">The concavity parameter γ (positive and finite); the penalty approaches the L1 penalty as γ → ∞. / 凹性パラメータ γ（正の有限値）。γ → ∞ で L1 罰則に近づきます。</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="lambda"/> is negative or non-finite, or <paramref name="gamma"/> is not positive or non-finite. / <paramref name="lambda"/> が負または有限値でない場合、あるいは <paramref name="gamma"/> が正の有限値でない場合。</exception>
    public McpPenalty(double lambda, double gamma)
    {
        ProximalChecks.NonNegative(lambda, nameof(lambda));
        ProximalChecks.Positive(gamma, nameof(gamma));
        Lambda = lambda;
        Gamma = gamma;
    }

    /// <summary>
    /// Gets the regularization strength λ.
    /// <para>正則化係数 λ を取得します。</para>
    /// </summary>
    public double Lambda { get; }

    /// <summary>
    /// Gets the concavity parameter γ.
    /// <para>凹性パラメータ γ を取得します。</para>
    /// </summary>
    public double Gamma { get; }

    /// <inheritdoc/>
    public bool IsConvex => false;

    /// <inheritdoc/>
    public void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)
    {
        ProximalChecks.Check(v, step, destination);
        ProximalKernels.Threshold(v, Rule(step), destination);
    }

    /// <inheritdoc/>
    public double Evaluate(ReadOnlyVectorSpan<double> x)
    {
        // 飽和値 γλ²/2 は指数を分けて計算し、γ や λ が極端でも中間値がオーバーフロー・アンダーフローしないようにする。
        // z = γλ では両方の式が一致し（ρ'(γλ) = 0）、丸めた γλ の前後でも値はほとんど変わらないので、z ≥ γλ を飽和側にする
        double lambda = Lambda, gamma = Gamma, edge = gamma * lambda, cap = ThresholdEdges.ScaledProduct(-1, gamma, lambda, lambda), sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            // z(λ − z/(2γ)) は z ≤ γλ で括弧内が λ/2 以上なので桁落ちしない。z が非正規化数のとき 0.5z は丸められるので、z/γ を先に求める
            double z = Math.Abs(x[i]);
            sum += z >= edge ? cap : z * (lambda - 0.5 * (z / gamma));
        }

        return sum;
    }

    double ISeparableSubdifferential.StationarityResidual(ReadOnlySpan<double> x, ReadOnlySpan<double> gradient)
    {
        // ρ'(z) = max(λ − z/γ, 0)
        double lambda = Lambda, gamma = Gamma, residual = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double z = Math.Abs(x[i]);
            residual = Math.Max(residual, Subdifferentials.Symmetric(x[i], gradient[i], lambda, Math.Max(lambda - z / gamma, 0)));
        }

        return residual;
    }

    private ThresholdRule Rule(double t)
    {
        double lambda = Lambda, gamma = Gamma;
        if (t < gamma)
        {
            // (tλ, γλ] で γ(m − tλ)/(γ − t)。t → γ⁻ で傾きが発散するので [0, m] に収める
            var tl = ThresholdEdges.Product(t, lambda);
            return new(ThresholdEdges.FloorOfSum(0, t, lambda), 0, 0, 0, ThresholdEdges.FloorOfSum(0, gamma, lambda), tl.High, tl.Low, gamma / (gamma - t), 0);
        }

        // しきい値 λ√(tγ)
        return ThresholdRule.Hard(ThresholdEdges.FloorSqrt(0, lambda, lambda, t, gamma));
    }
}

/// <summary>
/// Represents the smoothly clipped absolute deviation (SCAD) penalty <c>h(x) = Σ ρ(|xᵢ|)</c> (Fan &amp; Li 2001).
/// <para>SCAD（Smoothly Clipped Absolute Deviation）罰則 <c>h(x) = Σ ρ(|xᵢ|)</c> を表します（Fan &amp; Li 2001）。</para>
/// </summary>
/// <remarks>
/// <para><c>ρ(z) = λz</c> for <c>z ≤ λ</c>, <c>λz − (z − λ)² / (2(a − 1))</c> for <c>λ &lt; z ≤ aλ</c>, and <c>(a + 1)λ² / 2</c> otherwise. The penalty is nonconvex, so <see cref="IsConvex"/> is <see langword="false"/>; minimize composite objectives with <see cref="Gist"/>. Its proximal operator covers every step <c>t &gt; 0</c>: piecewise-linear thresholding for <c>t &lt; a − 1</c>, soft thresholding followed by a jump to the identity at <c>(a + 1 + t)λ / 2</c> for <c>a − 1 ≤ t &lt; a + 1</c>, and hard thresholding at <c>λ√((a + 1)t)</c> for <c>t ≥ a + 1</c>. Thresholds are compared without rounding, and at a jump, where two minimizers tie, it returns the one with the smaller magnitude.</para>
/// <para><c>z ≤ λ</c> で <c>ρ(z) = λz</c>、<c>λ &lt; z ≤ aλ</c> で <c>λz − (z − λ)² / (2(a − 1))</c>、それ以外で <c>(a + 1)λ² / 2</c> です。非凸罰則のため <see cref="IsConvex"/> は <see langword="false"/> です。複合目的関数の最小化には <see cref="Gist"/> を使用してください。近接写像はすべてのステップ幅 <c>t &gt; 0</c> に対応し、<c>t &lt; a − 1</c> で区分線形のしきい値処理、<c>a − 1 ≤ t &lt; a + 1</c> で軟判定しきい値処理と <c>(a + 1 + t)λ / 2</c> での恒等写像への不連続な切り替え、<c>t ≥ a + 1</c> でしきい値 <c>λ√((a + 1)t)</c> のハードしきい値処理になります。しきい値との比較は丸めずに行い、最小解が 2 つになる不連続点では絶対値の小さい方を返します。</para>
/// </remarks>
public sealed class ScadPenalty : IProximalOperator, ISeparableSubdifferential
{
    /// <summary>
    /// Initializes a SCAD penalty with the specified regularization strength and shape parameter.
    /// <para>指定した正則化係数と形状パラメータで SCAD 罰則を初期化します。</para>
    /// </summary>
    /// <param name="lambda">The regularization strength λ (non-negative and finite). / 正則化係数 λ（0 以上の有限値）。</param>
    /// <param name="a">The shape parameter <c>a</c> (finite and greater than 2; Fan and Li recommend 3.7). / 形状パラメータ <c>a</c>（2 より大きい有限値。Fan と Li は 3.7 を推奨しています）。</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="lambda"/> is negative or non-finite, or <paramref name="a"/> is not a finite value greater than 2. / <paramref name="lambda"/> が負または有限値でない場合、あるいは <paramref name="a"/> が 2 より大きい有限値でない場合。</exception>
    public ScadPenalty(double lambda, double a)
    {
        ProximalChecks.NonNegative(lambda, nameof(lambda));
        if (!(a > 2 && double.IsFinite(a)))
        {
            throw new ArgumentOutOfRangeException(nameof(a), "The shape parameter must be finite and greater than 2.");
        }

        Lambda = lambda;
        A = a;
    }

    /// <summary>
    /// Gets the regularization strength λ.
    /// <para>正則化係数 λ を取得します。</para>
    /// </summary>
    public double Lambda { get; }

    /// <summary>
    /// Gets the shape parameter <c>a</c>.
    /// <para>形状パラメータ <c>a</c> を取得します。</para>
    /// </summary>
    public double A { get; }

    /// <inheritdoc/>
    public bool IsConvex => false;

    /// <inheritdoc/>
    public void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)
    {
        ProximalChecks.Check(v, step, destination);
        ProximalKernels.Threshold(v, Rule(step), destination);
    }

    /// <inheritdoc/>
    public double Evaluate(ReadOnlyVectorSpan<double> x)
    {
        // 飽和値 (a + 1)λ²/2 は指数を分けて計算する。z = aλ では両方の式が一致し（ρ'(aλ) = 0）、z ≥ aλ を飽和側にする
        double lambda = Lambda, a = A, edge = a * lambda, cap = ThresholdEdges.ScaledProduct(-1, a + 1, lambda, lambda), am1 = a - 1, sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            // (2aλz − z² − λ²)/(2(a − 1)) は z ≈ aλ で桁落ちするので、λz − (z − λ)²/(2(a − 1)) = z(λ − ((z − λ)/z)·((z − λ)/(a − 1))/2) の形で計算する。
            // (z − λ)/z ≤ 1 と (z − λ)/(a − 1) ≤ λ を先に求めるので、λz、(z − λ)²、2(a − 1) のどれもオーバーフローしない
            double z = Math.Abs(x[i]), excess = z - lambda;
            sum += z >= edge ? cap : z > lambda ? z * (lambda - (excess / z) * (0.5 * (excess / am1))) : lambda * z;
        }

        return sum;
    }

    double ISeparableSubdifferential.StationarityResidual(ReadOnlySpan<double> x, ReadOnlySpan<double> gradient)
    {
        // ρ'(z) = λ (z ≤ λ)、(aλ − z)/(a − 1) = λ − (z − λ)/(a − 1) (λ < z ≤ aλ)、0 (z > aλ)。aλ がオーバーフローしても有限に保つ
        double lambda = Lambda, a = A, residual = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double z = Math.Abs(x[i]);
            double derivative = z <= lambda ? lambda : z <= a * lambda ? lambda - (z - lambda) / (a - 1) : 0;
            residual = Math.Max(residual, Subdifferentials.Symmetric(x[i], gradient[i], lambda, derivative));
        }

        return residual;
    }

    private ThresholdRule Rule(double t)
    {
        // 領域の境界 t = a ∓ 1 は、a ∓ 1 を丸めずに判定する
        double lambda = Lambda, a = A;
        double zero = ThresholdEdges.FloorOfSum(0, t, lambda);
        var tl = ThresholdEdges.Product(t, lambda);
        if (ThresholdEdges.SignOfSum(t, -a, 1) < 0)
        {
            // (tλ, (1 + t)λ] で軟しきい値、((1 + t)λ, aλ] で ((a − 1)m − aλt)/(a − 1 − t) = (a − 1)(m − aλt/(a − 1))/(a − 1 − t)。
            // t → (a − 1)⁻ で傾きが発散するので [λ, m] に収める
            double am1 = a - 1;
            return new(zero, ThresholdEdges.FloorOfSum(0, 1, lambda, t, lambda), tl.High, tl.Low, ThresholdEdges.FloorOfSum(0, a, lambda),
                tl.High * (a / am1), 0, am1 / ThresholdEdges.RoundedSum(a, -1, -t), lambda);
        }

        if (ThresholdEdges.SignOfSum(t, -a, -1) < 0)
        {
            // 不連続点 (a + 1 + t)λ/2
            return ThresholdRule.SoftThenIdentity(zero, ThresholdEdges.FloorOfSum(-1, a, lambda, 1, lambda, t, lambda), tl);
        }

        // しきい値 λ√((a + 1)t)。a + 1 は丸めずに上位と下位の 2 項で渡す
        double high = a + 1, low = 1 - (high - a);
        return ThresholdRule.Hard(ThresholdEdges.FloorSqrt(0, lambda, lambda, t, high, low));
    }
}

/// <summary>
/// Represents the capped L1 penalty <c>h(x) = λ Σ min(|xᵢ|, θ)</c> (Zhang 2010).
/// <para>Capped L1 罰則 <c>h(x) = λ Σ min(|xᵢ|, θ)</c> を表します（Zhang 2010）。</para>
/// </summary>
/// <remarks>
/// <para>The penalty is nonconvex, so <see cref="IsConvex"/> is <see langword="false"/>; minimize composite objectives with <see cref="Gist"/>. Its proximal operator is soft thresholding followed by a jump to the identity at <c>θ + tλ / 2</c> for <c>tλ &lt; 2θ</c>, and hard thresholding at <c>√(2tλθ)</c> for <c>tλ ≥ 2θ</c>. Thresholds are compared without rounding, and at a jump, where two minimizers tie, it returns the one with the smaller magnitude.</para>
/// <para>非凸罰則のため <see cref="IsConvex"/> は <see langword="false"/> です。複合目的関数の最小化には <see cref="Gist"/> を使用してください。近接写像は <c>tλ &lt; 2θ</c> で軟判定しきい値処理と <c>θ + tλ / 2</c> での恒等写像への不連続な切り替え、<c>tλ ≥ 2θ</c> でしきい値 <c>√(2tλθ)</c> のハードしきい値処理です。しきい値との比較は丸めずに行い、最小解が 2 つになる不連続点では絶対値の小さい方を返します。</para>
/// </remarks>
public sealed class CappedL1Penalty : IProximalOperator, ISeparableSubdifferential
{
    /// <summary>
    /// Initializes a capped L1 penalty with the specified regularization strength and cap.
    /// <para>指定した正則化係数と上限で Capped L1 罰則を初期化します。</para>
    /// </summary>
    /// <param name="lambda">The regularization strength λ (non-negative and finite). / 正則化係数 λ（0 以上の有限値）。</param>
    /// <param name="theta">The cap θ beyond which the penalty is constant (positive and finite). / 罰則が一定になる絶対値の上限 θ（正の有限値）。</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="lambda"/> is negative or non-finite, or <paramref name="theta"/> is not positive or non-finite. / <paramref name="lambda"/> が負または有限値でない場合、あるいは <paramref name="theta"/> が正の有限値でない場合。</exception>
    public CappedL1Penalty(double lambda, double theta)
    {
        ProximalChecks.NonNegative(lambda, nameof(lambda));
        ProximalChecks.Positive(theta, nameof(theta));
        Lambda = lambda;
        Theta = theta;
    }

    /// <summary>
    /// Gets the regularization strength λ.
    /// <para>正則化係数 λ を取得します。</para>
    /// </summary>
    public double Lambda { get; }

    /// <summary>
    /// Gets the cap θ.
    /// <para>上限 θ を取得します。</para>
    /// </summary>
    public double Theta { get; }

    /// <inheritdoc/>
    public bool IsConvex => false;

    /// <inheritdoc/>
    public void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)
    {
        ProximalChecks.Check(v, step, destination);
        ProximalKernels.Threshold(v, Rule(step), destination);
    }

    /// <inheritdoc/>
    public double Evaluate(ReadOnlyVectorSpan<double> x)
    {
        // 項ごとに λ を掛け、λ を掛ける前の和のオーバーフロー（λ = 0 なら 0·∞ = NaN）を避ける
        double lambda = Lambda, theta = Theta, sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            sum += lambda * Math.Min(Math.Abs(x[i]), theta);
        }

        return sum;
    }

    double ISeparableSubdifferential.StationarityResidual(ReadOnlySpan<double> x, ReadOnlySpan<double> gradient)
    {
        // ρ'(z) = λ (z < θ)、0 (z > θ)。z = θ の極限劣微分は {0, λ} なので近い方をとる
        double lambda = Lambda, theta = Theta, residual = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double z = Math.Abs(x[i]), g = gradient[i];
            double distance = z < theta ? Subdifferentials.Symmetric(x[i], g, lambda, lambda)
                : z > theta ? Math.Abs(g)
                : Math.Min(Math.Abs(g), Subdifferentials.Symmetric(x[i], g, lambda, lambda));
            residual = Math.Max(residual, distance);
        }

        return residual;
    }

    private ThresholdRule Rule(double t)
    {
        // tλ < 2θ を tλ/2 < θ として丸めずに判定し、tλ や 2θ のオーバーフローでも分岐を誤らないようにする
        double lambda = Lambda, theta = Theta;
        if (ThresholdEdges.SignOfProductMinus(-1, t, lambda, theta) < 0)
        {
            // 不連続点 θ + tλ/2 = (2θ + tλ)/2
            return ThresholdRule.SoftThenIdentity(ThresholdEdges.FloorOfSum(0, t, lambda), ThresholdEdges.FloorOfSum(-1, theta, 2, t, lambda), ThresholdEdges.Product(t, lambda));
        }

        // しきい値 √(2tλθ)
        return ThresholdRule.Hard(ThresholdEdges.FloorSqrt(1, t, lambda, 1, theta));
    }
}
