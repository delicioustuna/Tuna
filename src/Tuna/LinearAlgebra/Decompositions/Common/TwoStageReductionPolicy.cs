namespace Tuna.LinearAlgebra;

// 対称固有値分解と特異値分解で、二段階縮約（密行列 → 帯行列 → 三重・二重対角行列）を使うかどうかの判定。
internal static class TwoStageReductionPolicy
{
    // 二段階縮約は行列積が中心なので大きな行列で速いが、ベクトルを求める場合は帯行列からの逆変換が加わる。
    // そのため既定では、ベクトルを求めない次数 Threshold 以上の行列だけで使う。
    private const int Threshold = 2048;

    // 既定では二段階縮約を使わない条件（小さい行列・ベクトルあり）を検証するための、公開仕様ではない切替。
    // AppContext のデータに "Always" または "Never" を設定したときだけ、既定の判定を上書きする。
    private const string OverrideName = "Tuna.LinearAlgebra.TwoStageReduction";

    internal static bool UseTwoStage(int n, int bandwidth, bool vectors)
    {
        // 帯幅の 2 倍以下の行列は、切替の値によらず一段階縮約で処理する。
        if (n <= 2 * bandwidth)
        {
            return false;
        }

        return AppContext.GetData(OverrideName) switch
        {
            "Always" => true,
            "Never" => false,
            _ => !vectors && n >= Threshold,
        };
    }
}
