using System.Numerics;
using Tuna.RandomSource;

namespace Tuna.NeuralNetwork.Tests;

/// <summary>Dropout を定義どおりに 1 要素ずつ計算する基準</summary>
internal static class DropoutReference
{
    /// <summary>
    /// 要素 k は、new Philox4x32Random(seed, streamId) が k 番目に返す 32 ビット値 u について u·2⁻³² &lt; p なら +0、
    /// それ以外は x[k]·s（s は double で求めた 1 / (1 − p) を T に丸めた値）
    /// </summary>
    public static T[] Forward<T>(T[] x, double p, ulong seed, ulong streamId) where T : unmanaged, IFloatingPointIeee754<T>
    {
        bool[] keep = Keep(x.Length, p, seed, streamId);
        T scale = T.CreateTruncating(1 / (1 - p));
        var y = new T[x.Length];
        for (int k = 0; k < x.Length; k++)
        {
            y[k] = keep[k] ? x[k] * scale : T.Zero;
        }

        return y;
    }

    /// <summary>残す要素の勾配にだけ dy·s を加えた値（落とす要素には何も加えない）</summary>
    public static T[] Backward<T>(T[] gradient, T[] dy, double p, ulong seed, ulong streamId) where T : unmanaged, IFloatingPointIeee754<T>
    {
        bool[] keep = Keep(dy.Length, p, seed, streamId);
        T scale = T.CreateTruncating(1 / (1 - p));
        var dx = (T[])gradient.Clone();
        for (int k = 0; k < dy.Length; k++)
        {
            if (keep[k])
            {
                dx[k] += dy[k] * scale;
            }
        }

        return dx;
    }

    /// <summary>シード <see cref="BoundarySeed"/> のストリーム streamId の Position 番目（0 始まり）の語が 0・1・2³² − 1 になる組</summary>
    public static readonly (ulong StreamId, int Position, uint Word)[] BoundaryWords =
        [(1617751607, 1, 0), (878576199, 3, 1), (1870304274, 0, uint.MaxValue)];

    public const ulong BoundarySeed = 77;

    public static uint Word(ulong seed, ulong streamId, int position)
    {
        var words = new uint[position + 1];
        new Philox4x32Random(seed, streamId).Fill(words);
        return words[position];
    }

    public static bool[] Keep(int length, double p, ulong seed, ulong streamId)
    {
        var words = new uint[length];
        new Philox4x32Random(seed, streamId).Fill(words);
        return words.Select(u => !(u * (1.0 / 4294967296.0) < p)).ToArray();
    }
}
