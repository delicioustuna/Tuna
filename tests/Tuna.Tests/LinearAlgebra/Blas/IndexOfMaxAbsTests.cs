using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Tuna.LinearAlgebra;

namespace Tuna.Tests.LinearAlgebra;

/// <summary>
/// 実数を受け取る <c>Blas.IndexOfMaxAbs</c> は、NaN を含めば最初の NaN の添字を、含まなければ絶対値が最大の最初の添字を返す。
/// 長さは Vector128・Vector256・Vector512 の幅ちょうどと前後、幅の 2・3 倍をまたぐものを含め、
/// SIMD でまとめて読む部分とスカラーの端数のどちらに NaN や最大の要素があっても結果が変わらないことを確かめる。
/// </summary>
[Trait("LinearAlgebra", "Blas")]
public class IndexOfMaxAbsTests
{
    [Fact]
    public void FirstNaNIsReturnedEvenAfterTheLargestMagnitude()
    {
        Assert.Equal(1, Blas.IndexOfMaxAbs(new double[] { 5, double.NaN }));
        Assert.Equal(1, Blas.IndexOfMaxAbs(new float[] { 5, float.NaN }));
        Assert.Equal(1, Blas.IndexOfMaxAbs(new double[] { double.PositiveInfinity, -double.NaN }));
        Assert.Equal(1, Blas.IndexOfMaxAbs(new float[] { float.NegativeInfinity, float.NaN, -float.NaN }));
        Assert.Equal(0, Blas.IndexOfMaxAbs(new double[] { double.NaN }));
        Assert.Equal(0, Blas.IndexOfMaxAbs(new float[] { -0f, 0f }));
        Assert.Equal(-1, Blas.IndexOfMaxAbs(ReadOnlySpan<double>.Empty));
        Assert.Equal(-1, Blas.IndexOfMaxAbs(ReadOnlySpan<float>.Empty));
    }

    [Fact]
    public void DoubleMatchesTheScalarDefinitionAcrossSimdWidths() => CheckAcrossSimdWidths<double>();

    [Fact]
    public void SingleMatchesTheScalarDefinitionAcrossSimdWidths() => CheckAcrossSimdWidths<float>();

    private static void CheckAcrossSimdWidths<T>() where T : unmanaged, IFloatingPointIeee754<T>
    {
        var big = T.CreateChecked(4);
        foreach (int n in Lengths<T>())
        {
            var random = new Random(n);
            var x = Enumerable.Range(0, n).Select(_ => T.CreateChecked(2 * random.NextDouble() - 1)).ToArray();
            Expect(Reference(x), x, $"{typeof(T).Name} n={n} random");

            for (int p = 0; p < n; p++)
            {
                string label = $"{typeof(T).Name} n={n} p={p}";

                var single = (T[])x.Clone();
                single[p] = -big;
                Expect(p, single, $"{label} largest");

                // 絶対値が同じなら先頭を選ぶ
                var tie = (T[])x.Clone();
                tie[p] = big;
                tie[n - 1] = -big;
                Expect(p, tie, $"{label} tie");

                var nan = (T[])x.Clone();
                nan[p] = T.NaN;
                Expect(p, nan, $"{label} NaN");

                // 絶対値が最大の要素（無限大を含む）が NaN より前にあっても NaN の位置を返す
                var after = (T[])nan.Clone();
                if (p > 0)
                {
                    after[0] = T.NegativeInfinity;
                    after[p - 1] = big;
                }

                Expect(p, after, $"{label} NaN after the largest");

                // 後ろに続く NaN（符号付きを含む）があっても最初の NaN を返す
                var several = (T[])after.Clone();
                for (int q = p + 1; q < n; q += 3)
                {
                    several[q] = (q & 1) == 0 ? T.NaN : -T.NaN;
                }

                several[n - 1] = -T.NaN;
                Expect(p, several, $"{label} several NaNs");
            }
        }
    }

    // 1 から Vector512 の幅の 3 倍 + 1 まで（各幅ちょうどと前後、2・3 倍をまたぐ長さ）と、長い入力
    private static IEnumerable<int> Lengths<T>() where T : unmanaged =>
        Enumerable.Range(1, 3 * Vector512<T>.Count + 1).Concat([127, 128, 129, 1023, 1024, 1025]);

    private static void Expect<T>(int expected, T[] x, string label) where T : unmanaged, IFloatingPointIeee754<T>
    {
        Assert.True(Reference(x) == expected, $"{label}: reference {Reference(x)}");
        int actual = Search<T>(x);
        Assert.True(actual == expected, $"{label}: expected {expected}, actual {actual}");
    }

    private static int Search<T>(ReadOnlySpan<T> x) where T : unmanaged =>
        typeof(T) == typeof(double)
            ? Blas.IndexOfMaxAbs(MemoryMarshal.Cast<T, double>(x))
            : Blas.IndexOfMaxAbs(MemoryMarshal.Cast<T, float>(x));

    private static int Reference<T>(T[] x) where T : unmanaged, IFloatingPointIeee754<T>
    {
        int nan = Array.FindIndex(x, T.IsNaN);
        if (nan >= 0)
        {
            return nan;
        }

        int best = -1;
        var max = T.NegativeInfinity;
        for (int i = 0; i < x.Length; i++)
        {
            if (T.Abs(x[i]) > max)
            {
                max = T.Abs(x[i]);
                best = i;
            }
        }

        return best;
    }
}
