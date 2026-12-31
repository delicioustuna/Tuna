using System.Numerics;
using System.Runtime.InteropServices;
using Tuna.LinearAlgebra;
using Tuna.RandomSource;
using Tuna.Tests.LinearAlgebra;

namespace Tuna.Tests;

/// <summary>
/// 要素数が int の上限に近い入力（8〜16 GiB）で、長さから求める個数がオーバーフローしないこと。メモリを多く使うので、
/// 環境変数 <c>TUNA_LARGE_MEMORY_TESTS=1</c> のときだけ確かめる（ほかではスキップとして報告する）。
/// <c>TUNA_LARGE_MEMORY_TESTS=1 dotnet test tests/Tuna.Tests/Tuna.Tests.csproj -c Release --filter Category=LargeMemory</c>
/// </summary>
[Trait("Category", "LargeMemory")]
[Collection(nameof(ParallelismCollection))]
public unsafe class LargeMemoryTests
{

    /// <summary>
    /// 約 21.5 億要素の float の縮約は、並列でも1スレッドと同じ値になる（並列の区間の数の計算がオーバーフローすると、2スレッド以上で配列の確保に失敗する）。
    /// 0 で埋めた領域に少数の値を置く（Linux では、書き込まない領域は読んでも物理メモリを使わない）
    /// </summary>
    [LargeMemoryFact]
    public void ReductionsOfLongestFloatVectorWorkInParallel()
    {
        int n = Array.MaxLength;
        float* p = (float*)NativeMemory.AllocZeroed((nuint)n, sizeof(float));
        int saved = TunaSettings.MaxDegreeOfParallelism;
        try
        {
            var data = new Span<float>(p, n);
            data[5] = -2;
            data[123456789] = 1.5f;
            data[n - 1] = 3;
            nint address = (nint)p;
            float[] Reductions()
            {
                var x = new ReadOnlyVectorSpan<float>(new ReadOnlySpan<float>((void*)address, n));
                return [XMath.Max(x), XMath.Min(x), XMath.NormInfinity(x), XMath.Norm(x), XMath.Sum(x), XMath.Dot(x, x)];
            }

            TunaSettings.MaxDegreeOfParallelism = 1;
            var one = Reductions();
            TunaSettings.MaxDegreeOfParallelism = Math.Max(2, Environment.ProcessorCount);
            var many = Reductions();
            Assert.Equal([3f, -2f, 3f], one[..3]);
            Assert.Equal(MathF.Sqrt(15.25f), one[3], 1e-6f);
            Assert.Equal([2.5f, 15.25f], one[4..]);
            Assert.Equal(one, many);
        }
        finally
        {
            TunaSettings.MaxDegreeOfParallelism = saved;
            NativeMemory.Free(p);
        }
    }

    /// <summary>
    /// Philox で ulong・double を 2³⁰ 個より多く生成し、32 ビットワードの総数が int の上限を超えても、
    /// 一括生成と逐次生成で値と状態が一致することを確認する。ブロック境界とワード 3 の両方から開始する。
    /// </summary>
    [LargeMemoryTheory]
    [InlineData(4)]
    [InlineData(3)]
    public void PhiloxBulkFillBeyondIntWordCountMatchesOneAtATime(int wordIndex)
    {
        int n = (1 << 30) + 3;
        var start = new Philox4x32State(1, 2, 7, wordIndex);
        ulong* p = (ulong*)NativeMemory.Alloc((nuint)n, sizeof(ulong));
        try
        {
            var bulk = new Philox4x32Random(start);
            var single = new Philox4x32Random(start);
            var values = new Span<ulong>(p, n);
            bulk.Fill(values);
            for (int i = 0; i < n; i++)
            {
                if (values[i] != single.NextUInt64())
                {
                    Assert.Fail($"ulong の {i} 番目が違う");
                }
            }

            Assert.Equal(single.GetState(), bulk.GetState());

            var doubles = new Span<double>(p, n);
            bulk.Fill(doubles);
            for (int i = 0; i < n; i++)
            {
                if (doubles[i] != single.NextDouble())
                {
                    Assert.Fail($"double の {i} 番目が違う");
                }
            }

            Assert.Equal(single.GetState(), bulk.GetState());
        }
        finally
        {
            NativeMemory.Free(p);
        }
    }

    /// <summary>
    /// 長さが int の上限に近い uint の Philox の一括生成は、1個ずつの繰り返しと値・状態が同じで、領域の外に書き込まない
    /// （AVX2 で4ブロックずつ求める経路の終了条件 <c>g + 16 ≤ 長さ</c> がオーバーフローすると、範囲外に書き込んでしまう）
    /// </summary>
    [LargeMemoryFact]
    public void PhiloxBulkFillOfLongestUInt32SpanMatchesOneAtATime()
    {
        int n = int.MaxValue - 15; // 16 ワード（4 ブロック）の倍数で、末尾の位置に 16 を加えると int の上限を超える
        var start = new Philox4x32State(1, 2, 7, 4);
        uint* p = (uint*)NativeMemory.Alloc((nuint)n + 16, sizeof(uint));
        try
        {
            var guard = new Span<uint>(p + n, 16);
            guard.Fill(0xDEADBEEF);
            var bulk = new Philox4x32Random(start);
            var single = new Philox4x32Random(start);
            var values = new Span<uint>(p, n);
            bulk.Fill(values);
            Assert.Equal(-1, guard.IndexOfAnyExcept(0xDEADBEEF));
            for (int i = 0; i < n; i++)
            {
                if (values[i] != single.NextUInt32())
                {
                    Assert.Fail($"uint の {i} 番目が違う");
                }
            }

            Assert.Equal(single.GetState(), bulk.GetState());
        }
        finally
        {
            NativeMemory.Free(p);
        }
    }

    /// <summary>
    /// 長さが int の上限に近い float の <see cref="Blas.Swap(Span{float}, Span{float})"/> が、最後の区間まで交換を完了することを確認する。
    /// 最後の区間が 1,024 要素に満たない場合に、位置を一律に 1,024 ずつ進めると int の上限を超える。
    /// x と y に同じ領域を渡す（自身との交換は値を変えない）
    /// </summary>
    [LargeMemoryTheory]
    [InlineData(2147482624)]
    [InlineData(2147482625)]
    [InlineData(int.MaxValue)]
    public void SwapOfLongFloatVectorReachesTheEnd(int length)
    {
        float* p = (float*)LargeMemory.AllocateRepeated((nuint)length * sizeof(float), out nuint mapped);
        int saved = TunaSettings.MaxDegreeOfParallelism;
        try
        {
            TunaSettings.MaxDegreeOfParallelism = 1;
            var x = new Span<float>(p, length);
            x[length - 1] = 3;
            Blas.Swap(x, x);
            Assert.Equal(3, x[length - 1]);
        }
        finally
        {
            TunaSettings.MaxDegreeOfParallelism = saved;
            LargeMemory.Release(p, mapped);
        }
    }

    /// <summary><see cref="SwapOfLongFloatVectorReachesTheEnd"/> と同じ境界条件を double で確認する（1 区間は 512 要素）。</summary>
    [LargeMemoryTheory]
    [InlineData(2147483136)]
    [InlineData(2147483137)]
    [InlineData(int.MaxValue)]
    public void SwapOfLongDoubleVectorReachesTheEnd(int length)
    {
        double* p = (double*)LargeMemory.AllocateRepeated((nuint)length * sizeof(double), out nuint mapped);
        int saved = TunaSettings.MaxDegreeOfParallelism;
        try
        {
            TunaSettings.MaxDegreeOfParallelism = 1;
            var x = new Span<double>(p, length);
            x[length - 1] = 3;
            Blas.Swap(x, x);
            Assert.Equal(3, x[length - 1]);
        }
        finally
        {
            TunaSettings.MaxDegreeOfParallelism = saved;
            LargeMemory.Release(p, mapped);
        }
    }

    /// <summary>
    /// 2³⁰ 個以上の連続した Complex を double に換算すると、要素数が int の上限を超える。
    /// Phase・Magnitude の結果を 2³⁰ の前後と末尾で逐次計算と照合する。2³⁰ + 11 個の場合は SIMD の端数処理も含む。
    /// 入力は約 16 GiB、出力は約 8 GiB の仮想領域を使う
    /// </summary>
    [LargeMemoryTheory]
    [InlineData(1 << 30)]
    [InlineData((1 << 30) + 11)]
    public void PhaseAndMagnitudeOfLongComplexVectorReachTheEnd(int length)
    {
        Complex* p = (Complex*)LargeMemory.AllocateRepeated((nuint)length * (nuint)sizeof(Complex), out nuint mappedInput, separateEnd: true);
        double* q = (double*)LargeMemory.AllocateRepeated((nuint)length * sizeof(double), out nuint mappedOutput, separateEnd: true);
        try
        {
            var x = new Span<Complex>(p, length);
            var y = new Span<double>(q, length);
            int[] indices = [.. new[] { (1 << 30) - 2, (1 << 30) - 1, 1 << 30, (1 << 30) + 1, length - 2, length - 1 }.Where(i => i < length).Distinct()];
            Complex[] values = [new(1, 1), new(-1, -0.0), new(3, 4), new(-2, 1e-300), new(1e305, -1e-300), new(-0.0, 5)];
            for (int k = 0; k < indices.Length; k++)
            {
                x[indices[k]] = values[k];
            }

            foreach (bool phase in new[] { true, false })
            {
                foreach (int i in indices)
                {
                    y[i] = double.NaN;
                }

                var input = new ReadOnlyVectorSpan<Complex>(x);
                var output = new VectorSpan<double>(y);
                if (phase)
                {
                    XMath.Phase(input, output);
                    Assert.Equal(Math.PI / 4, y[indices[0]]);
                    Assert.Equal(-Math.PI, y[indices[1]]);
                }
                else
                {
                    XMath.Magnitude(input, output);
                    Assert.Equal(Math.Sqrt(2), y[indices[0]]);
                }

                foreach (int i in indices)
                {
                    var single = new ReadOnlyVectorSpan<Complex>([x[i]]);
                    double expected = phase ? XMath.Phase(single)[0] : XMath.Magnitude(single)[0];
                    Assert.True(BitConverter.DoubleToInt64Bits(expected) == BitConverter.DoubleToInt64Bits(y[i]),
                        $"{(phase ? "Phase" : "Magnitude")}({x[i]}) at {i}: expected {expected:R}, actual {y[i]:R}");
                }
            }
        }
        finally
        {
            LargeMemory.Release(p, mappedInput);
            LargeMemory.Release(q, mappedOutput);
        }
    }

    // 長さが int の上限に近い 0 ベクトルの LogSumExp が ln n になることを検証する（末尾の 1024 要素区切りで走査位置が int 上限を超えないこと）。
    // float は約 8 GiB、double は約 16 GiB の仮想領域を使用する。
    [LargeMemoryTheory]
    [InlineData(2147482624, 1)]
    [InlineData(2147482625, 1)]
    [InlineData(int.MaxValue, 1)]
    [InlineData(2147482624, 4)]
    [InlineData(2147482625, 4)]
    [InlineData(int.MaxValue, 4)]
    public void LogSumExpOfLongZeroFloatVectorIsLogOfLength(int length, int threads) => CheckLogSumExpOfZeros<float>(length, threads);

    /// <summary><see cref="LogSumExpOfLongZeroFloatVectorIsLogOfLength"/> と同じことを double で確かめる</summary>
    [LargeMemoryTheory]
    [InlineData(2147482624, 1)]
    [InlineData(2147482625, 1)]
    [InlineData(int.MaxValue, 1)]
    [InlineData(2147482624, 4)]
    [InlineData(2147482625, 4)]
    [InlineData(int.MaxValue, 4)]
    public void LogSumExpOfLongZeroDoubleVectorIsLogOfLength(int length, int threads) => CheckLogSumExpOfZeros<double>(length, threads);

    private static void CheckLogSumExpOfZeros<T>(int length, int threads) where T : unmanaged, IFloatingPointIeee754<T>
    {
        T* p = (T*)LargeMemory.AllocateRepeated((nuint)length * (nuint)sizeof(T), out nuint mapped);
        int saved = TunaSettings.MaxDegreeOfParallelism;
        try
        {
            TunaSettings.MaxDegreeOfParallelism = threads;
            T actual = XMath.LogSumExp(new ReadOnlyVectorSpan<T>(new ReadOnlySpan<T>(p, length)));
            // 解析的な値は ln n。式の丸めの 1 ulp の差を許す
            T expected = T.Log(T.CreateChecked(length));
            Assert.True(T.IsFinite(actual));
            Assert.InRange(actual, T.BitDecrement(expected), T.BitIncrement(expected));
        }
        finally
        {
            TunaSettings.MaxDegreeOfParallelism = saved;
            LargeMemory.Release(p, mapped);
        }
    }
}
