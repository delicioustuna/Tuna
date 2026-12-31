using System.Numerics;
using Tuna.Differentiation;

namespace Tuna.Tests.Differentiation;

/// <summary>
/// 要素数が int の上限に近い配列の逆伝播。環境変数 <c>TUNA_LARGE_MEMORY_TESTS=1</c> のときだけ確かめる。
/// <c>TUNA_LARGE_MEMORY_TESTS=1 dotnet test tests/Tuna.Differentiation.Tests -c Release --filter Category=LargeMemory</c>
/// </summary>
[Trait("Category", "LargeMemory")]
public unsafe class LargeArrayTests
{
    /// <summary>64 要素ごとの走査位置が、最後のブロックを処理した後も int の範囲に収まること（2,147,483,584 は 64 の倍数、2,147,483,585 以上は末尾に端数のブロックを含む）</summary>
    [LargeMemoryTheory]
    [InlineData(2147483583)]
    [InlineData(2147483584)]
    [InlineData(2147483585)]
    [InlineData(2147483591)] // Array.MaxLength
    public void SinglePrecisionPowDerivativesReachTheEnd(int length) => CheckPowDerivatives<float>(length);

    /// <summary><see cref="SinglePrecisionPowDerivativesReachTheEnd"/> と同じことを double で確かめる</summary>
    [LargeMemoryTheory]
    [InlineData(2147483584)]
    [InlineData(2147483585)]
    [InlineData(2147483591)]
    public void DoublePrecisionPowDerivativesReachTheEnd(int length) => CheckPowDerivatives<double>(length);

    private static void CheckPowDerivatives<T>(int length) where T : unmanaged, IFloatingPointIeee754<T>
    {
        const int Tail = 70; // 最後の端数と、その直前の 64 要素のブロックにかかる長さ
        T* input = null;
        T* output = null;
        nuint inputMapped = 0, outputMapped = 0, bytes = (nuint)length * (nuint)sizeof(T);
        try
        {
            input = (T*)LargeMemory.AllocateRepeated(bytes, out inputMapped, separateEnd: true);
            output = (T*)LargeMemory.AllocateRepeated(bytes, out outputMapped, separateEnd: true);

            // x、z、dz は同じ領域を使う。末尾を含む区間は独立しているので、非ゼロの値は末尾だけに現れ、ほかの要素は dz が 0 で局所微分も 0 になる。
            var x = new Span<T>(input, length);
            for (int i = 0; i < Tail; i++)
            {
                x[length - Tail + i] = T.CreateChecked(1 + i / 64.0);
            }

            ReadOnlySpan<T> y = [T.CreateChecked(2.5)];
            var actual = new Span<T>(output, length);
            actual[^Tail..].Fill(T.NaN); // 計算されなかった要素を比較で検出する
            ArrayStore<T>.PowDerivatives(x, y, x, x, left: true, right: false, actual, default);

            var tail = x[^Tail..];
            var expected = new T[Tail];
            for (int i = 0; i < Tail; i++)
            {
                ArrayStore<T>.PowDerivatives(tail.Slice(i, 1), y, tail.Slice(i, 1), tail.Slice(i, 1), left: true, right: false, expected.AsSpan(i, 1), default);
                Assert.True(expected[i] > T.Zero);
            }

            Assert.Equal(expected, actual[^Tail..].ToArray());
        }
        finally
        {
            Release(input, inputMapped);
            Release(output, outputMapped);
        }

        static void Release(T* p, nuint mapped)
        {
            if (p != null)
            {
                LargeMemory.Release(p, mapped);
            }
        }
    }
}
