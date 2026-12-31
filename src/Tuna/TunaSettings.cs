using Tuna.LinearAlgebra;

namespace Tuna;

/// <summary>
/// Provides process-wide execution settings shared by all Tuna operations.
/// <para>Tuna の演算全体に共通する、プロセス単位の実行設定を提供します。</para>
/// </summary>
public static class TunaSettings
{
    private static int maxDegreeOfParallelism = CpuTopology.PhysicalCores;

    /// <summary>
    /// Gets or sets the maximum number of threads used by a single operation.
    /// <para>1 回の演算で使用する最大スレッド数を取得または設定します。</para>
    /// </summary>
    /// <value>The maximum degree of parallelism. Defaults to the number of physical CPU cores available to the process (or <see cref="Environment.ProcessorCount"/> if unavailable); set to 1 to force single-threaded execution. / 最大並列度。既定値はプロセスが利用可能な物理コア数（取得できない場合は <see cref="Environment.ProcessorCount"/>）。1 を設定すると常に単一スレッドで実行します。</value>
    /// <remarks>
    /// <para>This limit applies to every operation that Tuna parallelizes internally, including BLAS and matrix decompositions, signal processing such as Fourier and continuous wavelet transforms, and parallel <see cref="XMath"/> operations.</para>
    /// <para>The effective thread count is capped at <see cref="Environment.ProcessorCount"/> observed at process startup. Small inputs run single-threaded regardless of this setting, and concurrent callers that cannot acquire worker threads fall back to single-threaded execution.</para>
    /// <para>この上限は、BLAS と行列分解、フーリエ変換や連続ウェーブレット変換などの信号処理、<see cref="XMath"/> の並列演算を含め、Tuna が内部で並列化するすべての演算に適用されます。</para>
    /// <para>実際に使用されるスレッド数はプロセス起動時の <see cref="Environment.ProcessorCount"/> が上限となります。小さな入力は設定にかかわらず単一スレッドで実行され、複数スレッドから同時に呼び出されてワーカースレッドを確保できない場合も単一スレッドにフォールバックします。</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is less than 1. / 設定値が 1 未満の場合。</exception>
    public static int MaxDegreeOfParallelism
    {
        get => Volatile.Read(ref maxDegreeOfParallelism);
        set
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, 1);
            Volatile.Write(ref maxDegreeOfParallelism, value);
        }
    }
}
