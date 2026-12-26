using System.Runtime.InteropServices;

namespace Tuna.Tests;

/// <summary>環境変数 <c>TUNA_LARGE_MEMORY_TESTS=1</c> がないときはスキップとして報告する <see cref="FactAttribute"/></summary>
public sealed class LargeMemoryFactAttribute : FactAttribute
{
    public LargeMemoryFactAttribute() => Skip = LargeMemory.SkipReason;
}

/// <summary>環境変数 <c>TUNA_LARGE_MEMORY_TESTS=1</c> がないときはスキップとして報告する <see cref="TheoryAttribute"/>（データの行ごとではなく、メソッド単位でスキップになる）</summary>
public sealed class LargeMemoryTheoryAttribute : TheoryAttribute
{
    public LargeMemoryTheoryAttribute() => Skip = LargeMemory.SkipReason;
}

/// <summary>要素数が int の上限に近いテストの実行条件と領域の確保（Tuna.Differentiation.Tests からもリンクして使う）</summary>
internal static unsafe class LargeMemory
{
    public static string? SkipReason => Environment.GetEnvironmentVariable("TUNA_LARGE_MEMORY_TESTS") == "1"
        ? null
        : "Set TUNA_LARGE_MEMORY_TESTS=1 to run tests that map 8-32 GiB of virtual memory.";

    /// <summary>
    /// 0 で埋めた書き込み可能な <paramref name="bytes"/> バイトの領域。書き込むと物理メモリを使うので、Linux では 256 MiB の memfd を
    /// 仮想領域に繰り返し写像する（256 MiB ごとに同じ内容が見える）。ほかでは普通に確保する（<paramref name="mapped"/> は 0）。
    /// <paramref name="separateEnd"/> が true なら、末尾を含む最後の 256 MiB だけを独立した領域にし、末尾の値がほかの区間に現れないようにする
    /// </summary>
    public static void* AllocateRepeated(nuint bytes, out nuint mapped, bool separateEnd = false)
    {
        if (!OperatingSystem.IsLinux())
        {
            mapped = 0;
            return NativeMemory.AllocZeroed(bytes);
        }

        const nuint Period = 256 << 20;
        mapped = (bytes + Period - 1) / Period * Period;

        // PROT_NONE、MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE で仮想領域だけを取り、その上を MAP_SHARED | MAP_FIXED で埋める
        nint address = Mmap(0, mapped, 0, 0x4022, -1, 0);
        if (address == -1)
        {
            throw new InvalidOperationException($"mmap failed: {Marshal.GetLastPInvokeError()}");
        }

        int fd;
        fixed (byte* name = "tuna-large-memory\0"u8)
        {
            fd = MemfdCreate(name, 0);
        }

        try
        {
            if (fd < 0)
            {
                throw new InvalidOperationException($"memfd_create failed: {Marshal.GetLastPInvokeError()}");
            }

            if (Ftruncate(fd, (long)Period) != 0)
            {
                throw new InvalidOperationException($"ftruncate failed: {Marshal.GetLastPInvokeError()}");
            }

            for (nuint offset = 0; offset < mapped; offset += Period)
            {
                // PROT_READ | PROT_WRITE。繰り返す区間は MAP_SHARED | MAP_FIXED、独立させる区間は MAP_PRIVATE | MAP_FIXED | MAP_ANONYMOUS
                bool separate = separateEnd && offset + Period == mapped;
                if (Mmap(address + (nint)offset, Period, 3, separate ? 0x32 : 0x11, separate ? -1 : fd, 0) == -1)
                {
                    throw new InvalidOperationException($"mmap failed: {Marshal.GetLastPInvokeError()}");
                }
            }
        }
        catch
        {
            Munmap(address, mapped);
            throw;
        }
        finally
        {
            if (fd >= 0)
            {
                Close(fd);
            }
        }

        return (void*)address;
    }

    public static void Release(void* p, nuint mapped)
    {
        if (mapped == 0)
        {
            NativeMemory.Free(p);
        }
        else
        {
            Munmap((nint)p, mapped);
        }
    }

    [DllImport("libc", EntryPoint = "mmap", SetLastError = true)]
    private static extern nint Mmap(nint address, nuint length, int protection, int flags, int fd, nint offset);

    [DllImport("libc", EntryPoint = "munmap", SetLastError = true)]
    private static extern int Munmap(nint address, nuint length);

    [DllImport("libc", EntryPoint = "memfd_create", SetLastError = true)]
    private static extern int MemfdCreate(byte* name, uint flags);

    [DllImport("libc", EntryPoint = "ftruncate", SetLastError = true)]
    private static extern int Ftruncate(int fd, long length);

    [DllImport("libc", EntryPoint = "close", SetLastError = true)]
    private static extern int Close(int fd);
}
