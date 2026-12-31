using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Tuna.LinearAlgebra;

// 共有の ArrayPool<T>.Shared は、返却された配列をまずそのスレッドのローカルキャッシュに置き、共有プールはスレッド間で競合する。
// 並列区間のタスク内（入れ子で逐次実行する行列積などを含む）で借りると、どのスレッドがどのタスクを受け持つかが回ごとに変わるため、
// 同じ計算を繰り返しても、呼び出し元スレッドが借りるときにローカルキャッシュにも共有プールにも配列がなく、まれに新規確保が発生していた。
// ここではタスク内で借りる配列を、タスクを実行しているスロット（呼び出し元は 0、ワーカースレッド w は w + 1）ごとのプールから払い出す。
// 各スロットのプールはそのスロットのスレッドだけが区間内で操作し、不足したサイズは区間の終了後に呼び出し元が、それまでに参加したすべてのスロットへ補充する
// （それまでより多くのスロットが参加した区間の終了後も、増えたスロットへ補充する）。
// 補充する個数は 1 つのタスク内で同時に借りた数の最大値であるため、どのスロットがどのタスクを受け持っても不足せず、同じ計算を繰り返すと 2 回目以降はタスク内で新規確保しない。
// ただし区間の終了後に補充する（まだ使っていないスロットのために事前確保する）量は、すべての型・スロットを合わせて WorkArrayPools.FillLimitBytes までとし、
// 小さいバケットから、バケットごとにスロット順で補充する。補充しなかった配列は、そのスロットのタスクが実際に借りるときに共有プールから借りる
// （返却された配列はそのスロットのプールへ格納し、事前確保の上限には算入しない）。
// 事前確保する配列は計算結果の生成自体には必須ではないため、確保に失敗した場合（GC ヒープの上限など）は補充を中止し、事前確保済みの配列を解放して計算結果を返す。
// タスク外では ArrayPool<T>.Shared と同じ。バケットサイズ（16 から 2 倍ずつ 2^30 まで）も揃える。
// 並列区間のタスク内で使う配列プール
internal static class WorkArrayPool<T>
{
    // タスク内で初めて借りたときに生成する（タスク外だけで使う型では生成しない）
    private static readonly Slot[] Slots = Create();

    // タスク内では、そのスロットのプールから払い出す。
    // 長さ minimumLength 以上の配列を借りる（ArrayPool<T>.Rent(int) と同じ）
    internal static T[] Rent(int minimumLength)
    {
        if (!Parallelism.InWork)
        {
            return ArrayPool<T>.Shared.Rent(minimumLength);
        }

        int bucket = WorkArrayPools.SelectBucket(minimumLength);
        if ((uint)bucket >= WorkArrayPools.Buckets)
        {
            return ArrayPool<T>.Shared.Rent(minimumLength);
        }

        return Slots[Parallelism.Slot].Rent(bucket);
    }

    // 借りたときと同じくタスク内かタスク外かで返却先を選ぶため、タスク内で借りたものは同じタスク内で返却する。
    // Rent で借りた配列を返却する（ArrayPool<T>.Return(T[], bool) と同じ）
    internal static void Return(T[] array, bool clearArray = false)
    {
        int bucket = WorkArrayPools.SelectBucket(array.Length);
        if (!Parallelism.InWork || (uint)bucket >= WorkArrayPools.Buckets || array.Length != WorkArrayPools.BucketLength(bucket))
        {
            ArrayPool<T>.Shared.Return(array, clearArray);
            return;
        }

        if (clearArray)
        {
            Array.Clear(array);
        }

        Slots[Parallelism.Slot].Return(bucket, array);
    }

    private static Slot[] Create()
    {
        var slots = new Slot[Parallelism.SlotCount];
        for (int s = 0; s < slots.Length; s++)
        {
            slots[s] = new Slot();
        }

        WorkArrayPools.Register(new Pool(slots));
        return slots;
    }

    // 区間の終了後とトリム時に WorkArrayPools から呼ぶ（どちらも並列区間を占有している）
    // 型ごとのプールをまとめて管理する
    private sealed class Pool(Slot[] slots) : WorkArrayPools.IPool
    {
        // 小さいバケットから、バケットごとにスロット順で補充する（上限に達しても、小さい配列はなるべく多くのスロットに行き渡るように）
        public void TopUp(int threads, ref long budget)
        {
            int count = Math.Min(threads, slots.Length);
            for (int bucket = 0; bucket < WorkArrayPools.Buckets; bucket++)
            {
                int need = 0;
                foreach (var slot in slots)
                {
                    need = Math.Max(need, slot.Need[bucket]);
                }

                for (int s = 0; s < count && need > 0; s++)
                {
                    slots[s].Fill(bucket, need, ref budget);
                }
            }
        }

        public long FilledBytes()
        {
            long bytes = 0;
            foreach (var slot in slots)
            {
                bytes += slot.FilledBytes();
            }

            return bytes;
        }

        // タスクが例外で終了して返却されなかった分はカウントをリセットする
        public void ResetHeld()
        {
            foreach (var slot in slots)
            {
                slot.ResetHeld();
            }
        }

        public void ReleaseFilled()
        {
            foreach (var slot in slots)
            {
                slot.ReleaseFilled();
            }
        }

        // バケットごとに、どのスロットでも使われていなければ全スロットで解放する（一部だけ解放すると次の補充時に再確保してしまうため）
        public void Trim(long now, bool all)
        {
            for (int bucket = 0; bucket < WorkArrayPools.Buckets; bucket++)
            {
                long used = long.MinValue;
                foreach (var slot in slots)
                {
                    used = Math.Max(used, slot.Used(bucket));
                }

                if (all || now - used >= WorkArrayPools.TrimAfterMilliseconds)
                {
                    foreach (var slot in slots)
                    {
                        slot.Release(bucket);
                    }
                }
            }
        }
    }

    // 1 つのスロットのプール（サイズ別バケットごとのスタック）
    private sealed class Slot
    {
        private readonly T[]?[]?[] stacks = new T[]?[]?[WorkArrayPools.Buckets];
        private readonly int[] counts = new int[WorkArrayPools.Buckets];

        // 借り出し中で未返却の個数
        private readonly int[] held = new int[WorkArrayPools.Buckets];

        // 最後に借りた時刻（Environment.TickCount64）
        private readonly long[] used = new long[WorkArrayPools.Buckets];

        // 区間の終了後に事前確保して補充した個数（解放するまで減らさない）
        private readonly int[] filled = new int[WorkArrayPools.Buckets];

        // 1 つのタスク内で同時に借りた個数の最大値（プールが不足したときに更新する）
        internal readonly int[] Need = new int[WorkArrayPools.Buckets];

        // 不足していれば共有プールから借り、返却時にこのスロットのプールへ格納する。
        internal T[] Rent(int bucket)
        {
            used[bucket] = Environment.TickCount64;
            int count = counts[bucket];
            int inUse = ++held[bucket];
            if (count > 0)
            {
                var stack = stacks[bucket]!;
                var array = stack[--count]!;
                stack[count] = null;
                counts[bucket] = count;
                return array;
            }

            if (inUse > Need[bucket])
            {
                Need[bucket] = inUse;
            }

            WorkArrayPools.ReportShortage();
            return ArrayPool<T>.Shared.Rent(WorkArrayPools.BucketLength(bucket));
        }

        // スタックを拡張（確保）するのは、不足が起きた区間内か区間の終了後だけ。
        internal void Return(int bucket, T[] array)
        {
            held[bucket]--;
            Push(bucket, array);
        }

        // 区間の終了後に呼び出し元が呼ぶ。未返却の配列はないため、プール内の個数が保持総数になる。
        // バケット bucket のプール個数を、補充した配列サイズの合計が budget を超えない範囲で need まで補充する
        internal void Fill(int bucket, int need, ref long budget)
        {
            long bytes = (long)WorkArrayPools.BucketLength(bucket) * Unsafe.SizeOf<T>();
            while (counts[bucket] < need && bytes <= budget)
            {
                used[bucket] = Environment.TickCount64;
                Push(bucket, GC.AllocateUninitializedArray<T>(WorkArrayPools.BucketLength(bucket)));
                filled[bucket]++;
                budget -= bytes;
            }
        }

        // タスクが例外で終了して返却されなかった配列はプール内の個数から除く
        // 区間の終了後に補充した配列のうち、プールに残っている分の合計サイズ（バイト）
        internal long FilledBytes()
        {
            long bytes = 0;
            for (int bucket = 0; bucket < filled.Length; bucket++)
            {
                bytes += (long)Math.Min(filled[bucket], counts[bucket]) * WorkArrayPools.BucketLength(bucket);
            }

            return bytes * Unsafe.SizeOf<T>();
        }

        internal void ResetHeld() => Array.Clear(held);

        // バケットごとに、区間の終了後に補充した個数だけプール内の配列を解放する（同一バケット内の配列はすべて同じ長さ）
        internal void ReleaseFilled()
        {
            for (int bucket = 0; bucket < filled.Length; bucket++)
            {
                int count = counts[bucket], release = Math.Min(filled[bucket], count);
                if (release > 0)
                {
                    Array.Clear(stacks[bucket]!, count - release, release);
                    counts[bucket] = count - release;
                }

                filled[bucket] = 0;
            }
        }

        internal long Used(int bucket) => used[bucket];

        // 必要個数の記録もクリアする（解放したバケットを、他バケット不足時に再補充しない。再び不足したら記録し直す）
        // バケット bucket の配列を解放する
        internal void Release(int bucket)
        {
            if (counts[bucket] > 0)
            {
                Array.Clear(stacks[bucket]!, 0, counts[bucket]);
                counts[bucket] = 0;
            }

            filled[bucket] = 0;
            Need[bucket] = 0;
        }

        private void Push(int bucket, T[] array)
        {
            int count = counts[bucket];
            ref var stack = ref stacks[bucket];
            if (stack is null || count == stack.Length)
            {
                Array.Resize(ref stack, Math.Max(4, 2 * count));
            }

            stack[count] = array;
            counts[bucket] = count + 1;
        }
    }
}

// WorkArrayPool<T> の型に依存しない共通部分（不足バケットの補充とトリム）
internal static class WorkArrayPools
{
    // バケット数（16 から 2 倍ずつ 2^30 まで。ArrayPool<T>.Shared と同じ）
    internal const int Buckets = 27;

    // ArrayPool<T>.Shared の目安と同じ。
    // この時間使われなかったバケットの配列は、gen2 GC の後に解放する
    internal const long TrimAfterMilliseconds = 60_000;

    // スロット数（並列度）に依存しない上限とする（1 スロットごとに型別上限を設けると、高並列時に事前確保量が過大になるため）。
    // 事前確保した配列は使わなくなってもトリムされるまで上限に算入されるため、上限が小さすぎると
    // 前に使ったサイズの配列で埋まり、別のサイズの配列を補充できなくなる。
    // 上限を超える分は、タスクが実際に借りるときに共有プールから借りる。
    // 区間の終了後に事前確保して補充する配列サイズの合計上限（すべての型・スロット合計、バイト）
    internal const long FillLimitBytes = 16L << 20;

    private static readonly List<IPool> Pools = [];

    // タスク内でプールが不足した場合は 1
    private static int shortage;

    // タスク内でプールが不足した回数
    private static long shortages;

    // メモリ逼迫により全バケットの配列を解放した回数
    private static long trimsAll;

    // トリムを次の区間の終了後へ遅延した場合は 1（2 はメモリ逼迫による全解放）
    private static int trimRequest;

    // 最後に並列区間を終了した時刻（Environment.TickCount64）
    private static long lastRegion;

    // 不足バケットを補充する対象スロット数（これまでの区間に参加したスレッド数の最大値。区間の終了後に呼び出し元だけが操作する）
    private static int filledThreads;

    // この時刻（Environment.TickCount64）までは事前確保を行わない（確保失敗時刻から TrimAfterMilliseconds 後。区間の終了後に呼び出し元だけが操作する）
    private static long fillSuspendedUntil = long.MinValue;

    // 型ごとのプール
    internal interface IPool
    {
        // スロット [0, threads) に不足バケットの配列を、補充サイズ合計が budget を超えない範囲で補充する（補充した分を budget から差し引く）
        void TopUp(int threads, ref long budget);

        // 区間の終了後に補充した配列のうち、プールに残っている分の合計サイズ（バイト）
        long FilledBytes();

        // 借り出し中で未返却のカウントを 0 にリセットする
        void ResetHeld();

        // 区間の終了後に事前確保して補充した配列を解放する
        void ReleaseFilled();

        // 未使用のバケット（all が true なら全バケット）の配列を解放する
        void Trim(long now, bool all);
    }

    internal static int SelectBucket(int length) => BitOperations.Log2((uint)length - 1 | 15) - 3;

    internal static int BucketLength(int bucket) => 16 << bucket;

    // 同じ計算を繰り返したときにプール不足が発生しないことをテストで計測するためのカウンタ。
    // タスク内でプールが不足した回数
    internal static long Shortages => Interlocked.Read(ref shortages);

    // メモリ逼迫による全解放が起きた前後の呼び出しを、不足カウントのテスト対象から除外するためのカウンタ。
    internal static long TrimsAll => Interlocked.Read(ref trimsAll);

    internal static void ReportShortage()
    {
        Interlocked.Increment(ref shortages);
        Volatile.Write(ref shortage, 1);
    }

    internal static void Register(IPool pool)
    {
        lock (Pools)
        {
            if (Pools.Count == 0)
            {
                _ = new Gen2Callback();
            }

            Pools.Add(pool);
        }
    }

    // Parallelism が区間のタスク完了後、区間を占有したまま呼び出し元スレッドで呼ぶ。
    // 参加スロットが増えた区間の終了後にも補充する（増えたスロットがたまたま該当バケットを借りなかった場合でも、次回に不足しないようにするため）。
    // 事前確保に失敗した場合は TrimAfterMilliseconds の間は事前確保を停止する（確保できない間に区間のたび GC を繰り返さないようにするため）。
    // 区間内で不足したバケットを、これまでに参加したすべてのスロットへ補充する（この区間には threads 個のスロットが参加した）
    internal static void AfterRegion(int threads)
    {
        bool wider = threads > filledThreads;
        if (wider)
        {
            filledThreads = threads;
        }

        long now = Environment.TickCount64;
        if (wider || Volatile.Read(ref shortage) != 0)
        {
            Volatile.Write(ref shortage, 0);
            lock (Pools)
            {
                if (now >= fillSuspendedUntil && !TryTopUp())
                {
                    fillSuspendedUntil = now + TrimAfterMilliseconds;
                }

                foreach (var pool in Pools)
                {
                    pool.ResetHeld();
                }
            }
        }

        int request = Interlocked.Exchange(ref trimRequest, 0);
        if (request != 0)
        {
            TrimAll(now, request == 2);
        }

        Volatile.Write(ref lastRegion, now);
    }

    // 区間のタスクは完了しており、事前確保する配列は計算結果の生成には必須ではない。
    // ヒープ残量不足などで確保できない場合は補充を中止し、事前確保済みの配列を解放して false を返す（呼び出し元は一定時間、事前確保を停止する）。
    private static bool TryTopUp()
    {
        long budget = FillLimitBytes;
        foreach (var pool in Pools)
        {
            budget -= pool.FilledBytes();
        }

        try
        {
            foreach (var pool in Pools)
            {
                pool.TopUp(filledThreads, ref budget);
            }

            return true;
        }
        catch (OutOfMemoryException)
        {
            foreach (var pool in Pools)
            {
                pool.ReleaseFilled();
            }

            return false;
        }
    }

    private static void TrimAll(long now, bool all)
    {
        lock (Pools)
        {
            // 解放前にカウントする（解放後に不足回数を計測するテストが、この増分も確実に観測できるようにするため）
            if (all)
            {
                Interlocked.Increment(ref trimsAll);
            }

            foreach (var pool in Pools)
            {
                pool.Trim(now, all);
            }
        }
    }

    // ArrayPool<T>.Shared と同じく、物理メモリ使用量が逼迫閾値の 90% 以上ならメモリ逼迫とみなす。
    private static bool HighMemoryPressure()
    {
        var info = GC.GetGCMemoryInfo();
        return info.MemoryLoadBytes >= info.HighMemoryLoadThresholdBytes * 0.9;
    }

    // 並列区間の実行中にトリムするとそのスロットのスレッドと競合するため、区間の終了後へ遅延する。
    // 並列区間をしばらく使っていない場合（またはメモリ逼迫時）は、排他取得できればここでトリムする。
    // gen2 GC のたびにファイナライザが呼ばれ、プールをトリムする
    private sealed class Gen2Callback
    {
        ~Gen2Callback()
        {
            long now = Environment.TickCount64;
            bool high = HighMemoryPressure();
            if ((high || now - Volatile.Read(ref lastRegion) >= TrimAfterMilliseconds) && Parallelism.TryBeginExclusive())
            {
                try
                {
                    TrimAll(now, high);
                }
                finally
                {
                    Parallelism.EndExclusive();
                }
            }
            else
            {
                Volatile.Write(ref trimRequest, high ? 2 : 1);
            }

            GC.ReRegisterForFinalize(this);
        }
    }
}
