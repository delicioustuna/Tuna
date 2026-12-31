namespace Tuna.LinearAlgebra;

// 列を半分ずつに分け、左半分を再帰的に分解してから、右半分に行の交換・三角方程式（TriangularKernels）・
// 行列積による更新を行い、右下を再帰的に分解する。更新の大部分が行列積になる。
// ピボットは各列で絶対値が最大の要素（同じ値なら上の行）。分け方は形状だけで決まるので、結果はスレッド数によらない。
// LAPACK dgetrf2 と同じ再帰的な列の分割
// 部分ピボット付き LU 分解 PA = LU の計算本体
internal static class LuKernels
{
    // これ以下の列数は right-looking の非ブロック実装で分解する
    private const int LeafSize = 16;

    // m × n（m ≥ n）の行列を分解し、L（単位下三角、対角は格納しない）と U で上書きする
    // pivots（長さ n）には、第 i 段で行 i と交換した行の番号 pivots[i]（先頭からの添字）を格納する。
    // 戻り値は、正則なら 0、そうでなければ最初に 0 になったピボットの段の番号 + 1（分解は最後まで続ける）。
    internal static int Factor(int m, int n, Span<double> a, int lda, Span<int> pivots)
    {
        if (n <= LeafSize)
        {
            return FactorUnblocked(m, n, a, lda, pivots);
        }

        int n1 = Math.Min(n - 1, (n / 2 + 7) / 8 * 8);
        int n2 = n - n1;
        int info = Factor(m, n1, a, lda, pivots);

        // 右の列に左の列で決めた行の交換を施し、A₁₂ ← L₁₁⁻¹A₁₂、A₂₂ ← A₂₂ - A₂₁A₁₂
        var right = a[(n1 * lda)..];
        SwapRows(right, lda, n2, pivots, 0, n1);
        TriangularKernels.SolveLeft(lower: true, transposeA: false, unitDiagonal: true, n1, n2, a, lda, right, lda);
        Gemm.Multiply(false, false, m - n1, n2, n1, -1.0, a[n1..], lda, right, lda, right[n1..], lda);

        int info2 = Factor(m - n1, n2, right[n1..], lda, pivots[n1..]);
        if (info == 0 && info2 != 0)
        {
            info = info2 + n1;
        }

        for (int i = n1; i < n; i++)
        {
            pivots[i] += n1;
        }

        // 左の列にも右下で決めた行の交換を施す
        SwapRows(a, lda, n1, pivots, n1, n);
        return info;
    }

    // right-looking の非ブロック実装（列ごとにピボットを選び、残りの列を axpy で更新する）
    private static int FactorUnblocked(int m, int n, Span<double> a, int lda, Span<int> pivots)
    {
        int info = 0;
        for (int j = 0; j < n; j++)
        {
            var column = a.Slice(j * lda, m);
            int p = j + Level1Kernels.IndexOfMaxAbs(column[j..]);
            pivots[j] = p;
            double pivot = column[p];
            if (pivot != 0)
            {
                if (p != j)
                {
                    for (int c = 0; c < n; c++)
                    {
                        (a[j + c * lda], a[p + c * lda]) = (a[p + c * lda], a[j + c * lda]);
                    }
                }

                if (Math.Abs(pivot) >= NumericConstants.MinNormal)
                {
                    Level1Kernels.Scale(1.0 / pivot, column[(j + 1)..]);
                }
                else
                {
                    for (int i = j + 1; i < m; i++)
                    {
                        column[i] /= pivot;
                    }
                }
            }
            else if (info == 0)
            {
                info = j + 1;
            }

            for (int c = j + 1; c < n; c++)
            {
                Level1Kernels.Axpy(-a[j + c * lda], column[(j + 1)..], a.Slice(j + 1 + c * lda, m - j - 1));
            }
        }

        return info;
    }

    // 行の交換は列どうしが独立なので、列の範囲に分けて並列に行っても結果は変わらない。
    // 1スレッドあたりの最小の交換の回数（1回は数ns なので約 10µs 分）
    private const double SwapGrain = 4 * 1024;

    // LAPACK dlaswp
    // backward が true なら段を逆の順（end - 1 から start）にたどり、置換の逆を施す。
    // 列 0 ≤ c < columns の行を、段 start ≤ i < end の順に i ↔ pivots[i] と交換する
    internal static unsafe void SwapRows(Span<double> a, int lda, int columns, ReadOnlySpan<int> pivots, int start, int end, bool backward = false)
    {
        int threads = columns > 1 && end > start ? Parallelism.Degree((double)columns * (end - start), SwapGrain) : 1;
        if (threads <= 1)
        {
            SwapColumns(a, lda, 0, columns, pivots, start, end, backward);
            return;
        }

        fixed (double* pa = a)
        fixed (int* pp = pivots)
        {
            var work = new SwapRowsWork(new SharedSpan(pa, a.Length), lda, columns, pp, pivots.Length, start, end, backward, threads);
            Parallelism.For(threads, threads, ref work);
        }
    }

    // 列を threads 個の範囲に分けて行を交換するタスク（クロージャーを作らない値型）
    private readonly unsafe struct SwapRowsWork(
        SharedSpan a, int lda, int columns, int* pivots, int count, int start, int end, bool backward, int threads) : IParallelWork
    {
        public void Invoke(int index)
        {
            int c0 = (int)((long)columns * index / threads);
            int c1 = (int)((long)columns * (index + 1) / threads);
            SwapColumns(a.Span, lda, c0, c1, new ReadOnlySpan<int>(pivots, count), start, end, backward);
        }
    }

    // 列 [c0, c1) について SwapRows を行う
    private static void SwapColumns(Span<double> a, int lda, int c0, int c1, ReadOnlySpan<int> pivots, int start, int end, bool backward)
    {
        for (int c = c0; c < c1; c++)
        {
            var column = a[(c * lda)..];
            if (backward)
            {
                for (int i = end - 1; i >= start; i--)
                {
                    int p = pivots[i];
                    if (p != i)
                    {
                        (column[i], column[p]) = (column[p], column[i]);
                    }
                }

                continue;
            }

            for (int i = start; i < end; i++)
            {
                int p = pivots[i];
                if (p != i)
                {
                    (column[i], column[p]) = (column[p], column[i]);
                }
            }
        }
    }

    // 転置は LAPACK dgetrs の 'T' と同じ順（Uᵀ、Lᵀ の順に解いてから、行の交換を逆の順に施す。Aᵀ = UᵀLᵀP）。
    // transpose が true なら AᵀX = B。
    // 分解済みの n × n の係数で AX = B を解き、B（n × nrhs、列優先）を解で上書きする
    // vector が true なら各列を TRSV（ベクトルの右辺の経路）で、false なら TRSM（行列の右辺の経路）で解く。
    internal static void Solve(
        int n, ReadOnlySpan<double> lu, int ldlu, ReadOnlySpan<int> pivots, int nrhs, Span<double> b, int ldb, bool vector, bool transpose = false)
    {
        if (n == 0 || nrhs == 0)
        {
            return;
        }

        if (transpose)
        {
            SolveTransposed(n, lu, ldlu, pivots, nrhs, b, ldb, vector);
            return;
        }

        SwapRows(b, ldb, nrhs, pivots, 0, n);
        if (vector)
        {
            for (int c = 0; c < nrhs; c++)
            {
                var x = b.Slice(c * ldb, n);
                ParallelLevel2<double>.Trsv(BlasTriangle.Lower, BlasTranspose.None, BlasDiagonal.Unit, n, lu, ldlu, x);
                ParallelLevel2<double>.Trsv(BlasTriangle.Upper, BlasTranspose.None, BlasDiagonal.NonUnit, n, lu, ldlu, x);
            }

            return;
        }

        TriangularKernels.SolveLeft(lower: true, transposeA: false, unitDiagonal: true, n, nrhs, lu, ldlu, b, ldb);
        TriangularKernels.SolveLeft(lower: false, transposeA: false, unitDiagonal: false, n, nrhs, lu, ldlu, b, ldb);
    }

    private static void SolveTransposed(int n, ReadOnlySpan<double> lu, int ldlu, ReadOnlySpan<int> pivots, int nrhs, Span<double> b, int ldb, bool vector)
    {
        if (vector)
        {
            for (int c = 0; c < nrhs; c++)
            {
                var x = b.Slice(c * ldb, n);
                ParallelLevel2<double>.Trsv(BlasTriangle.Upper, BlasTranspose.Transpose, BlasDiagonal.NonUnit, n, lu, ldlu, x);
                ParallelLevel2<double>.Trsv(BlasTriangle.Lower, BlasTranspose.Transpose, BlasDiagonal.Unit, n, lu, ldlu, x);
            }
        }
        else
        {
            // lower は op(A) の三角（Uᵀ は下三角、Lᵀ は上三角）
            TriangularKernels.SolveLeft(lower: true, transposeA: true, unitDiagonal: false, n, nrhs, lu, ldlu, b, ldb);
            TriangularKernels.SolveLeft(lower: false, transposeA: true, unitDiagonal: true, n, nrhs, lu, ldlu, b, ldb);
        }

        SwapRows(b, ldb, nrhs, pivots, 0, n, backward: true);
    }
}
