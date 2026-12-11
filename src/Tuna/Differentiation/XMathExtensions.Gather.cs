using System.Numerics;

namespace Tuna.Differentiation;

public static partial class XMathExtensions
{
    extension(XMath)
    {
        /// <summary>
        /// Gathers the elements of a vector node at the specified indices and records their gradients.
        /// <para>ベクトルノードから指定したインデックスの要素を集め、その勾配を記録します。</para>
        /// </summary>
        /// <typeparam name="T">The floating-point element type (<see langword="float"/> or <see langword="double"/>). / 要素の浮動小数点数型（<see langword="float"/> または <see langword="double"/>）。</typeparam>
        /// <param name="x">The source vector node. / 要素を集める元のベクトルノード。</param>
        /// <param name="indices">The zero-based indices into <paramref name="x"/> in output order. / 出力順に並べた <paramref name="x"/> の 0 始まりのインデックス。</param>
        /// <returns>A vector node whose element <c>i</c> is <c>x[indices[i]]</c>. / 要素 <c>i</c> が <c>x[indices[i]]</c> であるベクトルノード。</returns>
        /// <remarks>
        /// <para>Repeated indices accumulate gradient contributions in index order, as in <c>XMath.Embedding</c>, so the gradient does not depend on the degree of parallelism. The index span can be changed after this method returns. An empty index span returns an empty vector node.</para>
        /// <para>インデックスが重複する場合は、<c>XMath.Embedding</c> と同じく指定順に勾配の寄与を加算するため、勾配は並列度によらずビット単位で一致します。呼び出し後にインデックスのスパンを変更できます。インデックスが空の場合は長さ 0 のベクトルノードを返します。</para>
        /// </remarks>
        /// <exception cref="ArgumentOutOfRangeException">An index is negative or not less than the length of <paramref name="x"/>. / インデックスが負、または <paramref name="x"/> の長さ以上の場合。</exception>
        /// <exception cref="InvalidOperationException"><paramref name="x"/> is uninitialized or stale, or recording requires a reset. / <paramref name="x"/> が未初期化または古い世代の場合、あるいは記録を続けるためにテープのリセットが必要な場合。</exception>
        public static VectorNode<T> Gather<T>(VectorNode<T> x, ReadOnlySpan<int> indices)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            var tape = x.Owner();
            var store = tape.Store<T>();
            bool requiresGradient = store.RequiresGradient(x.View.Slot);
            tape.EnsureCanApply(requiresGradient);
            foreach (int index in indices)
            {
                if ((uint)index >= (uint)x.Length)
                {
                    throw new ArgumentOutOfRangeException(nameof(indices), "A gather index is outside the vector.");
                }
            }

            int slot = store.AddPooled(indices.Length, 1, requiresGradient);
            if (indices.Length != 0)
            {
                XMath.Gather(store.VectorView(x.View), indices, store.WritableVector(slot));
                if (requiresGradient)
                {
                    int saved = store.SaveIndices(indices);
                    tape.AppendArrayRecord<T>(ArrayOperation.Gather, slot, x.View, default, 0, saved);
                }
            }

            return new(tape, ArrayView.Whole(slot, indices.Length, 1));
        }
    }
}
