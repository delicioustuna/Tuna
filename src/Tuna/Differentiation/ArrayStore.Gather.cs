using System.Runtime.InteropServices;

namespace Tuna.Differentiation;

internal sealed partial class ArrayStore<T>
{
    private void GatherBackward(in ArrayRecord record)
    {
        int output = record.Output;
        if (!Touched(output))
        {
            return;
        }

        var x = record.Left;
        ReadOnlySpan<T> gradient = OutputGradient(output);
        ReadOnlySpan<int> indices = MemoryMarshal.Cast<T, int>(Values(record.ScalarInput));
        Span<T> target = BeginGradient(x, out bool overwrite).Slice(Offset(x), x.RowCount);
        if (overwrite)
        {
            target.Clear();
        }

        // Accumulate in index order so repeated indices give the same bits for any degree of parallelism.
        for (int i = 0; i < gradient.Length; i++)
        {
            target[indices[i]] += gradient[i];
        }
    }
}
