using CsCheck;
using Tuna.LinearAlgebra;

namespace Tuna.Tests.Properties;

[Trait("Category", "Property")]
public class GatherPropertyTests
{
    [Fact]
    public void GatherComposesAsIndexComposition()
    {
        Gen.Select(Gen.Int[1, 40], Gen.Int[0, 40], Gen.Int[0, 40], Gen.Int[0, 100000]).Sample((length, first, second, seed) =>
        {
            var random = new Random(seed);
            var x = Vector<double>.Generate(length, _ => random.Next(-64, 65) / 8.0);
            int[] a = [.. Enumerable.Range(0, first).Select(_ => random.Next(length))];
            int[] b = first == 0 ? [] : [.. Enumerable.Range(0, second).Select(_ => random.Next(first))];
            int[] composed = [.. b.Select(i => a[i])];

            Assert.Equal(XMath.Gather(x, composed).ToArray(), XMath.Gather(XMath.Gather(x, a), b).ToArray());
            Assert.Equal(x.ToArray(), XMath.Gather(x, [.. Enumerable.Range(0, length)]).ToArray());
        }, iter: 300, seed: "20261129a001");
    }

    [Fact]
    public void GatherByArgSortEqualsSort()
    {
        Gen.Select(Gen.Int[0, 70], Gen.Int[0, 100000]).Sample((length, seed) =>
        {
            var random = new Random(seed);
            double[] special = [double.NaN, -0.0, 0.0, double.NegativeInfinity, double.PositiveInfinity];
            var x = Vector<double>.Generate(length, _ => random.Next(8) == 0 ? special[random.Next(special.Length)] : random.Next(-16, 17) / 4.0);
            var sorted = XMath.Sort(x).ToArray();
            var gathered = XMath.Gather(x, XMath.ArgSort(x)).ToArray();

            Assert.Equal(sorted.Select(BitConverter.DoubleToInt64Bits), gathered.Select(BitConverter.DoubleToInt64Bits));
        }, iter: 300, seed: "20261129a002");
    }
}
