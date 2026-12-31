using System.Globalization;

namespace Tuna.Tests.Statistics;

// 参照値と許容誤差は MultivariateReferences.Generated.cs を参照のこと。
// 参照値にはmpmath の出力を用いる。
// 許容誤差は、条件数 κ から 64ε(1 + κ) を基本とする。
public class MultivariateReferenceTests
{
    public static TheoryData<int, string> Cases()
    {
        var data = new TheoryData<int, string>();
        for (int i = 0; i < MultivariateReferences.Cases.Length; i++)
        {
            var c = MultivariateReferences.Cases[i];
            string point = string.Join(", ", c.Point.Select(v => v.ToString("R", CultureInfo.InvariantCulture)));
            data.Add(i, $"{c.Distribution}.{c.Function}([{point}])");
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesReference(int index, string description)
    {
        var c = MultivariateReferences.Cases[index];
        object distribution = MultivariateCatalog.Create(c.Distribution, c.Parameters);
        double actual = c.Function switch
        {
            "LogPdf" => MultivariateCatalog.LogPdf(distribution, c.Point),
            "LogPmf" => MultivariateCatalog.LogPmf(distribution, c.Point),
            _ => throw new ArgumentOutOfRangeException(nameof(index), c.Function, null),
        };
        DistributionAssert.Close(c.Expected, actual, c.Tolerance, description);
    }
}
