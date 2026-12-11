using Tuna.Differentiation;
using Tuna.Statistics.Distributions;

namespace Tuna.Tests.Statistics;

/// <summary>確率分布の公開型が Tuna 本体の名前空間 Tuna.Statistics.Distributions にあり、Tuna 本体がほかの Tuna.* アセンブリを参照しないことを確かめる</summary>
public class NamespaceTests
{
    [Fact]
    public void PublicTypesLiveInTheDistributionsNamespaceOfTheCore()
    {
        var assembly = typeof(NormalDistribution).Assembly;
        Assert.Equal("Tuna", assembly.GetName().Name);
        Assert.Same(typeof(XMath).Assembly, assembly);
        // 確率分布の自動微分（LogPdf などのノードを受け取るオーバーロード）も同じアセンブリにある
        Assert.Same(typeof(Tape).Assembly, assembly);
        var types = assembly.GetExportedTypes().Where(t => t.Namespace is { } ns && (ns == "Tuna.Statistics" || ns.StartsWith("Tuna.Statistics.", StringComparison.Ordinal))).ToArray();
        Assert.Contains(typeof(NormalDistribution), types);
        Assert.Contains(typeof(MultivariateNormalDistribution), types);
        Assert.Contains(typeof(TruncatedDistribution<>), types);
        Assert.All(types, t => Assert.Equal("Tuna.Statistics.Distributions", t.Namespace));
    }

    [Fact]
    public void CoreReferencesNoOtherTunaAssembly()
    {
        var references = typeof(NormalDistribution).Assembly.GetReferencedAssemblies().Select(a => a.Name!).Where(n => n.StartsWith("Tuna", StringComparison.Ordinal));
        Assert.Empty(references);
    }
}
