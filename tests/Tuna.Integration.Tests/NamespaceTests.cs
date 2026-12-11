using Tuna.Integration;

namespace Tuna.Tests.Integration;

/// <summary>数値積分の公開型が Tuna 本体の名前空間 Tuna.Integration にあり、Tuna 本体がほかの Tuna.* アセンブリを参照しないことを確かめる</summary>
public class NamespaceTests
{
    [Fact]
    public void PublicTypesLiveInTheIntegrationNamespaceOfTheCore()
    {
        var assembly = typeof(Quadrature).Assembly;
        Assert.Equal("Tuna", assembly.GetName().Name);
        Type[] types = [typeof(Quadrature), typeof(Cubature), typeof(QuasiMonteCarlo), typeof(QuasiMonteCarloOptions), typeof(IntegrationOptions),
            typeof(IntegrationResult), typeof(IntegrationTermination), typeof(IIntegrand), typeof(IMultivariateIntegrand)];
        Assert.All(types, t => Assert.Equal("Tuna.Integration", t.Namespace));
        // 求積則などの内部の部品（Tuna.Integration.Internal）は公開しない
        Assert.DoesNotContain(assembly.GetExportedTypes(), t => t.Namespace is { } ns && ns.StartsWith("Tuna.Integration.", StringComparison.Ordinal));
    }

    [Fact]
    public void CoreReferencesNoOtherTunaAssembly()
    {
        var references = typeof(Quadrature).Assembly.GetReferencedAssemblies().Select(a => a.Name!).Where(n => n.StartsWith("Tuna", StringComparison.Ordinal));
        Assert.Empty(references);
    }
}
