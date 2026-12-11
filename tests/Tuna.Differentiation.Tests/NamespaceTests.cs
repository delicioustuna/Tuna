using Tuna.Differentiation;

namespace Tuna.Tests.Differentiation;

/// <summary>自動微分の公開型が Tuna 本体の名前空間 Tuna.Differentiation にあり、Tuna 本体がほかの Tuna.* アセンブリを参照しないことを確かめる</summary>
public class NamespaceTests
{
    [Fact]
    public void PublicTypesLiveInTheDifferentiationNamespaceOfTheCore()
    {
        var assembly = typeof(Tape).Assembly;
        Assert.Equal("Tuna", assembly.GetName().Name);
        Assert.Same(typeof(XMath).Assembly, assembly);
        Type[] types = [typeof(Tape), typeof(ScalarNode), typeof(VectorNode<>), typeof(MatrixNode<>), typeof(TensorNode<>),
            typeof(ScalarSetNode<>), typeof(VectorSetNode<>), typeof(Parameter<>), typeof(ParameterSet<>), typeof(IDifferentiableOperation<>),
            typeof(CholeskyDecompositionNode), typeof(XMathExtensions), typeof(XMathSpecialExtensions)];
        Assert.All(types, t => Assert.Equal("Tuna.Differentiation", t.Namespace));
        // 自動微分の公開型は Tuna.Differentiation の下位の名前空間に置かない
        Assert.DoesNotContain(assembly.GetExportedTypes(), t => t.Namespace is { } ns && ns.StartsWith("Tuna.Differentiation.", StringComparison.Ordinal));
    }

    [Fact]
    public void CoreReferencesNoOtherTunaAssembly()
    {
        var references = typeof(Tape).Assembly.GetReferencedAssemblies().Select(a => a.Name!).Where(n => n.StartsWith("Tuna", StringComparison.Ordinal));
        Assert.Empty(references);
    }
}
