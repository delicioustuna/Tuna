using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Diagnostics;
using Tuna.Generators;
namespace Tuna.Differentiation.Tests;

public class ElementTypeDiagnosticTests
{
    private const string Usings = """
        using System;
        using System.Runtime.InteropServices;
        using Tuna;
        using Tuna.Differentiation;
        using Tuna.LinearAlgebra;
        using Tuna.Optimization.Stochastic;

        """;

    [Fact]
    public void ConcreteElementTypesOtherThanFloatAndDoubleAreReported()
    {
        const string source = Usings + """
            public static class Consumer
            {
                public static void Run(Tape tape, Vector<Half> values, Matrix<Half> matrix, Tensor<Half> tensor)
                {
                    var p = Parameter<Half>.Vector(2);
                    var x = tape.Leaf(values);
                    var m = tape.Constant(matrix);
                    var t = tape.Leaf(tensor);
                    var used = tape.UseVector(p);
                    var set = new ParameterSet<Half>(p);
                    var optimizer = new Adam<Half>(set);
                    var gradient = p.Gradient;
                    var sum = x + used;
                    var product = m * x;
                    var loss = XMath.Sum(XMath.Sin(x));
                    var lifted = Lift(tape, values);
                    Func<Vector<Half>, VectorNode<Half>> leaf = tape.Leaf;
                    var shared = (ScalarSetNode<Half>)Half.One;
                    var native = Parameter<NFloat>.Matrix(1, 1);
                }

                private static VectorNode<T> Lift<T>(Tape tape, Vector<T> values) where T : unmanaged, System.Numerics.IFloatingPointIeee754<T>
                    => tape.Leaf(values);
            }
            """;
        var diagnostics = Analyze(source);
        Assert.Equal(
        [
            "Parameter<Half>.Vector(2)",
            "tape.Leaf(values)",
            "tape.Constant(matrix)",
            "tape.Leaf(tensor)",
            "tape.UseVector(p)",
            "new ParameterSet<Half>(p)",
            "new Adam<Half>(set)",
            "p.Gradient",
            "x + used",
            "m * x",
            "XMath.Sum(XMath.Sin(x))",
            "XMath.Sin(x)",
            "Lift(tape, values)",
            "tape.Leaf",
            "(ScalarSetNode<Half>)Half.One",
            "Parameter<NFloat>.Matrix(1, 1)",
        ], diagnostics.Select(Target));
        Assert.All(diagnostics, d =>
        {
            Assert.Equal("TNG005", d.Id);
            Assert.Equal(DiagnosticSeverity.Warning, d.Severity);
        });

        var first = diagnostics[0].GetMessage(System.Globalization.CultureInfo.InvariantCulture);
        Assert.Equal(
            "Parameter<Half>.Vector(int) uses Parameter<Half>, but automatic differentiation supports only float and double as the element type, not Half. / " +
            "Parameter<Half>.Vector(int) は Parameter<Half> を使っていますが、自動微分の要素型は float と double だけに対応しており、Half には対応していません。",
            first);
        Assert.Contains("TensorNode<Half>", diagnostics[3].GetMessage(System.Globalization.CultureInfo.InvariantCulture));
        Assert.Contains("NFloat", diagnostics[^1].GetMessage(System.Globalization.CultureInfo.InvariantCulture));

        var sumMessage = diagnostics[10].GetMessage(System.Globalization.CultureInfo.InvariantCulture);
        Assert.StartsWith("XMath.Sum<Half>(VectorNode<Half>) uses ", sumMessage, StringComparison.Ordinal);
        Assert.DoesNotContain("extension(", sumMessage, StringComparison.Ordinal);

        var sinMessage = diagnostics[11].GetMessage(System.Globalization.CultureInfo.InvariantCulture);
        Assert.StartsWith("XMath.Sin<Half>(VectorNode<Half>) uses ", sinMessage, StringComparison.Ordinal);
        Assert.DoesNotContain("extension(", sinMessage, StringComparison.Ordinal);
    }

    [Fact]
    public void FloatDoubleTypeParametersAndOrdinaryElementTypesAreNotReported()
    {
        const string source = Usings + """
            public static class Consumer
            {
                public static void Run(Tape tape, Vector<float> singles, Matrix<double> doubles, Vector<Half> halves)
                {
                    var p = Parameter<float>.Vector(2);
                    var x = tape.Leaf(singles) + tape.UseVector(p);
                    var loss = XMath.Sum(XMath.Sin(x)) + XMath.Sum(tape.Constant(doubles));
                    var optimizer = new Adam<double>(new ParameterSet<double>(Parameter<double>.Matrix(1, 1)));
                    Vector<Half> ordinary = XMath.Sin(halves);
                    Type type = typeof(VectorNode<Half>);
                    string name = nameof(VectorNode<Half>);
                    VectorNode<Half> unused = default;
                }

                public static ScalarNode Generic<T>(Tape tape, Vector<T> values) where T : unmanaged, System.Numerics.IFloatingPointIeee754<T>
                {
                    var parameter = Parameter<T>.Vector(values.Length);
                    var x = tape.Leaf(values) + tape.UseVector(parameter);
                    return XMath.Sum(XMath.Square(x));
                }
            }

            public sealed class Model<TElement> where TElement : unmanaged, System.Numerics.IFloatingPointIeee754<TElement>
            {
                private readonly ParameterSet<TElement> parameters = new(Parameter<TElement>.Vector(1));

                public int Length => parameters.Length > 0 ? 1 : 0;
            }
            """;
        Assert.Empty(Analyze(source));
    }

    [Fact]
    public void TypesWithTheSameNamesOutsideTunaAreNotReported()
    {
        // 名前空間と型名が同じでも、Tuna のアセンブリにない型は自動微分の型として扱わない
        const string node = """
            namespace Tuna.Differentiation
            {
                public readonly struct VectorNode<T> where T : unmanaged, System.Numerics.IFloatingPointIeee754<T>
                {
                    public static VectorNode<T> Create() => default;
                }
            }

            public static class Consumer
            {
                public static object Run() => Tuna.Differentiation.VectorNode<System.Half>.Create();
            }
            """;
        const string tape = """
            namespace Tuna.Differentiation
            {
                public sealed class Tape
                {
                }
            }
            """;
        Assert.Empty(Analyze(node + tape, referenceTuna: false));
        Assert.Empty(Analyze(node, referenceTuna: true));
    }

    [Fact]
    public void ReceiversOfExtensionBlocksAreChecked()
    {
        const string source = Usings + """
            public static class NodeExtensions
            {
                extension<T>(VectorNode<T> node) where T : unmanaged, System.Numerics.IFloatingPointIeee754<T>
                {
                    public int Count() => node.Length;
                }
            }

            public static class Consumer
            {
                public static int Run(VectorNode<Half> half, VectorNode<float> single) => half.Count() + single.Count();
            }
            """;
        var diagnostics = Analyze(source);
        Assert.Equal(["half.Count()"], diagnostics.Select(Target));
        var message = diagnostics[0].GetMessage(System.Globalization.CultureInfo.InvariantCulture);
        Assert.StartsWith("VectorNode<Half>.Count() uses ", message, StringComparison.Ordinal);
        Assert.DoesNotContain("extension", message, StringComparison.Ordinal);
    }

    [Fact]
    public void DescriptorPutsEnglishBeforeJapanese()
    {
        var descriptor = Assert.Single(new DifferentiationElementTypeAnalyzer().SupportedDiagnostics);
        Assert.Equal("TNG005", descriptor.Id);
        Assert.Equal(DiagnosticSeverity.Warning, descriptor.DefaultSeverity);
        Assert.True(descriptor.IsEnabledByDefault);
        Assert.Equal(
            "Element type not supported by automatic differentiation / 自動微分が対応していない要素型",
            descriptor.Title.ToString(System.Globalization.CultureInfo.InvariantCulture));
    }

    private static string Target(Diagnostic diagnostic) => diagnostic.Location.SourceTree!.GetText().ToString(diagnostic.Location.SourceSpan);

    private static Diagnostic[] Analyze(string source, bool referenceTuna = true)
    {
        var references = AppDomain.CurrentDomain.GetAssemblies()
            .Where(a => !a.IsDynamic && a.Location.Length > 0 && (referenceTuna || a.GetName().Name != "Tuna"))
            .Select(a => a.Location);
        if (referenceTuna)
        {
            references = references.Append(typeof(Tape).Assembly.Location);
        }

        var compilation = CSharpCompilation.Create("User", [CSharpSyntaxTree.ParseText(source)],
            references.Distinct().Select(path => MetadataReference.CreateFromFile(path)),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        Assert.Empty(compilation.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        ImmutableArray<Diagnostic> diagnostics = compilation
            .WithAnalyzers([new DifferentiationElementTypeAnalyzer()])
            .GetAnalyzerDiagnosticsAsync().GetAwaiter().GetResult();
        return [.. diagnostics.OrderBy(d => d.Location.SourceSpan.Start).ThenBy(d => d.Location.SourceSpan.Length)];
    }
}
