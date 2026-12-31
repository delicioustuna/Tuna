using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.Tests.Differentiation;

/// <summary>
/// XMath の Exp・Sin・Cos・Tan・Atan のスカラーのオーバーロード。値がベクトル・行列・記録つきのオーバーロードとビット単位で一致すること、
/// 利用側のコードで double・float・int・ScalarNode を渡したときに解決されるメソッドと戻り値の型。
/// </summary>
public class ScalarOverloadTests
{
    public static TheoryData<string> Functions => new() { "Exp", "Sin", "Cos", "Tan", "Atan" };

    private static readonly double[] Inputs =
    [
        0, -0.0, 0.5, -1, 1, 2, -3.75, 10, -100, 700, -745, 1e-300, double.Epsilon, -double.Epsilon, 1e15, -1e300,
        double.MaxValue, double.PositiveInfinity, double.NegativeInfinity, double.NaN, 0.1, Math.PI / 4, 1.0 / 128, 1152921504606846976,
    ];

    private static double Scalar(string name, double x) => name switch
    {
        "Exp" => XMath.Exp(x),
        "Sin" => XMath.Sin(x),
        "Cos" => XMath.Cos(x),
        "Tan" => XMath.Tan(x),
        _ => XMath.Atan(x),
    };

    private static float Scalar(string name, float x) => name switch
    {
        "Exp" => XMath.Exp(x),
        "Sin" => XMath.Sin(x),
        "Cos" => XMath.Cos(x),
        "Tan" => XMath.Tan(x),
        _ => XMath.Atan(x),
    };

    private static ScalarNode Scalar(string name, ScalarNode x) => name switch
    {
        "Exp" => XMath.Exp(x),
        "Sin" => XMath.Sin(x),
        "Cos" => XMath.Cos(x),
        "Tan" => XMath.Tan(x),
        _ => XMath.Atan(x),
    };

    private static void SameBits<T>(T expected, T actual, string context) where T : System.Numerics.IFloatingPointIeee754<T>
    {
        if (T.IsNaN(expected))
        {
            Assert.True(T.IsNaN(actual), $"{context}: expected NaN, actual {actual}");
            return;
        }

        Assert.True(expected.Equals(actual) && T.IsNegative(expected) == T.IsNegative(actual), $"{context}: expected {expected:R}, actual {actual:R}");
    }

    [Theory]
    [MemberData(nameof(Functions))]
    public void ScalarValuesMatchVectorMatrixAndTrackedValues(string name)
    {
        var tape = new Tape();
        var vector = new Vector<double>(Inputs);
        var matrix = Matrix<double>.FromColumnMajor(Inputs.Length / 2, 2, Inputs);
        var single = vector.ConvertChecked<float>();
        var trackedVector = ElementwiseOperations.Apply(name, tape.Leaf(vector)).Value;
        var trackedSingle = ElementwiseOperations.Apply(name, tape.Leaf(single)).Value;
        var fromVector = ElementwiseOperations.Expected<double>(name, vector);
        var fromMatrix = ElementwiseOperations.Expected<double>(name, matrix.T).T;
        var fromSingle = ElementwiseOperations.Expected<float>(name, single);
        for (int i = 0; i < Inputs.Length; i++)
        {
            double x = Inputs[i];
            double expected = Scalar(name, x);
            SameBits(expected, fromVector[i], $"{name}({x:R}) vector");
            SameBits(expected, fromMatrix[i % matrix.Rows, i / matrix.Rows], $"{name}({x:R}) transposed matrix");
            SameBits(expected, trackedVector[i], $"{name}({x:R}) VectorNode");
            SameBits(expected, Scalar(name, tape.Leaf(x)).Value, $"{name}({x:R}) tracked ScalarNode");
            SameBits(expected, Scalar(name, (ScalarNode)x).Value, $"{name}({x:R}) constant ScalarNode");

            float expectedSingle = Scalar(name, (float)x);
            SameBits(expectedSingle, fromSingle[i], $"{name}({(float)x:R}f) vector");
            SameBits(expectedSingle, trackedSingle[i], $"{name}({(float)x:R}f) VectorNode");
        }
    }

    private static readonly Lazy<MetadataReference[]> References = new(() =>
        ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!)
            .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
            .Select(path => (MetadataReference)MetadataReference.CreateFromFile(path))
            .ToArray());

    public static TheoryData<string, string, bool, string> Resolutions()
    {
        var data = new TheoryData<string, string, bool, string>();
        foreach (string name in new[] { "Exp", "Sin", "Cos", "Tan", "Atan" })
        {
            foreach (bool differentiation in new[] { false, true })
            {
                // 型が一致する XMath 自身のメソッドが、Tuna.Differentiation の ScalarNode の拡張より優先される。
                data.Add(name, "1.0", differentiation, "double");
                data.Add(name, "1.0f", differentiation, "float");
            }

            // int は INumber の型引数として推論されても制約を満たさないので、Tuna.Differentiation の下では ScalarNode への暗黙の変換が選ばれる。
            data.Add(name, "1", true, "Tuna.Differentiation.ScalarNode");
            data.Add(name, "(ScalarNode)1.0", true, "Tuna.Differentiation.ScalarNode");
            data.Add(name, "tape.Leaf(1.0)", true, "Tuna.Differentiation.ScalarNode");
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Resolutions))]
    public void ScalarCallsResolveToTheDocumentedOverload(string name, string argument, bool differentiation, string returnType)
    {
        var (errors, resolved) = Compile($"XMath.{name}({argument})", differentiation);
        Assert.Empty(errors);
        Assert.NotNull(resolved);
        Assert.Equal(name, resolved.Name);
        Assert.Equal(returnType, resolved.ReturnType.ToDisplayString());
        Assert.Equal(returnType == "Tuna.Differentiation.ScalarNode", resolved.Parameters[0].Type.ToDisplayString() == "Tuna.Differentiation.ScalarNode");
    }

    public static TheoryData<string, string, string> ErrorsWithoutTheDifferentiationNamespace()
    {
        var data = new TheoryData<string, string, string>();
        foreach (string name in new[] { "Exp", "Sin", "Cos", "Tan", "Atan" })
        {
            // ScalarNode の拡張は候補に入らないので、Log・Sqrt など浮動小数点数の制約を持つほかの関数と同じく、型引数の制約を満たさないエラーになる。
            data.Add(name, "1", "CS0315");
            data.Add(name, "(Tuna.Differentiation.ScalarNode)1.0", "CS8377");
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(ErrorsWithoutTheDifferentiationNamespace))]
    public void ArgumentsDoNotCompileWithoutTheDifferentiationNamespace(string name, string argument, string error)
    {
        var (errors, _) = Compile($"XMath.{name}({argument})", differentiation: false);
        Assert.Equal([error], errors);
    }

    private static (string[] Errors, IMethodSymbol? Resolved) Compile(string expression, bool differentiation)
    {
        string source = $$"""
            using Tuna;
            {{(differentiation ? "using Tuna.Differentiation;" : "")}}

            public static class Consumer
            {
                public static object Run({{(differentiation ? "Tape tape" : "object tape")}}) => {{expression}};
            }
            """;
        var tree = CSharpSyntaxTree.ParseText(source);
        var compilation = CSharpCompilation.Create("Consumer", [tree], References.Value,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        string[] errors = [.. compilation.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error).Select(d => d.Id)];
        var invocation = tree.GetRoot().DescendantNodes().OfType<InvocationExpressionSyntax>().First(i => i.Expression.ToString().StartsWith("XMath.", StringComparison.Ordinal));
        var resolved = compilation.GetSemanticModel(tree).GetSymbolInfo(invocation).Symbol as IMethodSymbol;
        return (errors, resolved);
    }
}
