using System.Collections.Immutable;
using System.Globalization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Tuna.Differentiation;
using Tuna.Generators;
using Tuna.LinearAlgebra;
using DoubleVector = Tuna.LinearAlgebra.Vector<double>;

namespace Tuna.Tests.LinearAlgebra;

/// <summary>利用者が記述するスカラー関数。属性を付けるだけで、ベクトル・行列向けのオーバーロードと演算子が生成される。</summary>
public static partial class Activations
{
    [ElementwiseOperation(Derivative = nameof(SoftplusDerivative))]
    public static double Softplus(double x) => Math.Log(1 + Math.Exp(x));

    private static double SoftplusDerivative(double x, double result) => 1 / (1 + Math.Exp(-x));

    [ElementwiseOperation]
    public static T Square<T>(T x) where T : unmanaged, System.Numerics.INumberBase<T> => x * x;

    /// <summary>追加の引数（offset）は、生成する演算子のフィールドになる</summary>
    [ElementwiseOperation]
    public static T Shifted<T>(T x, T offset) where T : unmanaged, System.Numerics.INumberBase<T> => x + offset;

    /// <summary>要素ごとに回す引数を Over で選ぶ。それ以外の引数（exponent）は演算子のフィールドになる</summary>
    [ElementwiseOperation(Over = [nameof(x)])]
    public static double Power(double exponent, double x) => Math.Pow(x, exponent);

    /// <summary>2入力（状態なし）。演算子の名前と置き場所を指定する</summary>
    [ElementwiseOperation(Over = [nameof(a), nameof(b)], OperatorName = "Hypotenuse", OperatorContainer = "Operators")]
    public static double Hypot(double a, double b) => Math.Sqrt(a * a + b * b);

    /// <summary>2入力で、追加の引数が入力の間にある（生成するオーバーロードも引数の並びは元のまま）</summary>
    [ElementwiseOperation(Over = [nameof(x), nameof(y)])]
    public static double Affine(double x, double slope, double y) => slope * x + y;

    /// <summary>3入力・型引数・追加の引数</summary>
    [ElementwiseOperation(Over = [nameof(x), nameof(y), nameof(weight)])]
    public static T Blend<T>(T x, T y, T weight, T scale) where T : unmanaged, System.Numerics.INumberBase<T> => scale * (x + (y - x) * weight);

    /// <summary>非公開のメソッドの演算子は、入れ子のクラスに置くと internal になる</summary>
    [ElementwiseOperation(OperatorContainer = "Operators")]
    private static double Twice(double x) => 2 * x;

    [PairwiseOperation]
    public static double SquaredDistance(ReadOnlyVectorSpan<double> x, ReadOnlyVectorSpan<double> y)
    {
        double sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            sum += (x[i] - y[i]) * (x[i] - y[i]);
        }

        return sum;
    }

    [PairwiseOperation]
    public static double Gaussian(ReadOnlyVectorSpan<double> x, ReadOnlyVectorSpan<double> y, double lengthScale) =>
        Math.Exp(-SquaredDistance(x, y) / (2 * lengthScale * lengthScale));
}

/// <summary>利用者向けの属性（[ElementwiseOperation]・[PairwiseOperation]）で生成されるコード</summary>
[Trait("LinearAlgebra", "Generator")]
public class GeneratedOperationsTests
{
    private static double SoftplusOf(double v) => Math.Log(1 + Math.Exp(v));

    [Fact]
    public void ElementwiseOperationLiftsAScalarFunctionToVectorsAndMatrices()
    {
        var x = new DoubleVector([-2, 0, 3]);
        var expected = x.ToArray().Select(SoftplusOf).ToArray();
        Assert.Equal(SoftplusOf(1.5), Activations.Softplus(1.5));            // 元のスカラー関数はそのまま
        Assert.Equal(expected, Activations.Softplus(x).ToArray());           // ベクトル向け（新規割り当て）
        var z = new DoubleVector(3);
        Activations.Softplus(x, z);                                          // destination オーバーロード
        Assert.Equal(expected, z.ToArray());

        var a = Matrix<double>.FromColumnMajor(2, 2, [-1, 0, 1, 2]);
        Assert.Equal(a.AsSpan().ToArray().Select(SoftplusOf).ToArray(), Activations.Softplus(a).AsSpan().ToArray());
        Assert.Equal(new[] { SoftplusOf(-1), SoftplusOf(2) }, Activations.Softplus(a.Diagonal()).ToArray());

        Activations.InPlace.Softplus(x);                                     // インプレース更新
        Assert.Equal(expected, x.ToArray());

        // 生成した演算子は XMath.Map にも渡せる
        Assert.Equal(expected.Select(SoftplusOf).ToArray(), XMath.Map<Activations.SoftplusOperator>(x).ToArray());
    }

    [Fact]
    public void DerivativeGeneratesNodeOverloadsWithTunaAlone()
    {
        // 自動微分は Tuna 本体にあるので、Tuna だけを参照するプロジェクトでも Derivative からノードを受け取るオーバーロードが生成される。
        // スカラーメソッド、ベクトルと行列それぞれの新規割り当てと destination を受け取るオーバーロード、スカラー・ベクトル・行列のノードを受け取るオーバーロード
        var softplus = typeof(Activations).GetMethods().Where(m => m.Name == nameof(Activations.Softplus)).ToArray();
        Assert.Equal(8, softplus.Length);
        Assert.Equal(3, softplus.Count(m => m.ReturnType.Namespace == "Tuna.Differentiation" && m.ReturnType.Assembly == typeof(XMath).Assembly));

        var tape = new Tape();
        var x = tape.Leaf(0.5);
        var y = Activations.Softplus(x);
        tape.Backward(y);
        Assert.Equal(SoftplusOf(0.5), y.Value);
        Assert.Equal(1 / (1 + Math.Exp(-0.5)), tape.GetGradient(x));

        tape.Reset();
        var v = tape.Leaf(new DoubleVector([-1, 2]));
        tape.Backward(XMath.Sum(Activations.Softplus(v)));
        Assert.Equal(new[] { 1 / (1 + Math.Exp(1)), 1 / (1 + Math.Exp(-2)) }, tape.GetGradient(v).ToArray());
    }

    [Fact]
    public void DerivativeNodeOverloadsCompileAgainstTheTunaAssembly()
    {
        // 生成器は、Tuna アセンブリの Tuna.Differentiation.ScalarNode を見つけたときだけ自動微分のオーバーロードを生成する。
        // 利用者のプロジェクトが Tuna だけを参照する構成で、Derivative と PartialDerivatives の両方からスカラー・ベクトル・行列のノードを受け取るオーバーロードが生成されることを固定する
        const string source = """
            using Tuna;
            using Tuna.Differentiation;
            using Tuna.LinearAlgebra;
            public static partial class UserFunctions
            {
                [ElementwiseOperation(Derivative = nameof(SquareDerivative))]
                public static double Square(double x) => x * x;
                private static double SquareDerivative(double x, double result) => 2 * x;

                [ElementwiseOperation(Over = ["x", "y"], PartialDerivatives = [nameof(ProductX), nameof(ProductY)])]
                public static double Product(double x, double y) => x * y;
                private static double ProductX(double x, double y, double result) => y;
                private static double ProductY(double x, double y, double result) => x;
            }
            public static class Consumer
            {
                public static void Run()
                {
                    var tape = new Tape();
                    ScalarNode s = UserFunctions.Square(tape.Leaf(3.0));
                    ScalarNode p = UserFunctions.Product(s, tape.Leaf(2.0));
                    VectorNode<double> v = UserFunctions.Product(tape.Leaf(new Vector<double>(2)), tape.Leaf(new Vector<double>(2)));
                    MatrixNode<double> m = UserFunctions.Square(tape.Leaf(new Matrix<double>(2, 2)));
                    tape.Backward(p);
                }
            }
            """;
        // Tuna.* のアセンブリは Tuna だけを参照する
        var references = AppDomain.CurrentDomain.GetAssemblies()
            .Where(a => !a.IsDynamic && a.Location.Length > 0 && !a.GetName().Name!.StartsWith("Tuna", StringComparison.Ordinal))
            .Select(a => a.Location)
            .Append(typeof(XMath).Assembly.Location)
            .Distinct()
            .Select(location => MetadataReference.CreateFromFile(location));
        var compilation = CSharpCompilation.Create("User", [CSharpSyntaxTree.ParseText(source)], references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        CSharpGeneratorDriver.Create(new OperationsGenerator())
            .RunGeneratorsAndUpdateCompilation(compilation, out var output, out ImmutableArray<Diagnostic> diagnostics);
        Assert.Empty(diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error));
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        Assert.Equal(["Tuna"], output.ReferencedAssemblyNames.Select(a => a.Name).Where(n => n.StartsWith("Tuna", StringComparison.Ordinal)));
        Assert.Equal("Tuna", output.GetTypeByMetadataName("Tuna.Differentiation.ScalarNode")!.ContainingAssembly.Name);
        var functions = output.GetTypeByMetadataName("UserFunctions")!;
        foreach (string name in new[] { "Square", "Product" })
        {
            var methods = functions.GetMembers(name).OfType<IMethodSymbol>();
            foreach (string kind in new[] { "Scalar", "Vector", "Matrix" })
            {
                var method = Assert.Single(methods, m => m.ReturnType.Name == kind + "Node");
                string expected = name == "Square" ? $"a reverse-mode {kind.ToLowerInvariant()} node." : $"reverse-mode {kind.ToLowerInvariant()} nodes.";
                Assert.Contains(expected, method.GetDocumentationCommentXml());
            }
        }
    }

    [Fact]
    public void GenericAndStatefulOperationsInferTheElementType()
    {
        var x = new DoubleVector([1, 2, 3]);
        Assert.Equal(9.0, Activations.Square(3.0));
        Assert.Equal(new double[] { 1, 4, 9 }, Activations.Square(x).ToArray());                       // コンテナ
        var a = Matrix<double>.FromColumnMajor(2, 2, [1, 2, 3, 4]);
        Assert.Equal(new double[] { 1, 16 }, Activations.Square(a.Diagonal()).ToArray());             // 書き込み可能なビュー
        Assert.Equal(new float[] { 4, 9 }, Activations.Square(new float[] { 2, 3 }.ToVector()).ToArray());

        Assert.Equal(new double[] { 1.5, 2.5, 3.5 }, Activations.Shifted(x, 0.5).ToArray());
        Assert.Equal(new double[] { 1.5, 2.5, 3.5 }, XMath.Map(x, new Activations.ShiftedOperator<double>(0.5)).ToArray());
        Activations.InPlace.Shifted(x, -1.0);
        Assert.Equal(new double[] { 0, 1, 2 }, x.ToArray());
    }

    [Fact]
    public void PairwiseOperationBuildsDistanceAndKernelMatrices()
    {
        // 各列が1点
        var x = Matrix<double>.FromColumnMajor(2, 3, [0, 0, 1, 0, 0, 2]);
        var y = Matrix<double>.FromColumnMajor(2, 2, [1, 1, 0, 0]);
        var distances = Activations.SquaredDistance(x, y);
        Assert.Equal(new double[,] { { 2, 0 }, { 1, 1 }, { 2, 4 } }, distances.ToArray());
        Assert.Equal(distances.ToArray(), XMath.Pairwise<Activations.SquaredDistanceOperator>(x, y).ToArray());
        Assert.Equal(2.0, Activations.SquaredDistance(x.Column(0), y.Column(0)));   // 元の関数は2点のまま使える

        var kernel = Activations.Gaussian(x, x, 1.0);
        Assert.Equal(1.0, kernel[2, 2]);
        Assert.Equal(Math.Exp(-0.5), kernel[0, 1]);
        var destination = new Matrix<double>(3, 3);
        Assert.Same(destination, XMath.Pairwise(x, x, new Activations.GaussianOperator(1.0), destination));
        Assert.Equal(kernel.ToArray(), destination.ToArray());
    }

    [Fact]
    public void OverSelectsTheElementwiseArgumentsAndKeepsTheParameterOrder()
    {
        var x = new DoubleVector([1, 2, 3]);
        Assert.Equal(new double[] { 1, 4, 9 }, Activations.Power(2.0, x).ToArray());
        Assert.Equal(new double[] { 1, 8, 27 }, XMath.Map(x, new Activations.PowerOperator(3.0)).ToArray());
        Activations.InPlace.Power(2.0, x);
        Assert.Equal(new double[] { 1, 4, 9 }, x.ToArray());

        var a = new DoubleVector([3, 5, 8]);
        var b = new DoubleVector([4, 12, 15]);
        Assert.Equal(new double[] { 5, 13, 17 }, Activations.Hypot(a, b).ToArray());
        Assert.Equal(new double[] { 5, 13, 17 }, XMath.Zip<Activations.Operators.Hypotenuse>(a, b).ToArray());
        var destination = new DoubleVector(3);
        Activations.Hypot(a, b, destination);
        Assert.Equal(new double[] { 5, 13, 17 }, destination.ToArray());
        var m = Matrix<double>.FromColumnMajor(1, 2, [3, 5]);
        Assert.Equal(new double[,] { { 5, 13 } }, Activations.Hypot(m, Matrix<double>.FromColumnMajor(1, 2, [4, 12])).ToArray());

        Assert.Equal(new double[] { 10, 22, 31 }, Activations.Affine(a, 2.0, b).ToArray());
        Assert.Equal(new double[] { 10, 22, 31 }, XMath.Zip(a, b, new Activations.AffineOperator(2.0)).ToArray());

        var w = new DoubleVector([0, 0.5, 1]);
        Assert.Equal(new double[] { 6, 17, 30 }, Activations.Blend(a, b, w, 2.0).ToArray());                        // コンテナ
        Assert.Equal(new double[] { 6, 17, 30 }, Activations.Blend(a.AsVectorSpan(), b, (ReadOnlyVectorSpan<double>)w, 2.0).ToArray());
        Assert.Equal(new double[] { 6, 17, 30 }, XMath.Zip(a, b, w, new Activations.BlendOperator<double>(2.0)).ToArray());
        Assert.Equal(new float[] { 2 }, Activations.Blend(new float[] { 1 }.ToVector(), new float[] { 3 }.ToVector(), new float[] { 0.5f }.ToVector(), 1f).ToArray());

        Assert.Equal(new double[] { 6, 10, 16 }, XMath.Map<Activations.Operators.TwiceOperator>(a).ToArray());
        Assert.True(typeof(Activations.Operators.TwiceOperator).IsNestedAssembly);
        Assert.True(typeof(Activations.Operators.Hypotenuse).IsNestedPublic);

        // 入力が複数だと書き換える先が決まらないので、InPlace オーバーロードは生成しない
        Assert.DoesNotContain(typeof(Activations.InPlace).GetMethods(), method => method.Name is "Hypot" or "Affine" or "Blend");
    }

    // [InferenceOverloads]・[FixedElementTypeOverloads] は internal なので、これらを使うソースは Tuna が内部を公開しているアセンブリ名でコンパイルする
    private const string FriendAssemblyName = "Tuna.Differentiation.Tests";

    private static (ImmutableArray<Diagnostic> Generator, Compilation Output) RunGenerator(string source, string assemblyName = "User")
    {
        var references = AppDomain.CurrentDomain.GetAssemblies()
            .Where(a => !a.IsDynamic && a.Location.Length > 0)
            .Select(a => a.Location)
            .Append(typeof(ElementwiseOperationAttribute).Assembly.Location)
            .Distinct()
            .Select(location => MetadataReference.CreateFromFile(location));
        var compilation = CSharpCompilation.Create(assemblyName, [CSharpSyntaxTree.ParseText(source)], references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        CSharpGeneratorDriver.Create(new OperationsGenerator())
            .RunGeneratorsAndUpdateCompilation(compilation, out var output, out ImmutableArray<Diagnostic> diagnostics);
        return (diagnostics, output);
    }

    [Fact]
    public void MixedViewsAndContainersCompileAgainstThePublicAssembly()
    {
        const string source = """
            using Tuna;
            using Tuna.LinearAlgebra;
            public static class Consumer
            {
                public static void Run()
                {
                    var a = new Matrix<double>(2, 3);
                    var w = new Vector<double>(2);
                    var destination = new Vector<double>(3);
                    Vector<double> same = XMath.Multiply(a.T, w, destination);
                    Vector<double> sliced = XMath.Multiply(a[.., ..].T, w.AsVectorSpan(), destination);
                    VectorSpan<double> view = XMath.Multiply(a.T, w, destination.AsVectorSpan());
                    ReadOnlyMatrixSpan<double> readOnly = a.T;
                    Vector<double> readOnlyResult = XMath.Multiply(readOnly, w, destination);
                    var matrixOutput = new Matrix<double>(3, 3);
                    Matrix<double> product = XMath.Multiply(a.T, a, matrixOutput);
                    var tensor = new Tensor<double>(2, 3, 2);
                    var tensorOutput = new Tensor<double>(3, 3, 2);
                    Tensor<double> batch = XMath.Multiply(tensor.T, tensor, tensorOutput);
                }
            }
            """;
        var (diagnostics, output) = RunGenerator(source);
        Assert.Empty(diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error));
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
    }

    [Fact]
    public void InferenceOverloadsInExtensionBlocksExtendTheEntry()
    {
        // 拡張（Tuna.SignalProcessing の畳み込みなど）が C# 14 の拡張ブロックで XMath に追加する関数にも、型推論のためのオーバーロードを生成する
        const string source = """
            using Tuna;
            using Tuna.LinearAlgebra;
            public static partial class SignalLike
            {
                extension(XMath)
                {
                    [InferenceOverloads]
                    public static Vector<T> Twice<T>(ReadOnlyVectorSpan<T> x) where T : unmanaged, System.Numerics.INumberBase<T> =>
                        throw new System.NotImplementedException();

                    [InferenceOverloads]
                    public static VectorSpan<T> Twice<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination) where T : unmanaged, System.Numerics.INumberBase<T> =>
                        throw new System.NotImplementedException();
                }
            }
            public static class Consumer
            {
                public static void Run()
                {
                    var x = new Vector<double>(3);
                    var m = new Matrix<double>(2, 3);
                    var destination = new Vector<double>(3);
                    Vector<double> a = XMath.Twice(x);
                    Vector<double> b = XMath.Twice(m.Row(0));
                    Vector<double> c = XMath.Twice(x, destination);
                    Vector<double> d = SignalLike.Twice(x);
                }
            }
            """;
        var (diagnostics, output) = RunGenerator(source, FriendAssemblyName);
        Assert.Empty(diagnostics);
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        var generated = Assert.Single(output.SyntaxTrees, t => Path.GetFileName(t.FilePath).StartsWith("global.SignalLike.Extension_XMath_", StringComparison.Ordinal));
        Assert.EndsWith(".InferenceOverloads.g.cs", generated.FilePath, StringComparison.Ordinal);
        Assert.Contains("extension(global::Tuna.XMath)", generated.ToString());
    }

    [Fact]
    public void ExtensionBlocksWithTheSameReceiverNameGetDistinctFiles()
    {
        // 受け手の型名が同じで、型引数や名前空間だけが違う拡張ブロックも別のファイルに生成する。
        // 同じファイル名だと AddSource が例外をスローし（CS8785）、同じコンパイルのほかのオーバーロードも生成されなくなる
        const string source = """
            using Tuna;
            using Tuna.LinearAlgebra;
            namespace Other { public sealed class Vector<T>; }
            public static partial class CustomExtensions
            {
                extension(Vector<double>)
                {
                    [InferenceOverloads]
                    public static double First(ReadOnlyVectorSpan<double> x) => x[0];
                }
                extension(Vector<float>)
                {
                    [InferenceOverloads]
                    public static float First(ReadOnlyVectorSpan<float> x) => x[0];
                }
                extension(Other.Vector<double>)
                {
                    [InferenceOverloads]
                    public static double Last(ReadOnlyVectorSpan<double> x) => x[x.Length - 1];
                }

                [InferenceOverloads]
                public static T Head<T>(ReadOnlyVectorSpan<T> x) where T : unmanaged, System.Numerics.INumberBase<T> => x[0];
            }
            public static class Consumer
            {
                public static void Run()
                {
                    var d = new Vector<double>(3);
                    var f = new Vector<float>(3);
                    double a = Vector<double>.First(d);
                    float b = Vector<float>.First(f);
                    double c = Other.Vector<double>.Last(d);
                    double e = CustomExtensions.Head(d);
                }
            }
            """;
        var (diagnostics, output) = RunGenerator(source, FriendAssemblyName);
        Assert.Empty(diagnostics);
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        var files = output.SyntaxTrees.Select(t => Path.GetFileName(t.FilePath))
            .Where(name => name.StartsWith("global.CustomExtensions.Extension_Vector_", StringComparison.Ordinal)).ToArray();
        Assert.Equal(3, files.Length);
        Assert.Equal(files.Length, files.Distinct(StringComparer.OrdinalIgnoreCase).Count());
    }

    [Fact]
    public void SameNamedClassesInDifferentNamespacesGetDistinctFiles()
    {
        // 1 つのアセンブリに名前空間だけが違う同名のクラスがあり（Tuna.SignalProcessing.XMathExtensions と Tuna.Differentiation.XMathExtensions など）、
        // 同じ拡張ブロックの宣言で生成器の属性を使っても、生成ファイル名に名前空間が入るので AddSource は衝突しない（CS8785）
        const string source = """
            using Gradients;
            using Signals;
            using Tuna;
            using Tuna.LinearAlgebra;
            namespace Signals
            {
                public static partial class XMathExtensions
                {
                    extension(XMath)
                    {
                        [InferenceOverloads]
                        public static Vector<T> Twice<T>(ReadOnlyVectorSpan<T> x) where T : unmanaged, System.Numerics.INumberBase<T> =>
                            throw new System.NotImplementedException();
                    }

                    [ElementwiseOperation]
                    public static double Half(double x) => x / 2;
                }
            }
            namespace Gradients
            {
                public static partial class XMathExtensions
                {
                    extension(XMath)
                    {
                        [InferenceOverloads]
                        public static Vector<T> Thrice<T>(ReadOnlyVectorSpan<T> x) where T : unmanaged, System.Numerics.INumberBase<T> =>
                            throw new System.NotImplementedException();
                    }

                    [ElementwiseOperation]
                    public static double Third(double x) => x / 3;
                }
            }
            public static class Consumer
            {
                public static void Run()
                {
                    var x = new Vector<double>(3);
                    var m = new Matrix<double>(2, 3);
                    Vector<double> a = XMath.Twice(m.Row(0));
                    Vector<double> b = XMath.Thrice(m.Row(0));
                    Vector<double> c = Signals.XMathExtensions.Half(x);
                    Vector<double> d = Gradients.XMathExtensions.Third(x);
                }
            }
            """;
        var (diagnostics, output) = RunGenerator(source, FriendAssemblyName);
        Assert.Empty(diagnostics);
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        string[] files = [.. output.SyntaxTrees.Select(t => Path.GetFileName(t.FilePath)).Where(name => name.EndsWith(".g.cs", StringComparison.Ordinal))];
        foreach (string ns in new[] { "Signals", "Gradients" })
        {
            Assert.Contains(files, name => name.StartsWith($"{ns}.XMathExtensions.Extension_XMath_", StringComparison.Ordinal)
                && name.EndsWith(".InferenceOverloads.g.cs", StringComparison.Ordinal));
            Assert.Contains($"{ns}.XMathExtensions.ElementwiseOperation.g.cs", files);
        }

        Assert.Equal(files.Length, files.Distinct(StringComparer.OrdinalIgnoreCase).Count());
    }

    [Fact]
    public void InternalAttributesAreRejectedOutsideTuna()
    {
        // 利用者のアセンブリからは内部向けの属性を使えず（CS0122）、オーバーロードも生成されない
        const string source = """
            using Tuna;
            using Tuna.LinearAlgebra;
            public static partial class User
            {
                [InferenceOverloads]
                public static T Head<T>(ReadOnlyVectorSpan<T> x) where T : unmanaged, System.Numerics.INumberBase<T> => x[0];

                [FixedElementTypeOverloads(typeof(double))]
                public static T Tail<T, TState>(ReadOnlyVectorSpan<T> x, TState state) where T : unmanaged, System.Numerics.INumberBase<T> => x[x.Length - 1];
            }
            """;
        var (diagnostics, output) = RunGenerator(source);
        Assert.Empty(diagnostics);
        Assert.Equal(["CS0122", "CS0122"], output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error).Select(d => d.Id));
        Assert.Single(output.SyntaxTrees);

        // 同じソースが、Tuna の内部を参照できるアセンブリでは両方のオーバーロードを生成する
        (diagnostics, output) = RunGenerator(source, FriendAssemblyName);
        Assert.Empty(diagnostics);
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        Assert.Equal(["global.User.FixedElementTypeOverloads.g.cs", "global.User.InferenceOverloads.g.cs"],
            output.SyntaxTrees.Select(t => Path.GetFileName(t.FilePath)).Where(name => name.Length > 0).Order(StringComparer.Ordinal));
    }

    [Fact]
    public void SameNamedAttributesDeclaredOutsideTunaAreIgnored()
    {
        // 利用者が Tuna 名前空間に同じ名前の属性を宣言しても、Tuna アセンブリの属性ではないので生成器は反応しない
        const string source = """
            using Tuna;
            using Tuna.LinearAlgebra;
            namespace Tuna
            {
                internal sealed class InferenceOverloadsAttribute : System.Attribute;
                internal sealed class FixedElementTypeOverloadsAttribute(params System.Type[] types) : System.Attribute
                {
                    public System.Type[] Types { get; } = types;
                }
                internal sealed class PairwiseOperationAttribute : System.Attribute;
            }
            public static class NotPartial
            {
                [InferenceOverloads]
                public static T Head<T>(ReadOnlyVectorSpan<T> x) where T : unmanaged, System.Numerics.INumberBase<T> => x[0];

                [FixedElementTypeOverloads(typeof(double))]
                public static T Tail<T>(ReadOnlyVectorSpan<T> x) where T : unmanaged, System.Numerics.INumberBase<T> => x[x.Length - 1];

                [PairwiseOperation]
                public static double NotPairwise(double x) => x;
            }
            """;
        var (diagnostics, output) = RunGenerator(source);
        Assert.Empty(diagnostics);
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        Assert.Single(output.SyntaxTrees);
    }

    [Fact]
    public void ElementwiseOperationsInExtensionBlocksAreReported()
    {
        // 演算子の構造体を拡張ブロックの中に入れ子にできないので、[ElementwiseOperation] は partial class に直接置く
        const string source = """
            using Tuna;
            public static partial class SignalLike
            {
                extension(XMath)
                {
                    [ElementwiseOperation] public static double F(double x) => x;
                }
            }
            """;
        var (diagnostics, _) = RunGenerator(source);
        var error = Assert.Single(diagnostics, d => d.Id == "TNG001");
        Assert.Contains("拡張ブロック", error.GetMessage());
    }

    [Fact]
    public void InvalidTargetsAreReportedAsDiagnostics()
    {
        const string source = """
            using Tuna;
            public static class NotPartial
            {
                [ElementwiseOperation] public static double F(double x) => x;
            }
            public static partial class WrongShape
            {
                [ElementwiseOperation] public static double G(float x) => x;
            }
            """;
        var references = AppDomain.CurrentDomain.GetAssemblies()
            .Where(a => !a.IsDynamic && a.Location.Length > 0)
            .Select(a => MetadataReference.CreateFromFile(a.Location))
            .Append(MetadataReference.CreateFromFile(typeof(ElementwiseOperationAttribute).Assembly.Location));
        var compilation = CSharpCompilation.Create("User", [CSharpSyntaxTree.ParseText(source)], references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        CSharpGeneratorDriver.Create(new OperationsGenerator())
            .RunGeneratorsAndUpdateCompilation(compilation, out _, out ImmutableArray<Diagnostic> diagnostics);
        Assert.Equal(2, diagnostics.Count(d => d.Id == "TNG001"));
        Assert.Contains(diagnostics, d => d.GetMessage().Contains("NotPartial"));
        Assert.Contains(diagnostics, d => d.GetMessage().Contains("G"));
    }

    [Fact]
    public void InvalidSpecificationsAndDuplicateOperatorNamesAreReported()
    {
        const string source = """
            using Tuna;
            public static partial class Bad
            {
                [ElementwiseOperation(Over = ["y"])] public static double A(double x) => x;
                [ElementwiseOperation(Over = [])] public static double B(double x) => x;
                [ElementwiseOperation(Over = ["x", "x"])] public static double C(double x) => x;
                [ElementwiseOperation(Over = [nameof(n)])] public static double D(int n, double x) => x;
                [ElementwiseOperation(Over = ["a", "b", "c", "d"])] public static double E(double a, double b, double c, double d) => a;
                [ElementwiseOperation(OperatorName = "1x")] public static double F(double x) => x;
                [ElementwiseOperation(OperatorContainer = "InPlace")] public static double G(double x) => x;
                [ElementwiseOperation] public static double H(double x, double destination) => x;
                [ElementwiseOperation(OperatorName = "I")] public static double I(double x) => x;
            }
            public static partial class Overloads
            {
                [ElementwiseOperation] public static double Gamma(double x) => x;
                [ElementwiseOperation] public static float Gamma(float x) => x;
                [ElementwiseOperation(OperatorName = "HalfGammaOperator")] public static System.Half Gamma(System.Half x) => x;
                [ElementwiseOperation(Over = [nameof(x), nameof(t)], OperatorContainer = "Operators")]
                public static double Lerp(double x, double y, double t) => x + (y - x) * t;
                [PairwiseOperation(OperatorName = "Dot", OperatorContainer = "Operators")]
                public static double Inner(Tuna.LinearAlgebra.ReadOnlyVectorSpan<double> x, Tuna.LinearAlgebra.ReadOnlyVectorSpan<double> y) => 0;
            }
            """;
        var (diagnostics, output) = RunGenerator(source);
        static string Target(Diagnostic d) => d.Location.SourceTree!.GetText().ToString(d.Location.SourceSpan);
        Assert.Equal(["A", "B", "C", "D", "E", "F", "G", "H", "I"], diagnostics.Where(d => d.Id == "TNG001").Select(Target).Order());
        var duplicates = diagnostics.Where(d => d.Id == "TNG002").ToArray();
        Assert.Equal(2, duplicates.Length);
        Assert.All(duplicates, d => Assert.Contains("GammaOperator", d.GetMessage()));

        // 重複したものは生成せず、それ以外（名前を変えたもの・Over・入れ子のクラス・Pairwise）の生成コードはコンパイルできる
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        var overloads = output.GetTypeByMetadataName("Overloads")!;
        Assert.NotNull(overloads.GetTypeMembers("HalfGammaOperator").SingleOrDefault());
        Assert.Empty(overloads.GetTypeMembers("GammaOperator"));
        var operators = overloads.GetTypeMembers("Operators").Single();
        Assert.Equal(["Dot", "LerpOperator"], operators.GetTypeMembers().Select(t => t.Name).Order());
        Assert.Contains(overloads.GetMembers("Lerp").OfType<IMethodSymbol>(),
            m => m.Parameters.Select(p => p.Type.Name).SequenceEqual(["ReadOnlyVectorSpan", "Double", "ReadOnlyVectorSpan"]));
    }

    [Fact]
    public void DiagnosticTitlesAndMessagesPutEnglishBeforeJapanese()
    {
        // 生成の条件を満たさない形をすべて並べ、どのメッセージも英語の文の後に日本語の文を併記していることを確かめる
        const string source = """
            using Tuna;
            using Tuna.LinearAlgebra;
            public static partial class InExtension
            {
                extension(XMath)
                {
                    [ElementwiseOperation] public static double X01(double x) => x;
                }
            }
            public static class NotPartial
            {
                [ElementwiseOperation] public static double X02(double x) => x;
            }
            public static partial class Shapes
            {
                [ElementwiseOperation] public static double X03(ref double x) => x;
                [ElementwiseOperation] public static double X04(double x, double destination) => x;
                [ElementwiseOperation(OperatorName = "1x")] public static double X05(double x) => x;
                [ElementwiseOperation(OperatorName = "X06")] public static double X06(double x) => x;
                [ElementwiseOperation(OperatorContainer = "InPlace")] public static double X07(double x) => x;
                [PairwiseOperation] public static double X08(double x, double y) => x;
                [ElementwiseOperation] public static double X09(float x) => x;
                [ElementwiseOperation(Over = [])] public static double X10(double x) => x;
                [ElementwiseOperation(Over = ["y"])] public static double X11(double x) => x;
                [ElementwiseOperation(Over = [nameof(n)])] public static double X12(int n, double x) => x;
                [ElementwiseOperation] public static double Duplicate(double x) => x;
                [ElementwiseOperation] public static float Duplicate(float x) => x;
            }
            """;
        var (diagnostics, _) = RunGenerator(source);
        var invalid = diagnostics.Where(d => d.Id == "TNG001").ToArray();
        Assert.Equal(Enumerable.Range(1, 12).Select(i => $"X{i:D2}"),
            invalid.Select(d => d.Location.SourceTree!.GetText().ToString(d.Location.SourceSpan)).Order());
        var duplicates = diagnostics.Where(d => d.Id == "TNG002").ToArray();
        Assert.Equal(2, duplicates.Length);
        foreach (var diagnostic in invalid.Concat(duplicates))
        {
            AssertEnglishThenJapanese(diagnostic.Descriptor.Title.ToString(CultureInfo.InvariantCulture), sentence: false);
            AssertEnglishThenJapanese(diagnostic.GetMessage(CultureInfo.InvariantCulture), sentence: true);
        }
    }

    private static void AssertEnglishThenJapanese(string text, bool sentence)
    {
        int separator = text.IndexOf(" / ", StringComparison.Ordinal);
        Assert.True(separator > 0, text);
        string english = text[..separator];
        string japanese = text[(separator + 3)..];
        Assert.All(english, c => Assert.InRange(c, ' ', '~'));
        Assert.Contains(japanese, c => c >= '\u3040');
        Assert.DoesNotContain(" / ", japanese, StringComparison.Ordinal);
        if (sentence)
        {
            Assert.EndsWith(".", english, StringComparison.Ordinal);
            Assert.EndsWith("。", japanese, StringComparison.Ordinal);
        }
        else
        {
            Assert.DoesNotContain('.', english);
            Assert.DoesNotContain('。', japanese);
        }
    }

    [Fact]
    public void SeveralAttributesOnOneMethodGenerateEachVersion()
    {
        const string source = """
            using Tuna;
            public static partial class Several
            {
                [ElementwiseOperation(OperatorName = "PowScalar", OperatorContainer = "Operators")]
                [ElementwiseOperation(Over = [nameof(x), nameof(y)], OperatorName = "Pow", OperatorContainer = "Operators")]
                public static double Pow(double x, double y) => System.Math.Pow(x, y);
                [ElementwiseOperation]
                [ElementwiseOperation(Over = [nameof(x), nameof(y)])]
                public static double Same(double x, double y) => x;
            }
            """;
        var (diagnostics, output) = RunGenerator(source);

        // 演算子名を分けなければ、既定の名前 SameOperator が重なる
        var duplicates = diagnostics.Where(d => d.Id == "TNG002").ToArray();
        Assert.Equal(2, duplicates.Length);
        Assert.All(duplicates, d => Assert.Contains("SameOperator", d.GetMessage()));
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        var several = output.GetTypeByMetadataName("Several")!;
        Assert.Equal(["Pow", "PowScalar"], several.GetTypeMembers("Operators").Single().GetTypeMembers().Select(t => t.Name).Order());
        var pow = several.GetMembers("Pow").OfType<IMethodSymbol>().Select(m => string.Join(",", m.Parameters.Select(p => p.Type.Name))).ToArray();
        Assert.Contains("ReadOnlyVectorSpan,Double", pow);
        Assert.Contains("ReadOnlyVectorSpan,ReadOnlyVectorSpan", pow);
    }

    [Fact]
    public void GeneratedXmlEmitsSingleSummaryPerNestedClassAndSkipsNonPublicParents()
    {
        const string source = """
            using Tuna;
            using Tuna.LinearAlgebra;

            public static partial class PublicOps
            {
                [ElementwiseOperation(OperatorContainer = "Operators")]
                public static double Square(double x) => x * x;

                [ElementwiseOperation(OperatorContainer = "Operators")]
                public static double Cube(double x) => x * x * x;

                [PairwiseOperation(OperatorContainer = "Operators")]
                public static double DotPair(ReadOnlyVectorSpan<double> x, ReadOnlyVectorSpan<double> y) => XMath.Dot(x, y);
            }

            internal static partial class InternalOps
            {
                [ElementwiseOperation(OperatorContainer = "Operators")]
                public static double Square(double x) => x * x;
            }
            """;

        var (diagnostics, output) = RunGenerator(source);
        Assert.Empty(diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error));
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));

        using var dll = new MemoryStream();
        using var xml = new MemoryStream();
        var emit = output.Emit(dll, xmlDocumentationStream: xml);
        Assert.True(emit.Success, string.Join('\n', emit.Diagnostics));

        xml.Position = 0;
        var doc = System.Xml.Linq.XDocument.Load(xml);
        var members = doc.Root!.Element("members")!.Elements("member").ToArray();

        // 非公開の親クラス（InternalOps）の生成メンバーには XML コメントを出さない
        Assert.DoesNotContain(members, m => (m.Attribute("name")?.Value ?? "").Contains("InternalOps", StringComparison.Ordinal));

        // InPlace / Operators の summary は各型につき 1 個のみ
        var inPlace = members.Single(m => m.Attribute("name")?.Value == "T:PublicOps.InPlace");
        Assert.Single(inPlace.Elements("summary"));

        var operators = members.Single(m => m.Attribute("name")?.Value == "T:PublicOps.Operators");
        Assert.Single(operators.Elements("summary"));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GeneratedXmlIgnoresGenericSameNameNestedTypesAndPreservesHandwrittenArityZeroDocs(bool includeNonGenericHandwrittenDocs)
    {
        string handwrittenNonGeneric = includeNonGenericHandwrittenDocs
            ? """
                  /// <summary>Handwritten non-generic operators.</summary>
                  public static partial class Operators { }

                  /// <summary>Handwritten non-generic in-place operations.</summary>
                  public static partial class InPlace { }
              """
            : "";

        string source = $$"""
            using Tuna;

            /// <summary>Examples.</summary>
            public static partial class Ops
            {
                /// <summary>Generic operators.</summary>
                public static class Operators<T> { }

                /// <summary>Generic in-place helper.</summary>
                public static class InPlace<T> { }

            {{handwrittenNonGeneric}}

                /// <summary>Squares a value.</summary>
                [ElementwiseOperation(OperatorContainer = "Operators")]
                public static double Square(double x) => x * x;
            }
            """;

        var parseOptions = new CSharpParseOptions(documentationMode: DocumentationMode.Diagnose);
        var references = AppDomain.CurrentDomain.GetAssemblies()
            .Where(a => !a.IsDynamic && a.Location.Length > 0)
            .Select(a => a.Location)
            .Append(typeof(ElementwiseOperationAttribute).Assembly.Location)
            .Distinct()
            .Select(location => MetadataReference.CreateFromFile(location));
        var compilationOptions = new CSharpCompilationOptions(
            OutputKind.DynamicallyLinkedLibrary,
            specificDiagnosticOptions: [new KeyValuePair<string, ReportDiagnostic>("CS1591", ReportDiagnostic.Error)]);
        var compilation = CSharpCompilation.Create("UserDocs", [CSharpSyntaxTree.ParseText(source, parseOptions)], references, compilationOptions);
        CSharpGeneratorDriver.Create([new OperationsGenerator().AsSourceGenerator()], parseOptions: parseOptions)
            .RunGeneratorsAndUpdateCompilation(compilation, out var output, out ImmutableArray<Diagnostic> diagnostics);

        Assert.Empty(diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error));
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));

        using var dll = new MemoryStream();
        using var xml = new MemoryStream();
        var emit = output.Emit(dll, xmlDocumentationStream: xml);
        Assert.True(emit.Success, string.Join('\n', emit.Diagnostics));

        xml.Position = 0;
        var doc = System.Xml.Linq.XDocument.Load(xml);
        var members = doc.Root!.Element("members")!.Elements("member").ToArray();

        var operators = members.Single(m => m.Attribute("name")?.Value == "T:Ops.Operators");
        var opSummary = Assert.Single(operators.Elements("summary"));
        var inPlace = members.Single(m => m.Attribute("name")?.Value == "T:Ops.InPlace");
        var inPlaceSummary = Assert.Single(inPlace.Elements("summary"));

        if (includeNonGenericHandwrittenDocs)
        {
            Assert.Contains("Handwritten non-generic operators.", opSummary.Value);
            Assert.Contains("Handwritten non-generic in-place operations.", inPlaceSummary.Value);
        }
        else
        {
            Assert.Contains("Generated operators", opSummary.Value);
            Assert.Contains("in-place elementwise operations", inPlaceSummary.Value);
        }
    }

    [Fact]
    public void NonUnmanagedElementTypesReportTng001WithoutGeneratedCs8377()
    {
        const string source = """
            using Tuna;

            public struct ManagedStruct
            {
                public string Name;
            }

            public static partial class BadOps
            {
                [ElementwiseOperation]
                public static string Echo(string x) => x;

                [ElementwiseOperation]
                public static ManagedStruct Copy(ManagedStruct x) => x;

                [ElementwiseOperation]
                public static double? NullableDouble(double? x) => x;

                [ElementwiseOperation]
                public static bool BoolOp(bool x) => x;

                [ElementwiseOperation]
                public static T Unconstrained<T>(T x) => x;

                [ElementwiseOperation]
                public static T StructOnly<T>(T x) where T : struct => x;

                [ElementwiseOperation]
                public static T UnmanagedOnly<T>(T x) where T : unmanaged => x;

                [ElementwiseOperation(Over = ["x", "y"])]
                public static T PairUnconstrained<T>(T x, T y) => x;
            }
            """;

        var (diagnostics, output) = RunGenerator(source);
        Assert.Equal(8, diagnostics.Length);
        Assert.All(diagnostics, d =>
        {
            Assert.Equal("TNG001", d.Id);
            Assert.Equal(DiagnosticSeverity.Error, d.Severity);
            string message = d.GetMessage(System.Globalization.CultureInfo.InvariantCulture);
            Assert.Contains("unmanaged", message);
            Assert.Contains("INumberBase", message);
            Assert.Contains(" / ", message);
        });

        // Type-parameter diagnostics must suggest the complete constraint that compiles cleanly.
        var genericDiagnostics = diagnostics.Where(d => d.GetMessage(System.Globalization.CultureInfo.InvariantCulture).Contains("where T :")).ToArray();
        Assert.Equal(4, genericDiagnostics.Length);
        Assert.All(genericDiagnostics, d =>
            Assert.Contains("where T : unmanaged, INumberBase<T>", d.GetMessage(System.Globalization.CultureInfo.InvariantCulture)));

        // No generated code should be emitted for invalid targets, so CS8377 / CS0314 must not flood compilation diagnostics.
        Assert.Empty(output.GetDiagnostics().Where(d => d.Id is "CS8377" or "CS0314"));
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));

        // Following the suggested constraint compiles with zero diagnostics.
        const string fixedSource = """
            using System.Numerics;
            using Tuna;

            public static partial class GoodOps
            {
                [ElementwiseOperation]
                public static T Echo<T>(T x) where T : unmanaged, INumberBase<T> => x;
            }
            """;
        var (fixedDiagnostics, fixedOutput) = RunGenerator(fixedSource);
        Assert.Empty(fixedDiagnostics.Where(d => d.Severity == DiagnosticSeverity.Error));
        Assert.Empty(fixedOutput.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
    }
}
