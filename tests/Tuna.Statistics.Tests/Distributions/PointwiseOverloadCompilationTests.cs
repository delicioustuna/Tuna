using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Tuna.Tests.Statistics;

// 一括評価のオーバーロードを持つ単点のメソッドを、利用側のコードとしてコンパイルしたときの診断を確かめる。
// 型のない default と var で受けるメソッドグループは曖昧になり、型を明示すれば単点のメソッドに解決される。
public class PointwiseOverloadCompilationTests
{
    private static readonly Lazy<MetadataReference[]> References = new(() =>
        ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!)
            .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
            .Select(path => (MetadataReference)MetadataReference.CreateFromFile(path))
            .ToArray());

    [Theory]
    [InlineData("double value = normal.LogPdf(default(double)) + normal.LogCdf(default(double)) + normal.LogSf(default(double));")]
    [InlineData("double value = normal.LogIntervalProbability(default(double), 1) + poisson.LogPmf(default(long));")]
    [InlineData("Func<double, double> logPdf = normal.LogPdf; Func<double, double, double> interval = normal.LogIntervalProbability;")]
    [InlineData("Func<long, double> logPmf = poisson.LogPmf; Func<long, double> logCdf = poisson.LogCdf;")]
    [InlineData("double value = normal.LogPdf(0) + normal.LogPdf(0.5) + poisson.LogPmf(3);")]
    public void ExplicitlyTypedSinglePointCallsCompile(string statement) =>
        Assert.Empty(Errors(statement));

    [Theory]
    [InlineData("double value = normal.LogPdf(default);", "CS0121")]
    [InlineData("double value = normal.LogIntervalProbability(default, default);", "CS0121")]
    [InlineData("double value = poisson.LogPmf(default);", "CS0121")]
    [InlineData("var logPdf = normal.LogPdf;", "CS8917")]
    [InlineData("var logPmf = poisson.LogPmf;", "CS8917")]
    public void UntypedArgumentsAndInferredMethodGroupsAreAmbiguous(string statement, string id) =>
        Assert.Equal([id], Errors(statement).Select(d => d.Id));

    private static Diagnostic[] Errors(string statement)
    {
        string source = $$"""
            using System;
            using Tuna.Statistics.Distributions;

            public static class Consumer
            {
                public static void Run(NormalDistribution normal, PoissonDistribution poisson)
                {
                    {{statement}}
                }
            }
            """;
        var compilation = CSharpCompilation.Create("Consumer", [CSharpSyntaxTree.ParseText(source)], References.Value,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        return [.. compilation.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error)];
    }
}
