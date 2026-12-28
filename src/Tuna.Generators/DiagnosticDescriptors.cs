using Microsoft.CodeAnalysis;

namespace Tuna.Generators;

// 診断 ID の採番。欠番と予約済みの番号は再利用せず、新しい診断には使用済みの最大の番号の次を割り当てる。
//   TNG001          属性を付けたメソッドの形が生成の条件に合わない（OperationsGenerator）
//   TNG002          生成する演算子の名前が重複している（OperationsGenerator）
//   TNG003・TNG004  開発中の生成機能のために予約済み
//   TNG005          自動微分の型に float・double 以外の要素型を指定している（DifferentiationElementTypeAnalyzer）
// タイトルとメッセージは英語の後に日本語を「 / 」で区切って併記する。
internal static class DiagnosticDescriptors
{
    public static readonly DiagnosticDescriptor InvalidTarget = new(
        "TNG001", "Generation target method has an unsupported shape / 生成対象のメソッドの形が合わない", "{0}",
        "Tuna.Generators", DiagnosticSeverity.Error, isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor DuplicateOperator = new(
        "TNG002", "Generated operator name is duplicated / 生成する演算子の名前が重複している", "{0}",
        "Tuna.Generators", DiagnosticSeverity.Error, isEnabledByDefault: true);

    // RS1032 は英語の複数文のメッセージの末尾を「.」と見なすので、日本語の文で終わるメッセージに限って抑止する。
#pragma warning disable RS1032
    public static readonly DiagnosticDescriptor UnsupportedDifferentiationElementType = new(
        "TNG005", "Element type not supported by automatic differentiation / 自動微分が対応していない要素型",
        "{0} uses {1}, but automatic differentiation supports only float and double as the element type, not {2}. / " +
        "{0} は {1} を使っていますが、自動微分の要素型は float と double だけに対応しており、{2} には対応していません。",
        "Usage", DiagnosticSeverity.Warning, isEnabledByDefault: true);
#pragma warning restore RS1032

    public static string Bilingual(string english, string japanese) => english + " / " + japanese;
}
