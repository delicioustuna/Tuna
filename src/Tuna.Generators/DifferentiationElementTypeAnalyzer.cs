using System.Collections.Immutable;
using System.Linq;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Operations;

namespace Tuna.Generators;

/// <summary>
/// Analyzer that reports automatic differentiation types used with an element type other than float or double.
/// <para>float・double 以外の要素型で使われている自動微分の型を報告するアナライザーです。</para>
/// </summary>
/// <remarks>
/// <para>Reports TNG005 (warning) when a method call, object creation, member access, or user-defined operator involves a generic type from the Tuna.Differentiation namespace, such as VectorNode&lt;T&gt; or Parameter&lt;T&gt;, whose element type is a concrete type other than float or double. Code that keeps the element type as a type parameter is not reported; the run-time check that throws NotSupportedException still applies to it.</para>
/// <para>メソッドの呼び出し、オブジェクトの作成、メンバーへのアクセス、ユーザー定義の演算子で、VectorNode&lt;T&gt; や Parameter&lt;T&gt; など Tuna.Differentiation 名前空間のジェネリック型を、float・double 以外の具体的な要素型で使っている場合に TNG005（警告）を報告します。要素型を型引数のままにしたコードは報告しません。そのようなコードには、NotSupportedException をスローする実行時の検査が引き続き適用されます。</para>
/// </remarks>
[DiagnosticAnalyzer(LanguageNames.CSharp)]
public sealed class DifferentiationElementTypeAnalyzer : DiagnosticAnalyzer
{
    private static readonly SymbolDisplayFormat MessageFormat = SymbolDisplayFormat.CSharpShortErrorMessageFormat;

    private static readonly SymbolDisplayFormat UnqualifiedMemberFormat = MessageFormat.WithMemberOptions(
        MessageFormat.MemberOptions & ~SymbolDisplayMemberOptions.IncludeContainingType);

    /// <inheritdoc/>
    public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics { get; } =
        ImmutableArray.Create(DiagnosticDescriptors.UnsupportedDifferentiationElementType);

    /// <inheritdoc/>
    public override void Initialize(AnalysisContext context)
    {
        context.ConfigureGeneratedCodeAnalysis(GeneratedCodeAnalysisFlags.None);
        context.EnableConcurrentExecution();
        context.RegisterCompilationStartAction(static start =>
        {
            if (start.Compilation.GetTypeByMetadataName("Tuna.Differentiation.Tape") is not { ContainingAssembly: { Name: "Tuna" } tuna })
            {
                return;
            }

            start.RegisterOperationAction(operation => Analyze(operation, tuna),
                OperationKind.Invocation, OperationKind.ObjectCreation, OperationKind.MethodReference,
                OperationKind.PropertyReference, OperationKind.FieldReference, OperationKind.EventReference,
                OperationKind.Binary, OperationKind.Unary, OperationKind.CompoundAssignment,
                OperationKind.Increment, OperationKind.Decrement, OperationKind.Conversion);
        });
    }

    private static void Analyze(OperationAnalysisContext context, IAssemblySymbol tuna)
    {
        ISymbol? member = context.Operation switch
        {
            IInvocationOperation o => o.TargetMethod,
            IObjectCreationOperation o => o.Constructor,
            IMethodReferenceOperation o => o.Method,
            IPropertyReferenceOperation o => o.Property,
            IFieldReferenceOperation o => o.Field,
            IEventReferenceOperation o => o.Event,
            IBinaryOperation o => o.OperatorMethod,
            IUnaryOperation o => o.OperatorMethod,
            ICompoundAssignmentOperation o => o.OperatorMethod,
            IIncrementOrDecrementOperation o => o.OperatorMethod,
            IConversionOperation o => o.OperatorMethod,
            _ => null,
        };
        if (member is not null && FindUnsupported(member, tuna) is { } type)
        {
            context.ReportDiagnostic(Diagnostic.Create(DiagnosticDescriptors.UnsupportedDifferentiationElementType, context.Operation.Syntax.GetLocation(),
                FormatMember(member), type.ToDisplayString(MessageFormat), type.TypeArguments[0].ToDisplayString(MessageFormat)));
        }
    }

    private static string FormatMember(ISymbol member)
    {
        if (member.ContainingType is { IsExtension: true, ExtensionParameter.Type: { } receiver })
        {
            return $"{receiver.ToDisplayString(MessageFormat)}.{member.ToDisplayString(UnqualifiedMemberFormat)}";
        }

        return member.ToDisplayString(MessageFormat);
    }

    // 置換後のシグネチャ（属する型・戻り値・引数・型引数）に現れる自動微分の型を探す。
    private static INamedTypeSymbol? FindUnsupported(ISymbol member, IAssemblySymbol tuna)
    {
        var found = Find(member.ContainingType, tuna);
        return found ?? member switch
        {
            IMethodSymbol m => Find(m.ReturnType, tuna) ?? m.Parameters.Select(p => Find(p.Type, tuna)).FirstOrDefault(t => t is not null)
                ?? m.TypeArguments.Select(t => Find(t, tuna)).FirstOrDefault(t => t is not null),
            IPropertySymbol p => Find(p.Type, tuna) ?? p.Parameters.Select(x => Find(x.Type, tuna)).FirstOrDefault(t => t is not null),
            IFieldSymbol f => Find(f.Type, tuna),
            IEventSymbol e => Find(e.Type, tuna),
            _ => null,
        };
    }

    private static INamedTypeSymbol? Find(ITypeSymbol? type, IAssemblySymbol tuna)
    {
        switch (type)
        {
            case IArrayTypeSymbol array:
                return Find(array.ElementType, tuna);
            case IPointerTypeSymbol pointer:
                return Find(pointer.PointedAtType, tuna);
            case INamedTypeSymbol named:
                if (IsDifferentiationType(named, tuna) && IsUnsupportedElement(named.TypeArguments[0]))
                {
                    return named;
                }

                // 拡張ブロックのメンバーでは、受け取る側の型が引数ではなく拡張ブロックの型に現れる。
                return named.TypeArguments.Select(t => Find(t, tuna)).FirstOrDefault(t => t is not null)
                    ?? (named.IsExtension ? Find(named.ExtensionParameter?.Type, tuna) : null)
                    ?? Find(named.ContainingType, tuna);
            default:
                return null;
        }
    }

    // Tuna.Differentiation の型のうち、型引数が IFloatingPointIeee754<T> で制約された要素型のもの。
    private static bool IsDifferentiationType(INamedTypeSymbol type, IAssemblySymbol tuna) =>
        type.TypeArguments.Length == 1 &&
        SymbolEqualityComparer.Default.Equals(type.ContainingAssembly, tuna) &&
        type.ContainingNamespace is { Name: "Differentiation", ContainingNamespace: { Name: "Tuna", ContainingNamespace.IsGlobalNamespace: true } } &&
        type.OriginalDefinition.TypeParameters[0].ConstraintTypes.Any(c => c is INamedTypeSymbol
        {
            Name: "IFloatingPointIeee754",
            ContainingNamespace: { Name: "Numerics", ContainingNamespace: { Name: "System", ContainingNamespace.IsGlobalNamespace: true } },
        });

    private static bool IsUnsupportedElement(ITypeSymbol element) =>
        element is not ITypeParameterSymbol &&
        element.TypeKind != TypeKind.Error &&
        element.SpecialType is not (SpecialType.System_Single or SpecialType.System_Double);
}
