# `XMath` の使い方

`Tuna.XMath` は、Tuna の数値計算における統一的な入口となる静的クラスです。
スカラーの初等関数から、ベクトル・行列・テンソルに対する要素別演算、縮約、行列積、連立一次方程式、ソート、ユーザー定義演算子までを一貫したインターフェースで呼び出せます。

数式を短く書きたい場合は `using static Tuna.XMath;` と書くことで `XMath` の修飾を省略できます。

```csharp
using Tuna;
using Tuna.LinearAlgebra;
using static Tuna.XMath;
```

> **注意**: 自動微分・信号処理を併用する場合は `using static Tuna.XMath;` では一部の関数がインポートされません。これらの名前空間を使うファイルでは `XMath.Sum(...)` のように `XMath.` 修飾を付けて呼び出してください。

## 3 つの呼び出し形式

`XMath` の配列・行列演算は、用途に応じて次の 3 形式の同名メソッドを定義しています。

| 形式 | 呼び出し例 | 挙動 |
| --- | --- | --- |
| **結果を新規割り当て** | `Vector<double> y = Exp(x);` | 新しいコンテナを作成して返します。読みやすさ・プロトタイピング向き。 |
| **出力先を指定** | `Exp(x, buffer);` | 末尾引数の `destination` に結果を書き込み、`destination` をそのまま返します。 |
| **インプレース更新** | `InPlace.Exp(x);` | 戻り値を持たず（`void`）、入力 `x` 自身の要素を直接書き換えます。 |

> **注意**: 行列積のように入力と出力を直接重ねられない演算には `InPlace` オーバーロードはありません。また、2 引数演算の `InPlace`（`InPlace.Add(x, scalar)` や `InPlace.Atan2(y, scalar)` など）は、もう一方の引数がスカラーの演算のみを提供します。2 つのベクトル・行列の演算で入力を上書きしたい場合は、`Add(x, y, x)` や `Atan2(dy, dx, dy)` のように `destination` へ入力自身を渡すか、コンテナの複合代入（`x += y`）を使ってください。

```csharp
var x = new Vector<double>([0.0, 1.0, 2.0]);

// 1. 新規割り当て
Vector<double> y = Exp(x);

// 2. destination 指定（既存バッファを再利用）
var buffer = new Vector<double>(x.Length);
Add(x, 1.0, buffer);

// 3. インプレース更新（2 つのベクトル・行列の演算で上書きする場合は destination に入力自身を渡す）
InPlace.Exp(x);
InPlace.Multiply(x, 2.0);
Add(x, buffer, x);
```

## コンテナとビューの混在

`XMath` の入力は読み取り専用ビュー（`ReadOnlyVectorSpan<T>` / `ReadOnlyMatrixSpan<T>`）、出力先は書き込み可能なビューまたはコンテナを受け取ります。
コンテナ（`Vector<T>`, `Matrix<T>`）とビュー（`A.T`, `A.Row(0)`, `A[0..2, ..]` など）はそのまま渡すことができ、転置やスライスのためにコピーは発生しません。

```csharp
var A = Matrix<double>.FromRowMajor(3, 3, [1, 2, 3, 4, 5, 6, 7, 8, 9]);

Vector<double> diagSqrt = Sqrt(A.Diagonal());
Vector<double> prod = Multiply(A[0..2, ..], A.Column(0));

// 出力先にもビューを指定できる（第 0 行に第 2 行を加算）
Add(A.Row(0), A.Row(2), A.Row(0));
```

## 明示的なブロードキャスト

意図しない形状変換を防ぐため、暗黙のブロードキャストは採用していません。
ベクトルを行列のすべての列または行に適用する場合は、`Broadcast` / `BroadcastRows` でビューを作成して渡してください。

```csharp
// 3 次元のデータ点が 4 つ（3 × 4 行列、1 列 = 1 点）
var X = Matrix<double>.FromRowMajor(3, 4,
[
    1,  2,  3,  4,
   10, 20, 30, 40,
    0,  0,  1,  1,
]);

// 各行の平均（長さ 3）を全列にブロードキャストして中心化
Vector<double> mean = RowMeans(X);
Subtract(X, mean.Broadcast(X.Columns), X);

// 長さ 4 のベクトルを全行にブロードキャストして列ごとにスケーリング
var scale = new Vector<double>([1.0, 0.5, 0.25, 0.125]);
Matrix<double> scaled = Hadamard(X, scale.BroadcastRows(X.Rows));
```

同様に、`Matrix<T>.Broadcast(count)` を使うことで 1 つの行列を `ReadOnlyTensorSpan<T>` としてバッチ演算へ渡すことが可能です。

## 主なメソッド

- **初等関数・数値安定関数**: `Exp`, `Log`, `Sqrt`, `Pow`, `Sin`, `Cos`, `Tan`, `Atan`, `Atan2`, `Log1p`, `Expm1`, `Log1mExp`, `LogAddExp`, `Hypot` など
- **活性化関数・Softmax**: `Relu`, `LeakyRelu`, `Elu`, `Selu`, `Silu`, `Gelu`, `Logistic`, `Tanh`, `Softplus`, `Softmax`, `LogSoftmax`, `ColumnSoftmax`, `ColumnLogSoftmax`
- **縮約・統計量**: `Sum`, `Mean`, `Min`, `Max`, `ColumnSums`, `ColumnMeans`, `RowSums`, `RowMeans` など（`ignoreNaN: true` を指定可能）、および `Variance`, `StandardDeviation`, `RowVariances`, `RowStandardDeviations`, `Norm`, `Norm1`, `NormInfinity`, `LogSumExp`, `Trace` など
- **ソート・順序統計量・要素収集**: `Sort`, `ArgSort`, `Gather`, `Median`, `Quantile`（`Median`・`Quantile` は各列・各行のメソッドも含め `ignoreNaN: true` を指定可能）、`IndexOfMax`, `IndexOfMin`
- **積・距離**: `Dot`, `Cross`, `Wedge`, `Multiply`, `Hadamard`, `Outer`, `Transpose`, `Distance`, `SquaredDistance`
- **複素数**: `Real`, `Imaginary`, `Magnitude`, `Phase`
- **連立一次方程式・対数行列式**: `Solve`, `Inverse`, `SolveLowerTriangular`, `SolveUpperTriangular`, `CholeskyLogDeterminant`
- **埋め込み・損失関数**: `Embedding`, `SoftmaxCrossEntropy`, `LogisticCrossEntropy`

`Sum`・`Mean`・`SumOfSquares` は行列全体にも使え、列優先に並べたベクトルの縮約と同じ値を返します。`Embedding` と損失関数は、自動微分の同じ名前の演算と同じ値を返します。

`SoftmaxCrossEntropy`・`LogisticCrossEntropy` は行列入力を **1 列 = 1 標本** として扱い、戻り値は平均ではなく**総和**です（平均損失の勾配が必要な場合は、逆伝播前に標本数で割ってください）。0 始まりの整数クラス番号を受け取るオーバーロードは `SoftmaxCrossEntropy` のみで、`LogisticCrossEntropy` はロジットと同形状の目標値を受け取ります。

```csharp
using Tuna;
using Tuna.Differentiation;
using Tuna.LinearAlgebra;

// 3 クラス × 4 標本のロジット（1 列 = 1 標本）に対する平均交差エントロピー損失と勾配
var logits = new Matrix<double>(3, 4);
int[] labels = [0, 2, 1, 0];
double totalLoss = XMath.SoftmaxCrossEntropy(logits, labels); // Tape なし（総和）
var tape = new Tape();
var z = tape.Leaf(logits);
ScalarNode meanLoss = XMath.SoftmaxCrossEntropy(z, labels) / labels.Length;
tape.Backward(meanLoss);
var grad = tape.GetGradient(z);
```

すべてのメソッドの一覧は [Tuna API リファレンス](api/Tuna.md#static-class-xmath) を参照してください。

## 数学定数

`XMath.Constants` は、`π`・`e`・`γ` などの数学定数と、`π/2`・`1/√(2π)`・`ln(2π)`・`log₂ e`・度とラジアンの換算係数などの派生値を、事前計算した `double` の `const` として提供します。

> **注意**: 各値は厳密値から最も近い `double` に丸めた値です。同じ式を実行時に倍精度で計算した値（`Math.Sqrt(2 * Math.PI)` など）とは最下位の桁が異なる場合があります。

`float`・`Half` やジェネリックなコードでは `XMath.Constants<T>` を使います。型ごとに厳密値から直接丸めた値を持つため、`(float)XMath.Constants.Pi` や `T.CreateChecked(Math.PI)` のように `double` を経由する変換（二重丸めになり得ます）は不要です。

```csharp
double density = XMath.Constants.OneOverSqrtTwoPi * Math.Exp(-0.5 * x * x);
float radians = degrees * XMath.Constants<float>.DegreesToRadians;
```

## ユーザー定義演算子と Source Generator

任意の要素別演算や列ペア演算を中間配列なしで実行する方法が 2 つあります。

### 方法 A: `[ElementwiseOperation]` / `[PairwiseOperation]` 属性（推奨）

`partial` クラスの `static` メソッドに属性を付けると、`Tuna.Generators` が新規割り当てと `destination` 指定のオーバーロード、および演算子構造体を生成します。`[ElementwiseOperation]` はベクトルと行列、`[PairwiseOperation]` は行列が対象です。

```csharp
// 生成されたオーバーロードの呼び出し
Vector<double> loss = CustomMath.Huber(x, delta: 1.0);
CustomMath.InPlace.Huber(x, delta: 1.0);
Matrix<double> K = CustomMath.Gaussian(X, X, lengthScale: 1.0);

internal static partial class CustomMath
{
    // 要素別演算（第 1 引数 x をベクトル/行列化、delta は全要素で共有）
    [ElementwiseOperation]
    public static double Huber(double x, double delta) =>
        Math.Abs(x) <= delta ? 0.5 * x * x : delta * (Math.Abs(x) - 0.5 * delta);

    // 2 引数を要素ごとに適用する場合は Over で指定
    [ElementwiseOperation(Over = [nameof(a), nameof(b)])]
    public static double Hypot2(double a, double b) => Math.Sqrt(a * a + b * b);

    // 列ペアごとの演算（K[i, j] = Gaussian(X.Column(i), Y.Column(j), lengthScale)）
    [PairwiseOperation]
    public static double Gaussian(ReadOnlyVectorSpan<double> x, ReadOnlyVectorSpan<double> y, double lengthScale)
    {
        double sq = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double d = x[i] - y[i];
            sq += d * d;
        }

        return Math.Exp(-sq / (2 * lengthScale * lengthScale));
    }
}
```

- ジェネリックメソッドに付与する場合は、要素型に `where T : unmanaged, INumberBase<T>` 制約（または `IFloatingPoint<T>` など `INumberBase<T>` を継承する制約）が必要です。具体型でも `string` や `double?` などの非対応型には付与できません。
- 既定で生成される演算子構造体名は `{MethodName}Operator` です（`OperatorName` で変更可）。`[ElementwiseOperation]` で `InPlace` が生成されるのは単一入力の演算のみで、2〜3 入力の要素別演算で入力を上書きしたい場合は `destination` にその入力自身を渡します（`[PairwiseOperation]` の列ペア演算では、入力と重ならない出力先が必要です）。
- `[ElementwiseOperation]` で生成されたオーバーロードは元のスカラーメソッドを要素ごとに呼び出すため、`Math.Sin` などの超越関数を含む大量データの処理では、SIMD 最適化済みの `XMath` 演算を組み合わせた方が高速な場合があります。

### 方法 B: 演算子構造体を `XMath.Map` / `Zip` / `Pairwise` に渡す

ステートレスな演算は `IUnaryOperator<T>`（静的抽象メンバー）を型引数で、ステートフルな演算は `IStatefulUnaryOperator<T>` を値で渡します。

```csharp
Vector<double> cubed = XMath.Map<Cube>(x);
Vector<double> shifted = XMath.Map(x, new Shift(0.5));

readonly struct Cube : IUnaryOperator<double>
{
    public static double Invoke(double x) => x * x * x;
}

readonly struct Shift(double offset) : IStatefulUnaryOperator<double>
{
    public double Invoke(double x) => x + offset;
}
```

## ユーザー定義演算の自動微分

### 要素別演算の導関数

`[ElementwiseOperation]` に導関数を指定すると、自動微分の `ScalarNode`・`VectorNode<T>`・`MatrixNode<T>` を受け取るオーバーロードも生成されます。

> ソースをプロジェクト参照する場合は `Tuna.Generators` もアナライザーとして参照してください。

```csharp
public static partial class MyFunctions
{
    [ElementwiseOperation(Derivative = nameof(SoftsignDerivative))]
    public static double Softsign(double x) => x / (1 + Math.Abs(x));

    private static double SoftsignDerivative(double x, double value)
    {
        double t = 1 - Math.Abs(value);
        return t * t;
    }

    [ElementwiseOperation(Over = [nameof(x), nameof(y)],
        PartialDerivatives = [nameof(PartialX), nameof(PartialY)])]
    public static double WeightedSum(double x, double scale, double y) => scale * x + y;

    private static double PartialX(double x, double scale, double y, double value) => scale;
    private static double PartialY(double x, double scale, double y, double value) => 1;
}
```

導関数は元の関数の引数を同じ順で、最後に順伝播の計算結果を受け取ります。
微分対象の引数が複数ある（偏微分）ときは、`PartialDerivatives` に偏微分のメソッド名を `Over` の指定順で並べてください。
`Over` に含まれない引数（例の `scale`）は全要素で共通の定数として渡されます。配列入力は同じ形状にしてください。
スカラーの局所微分は、`ScalarNode.Record` と同様に記録時に評価します。
配列の局所微分は逆伝播時に伝わる勾配が 0 以外の要素でのみ評価し、局所微分が 0 の要素の寄与は省略されます。
型引数で要素型を受け取る関数は、配列オーバーロードでは `float`・`double`、`ScalarNode` オーバーロードでは `double` で評価します。`float` 専用の関数の `ScalarNode` オーバーロードでは、ノードの値を `float` に丸めて評価し、結果と局所微分を `double` に拡張します。

### 配列全体の演算を記録する

`IDifferentiableOperation<T>` を実装して `tape.Apply` に渡すと、既存のカーネルを 1 つの演算として記録できます。呼び出しの最後に出力の長さ、または行数と列数を指定します。

```csharp
var tape = new Tape();
var x = tape.Leaf(new Vector<double>([1, 2, 3]));
var y = tape.Apply(new Sine(), [x], x.Length);
tape.Backward(XMath.Sum(y));   // x の各要素の勾配は cos(x)

readonly struct Sine : IDifferentiableOperation<double>
{
    public void Forward(DifferentiableOperationContext<double> context, MatrixSpan<double> destination)
    {
        var input = context[0];
        Span<double> saved = context.AllocateSaved(input.Rows * input.Columns);
        for (int column = 0; column < input.Columns; column++)
        {
            for (int row = 0; row < input.Rows; row++)
            {
                (double sin, double cos) = Math.SinCos(input[row, column]);
                destination[row, column] = sin;
                saved[column * input.Rows + row] = cos;
            }
        }
    }

    public void PullBack(DifferentiableOperationContext<double> context,
        ReadOnlyMatrixSpan<double> output, ReadOnlyMatrixSpan<double> outputGradient)
    {
        if (context.RequiresGradient(0))
        {
            var dx = context.GetGradient(0);
            var saved = context.GetSaved(0);
            for (int column = 0; column < dx.Columns; column++)
            {
                for (int row = 0; row < dx.Rows; row++)
                {
                    dx[row, column] += saved[column * dx.Rows + row] * outputGradient[row, column];
                }
            }
        }
    }
}
```

`Forward` は出力先の全要素を書き込みます。
`AllocateSaved(length)` で確保したテープの領域は、`PullBack` から確保順のインデックスを `GetSaved(index)` に渡すことで読み取れます。
インデックスは各 `Apply` で 0 から始まります。
各ビューはコールバックの実行中のみ有効で、領域は `Reset()` で再利用されます。
入力がすべて定数の場合は、`Forward` の終了時に保存領域を回収します。

`PullBack` では、`RequiresGradient(index)` で勾配が必要な入力を判定し、`GetGradient(index)` のビューに勾配を加算します。
同じノードや重なるビューを複数回渡した場合も、入力ごとの勾配が加算されます。なお、ブロードキャスト入力への勾配はコールバック終了後に集約されます。

またベクトルは、コールバック内では 1 列の行列として扱われます。行列入力と混在させる場合は `x.AsColumnMatrix()` を使い、微分対象のスカラーを配列演算に渡す場合は長さ 1 のベクトルにしてください。
`VectorNode<T>.Record` と `MatrixNode<T>.Record` は入力からテープを特定します。なお入力がすべて定数の場合は順伝播だけを実行します。

`Forward` の途中で例外が発生した場合、その演算の出力と保存領域は破棄されますが、同じテープで続けて記録することができます。
ただし `PullBack` の途中で例外が発生した場合は、再利用の前に `Reset()` が必要です。
すでにパラメータに加算された勾配は残るため、`ParameterSet<T>.ZeroGradients()` または `Parameter<T>.ZeroGradient()` でクリアしてから再評価してください。

## 入力と出力先の重なり（エイリアシング）

- 要素別演算では、出力先が入力と完全に同一の位置を指す場合（例: `Exp(x, x)`）はインプレース更新として許容されます。部分的に重なるスライス（例: `Negate(x[0..3], x[1..4])`）は暗黙の一時コピーを行わず `ArgumentException` をスローします。
- 積・転置・縮約・要素収集（`Gather`）では、出力先と入力が一部でも重なる場合は `ArgumentException` になります（`Gather` では `indices` スパンとのバイト単位の重なりも含みます）。ただし、クロス積 `Cross` は出力先と入力が重なっていても構いません。
