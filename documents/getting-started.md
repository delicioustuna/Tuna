# はじめに（コンテナとビューの基本）

Tuna の線形代数データ構造は、ヒープ上にデータを保持する**コンテナ型**（クラス）と、その一部や転置をコピーせずに参照する**ビュー型**（`readonly ref struct`）の 2 層に分かれています。

```csharp
using Tuna;
using Tuna.LinearAlgebra;
// 複素数（FFT や一般固有値分解）を使う場合は using System.Numerics; ではなくエイリアスを使うと
// System.Numerics.Vector<T> との名前衝突（CS0104）を避けられます。
// using Complex = System.Numerics.Complex;
```

> **動作要件**
> .NET 10 以降と C# 14 以降（.NET 10 SDK の既定）が必要です。プロジェクトで `<LangVersion>` を 13 以前に固定していると、一部の拡張メンバー（`XMath` に追加される演算など）の呼び出しがコンパイルエラー（`CS9260`）になります。

> **補足: `using static Tuna.XMath;` の使い分け**
> `XMath` の数式だけを短く書きたい場合は `using static Tuna.XMath;` が便利です。ただし、名前空間 `Tuna.Differentiation`・`Tuna.SignalProcessing` が `XMath` に追加するメンバーは C# の仕様上 `using static` でインポートされないため、これらを併用するときは `XMath.Sum(...)`・`XMath.Convolve(...)` のように `XMath.` を付けて呼び出してください。

## コンテナ型（`Vector<T>`・`Matrix<T>`・`Tensor<T>`）

要素型 `T` は `unmanaged, INumberBase<T>` を満たす数値型（`double`, `float`, `Half`, `Complex`, `int`, `decimal` など）を指定できます。行列分解など一部のアルゴリズムは `double` 専用です。

### ベクトルと行列の作成

```csharp
// ベクトル
var x = new Vector<double>([1.0, 2.0, 3.0]);  // 値をコピーして作成
var zeros = new Vector<double>(4);            // 長さ 4 の零ベクトル
var fromArray = new[] { 0.5, 1.5 }.ToVector();

// 行列（内部のメモリ配置は列優先 / column-major）
var A = new Matrix<double>(new double[,] { { 1, 2, 3 }, { 4, 5, 6 } });
var B = Matrix<double>.FromRowMajor(2, 3, [1, 2, 3, 4, 5, 6]);
var C = Matrix<double>.FromColumnMajor(2, 3, [1, 4, 2, 5, 3, 6]);

var I = Matrix<double>.Identity(3);
var D = Matrix<double>.FromDiagonal([2.0, 3.0]);
var seq = Vector<double>.Generate(4, i => i * 0.5);                        // インデックスから生成
var K = Matrix<double>.GenerateSymmetric(3, (i, j) => Math.Exp(-Math.Abs(i - j))); // 対称行列を生成
Matrix<double> copy = A.Clone();                                           // 独立したコピーを作成
```

- 行列のデータは列優先で格納しています。第 `i` 行・第 `j` 列の要素 `A[i, j]` は、`A.AsSpan()[i + j * A.Rows]` に対応します。
- その他のクラスにおいて、データ点の集合を行列で表すときは 1 列 = 1 点（次元数 × 点数）を基本としています。

### 3 階テンソル（行列のバッチ）

`Tensor<T>` は形状 `[rows, columns, matrixCount]`（`Lengths` プロパティで取得）の 3 階配列で、同じ形状の行列を第 3 軸方向に並べた構造です。

```csharp
var T = Tensor<double>.FromMatrices(A0, A1, A2);
MatrixSpan<double> second = T.GetMatrix(1); // 第 1 行列へのビュー（コピーなし）
MatrixSpan<double> diags = T.Diagonals();   // 第 k 列が第 k 行列の対角になるビュー
```

## ビュー型（ゼロコピー参照）

ビューは `VectorSpan<T>` / `ReadOnlyVectorSpan<T>`、`MatrixSpan<T>` / `ReadOnlyMatrixSpan<T>`、`TensorSpan<T>` / `ReadOnlyTensorSpan<T>` として提供されます。

```csharp
var A = Matrix<double>.FromRowMajor(3, 4,
[
    1,  2,  3,  4,
    5,  6,  7,  8,
    9, 10, 11, 12,
]);

MatrixSpan<double> transposed = A.T;       // 転置ビュー（4 × 3）
MatrixSpan<double> block = A[1..3, 1..3];  // 部分行列ビュー（2 × 2）
VectorSpan<double> row = A.Row(0);         // 第 0 行（ストライド付き）
VectorSpan<double> col = A.Column(2);      // 第 2 列（連続領域）
VectorSpan<double> diag = A.Diagonal();    // 対角成分

// 書き込み可能なビューを変更すると元の行列も書き換わる
diag.Fill(0);
block[0, 0] = -1; // A[1, 1] = -1 と同じ

// コピーとして独立保持したいときは ToMatrix() / ToVector() を使う
Matrix<double> kept = A[0..2, ..].ToMatrix();
```

ビューは `ref struct` のため、フィールドや非同期メソッドをまたいで保持することはできませんが、`XMath` では引数や演算子として渡せる設計としています。

## 中身の表示（`ToString`）

コンテナとビューの `ToString()` は、型と形状に続けて先頭の要素を有効数字 6 桁の右揃えで表示します。
ベクトルは先頭 8 要素、行列は先頭 8 × 8、テンソルは先頭 3 個の行列をそれぞれ 8 × 8 まで表示し、残りは `...` で省略します。
すべての要素の列挙が必要な場合は `ToArray()` や添字アクセス（ベクトルは `foreach` も可）で取り出してください。

```csharp
var x = new Vector<double>([0.5, 1.25, Math.PI]);
Console.WriteLine(x);
// Vector<Double> [3]
//            0.5          1.25       3.14159

var A = Matrix<double>.FromRowMajor(2, 3, [1, 2, 3, 4, 5, 6]);
Console.WriteLine(A.T.ToString()); // ビューは ToString() を明示的に呼び出す
// MatrixSpan<Double> 3x2
//              1             4
//              2             5
//              3             6
```

ビューは `ref struct` のため、`Console.WriteLine(view)` や補間文字列 `$"{view}"` には直接渡せません（コンパイルエラー `CS1503`・`CS9244` になります）。
`view.ToString()` を明示的に呼び出してください。

## コレクション・外部メモリとの受け渡し

`List<T>` や LINQ の結果からは、次のように静的ファクトリで作成できます。
行列とテンソルでは要素の並び順をメソッド名で明示します。

```csharp
var v = Vector<double>.FromEnumerable(samples);                       // List<double> などからコピー
var M = Matrix<double>.FromRowMajor(2, 3, values.Select(x => x * 2)); // 行優先に列挙される要素から作成
var B = Tensor<double>.FromMatrices(matrixList);                      // 同じ形状の行列を第 3 軸に並べる
```

ベクトルとベクトルビューは `foreach` でアロケーションなしに列挙できます。
行列は走査順を明示するため要素を直接は列挙せず、`ColumnVectors` / `RowVectors` で列または行のビューを列挙できます。
コンテナは `IEnumerable<T>` を実装しないため、総和や最大値には LINQ ではなく `XMath.Sum` などを使う必要があります。

```csharp
foreach (ref double x in v)
{
    x = Math.Max(x, 0); // ref で受けると要素を書き換えられる
}

foreach (VectorSpan<double> column in X.ColumnVectors)
{
    XMath.InPlace.Divide(column, XMath.Norm(column)); // 各列（データ点）を正規化
}
```

ネイティブコードや GPU へ渡すときは、`TryGetContiguousSpan` でビューがコピーなしの連続領域（ベクトルはストライド 1、行列・テンソルは列優先で隙間なし、および空のビュー）として扱えるかを確認してください。
転置・部分スライス・ブロードキャストなどで `false` になる場合は、`ToMatrix()` 等で明示的に詰めてコピーしてください。

```csharp
if (!view.TryGetContiguousSpan(out ReadOnlySpan<double> span))
{
    span = view.ToMatrix().AsSpan(); // 連続でないビューは詰めてコピーする
}
```

## 演算子と複合代入

標準の算術演算子は新しいコンテナを返します。ビューをそのまま式に混ぜて書くことができます。

```csharp
Matrix<double> C = A.T * B + 2.0 * A;
Vector<double> y = A * x;
```

- `*` は**行列積**（または行列とベクトルの積、スカラー倍）を表します。`Tensor<T>` 同士の `*` も各スライスの行列積です。
- 要素ごとの積は `XMath.Hadamard(A, B)` を使います（`Vector * Vector` の `*` 演算子は定義していません）。
- `Vector<T>`・`Matrix<T>` とスカラー `s` の `x + s`・`s + x`・`x - s`・`s - x` は、各要素にスカラーを加算・減算します（`s - x` は `s` から各要素を引いた値です）。
- `x / s` は `Vector<T>`・`Matrix<T>`・`Tensor<T>` と各ビューの要素をスカラー `s` で割ります。要素ごとの除算には `XMath.Divide(x, y)` を使います。
- コンテナの `+=`・`-=`・`*=`・`/=` は**インプレース**で元のインスタンスを更新します。ビューをインプレースでスカラー除算するには `XMath.InPlace.Divide(view, s)` を使います。

## よくあるコンパイルエラーと対処

| エラーコード | 主な原因 | 対処 |
| --- | --- | --- |
| `CS0104` | `using System.Numerics;` と `using Tuna.LinearAlgebra;` の併記による `Vector<T>` の名前衝突 | `using System.Numerics;` を外し、`using Complex = System.Numerics.Complex;` などのエイリアスを使う |
| `CS1503`・`CS9244` | `Console.WriteLine(view)` や補間文字列 `$"{view}"` に `ref struct` ビューを直接渡した | `view.ToString()` を明示的に呼び出す |
| `CS0103`・`CS0411`・`CS1503` | `using static Tuna.XMath;` を使っているファイルで、自動微分・信号処理が `XMath` に追加するメンバーを修飾なしで呼んだ | `XMath.Sum(...)`・`XMath.Convolve(...)` のように `XMath.` を付けて呼び出す |
| `CS8377`・`CS0411`・`CS1503` | 2 つのベクトル・行列に `XMath.InPlace.Add(x, y)` を呼んだ、またはブロードキャストなしで `XMath.Subtract(A, v)` などを呼んだ | 前者は `XMath.Add(x, y, x)` または `x += y` を使い、後者は `v.Broadcast(...)` で形状を合わせる |
| `CS0029` | `using Tuna.Differentiation;` があるファイルで `XMath.Sin(1)` のように整数リテラルを渡し、戻り値を `double` として受け取った（`ScalarNode` のオーバーロードが選ばれる） | `1.0` のように浮動小数点リテラルを渡す（定数ノードにしたい場合は `(ScalarNode)1.0` と明示する） |
| `CS9260` | プロジェクトの `<LangVersion>` が 13 以前に固定されている | `<LangVersion>` の固定を外し、C# 14 以降（.NET 10 SDK の既定）を使う |

メモリ割り当てを抑えたい場合の詳しい使い方は、[付録: メモリ割り当ての回避とパフォーマンス](appendix/performance-and-memory.md) を参照してください。
