# Tuna.QuasiRandom API リファレンス

[API リファレンス一覧に戻る](README.md)

> `(+N overloads)` は `Vector` / `VectorSpan` / `ReadOnlyVectorSpan` 等のコンテナ・ビュー組み合わせや `double` / `float` 固定型オーバーロードの省略を表します。
> `ReadOnlyVectorSpan<T>`・`ReadOnlyMatrixSpan<T>`・`ReadOnlyTensorSpan<T>`（および書き込み用の `VectorSpan<T>`・`MatrixSpan<T>`・`TensorSpan<T>`）を受け取る引数には、暗黙の型変換により `Vector<T>`・`Matrix<T>`・`Tensor<T>` をそのまま渡せます（ジェネリックメソッドでスカラー引数を併せて渡す場合は、ユーザー定義の暗黙変換から型引数が推論されないため、スカラーの型を要素型に合わせるか型引数を明示してください。例: `XMath.Add(v, 1.0)` または `XMath.Add<double>(v, 1)`）。

## 公開型一覧

- `Tuna.QuasiRandom` (2 型): [`IPointSequence`](#interface-ipointsequence), [`SobolSequence`](#class-sobolsequence)

## `interface IPointSequence`

Represents a deterministic low-discrepancy point sequence in the open unit hypercube `(0, 1)^d` with random-access indexing. / 開単位超立方体 `(0, 1)^d` 内の点をインデックスでランダムアクセスできる決定的な低食い違い量点列を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the dimensionality of points in the sequence. / 点列の次元数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void GetPoint(ulong index, Span<double> destination)` | Writes the point at the specified zero-based index into `destination`. / 指定した 0 始まりのインデックスに対応する点を `destination` に書き込みます。 |
| `MatrixSpan<double> GetPoints(ulong start, MatrixSpan<double> destination)` | Writes consecutive points starting at `start` into the columns of `destination` (one point per column). / `start` から始まる連続した点を、`destination` の各列に 1 列あたり 1 点ずつ書き込みます。 |
| `Matrix<double> GetPoints(ulong start, int count)` | Allocates a new `Dimension`-by-`count` matrix and fills its columns with consecutive points starting at `start`. / `Dimension` 行 `count` 列の新しい行列を確保し、`start` から始まる連続した点を各列に書き込みます。 |

## `class SobolSequence`

Represents a Sobol' low-discrepancy point sequence, either unscrambled or randomized via linear matrix scrambling and digital shifting. / 非スクランブル、または線形行列スクランブルとデジタルシフトによりランダム化された Sobol' 低食い違い量点列を表します。

- 継承・実装: `IPointSequence`

**フィールド・定数**

| メンバー | 説明 |
| --- | --- |
| `const int MaxDimension` | The maximum number of dimensions supported by `SobolSequence`. / `SobolSequence` がサポートする最大次元数。 |

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `SobolSequence(int dimension)` | Initializes a new unscrambled `SobolSequence` with the specified dimensionality. / 指定した次元数の非スクランブル Sobol' 点列を初期化します。 |
| `SobolSequence(int dimension, IRandomSource random)` | Initializes a new randomized `SobolSequence` using linear matrix scrambling and a random digital shift. / 線形行列スクランブルとランダムなデジタルシフトによりランダム化された Sobol' 点列を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the dimensionality of points in the sequence. / 点列の次元数を取得します。 |
| `bool IsScrambled { get; }` | Gets a value indicating whether this sequence is randomized by scrambling and digital shifting. / この点列がスクランブルおよびデジタルシフトによりランダム化されているかどうかを示す値を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void GetPoint(ulong index, Span<double> destination)` | Writes the point at the specified zero-based index into `destination`. / 指定した 0 始まりのインデックスに対応する点を `destination` に書き込みます。 |
| `MatrixSpan<double> GetPoints(ulong start, MatrixSpan<double> destination)` | Writes consecutive points starting at `start` into the columns of `destination` (one point per column). / `start` から始まる連続した点を、`destination` の各列に 1 列あたり 1 点ずつ書き込みます。 |
| `Matrix<double> GetPoints(ulong start, int count)` | Allocates a new `IPointSequence.Dimension`-by-`count` matrix and fills its columns with consecutive points starting at `start`. / `IPointSequence.Dimension` 行 `count` 列の新しい行列を確保し、`start` から始まる連続した点を各列に書き込みます。 |

