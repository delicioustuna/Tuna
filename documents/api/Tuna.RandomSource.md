# Tuna.RandomSource API リファレンス

[API リファレンス一覧に戻る](README.md)

> `(+N overloads)` は `Vector` / `VectorSpan` / `ReadOnlyVectorSpan` 等のコンテナ・ビュー組み合わせや `double` / `float` 固定型オーバーロードの省略を表します。
> `ReadOnlyVectorSpan<T>`・`ReadOnlyMatrixSpan<T>`・`ReadOnlyTensorSpan<T>`（および書き込み用の `VectorSpan<T>`・`MatrixSpan<T>`・`TensorSpan<T>`）を受け取る引数には、暗黙の型変換により `Vector<T>`・`Matrix<T>`・`Tensor<T>` をそのまま渡せます（ジェネリックメソッドでスカラー引数を併せて渡す場合は、ユーザー定義の暗黙変換から型引数が推論されないため、スカラーの型を要素型に合わせるか型引数を明示してください。例: `XMath.Add(v, 1.0)` または `XMath.Add<double>(v, 1)`）。

## 公開型一覧

- `Tuna.RandomSource` (9 型): [`BoundedCompositionSampler`](#class-boundedcompositionsampler), [`IRandomSource`](#interface-irandomsource), [`Pcg64DxsmRandom`](#class-pcg64dxsmrandom), [`Pcg64DxsmState`](#readonly-struct-pcg64dxsmstate), [`Philox4x32Block`](#readonly-struct-philox4x32block), [`Philox4x32Random`](#class-philox4x32random), [`Philox4x32State`](#readonly-struct-philox4x32state), [`RandomGenerator`](#abstract-class-randomgenerator), [`RandomSourceExtensions`](#static-class-randomsourceextensions)

## `class BoundedCompositionSampler`

Samples integer compositions satisfying per-component lower and upper bounds and a fixed total from an approximately uniform distribution. / 各成分の上下限および総和の制約を満たす整数の組を、近似的な一様分布からサンプリングします。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `BoundedCompositionSampler(ReadOnlySpan<long> lower, ReadOnlySpan<long> upper, long total)` | Initializes a new `BoundedCompositionSampler` and precomputes the counting table for the specified bounds and total. / 指定した上下限および総和に対する計数テーブルを前計算し、`BoundedCompositionSampler` の新しいインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Length { get; }` | Gets the number of components `n`. / 成分の数 `n` を取得します。 |
| `double LogCount { get; }` | Gets the natural logarithm `ln N` of the number of feasible compositions. / 条件を満たす組の総数の自然対数 `ln N` を取得します。 |
| `long Total { get; }` | Gets the required total sum `s`. / 全成分の総和 `s` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Sample(IRandomSource random, Span<long> destination)` | Draws one composition and writes its components to `destination`. / 条件を満たす組を 1 つサンプリングし、`destination` に書き込みます。 |

## `interface IRandomSource`

Represents a thread-safe uniform pseudorandom number generator. / スレッドセーフな一様擬似乱数生成器を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Fill(Span<uint> destination)` | Fills the specified span with random 32-bit unsigned integers in the same order as repeated calls to `NextUInt32`. / 指定したスパンを、`NextUInt32` の連続呼び出しと同じ順序の 32 ビット符号なし一様乱数で埋めます。 |
| `void Fill(Span<ulong> destination)` | Fills the specified span with random 64-bit unsigned integers in the same order as repeated calls to `NextUInt64`. / 指定したスパンを、`NextUInt64` の連続呼び出しと同じ順序の 64 ビット符号なし一様乱数で埋めます。 |
| `void Fill(Span<double> destination)` | Fills the specified span with random double-precision floating-point numbers in the same order as repeated calls to `NextDouble`. / 指定したスパンを、`NextDouble` の連続呼び出しと同じ順序の倍精度浮動小数点一様乱数で埋めます。 |
| `void Fill(Span<float> destination)` | Fills the specified span with random single-precision floating-point numbers in the same order as repeated calls to `NextSingle`. / 指定したスパンを、`NextSingle` の連続呼び出しと同じ順序の単精度浮動小数点一様乱数で埋めます。 |
| `void Fill(Span<byte> destination)` | Fills the specified span with random bytes generated from 64-bit outputs in little-endian order. / 64 ビット出力をリトルエンディアン順に展開して、指定したスパンを乱数バイトで埋めます。 |
| `double NextDouble()` | Returns a random double-precision floating-point number in the half-open interval `[0, 1)`. / 半開区間 `[0, 1)` の倍精度浮動小数点一様乱数を返します。 |
| `double NextDoubleOpen()` | Returns a random double-precision floating-point number in the open interval `(0, 1)`. / 開区間 `(0, 1)` の倍精度浮動小数点一様乱数を返します。 |
| `int NextInt32()` | Returns a non-negative random 32-bit signed integer. / 非負の 32 ビット符号付き一様乱数を返します。 |
| `int NextInt32(int exclusiveMax)` | Returns a non-negative random 32-bit signed integer that is less than the specified maximum. / 指定した上限未満の非負 32 ビット符号付き一様乱数を返します。 |
| `int NextInt32(int inclusiveMin, int exclusiveMax)` | Returns a random 32-bit signed integer within the specified range. / 指定した範囲内の 32 ビット符号付き一様乱数を返します。 |
| `long NextInt64()` | Returns a non-negative random 64-bit signed integer. / 非負の 64 ビット符号付き一様乱数を返します。 |
| `long NextInt64(long exclusiveMax)` | Returns a non-negative random 64-bit signed integer that is less than the specified maximum. / 指定した上限未満の非負 64 ビット符号付き一様乱数を返します。 |
| `long NextInt64(long inclusiveMin, long exclusiveMax)` | Returns a random 64-bit signed integer within the specified range. / 指定した範囲内の 64 ビット符号付き一様乱数を返します。 |
| `float NextSingle()` | Returns a random single-precision floating-point number in the half-open interval `[0, 1)`. / 半開区間 `[0, 1)` の単精度浮動小数点一様乱数を返します。 |
| `uint NextUInt32()` | Returns a random 32-bit unsigned integer. / 32 ビットの符号なし一様乱数を返します。 |
| `uint NextUInt32(uint exclusiveMax)` | Returns a random 32-bit unsigned integer that is less than the specified maximum. / 指定した上限未満の 32 ビット符号なし一様乱数を返します。 |
| `ulong NextUInt64()` | Returns a random 64-bit unsigned integer. / 64 ビットの符号なし一様乱数を返します。 |
| `ulong NextUInt64(ulong exclusiveMax)` | Returns a random 64-bit unsigned integer that is less than the specified maximum. / 指定した上限未満の 64 ビット符号なし一様乱数を返します。 |

## `class Pcg64DxsmRandom`

A thread-safe PCG64 DXSM (128-bit state, 64-bit output) pseudorandom number generator with deterministic seeding and stream selection. / 決定的なシード初期化とストリーム識別をサポートする、スレッドセーフな PCG64 DXSM（128 ビット状態・64 ビット出力）擬似乱数生成器です。

- 継承・実装: `RandomGenerator`, `IRandomSource`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Pcg64DxsmRandom()` | Initializes a new instance of `Pcg64DxsmRandom` with a seed obtained from the operating system's cryptographic random number generator. / OS の暗号論的乱数生成器から取得したシードで `Pcg64DxsmRandom` の新しいインスタンスを初期化します。 |
| `Pcg64DxsmRandom(Pcg64DxsmState state)` | Initializes a new instance of `Pcg64DxsmRandom` restored from a previously saved state. / 保存された状態から `Pcg64DxsmRandom` の新しいインスタンスを復元します。 |
| `Pcg64DxsmRandom(ulong seed, ulong streamId = 0)` | Initializes a new instance of `Pcg64DxsmRandom` from the specified seed and logical stream identifier. / 指定したシードと論理的なストリーム識別子から `Pcg64DxsmRandom` の新しいインスタンスを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Advance(UInt128 count)` | Advances the generator state by the specified number of raw 64-bit outputs in `O(log count)` time. / 生の 64 ビット出力を指定個数だけ消費した位置へ `O(log count)` 時間で状態を進めます。 |
| `Pcg64DxsmState GetState()` | Captures a consistent snapshot of the current generator state. / 現在の乱数生成器の状態を一貫したスナップショットとして取得します。 |
| `void RestoreState(Pcg64DxsmState saved)` | Restores the generator to a previously saved state. / 乱数生成器を保存された状態へ復元します。 |

## `readonly struct Pcg64DxsmState`

Represents a serializable snapshot of a `Pcg64DxsmRandom` generator's internal state. / `Pcg64DxsmRandom` の内部状態を保存するためのスナップショットを表します。

- 継承・実装: `IEquatable<Pcg64DxsmState>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Pcg64DxsmState(UInt128 State, UInt128 Increment, int Version = 1)` | Initializes a new instance of `Pcg64DxsmState`. / `Pcg64DxsmState` の新しいインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `UInt128 Increment { get; init; }` | The 128-bit LCG increment (must be odd). / 128 ビットの LCG 増分（奇数である必要があります）。 |
| `UInt128 State { get; init; }` | The 128-bit LCG state value. / 128 ビットの LCG 状態値。 |
| `int Version { get; init; }` | The state format version (currently `1`). / 状態フォーマットのバージョン（現在は `1`）。 |

## `readonly struct Philox4x32Block`

Represents a 4-word (128-bit) output block produced by Philox4x32-10. / Philox4x32-10 が生成する 4 ワード（128 ビット）の出力ブロックを表します。

- 継承・実装: `IEquatable<Philox4x32Block>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Philox4x32Block(uint Word0, uint Word1, uint Word2, uint Word3)` | Initializes a new instance of `Philox4x32Block`. / `Philox4x32Block` の新しいインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `uint this[int index] { get; }` | Gets the 32-bit output word at the specified index within the block. / ブロック内の指定したインデックスにある 32 ビット出力ワードを取得します。 |
| `uint Word0 { get; init; }` | The first 32-bit output word (index 0). / 1 番目の 32 ビット出力ワード（インデックス 0）。 |
| `uint Word1 { get; init; }` | The second 32-bit output word (index 1). / 2 番目の 32 ビット出力ワード（インデックス 1）。 |
| `uint Word2 { get; init; }` | The third 32-bit output word (index 2). / 3 番目の 32 ビット出力ワード（インデックス 2）。 |
| `uint Word3 { get; init; }` | The fourth 32-bit output word (index 3). / 4 番目の 32 ビット出力ワード（インデックス 3）。 |

## `class Philox4x32Random`

A thread-safe Philox4x32-10 counter-based pseudorandom number generator with 64-bit seed and stream identifiers. / 64 ビットのシードとストリーム識別子を持つ、スレッドセーフなカウンタ方式擬似乱数生成器（Philox4x32-10）です。

- 継承・実装: `RandomGenerator`, `IRandomSource`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Philox4x32Random()` | Initializes a new instance of `Philox4x32Random` with a seed obtained from the operating system's cryptographic random number generator. / OS の暗号論的乱数生成器から取得したシードで `Philox4x32Random` の新しいインスタンスを初期化します。 |
| `Philox4x32Random(Philox4x32State state)` | Initializes a new instance of `Philox4x32Random` restored from a previously saved state. / 保存された状態から `Philox4x32Random` の新しいインスタンスを復元します。 |
| `Philox4x32Random(ulong seed, ulong streamId = 0)` | Initializes a new instance of `Philox4x32Random` starting at block 0, word 0 for the specified seed and stream identifier. / 指定したシードとストリーム識別子で、ブロック 0・ワード 0 から開始する `Philox4x32Random` の新しいインスタンスを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static Philox4x32Block GenerateBlock(ulong seed, ulong streamId, ulong blockIndex)` | Computes the output block at the specified counter position without side effects, shared state, or locking. / 副作用・共有状態・ロックなしで、指定したカウンタ位置の出力ブロックを計算します。 |
| `Philox4x32State GetState()` | Captures a consistent snapshot of the current generator state, including the unread word offset. / 未消費のワード位置を含む現在の乱数生成器の状態を一貫したスナップショットとして取得します。 |
| `void RestoreState(Philox4x32State state)` | Restores the generator to a previously saved state. / 乱数生成器を保存された状態へ復元します。 |
| `void Seek(ulong blockIndex, int wordIndex = 0)` | Moves the generator to the specified block and word position within the current seed and stream. / 現在のシードとストリームのまま、指定したブロック番号およびワード位置へ移動します。 |

## `readonly struct Philox4x32State`

Represents a serializable snapshot of a `Philox4x32Random` generator's state. / `Philox4x32Random` の状態を保存するためのスナップショットを表します。

- 継承・実装: `IEquatable<Philox4x32State>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Philox4x32State(ulong Seed, ulong StreamId, ulong BlockIndex, int WordIndex, int Version = 1)` | Initializes a new instance of `Philox4x32State`. / `Philox4x32State` の新しいインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ulong BlockIndex { get; init; }` | The zero-based 64-bit block index (lower 64 bits of the 128-bit counter). / 0 から始まる 64 ビットのブロック番号（128 ビットカウンタの下位 64 ビット）。 |
| `ulong Seed { get; init; }` | The 64-bit seed (Philox key). / 64 ビットのシード（Philox のキー）。 |
| `ulong StreamId { get; init; }` | The 64-bit stream identifier (upper 64 bits of the 128-bit counter). / 64 ビットのストリーム識別子（128 ビットカウンタの上位 64 ビット）。 |
| `int Version { get; init; }` | The state format version (currently `1`). / 状態フォーマットのバージョン（現在は `1`）。 |
| `int WordIndex { get; init; }` | The next unread word index in the current block (0 through 4, where 4 indicates the current block is fully consumed). / 現在のブロック内で次に読み出すワードの位置（0 以上 4 以下。4 は現在のブロックを消費済みであることを表します）。 |

## `abstract class RandomGenerator`

Provides a thread-safe base implementation of `IRandomSource` with uniform range conversion and per-call synchronization. / 一様乱数の範囲変換と呼び出し単位の同期を提供する、`IRandomSource` のスレッドセーフな基底クラスです。

- 継承・実装: `IRandomSource`

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Fill(Span<uint> destination)` | Fills the specified span with random 32-bit unsigned integers in the same order as repeated calls to `IRandomSource.NextUInt32`. / 指定したスパンを、`IRandomSource.NextUInt32` の連続呼び出しと同じ順序の 32 ビット符号なし一様乱数で埋めます。 |
| `void Fill(Span<ulong> destination)` | Fills the specified span with random 64-bit unsigned integers in the same order as repeated calls to `IRandomSource.NextUInt64`. / 指定したスパンを、`IRandomSource.NextUInt64` の連続呼び出しと同じ順序の 64 ビット符号なし一様乱数で埋めます。 |
| `void Fill(Span<double> destination)` | Fills the specified span with random double-precision floating-point numbers in the same order as repeated calls to `IRandomSource.NextDouble`. / 指定したスパンを、`IRandomSource.NextDouble` の連続呼び出しと同じ順序の倍精度浮動小数点一様乱数で埋めます。 |
| `void Fill(Span<float> destination)` | Fills the specified span with random single-precision floating-point numbers in the same order as repeated calls to `IRandomSource.NextSingle`. / 指定したスパンを、`IRandomSource.NextSingle` の連続呼び出しと同じ順序の単精度浮動小数点一様乱数で埋めます。 |
| `void Fill(Span<byte> destination)` | Fills the specified span with random bytes generated from 64-bit outputs in little-endian order. / 64 ビット出力をリトルエンディアン順に展開して、指定したスパンを乱数バイトで埋めます。 |
| `double NextDouble()` | Returns a random double-precision floating-point number in the half-open interval `[0, 1)`. / 半開区間 `[0, 1)` の倍精度浮動小数点一様乱数を返します。 |
| `double NextDoubleOpen()` | Returns a random double-precision floating-point number in the open interval `(0, 1)`. / 開区間 `(0, 1)` の倍精度浮動小数点一様乱数を返します。 |
| `int NextInt32()` | Returns a non-negative random 32-bit signed integer. / 非負の 32 ビット符号付き一様乱数を返します。 |
| `int NextInt32(int exclusiveMax)` | Returns a non-negative random 32-bit signed integer that is less than the specified maximum. / 指定した上限未満の非負 32 ビット符号付き一様乱数を返します。 |
| `int NextInt32(int inclusiveMin, int exclusiveMax)` | Returns a random 32-bit signed integer within the specified range. / 指定した範囲内の 32 ビット符号付き一様乱数を返します。 |
| `long NextInt64()` | Returns a non-negative random 64-bit signed integer. / 非負の 64 ビット符号付き一様乱数を返します。 |
| `long NextInt64(long exclusiveMax)` | Returns a non-negative random 64-bit signed integer that is less than the specified maximum. / 指定した上限未満の非負 64 ビット符号付き一様乱数を返します。 |
| `long NextInt64(long inclusiveMin, long exclusiveMax)` | Returns a random 64-bit signed integer within the specified range. / 指定した範囲内の 64 ビット符号付き一様乱数を返します。 |
| `float NextSingle()` | Returns a random single-precision floating-point number in the half-open interval `[0, 1)`. / 半開区間 `[0, 1)` の単精度浮動小数点一様乱数を返します。 |
| `uint NextUInt32()` | Returns a random 32-bit unsigned integer. / 32 ビットの符号なし一様乱数を返します。 |
| `uint NextUInt32(uint exclusiveMax)` | Returns a random 32-bit unsigned integer that is less than the specified maximum. / 指定した上限未満の 32 ビット符号なし一様乱数を返します。 |
| `ulong NextUInt64()` | Returns a random 64-bit unsigned integer. / 64 ビットの符号なし一様乱数を返します。 |
| `ulong NextUInt64(ulong exclusiveMax)` | Returns a random 64-bit unsigned integer that is less than the specified maximum. / 指定した上限未満の 64 ビット符号なし一様乱数を返します。 |

## `static class RandomSourceExtensions`

Provides extension methods for uniformly shuffling and generating random permutations with an `IRandomSource`. / `IRandomSource` を用いて有限列を一様にシャッフルしたり、一様なランダム順列を生成したりするための拡張メソッドを提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static void Permutation(this IRandomSource random, Span<int> destination)` | Writes a uniformly random permutation of the integers from `0` to `destination.Length - 1` into the specified span. / `0` から `destination.Length - 1` までの整数の一様な順列を指定したスパンに書き込みます。 |
| `static void Shuffle<T>(this IRandomSource random, Span<T> values)` | Randomly shuffles the elements of a span in place into a uniformly distributed permutation. / スパンの要素をインプレースで一様な順序にシャッフルします。 |

