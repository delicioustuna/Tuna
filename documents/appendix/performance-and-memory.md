# 付録: メモリ割り当ての回避とパフォーマンス

本文のガイドでは読みやすさを優先して、結果を新規に割り当てる呼び出し（`Exp(x)` や `A * B` など）を中心に紹介しました。
この付録では、反復計算・リアルタイム処理・大規模データ処理で GC 負荷とメモリコピーを最小限に抑えるための実践テクニックをまとめます。

## 1. `destination` オーバーロードと `XMath.InPlace` を使う

ホットループ内で `XMath` の新規割り当てオーバーロードや `+` / `*` 演算子を繰り返すと、イテレーションごとにヒープ割り当てが発生します。事前にバッファを確保して末尾引数 `destination` として渡すか、`XMath.InPlace` / 複合代入を使ってください。

```csharp
var buffer = new Vector<double>(n);

for (int iter = 0; iter < 10_000; iter++)
{
    XMath.Multiply(A, x, buffer);      // 割り当てなし
    XMath.Add(buffer, bias, buffer);   // 入力自身を出力先にして上書き加算（または buffer += bias）
    XMath.InPlace.Relu(buffer);        // インプレース活性化
}
```

- 結果を新規に割り当てるオーバーロードと `destination` オーバーロードは、浮動小数点の丸め結果まで完全に一致する仕様です。
- コンテナの加減算やスカラー乗除は `x += y`, `x -= y`, `x *= alpha`, `x /= alpha` でインプレース実行できます。

## 2. ビューによるゼロコピー（転置・部分行列・ブロードキャスト）

- `A.T`（転置）、`A[r0..r1, c0..c1]`（部分行列）、`A.Column(j)` / `A.Row(i)` / `A.Diagonal()`、`v.Broadcast(cols)`、`v.BroadcastRows(rows)` はすべて `readonly ref struct` のビューを返し、**ヒープ割り当て・データコピーを行いません**。
- `XMath.Multiply(A.T, B, C)` のように転置ビューをそのまま渡せるため、転置行列を実体化する必要はありません。
- ネイティブコードや GPU へ渡す場合は、`TryGetContiguousSpan` で列優先に隙間なく並ぶビューの要素をコピーなしの `Span<T>` として取り出せます。
- **列優先の局所性**: `Matrix<T>` は列優先（column-major）です。`A.Column(j)` はメモリ上で連続（ストライド 1）になり SIMD 最適化が最大限に効きます。一方 `A.Row(i)` はストライド `Rows` になります。頻繁に走査する軸を列側に配置（1 列 = 1 点）するとキャッシュ効率が上がります。

## 3. 行列分解オブジェクトの再利用（`Recompute`）

同じサイズ（同じ行数・列数）の行列に対して LU・Cholesky・QR・対称固有値・SVD を繰り返す場合は、作成済みのインスタンスの `Recompute` を呼び出します。Cholesky 分解で正定値でない可能性がある場合は `TryRecompute` を使えます。

```csharp
var chol = K.Cholesky();
var rhs = new Vector<double>(n);
var sol = new Vector<double>(n);

for (int step = 0; step < 1000; step++)
{
    UpdateKernelMatrix(K, step);
    if (!chol.TryRecompute(K))
    {
        break;
    }

    chol.Solve(rhs, sol); // 解の出力先も再利用
}
```

分解オブジェクトと `Solve` の `destination` オーバーロードを組み合わせることで、反復中のヒープ割り当てを実質ゼロにできます。

## 4. ユーザー定義演算のゼロ抽象化オーバーヘッド

独自の要素別関数を適用するとき、`Func<double, double>` デリゲートではなく **構造体演算子**（`IUnaryOperator<T>` / `IStatefulUnaryOperator<T>`）または **`[ElementwiseOperation]` 属性**を使ってください。

- `struct` をジェネリック型引数 `TOperator` として渡すことで、JIT が `Invoke` 呼び出しをインライン展開し、仮想呼び出しやクロージャーのヒープ割り当てを回避できます。
- `[ElementwiseOperation]` を付けたメソッドには演算子構造体も自動生成されるため、手書きのボイラープレートなしで同じ性能が得られます。

## 5. エイリアシング規則に注意する

Tuna は暗黙の一時バッファ確保を行いません。`destination` が入力と重なる場合のルールは次のとおりです。

- **要素別演算**: 完全一致（同じ先頭要素・同じストライド・同じサイズ）のみインプレースとして許可。部分的な重なりは `ArgumentException`。
- **行列積・転置・縮約・要素収集（`Gather`）**: いかなる重なりも `ArgumentException`（`Gather` では `indices` スパンとの重なりも含みます）。必ず入力とは別の出力バッファを用意してください。

## 6. 並列度と決定性の制御

- **スレッド数の制御**: `Tuna.TunaSettings.MaxDegreeOfParallelism` で内部の並列化スレッド上限を設定できます。すでに呼び出し側で `Parallel.For` などの外側並列を行っている場合は、`MaxDegreeOfParallelism = 1` に設定してスレッドの過剰競合（oversubscription）を防ぎます。
- **要素別演算の外側並列化**: 要素別演算、`Map` / `Zip`、および `[ElementwiseOperation]` で生成されるオーバーロードは内部で並列化しません。要素数の多い配列を複数コアで処理したい場合は、配列を連続ブロックのビュー（例: 数千要素単位のスライス）へ分割し、`Parallel.For` で各ブロックに `destination` オーバーロードを適用すると、シングルスレッド実行と結果をビット単位で一致させたまま並列化できます。
- **JIT のウォームアップ**: .NET の階層型コンパイル（Tiered Compilation）により、初回の数百回は最適化前のコードで実行されることがあります。ベンチマークや低遅延用途では、計測や本番処理の前にウォームアップを行ってください。
- **再現性（決定性）**: 配列の要素別演算や総和・平均などの縮約演算は、SIMD 命令セット・スレッド数・OS の C ランタイム実装によらず同じ結果を返す設計としています（BLAS・行列分解・特殊関数などを含めた対象範囲は [再現性の保証範囲](../design/README.md#再現性の保証範囲) を参照してください）。
- **FMA 命令のない CPU**: 一部の関数（指数・対数・三角関数・逆正接など）において、FMA 命令のない CPU（x64 では AVX2 に対応しない世代など）では .NET の `Math`・`MathF` と比べて 1 桁以上遅くなる場合があります。
- **大規模行列の固有値・特異値計算**: 対称固有値分解や特異値分解で固有値・特異値のみが必要な場合は、`computeVectors: false` を指定するとベクトル計算を省くだけでなく高速な縮約経路が自動的に選ばれます。
