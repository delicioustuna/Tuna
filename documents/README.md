# Tuna ドキュメント

**Tuna** は、C# で作成された数値計算のためのライブラリです。
線形代数・特殊関数・疑似乱数 / 準乱数・確率分布・信号処理・連続最適化・数値積分・自動微分が利用できます。

このドキュメントでは、Tuna の構成と使い方をなるべく簡単に把握できるように要点を絞って解説します。
一般的な数学の定義は省略しているため、個々の関数の定義や用途については別途文献を参照してください。

## 名前空間の構成

機能は次の名前空間に分かれています。

| 名前空間 | 主な機能 |
| --- | --- |
| `Tuna`, `Tuna.LinearAlgebra` | ベクトル・行列・テンソル、`XMath`、行列分解・BLAS、特殊関数（`XMath.Special`） |
| `Tuna.RandomSource`, `Tuna.QuasiRandom` | 疑似乱数・準乱数 |
| `Tuna.Statistics.Distributions` | 連続・離散・多変量の確率分布（PDF / CDF / 分位点 / サンプリング）と対数密度の自動微分 |
| `Tuna.SignalProcessing` | FFT・DCT / DST・畳み込み・相関・離散 / 連続ウェーブレット変換 |
| `Tuna.Integration` | 1 次元数値積分・多次元適応積分・準モンテカルロ積分 |
| `Tuna.Optimization` | 勾配法（L-BFGS 等）・確率的勾配法・近接勾配法 |
| `Tuna.Differentiation` | 逆モード自動微分（スカラー・ベクトル・行列・テンソル・行列分解） |

## 注意点

- `Matrix<T>` は列優先（column-major）で、データ点の集合は「次元数 × 点数（1 列 = 1 点）」を基本とします。
- ベクトルを行列へ適用するときは `v.Broadcast(cols)` / `v.BroadcastRows(rows)` で明示的なゼロコピービューを作成する必要があります。
- 一部の `XMath` 関数（`XMath.Convolve` や `VectorNode<T>` の `XMath.Sum` 等）は、`using static Tuna.XMath;` による省略記法では使用できません。`XMath.*` を付けてください。
- `using System.Numerics;` と `using Tuna.LinearAlgebra;` を併用すると `Vector<T>` の名前が衝突します。`using System.Numerics;` を外し、`using Complex = System.Numerics.Complex;` のような型エイリアスを使って回避してください。
- 要素別演算のインプレース処理は部分重複を許容しません。また、行列積・転置・縮約・要素収集についても入力・出力の重複を許容しません。

## 取扱説明書

### 使い方

1. [はじめに（コンテナとビューの基本）](getting-started.md) — `Vector<T>`・`Matrix<T>`・`Tensor<T>` の作成、効率的なビューの利用、`ToString()` による表示、演算子
2. [`XMath` の使い方](xmath.md) — 3 つの呼び出し形式、ビューとブロードキャスト、要素別演算・縮約・数学定数・ユーザー定義演算子
3. [線形代数と行列分解](linear-algebra.md) — `XMath.Solve`、LU / Cholesky / QR / 固有値 / SVD、バッチ演算
4. [`XMath.Special` の使い方](special-functions.md) — 特殊関数の呼び方、高精度計算のための補助メソッド、定義域外の挙動
5. [疑似乱数と準乱数](random.md) — 決定的なシード管理、並列ストリーム、状態保存、Sobol 列

### 機能領域・付録・リファレンス

- [機能領域の概要](feature-areas.md) — 確率分布・信号処理・数値最適化・数値積分・自動微分の入口と最小コード例
- [確率分布の自動微分](distribution-differentiation.md) — 1 変量・多変量分布の対数確率と一括評価（自動微分・勾配なし）
- [付録: メモリ割り当ての回避とパフォーマンス](appendix/performance-and-memory.md) — `destination` オーバーロード、`InPlace`、ビュー、分解の再利用、決定性
- [設計文書](design/README.md) — API 設計、Source Generator、SIMD・並列化・数値安定性などの設計方針
- [API リファレンス一覧](api/README.md) — ビルド済みアセンブリと XML ドキュメントから機械生成された公開 API 一覧
