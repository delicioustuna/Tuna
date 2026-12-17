# 設計文書（`documents/design/`）

このディレクトリには、Tuna の API 設計の背景や、SIMD・BLAS・並列化・数値安定性など複数領域にまたがる設計方針をまとめています。

各機能の使い方や API の一覧は [取扱説明書](../README.md) および [API リファレンス一覧](../api/README.md) を参照してください。

## 目次

- [XMath の API 設計と Source Generator](xmath-and-generators.md) — 3 形式のオーバーロード設計、入れ子クラスと拡張メンバーの命名方針、型推論と Source Generator、エイリアシングの原則、近似計算オプション、定数における浮動小数点の丸め方針
- [線形代数・SIMD・並列化の設計](linear-algebra-and-simd.md) — SIMD 命令セットに依存しない要素演算、ペアワイズ加算による縮約、複素行列積・順序統計量・要素収集の方針、行列分解とスレッド数に依存しない並列化、コンテナと .NET コレクション・外部メモリとの接続
- [特殊関数の設計方針](special-functions.md) — 定義域外と極の扱い、`XMath.Special` の配置設計、倍々精度・引数縮小時の誤差補正・領域分割による精度確保
- [疑似乱数・準乱数の設計](random-and-quasirandom.md) — 非暗号学的・ストリーム分離の原則、PCG64 DXSM / Philox / 制約付き整数分割の設計、Sobol 列の座標設計とスクランブル
- [自動微分の設計](differentiation.md) — テープ構造と世代番号による検証、メモリプーリングと保持上限、自動微分と通常演算の整合性・再現性、行列分解の解析微分
- [信号処理・統計分布の設計](signal-processing-and-statistics.md) — 畳み込み・FFT・ウェーブレットの再現性と精度方針、値型による分布の合成・対数空間での評価・OS に依存しないサンプリング
- [数値積分・最適化の設計](integration-and-optimization.md) — 構造体インターフェースによる JIT 最適化、適応的数値積分と補正加算、勾配法・近接勾配法・確率的最適化の設計方針
