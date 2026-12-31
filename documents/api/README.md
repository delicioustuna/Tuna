# API リファレンス一覧

名前空間ごとの公開型・メンバー一覧です。

> シグネチャに `ReadOnlyVectorSpan<T>`・`ReadOnlyMatrixSpan<T>`・`ReadOnlyTensorSpan<T>`（および書き込み用の `VectorSpan<T>`・`MatrixSpan<T>`・`TensorSpan<T>`）が現れる箇所には、暗黙の型変換により `Vector<T>`・`Matrix<T>`・`Tensor<T>` をそのまま渡せます（ジェネリックメソッドでスカラー引数を併せて渡す場合は、スカラーの型を要素型に合わせるか型引数を明示してください。例: `XMath.Add(v, 1.0)` または `XMath.Add<double>(v, 1)`）。

| 名前空間 | 公開型数 | アセンブリ |
| --- | ---: | --- |
| [`Tuna`](Tuna.md) | 24 | `Tuna` |
| [`Tuna.Differentiation`](Tuna.Differentiation.md) | 19 | `Tuna` |
| [`Tuna.Integration`](Tuna.Integration.md) | 10 | `Tuna` |
| [`Tuna.LinearAlgebra`](Tuna.LinearAlgebra.md) | 31 | `Tuna` |
| [`Tuna.Optimization`](Tuna.Optimization.md) | 6 | `Tuna` |
| [`Tuna.Optimization.Gradient`](Tuna.Optimization.Gradient.md) | 4 | `Tuna` |
| [`Tuna.Optimization.Proximal`](Tuna.Optimization.Proximal.md) | 25 | `Tuna` |
| [`Tuna.Optimization.Stochastic`](Tuna.Optimization.Stochastic.md) | 27 | `Tuna` |
| [`Tuna.QuasiRandom`](Tuna.QuasiRandom.md) | 2 | `Tuna` |
| [`Tuna.RandomSource`](Tuna.RandomSource.md) | 9 | `Tuna` |
| [`Tuna.SignalProcessing`](Tuna.SignalProcessing.md) | 18 | `Tuna` |
| [`Tuna.Statistics.Distributions`](Tuna.Statistics.Distributions.md) | 43 | `Tuna` |
