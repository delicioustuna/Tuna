# `XMath.Special` の使い方

`Tuna.XMath.Special` は、スカラーの特殊関数（ガンマ関数・ベッセル関数・誤差関数など）を提供する静的クラスです。

`XMath.Special.LogGamma(x)` のように呼び出すほか、`using static Tuna.XMath.Special;` を宣言して `LogGamma(x)` のように直接呼び出すこともできます。

## 仕様

### 1. 定義域外・極での振る舞い

実数オーバーロードでは、IEEE 754 および `System.Math` の慣習に従い、定義域外の入力や極に対して例外をスローせず、関数に応じて `double.NaN`・`double.PositiveInfinity`・`double.NegativeInfinity` を返します。

### 2. オーバーフローや桁落ちを避けるメソッドの命名規則

極端な値の引数や確率分布の裾では、値が `double` の範囲を超えてオーバーフローまたは 0 にアンダーフローするため、これを防ぐために用途に応じた以下の派生メソッドを用意しています。

| 接頭辞 / 接尾辞 | 目的 | 例 |
| --- | --- | --- |
| `Log*` | 値の自然対数を直接計算（オーバーフロー・アンダーフロー回避） | `LogGamma`, `LogBinomial`, `LogBesselI`, `LogRegularizedGammaQ`, `NormalLogSf` |
| `*Sf` / `*Q` / `Erfc` | 上側確率・補関数 `1 - F(x)` を桁落ちなく直接計算 | `NormalSf`, `RegularizedGammaQ`, `Erfc` |
| `*Scaled` | 指数増大・減衰因子を除いたスケーリング値 | `BesselIScaled`, `BesselKScaled`, `Erfcx` |
| `Inverse*` | 逆関数（分位点など） | `InverseErf`, `InverseNormalCdf`, `InverseNormalLogSf`, `InverseRegularizedGammaP` |
| `*Zero` | 関数の零点 | `BesselJZero`, `BesselYZero`, `AiryAiZero` |

```csharp
// Gamma(200) は PositiveInfinity にオーバーフローするが、LogGamma(200) なら有限値が得られる
double logG = LogGamma(200);        // ≈ 857.934

// 1 - Erf(6) は桁落ちで 0 になるため、Erfc を使う
double tail = Erfc(6);              // ≈ 2.152e-17

// 標準正規分布の極端な裾: NormalSf(40) は 0 にアンダーフローするが、NormalLogSf(40) とその逆関数なら精度を保てる
double logP = NormalLogSf(40);      // ≈ -804.608
double z = InverseNormalLogSf(logP); // ≈ 40.0

// 変形ベッセル関数 I: 大きな引数では BesselIScaled または LogBesselI を使う
double scaled = BesselIScaled(1, 800); // e^(-x) * I_1(x)
double logI = LogBesselI(1, 800);
```

### 3. 複素数オーバーロード

ガンマ関数や Faddeeva 関数など一部の関数には、`System.Numerics.Complex` を受け取るオーバーロードがあります。`Tuna.LinearAlgebra` と併用する場合は `System.Numerics.Vector<T>` との名前衝突（`CS0104`）を避けるため、`using Complex = System.Numerics.Complex;` を指定してください。

```csharp
using Complex = System.Numerics.Complex;

Complex g = Gamma(new Complex(0.5, 1.0));
Complex w = Faddeeva(new Complex(1.0, 1.0));
```

## 関数の一覧

全関数の一覧は [Tuna API リファレンス (`XMath.Special`)](api/Tuna.md#static-class-xmathspecial) を参照してください。

## ベクトル・行列への適用

`XMath.Special` の各メソッドはスカラー関数のため、ベクトルや行列にまとめて適用したい場合は、次のいずれかを使用してください。

1. **演算子構造体を定義して `XMath.Map` / `XMath.Zip` に渡す**（中間配列を割り当てず高速）
   ```csharp
   Vector<double> lg = XMath.Map<LogGammaOp>(x);
   Vector<double> j1 = XMath.Map(x, new BesselJOp(1.0));

   readonly struct LogGammaOp : IUnaryOperator<double>
   {
       public static double Invoke(double x) => XMath.Special.LogGamma(x);
   }

   readonly struct BesselJOp(double order) : IStatefulUnaryOperator<double>
   {
       public double Invoke(double x) => XMath.Special.BesselJ(order, x);
   }
   ```
2. **`partial` クラス内の `static` メソッドに `[ElementwiseOperation]` を付けてラッパーを自動生成する**（繰り返し使う場合。詳しくは [`XMath` の使い方](xmath.md#ユーザー定義演算子と-source-generator) を参照）
