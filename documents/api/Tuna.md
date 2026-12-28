# Tuna API リファレンス

> `(+N overloads)` は `Vector` / `VectorSpan` / `ReadOnlyVectorSpan` 等のコンテナ・ビュー組み合わせや `double` / `float` 固定型オーバーロードの省略を表します。

## 名前空間と公開型

- [`Tuna`](#tuna) (18 型): [`ElementwiseOperationAttribute`](#class-elementwiseoperationattribute), [`IBinaryOperator<T>`](#interface-ibinaryoperatort), [`IIndexOperator<T>`](#interface-iindexoperatort), [`IPairwiseOperator<T>`](#interface-ipairwiseoperatort), [`IStatefulBinaryOperator<T>`](#interface-istatefulbinaryoperatort), [`IStatefulIndexOperator<T>`](#interface-istatefulindexoperatort), [`IStatefulPairwiseOperator<T>`](#interface-istatefulpairwiseoperatort), [`IStatefulTensorIndexOperator<T>`](#interface-istatefultensorindexoperatort), [`IStatefulTernaryOperator<T>`](#interface-istatefulternaryoperatort), [`IStatefulUnaryOperator<T>`](#interface-istatefulunaryoperatort), [`IStatefulVectorIndexOperator<T>`](#interface-istatefulvectorindexoperatort), [`ITensorIndexOperator<T>`](#interface-itensorindexoperatort), [`ITernaryOperator<T>`](#interface-iternaryoperatort), [`IUnaryOperator<T>`](#interface-iunaryoperatort), [`IVectorIndexOperator<T>`](#interface-ivectorindexoperatort), [`PairwiseOperationAttribute`](#class-pairwiseoperationattribute), [`TunaSettings`](#static-class-tunasettings), [`XMath`](#static-class-xmath)
- [`Tuna.Differentiation`](#tunadifferentiation) (19 型): [`CholeskyDecompositionNode`](#readonly-struct-choleskydecompositionnode), [`DifferentiableOperationContext<T>`](#readonly-ref-struct-differentiableoperationcontextt), [`IDifferentiableOperation<T>`](#interface-idifferentiableoperationt), [`LuDecompositionNode`](#readonly-struct-ludecompositionnode), [`MatrixNode<TElement>`](#readonly-struct-matrixnodetelement), [`MatrixNodeExtensions`](#static-class-matrixnodeextensions), [`Parameter<T>`](#class-parametert), [`ParameterSet<T>`](#class-parametersett), [`QrDecompositionNode`](#readonly-struct-qrdecompositionnode), [`ScalarNode`](#readonly-struct-scalarnode), [`ScalarSetNode<T>`](#readonly-struct-scalarsetnodet), [`SingularValueDecompositionNode`](#readonly-struct-singularvaluedecompositionnode), [`SymmetricEigenDecompositionNode`](#readonly-struct-symmetriceigendecompositionnode), [`Tape`](#class-tape), [`TensorNode<TElement>`](#readonly-struct-tensornodetelement), [`VectorNode<T>`](#readonly-struct-vectornodet), [`VectorSetNode<T>`](#readonly-struct-vectorsetnodet), [`XMathExtensions`](#static-class-xmathextensions), [`XMathSpecialExtensions`](#static-class-xmathspecialextensions)
- [`Tuna.Integration`](#tunaintegration) (10 型): [`Cubature`](#static-class-cubature), [`IIntegrand`](#interface-iintegrand), [`IMultivariateIntegrand`](#interface-imultivariateintegrand), [`IntegrationOptions`](#class-integrationoptions), [`IntegrationResult`](#readonly-struct-integrationresult), [`IntegrationTermination`](#enum-integrationtermination), [`Quadrature`](#static-class-quadrature), [`QuasiMonteCarlo`](#static-class-quasimontecarlo), [`QuasiMonteCarloOptions`](#class-quasimontecarlooptions), [`QuasiMonteCarloResult`](#readonly-struct-quasimontecarloresult)
- [`Tuna.LinearAlgebra`](#tunalinearalgebra) (25 型): [`BatchCholeskyDecomposition`](#class-batchcholeskydecomposition), [`Blas`](#static-class-blas), [`BlasDiagonal`](#enum-blasdiagonal), [`BlasTranspose`](#enum-blastranspose), [`BlasTriangle`](#enum-blastriangle), [`CholeskyDecomposition`](#class-choleskydecomposition), [`DenseExtensions`](#static-class-denseextensions), [`EigenDecomposition`](#class-eigendecomposition), [`LuDecomposition`](#class-ludecomposition), [`Matrix<TElement>`](#class-matrixtelement), [`MatrixSpan<TElement>`](#readonly-ref-struct-matrixspantelement), [`MatrixVectors<TElement>`](#readonly-ref-struct-matrixvectorstelement), [`QrDecomposition`](#class-qrdecomposition), [`ReadOnlyMatrixSpan<TElement>`](#readonly-ref-struct-readonlymatrixspantelement), [`ReadOnlyMatrixVectors<TElement>`](#readonly-ref-struct-readonlymatrixvectorstelement), [`ReadOnlyTensorMatrices<TElement>`](#readonly-ref-struct-readonlytensormatricestelement), [`ReadOnlyTensorSpan<TElement>`](#readonly-ref-struct-readonlytensorspantelement), [`ReadOnlyVectorSpan<T>`](#readonly-ref-struct-readonlyvectorspant), [`SingularValueDecomposition`](#class-singularvaluedecomposition), [`SymmetricEigenDecomposition`](#class-symmetriceigendecomposition), [`Tensor<TElement>`](#class-tensortelement), [`TensorMatrices<TElement>`](#readonly-ref-struct-tensormatricestelement), [`TensorSpan<TElement>`](#readonly-ref-struct-tensorspantelement), [`Vector<T>`](#class-vectort), [`VectorSpan<T>`](#readonly-ref-struct-vectorspant)
- [`Tuna.Optimization`](#tunaoptimization) (6 型): [`FiniteDifferenceGradient`](#class-finitedifferencegradient), [`GradientCheck`](#static-class-gradientcheck), [`IDifferentiableObjectiveFunction`](#interface-idifferentiableobjectivefunction), [`IObjectiveFunction`](#interface-iobjectivefunction), [`MinimizationResult`](#class-minimizationresult), [`MinimizationTermination`](#enum-minimizationtermination)
- [`Tuna.Optimization.Gradient`](#tunaoptimizationgradient) (4 型): [`Lbfgs`](#class-lbfgs), [`LbfgsB`](#class-lbfgsb), [`LbfgsOptions`](#class-lbfgsoptions), [`LineSearchMinimizer`](#abstract-class-linesearchminimizer)
- [`Tuna.Optimization.Proximal`](#tunaoptimizationproximal) (25 型): [`Admm`](#class-admm), [`AdmmOptions`](#class-admmoptions), [`AdmmResult`](#class-admmresult), [`BoxConstraint`](#class-boxconstraint), [`CappedL1Penalty`](#class-cappedl1penalty), [`ElasticNetPenalty`](#class-elasticnetpenalty), [`Fista`](#class-fista), [`FistaOptions`](#class-fistaoptions), [`Gist`](#class-gist), [`GistOptions`](#class-gistoptions), [`GroupLassoPenalty`](#class-grouplassopenalty), [`IAdmmSubproblem`](#interface-iadmmsubproblem), [`IProximalOperator`](#interface-iproximaloperator), [`L1BallConstraint`](#class-l1ballconstraint), [`L1Penalty`](#class-l1penalty), [`L2BallConstraint`](#class-l2ballconstraint), [`L2NormPenalty`](#class-l2normpenalty), [`LeastSquaresObjective`](#class-leastsquaresobjective), [`McpPenalty`](#class-mcppenalty), [`NonNegativeConstraint`](#class-nonnegativeconstraint), [`QuadraticAdmmSubproblem`](#class-quadraticadmmsubproblem), [`QuadraticObjective`](#class-quadraticobjective), [`ScadPenalty`](#class-scadpenalty), [`SimplexConstraint`](#class-simplexconstraint), [`ZeroFunction`](#class-zerofunction)
- [`Tuna.Optimization.Stochastic`](#tunaoptimizationstochastic) (27 型): [`AdaGrad`](#class-adagrad), [`AdaGrad<T>`](#class-adagradt), [`AdaGradOptions`](#class-adagradoptions), [`AdaMax`](#class-adamax), [`AdaMax<T>`](#class-adamaxt), [`AdaMaxOptions`](#class-adamaxoptions), [`Adam`](#class-adam), [`Adam<T>`](#class-adamt), [`AdamOptions`](#class-adamoptions), [`CosineAnnealingSchedule`](#class-cosineannealingschedule), [`ExponentialDecaySchedule`](#class-exponentialdecayschedule), [`ILearningRateSchedule`](#interface-ilearningrateschedule), [`InverseTimeDecaySchedule`](#class-inversetimedecayschedule), [`LinearWarmupSchedule`](#class-linearwarmupschedule), [`NAdam`](#class-nadam), [`NAdam<T>`](#class-nadamt), [`NAdamOptions`](#class-nadamoptions), [`RmsProp`](#class-rmsprop), [`RmsProp<T>`](#class-rmspropt), [`RmsPropOptions`](#class-rmspropoptions), [`StepDecaySchedule`](#class-stepdecayschedule), [`StochasticGradientDescent`](#class-stochasticgradientdescent), [`StochasticGradientDescent<T>`](#class-stochasticgradientdescentt), [`StochasticGradientDescentOptions`](#class-stochasticgradientdescentoptions), [`StochasticGradientOptimizer`](#abstract-class-stochasticgradientoptimizer), [`StochasticGradientOptimizer<T>`](#abstract-class-stochasticgradientoptimizert), [`StochasticGradientOptions`](#abstract-class-stochasticgradientoptions)
- [`Tuna.QuasiRandom`](#tunaquasirandom) (2 型): [`IPointSequence`](#interface-ipointsequence), [`SobolSequence`](#class-sobolsequence)
- [`Tuna.RandomSource`](#tunarandomsource) (9 型): [`BoundedCompositionSampler`](#class-boundedcompositionsampler), [`IRandomSource`](#interface-irandomsource), [`Pcg64DxsmRandom`](#class-pcg64dxsmrandom), [`Pcg64DxsmState`](#readonly-struct-pcg64dxsmstate), [`Philox4x32Block`](#readonly-struct-philox4x32block), [`Philox4x32Random`](#class-philox4x32random), [`Philox4x32State`](#readonly-struct-philox4x32state), [`RandomGenerator`](#abstract-class-randomgenerator), [`RandomSourceExtensions`](#static-class-randomsourceextensions)
- [`Tuna.SignalProcessing`](#tunasignalprocessing) (17 型): [`ContinuousWavelet`](#abstract-class-continuouswavelet), [`ConvolutionMethod`](#enum-convolutionmethod), [`ConvolutionMode`](#enum-convolutionmode), [`DiscreteWavelet`](#class-discretewavelet), [`Fourier`](#static-class-fourier), [`FourierNormalization`](#enum-fouriernormalization), [`FourierPlan`](#class-fourierplan), [`RealFourierPlan`](#class-realfourierplan), [`WaveletBoundary`](#enum-waveletboundary), [`WaveletDecomposition`](#class-waveletdecomposition), [`WaveletDecomposition2D`](#class-waveletdecomposition2d), [`WaveletPacketTree`](#class-waveletpackettree), [`WaveletPadding`](#enum-waveletpadding), [`WaveletShrinkage`](#enum-waveletshrinkage), [`WaveletThresholdRule`](#enum-waveletthresholdrule), [`Wavelets`](#static-class-wavelets), [`XMathExtensions`](#static-class-xmathextensions-1)
- [`Tuna.Statistics.Distributions`](#tunastatisticsdistributions) (43 型): [`BernoulliDistribution`](#readonly-struct-bernoullidistribution), [`BetaDistribution`](#readonly-struct-betadistribution), [`BinomialDistribution`](#readonly-struct-binomialdistribution), [`CategoricalDistribution`](#class-categoricaldistribution), [`CauchyDistribution`](#readonly-struct-cauchydistribution), [`ChiSquaredDistribution`](#readonly-struct-chisquareddistribution), [`DirichletDistribution`](#class-dirichletdistribution), [`DirichletMultinomialDistribution`](#class-dirichletmultinomialdistribution), [`DiscreteUniformDistribution`](#readonly-struct-discreteuniformdistribution), [`DistributionParameterOutOfRangeException`](#class-distributionparameteroutofrangeexception), [`ExponentialDistribution`](#readonly-struct-exponentialdistribution), [`FDistribution`](#readonly-struct-fdistribution), [`GammaDistribution`](#readonly-struct-gammadistribution), [`GeometricDistribution`](#readonly-struct-geometricdistribution), [`GumbelDistribution`](#readonly-struct-gumbeldistribution), [`IContinuousDistribution`](#interface-icontinuousdistribution), [`IDiscreteDistribution`](#interface-idiscretedistribution), [`IMatrixContinuousDistribution`](#interface-imatrixcontinuousdistribution), [`IMultivariateContinuousDistribution`](#interface-imultivariatecontinuousdistribution), [`IMultivariateDiscreteDistribution`](#interface-imultivariatediscretedistribution), [`IUnivariateDistribution<TValue>`](#interface-iunivariatedistributiontvalue), [`InverseGammaDistribution`](#readonly-struct-inversegammadistribution), [`InverseWishartDistribution`](#class-inversewishartdistribution), [`LaplaceDistribution`](#readonly-struct-laplacedistribution), [`LkjCorrelationDistribution`](#class-lkjcorrelationdistribution), [`LocationScaleDistribution<TDistribution>`](#readonly-struct-locationscaledistributiontdistribution), [`LogNormalDistribution`](#readonly-struct-lognormaldistribution), [`LogisticDistribution`](#readonly-struct-logisticdistribution), [`MatrixNormalDistribution`](#class-matrixnormaldistribution), [`MultinomialDistribution`](#class-multinomialdistribution), [`MultivariateDistributionExtensions`](#static-class-multivariatedistributionextensions), [`MultivariateNormalDistribution`](#class-multivariatenormaldistribution), [`MultivariateStudentTDistribution`](#class-multivariatestudenttdistribution), [`NegativeBinomialDistribution`](#readonly-struct-negativebinomialdistribution), [`NegativeMultinomialDistribution`](#class-negativemultinomialdistribution), [`NormalDistribution`](#readonly-struct-normaldistribution), [`PoissonDistribution`](#readonly-struct-poissondistribution), [`ScalarSet<T>`](#readonly-ref-struct-scalarsett), [`StudentTDistribution`](#readonly-struct-studenttdistribution), [`TruncatedDistribution<TDistribution>`](#readonly-struct-truncateddistributiontdistribution), [`UniformDistribution`](#readonly-struct-uniformdistribution), [`WeibullDistribution`](#readonly-struct-weibulldistribution), [`WishartDistribution`](#class-wishartdistribution)

## Tuna

### `class ElementwiseOperationAttribute`

Generates elementwise vector and matrix overloads and a corresponding operator struct for a scalar method. / スカラーメソッドに対して、ベクトル・行列向けの要素ごとのオーバーロードと対応する演算子構造体を生成します。

- 継承・実装: `Attribute`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ElementwiseOperationAttribute()` | Initializes a new instance of the `ElementwiseOperationAttribute` class. / `ElementwiseOperationAttribute` の新しいインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `string Derivative { get; set; }` | Gets or sets the derivative method name for a single-input operation. / 単一入力の演算に対応する導関数のメソッド名を取得または設定します。 |
| `string OperatorContainer { get; set; }` | Gets or sets the name of a nested static partial class in which to place the generated operator struct. / 生成する演算子構造体を配置する入れ子の `public static partial` クラス名を取得または設定します。 |
| `string OperatorName { get; set; }` | Gets or sets the name of the generated operator struct. / 生成する演算子構造体の名前を取得または設定します。 |
| `string[] Over { get; set; }` | Gets or sets the names of 1 to 3 parameters to iterate elementwise. / 要素ごとに反復する 1〜3 個の引数名を取得または設定します。 |
| `string[] PartialDerivatives { get; set; }` | Gets or sets the partial derivative method names for two or three inputs in `Over` order. / 2 個または 3 個の入力に対応する偏微分のメソッド名を `Over` の指定順で取得または設定します。 |

### `interface IBinaryOperator<T>`

Represents a stateless binary elementwise operator. / 状態を持たない2引数の要素ごと演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static T Invoke(T x, T y)` | Applies the operator to a pair of elements. / 2つの要素に演算を適用します。 |

### `interface IIndexOperator<T>`

Represents a stateless operator that computes a matrix element from its row and column indices. / 行と列のインデックスから行列の要素を計算する、状態を持たない演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static T Invoke(int row, int column)` | Computes the element at the specified zero-based row and column indices. / 指定した 0 始まりの行・列インデックスに対応する要素を計算します。 |

### `interface IPairwiseOperator<T>`

Represents a stateless operator that maps two column vectors to a scalar (such as a distance or kernel function). / 2つの列ベクトルから1つのスカラー値を計算する、状態を持たない演算（距離関数やカーネル関数など）を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static T Invoke(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)` | Applies the operator to a pair of vectors. / 2つのベクトルに演算を適用します。 |

### `interface IStatefulBinaryOperator<T>`

Represents a stateful binary elementwise operator. / 状態（係数など）を持つ2引数の要素ごと演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `T Invoke(T x, T y)` | Applies the operator to a pair of elements. / 2つの要素に演算を適用します。 |

### `interface IStatefulIndexOperator<T>`

Represents a stateful operator that computes a matrix element from its row and column indices. / 状態（係数や節点情報など）を持ち、行と列のインデックスから行列の要素を計算する演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `T Invoke(int row, int column)` | Computes the element at the specified zero-based row and column indices. / 指定した 0 始まりの行・列インデックスに対応する要素を計算します。 |

### `interface IStatefulPairwiseOperator<T>`

Represents a stateful operator that maps two column vectors to a scalar. / 状態（長さ尺度など）を持ち、2つの列ベクトルから1つのスカラー値を計算する演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `T Invoke(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)` | Applies the operator to a pair of vectors. / 2つのベクトルに演算を適用します。 |

### `interface IStatefulTensorIndexOperator<T>`

Represents a stateful operator that computes a tensor element from its multi-dimensional indices. / 状態を持ち、全軸のインデックスからテンソルの要素を計算する演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `T Invoke(ReadOnlySpan<int> indices)` | Computes the element at the specified zero-based indices. / 指定した 0 始まりの全軸インデックスに対応する要素を計算します。 |

### `interface IStatefulTernaryOperator<T>`

Represents a stateful ternary elementwise operator. / 状態（係数など）を持つ3引数の要素ごと演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `T Invoke(T x, T y, T z)` | Applies the operator to three elements. / 3つの要素に演算を適用します。 |

### `interface IStatefulUnaryOperator<T>`

Represents a stateful unary elementwise operator. / 状態（係数など）を持つ1引数の要素ごと演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `T Invoke(T x)` | Applies the operator to a single element. / 1つの要素に演算を適用します。 |

### `interface IStatefulVectorIndexOperator<T>`

Represents a stateful operator that computes a vector element from its index. / 状態を持ち、インデックスからベクトルの要素を計算する演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `T Invoke(int index)` | Computes the element at the specified zero-based index. / 指定した 0 始まりのインデックスに対応する要素を計算します。 |

### `interface ITensorIndexOperator<T>`

Represents a stateless operator that computes a tensor element from its multi-dimensional indices. / 全軸のインデックスからテンソルの要素を計算する、状態を持たない演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static T Invoke(ReadOnlySpan<int> indices)` | Computes the element at the specified zero-based indices. / 指定した 0 始まりの全軸インデックスに対応する要素を計算します。 |

### `interface ITernaryOperator<T>`

Represents a stateless ternary elementwise operator. / 状態を持たない3引数の要素ごと演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static T Invoke(T x, T y, T z)` | Applies the operator to three elements. / 3つの要素に演算を適用します。 |

### `interface IUnaryOperator<T>`

Represents a stateless unary elementwise operator. / 状態を持たない1引数の要素ごと演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static T Invoke(T x)` | Applies the operator to a single element. / 1つの要素に演算を適用します。 |

### `interface IVectorIndexOperator<T>`

Represents a stateless operator that computes a vector element from its index. / インデックスからベクトルの要素を計算する、状態を持たない演算を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static T Invoke(int index)` | Computes the element at the specified zero-based index. / 指定した 0 始まりのインデックスに対応する要素を計算します。 |

### `class PairwiseOperationAttribute`

Generates pairwise matrix overloads and a corresponding operator struct for a two-vector scalar method. / 2つのベクトルからスカラーを返すメソッドに対して、行列の列ペアごとのオーバーロードと対応する演算子構造体を生成します。

- 継承・実装: `Attribute`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `PairwiseOperationAttribute()` | Initializes a new instance of the `PairwiseOperationAttribute` class. / `PairwiseOperationAttribute` の新しいインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `string OperatorContainer { get; set; }` | Gets or sets the name of a nested static partial class in which to place the generated operator struct. / 生成する演算子構造体を配置する入れ子クラス名を取得または設定します。 |
| `string OperatorName { get; set; }` | Gets or sets the name of the generated operator struct. / 生成する演算子構造体の名前を取得または設定します。 |

### `static class TunaSettings`

Provides process-wide execution settings shared by all Tuna operations. / Tuna の演算全体に共通する、プロセス単位の実行設定を提供します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `static int MaxDegreeOfParallelism { get; set; }` | Gets or sets the maximum number of threads used by a single operation. / 1 回の演算で使用する最大スレッド数を取得または設定します。 |

### `static class XMath`

Provides scalar elementary functions and numerical operations for vectors, matrices, and tensors. / スカラーの初等関数およびベクトル・行列・テンソル向けの数値演算を提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static T Abs<T>(T x)` | Computes the absolute value `\|x\|`. / 絶対値 `\|x\|` を計算します。 |
| `static Vector<T> Abs<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Abs` elementwise to the input vector and returns a new vector. / `Abs` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Abs<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Abs` elementwise to the input matrix and returns a new matrix. / `Abs` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Abs<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Abs` elementwise to the input vector, writes the result to `destination`, and returns it. / `Abs` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Abs<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Abs` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Abs` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static Tensor<T> Add<T>(ReadOnlyTensorSpan<T> x, ReadOnlyTensorSpan<T> y)  (+2 overloads)` | Computes the elementwise sum `X[k] + Y[k]` of two tensors. / 2つのテンソルの要素ごとの和 `X[k] + Y[k]` を計算します。 |
| `static Vector<T> Add<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Computes the elementwise sum `x + y` of two vectors. / 2つのベクトルの要素ごとの和 `x + y` を計算します。 |
| `static Matrix<T> Add<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Computes the elementwise sum `x + y` of two matrices. / 2つの行列の要素ごとの和 `x + y` を計算します。 |
| `static Vector<T> Add<T>(ReadOnlyVectorSpan<T> x, T scalar)` | Adds a scalar to every element of a vector (`x + scalar`). / ベクトルの全要素にスカラーを加算します（`x + scalar`）。 |
| `static Matrix<T> Add<T>(ReadOnlyMatrixSpan<T> x, T scalar)` | Adds a scalar to every element of a matrix (`x + scalar`). / 行列の全要素にスカラーを加算します（`x + scalar`）。 |
| `static TensorSpan<T> Add<T>(ReadOnlyTensorSpan<T> x, ReadOnlyTensorSpan<T> y, TensorSpan<T> destination)  (+2 overloads)` | Computes the elementwise sum `X[k] + Y[k]` of two tensors and writes the result to `destination`. / 2つのテンソルの要素ごとの和 `X[k] + Y[k]` を計算し、`destination` に書き込みます。 |
| `static VectorSpan<T> Add<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Computes the elementwise sum `x + y` of two vectors and writes the result to `destination`. / 2つのベクトルの要素ごとの和 `x + y` を計算し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Add<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Computes the elementwise sum `x + y` of two matrices and writes the result to `destination`. / 2つの行列の要素ごとの和 `x + y` を計算し、`destination` に書き込みます。 |
| `static VectorSpan<T> Add<T>(ReadOnlyVectorSpan<T> x, T scalar, VectorSpan<T> destination)` | Adds a scalar to every element of a vector and writes the result to `destination`. / ベクトルの全要素にスカラーを加算し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Add<T>(ReadOnlyMatrixSpan<T> x, T scalar, MatrixSpan<T> destination)` | Adds a scalar to every element of a matrix and writes the result to `destination`. / 行列の全要素にスカラーを加算し、`destination` に書き込みます。 |
| `static int[] ArgSort<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Returns the zero-based indices that would sort `x` in ascending order. / `x` を昇順に並べ替えるための 0 始まりのインデックス配列を返します。 |
| `static Span<int> ArgSort<T>(ReadOnlyVectorSpan<T> x, Span<int> destination)  (+2 overloads)` | Computes the zero-based indices that would sort `x` in ascending order and writes them to `destination`. / `x` を昇順に並べ替える 0 始まりのインデックスを計算し、`destination` に書き込みます。 |
| `static T Atan<T>(T x)` | Computes the inverse tangent `atan(x)`. / 逆正接 `atan(x)` を計算します。 |
| `static Vector<T> Atan<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Atan` elementwise to the input vector and returns a new vector. / `Atan` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Atan<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Atan` elementwise to the input matrix and returns a new matrix. / `Atan` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Atan<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Atan` elementwise to the input vector, writes the result to `destination`, and returns it. / `Atan` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Atan<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Atan` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Atan` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Atan2<T>(T y, T x)` | Computes the angle `atan2(y, x)` of the point `(x, y)` from the positive x-axis. / 点 `(x, y)` の x 軸の正の向きからの角度 `atan2(y, x)` を計算します。 |
| `static Vector<T> Atan2<T>(T y, ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Atan2` elementwise to the input vector and returns a new vector. / `Atan2` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Atan2<T>(T y, ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Atan2` elementwise to the input matrix and returns a new matrix. / `Atan2` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static Vector<T> Atan2<T>(ReadOnlyVectorSpan<T> y, T x)  (+2 overloads)` | Applies `Atan2` elementwise to the input vector and returns a new vector. / `Atan2` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Atan2<T>(ReadOnlyMatrixSpan<T> y, T x)  (+2 overloads)` | Applies `Atan2` elementwise to the input matrix and returns a new matrix. / `Atan2` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static Vector<T> Atan2<T>(ReadOnlyVectorSpan<T> y, ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Atan2` elementwise to the input vector and returns a new vector. / `Atan2` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Atan2<T>(ReadOnlyMatrixSpan<T> y, ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Atan2` elementwise to the input matrix and returns a new matrix. / `Atan2` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Atan2<T>(T y, ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Atan2` elementwise to the input vector, writes the result to `destination`, and returns it. / `Atan2` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Atan2<T>(T y, ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Atan2` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Atan2` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Atan2<T>(ReadOnlyVectorSpan<T> y, T x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Atan2` elementwise to the input vector, writes the result to `destination`, and returns it. / `Atan2` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Atan2<T>(ReadOnlyMatrixSpan<T> y, T x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Atan2` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Atan2` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Atan2<T>(ReadOnlyVectorSpan<T> y, ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Atan2` elementwise to the input vector, writes the result to `destination`, and returns it. / `Atan2` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Atan2<T>(ReadOnlyMatrixSpan<T> y, ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Atan2` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Atan2` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static double CholeskyLogDeterminant(ReadOnlyMatrixSpan<double> a)` | Computes the natural logarithm of the determinant of a symmetric positive definite matrix. / 対称正定値行列の行列式の自然対数を計算します。 |
| `static T Clamp<T>(T x, T min, T max)` | Clamps `x` to the inclusive range `[min, max]`. / `x` を閉区間 `[min, max]` に収めます。 |
| `static Vector<T> Clamp<T>(ReadOnlyVectorSpan<T> x, T min, T max)  (+2 overloads)` | Applies `Clamp` elementwise to the input vector and returns a new vector. / `Clamp` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Clamp<T>(ReadOnlyMatrixSpan<T> x, T min, T max)  (+2 overloads)` | Applies `Clamp` elementwise to the input matrix and returns a new matrix. / `Clamp` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Clamp<T>(ReadOnlyVectorSpan<T> x, T min, T max, VectorSpan<T> destination)  (+2 overloads)` | Applies `Clamp` elementwise to the input vector, writes the result to `destination`, and returns it. / `Clamp` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Clamp<T>(ReadOnlyMatrixSpan<T> x, T min, T max, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Clamp` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Clamp` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static int[] ColumnIndexOfMax<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Returns the zero-based row index of the first maximum element in each column of a matrix. / 行列の各列について、最大値を持つ最初の要素の行インデックスを返します。 |
| `static Span<int> ColumnIndexOfMax<T>(ReadOnlyMatrixSpan<T> x, Span<int> destination)  (+2 overloads)` | Computes the zero-based row index of the first maximum element in each column of a matrix and writes the result to `destination`. / 行列の各列で最大値を持つ最初の要素の行インデックスを計算し、`destination` に書き込みます。 |
| `static int[] ColumnIndexOfMin<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Returns the zero-based row index of the first minimum element in each column of a matrix. / 行列の各列について、最小値を持つ最初の要素の行インデックスを返します。 |
| `static Span<int> ColumnIndexOfMin<T>(ReadOnlyMatrixSpan<T> x, Span<int> destination)  (+2 overloads)` | Computes the zero-based row index of the first minimum element in each column of a matrix and writes the result to `destination`. / 行列の各列で最小値を持つ最初の要素の行インデックスを計算し、`destination` に書き込みます。 |
| `static Matrix<T> ColumnLogSoftmax<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the log-softmax independently for each column of a matrix. / 行列の各列ごとに対数ソフトマックスを計算します。 |
| `static MatrixSpan<T> ColumnLogSoftmax<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Computes the log-softmax independently for each column of a matrix and writes the result to `destination`. / 行列の各列ごとに対数ソフトマックスを計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnLogSumExp<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the log-sum-exp `ln Σ exp` of each column in a matrix. / 行列の各列の `ln Σ exp` を計算します。 |
| `static VectorSpan<T> ColumnLogSumExp<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the log-sum-exp `ln Σ exp` of each column in a matrix and writes the result to `destination`. / 行列の各列の `ln Σ exp` を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnMax<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the maximum element of each column in a matrix. / 行列の各列の最大値を計算します。 |
| `static VectorSpan<T> ColumnMax<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the maximum element of each column in a matrix and writes the result to `destination`. / 行列の各列の最大値を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnMax<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the maximum element of each column in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各列の最大値を計算します。 |
| `static VectorSpan<T> ColumnMax<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the maximum element of each column in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各列の最大値を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnMeans<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the arithmetic mean of each column in a matrix. / 行列の各列の算術平均を計算します。 |
| `static VectorSpan<T> ColumnMeans<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the arithmetic mean of each column in a matrix and writes the result to `destination`. / 行列の各列の算術平均を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnMeans<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the arithmetic mean of each column in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各列の算術平均を計算します。 |
| `static VectorSpan<T> ColumnMeans<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the arithmetic mean of each column in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各列の算術平均を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnMedians<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the median of each column in a matrix. / 行列の各列の中央値を計算します。 |
| `static VectorSpan<T> ColumnMedians<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the median of each column in a matrix and writes the result to `destination`. / 行列の各列の中央値を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnMedians<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the median of each column in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各列の中央値を計算します。 |
| `static VectorSpan<T> ColumnMedians<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the median of each column in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各列の中央値を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnMin<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the minimum element of each column in a matrix. / 行列の各列の最小値を計算します。 |
| `static VectorSpan<T> ColumnMin<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the minimum element of each column in a matrix and writes the result to `destination`. / 行列の各列の最小値を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnMin<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the minimum element of each column in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各列の最小値を計算します。 |
| `static VectorSpan<T> ColumnMin<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the minimum element of each column in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各列の最小値を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnNorms<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the Euclidean (L2) norm of each column in a matrix. / 行列の各列のユークリッドノルムを計算します。 |
| `static VectorSpan<T> ColumnNorms<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the Euclidean (L2) norm of each column in a matrix and writes the result to `destination`. / 行列の各列のユークリッドノルムを計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnQuantiles<T>(ReadOnlyMatrixSpan<T> x, double probability)  (+2 overloads)` | Computes the quantile of each column in a matrix. / 行列の各列の分位点を計算します。 |
| `static VectorSpan<T> ColumnQuantiles<T>(ReadOnlyMatrixSpan<T> x, double probability, VectorSpan<T> destination)  (+2 overloads)` | Computes the quantile of each column in a matrix and writes the result to `destination`. / 行列の各列の分位点を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnQuantiles<T>(ReadOnlyMatrixSpan<T> x, double probability, bool ignoreNaN)  (+2 overloads)` | Computes the quantile of each column in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各列の分位点を計算します。 |
| `static VectorSpan<T> ColumnQuantiles<T>(ReadOnlyMatrixSpan<T> x, double probability, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the quantile of each column in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各列の分位点を計算し、`destination` に書き込みます。 |
| `static Matrix<T> ColumnSoftmax<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the softmax distribution independently for each column of a matrix. / 行列の各列ごとにソフトマックス分布を計算します。 |
| `static MatrixSpan<T> ColumnSoftmax<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Computes the softmax distribution independently for each column of a matrix and writes the result to `destination`. / 行列の各列ごとにソフトマックス分布を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnStandardDeviations<T>(ReadOnlyMatrixSpan<T> x, int correction)  (+2 overloads)` | Computes the standard deviation of each column in a matrix. / 行列の各列の標準偏差を計算します。 |
| `static VectorSpan<T> ColumnStandardDeviations<T>(ReadOnlyMatrixSpan<T> x, int correction, VectorSpan<T> destination)  (+2 overloads)` | Computes the standard deviation of each column in a matrix and writes the result to `destination`. / 行列の各列の標準偏差を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnSums<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the sum of each column in a matrix. / 行列の各列の総和を計算します。 |
| `static VectorSpan<T> ColumnSums<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the sum of each column in a matrix and writes the result to `destination`. / 行列の各列の総和を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnSums<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the sum of each column in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各列の総和を計算します。 |
| `static VectorSpan<T> ColumnSums<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the sum of each column in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各列の総和を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnSumsOfSquares<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the sum of squares of each column in a matrix. / 行列の各列の平方和を計算します。 |
| `static VectorSpan<T> ColumnSumsOfSquares<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the sum of squares of each column in a matrix and writes the result to `destination`. / 行列の各列の平方和を計算し、`destination` に書き込みます。 |
| `static Vector<T> ColumnVariances<T>(ReadOnlyMatrixSpan<T> x, int correction)  (+2 overloads)` | Computes the variance of each column in a matrix. / 行列の各列の分散を計算します。 |
| `static VectorSpan<T> ColumnVariances<T>(ReadOnlyMatrixSpan<T> x, int correction, VectorSpan<T> destination)  (+2 overloads)` | Computes the variance of each column in a matrix and writes the result to `destination`. / 行列の各列の分散を計算し、`destination` に書き込みます。 |
| `static T Cos<T>(T x)` | Computes the cosine `cos(x)`. / 余弦 `cos(x)` を計算します。 |
| `static Vector<T> Cos<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Cos` elementwise to the input vector and returns a new vector. / `Cos` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Cos<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Cos` elementwise to the input matrix and returns a new matrix. / `Cos` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Cos<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Cos` elementwise to the input vector, writes the result to `destination`, and returns it. / `Cos` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Cos<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Cos` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Cos` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static Vector<T> Cross<T>(ReadOnlyVectorSpan<T> u, ReadOnlyVectorSpan<T> v)  (+2 overloads)` | Computes the cross product `u × v` of two three-dimensional vectors. / 2 つの 3 次元ベクトルの外積 `u × v` を計算します。 |
| `static VectorSpan<T> Cross<T>(ReadOnlyVectorSpan<T> u, ReadOnlyVectorSpan<T> v, VectorSpan<T> destination)  (+2 overloads)` | Writes the cross product `u × v` to `destination`. / 外積 `u × v` を `destination` に書き込みます。 |
| `static T Distance<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Computes the Euclidean distance `√Σᵢ (xᵢ − yᵢ)²` between two vectors without undue intermediate overflow or underflow. / 途中のオーバーフローやアンダーフローを回避して、2点間のユークリッド距離 `√Σᵢ (xᵢ − yᵢ)²` を計算します。 |
| `static Matrix<T> Distance<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Applies `Distance` to every pair of columns of the input matrices (`result[i, j]` corresponds to column i and column j) and returns a new matrix. / `Distance` を入力行列の列の組ごとに適用し（`result[i, j]` は列 i と列 j の値）、新しい行列を返します。 |
| `static MatrixSpan<T> Distance<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Distance` to every pair of columns of the input matrices (`result[i, j]` corresponds to column i and column j), writes the result to `destination`, and returns it. / `Distance` を入力行列の列の組ごとに適用し（`result[i, j]` は列 i と列 j の値）、結果を `destination` に書き込んで返します。 |
| `static Tensor<T> Divide<T>(ReadOnlyTensorSpan<T> x, ReadOnlyTensorSpan<T> y)  (+2 overloads)` | Computes the elementwise quotient of two tensors. / 2つのテンソルの要素ごとの商を計算します。 |
| `static Tensor<T> Divide<T>(ReadOnlyTensorSpan<T> x, T scalar)  (+2 overloads)` | Divides each element of a tensor by a scalar. / テンソルの各要素をスカラーで割ります。 |
| `static T Divide<T>(T x, T y)` | Computes the quotient `x / y`. / 商 `x / y` を計算します。 |
| `static Vector<T> Divide<T>(ReadOnlyVectorSpan<T> x, T y)  (+2 overloads)` | Applies `Divide` elementwise to the input vector and returns a new vector. / `Divide` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Divide<T>(ReadOnlyMatrixSpan<T> x, T y)  (+2 overloads)` | Applies `Divide` elementwise to the input matrix and returns a new matrix. / `Divide` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static Vector<T> Divide<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Applies `Divide` elementwise to the input vector and returns a new vector. / `Divide` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Divide<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Applies `Divide` elementwise to the input matrix and returns a new matrix. / `Divide` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static TensorSpan<T> Divide<T>(ReadOnlyTensorSpan<T> x, ReadOnlyTensorSpan<T> y, TensorSpan<T> destination)  (+2 overloads)` | Divides two tensors elementwise and writes the result to `destination`. / 2つのテンソルを要素ごとに除算し、結果を `destination` に書き込みます。 |
| `static TensorSpan<T> Divide<T>(ReadOnlyTensorSpan<T> x, T scalar, TensorSpan<T> destination)  (+2 overloads)` | Divides each element of a tensor by a scalar and writes the result to `destination`. / テンソルの各要素をスカラーで割り、結果を `destination` に書き込みます。 |
| `static VectorSpan<T> Divide<T>(ReadOnlyVectorSpan<T> x, T y, VectorSpan<T> destination)  (+2 overloads)` | Applies `Divide` elementwise to the input vector, writes the result to `destination`, and returns it. / `Divide` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Divide<T>(ReadOnlyMatrixSpan<T> x, T y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Divide` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Divide` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Divide<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Applies `Divide` elementwise to the input vector, writes the result to `destination`, and returns it. / `Divide` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Divide<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Divide` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Divide` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Dot<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Computes the dot product `Σ x[i]·y[i]` of two vectors. / 2つのベクトルの内積 `Σ x[i]·y[i]` を計算します。 |
| `static T Elu<T>(T x, T alpha)` | Computes the exponential linear unit (`x` if `x > 0`, otherwise `alpha · (eˣ - 1)`). / ELU（`x > 0` のとき `x`、それ以外は `alpha · (eˣ - 1)`）を計算します。 |
| `static Vector<T> Elu<T>(ReadOnlyVectorSpan<T> x, T alpha)  (+2 overloads)` | Applies `Elu` elementwise to the input vector and returns a new vector. / `Elu` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Elu<T>(ReadOnlyMatrixSpan<T> x, T alpha)  (+2 overloads)` | Applies `Elu` elementwise to the input matrix and returns a new matrix. / `Elu` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Elu<T>(ReadOnlyVectorSpan<T> x, T alpha, VectorSpan<T> destination)  (+2 overloads)` | Applies `Elu` elementwise to the input vector, writes the result to `destination`, and returns it. / `Elu` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Elu<T>(ReadOnlyMatrixSpan<T> x, T alpha, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Elu` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Elu` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static Matrix<T> Embedding<T>(ReadOnlyMatrixSpan<T> table, ReadOnlySpan<int> indices)  (+2 overloads)` | Returns a new matrix whose columns are the columns of an embedding table at the specified indices. / 埋め込みテーブルから指定したインデックスの列を集めた新しい行列を返します。 |
| `static MatrixSpan<T> Embedding<T>(ReadOnlyMatrixSpan<T> table, ReadOnlySpan<int> indices, MatrixSpan<T> destination)  (+2 overloads)` | Copies the columns of an embedding table at the specified indices to `destination`. / 埋め込みテーブルから指定したインデックスの列を集め、`destination` に書き込みます。 |
| `static T Exp<T>(T x)` | Computes the exponential `eˣ`. / 指数関数 `eˣ` を計算します。 |
| `static Vector<T> Exp<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the elementwise exponential `exp(x)` of a vector. / ベクトルの要素ごとの指数関数 `exp(x)` を計算します。 |
| `static Matrix<T> Exp<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the elementwise exponential `exp(x)` of a matrix. / 行列の要素ごとの指数関数 `exp(x)` を計算します。 |
| `static Vector<T> Exp<T>(ReadOnlyVectorSpan<T> x, bool approximate)  (+2 overloads)` | Computes the elementwise exponential `exp(x)` of a vector, optionally using a fast approximation for `Single`. / ベクトルの要素ごとの指数関数 `exp(x)` を計算します（`Single` では高速な近似式を選択可能）。 |
| `static Matrix<T> Exp<T>(ReadOnlyMatrixSpan<T> x, bool approximate)  (+2 overloads)` | Computes the elementwise exponential `exp(x)` of a matrix, optionally using a fast approximation for `Single`. / 行列の要素ごとの指数関数 `exp(x)` を計算します（`Single` では高速な近似式を選択可能）。 |
| `static VectorSpan<T> Exp<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the elementwise exponential `exp(x)` of a vector and writes the result to `destination`. / ベクトルの要素ごとの指数関数 `exp(x)` を計算し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Exp<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Computes the elementwise exponential `exp(x)` of a matrix and writes the result to `destination`. / 行列の要素ごとの指数関数 `exp(x)` を計算し、`destination` に書き込みます。 |
| `static VectorSpan<T> Exp<T>(ReadOnlyVectorSpan<T> x, bool approximate, VectorSpan<T> destination)  (+2 overloads)` | Computes the elementwise exponential `exp(x)` of a vector and writes the result to `destination`. / ベクトルの要素ごとの指数関数 `exp(x)` を計算し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Exp<T>(ReadOnlyMatrixSpan<T> x, bool approximate, MatrixSpan<T> destination)  (+2 overloads)` | Computes the elementwise exponential `exp(x)` of a matrix and writes the result to `destination`. / 行列の要素ごとの指数関数 `exp(x)` を計算し、`destination` に書き込みます。 |
| `static T Expm1<T>(T x)` | Computes `eˣ - 1` accurately for values of `x` near zero. / 0 付近でも桁落ちしにくい方法で `eˣ - 1` を計算します。 |
| `static Vector<T> Expm1<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Expm1` elementwise to the input vector and returns a new vector. / `Expm1` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Expm1<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Expm1` elementwise to the input matrix and returns a new matrix. / `Expm1` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Expm1<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Expm1` elementwise to the input vector, writes the result to `destination`, and returns it. / `Expm1` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Expm1<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Expm1` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Expm1` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static Vector<T> Gather<T>(ReadOnlyVectorSpan<T> x, ReadOnlySpan<int> indices)  (+2 overloads)` | Returns a new vector containing the elements of `x` at the specified indices. / `x` から指定したインデックスの要素を集めた新しいベクトルを返します。 |
| `static VectorSpan<T> Gather<T>(ReadOnlyVectorSpan<T> x, ReadOnlySpan<int> indices, VectorSpan<T> destination)  (+2 overloads)` | Copies the elements of `x` at the specified indices to `destination`. / `x` から指定したインデックスの要素を集め、`destination` に書き込みます。 |
| `static T Gelu<T>(T x)` | Computes the exact Gaussian error linear unit `x · Φ(x) = (x / 2) · erfc(-x / √2)`. / 定義どおりの GELU `x · Φ(x) = (x / 2) · erfc(-x / √2)` を計算します。 |
| `static Vector<T> Gelu<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Gelu` elementwise to the input vector and returns a new vector. / `Gelu` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Gelu<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Gelu` elementwise to the input matrix and returns a new matrix. / `Gelu` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static T Gelu<T>(T x, bool approximate)` | Computes the GELU function, optionally using the `tanh`-based approximation. / GELU 関数を計算します（`tanh` による近似式を選択可能）。 |
| `static Vector<T> Gelu<T>(ReadOnlyVectorSpan<T> x, bool approximate)  (+2 overloads)` | Applies the GELU function elementwise to a vector, optionally using the `tanh`-based approximation. / ベクトルの各要素に GELU 関数を適用します（`tanh` による近似式を選択可能）。 |
| `static Matrix<T> Gelu<T>(ReadOnlyMatrixSpan<T> x, bool approximate)  (+2 overloads)` | Applies the GELU function elementwise to a matrix, optionally using the `tanh`-based approximation. / 行列の各要素に GELU 関数を適用します（`tanh` による近似式を選択可能）。 |
| `static VectorSpan<T> Gelu<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Gelu` elementwise to the input vector, writes the result to `destination`, and returns it. / `Gelu` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Gelu<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Gelu` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Gelu` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Gelu<T>(ReadOnlyVectorSpan<T> x, bool approximate, VectorSpan<T> destination)  (+2 overloads)` | Applies the GELU function elementwise to a vector and writes the result to `destination`. / ベクトルの各要素に GELU 関数を適用し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Gelu<T>(ReadOnlyMatrixSpan<T> x, bool approximate, MatrixSpan<T> destination)  (+2 overloads)` | Applies the GELU function elementwise to a matrix and writes the result to `destination`. / 行列の各要素に GELU 関数を適用し、`destination` に書き込みます。 |
| `static VectorSpan<Half> Generate<TOperator>(VectorSpan<Half> destination)  (+3 overloads)` | Populates every element of `destination` using a stateless index operator (`destination[i] = TOperator(i)`). / 状態を持たないインデックス演算子でベクトルの全要素を設定します（`destination[i] = TOperator(i)`）。 |
| `static MatrixSpan<Half> Generate<TOperator>(MatrixSpan<Half> destination)  (+3 overloads)` | Populates every element of `destination` using a stateless index operator (`destination[i, j] = TOperator(i, j)`). / 状態を持たないインデックス演算子で行列の全要素を設定します（`destination[i, j] = TOperator(i, j)`）。 |
| `static TensorSpan<Half> Generate<TOperator>(TensorSpan<Half> destination)  (+3 overloads)` | Populates every element of `destination` using a stateless tensor index operator. / 状態を持たないテンソルインデックス演算子でテンソルの全要素を設定します。 |
| `static MatrixSpan<decimal> Generate<TOperator>(MatrixSpan<decimal> destination)` | Populates every element of `destination` using a stateless index operator (`destination[i, j] = TOperator(i, j)`). / 状態を持たないインデックス演算子で行列の全要素を設定します（`destination[i, j] = TOperator(i, j)`）。 |
| `static MatrixSpan<Complex> Generate<TOperator>(MatrixSpan<Complex> destination)` | Populates every element of `destination` using a stateless index operator (`destination[i, j] = TOperator(i, j)`). / 状態を持たないインデックス演算子で行列の全要素を設定します（`destination[i, j] = TOperator(i, j)`）。 |
| `static TensorSpan<decimal> Generate<TOperator>(TensorSpan<decimal> destination)` | Populates every element of `destination` using a stateless tensor index operator. / 状態を持たないテンソルインデックス演算子でテンソルの全要素を設定します。 |
| `static TensorSpan<Complex> Generate<TOperator>(TensorSpan<Complex> destination)` | Populates every element of `destination` using a stateless tensor index operator. / 状態を持たないテンソルインデックス演算子でテンソルの全要素を設定します。 |
| `static VectorSpan<decimal> Generate<TOperator>(VectorSpan<decimal> destination)` | Populates every element of `destination` using a stateless index operator (`destination[i] = TOperator(i)`). / 状態を持たないインデックス演算子でベクトルの全要素を設定します（`destination[i] = TOperator(i)`）。 |
| `static VectorSpan<Complex> Generate<TOperator>(VectorSpan<Complex> destination)` | Populates every element of `destination` using a stateless index operator (`destination[i] = TOperator(i)`). / 状態を持たないインデックス演算子でベクトルの全要素を設定します（`destination[i] = TOperator(i)`）。 |
| `static VectorSpan<T> Generate<T, TOperator>(TOperator op, VectorSpan<T> destination)  (+1 overloads)` | Populates every element of `destination` using a stateful index operator (`destination[i] = op(i)`). / 状態を持つインデックス演算子でベクトルの全要素を設定します（`destination[i] = op(i)`）。 |
| `static VectorSpan<T> Generate<T>(Func<int, T> op, VectorSpan<T> destination)  (+1 overloads)` | Populates every element of `destination` using a delegate (`destination[i] = op(i)`). / デリゲートを用いてベクトルの全要素を設定します（`destination[i] = op(i)`）。 |
| `static MatrixSpan<T> Generate<T, TOperator>(TOperator op, MatrixSpan<T> destination)  (+1 overloads)` | Populates every element of `destination` using a stateful index operator (`destination[i, j] = op(i, j)`). / 状態を持つインデックス演算子で行列の全要素を設定します（`destination[i, j] = op(i, j)`）。 |
| `static MatrixSpan<T> Generate<T>(Func<int, int, T> op, MatrixSpan<T> destination)  (+1 overloads)` | Populates every element of `destination` using a delegate (`destination[i, j] = op(i, j)`). / デリゲートを用いて行列の全要素を設定します（`destination[i, j] = op(i, j)`）。 |
| `static TensorSpan<T> Generate<T, TOperator>(TOperator op, TensorSpan<T> destination)  (+1 overloads)` | Populates every element of `destination` using a stateful tensor index operator. / 状態を持つテンソルインデックス演算子でテンソルの全要素を設定します。 |
| `static TensorSpan<T> Generate<T>(Func<ReadOnlySpan<int>, T> op, TensorSpan<T> destination)  (+1 overloads)` | Populates every element of `destination` using a delegate over multi-dimensional indices. / 全軸のインデックスを受け取るデリゲートを用いてテンソルの全要素を設定します。 |
| `static MatrixSpan<Half> GenerateBand<TOperator>(int lowerBandwidth, int upperBandwidth, MatrixSpan<Half> destination)  (+3 overloads)` | Populates a banded matrix using a stateless index operator for entries with `−lowerBandwidth ≤ j − i ≤ upperBandwidth` and zeros elsewhere. / 状態を持たない演算子で `−lowerBandwidth ≤ j − i ≤ upperBandwidth` の帯内要素を設定し、帯外を 0 で埋めます。 |
| `static MatrixSpan<decimal> GenerateBand<TOperator>(int lowerBandwidth, int upperBandwidth, MatrixSpan<decimal> destination)` | Populates a banded matrix using a stateless index operator for entries with `−lowerBandwidth ≤ j − i ≤ upperBandwidth` and zeros elsewhere. / 状態を持たない演算子で `−lowerBandwidth ≤ j − i ≤ upperBandwidth` の帯内要素を設定し、帯外を 0 で埋めます。 |
| `static MatrixSpan<Complex> GenerateBand<TOperator>(int lowerBandwidth, int upperBandwidth, MatrixSpan<Complex> destination)` | Populates a banded matrix using a stateless index operator for entries with `−lowerBandwidth ≤ j − i ≤ upperBandwidth` and zeros elsewhere. / 状態を持たない演算子で `−lowerBandwidth ≤ j − i ≤ upperBandwidth` の帯内要素を設定し、帯外を 0 で埋めます。 |
| `static MatrixSpan<T> GenerateBand<T, TOperator>(int lowerBandwidth, int upperBandwidth, TOperator op, MatrixSpan<T> destination)  (+1 overloads)` | Populates a banded matrix using a stateful index operator for entries with `−lowerBandwidth ≤ j − i ≤ upperBandwidth` and zeros elsewhere. / 状態を持つ演算子で `−lowerBandwidth ≤ j − i ≤ upperBandwidth` の帯内要素を設定し、帯外を 0 で埋めます。 |
| `static MatrixSpan<T> GenerateBand<T>(int lowerBandwidth, int upperBandwidth, Func<int, int, T> op, MatrixSpan<T> destination)  (+1 overloads)` | Populates a banded matrix using a delegate for entries within the band and zeros elsewhere. / デリゲートを用いて帯内の要素を設定し、帯外を 0 で埋めます。 |
| `static MatrixSpan<Half> GenerateSymmetric<TOperator>(MatrixSpan<Half> destination)  (+3 overloads)` | Populates a symmetric matrix by evaluating a stateless index operator on the lower triangle (`i ≥ j`) and mirroring to the upper triangle. / 状態を持たない演算子で下三角（`i ≥ j`）のみを評価し、上三角へ対称に転記して対称行列を生成します。 |
| `static MatrixSpan<decimal> GenerateSymmetric<TOperator>(MatrixSpan<decimal> destination)` | Populates a symmetric matrix by evaluating a stateless index operator on the lower triangle (`i ≥ j`) and mirroring to the upper triangle. / 状態を持たない演算子で下三角（`i ≥ j`）のみを評価し、上三角へ対称に転記して対称行列を生成します。 |
| `static MatrixSpan<Complex> GenerateSymmetric<TOperator>(MatrixSpan<Complex> destination)` | Populates a symmetric matrix by evaluating a stateless index operator on the lower triangle (`i ≥ j`) and mirroring to the upper triangle. / 状態を持たない演算子で下三角（`i ≥ j`）のみを評価し、上三角へ対称に転記して対称行列を生成します。 |
| `static MatrixSpan<T> GenerateSymmetric<T, TOperator>(TOperator op, MatrixSpan<T> destination)  (+1 overloads)` | Populates a symmetric matrix by evaluating a stateful index operator on the lower triangle (`i ≥ j`) and mirroring to the upper triangle. / 状態を持つ演算子で下三角（`i ≥ j`）のみを評価し、上三角へ対称に転記して対称行列を生成します。 |
| `static MatrixSpan<T> GenerateSymmetric<T>(Func<int, int, T> op, MatrixSpan<T> destination)  (+1 overloads)` | Populates a symmetric matrix by evaluating a delegate on the lower triangle (`i ≥ j`) and mirroring to the upper triangle. / デリゲートを用いて下三角（`i ≥ j`）のみを評価し、上三角へ対称に転記して対称行列を生成します。 |
| `static MatrixSpan<Half> GenerateSymmetric<TOperator>(int bandwidth, MatrixSpan<Half> destination)  (+3 overloads)` | Populates a symmetric banded matrix by evaluating a stateless index operator for `0 ≤ i − j ≤ bandwidth`, mirroring to the upper triangle, and zeroing entries outside the band. / 状態を持たない演算子で `0 ≤ i − j ≤ bandwidth` の下三角帯内のみを評価し、上三角へ対称に転記して帯外を 0 で埋めます。 |
| `static MatrixSpan<decimal> GenerateSymmetric<TOperator>(int bandwidth, MatrixSpan<decimal> destination)` | Populates a symmetric banded matrix by evaluating a stateless index operator for `0 ≤ i − j ≤ bandwidth`, mirroring to the upper triangle, and zeroing entries outside the band. / 状態を持たない演算子で `0 ≤ i − j ≤ bandwidth` の下三角帯内のみを評価し、上三角へ対称に転記して帯外を 0 で埋めます。 |
| `static MatrixSpan<Complex> GenerateSymmetric<TOperator>(int bandwidth, MatrixSpan<Complex> destination)` | Populates a symmetric banded matrix by evaluating a stateless index operator for `0 ≤ i − j ≤ bandwidth`, mirroring to the upper triangle, and zeroing entries outside the band. / 状態を持たない演算子で `0 ≤ i − j ≤ bandwidth` の下三角帯内のみを評価し、上三角へ対称に転記して帯外を 0 で埋めます。 |
| `static MatrixSpan<T> GenerateSymmetric<T, TOperator>(int bandwidth, TOperator op, MatrixSpan<T> destination)  (+1 overloads)` | Populates a symmetric banded matrix by evaluating a stateful index operator for `0 ≤ i − j ≤ bandwidth`, mirroring to the upper triangle, and zeroing entries outside the band. / 状態を持つ演算子で `0 ≤ i − j ≤ bandwidth` の下三角帯内のみを評価し、上三角へ対称に転記して帯外を 0 で埋めます。 |
| `static MatrixSpan<T> GenerateSymmetric<T>(int bandwidth, Func<int, int, T> op, MatrixSpan<T> destination)  (+1 overloads)` | Populates a symmetric banded matrix using a delegate for `0 ≤ i − j ≤ bandwidth`, mirroring to the upper triangle, and zeroing entries outside the band. / デリゲートを用いて `0 ≤ i − j ≤ bandwidth` の下三角帯内のみを評価し、上三角へ対称に転記して帯外を 0 で埋めます。 |
| `static Tensor<T> Hadamard<T>(ReadOnlyTensorSpan<T> x, ReadOnlyTensorSpan<T> y)  (+2 overloads)` | Computes the elementwise (Hadamard) product `X[k] ∘ Y[k]` of two tensors. / 2つのテンソルの要素ごとの積（アダマール積）`X[k] ∘ Y[k]` を計算します。 |
| `static Vector<T> Hadamard<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Computes the elementwise (Hadamard) product `x ∘ y` of two vectors. / 2つのベクトルの要素ごとの積（アダマール積）`x ∘ y` を計算します。 |
| `static Matrix<T> Hadamard<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Computes the elementwise (Hadamard) product `x ∘ y` of two matrices. / 2つの行列の要素ごとの積（アダマール積）`x ∘ y` を計算します（行列積ではありません）。 |
| `static TensorSpan<T> Hadamard<T>(ReadOnlyTensorSpan<T> x, ReadOnlyTensorSpan<T> y, TensorSpan<T> destination)  (+2 overloads)` | Computes the elementwise (Hadamard) product `X[k] ∘ Y[k]` of two tensors and writes the result to `destination`. / 2つのテンソルの要素ごとの積（アダマール積）`X[k] ∘ Y[k]` を計算し、`destination` に書き込みます。 |
| `static VectorSpan<T> Hadamard<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Computes the elementwise (Hadamard) product `x ∘ y` of two vectors and writes the result to `destination`. / 2つのベクトルの要素ごとの積（アダマール積）`x ∘ y` を計算し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Hadamard<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Computes the elementwise (Hadamard) product `x ∘ y` of two matrices and writes the result to `destination`. / 2つの行列の要素ごとの積（アダマール積）`x ∘ y` を計算し、`destination` に書き込みます。 |
| `static T Hypot<T>(T x, T y)` | Computes `√(x² + y²)` without undue intermediate overflow or underflow. / 途中計算でのオーバーフローやアンダーフローを回避して `√(x² + y²)` を計算します。 |
| `static Vector<T> Hypot<T>(ReadOnlyVectorSpan<T> x, T y)  (+2 overloads)` | Applies `Hypot` elementwise to the input vector and returns a new vector. / `Hypot` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Hypot<T>(ReadOnlyMatrixSpan<T> x, T y)  (+2 overloads)` | Applies `Hypot` elementwise to the input matrix and returns a new matrix. / `Hypot` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static Vector<T> Hypot<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Applies `Hypot` elementwise to the input vector and returns a new vector. / `Hypot` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Hypot<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Applies `Hypot` elementwise to the input matrix and returns a new matrix. / `Hypot` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Hypot<T>(ReadOnlyVectorSpan<T> x, T y, VectorSpan<T> destination)  (+2 overloads)` | Applies `Hypot` elementwise to the input vector, writes the result to `destination`, and returns it. / `Hypot` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Hypot<T>(ReadOnlyMatrixSpan<T> x, T y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Hypot` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Hypot` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Hypot<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Applies `Hypot` elementwise to the input vector, writes the result to `destination`, and returns it. / `Hypot` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Hypot<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Hypot` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Hypot` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static Vector<double> Imaginary(ReadOnlyVectorSpan<Complex> x)` | Extracts the imaginary part of each element in a complex vector. / 複素数ベクトルの各要素の虚部を抽出します。 |
| `static Matrix<double> Imaginary(ReadOnlyMatrixSpan<Complex> x)` | Extracts the imaginary part of each element in a complex matrix. / 複素数行列の各要素の虚部を抽出します。 |
| `static VectorSpan<double> Imaginary(ReadOnlyVectorSpan<Complex> x, VectorSpan<double> destination)` | Extracts the imaginary part of each element in a complex vector and writes the result to `destination`. / 複素数ベクトルの各要素の虚部を抽出し、`destination` に書き込みます。 |
| `static MatrixSpan<double> Imaginary(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<double> destination)` | Extracts the imaginary part of each element in a complex matrix and writes the result to `destination`. / 複素数行列の各要素の虚部を抽出し、`destination` に書き込みます。 |
| `static int IndexOfMax<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Returns the zero-based index of the first element with the maximum value in a vector. / ベクトル内で最大値を持つ最初の要素の 0 始まりのインデックスを返します。 |
| `static (int, int) IndexOfMax<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Returns the zero-based row and column indices of the first element with the maximum value in a matrix. / 行列全体で最大値を持つ最初の要素の 0 始まりの行番号と列番号を返します。 |
| `static int IndexOfMin<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Returns the zero-based index of the first element with the minimum value in a vector. / ベクトル内で最小値を持つ最初の要素の 0 始まりのインデックスを返します。 |
| `static (int, int) IndexOfMin<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Returns the zero-based row and column indices of the first element with the minimum value in a matrix. / 行列全体で最小値を持つ最初の要素の 0 始まりの行番号と列番号を返します。 |
| `static Matrix<double> Inverse(ReadOnlyMatrixSpan<double> a)` | Computes the matrix inverse `A⁻¹` using LU decomposition with partial pivoting. / 部分ピボット付き LU 分解により逆行列 `A⁻¹` を計算します。 |
| `static MatrixSpan<double> Inverse(ReadOnlyMatrixSpan<double> a, MatrixSpan<double> destination)` | Computes the matrix inverse `A⁻¹` using LU decomposition with partial pivoting and writes it to `destination`. / 部分ピボット付き LU 分解により逆行列 `A⁻¹` を計算し、`destination` に書き込みます。 |
| `static T LeakyRelu<T>(T x, T slope)` | Computes the leaky rectified linear unit (`x` if `x > 0`, otherwise `slope · x`). / Leaky ReLU（`x > 0` のとき `x`、それ以外は `slope · x`）を計算します。 |
| `static Vector<T> LeakyRelu<T>(ReadOnlyVectorSpan<T> x, T slope)  (+2 overloads)` | Applies `LeakyRelu` elementwise to the input vector and returns a new vector. / `LeakyRelu` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> LeakyRelu<T>(ReadOnlyMatrixSpan<T> x, T slope)  (+2 overloads)` | Applies `LeakyRelu` elementwise to the input matrix and returns a new matrix. / `LeakyRelu` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> LeakyRelu<T>(ReadOnlyVectorSpan<T> x, T slope, VectorSpan<T> destination)  (+2 overloads)` | Applies `LeakyRelu` elementwise to the input vector, writes the result to `destination`, and returns it. / `LeakyRelu` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> LeakyRelu<T>(ReadOnlyMatrixSpan<T> x, T slope, MatrixSpan<T> destination)  (+2 overloads)` | Applies `LeakyRelu` elementwise to the input matrix, writes the result to `destination`, and returns it. / `LeakyRelu` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Log<T>(T x)` | Computes the natural logarithm `ln(x)`. / 自然対数 `ln(x)` を計算します。 |
| `static Vector<T> Log<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Log` elementwise to the input vector and returns a new vector. / `Log` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Log<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Log` elementwise to the input matrix and returns a new matrix. / `Log` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Log<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Log` elementwise to the input vector, writes the result to `destination`, and returns it. / `Log` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Log<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Log` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Log` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Log1mExp<T>(T x)` | Computes `ln(1 - eˣ)` for `x ≤ 0` accurately without cancellation. / `x ≤ 0` に対して、桁落ちを回避して `ln(1 - eˣ)` を計算します。 |
| `static Vector<T> Log1mExp<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Log1mExp` elementwise to the input vector and returns a new vector. / `Log1mExp` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Log1mExp<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Log1mExp` elementwise to the input matrix and returns a new matrix. / `Log1mExp` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Log1mExp<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Log1mExp` elementwise to the input vector, writes the result to `destination`, and returns it. / `Log1mExp` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Log1mExp<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Log1mExp` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Log1mExp` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Log1p<T>(T x)` | Computes `ln(1 + x)` accurately for values of `x` near zero. / 0 付近でも桁落ちしにくい方法で `ln(1 + x)` を計算します。 |
| `static Vector<T> Log1p<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Log1p` elementwise to the input vector and returns a new vector. / `Log1p` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Log1p<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Log1p` elementwise to the input matrix and returns a new matrix. / `Log1p` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Log1p<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Log1p` elementwise to the input vector, writes the result to `destination`, and returns it. / `Log1p` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Log1p<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Log1p` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Log1p` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Log1pmx<T>(T x)` | Computes `ln(1 + x) - x` for `x ≥ -1` accurately near zero. / `x ≥ -1` に対して、0 付近での桁落ちを回避して `ln(1 + x) - x` を計算します。 |
| `static Vector<T> Log1pmx<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Log1pmx` elementwise to the input vector and returns a new vector. / `Log1pmx` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Log1pmx<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Log1pmx` elementwise to the input matrix and returns a new matrix. / `Log1pmx` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Log1pmx<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Log1pmx` elementwise to the input vector, writes the result to `destination`, and returns it. / `Log1pmx` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Log1pmx<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Log1pmx` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Log1pmx` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T LogAddExp<T>(T x, T y)` | Computes `ln(eˣ + eʸ)` without intermediate overflow or underflow. / 途中計算でのオーバーフローやアンダーフローを回避して `ln(eˣ + eʸ)` を計算します。 |
| `static Vector<T> LogAddExp<T>(ReadOnlyVectorSpan<T> x, T y)  (+2 overloads)` | Applies `LogAddExp` elementwise to the input vector and returns a new vector. / `LogAddExp` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> LogAddExp<T>(ReadOnlyMatrixSpan<T> x, T y)  (+2 overloads)` | Applies `LogAddExp` elementwise to the input matrix and returns a new matrix. / `LogAddExp` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static Vector<T> LogAddExp<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Applies `LogAddExp` elementwise to the input vector and returns a new vector. / `LogAddExp` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> LogAddExp<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Applies `LogAddExp` elementwise to the input matrix and returns a new matrix. / `LogAddExp` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> LogAddExp<T>(ReadOnlyVectorSpan<T> x, T y, VectorSpan<T> destination)  (+2 overloads)` | Applies `LogAddExp` elementwise to the input vector, writes the result to `destination`, and returns it. / `LogAddExp` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> LogAddExp<T>(ReadOnlyMatrixSpan<T> x, T y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `LogAddExp` elementwise to the input matrix, writes the result to `destination`, and returns it. / `LogAddExp` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> LogAddExp<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Applies `LogAddExp` elementwise to the input vector, writes the result to `destination`, and returns it. / `LogAddExp` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> LogAddExp<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `LogAddExp` elementwise to the input matrix, writes the result to `destination`, and returns it. / `LogAddExp` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T LogLogistic<T>(T x)` | Computes the log-logistic function `ln σ(x) = -ln(1 + e⁻ˣ)` without intermediate overflow. / 途中計算でのオーバーフローや桁落ちを回避して、ロジスティック関数の自然対数 `ln σ(x) = -ln(1 + e⁻ˣ)` を計算します。 |
| `static Vector<T> LogLogistic<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `LogLogistic` elementwise to the input vector and returns a new vector. / `LogLogistic` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> LogLogistic<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `LogLogistic` elementwise to the input matrix and returns a new matrix. / `LogLogistic` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> LogLogistic<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `LogLogistic` elementwise to the input vector, writes the result to `destination`, and returns it. / `LogLogistic` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> LogLogistic<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `LogLogistic` elementwise to the input matrix, writes the result to `destination`, and returns it. / `LogLogistic` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static Vector<T> LogSoftmax<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the log-softmax `x - LogSumExp(x)` over a vector. / ベクトル全体に対する対数ソフトマックス `x - LogSumExp(x)` を計算します。 |
| `static VectorSpan<T> LogSoftmax<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the log-softmax `x - LogSumExp(x)` over a vector and writes the result to `destination`. / ベクトル全体に対する対数ソフトマックスを計算し、`destination` に書き込みます。 |
| `static T LogSubExp<T>(T x, T y)` | Computes `ln(eˣ - eʸ)` for `x ≥ y` without intermediate overflow or cancellation. / `x ≥ y` に対して、オーバーフローや桁落ちを回避して `ln(eˣ - eʸ)` を計算します。 |
| `static Vector<T> LogSubExp<T>(ReadOnlyVectorSpan<T> x, T y)  (+2 overloads)` | Applies `LogSubExp` elementwise to the input vector and returns a new vector. / `LogSubExp` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> LogSubExp<T>(ReadOnlyMatrixSpan<T> x, T y)  (+2 overloads)` | Applies `LogSubExp` elementwise to the input matrix and returns a new matrix. / `LogSubExp` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static Vector<T> LogSubExp<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Applies `LogSubExp` elementwise to the input vector and returns a new vector. / `LogSubExp` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> LogSubExp<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Applies `LogSubExp` elementwise to the input matrix and returns a new matrix. / `LogSubExp` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> LogSubExp<T>(ReadOnlyVectorSpan<T> x, T y, VectorSpan<T> destination)  (+2 overloads)` | Applies `LogSubExp` elementwise to the input vector, writes the result to `destination`, and returns it. / `LogSubExp` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> LogSubExp<T>(ReadOnlyMatrixSpan<T> x, T y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `LogSubExp` elementwise to the input matrix, writes the result to `destination`, and returns it. / `LogSubExp` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> LogSubExp<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Applies `LogSubExp` elementwise to the input vector, writes the result to `destination`, and returns it. / `LogSubExp` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> LogSubExp<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `LogSubExp` elementwise to the input matrix, writes the result to `destination`, and returns it. / `LogSubExp` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T LogSumExp<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the log-sum-exp `ln Σ exp(x[i])` of the elements in a vector without intermediate overflow. / 途中のオーバーフローを回避して、ベクトル要素の `ln Σ exp(x[i])` を計算します。 |
| `static T Logistic<T>(T x)` | Computes the logistic sigmoid function `σ(x) = 1 / (1 + e⁻ˣ)`. / ロジスティック（シグモイド）関数 `σ(x) = 1 / (1 + e⁻ˣ)` を計算します。 |
| `static Vector<T> Logistic<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Logistic` elementwise to the input vector and returns a new vector. / `Logistic` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Logistic<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Logistic` elementwise to the input matrix and returns a new matrix. / `Logistic` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static T Logistic<T>(T x, bool approximate)` | Computes the logistic sigmoid function `σ(x) = 1 / (1 + e⁻ˣ)`, optionally using a fast approximation for `Single`. / ロジスティック関数 `σ(x) = 1 / (1 + e⁻ˣ)` を計算します（`Single` では高速な近似式を選択可能）。 |
| `static Vector<T> Logistic<T>(ReadOnlyVectorSpan<T> x, bool approximate)  (+2 overloads)` | Applies the logistic sigmoid function elementwise to a vector, optionally using a fast approximation for `Single`. / ベクトルの各要素にロジスティック関数を適用します（`Single` では高速な近似式を選択可能）。 |
| `static Matrix<T> Logistic<T>(ReadOnlyMatrixSpan<T> x, bool approximate)  (+2 overloads)` | Applies the logistic sigmoid function elementwise to a matrix, optionally using a fast approximation for `Single`. / 行列の各要素にロジスティック関数を適用します（`Single` では高速な近似式を選択可能）。 |
| `static VectorSpan<T> Logistic<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Logistic` elementwise to the input vector, writes the result to `destination`, and returns it. / `Logistic` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Logistic<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Logistic` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Logistic` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Logistic<T>(ReadOnlyVectorSpan<T> x, bool approximate, VectorSpan<T> destination)  (+2 overloads)` | Applies the logistic sigmoid function elementwise to a vector and writes the result to `destination`. / ベクトルの各要素にロジスティック関数を適用し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Logistic<T>(ReadOnlyMatrixSpan<T> x, bool approximate, MatrixSpan<T> destination)  (+2 overloads)` | Applies the logistic sigmoid function elementwise to a matrix and writes the result to `destination`. / 行列の各要素にロジスティック関数を適用し、`destination` に書き込みます。 |
| `static T LogisticCrossEntropy<T>(ReadOnlyVectorSpan<T> logits, ReadOnlyVectorSpan<T> targets)  (+2 overloads)` | Computes the summed logistic (binary) cross-entropy loss `Σᵢ [yᵢ·softplus(-ηᵢ) + (1 - yᵢ)·softplus(ηᵢ)]`. / ロジスティック交差エントロピーの総和 `Σᵢ [yᵢ·softplus(-ηᵢ) + (1 - yᵢ)·softplus(ηᵢ)]` を計算します。 |
| `static T LogisticCrossEntropy<T>(ReadOnlyMatrixSpan<T> logits, ReadOnlyMatrixSpan<T> targets)  (+2 overloads)` | Computes the summed logistic (binary) cross-entropy loss `Σᵢⱼ [Yᵢⱼ·softplus(-Hᵢⱼ) + (1 - Yᵢⱼ)·softplus(Hᵢⱼ)]` over a matrix of independent binary logits. / 独立な 2 値ロジットの行列に対するロジスティック交差エントロピーの総和 `Σᵢⱼ [Yᵢⱼ·softplus(-Hᵢⱼ) + (1 - Yᵢⱼ)·softplus(Hᵢⱼ)]` を計算します。 |
| `static T Logit<T>(T p)` | Computes the logit function `ln(p / (1 - p))`, the inverse of `Logistic`. / ロジスティック関数の逆関数であるロジット関数 `ln(p / (1 - p))` を計算します。 |
| `static Vector<T> Logit<T>(ReadOnlyVectorSpan<T> p)  (+2 overloads)` | Applies `Logit` elementwise to the input vector and returns a new vector. / `Logit` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Logit<T>(ReadOnlyMatrixSpan<T> p)  (+2 overloads)` | Applies `Logit` elementwise to the input matrix and returns a new matrix. / `Logit` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Logit<T>(ReadOnlyVectorSpan<T> p, VectorSpan<T> destination)  (+2 overloads)` | Applies `Logit` elementwise to the input vector, writes the result to `destination`, and returns it. / `Logit` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Logit<T>(ReadOnlyMatrixSpan<T> p, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Logit` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Logit` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static Vector<double> Magnitude(ReadOnlyVectorSpan<Complex> x)` | Computes the magnitude `\|z\|` of each element in a complex vector. / 複素数ベクトルの各要素の大きさ `\|z\|` を計算します。 |
| `static Matrix<double> Magnitude(ReadOnlyMatrixSpan<Complex> x)` | Computes the magnitude `\|z\|` of each element in a complex matrix. / 複素数行列の各要素の大きさ `\|z\|` を計算します。 |
| `static VectorSpan<double> Magnitude(ReadOnlyVectorSpan<Complex> x, VectorSpan<double> destination)` | Computes the magnitude `\|z\|` of each element in a complex vector and writes the result to `destination`. / 複素数ベクトルの各要素の大きさ `\|z\|` を計算し、`destination` に書き込みます。 |
| `static MatrixSpan<double> Magnitude(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<double> destination)` | Computes the magnitude `\|z\|` of each element in a complex matrix and writes the result to `destination`. / 複素数行列の各要素の大きさ `\|z\|` を計算し、`destination` に書き込みます。 |
| `static Tensor<Half> Map<TOperator>(ReadOnlyTensorSpan<Half> x)  (+3 overloads)` | Applies a stateless unary operator `TOperator` elementwise to a tensor. / 状態を持たない1引数演算子 `TOperator` をテンソルの各要素に適用します。 |
| `static Vector<Half> Map<TOperator>(ReadOnlyVectorSpan<Half> x)  (+3 overloads)` | Applies a stateless unary operator `TOperator` elementwise to a vector. / 状態を持たない1引数演算子 `TOperator` をベクトルの各要素に適用します。 |
| `static Matrix<Half> Map<TOperator>(ReadOnlyMatrixSpan<Half> x)  (+3 overloads)` | Applies a stateless unary operator `TOperator` elementwise to a matrix. / 状態を持たない1引数演算子 `TOperator` を行列の各要素に適用します。 |
| `static Matrix<decimal> Map<TOperator>(ReadOnlyMatrixSpan<decimal> x)` | Applies a stateless unary operator `TOperator` elementwise to a matrix. / 状態を持たない1引数演算子 `TOperator` を行列の各要素に適用します。 |
| `static Matrix<Complex> Map<TOperator>(ReadOnlyMatrixSpan<Complex> x)` | Applies a stateless unary operator `TOperator` elementwise to a matrix. / 状態を持たない1引数演算子 `TOperator` を行列の各要素に適用します。 |
| `static Tensor<decimal> Map<TOperator>(ReadOnlyTensorSpan<decimal> x)` | Applies a stateless unary operator `TOperator` elementwise to a tensor. / 状態を持たない1引数演算子 `TOperator` をテンソルの各要素に適用します。 |
| `static Tensor<Complex> Map<TOperator>(ReadOnlyTensorSpan<Complex> x)` | Applies a stateless unary operator `TOperator` elementwise to a tensor. / 状態を持たない1引数演算子 `TOperator` をテンソルの各要素に適用します。 |
| `static Vector<decimal> Map<TOperator>(ReadOnlyVectorSpan<decimal> x)` | Applies a stateless unary operator `TOperator` elementwise to a vector. / 状態を持たない1引数演算子 `TOperator` をベクトルの各要素に適用します。 |
| `static Vector<Complex> Map<TOperator>(ReadOnlyVectorSpan<Complex> x)` | Applies a stateless unary operator `TOperator` elementwise to a vector. / 状態を持たない1引数演算子 `TOperator` をベクトルの各要素に適用します。 |
| `static TensorSpan<Half> Map<TOperator>(ReadOnlyTensorSpan<Half> x, TensorSpan<Half> destination)  (+3 overloads)` | Applies a stateless unary operator `TOperator` elementwise to a tensor and writes the result to `destination`. / 状態を持たない1引数演算子 `TOperator` をテンソルの各要素に適用し、`destination` に書き込みます。 |
| `static Tensor<T> Map<T, TOperator>(ReadOnlyTensorSpan<T> x, TOperator op)  (+2 overloads)` | Applies a stateful unary operator `op` elementwise to a tensor. / 状態を持つ1引数演算子 `op` をテンソルの各要素に適用します。 |
| `static VectorSpan<Half> Map<TOperator>(ReadOnlyVectorSpan<Half> x, VectorSpan<Half> destination)  (+3 overloads)` | Applies a stateless unary operator `TOperator` elementwise to a vector and writes the result to `destination`. / 状態を持たない1引数演算子 `TOperator` をベクトルの各要素に適用し、`destination` に書き込みます。 |
| `static MatrixSpan<Half> Map<TOperator>(ReadOnlyMatrixSpan<Half> x, MatrixSpan<Half> destination)  (+3 overloads)` | Applies a stateless unary operator `TOperator` elementwise to a matrix and writes the result to `destination`. / 状態を持たない1引数演算子 `TOperator` を行列の各要素に適用し、`destination` に書き込みます。 |
| `static Vector<T> Map<T, TOperator>(ReadOnlyVectorSpan<T> x, TOperator op)  (+2 overloads)` | Applies a stateful unary operator `op` elementwise to a vector. / 状態を持つ1引数演算子 `op` をベクトルの各要素に適用します。 |
| `static Matrix<T> Map<T, TOperator>(ReadOnlyMatrixSpan<T> x, TOperator op)  (+2 overloads)` | Applies a stateful unary operator `op` elementwise to a matrix. / 状態を持つ1引数演算子 `op` を行列の各要素に適用します。 |
| `static MatrixSpan<decimal> Map<TOperator>(ReadOnlyMatrixSpan<decimal> x, MatrixSpan<decimal> destination)` | Applies a stateless unary operator `TOperator` elementwise to a matrix and writes the result to `destination`. / 状態を持たない1引数演算子 `TOperator` を行列の各要素に適用し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> Map<TOperator>(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Applies a stateless unary operator `TOperator` elementwise to a matrix and writes the result to `destination`. / 状態を持たない1引数演算子 `TOperator` を行列の各要素に適用し、`destination` に書き込みます。 |
| `static TensorSpan<decimal> Map<TOperator>(ReadOnlyTensorSpan<decimal> x, TensorSpan<decimal> destination)` | Applies a stateless unary operator `TOperator` elementwise to a tensor and writes the result to `destination`. / 状態を持たない1引数演算子 `TOperator` をテンソルの各要素に適用し、`destination` に書き込みます。 |
| `static TensorSpan<Complex> Map<TOperator>(ReadOnlyTensorSpan<Complex> x, TensorSpan<Complex> destination)` | Applies a stateless unary operator `TOperator` elementwise to a tensor and writes the result to `destination`. / 状態を持たない1引数演算子 `TOperator` をテンソルの各要素に適用し、`destination` に書き込みます。 |
| `static VectorSpan<decimal> Map<TOperator>(ReadOnlyVectorSpan<decimal> x, VectorSpan<decimal> destination)` | Applies a stateless unary operator `TOperator` elementwise to a vector and writes the result to `destination`. / 状態を持たない1引数演算子 `TOperator` をベクトルの各要素に適用し、`destination` に書き込みます。 |
| `static VectorSpan<Complex> Map<TOperator>(ReadOnlyVectorSpan<Complex> x, VectorSpan<Complex> destination)` | Applies a stateless unary operator `TOperator` elementwise to a vector and writes the result to `destination`. / 状態を持たない1引数演算子 `TOperator` をベクトルの各要素に適用し、`destination` に書き込みます。 |
| `static TensorSpan<T> Map<T, TOperator>(ReadOnlyTensorSpan<T> x, TOperator op, TensorSpan<T> destination)  (+2 overloads)` | Applies a stateful unary operator `op` elementwise to a tensor and writes the result to `destination`. / 状態を持つ1引数演算子 `op` をテンソルの各要素に適用し、`destination` に書き込みます。 |
| `static VectorSpan<T> Map<T, TOperator>(ReadOnlyVectorSpan<T> x, TOperator op, VectorSpan<T> destination)  (+2 overloads)` | Applies a stateful unary operator `op` elementwise to a vector and writes the result to `destination`. / 状態を持つ1引数演算子 `op` をベクトルの各要素に適用し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Map<T, TOperator>(ReadOnlyMatrixSpan<T> x, TOperator op, MatrixSpan<T> destination)  (+2 overloads)` | Applies a stateful unary operator `op` elementwise to a matrix and writes the result to `destination`. / 状態を持つ1引数演算子 `op` を行列の各要素に適用し、`destination` に書き込みます。 |
| `static T Max<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Returns the maximum element in a vector. / ベクトル要素の最大値を返します。 |
| `static T Max<T>(T x, T y)` | Returns the larger of two values (`max(x, y)`). / 2つの値のうち大きい方（`max(x, y)`）を返します。 |
| `static T Max<T>(ReadOnlyVectorSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Returns the maximum element in a vector, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、ベクトル要素の最大値を返します。 |
| `static Vector<T> Max<T>(ReadOnlyVectorSpan<T> x, T y)  (+2 overloads)` | Applies `Max` elementwise to the input vector and returns a new vector. / `Max` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Max<T>(ReadOnlyMatrixSpan<T> x, T y)  (+2 overloads)` | Applies `Max` elementwise to the input matrix and returns a new matrix. / `Max` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static Vector<T> Max<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Applies `Max` elementwise to the input vector and returns a new vector. / `Max` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Max<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Applies `Max` elementwise to the input matrix and returns a new matrix. / `Max` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Max<T>(ReadOnlyVectorSpan<T> x, T y, VectorSpan<T> destination)  (+2 overloads)` | Applies `Max` elementwise to the input vector, writes the result to `destination`, and returns it. / `Max` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Max<T>(ReadOnlyMatrixSpan<T> x, T y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Max` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Max` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Max<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Applies `Max` elementwise to the input vector, writes the result to `destination`, and returns it. / `Max` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Max<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Max` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Max` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Mean<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the arithmetic mean `Σ x[i] / n` of the elements in a vector. / ベクトル要素の算術平均 `Σ x[i] / n` を計算します。 |
| `static T Mean<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the arithmetic mean of all elements in a matrix. / 行列の全要素の算術平均を計算します。 |
| `static T Mean<T>(ReadOnlyVectorSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the arithmetic mean of the elements in a vector, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、ベクトル要素の算術平均を計算します。 |
| `static T Median<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the median of the elements in a vector. / ベクトル要素の中央値を計算します。 |
| `static T Median<T>(ReadOnlyVectorSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the median of the elements in a vector, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、ベクトル要素の中央値を計算します。 |
| `static T Min<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Returns the minimum element in a vector. / ベクトル要素の最小値を返します。 |
| `static T Min<T>(T x, T y)` | Returns the smaller of two values (`min(x, y)`). / 2つの値のうち小さい方（`min(x, y)`）を返します。 |
| `static T Min<T>(ReadOnlyVectorSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Returns the minimum element in a vector, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、ベクトル要素の最小値を返します。 |
| `static Vector<T> Min<T>(ReadOnlyVectorSpan<T> x, T y)  (+2 overloads)` | Applies `Min` elementwise to the input vector and returns a new vector. / `Min` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Min<T>(ReadOnlyMatrixSpan<T> x, T y)  (+2 overloads)` | Applies `Min` elementwise to the input matrix and returns a new matrix. / `Min` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static Vector<T> Min<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Applies `Min` elementwise to the input vector and returns a new vector. / `Min` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Min<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Applies `Min` elementwise to the input matrix and returns a new matrix. / `Min` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Min<T>(ReadOnlyVectorSpan<T> x, T y, VectorSpan<T> destination)  (+2 overloads)` | Applies `Min` elementwise to the input vector, writes the result to `destination`, and returns it. / `Min` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Min<T>(ReadOnlyMatrixSpan<T> x, T y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Min` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Min` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Min<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Applies `Min` elementwise to the input vector, writes the result to `destination`, and returns it. / `Min` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Min<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Min` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Min` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static Tensor<T> Multiply<T>(ReadOnlyTensorSpan<T> x, T scalar)` | Multiplies every element of a tensor by a scalar (`X[k] · scalar`). / テンソルの全要素をスカラー倍します（`X[k] · scalar`）。 |
| `static Tensor<T> Multiply<T>(ReadOnlyTensorSpan<T> a, ReadOnlyTensorSpan<T> b)  (+2 overloads)` | Computes the batched matrix product `C[:, :, k] = A[:, :, k] · B[:, :, k]` for each matrix slice `k`. / 各行列スライス `k` についてバッチ行列積 `C[:, :, k] = A[:, :, k] · B[:, :, k]` を計算します。 |
| `static Vector<T> Multiply<T>(ReadOnlyVectorSpan<T> x, T scalar)` | Multiplies every element of a vector by a scalar (`x · scalar`). / ベクトルの全要素をスカラー倍します（`x · scalar`）。 |
| `static Matrix<T> Multiply<T>(ReadOnlyMatrixSpan<T> x, T scalar)` | Multiplies every element of a matrix by a scalar (`x · scalar`). / 行列の全要素をスカラー倍します（`x · scalar`）。 |
| `static Matrix<T> Multiply<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyMatrixSpan<T> b)  (+2 overloads)` | Computes the matrix product `AB` and returns a new matrix. / 行列積 `AB` を計算し、新しい行列を返します。 |
| `static Vector<T> Multiply<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the matrix-vector product `Ax` and returns a new vector. / 行列ベクトル積 `Ax` を計算し、新しいベクトルを返します。 |
| `static TensorSpan<T> Multiply<T>(ReadOnlyTensorSpan<T> x, T scalar, TensorSpan<T> destination)` | Multiplies every element of a tensor by a scalar and writes the result to `destination`. / テンソルの全要素をスカラー倍し、`destination` に書き込みます。 |
| `static TensorSpan<T> Multiply<T>(ReadOnlyTensorSpan<T> a, ReadOnlyTensorSpan<T> b, TensorSpan<T> destination)  (+2 overloads)` | Computes the batched matrix product `A[:, :, k] · B[:, :, k]` and writes the result to `destination`. / 行列ごとの積 `A[:, :, k] · B[:, :, k]` を計算し、`destination` に書き込みます。 |
| `static VectorSpan<T> Multiply<T>(ReadOnlyVectorSpan<T> x, T scalar, VectorSpan<T> destination)` | Multiplies every element of a vector by a scalar and writes the result to `destination`. / ベクトルの全要素をスカラー倍し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Multiply<T>(ReadOnlyMatrixSpan<T> x, T scalar, MatrixSpan<T> destination)` | Multiplies every element of a matrix by a scalar and writes the result to `destination`. / 行列の全要素をスカラー倍し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Multiply<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyMatrixSpan<T> b, MatrixSpan<T> destination)  (+2 overloads)` | Computes the matrix product `AB` and writes the result to `destination`. / 行列積 `AB` を計算し、結果を `destination` に書き込みます。 |
| `static VectorSpan<T> Multiply<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the matrix-vector product `Ax` and writes the result to `destination`. / 行列ベクトル積 `Ax` を計算し、結果を `destination` に書き込みます。 |
| `static Tensor<T> Negate<T>(ReadOnlyTensorSpan<T> x)  (+2 overloads)` | Computes the elementwise negation `-X[k]` of a tensor. / テンソルの要素ごとの符号反転 `-X[k]` を計算します。 |
| `static Vector<T> Negate<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the elementwise negation `-x` of a vector. / ベクトルの要素ごとの符号反転 `-x` を計算します。 |
| `static Matrix<T> Negate<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the elementwise negation `-x` of a matrix. / 行列の要素ごとの符号反転 `-x` を計算します。 |
| `static TensorSpan<T> Negate<T>(ReadOnlyTensorSpan<T> x, TensorSpan<T> destination)  (+2 overloads)` | Computes the elementwise negation `-X[k]` of a tensor and writes the result to `destination`. / テンソルの要素ごとの符号反転 `-X[k]` を計算し、`destination` に書き込みます。 |
| `static VectorSpan<T> Negate<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the elementwise negation `-x` of a vector and writes the result to `destination`. / ベクトルの要素ごとの符号反転 `-x` を計算し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Negate<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Computes the elementwise negation `-x` of a matrix and writes the result to `destination`. / 行列の要素ごとの符号反転 `-x` を計算し、`destination` に書き込みます。 |
| `static T Norm<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the Euclidean (L2) norm `‖x‖₂` of a vector without undue intermediate overflow or underflow. / 途中のオーバーフローやアンダーフローを回避して、ベクトルのユークリッドノルム `‖x‖₂` を計算します。 |
| `static T Norm1<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the L1 norm `Σ \|x[i]\|` of a vector. / ベクトルの 1 ノルム `Σ \|x[i]\|` を計算します。 |
| `static T NormInfinity<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the infinity (maximum) norm `max \|x[i]\|` of a vector. / ベクトルの最大値ノルム `max \|x[i]\|` を計算します。 |
| `static Matrix<T> Outer<T>(ReadOnlyVectorSpan<T> u, ReadOnlyVectorSpan<T> v)  (+2 overloads)` | Computes the outer product `u vᵀ` of two vectors. / 2 つのベクトルの外積（直積）`u vᵀ` を計算します。 |
| `static MatrixSpan<T> Outer<T>(ReadOnlyVectorSpan<T> u, ReadOnlyVectorSpan<T> v, MatrixSpan<T> destination)  (+2 overloads)` | Writes the outer product `u vᵀ` of two vectors to `destination`. / 2 つのベクトルの外積（直積）`u vᵀ` を `destination` に書き込みます。 |
| `static Matrix<Half> Pairwise<TOperator>(ReadOnlyMatrixSpan<Half> x, ReadOnlyMatrixSpan<Half> y)  (+3 overloads)` | Applies a stateless pairwise operator to every pair of columns of `x` and `y` (`result[i, j] = TOperator(x.Column(i), y.Column(j))`). / 状態を持たないペア演算子を `x` と `y` のすべての列ペアに適用します（`result[i, j] = TOperator(x.Column(i), y.Column(j))`）。 |
| `static Matrix<decimal> Pairwise<TOperator>(ReadOnlyMatrixSpan<decimal> x, ReadOnlyMatrixSpan<decimal> y)` | Applies a stateless pairwise operator to every pair of columns of `x` and `y` (`result[i, j] = TOperator(x.Column(i), y.Column(j))`). / 状態を持たないペア演算子を `x` と `y` のすべての列ペアに適用します（`result[i, j] = TOperator(x.Column(i), y.Column(j))`）。 |
| `static Matrix<Complex> Pairwise<TOperator>(ReadOnlyMatrixSpan<Complex> x, ReadOnlyMatrixSpan<Complex> y)` | Applies a stateless pairwise operator to every pair of columns of `x` and `y` (`result[i, j] = TOperator(x.Column(i), y.Column(j))`). / 状態を持たないペア演算子を `x` と `y` のすべての列ペアに適用します（`result[i, j] = TOperator(x.Column(i), y.Column(j))`）。 |
| `static MatrixSpan<Half> Pairwise<TOperator>(ReadOnlyMatrixSpan<Half> x, ReadOnlyMatrixSpan<Half> y, MatrixSpan<Half> destination)  (+3 overloads)` | Applies a stateless pairwise operator to every pair of columns of `x` and `y` and writes the result to `destination`. / 状態を持たないペア演算子を `x` と `y` のすべての列ペアに適用し、`destination` に書き込みます。 |
| `static Matrix<T> Pairwise<T, TOperator>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, TOperator op)  (+2 overloads)` | Applies a stateful pairwise operator `op` to every pair of columns of `x` and `y` (`result[i, j] = op(x.Column(i), y.Column(j))`). / 状態を持つペア演算子 `op` を `x` と `y` のすべての列ペアに適用します（`result[i, j] = op(x.Column(i), y.Column(j))`）。 |
| `static MatrixSpan<decimal> Pairwise<TOperator>(ReadOnlyMatrixSpan<decimal> x, ReadOnlyMatrixSpan<decimal> y, MatrixSpan<decimal> destination)` | Applies a stateless pairwise operator to every pair of columns of `x` and `y` and writes the result to `destination`. / 状態を持たないペア演算子を `x` と `y` のすべての列ペアに適用し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> Pairwise<TOperator>(ReadOnlyMatrixSpan<Complex> x, ReadOnlyMatrixSpan<Complex> y, MatrixSpan<Complex> destination)` | Applies a stateless pairwise operator to every pair of columns of `x` and `y` and writes the result to `destination`. / 状態を持たないペア演算子を `x` と `y` のすべての列ペアに適用し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Pairwise<T, TOperator>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, TOperator op, MatrixSpan<T> destination)  (+2 overloads)` | Applies a stateful pairwise operator `op` to every pair of columns of `x` and `y` and writes the result to `destination`. / 状態を持つペア演算子 `op` を `x` と `y` のすべての列ペアに適用し、`destination` に書き込みます。 |
| `static Matrix<Half> PairwiseSymmetric<TOperator>(ReadOnlyMatrixSpan<Half> x)  (+3 overloads)` | Applies a stateless symmetric pairwise operator to all column pairs of `x`, evaluating only the lower triangle (`i ≥ j`) and mirroring to the upper triangle. / 状態を持たない対称ペア演算子を `x` の下三角（`i ≥ j`）の列ペアのみに適用し、上三角へ対称に転記して対称行列を返します。 |
| `static Matrix<decimal> PairwiseSymmetric<TOperator>(ReadOnlyMatrixSpan<decimal> x)` | Applies a stateless symmetric pairwise operator to all column pairs of `x`, evaluating only the lower triangle (`i ≥ j`) and mirroring to the upper triangle. / 状態を持たない対称ペア演算子を `x` の下三角（`i ≥ j`）の列ペアのみに適用し、上三角へ対称に転記して対称行列を返します。 |
| `static Matrix<Complex> PairwiseSymmetric<TOperator>(ReadOnlyMatrixSpan<Complex> x)` | Applies a stateless symmetric pairwise operator to all column pairs of `x`, evaluating only the lower triangle (`i ≥ j`) and mirroring to the upper triangle. / 状態を持たない対称ペア演算子を `x` の下三角（`i ≥ j`）の列ペアのみに適用し、上三角へ対称に転記して対称行列を返します。 |
| `static MatrixSpan<Half> PairwiseSymmetric<TOperator>(ReadOnlyMatrixSpan<Half> x, MatrixSpan<Half> destination)  (+3 overloads)` | Applies a stateless symmetric pairwise operator to all column pairs of `x` and writes the full symmetric matrix to `destination`. / 状態を持たない対称ペア演算子を `x` の列ペアに適用し、対称行列全体を `destination` に書き込みます。 |
| `static Matrix<T> PairwiseSymmetric<T, TOperator>(ReadOnlyMatrixSpan<T> x, TOperator op)  (+2 overloads)` | Applies a stateful symmetric pairwise operator `op` to all column pairs of `x`, evaluating only the lower triangle (`i ≥ j`) and mirroring to the upper triangle. / 状態を持つ対称ペア演算子 `op` を `x` の下三角（`i ≥ j`）の列ペアのみに適用し、上三角へ対称に転記して対称行列を返します。 |
| `static MatrixSpan<decimal> PairwiseSymmetric<TOperator>(ReadOnlyMatrixSpan<decimal> x, MatrixSpan<decimal> destination)` | Applies a stateless symmetric pairwise operator to all column pairs of `x` and writes the full symmetric matrix to `destination`. / 状態を持たない対称ペア演算子を `x` の列ペアに適用し、対称行列全体を `destination` に書き込みます。 |
| `static MatrixSpan<Complex> PairwiseSymmetric<TOperator>(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Applies a stateless symmetric pairwise operator to all column pairs of `x` and writes the full symmetric matrix to `destination`. / 状態を持たない対称ペア演算子を `x` の列ペアに適用し、対称行列全体を `destination` に書き込みます。 |
| `static MatrixSpan<T> PairwiseSymmetric<T, TOperator>(ReadOnlyMatrixSpan<T> x, TOperator op, MatrixSpan<T> destination)  (+2 overloads)` | Applies a stateful symmetric pairwise operator `op` to all column pairs of `x` and writes the full symmetric matrix to `destination`. / 状態を持つ対称ペア演算子 `op` を `x` の列ペアに適用し、対称行列全体を `destination` に書き込みます。 |
| `static Vector<double> Phase(ReadOnlyVectorSpan<Complex> x)` | Computes the phase angle `atan2(im, re)` in `[-π, π]` of each element in a complex vector. / 複素数ベクトルの各要素の偏角 `atan2(im, re)`（範囲 `[-π, π]`）を計算します。 |
| `static Matrix<double> Phase(ReadOnlyMatrixSpan<Complex> x)` | Computes the phase angle `atan2(im, re)` in `[-π, π]` of each element in a complex matrix. / 複素数行列の各要素の偏角 `atan2(im, re)`（範囲 `[-π, π]`）を計算します。 |
| `static VectorSpan<double> Phase(ReadOnlyVectorSpan<Complex> x, VectorSpan<double> destination)` | Computes the phase angle `atan2(im, re)` of each element in a complex vector and writes the result to `destination`. / 複素数ベクトルの各要素の偏角 `atan2(im, re)` を計算し、`destination` に書き込みます。 |
| `static MatrixSpan<double> Phase(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<double> destination)` | Computes the phase angle `atan2(im, re)` of each element in a complex matrix and writes the result to `destination`. / 複素数行列の各要素の偏角 `atan2(im, re)` を計算し、`destination` に書き込みます。 |
| `static T Pow<T>(T x, T y)` | Computes `x` raised to the power `y` (`x^y`). / `x` の `y` 乗（`x^y`）を計算します。 |
| `static Vector<T> Pow<T>(ReadOnlyVectorSpan<T> x, T y)  (+2 overloads)` | Applies `Pow` elementwise to the input vector and returns a new vector. / `Pow` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Pow<T>(ReadOnlyMatrixSpan<T> x, T y)  (+2 overloads)` | Applies `Pow` elementwise to the input matrix and returns a new matrix. / `Pow` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static Vector<T> Pow<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Applies `Pow` elementwise to the input vector and returns a new vector. / `Pow` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Pow<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Applies `Pow` elementwise to the input matrix and returns a new matrix. / `Pow` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Pow<T>(ReadOnlyVectorSpan<T> x, T y, VectorSpan<T> destination)  (+2 overloads)` | Applies `Pow` elementwise to the input vector, writes the result to `destination`, and returns it. / `Pow` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Pow<T>(ReadOnlyMatrixSpan<T> x, T y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Pow` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Pow` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Pow<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Applies `Pow` elementwise to the input vector, writes the result to `destination`, and returns it. / `Pow` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Pow<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Pow` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Pow` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Quantile<T>(ReadOnlyVectorSpan<T> x, double probability)  (+2 overloads)` | Computes the quantile `Q(p)` of the elements in a vector. / ベクトル要素の分位点 `Q(p)` を計算します。 |
| `static T Quantile<T>(ReadOnlyVectorSpan<T> x, double probability, bool ignoreNaN)  (+2 overloads)` | Computes the quantile of the elements in a vector, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、ベクトル要素の分位点を計算します。 |
| `static Vector<T> Quantiles<T>(ReadOnlyVectorSpan<T> x, ReadOnlySpan<double> probabilities)  (+2 overloads)` | Computes quantiles of the elements in a vector at multiple probabilities. / ベクトル要素に対して複数の確率における分位点を計算します。 |
| `static VectorSpan<T> Quantiles<T>(ReadOnlyVectorSpan<T> x, ReadOnlySpan<double> probabilities, VectorSpan<T> destination)  (+2 overloads)` | Computes quantiles of the elements in a vector at multiple probabilities and writes the result to `destination`. / ベクトル要素に対して複数の確率における分位点を計算し、`destination` に書き込みます。 |
| `static Vector<T> Quantiles<T>(ReadOnlyVectorSpan<T> x, ReadOnlySpan<double> probabilities, bool ignoreNaN)  (+2 overloads)` | Computes quantiles of the elements in a vector at multiple probabilities, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、ベクトル要素に対する複数の確率の分位点を計算します。 |
| `static VectorSpan<T> Quantiles<T>(ReadOnlyVectorSpan<T> x, ReadOnlySpan<double> probabilities, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes quantiles of the elements in a vector at multiple probabilities, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して複数の確率の分位点を計算し、`destination` に書き込みます。 |
| `static Vector<double> Real(ReadOnlyVectorSpan<Complex> x)` | Extracts the real part of each element in a complex vector. / 複素数ベクトルの各要素の実部を抽出します。 |
| `static Matrix<double> Real(ReadOnlyMatrixSpan<Complex> x)` | Extracts the real part of each element in a complex matrix. / 複素数行列の各要素の実部を抽出します。 |
| `static VectorSpan<double> Real(ReadOnlyVectorSpan<Complex> x, VectorSpan<double> destination)` | Extracts the real part of each element in a complex vector and writes the result to `destination`. / 複素数ベクトルの各要素の実部を抽出し、`destination` に書き込みます。 |
| `static MatrixSpan<double> Real(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<double> destination)` | Extracts the real part of each element in a complex matrix and writes the result to `destination`. / 複素数行列の各要素の実部を抽出し、`destination` に書き込みます。 |
| `static T Reciprocal<T>(T x)` | Computes the reciprocal `1 / x`. / 逆数 `1 / x` を計算します。 |
| `static Vector<T> Reciprocal<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Reciprocal` elementwise to the input vector and returns a new vector. / `Reciprocal` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Reciprocal<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Reciprocal` elementwise to the input matrix and returns a new matrix. / `Reciprocal` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Reciprocal<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Reciprocal` elementwise to the input vector, writes the result to `destination`, and returns it. / `Reciprocal` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Reciprocal<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Reciprocal` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Reciprocal` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Relu<T>(T x)` | Computes the rectified linear unit `max(x, 0)`. / ReLU 関数 `max(x, 0)` を計算します。 |
| `static Vector<T> Relu<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Relu` elementwise to the input vector and returns a new vector. / `Relu` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Relu<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Relu` elementwise to the input matrix and returns a new matrix. / `Relu` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Relu<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Relu` elementwise to the input vector, writes the result to `destination`, and returns it. / `Relu` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Relu<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Relu` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Relu` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static int[] RowIndexOfMax<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Returns the zero-based column index of the first maximum element in each row of a matrix. / 行列の各行について、最大値を持つ最初の要素の列インデックスを返します。 |
| `static Span<int> RowIndexOfMax<T>(ReadOnlyMatrixSpan<T> x, Span<int> destination)  (+2 overloads)` | Computes the zero-based column index of the first maximum element in each row of a matrix and writes the result to `destination`. / 行列の各行で最大値を持つ最初の要素の列インデックスを計算し、`destination` に書き込みます。 |
| `static int[] RowIndexOfMin<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Returns the zero-based column index of the first minimum element in each row of a matrix. / 行列の各行について、最小値を持つ最初の要素の列インデックスを返します。 |
| `static Span<int> RowIndexOfMin<T>(ReadOnlyMatrixSpan<T> x, Span<int> destination)  (+2 overloads)` | Computes the zero-based column index of the first minimum element in each row of a matrix and writes the result to `destination`. / 行列の各行で最小値を持つ最初の要素の列インデックスを計算し、`destination` に書き込みます。 |
| `static Matrix<T> RowLogSoftmax<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the log-softmax independently for each row of a matrix. / 行列の各行ごとに対数ソフトマックスを計算します。 |
| `static MatrixSpan<T> RowLogSoftmax<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Computes the log-softmax independently for each row of a matrix and writes the result to `destination`. / 行列の各行ごとに対数ソフトマックスを計算し、`destination` に書き込みます。 |
| `static Vector<T> RowLogSumExp<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the log-sum-exp `ln Σ exp` of each row in a matrix. / 行列の各行の `ln Σ exp` を計算します。 |
| `static VectorSpan<T> RowLogSumExp<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the log-sum-exp `ln Σ exp` of each row in a matrix and writes the result to `destination`. / 行列の各行の `ln Σ exp` を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowMax<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the maximum element of each row in a matrix. / 行列の各行の最大値を計算します。 |
| `static VectorSpan<T> RowMax<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the maximum element of each row in a matrix and writes the result to `destination`. / 行列の各行の最大値を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowMax<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the maximum element of each row in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各行の最大値を計算します。 |
| `static VectorSpan<T> RowMax<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the maximum element of each row in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各行の最大値を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowMeans<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the arithmetic mean of each row in a matrix. / 行列の各行の算術平均を計算します。 |
| `static VectorSpan<T> RowMeans<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the arithmetic mean of each row in a matrix and writes the result to `destination`. / 行列の各行の算術平均を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowMeans<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the arithmetic mean of each row in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各行の算術平均を計算します。 |
| `static VectorSpan<T> RowMeans<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the arithmetic mean of each row in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各行の算術平均を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowMedians<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the median of each row in a matrix. / 行列の各行の中央値を計算します。 |
| `static VectorSpan<T> RowMedians<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the median of each row in a matrix and writes the result to `destination`. / 行列の各行の中央値を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowMedians<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the median of each row in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各行の中央値を計算します。 |
| `static VectorSpan<T> RowMedians<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the median of each row in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各行の中央値を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowMin<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the minimum element of each row in a matrix. / 行列の各行の最小値を計算します。 |
| `static VectorSpan<T> RowMin<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the minimum element of each row in a matrix and writes the result to `destination`. / 行列の各行の最小値を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowMin<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the minimum element of each row in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各行の最小値を計算します。 |
| `static VectorSpan<T> RowMin<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the minimum element of each row in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各行の最小値を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowNorms<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the Euclidean (L2) norm of each row in a matrix. / 行列の各行のユークリッドノルムを計算します。 |
| `static VectorSpan<T> RowNorms<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the Euclidean (L2) norm of each row in a matrix and writes the result to `destination`. / 行列の各行のユークリッドノルムを計算し、`destination` に書き込みます。 |
| `static Vector<T> RowQuantiles<T>(ReadOnlyMatrixSpan<T> x, double probability)  (+2 overloads)` | Computes the quantile of each row in a matrix. / 行列の各行の分位点を計算します。 |
| `static VectorSpan<T> RowQuantiles<T>(ReadOnlyMatrixSpan<T> x, double probability, VectorSpan<T> destination)  (+2 overloads)` | Computes the quantile of each row in a matrix and writes the result to `destination`. / 行列の各行の分位点を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowQuantiles<T>(ReadOnlyMatrixSpan<T> x, double probability, bool ignoreNaN)  (+2 overloads)` | Computes the quantile of each row in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各行の分位点を計算します。 |
| `static VectorSpan<T> RowQuantiles<T>(ReadOnlyMatrixSpan<T> x, double probability, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the quantile of each row in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各行の分位点を計算し、`destination` に書き込みます。 |
| `static Matrix<T> RowSoftmax<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the softmax distribution independently for each row of a matrix. / 行列の各行ごとにソフトマックス分布を計算します。 |
| `static MatrixSpan<T> RowSoftmax<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Computes the softmax distribution independently for each row of a matrix and writes the result to `destination`. / 行列の各行ごとにソフトマックス分布を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowStandardDeviations<T>(ReadOnlyMatrixSpan<T> x, int correction)  (+2 overloads)` | Computes the standard deviation of each row in a matrix. / 行列の各行の標準偏差を計算します。 |
| `static VectorSpan<T> RowStandardDeviations<T>(ReadOnlyMatrixSpan<T> x, int correction, VectorSpan<T> destination)  (+2 overloads)` | Computes the standard deviation of each row in a matrix and writes the result to `destination`. / 行列の各行の標準偏差を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowSums<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the sum of each row in a matrix. / 行列の各行の総和を計算します。 |
| `static VectorSpan<T> RowSums<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the sum of each row in a matrix and writes the result to `destination`. / 行列の各行の総和を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowSums<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the sum of each row in a matrix, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、行列の各行の総和を計算します。 |
| `static VectorSpan<T> RowSums<T>(ReadOnlyMatrixSpan<T> x, bool ignoreNaN, VectorSpan<T> destination)  (+2 overloads)` | Computes the sum of each row in a matrix, optionally excluding `NaN` values, and writes the result to `destination`. / 必要に応じて `NaN` を除外して行列の各行の総和を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowSumsOfSquares<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the sum of squares of each row in a matrix. / 行列の各行の平方和を計算します。 |
| `static VectorSpan<T> RowSumsOfSquares<T>(ReadOnlyMatrixSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the sum of squares of each row in a matrix and writes the result to `destination`. / 行列の各行の平方和を計算し、`destination` に書き込みます。 |
| `static Vector<T> RowVariances<T>(ReadOnlyMatrixSpan<T> x, int correction)  (+2 overloads)` | Computes the variance of each row in a matrix. / 行列の各行の分散を計算します。 |
| `static VectorSpan<T> RowVariances<T>(ReadOnlyMatrixSpan<T> x, int correction, VectorSpan<T> destination)  (+2 overloads)` | Computes the variance of each row in a matrix and writes the result to `destination`. / 行列の各行の分散を計算し、`destination` に書き込みます。 |
| `static T Selu<T>(T x)` | Computes the scaled exponential linear unit `λ · ELU(x; α)` using the Klambauer et al. (2017) constants. / Klambauer ら (2017) の定数を用いて SELU `λ · ELU(x; α)` を計算します。 |
| `static Vector<T> Selu<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Selu` elementwise to the input vector and returns a new vector. / `Selu` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Selu<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Selu` elementwise to the input matrix and returns a new matrix. / `Selu` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Selu<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Selu` elementwise to the input vector, writes the result to `destination`, and returns it. / `Selu` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Selu<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Selu` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Selu` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Silu<T>(T x)` | Computes the sigmoid linear unit (SiLU / Swish) `x · σ(x) = x / (1 + e⁻ˣ)`. / SiLU（Swish）関数 `x · σ(x) = x / (1 + e⁻ˣ)` を計算します。 |
| `static Vector<T> Silu<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Silu` elementwise to the input vector and returns a new vector. / `Silu` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Silu<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Silu` elementwise to the input matrix and returns a new matrix. / `Silu` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static T Silu<T>(T x, bool approximate)` | Computes the SiLU (Swish) function `x · σ(x)`, optionally using a fast approximation for `Single`. / SiLU（Swish）関数 `x · σ(x)` を計算します（`Single` では高速な近似式を選択可能）。 |
| `static Vector<T> Silu<T>(ReadOnlyVectorSpan<T> x, bool approximate)  (+2 overloads)` | Applies the SiLU function elementwise to a vector, optionally using a fast approximation for `Single`. / ベクトルの各要素に SiLU 関数を適用します（`Single` では高速な近似式を選択可能）。 |
| `static Matrix<T> Silu<T>(ReadOnlyMatrixSpan<T> x, bool approximate)  (+2 overloads)` | Applies the SiLU function elementwise to a matrix, optionally using a fast approximation for `Single`. / 行列の各要素に SiLU 関数を適用します（`Single` では高速な近似式を選択可能）。 |
| `static VectorSpan<T> Silu<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Silu` elementwise to the input vector, writes the result to `destination`, and returns it. / `Silu` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Silu<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Silu` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Silu` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Silu<T>(ReadOnlyVectorSpan<T> x, bool approximate, VectorSpan<T> destination)  (+2 overloads)` | Applies the SiLU function elementwise to a vector and writes the result to `destination`. / ベクトルの各要素に SiLU 関数を適用し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Silu<T>(ReadOnlyMatrixSpan<T> x, bool approximate, MatrixSpan<T> destination)  (+2 overloads)` | Applies the SiLU function elementwise to a matrix and writes the result to `destination`. / 行列の各要素に SiLU 関数を適用し、`destination` に書き込みます。 |
| `static T Sin<T>(T x)` | Computes the sine `sin(x)`. / 正弦 `sin(x)` を計算します。 |
| `static Vector<T> Sin<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Sin` elementwise to the input vector and returns a new vector. / `Sin` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Sin<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Sin` elementwise to the input matrix and returns a new matrix. / `Sin` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Sin<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Sin` elementwise to the input vector, writes the result to `destination`, and returns it. / `Sin` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Sin<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Sin` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Sin` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static Vector<T> SoftThreshold<T>(ReadOnlyVectorSpan<T> x, T threshold)` | Applies elementwise soft thresholding `sign(x) · max(\|x\| - threshold, 0)` to a vector. / ベクトルに対して要素ごとの軟判定しきい値 `sign(x) · max(\|x\| - threshold, 0)` を適用します。 |
| `static Matrix<T> SoftThreshold<T>(ReadOnlyMatrixSpan<T> x, T threshold)` | Applies elementwise soft thresholding `sign(x) · max(\|x\| - threshold, 0)` to a matrix. / 行列に対して要素ごとの軟判定しきい値 `sign(x) · max(\|x\| - threshold, 0)` を適用します。 |
| `static VectorSpan<T> SoftThreshold<T>(ReadOnlyVectorSpan<T> x, T threshold, VectorSpan<T> destination)` | Applies elementwise soft thresholding to a vector and writes the result to `destination`. / ベクトルに対して要素ごとの軟判定しきい値を適用し、`destination` に書き込みます。 |
| `static MatrixSpan<T> SoftThreshold<T>(ReadOnlyMatrixSpan<T> x, T threshold, MatrixSpan<T> destination)` | Applies elementwise soft thresholding to a matrix and writes the result to `destination`. / 行列に対して要素ごとの軟判定しきい値を適用し、`destination` に書き込みます。 |
| `static Vector<T> Softmax<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the softmax distribution over a vector. / ベクトル全体に対するソフトマックス分布を計算します。 |
| `static VectorSpan<T> Softmax<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Computes the softmax distribution over a vector and writes the result to `destination`. / ベクトル全体に対するソフトマックス分布を計算し、`destination` に書き込みます。 |
| `static T SoftmaxCrossEntropy<T>(ReadOnlyMatrixSpan<T> logits, ReadOnlySpan<int> labels)  (+2 overloads)` | Computes the summed softmax cross-entropy loss `-Σₙ ln softmax(Z[:, n])[t[n]]` for integer class labels. / 整数クラスラベルに対するソフトマックス交差エントロピーの総和 `-Σₙ ln softmax(Z[:, n])[t[n]]` を計算します。 |
| `static T SoftmaxCrossEntropy<T>(ReadOnlyVectorSpan<T> logits, int label)  (+2 overloads)` | Computes the softmax cross-entropy loss `-ln softmax(z)[t]` for a single sample. / 単一標本のソフトマックス交差エントロピー `-ln softmax(z)[t]` を計算します。 |
| `static T SoftmaxCrossEntropy<T>(ReadOnlyMatrixSpan<T> logits, ReadOnlyMatrixSpan<T> targets)  (+2 overloads)` | Computes the summed softmax cross-entropy loss `-Σₙ Σₖ T[k, n]·ln softmax(Z[:, n])[k]` against target distributions. / 目標分布に対するソフトマックス交差エントロピーの総和 `-Σₙ Σₖ T[k, n]·ln softmax(Z[:, n])[k]` を計算します。 |
| `static T SoftmaxCrossEntropy<T>(ReadOnlyVectorSpan<T> logits, ReadOnlyVectorSpan<T> targets)  (+2 overloads)` | Computes the softmax cross-entropy loss `-Σₖ t[k]·ln softmax(z)[k]` for a single sample against a target distribution. / 単一標本における目標分布とのソフトマックス交差エントロピー `-Σₖ t[k]·ln softmax(z)[k]` を計算します。 |
| `static T Softplus<T>(T x)` | Computes the softplus function `ln(1 + eˣ)` without intermediate overflow. / 途中計算でのオーバーフローを回避して Softplus 関数 `ln(1 + eˣ)` を計算します。 |
| `static Vector<T> Softplus<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Softplus` elementwise to the input vector and returns a new vector. / `Softplus` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Softplus<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Softplus` elementwise to the input matrix and returns a new matrix. / `Softplus` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static T Softplus<T>(T x, bool approximate)` | Computes the softplus function `ln(1 + eˣ)`, optionally using a fast approximation for `Single`. / Softplus 関数 `ln(1 + eˣ)` を計算します（`Single` では高速な近似式を選択可能）。 |
| `static Vector<T> Softplus<T>(ReadOnlyVectorSpan<T> x, bool approximate)  (+2 overloads)` | Applies the softplus function elementwise to a vector, optionally using a fast approximation for `Single`. / ベクトルの各要素に Softplus 関数を適用します（`Single` では高速な近似式を選択可能）。 |
| `static Matrix<T> Softplus<T>(ReadOnlyMatrixSpan<T> x, bool approximate)  (+2 overloads)` | Applies the softplus function elementwise to a matrix, optionally using a fast approximation for `Single`. / 行列の各要素に Softplus 関数を適用します（`Single` では高速な近似式を選択可能）。 |
| `static VectorSpan<T> Softplus<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Softplus` elementwise to the input vector, writes the result to `destination`, and returns it. / `Softplus` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Softplus<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Softplus` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Softplus` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Softplus<T>(ReadOnlyVectorSpan<T> x, bool approximate, VectorSpan<T> destination)  (+2 overloads)` | Applies the softplus function elementwise to a vector and writes the result to `destination`. / ベクトルの各要素に Softplus 関数を適用し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Softplus<T>(ReadOnlyMatrixSpan<T> x, bool approximate, MatrixSpan<T> destination)  (+2 overloads)` | Applies the softplus function elementwise to a matrix and writes the result to `destination`. / 行列の各要素に Softplus 関数を適用し、`destination` に書き込みます。 |
| `static Tensor<double> Solve(ReadOnlyTensorSpan<double> a, ReadOnlyTensorSpan<double> b)` | Solves the batched linear systems `A[k] · X[k] = B[k]` using slice-wise LU decomposition with partial pivoting. / 各行列スライスごとに部分ピボット付き LU 分解を用いて連立一次方程式 `A[k] · X[k] = B[k]` を解きます。 |
| `static Vector<double> Solve(ReadOnlyMatrixSpan<double> a, ReadOnlyVectorSpan<double> b)` | Solves the linear system `Ax = b` using LU decomposition with partial pivoting. / 部分ピボット付き LU 分解により連立一次方程式 `Ax = b` を解き、解ベクトルを返します。 |
| `static Matrix<double> Solve(ReadOnlyMatrixSpan<double> a, ReadOnlyMatrixSpan<double> b)` | Solves the linear system `AX = B` with multiple right-hand sides using LU decomposition with partial pivoting. / 部分ピボット付き LU 分解により複数右辺の連立一次方程式 `AX = B` を解き、解行列を返します。 |
| `static TensorSpan<double> Solve(ReadOnlyTensorSpan<double> a, ReadOnlyTensorSpan<double> b, TensorSpan<double> destination)` | Solves the batched linear systems `A[k] · X[k] = B[k]` using slice-wise LU decomposition and writes the result to `destination`. / 各行列スライスごとに部分ピボット付き LU 分解を用いて連立一次方程式 `A[k] · X[k] = B[k]` を解き、`destination` に書き込みます。 |
| `static VectorSpan<double> Solve(ReadOnlyMatrixSpan<double> a, ReadOnlyVectorSpan<double> b, VectorSpan<double> destination)` | Solves the linear system `Ax = b` using LU decomposition with partial pivoting and writes the solution to `destination`. / 部分ピボット付き LU 分解により連立一次方程式 `Ax = b` を解き、解を `destination` に書き込みます。 |
| `static MatrixSpan<double> Solve(ReadOnlyMatrixSpan<double> a, ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination)` | Solves the linear system `AX = B` using LU decomposition with partial pivoting and writes the solution to `destination`. / 部分ピボット付き LU 分解により複数右辺の連立一次方程式 `AX = B` を解き、解を `destination` に書き込みます。 |
| `static Tensor<T> SolveLowerTriangular<T>(ReadOnlyTensorSpan<T> a, ReadOnlyTensorSpan<T> b)  (+2 overloads)` | Solves the batched lower-triangular linear systems `L[k] · X[k] = B[k]`. / 各行列スライスについて下三角連立一次方程式 `L[k] · X[k] = B[k]` を解きます。 |
| `static Vector<T> SolveLowerTriangular<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyVectorSpan<T> b)  (+2 overloads)` | Solves the lower-triangular linear system `Lx = b` and returns the solution vector. / 下三角行列を係数とする連立一次方程式 `Lx = b` を解き、解ベクトルを返します。 |
| `static Matrix<T> SolveLowerTriangular<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyMatrixSpan<T> b)  (+2 overloads)` | Solves the lower-triangular linear system `LX = B` with multiple right-hand sides and returns the solution matrix. / 下三角行列を係数とする複数右辺の連立一次方程式 `LX = B` を解き、解行列を返します。 |
| `static TensorSpan<T> SolveLowerTriangular<T>(ReadOnlyTensorSpan<T> a, ReadOnlyTensorSpan<T> b, TensorSpan<T> destination)  (+2 overloads)` | Solves the batched lower-triangular linear systems `L[k] · X[k] = B[k]` and writes the result to `destination`. / 各行列スライスについて下三角連立一次方程式 `L[k] · X[k] = B[k]` を解き、`destination` に書き込みます。 |
| `static VectorSpan<T> SolveLowerTriangular<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyVectorSpan<T> b, VectorSpan<T> destination)  (+2 overloads)` | Solves the lower-triangular linear system `Lx = b` and writes the solution to `destination`. / 下三角行列を係数とする連立一次方程式 `Lx = b` を解き、解を `destination` に書き込みます。 |
| `static MatrixSpan<T> SolveLowerTriangular<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyMatrixSpan<T> b, MatrixSpan<T> destination)  (+2 overloads)` | Solves the lower-triangular linear system `LX = B` and writes the solution to `destination`. / 下三角行列を係数とする複数右辺の連立一次方程式 `LX = B` を解き、解を `destination` に書き込みます。 |
| `static Tensor<T> SolveUpperTriangular<T>(ReadOnlyTensorSpan<T> a, ReadOnlyTensorSpan<T> b)  (+2 overloads)` | Solves the batched upper-triangular linear systems `U[k] · X[k] = B[k]`. / 各行列スライスについて上三角連立一次方程式 `U[k] · X[k] = B[k]` を解きます。 |
| `static Vector<T> SolveUpperTriangular<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyVectorSpan<T> b)  (+2 overloads)` | Solves the upper-triangular linear system `Ux = b` and returns the solution vector. / 上三角行列を係数とする連立一次方程式 `Ux = b` を解き、解ベクトルを返します。 |
| `static Matrix<T> SolveUpperTriangular<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyMatrixSpan<T> b)  (+2 overloads)` | Solves the upper-triangular linear system `UX = B` with multiple right-hand sides and returns the solution matrix. / 上三角行列を係数とする複数右辺の連立一次方程式 `UX = B` を解き、解行列を返します。 |
| `static TensorSpan<T> SolveUpperTriangular<T>(ReadOnlyTensorSpan<T> a, ReadOnlyTensorSpan<T> b, TensorSpan<T> destination)  (+2 overloads)` | Solves the batched upper-triangular linear systems `U[k] · X[k] = B[k]` and writes the result to `destination`. / 各行列スライスについて上三角連立一次方程式 `U[k] · X[k] = B[k]` を解き、`destination` に書き込みます。 |
| `static VectorSpan<T> SolveUpperTriangular<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyVectorSpan<T> b, VectorSpan<T> destination)  (+2 overloads)` | Solves the upper-triangular linear system `Ux = b` and writes the solution to `destination`. / 上三角行列を係数とする連立一次方程式 `Ux = b` を解き、解を `destination` に書き込みます。 |
| `static MatrixSpan<T> SolveUpperTriangular<T>(ReadOnlyMatrixSpan<T> a, ReadOnlyMatrixSpan<T> b, MatrixSpan<T> destination)  (+2 overloads)` | Solves the upper-triangular linear system `UX = B` and writes the solution to `destination`. / 上三角行列を係数とする複数右辺の連立一次方程式 `UX = B` を解き、解を `destination` に書き込みます。 |
| `static Vector<T> Sort<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Returns a new vector containing the elements of `x` sorted in ascending order. / `x` の要素を昇順に並べ替えた新しいベクトルを返します。 |
| `static VectorSpan<T> Sort<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Sorts the elements of `x` in ascending order into `destination`. / `x` の要素を昇順に並べ替え、`destination` に書き込みます。 |
| `static T Sqrt<T>(T x)` | Computes the square root `√x`. / 平方根 `√x` を計算します。 |
| `static Vector<T> Sqrt<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Sqrt` elementwise to the input vector and returns a new vector. / `Sqrt` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Sqrt<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Sqrt` elementwise to the input matrix and returns a new matrix. / `Sqrt` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Sqrt<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Sqrt` elementwise to the input vector, writes the result to `destination`, and returns it. / `Sqrt` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Sqrt<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Sqrt` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Sqrt` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Square<T>(T x)` | Computes the square `x²`. / 2乗 `x²` を計算します。 |
| `static Vector<T> Square<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Square` elementwise to the input vector and returns a new vector. / `Square` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Square<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Square` elementwise to the input matrix and returns a new matrix. / `Square` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Square<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Square` elementwise to the input vector, writes the result to `destination`, and returns it. / `Square` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Square<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Square` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Square` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T SquaredDistance<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Computes the squared Euclidean distance `Σᵢ (xᵢ − yᵢ)²` between two vectors. / 2点間の二乗ユークリッド距離 `Σᵢ (xᵢ − yᵢ)²` を計算します。 |
| `static Matrix<T> SquaredDistance<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Applies `SquaredDistance` to every pair of columns of the input matrices (`result[i, j]` corresponds to column i and column j) and returns a new matrix. / `SquaredDistance` を入力行列の列の組ごとに適用し（`result[i, j]` は列 i と列 j の値）、新しい行列を返します。 |
| `static MatrixSpan<T> SquaredDistance<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Applies `SquaredDistance` to every pair of columns of the input matrices (`result[i, j]` corresponds to column i and column j), writes the result to `destination`, and returns it. / `SquaredDistance` を入力行列の列の組ごとに適用し（`result[i, j]` は列 i と列 j の値）、結果を `destination` に書き込んで返します。 |
| `static T StandardDeviation<T>(ReadOnlyVectorSpan<T> x, int correction)  (+2 overloads)` | Computes the standard deviation `√Variance(x, correction)` of the elements in a vector. / ベクトル要素の標準偏差 `√Variance(x, correction)` を計算します。 |
| `static Tensor<T> Subtract<T>(ReadOnlyTensorSpan<T> x, ReadOnlyTensorSpan<T> y)  (+2 overloads)` | Computes the elementwise difference `X[k] - Y[k]` of two tensors. / 2つのテンソルの要素ごとの差 `X[k] - Y[k]` を計算します。 |
| `static Vector<T> Subtract<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Computes the elementwise difference `x - y` of two vectors. / 2つのベクトルの要素ごとの差 `x - y` を計算します。 |
| `static Matrix<T> Subtract<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y)  (+2 overloads)` | Computes the elementwise difference `x - y` of two matrices. / 2つの行列の要素ごとの差 `x - y` を計算します。 |
| `static Vector<T> Subtract<T>(ReadOnlyVectorSpan<T> x, T scalar)` | Subtracts a scalar from every element of a vector (`x - scalar`). / ベクトルの全要素からスカラーを減算します（`x - scalar`）。 |
| `static Matrix<T> Subtract<T>(ReadOnlyMatrixSpan<T> x, T scalar)` | Subtracts a scalar from every element of a matrix (`x - scalar`). / 行列の全要素からスカラーを減算します（`x - scalar`）。 |
| `static TensorSpan<T> Subtract<T>(ReadOnlyTensorSpan<T> x, ReadOnlyTensorSpan<T> y, TensorSpan<T> destination)  (+2 overloads)` | Computes the elementwise difference `X[k] - Y[k]` of two tensors and writes the result to `destination`. / 2つのテンソルの要素ごとの差 `X[k] - Y[k]` を計算し、`destination` に書き込みます。 |
| `static VectorSpan<T> Subtract<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Computes the elementwise difference `x - y` of two vectors and writes the result to `destination`. / 2つのベクトルの要素ごとの差 `x - y` を計算し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Subtract<T>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, MatrixSpan<T> destination)  (+2 overloads)` | Computes the elementwise difference `x - y` of two matrices and writes the result to `destination`. / 2つの行列の要素ごとの差 `x - y` を計算し、`destination` に書き込みます。 |
| `static VectorSpan<T> Subtract<T>(ReadOnlyVectorSpan<T> x, T scalar, VectorSpan<T> destination)` | Subtracts a scalar from every element of a vector and writes the result to `destination`. / ベクトルの全要素からスカラーを減算し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Subtract<T>(ReadOnlyMatrixSpan<T> x, T scalar, MatrixSpan<T> destination)` | Subtracts a scalar from every element of a matrix and writes the result to `destination`. / 行列の全要素からスカラーを減算し、`destination` に書き込みます。 |
| `static T Sum<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the sum `Σ x[i]` of the elements in a vector. / ベクトル要素の総和 `Σ x[i]` を計算します。 |
| `static T Sum<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the sum of all elements in a matrix. / 行列の全要素の総和を計算します。 |
| `static T Sum<T>(ReadOnlyVectorSpan<T> x, bool ignoreNaN)  (+2 overloads)` | Computes the sum of the elements in a vector, optionally excluding `NaN` values. / 必要に応じて `NaN` を除外して、ベクトル要素の総和を計算します。 |
| `static Matrix<T> SumMatrices<T>(ReadOnlyTensorSpan<T> x)  (+2 overloads)` | Sums a tensor over its matrix index axis. / テンソルの行列番号の軸に沿って総和を計算します。 |
| `static MatrixSpan<T> SumMatrices<T>(ReadOnlyTensorSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Sums a tensor over its matrix index axis and writes the result to the destination. / テンソルの行列番号の軸に沿う総和を出力先に書き込みます。 |
| `static T SumOfSquares<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Computes the sum of squares `Σ x[i]²` of the elements in a vector. / ベクトル要素の平方和 `Σ x[i]²` を計算します。 |
| `static T SumOfSquares<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the sum of squares of all elements in a matrix. / 行列の全要素の平方和を計算します。 |
| `static T Tan<T>(T x)` | Computes the tangent `tan(x)`. / 正接 `tan(x)` を計算します。 |
| `static Vector<T> Tan<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Tan` elementwise to the input vector and returns a new vector. / `Tan` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Tan<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Tan` elementwise to the input matrix and returns a new matrix. / `Tan` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static VectorSpan<T> Tan<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Tan` elementwise to the input vector, writes the result to `destination`, and returns it. / `Tan` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Tan<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Tan` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Tan` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static T Tanh<T>(T x)` | Computes the hyperbolic tangent `tanh(x)`. / 双曲線正接 `tanh(x)` を計算します。 |
| `static Vector<T> Tanh<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Applies `Tanh` elementwise to the input vector and returns a new vector. / `Tanh` をベクトルの要素ごとに適用し、新しいベクトルを返します。 |
| `static Matrix<T> Tanh<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Applies `Tanh` elementwise to the input matrix and returns a new matrix. / `Tanh` を行列の要素ごとに適用し、新しい行列を返します。 |
| `static T Tanh<T>(T x, bool approximate)` | Computes the hyperbolic tangent `tanh(x)`, optionally using a fast approximation for `Single`. / 双曲線正接 `tanh(x)` を計算します（`Single` では高速な近似式を選択可能）。 |
| `static Vector<T> Tanh<T>(ReadOnlyVectorSpan<T> x, bool approximate)  (+2 overloads)` | Computes the hyperbolic tangent `tanh(x)` elementwise for a vector, optionally using a fast approximation for `Single`. / ベクトルの各要素の双曲線正接 `tanh(x)` を計算します（`Single` では高速な近似式を選択可能）。 |
| `static Matrix<T> Tanh<T>(ReadOnlyMatrixSpan<T> x, bool approximate)  (+2 overloads)` | Computes the hyperbolic tangent `tanh(x)` elementwise for a matrix, optionally using a fast approximation for `Single`. / 行列の各要素の双曲線正接 `tanh(x)` を計算します（`Single` では高速な近似式を選択可能）。 |
| `static VectorSpan<T> Tanh<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Applies `Tanh` elementwise to the input vector, writes the result to `destination`, and returns it. / `Tanh` をベクトルの要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static MatrixSpan<T> Tanh<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Applies `Tanh` elementwise to the input matrix, writes the result to `destination`, and returns it. / `Tanh` を行列の要素ごとに適用し、結果を `destination` に書き込んで返します。 |
| `static VectorSpan<T> Tanh<T>(ReadOnlyVectorSpan<T> x, bool approximate, VectorSpan<T> destination)  (+2 overloads)` | Computes the hyperbolic tangent `tanh(x)` elementwise for a vector and writes the results to `destination`, optionally using a fast approximation for `Single`. / ベクトルの各要素の双曲線正接 `tanh(x)` を計算し、`destination` に書き込みます（`Single` では高速な近似式を選択可能）。 |
| `static MatrixSpan<T> Tanh<T>(ReadOnlyMatrixSpan<T> x, bool approximate, MatrixSpan<T> destination)  (+2 overloads)` | Computes the hyperbolic tangent `tanh(x)` elementwise for a matrix and writes the results to `destination`, optionally using a fast approximation for `Single`. / 行列の各要素の双曲線正接 `tanh(x)` を計算し、`destination` に書き込みます（`Single` では高速な近似式を選択可能）。 |
| `static T Trace<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Computes the sum of the main diagonal of a matrix. / 行列の主対角成分の和を計算します。 |
| `static Tensor<T> Transpose<T>(ReadOnlyTensorSpan<T> x)  (+2 overloads)` | Returns a newly allocated tensor with each matrix slice transposed (`B[i, j, k] = A[j, i, k]`). / 各行列スライスを転置した新しいテンソル（`B[i, j, k] = A[j, i, k]`）を返します。 |
| `static Matrix<T> Transpose<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Returns a newly allocated transposed copy `Aᵀ` of the input matrix. / 入力行列を転置した新しいコピー `Aᵀ` を返します。 |
| `static TensorSpan<T> Transpose<T>(ReadOnlyTensorSpan<T> x, TensorSpan<T> destination)  (+2 overloads)` | Writes the slice-wise transpose `A[:, :, k]ᵀ` into `destination`. / 各行列スライスの転置 `A[:, :, k]ᵀ` を `destination` に書き込みます。 |
| `static MatrixSpan<T> Transpose<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Writes the transpose `Aᵀ` of the input matrix into `destination`. / 入力行列の転置 `Aᵀ` を `destination` に書き込みます。 |
| `static T Variance<T>(ReadOnlyVectorSpan<T> x, int correction)  (+2 overloads)` | Computes the variance `Σ(x[i] - mean)² / (n - correction)` of the elements in a vector. / ベクトル要素の分散 `Σ(x[i] - mean)² / (n - correction)` を計算します。 |
| `static Matrix<T> Wedge<T>(ReadOnlyVectorSpan<T> u, ReadOnlyVectorSpan<T> v)  (+2 overloads)` | Computes the wedge product `u vᵀ − v uᵀ` of two vectors of the same length. / 同じ長さの 2 つのベクトルのウェッジ積 `u vᵀ − v uᵀ` を計算します。 |
| `static MatrixSpan<T> Wedge<T>(ReadOnlyVectorSpan<T> u, ReadOnlyVectorSpan<T> v, MatrixSpan<T> destination)  (+2 overloads)` | Writes the wedge product `u vᵀ − v uᵀ` of two vectors to `destination`. / 2 つのベクトルのウェッジ積 `u vᵀ − v uᵀ` を `destination` に書き込みます。 |
| `static Tensor<Half> Zip<TOperator>(ReadOnlyTensorSpan<Half> x, ReadOnlyTensorSpan<Half> y)  (+3 overloads)` | Applies a stateless binary operator `TOperator` elementwise to two tensors. / 状態を持たない2引数演算子 `TOperator` を2つのテンソルの対応する要素ごとに適用します。 |
| `static Vector<Half> Zip<TOperator>(ReadOnlyVectorSpan<Half> x, ReadOnlyVectorSpan<Half> y)  (+3 overloads)` | Applies a stateless binary operator `TOperator` elementwise to two vectors (`result[i] = TOperator(x[i], y[i])`). / 状態を持たない2引数演算子 `TOperator` を2つのベクトルの対応する要素ごとに適用します（`result[i] = TOperator(x[i], y[i])`）。 |
| `static Matrix<Half> Zip<TOperator>(ReadOnlyMatrixSpan<Half> x, ReadOnlyMatrixSpan<Half> y)  (+3 overloads)` | Applies a stateless binary operator `TOperator` elementwise to two matrices (`result[i, j] = TOperator(x[i, j], y[i, j])`). / 状態を持たない2引数演算子 `TOperator` を2つの行列の対応する要素ごとに適用します（`result[i, j] = TOperator(x[i, j], y[i, j])`）。 |
| `static Matrix<decimal> Zip<TOperator>(ReadOnlyMatrixSpan<decimal> x, ReadOnlyMatrixSpan<decimal> y)` | Applies a stateless binary operator `TOperator` elementwise to two matrices (`result[i, j] = TOperator(x[i, j], y[i, j])`). / 状態を持たない2引数演算子 `TOperator` を2つの行列の対応する要素ごとに適用します（`result[i, j] = TOperator(x[i, j], y[i, j])`）。 |
| `static Matrix<Complex> Zip<TOperator>(ReadOnlyMatrixSpan<Complex> x, ReadOnlyMatrixSpan<Complex> y)` | Applies a stateless binary operator `TOperator` elementwise to two matrices (`result[i, j] = TOperator(x[i, j], y[i, j])`). / 状態を持たない2引数演算子 `TOperator` を2つの行列の対応する要素ごとに適用します（`result[i, j] = TOperator(x[i, j], y[i, j])`）。 |
| `static Tensor<decimal> Zip<TOperator>(ReadOnlyTensorSpan<decimal> x, ReadOnlyTensorSpan<decimal> y)` | Applies a stateless binary operator `TOperator` elementwise to two tensors. / 状態を持たない2引数演算子 `TOperator` を2つのテンソルの対応する要素ごとに適用します。 |
| `static Tensor<Complex> Zip<TOperator>(ReadOnlyTensorSpan<Complex> x, ReadOnlyTensorSpan<Complex> y)` | Applies a stateless binary operator `TOperator` elementwise to two tensors. / 状態を持たない2引数演算子 `TOperator` を2つのテンソルの対応する要素ごとに適用します。 |
| `static Vector<decimal> Zip<TOperator>(ReadOnlyVectorSpan<decimal> x, ReadOnlyVectorSpan<decimal> y)` | Applies a stateless binary operator `TOperator` elementwise to two vectors (`result[i] = TOperator(x[i], y[i])`). / 状態を持たない2引数演算子 `TOperator` を2つのベクトルの対応する要素ごとに適用します（`result[i] = TOperator(x[i], y[i])`）。 |
| `static Vector<Complex> Zip<TOperator>(ReadOnlyVectorSpan<Complex> x, ReadOnlyVectorSpan<Complex> y)` | Applies a stateless binary operator `TOperator` elementwise to two vectors (`result[i] = TOperator(x[i], y[i])`). / 状態を持たない2引数演算子 `TOperator` を2つのベクトルの対応する要素ごとに適用します（`result[i] = TOperator(x[i], y[i])`）。 |
| `static TensorSpan<Half> Zip<TOperator>(ReadOnlyTensorSpan<Half> x, ReadOnlyTensorSpan<Half> y, TensorSpan<Half> destination)  (+3 overloads)` | Applies a stateless binary operator `TOperator` elementwise to two tensors and writes the result to `destination`. / 状態を持たない2引数演算子 `TOperator` を2つのテンソルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static Tensor<T> Zip<T, TOperator>(ReadOnlyTensorSpan<T> x, ReadOnlyTensorSpan<T> y, TOperator op)  (+2 overloads)` | Applies a stateful binary operator `op` elementwise to two tensors. / 状態を持つ2引数演算子 `op` を2つのテンソルの対応する要素ごとに適用します。 |
| `static VectorSpan<Half> Zip<TOperator>(ReadOnlyVectorSpan<Half> x, ReadOnlyVectorSpan<Half> y, VectorSpan<Half> destination)  (+3 overloads)` | Applies a stateless binary operator `TOperator` elementwise to two vectors and writes the result to `destination`. / 状態を持たない2引数演算子 `TOperator` を2つのベクトルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static MatrixSpan<Half> Zip<TOperator>(ReadOnlyMatrixSpan<Half> x, ReadOnlyMatrixSpan<Half> y, MatrixSpan<Half> destination)  (+3 overloads)` | Applies a stateless binary operator `TOperator` elementwise to two matrices and writes the result to `destination`. / 状態を持たない2引数演算子 `TOperator` を2つの行列の対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static Vector<T> Zip<T, TOperator>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, TOperator op)  (+2 overloads)` | Applies a stateful binary operator `op` elementwise to two vectors (`result[i] = op(x[i], y[i])`). / 状態を持つ2引数演算子 `op` を2つのベクトルの対応する要素ごとに適用します（`result[i] = op(x[i], y[i])`）。 |
| `static Matrix<T> Zip<T, TOperator>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, TOperator op)  (+2 overloads)` | Applies a stateful binary operator `op` elementwise to two matrices (`result[i, j] = op(x[i, j], y[i, j])`). / 状態を持つ2引数演算子 `op` を2つの行列の対応する要素ごとに適用します（`result[i, j] = op(x[i, j], y[i, j])`）。 |
| `static Vector<Half> Zip<TOperator>(ReadOnlyVectorSpan<Half> x, ReadOnlyVectorSpan<Half> y, ReadOnlyVectorSpan<Half> z)  (+3 overloads)` | Applies a stateless ternary operator `TOperator` elementwise to three vectors (`result[i] = TOperator(x[i], y[i], z[i])`). / 状態を持たない3引数演算子 `TOperator` を3つのベクトルの対応する要素ごとに適用します（`result[i] = TOperator(x[i], y[i], z[i])`）。 |
| `static Matrix<Half> Zip<TOperator>(ReadOnlyMatrixSpan<Half> x, ReadOnlyMatrixSpan<Half> y, ReadOnlyMatrixSpan<Half> z)  (+3 overloads)` | Applies a stateless ternary operator `TOperator` elementwise to three matrices (`result[i, j] = TOperator(x[i, j], y[i, j], z[i, j])`). / 状態を持たない3引数演算子 `TOperator` を3つの行列の対応する要素ごとに適用します（`result[i, j] = TOperator(x[i, j], y[i, j], z[i, j])`）。 |
| `static MatrixSpan<decimal> Zip<TOperator>(ReadOnlyMatrixSpan<decimal> x, ReadOnlyMatrixSpan<decimal> y, MatrixSpan<decimal> destination)` | Applies a stateless binary operator `TOperator` elementwise to two matrices and writes the result to `destination`. / 状態を持たない2引数演算子 `TOperator` を2つの行列の対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> Zip<TOperator>(ReadOnlyMatrixSpan<Complex> x, ReadOnlyMatrixSpan<Complex> y, MatrixSpan<Complex> destination)` | Applies a stateless binary operator `TOperator` elementwise to two matrices and writes the result to `destination`. / 状態を持たない2引数演算子 `TOperator` を2つの行列の対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static Matrix<decimal> Zip<TOperator>(ReadOnlyMatrixSpan<decimal> x, ReadOnlyMatrixSpan<decimal> y, ReadOnlyMatrixSpan<decimal> z)` | Applies a stateless ternary operator `TOperator` elementwise to three matrices (`result[i, j] = TOperator(x[i, j], y[i, j], z[i, j])`). / 状態を持たない3引数演算子 `TOperator` を3つの行列の対応する要素ごとに適用します（`result[i, j] = TOperator(x[i, j], y[i, j], z[i, j])`）。 |
| `static Matrix<Complex> Zip<TOperator>(ReadOnlyMatrixSpan<Complex> x, ReadOnlyMatrixSpan<Complex> y, ReadOnlyMatrixSpan<Complex> z)` | Applies a stateless ternary operator `TOperator` elementwise to three matrices (`result[i, j] = TOperator(x[i, j], y[i, j], z[i, j])`). / 状態を持たない3引数演算子 `TOperator` を3つの行列の対応する要素ごとに適用します（`result[i, j] = TOperator(x[i, j], y[i, j], z[i, j])`）。 |
| `static TensorSpan<decimal> Zip<TOperator>(ReadOnlyTensorSpan<decimal> x, ReadOnlyTensorSpan<decimal> y, TensorSpan<decimal> destination)` | Applies a stateless binary operator `TOperator` elementwise to two tensors and writes the result to `destination`. / 状態を持たない2引数演算子 `TOperator` を2つのテンソルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static TensorSpan<Complex> Zip<TOperator>(ReadOnlyTensorSpan<Complex> x, ReadOnlyTensorSpan<Complex> y, TensorSpan<Complex> destination)` | Applies a stateless binary operator `TOperator` elementwise to two tensors and writes the result to `destination`. / 状態を持たない2引数演算子 `TOperator` を2つのテンソルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static Vector<decimal> Zip<TOperator>(ReadOnlyVectorSpan<decimal> x, ReadOnlyVectorSpan<decimal> y, ReadOnlyVectorSpan<decimal> z)` | Applies a stateless ternary operator `TOperator` elementwise to three vectors (`result[i] = TOperator(x[i], y[i], z[i])`). / 状態を持たない3引数演算子 `TOperator` を3つのベクトルの対応する要素ごとに適用します（`result[i] = TOperator(x[i], y[i], z[i])`）。 |
| `static Vector<Complex> Zip<TOperator>(ReadOnlyVectorSpan<Complex> x, ReadOnlyVectorSpan<Complex> y, ReadOnlyVectorSpan<Complex> z)` | Applies a stateless ternary operator `TOperator` elementwise to three vectors (`result[i] = TOperator(x[i], y[i], z[i])`). / 状態を持たない3引数演算子 `TOperator` を3つのベクトルの対応する要素ごとに適用します（`result[i] = TOperator(x[i], y[i], z[i])`）。 |
| `static VectorSpan<decimal> Zip<TOperator>(ReadOnlyVectorSpan<decimal> x, ReadOnlyVectorSpan<decimal> y, VectorSpan<decimal> destination)` | Applies a stateless binary operator `TOperator` elementwise to two vectors and writes the result to `destination`. / 状態を持たない2引数演算子 `TOperator` を2つのベクトルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static VectorSpan<Complex> Zip<TOperator>(ReadOnlyVectorSpan<Complex> x, ReadOnlyVectorSpan<Complex> y, VectorSpan<Complex> destination)` | Applies a stateless binary operator `TOperator` elementwise to two vectors and writes the result to `destination`. / 状態を持たない2引数演算子 `TOperator` を2つのベクトルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static TensorSpan<T> Zip<T, TOperator>(ReadOnlyTensorSpan<T> x, ReadOnlyTensorSpan<T> y, TOperator op, TensorSpan<T> destination)  (+2 overloads)` | Applies a stateful binary operator `op` elementwise to two tensors and writes the result to `destination`. / 状態を持つ2引数演算子 `op` を2つのテンソルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static VectorSpan<T> Zip<T, TOperator>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, TOperator op, VectorSpan<T> destination)  (+2 overloads)` | Applies a stateful binary operator `op` elementwise to two vectors and writes the result to `destination`. / 状態を持つ2引数演算子 `op` を2つのベクトルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Zip<T, TOperator>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, TOperator op, MatrixSpan<T> destination)  (+2 overloads)` | Applies a stateful binary operator `op` elementwise to two matrices and writes the result to `destination`. / 状態を持つ2引数演算子 `op` を2つの行列の対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static VectorSpan<Half> Zip<TOperator>(ReadOnlyVectorSpan<Half> x, ReadOnlyVectorSpan<Half> y, ReadOnlyVectorSpan<Half> z, VectorSpan<Half> destination)  (+3 overloads)` | Applies a stateless ternary operator `TOperator` elementwise to three vectors and writes the result to `destination`. / 状態を持たない3引数演算子 `TOperator` を3つのベクトルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static MatrixSpan<Half> Zip<TOperator>(ReadOnlyMatrixSpan<Half> x, ReadOnlyMatrixSpan<Half> y, ReadOnlyMatrixSpan<Half> z, MatrixSpan<Half> destination)  (+3 overloads)` | Applies a stateless ternary operator `TOperator` elementwise to three matrices and writes the result to `destination`. / 状態を持たない3引数演算子 `TOperator` を3つの行列の対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static Vector<T> Zip<T, TOperator>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, ReadOnlyVectorSpan<T> z, TOperator op)  (+2 overloads)` | Applies a stateful ternary operator `op` elementwise to three vectors (`result[i] = op(x[i], y[i], z[i])`). / 状態を持つ3引数演算子 `op` を3つのベクトルの対応する要素ごとに適用します（`result[i] = op(x[i], y[i], z[i])`）。 |
| `static Matrix<T> Zip<T, TOperator>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, ReadOnlyMatrixSpan<T> z, TOperator op)  (+2 overloads)` | Applies a stateful ternary operator `op` elementwise to three matrices (`result[i, j] = op(x[i, j], y[i, j], z[i, j])`). / 状態を持つ3引数演算子 `op` を3つの行列の対応する要素ごとに適用します（`result[i, j] = op(x[i, j], y[i, j], z[i, j])`）。 |
| `static MatrixSpan<decimal> Zip<TOperator>(ReadOnlyMatrixSpan<decimal> x, ReadOnlyMatrixSpan<decimal> y, ReadOnlyMatrixSpan<decimal> z, MatrixSpan<decimal> destination)` | Applies a stateless ternary operator `TOperator` elementwise to three matrices and writes the result to `destination`. / 状態を持たない3引数演算子 `TOperator` を3つの行列の対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> Zip<TOperator>(ReadOnlyMatrixSpan<Complex> x, ReadOnlyMatrixSpan<Complex> y, ReadOnlyMatrixSpan<Complex> z, MatrixSpan<Complex> destination)` | Applies a stateless ternary operator `TOperator` elementwise to three matrices and writes the result to `destination`. / 状態を持たない3引数演算子 `TOperator` を3つの行列の対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static VectorSpan<decimal> Zip<TOperator>(ReadOnlyVectorSpan<decimal> x, ReadOnlyVectorSpan<decimal> y, ReadOnlyVectorSpan<decimal> z, VectorSpan<decimal> destination)` | Applies a stateless ternary operator `TOperator` elementwise to three vectors and writes the result to `destination`. / 状態を持たない3引数演算子 `TOperator` を3つのベクトルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static VectorSpan<Complex> Zip<TOperator>(ReadOnlyVectorSpan<Complex> x, ReadOnlyVectorSpan<Complex> y, ReadOnlyVectorSpan<Complex> z, VectorSpan<Complex> destination)` | Applies a stateless ternary operator `TOperator` elementwise to three vectors and writes the result to `destination`. / 状態を持たない3引数演算子 `TOperator` を3つのベクトルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static VectorSpan<T> Zip<T, TOperator>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, ReadOnlyVectorSpan<T> z, TOperator op, VectorSpan<T> destination)  (+2 overloads)` | Applies a stateful ternary operator `op` elementwise to three vectors and writes the result to `destination`. / 状態を持つ3引数演算子 `op` を3つのベクトルの対応する要素ごとに適用し、`destination` に書き込みます。 |
| `static MatrixSpan<T> Zip<T, TOperator>(ReadOnlyMatrixSpan<T> x, ReadOnlyMatrixSpan<T> y, ReadOnlyMatrixSpan<T> z, TOperator op, MatrixSpan<T> destination)  (+2 overloads)` | Applies a stateful ternary operator `op` elementwise to three matrices and writes the result to `destination`. / 状態を持つ3引数演算子 `op` を3つの行列の対応する要素ごとに適用し、`destination` に書き込みます。 |

#### `static class XMath.Constants`

Provides precomputed double-precision values of mathematical constants frequently used in numerical computing. / 数値計算でよく使う数学定数の倍精度の値を、事前計算済みの定数として提供します。

**フィールド・定数**

| メンバー | 説明 |
| --- | --- |
| `const double Catalan` | Catalan's constant `G = β(2)`. / カタラン定数 `G = β(2)`。 |
| `const double DegreesToRadians` | The number of radians in one degree, `π/180`. / 1 度に相当するラジアン `π/180`。 |
| `const double E` | The base of the natural logarithm, `e`. / 自然対数の底 `e`。 |
| `const double EulerGamma` | The Euler–Mascheroni constant `γ`. / オイラー・マスケローニ定数 `γ`。 |
| `const double GoldenRatio` | The golden ratio `φ = (1 + √5)/2`. / 黄金比 `φ = (1 + √5)/2`。 |
| `const double Ln10` | The natural logarithm of 10, `ln 10`. / 10 の自然対数 `ln 10`。 |
| `const double Ln2` | The natural logarithm of 2, `ln 2`. / 2 の自然対数 `ln 2`。 |
| `const double LnPi` | The natural logarithm of `π`, `ln π`. / `π` の自然対数 `ln π`。 |
| `const double LnSqrtPi` | The value of `ln √π = (ln π)/2`. / `ln √π = (ln π)/2` の値。 |
| `const double LnSqrtTwoPi` | The value of `ln √(2π) = ln(2π)/2`. / `ln √(2π) = ln(2π)/2` の値。 |
| `const double LnTwoPi` | The value of `ln(2π)`. / `ln(2π)` の値。 |
| `const double Log10E` | The base-10 logarithm of `e`, `log₁₀ e = 1/ln 10`. / `e` の常用対数 `log₁₀ e = 1/ln 10`。 |
| `const double Log10Of2` | The base-10 logarithm of 2, `log₁₀ 2`. / 2 の常用対数 `log₁₀ 2`。 |
| `const double Log2E` | The base-2 logarithm of `e`, `log₂ e = 1/ln 2`. / `e` の 2 を底とする対数 `log₂ e = 1/ln 2`。 |
| `const double Log2Of10` | The base-2 logarithm of 10, `log₂ 10`. / 10 の 2 を底とする対数 `log₂ 10`。 |
| `const double OneOverPi` | The value of `1/π`. / `1/π` の値。 |
| `const double OneOverSqrt2` | The value of `1/√2 = √2/2`. / `1/√2 = √2/2` の値。 |
| `const double OneOverSqrtPi` | The value of `1/√π`. / `1/√π` の値。 |
| `const double OneOverSqrtTwoPi` | The value of `1/√(2π)`. / `1/√(2π)` の値。 |
| `const double OneOverTwoPi` | The value of `1/(2π)`. / `1/(2π)` の値。 |
| `const double Pi` | The ratio of a circle's circumference to its diameter, `π`. / 円周率 `π`。 |
| `const double PiOver2` | The value of `π/2`. / `π/2` の値。 |
| `const double PiOver4` | The value of `π/4`. / `π/4` の値。 |
| `const double PiSquared` | The value of `π²`. / `π²` の値。 |
| `const double PiSquaredOver6` | The value of `π²/6 = ζ(2)`. / `π²/6 = ζ(2)` の値。 |
| `const double RadiansToDegrees` | The number of degrees in one radian, `180/π`. / 1 ラジアンに相当する度数 `180/π`。 |
| `const double Sqrt2` | The square root of 2, `√2`. / 2 の平方根 `√2`。 |
| `const double Sqrt3` | The square root of 3, `√3`. / 3 の平方根 `√3`。 |
| `const double SqrtPi` | The value of `√π`. / `√π` の値。 |
| `const double SqrtPiOver2` | The value of `√(π/2)`. / `√(π/2)` の値。 |
| `const double SqrtTwoOverPi` | The value of `√(2/π)`. / `√(2/π)` の値。 |
| `const double SqrtTwoPi` | The value of `√(2π)`. / `√(2π)` の値。 |
| `const double Tau` | The ratio of a circle's circumference to its radius, `τ = 2π`. / 円周と半径の比 `τ = 2π`。 |
| `const double TwoOverPi` | The value of `2/π`. / `2/π` の値。 |
| `const double TwoOverSqrtPi` | The value of `2/√π`. / `2/√π` の値。 |
| `const double Zeta3` | Apéry's constant `ζ(3)`. / アペリーの定数 `ζ(3)`。 |

#### `static class XMath.Constants<T>`

Provides mathematical constants rounded directly to the floating-point type `T`. / 数学定数を浮動小数点型 `T` へ直接丸めた値を提供します。

**フィールド・定数**

| メンバー | 説明 |
| --- | --- |
| `static T Catalan` | Catalan's constant `G = β(2)`. / カタラン定数 `G = β(2)`。 |
| `static T DegreesToRadians` | The number of radians in one degree, `π/180`. / 1 度に相当するラジアン `π/180`。 |
| `static T E` | The base of the natural logarithm, `e`. / 自然対数の底 `e`。 |
| `static T EulerGamma` | The Euler–Mascheroni constant `γ`. / オイラー・マスケローニ定数 `γ`。 |
| `static T GoldenRatio` | The golden ratio `φ = (1 + √5)/2`. / 黄金比 `φ = (1 + √5)/2`。 |
| `static T Ln10` | The natural logarithm of 10, `ln 10`. / 10 の自然対数 `ln 10`。 |
| `static T Ln2` | The natural logarithm of 2, `ln 2`. / 2 の自然対数 `ln 2`。 |
| `static T LnPi` | The natural logarithm of `π`, `ln π`. / `π` の自然対数 `ln π`。 |
| `static T LnSqrtPi` | The value of `ln √π = (ln π)/2`. / `ln √π = (ln π)/2` の値。 |
| `static T LnSqrtTwoPi` | The value of `ln √(2π) = ln(2π)/2`. / `ln √(2π) = ln(2π)/2` の値。 |
| `static T LnTwoPi` | The value of `ln(2π)`. / `ln(2π)` の値。 |
| `static T Log10E` | The base-10 logarithm of `e`, `log₁₀ e = 1/ln 10`. / `e` の常用対数 `log₁₀ e = 1/ln 10`。 |
| `static T Log10Of2` | The base-10 logarithm of 2, `log₁₀ 2`. / 2 の常用対数 `log₁₀ 2`。 |
| `static T Log2E` | The base-2 logarithm of `e`, `log₂ e = 1/ln 2`. / `e` の 2 を底とする対数 `log₂ e = 1/ln 2`。 |
| `static T Log2Of10` | The base-2 logarithm of 10, `log₂ 10`. / 10 の 2 を底とする対数 `log₂ 10`。 |
| `static T OneOverPi` | The value of `1/π`. / `1/π` の値。 |
| `static T OneOverSqrt2` | The value of `1/√2 = √2/2`. / `1/√2 = √2/2` の値。 |
| `static T OneOverSqrtPi` | The value of `1/√π`. / `1/√π` の値。 |
| `static T OneOverSqrtTwoPi` | The value of `1/√(2π)`. / `1/√(2π)` の値。 |
| `static T OneOverTwoPi` | The value of `1/(2π)`. / `1/(2π)` の値。 |
| `static T Pi` | The ratio of a circle's circumference to its diameter, `π`. / 円周率 `π`。 |
| `static T PiOver2` | The value of `π/2`. / `π/2` の値。 |
| `static T PiOver4` | The value of `π/4`. / `π/4` の値。 |
| `static T PiSquared` | The value of `π²`. / `π²` の値。 |
| `static T PiSquaredOver6` | The value of `π²/6 = ζ(2)`. / `π²/6 = ζ(2)` の値。 |
| `static T RadiansToDegrees` | The number of degrees in one radian, `180/π`. / 1 ラジアンに相当する度数 `180/π`。 |
| `static T Sqrt2` | The square root of 2, `√2`. / 2 の平方根 `√2`。 |
| `static T Sqrt3` | The square root of 3, `√3`. / 3 の平方根 `√3`。 |
| `static T SqrtPi` | The value of `√π`. / `√π` の値。 |
| `static T SqrtPiOver2` | The value of `√(π/2)`. / `√(π/2)` の値。 |
| `static T SqrtTwoOverPi` | The value of `√(2/π)`. / `√(2/π)` の値。 |
| `static T SqrtTwoPi` | The value of `√(2π)`. / `√(2π)` の値。 |
| `static T Tau` | The ratio of a circle's circumference to its radius, `τ = 2π`. / 円周と半径の比 `τ = 2π`。 |
| `static T TwoOverPi` | The value of `2/π`. / `2/π` の値。 |
| `static T TwoOverSqrtPi` | The value of `2/√π`. / `2/√π` の値。 |
| `static T Zeta3` | Apéry's constant `ζ(3)`. / アペリーの定数 `ζ(3)`。 |

#### `static class XMath.InPlace`

Provides in-place operations that overwrite their input buffer. / 入力バッファをインプレースで上書きする演算を提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static void Abs<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Abs` elementwise in place, overwriting `x`. / `Abs` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Abs<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Abs` elementwise in place, overwriting `x`. / `Abs` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Add<T>(VectorSpan<T> x, T scalar)` | Adds a scalar to every element of a vector in place (`x ← x + scalar`). / ベクトルの全要素にスカラーをインプレースで加算します（`x ← x + scalar`）。 |
| `static void Add<T>(MatrixSpan<T> x, T scalar)` | Adds a scalar to every element of a matrix in place (`x ← x + scalar`). / 行列の全要素にスカラーをインプレースで加算します（`x ← x + scalar`）。 |
| `static void Atan<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Atan` elementwise in place, overwriting `x`. / `Atan` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Atan<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Atan` elementwise in place, overwriting `x`. / `Atan` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Atan2<T>(T y, VectorSpan<T> x)  (+1 overloads)` | Applies `Atan2` elementwise in place, overwriting `x`. / `Atan2` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Atan2<T>(T y, MatrixSpan<T> x)  (+1 overloads)` | Applies `Atan2` elementwise in place, overwriting `x`. / `Atan2` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Atan2<T>(VectorSpan<T> y, T x)  (+1 overloads)` | Applies `Atan2` elementwise in place, overwriting `y`. / `Atan2` を要素ごとにインプレースで適用し、`y` を上書きします。 |
| `static void Atan2<T>(MatrixSpan<T> y, T x)  (+1 overloads)` | Applies `Atan2` elementwise in place, overwriting `y`. / `Atan2` を要素ごとにインプレースで適用し、`y` を上書きします。 |
| `static void Clamp<T>(VectorSpan<T> x, T min, T max)  (+1 overloads)` | Applies `Clamp` elementwise in place, overwriting `x`. / `Clamp` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Clamp<T>(MatrixSpan<T> x, T min, T max)  (+1 overloads)` | Applies `Clamp` elementwise in place, overwriting `x`. / `Clamp` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void ColumnLogSoftmax<T>(MatrixSpan<T> x)` | Computes the column-wise log-softmax of a matrix in place. / 行列の各列ごとの対数ソフトマックスをインプレースで計算します。 |
| `static void ColumnLogSoftmax<T>(Matrix<T> x)` | Computes the column-wise log-softmax of a matrix in place. / 行列の各列ごとの対数ソフトマックスをインプレースで計算します。 |
| `static void ColumnSoftmax<T>(MatrixSpan<T> x)` | Computes the column-wise softmax distribution of a matrix in place. / 行列の各列ごとのソフトマックス分布をインプレースで計算します。 |
| `static void ColumnSoftmax<T>(Matrix<T> x)` | Computes the column-wise softmax distribution of a matrix in place. / 行列の各列ごとのソフトマックス分布をインプレースで計算します。 |
| `static void Cos<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Cos` elementwise in place, overwriting `x`. / `Cos` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Cos<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Cos` elementwise in place, overwriting `x`. / `Cos` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Divide<T>(TensorSpan<T> x, T scalar)  (+1 overloads)` | Divides each element of a tensor by a scalar in place. / テンソルの各要素をインプレースでスカラー除算します。 |
| `static void Divide<T>(VectorSpan<T> x, T y)  (+1 overloads)` | Applies `Divide` elementwise in place, overwriting `x`. / `Divide` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Divide<T>(MatrixSpan<T> x, T y)  (+1 overloads)` | Applies `Divide` elementwise in place, overwriting `x`. / `Divide` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Elu<T>(VectorSpan<T> x, T alpha)  (+1 overloads)` | Applies `Elu` elementwise in place, overwriting `x`. / `Elu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Elu<T>(MatrixSpan<T> x, T alpha)  (+1 overloads)` | Applies `Elu` elementwise in place, overwriting `x`. / `Elu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Exp<T>(VectorSpan<T> x)  (+1 overloads)` | Computes the elementwise exponential of a vector in place (`x ← exp(x)`). / ベクトルの要素ごとの指数関数をインプレースで計算します（`x ← exp(x)`）。 |
| `static void Exp<T>(MatrixSpan<T> x)  (+1 overloads)` | Computes the elementwise exponential of a matrix in place (`x ← exp(x)`). / 行列の要素ごとの指数関数をインプレースで計算します（`x ← exp(x)`）。 |
| `static void Exp<T>(VectorSpan<T> x, bool approximate)  (+1 overloads)` | Computes the elementwise exponential `x ← exp(x)` of a vector in place, optionally using a fast approximation for `Single`. / ベクトルの要素ごとの指数関数 `x ← exp(x)` をインプレースで計算します（`Single` では高速な近似式を選択可能）。 |
| `static void Exp<T>(MatrixSpan<T> x, bool approximate)  (+1 overloads)` | Computes the elementwise exponential `x ← exp(x)` of a matrix in place, optionally using a fast approximation for `Single`. / 行列の要素ごとの指数関数 `x ← exp(x)` をインプレースで計算します（`Single` では高速な近似式を選択可能）。 |
| `static void Expm1<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Expm1` elementwise in place, overwriting `x`. / `Expm1` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Expm1<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Expm1` elementwise in place, overwriting `x`. / `Expm1` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Gelu<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Gelu` elementwise in place, overwriting `x`. / `Gelu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Gelu<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Gelu` elementwise in place, overwriting `x`. / `Gelu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Gelu<T>(VectorSpan<T> x, bool approximate)  (+1 overloads)` | Applies the GELU function elementwise to a vector in place, optionally using the `tanh`-based approximation. / ベクトルの各要素に GELU 関数をインプレースで適用します（`tanh` による近似式を選択可能）。 |
| `static void Gelu<T>(MatrixSpan<T> x, bool approximate)  (+1 overloads)` | Applies the GELU function elementwise to a matrix in place, optionally using the `tanh`-based approximation. / 行列の各要素に GELU 関数をインプレースで適用します（`tanh` による近似式を選択可能）。 |
| `static void Hypot<T>(VectorSpan<T> x, T y)  (+1 overloads)` | Applies `Hypot` elementwise in place, overwriting `x`. / `Hypot` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Hypot<T>(MatrixSpan<T> x, T y)  (+1 overloads)` | Applies `Hypot` elementwise in place, overwriting `x`. / `Hypot` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void LeakyRelu<T>(VectorSpan<T> x, T slope)  (+1 overloads)` | Applies `LeakyRelu` elementwise in place, overwriting `x`. / `LeakyRelu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void LeakyRelu<T>(MatrixSpan<T> x, T slope)  (+1 overloads)` | Applies `LeakyRelu` elementwise in place, overwriting `x`. / `LeakyRelu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Log<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Log` elementwise in place, overwriting `x`. / `Log` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Log<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Log` elementwise in place, overwriting `x`. / `Log` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Log1mExp<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Log1mExp` elementwise in place, overwriting `x`. / `Log1mExp` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Log1mExp<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Log1mExp` elementwise in place, overwriting `x`. / `Log1mExp` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Log1p<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Log1p` elementwise in place, overwriting `x`. / `Log1p` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Log1p<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Log1p` elementwise in place, overwriting `x`. / `Log1p` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Log1pmx<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Log1pmx` elementwise in place, overwriting `x`. / `Log1pmx` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Log1pmx<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Log1pmx` elementwise in place, overwriting `x`. / `Log1pmx` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void LogAddExp<T>(VectorSpan<T> x, T y)  (+1 overloads)` | Applies `LogAddExp` elementwise in place, overwriting `x`. / `LogAddExp` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void LogAddExp<T>(MatrixSpan<T> x, T y)  (+1 overloads)` | Applies `LogAddExp` elementwise in place, overwriting `x`. / `LogAddExp` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void LogLogistic<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `LogLogistic` elementwise in place, overwriting `x`. / `LogLogistic` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void LogLogistic<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `LogLogistic` elementwise in place, overwriting `x`. / `LogLogistic` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void LogSoftmax<T>(VectorSpan<T> x)` | Computes the log-softmax `x ← x - LogSumExp(x)` over a vector in place. / ベクトル全体に対する対数ソフトマックスをインプレースで計算します（`x ← x - LogSumExp(x)`）。 |
| `static void LogSoftmax<T>(Vector<T> x)` | Computes the log-softmax `x ← x - LogSumExp(x)` over a vector in place. / ベクトル全体に対する対数ソフトマックスをインプレースで計算します（`x ← x - LogSumExp(x)`）。 |
| `static void LogSubExp<T>(VectorSpan<T> x, T y)  (+1 overloads)` | Applies `LogSubExp` elementwise in place, overwriting `x`. / `LogSubExp` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void LogSubExp<T>(MatrixSpan<T> x, T y)  (+1 overloads)` | Applies `LogSubExp` elementwise in place, overwriting `x`. / `LogSubExp` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Logistic<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Logistic` elementwise in place, overwriting `x`. / `Logistic` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Logistic<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Logistic` elementwise in place, overwriting `x`. / `Logistic` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Logistic<T>(VectorSpan<T> x, bool approximate)  (+1 overloads)` | Applies the logistic sigmoid function `x ← σ(x)` elementwise to a vector in place, optionally using a fast approximation for `Single`. / ベクトルの各要素にロジスティック関数 `x ← σ(x)` をインプレースで適用します（`Single` では高速な近似式を選択可能）。 |
| `static void Logistic<T>(MatrixSpan<T> x, bool approximate)  (+1 overloads)` | Applies the logistic sigmoid function `x ← σ(x)` elementwise to a matrix in place, optionally using a fast approximation for `Single`. / 行列の各要素にロジスティック関数 `x ← σ(x)` をインプレースで適用します（`Single` では高速な近似式を選択可能）。 |
| `static void Logit<T>(VectorSpan<T> p)  (+1 overloads)` | Applies `Logit` elementwise in place, overwriting `p`. / `Logit` を要素ごとにインプレースで適用し、`p` を上書きします。 |
| `static void Logit<T>(MatrixSpan<T> p)  (+1 overloads)` | Applies `Logit` elementwise in place, overwriting `p`. / `Logit` を要素ごとにインプレースで適用し、`p` を上書きします。 |
| `static void Map<TOperator>(TensorSpan<Half> x)  (+3 overloads)` | Applies a stateless unary operator elementwise to a tensor in place (`x ← TOperator(x)`). / 状態を持たない1引数演算子をテンソルの各要素にインプレースで適用します（`x ← TOperator(x)`）。 |
| `static void Map<TOperator>(VectorSpan<Half> x)  (+3 overloads)` | Applies a stateless unary operator elementwise to a vector in place (`x ← TOperator(x)`). / 状態を持たない1引数演算子をベクトルの各要素にインプレースで適用します（`x ← TOperator(x)`）。 |
| `static void Map<TOperator>(MatrixSpan<Half> x)  (+3 overloads)` | Applies a stateless unary operator elementwise to a matrix in place (`x ← TOperator(x)`). / 状態を持たない1引数演算子を行列の各要素にインプレースで適用します（`x ← TOperator(x)`）。 |
| `static void Map<TOperator>(MatrixSpan<decimal> x)` | Applies a stateless unary operator elementwise to a matrix in place (`x ← TOperator(x)`). / 状態を持たない1引数演算子を行列の各要素にインプレースで適用します（`x ← TOperator(x)`）。 |
| `static void Map<TOperator>(MatrixSpan<Complex> x)` | Applies a stateless unary operator elementwise to a matrix in place (`x ← TOperator(x)`). / 状態を持たない1引数演算子を行列の各要素にインプレースで適用します（`x ← TOperator(x)`）。 |
| `static void Map<TOperator>(TensorSpan<decimal> x)` | Applies a stateless unary operator elementwise to a tensor in place (`x ← TOperator(x)`). / 状態を持たない1引数演算子をテンソルの各要素にインプレースで適用します（`x ← TOperator(x)`）。 |
| `static void Map<TOperator>(TensorSpan<Complex> x)` | Applies a stateless unary operator elementwise to a tensor in place (`x ← TOperator(x)`). / 状態を持たない1引数演算子をテンソルの各要素にインプレースで適用します（`x ← TOperator(x)`）。 |
| `static void Map<TOperator>(VectorSpan<decimal> x)` | Applies a stateless unary operator elementwise to a vector in place (`x ← TOperator(x)`). / 状態を持たない1引数演算子をベクトルの各要素にインプレースで適用します（`x ← TOperator(x)`）。 |
| `static void Map<TOperator>(VectorSpan<Complex> x)` | Applies a stateless unary operator elementwise to a vector in place (`x ← TOperator(x)`). / 状態を持たない1引数演算子をベクトルの各要素にインプレースで適用します（`x ← TOperator(x)`）。 |
| `static void Map<T, TOperator>(TensorSpan<T> x, TOperator op)  (+1 overloads)` | Applies a stateful unary operator elementwise to a tensor in place (`x ← op(x)`). / 状態を持つ1引数演算子をテンソルの各要素にインプレースで適用します（`x ← op(x)`）。 |
| `static void Map<T, TOperator>(VectorSpan<T> x, TOperator op)  (+1 overloads)` | Applies a stateful unary operator elementwise to a vector in place (`x ← op(x)`). / 状態を持つ1引数演算子をベクトルの各要素にインプレースで適用します（`x ← op(x)`）。 |
| `static void Map<T, TOperator>(MatrixSpan<T> x, TOperator op)  (+1 overloads)` | Applies a stateful unary operator elementwise to a matrix in place (`x ← op(x)`). / 状態を持つ1引数演算子を行列の各要素にインプレースで適用します（`x ← op(x)`）。 |
| `static void Max<T>(VectorSpan<T> x, T y)  (+1 overloads)` | Applies `Max` elementwise in place, overwriting `x`. / `Max` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Max<T>(MatrixSpan<T> x, T y)  (+1 overloads)` | Applies `Max` elementwise in place, overwriting `x`. / `Max` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Min<T>(VectorSpan<T> x, T y)  (+1 overloads)` | Applies `Min` elementwise in place, overwriting `x`. / `Min` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Min<T>(MatrixSpan<T> x, T y)  (+1 overloads)` | Applies `Min` elementwise in place, overwriting `x`. / `Min` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Multiply<T>(TensorSpan<T> x, T scalar)` | Multiplies every element of a tensor by a scalar in place (`X[k] ← X[k] · scalar`). / テンソルの全要素をインプレースでスカラー倍します（`X[k] ← X[k] · scalar`）。 |
| `static void Multiply<T>(VectorSpan<T> x, T scalar)` | Multiplies every element of a vector by a scalar in place (`x ← x · scalar`). / ベクトルの全要素をインプレースでスカラー倍します（`x ← x · scalar`）。 |
| `static void Multiply<T>(MatrixSpan<T> x, T scalar)` | Multiplies every element of a matrix by a scalar in place (`x ← x · scalar`). / 行列の全要素をインプレースでスカラー倍します（`x ← x · scalar`）。 |
| `static void Pow<T>(VectorSpan<T> x, T y)  (+1 overloads)` | Applies `Pow` elementwise in place, overwriting `x`. / `Pow` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Pow<T>(MatrixSpan<T> x, T y)  (+1 overloads)` | Applies `Pow` elementwise in place, overwriting `x`. / `Pow` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Reciprocal<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Reciprocal` elementwise in place, overwriting `x`. / `Reciprocal` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Reciprocal<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Reciprocal` elementwise in place, overwriting `x`. / `Reciprocal` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Relu<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Relu` elementwise in place, overwriting `x`. / `Relu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Relu<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Relu` elementwise in place, overwriting `x`. / `Relu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void RowLogSoftmax<T>(MatrixSpan<T> x)` | Computes the row-wise log-softmax of a matrix in place. / 行列の各行ごとの対数ソフトマックスをインプレースで計算します。 |
| `static void RowLogSoftmax<T>(Matrix<T> x)` | Computes the row-wise log-softmax of a matrix in place. / 行列の各行ごとの対数ソフトマックスをインプレースで計算します。 |
| `static void RowSoftmax<T>(MatrixSpan<T> x)` | Computes the row-wise softmax distribution of a matrix in place. / 行列の各行ごとのソフトマックス分布をインプレースで計算します。 |
| `static void RowSoftmax<T>(Matrix<T> x)` | Computes the row-wise softmax distribution of a matrix in place. / 行列の各行ごとのソフトマックス分布をインプレースで計算します。 |
| `static void Selu<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Selu` elementwise in place, overwriting `x`. / `Selu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Selu<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Selu` elementwise in place, overwriting `x`. / `Selu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Silu<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Silu` elementwise in place, overwriting `x`. / `Silu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Silu<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Silu` elementwise in place, overwriting `x`. / `Silu` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Silu<T>(VectorSpan<T> x, bool approximate)  (+1 overloads)` | Applies the SiLU function `x ← x · σ(x)` elementwise to a vector in place, optionally using a fast approximation for `Single`. / ベクトルの各要素に SiLU 関数 `x ← x · σ(x)` をインプレースで適用します（`Single` では高速な近似式を選択可能）。 |
| `static void Silu<T>(MatrixSpan<T> x, bool approximate)  (+1 overloads)` | Applies the SiLU function `x ← x · σ(x)` elementwise to a matrix in place, optionally using a fast approximation for `Single`. / 行列の各要素に SiLU 関数 `x ← x · σ(x)` をインプレースで適用します（`Single` では高速な近似式を選択可能）。 |
| `static void Sin<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Sin` elementwise in place, overwriting `x`. / `Sin` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Sin<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Sin` elementwise in place, overwriting `x`. / `Sin` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void SoftThreshold<T>(VectorSpan<T> x, T threshold)` | Applies elementwise soft thresholding to a vector in place (`x ← sign(x) · max(\|x\| - threshold, 0)`). / ベクトルに対して要素ごとの軟判定しきい値をインプレースで適用します（`x ← sign(x) · max(\|x\| - threshold, 0)`）。 |
| `static void SoftThreshold<T>(MatrixSpan<T> x, T threshold)` | Applies elementwise soft thresholding to a matrix in place (`x ← sign(x) · max(\|x\| - threshold, 0)`). / 行列に対して要素ごとの軟判定しきい値をインプレースで適用します（`x ← sign(x) · max(\|x\| - threshold, 0)`）。 |
| `static void Softmax<T>(VectorSpan<T> x)` | Computes the softmax distribution over a vector in place (`x ← softmax(x)`). / ベクトル全体に対するソフトマックス分布をインプレースで計算します（`x ← softmax(x)`）。 |
| `static void Softmax<T>(Vector<T> x)` | Computes the softmax distribution over a vector in place (`x ← softmax(x)`). / ベクトル全体に対するソフトマックス分布をインプレースで計算します（`x ← softmax(x)`）。 |
| `static void Softplus<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Softplus` elementwise in place, overwriting `x`. / `Softplus` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Softplus<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Softplus` elementwise in place, overwriting `x`. / `Softplus` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Softplus<T>(VectorSpan<T> x, bool approximate)  (+1 overloads)` | Applies the softplus function `x ← ln(1 + eˣ)` elementwise to a vector in place, optionally using a fast approximation for `Single`. / ベクトルの各要素に Softplus 関数 `x ← ln(1 + eˣ)` をインプレースで適用します（`Single` では高速な近似式を選択可能）。 |
| `static void Softplus<T>(MatrixSpan<T> x, bool approximate)  (+1 overloads)` | Applies the softplus function `x ← ln(1 + eˣ)` elementwise to a matrix in place, optionally using a fast approximation for `Single`. / 行列の各要素に Softplus 関数 `x ← ln(1 + eˣ)` をインプレースで適用します（`Single` では高速な近似式を選択可能）。 |
| `static void Sort<T>(VectorSpan<T> x)` | Sorts the elements of `x` in ascending order in place. / `x` の要素をインプレースで昇順に並べ替えます。 |
| `static void Sort<T>(Vector<T> x)` | Sorts the elements of `x` in ascending order in place. / `x` の要素をインプレースで昇順に並べ替えます。 |
| `static void Sqrt<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Sqrt` elementwise in place, overwriting `x`. / `Sqrt` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Sqrt<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Sqrt` elementwise in place, overwriting `x`. / `Sqrt` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Square<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Square` elementwise in place, overwriting `x`. / `Square` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Square<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Square` elementwise in place, overwriting `x`. / `Square` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Subtract<T>(VectorSpan<T> x, T scalar)` | Subtracts a scalar from every element of a vector in place (`x ← x - scalar`). / ベクトルの全要素からスカラーをインプレースで減算します（`x ← x - scalar`）。 |
| `static void Subtract<T>(MatrixSpan<T> x, T scalar)` | Subtracts a scalar from every element of a matrix in place (`x ← x - scalar`). / 行列の全要素からスカラーをインプレースで減算します（`x ← x - scalar`）。 |
| `static void Tan<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Tan` elementwise in place, overwriting `x`. / `Tan` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Tan<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Tan` elementwise in place, overwriting `x`. / `Tan` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Tanh<T>(VectorSpan<T> x)  (+1 overloads)` | Applies `Tanh` elementwise in place, overwriting `x`. / `Tanh` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Tanh<T>(MatrixSpan<T> x)  (+1 overloads)` | Applies `Tanh` elementwise in place, overwriting `x`. / `Tanh` を要素ごとにインプレースで適用し、`x` を上書きします。 |
| `static void Tanh<T>(VectorSpan<T> x, bool approximate)  (+1 overloads)` | Applies the hyperbolic tangent `x ← tanh(x)` elementwise to a vector in place, optionally using a fast approximation for `Single`. / ベクトルの各要素に双曲線正接 `x ← tanh(x)` をインプレースで適用します（`Single` では高速な近似式を選択可能）。 |
| `static void Tanh<T>(MatrixSpan<T> x, bool approximate)  (+1 overloads)` | Applies the hyperbolic tangent `x ← tanh(x)` elementwise to a matrix in place, optionally using a fast approximation for `Single`. / 行列の各要素に双曲線正接 `x ← tanh(x)` をインプレースで適用します（`Single` では高速な近似式を選択可能）。 |

#### `static class XMath.Operators`

`XMath.Map` / `XMath.Zip` / `XMath.Pairwise` に渡せる生成済み演算子構造体（45 型）:

`XMath.Operators.Abs<T>`, `XMath.Operators.Atan2<T>`, `XMath.Operators.Atan2Scalar<T>`, `XMath.Operators.Atan<T>`, `XMath.Operators.Clamp<T>`, `XMath.Operators.Cos<T>`, `XMath.Operators.Distance<T>`, `XMath.Operators.Divide<T>`, `XMath.Operators.DivideScalar<T>`, `XMath.Operators.Elu<T>`, `XMath.Operators.Expm1<T>`, `XMath.Operators.Gelu<T>`, `XMath.Operators.Hypot<T>`, `XMath.Operators.HypotScalar<T>`, `XMath.Operators.LeakyRelu<T>`, `XMath.Operators.Log1mExp<T>`, `XMath.Operators.Log1p<T>`, `XMath.Operators.Log1pmx<T>`, `XMath.Operators.Log<T>`, `XMath.Operators.LogAddExp<T>`, `XMath.Operators.LogAddExpScalar<T>`, `XMath.Operators.LogLogistic<T>`, `XMath.Operators.LogSubExp<T>`, `XMath.Operators.LogSubExpScalar<T>`, `XMath.Operators.Logistic<T>`, `XMath.Operators.Logit<T>`, `XMath.Operators.Max<T>`, `XMath.Operators.MaxScalar<T>`, `XMath.Operators.Min<T>`, `XMath.Operators.MinScalar<T>`, `XMath.Operators.Pow<T>`, `XMath.Operators.PowScalar<T>`, `XMath.Operators.Reciprocal<T>`, `XMath.Operators.Relu<T>`, `XMath.Operators.ScalarAtan2<T>`, `XMath.Operators.ScaledSquaredDistance<T>`, `XMath.Operators.Selu<T>`, `XMath.Operators.Silu<T>`, `XMath.Operators.Sin<T>`, `XMath.Operators.Softplus<T>`, `XMath.Operators.Sqrt<T>`, `XMath.Operators.Square<T>`, `XMath.Operators.SquaredDistance<T>`, `XMath.Operators.Tan<T>`, `XMath.Operators.Tanh<T>`

#### `static class XMath.Special`

Provides real and complex special mathematical functions, including gamma, beta, Bessel, and hypergeometric functions. / ガンマ関数、ベータ関数、ベッセル関数、超幾何関数などの実数および複素数の特殊関数を提供します。

**フィールド・定数**

| メンバー | 説明 |
| --- | --- |
| `const double EulerGamma` | The Euler–Mascheroni constant `γ`. / オイラー・マスケローニ定数 `γ`。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static (double, double, double, double) Airy(double x)` | Simultaneously computes the Airy functions `Ai(x)` and `Bi(x)` together with their derivatives `Ai'(x)` and `Bi'(x)`. / エアリー関数 `Ai(x)`、`Bi(x)` とその導関数 `Ai'(x)`、`Bi'(x)` を同時に計算します。 |
| `static double AiryAi(double x)` | Computes the Airy function of the first kind, `Ai(x)`. / 第 1 種エアリー関数 `Ai(x)` を計算します。 |
| `static double AiryAiPrime(double x)` | Computes the derivative of the Airy function of the first kind, `Ai'(x)`. / 第 1 種エアリー関数の導関数 `Ai'(x)` を計算します。 |
| `static double AiryAiPrimeZero(int k)` | Computes the `k`-th zero `a'ₖ` of the derivative of the Airy function `Ai'(x)`. / エアリー関数の導関数 `Ai'(x)` の第 `k` 零点 `a'ₖ` を計算します。 |
| `static double AiryAiZero(int k)` | Computes the `k`-th zero `aₖ` of the Airy function `Ai(x)`. / エアリー関数 `Ai(x)` の第 `k` 零点 `aₖ` を計算します。 |
| `static double AiryBi(double x)` | Computes the Airy function of the second kind, `Bi(x)`. / 第 2 種エアリー関数 `Bi(x)` を計算します。 |
| `static double AiryBiPrime(double x)` | Computes the derivative of the Airy function of the second kind, `Bi'(x)`. / 第 2 種エアリー関数の導関数 `Bi'(x)` を計算します。 |
| `static double AiryBiPrimeZero(int k)` | Computes the `k`-th negative real zero `b'ₖ` of the derivative of the Airy function of the second kind `Bi'(x)`. / 第 2 種エアリー関数の導関数 `Bi'(x)` の負の実軸上の第 `k` 零点 `b'ₖ` を計算します。 |
| `static double AiryBiZero(int k)` | Computes the `k`-th negative real zero `bₖ` of the Airy function of the second kind `Bi(x)`. / 第 2 種エアリー関数 `Bi(x)` の負の実軸上の第 `k` 零点 `bₖ` を計算します。 |
| `static double ArithmeticGeometricMean(double a, double b)` | Computes the arithmetic-geometric mean `AGM(a, b)`. / 算術幾何平均 `AGM(a, b)` を計算します。 |
| `static double AssociatedLegendreP(double nu, double mu, double x)` | Computes the associated Legendre function of the first kind (Ferrers function) `P_ν^μ(x)` for real degree `ν` and order `μ`. / 実数次数 `ν` および実数位数 `μ` の第 1 種ルジャンドル陪関数（フェラーズ関数）`P_ν^μ(x)` を計算します。 |
| `static double AssociatedLegendreP(int n, int m, double x)` | Computes the associated Legendre function `Pₙᵐ(x)`. / ルジャンドル陪関数 `Pₙᵐ(x)` を計算します。 |
| `static double AssociatedLegendreQ(int n, int m, double x)` | Computes the associated Legendre function of the second kind (Ferrers function) `Qₙᵐ(x)`. / 第 2 種ルジャンドル陪関数（フェラーズ関数）`Qₙᵐ(x)` を計算します。 |
| `static double AssociatedLegendreQ(double nu, double mu, double x)` | Computes the associated Legendre function of the second kind (Ferrers function) `Q_ν^μ(x)` for real degree `ν` and order `μ`. / 実数次数 `ν` および実数位数 `μ` の第 2 種ルジャンドル陪関数（フェラーズ関数）`Q_ν^μ(x)` を計算します。 |
| `static double BarnesG(double z)` | Computes the Barnes G-function `G(z)`, satisfying `G(1) = 1` and `G(z + 1) = Γ(z) G(z)`. / バーンズの G 関数 `G(z)`（`G(1) = 1`、`G(z + 1) = Γ(z) G(z)`）を計算します。 |
| `static double BellNumber(int n)` | Computes the `n`-th Bell number `Bₙ`, the number of partitions of an `n`-element set. / 第 `n` ベル数 `Bₙ`（`n` 個の要素からなる集合の分割数）を計算します。 |
| `static double BernoulliNumber(int n)` | Computes the `n`-th Bernoulli number `Bₙ` using the convention `B₁ = -1/2`. / 第 `n` ベルヌーイ数 `Bₙ`（`B₁ = -1/2` の定義）を計算します。 |
| `static double BernoulliPolynomial(int n, double x)` | Computes the Bernoulli polynomial `Bₙ(x)`. / ベルヌーイ多項式 `Bₙ(x)` を計算します。 |
| `static double BesselI(double nu, double x)` | Computes the modified Bessel function of the first kind, `I_ν(x)`. / 第 1 種変形ベッセル関数 `I_ν(x)` を計算します。 |
| `static double BesselIRatio(double nu, double x)` | Computes the ratio of consecutive modified Bessel functions of the first kind `I_(ν+1)(x) / I_ν(x)`. / 隣接する次数の第 1 種変形ベッセル関数の比 `I_(ν+1)(x) / I_ν(x)` を計算します。 |
| `static double BesselIScaled(double nu, double x)` | Computes the exponentially scaled modified Bessel function of the first kind, `e^(-\|x\|) I_ν(x)`. / 指数スケーリングした第 1 種変形ベッセル関数 `e^(-\|x\|) I_ν(x)` を計算します。 |
| `static double BesselJ(double nu, double x)` | Computes the Bessel function of the first kind, `J_ν(x)`. / 第 1 種ベッセル関数 `J_ν(x)` を計算します。 |
| `static double BesselJPrimeZero(double nu, int k)` | Computes the `k`-th zero `j'_ν,ₖ` of the derivative of the Bessel function of the first kind `J'_ν(x)`. / 第 1 種ベッセル関数の導関数 `J'_ν(x)` の第 `k` 零点 `j'_ν,ₖ` を計算します。 |
| `static double BesselJZero(double nu, int k)` | Computes the `k`-th positive zero `j_ν,ₖ` of the Bessel function of the first kind `J_ν(x)`. / 第 1 種ベッセル関数 `J_ν(x)` の第 `k` 正零点 `j_ν,ₖ` を計算します。 |
| `static double BesselK(double nu, double x)` | Computes the modified Bessel function of the second kind, `K_ν(x)`. / 第 2 種変形ベッセル関数 `K_ν(x)` を計算します。 |
| `static double BesselKScaled(double nu, double x)` | Computes the exponentially scaled modified Bessel function of the second kind, `eˣ K_ν(x)`. / 指数スケーリングした第 2 種変形ベッセル関数 `eˣ K_ν(x)` を計算します。 |
| `static double BesselY(double nu, double x)` | Computes the Bessel function of the second kind (Neumann function), `Y_ν(x)`. / 第 2 種ベッセル関数（ノイマン関数）`Y_ν(x)` を計算します。 |
| `static double BesselYPrimeZero(double nu, int k)` | Computes the `k`-th positive zero `y'_ν,ₖ` of the derivative of the Bessel function of the second kind `Y'_ν(x)`. / 第 2 種ベッセル関数の導関数 `Y'_ν(x)` の第 `k` 正零点 `y'_ν,ₖ` を計算します。 |
| `static double BesselYZero(double nu, int k)` | Computes the `k`-th positive zero `y_ν,ₖ` of the Bessel function of the second kind `Y_ν(x)`. / 第 2 種ベッセル関数 `Y_ν(x)` の第 `k` 正零点 `y_ν,ₖ` を計算します。 |
| `static double Beta(double a, double b)` | Computes the beta function `B(a, b) = Γ(a) Γ(b) / Γ(a + b)`. / ベータ関数 `B(a, b) = Γ(a) Γ(b) / Γ(a + b)` を計算します。 |
| `static double Binomial(double n, double k)` | Computes the generalized binomial coefficient `C(n, k) = Γ(n + 1) / (Γ(k + 1) Γ(n - k + 1))`. / 一般化二項係数 `C(n, k) = Γ(n + 1) / (Γ(k + 1) Γ(n - k + 1))` を計算します。 |
| `static double BivariateNormalCdf(double x, double y, double rho)` | Computes the cumulative distribution function of the bivariate standard normal distribution, `Φ₂(x, y; ρ) = P(X ≤ x, Y ≤ y)`. / 二変量標準正規分布の累積分布関数 `Φ₂(x, y; ρ) = P(X ≤ x, Y ≤ y)` を計算します。 |
| `static double BoseEinstein(double j, double x)` | Computes the complete Bose–Einstein integral `G_j(x) = Li_(j+1)(e^x)`. / 完全 Bose–Einstein 積分 `G_j(x) = Li_(j+1)(eˣ)` を計算します。 |
| `static double CarlsonRC(double x, double y)` | Computes Carlson's degenerate elliptic integral `R_C(x, y) = R_F(x, y, y)`. / カールソンの退化楕円積分 `R_C(x, y) = R_F(x, y, y)` を計算します。 |
| `static double CarlsonRD(double x, double y, double z)` | Computes Carlson's symmetric elliptic integral of the second kind, `R_D(x, y, z) = (3 / 2) ∫₀^∞ dt / ((t + z) √((t + x)(t + y)(t + z)))`. / カールソンの第 2 種対称楕円積分 `R_D(x, y, z) = (3 / 2) ∫₀^∞ dt / ((t + z) √((t + x)(t + y)(t + z)))` を計算します。 |
| `static double CarlsonRF(double x, double y, double z)` | Computes Carlson's symmetric elliptic integral of the first kind, `R_F(x, y, z) = (1 / 2) ∫₀^∞ dt / √((t + x)(t + y)(t + z))`. / カールソンの第 1 種対称楕円積分 `R_F(x, y, z) = (1 / 2) ∫₀^∞ dt / √((t + x)(t + y)(t + z))` を計算します。 |
| `static double CarlsonRG(double x, double y, double z)` | Computes Carlson's completely symmetric elliptic integral of the second kind, `R_G(x, y, z)`. / カールソンの第 2 種完全対称楕円積分 `R_G(x, y, z)` を計算します。 |
| `static double CarlsonRJ(double x, double y, double z, double p)` | Computes Carlson's symmetric elliptic integral of the third kind, `R_J(x, y, z, p) = (3 / 2) ∫₀^∞ dt / ((t + p) √((t + x)(t + y)(t + z)))`. / カールソンの第 3 種対称楕円積分 `R_J(x, y, z, p) = (3 / 2) ∫₀^∞ dt / ((t + p) √((t + x)(t + y)(t + z)))` を計算します。 |
| `static double ChebyshevT(int n, double x)` | Computes the Chebyshev polynomial of the first kind, `Tₙ(x)`. / 第 1 種チェビシェフ多項式 `Tₙ(x)` を計算します。 |
| `static double ChebyshevU(int n, double x)` | Computes the Chebyshev polynomial of the second kind, `Uₙ(x)`. / 第 2 種チェビシェフ多項式 `Uₙ(x)` を計算します。 |
| `static double Clausen(double theta)` | Computes the Clausen function `Cl₂(θ) = Σₖ sin(kθ) / k² = -∫₀^θ ln \|2 sin(t / 2)\| dt`. / クラウゼン関数 `Cl₂(θ) = Σₖ sin(kθ) / k² = -∫₀^θ ln \|2 sin(t / 2)\| dt` を計算します。 |
| `static double ClebschGordan(double j1, double m1, double j2, double m2, double j, double m)` | Computes the Clebsch–Gordan coefficient `⟨j₁ m₁ j₂ m₂ \| j m⟩`. / Clebsch–Gordan 係数 `⟨j₁ m₁ j₂ m₂ \| j m⟩` を計算します。 |
| `static double CosIntegral(double x)` | Computes the cosine integral `Ci(x)`. / 余弦積分 `Ci(x)` を計算します。 |
| `static double CoshIntegral(double x)` | Computes the hyperbolic cosine integral `Chi(x)`. / 双曲線余弦積分 `Chi(x)` を計算します。 |
| `static double CoulombF(double l, double eta, double rho)` | Computes the regular Coulomb wave function `F_ℓ(η, ρ)`. / 正則クーロン波動関数 `F_ℓ(η, ρ)` を計算します。 |
| `static double CoulombG(double l, double eta, double rho)` | Computes the irregular Coulomb wave function `G_ℓ(η, ρ)`. / 非正則クーロン波動関数 `G_ℓ(η, ρ)` を計算します。 |
| `static double Dawson(double x)` | Computes Dawson's integral `F(x) = e^(-x²) ∫₀ˣ e^(t²) dt`. / ドーソン関数 `F(x) = e^(-x²) ∫₀ˣ e^(t²) dt` を計算します。 |
| `static double Debye(int n, double x)` | Computes the Debye function `Dₙ(x) = (n / xⁿ) ∫₀ˣ tⁿ / (eᵗ - 1) dt`. / デバイ関数 `Dₙ(x) = (n / xⁿ) ∫₀ˣ tⁿ / (eᵗ - 1) dt` を計算します。 |
| `static Complex Digamma(Complex z)` | Computes the complex digamma function `ψ(z) = Γ'(z) / Γ(z)`. / 複素ディガンマ関数 `ψ(z) = Γ'(z) / Γ(z)` を計算します。 |
| `static double Digamma(double x)` | Computes the digamma function `ψ(x) = Γ'(x) / Γ(x)`. / ディガンマ関数 `ψ(x) = Γ'(x) / Γ(x)` を計算します。 |
| `static double Dilogarithm(double x)` | Computes the dilogarithm (Spence's function), `Li₂(x) = -∫₀ˣ ln(1 - t) / t dt = Σ xᵏ / k²`. / 二重対数関数（スペンス関数）`Li₂(x) = -∫₀ˣ ln(1 - t) / t dt = Σ xᵏ / k²` を計算します。 |
| `static double DirichletBeta(double s)` | Computes the Dirichlet beta function `β(s) = Σₙ₌₀^∞ (-1)ⁿ (2n + 1)⁻ˢ`. / ディリクレのベータ関数 `β(s) = Σₙ₌₀^∞ (-1)ⁿ (2n + 1)⁻ˢ` を計算します。 |
| `static double DirichletEta(double s)` | Computes the Dirichlet eta function `η(s) = (1 - 2¹⁻ˢ) ζ(s)`. / ディリクレのイータ関数 `η(s) = (1 - 2¹⁻ˢ) ζ(s)` を計算します。 |
| `static double DoubleFactorial(int n)` | Computes the double factorial `n!! = n(n - 2)(n - 4)…`. / 二重階乗 `n!! = n(n - 2)(n - 4)…` を計算します。 |
| `static double EllipticD(double m)` | Computes the complete elliptic integral `D(m) = (K(m) - E(m)) / m = ∫₀^(π/2) sin²θ / √(1 - m sin²θ) dθ`. / 完全楕円積分 `D(m) = (K(m) - E(m)) / m = ∫₀^(π/2) sin²θ / √(1 - m sin²θ) dθ` を計算します。 |
| `static double EllipticD(double phi, double m)` | Computes the incomplete elliptic integral `D(φ\|m) = (F(φ\|m) - E(φ\|m)) / m = ∫₀^φ sin²θ / √(1 - m sin²θ) dθ`. / 不完全楕円積分 `D(φ\|m) = (F(φ\|m) - E(φ\|m)) / m = ∫₀^φ sin²θ / √(1 - m sin²θ) dθ` を計算します。 |
| `static double EllipticE(double m)` | Computes the complete elliptic integral of the second kind, `E(m) = ∫₀^(π/2) √(1 - m sin²θ) dθ`. / 第 2 種完全楕円積分 `E(m) = ∫₀^(π/2) √(1 - m sin²θ) dθ`（パラメータ `m = k²`）を計算します。 |
| `static double EllipticE(double phi, double m)` | Computes the incomplete elliptic integral of the second kind, `E(φ\|m) = ∫₀^φ √(1 - m sin²θ) dθ`. / 第 2 種不完全楕円積分 `E(φ\|m) = ∫₀^φ √(1 - m sin²θ) dθ` を計算します。 |
| `static double EllipticF(double phi, double m)` | Computes the incomplete elliptic integral of the first kind, `F(φ\|m) = ∫₀^φ dθ / √(1 - m sin²θ)`. / 第 1 種不完全楕円積分 `F(φ\|m) = ∫₀^φ dθ / √(1 - m sin²θ)` を計算します。 |
| `static double EllipticK(double m)` | Computes the complete elliptic integral of the first kind, `K(m) = ∫₀^(π/2) dθ / √(1 - m sin²θ)`. / 第 1 種完全楕円積分 `K(m) = ∫₀^(π/2) dθ / √(1 - m sin²θ)`（パラメータ `m = k²`）を計算します。 |
| `static double EllipticNome(double m)` | Computes the elliptic nome `q(m) = exp(-π K(1 - m) / K(m))`. / 楕円関数のネーム `q(m) = exp(-π K(1 - m) / K(m))` を計算します。 |
| `static double EllipticNomeInverse(double q)` | Computes the elliptic parameter `m(q) = (θ₂(0, q) / θ₃(0, q))⁴` from the nome `q`. / ネーム `q` から楕円パラメータ `m(q) = (θ₂(0, q) / θ₃(0, q))⁴` を逆算します。 |
| `static double EllipticPi(double n, double m)` | Computes the complete elliptic integral of the third kind, `Π(n\|m) = ∫₀^(π/2) dθ / ((1 - n sin²θ) √(1 - m sin²θ))`. / 第 3 種完全楕円積分 `Π(n\|m) = ∫₀^(π/2) dθ / ((1 - n sin²θ) √(1 - m sin²θ))` を計算します。 |
| `static double EllipticPi(double n, double phi, double m)` | Computes the incomplete elliptic integral of the third kind, `Π(n; φ\|m) = ∫₀^φ dθ / ((1 - n sin²θ) √(1 - m sin²θ))`. / 第 3 種不完全楕円積分 `Π(n; φ\|m) = ∫₀^φ dθ / ((1 - n sin²θ) √(1 - m sin²θ))` を計算します。 |
| `static double Erf(double x)` | Computes the error function `erf(x)`. / 誤差関数 `erf(x)` を計算します。 |
| `static double ErfDerivative(double x)` | Computes the derivative of the error function, `erf'(x) = (2 / √π) e^(-x²)`. / 誤差関数の導関数 `erf'(x) = (2 / √π) e^(-x²)` を計算します。 |
| `static double Erfc(double x)` | Computes the complementary error function `erfc(x) = 1 - erf(x)`. / 相補誤差関数 `erfc(x) = 1 - erf(x)` を計算します。 |
| `static double Erfcx(double x)` | Computes the scaled complementary error function `erfcx(x) = e^(x²) erfc(x)`. / スケーリングされた相補誤差関数 `erfcx(x) = e^(x²) erfc(x)` を計算します。 |
| `static double Erfi(double x)` | Computes the imaginary error function `erfi(x) = -i erf(ix)`. / 虚誤差関数 `erfi(x) = -i erf(ix)` を計算します。 |
| `static double EulerNumber(int n)` | Computes the `n`-th Euler number `Eₙ`. / 第 `n` オイラー数 `Eₙ` を計算します。 |
| `static double EulerPolynomial(int n, double x)` | Computes the Euler polynomial `Eₙ(x)`. / オイラー多項式 `Eₙ(x)` を計算します。 |
| `static double ExpIntegralE(int n, double x)` | Computes the generalized exponential integral `Eₙ(x)` for integer order `n`. / 整数次数の一般化指数積分 `Eₙ(x)` を計算します。 |
| `static double ExpIntegralE(double p, double x)` | Computes the generalized exponential integral `E_p(x)` for real order `p`. / 実数次数の一般化指数積分 `E_p(x)` を計算します。 |
| `static double ExpIntegralEi(double x)` | Computes the exponential integral `Ei(x)`. / 指数積分 `Ei(x)` を計算します。 |
| `static double Factorial(int n)` | Computes the factorial `n!`. / 階乗 `n!` を計算します。 |
| `static Complex Faddeeva(Complex z)` | Computes the Faddeeva function `w(z) = e^(-z²) erfc(-iz)`. / Faddeeva 関数 `w(z) = e^(-z²) erfc(-iz)` を計算します。 |
| `static double FallingFactorial(double x, double n)` | Computes the falling factorial `x(x - 1)…(x - n + 1) = Γ(x + 1) / Γ(x - n + 1)`. / 下降階乗 `x(x - 1)…(x - n + 1) = Γ(x + 1) / Γ(x - n + 1)` を計算します。 |
| `static double FermiDirac(double j, double x)` | Computes the complete Fermi–Dirac integral `F_j(x) = -Li_(j+1)(-e^x)`. / 完全 Fermi–Dirac 積分 `F_j(x) = -Li_(j+1)(-eˣ)` を計算します。 |
| `static (double, double) Fresnel(double x)` | Simultaneously computes the Fresnel integrals `S(x)` and `C(x)`. / フレネル積分 `S(x)` と `C(x)` を同時に計算します。 |
| `static double FresnelC(double x)` | Computes the Fresnel cosine integral `C(x) = ∫₀ˣ cos(πt² / 2) dt`. / フレネル余弦積分 `C(x) = ∫₀ˣ cos(πt² / 2) dt` を計算します。 |
| `static double FresnelS(double x)` | Computes the Fresnel sine integral `S(x) = ∫₀ˣ sin(πt² / 2) dt`. / フレネル正弦積分 `S(x) = ∫₀ˣ sin(πt² / 2) dt` を計算します。 |
| `static Complex Gamma(Complex z)` | Computes the complex gamma function `Γ(z)`. / 複素ガンマ関数 `Γ(z)` を計算します。 |
| `static double Gamma(double x)` | Computes the gamma function `Γ(x)`. / ガンマ関数 `Γ(x)` を計算します。 |
| `static double GammaRatio(double a, double b)` | Computes the ratio of gamma functions `Γ(a) / Γ(b)`. / ガンマ関数の比 `Γ(a) / Γ(b)` を計算します。 |
| `static double GegenbauerC(int n, double lambda, double x)` | Computes the Gegenbauer (ultraspherical) polynomial `Cₙ^(λ)(x)`. / ゲーゲンバウアー多項式 `Cₙ^(λ)(x)` を計算します。 |
| `static Complex HankelH1(double nu, double x)` | Computes the Hankel function of the first kind, `H⁽¹⁾_ν(x) = J_ν(x) + i Y_ν(x)`. / 第 1 種ハンケル関数 `H⁽¹⁾_ν(x) = J_ν(x) + i Y_ν(x)` を計算します。 |
| `static Complex HankelH2(double nu, double x)` | Computes the Hankel function of the second kind, `H⁽²⁾_ν(x) = J_ν(x) - i Y_ν(x)`. / 第 2 種ハンケル関数 `H⁽²⁾_ν(x) = J_ν(x) - i Y_ν(x)` を計算します。 |
| `static double HarmonicNumber(double x)` | Computes the harmonic number `Hₓ = ψ(x + 1) + γ`. / 調和数 `Hₓ = ψ(x + 1) + γ` を計算します。 |
| `static double HermiteH(int n, double x)` | Computes the physicists' Hermite polynomial `Hₙ(x)`. / エルミート多項式（物理学者の流儀）`Hₙ(x)` を計算します。 |
| `static double HermiteHe(int n, double x)` | Computes the probabilists' Hermite polynomial `Heₙ(x)`. / エルミート多項式（確率論者の流儀）`Heₙ(x)` を計算します。 |
| `static double HeumanLambda(double phi, double m)` | Computes Heuman's lambda function `Λ₀(φ\|m) = F(φ\|1 - m) / K(1 - m) + (2 / π) K(m) Z(φ\|1 - m)`. / ヒューマンのラムダ関数 `Λ₀(φ\|m) = F(φ\|1 - m) / K(1 - m) + (2 / π) K(m) Z(φ\|1 - m)` を計算します。 |
| `static double HurwitzZeta(double s, double a)` | Computes the Hurwitz zeta function `ζ(s, a)`. / フルヴィッツのゼータ関数 `ζ(s, a)` を計算します。 |
| `static double Hyperfactorial(double z)` | Computes the hyperfactorial `H(z) = Γ(z + 1)^z / G(z + 1)`. / ハイパー階乗（超階乗）`H(z) = Γ(z + 1)^z / G(z + 1)` を計算します。 |
| `static double Hypergeometric0F1(double b, double x)` | Computes the confluent hypergeometric limit function `₀F₁(; b; x)`. / 合流型極限超幾何関数 `₀F₁(; b; x)` を計算します。 |
| `static double Hypergeometric1F1(double a, double b, double x)` | Computes Kummer's confluent hypergeometric function `₁F₁(a; b; x)` (also denoted `M(a, b, x)`). / 合流型超幾何関数（Kummer 関数）`₁F₁(a; b; x)`（`M(a, b, x)`）を計算します。 |
| `static double Hypergeometric1F1Regularized(double a, double b, double x)` | Computes the regularized confluent hypergeometric function `₁F̃₁(a; b; x) = ₁F₁(a; b; x) / Γ(b)`. / 正則化された合流型超幾何関数 `₁F̃₁(a; b; x) = ₁F₁(a; b; x) / Γ(b)` を計算します。 |
| `static double Hypergeometric2F1(double a, double b, double c, double x)` | Computes the Gauss hypergeometric function `₂F₁(a, b; c; x)`. / ガウスの超幾何関数 `₂F₁(a, b; c; x)` を計算します。 |
| `static double HypergeometricU(double a, double b, double x)` | Computes the confluent hypergeometric function of the second kind (Tricomi's function) `U(a, b, x)`. / 第 2 種合流型超幾何関数（Tricomi 関数）`U(a, b, x)` を計算します。 |
| `static double IncompleteBeta(double a, double b, double x)` | Computes the incomplete beta function `Bₓ(a, b) = ∫₀ˣ t^(a - 1) (1 - t)^(b - 1) dt`. / 不完全ベータ関数 `Bₓ(a, b) = ∫₀ˣ t^(a - 1) (1 - t)^(b - 1) dt` を計算します。 |
| `static double IntegralBesselI0(double x)` | Computes the integral of the modified Bessel function of the first kind, `∫₀ˣ I₀(t) dt`. / 第 1 種変形ベッセル関数の積分 `∫₀ˣ I₀(t) dt` を計算します。 |
| `static double IntegralBesselJ0(double x)` | Computes the integral of the Bessel function of the first kind, `∫₀ˣ J₀(t) dt`. / 第 1 種ベッセル関数の積分 `∫₀ˣ J₀(t) dt` を計算します。 |
| `static double IntegralBesselK0(double x)` | Computes the integral of the modified Bessel function of the second kind, `∫₀ˣ K₀(t) dt`. / 第 2 種変形ベッセル関数の積分 `∫₀ˣ K₀(t) dt` を計算します。 |
| `static double IntegralBesselY0(double x)` | Computes the integral of the Bessel function of the second kind, `∫₀ˣ Y₀(t) dt`. / 第 2 種ベッセル関数の積分 `∫₀ˣ Y₀(t) dt` を計算します。 |
| `static double InverseDigamma(double y)` | Computes the inverse of the digamma function, returning the unique positive `x` satisfying `ψ(x) = y`. / 逆ディガンマ関数を計算し、`ψ(x) = y` を満たす唯一の正の値 `x` を返します。 |
| `static double InverseErf(double x)` | Computes the inverse error function `erf⁻¹(x)`. / 逆誤差関数 `erf⁻¹(x)` を計算します。 |
| `static double InverseErfc(double q)` | Computes the inverse complementary error function `erfc⁻¹(q)`. / 逆相補誤差関数 `erfc⁻¹(q)` を計算します。 |
| `static double InverseJacobiCN(double x, double m)` | Computes the principal inverse Jacobi elliptic function `arccn(x\|m) = F(arccos x\|m)`. / 逆ヤコビ楕円関数 `arccn(x\|m) = F(arccos x\|m)`（主値 `0 ≤ u ≤ 2K`）を計算します。 |
| `static double InverseJacobiDN(double x, double m)` | Computes the principal inverse Jacobi elliptic function `arcdn(x\|m)`. / 逆ヤコビ楕円関数 `arcdn(x\|m)`（主値 `0 ≤ u ≤ K`）を計算します。 |
| `static double InverseJacobiSN(double x, double m)` | Computes the principal inverse Jacobi elliptic function `arcsn(x\|m) = F(arcsin x\|m)`. / 逆ヤコビ楕円関数 `arcsn(x\|m) = F(arcsin x\|m)`（主値 `\|u\| ≤ K`）を計算します。 |
| `static double InverseKolmogorovCdf(double p)` | Computes the quantile `K⁻¹(p)` of the Kolmogorov distribution. / コルモゴロフ分布の分位点 `K⁻¹(p)` を計算します。 |
| `static double InverseKolmogorovSf(double q)` | Computes the upper-tail quantile of the Kolmogorov distribution satisfying `1 - K(x) = q`. / コルモゴロフ分布の上側分位点（`1 - K(x) = q` を満たす `x`）を計算します。 |
| `static double InverseNormalCdf(double p)` | Computes the standard normal quantile function `Φ⁻¹(p)`. / 標準正規分布の分位点関数 `Φ⁻¹(p)` を計算します。 |
| `static double InverseNormalLogCdf(double logP)` | Computes the standard normal quantile `Φ⁻¹(e^logP)` from a log-probability. / 対数確率から標準正規分布の分位点 `Φ⁻¹(e^logP)` を計算します。 |
| `static double InverseNormalLogSf(double logQ)` | Computes the standard normal upper-tail quantile `Q⁻¹(e^logQ)` from a log-probability. / 対数確率から標準正規分布の上側分位点 `Q⁻¹(e^logQ)` を計算します。 |
| `static double InverseNormalSf(double q)` | Computes the standard normal upper-tail quantile `Q⁻¹(q) = -Φ⁻¹(q)`. / 標準正規分布の上側分位点 `Q⁻¹(q) = -Φ⁻¹(q)` を計算します。 |
| `static double InverseRegularizedGammaP(double a, double p)` | Computes the inverse of the regularized lower incomplete gamma function, finding `x` such that `P(a, x) = p`. / 正則化下側不完全ガンマ関数の逆関数（`P(a, x) = p` を満たす `x`）を計算します。 |
| `static double InverseRegularizedGammaQ(double a, double q)` | Computes the inverse of the regularized upper incomplete gamma function, finding `x` such that `Q(a, x) = q`. / 正則化上側不完全ガンマ関数の逆関数（`Q(a, x) = q` を満たす `x`）を計算します。 |
| `static double InverseRegularizedIncompleteBeta(double a, double b, double p)` | Computes the inverse of the regularized incomplete beta function, finding `x` such that `Iₓ(a, b) = p`. / 正則化不完全ベータ関数の逆関数（`Iₓ(a, b) = p` を満たす `x`）を計算します。 |
| `static double InverseRegularizedIncompleteBetaComplement(double a, double b, double q)` | Computes the inverse of the complemented regularized incomplete beta function, finding `x` such that `1 - Iₓ(a, b) = q`. / 正則化不完全ベータ関数の補関数の逆関数（`1 - Iₓ(a, b) = q` を満たす `x`）を計算します。 |
| `static double JacobiAmplitude(double u, double m)` | Computes the Jacobi amplitude function `am(u \| m)`. / ヤコビの振幅関数 `am(u \| m)` を計算します。 |
| `static double JacobiCN(double u, double m)` | Computes the Jacobi elliptic function `cn(u \| m)`. / ヤコビの楕円関数 `cn(u \| m)` を計算します。 |
| `static double JacobiDN(double u, double m)` | Computes the Jacobi elliptic function `dn(u \| m)`. / ヤコビの楕円関数 `dn(u \| m)` を計算します。 |
| `static (double, double, double) JacobiElliptic(double u, double m)` | Computes the Jacobi elliptic functions `sn(u \| m)`, `cn(u \| m)`, and `dn(u \| m)` simultaneously. / ヤコビの楕円関数 `sn(u \| m)`、`cn(u \| m)`、`dn(u \| m)` を同時に計算します。 |
| `static double JacobiP(int n, double alpha, double beta, double x)` | Computes the Jacobi polynomial `Pₙ^(α,β)(x)`. / ヤコビ多項式 `Pₙ^(α,β)(x)` を計算します。 |
| `static double JacobiSN(double u, double m)` | Computes the Jacobi elliptic function `sn(u \| m)`. / ヤコビの楕円関数 `sn(u \| m)` を計算します。 |
| `static double JacobiTheta1(double z, double q)` | Computes the Jacobi theta function `θ₁(z, q)`. / ヤコビのテータ関数 `θ₁(z, q)` を計算します。 |
| `static double JacobiTheta2(double z, double q)` | Computes the Jacobi theta function `θ₂(z, q)`. / ヤコビのテータ関数 `θ₂(z, q)` を計算します。 |
| `static double JacobiTheta3(double z, double q)` | Computes the Jacobi theta function `θ₃(z, q)`. / ヤコビのテータ関数 `θ₃(z, q)` を計算します。 |
| `static double JacobiTheta4(double z, double q)` | Computes the Jacobi theta function `θ₄(z, q)`. / ヤコビのテータ関数 `θ₄(z, q)` を計算します。 |
| `static double JacobiZeta(double phi, double m)` | Computes Jacobi's zeta function `Z(φ\|m) = E(φ\|m) - (E(m) / K(m)) F(φ\|m)`. / ヤコビのゼータ関数 `Z(φ\|m) = E(φ\|m) - (E(m) / K(m)) F(φ\|m)` を計算します。 |
| `static double KelvinBei(int n, double x)` | Computes the Kelvin function `bei_n(x) = Im J_n(x e^(3πi / 4))`. / ケルビン関数 `bei_n(x) = Im J_n(x e^(3πi / 4))` を計算します。 |
| `static double KelvinBer(int n, double x)` | Computes the Kelvin function `ber_n(x) = Re J_n(x e^(3πi / 4))`. / ケルビン関数 `ber_n(x) = Re J_n(x e^(3πi / 4))` を計算します。 |
| `static double KelvinKei(int n, double x)` | Computes the Kelvin function `kei_n(x) = Im(e^(-nπi / 2) K_n(x e^(πi / 4)))`. / ケルビン関数 `kei_n(x) = Im(e^(-nπi / 2) K_n(x e^(πi / 4)))` を計算します。 |
| `static double KelvinKer(int n, double x)` | Computes the Kelvin function `ker_n(x) = Re(e^(-nπi / 2) K_n(x e^(πi / 4)))`. / ケルビン関数 `ker_n(x) = Re(e^(-nπi / 2) K_n(x e^(πi / 4)))` を計算します。 |
| `static double KolmogorovCdf(double x)` | Computes the cumulative distribution function `K(x)` of the Kolmogorov distribution. / コルモゴロフ分布の累積分布関数 `K(x)` を計算します。 |
| `static double KolmogorovPdf(double x)` | Computes the probability density function `K'(x)` of the Kolmogorov distribution. / コルモゴロフ分布の確率密度関数 `K'(x)` を計算します。 |
| `static double KolmogorovSf(double x)` | Computes the survival function (upper-tail probability) `1 - K(x)` of the Kolmogorov distribution. / コルモゴロフ分布の生存関数（上側確率）`1 - K(x)` を計算します。 |
| `static double LaguerreL(int n, double x)` | Computes the Laguerre polynomial `Lₙ(x)`. / ラゲール多項式 `Lₙ(x)` を計算します。 |
| `static double LaguerreL(int n, double alpha, double x)` | Computes the generalized (associated) Laguerre polynomial `Lₙ^(α)(x)`. / 一般化ラゲール多項式（ラゲール陪多項式）`Lₙ^(α)(x)` を計算します。 |
| `static double LambertW0(double x)` | Computes the principal branch `W₀(x)` of the Lambert W function. / ランベルトの W 関数の主枝 `W₀(x)` を計算します。 |
| `static double LambertWm1(double x)` | Computes the lower real branch `W₋₁(x)` of the Lambert W function. / ランベルトの W 関数の下側の枝 `W₋₁(x)` を計算します。 |
| `static double LegendreP(double nu, double x)` | Computes the Legendre function of the first kind (Ferrers function) `P_ν(x)` for real degree `ν`. / 実数次数 `ν` の第 1 種ルジャンドル関数（フェラーズ関数）`P_ν(x)` を計算します。 |
| `static double LegendreP(int n, double x)` | Computes the Legendre polynomial `Pₙ(x)`. / ルジャンドル多項式 `Pₙ(x)` を計算します。 |
| `static double LegendreQ(int n, double x)` | Computes the Legendre function of the second kind (Ferrers function) `Qₙ(x)`. / 第 2 種ルジャンドル関数（フェラーズ関数）`Qₙ(x)` を計算します。 |
| `static double LegendreQ(double nu, double x)` | Computes the Legendre function of the second kind (Ferrers function) `Q_ν(x)` for real degree `ν`. / 実数次数 `ν` の第 2 種ルジャンドル関数（フェラーズ関数）`Q_ν(x)` を計算します。 |
| `static double LerchPhi(double z, double s, double a)` | Computes the Lerch transcendent `Φ(z, s, a)`. / レルヒの超越関数 `Φ(z, s, a)` を計算します。 |
| `static double LogBarnesG(double z)` | Computes the natural logarithm of the absolute value of the Barnes G-function, `ln \|G(z)\|`. / バーンズの G 関数の絶対値の自然対数 `ln \|G(z)\|` を計算します。 |
| `static double LogBesselI(double nu, double x)` | Computes the natural logarithm of the modified Bessel function of the first kind `ln I_ν(x)`. / 第 1 種変形ベッセル関数の自然対数 `ln I_ν(x)` を計算します。 |
| `static double LogBesselIScaled(double nu, double x)` | Computes the natural logarithm of the exponentially scaled modified Bessel function of the first kind `ln(e⁻ˣ I_ν(x))`. / 指数スケーリングされた第 1 種変形ベッセル関数の自然対数 `ln(e⁻ˣ I_ν(x))` を計算します。 |
| `static double LogBeta(ReadOnlySpan<double> alpha)` | Computes the natural logarithm of the multivariate beta function, `ln B(α) = Σᵢ ln Γ(αᵢ) - ln Γ(Σᵢ αᵢ)`. / 多変量ベータ関数の自然対数 `ln B(α) = Σᵢ ln Γ(αᵢ) - ln Γ(Σᵢ αᵢ)`（ディリクレ分布の正規化定数）を計算します。 |
| `static double LogBeta(double a, double b)` | Computes the natural logarithm of the absolute value of the beta function, `ln \|B(a, b)\|`. / ベータ関数の絶対値の自然対数 `ln \|B(a, b)\|` を計算します。 |
| `static double LogBetaDerivative(double a, double b)` | Computes the partial derivative of the log-beta function with respect to its first parameter, `∂ ln \|B(a, b)\| / ∂a = ψ(a) - ψ(a + b)`. / 対数ベータ関数の第 1 引数に関する偏微分 `∂ ln \|B(a, b)\| / ∂a = ψ(a) - ψ(a + b)` を計算します。 |
| `static double LogBinomial(double n, double k)` | Computes the natural logarithm of the absolute value of the generalized binomial coefficient, `ln \|C(n, k)\|`. / 一般化二項係数の絶対値の自然対数 `ln \|C(n, k)\|` を計算します。 |
| `static double LogFactorial(int n)` | Computes the natural logarithm of the factorial, `ln(n!)`. / 階乗の自然対数 `ln(n!)` を計算します。 |
| `static Complex LogGamma(Complex z)` | Computes the principal branch of the complex log-gamma function, `ln Γ(z)`. / 複素対数ガンマ関数 `ln Γ(z)` の主枝を計算します。 |
| `static double LogGamma(double x)` | Computes the natural logarithm of the absolute value of the gamma function, `ln \|Γ(x)\|`. / ガンマ関数の絶対値の自然対数 `ln \|Γ(x)\|` を計算します。 |
| `static double LogIntegral(double x)` | Computes the logarithmic integral `li(x) = Ei(ln x)`. / 対数積分 `li(x) = Ei(ln x)` を計算します。 |
| `static double LogMultivariateGamma(double a, int dimension)` | Computes the natural logarithm of the multivariate gamma function `ln Γₚ(a)`. / 多変量ガンマ関数の自然対数 `ln Γₚ(a)` を計算します。 |
| `static double LogRegularizedGammaP(double a, double x)` | Computes the natural logarithm of the regularized lower incomplete gamma function `ln P(a, x)`. / 正則化下側不完全ガンマ関数の自然対数 `ln P(a, x)` を計算します。 |
| `static double LogRegularizedGammaPShapeDerivative(double a, double x)` | Computes the shape derivative of the natural logarithm of the regularized lower incomplete gamma function. / 正則化下側不完全ガンマ関数の自然対数を形状パラメータで微分します。 |
| `static double LogRegularizedGammaQ(double a, double x)` | Computes the natural logarithm of the regularized upper incomplete gamma function `ln Q(a, x)`. / 正則化上側不完全ガンマ関数の自然対数 `ln Q(a, x)` を計算します。 |
| `static double LogRegularizedGammaQShapeDerivative(double a, double x)` | Computes the shape derivative of the natural logarithm of the regularized upper incomplete gamma function. / 正則化上側不完全ガンマ関数の自然対数を形状パラメータで微分します。 |
| `static double LogRegularizedIncompleteBeta(double a, double b, double x)` | Computes the natural logarithm of the regularized incomplete beta function `ln Iₓ(a, b)`. / 正則化不完全ベータ関数の自然対数 `ln Iₓ(a, b)` を計算します。 |
| `static double LogRegularizedIncompleteBetaComplement(double a, double b, double x)` | Computes the natural logarithm of the complement of the regularized incomplete beta function `ln(1 - Iₓ(a, b))`. / 正則化不完全ベータ関数の補関数の自然対数 `ln(1 - Iₓ(a, b))` を計算します。 |
| `static double LowerIncompleteGamma(double a, double x)` | Computes the lower incomplete gamma function `γ(a, x) = ∫₀ˣ t^(a - 1) e⁻ᵗ dt`. / 下側不完全ガンマ関数 `γ(a, x) = ∫₀ˣ t^(a - 1) e⁻ᵗ dt` を計算します。 |
| `static double MarcumQ(double mu, double x, double y)` | Computes the generalized Marcum Q-function `Q_μ(x, y)`. / 一般化 Marcum Q 関数 `Q_μ(x, y)` を計算します。 |
| `static double MathieuA(int n, double q)` | Computes the Mathieu characteristic value `aₙ(q)` for even periodic solutions. / Mathieu 方程式の偶関数解に対応する特性値 `aₙ(q)` を計算します。 |
| `static double MathieuB(int n, double q)` | Computes the Mathieu characteristic value `bₙ(q)` for odd periodic solutions. / Mathieu 方程式の奇関数解に対応する特性値 `bₙ(q)` を計算します。 |
| `static double MathieuCe(int n, double q, double x)` | Computes the even Mathieu function `ceₙ(x, q)`. / 偶関数解の Mathieu 関数 `ceₙ(x, q)` を計算します。 |
| `static double MathieuSe(int n, double q, double x)` | Computes the odd Mathieu function `seₙ(x, q)`. / 奇関数解の Mathieu 関数 `seₙ(x, q)` を計算します。 |
| `static double MittagLeffler(double alpha, double x)` | Computes the one-parameter Mittag-Leffler function `E_α(x) = E_(α,1)(x)`. / 1 パラメータ Mittag-Leffler 関数 `E_α(x) = E_(α,1)(x)` を計算します。 |
| `static double MittagLeffler(double alpha, double beta, double x)` | Computes the two-parameter Mittag-Leffler function `E_(α,β)(x) = Σ_(k≥0) xᵏ / Γ(αk + β)`. / 2 パラメータ Mittag-Leffler 関数 `E_(α,β)(x) = Σ_(k≥0) xᵏ / Γ(αk + β)` を計算します。 |
| `static double ModifiedSphericalBesselI(int n, double x)` | Computes the modified spherical Bessel function of the first kind `iₙ(x)`. / 第 1 種変形球ベッセル関数 `iₙ(x)` を計算します。 |
| `static double ModifiedSphericalBesselK(int n, double x)` | Computes the modified spherical Bessel function of the second kind `kₙ(x)`. / 第 2 種変形球ベッセル関数 `kₙ(x)` を計算します。 |
| `static double NoncentralChiSquaredCdf(double k, double lambda, double x)` | Computes the cumulative distribution function `F(x; k, λ)` of the noncentral chi-squared distribution. / 非心 χ² 分布の累積分布関数 `F(x; k, λ)` を計算します。 |
| `static double NoncentralChiSquaredLogPdf(double k, double lambda, double x)` | Computes the natural logarithm of the probability density function `ln f(x; k, λ)` of the noncentral chi-squared distribution. / 非心 χ² 分布の確率密度関数の自然対数 `ln f(x; k, λ)` を計算します。 |
| `static double NoncentralChiSquaredPdf(double k, double lambda, double x)` | Computes the probability density function `f(x; k, λ)` of the noncentral chi-squared distribution. / 非心 χ² 分布の確率密度関数 `f(x; k, λ)` を計算します。 |
| `static double NoncentralChiSquaredSf(double k, double lambda, double x)` | Computes the survival function (upper-tail probability) `1 - F(x; k, λ)` of the noncentral chi-squared distribution. / 非心 χ² 分布の生存関数（上側確率）`1 - F(x; k, λ)` を計算します。 |
| `static double NormalCdf(double x)` | Computes the standard normal cumulative distribution function `Φ(x)`. / 標準正規分布の累積分布関数 `Φ(x)` を計算します。 |
| `static double NormalHazard(double x)` | Computes the hazard function (inverse Mills ratio) of the standard normal distribution, `φ(x) / Q(x)`. / 標準正規分布のハザード関数（逆ミルズ比）`φ(x) / Q(x)` を計算します。 |
| `static double NormalLogCdf(double x)` | Computes the natural logarithm of the standard normal cumulative distribution function `ln Φ(x)`. / 標準正規分布の累積分布関数の自然対数 `ln Φ(x)` を計算します。 |
| `static double NormalLogPdf(double x)` | Computes the natural logarithm of the standard normal probability density function `ln φ(x)`. / 標準正規分布の確率密度関数の自然対数 `ln φ(x)` を計算します。 |
| `static double NormalLogSf(double x)` | Computes the natural logarithm of the standard normal survival function `ln Q(x) = ln(1 - Φ(x))`. / 標準正規分布の生存関数の自然対数 `ln Q(x) = ln(1 - Φ(x))` を計算します。 |
| `static double NormalPdf(double x)` | Computes the standard normal probability density function `φ(x)`. / 標準正規分布の確率密度関数 `φ(x)` を計算します。 |
| `static double NormalPdfDerivative(double x)` | Computes the derivative of the standard normal probability density function, `φ'(x) = -x φ(x)`. / 標準正規分布の確率密度関数の導関数 `φ'(x) = -x φ(x)` を計算します。 |
| `static double NormalReverseHazard(double x)` | Computes the reverse hazard function of the standard normal distribution, `φ(x) / Φ(x)`. / 標準正規分布の逆ハザード関数 `φ(x) / Φ(x)` を計算します。 |
| `static double NormalSf(double x)` | Computes the standard normal survival function (upper-tail probability) `Q(x) = 1 - Φ(x)`. / 標準正規分布の生存関数（上側確率）`Q(x) = 1 - Φ(x)` を計算します。 |
| `static double OwensT(double h, double a)` | Computes Owen's T function `T(h, a)`. / Owen の T 関数 `T(h, a)` を計算します。 |
| `static double ParabolicCylinderD(double nu, double x)` | Computes Whittaker's parabolic cylinder function `D_ν(x) = U(-ν - 1/2, x)`. / Whittaker の放物柱関数 `D_ν(x) = U(-ν - 1/2, x)` を計算します。 |
| `static double ParabolicCylinderU(double a, double x)` | Computes the parabolic cylinder function `U(a, x)`. / 放物柱関数 `U(a, x)` を計算します。 |
| `static double ParabolicCylinderV(double a, double x)` | Computes the parabolic cylinder function `V(a, x)`. / 放物柱関数 `V(a, x)` を計算します。 |
| `static double Pochhammer(double x, double n)` | Computes the Pochhammer symbol (rising factorial) `(x)ₙ = Γ(x + n) / Γ(x)`. / ポッホハマー記号（上昇階乗）`(x)ₙ = Γ(x + n) / Γ(x)` を計算します。 |
| `static double Polygamma(int n, double x)` | Computes the polygamma function `ψ⁽ⁿ⁾(x) = dⁿψ(x) / dxⁿ`. / ポリガンマ関数 `ψ⁽ⁿ⁾(x) = dⁿψ(x) / dxⁿ` を計算します。 |
| `static double Polylogarithm(double s, double x)` | Computes the polylogarithm `Li_s(x)` for real order `s` and real argument `x`. / 実数の次数 `s` と実数引数 `x` に対する多重対数関数 `Li_s(x)` を計算します。 |
| `static Complex ReciprocalGamma(Complex z)` | Computes the reciprocal of the complex gamma function, `1 / Γ(z)`. / 複素ガンマ関数の逆数 `1 / Γ(z)`（整関数）を計算します。 |
| `static double ReciprocalGamma(double x)` | Computes the reciprocal gamma function `1 / Γ(x)`. / ガンマ関数の逆数 `1 / Γ(x)` を計算します。 |
| `static double RegularizedGammaP(double a, double x)` | Computes the regularized lower incomplete gamma function `P(a, x) = γ(a, x) / Γ(a)`. / 正則化下側不完全ガンマ関数 `P(a, x) = γ(a, x) / Γ(a)` を計算します。 |
| `static double RegularizedGammaQ(double a, double x)` | Computes the regularized upper incomplete gamma function `Q(a, x) = Γ(a, x) / Γ(a) = 1 - P(a, x)`. / 正則化上側不完全ガンマ関数 `Q(a, x) = Γ(a, x) / Γ(a) = 1 - P(a, x)` を計算します。 |
| `static double RegularizedIncompleteBeta(double a, double b, double x)` | Computes the regularized incomplete beta function `Iₓ(a, b) = Bₓ(a, b) / B(a, b)`. / 正則化不完全ベータ関数 `Iₓ(a, b) = Bₓ(a, b) / B(a, b)` を計算します。 |
| `static double RegularizedIncompleteBetaComplement(double a, double b, double x)` | Computes the complement of the regularized incomplete beta function, `1 - Iₓ(a, b) = I₁₋ₓ(b, a)`. / 正則化不完全ベータ関数の補関数 `1 - Iₓ(a, b) = I₁₋ₓ(b, a)` を計算します。 |
| `static double ScorerGi(double x)` | Computes Scorer's function `Gi(x)`. / スコーラー関数 `Gi(x)` を計算します。 |
| `static double ScorerHi(double x)` | Computes Scorer's function `Hi(x)`. / スコーラー関数 `Hi(x)` を計算します。 |
| `static double SignGamma(double x)` | Computes the sign of the gamma function, `sgn Γ(x)`. / ガンマ関数の符号 `sgn Γ(x)` を計算します。 |
| `static double SinIntegral(double x)` | Computes the sine integral `Si(x)`. / 正弦積分 `Si(x)` を計算します。 |
| `static double SinhIntegral(double x)` | Computes the hyperbolic sine integral `Shi(x)`. / 双曲線正弦積分 `Shi(x)` を計算します。 |
| `static double SphericalBesselJ(int n, double x)` | Computes the spherical Bessel function of the first kind `jₙ(x)`. / 第 1 種球ベッセル関数 `jₙ(x)` を計算します。 |
| `static double SphericalBesselY(int n, double x)` | Computes the spherical Bessel function of the second kind `yₙ(x)`. / 第 2 種球ベッセル関数 `yₙ(x)` を計算します。 |
| `static Complex SphericalHarmonicY(int l, int m, double theta, double phi)` | Computes the spherical harmonic `Yₗᵐ(θ, φ)`. / 球面調和関数 `Yₗᵐ(θ, φ)` を計算します。 |
| `static double StirlingFirstKind(int n, int k)` | Computes the signed Stirling number of the first kind `s(n, k)`, the coefficient of `xᵏ` in the falling factorial `x(x - 1)…(x - n + 1)`. / 符号付き第 1 種スターリング数 `s(n, k)`（下降階乗 `x(x - 1)…(x - n + 1)` における `xᵏ` の係数）を計算します。 |
| `static double StirlingSecondKind(int n, int k)` | Computes the Stirling number of the second kind `S(n, k)`, the number of partitions of an `n`-element set into `k` non-empty subsets. / 第 2 種スターリング数 `S(n, k)`（`n` 個の要素を `k` 個の空でない部分集合に分ける方法の数）を計算します。 |
| `static double StruveH(double nu, double x)` | Computes the Struve function `H_ν(x)`. / シュトルーベ関数 `H_ν(x)` を計算します。 |
| `static double StruveL(double nu, double x)` | Computes the modified Struve function `L_ν(x)`. / 変形シュトルーベ関数 `L_ν(x)` を計算します。 |
| `static double Superfactorial(double z)` | Computes the superfactorial `sf(z) = G(z + 2)`. / スーパー階乗（超階乗）`sf(z) = G(z + 2)` を計算します。 |
| `static double SynchrotronF(double x)` | Computes the first synchrotron radiation function `F(x) = x ∫ₓ^∞ K_(5/3)(t) dt`. / 第 1 シンクロトロン関数 `F(x) = x ∫ₓ^∞ K_(5/3)(t) dt` を計算します。 |
| `static double SynchrotronG(double x)` | Computes the second synchrotron radiation function `G(x) = x K_(2/3)(x)`. / 第 2 シンクロトロン関数 `G(x) = x K_(2/3)(x)` を計算します。 |
| `static double Trigamma(double x)` | Computes the trigamma function `ψ₁(x) = ψ'(x)`. / トリガンマ関数 `ψ₁(x) = ψ'(x)` を計算します。 |
| `static double UpperIncompleteGamma(double a, double x)` | Computes the upper incomplete gamma function `Γ(a, x) = ∫ₓ^∞ t^(a - 1) e⁻ᵗ dt`. / 上側不完全ガンマ関数 `Γ(a, x) = ∫ₓ^∞ t^(a - 1) e⁻ᵗ dt` を計算します。 |
| `static double VoigtProfile(double x, double sigma, double gamma)` | Computes the Voigt profile `V(x; σ, γ)`. / Voigt プロファイル `V(x; σ, γ)` を計算します。 |
| `static double WhittakerM(double kappa, double mu, double x)` | Computes the Whittaker function of the first kind `M_(κ,μ)(x) = e^(-x/2) x^(μ + 1/2) M(1/2 + μ - κ, 1 + 2μ, x)`. / 第 1 種 Whittaker 関数 `M_(κ,μ)(x) = e^(-x/2) x^(μ + 1/2) M(1/2 + μ - κ, 1 + 2μ, x)` を計算します。 |
| `static double WhittakerW(double kappa, double mu, double x)` | Computes the Whittaker function of the second kind `W_(κ,μ)(x) = e^(-x/2) x^(μ + 1/2) U(1/2 + μ - κ, 1 + 2μ, x)`. / 第 2 種 Whittaker 関数 `W_(κ,μ)(x) = e^(-x/2) x^(μ + 1/2) U(1/2 + μ - κ, 1 + 2μ, x)` を計算します。 |
| `static double Wigner3j(double j1, double j2, double j3, double m1, double m2, double m3)` | Computes the Wigner 3-j symbol `(j₁ j₂ j₃; m₁ m₂ m₃)`. / Wigner の 3j 記号 `(j₁ j₂ j₃; m₁ m₂ m₃)` を計算します。 |
| `static double Wigner6j(double j1, double j2, double j3, double j4, double j5, double j6)` | Computes the Wigner 6-j symbol `{j₁ j₂ j₃; j₄ j₅ j₆}`. / Wigner の 6j 記号 `{j₁ j₂ j₃; j₄ j₅ j₆}` を計算します。 |
| `static double WrightOmega(double x)` | Computes the Wright omega function `ω(x)`. / ライトのオメガ関数 `ω(x)` を計算します。 |
| `static double Zeta(double s)` | Computes the Riemann zeta function `ζ(s)`. / リーマンゼータ関数 `ζ(s)` を計算します。 |
| `static double ZetaMinusOne(double s)` | Computes `ζ(s) - 1` without cancellation for large `s`. / 大きな `s` での桁落ちを避けて `ζ(s) - 1` を計算します。 |

## Tuna.Differentiation

### `readonly struct CholeskyDecompositionNode`

Represents a Cholesky decomposition `A = LLᵀ` of a symmetric positive-definite matrix recorded on a `Tape`. / `Tape` に記録された対称正定値行列のコレスキー分解 `A = LLᵀ` を表すノードです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `MatrixNode<double> L { get; }` | Gets the lower-triangular Cholesky factor `L` with positive diagonal entries. / 対角成分が正の下三角因子 `L` の行列ノードを取得します。 |
| `ScalarNode LogDeterminant { get; }` | Gets the natural logarithm of the determinant, `ln det A = 2 Σ ln lᵢᵢ`. / 行列式の自然対数 `ln det A = 2 Σ ln lᵢᵢ` を取得します。 |
| `int Order { get; }` | Gets the order `n` of the factored matrix. / 分解対象の行列の次数 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static CholeskyDecompositionNode Compute(MatrixNode<double> a)` | Computes the Cholesky decomposition of a symmetric positive-definite matrix node. / 対称正定値行列ノードのコレスキー分解を計算します。 |
| `ScalarNode InverseQuadraticForm(VectorNode<double> x)` | Computes the inverse quadratic form `xᵀA⁻¹x = ‖L⁻¹x‖²`. / 二次形式 `xᵀA⁻¹x = ‖L⁻¹x‖²` を計算します。 |
| `VectorNode<double> Solve(VectorNode<double> b)` | Solves the linear system `Ax = b` for a single right-hand side vector. / 単一右辺の連立一次方程式 `Ax = b` を解きます。 |
| `MatrixNode<double> Solve(MatrixNode<double> b)` | Solves the linear system `AX = B` for multiple right-hand sides. / 複数右辺の連立一次方程式 `AX = B` を解きます。 |
| `static bool TryCompute(MatrixNode<double> a, out CholeskyDecompositionNode result)` | Attempts to compute the Cholesky decomposition of a symmetric matrix node. / 対称行列ノードのコレスキー分解を試みます。 |

### `readonly ref struct DifferentiableOperationContext<T>`

Provides values, gradients, and tape-owned storage during a user operation callback. / 利用者定義演算のコールバック中に、値、勾配、およびテープ所有の保存領域を提供します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<T> this[int index] { get; }` | Gets the input value as a matrix view. / 指定した入力値を行列ビューとして取得します。 |
| `int Count { get; }` | Gets the number of inputs. / 入力の個数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Span<T> AllocateSaved(int length)` | Allocates a tape-owned buffer for values needed by the pullback. / 逆伝播に必要な値を保存するテープ所有の領域を確保します。 |
| `MatrixSpan<T> GetGradient(int index)` | Gets a writable view for accumulating contributions to the specified input gradient. / 指定した入力の勾配に寄与を加算するための書き込み可能なビューを取得します。 |
| `ReadOnlySpan<T> GetSaved(int index)` | Reads a buffer saved by this operation's forward callback. / この演算の順伝播で保存した領域を読み取ります。 |
| `bool RequiresGradient(int index)` | Determines whether the specified input requires a gradient. / 指定した入力が勾配を必要とするかどうかを判定します。 |

### `interface IDifferentiableOperation<T>`

Defines the forward evaluation and pullback of an array operation. / 配列演算の順伝播と逆伝播を定義します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Forward(DifferentiableOperationContext<T> context, MatrixSpan<T> destination)` | Computes all output elements from the input values. / 入力値から出力の全要素を計算します。 |
| `void PullBack(DifferentiableOperationContext<T> context, ReadOnlyMatrixSpan<T> output, ReadOnlyMatrixSpan<T> outputGradient)` | Accumulates contributions to input gradients from the output adjoint. / 出力の随伴から求めた寄与を、勾配が必要な入力に加算します。 |

### `readonly struct LuDecompositionNode`

Represents a partially pivoted LU decomposition `PA = LU` recorded on a `Tape`. / `Tape` に記録された部分ピボット付き LU 分解 `PA = LU` を表すノードです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int DeterminantSign { get; }` | Gets the sign of the determinant (`1`, `-1`, or `0` if singular; non-differentiable). / 行列式の符号（`1`、`-1`、特異の場合は `0`。微分対象外）を取得します。 |
| `bool IsSingular { get; }` | Gets a value indicating whether an exact zero pivot was encountered during factorization. / 分解の途中でピボットが厳密に 0 になった（特異である）かどうかを取得します。 |
| `ScalarNode LogAbsDeterminant { get; }` | Gets the natural logarithm of the absolute value of the determinant, `ln \|det A\|`. / 行列式の絶対値の自然対数 `ln \|det A\|` を取得します。 |
| `int Order { get; }` | Gets the order `n` of the factored matrix. / 分解対象の行列の次数 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static LuDecompositionNode Compute(MatrixNode<double> a)` | Computes the LU decomposition of a square matrix node. / 正方行列ノードの LU 分解を計算します。 |
| `VectorNode<double> Solve(VectorNode<double> b)` | Solves the linear system `Ax = b` for a single right-hand side vector. / 単一右辺の連立一次方程式 `Ax = b` を解きます。 |
| `MatrixNode<double> Solve(MatrixNode<double> b)` | Solves the linear system `AX = B` for multiple right-hand sides. / 複数右辺の連立一次方程式 `AX = B` を解きます。 |
| `VectorNode<double> SolveTransposed(VectorNode<double> b)` | Solves the transposed linear system `Aᵀx = b` for a single right-hand side vector. / 転置された単一右辺の連立一次方程式 `Aᵀx = b` を解きます。 |
| `MatrixNode<double> SolveTransposed(MatrixNode<double> b)` | Solves the transposed linear system `AᵀX = B` for multiple right-hand sides. / 転置された複数右辺の連立一次方程式 `AᵀX = B` を解きます。 |

### `readonly struct MatrixNode<TElement>`

Represents a matrix node for reverse-mode automatic differentiation. / 逆モード自動微分の行列ノードを表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `MatrixNode<TElement> this[Range rows, Range columns] { get; }` | Gets a zero-copy submatrix view over the specified row and column ranges. / 指定した行範囲と列範囲の部分行列ビューをコピーなしで取得します。 |
| `ScalarNode this[int row, int column] { get; }` | Selects a matrix element as a scalar node. / 行列の要素をスカラーノードとして取得します。 |
| `int Columns { get; }` | Gets the number of columns in the matrix. / 行列の列数を取得します。 |
| `bool RequiresGradient { get; }` | Gets a value indicating whether this node depends on any differentiable leaf or `Parameter`. / このノードが微分対象の葉または `Parameter` に依存しているかどうかを示す値を取得します。 |
| `int Rows { get; }` | Gets the number of rows in the matrix. / 行列の行数を取得します。 |
| `MatrixNode<TElement> T { get; }` | Gets a zero-copy transposed view `Aᵀ`. / 転置 `Aᵀ` のビューをコピーなしで取得します。 |
| `ReadOnlyMatrixSpan<TElement> Value { get; }` | Gets a read-only view of the node's values. / ノードの値の読み取り専用ビューを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `TensorNode<TElement> Broadcast(int count)` | Repeats the matrix along the third axis without copying its values. / 行列の値をコピーせず、第 3 軸に沿って繰り返します。 |
| `VectorNode<TElement> Column(int column)` | Gets a column of the matrix as a vector node. / 行列の 1 列をベクトルノードとして取得します。 |
| `VectorNode<TElement> Diagonal()` | Gets the main diagonal of the matrix as a vector node. / 行列の主対角成分をベクトルノードとして取得します。 |
| `static MatrixNode<TElement> Record<TOperation>(TOperation operation, ReadOnlySpan<MatrixNode<TElement>> inputs, int rows, int columns)` | Records a user operation on the tape shared by its matrix inputs. / 行列入力が共有するテープに利用者定義演算を記録します。 |
| `VectorNode<TElement> Row(int row)` | Gets a row of the matrix as a vector node. / 行列の 1 行をベクトルノードとして取得します。 |

**演算子**

`MatrixNode<TElement> operator +(MatrixNode<TElement> x, MatrixNode<TElement> y)` / `MatrixNode<TElement> operator +(MatrixNode<TElement> x, ScalarNode s)` / `MatrixNode<TElement> operator +(ScalarNode s, MatrixNode<TElement> x)` / `MatrixNode<TElement> operator /(MatrixNode<TElement> x, ScalarNode s)` / `MatrixNode<TElement> operator *(MatrixNode<TElement> a, MatrixNode<TElement> b)` / `MatrixNode<TElement> operator *(MatrixNode<TElement> x, ScalarNode s)` / `MatrixNode<TElement> operator *(ScalarNode s, MatrixNode<TElement> x)` / `MatrixNode<TElement> operator -(MatrixNode<TElement> x, MatrixNode<TElement> y)` / `MatrixNode<TElement> operator -(MatrixNode<TElement> x, ScalarNode s)` / `MatrixNode<TElement> operator -(ScalarNode s, MatrixNode<TElement> x)` / `MatrixNode<TElement> operator -(MatrixNode<TElement> x)`

### `static class MatrixNodeExtensions`

Provides extension methods that compute differentiable matrix decompositions of `MatrixNode` values. / `MatrixNode` の微分可能な行列分解を計算する拡張メソッドを提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static CholeskyDecompositionNode Cholesky(MatrixNode<double> matrix)` | Computes the Cholesky decomposition `A = LLᵀ` of a symmetric positive-definite matrix node. / 対称正定値行列ノードのコレスキー分解 `A = LLᵀ` を計算します。 |
| `static LuDecompositionNode Lu(MatrixNode<double> matrix)` | Computes the LU decomposition with partial pivoting `PA = LU` of a square matrix node. / 正方行列ノードの部分ピボット付き LU 分解 `PA = LU` を計算します。 |
| `static QrDecompositionNode Qr(MatrixNode<double> matrix)` | Computes the thin QR decomposition `A = QR` of a matrix node. / 行列ノードの薄い QR 分解 `A = QR` を計算します。 |
| `static SingularValueDecompositionNode Svd(MatrixNode<double> matrix)` | Computes the thin singular value decomposition `A = UΣVᵀ` of a matrix node. / 行列ノードの薄い特異値分解 `A = UΣVᵀ` を計算します。 |
| `static SymmetricEigenDecompositionNode SymmetricEigen(MatrixNode<double> matrix)` | Computes the eigendecomposition `A = VΛVᵀ` of a real symmetric matrix node. / 実対称行列ノードの固有値分解 `A = VΛVᵀ` を計算します。 |

### `class Parameter<T>`

Represents persistent learnable parameter storage (value and gradient buffers) that outlives a `Tape`. / `Tape` の寿命を超えて保持される学習パラメーター（値および勾配バッファ）を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Columns { get; }` | Gets the number of columns (1 for a vector). / 列数（ベクトルの場合は 1）を取得します。 |
| `Span<T> Gradient { get; }` | Gets a span over the accumulated gradients in column-major order. / 逆伝播で加算された勾配へのスパン（列優先）を取得します。 |
| `int Length { get; }` | Gets the total number of elements. / 総要素数を取得します。 |
| `int MatrixCount { get; }` | Gets the number of matrices along the third axis, or 1 for vectors and matrices. / 第3軸の行列数を取得します。ベクトルと行列の場合は1です。 |
| `int Rank { get; }` | Gets the rank of the parameter (1 for a vector, 2 for a matrix, 3 for a tensor). / パラメーターの次元数（ベクトルは1、行列は2、テンソルは3）を取得します。 |
| `int Rows { get; }` | Gets the number of rows (equal to the element count for a vector). / 行数（ベクトルの場合は要素数）を取得します。 |
| `Span<T> Value { get; }` | Gets a span over the parameter values in column-major order. / 列優先で格納された値へのスパンを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MatrixSpan<T> AsMatrixSpan()` | Returns a zero-copy matrix view over `Value` for a rank-2 parameter. / 2 階（行列）パラメーターの `Value` に対するコピーなしの行列ビューを返します。 |
| `TensorSpan<T> AsTensorSpan()` | Returns a zero-copy tensor view over `Value` for a rank-3 parameter. / 3 階（テンソル）パラメーターの `Value` に対するコピーなしのテンソルビューを返します。 |
| `VectorSpan<T> AsVectorSpan()` | Returns a zero-copy vector view over `Value` for a rank-1 parameter. / 1 階（ベクトル）パラメーターの `Value` に対するコピーなしのベクトルビューを返します。 |
| `static Parameter<T> Matrix(int rows, int columns)` | Creates a matrix parameter initialized to zeros. / 0 で初期化された行列型の学習パラメーターを作成します。 |
| `static Parameter<T> Tensor(int rows, int columns, int matrixCount)` | Creates a three-dimensional parameter initialized to zeros. / 0 で初期化された3階テンソルの学習パラメーターを作成します。 |
| `static Parameter<T> Vector(int length)` | Creates a vector parameter initialized to zeros. / 0 で初期化されたベクトル型の学習パラメーターを作成します。 |
| `void ZeroGradient()` | Clears all gradient entries to zero. / 勾配のすべての要素を 0 にリセットします。 |

### `class ParameterSet<T>`

Represents an ordered collection of distinct `Parameter` instances. / 重複しない複数の `Parameter` を順序付きで保持するコレクションを表します。

- 継承・実装: `IEnumerable`, `IEnumerable<Parameter<T>>`, `IReadOnlyCollection<Parameter<T>>`, `IReadOnlyList<Parameter<T>>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ParameterSet(ReadOnlySpan<Parameter<T>> parameters)` | Initializes a new `ParameterSet` containing the specified parameters in order. / 指定したパラメーターをその順序で保持する `ParameterSet` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `Parameter<T> this[int index] { get; }` | Gets the parameter at the specified index. / 指定したインデックスにあるパラメーターを取得します。 |
| `int Count { get; }` | Gets the number of parameters in the set. / 含まれるパラメーターの個数を取得します。 |
| `long Length { get; }` | Gets the total number of scalar elements across all parameters. / すべてのパラメーターの総要素数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void CopyGradientsFrom(ReadOnlyVectorSpan<T> source)` | Overwrites the gradients of all parameters from a flat vector. / フラットなベクトルからすべてのパラメーターの勾配を上書きします。 |
| `void CopyGradientsTo(VectorSpan<T> destination)` | Copies the gradients of all parameters into a flat vector. / すべてのパラメーターの勾配をフラットなベクトルへコピーします。 |
| `void CopyValuesFrom(ReadOnlyVectorSpan<T> source)` | Overwrites the values of all parameters from a flat vector. / フラットなベクトルからすべてのパラメーターの値を上書きします。 |
| `void CopyValuesTo(VectorSpan<T> destination)` | Copies the values of all parameters into a flat vector. / すべてのパラメーターの値をフラットなベクトルへコピーします。 |
| `IEnumerator<Parameter<T>> GetEnumerator()` | Returns an enumerator that iterates through the parameters in order. / パラメーターを順に反復処理する列挙子を返します。 |
| `void ZeroGradients()` | Clears the gradients of all parameters in the set to zero. / すべてのパラメーターの勾配を 0 にリセットします。 |

### `readonly struct QrDecompositionNode`

Represents a thin QR decomposition `A = QR` recorded on a `Tape`. / `Tape` に記録された薄い QR 分解 `A = QR` を表すノードです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Columns { get; }` | Gets the column count `n` of the factored matrix. / 元の行列の列数 `n` を取得します。 |
| `MatrixNode<double> Q { get; }` | Gets the `m × min(m, n)` matrix `Q` with orthonormal columns. / 正規直交列を持つ `m × min(m, n)` 行列 `Q` のノードを取得します。 |
| `MatrixNode<double> R { get; }` | Gets the `min(m, n) × n` upper-trapezoidal matrix `R`. / `min(m, n) × n` の上台形行列 `R` のノードを取得します。 |
| `int Rows { get; }` | Gets the row count `m` of the factored matrix. / 元の行列の行数 `m` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static QrDecompositionNode Compute(MatrixNode<double> a)` | Computes the thin QR decomposition of a matrix node. / 行列ノードの薄い QR 分解を計算します。 |

### `readonly struct ScalarNode`

Represents a scalar node for reverse-mode automatic differentiation. A node without an associated `Tape` is an unrecorded constant. / 逆モード自動微分のスカラーノードを表します。`Tape` に属さない値は記録されない定数として扱われます。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool RequiresGradient { get; }` | Gets a value indicating whether this node depends on any differentiable leaf. / このノードが微分対象の葉に依存しているかどうかを示す値を取得します。 |
| `double Value { get; }` | Gets the scalar value of the node. / ノードのスカラー値を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static ScalarNode Record(double value, ReadOnlySpan<(ScalarNode, double)> inputs)` | Records a custom scalar operation with user-supplied local derivatives. / ユーザー定義のスカラー演算と局所微分をテープに記録します。 |

**演算子**

`ScalarNode operator +(ScalarNode left, ScalarNode right)` / `ScalarNode operator /(ScalarNode left, ScalarNode right)` / `bool operator >(ScalarNode left, ScalarNode right)` / `bool operator >=(ScalarNode left, ScalarNode right)` / `implicit operator ScalarNode(double value)` / `bool operator <(ScalarNode left, ScalarNode right)` / `bool operator <=(ScalarNode left, ScalarNode right)` / `ScalarNode operator *(ScalarNode left, ScalarNode right)` / `ScalarNode operator -(ScalarNode left, ScalarNode right)` / `ScalarNode operator -(ScalarNode operand)`

### `readonly struct ScalarSetNode<T>`

Represents a shared scalar or a vector containing one scalar per point. / 全点で共通のスカラー、または点ごとのスカラーを格納するベクトルを表します。

**演算子**

`implicit operator ScalarSetNode<T>(ScalarNode value)` / `implicit operator ScalarSetNode<T>(T value)` / `implicit operator ScalarSetNode<T>(VectorNode<T> value)`

### `readonly struct SingularValueDecompositionNode`

Represents a thin singular value decomposition `A = UΣVᵀ` recorded on a `Tape`. / `Tape` に記録された薄い特異値分解 `A = UΣVᵀ` を表すノードです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Columns { get; }` | Gets the column count `n` of the factored matrix. / 元の行列の列数 `n` を取得します。 |
| `int Rows { get; }` | Gets the row count `m` of the factored matrix. / 元の行列の行数 `m` を取得します。 |
| `MatrixNode<double> U { get; }` | Gets the `m × min(m, n)` matrix `U` whose columns are the left singular vectors. / 左特異ベクトルを列とする `m × min(m, n)` 行列 `U` のノードを取得します。 |
| `MatrixNode<double> V { get; }` | Gets the `n × min(m, n)` matrix `V` whose columns are the right singular vectors. / 右特異ベクトルを列とする `n × min(m, n)` 行列 `V` のノードを取得します。 |
| `VectorNode<double> Values { get; }` | Gets the non-negative singular values in descending order. / 降順かつ非負の特異値のベクトルノードを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static SingularValueDecompositionNode Compute(MatrixNode<double> a)` | Computes the thin singular value decomposition of a matrix node. / 行列ノードの薄い特異値分解を計算します。 |
| `MatrixNode<double> PseudoInverse(double? tolerance = default)` | Returns the Moore–Penrose pseudoinverse computed with the retained singular values. / 保持した特異値を使ってムーア・ペンローズ疑似逆行列を求めます。 |
| `VectorNode<double> Solve(VectorNode<double> b, double? tolerance = default)` | Returns the minimum-norm least-squares solution for a vector right-hand side. / ベクトル右辺に対して、最小二乗解のうちノルムが最小の解を返します。 |
| `MatrixNode<double> Solve(MatrixNode<double> b, double? tolerance = default)` | Returns the minimum-norm least-squares solutions for the columns of a matrix right-hand side. / 右辺行列の列ごとに、最小二乗解のうちノルムが最小の解を返します。 |

### `readonly struct SymmetricEigenDecompositionNode`

Represents an eigendecomposition `A = VΛVᵀ` of a real symmetric matrix recorded on a `Tape`. / `Tape` に記録された実対称行列の固有値分解 `A = VΛVᵀ` を表すノードです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Order { get; }` | Gets the order `n` of the factored matrix. / 分解対象の行列の次数 `n` を取得します。 |
| `VectorNode<double> Values { get; }` | Gets the eigenvalues in ascending order. / 昇順に並んだ固有値のベクトルノードを取得します。 |
| `MatrixNode<double> Vectors { get; }` | Gets the orthogonal matrix `V` whose columns are the eigenvectors. / 固有ベクトルを列とする直交行列 `V` のノードを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static SymmetricEigenDecompositionNode Compute(MatrixNode<double> a)` | Computes the eigendecomposition of a real symmetric matrix node. / 実対称行列ノードの固有値分解を計算します。 |

### `class Tape`

Records operations for reverse-mode automatic differentiation. / 逆モード自動微分のために演算を記録するテープを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Tape()` | Initializes a new empty automatic differentiation tape. / 空の自動微分テープを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `VectorNode<T> Apply<T, TOperation>(TOperation operation, ReadOnlySpan<VectorNode<T>> inputs, int length)` | Applies a user operation and returns a vector node of the specified length. / 利用者定義演算を適用し、指定した長さのベクトルノードを返します。 |
| `MatrixNode<T> Apply<T, TOperation>(TOperation operation, ReadOnlySpan<MatrixNode<T>> inputs, int rows, int columns)` | Applies a user operation and returns a matrix node of the specified shape. / 利用者定義演算を適用し、指定した形状の行列ノードを返します。 |
| `void Backward(ScalarNode output)` | Runs reverse-mode backpropagation starting from `output` with an initial adjoint of 1. / `output` の随伴を 1 として逆伝播を実行します。 |
| `VectorNode<T> Constant<T>(ReadOnlyVectorSpan<T> values)  (+2 overloads)` | Creates a non-differentiable constant vector node by copying the specified span into the tape. / 指定したスパンをテープにコピーして定数ベクトルノードを作成します。 |
| `MatrixNode<T> Constant<T>(ReadOnlyMatrixSpan<T> values)  (+2 overloads)` | Creates a non-differentiable constant matrix node by copying the specified span into the tape. / 指定したスパンをテープにコピーして定数行列ノードを作成します。 |
| `TensorNode<T> Constant<T>(ReadOnlyTensorSpan<T> values)  (+2 overloads)` | Creates a constant tensor node by copying the view into the tape. / テンソルビューをテープにコピーして定数ノードを作成します。 |
| `MatrixNode<T> ConstantMatrix<T>(Parameter<T> parameter)` | Creates a non-differentiable constant matrix node referencing the values of a `Parameter` without copying. / 行列の学習パラメーター `Parameter` を定数としてコピーせずに参照するノードを作成します。 |
| `TensorNode<T> ConstantTensor<T>(Parameter<T> parameter)` | References the values of a rank-three parameter as a constant node. / 3 階テンソルの学習パラメーターの値を定数ノードとして参照します。 |
| `VectorNode<T> ConstantVector<T>(Parameter<T> parameter)` | Creates a non-differentiable constant vector node referencing the values of a `Parameter` without copying. / ベクトルの学習パラメーター `Parameter` を定数としてコピーせずに参照するノードを作成します。 |
| `ReadOnlyVectorSpan<T> GetGradient<T>(VectorNode<T> node)` | Gets a read-only view of the gradient of the specified vector node after `Backward`. / `Backward` 実行後の指定したベクトルノードの勾配を読み取り専用ビューとして取得します。 |
| `ReadOnlyMatrixSpan<T> GetGradient<T>(MatrixNode<T> node)` | Gets a read-only view of the gradient of the specified matrix node after `Backward`. / `Backward` 実行後の指定した行列ノードの勾配を読み取り専用ビューとして取得します。 |
| `double GetGradient(ScalarNode node)` | Gets the gradient of the specified scalar node computed by `Backward`. / `Backward` 実行後の指定したスカラーノードの勾配を取得します。 |
| `ReadOnlyTensorSpan<T> GetGradient<T>(TensorNode<T> node)` | Gets a read-only gradient view after backpropagation. / 逆伝播後の勾配を読み取り専用ビューとして取得します。 |
| `double Gradient(ScalarNode output, VectorSpan<double> gradient)` | Runs backpropagation from `output` and writes the flattened leaf gradients to `gradient`. / `output` から逆伝播を実行し、すべての葉の勾配を `gradient` に書き込みます。 |
| `double Gradient<T>(ScalarNode output, VectorNode<T> node, VectorSpan<T> gradient)` | Runs backpropagation from `output` and writes the gradient of `node` to `gradient`. / `output` から逆伝播を実行し、`node` の勾配を `gradient` に書き込みます。 |
| `double Gradient<T>(ScalarNode output, MatrixNode<T> node, MatrixSpan<T> gradient)` | Runs backpropagation from `output` and writes the gradient of `node` to `gradient`. / `output` から逆伝播を実行し、`node` の勾配を `gradient` に書き込みます。 |
| `double Gradient<T>(ScalarNode output, TensorNode<T> node, TensorSpan<T> gradient)` | Runs backpropagation and copies the gradient of the tensor node into the destination. / 逆伝播を実行し、テンソルノードの勾配を出力先にコピーします。 |
| `VectorNode<T> Leaf<T>(ReadOnlyVectorSpan<T> values)  (+2 overloads)` | Creates a differentiable vector leaf node by copying the specified values into the tape. / 指定した値をテープにコピーして、微分可能なベクトルの葉ノードを作成します。 |
| `MatrixNode<T> Leaf<T>(ReadOnlyMatrixSpan<T> values)  (+2 overloads)` | Creates a differentiable matrix leaf node by copying the specified values into the tape. / 指定した値をテープにコピーして、微分可能な行列の葉ノードを作成します。 |
| `ScalarNode Leaf(double value)` | Creates a differentiable scalar leaf node with the specified value. / 指定した値を持つ微分可能なスカラーの葉ノードを作成します。 |
| `TensorNode<T> Leaf<T>(ReadOnlyTensorSpan<T> values)  (+2 overloads)` | Creates a differentiable tensor leaf by copying the view into the tape. / テンソルビューをテープにコピーして微分対象の葉を作成します。 |
| `ReadOnlySpan<ScalarNode> Leaves(ReadOnlyVectorSpan<double> values)` | Creates scalar leaf nodes in order for each element of the specified vector. / 指定したベクトルの各要素から、順にスカラーの葉ノードを作成します。 |
| `void Reset()` | Discards the current recording and prepares the tape for reuse. / 現在の記録を破棄し、次の計算で再利用できる状態に戻します。 |
| `MatrixNode<T> UseMatrix<T>(Parameter<T> parameter)` | Attaches a matrix `Parameter` to the current recording as a differentiable node without copying. / 行列の学習パラメーター `Parameter` をコピーせずに現在の記録へ参加させます。 |
| `TensorNode<T> UseTensor<T>(Parameter<T> parameter)` | Attaches a rank-three parameter to the tape without copying its values or gradients. / 値と勾配をコピーせずに、3 階テンソルの学習パラメーターをテープへ参加させます。 |
| `VectorNode<T> UseVector<T>(Parameter<T> parameter)` | Attaches a vector `Parameter` to the current recording as a differentiable node without copying. / ベクトルの学習パラメーター `Parameter` をコピーせずに現在の記録へ参加させます。 |

### `readonly struct TensorNode<TElement>`

Represents a three-dimensional tensor in a reverse-mode recording. / 逆モード自動微分の記録に属する3階テンソルを表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `TensorNode<TElement> this[Range rows, Range columns, Range matrices] { get; }` | Gets a zero-copy view over the specified ranges. / 指定した範囲のビューをコピーなしで取得します。 |
| `int Columns { get; }` | Gets the column count of each matrix. / 各行列の列数を取得します。 |
| `int MatrixCount { get; }` | Gets the number of matrices along the last axis. / 最後の軸の行列数を取得します。 |
| `bool RequiresGradient { get; }` | Gets whether the node depends on a differentiable leaf or parameter. / ノードが微分対象の葉またはパラメーターに依存しているかどうかを取得します。 |
| `int Rows { get; }` | Gets the row count of each matrix. / 各行列の行数を取得します。 |
| `TensorNode<TElement> T { get; }` | Gets a zero-copy view that transposes each matrix. / 各行列を転置したコピーなしのビューを取得します。 |
| `ReadOnlyTensorSpan<TElement> Value { get; }` | Gets a read-only view of the recorded values. / 記録された値の読み取り専用ビューを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MatrixNode<TElement> GetMatrix(int index)` | Gets a differentiable view of one matrix without copying. / 指定した行列を微分可能なビューとしてコピーなしで取得します。 |
| `static TensorNode<TElement> Record<TOperation>(TOperation operation, ReadOnlySpan<MatrixNode<TElement>> inputs, int rows, int columns, int matrixCount)` | Records a user operation with a tensor result. / テンソルを返す利用者定義演算を記録します。 |
| `MatrixNode<TElement> ToMatrix()` | Places the matrices side by side in a column-major matrix node. / 各行列を横に並べた列優先の行列ノードを返します。 |

**演算子**

`TensorNode<TElement> operator +(TensorNode<TElement> x, TensorNode<TElement> y)` / `TensorNode<TElement> operator /(TensorNode<TElement> x, ScalarNode s)` / `TensorNode<TElement> operator *(ScalarNode s, TensorNode<TElement> x)` / `TensorNode<TElement> operator *(TensorNode<TElement> a, TensorNode<TElement> b)` / `TensorNode<TElement> operator *(TensorNode<TElement> x, ScalarNode s)` / `TensorNode<TElement> operator -(TensorNode<TElement> x, TensorNode<TElement> y)` / `TensorNode<TElement> operator -(TensorNode<TElement> x)`

### `readonly struct VectorNode<T>`

Represents a vector node for reverse-mode automatic differentiation. / 逆モード自動微分のベクトルノードを表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `VectorNode<T> this[Range range] { get; }` | Gets a zero-copy subvector view over the specified range. / 指定した範囲の部分ベクトルビューをコピーなしで取得します。 |
| `ScalarNode this[int index] { get; }` | Selects a vector element as a scalar node. / ベクトルの要素をスカラーノードとして取得します。 |
| `int Length { get; }` | Gets the number of elements in the vector. / ベクトルの要素数を取得します。 |
| `bool RequiresGradient { get; }` | Gets a value indicating whether this node depends on any differentiable leaf or `Parameter`. / このノードが微分対象の葉または `Parameter` に依存しているかどうかを示す値を取得します。 |
| `ReadOnlyVectorSpan<T> Value { get; }` | Gets a read-only view of the node's values. / ノードの値の読み取り専用ビューを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MatrixNode<T> AsColumnMatrix()` | Gets a single-column matrix node sharing this vector's values and gradients. / このベクトルの値と勾配を共有する 1 列の行列ノードを取得します。 |
| `MatrixNode<T> Broadcast(int count)` | Creates a zero-copy matrix view repeating this vector across `count` columns. / このベクトルを `count` 列に繰り返し配置した行列ビューをコピーなしで作成します。 |
| `MatrixNode<T> BroadcastRows(int rows)` | Creates a zero-copy matrix view repeating this vector across `rows` rows. / このベクトルを `rows` 行に繰り返し配置した行列ビューをコピーなしで作成します。 |
| `static VectorNode<T> Record<TOperation>(TOperation operation, ReadOnlySpan<VectorNode<T>> inputs, int length)` | Records a user operation on the tape shared by its vector inputs. / ベクトル入力が共有するテープに利用者定義演算を記録します。 |
| `static VectorNode<T> Record<TOperation>(TOperation operation, ReadOnlySpan<MatrixNode<T>> inputs, int length)` | Records a user operation that takes matrix inputs and returns a vector. / 行列を入力とし、ベクトルを返す利用者定義演算を記録します。 |

**演算子**

`VectorNode<T> operator +(ScalarNode s, VectorNode<T> x)` / `VectorNode<T> operator +(VectorNode<T> x, ScalarNode s)` / `VectorNode<T> operator +(VectorNode<T> x, VectorNode<T> y)` / `VectorNode<T> operator /(VectorNode<T> x, ScalarNode s)` / `VectorNode<T> operator *(MatrixNode<T> a, VectorNode<T> x)` / `VectorNode<T> operator *(ScalarNode s, VectorNode<T> x)` / `VectorNode<T> operator *(VectorNode<T> x, ScalarNode s)` / `VectorNode<T> operator -(ScalarNode s, VectorNode<T> x)` / `VectorNode<T> operator -(VectorNode<T> x, ScalarNode s)` / `VectorNode<T> operator -(VectorNode<T> x, VectorNode<T> y)` / `VectorNode<T> operator -(VectorNode<T> x)`

### `readonly struct VectorSetNode<T>`

Represents a shared vector or a matrix containing one vector per point. / 全点で共通のベクトル、または点ごとのベクトルを格納する行列を表します。

**演算子**

`implicit operator VectorSetNode<T>(MatrixNode<T> value)` / `implicit operator VectorSetNode<T>(VectorNode<T> value)`

### `static class XMathExtensions`

Provides `XMath` extension methods for building differentiable scalar, vector, matrix, and tensor expressions. / スカラー・ベクトル・行列・テンソルの微分可能な計算式を組み立てるための `XMath` 拡張メソッドを提供します。

- 呼び出し形式: `using Tuna.Differentiation;` のうえで `XMath.<Method>(...)` として呼び出します（`using static` では解決されません）。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static VectorNode<T> Abs<T>(VectorNode<T> x)` | Computes the absolute value `\|x\|` elementwise. / 各要素の絶対値 `\|x\|` を計算します。 |
| `static MatrixNode<T> Abs<T>(MatrixNode<T> x)` | Computes the absolute value `\|x\|` elementwise. / 各要素の絶対値 `\|x\|` を計算します。 |
| `static ScalarNode Abs(ScalarNode x)` | Computes the absolute value `\|x\|`. / 絶対値 `\|x\|` を計算します。 |
| `static VectorNode<T> Add<T>(VectorNode<T> x, VectorNode<T> y)` | Adds two vector nodes elementwise, `x + y`. / 2 つのベクトルノードの要素ごとの和 `x + y` を計算します。 |
| `static MatrixNode<T> Add<T>(MatrixNode<T> x, MatrixNode<T> y)` | Adds two matrix nodes elementwise, `x + y`. / 2 つの行列ノードの要素ごとの和 `x + y` を計算します。 |
| `static VectorNode<T> Add<T>(VectorNode<T> x, ScalarNode scalar)` | Adds a scalar to each element of a vector, `x + s`. / ベクトルの各要素にスカラーを加算した `x + s` を計算します。 |
| `static MatrixNode<T> Add<T>(MatrixNode<T> x, ScalarNode scalar)` | Adds a scalar to each element of a matrix, `x + s`. / 行列の各要素にスカラーを加算した `x + s` を計算します。 |
| `static TensorNode<T> Add<T>(TensorNode<T> x, TensorNode<T> y)` | Records the elementwise sum `x + y`. / 要素ごとの和 `x + y` を記録します。 |
| `static VectorNode<T> Atan<T>(VectorNode<T> x)` | Computes the inverse tangent `atan(x)` elementwise. / 各要素の逆正接 `atan(x)` を計算します。 |
| `static MatrixNode<T> Atan<T>(MatrixNode<T> x)` | Computes the inverse tangent `atan(x)` elementwise. / 各要素の逆正接 `atan(x)` を計算します。 |
| `static ScalarNode Atan(ScalarNode x)` | Computes the inverse tangent `atan(x)`. / 逆正接 `atan(x)` を計算します。 |
| `static ScalarNode Atan2(ScalarNode y, ScalarNode x)` | Computes the angle `atan2(y, x)` and records its partial derivatives. / 角度 `atan2(y, x)` を計算し、偏微分を記録します。 |
| `static VectorNode<T> Atan2<T>(VectorNode<T> y, VectorNode<T> x)` | Computes `atan2(y[i], x[i])` elementwise for two vectors. / 2 つのベクトルの要素ごとに `atan2(y[i], x[i])` を計算します。 |
| `static MatrixNode<T> Atan2<T>(MatrixNode<T> y, MatrixNode<T> x)` | Computes `atan2(y[i,j], x[i,j])` elementwise for two matrices. / 2 つの行列の要素ごとに `atan2(y[i,j], x[i,j])` を計算します。 |
| `static VectorNode<T> Atan2<T>(VectorNode<T> y, ScalarNode x)` | Computes `atan2(y[i], x)` for each element of a vector, with a shared x-coordinate. / ベクトルの要素ごとに、共通の x 座標で `atan2(y[i], x)` を計算します。 |
| `static MatrixNode<T> Atan2<T>(MatrixNode<T> y, ScalarNode x)` | Computes `atan2(y[i,j], x)` for each element of a matrix, with a shared x-coordinate. / 行列の要素ごとに、共通の x 座標で `atan2(y[i,j], x)` を計算します。 |
| `static VectorNode<T> Atan2<T>(ScalarNode y, VectorNode<T> x)` | Computes `atan2(y, x[i])` for each element of a vector, with a shared y-coordinate. / ベクトルの要素ごとに、共通の y 座標で `atan2(y, x[i])` を計算します。 |
| `static MatrixNode<T> Atan2<T>(ScalarNode y, MatrixNode<T> x)` | Computes `atan2(y, x[i,j])` for each element of a matrix, with a shared y-coordinate. / 行列の要素ごとに、共通の y 座標で `atan2(y, x[i,j])` を計算します。 |
| `static ScalarNode CholeskyLogDeterminant(MatrixNode<double> a)` | Computes the natural logarithm of the determinant of a symmetric positive definite matrix node. / 対称正定値行列ノードの行列式の自然対数を計算します。 |
| `static MatrixNode<T> ColumnLogSoftmax<T>(MatrixNode<T> x)` | Computes the log-softmax transformation along each column. / 各列に対して対数ソフトマックス変換を計算します。 |
| `static VectorNode<T> ColumnLogSumExp<T>(MatrixNode<T> x)` | Computes `ln Σ exp` for each column. / 各列の `ln Σ exp` を計算します。 |
| `static VectorNode<T> ColumnMeans<T>(MatrixNode<T> x)` | Computes the arithmetic mean of each column. / 各列の算術平均を計算します。 |
| `static VectorNode<T> ColumnNorms<T>(MatrixNode<T> x)` | Computes the Euclidean (L2) norm of each column. / 各列のユークリッドノルムを計算します。 |
| `static MatrixNode<T> ColumnSoftmax<T>(MatrixNode<T> x)` | Computes the softmax transformation along each column. / 各列に対してソフトマックス変換を計算します。 |
| `static VectorNode<T> ColumnStandardDeviations<T>(MatrixNode<T> x, int correction)` | Computes the standard deviation of each column. / 各列の標準偏差を計算します。 |
| `static VectorNode<T> ColumnSums<T>(MatrixNode<T> x)` | Computes the sum of each column. / 各列の総和を計算します。 |
| `static VectorNode<T> ColumnSumsOfSquares<T>(MatrixNode<T> x)` | Computes the sum of squares of each column. / 各列の 2 乗和を計算します。 |
| `static VectorNode<T> ColumnVariances<T>(MatrixNode<T> x, int correction)` | Computes the variance of each column. / 各列の分散を計算します。 |
| `static VectorNode<T> Cos<T>(VectorNode<T> x)` | Computes the cosine `cos(x)` elementwise. / 各要素の余弦 `cos(x)` を計算します。 |
| `static MatrixNode<T> Cos<T>(MatrixNode<T> x)` | Computes the cosine `cos(x)` elementwise. / 各要素の余弦 `cos(x)` を計算します。 |
| `static ScalarNode Cos(ScalarNode x)` | Computes the cosine `cos(x)`. / 余弦 `cos(x)` を計算します。 |
| `static VectorNode<T> Cross<T>(VectorNode<T> u, VectorNode<T> v)` | Computes the cross product `u × v` of two three-dimensional vector nodes. / 2 つの 3 次元ベクトルノードの外積 `u × v` を計算します。 |
| `static VectorNode<T> Divide<T>(VectorNode<T> x, VectorNode<T> y)` | Divides two vector nodes elementwise, `x / y`. / 2 つのベクトルノードの要素ごとの商 `x / y` を計算します。 |
| `static MatrixNode<T> Divide<T>(MatrixNode<T> x, MatrixNode<T> y)` | Divides two matrix nodes elementwise, `x / y`. / 2 つの行列ノードの要素ごとの商 `x / y` を計算します。 |
| `static VectorNode<T> Divide<T>(VectorNode<T> x, ScalarNode y)` | Divides each element of a vector by a scalar, `x / s`. / ベクトルの各要素をスカラーで割った `x / s` を計算します。 |
| `static MatrixNode<T> Divide<T>(MatrixNode<T> x, ScalarNode y)` | Divides each element of a matrix by a scalar, `x / s`. / 行列の各要素をスカラーで割った `x / s` を計算します。 |
| `static TensorNode<T> Divide<T>(TensorNode<T> x, TensorNode<T> y)` | Records the elementwise quotient `x / y`. / 要素ごとの商 `x / y` を記録します。 |
| `static TensorNode<T> Divide<T>(TensorNode<T> x, ScalarNode scalar)` | Records the quotient `x / s` of each element and a scalar. / 各要素をスカラーで割った `x / s` を記録します。 |
| `static ScalarNode Dot<T>(VectorNode<T> x, VectorNode<T> y)` | Computes the dot product `Σ x[i]·y[i]`. / 内積 `Σ x[i]·y[i]` を計算します。 |
| `static VectorNode<T> Elu<T>(VectorNode<T> x, T alpha)` | Applies the ELU activation function (`x` for `x > 0`, otherwise `alpha·(eˣ - 1)`) elementwise. / 各要素に ELU 活性化関数（`x > 0` で `x`、それ以外で `alpha·(eˣ - 1)`）を適用します。 |
| `static MatrixNode<T> Elu<T>(MatrixNode<T> x, T alpha)` | Applies the ELU activation function (`x` for `x > 0`, otherwise `alpha·(eˣ - 1)`) elementwise. / 各要素に ELU 活性化関数（`x > 0` で `x`、それ以外で `alpha·(eˣ - 1)`）を適用します。 |
| `static MatrixNode<T> Embedding<T>(MatrixNode<T> table, ReadOnlySpan<int> indices)` | Gathers the indexed columns of an embedding table and records their gradients. / 埋め込みテーブルから指定された列を集め、その勾配を記録します。 |
| `static VectorNode<T> Exp<T>(VectorNode<T> x)` | Computes the natural exponential function `eˣ` elementwise. / 各要素の自然指数関数 `eˣ` を計算します。 |
| `static MatrixNode<T> Exp<T>(MatrixNode<T> x)` | Computes the natural exponential function `eˣ` elementwise. / 各要素の自然指数関数 `eˣ` を計算します。 |
| `static ScalarNode Exp(ScalarNode x)` | Computes the natural exponential function `eˣ`. / 自然指数関数 `eˣ` を計算します。 |
| `static VectorNode<T> Exp<T>(VectorNode<T> x, bool approximate)` | Computes the natural exponential function `eˣ` elementwise, optionally using an approximate `float` kernel. / 各要素の自然指数関数 `eˣ` を計算します（`float` では近似カーネルを選択できます）。 |
| `static MatrixNode<T> Exp<T>(MatrixNode<T> x, bool approximate)` | Computes the natural exponential function `eˣ` elementwise, optionally using an approximate `float` kernel. / 各要素の自然指数関数 `eˣ` を計算します（`float` では近似カーネルを選択できます）。 |
| `static VectorNode<T> Expm1<T>(VectorNode<T> x)` | Computes `eˣ - 1` elementwise, preserving accuracy near zero. / 0 の近傍でも精度を保って各要素の `eˣ - 1` を計算します。 |
| `static MatrixNode<T> Expm1<T>(MatrixNode<T> x)` | Computes `eˣ - 1` elementwise, preserving accuracy near zero. / 0 の近傍でも精度を保って各要素の `eˣ - 1` を計算します。 |
| `static ScalarNode Expm1(ScalarNode x)` | Computes `eˣ - 1` accurately near zero. / 0 の近傍でも精度を保って `eˣ - 1` を計算します。 |
| `static VectorNode<T> Gather<T>(VectorNode<T> x, ReadOnlySpan<int> indices)` | Gathers the elements of a vector node at the specified indices and records their gradients. / ベクトルノードから指定したインデックスの要素を集め、その勾配を記録します。 |
| `static VectorNode<T> Gelu<T>(VectorNode<T> x)` | Applies the exact GELU activation function `x·Φ(x)` elementwise. / 各要素に厳密な GELU 活性化関数 `x·Φ(x)` を適用します。 |
| `static MatrixNode<T> Gelu<T>(MatrixNode<T> x)` | Applies the exact GELU activation function `x·Φ(x)` elementwise. / 各要素に厳密な GELU 活性化関数 `x·Φ(x)` を適用します。 |
| `static VectorNode<T> Gelu<T>(VectorNode<T> x, bool approximate)` | Applies the GELU activation function elementwise, optionally using the `tanh` approximation. / 各要素に GELU 活性化関数を適用します（オプションで `tanh` 近似式を使用できます）。 |
| `static MatrixNode<T> Gelu<T>(MatrixNode<T> x, bool approximate)` | Applies the GELU activation function elementwise, optionally using the `tanh` approximation. / 各要素に GELU 活性化関数を適用します（オプションで `tanh` 近似式を使用できます）。 |
| `static VectorNode<T> Hadamard<T>(VectorNode<T> x, VectorNode<T> y)` | Computes the elementwise (Hadamard) product `x ∘ y`. / 要素ごとの積（アダマール積）`x ∘ y` を計算します。 |
| `static MatrixNode<T> Hadamard<T>(MatrixNode<T> x, MatrixNode<T> y)` | Computes the elementwise (Hadamard) product `x ∘ y`. / 要素ごとの積（アダマール積）`x ∘ y` を計算します。 |
| `static TensorNode<T> Hadamard<T>(TensorNode<T> x, TensorNode<T> y)` | Records the elementwise (Hadamard) product `x ∘ y`. / 要素ごとの積（アダマール積）`x ∘ y` を記録します。 |
| `static ScalarNode Hypot(ScalarNode x, ScalarNode y)` | Computes `√(x² + y²)` and records its partial derivatives. / `√(x² + y²)` を計算し、偏微分を記録します。 |
| `static VectorNode<T> Hypot<T>(VectorNode<T> x, VectorNode<T> y)` | Computes `√(x² + y²)` elementwise for two vectors. / 2 つのベクトルの要素ごとに `√(x² + y²)` を計算します。 |
| `static MatrixNode<T> Hypot<T>(MatrixNode<T> x, MatrixNode<T> y)` | Computes `√(x² + y²)` elementwise for two matrices. / 2 つの行列の要素ごとに `√(x² + y²)` を計算します。 |
| `static VectorNode<T> Hypot<T>(VectorNode<T> x, ScalarNode y)` | Computes `√(x[i]² + y²)` for each element of a vector. / ベクトルの要素ごとに `√(x[i]² + y²)` を計算します。 |
| `static MatrixNode<T> Hypot<T>(MatrixNode<T> x, ScalarNode y)` | Computes `√(x[i,j]² + y²)` for each element of a matrix. / 行列の要素ごとに `√(x[i,j]² + y²)` を計算します。 |
| `static VectorNode<T> Hypot<T>(ScalarNode x, VectorNode<T> y)` | Computes `√(x² + y[i]²)` for each element of a vector. / ベクトルの要素ごとに `√(x² + y[i]²)` を計算します。 |
| `static MatrixNode<T> Hypot<T>(ScalarNode x, MatrixNode<T> y)` | Computes `√(x² + y[i,j]²)` for each element of a matrix. / 行列の要素ごとに `√(x² + y[i,j]²)` を計算します。 |
| `static VectorNode<T> LeakyRelu<T>(VectorNode<T> x, T slope)` | Applies the Leaky ReLU activation function (`x` for `x > 0`, otherwise `slope·x`) elementwise. / 各要素に Leaky ReLU 活性化関数（`x > 0` で `x`、それ以外で `slope·x`）を適用します。 |
| `static MatrixNode<T> LeakyRelu<T>(MatrixNode<T> x, T slope)` | Applies the Leaky ReLU activation function (`x` for `x > 0`, otherwise `slope·x`) elementwise. / 各要素に Leaky ReLU 活性化関数（`x > 0` で `x`、それ以外で `slope·x`）を適用します。 |
| `static VectorNode<T> Log<T>(VectorNode<T> x)` | Computes the natural logarithm `ln x` elementwise. / 各要素の自然対数 `ln x` を計算します。 |
| `static MatrixNode<T> Log<T>(MatrixNode<T> x)` | Computes the natural logarithm `ln x` elementwise. / 各要素の自然対数 `ln x` を計算します。 |
| `static ScalarNode Log(ScalarNode x)` | Computes the natural logarithm `ln x`. / 自然対数 `ln x` を計算します。 |
| `static VectorNode<T> Log1mExp<T>(VectorNode<T> x)` | Computes `ln(1 - eˣ)` elementwise on the non-positive domain. / 非正の定義域で各要素の `ln(1 - eˣ)` を計算します。 |
| `static MatrixNode<T> Log1mExp<T>(MatrixNode<T> x)` | Computes `ln(1 - eˣ)` elementwise on the non-positive domain. / 非正の定義域で各要素の `ln(1 - eˣ)` を計算します。 |
| `static ScalarNode Log1mExp(ScalarNode x)` | Computes `ln(1 - eˣ)` on the non-positive domain. / 非正の定義域で `ln(1 - eˣ)` を計算します。 |
| `static VectorNode<T> Log1p<T>(VectorNode<T> x)` | Computes `ln(1 + x)` elementwise, preserving accuracy near zero. / 0 の近傍でも精度を保って各要素の `ln(1 + x)` を計算します。 |
| `static MatrixNode<T> Log1p<T>(MatrixNode<T> x)` | Computes `ln(1 + x)` elementwise, preserving accuracy near zero. / 0 の近傍でも精度を保って各要素の `ln(1 + x)` を計算します。 |
| `static ScalarNode Log1p(ScalarNode x)` | Computes `ln(1 + x)` accurately near zero. / 0 の近傍でも精度を保って `ln(1 + x)` を計算します。 |
| `static VectorNode<T> LogAddExp<T>(VectorNode<T> x, VectorNode<T> y)` | Computes `ln(eˣ + eʸ)` elementwise. / 要素ごとに `ln(eˣ + eʸ)` を計算します。 |
| `static MatrixNode<T> LogAddExp<T>(MatrixNode<T> x, MatrixNode<T> y)` | Computes `ln(eˣ + eʸ)` elementwise. / 要素ごとに `ln(eˣ + eʸ)` を計算します。 |
| `static VectorNode<T> LogAddExp<T>(VectorNode<T> x, ScalarNode y)` | Computes `ln(eˣ + eˢ)` elementwise with a scalar. / ベクトルの各要素とスカラーの `ln(eˣ + eˢ)` を計算します。 |
| `static MatrixNode<T> LogAddExp<T>(MatrixNode<T> x, ScalarNode y)` | Computes `ln(eˣ + eˢ)` elementwise with a scalar. / 行列の各要素とスカラーの `ln(eˣ + eˢ)` を計算します。 |
| `static ScalarNode LogAddExp(ScalarNode x, ScalarNode y)` | Computes `ln(eˣ + eʸ)` stably. / 指数の和の対数 `ln(eˣ + eʸ)` を安定に計算します。 |
| `static VectorNode<T> LogLogistic<T>(VectorNode<T> x)` | Computes the natural logarithm of the logistic sigmoid function, `ln σ(x)`, elementwise. / 各要素のロジスティック関数の自然対数 `ln σ(x)` を計算します。 |
| `static MatrixNode<T> LogLogistic<T>(MatrixNode<T> x)` | Computes the natural logarithm of the logistic sigmoid function, `ln σ(x)`, elementwise. / 各要素のロジスティック関数の自然対数 `ln σ(x)` を計算します。 |
| `static ScalarNode LogLogistic(ScalarNode x)` | Computes the natural logarithm of the logistic sigmoid function, `ln σ(x) = -ln(1 + e⁻ˣ)`. / ロジスティック関数の自然対数 `ln σ(x) = -ln(1 + e⁻ˣ)` を計算します。 |
| `static VectorNode<T> LogSoftmax<T>(VectorNode<T> x)` | Computes the log-softmax transformation `x - ln Σ exp(x[k])` over the vector. / ベクトル全体の対数ソフトマックス変換 `x - ln Σ exp(x[k])` を計算します。 |
| `static VectorNode<T> LogSubExp<T>(VectorNode<T> x, VectorNode<T> y)` | Computes `ln(eˣ - eʸ)` elementwise. / 要素ごとに `ln(eˣ - eʸ)` を計算します。 |
| `static MatrixNode<T> LogSubExp<T>(MatrixNode<T> x, MatrixNode<T> y)` | Computes `ln(eˣ - eʸ)` elementwise. / 要素ごとに `ln(eˣ - eʸ)` を計算します。 |
| `static VectorNode<T> LogSubExp<T>(VectorNode<T> x, ScalarNode y)` | Computes `ln(eˣ - eˢ)` elementwise with a scalar. / ベクトルの各要素とスカラーの `ln(eˣ - eˢ)` を計算します。 |
| `static MatrixNode<T> LogSubExp<T>(MatrixNode<T> x, ScalarNode y)` | Computes `ln(eˣ - eˢ)` elementwise with a scalar. / 行列の各要素とスカラーの `ln(eˣ - eˢ)` を計算します。 |
| `static ScalarNode LogSubExp(ScalarNode x, ScalarNode y)` | Computes `ln(eˣ - eʸ)` stably for `x ≥ y`. / `x ≥ y` の範囲で指数の差の対数 `ln(eˣ - eʸ)` を安定に計算します。 |
| `static ScalarNode LogSumExp<T>(VectorNode<T> x)` | Computes the log-sum-exp `ln Σ exp(x[i])`. / 指数の総和の対数 `ln Σ exp(x[i])` を計算します。 |
| `static ScalarNode LogSumExp(ReadOnlySpan<ScalarNode> x)` | Computes the log-sum-exp `ln Σ eˣⁱ` over a span of scalar nodes. / スカラーノード列の指数の総和の対数 `ln Σ eˣⁱ` を計算します。 |
| `static VectorNode<T> Logistic<T>(VectorNode<T> x)` | Computes the logistic sigmoid function `σ(x) = 1/(1 + e⁻ˣ)` elementwise. / 各要素のロジスティック関数 `σ(x) = 1/(1 + e⁻ˣ)` を計算します。 |
| `static MatrixNode<T> Logistic<T>(MatrixNode<T> x)` | Computes the logistic sigmoid function `σ(x) = 1/(1 + e⁻ˣ)` elementwise. / 各要素のロジスティック関数 `σ(x) = 1/(1 + e⁻ˣ)` を計算します。 |
| `static ScalarNode Logistic(ScalarNode x)` | Computes the logistic sigmoid function `σ(x) = 1/(1 + e⁻ˣ)`. / ロジスティック関数 `σ(x) = 1/(1 + e⁻ˣ)` を計算します。 |
| `static VectorNode<T> Logistic<T>(VectorNode<T> x, bool approximate)` | Computes the logistic sigmoid function `σ(x) = 1/(1 + e⁻ˣ)` elementwise, optionally using an approximate `float` kernel. / 各要素のロジスティック関数 `σ(x) = 1/(1 + e⁻ˣ)` を計算します（`float` では近似カーネルを選択できます）。 |
| `static MatrixNode<T> Logistic<T>(MatrixNode<T> x, bool approximate)` | Computes the logistic sigmoid function `σ(x) = 1/(1 + e⁻ˣ)` elementwise, optionally using an approximate `float` kernel. / 各要素のロジスティック関数 `σ(x) = 1/(1 + e⁻ˣ)` を計算します（`float` では近似カーネルを選択できます）。 |
| `static ScalarNode LogisticCrossEntropy<T>(VectorNode<T> logits, VectorNode<T> targets)` | Computes the summed logistic (binary) cross-entropy loss `Σᵢ [yᵢ·softplus(-ηᵢ) + (1 - yᵢ)·softplus(ηᵢ)]`. / ロジスティック交差エントロピーの総和 `Σᵢ [yᵢ·softplus(-ηᵢ) + (1 - yᵢ)·softplus(ηᵢ)]` を計算します。 |
| `static ScalarNode LogisticCrossEntropy<T>(MatrixNode<T> logits, MatrixNode<T> targets)` | Computes the summed logistic (binary) cross-entropy loss `Σᵢⱼ [Yᵢⱼ·softplus(-Hᵢⱼ) + (1 - Yᵢⱼ)·softplus(Hᵢⱼ)]` over a matrix of independent binary logits. / 独立な 2 値ロジット行列に対するロジスティック交差エントロピーの総和 `Σᵢⱼ [Yᵢⱼ·softplus(-Hᵢⱼ) + (1 - Yᵢⱼ)·softplus(Hᵢⱼ)]` を計算します。 |
| `static VectorNode<T> Logit<T>(VectorNode<T> x)` | Computes the logit function `ln(p/(1 - p))` elementwise. / 各要素のロジット関数 `ln(p/(1 - p))` を計算します。 |
| `static MatrixNode<T> Logit<T>(MatrixNode<T> x)` | Computes the logit function `ln(p/(1 - p))` elementwise. / 各要素のロジット関数 `ln(p/(1 - p))` を計算します。 |
| `static ScalarNode Logit(ScalarNode p)` | Computes the logit function `ln(p/(1 - p))`. / ロジット関数 `ln(p/(1 - p))` を計算します。 |
| `static VectorNode<T> Max<T>(VectorNode<T> x, VectorNode<T> y)` | Computes the elementwise maximum `max(x, y)`. / 要素ごとの最大値 `max(x, y)` を計算します。 |
| `static MatrixNode<T> Max<T>(MatrixNode<T> x, MatrixNode<T> y)` | Computes the elementwise maximum `max(x, y)`. / 要素ごとの最大値 `max(x, y)` を計算します。 |
| `static VectorNode<T> Max<T>(VectorNode<T> x, ScalarNode y)` | Computes the elementwise maximum with a scalar, `max(x, s)`. / ベクトルの各要素とスカラーの最大値 `max(x, s)` を計算します。 |
| `static MatrixNode<T> Max<T>(MatrixNode<T> x, ScalarNode y)` | Computes the elementwise maximum with a scalar, `max(x, s)`. / 行列の各要素とスカラーの最大値 `max(x, s)` を計算します。 |
| `static ScalarNode Max(ScalarNode left, ScalarNode right)` | Returns the larger of two scalar nodes, `max(left, right)`. / 2 つのスカラーノードの最大値 `max(left, right)` を返します。 |
| `static ScalarNode Mean<T>(VectorNode<T> x)` | Computes the arithmetic mean `Σ x[i] / n`. / 算術平均 `Σ x[i] / n` を計算します。 |
| `static ScalarNode Mean<T>(MatrixNode<T> x)` | Computes the arithmetic mean of all elements of a matrix node. / 行列ノードの全要素の算術平均を計算します。 |
| `static VectorNode<T> Min<T>(VectorNode<T> x, VectorNode<T> y)` | Computes the elementwise minimum `min(x, y)`. / 要素ごとの最小値 `min(x, y)` を計算します。 |
| `static MatrixNode<T> Min<T>(MatrixNode<T> x, MatrixNode<T> y)` | Computes the elementwise minimum `min(x, y)`. / 要素ごとの最小値 `min(x, y)` を計算します。 |
| `static VectorNode<T> Min<T>(VectorNode<T> x, ScalarNode y)` | Computes the elementwise minimum with a scalar, `min(x, s)`. / ベクトルの各要素とスカラーの最小値 `min(x, s)` を計算します。 |
| `static MatrixNode<T> Min<T>(MatrixNode<T> x, ScalarNode y)` | Computes the elementwise minimum with a scalar, `min(x, s)`. / 行列の各要素とスカラーの最小値 `min(x, s)` を計算します。 |
| `static ScalarNode Min(ScalarNode left, ScalarNode right)` | Returns the smaller of two scalar nodes, `min(left, right)`. / 2 つのスカラーノードの最小値 `min(left, right)` を返します。 |
| `static MatrixNode<T> Multiply<T>(MatrixNode<T> a, MatrixNode<T> b)` | Computes the matrix product `AB`. / 行列積 `AB` を計算します。 |
| `static VectorNode<T> Multiply<T>(MatrixNode<T> a, VectorNode<T> x)` | Computes the matrix-vector product `Ax`. / 行列ベクトル積 `Ax` を計算します。 |
| `static VectorNode<T> Multiply<T>(VectorNode<T> x, ScalarNode scalar)` | Multiplies each element of a vector by a scalar, `s·x`. / ベクトルの各要素をスカラー倍した `s·x` を計算します。 |
| `static MatrixNode<T> Multiply<T>(MatrixNode<T> x, ScalarNode scalar)` | Multiplies each element of a matrix by a scalar, `s·x`. / 行列の各要素をスカラー倍した `s·x` を計算します。 |
| `static TensorNode<T> Multiply<T>(TensorNode<T> a, TensorNode<T> b)` | Records the batched product of the matrices at matching indices. / インデックスが一致する行列ごとの積を記録します。 |
| `static TensorNode<T> Multiply<T>(TensorNode<T> x, ScalarNode scalar)` | Records the product `s·x` of each element and a scalar. / 各要素とスカラーの積 `s·x` を記録します。 |
| `static VectorNode<T> Negate<T>(VectorNode<T> x)` | Negates each element, `-x`. / 各要素の符号を反転した `-x` を計算します。 |
| `static MatrixNode<T> Negate<T>(MatrixNode<T> x)` | Negates each element, `-x`. / 各要素の符号を反転した `-x` を計算します。 |
| `static TensorNode<T> Negate<T>(TensorNode<T> x)` | Records the elementwise negation `-x`. / 各要素の符号を反転した `-x` を記録します。 |
| `static ScalarNode Norm<T>(VectorNode<T> x)` | Computes the Euclidean (L2) norm `‖x‖₂`. / ユークリッドノルム `‖x‖₂` を計算します。 |
| `static ScalarNode Norm1<T>(VectorNode<T> x)` | Computes the L1 norm `Σ \|x[i]\|`. / 1 ノルム `Σ \|x[i]\|` を計算します。 |
| `static MatrixNode<T> Outer<T>(VectorNode<T> u, VectorNode<T> v)` | Computes the outer product `u vᵀ`. / 2 つのベクトルの外積（直積）`u vᵀ` を計算します。 |
| `static VectorNode<T> Pow<T>(VectorNode<T> x, VectorNode<T> y)` | Computes the elementwise power `x^y`. / 要素ごとの冪乗 `x^y` を計算します。 |
| `static MatrixNode<T> Pow<T>(MatrixNode<T> x, MatrixNode<T> y)` | Computes the elementwise power `x^y`. / 要素ごとの冪乗 `x^y` を計算します。 |
| `static VectorNode<T> Pow<T>(VectorNode<T> x, ScalarNode y)` | Raises each element of a vector to a scalar power, `x^s`. / ベクトルの各要素のスカラー冪 `x^s` を計算します。 |
| `static MatrixNode<T> Pow<T>(MatrixNode<T> x, ScalarNode y)` | Raises each element of a matrix to a scalar power, `x^s`. / 行列の各要素のスカラー冪 `x^s` を計算します。 |
| `static ScalarNode Pow(ScalarNode x, ScalarNode y)` | Computes the power `x^y`. / 冪乗 `x^y` を計算します。 |
| `static VectorNode<T> Reciprocal<T>(VectorNode<T> x)` | Computes the reciprocal `1/x` elementwise. / 各要素の逆数 `1/x` を計算します。 |
| `static MatrixNode<T> Reciprocal<T>(MatrixNode<T> x)` | Computes the reciprocal `1/x` elementwise. / 各要素の逆数 `1/x` を計算します。 |
| `static VectorNode<T> Relu<T>(VectorNode<T> x)` | Applies the ReLU activation function `max(x, 0)` elementwise. / 各要素に ReLU 活性化関数 `max(x, 0)` を適用します。 |
| `static MatrixNode<T> Relu<T>(MatrixNode<T> x)` | Applies the ReLU activation function `max(x, 0)` elementwise. / 各要素に ReLU 活性化関数 `max(x, 0)` を適用します。 |
| `static MatrixNode<T> RowLogSoftmax<T>(MatrixNode<T> x)` | Computes the log-softmax transformation along each row. / 各行に対して対数ソフトマックス変換を計算します。 |
| `static VectorNode<T> RowLogSumExp<T>(MatrixNode<T> x)` | Computes `ln Σ exp` for each row. / 各行の `ln Σ exp` を計算します。 |
| `static VectorNode<T> RowMeans<T>(MatrixNode<T> x)` | Computes the arithmetic mean of each row. / 各行の算術平均を計算します。 |
| `static VectorNode<T> RowNorms<T>(MatrixNode<T> x)` | Computes the Euclidean (L2) norm of each row. / 各行のユークリッドノルムを計算します。 |
| `static MatrixNode<T> RowSoftmax<T>(MatrixNode<T> x)` | Computes the softmax transformation along each row. / 各行に対してソフトマックス変換を計算します。 |
| `static VectorNode<T> RowStandardDeviations<T>(MatrixNode<T> x, int correction)` | Computes the standard deviation of each row. / 各行の標準偏差を計算します。 |
| `static VectorNode<T> RowSums<T>(MatrixNode<T> x)` | Computes the sum of each row. / 各行の総和を計算します。 |
| `static VectorNode<T> RowSumsOfSquares<T>(MatrixNode<T> x)` | Computes the sum of squares of each row. / 各行の 2 乗和を計算します。 |
| `static VectorNode<T> RowVariances<T>(MatrixNode<T> x, int correction)` | Computes the variance of each row. / 各行の分散を計算します。 |
| `static VectorNode<T> Selu<T>(VectorNode<T> x)` | Applies the SELU activation function `λ·ELU(x; α)` (`α ≈ 1.6733`, `λ ≈ 1.0507`) elementwise. / 各要素に SELU 活性化関数 `λ·ELU(x; α)`（`α ≈ 1.6733`、`λ ≈ 1.0507`）を適用します。 |
| `static MatrixNode<T> Selu<T>(MatrixNode<T> x)` | Applies the SELU activation function `λ·ELU(x; α)` (`α ≈ 1.6733`, `λ ≈ 1.0507`) elementwise. / 各要素に SELU 活性化関数 `λ·ELU(x; α)`（`α ≈ 1.6733`、`λ ≈ 1.0507`）を適用します。 |
| `static VectorNode<T> Silu<T>(VectorNode<T> x)` | Applies the SiLU (Swish) activation function `x·σ(x)` elementwise. / 各要素に SiLU（Swish）活性化関数 `x·σ(x)` を適用します。 |
| `static MatrixNode<T> Silu<T>(MatrixNode<T> x)` | Applies the SiLU (Swish) activation function `x·σ(x)` elementwise. / 各要素に SiLU（Swish）活性化関数 `x·σ(x)` を適用します。 |
| `static VectorNode<T> Silu<T>(VectorNode<T> x, bool approximate)` | Applies the SiLU (Swish) activation function `x·σ(x)` elementwise, optionally using an approximate `float` kernel. / 各要素に SiLU（Swish）活性化関数 `x·σ(x)` を適用します（`float` では近似カーネルを選択できます）。 |
| `static MatrixNode<T> Silu<T>(MatrixNode<T> x, bool approximate)` | Applies the SiLU (Swish) activation function `x·σ(x)` elementwise, optionally using an approximate `float` kernel. / 各要素に SiLU（Swish）活性化関数 `x·σ(x)` を適用します（`float` では近似カーネルを選択できます）。 |
| `static VectorNode<T> Sin<T>(VectorNode<T> x)` | Computes the sine `sin(x)` elementwise. / 各要素の正弦 `sin(x)` を計算します。 |
| `static MatrixNode<T> Sin<T>(MatrixNode<T> x)` | Computes the sine `sin(x)` elementwise. / 各要素の正弦 `sin(x)` を計算します。 |
| `static ScalarNode Sin(ScalarNode x)` | Computes the sine `sin(x)`. / 正弦 `sin(x)` を計算します。 |
| `static VectorNode<T> Softmax<T>(VectorNode<T> x)` | Computes the softmax transformation `exp(x[i]) / Σ exp(x[k])` over the vector. / ベクトル全体のソフトマックス変換 `exp(x[i]) / Σ exp(x[k])` を計算します。 |
| `static ScalarNode SoftmaxCrossEntropy<T>(MatrixNode<T> logits, ReadOnlySpan<int> labels)` | Computes the summed softmax cross-entropy loss `-Σₙ ln softmax(Z[:, n])[t[n]]` for integer class labels. / 整数クラスラベルに対するソフトマックス交差エントロピーの総和 `-Σₙ ln softmax(Z[:, n])[t[n]]` を計算します。 |
| `static ScalarNode SoftmaxCrossEntropy<T>(VectorNode<T> logits, int label)` | Computes the softmax cross-entropy loss `-ln softmax(z)[t]` for a single sample. / 単一標本のソフトマックス交差エントロピー `-ln softmax(z)[t]` を計算します。 |
| `static ScalarNode SoftmaxCrossEntropy<T>(MatrixNode<T> logits, MatrixNode<T> targets)` | Computes the summed softmax cross-entropy loss `-Σₙ Σₖ T[k, n]·ln softmax(Z[:, n])[k]` against target distributions. / 目標分布に対するソフトマックス交差エントロピーの総和 `-Σₙ Σₖ T[k, n]·ln softmax(Z[:, n])[k]` を計算します。 |
| `static ScalarNode SoftmaxCrossEntropy<T>(VectorNode<T> logits, VectorNode<T> targets)` | Computes the softmax cross-entropy loss `-Σₖ t[k]·ln softmax(z)[k]` for a single sample against a target distribution. / 単一標本における目標分布とのソフトマックス交差エントロピー `-Σₖ t[k]·ln softmax(z)[k]` を計算します。 |
| `static VectorNode<T> Softplus<T>(VectorNode<T> x)` | Computes the softplus function `ln(1 + eˣ)` elementwise. / 各要素の Softplus 関数 `ln(1 + eˣ)` を計算します。 |
| `static MatrixNode<T> Softplus<T>(MatrixNode<T> x)` | Computes the softplus function `ln(1 + eˣ)` elementwise. / 各要素の Softplus 関数 `ln(1 + eˣ)` を計算します。 |
| `static ScalarNode Softplus(ScalarNode x)` | Computes the softplus function `ln(1 + eˣ)`. / Softplus 関数 `ln(1 + eˣ)` を計算します。 |
| `static VectorNode<T> Softplus<T>(VectorNode<T> x, bool approximate)` | Computes the softplus function `ln(1 + eˣ)` elementwise, optionally using an approximate `float` kernel. / 各要素の Softplus 関数 `ln(1 + eˣ)` を計算します（`float` では近似カーネルを選択できます）。 |
| `static MatrixNode<T> Softplus<T>(MatrixNode<T> x, bool approximate)` | Computes the softplus function `ln(1 + eˣ)` elementwise, optionally using an approximate `float` kernel. / 各要素の Softplus 関数 `ln(1 + eˣ)` を計算します（`float` では近似カーネルを選択できます）。 |
| `static VectorNode<double> Solve(MatrixNode<double> a, VectorNode<double> b)` | Solves the linear system `Ax = b` using partially pivoted LU decomposition. / 部分ピボット付き LU 分解を用いて連立一次方程式 `Ax = b` を解きます。 |
| `static MatrixNode<double> Solve(MatrixNode<double> a, MatrixNode<double> b)` | Solves the linear system `AX = B` for multiple right-hand sides using partially pivoted LU decomposition. / 部分ピボット付き LU 分解を用いて複数右辺の連立一次方程式 `AX = B` を解きます。 |
| `static VectorNode<double> SolveLowerTriangular(MatrixNode<double> a, VectorNode<double> b)` | Solves the lower-triangular linear system `Lx = b`. / 下三角行列を係数とする連立一次方程式 `Lx = b` を解きます。 |
| `static MatrixNode<double> SolveLowerTriangular(MatrixNode<double> a, MatrixNode<double> b)` | Solves the lower-triangular linear system `LX = B` for multiple right-hand sides. / 下三角行列を係数とする複数右辺の連立一次方程式 `LX = B` を解きます。 |
| `static VectorNode<double> SolveUpperTriangular(MatrixNode<double> a, VectorNode<double> b)` | Solves the upper-triangular linear system `Ux = b`. / 上三角行列を係数とする連立一次方程式 `Ux = b` を解きます。 |
| `static MatrixNode<double> SolveUpperTriangular(MatrixNode<double> a, MatrixNode<double> b)` | Solves the upper-triangular linear system `UX = B` for multiple right-hand sides. / 上三角行列を係数とする複数右辺の連立一次方程式 `UX = B` を解きます。 |
| `static VectorNode<T> Sqrt<T>(VectorNode<T> x)` | Computes the square root `√x` elementwise. / 各要素の平方根 `√x` を計算します。 |
| `static MatrixNode<T> Sqrt<T>(MatrixNode<T> x)` | Computes the square root `√x` elementwise. / 各要素の平方根 `√x` を計算します。 |
| `static ScalarNode Sqrt(ScalarNode x)` | Computes the square root `√x`. / 平方根 `√x` を計算します。 |
| `static VectorNode<T> Square<T>(VectorNode<T> x)` | Computes the square `x²` elementwise. / 各要素の 2 乗 `x²` を計算します。 |
| `static MatrixNode<T> Square<T>(MatrixNode<T> x)` | Computes the square `x²` elementwise. / 各要素の 2 乗 `x²` を計算します。 |
| `static ScalarNode Square(ScalarNode x)` | Computes the square `x²`. / 2 乗 `x²` を計算します。 |
| `static ScalarNode StandardDeviation<T>(VectorNode<T> x, int correction)` | Computes the standard deviation `√(Σ(x[i] - mean)² / (n - correction))`. / 標準偏差 `√(Σ(x[i] - mean)² / (n - correction))` を計算します。 |
| `static VectorNode<T> Subtract<T>(VectorNode<T> x, VectorNode<T> y)` | Subtracts two vector nodes elementwise, `x - y`. / 2 つのベクトルノードの要素ごとの差 `x - y` を計算します。 |
| `static MatrixNode<T> Subtract<T>(MatrixNode<T> x, MatrixNode<T> y)` | Subtracts two matrix nodes elementwise, `x - y`. / 2 つの行列ノードの要素ごとの差 `x - y` を計算します。 |
| `static VectorNode<T> Subtract<T>(VectorNode<T> x, ScalarNode scalar)` | Subtracts a scalar from each element of a vector, `x - s`. / ベクトルの各要素からスカラーを減算した `x - s` を計算します。 |
| `static MatrixNode<T> Subtract<T>(MatrixNode<T> x, ScalarNode scalar)` | Subtracts a scalar from each element of a matrix, `x - s`. / 行列の各要素からスカラーを減算した `x - s` を計算します。 |
| `static TensorNode<T> Subtract<T>(TensorNode<T> x, TensorNode<T> y)` | Records the elementwise difference `x - y`. / 要素ごとの差 `x - y` を記録します。 |
| `static ScalarNode Sum<T>(VectorNode<T> x)` | Computes the sum of all elements, `Σ x[i]`. / 全要素の総和 `Σ x[i]` を計算します。 |
| `static ScalarNode Sum<T>(MatrixNode<T> x)` | Computes the sum of all elements of a matrix node. / 行列ノードの全要素の総和を計算します。 |
| `static MatrixNode<T> SumMatrices<T>(TensorNode<T> x)` | Records the sum over the matrix index axis of a tensor. / テンソルの行列インデックス軸に沿う総和を記録します。 |
| `static ScalarNode SumOfSquares<T>(VectorNode<T> x)` | Computes the sum of squares `Σ x[i]²`. / 2 乗和 `Σ x[i]²` を計算します。 |
| `static ScalarNode SumOfSquares<T>(MatrixNode<T> x)` | Computes the sum of squares of all elements of a matrix node. / 行列ノードの全要素の 2 乗和を計算します。 |
| `static VectorNode<T> Tan<T>(VectorNode<T> x)` | Computes the tangent `tan(x)` elementwise. / 各要素の正接 `tan(x)` を計算します。 |
| `static MatrixNode<T> Tan<T>(MatrixNode<T> x)` | Computes the tangent `tan(x)` elementwise. / 各要素の正接 `tan(x)` を計算します。 |
| `static ScalarNode Tan(ScalarNode x)` | Computes the tangent `tan(x)`. / 正接 `tan(x)` を計算します。 |
| `static VectorNode<T> Tanh<T>(VectorNode<T> x)` | Computes the hyperbolic tangent `tanh(x)` elementwise. / 各要素の双曲線正接 `tanh(x)` を計算します。 |
| `static MatrixNode<T> Tanh<T>(MatrixNode<T> x)` | Computes the hyperbolic tangent `tanh(x)` elementwise. / 各要素の双曲線正接 `tanh(x)` を計算します。 |
| `static ScalarNode Tanh(ScalarNode x)` | Computes the hyperbolic tangent `tanh(x)`. / 双曲線正接 `tanh(x)` を計算します。 |
| `static VectorNode<T> Tanh<T>(VectorNode<T> x, bool approximate)` | Computes the hyperbolic tangent `tanh(x)` elementwise, optionally using an approximate `float` kernel. / 各要素の双曲線正接 `tanh(x)` を計算します（`float` では近似カーネルを選択可能）。 |
| `static MatrixNode<T> Tanh<T>(MatrixNode<T> x, bool approximate)` | Computes the hyperbolic tangent `tanh(x)` elementwise, optionally using an approximate `float` kernel. / 各要素の双曲線正接 `tanh(x)` を計算します（`float` では近似カーネルを選択可能）。 |
| `static ScalarNode Trace<T>(MatrixNode<T> x)` | Computes the sum of the main diagonal of a matrix node. / 行列ノードの主対角成分の和を計算します。 |
| `static ScalarNode Variance<T>(VectorNode<T> x, int correction)` | Computes the variance `Σ(x[i] - mean)² / (n - correction)`. / 分散 `Σ(x[i] - mean)² / (n - correction)` を計算します。 |
| `static MatrixNode<T> Wedge<T>(VectorNode<T> u, VectorNode<T> v)` | Computes the differentiable wedge product `u vᵀ − v uᵀ`. / 微分可能なウェッジ積 `u vᵀ − v uᵀ` を計算します。 |

### `static class XMathSpecialExtensions`

Provides `Special` extension methods for differentiable scalar nodes. / `ScalarNode` に適用できる特殊関数を `Special` の拡張メソッドとして提供します。

- 呼び出し形式: `using Tuna.Differentiation;` のうえで `XMath.Special.<Method>(...)` として呼び出します（`using static` では解決されません）。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static ScalarNode Digamma(ScalarNode x)` | Computes the digamma function `ψ(x)`. / ディガンマ関数 `ψ(x)` を計算します。 |
| `static ScalarNode Erf(ScalarNode x)` | Computes the error function `erf(x)`. / 誤差関数 `erf(x)` を計算します。 |
| `static ScalarNode Erfc(ScalarNode x)` | Computes the complementary error function `erfc(x) = 1 - erf(x)`. / 相補誤差関数 `erfc(x) = 1 - erf(x)` を計算します。 |
| `static ScalarNode LogBeta(ScalarNode a, ScalarNode b)` | Computes the natural logarithm of the absolute value of the beta function, `ln \|B(a, b)\|`. / ベータ関数の絶対値の自然対数 `ln \|B(a, b)\|` を計算します。 |
| `static ScalarNode LogGamma(ScalarNode x)` | Computes the natural logarithm of the absolute value of the gamma function, `ln \|Γ(x)\|`. / ガンマ関数の絶対値の自然対数 `ln \|Γ(x)\|` を計算します。 |
| `static ScalarNode NormalCdf(ScalarNode x)` | Computes the standard normal cumulative distribution function `Φ(x)`. / 標準正規分布の累積分布関数 `Φ(x)` を計算します。 |
| `static ScalarNode NormalLogCdf(ScalarNode x)` | Computes the natural logarithm of the standard normal cumulative distribution function, `ln Φ(x)`. / 標準正規分布の累積分布関数の自然対数 `ln Φ(x)` を計算します。 |
| `static ScalarNode NormalLogPdf(ScalarNode x)` | Computes the standard normal log-density `ln φ(x)`. / 標準正規分布の対数確率密度 `ln φ(x)` を計算します。 |
| `static ScalarNode NormalLogSf(ScalarNode x)` | Computes the natural logarithm of the standard normal survival function, `ln Q(x)`. / 標準正規分布の生存関数の自然対数 `ln Q(x)` を計算します。 |
| `static ScalarNode NormalPdf(ScalarNode x)` | Computes the standard normal probability density function `φ(x) = e^(-x²/2)/√(2π)`. / 標準正規分布の確率密度関数 `φ(x) = e^(-x²/2)/√(2π)` を計算します。 |
| `static ScalarNode NormalSf(ScalarNode x)` | Computes the standard normal survival function `Q(x) = 1 - Φ(x)`. / 標準正規分布の生存関数 `Q(x) = 1 - Φ(x)` を計算します。 |

## Tuna.Integration

### `static class Cubature`

Provides adaptive numerical integration over multidimensional hyperrectangles. / 多次元の超直方体上の適応型数値積分を提供します。

**フィールド・定数**

| メンバー | 説明 |
| --- | --- |
| `const int MaxDimension` | The maximum supported number of dimensions. / サポートされる最大次元数。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static IntegrationResult Integrate(Func<ReadOnlyVectorSpan<double>, double> integrand, ReadOnlySpan<double> lower, ReadOnlySpan<double> upper, IntegrationOptions options = null)` | Computes the definite integral over the hyperrectangle `Π [lowerᵢ, upperᵢ]`. / 超直方体 `Π [lowerᵢ, upperᵢ]` 上の定積分を計算します。 |
| `static IntegrationResult Integrate<TIntegrand>(TIntegrand integrand, ReadOnlySpan<double> lower, ReadOnlySpan<double> upper, IntegrationOptions options = null)` | Computes the definite integral over the hyperrectangle `Π [lowerᵢ, upperᵢ]`. / 超直方体 `Π [lowerᵢ, upperᵢ]` 上の定積分を計算します。 |

### `interface IIntegrand`

Represents a one-dimensional integrand function. / 1変数の被積分関数を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(double x)` | Evaluates the integrand at the specified point. / 指定した点で被積分関数を評価します。 |

### `interface IMultivariateIntegrand`

Represents a multivariate integrand function. / 多変数の被積分関数を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the integrand at the specified point. / 指定した点で被積分関数を評価します。 |

### `class IntegrationOptions`

Specifies options for deterministic numerical integration (`Quadrature` and `Cubature`). / 決定的な数値積分（`Quadrature` および `Cubature`）の設定を表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `IntegrationOptions()` | Initializes a new instance with default integration options. / 既定の数値積分設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double AbsoluteTolerance { get; set; }` | Gets the absolute error tolerance. / 絶対許容誤差を取得します。 |
| `long MaxEvaluations { get; set; }` | Gets the maximum number of integrand evaluations. / 被積分関数の評価回数の上限を取得します。 |
| `double RelativeTolerance { get; set; }` | Gets the relative error tolerance. / 相対許容誤差を取得します。 |

### `readonly struct IntegrationResult`

Represents the result of deterministic numerical integration (`Quadrature` or `Cubature`). / 決定的な数値積分（`Quadrature` または `Cubature`）の結果を表します。

- 継承・実装: `IEquatable<IntegrationResult>`

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool Converged { get; }` | Gets a value indicating whether integration converged within the requested tolerance. / 積分が許容誤差内に収束したかどうかを取得します。 |
| `double ErrorEstimate { get; }` | Gets the estimated absolute error summed over all subregions; this is not a strict upper bound. / 絶対誤差の見積もり（全小区間の見積もりの和）を取得します。厳密な上界ではありません。 |
| `long Evaluations { get; }` | Gets the total number of integrand evaluations performed. / 被積分関数を評価した総回数を取得します。 |
| `IntegrationTermination Termination { get; }` | Gets the reason integration terminated. / 積分の終了理由を取得します。 |
| `double Value { get; }` | Gets the computed integral value. / 計算された積分値を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool Equals(IntegrationResult other)` | Determines whether this result is equal to another result by comparing all properties (treating `NaN` values as equal). / すべてのプロパティを比較して別の結果と等しいかどうかを判定します（`NaN` 同士も等しいと判定します）。 |
| `bool Equals(object obj)` | Determines whether this result is equal to the specified object. / 指定したオブジェクトと等しいかどうかを判定します。 |
| `int GetHashCode()` | Returns the hash code for this result. / 結果のハッシュコードを返します。 |
| `string ToString()` | Returns a string containing the integral value, error estimate, evaluation count, and termination reason. / 積分値、誤差の見積もり、評価回数、および終了理由を含む文字列を返します。 |

**演算子**

`bool operator ==(IntegrationResult left, IntegrationResult right)` / `bool operator !=(IntegrationResult left, IntegrationResult right)`

### `enum IntegrationTermination`

Specifies the reason why numerical integration terminated. / 数値積分の終了理由を表します。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `None` | Integration has not terminated yet. / まだ終了していません。 |
| `Tolerance` | The error estimate (or standard error for quasi-Monte Carlo integration) met the requested tolerance. / 誤差見積もり（準モンテカルロ積分では標準誤差）が許容誤差以下になりました。 |
| `MaxEvaluations` | The maximum number of integrand evaluations was reached. / 被積分関数の評価回数が上限に達しました。 |
| `RoundoffLimited` | Rounding error prevented the requested tolerance from being reached. / 丸め誤差により許容誤差に到達できませんでした。 |
| `IntervalTooSmall` | The interval or region with the largest error could no longer be subdivided. / 誤差の大きい区間または領域をこれ以上分割できませんでした。 |
| `NonFiniteValue` | The integrand returned a non-finite value or an intermediate sum became non-finite. / 被積分関数の戻り値または積分の途中結果が有限値でなくなりました。 |

### `static class Quadrature`

Provides one-dimensional adaptive numerical integration and trapezoidal rules for sampled data. / 1変数の適応型数値積分および標本値に対する台形則を提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static Vector<double> CumulativeTrapezoid(ReadOnlyVectorSpan<double> y, double spacing = 1)` | Computes the cumulative trapezoidal integral of uniformly spaced samples and returns a new vector. / 等間隔の標本値に対する台形則の累積積分を計算し、新しいベクトルとして返します。 |
| `static Vector<double> CumulativeTrapezoid(ReadOnlyVectorSpan<double> y, ReadOnlyVectorSpan<double> x)` | Computes the cumulative trapezoidal integral of samples at arbitrary coordinates and returns a new vector. / 指定した座標の標本値に対する台形則の累積積分を計算し、新しいベクトルとして返します。 |
| `static VectorSpan<double> CumulativeTrapezoid(ReadOnlyVectorSpan<double> y, double spacing, VectorSpan<double> destination)` | Computes the cumulative trapezoidal integral of uniformly spaced samples into `destination`. / 等間隔の標本値に対する台形則の累積積分を計算し、`destination` に格納します。 |
| `static VectorSpan<double> CumulativeTrapezoid(ReadOnlyVectorSpan<double> y, ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Computes the cumulative trapezoidal integral of samples at arbitrary coordinates into `destination`. / 指定した座標の標本値に対する台形則の累積積分を計算し、`destination` に格納します。 |
| `static IntegrationResult Integrate(Func<double, double> integrand, double a, double b, IntegrationOptions options = null)` | Computes the definite integral `∫ₐᵇ f(x) dx`. / 定積分 `∫ₐᵇ f(x) dx` を計算します。 |
| `static IntegrationResult Integrate<TIntegrand>(TIntegrand integrand, double a, double b, IntegrationOptions options = null)` | Computes the definite integral `∫ₐᵇ f(x) dx`. / 定積分 `∫ₐᵇ f(x) dx` を計算します。 |
| `static IntegrationResult Integrate(Func<double, double> integrand, double a, double b, ReadOnlySpan<double> breakpoints, IntegrationOptions options = null)` | Computes the definite integral `∫ₐᵇ f(x) dx` with interior breakpoints. / 区切り点を指定して定積分 `∫ₐᵇ f(x) dx` を計算します。 |
| `static IntegrationResult Integrate<TIntegrand>(TIntegrand integrand, double a, double b, ReadOnlySpan<double> breakpoints, IntegrationOptions options = null)` | Computes the definite integral `∫ₐᵇ f(x) dx` with interior breakpoints. / 区切り点を指定して定積分 `∫ₐᵇ f(x) dx` を計算します。 |
| `static double Trapezoid(ReadOnlyVectorSpan<double> y, double spacing = 1)` | Integrates uniformly spaced samples using the composite trapezoidal rule `h * (y₀/2 + y₁ + ... + y_(n-2) + y_(n-1)/2)`. / 等間隔の標本値に対して合成台形則 `h * (y₀/2 + y₁ + ... + y_(n-2) + y_(n-1)/2)` で積分を計算します。 |
| `static double Trapezoid(ReadOnlyVectorSpan<double> y, ReadOnlyVectorSpan<double> x)` | Integrates samples at arbitrary coordinates using the composite trapezoidal rule `Σ (x_(i+1) - x_i)(y_i + y_(i+1))/2`. / 指定した座標の標本値に対して合成台形則 `Σ (x_(i+1) - x_i)(y_i + y_(i+1))/2` で積分を計算します。 |

### `static class QuasiMonteCarlo`

Provides randomized quasi-Monte Carlo integration over the unit hypercube `(0, 1)^d`. / 単位超立方体 `(0, 1)^d` 上の乱択化準モンテカルロ積分を提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static QuasiMonteCarloResult Integrate(Func<ReadOnlyVectorSpan<double>, double> integrand, int dimension, IRandomSource random, QuasiMonteCarloOptions options = null)` | Estimates the integral `∫_(0,1)^d f(u) du` over the unit hypercube. / 単位超立方体上の積分 `∫_(0,1)^d f(u) du` を推定します。 |
| `static QuasiMonteCarloResult Integrate<TIntegrand>(TIntegrand integrand, int dimension, IRandomSource random, QuasiMonteCarloOptions options = null)` | Estimates the integral `∫_(0,1)^d f(u) du` over the unit hypercube. / 単位超立方体上の積分 `∫_(0,1)^d f(u) du` を推定します。 |

### `class QuasiMonteCarloOptions`

Specifies options for randomized quasi-Monte Carlo integration (`QuasiMonteCarlo`). / 乱択化準モンテカルロ積分（`QuasiMonteCarlo`）の設定を表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `QuasiMonteCarloOptions()` | Initializes a new instance with default randomized quasi-Monte Carlo integration options. / 既定の乱択化準モンテカルロ積分設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double AbsoluteTolerance { get; set; }` | Gets the absolute tolerance for the standard error. / 標準誤差の絶対許容誤差を取得します。 |
| `int InitialPoints { get; set; }` | Gets the initial number of points evaluated per replicate. / 各複製で最初に評価する点数を取得します。 |
| `long MaxEvaluations { get; set; }` | Gets the maximum total number of integrand evaluations. / 被積分関数の総評価回数の上限を取得します。 |
| `double RelativeTolerance { get; set; }` | Gets the relative tolerance for the standard error. / 標準誤差の相対許容誤差を取得します。 |
| `int Replicates { get; set; }` | Gets the number of independently randomized Sobol' sequences. / 独立に乱択化する Sobol' 列の複製数を取得します。 |

### `readonly struct QuasiMonteCarloResult`

Represents the result of randomized quasi-Monte Carlo integration. / 乱択化準モンテカルロ積分の結果を表します。

- 継承・実装: `IEquatable<QuasiMonteCarloResult>`

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool Converged { get; }` | Gets a value indicating whether integration converged within the requested tolerance. / 積分が許容誤差内に収束したかどうかを取得します。 |
| `long Evaluations { get; }` | Gets the total number of integrand evaluations performed, typically `Replicates * PointsPerReplicate`. / 被積分関数を評価した総回数（通常は `Replicates * PointsPerReplicate`）を取得します。 |
| `long PointsPerReplicate { get; }` | Gets the number of points used per replicate (or the target stage count when `Termination` is `NonFiniteValue`). / 各複製で使用した点数（`Termination` が `NonFiniteValue` の場合は評価していた段階の点数）を取得します。 |
| `int Replicates { get; }` | Gets the number of independent replicates. / 独立な複製数を取得します。 |
| `double StandardError { get; }` | Gets the standard error of the estimate (sample standard deviation across replicates divided by the square root of `Replicates`). / 推定値の標準誤差（複製間の標本標準偏差を `Replicates` の平方根で割った値）を取得します。 |
| `IntegrationTermination Termination { get; }` | Gets the reason integration terminated (`Tolerance`, `MaxEvaluations`, or `NonFiniteValue`; `None` for a default-initialized instance). / 終了理由（`Tolerance`、`MaxEvaluations`、または `NonFiniteValue`。既定値で初期化したインスタンスでは `None`）を取得します。 |
| `double Value { get; }` | Gets the estimated integral value (mean of replicate estimates). / 積分の推定値（各複製の推定値の平均）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool Equals(QuasiMonteCarloResult other)` | Determines whether this result is equal to another result by comparing all properties (treating `NaN` values as equal). / すべてのプロパティを比較して別の結果と等しいかどうかを判定します（`NaN` 同士も等しいと判定します）。 |
| `bool Equals(object obj)` | Determines whether this result is equal to the specified object. / 指定したオブジェクトと等しいかどうかを判定します。 |
| `int GetHashCode()` | Returns the hash code for this result. / 結果のハッシュコードを返します。 |
| `string ToString()` | Returns a string containing the estimate, standard error, sample counts, and termination reason. / 推定値、標準誤差、評価点数、および終了理由を含む文字列を返します。 |

**演算子**

`bool operator ==(QuasiMonteCarloResult left, QuasiMonteCarloResult right)` / `bool operator !=(QuasiMonteCarloResult left, QuasiMonteCarloResult right)`

## Tuna.LinearAlgebra

### `class BatchCholeskyDecomposition`

Represents the batched Cholesky decomposition, `A[k] = L[k]L[k]ᵀ`, of a batch of symmetric positive definite matrices of the same order. / 同じ次数の対称正定値行列のバッチに対するコレスキー分解 `A[k] = L[k]L[k]ᵀ` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int BatchCount { get; }` | Gets the number of matrices in the batch. / バッチ内の行列の個数を取得します。 |
| `int FailureCount { get; }` | Gets the number of matrices in the batch that failed factorization because they were not positive definite. / 正定値でなく分解に失敗した行列の個数を取得します。 |
| `Tensor<double> L { get; }` | Gets the batch of lower triangular factors `L[k]` with positive diagonal entries. / 対角成分が正の下三角因子 `L[k]` のバッチを取得します。 |
| `int Order { get; }` | Gets the order `n` of each matrix in the batch. / バッチ内の各行列の次数 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static BatchCholeskyDecomposition Compute(ReadOnlyTensorSpan<double> a)` | Computes the batched Cholesky decomposition of the specified symmetric positive definite matrices. / 指定した対称正定値行列のバッチに対してコレスキー分解を計算します。 |
| `static BatchCholeskyDecomposition Compute(ReadOnlyTensorSpan<double> a, Tensor<double> destination)` | Computes the batched Cholesky decomposition and stores the factor tensor `L` in `destination`. / バッチコレスキー分解を計算し、因子テンソル `L` を `destination` に格納します。 |
| `Vector<double> EstimateReciprocalConditionNumbers()` | Estimates the reciprocal 1-norm condition number, `1 / (‖A[k]‖₁‖A[k]⁻¹‖₁)`, for each matrix in the batch. / バッチ内の各行列の 1-ノルム条件数の逆数 `1 / (‖A[k]‖₁‖A[k]⁻¹‖₁)` を推定します。 |
| `VectorSpan<double> EstimateReciprocalConditionNumbers(VectorSpan<double> destination)` | Estimates the reciprocal 1-norm condition number for each matrix in the batch and writes the results to `destination`. / バッチ内の各行列の 1-ノルム条件数の逆数を推定し、`destination` に書き込みます。 |
| `Tensor<double> Inverse()` | Computes the inverse `A[k]⁻¹` for each matrix in the batch. / バッチ内の各行列の逆行列 `A[k]⁻¹` を計算します。 |
| `TensorSpan<double> Inverse(TensorSpan<double> destination)` | Computes the inverse `A[k]⁻¹` for each matrix in the batch and writes the results to `destination`. / バッチ内の各行列の逆行列 `A[k]⁻¹` を計算し、`destination` に書き込みます。 |
| `Vector<double> InverseQuadraticForm(ReadOnlyMatrixSpan<double> x)` | Computes the inverse quadratic form `x[k]ᵀA[k]⁻¹x[k]` for each matrix in the batch with a single vector per matrix. / バッチ内の各行列について、行列ごとに 1 本のベクトルの二次形式 `x[k]ᵀA[k]⁻¹x[k]` を計算します。 |
| `Matrix<double> InverseQuadraticForm(ReadOnlyTensorSpan<double> x)` | Computes the inverse quadratic forms `x[k]ⱼᵀA[k]⁻¹x[k]ⱼ` for each column `j` of each slice `k`. / 各スライス `k` の各列 `j` について二次形式 `x[k]ⱼᵀA[k]⁻¹x[k]ⱼ` を計算します。 |
| `VectorSpan<double> InverseQuadraticForm(ReadOnlyMatrixSpan<double> x, VectorSpan<double> destination)` | Computes the inverse quadratic form `x[k]ᵀA[k]⁻¹x[k]` for each matrix in the batch and writes the results to `destination`. / バッチ内の各行列について二次形式 `x[k]ᵀA[k]⁻¹x[k]` を計算し、`destination` に書き込みます。 |
| `MatrixSpan<double> InverseQuadraticForm(ReadOnlyTensorSpan<double> x, MatrixSpan<double> destination)` | Computes the inverse quadratic forms `x[k]ⱼᵀA[k]⁻¹x[k]ⱼ` for each column `j` of each slice `k` and writes the results to `destination`. / 各スライス `k` の各列 `j` について二次形式 `x[k]ⱼᵀA[k]⁻¹x[k]ⱼ` を計算し、`destination` に書き込みます。 |
| `bool IsPositiveDefinite(int index)` | Determines whether the matrix at the specified index was numerically positive definite and successfully factored. / 指定したインデックスの行列が数値的に正定値であり、分解に成功したかどうかを返します。 |
| `Vector<double> LogDeterminants()` | Computes the natural logarithm of the determinant, `ln det A[k] = 2 Σ ln lᵢᵢ`, for each matrix in the batch. / バッチ内の各行列の行列式の自然対数 `ln det A[k] = 2 Σ ln lᵢᵢ` を計算します。 |
| `VectorSpan<double> LogDeterminants(VectorSpan<double> destination)` | Computes the natural logarithm of the determinant for each matrix in the batch and writes the results to `destination`. / バッチ内の各行列の行列式の自然対数を計算し、`destination` に書き込みます。 |
| `Matrix<double> Solve(ReadOnlyMatrixSpan<double> b)` | Solves the linear systems `A[k]x[k] = b[k]` for each matrix in the batch with a single right-hand side vector per matrix. / バッチ内の各行列について、単一右辺の連立一次方程式 `A[k]x[k] = b[k]` を解きます。 |
| `Tensor<double> Solve(ReadOnlyTensorSpan<double> b)` | Solves the linear systems `A[k]X[k] = B[k]` for each matrix in the batch with multiple right-hand sides. / バッチ内の各行列について、複数右辺の連立一次方程式 `A[k]X[k] = B[k]` を解きます。 |
| `MatrixSpan<double> Solve(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination)` | Solves the linear systems `A[k]x[k] = b[k]` for each matrix in the batch and writes the solutions to `destination`. / バッチ内の各行列について `A[k]x[k] = b[k]` を解き、解を `destination` に書き込みます。 |
| `TensorSpan<double> Solve(ReadOnlyTensorSpan<double> b, TensorSpan<double> destination)` | Solves the linear systems `A[k]X[k] = B[k]` for each matrix in the batch and writes the solutions to `destination`. / バッチ内の各行列について複数右辺の連立一次方程式 `A[k]X[k] = B[k]` を解き、解を `destination` に書き込みます。 |
| `static bool TryCompute(ReadOnlyTensorSpan<double> a, out BatchCholeskyDecomposition result)` | Attempts to compute the batched Cholesky decomposition of the specified symmetric matrices. / 指定した対称行列のバッチに対してコレスキー分解を試みます。 |
| `static bool TryCompute(ReadOnlyTensorSpan<double> a, Tensor<double> destination, out BatchCholeskyDecomposition result)` | Attempts to compute the batched Cholesky decomposition and stores the factor tensor `L` in `destination`. / バッチコレスキー分解を試み、因子テンソル `L` を `destination` に格納します。 |

### `static class Blas`

Provides Basic Linear Algebra Subprograms (BLAS) Level 1, 2, and 3 routines operating directly on `ReadOnlySpan` and `Span` buffers. / `ReadOnlySpan` および `Span` に対して直接動作する BLAS（Level 1 / 2 / 3）基本線形代数ルーチンを提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static void Axpy(double alpha, ReadOnlySpan<double> x, Span<double> y)  (+1 overloads)` | Computes `y ← α·x + y` in place (BLAS `daxpy`). / スカラー倍加算 `y ← α·x + y` をインプレースで計算します（BLAS `daxpy`）。 |
| `static void Axpy(Complex alpha, ReadOnlySpan<Complex> x, Span<Complex> y)` | Computes `y ← α·x + y` in place (BLAS `zaxpy`). / スカラー倍加算 `y ← α·x + y` をインプレースで計算します（BLAS `zaxpy`）。 |
| `static void Copy(ReadOnlySpan<double> x, Span<double> y)  (+1 overloads)` | Copies elements from `x` to `y`: `y ← x` (BLAS `dcopy`). / `x` の要素を `y` へコピーします（`y ← x`、BLAS `dcopy`）。 |
| `static void Copy(ReadOnlySpan<Complex> x, Span<Complex> y)` | Copies elements from `x` to `y`: `y ← x` (BLAS `zcopy`). / `x` の要素を `y` へコピーします（`y ← x`、BLAS `zcopy`）。 |
| `static double Dot(ReadOnlySpan<double> x, ReadOnlySpan<double> y)  (+1 overloads)` | Computes the dot product `Σ x[i]·y[i]` (BLAS `ddot`). / 内積 `Σ x[i]·y[i]` を計算します（BLAS `ddot`）。 |
| `static Complex Dot(ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y)` | Computes the unconjugated complex dot product `Σ x[i]·y[i]` (BLAS `zdotu`). / 共役を取らない複素内積 `Σ x[i]·y[i]` を計算します（BLAS `zdotu`）。 |
| `static Complex DotConjugate(ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y)` | Computes the conjugate complex dot product `Σ conj(x[i])·y[i]` (BLAS `zdotc`). / 共役内積 `Σ conj(x[i])·y[i]` を計算します（BLAS `zdotc`）。 |
| `static void Gemm(BlasTranspose transA, BlasTranspose transB, int m, int n, int k, float alpha, ReadOnlySpan<float> a, int lda, ReadOnlySpan<float> b, int ldb, float beta, Span<float> c, int ldc)` | Computes the general matrix-matrix product `C ← α·op(A)·op(B) + β·C` (BLAS `sgemm`). / 一般行列積 `C ← α·op(A)·op(B) + β·C` を計算します（BLAS `sgemm`）。 |
| `static void Gemm(BlasTranspose transA, BlasTranspose transB, int m, int n, int k, double alpha, ReadOnlySpan<double> a, int lda, ReadOnlySpan<double> b, int ldb, double beta, Span<double> c, int ldc)` | Computes the general matrix-matrix product `C ← α·op(A)·op(B) + β·C` (BLAS `dgemm`). / 一般行列積 `C ← α·op(A)·op(B) + β·C` を計算します（BLAS `dgemm`）。 |
| `static void Gemv<T>(BlasTranspose trans, int m, int n, T alpha, ReadOnlySpan<T> a, int lda, ReadOnlySpan<T> x, T beta, Span<T> y)  (+2 overloads)` | Computes the integer matrix-vector product `y ← α·op(A)·x + β·y`. / 整数型の行列ベクトル積 `y ← α·op(A)·x + β·y` を計算します。 |
| `static void Gemv(BlasTranspose trans, int m, int n, Complex alpha, ReadOnlySpan<Complex> a, int lda, ReadOnlySpan<Complex> x, Complex beta, Span<Complex> y)` | Computes the complex matrix-vector product `y ← α·op(A)·x + β·y` (BLAS `zgemv`). / 複素行列ベクトル積 `y ← α·op(A)·x + β·y` を計算します（BLAS `zgemv`）。 |
| `static void Ger<T>(int m, int n, T alpha, ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<T> a, int lda)  (+2 overloads)` | Performs the integer rank-1 update `A ← α·x·yᵀ + A` in place. / 整数型のランク 1 更新 `A ← α·x·yᵀ + A` をインプレースで実行します。 |
| `static void Ger(int m, int n, Complex alpha, ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y, Span<Complex> a, int lda)` | Performs the unconjugated complex rank-1 update `A ← α·x·yᵀ + A` in place (BLAS `zgeru`). / 共役を取らない複素ランク 1 更新 `A ← α·x·yᵀ + A` をインプレースで実行します（BLAS `zgeru`）。 |
| `static void GerConjugate(int m, int n, Complex alpha, ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y, Span<Complex> a, int lda)` | Performs the conjugate complex rank-1 update `A ← α·x·yᴴ + A` in place (BLAS `zgerc`). / 共役を取る複素ランク 1 更新 `A ← α·x·yᴴ + A` をインプレースで実行します（BLAS `zgerc`）。 |
| `static void Hemv(BlasTriangle uplo, int n, Complex alpha, ReadOnlySpan<Complex> a, int lda, ReadOnlySpan<Complex> x, Complex beta, Span<Complex> y)` | Computes the Hermitian matrix-vector product `y ← α·A·x + β·y` (BLAS `zhemv`). / エルミート行列ベクトル積 `y ← α·A·x + β·y` を計算します（BLAS `zhemv`）。 |
| `static void Her(BlasTriangle uplo, int n, double alpha, ReadOnlySpan<Complex> x, Span<Complex> a, int lda)` | Performs the Hermitian rank-1 update `A ← α·x·xᴴ + A` in place (BLAS `zher`). / エルミートランク 1 更新 `A ← α·x·xᴴ + A` をインプレースで実行します（BLAS `zher`）。 |
| `static void Her2(BlasTriangle uplo, int n, Complex alpha, ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y, Span<Complex> a, int lda)` | Performs the Hermitian rank-2 update `A ← α·x·yᴴ + conj(α)·y·xᴴ + A` in place (BLAS `zher2`). / エルミートランク 2 更新 `A ← α·x·yᴴ + conj(α)·y·xᴴ + A` をインプレースで実行します（BLAS `zher2`）。 |
| `static int IndexOfMaxAbs(ReadOnlySpan<double> x)  (+1 overloads)` | Finds the zero-based index of the first element with maximum absolute value (BLAS `idamax`). / 絶対値が最大となる最初の要素の 0 から始まるインデックスを返します（BLAS `idamax`）。 |
| `static int IndexOfMaxAbs(ReadOnlySpan<Complex> x)` | Finds the zero-based index of the first element with maximum `\|Re\| + \|Im\|` value (BLAS `izamax`). / `\|Re\| + \|Im\|` が最大となる最初の要素の 0 から始まるインデックスを返します（BLAS `izamax`）。 |
| `static double Norm2(ReadOnlySpan<double> x)  (+1 overloads)` | Computes the Euclidean norm `‖x‖₂` (BLAS `dnrm2`). / ユークリッドノルム `‖x‖₂` を計算します（BLAS `dnrm2`）。 |
| `static double Norm2(ReadOnlySpan<Complex> x)` | Computes the Euclidean norm `‖x‖₂` of a complex vector (BLAS `dznrm2`). / 複素ベクトルのユークリッドノルム `‖x‖₂` を計算します（BLAS `dznrm2`）。 |
| `static void Rotate(Span<double> x, Span<double> y, double c, double s)  (+1 overloads)` | Applies a plane rotation in place: `(x, y) ← (c·x + s·y, c·y - s·x)` (BLAS `drot`). / 平面回転 `(x, y) ← (c·x + s·y, c·y - s·x)` をインプレースで適用します（BLAS `drot`）。 |
| `static void Rotate(Span<Complex> x, Span<Complex> y, double c, double s)` | Applies a real plane rotation to complex vectors in place: `(x, y) ← (c·x + s·y, c·y - s·x)` (BLAS `zdrot`). / 複素ベクトルに実平面回転 `(x, y) ← (c·x + s·y, c·y - s·x)` をインプレースで適用します（BLAS `zdrot`）。 |
| `static void Scale(double alpha, Span<double> x)  (+1 overloads)` | Scales a vector in place: `x ← α·x` (BLAS `dscal`). / ベクトルをインプレースでスカラー倍します（`x ← α·x`、BLAS `dscal`）。 |
| `static void Scale(Complex alpha, Span<Complex> x)` | Scales a complex vector by a complex scalar in place: `x ← α·x` (BLAS `zscal`). / 複素ベクトルを複素スカラーでインプレースにスカラー倍します（`x ← α·x`、BLAS `zscal`）。 |
| `static void Scale(double alpha, Span<Complex> x)` | Scales a complex vector by a real scalar in place: `x ← α·x` (BLAS `zdscal`). / 複素ベクトルを実数スカラーでインプレースにスカラー倍します（`x ← α·x`、BLAS `zdscal`）。 |
| `static double SumAbs(ReadOnlySpan<double> x)  (+1 overloads)` | Computes the sum of absolute values `Σ \|x[i]\|` (BLAS `dasum`). / 絶対値の和 `Σ \|x[i]\|` を計算します（BLAS `dasum`）。 |
| `static double SumAbs(ReadOnlySpan<Complex> x)` | Computes the sum of real and imaginary magnitudes `Σ (\|Re x[i]\| + \|Im x[i]\|)` (BLAS `dzasum`). / 実部と虚部の絶対値の和 `Σ (\|Re x[i]\| + \|Im x[i]\|)` を計算します（BLAS `dzasum`）。 |
| `static void Swap(Span<double> x, Span<double> y)  (+1 overloads)` | Swaps the elements of `x` and `y` in place (BLAS `dswap`). / `x` と `y` の要素をインプレースで交換します（BLAS `dswap`）。 |
| `static void Swap(Span<Complex> x, Span<Complex> y)` | Swaps the elements of `x` and `y` in place (BLAS `zswap`). / `x` と `y` の要素をインプレースで交換します（BLAS `zswap`）。 |
| `static void Symv<T>(BlasTriangle uplo, int n, T alpha, ReadOnlySpan<T> a, int lda, ReadOnlySpan<T> x, T beta, Span<T> y)  (+2 overloads)` | Computes the integer symmetric matrix-vector product `y ← α·A·x + β·y`. / 整数型の対称行列ベクトル積 `y ← α·A·x + β·y` を計算します。 |
| `static void Symv(BlasTriangle uplo, int n, Complex alpha, ReadOnlySpan<Complex> a, int lda, ReadOnlySpan<Complex> x, Complex beta, Span<Complex> y)` | Computes the complex symmetric matrix-vector product `y ← α·A·x + β·y` (LAPACK `zsymv`). / 複素対称行列ベクトル積 `y ← α·A·x + β·y` を計算します（LAPACK `zsymv`）。 |
| `static void Syr<T>(BlasTriangle uplo, int n, T alpha, ReadOnlySpan<T> x, Span<T> a, int lda)  (+2 overloads)` | Performs the integer symmetric rank-1 update `A ← α·x·xᵀ + A` in place. / 整数型の対称ランク 1 更新 `A ← α·x·xᵀ + A` をインプレースで実行します。 |
| `static void Syr2<T>(BlasTriangle uplo, int n, T alpha, ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<T> a, int lda)  (+2 overloads)` | Performs the integer symmetric rank-2 update `A ← α·x·yᵀ + α·y·xᵀ + A` in place. / 整数型の対称ランク 2 更新 `A ← α·x·yᵀ + α·y·xᵀ + A` をインプレースで実行します。 |
| `static void Trmv<T>(BlasTriangle uplo, BlasTranspose trans, BlasDiagonal diag, int n, ReadOnlySpan<T> a, int lda, Span<T> x)  (+2 overloads)` | Computes the integer triangular matrix-vector product `x ← op(A)·x` in place. / 整数型の三角行列ベクトル積 `x ← op(A)·x` をインプレースで計算します。 |
| `static void Trmv(BlasTriangle uplo, BlasTranspose trans, BlasDiagonal diag, int n, ReadOnlySpan<Complex> a, int lda, Span<Complex> x)` | Computes the complex triangular matrix-vector product `x ← op(A)·x` in place (BLAS `ztrmv`). / 複素三角行列ベクトル積 `x ← op(A)·x` をインプレースで計算します（BLAS `ztrmv`）。 |
| `static void Trsv(BlasTriangle uplo, BlasTranspose trans, BlasDiagonal diag, int n, ReadOnlySpan<double> a, int lda, Span<double> x)  (+1 overloads)` | Solves the triangular linear system `op(A)·x = b` in place (BLAS `dtrsv`). / 三角連立一次方程式 `op(A)·x = b` をインプレースで解きます（BLAS `dtrsv`）。 |
| `static void Trsv(BlasTriangle uplo, BlasTranspose trans, BlasDiagonal diag, int n, ReadOnlySpan<Complex> a, int lda, Span<Complex> x)` | Solves the complex triangular linear system `op(A)·x = b` in place (BLAS `ztrsv`). / 複素三角連立一次方程式 `op(A)·x = b` をインプレースで解きます（BLAS `ztrsv`）。 |

### `enum BlasDiagonal`

Specifies whether a triangular matrix is assumed to have unit diagonal elements (corresponding to the BLAS `DIAG` parameter). / 三角行列の対角要素を 1 とみなすかどうかを指定します（BLAS の `DIAG` 引数に相当）。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `NonUnit` | Uses the stored diagonal elements (`'N'`). / 格納されている対角要素の値をそのまま使用します（`'N'`）。 |
| `Unit` | Assumes all diagonal elements are 1 and does not read the stored diagonal entries (`'U'`). / すべての対角要素を 1 とみなし、格納されている対角要素は参照しません（`'U'`）。 |

### `enum BlasTranspose`

Specifies the transpose operation applied to a matrix in BLAS routines (corresponding to the BLAS `TRANS` parameter). / BLAS ルーチンで行列に適用する転置操作を指定します（BLAS の `TRANS` 引数に相当）。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `None` | Uses the matrix as-is, `A` (`'N'`). / 行列をそのまま `A` として使用します（`'N'`）。 |
| `Transpose` | Uses the transpose `Aᵀ` (`'T'`). / 転置 `Aᵀ` を使用します（`'T'`）。 |
| `ConjugateTranspose` | Uses the conjugate transpose `Aᴴ` (`'C'`). / 共役転置 `Aᴴ` を使用します（`'C'`）。 |

### `enum BlasTriangle`

Specifies which triangular part of a matrix is referenced in BLAS routines (corresponding to the BLAS `UPLO` parameter). / BLAS ルーチンで参照する行列の三角部分を指定します（BLAS の `UPLO` 引数に相当）。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `Upper` | References the upper triangular part (`'U'`). / 上三角部分を参照します（`'U'`）。 |
| `Lower` | References the lower triangular part (`'L'`). / 下三角部分を参照します（`'L'`）。 |

### `class CholeskyDecomposition`

Represents the Cholesky decomposition, `A = LLᵀ`, of a symmetric positive definite matrix. / 対称正定値行列のコレスキー分解 `A = LLᵀ` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Determinant { get; }` | Gets the determinant `det A = Π lᵢᵢ²`, or `NaN` if `IsPositiveDefinite` is `false`. / 行列式 `det A = Π lᵢᵢ²` を取得します。`IsPositiveDefinite` が `false` の場合は `NaN` を返します。 |
| `bool IsPositiveDefinite { get; }` | Gets a value indicating whether the decomposition currently holds a valid factorization. / 現在有効な分解を保持しているかどうかを示す値を取得します。 |
| `Matrix<double> L { get; }` | Gets the lower triangular factor `L` with positive diagonal entries. / 対角成分が正の下三角因子 `L` を取得します。 |
| `double LogDeterminant { get; }` | Gets the natural logarithm of the determinant, `ln det A = 2 Σ ln lᵢᵢ`, or `NaN` if `IsPositiveDefinite` is `false`. / 行列式の自然対数 `ln det A = 2 Σ ln lᵢᵢ` を取得します。`IsPositiveDefinite` が `false` の場合は `NaN` を返します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `CholeskyDecomposition Append(ReadOnlyVectorSpan<double> column)` | Returns a new decomposition for the extended matrix `[[A, b], [bᵀ, c]]` obtained by appending one row and column in `O(n²)` time without modifying this instance. / 末尾に 1 行・1 列を追加した拡張行列 `[[A, b], [bᵀ, c]]` のコレスキー分解を `O(n²)` で計算し、新しいインスタンスとして返します（このインスタンスは変更しません）。 |
| `static CholeskyDecomposition Compute(ReadOnlyMatrixSpan<double> a)  (+1 overloads)` | Computes the Cholesky decomposition of the specified symmetric positive definite matrix view. / 指定した対称正定値行列ビューのコレスキー分解を計算します。 |
| `static CholeskyDecomposition Compute(ReadOnlyMatrixSpan<double> a, Matrix<double> destination)  (+1 overloads)` | Computes the Cholesky decomposition of a matrix view and stores the lower triangular factor `L` in `destination`. / 行列ビューのコレスキー分解を計算し、下三角因子 `L` を `destination` に格納します。 |
| `double EstimateReciprocalConditionNumber()` | Estimates the reciprocal 1-norm condition number `1 / (‖A‖₁‖A⁻¹‖₁)` in `O(n²)` time. / 1-ノルム条件数の逆数 `1 / (‖A‖₁‖A⁻¹‖₁)` を `O(n²)` で推定します。 |
| `static CholeskyDecomposition FromFactor(ReadOnlyMatrixSpan<double> factor)` | Creates a `CholeskyDecomposition` by copying the lower triangular entries of an existing Cholesky factor `L`. / 既存の下三角因子 `L`（`A = LLᵀ`）の下三角部分をコピーして `CholeskyDecomposition` を生成します。 |
| `Matrix<double> Inverse()` | Computes the symmetric inverse matrix `A⁻¹ = L⁻ᵀL⁻¹`. / 対称な逆行列 `A⁻¹ = L⁻ᵀL⁻¹` を計算します。 |
| `MatrixSpan<double> Inverse(MatrixSpan<double> destination)` | Computes the symmetric inverse matrix `A⁻¹ = L⁻ᵀL⁻¹` and writes it to `destination`. / 対称な逆行列 `A⁻¹ = L⁻ᵀL⁻¹` を計算し、`destination` に書き込みます。 |
| `double InverseQuadraticForm(ReadOnlyVectorSpan<double> x)` | Computes the inverse quadratic form `xᵀA⁻¹x = ‖L⁻¹x‖²`. / 二次形式 `xᵀA⁻¹x = ‖L⁻¹x‖²` を計算します。 |
| `Vector<double> InverseQuadraticForm(ReadOnlyMatrixSpan<double> x)` | Computes the inverse quadratic form `xⱼᵀA⁻¹xⱼ` for each column `xⱼ` of `x`. / `x` の各列 `xⱼ` について二次形式 `xⱼᵀA⁻¹xⱼ` を計算します。 |
| `VectorSpan<double> InverseQuadraticForm(ReadOnlyMatrixSpan<double> x, VectorSpan<double> destination)` | Computes the inverse quadratic form `xⱼᵀA⁻¹xⱼ` for each column `xⱼ` of `x` and writes the results to `destination`. / `x` の各列 `xⱼ` について二次形式 `xⱼᵀA⁻¹xⱼ` を計算し、`destination` に書き込みます。 |
| `void Recompute(ReadOnlyMatrixSpan<double> a)` | Recomputes the Cholesky decomposition for another symmetric matrix `a` of the same order in place, throwing if it is not positive definite. / 同じ次数の別の対称行列 `a` に対してコレスキー分解をインプレースで再計算します。正定値でない場合は例外をスローします。 |
| `double Refine(ReadOnlyMatrixSpan<double> a, ReadOnlyVectorSpan<double> b, VectorSpan<double> x, int maxIterations = 5)` | Improves the solution `x` of `Ax = b` in place using iterative refinement. / 反復改良を用いて連立一次方程式 `Ax = b` の解 `x` をインプレースで高精度化します。 |
| `double Refine(ReadOnlyMatrixSpan<double> a, ReadOnlyMatrixSpan<double> b, MatrixSpan<double> x, int maxIterations = 5)` | Improves the solutions `x` of `AX = B` column by column in place using iterative refinement. / 反復改良を用いて複数右辺の連立一次方程式 `AX = B` の解 `x` を列ごとにインプレースで高精度化します。 |
| `double[] Solve(ReadOnlySpan<double> b)` | Solves the linear system `Ax = b`. / 連立一次方程式 `Ax = b` を解きます。 |
| `Vector<double> Solve(ReadOnlyVectorSpan<double> b)` | Solves the linear system `Ax = b`. / 連立一次方程式 `Ax = b` を解きます。 |
| `Matrix<double> Solve(ReadOnlyMatrixSpan<double> b)` | Solves the linear system `AX = B` with multiple right-hand sides. / 複数右辺の連立一次方程式 `AX = B` を解きます。 |
| `Span<double> Solve(ReadOnlySpan<double> b, Span<double> destination)` | Solves the linear system `Ax = b` and writes the solution to `destination`. / 連立一次方程式 `Ax = b` を解き、解を `destination` に書き込みます。 |
| `VectorSpan<double> Solve(ReadOnlyVectorSpan<double> b, VectorSpan<double> destination)` | Solves the linear system `Ax = b` and writes the solution to `destination`. / 連立一次方程式 `Ax = b` を解き、解を `destination` に書き込みます。 |
| `MatrixSpan<double> Solve(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination)` | Solves the linear system `AX = B` with multiple right-hand sides and writes the solutions to `destination`. / 複数右辺の連立一次方程式 `AX = B` を解き、解を `destination` に書き込みます。 |
| `bool TryAppend(ReadOnlyVectorSpan<double> column, out CholeskyDecomposition result)` | Attempts to compute a new decomposition for the extended matrix `[[A, b], [bᵀ, c]]` by appending one row and column in `O(n²)` time. / 末尾に 1 行・1 列を追加した拡張行列 `[[A, b], [bᵀ, c]]` のコレスキー分解を `O(n²)` で試みます。 |
| `static bool TryCompute(ReadOnlyMatrixSpan<double> a, out CholeskyDecomposition result)  (+1 overloads)` | Attempts to compute the Cholesky decomposition of the specified symmetric matrix view. / 指定した対称行列ビューのコレスキー分解を試みます。 |
| `static bool TryCompute(ReadOnlyMatrixSpan<double> a, Matrix<double> destination, out CholeskyDecomposition result)  (+1 overloads)` | Attempts to compute the Cholesky decomposition of a matrix view and stores the lower triangular factor `L` in `destination`. / 行列ビューのコレスキー分解を試み、下三角因子 `L` を `destination` に格納します。 |
| `bool TryDowndate(ReadOnlyVectorSpan<double> x)` | Attempts an in-place rank-1 Cholesky downdate for `A ← A − xxᵀ` in `O(n²)` time. / ランク 1 ダウンデート `A ← A − xxᵀ` に対応する因子へ `L` のインプレース更新を `O(n²)` で試みます。 |
| `bool TryRecompute(ReadOnlyMatrixSpan<double> a)` | Attempts to recompute the Cholesky decomposition for another symmetric matrix `a` of the same order, overwriting `L` in place without allocating. / 同じ次数の別の対称行列 `a` に対してコレスキー分解の再計算を試み、`L` を新規アロケーションなしでインプレース更新します。 |
| `void Update(ReadOnlyVectorSpan<double> x)` | Performs an in-place rank-1 Cholesky update for `A ← A + xxᵀ` in `O(n²)` time. / ランク 1 更新 `A ← A + xxᵀ` に対応する因子へ `L` を `O(n²)` でインプレース更新します。 |

### `static class DenseExtensions`

Provides extension methods for converting arrays and spans to dense containers and computing matrix decompositions. / 配列やスパンから密コンテナへの変換と、行列分解の計算を行う拡張メソッドを提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static CholeskyDecomposition Cholesky(ReadOnlyMatrixSpan<double> matrix)  (+2 overloads)` | Computes the Cholesky decomposition `A = LLᵀ` of the symmetric positive-definite matrix view. / 対称正定値行列ビューのコレスキー分解 `A = LLᵀ` を計算します。 |
| `static EigenDecomposition Eigen(ReadOnlyMatrixSpan<double> matrix, bool computeVectors = true)  (+2 overloads)` | Computes the eigendecomposition `AV = VD` of a general real square matrix view. / 一般の実正方行列ビューの固有値分解 `AV = VD` を計算します。 |
| `static LuDecomposition Lu(ReadOnlyMatrixSpan<double> matrix)  (+2 overloads)` | Computes the LU decomposition with partial pivoting `PA = LU` of the square matrix view. / 正方行列ビューの部分ピボット付き LU 分解 `PA = LU` を計算します。 |
| `static QrDecomposition Qr(ReadOnlyMatrixSpan<double> matrix)  (+2 overloads)` | Computes the thin QR decomposition `A = QR` of the matrix view. / 行列ビューの薄い QR 分解 `A = QR` を計算します。 |
| `static SingularValueDecomposition Svd(ReadOnlyMatrixSpan<double> matrix, bool computeVectors = true)  (+2 overloads)` | Computes the thin singular value decomposition `A = UΣVᵀ` of the matrix view. / 行列ビューの薄い特異値分解 `A = UΣVᵀ` を計算します。 |
| `static SymmetricEigenDecomposition SymmetricEigen(ReadOnlyMatrixSpan<double> matrix, bool computeVectors = true)  (+2 overloads)` | Computes the eigendecomposition `A = VΛVᵀ` of a real symmetric matrix view. / 実対称行列ビューの固有値分解 `A = VΛVᵀ` を計算します。 |
| `static Matrix<T> ToMatrix<T>(T[,] values)` | Creates a new `Matrix` by copying the elements of the specified two-dimensional array. / 指定した 2 次元配列の要素をコピーして新しい `Matrix` を作成します。 |
| `static Vector<T> ToVector<T>(T[] values)` | Creates a new `Vector` by copying the elements of the specified array. / 指定した配列の要素をコピーして新しい `Vector` を作成します。 |
| `static Vector<T> ToVector<T>(ReadOnlySpan<T> values)` | Creates a new `Vector` by copying the elements of the specified read-only span. / 指定した読み取り専用スパンの要素をコピーして新しい `Vector` を作成します。 |
| `static Vector<T> ToVector<T>(Span<T> values)` | Creates a new `Vector` by copying the elements of the specified span. / 指定したスパンの要素をコピーして新しい `Vector` を作成します。 |

### `class EigenDecomposition`

Represents the eigendecomposition `AV = VD` of a general real square matrix. / 一般の実正方行列の固有値分解 `AV = VD` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `Complex[] Values { get; }` | Gets the computed complex eigenvalues (complex conjugate pairs appear consecutively with the positive imaginary part first). / 計算された複素固有値を取得します（複素共役対は虚部が正のものが先に連続して並びます）。 |
| `Matrix<double> Vectors { get; }` | Gets the real-packed eigenvector matrix, or `null` if eigenvectors were not computed. / 実形式で格納された固有ベクトル行列を取得します（固有ベクトルを計算しなかった場合は `null`）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static EigenDecomposition Compute(ReadOnlyMatrixSpan<double> a, bool computeVectors = true)` | Computes the eigendecomposition of a general real square matrix view. / 一般の実正方行列ビューの固有値分解を計算します。 |
| `static EigenDecomposition Compute(Matrix<double> a, bool computeVectors = true, bool overwriteInput = false)` | Computes the eigendecomposition of a general real square matrix. / 一般の実正方行列の固有値分解を計算します。 |
| `Complex[] GetVector(int index)` | Extracts the complex eigenvector corresponding to the eigenvalue at `index`. / `index` 番目の固有値に対応する複素固有ベクトルを取り出します。 |

### `class LuDecomposition`

Represents the LU decomposition with partial pivoting, `PA = LU`, of a square matrix. / 正方行列の部分ピボット付き LU 分解 `PA = LU` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Determinant { get; }` | Gets the determinant `det A = (det P)·Π uᵢᵢ`. / 行列式 `det A = (det P)·Π uᵢᵢ` を取得します。 |
| `int DeterminantSign { get; }` | Gets the sign of the determinant. / 行列式の符号を取得します。 |
| `bool IsSingular { get; }` | Gets a value indicating whether an exact zero pivot was encountered during factorization. / 分解中に厳密に 0 のピボットが発生した（特異である）かどうかを示す値を取得します。 |
| `Matrix<double> L { get; }` | Gets the unit lower triangular factor `L` (`n × n`). / 対角成分が 1 の下三角因子 `L`（`n × n`）を取得します。 |
| `double LogAbsDeterminant { get; }` | Gets the natural logarithm of the absolute determinant, `ln \|det A\| = Σ ln \|uᵢᵢ\|`. / 行列式の絶対値の自然対数 `ln \|det A\| = Σ ln \|uᵢᵢ\|` を取得します。 |
| `int Order { get; }` | Gets the order `n` of the factored matrix. / 分解された行列の次数 `n` を取得します。 |
| `int[] Permutation { get; }` | Gets the row permutation `P` as a new index array. / 行の置換 `P` を新しいインデックス配列として取得します。 |
| `Matrix<double> U { get; }` | Gets the upper triangular factor `U` (`n × n`). / 上三角因子 `U`（`n × n`）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static LuDecomposition Compute(ReadOnlyMatrixSpan<double> a)` | Computes the LU decomposition with partial pivoting of the specified square matrix view. / 指定した正方行列ビューの部分ピボット付き LU 分解を計算します。 |
| `static LuDecomposition Compute(Matrix<double> a, bool overwriteInput = false)` | Computes the LU decomposition with partial pivoting of the specified square matrix. / 指定した正方行列の部分ピボット付き LU 分解を計算します。 |
| `double EstimateReciprocalConditionNumber()` | Estimates the reciprocal 1-norm condition number `1 / (‖A‖₁‖A⁻¹‖₁)` in `O(n²)` time. / 1-ノルム条件数の逆数 `1 / (‖A‖₁‖A⁻¹‖₁)` を `O(n²)` で推定します。 |
| `Matrix<double> Inverse()` | Computes the inverse matrix `A⁻¹`. / 逆行列 `A⁻¹` を計算します。 |
| `MatrixSpan<double> Inverse(MatrixSpan<double> destination)` | Computes the inverse matrix `A⁻¹` and writes it to `destination`. / 逆行列 `A⁻¹` を計算し、`destination` に書き込みます。 |
| `void Recompute(ReadOnlyMatrixSpan<double> a)` | Recomputes the LU decomposition for another square matrix `a` of the same order, overwriting the existing factor storage in place without allocating. / 同じ次数の別の正方行列 `a` に対して LU 分解を再計算し、既存の因子ストレージを新規アロケーションなしでインプレース更新します。 |
| `double Refine(ReadOnlyMatrixSpan<double> a, ReadOnlyVectorSpan<double> b, VectorSpan<double> x, int maxIterations = 5)` | Improves the solution `x` of `Ax = b` in place using iterative refinement. / 反復改良を用いて連立一次方程式 `Ax = b` の解 `x` をインプレースで高精度化します。 |
| `double Refine(ReadOnlyMatrixSpan<double> a, ReadOnlyMatrixSpan<double> b, MatrixSpan<double> x, int maxIterations = 5)` | Improves the solutions `x` of `AX = B` column by column in place using iterative refinement. / 反復改良を用いて複数右辺の連立一次方程式 `AX = B` の解 `x` を列ごとにインプレースで高精度化します。 |
| `Vector<double> Solve(ReadOnlyVectorSpan<double> b)` | Solves the linear system `Ax = b`. / 連立一次方程式 `Ax = b` を解きます。 |
| `Matrix<double> Solve(ReadOnlyMatrixSpan<double> b)` | Solves the linear system `AX = B` with multiple right-hand sides. / 複数右辺の連立一次方程式 `AX = B` を解きます。 |
| `VectorSpan<double> Solve(ReadOnlyVectorSpan<double> b, VectorSpan<double> destination)` | Solves the linear system `Ax = b` and writes the solution to `destination`. / 連立一次方程式 `Ax = b` を解き、解を `destination` に書き込みます。 |
| `MatrixSpan<double> Solve(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination)` | Solves the linear system `AX = B` with multiple right-hand sides and writes the solutions to `destination`. / 複数右辺の連立一次方程式 `AX = B` を解き、解を `destination` に書き込みます。 |
| `Vector<double> SolveTransposed(ReadOnlyVectorSpan<double> b)` | Solves the transposed linear system `Aᵀx = b` using the existing factors. / 既存の因子を用いて転置連立一次方程式 `Aᵀx = b` を解きます。 |
| `Matrix<double> SolveTransposed(ReadOnlyMatrixSpan<double> b)` | Solves the transposed linear system `AᵀX = B` with multiple right-hand sides. / 複数右辺の転置連立一次方程式 `AᵀX = B` を解きます。 |
| `VectorSpan<double> SolveTransposed(ReadOnlyVectorSpan<double> b, VectorSpan<double> destination)` | Solves the transposed linear system `Aᵀx = b` and writes the solution to `destination`. / 転置連立一次方程式 `Aᵀx = b` を解き、解を `destination` に書き込みます。 |
| `MatrixSpan<double> SolveTransposed(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination)` | Solves the transposed linear system `AᵀX = B` with multiple right-hand sides and writes the solutions to `destination`. / 複数右辺の転置連立一次方程式 `AᵀX = B` を解き、解を `destination` に書き込みます。 |

### `class Matrix<TElement>`

Represents a dense column-major two-dimensional numerical matrix. / 列優先レイアウトの 2 次元密行列を表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Matrix(TElement[,] values)` | Initializes a new matrix by copying the elements of a two-dimensional array. / 2 次元配列の要素をコピーして新しい行列を初期化します。 |
| `Matrix(int rows, int columns)` | Initializes a new zero-filled matrix with the specified dimensions. / 指定した行数と列数の零行列を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `TElement this[int row, int column] { get; set; }` | Gets or sets the element at the specified row and column. / 指定した行および列の要素を取得または設定します。 |
| `MatrixSpan<TElement> this[Range rows, Range columns] { get; }` | Gets a zero-copy writable view of the specified submatrix. / 指定した範囲の部分行列を参照する、コピーなしの書き込み可能なビューを取得します。 |
| `MatrixVectors<TElement> ColumnVectors { get; }` | Gets an indexed, allocation-free enumerable view over the columns of this matrix. / この行列の各列に対するインデックスアクセスと、アロケーションなしの列挙を提供するビューを取得します。 |
| `int Columns { get; }` | Gets the number of columns in the matrix. / 行列の列数を取得します。 |
| `bool IsSquare { get; }` | Gets a value indicating whether the matrix is square (`Rows == Columns`). / 行列が正方行列（`Rows == Columns`）かどうかを示す値を取得します。 |
| `int Length { get; }` | Gets the total number of elements (`Rows * Columns`). / 総要素数（`Rows * Columns`）を取得します。 |
| `MatrixVectors<TElement> RowVectors { get; }` | Gets an indexed, allocation-free enumerable view over the rows of this matrix. / この行列の各行に対するインデックスアクセスと、アロケーションなしの列挙を提供するビューを取得します。 |
| `int Rows { get; }` | Gets the number of rows in the matrix. / 行列の行数を取得します。 |
| `MatrixSpan<TElement> T { get; }` | Gets a zero-copy writable view of the transpose `Aᵀ` (without complex conjugation). / 転置 `Aᵀ` を参照するコピーなしの書き込み可能なビューを取得します（複素共役は取りません）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MatrixSpan<TElement> AsMatrixSpan()` | Returns a writable `MatrixSpan` view over the entire matrix. / 行列全体を参照する書き込み可能な `MatrixSpan` ビューを返します。 |
| `Span<TElement> AsSpan()` | Returns a `Span` sharing the underlying column-major contiguous storage. / 内部の列優先連続格納領域を共有する `Span` を返します。 |
| `Vector<TElement> AsVector()` | Reinterprets this matrix as a vector in column-major order sharing the same underlying storage. / 同じ格納領域を共有する列優先順のベクトルとしてこの行列を再解釈します。 |
| `ReadOnlyTensorSpan<TElement> Broadcast(int count)` | Returns a zero-copy read-only rank-3 tensor view that broadcasts this matrix `count` times along the third axis. / この行列を第 3 軸方向に `count` 個ブロードキャストした、コピーなしの読み取り専用 3 階テンソルビューを返します。 |
| `Matrix<TElement> Clone()` | Creates a deep copy of this matrix with independent storage. / 独立した格納領域を持つこの行列の複製を作成します。 |
| `VectorSpan<TElement> Column(int column)` | Returns a zero-copy contiguous writable view of the specified column. / 指定した列を参照するコピーなしの連続した書き込み可能なビューを返します。 |
| `Matrix<TTo> ConvertChecked<TTo>()` | Converts each element to `TTo` using checked numeric conversion (`CreateChecked`). / チェック付きの数値変換（`CreateChecked`）を用いて各要素を `TTo` に変換します。 |
| `VectorSpan<TElement> Diagonal()` | Returns a zero-copy writable view of the main diagonal (length `min(Rows, Columns)`). / 主対角成分を参照するコピーなしの書き込み可能なビュー（長さ `min(Rows, Columns)`）を返します。 |
| `static Matrix<TElement> FromColumnMajor(int rows, int columns, ReadOnlySpan<TElement> values)` | Creates a new matrix by copying elements stored in column-major order. / 列優先順で格納された要素をコピーして新しい行列を作成します。 |
| `static Matrix<TElement> FromColumnMajor(int rows, int columns, IEnumerable<TElement> values)` | Creates a new matrix by copying the elements of a sequence enumerated in column-major order. / 列優先順に列挙されるシーケンスの要素をコピーして新しい行列を作成します。 |
| `static Matrix<TElement> FromDiagonal(ReadOnlySpan<TElement> values)` | Creates a square diagonal matrix with the specified diagonal entries. / 指定した対角成分を持つ正方対角行列を作成します。 |
| `static Matrix<TElement> FromRowMajor(int rows, int columns, ReadOnlySpan<TElement> values)` | Creates a new column-major matrix by copying and reordering elements stored in row-major order. / 行優先順で格納された要素を列優先順に並べ替えてコピーし、新しい行列を作成します。 |
| `static Matrix<TElement> FromRowMajor(int rows, int columns, IEnumerable<TElement> values)` | Creates a new column-major matrix by copying the elements of a sequence enumerated in row-major order. / 行優先順に列挙されるシーケンスの要素を列優先順に並べ替えてコピーし、新しい行列を作成します。 |
| `static Matrix<TElement> Generate<TOperator>(int rows, int columns)` | Creates a new matrix whose elements are computed from their indices using a stateless operator: `result[i, j] = TOperator(i, j)`. / 状態を持たない演算子を用いて添字から各要素を計算した新しい行列（`result[i, j] = TOperator(i, j)`）を作成します。 |
| `static Matrix<TElement> Generate<TOperator>(int rows, int columns, TOperator op)` | Creates a new matrix whose elements are computed from their indices using a stateful operator: `result[i, j] = op(i, j)`. / 状態を持つ演算子を用いて添字から各要素を計算した新しい行列（`result[i, j] = op(i, j)`）を作成します。 |
| `static Matrix<TElement> Generate(int rows, int columns, Func<int, int, TElement> op)` | Creates a new matrix whose elements are computed from their indices using a delegate: `result[i, j] = op(i, j)`. / デリゲートを用いて添字から各要素を計算した新しい行列（`result[i, j] = op(i, j)`）を作成します。 |
| `static Matrix<TElement> GenerateBand<TOperator>(int rows, int columns, int lowerBandwidth, int upperBandwidth)` | Creates a dense band matrix by evaluating `TOperator(i, j)` for `-lowerBandwidth <= j - i <= upperBandwidth` and setting elements outside the band to zero. / `-lowerBandwidth <= j - i <= upperBandwidth` の範囲を状態のない演算子 `TOperator(i, j)` で計算し、帯外の要素を 0 とする密行列を作成します。 |
| `static Matrix<TElement> GenerateBand<TOperator>(int rows, int columns, int lowerBandwidth, int upperBandwidth, TOperator op)` | Creates a dense band matrix by evaluating `op(i, j)` for `-lowerBandwidth <= j - i <= upperBandwidth` and setting elements outside the band to zero. / `-lowerBandwidth <= j - i <= upperBandwidth` の範囲を状態を持つ演算子 `op(i, j)` で計算し、帯外の要素を 0 とする密行列を作成します。 |
| `static Matrix<TElement> GenerateBand(int rows, int columns, int lowerBandwidth, int upperBandwidth, Func<int, int, TElement> op)` | Creates a dense band matrix by evaluating `op` inside the band and setting elements outside the band to zero. / 帯内の要素をデリゲート `op` で計算し、帯外の要素を 0 とする密行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric<TOperator>(int order)` | Creates a symmetric matrix by evaluating a stateless operator `TOperator(i, j)` for the lower triangle (`i >= j`) and mirroring it to the upper triangle. / 下三角部分（`i >= j`）を状態のない演算子 `TOperator(i, j)` で計算し、上三角部分へ対称にコピーした新しい対称行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric<TOperator>(int order, TOperator op)` | Creates a symmetric matrix by evaluating a stateful operator `op(i, j)` for the lower triangle (`i >= j`) and mirroring it to the upper triangle. / 下三角部分（`i >= j`）を状態を持つ演算子 `op(i, j)` で計算し、上三角部分へ対称にコピーした新しい対称行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric(int order, Func<int, int, TElement> op)` | Creates a symmetric matrix by evaluating `op` for the lower triangle (`i >= j`) and mirroring it to the upper triangle. / 下三角部分（`i >= j`）をデリゲート `op` で計算し、上三角部分へ対称にコピーした新しい対称行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric<TOperator>(int order, int bandwidth)` | Creates a symmetric band matrix by evaluating `TOperator(i, j)` for `0 <= i - j <= bandwidth`, mirroring to the upper triangle, and zeroing elements outside the band. / `0 <= i - j <= bandwidth` の範囲を状態のない演算子 `TOperator(i, j)` で計算して上三角へ対称にコピーし、帯外を 0 とする新しい対称帯行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric<TOperator>(int order, int bandwidth, TOperator op)` | Creates a symmetric band matrix by evaluating `op(i, j)` for `0 <= i - j <= bandwidth`, mirroring to the upper triangle, and zeroing elements outside the band. / `0 <= i - j <= bandwidth` の範囲を状態を持つ演算子 `op(i, j)` で計算して上三角へ対称にコピーし、帯外を 0 とする新しい対称帯行列を作成します。 |
| `static Matrix<TElement> GenerateSymmetric(int order, int bandwidth, Func<int, int, TElement> op)` | Creates a symmetric band matrix by evaluating `op` for the lower half of the band, mirroring to the upper triangle, and zeroing elements outside the band. / 帯の下半分をデリゲート `op` で計算して上三角へ対称にコピーし、帯外を 0 とする新しい対称帯行列を作成します。 |
| `static Matrix<TElement> Identity(int size)` | Creates an identity matrix of the specified order. / 指定した次数の単位行列を作成します。 |
| `VectorSpan<TElement> Row(int row)` | Returns a zero-copy writable view of the specified row (with stride equal to `Rows`). / 指定した行を参照するコピーなしの書き込み可能なビュー（ストライドは `Rows`）を返します。 |
| `TElement[,] ToArray()` | Copies the elements of this matrix to a new two-dimensional array preserving indices. / 添字を維持してこの行列の要素を新しい 2 次元配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the matrix dimensions and up to the leading 8 × 8 elements. / 行列の形状と先頭 8 × 8 までの要素を含む文字列表現を返します。 |
| `Vector<TElement> ToVector()` | Copies the elements of this matrix in column-major order into a new vector. / この行列の要素を列優先順で新しいベクトルへコピーします。 |
| `TensorSpan<TElement> Unsqueeze(int axis)` | Returns a zero-copy writable rank-3 tensor view with a length-1 axis inserted at `axis`. / 位置 `axis` に長さ 1 の軸を挿入した、コピーなしの書き込み可能な 3 階テンソルビューを返します。 |

**演算子**

`Matrix<TElement> operator +(Matrix<TElement> a, Matrix<TElement> b)` / `Matrix<TElement> operator +(Matrix<TElement> a, TElement scalar)` / `Matrix<TElement> operator +(TElement scalar, Matrix<TElement> a)` / `Matrix<TElement> operator /(Matrix<TElement> a, TElement scalar)` / `explicit operator TElement[,](Matrix<TElement> matrix)` / `explicit operator Matrix<TElement>(TElement[,] values)` / `implicit operator MatrixSpan<TElement>(Matrix<TElement> matrix)` / `implicit operator ReadOnlyMatrixSpan<TElement>(Matrix<TElement> matrix)` / `Matrix<TElement> operator *(Matrix<TElement> a, Matrix<TElement> b)` / `Matrix<TElement> operator *(Matrix<TElement> a, TElement scalar)` / `Matrix<TElement> operator *(TElement scalar, Matrix<TElement> a)` / `Matrix<TElement> operator -(Matrix<TElement> a, Matrix<TElement> b)` / `Matrix<TElement> operator -(Matrix<TElement> a, TElement scalar)` / `Matrix<TElement> operator -(TElement scalar, Matrix<TElement> a)` / `Matrix<TElement> operator -(Matrix<TElement> a)`

### `readonly ref struct MatrixSpan<TElement>`

Represents a zero-copy, strided writable view over a two-dimensional matrix. / ストライド付きの 2 次元行列を参照する、コピーなしの書き込み可能なビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `MatrixSpan(Span<TElement> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a writable view over the specified span with explicit shape and strides. / 形状とストライドを指定して領域を参照する書き込み可能なビューを初期化します。 |
| `MatrixSpan(Span<TElement> data, int rows, int columns)` | Initializes a writable view over a contiguous column-major span. / 列優先の連続領域を参照する書き込み可能なビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `TElement& this[int row, int column] { get; }` | Gets a writable reference to the element at the specified row and column. / 指定した行および列の要素への書き込み可能な参照を取得します。 |
| `MatrixSpan<TElement> this[Range rows, Range columns] { get; }` | Gets a zero-copy writable view of the specified submatrix. / 指定した範囲の部分行列を参照する書き込み可能なビューを取得します。 |
| `MatrixVectors<TElement> ColumnVectors { get; }` | Gets an indexed, allocation-free enumerable view over the columns of this view. / このビューの各列に対するインデックスアクセスと、アロケーションなしの列挙を提供するビューを取得します。 |
| `int Columns { get; }` | Gets the number of columns in the view. / ビューの列数を取得します。 |
| `Span<TElement> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements (`Rows * Columns`). / 総要素数（`Rows * Columns`）を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[Rows, Columns]` of the view. / ビューの形状 `[Rows, Columns]` を取得します。 |
| `int Rank { get; }` | Gets the number of dimensions, which is always 2. / 次元数（常に 2）を取得します。 |
| `MatrixVectors<TElement> RowVectors { get; }` | Gets an indexed, allocation-free enumerable view over the rows of this view. / このビューの各行に対するインデックスアクセスと、アロケーションなしの列挙を提供するビューを取得します。 |
| `int Rows { get; }` | Gets the number of rows in the view. / ビューの行数を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element strides along each axis (0 for axes of length 0 or 1). / 各軸の要素単位のストライドを取得します（長さが 0 または 1 の軸は 0）。 |
| `MatrixSpan<TElement> T { get; }` | Gets a zero-copy writable view of the transpose `Aᵀ` (swapping strides without copying or conjugating). / 転置 `Aᵀ` の書き込み可能なビューを取得します（ストライドの交換のみでコピーや複素共役は行いません）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<TElement> AsReadOnly()` | Returns a read-only view over the same elements. / 同じ要素を参照する読み取り専用ビューを返します。 |
| `ReadOnlyTensorSpan<TElement> Broadcast(int count)` | Returns a zero-copy read-only `[Rows, Columns, count]` tensor view repeating this matrix `count` times along the third axis. / この行列を第 3 軸方向に `count` 個繰り返す、コピーなしの読み取り専用 `[Rows, Columns, count]` テンソルビューを返します。 |
| `VectorSpan<TElement> Column(int column)` | Returns a zero-copy writable view of the specified column. / 指定した列を参照する書き込み可能なビューを返します。 |
| `void CopyTo(MatrixSpan<TElement> destination)` | Copies the elements of this view into a destination view of the same shape. / このビューの要素を同じ形状の出力先ビューへコピーします。 |
| `static MatrixSpan<TElement> Create(ref TElement reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a writable matrix view from a reference to the first element, shape, and strides. / 先頭要素への参照・形状・ストライドから書き込み可能な行列ビューを作成します。 |
| `VectorSpan<TElement> Diagonal()` | Returns a zero-copy writable view of the main diagonal (length `min(Rows, Columns)`). / 主対角成分を参照する書き込み可能なビュー（長さ `min(Rows, Columns)`）を返します。 |
| `void Fill(TElement value)` | Fills all elements of the matrix view with the specified value. / 行列ビューのすべての要素を指定した値で埋めます。 |
| `VectorSpan<TElement> Row(int row)` | Returns a zero-copy writable view of the specified row. / 指定した行を参照する書き込み可能なビューを返します。 |
| `TElement[,] ToArray()` | Copies the elements of this view into a new two-dimensional array preserving indices. / 添字を維持してこのビューの要素を新しい 2 次元配列へコピーします。 |
| `Matrix<TElement> ToMatrix()` | Copies the elements of this view into a new `Matrix`. / このビューの要素を新しい `Matrix` へコピーします。 |
| `string ToString()` | Returns a string representation containing the view dimensions and up to the leading 8 × 8 elements. / ビューの形状と先頭 8 × 8 までの要素を含む文字列表現を返します。 |
| `bool TryGetContiguousSpan(out Span<TElement> span)` | Attempts to get the elements of this view as a single contiguous column-major `Span` without copying. / このビューの要素を、コピーせずに 1 つの列優先の連続した `Span` として取得することを試みます。 |
| `TensorSpan<TElement> Unsqueeze(int axis)` | Returns a zero-copy writable rank-3 tensor view with a length-1 axis inserted at `axis`. / 位置 `axis` に長さ 1 の軸を挿入した、コピーなしの書き込み可能な 3 階テンソルビューを返します。 |

**演算子**

`Matrix<TElement> operator +(MatrixSpan<TElement> a, MatrixSpan<TElement> b)` / `Matrix<TElement> operator /(MatrixSpan<TElement> a, TElement scalar)` / `implicit operator ReadOnlyMatrixSpan<TElement>(MatrixSpan<TElement> view)` / `Matrix<TElement> operator *(MatrixSpan<TElement> a, MatrixSpan<TElement> b)` / `Matrix<TElement> operator *(MatrixSpan<TElement> a, TElement scalar)` / `Matrix<TElement> operator *(TElement scalar, MatrixSpan<TElement> a)` / `Matrix<TElement> operator -(MatrixSpan<TElement> a, MatrixSpan<TElement> b)` / `Matrix<TElement> operator -(MatrixSpan<TElement> a)`

### `readonly ref struct MatrixVectors<TElement>`

Provides indexed writable access and allocation-free enumeration over the rows or columns of a matrix. / 行列の各行または各列に対する書き込み可能なインデックスアクセスと、アロケーションなしの列挙を提供するビューです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `VectorSpan<TElement> this[int index] { get; }` | Gets a writable view of the vector at the specified index. / 指定したインデックスにあるベクトルの書き込み可能なビューを取得します。 |
| `int Count { get; }` | Gets the number of vectors (rows or columns) in the view. / ビューに含まれるベクトル（行または列）の個数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyMatrixVectors<TElement> AsReadOnly()` | Returns a read-only view over the same vectors. / 同じベクトルを参照する読み取り専用ビューを返します。 |
| `Enumerator<TElement> GetEnumerator()` | Returns an enumerator that iterates through the vectors in index order. / ベクトルをインデックス順に反復処理する列挙子を返します。 |

**演算子**

`implicit operator ReadOnlyMatrixVectors<TElement>(MatrixVectors<TElement> vectors)`

#### `ref struct MatrixVectors<TElement>.Enumerator`

Enumerates the writable rows or columns of a matrix without allocation. / 行列の書き込み可能な行または列をアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `VectorSpan<TElement> Current { get; }` | Gets the vector at the current position of the enumerator. / 列挙子の現在位置にあるベクトルを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next vector. / 列挙子を次のベクトルへ進めます。 |

### `class QrDecomposition`

Represents the thin QR decomposition `A = QR` of a real matrix. / 実行列の薄い QR 分解 `A = QR` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Columns { get; }` | Gets the number of columns `n` of the original matrix. / 元の行列の列数 `n` を取得します。 |
| `Matrix<double> Q { get; }` | Gets the `m × min(m, n)` matrix `Q` with orthonormal columns. / 正規直交列を持つ `m × min(m, n)` 行列 `Q` を取得します。 |
| `Matrix<double> R { get; }` | Gets the `min(m, n) × n` upper trapezoidal factor `R`. / `min(m, n) × n` の上台形行列 `R` を取得します。 |
| `int Rows { get; }` | Gets the number of rows `m` of the original matrix. / 元の行列の行数 `m` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static QrDecomposition Compute(ReadOnlyMatrixSpan<double> a)` | Computes the QR decomposition of the matrix view `a` and immediately materializes `Q` and `R`. / 行列ビュー `a` の QR 分解を計算し、`Q` および `R` を直ちに生成します。 |
| `static QrDecomposition Compute(Matrix<double> a, bool overwriteInput = false)` | Computes the QR decomposition of `a` and immediately materializes `Q` and `R`. / `a` の QR 分解を計算し、`Q` および `R` を直ちに生成します。 |
| `static QrDecomposition ComputeFactors(ReadOnlyMatrixSpan<double> a)` | Computes only the compact Householder factorization of the matrix view `a`, deferring materialization of `Q` and `R` until accessed. / 行列ビュー `a` のコンパクトなハウスホルダー因子のみを計算し、`Q` と `R` の生成を初回アクセス時まで遅延します。 |
| `static QrDecomposition ComputeFactors(Matrix<double> a, bool overwriteInput = false)` | Computes only the compact Householder factorization, deferring materialization of `Q` and `R` until accessed. / コンパクトなハウスホルダー因子のみを計算し、`Q` と `R` の生成を初回アクセス時まで遅延します。 |
| `void Recompute(ReadOnlyMatrixSpan<double> a)` | Recomputes the QR decomposition in place for another matrix `a` of the same dimensions, reusing existing buffers without heap allocation. / 同じ形状の別の行列 `a` を再分解し、既存の領域とオブジェクトを再利用してインプレースで更新します（追加のヒープアロケーションなし）。 |
| `double[] Solve(ReadOnlySpan<double> b)` | Computes the linear least-squares solution `argmin ‖Ax - b‖₂` assuming `Rows >= Columns` and full column rank. / `Rows >= Columns` かつ列フルランクのもとで最小二乗解 `argmin ‖Ax - b‖₂` を計算します。 |
| `Vector<double> Solve(ReadOnlyVectorSpan<double> b)` | Computes the linear least-squares solution `argmin ‖Ax - b‖₂` assuming `Rows >= Columns` and full column rank. / `Rows >= Columns` かつ列フルランクのもとで最小二乗解 `argmin ‖Ax - b‖₂` を計算します。 |
| `Matrix<double> Solve(ReadOnlyMatrixSpan<double> b)` | Computes the linear least-squares solutions `argmin ‖AX - B‖_F` for multiple right-hand sides assuming `Rows >= Columns` and full column rank. / `Rows >= Columns` かつ列フルランクのもとで、複数右辺に対する最小二乗解 `argmin ‖AX - B‖_F` を計算します。 |
| `Span<double> Solve(ReadOnlySpan<double> b, Span<double> destination)` | Computes the linear least-squares solution `argmin ‖Ax - b‖₂` and writes it into `destination`. / 最小二乗解 `argmin ‖Ax - b‖₂` を計算し、`destination` に書き込みます。 |
| `VectorSpan<double> Solve(ReadOnlyVectorSpan<double> b, VectorSpan<double> destination)` | Computes the linear least-squares solution `argmin ‖Ax - b‖₂` and writes it into `destination`. / 最小二乗解 `argmin ‖Ax - b‖₂` を計算し、`destination` に書き込みます。 |
| `MatrixSpan<double> Solve(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination)` | Computes the linear least-squares solutions `argmin ‖AX - B‖_F` for multiple right-hand sides and writes them into `destination`. / 複数右辺に対する最小二乗解 `argmin ‖AX - B‖_F` を計算し、`destination` に書き込みます。 |

### `readonly ref struct ReadOnlyMatrixSpan<TElement>`

Represents a zero-copy, strided read-only view over a two-dimensional matrix. / ストライド付きの 2 次元行列を参照する、コピーなしの読み取り専用ビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan(ReadOnlySpan<TElement> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a read-only view over the specified span with explicit shape and strides. / 形状とストライドを指定して領域を参照する読み取り専用ビューを初期化します。 |
| `ReadOnlyMatrixSpan(ReadOnlySpan<TElement> data, int rows, int columns)` | Initializes a read-only view over a contiguous column-major span. / 列優先の連続領域を参照する読み取り専用ビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `TElement& this[int row, int column] { get; }` | Gets a read-only reference to the element at the specified row and column. / 指定した行および列の要素への読み取り専用参照を取得します。 |
| `ReadOnlyMatrixSpan<TElement> this[Range rows, Range columns] { get; }` | Gets a zero-copy read-only view of the specified submatrix. / 指定した範囲の部分行列を参照する読み取り専用ビューを取得します。 |
| `ReadOnlyMatrixVectors<TElement> ColumnVectors { get; }` | Gets an indexed, allocation-free enumerable view over the columns of this view. / このビューの各列に対するインデックスアクセスと、アロケーションなしの列挙を提供する読み取り専用ビューを取得します。 |
| `int Columns { get; }` | Gets the number of columns in the view. / ビューの列数を取得します。 |
| `ReadOnlySpan<TElement> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements (`Rows * Columns`). / 総要素数（`Rows * Columns`）を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[Rows, Columns]` of the view. / ビューの形状 `[Rows, Columns]` を取得します。 |
| `int Rank { get; }` | Gets the number of dimensions, which is always 2. / 次元数（常に 2）を取得します。 |
| `ReadOnlyMatrixVectors<TElement> RowVectors { get; }` | Gets an indexed, allocation-free enumerable view over the rows of this view. / このビューの各行に対するインデックスアクセスと、アロケーションなしの列挙を提供する読み取り専用ビューを取得します。 |
| `int Rows { get; }` | Gets the number of rows in the view. / ビューの行数を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element strides along each axis (0 for axes of length 0 or 1). / 各軸の要素単位のストライドを取得します（長さが 0 または 1 の軸は 0）。 |
| `ReadOnlyMatrixSpan<TElement> T { get; }` | Gets a zero-copy read-only view of the transpose `Aᵀ` (swapping strides without copying or conjugating). / 転置 `Aᵀ` の読み取り専用ビューを取得します（ストライドの交換のみでコピーや複素共役は行いません）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyTensorSpan<TElement> Broadcast(int count)` | Returns a zero-copy read-only `[Rows, Columns, count]` tensor view repeating this matrix `count` times along the third axis. / この行列を第 3 軸方向に `count` 個繰り返す、コピーなしの読み取り専用 `[Rows, Columns, count]` テンソルビューを返します。 |
| `ReadOnlyVectorSpan<TElement> Column(int column)` | Returns a zero-copy read-only view of the specified column. / 指定した列を参照する読み取り専用ビューを返します。 |
| `void CopyTo(MatrixSpan<TElement> destination)` | Copies the elements of this view into a destination view of the same shape. / このビューの要素を同じ形状の出力先ビューへコピーします。 |
| `static ReadOnlyMatrixSpan<TElement> Create(in TElement reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a read-only matrix view from a reference to the first element, shape, and strides. / 先頭要素への参照・形状・ストライドから読み取り専用行列ビューを作成します。 |
| `ReadOnlyVectorSpan<TElement> Diagonal()` | Returns a zero-copy read-only view of the main diagonal (length `min(Rows, Columns)`). / 主対角成分を参照する読み取り専用ビュー（長さ `min(Rows, Columns)`）を返します。 |
| `ReadOnlyVectorSpan<TElement> Row(int row)` | Returns a zero-copy read-only view of the specified row. / 指定した行を参照する読み取り専用ビューを返します。 |
| `TElement[,] ToArray()` | Copies the elements of this view into a new two-dimensional array preserving indices. / 添字を維持してこのビューの要素を新しい 2 次元配列へコピーします。 |
| `Matrix<TElement> ToMatrix()` | Copies the elements of this view into a new `Matrix`. / このビューの要素を新しい `Matrix` へコピーします。 |
| `string ToString()` | Returns a string representation containing the view dimensions and up to the leading 8 × 8 elements. / ビューの形状と先頭 8 × 8 までの要素を含む文字列表現を返します。 |
| `bool TryGetContiguousSpan(out ReadOnlySpan<TElement> span)` | Attempts to get the elements of this view as a single contiguous column-major `ReadOnlySpan` without copying. / このビューの要素を、コピーせずに 1 つの列優先の連続した `ReadOnlySpan` として取得することを試みます。 |
| `ReadOnlyTensorSpan<TElement> Unsqueeze(int axis)` | Returns a zero-copy read-only rank-3 tensor view with a length-1 axis inserted at `axis`. / 位置 `axis` に長さ 1 の軸を挿入した、コピーなしの読み取り専用 3 階テンソルビューを返します。 |

**演算子**

`Matrix<TElement> operator +(ReadOnlyMatrixSpan<TElement> a, ReadOnlyMatrixSpan<TElement> b)` / `Matrix<TElement> operator /(ReadOnlyMatrixSpan<TElement> a, TElement scalar)` / `Matrix<TElement> operator *(ReadOnlyMatrixSpan<TElement> a, ReadOnlyMatrixSpan<TElement> b)` / `Matrix<TElement> operator *(ReadOnlyMatrixSpan<TElement> a, TElement scalar)` / `Matrix<TElement> operator *(TElement scalar, ReadOnlyMatrixSpan<TElement> a)` / `Matrix<TElement> operator -(ReadOnlyMatrixSpan<TElement> a, ReadOnlyMatrixSpan<TElement> b)` / `Matrix<TElement> operator -(ReadOnlyMatrixSpan<TElement> a)`

### `readonly ref struct ReadOnlyMatrixVectors<TElement>`

Provides indexed read-only access and allocation-free enumeration over the rows or columns of a matrix. / 行列の各行または各列に対するインデックスアクセスと、アロケーションなしの列挙を提供する読み取り専用ビューです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyVectorSpan<TElement> this[int index] { get; }` | Gets a read-only view of the vector at the specified index. / 指定したインデックスにあるベクトルの読み取り専用ビューを取得します。 |
| `int Count { get; }` | Gets the number of vectors (rows or columns) in the view. / ビューに含まれるベクトル（行または列）の個数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Enumerator<TElement> GetEnumerator()` | Returns an enumerator that iterates through the vectors in index order. / ベクトルをインデックス順に反復処理する列挙子を返します。 |

#### `ref struct ReadOnlyMatrixVectors<TElement>.Enumerator`

Enumerates the read-only rows or columns of a matrix without allocation. / 行列の読み取り専用の行または列をアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyVectorSpan<TElement> Current { get; }` | Gets the vector at the current position of the enumerator. / 列挙子の現在位置にあるベクトルを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next vector. / 列挙子を次のベクトルへ進めます。 |

### `readonly ref struct ReadOnlyTensorMatrices<TElement>`

Provides indexed read-only access and allocation-free enumeration over the matrix slices of a tensor. / テンソル内の各行列スライスに対するインデックスアクセスと、アロケーションなしの列挙を提供する読み取り専用ビューです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<TElement> this[int index] { get; }` | Gets a read-only view of the matrix at the specified index. / 指定したインデックスにある行列の読み取り専用ビューを取得します。 |
| `int Count { get; }` | Gets the number of matrix slices in the tensor. / テンソルに含まれる行列の個数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Enumerator<TElement> GetEnumerator()` | Returns an enumerator that iterates through the matrix slices in index order. / 行列スライスをインデックス順に反復処理する列挙子を返します。 |

#### `ref struct ReadOnlyTensorMatrices<TElement>.Enumerator`

Enumerates the read-only matrix slices of a tensor without allocation. / テンソルの読み取り専用行列スライスをアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<TElement> Current { get; }` | Gets the matrix slice at the current position of the enumerator. / 列挙子の現在位置にある行列スライスを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next matrix slice. / 列挙子を次の行列スライスへ進めます。 |

### `readonly ref struct ReadOnlyTensorSpan<TElement>`

Represents a zero-copy, strided read-only view over a rank-3 tensor. / ストライド付きの 3 階テンソルを参照する、コピーなしの読み取り専用ビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ReadOnlyTensorSpan(ReadOnlySpan<TElement> data, ReadOnlySpan<IntPtr> lengths)` | Initializes a read-only view over a contiguous first-index-fastest span. / 先頭軸が最も速く変化する順の連続領域を参照する読み取り専用ビューを初期化します。 |
| `ReadOnlyTensorSpan(ReadOnlySpan<TElement> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a read-only view over the specified span with explicit shape and strides. / 形状とストライドを指定して領域を参照する読み取り専用ビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `TElement& this[int row, int column, int index] { get; }` | Gets a read-only reference to element `(row, column)` of matrix `index`. / 第 `index` 行列の要素 `(row, column)` への読み取り専用参照を取得します。 |
| `ReadOnlyTensorSpan<TElement> this[Range rows, Range columns, Range indices] { get; }` | Gets a zero-copy read-only view over the specified subrange of rows, columns, and matrix indices. / 指定した行・列・行列インデックスの範囲を参照する読み取り専用ビューを取得します。 |
| `ReadOnlySpan<TElement> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements (the product of `Lengths`). / 総要素数（`Lengths` の積）を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[rows, columns, matrixCount]` of the view. / ビューの形状 `[行数, 列数, 行列数]` を取得します。 |
| `ReadOnlyTensorMatrices<TElement> Matrices { get; }` | Gets an indexed, allocation-free enumerable view over all matrix slices. / すべての行列スライスにインデックスアクセスおよび列挙できる読み取り専用ビューを取得します。 |
| `int Rank { get; }` | Gets the rank (number of dimensions) of the view, which is currently always 3. / ビューの階数（次元数、現在は常に 3）を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element strides along each axis (0 for axes of length 0 or 1). / 各軸の要素単位のストライドを取得します（長さが 0 または 1 の軸は 0）。 |
| `ReadOnlyTensorSpan<TElement> T { get; }` | Gets a zero-copy read-only view with each matrix slice transposed: `B[i, j, k] = A[j, i, k]` (swaps axes 0 and 1 without complex conjugation). / 各行列スライスを転置した読み取り専用ビュー（`B[i, j, k] = A[j, i, k]`、第 0・第 1 軸のみ交換し複素共役は取りません）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<TElement> AsMatrix()` | Returns a zero-copy read-only `Lengths[0] × (Lengths[1] * Lengths[2])` matrix view placing all matrices side by side: `[A₀ A₁ …]`. / 各行列を横に並べた `[A₀ A₁ …]` 形式の、コピーなしの読み取り専用 `Lengths[0] × (Lengths[1] * Lengths[2])` 行列ビューを返します。 |
| `void CopyTo(TensorSpan<TElement> destination)` | Copies the elements of this view into a destination view of the same shape. / このビューの要素を同じ形状の出力先ビューへコピーします。 |
| `static ReadOnlyTensorSpan<TElement> Create(in TElement reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a read-only tensor view from a reference to the first element, shape, and strides. / 先頭要素への参照・形状・ストライドから読み取り専用テンソルビューを作成します。 |
| `ReadOnlyMatrixSpan<TElement> Diagonals()` | Returns a zero-copy read-only `min(Lengths[0], Lengths[1]) × Lengths[2]` matrix view whose column `k` is the main diagonal of matrix `k`. / 第 `k` 列が第 `k` 行列の主対角成分となる、コピーなしの読み取り専用 `min(Lengths[0], Lengths[1]) × Lengths[2]` 行列ビューを返します。 |
| `ReadOnlyMatrixSpan<TElement> GetMatrix(int index)` | Returns a zero-copy read-only view of matrix `index` (`Lengths[0] × Lengths[1]`). / 第 `index` 行列（`Lengths[0] × Lengths[1]`）を参照する読み取り専用ビューを返します。 |
| `ReadOnlyVectorSpan<TElement> GetVector(int column, int index)` | Returns a zero-copy read-only view of column `column` of matrix `index`. / 第 `index` 行列の第 `column` 列を参照する読み取り専用ビューを返します。 |
| `TElement[,,] ToArray()` | Copies the elements of this view into a new three-dimensional array preserving `[row, column, index]` indices. / `[row, column, index]` の添字を維持してこのビューの要素を新しい 3 次元配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the view shape and up to the leading 8 × 8 elements of each of the first 3 matrices. / ビューの形状と、先頭 3 個の行列それぞれの先頭 8 × 8 までの要素を含む文字列表現を返します。 |
| `Tensor<TElement> ToTensor()` | Copies the elements of this view into a new `Tensor`. / このビューの要素を新しい `Tensor` へコピーします。 |
| `bool TryGetContiguousSpan(out ReadOnlySpan<TElement> span)` | Attempts to get the elements of this view as a single contiguous first-index-fastest `ReadOnlySpan` without copying. / このビューの要素を、コピーせずに先頭軸が最も速く変化する順の 1 つの連続した `ReadOnlySpan` として取得することを試みます。 |

**演算子**

`Tensor<TElement> operator +(ReadOnlyTensorSpan<TElement> a, ReadOnlyTensorSpan<TElement> b)` / `Tensor<TElement> operator /(ReadOnlyTensorSpan<TElement> a, TElement scalar)` / `Tensor<TElement> operator *(ReadOnlyTensorSpan<TElement> a, ReadOnlyTensorSpan<TElement> b)` / `Tensor<TElement> operator *(ReadOnlyTensorSpan<TElement> a, TElement scalar)` / `Tensor<TElement> operator *(TElement scalar, ReadOnlyTensorSpan<TElement> a)` / `Tensor<TElement> operator -(ReadOnlyTensorSpan<TElement> a, ReadOnlyTensorSpan<TElement> b)` / `Tensor<TElement> operator -(ReadOnlyTensorSpan<TElement> a)`

### `readonly ref struct ReadOnlyVectorSpan<T>`

Represents a zero-copy, strided read-only view over a one-dimensional vector. / ストライド付きの 1 次元ベクトルを参照する、コピーなしの読み取り専用ビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ReadOnlyVectorSpan(ReadOnlySpan<T> data)` | Initializes a read-only view over a contiguous span of elements. / 連続した領域を参照する読み取り専用ビューを初期化します。 |
| `ReadOnlyVectorSpan(ReadOnlySpan<T> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a read-only view over the specified span with explicit length and stride. / 長さとストライドを指定して領域を参照する読み取り専用ビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `T& this[int index] { get; }` | Gets a read-only reference to the element at the specified index. / 指定した位置の要素への読み取り専用参照を取得します。 |
| `ReadOnlyVectorSpan<T> this[Range range] { get; }` | Gets a zero-copy read-only view of the specified subrange. / 指定した範囲の部分ベクトルを参照する読み取り専用ビューを取得します。 |
| `ReadOnlySpan<T> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements. / 総要素数を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `int Length { get; }` | Gets the number of elements in the vector view. / ベクトルビューの要素数を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[Length]` of the view. / ビューの形状 `[Length]` を取得します。 |
| `int Rank { get; }` | Gets the number of dimensions, which is always 1. / 次元数（常に 1）を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element stride of the view (0 when `Length` is 0 or 1). / 要素単位のストライドを取得します（`Length` が 0 または 1 の場合は 0）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<T> Broadcast(int count)` | Returns a zero-copy read-only `Length × count` matrix view repeating this vector across `count` columns. / このベクトルを `count` 本の列として繰り返す、コピーなしの読み取り専用 `Length × count` 行列ビューを返します。 |
| `ReadOnlyMatrixSpan<T> BroadcastRows(int rows)` | Returns a zero-copy read-only `rows × Length` matrix view repeating this vector across `rows` rows. / このベクトルを `rows` 本の行として繰り返す、コピーなしの読み取り専用 `rows × Length` 行列ビューを返します。 |
| `void CopyTo(VectorSpan<T> destination)` | Copies the elements of this view into a destination view of the same length. / このビューの要素を同じ長さの出力先ビューへコピーします。 |
| `static ReadOnlyVectorSpan<T> Create(in T reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a read-only view from a reference to the first element, length, and stride. / 先頭要素への参照・長さ・ストライドから読み取り専用ビューを作成します。 |
| `Enumerator<T> GetEnumerator()` | Returns an enumerator that iterates through the elements of this view in index order without allocation. / このビューの要素を添字順にアロケーションなしで列挙する列挙子を返します。 |
| `T[] ToArray()` | Copies the elements of this view into a new array. / このビューの要素を新しい配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the view length and up to the leading 8 elements. / ビューの長さと先頭 8 個までの要素を含む文字列表現を返します。 |
| `Vector<T> ToVector()` | Copies the elements of this view into a new `Vector`. / このビューの要素を新しい `Vector` へコピーします。 |
| `bool TryGetContiguousSpan(out ReadOnlySpan<T> span)` | Attempts to get the elements of this view as a single contiguous `ReadOnlySpan` without copying. / このビューの要素を、コピーせずに 1 つの連続した `ReadOnlySpan` として取得することを試みます。 |

**演算子**

`Vector<T> operator +(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)` / `Vector<T> operator /(ReadOnlyVectorSpan<T> x, T scalar)` / `implicit operator ReadOnlyVectorSpan<T>(ReadOnlySpan<T> data)` / `Vector<T> operator *(ReadOnlyMatrixSpan<T> a, ReadOnlyVectorSpan<T> x)` / `Vector<T> operator *(ReadOnlyVectorSpan<T> x, T scalar)` / `Vector<T> operator *(T scalar, ReadOnlyVectorSpan<T> x)` / `Vector<T> operator -(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)` / `Vector<T> operator -(ReadOnlyVectorSpan<T> x)`

#### `ref struct ReadOnlyVectorSpan<T>.Enumerator`

Enumerates the elements of a `ReadOnlyVectorSpan` without allocation. / `ReadOnlyVectorSpan` の要素をアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `T& Current { get; }` | Gets a read-only reference to the element at the current position of the enumerator. / 列挙子の現在位置にある要素への読み取り専用参照を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next element. / 列挙子を次の要素へ進めます。 |

### `class SingularValueDecomposition`

Represents the thin singular value decomposition `A = UΣVᵀ` of a real matrix. / 実行列の薄い特異値分解 `A = UΣVᵀ` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double ConditionNumber { get; }` | Gets the 2-norm condition number `σ_max / σ_min` (`NaN` for empty matrices). / 2-ノルム条件数 `σ_max / σ_min` を取得します（空行列の場合は `NaN`）。 |
| `int Rank { get; }` | Gets the numerical rank, defined as the count of singular values strictly greater than `max(m, n)·ε·σ_max`. / 数値ランク（`σᵢ > max(m, n)·ε·σ_max` を満たす特異値の個数）を取得します。 |
| `Matrix<double> U { get; }` | Gets the `m × min(m, n)` matrix `U` of left singular vectors, or `null` if singular vectors were not computed. / 左特異ベクトルを列とする `m × min(m, n)` 行列 `U` を取得します（特異ベクトルを計算しなかった場合は `null`）。 |
| `Matrix<double> V { get; }` | Gets the `n × min(m, n)` matrix `V` of right singular vectors, or `null` if singular vectors were not computed. / 右特異ベクトルを列とする `n × min(m, n)` 行列 `V` を取得します（特異ベクトルを計算しなかった場合は `null`）。 |
| `double[] Values { get; }` | Gets the non-negative singular values in descending order. / 降順に並んだ非負の特異値を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static SingularValueDecomposition Compute(ReadOnlyMatrixSpan<double> a, bool computeVectors = true)` | Computes the thin singular value decomposition of the matrix view `a`. / 行列ビュー `a` の薄い特異値分解を計算します。 |
| `static SingularValueDecomposition Compute(Matrix<double> a, bool computeVectors = true, bool overwriteInput = false)` | Computes the thin singular value decomposition of `a`. / `a` の薄い特異値分解を計算します。 |
| `Matrix<double> PseudoInverse(double? tolerance = default)` | Returns the Moore–Penrose pseudoinverse computed from the retained singular values in a new matrix. / 保持した特異値からムーア・ペンローズ疑似逆行列を求め、新しい行列として返します。 |
| `MatrixSpan<double> PseudoInverse(MatrixSpan<double> destination, double? tolerance = default)` | Stores the Moore–Penrose pseudoinverse computed from the retained singular values in the specified matrix view. / 保持した特異値からムーア・ペンローズ疑似逆行列を求め、指定した行列ビューに格納します。 |
| `void Recompute(ReadOnlyMatrixSpan<double> a)` | Recomputes the singular value decomposition for another matrix `a` of the same dimensions, overwriting `Values`, `U`, and `V` in place. / 同じ形状の別の行列 `a` を再分解し、`Values`・`U`・`V` をインプレースで更新します。 |
| `Vector<double> Solve(ReadOnlyVectorSpan<double> b, double? tolerance = default)` | Returns the minimum-norm least-squares solution to `Ax = b` in a new vector. / `Ax = b` の最小二乗解のうち、ノルムが最小の解を新しいベクトルとして返します。 |
| `Matrix<double> Solve(ReadOnlyMatrixSpan<double> b, double? tolerance = default)` | Returns the minimum-norm least-squares solutions for the columns of `b` in a new matrix. / `b` の列ごとに最小ノルム最小二乗解を求め、新しい行列として返します。 |
| `VectorSpan<double> Solve(ReadOnlyVectorSpan<double> b, VectorSpan<double> destination, double? tolerance = default)` | Stores the minimum-norm least-squares solution to `Ax = b` in the specified vector view. / `Ax = b` の最小ノルム最小二乗解を指定したベクトルビューに格納します。 |
| `MatrixSpan<double> Solve(ReadOnlyMatrixSpan<double> b, MatrixSpan<double> destination, double? tolerance = default)` | Stores the minimum-norm least-squares solutions for the columns of `b` in the specified matrix view. / `b` の列ごとに最小ノルム最小二乗解を求め、指定した行列ビューに格納します。 |

### `class SymmetricEigenDecomposition`

Represents the eigendecomposition `A = VΛVᵀ` of a real symmetric matrix. / 実対称行列の固有値分解 `A = VΛVᵀ` を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double[] Values { get; }` | Gets the eigenvalues in ascending order. / 昇順に並んだ固有値を取得します。 |
| `Matrix<double> Vectors { get; }` | Gets the orthogonal matrix `V` whose columns are the eigenvectors, or `null` if eigenvectors were not computed. / 固有ベクトルを列とする直交行列 `V` を取得します（固有ベクトルを計算しなかった場合は `null`）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static SymmetricEigenDecomposition Compute(ReadOnlyMatrixSpan<double> a, bool computeVectors = true)` | Computes the eigendecomposition of a real symmetric matrix view. / 実対称行列ビューの固有値分解を計算します。 |
| `static SymmetricEigenDecomposition Compute(Matrix<double> a, bool computeVectors = true, bool overwriteInput = false)` | Computes the eigendecomposition of a real symmetric matrix. / 実対称行列の固有値分解を計算します。 |
| `void Recompute(ReadOnlyMatrixSpan<double> a)` | Recomputes the eigendecomposition for another symmetric matrix `a` of the same order, overwriting `Values` and `Vectors` in place. / 同じ次数の別の対称行列 `a` を再分解し、`Values` と `Vectors` をインプレースで更新します。 |

### `class Tensor<TElement>`

Represents a dense rank-3 multidimensional numerical array storing a batch of column-major matrices. / 列優先行列のバッチを格納する 3 階の密多次元配列（テンソル）を表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Tensor(ReadOnlySpan<IntPtr> lengths)` | Initializes a new zero-filled tensor with the specified shape. / 指定した形状の零テンソルを初期化します。 |
| `Tensor(TElement[,,] values)` | Initializes a new rank-3 tensor by copying the elements of a three-dimensional array indexed as `[row, column, index]`. / `[row, column, index]` 順の 3 次元配列の要素をコピーして新しい 3 階テンソルを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `TElement this[int row, int column, int index] { get; set; }` | Gets or sets element `(row, column)` of matrix `index`. / 第 `index` 行列の要素 `(row, column)` を取得または設定します。 |
| `TensorSpan<TElement> this[Range rows, Range columns, Range indices] { get; }` | Gets a zero-copy writable view over the specified subrange of rows, columns, and matrix indices. / 指定した行・列・行列インデックスの範囲を参照する、コピーなしの書き込み可能なビューを取得します。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements (the product of `Lengths`). / 総要素数（`Lengths` の積）を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the tensor contains no elements. / テンソルが空かどうかを示す値を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[rows, columns, matrixCount]` of the tensor. / テンソルの形状 `[行数, 列数, 行列数]` を取得します。 |
| `TensorMatrices<TElement> Matrices { get; }` | Gets an indexed, allocation-free enumerable view over all matrix slices in this tensor. / このテンソル内のすべての行列スライスにインデックスアクセスおよび列挙できるビューを取得します。 |
| `int Rank { get; }` | Gets the rank (number of dimensions) of the tensor, which is currently always 3. / テンソルの階数（次元数、現在は常に 3）を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element strides along each axis (0 for axes of length 0 or 1). / 各軸の要素単位のストライドを取得します（長さが 0 または 1 の軸は 0）。 |
| `TensorSpan<TElement> T { get; }` | Gets a zero-copy writable view with each matrix slice transposed: `B[i, j, k] = A[j, i, k]` (swaps axes 0 and 1 without complex conjugation). / 各行列スライスを転置したコピーなしの書き込み可能なビュー（`B[i, j, k] = A[j, i, k]`、第 0・第 1 軸のみ交換し複素共役は取りません）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MatrixSpan<TElement> AsMatrix()` | Returns a zero-copy writable `Lengths[0] × (Lengths[1] * Lengths[2])` matrix view placing all matrices side by side: `[A₀ A₁ …]`. / 各行列を横に並べた `[A₀ A₁ …]` 形式の、コピーなしの書き込み可能な `Lengths[0] × (Lengths[1] * Lengths[2])` 行列ビューを返します。 |
| `Span<TElement> AsSpan()` | Returns a `Span` sharing the underlying contiguous first-index-fastest storage. / 先頭軸が最も速く変化する順の内部連続格納領域を共有する `Span` を返します。 |
| `TensorSpan<TElement> AsTensorSpan()` | Returns a writable `TensorSpan` view over the entire tensor. / テンソル全体を参照する書き込み可能な `TensorSpan` ビューを返します。 |
| `Tensor<TElement> Clone()` | Creates a deep copy of this tensor with independent storage. / 独立した格納領域を持つこのテンソルの複製を作成します。 |
| `Tensor<TTo> ConvertChecked<TTo>()` | Converts each element to `TTo` using checked numeric conversion (`CreateChecked`). / チェック付きの数値変換（`CreateChecked`）を用いて各要素を `TTo` に変換します。 |
| `MatrixSpan<TElement> Diagonals()` | Returns a zero-copy writable `min(Lengths[0], Lengths[1]) × Lengths[2]` matrix view whose column `k` is the main diagonal of matrix `k`. / 第 `k` 列が第 `k` 行列の主対角成分となる、コピーなしの書き込み可能な `min(Lengths[0], Lengths[1]) × Lengths[2]` 行列ビューを返します。 |
| `static Tensor<TElement> FromColumnMajor(ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<TElement> values)` | Creates a new tensor by copying elements stored in first-index-fastest (column-major per matrix) order. / 先頭軸が最も速く変化する順（各行列が列優先で番号順に並んだ順）の要素をコピーして新しいテンソルを作成します。 |
| `static Tensor<TElement> FromColumnMajor(ReadOnlySpan<IntPtr> lengths, IEnumerable<TElement> values)` | Creates a new tensor by copying the elements of a sequence enumerated in first-index-fastest (column-major per matrix) order. / 先頭軸が最も速く変化する順（各行列が列優先で番号順に並んだ順）に列挙されるシーケンスの要素をコピーして新しいテンソルを作成します。 |
| `static Tensor<TElement> FromMatrices(ReadOnlySpan<Matrix<TElement>> matrices)` | Creates a new rank-3 tensor by stacking matrices of identical shape along the third axis. / 同じ形状の行列を第 3 軸に沿って順にコピーし、新しい 3 階テンソルを作成します。 |
| `static Tensor<TElement> FromMatrices(IEnumerable<Matrix<TElement>> matrices)` | Creates a new rank-3 tensor by stacking the matrices of a sequence along the third axis in enumeration order. / シーケンスの行列を列挙順に第 3 軸に沿ってコピーし、新しい 3 階テンソルを作成します。 |
| `static Tensor<TElement> Generate<TOperator>(ReadOnlySpan<IntPtr> lengths)` | Creates a new tensor whose elements are computed from their multi-axis indices using a stateless operator. / 状態を持たない演算子を用いて全軸の添字から各要素を計算した新しいテンソルを作成します。 |
| `static Tensor<TElement> Generate<TOperator>(ReadOnlySpan<IntPtr> lengths, TOperator op)` | Creates a new tensor whose elements are computed from their multi-axis indices using a stateful operator. / 状態を持つ演算子を用いて全軸の添字から各要素を計算した新しいテンソルを作成します。 |
| `static Tensor<TElement> Generate(ReadOnlySpan<IntPtr> lengths, Func<ReadOnlySpan<int>, TElement> op)` | Creates a new tensor whose elements are computed from their multi-axis indices using a delegate. / デリゲートを用いて全軸の添字から各要素を計算した新しいテンソルを作成します。 |
| `MatrixSpan<TElement> GetMatrix(int index)` | Returns a zero-copy contiguous writable view of the matrix at `index`. / 第 `index` 行列（`Lengths[0] × Lengths[1]` の連続領域）を参照する書き込み可能なビューを返します。 |
| `VectorSpan<TElement> GetVector(int column, int index)` | Returns a zero-copy contiguous writable view of column `column` of matrix `index`. / 第 `index` 行列の第 `column` 列（長さ `Lengths[0]` の連続領域）を参照する書き込み可能なビューを返します。 |
| `static Tensor<TElement> Identity(int size, int count)` | Creates a rank-3 tensor consisting of `count` identity matrices of order `size`. / `size` 次の単位行列を `count` 個並べた 3 階テンソルを作成します。 |
| `TElement[,,] ToArray()` | Copies the elements of this tensor into a new three-dimensional array preserving `[row, column, index]` indices. / `[row, column, index]` の添字を維持してこのテンソルの要素を新しい 3 次元配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the tensor shape and up to the leading 8 × 8 elements of each of the first 3 matrices. / テンソルの形状と、先頭 3 個の行列それぞれの先頭 8 × 8 までの要素を含む文字列表現を返します。 |

**演算子**

`Tensor<TElement> operator +(Tensor<TElement> a, Tensor<TElement> b)` / `Tensor<TElement> operator /(Tensor<TElement> a, TElement scalar)` / `implicit operator TensorSpan<TElement>(Tensor<TElement> tensor)` / `implicit operator ReadOnlyTensorSpan<TElement>(Tensor<TElement> tensor)` / `Tensor<TElement> operator *(TElement scalar, Tensor<TElement> a)` / `Tensor<TElement> operator *(Tensor<TElement> a, TElement scalar)` / `Tensor<TElement> operator *(Tensor<TElement> a, Tensor<TElement> b)` / `Tensor<TElement> operator -(Tensor<TElement> a, Tensor<TElement> b)` / `Tensor<TElement> operator -(Tensor<TElement> a)`

### `readonly ref struct TensorMatrices<TElement>`

Provides indexed writable access and allocation-free enumeration over the matrix slices of a tensor. / テンソル内の各行列スライスに対する書き込み可能なインデックスアクセスと、アロケーションなしの列挙を提供するビューです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `MatrixSpan<TElement> this[int index] { get; }` | Gets a writable view of the matrix at the specified index. / 指定したインデックスにある行列の書き込み可能なビューを取得します。 |
| `int Count { get; }` | Gets the number of matrix slices in the tensor. / テンソルに含まれる行列の個数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyTensorMatrices<TElement> AsReadOnly()` | Returns a read-only view over the same matrix slices. / 同じ行列スライスを参照する読み取り専用ビューを返します。 |
| `Enumerator<TElement> GetEnumerator()` | Returns an enumerator that iterates through the matrix slices in index order. / 行列スライスをインデックス順に反復処理する列挙子を返します。 |

**演算子**

`implicit operator ReadOnlyTensorMatrices<TElement>(TensorMatrices<TElement> matrices)`

#### `ref struct TensorMatrices<TElement>.Enumerator`

Enumerates the writable matrix slices of a tensor without allocation. / テンソルの書き込み可能な行列スライスをアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `MatrixSpan<TElement> Current { get; }` | Gets the matrix slice at the current position of the enumerator. / 列挙子の現在位置にある行列スライスを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next matrix slice. / 列挙子を次の行列スライスへ進めます。 |

### `readonly ref struct TensorSpan<TElement>`

Represents a zero-copy, strided writable view over a rank-3 tensor. / ストライド付きの 3 階テンソルを参照する、コピーなしの書き込み可能なビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `TensorSpan(Span<TElement> data, ReadOnlySpan<IntPtr> lengths)` | Initializes a writable view over a contiguous first-index-fastest span. / 先頭軸が最も速く変化する順の連続領域を参照する書き込み可能なビューを初期化します。 |
| `TensorSpan(Span<TElement> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a writable view over the specified span with explicit shape and strides. / 形状とストライドを指定して領域を参照する書き込み可能なビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `TElement& this[int row, int column, int index] { get; }` | Gets a writable reference to element `(row, column)` of matrix `index`. / 第 `index` 行列の要素 `(row, column)` への書き込み可能な参照を取得します。 |
| `TensorSpan<TElement> this[Range rows, Range columns, Range indices] { get; }` | Gets a zero-copy writable view over the specified subrange of rows, columns, and matrix indices. / 指定した行・列・行列インデックスの範囲を参照する書き込み可能なビューを取得します。 |
| `Span<TElement> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements (the product of `Lengths`). / 総要素数（`Lengths` の積）を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[rows, columns, matrixCount]` of the view. / ビューの形状 `[行数, 列数, 行列数]` を取得します。 |
| `TensorMatrices<TElement> Matrices { get; }` | Gets an indexed, allocation-free enumerable view over all matrix slices. / すべての行列スライスにインデックスアクセスおよび列挙できる書き込み可能なビューを取得します。 |
| `int Rank { get; }` | Gets the rank (number of dimensions) of the view, which is currently always 3. / ビューの階数（次元数、現在は常に 3）を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element strides along each axis (0 for axes of length 0 or 1). / 各軸の要素単位のストライドを取得します（長さが 0 または 1 の軸は 0）。 |
| `TensorSpan<TElement> T { get; }` | Gets a zero-copy writable view with each matrix slice transposed: `B[i, j, k] = A[j, i, k]` (swaps axes 0 and 1 without complex conjugation). / 各行列スライスを転置した書き込み可能なビュー（`B[i, j, k] = A[j, i, k]`、第 0・第 1 軸のみ交換し複素共役は取りません）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MatrixSpan<TElement> AsMatrix()` | Returns a zero-copy writable `Lengths[0] × (Lengths[1] * Lengths[2])` matrix view placing all matrices side by side: `[A₀ A₁ …]`. / 各行列を横に並べた `[A₀ A₁ …]` 形式の、コピーなしの書き込み可能な `Lengths[0] × (Lengths[1] * Lengths[2])` 行列ビューを返します。 |
| `ReadOnlyTensorSpan<TElement> AsReadOnly()` | Returns a read-only view over the same elements. / 同じ要素を参照する読み取り専用ビューを返します。 |
| `void CopyTo(TensorSpan<TElement> destination)` | Copies the elements of this view into a destination view of the same shape. / このビューの要素を同じ形状の出力先ビューへコピーします。 |
| `static TensorSpan<TElement> Create(ref TElement reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a writable tensor view from a reference to the first element, shape, and strides. / 先頭要素への参照・形状・ストライドから書き込み可能なテンソルビューを作成します。 |
| `MatrixSpan<TElement> Diagonals()` | Returns a zero-copy writable `min(Lengths[0], Lengths[1]) × Lengths[2]` matrix view whose column `k` is the main diagonal of matrix `k`. / 第 `k` 列が第 `k` 行列の主対角成分となる、コピーなしの書き込み可能な `min(Lengths[0], Lengths[1]) × Lengths[2]` 行列ビューを返します。 |
| `void Fill(TElement value)` | Fills all elements of the tensor view with the specified value. / テンソルビューのすべての要素を指定した値で埋めます。 |
| `MatrixSpan<TElement> GetMatrix(int index)` | Returns a zero-copy writable view of matrix `index` (`Lengths[0] × Lengths[1]`). / 第 `index` 行列（`Lengths[0] × Lengths[1]`）を参照する書き込み可能なビューを返します。 |
| `VectorSpan<TElement> GetVector(int column, int index)` | Returns a zero-copy writable view of column `column` of matrix `index`. / 第 `index` 行列の第 `column` 列を参照する書き込み可能なビューを返します。 |
| `TElement[,,] ToArray()` | Copies the elements of this view into a new three-dimensional array preserving `[row, column, index]` indices. / `[row, column, index]` の添字を維持してこのビューの要素を新しい 3 次元配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the view shape and up to the leading 8 × 8 elements of each of the first 3 matrices. / ビューの形状と、先頭 3 個の行列それぞれの先頭 8 × 8 までの要素を含む文字列表現を返します。 |
| `Tensor<TElement> ToTensor()` | Copies the elements of this view into a new `Tensor`. / このビューの要素を新しい `Tensor` へコピーします。 |
| `bool TryGetContiguousSpan(out Span<TElement> span)` | Attempts to get the elements of this view as a single contiguous first-index-fastest `Span` without copying. / このビューの要素を、コピーせずに先頭軸が最も速く変化する順の 1 つの連続した `Span` として取得することを試みます。 |

**演算子**

`Tensor<TElement> operator +(TensorSpan<TElement> a, TensorSpan<TElement> b)` / `Tensor<TElement> operator /(TensorSpan<TElement> a, TElement scalar)` / `implicit operator ReadOnlyTensorSpan<TElement>(TensorSpan<TElement> view)` / `Tensor<TElement> operator *(TElement scalar, TensorSpan<TElement> a)` / `Tensor<TElement> operator *(TensorSpan<TElement> a, TElement scalar)` / `Tensor<TElement> operator *(TensorSpan<TElement> a, TensorSpan<TElement> b)` / `Tensor<TElement> operator -(TensorSpan<TElement> a, TensorSpan<TElement> b)` / `Tensor<TElement> operator -(TensorSpan<TElement> a)`

### `class Vector<T>`

Represents a dense one-dimensional numerical vector. / 1 次元の密ベクトルを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Vector(ReadOnlySpan<T> values)` | Initializes a new vector by copying the specified values. / 指定した値をコピーして新しいベクトルを初期化します。 |
| `Vector(int length)` | Initializes a new zero-filled vector of the specified length. / 指定した長さの零ベクトルを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `T this[int index] { get; set; }` | Gets or sets the element at the specified index. / 指定した位置の要素を取得または設定します。 |
| `VectorSpan<T> this[Range range] { get; }` | Gets a zero-copy writable view of the specified subrange of elements. / 指定した範囲の要素を参照する、コピーなしの書き込み可能な部分ベクトルビューを取得します。 |
| `int Length { get; }` | Gets the number of elements in the vector. / ベクトルの要素数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<T> AsMatrix(int rows, int columns)` | Reinterprets this vector as a column-major matrix sharing the same underlying storage. / 同じ格納領域を共有する列優先の行列としてこのベクトルを再解釈します。 |
| `Span<T> AsSpan()` | Returns a `Span` sharing the underlying contiguous storage. / 内部の連続した格納領域を共有する `Span` を返します。 |
| `VectorSpan<T> AsVectorSpan()` | Returns a writable `VectorSpan` view over the entire vector. / ベクトル全体を参照する書き込み可能な `VectorSpan` ビューを返します。 |
| `ReadOnlyMatrixSpan<T> Broadcast(int count)` | Returns a zero-copy read-only matrix view that broadcasts this vector as `count` columns. / このベクトルを `count` 本の列としてブロードキャストした、コピーなしの読み取り専用行列ビューを返します。 |
| `ReadOnlyMatrixSpan<T> BroadcastRows(int rows)` | Returns a zero-copy read-only matrix view that broadcasts this vector as `rows` rows. / このベクトルを `rows` 本の行としてブロードキャストした、コピーなしの読み取り専用行列ビューを返します。 |
| `Vector<T> Clone()` | Creates a deep copy of this vector with independent storage. / 独立した格納領域を持つこのベクトルの複製を作成します。 |
| `Vector<TTo> ConvertChecked<TTo>()` | Converts each element to `TTo` using checked numeric conversion (`CreateChecked`). / チェック付きの数値変換（`CreateChecked`）を用いて各要素を `TTo` に変換します。 |
| `static Vector<T> FromEnumerable(IEnumerable<T> values)` | Creates a new vector by copying the elements of the specified sequence in enumeration order. / 指定したシーケンスの要素を列挙順にコピーして新しいベクトルを作成します。 |
| `static Vector<T> Generate<TOperator>(int length)` | Creates a new vector whose elements are computed from their indices using a stateless operator: `result[i] = TOperator(i)`. / 状態を持たない演算子を用いて添字から各要素を計算した新しいベクトル（`result[i] = TOperator(i)`）を作成します。 |
| `static Vector<T> Generate<TOperator>(int length, TOperator op)` | Creates a new vector whose elements are computed from their indices using a stateful operator: `result[i] = op(i)`. / 状態を持つ演算子を用いて添字から各要素を計算した新しいベクトル（`result[i] = op(i)`）を作成します。 |
| `static Vector<T> Generate(int length, Func<int, T> op)` | Creates a new vector whose elements are computed from their indices using a delegate: `result[i] = op(i)`. / デリゲートを用いて添字から各要素を計算した新しいベクトル（`result[i] = op(i)`）を作成します。 |
| `Enumerator<T> GetEnumerator()` | Returns an enumerator that iterates through the elements of this vector without allocation. / このベクトルの要素をアロケーションなしで順に列挙する列挙子を返します。 |
| `T[] ToArray()` | Copies the elements of the vector to a new array. / ベクトルの要素を新しい配列へコピーします。 |
| `Matrix<T> ToMatrix(int rows, int columns)` | Copies the elements of this vector into a new column-major matrix with the specified dimensions. / このベクトルの要素を指定した形状の新しい列優先行列へコピーします。 |
| `string ToString()` | Returns a string representation containing the vector length and up to the leading 8 elements. / ベクトルの長さと先頭 8 個までの要素を含む文字列表現を返します。 |

**演算子**

`Vector<T> operator +(T scalar, Vector<T> x)` / `Vector<T> operator +(Vector<T> x, T scalar)` / `Vector<T> operator +(Vector<T> x, Vector<T> y)` / `Vector<T> operator /(Vector<T> x, T scalar)` / `explicit operator Vector<T>(T[] values)` / `explicit operator T[](Vector<T> vector)` / `implicit operator VectorSpan<T>(Vector<T> vector)` / `implicit operator ReadOnlyVectorSpan<T>(Vector<T> vector)` / `Vector<T> operator *(ReadOnlyMatrixSpan<T> a, Vector<T> x)` / `Vector<T> operator *(T scalar, Vector<T> x)` / `Vector<T> operator *(Vector<T> x, T scalar)` / `Vector<T> operator -(T scalar, Vector<T> x)` / `Vector<T> operator -(Vector<T> x, T scalar)` / `Vector<T> operator -(Vector<T> x, Vector<T> y)` / `Vector<T> operator -(Vector<T> x)`

### `readonly ref struct VectorSpan<T>`

Represents a zero-copy, strided writable view over a one-dimensional vector. / ストライド付きの 1 次元ベクトルを参照する、コピーなしの書き込み可能なビューを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `VectorSpan(Span<T> data)` | Initializes a writable view over a contiguous span of elements. / 連続した領域を参照する書き込み可能なビューを初期化します。 |
| `VectorSpan(Span<T> data, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Initializes a writable view over the specified span with explicit length and stride. / 長さとストライドを指定して領域を参照する書き込み可能なビューを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `T& this[int index] { get; }` | Gets a writable reference to the element at the specified index. / 指定した位置の要素への書き込み可能な参照を取得します。 |
| `VectorSpan<T> this[Range range] { get; }` | Gets a zero-copy writable view of the specified subrange. / 指定した範囲の部分ベクトルを参照する書き込み可能なビューを取得します。 |
| `Span<T> Data { get; }` | Gets a contiguous span from the first element through the last element, including any intervening elements outside the view. / 先頭要素から最終要素までの連続領域を取得します（ストライド間のビュー外要素も含みます）。 |
| `IntPtr FlattenedLength { get; }` | Gets the total number of elements. / 総要素数を取得します。 |
| `bool IsEmpty { get; }` | Gets a value indicating whether the view contains no elements. / ビューが空かどうかを示す値を取得します。 |
| `int Length { get; }` | Gets the number of elements in the vector view. / ベクトルビューの要素数を取得します。 |
| `ReadOnlySpan<IntPtr> Lengths { get; }` | Gets the shape `[Length]` of the view. / ビューの形状 `[Length]` を取得します。 |
| `int Rank { get; }` | Gets the number of dimensions, which is always 1. / 次元数（常に 1）を取得します。 |
| `ReadOnlySpan<IntPtr> Strides { get; }` | Gets the element stride of the view (0 when `Length` is 0 or 1). / 要素単位のストライドを取得します（`Length` が 0 または 1 の場合は 0）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyVectorSpan<T> AsReadOnly()` | Returns a read-only view over the same elements. / 同じ要素を参照する読み取り専用ビューを返します。 |
| `ReadOnlyMatrixSpan<T> Broadcast(int count)` | Returns a zero-copy read-only `Length × count` matrix view repeating this vector across `count` columns. / このベクトルを `count` 本の列として繰り返す、コピーなしの読み取り専用 `Length × count` 行列ビューを返します。 |
| `ReadOnlyMatrixSpan<T> BroadcastRows(int rows)` | Returns a zero-copy read-only `rows × Length` matrix view repeating this vector across `rows` rows. / このベクトルを `rows` 本の行として繰り返す、コピーなしの読み取り専用 `rows × Length` 行列ビューを返します。 |
| `void CopyTo(VectorSpan<T> destination)` | Copies the elements of this view into a destination view of the same length. / このビューの要素を同じ長さの出力先ビューへコピーします。 |
| `static VectorSpan<T> Create(ref T reference, ReadOnlySpan<IntPtr> lengths, ReadOnlySpan<IntPtr> strides)` | Creates a writable view from a reference to the first element, length, and stride. / 先頭要素への参照・長さ・ストライドから書き込み可能なビューを作成します。 |
| `void Fill(T value)` | Fills all elements of the vector view with the specified value. / ベクトルビューのすべての要素を指定した値で埋めます。 |
| `Enumerator<T> GetEnumerator()` | Returns an enumerator that iterates through the elements of this view in index order without allocation. / このビューの要素を添字順にアロケーションなしで列挙する列挙子を返します。 |
| `T[] ToArray()` | Copies the elements of this view into a new array. / このビューの要素を新しい配列へコピーします。 |
| `string ToString()` | Returns a string representation containing the view length and up to the leading 8 elements. / ビューの長さと先頭 8 個までの要素を含む文字列表現を返します。 |
| `Vector<T> ToVector()` | Copies the elements of this view into a new `Vector`. / このビューの要素を新しい `Vector` へコピーします。 |
| `bool TryGetContiguousSpan(out Span<T> span)` | Attempts to get the elements of this view as a single contiguous `Span` without copying. / このビューの要素を、コピーせずに 1 つの連続した `Span` として取得することを試みます。 |

**演算子**

`Vector<T> operator +(VectorSpan<T> x, VectorSpan<T> y)` / `Vector<T> operator /(VectorSpan<T> x, T scalar)` / `implicit operator VectorSpan<T>(Span<T> data)` / `implicit operator ReadOnlyVectorSpan<T>(VectorSpan<T> view)` / `Vector<T> operator *(ReadOnlyMatrixSpan<T> a, VectorSpan<T> x)` / `Vector<T> operator *(T scalar, VectorSpan<T> x)` / `Vector<T> operator *(VectorSpan<T> x, T scalar)` / `Vector<T> operator -(VectorSpan<T> x, VectorSpan<T> y)` / `Vector<T> operator -(VectorSpan<T> x)`

#### `ref struct VectorSpan<T>.Enumerator`

Enumerates the elements of a `VectorSpan` without allocation. / `VectorSpan` の要素をアロケーションなしで列挙する列挙子です。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `T& Current { get; }` | Gets a writable reference to the element at the current position of the enumerator. / 列挙子の現在位置にある要素への書き込み可能な参照を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `bool MoveNext()` | Advances the enumerator to the next element. / 列挙子を次の要素へ進めます。 |

## Tuna.Optimization

### `class FiniteDifferenceGradient`

Approximates the gradient of a value-only objective function using finite differences. / 値のみを返す目的関数に対し、有限差分で勾配を近似するラッパーです。

- 継承・実装: `IDifferentiableObjectiveFunction`, `IObjectiveFunction`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `FiniteDifferenceGradient(Func<ReadOnlyVectorSpan<double>, double> function, int dimension, ReadOnlySpan<double> lowerBounds = default, ReadOnlySpan<double> upperBounds = default)` | Initializes a new instance that approximates the gradient of a delegate objective function. / デリゲートで与えた目的関数の勾配を有限差分で近似するインスタンスを初期化します。 |
| `FiniteDifferenceGradient(IObjectiveFunction objective, int dimension, ReadOnlySpan<double> lowerBounds = default, ReadOnlySpan<double> upperBounds = default)` | Initializes a new instance that approximates the gradient of an `IObjectiveFunction`. / `IObjectiveFunction` の勾配を有限差分で近似するインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the number of variables. / 変数の数を取得します。 |
| `long FunctionEvaluations { get; }` | Gets the total number of evaluations performed on the wrapped objective, including value-only evaluations. / ラップした目的関数の評価回数（値のみの評価を含む）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the wrapped objective function at the specified point. / 指定した点でラップした目的関数を評価します。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x, VectorSpan<double> gradient)` | Evaluates the wrapped objective function at the specified point and writes its finite-difference gradient approximation. / 指定した点で目的関数を評価し、有限差分で近似した勾配を書き込みます。 |

### `static class GradientCheck`

Provides utilities for verifying analytic gradients against finite-difference approximations. / 解析勾配を有限差分近似と照合して検証するためのユーティリティを提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static double MaximumError<TObjective>(TObjective objective, ReadOnlySpan<double> x)` | Compares the analytic gradient of an objective function against a central finite-difference approximation at the specified point. / 指定した点で目的関数の解析勾配と中心差分近似を比較します。 |
| `static double MaximumError(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> objective, ReadOnlySpan<double> x)` | Compares the analytic gradient of a delegate objective function against a central finite-difference approximation at the specified point. / 指定した点でデリゲート目的関数の解析勾配と中心差分近似を比較します。 |

### `interface IDifferentiableObjectiveFunction`

Represents a differentiable objective function to minimize over ℝⁿ. / ℝⁿ 上で最小化する、勾配を計算できる目的関数を表します。

- 継承・実装: `IObjectiveFunction`

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(ReadOnlyVectorSpan<double> x, VectorSpan<double> gradient)` | Evaluates the objective function at the specified point and writes its gradient. / 指定した点で目的関数を評価し、勾配を書き込みます。 |

### `interface IObjectiveFunction`

Represents an objective function to minimize over ℝⁿ. / ℝⁿ 上で最小化する目的関数を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the objective function at the specified point. / 指定した点で目的関数を評価します。 |

### `class MinimizationResult`

Represents the result of a minimization run. / 最小化の実行結果を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool Converged { get; }` | Gets a value indicating whether minimization terminated by satisfying a convergence tolerance. / 収束許容誤差の条件を満たして終了したかどうかを取得します。 |
| `long Evaluations { get; }` | Gets the total number of objective evaluations. / 目的関数の評価回数を取得します。 |
| `double GradientNorm { get; }` | Gets the infinity norm of the gradient (or projected gradient for bound-constrained problems) at `Point`; for `Fista` the gradient mapping, and for `Gist` the stationarity residual. / `Point` における勾配（範囲制約付き問題では射影勾配）の最大ノルムを取得します。`Fista` では勾配写像の最大ノルム、`Gist` では停留残差です。 |
| `int Iterations { get; }` | Gets the number of completed iterations (accepted steps). / 反復回数（採用したステップ数）を取得します。 |
| `Vector<double> Point { get; }` | Gets a copy of the returned solution point. / 返される解の点のコピーを取得します。 |
| `MinimizationTermination Termination { get; }` | Gets the reason minimization terminated. / 終了理由を取得します。 |
| `double Value { get; }` | Gets the objective value at `Point`. / `Point` における目的関数値を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `string ToString()` | Returns a string containing the objective value, gradient norm, iteration and evaluation counts, and termination reason. / 目的関数値、勾配ノルム、反復回数、評価回数、および終了理由を含む文字列を返します。 |

### `enum MinimizationTermination`

Specifies the reason a gradient-based or proximal minimization terminated. / 勾配法または近接勾配法の終了理由を表します。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `None` | The optimizer has not terminated yet. / まだ終了していません。 |
| `GradientTolerance` | The infinity norm of the gradient (or projected gradient for bound-constrained problems) fell within tolerance. For proximal methods, the measured quantity is the gradient mapping (`Fista`) or the stationarity residual (`Gist`). / 勾配（範囲制約付き問題では射影勾配）の最大ノルムが許容誤差以下になりました。近接勾配法では、勾配写像の最大ノルム（`Fista`）または停留残差（`Gist`）で判定します。 |
| `FunctionTolerance` | The relative decrease in the objective value over one iteration fell within tolerance. / 1反復あたりの目的関数値の相対的な減少量が許容誤差以下になりました。 |
| `StepTolerance` | The step size between consecutive iterates fell within tolerance. / 1反復あたりの点の移動量が許容誤差以下になりました。 |
| `ResidualTolerance` | Both primal and dual residuals of ADMM fell within tolerance. / ADMM の主残差と双対残差がともに許容誤差以下になりました。 |
| `MaxIterations` | The maximum number of iterations was reached. / 反復回数が上限に達しました。 |
| `MaxEvaluations` | The maximum number of objective evaluations was reached. / 目的関数の評価回数が上限に達しました。 |
| `LineSearchFailed` | Line search failed to find a step length satisfying the acceptance conditions (including finite-precision stagnation or gradient inconsistency). / 直線探索が条件を満たすステップ幅を見つけられませんでした（有限精度での停滞や、勾配と関数値変化の不整合を含みます）。 |
| `NonFiniteValue` | An objective value, gradient, or intermediate evaluation was non-finite. / 目的関数値や勾配などの評価値が有限値ではありませんでした。 |

## Tuna.Optimization.Gradient

### `class Lbfgs`

Minimizes an unconstrained differentiable objective function using the L-BFGS method. / L-BFGS 法を用いて無制約の微分可能な目的関数を最小化します。

- 継承・実装: `LineSearchMinimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Lbfgs(int dimension, LbfgsOptions options = null)` | Initializes a new L-BFGS minimizer for the specified problem dimension. / 指定した次元に対する L-BFGS オプティマイザーを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int HistoryCount { get; }` | Gets the number of curvature pairs currently stored in history. / 現在履歴に保持している曲率ペアの数を取得します。 |
| `int HistorySize { get; }` | Gets the maximum number of curvature pairs retained in history. / 履歴に保持する曲率ペアの最大数 `m` を取得します。 |

### `class LbfgsB`

Minimizes a differentiable objective function subject to simple box bounds using the L-BFGS-B method. / L-BFGS-B 法を用いて上下限のボックス制約付き微分可能な目的関数を最小化します。

- 継承・実装: `LineSearchMinimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LbfgsB(ReadOnlySpan<double> lowerBounds, ReadOnlySpan<double> upperBounds, LbfgsOptions options = null)` | Initializes a new L-BFGS-B minimizer over the box `[lowerBounds[i], upperBounds[i]]`. / ボックス領域 `[lowerBounds[i], upperBounds[i]]` 上で最小化を行う L-BFGS-B オプティマイザーを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int HistoryCount { get; }` | Gets the number of curvature pairs currently stored in history. / 現在履歴に保持している曲率ペアの数を取得します。 |
| `int HistorySize { get; }` | Gets the maximum number of curvature pairs retained in history. / 履歴に保持する曲率ペアの最大数 `m` を取得します。 |
| `ReadOnlySpan<double> LowerBounds { get; }` | Gets the lower bounds for each variable. / 各変数の下限を取得します。 |
| `ReadOnlySpan<double> UpperBounds { get; }` | Gets the upper bounds for each variable. / 各変数の上限を取得します。 |

### `class LbfgsOptions`

Configures options for `Lbfgs` and `LbfgsB`. / `Lbfgs` および `LbfgsB` の設定オプションを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LbfgsOptions()` | Initializes a new instance with default L-BFGS / L-BFGS-B options. / 既定の L-BFGS / L-BFGS-B 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Curvature { get; set; }` | Gets the curvature coefficient η for the strong Wolfe condition `\|φ′(α)\| ≤ η\|φ′(0)\|`. / 直線探索の強 Wolfe 曲率条件 `\|φ′(α)\| ≤ η\|φ′(0)\|` の係数 η を取得します。 |
| `double FunctionTolerance { get; set; }` | Gets the convergence tolerance on the relative decrease in the objective value per iteration. / 1反復あたりの目的関数値の相対減少に対する収束許容誤差を取得します。 |
| `double GradientTolerance { get; set; }` | Gets the convergence tolerance on the infinity norm of the gradient (or projected gradient for `LbfgsB`). / 勾配（`LbfgsB` では射影勾配）の最大ノルムに対する収束許容誤差を取得します。 |
| `int HistorySize { get; set; }` | Gets the maximum number of curvature pairs `(s, y)` retained in history. / 履歴として保持する曲率ペア `(s, y)` の最大数 `m` を取得します。 |
| `long? MaxEvaluations { get; set; }` | Gets the optional maximum number of objective function evaluations. / 目的関数の評価回数の上限を取得します。 |
| `int MaxIterations { get; set; }` | Gets the maximum number of iterations. / 反復回数の上限を取得します。 |
| `int MaxLineSearchEvaluations { get; set; }` | Gets the maximum number of objective evaluations allowed in a single line search. / 1回の直線探索で許容する目的関数評価回数の上限を取得します。 |
| `double? StepTolerance { get; set; }` | Gets the optional convergence tolerance on the relative step size per iteration. / 1反復あたりの相対ステップ幅に対する収束許容誤差を取得します。 |
| `double SufficientDecrease { get; set; }` | Gets the sufficient decrease (Armijo) coefficient μ used by the line search. / 直線探索の十分減少（Armijo）条件の係数 μ を取得します。 |

### `abstract class LineSearchMinimizer`

Provides a base class for gradient-based minimizers using line search. / 勾配と直線探索を用いて目的関数を最小化するオプティマイザーの基底クラスです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the number of variables. / 変数の数を取得します。 |
| `long Evaluations { get; }` | Gets the total number of objective evaluations (calls to `Tell`). / 目的関数の評価回数（`Tell` の呼び出し回数）を取得します。 |
| `ReadOnlyVectorSpan<double> Gradient { get; }` | Gets the gradient at the current iterate. / 現在の反復点における勾配を取得します。 |
| `double GradientNorm { get; }` | Gets the infinity norm of the gradient (or projected gradient `x − P(x − ∇f)` for `LbfgsB`) at the current iterate. / 現在の反復点における勾配（`LbfgsB` では射影勾配 `x − P(x − ∇f)`）の最大ノルムを取得します。 |
| `bool IsFinished { get; }` | Gets a value indicating whether minimization has terminated. / 最小化が終了したかどうかを取得します。 |
| `int Iterations { get; }` | Gets the number of completed iterations (accepted steps). / 反復回数（採用したステップ数）を取得します。 |
| `ReadOnlyVectorSpan<double> Point { get; }` | Gets the current iterate. / 現在の反復点を取得します。 |
| `MinimizationTermination Termination { get; }` | Gets the reason minimization terminated. / 最小化の終了理由を取得します。 |
| `double Value { get; }` | Gets the objective value at the current iterate. / 現在の反復点における目的関数値を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `ReadOnlyVectorSpan<double> Ask()` | Returns the next trial point to evaluate. / 次に評価する試行点を取得します。 |
| `MinimizationResult GetResult()` | Gets a snapshot of the current minimization result. / 現在の最小化結果のスナップショットを取得します。 |
| `MinimizationResult Minimize(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> objective, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the specified delegate objective function starting from `initialPoint`. / 指定した初期点からデリゲート目的関数を最小化します。 |
| `MinimizationResult Minimize<TObjective>(TObjective objective, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the specified differentiable objective function starting from `initialPoint`. / 指定した初期点から微分可能な目的関数を最小化します。 |
| `void Start(ReadOnlySpan<double> initialPoint)` | Starts a new minimization run from the specified initial point. / 指定した初期点から新しい最小化を開始します。 |
| `void Tell(double value, ReadOnlyVectorSpan<double> gradient)` | Reports the objective value and gradient for the trial point returned by `Ask` and advances the solver. / `Ask` が返した試行点での目的関数値と勾配を報告し、探索を1ステップ進めます。 |

## Tuna.Optimization.Proximal

### `class Admm`

Minimizes the sum of convex functions `f(x) + g(z)` subject to `Dx = z` using ADMM. / ADMM を用いて制約 `Dx = z` の下で凸関数の和 `f(x) + g(z)` を最小化します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Admm(AdmmOptions options = null)` | Initializes a new ADMM solver with the specified options. / 指定した設定で ADMM ソルバーを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `AdmmResult Minimize<TF, TG>(TF f, TG g, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Solves the consensus-form problem `min f(x) + g(z)` subject to `x = z`. / 合意形式の最適化問題 `min f(x) + g(z)`（`x = z`）を解きます。 |
| `AdmmResult Minimize<TG>(IAdmmSubproblem f, TG g, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Solves the splitting-form problem `min f(x) + g(z)` subject to `Dx = z`. / 分割形式の最適化問題 `min f(x) + g(z)`（`Dx = z`）を解きます。 |

### `class AdmmOptions`

Configures options for `Admm`. / `Admm` の設定オプションを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdmmOptions()` | Initializes a new instance with default ADMM options. / 既定の ADMM 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double AbsoluteTolerance { get; set; }` | Gets the absolute residual stopping tolerance `ε_abs`. / 残差停止条件の絶対許容誤差 `ε_abs` を取得します。 |
| `bool AdaptivePenalty { get; set; }` | Gets a value indicating whether ρ is adaptively adjusted based on the primal-to-dual residual ratio. / 主残差と双対残差の比に応じて罰則係数 ρ を適応的に調整するかどうかを取得します。 |
| `int MaxIterations { get; set; }` | Gets the maximum number of iterations. / 反復回数の上限を取得します。 |
| `int MaxPenaltyUpdates { get; set; }` | Gets the maximum number of adaptive ρ updates allowed. / 罰則係数 ρ の適応更新回数の上限を取得します。 |
| `double OverRelaxation { get; set; }` | Gets the over-relaxation parameter α. / 過緩和係数 α を取得します。 |
| `double Penalty { get; set; }` | Gets the initial augmented Lagrangian penalty parameter ρ. / 拡張ラグランジュ法の罰則係数 ρ の初期値を取得します。 |
| `double PenaltyBalance { get; set; }` | Gets the residual ratio threshold μ triggering a ρ update. / 罰則係数 ρ を更新する残差比のしきい値 μ を取得します。 |
| `double PenaltyFactor { get; set; }` | Gets the multiplicative scaling factor τ applied when adjusting ρ. / 罰則係数 ρ の調整時に掛けたり割ったりする倍率 τ を取得します。 |
| `double RelativeTolerance { get; set; }` | Gets the relative residual stopping tolerance `ε_rel`. / 残差停止条件の相対許容誤差 `ε_rel` を取得します。 |

### `class AdmmResult`

Represents the result of an `Admm` minimization run. / `Admm` による最小化の実行結果を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool Converged { get; }` | Gets a value indicating whether ADMM terminated by satisfying the residual tolerances. / 残差の許容誤差を満たして収束したかどうかを取得します。 |
| `double DualResidual { get; }` | Gets the Euclidean norm of the dual residual `‖ρDᵀ(z − z_old)‖₂`. / 双対残差の L2 ノルム `‖ρDᵀ(z − z_old)‖₂` を取得します。 |
| `int Iterations { get; }` | Gets the number of completed iterations. / 完了した反復回数を取得します。 |
| `double Penalty { get; }` | Gets the final penalty parameter ρ. / 最終的な罰則係数 ρ を取得します。 |
| `double PrimalResidual { get; }` | Gets the Euclidean norm of the primal residual `‖Dx − z‖₂` (or `‖x − z‖₂` in consensus form). / 主残差の L2 ノルム `‖Dx − z‖₂`（合意形式では `‖x − z‖₂`）を取得します。 |
| `Vector<double> ScaledDual { get; }` | Gets a copy of the final scaled dual variable `u = y / ρ` (the Lagrange multiplier is `ρu`). / 最終スケール化双対変数 `u = y / ρ` のコピーを取得します（ラグランジュ乗数は `ρu`）。 |
| `MinimizationTermination Termination { get; }` | Gets the termination reason (`ResidualTolerance`, `MaxIterations`, or `NonFiniteValue`). / 終了理由（`ResidualTolerance`、`MaxIterations`、または `NonFiniteValue`）を取得します。 |
| `double Value { get; }` | Gets the composite objective value `f(x) + g(z)`. / 複合目的関数値 `f(x) + g(z)` を取得します。 |
| `Vector<double> X { get; }` | Gets a copy of the final primal iterate `x`. / 最終主変数 `x` のコピーを取得します。 |
| `Vector<double> Z { get; }` | Gets a copy of the final split variable `z`, which lies in the domain of `g` as the output of its proximal operator. / 最終分割変数 `z` のコピーを取得します（`g` の近接写像の出力のため `g` の定義域内に属します）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `string ToString()` | Returns a string containing the objective value, residuals, penalty parameter, iteration count, and termination reason. / 目的関数値、残差、罰則係数、反復回数、および終了理由を含む文字列を返します。 |

### `class BoxConstraint`

Represents the indicator function of a box constraint `{x | l ≤ x ≤ u}`. / ボックス制約 `{x | l ≤ x ≤ u}` の指示関数を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `BoxConstraint(ReadOnlySpan<double> lowerBounds, ReadOnlySpan<double> upperBounds)` | Initializes a box constraint from componentwise lower and upper bounds. / 成分ごとの下限および上限からボックス制約を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlySpan<double> LowerBounds { get; }` | Gets the lower bounds for each component. / 各成分の下限を取得します。 |
| `ReadOnlySpan<double> UpperBounds { get; }` | Gets the upper bounds for each component. / 各成分の上限を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class CappedL1Penalty`

Represents the capped L1 penalty `h(x) = λ Σ min(|xᵢ|, θ)` (Zhang 2010). / Capped L1 罰則 `h(x) = λ Σ min(|xᵢ|, θ)` を表します（Zhang 2010）。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `CappedL1Penalty(double lambda, double theta)` | Initializes a capped L1 penalty with the specified regularization strength and cap. / 指定した正則化係数と上限で Capped L1 罰則を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool IsConvex { get; }` | Gets a value indicating whether `h` is convex. / `h` が凸関数かどうかを取得します。 |
| `double Lambda { get; }` | Gets the regularization strength λ. / 正則化係数 λ を取得します。 |
| `double Theta { get; }` | Gets the cap θ. / 上限 θ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class ElasticNetPenalty`

Represents the elastic net penalty `h(x) = λ₁‖x‖₁ + (λ₂/2)‖x‖₂²`. / Elastic Net 罰則 `h(x) = λ₁‖x‖₁ + (λ₂/2)‖x‖₂²` を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ElasticNetPenalty(double l1, double l2)` | Initializes an elastic net penalty with the specified L1 and squared-L2 coefficients. / 指定した L1 係数および L2 二乗係数で Elastic Net 罰則を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double L1 { get; }` | Gets the L1 coefficient λ₁. / L1 係数 λ₁ を取得します。 |
| `double L2 { get; }` | Gets the squared-L2 coefficient λ₂. / L2 二乗係数 λ₂ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class Fista`

Minimizes the sum of a smooth convex function and a proximable convex function using FISTA. / FISTA を用いて、滑らかな凸関数と近接写像を持つ凸関数の和を最小化します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Fista(FistaOptions options = null)` | Initializes a new FISTA solver with the specified options. / 指定した設定で FISTA ソルバーを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double LastStep { get; }` | Gets the final step size `t` used in the most recent call to `Minimize` (`1/t` estimates the Lipschitz constant). / 直近の `Minimize` 呼び出しで使用した最終ステップ幅 `t`（`1/t` がリプシッツ定数の推定値）を取得します。 |
| `int Restarts { get; }` | Gets the number of adaptive momentum restarts performed in the most recent call to `Minimize`. / 直近の `Minimize` 呼び出しで行われた適応的再始動の回数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MinimizationResult Minimize<TSmooth, TProximal>(TSmooth smooth, TProximal proximal, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the composite objective `f(x) + h(x)`. / 複合目的関数 `f(x) + h(x)` を最小化します。 |
| `MinimizationResult Minimize<TProximal>(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> smooth, TProximal proximal, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the composite objective `f(x) + h(x)` using a delegate for the smooth term. / 滑らかな項をデリゲートで指定して複合目的関数 `f(x) + h(x)` を最小化します。 |

### `class FistaOptions`

Configures options for `Fista`. / `Fista` の設定オプションを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `FistaOptions()` | Initializes a new instance with default FISTA options. / 既定の FISTA 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool AdaptiveRestart { get; set; }` | Gets a value indicating whether gradient-based adaptive momentum restart (O'Donoghue & Candès 2015) is enabled. / 勾配に基づく適応的再始動（O'Donoghue & Candès 2015）を有効にするかどうかを取得します。 |
| `double BacktrackingFactor { get; set; }` | Gets the multiplicative step-size shrinkage factor used during backtracking. / バックトラッキング時にステップ幅へ掛ける縮小倍率を取得します。 |
| `double GradientTolerance { get; set; }` | Gets the convergence tolerance on the infinity norm of the gradient mapping `(y − x⁺) / t`. / 勾配写像 `(y − x⁺) / t` の最大ノルムに対する収束許容誤差を取得します。 |
| `double? InitialStep { get; set; }` | Gets the optional initial proximal gradient step size. / 近接勾配法の初期ステップ幅を取得します。 |
| `long? MaxEvaluations { get; set; }` | Gets the optional maximum number of evaluations of the smooth term. / 滑らかな項の評価回数の上限を取得します。 |
| `int MaxIterations { get; set; }` | Gets the maximum number of iterations. / 反復回数の上限を取得します。 |

### `class Gist`

Minimizes the sum of a smooth function and a proximable function, either of which may be nonconvex, using GIST (Gong et al. 2013). / GIST（Gong et al. 2013）を用いて、滑らかな関数と近接写像を持つ関数の和を最小化します。どちらの項も非凸で構いません。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Gist(GistOptions options = null)` | Initializes a new GIST solver with the specified options. / 指定した設定で GIST ソルバーを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MinimizationResult Minimize<TSmooth, TProximal>(TSmooth smooth, TProximal proximal, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the composite objective `F(x) = f(x) + h(x)`. / 複合目的関数 `F(x) = f(x) + h(x)` を最小化します。 |
| `MinimizationResult Minimize<TProximal>(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> smooth, TProximal proximal, ReadOnlySpan<double> initialPoint, CancellationToken cancellationToken = default)` | Minimizes the composite objective `F(x) = f(x) + h(x)` using a delegate for the smooth term. / 滑らかな項をデリゲートで指定して複合目的関数 `F(x) = f(x) + h(x)` を最小化します。 |

### `class GistOptions`

Configures options for `Gist`. / `Gist` の設定オプションを表します。

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `GistOptions()` | Initializes a new instance with default GIST options. / 既定の GIST 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double BacktrackingFactor { get; set; }` | Gets the multiplicative step-size shrinkage factor used during backtracking. / バックトラッキング時にステップ幅へ掛ける縮小倍率を取得します。 |
| `double GradientTolerance { get; set; }` | Gets the convergence tolerance on the stationarity residual at the new point `x⁺`. / 新しい点 `x⁺` における停留残差の収束許容誤差を取得します。 |
| `double? InitialStep { get; set; }` | Gets the optional step size of the first iteration. / 最初の反復のステップ幅を取得します。 |
| `long? MaxEvaluations { get; set; }` | Gets the optional maximum number of evaluations of the smooth term. / 滑らかな項の評価回数の上限を取得します。 |
| `int MaxIterations { get; set; }` | Gets the maximum number of iterations. / 反復回数の上限を取得します。 |
| `double MaxStep { get; set; }` | Gets the upper bound of the Barzilai–Borwein step size. / Barzilai–Borwein ステップ幅の上限を取得します。 |
| `double MinStep { get; set; }` | Gets the lower bound of the step size; the line search fails when backtracking would go below it. / ステップ幅の下限を取得します。バックトラッキングでこれを下回る場合、直線探索は失敗します。 |
| `int NonmonotoneMemory { get; set; }` | Gets the number of recent composite objective values whose maximum is the reference value `F_ref` of the nonmonotone line search. / 非単調直線探索の参照値 `F_ref` として最大値を取る、直近の複合目的関数値の個数を取得します。 |
| `double SufficientDecrease { get; set; }` | Gets the sufficient decrease parameter σ of the Armijo condition `F(x⁺) ≤ F_ref − σ‖x⁺ − x‖² / (2t)`. / Armijo 条件 `F(x⁺) ≤ F_ref − σ‖x⁺ − x‖² / (2t)` の十分減少パラメータ σ を取得します。 |

### `class GroupLassoPenalty`

Represents the group lasso penalty over contiguous variable groups `h(x) = λ Σ_g √|g| ‖x_g‖₂`. / 連続する変数グループに対するグループ Lasso 罰則 `h(x) = λ Σ_g √|g| ‖x_g‖₂` を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `GroupLassoPenalty(double lambda, ReadOnlySpan<int> groupSizes)` | Initializes a group lasso penalty with contiguous groups of the specified sizes. / 先頭から順に指定したサイズで分割したグループに対するグループ Lasso 罰則を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int GroupCount { get; }` | Gets the number of groups. / グループ数を取得します。 |
| `double Lambda { get; }` | Gets the regularization strength λ. / 正則化係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `interface IAdmmSubproblem`

Represents the `x`-update subproblem `argmin_x [f(x) + (ρ/2)‖Dx − c‖²]` and linear coupling `D` (`p × n`) for splitting-form ADMM `f(x) + g(Dx)`. / 分割形式 ADMM `f(x) + g(Dx)` における `x` 更新部分問題 `argmin_x [f(x) + (ρ/2)‖Dx − c‖²]` と線形写像 `D`（`p × n`）を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int ConstraintCount { get; }` | Gets the dimension `p` of `z = Dx` (the number of rows of `D`). / 分割変数 `z = Dx` の次元 `p`（`D` の行数）を取得します。 |
| `int Dimension { get; }` | Gets the dimension `n` of the primal variable `x`. / 主変数 `x` の次元 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates `f(x)`. / `f(x)` を評価します。 |
| `void Multiply(ReadOnlyVectorSpan<double> x, VectorSpan<double> result)` | Computes `result = Dx`. / `result = Dx` を計算します。 |
| `void MultiplyTransposed(ReadOnlyVectorSpan<double> y, VectorSpan<double> result)` | Computes `result = Dᵀy`. / `result = Dᵀy` を計算します。 |
| `void Solve(ReadOnlyVectorSpan<double> target, double penalty, VectorSpan<double> x)` | Solves `argmin_x [f(x) + (ρ/2)‖Dx − target‖²]` and writes the solution to `x`. / `argmin_x [f(x) + (ρ/2)‖Dx − target‖²]` を解き、解を `x` に書き込みます。 |

### `interface IProximalOperator`

Represents a function `h` with a computable proximal operator, including convex functions, indicator functions of convex sets, and nonconvex penalties. / 近接写像を計算できる関数 `h`（凸関数、凸集合の指示関数、および非凸罰則を含む）を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool IsConvex { get; }` | Gets a value indicating whether `h` is convex. / `h` が凸関数かどうかを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class L1BallConstraint`

Represents the indicator function of the L1 ball `{x | ‖x‖₁ ≤ r}`. / L1 球 `{x | ‖x‖₁ ≤ r}` の指示関数を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `L1BallConstraint(double radius)` | Initializes an L1 ball constraint with the specified radius. / 指定した半径の L1 球制約を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Radius { get; }` | Gets the radius `r` of the L1 ball. / L1 球の半径 `r` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class L1Penalty`

Represents the (optionally weighted) L1 norm penalty `h(x) = λ Σ wᵢ|xᵢ|`. / L1 ノルム罰則 `h(x) = λ Σ wᵢ|xᵢ|` を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `L1Penalty(double lambda)` | Initializes an unweighted L1 penalty with uniform weight `lambda`. / すべての成分に共通の係数 `lambda` を適用する L1 罰則を初期化します。 |
| `L1Penalty(double lambda, ReadOnlySpan<double> weights)` | Initializes a weighted L1 penalty with componentwise weights `λwᵢ`. / 成分ごとの重み `λwᵢ` を持つ L1 罰則を初期化します。変数の次元は重みベクトルの長さで固定されます。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Lambda { get; }` | Gets the global regularization strength λ. / 全体の正則化係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class L2BallConstraint`

Represents the indicator function of the origin-centered L2 ball `{x | ‖x‖₂ ≤ r}`. / 原点を中心とする半径 `r` の L2 球 `{x | ‖x‖₂ ≤ r}` の指示関数を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `L2BallConstraint(double radius)` | Initializes an L2 ball constraint with the specified radius. / 指定した半径の L2 球制約を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Radius { get; }` | Gets the radius `r` of the L2 ball. / L2 球の半径 `r` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class L2NormPenalty`

Represents the unsquared L2 norm penalty `h(x) = λ‖x‖₂`. / 二乗しない L2 ノルム罰則 `h(x) = λ‖x‖₂` を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `L2NormPenalty(double lambda)` | Initializes an L2 norm penalty with coefficient `lambda`. / 指定した係数 `lambda` で L2 ノルム罰則を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Lambda { get; }` | Gets the regularization strength λ. / 正則化係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class LeastSquaresObjective`

Represents the least-squares objective `f(x) = ½‖Ax − b‖²`, usable as both a differentiable objective (for `Fista`) and a proximal operator (for `Admm`). / 最小二乗目的関数 `f(x) = ½‖Ax − b‖²` を表します。微分可能な目的関数（`Fista` の滑らかな項）としても、近接写像（`Admm` の項）としても利用できます。

- 継承・実装: `IDifferentiableObjectiveFunction`, `IObjectiveFunction`, `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LeastSquaresObjective(Matrix<double> a, ReadOnlyVectorSpan<double> b)` | Initializes a least-squares objective `½‖Ax − b‖²`. / 最小二乗目的関数 `½‖Ax − b‖²` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the number of variables `n`. / 変数の数 `n` を取得します。 |
| `int Rows { get; }` | Gets the number of rows `m` of the matrix `A`. / 行列 `A` の行数 `m` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates `½‖Ax − b‖²` at `x`. / `x` における `½‖Ax − b‖²` を評価します。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x, VectorSpan<double> gradient)` | Evaluates `½‖Ax − b‖²` and writes its gradient `Aᵀ(Ax − b)` to `gradient`. / `½‖Ax − b‖²` を評価し、勾配 `Aᵀ(Ax − b)` を `gradient` に書き込みます。 |

### `class McpPenalty`

Represents the minimax concave penalty (MCP) `h(x) = Σ ρ(|xᵢ|)` with `ρ(z) = λz − z² / (2γ)` for `z ≤ γλ` and `γλ² / 2` otherwise (Zhang 2010). / Minimax Concave Penalty（MCP）`h(x) = Σ ρ(|xᵢ|)` を表します。`z ≤ γλ` で `ρ(z) = λz − z² / (2γ)`、それ以外で `γλ² / 2` です（Zhang 2010）。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `McpPenalty(double lambda, double gamma)` | Initializes a minimax concave penalty with the specified regularization strength and concavity. / 指定した正則化係数と凹性パラメータで MCP を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Gamma { get; }` | Gets the concavity parameter γ. / 凹性パラメータ γ を取得します。 |
| `bool IsConvex { get; }` | Gets a value indicating whether `h` is convex. / `h` が凸関数かどうかを取得します。 |
| `double Lambda { get; }` | Gets the regularization strength λ. / 正則化係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class NonNegativeConstraint`

Represents the indicator function of the non-negative orthant `{x | x ≥ 0}`. / 非負象限 `{x | x ≥ 0}` の指示関数を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `NonNegativeConstraint()` | Initializes a new instance of the `NonNegativeConstraint` class. / `NonNegativeConstraint` の新しいインスタンスを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class QuadraticAdmmSubproblem`

Represents a splitting-form ADMM subproblem for the quadratic term `f(x) = ½xᵀPx + qᵀx + c`. / 二次形式 `f(x) = ½xᵀPx + qᵀx + c` に対する分割形式 ADMM の部分問題を表します。

- 継承・実装: `IAdmmSubproblem`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `QuadraticAdmmSubproblem(Matrix<double> p, ReadOnlyVectorSpan<double> q, Matrix<double> d, double constant = 0)` | Initializes a quadratic ADMM subproblem for `½xᵀPx + qᵀx + c` with linear operator `D`. / 二次形式 `½xᵀPx + qᵀx + c` と線形写像 `D` から ADMM 部分問題を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int ConstraintCount { get; }` | Gets the dimension `p` of `z = Dx` (the number of rows of `D`). / 分割変数 `z = Dx` の次元 `p`（`D` の行数）を取得します。 |
| `int Dimension { get; }` | Gets the dimension `n` of the primal variable `x`. / 主変数 `x` の次元 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates `f(x)`. / `f(x)` を評価します。 |
| `static QuadraticAdmmSubproblem LeastSquares(Matrix<double> a, ReadOnlyVectorSpan<double> b, Matrix<double> d)` | Creates a quadratic ADMM subproblem for the least-squares term `½‖Ax − b‖²`. / 最小二乗項 `½‖Ax − b‖²` に対応する ADMM 部分問題（`P = AᵀA`、`q = −Aᵀb`、`c = ½‖b‖²`）を生成します。 |
| `void Multiply(ReadOnlyVectorSpan<double> x, VectorSpan<double> result)` | Computes `result = Dx`. / `result = Dx` を計算します。 |
| `void MultiplyTransposed(ReadOnlyVectorSpan<double> y, VectorSpan<double> result)` | Computes `result = Dᵀy`. / `result = Dᵀy` を計算します。 |
| `void Solve(ReadOnlyVectorSpan<double> target, double penalty, VectorSpan<double> x)` | Solves `argmin_x [f(x) + (ρ/2)‖Dx − target‖²]` and writes the solution to `x`. / `argmin_x [f(x) + (ρ/2)‖Dx − target‖²]` を解き、解を `x` に書き込みます。 |

### `class QuadraticObjective`

Represents the convex quadratic objective `f(x) = ½xᵀPx + qᵀx + c` for symmetric positive semidefinite `P`, usable as both a differentiable objective and a proximal operator. / 対称半正定値行列 `P` に対する二次形式目的関数 `f(x) = ½xᵀPx + qᵀx + c` を表します。微分可能な目的関数としても近接写像としても利用できます。

- 継承・実装: `IDifferentiableObjectiveFunction`, `IObjectiveFunction`, `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `QuadraticObjective(Matrix<double> p, ReadOnlyVectorSpan<double> q, double constant = 0)` | Initializes a quadratic objective `½xᵀPx + qᵀx + c`. / 二次形式目的関数 `½xᵀPx + qᵀx + c` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the number of variables `n`. / 変数の数 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates `½xᵀPx + qᵀx + c` at `x`. / `x` における `½xᵀPx + qᵀx + c` を評価します。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x, VectorSpan<double> gradient)` | Evaluates `½xᵀPx + qᵀx + c` and writes its gradient `Px + q` to `gradient`. / `½xᵀPx + qᵀx + c` を評価し、勾配 `Px + q` を `gradient` に書き込みます。 |

### `class ScadPenalty`

Represents the smoothly clipped absolute deviation (SCAD) penalty `h(x) = Σ ρ(|xᵢ|)` (Fan & Li 2001). / SCAD（Smoothly Clipped Absolute Deviation）罰則 `h(x) = Σ ρ(|xᵢ|)` を表します（Fan & Li 2001）。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ScadPenalty(double lambda, double a)` | Initializes a SCAD penalty with the specified regularization strength and shape parameter. / 指定した正則化係数と形状パラメータで SCAD 罰則を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double A { get; }` | Gets the shape parameter `a`. / 形状パラメータ `a` を取得します。 |
| `bool IsConvex { get; }` | Gets a value indicating whether `h` is convex. / `h` が凸関数かどうかを取得します。 |
| `double Lambda { get; }` | Gets the regularization strength λ. / 正則化係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class SimplexConstraint`

Represents the indicator function of the simplex `{x | x ≥ 0, Σx = s}`. / 単体 `{x | x ≥ 0, Σx = s}` の指示関数を表します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `SimplexConstraint(double total = 1)` | Initializes a simplex constraint with the specified coordinate sum. / 指定した総和の単体制約を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Total { get; }` | Gets the target sum `s` of the simplex coordinates. / 単体の成分総和 `s` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

### `class ZeroFunction`

Represents the identically zero function, whose proximal operator is the identity mapping. / 恒等的に 0 を返す関数を表します（近接写像は恒等写像です）。ADMM で一方の項が存在しない場合などに使用します。

- 継承・実装: `IProximalOperator`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ZeroFunction()` | Initializes a new instance of the `ZeroFunction` class. / `ZeroFunction` の新しいインスタンスを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Apply(ReadOnlyVectorSpan<double> v, double step, VectorSpan<double> destination)` | Computes `prox_{step·h}(v)` and writes the result to `destination`. / `prox_{step·h}(v)` を計算し、`destination` に書き込みます。 |
| `double Evaluate(ReadOnlyVectorSpan<double> x)` | Evaluates the function `h` at the specified point. / 指定した点で関数 `h` を評価します。 |

## Tuna.Optimization.Stochastic

### `class AdaGrad`

Implements the diagonal AdaGrad optimizer. / 対角型 AdaGrad オプティマイザーです。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaGrad(int dimension, AdaGradOptions options = null)` | Initializes a new `AdaGrad` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `AdaGrad` オプティマイザーを初期化します。 |

### `class AdaGrad<T>`

Updates a parameter set with the AdaGrad optimizer. / AdaGrad でパラメーター一式を更新します。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaGrad(ParameterSet<T> parameters, AdaGradOptions options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

### `class AdaGradOptions`

Configures options for `AdaGrad` (default learning rate 0.01). / `AdaGrad` の設定オプションを表します（基準学習率の既定値は 0.01）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaGradOptions()` | Initializes a new instance with default AdaGrad options. / 既定の AdaGrad 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Epsilon { get; set; }` | Gets the numerical stability constant ε added to the denominator. / 分母に加算する数値安定化定数 ε を取得します。 |
| `double InitialAccumulator { get; set; }` | Gets the initial value of the squared-gradient accumulator. / 勾配二乗和アキュムレーターの初期値を取得します。 |

### `class AdaMax`

Implements the AdaMax optimizer, an infinity-norm variant of Adam. / Adam の 2 次モーメントを無限大ノルムに置き換えた AdaMax オプティマイザーです。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaMax(int dimension, AdaMaxOptions options = null)` | Initializes a new `AdaMax` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `AdaMax` オプティマイザーを初期化します。 |

### `class AdaMax<T>`

Updates a parameter set with the AdaMax optimizer. / AdaMax でパラメーター一式を更新します。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaMax(ParameterSet<T> parameters, AdaMaxOptions options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

### `class AdaMaxOptions`

Configures options for `AdaMax` (default learning rate 0.002). / `AdaMax` の設定オプションを表します（基準学習率の既定値は 0.002）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdaMaxOptions()` | Initializes a new instance with default AdaMax options. / 既定の AdaMax 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Beta1 { get; set; }` | Gets the exponential decay rate β₁ for the first-moment estimate. / 1次モーメント推定の指数移動平均係数 β₁ を取得します。 |
| `double Beta2 { get; set; }` | Gets the exponential decay rate β₂ for the infinity-norm estimate. / 無限大ノルム推定の指数減衰係数 β₂ を取得します。 |

### `class Adam`

Implements the Adam optimizer, supporting AMSGrad and decoupled weight decay (AdamW). / Adam オプティマイザーです（AMSGrad および切り離した重み減衰による AdamW に対応）。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Adam(int dimension, AdamOptions options = null)` | Initializes a new `Adam` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `Adam` オプティマイザーを初期化します。 |

### `class Adam<T>`

Updates a parameter set with Adam, including optional AMSGrad or decoupled weight decay. / Adam でパラメーター一式を更新します。AMSGrad と切り離し重み減衰も使用できます。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Adam(ParameterSet<T> parameters, AdamOptions options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

### `class AdamOptions`

Configures options for `Adam` (default learning rate 0.001). / `Adam` の設定オプションを表します（基準学習率の既定値は 0.001）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `AdamOptions()` | Initializes a new instance with default Adam options. / 既定の Adam 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool Amsgrad { get; set; }` | Gets a value indicating whether to use the AMSGrad variant (maintaining the running maximum of the second moment). / 2次モーメントのこれまでの最大値を分母に使用する AMSGrad バリアントを有効にするかどうかを取得します。 |
| `double Beta1 { get; set; }` | Gets the exponential decay rate β₁ for the first-moment estimate. / 1次モーメント推定の指数移動平均係数 β₁ を取得します。 |
| `double Beta2 { get; set; }` | Gets the exponential decay rate β₂ for the second-moment estimate. / 2次モーメント推定の指数移動平均係数 β₂ を取得します。 |
| `double Epsilon { get; set; }` | Gets the numerical stability constant ε added to the denominator. / 分母に加算する数値安定化定数 ε を取得します。 |

### `class CosineAnnealingSchedule`

Implements a cosine annealing learning-rate schedule, optionally with periodic restarts. / 余弦曲線に沿って学習率を減衰させるコサインアニーリングスケジュールを表します（周期的リスタートにも対応）。

- 継承・実装: `ILearningRateSchedule`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `CosineAnnealingSchedule(long period, double minimumMultiplier = 0, bool restart = false)` | Initializes a cosine annealing schedule. / コサインアニーリングスケジュールを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double MinimumMultiplier { get; }` | Gets the minimum learning-rate multiplier. / 最小倍率を取得します。 |
| `long Period { get; }` | Gets the decay period in update steps. / 減衰周期のステップ数を取得します。 |
| `bool Restart { get; }` | Gets a value indicating whether the schedule restarts every `Period` steps. / `Period` ステップごとに倍率を 1 に戻すかどうかを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

### `class ExponentialDecaySchedule`

Implements a continuous exponential decay learning-rate schedule `r^(t / s)`. / 連続的な指数減衰スケジュール `r^(t / s)` を表します（`s` 回の更新で倍率 `r`）。

- 継承・実装: `ILearningRateSchedule`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ExponentialDecaySchedule(double rate, long decaySteps = 1)` | Initializes an exponential decay schedule. / 指数減衰スケジュールを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `long DecaySteps { get; }` | Gets the number of updates corresponding to `Rate`. / 倍率 `Rate` に対応する更新回数を取得します。 |
| `double Rate { get; }` | Gets the decay multiplier applied per `DecaySteps` updates. / `DecaySteps` 回の更新ごとに掛かる倍率を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

### `interface ILearningRateSchedule`

Represents a learning-rate schedule that returns a multiplier for the base learning rate at each update step. / 各更新ステップにおいて基準学習率に掛ける倍率を返す学習率スケジュールを表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

### `class InverseTimeDecaySchedule`

Implements an inverse-time decay learning-rate schedule `1 / (1 + λt)`. / 時間に反比例して減衰する学習率スケジュール `1 / (1 + λt)` を表します。

- 継承・実装: `ILearningRateSchedule`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `InverseTimeDecaySchedule(double decay)` | Initializes an inverse-time decay schedule. / 逆時間減衰スケジュールを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Decay { get; }` | Gets the decay coefficient λ. / 減衰係数 λ を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

### `class LinearWarmupSchedule`

Implements linear warmup `(t + 1) / W` over the first `W` steps, followed by an optional schedule. / 最初の `W` ステップで倍率を `(t + 1) / W` と線形に 1 まで立ち上げ、その後は指定したスケジュールに従うウォームアップスケジュールを表します。

- 継承・実装: `ILearningRateSchedule`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LinearWarmupSchedule(long warmupSteps, ILearningRateSchedule after = null)` | Initializes a linear warmup schedule. / 線形ウォームアップスケジュールを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ILearningRateSchedule After { get; }` | Gets the schedule applied after warmup completes, or `null` for constant multiplier 1. / ウォームアップ完了後に適用されるスケジュール（未指定時は `null`）を取得します。 |
| `long WarmupSteps { get; }` | Gets the number of linear warmup steps. / ウォームアップのステップ数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

### `class NAdam`

Implements the NAdam optimizer (Adam with Nesterov momentum and constant `β₁`). / Nesterov モーメンタムを組み込んだ NAdam オプティマイザーです（モーメンタム係数 `β₁` は一定）。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `NAdam(int dimension, NAdamOptions options = null)` | Initializes a new `NAdam` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `NAdam` オプティマイザーを初期化します。 |

### `class NAdam<T>`

Updates a parameter set with the NAdam optimizer. / NAdam でパラメーター一式を更新します。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `NAdam(ParameterSet<T> parameters, NAdamOptions options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

### `class NAdamOptions`

Configures options for `NAdam` (default learning rate 0.002). / `NAdam` の設定オプションを表します（基準学習率の既定値は 0.002）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `NAdamOptions()` | Initializes a new instance with default NAdam options. / 既定の NAdam 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Beta1 { get; set; }` | Gets the exponential decay rate β₁ for the first-moment estimate. / 1次モーメント推定の指数移動平均係数 β₁ を取得します。 |
| `double Beta2 { get; set; }` | Gets the exponential decay rate β₂ for the second-moment estimate. / 2次モーメント推定の指数移動平均係数 β₂ を取得します。 |
| `double Epsilon { get; set; }` | Gets the numerical stability constant ε added to the denominator. / 分母に加算する数値安定化定数 ε を取得します。 |

### `class RmsProp`

Implements the RMSProp optimizer with optional centering and momentum. / 中心化およびモーメンタムに対応した RMSProp オプティマイザーです。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `RmsProp(int dimension, RmsPropOptions options = null)` | Initializes a new `RmsProp` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `RmsProp` オプティマイザーを初期化します。 |

### `class RmsProp<T>`

Updates a parameter set with RMSProp, with optional centering and momentum. / RMSProp でパラメーター一式を更新します。中心化とモーメンタムも使用できます。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `RmsProp(ParameterSet<T> parameters, RmsPropOptions options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

### `class RmsPropOptions`

Configures options for `RmsProp` (default learning rate 0.001). / `RmsProp` の設定オプションを表します（基準学習率の既定値は 0.001）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `RmsPropOptions()` | Initializes a new instance with default RMSProp options. / 既定の RMSProp 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool Centered { get; set; }` | Gets a value indicating whether to use centered RMSProp (normalizing by the estimated variance `s − m²`). / 勾配の移動平均を引いた分散推定値 `s − m²` で正規化する中心化 RMSProp を使用するかどうかを取得します。 |
| `double Decay { get; set; }` | Gets the exponential moving average decay factor ρ for squared gradients. / 勾配二乗の指数移動平均係数 ρ を取得します。 |
| `double Epsilon { get; set; }` | Gets the numerical stability constant ε added to the denominator. / 分母に加算する数値安定化定数 ε を取得します。 |
| `double Momentum { get; set; }` | Gets the momentum coefficient μ. / モーメンタム係数 μ を取得します。 |

### `class StepDecaySchedule`

Implements a step decay learning-rate schedule `γ^⌊t / s⌋`. / 一定間隔ごとに倍率を掛けるステップ減衰スケジュール `γ^⌊t / s⌋` を表します。

- 継承・実装: `ILearningRateSchedule`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `StepDecaySchedule(long stepSize, double factor)` | Initializes a step decay schedule. / ステップ減衰スケジュールを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Factor { get; }` | Gets the decay factor applied at each interval. / 間隔ごとに掛ける倍率を取得します。 |
| `long StepSize { get; }` | Gets the number of steps between multiplier drops. / 倍率を減衰させる間隔を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Multiplier(long step)` | Computes the learning-rate multiplier for the specified update step. / 指定した更新ステップにおける学習率の倍率を計算します。 |

### `class StochasticGradientDescent`

Implements stochastic gradient descent (SGD) with optional classical or Nesterov momentum. / モーメンタム（Polyak 型および Nesterov 型）に対応した確率的勾配降下法（SGD）オプティマイザーです。

- 継承・実装: `StochasticGradientOptimizer`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `StochasticGradientDescent(int dimension, StochasticGradientDescentOptions options = null)` | Initializes a new `StochasticGradientDescent` optimizer for the specified parameter dimension. / 指定したパラメーター次元に対する `StochasticGradientDescent` オプティマイザーを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Momentum { get; }` | Gets the momentum coefficient μ. / モーメンタム係数 μ を取得します。 |
| `bool Nesterov { get; }` | Gets a value indicating whether Nesterov momentum is active. / Nesterov モーメンタムが有効かどうかを取得します。 |

### `class StochasticGradientDescent<T>`

Updates a parameter set with stochastic gradient descent, with optional momentum. / 確率的勾配降下法でパラメーター一式を更新します。モーメンタムも使用できます。

- 継承・実装: `StochasticGradientOptimizer<T>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `StochasticGradientDescent(ParameterSet<T> parameters, StochasticGradientDescentOptions options = null)` | Initializes an optimizer bound to the specified parameter set. / 指定したパラメーター一式を更新するオプティマイザーを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Momentum { get; }` | Gets the momentum coefficient μ. / モーメンタム係数 μ を取得します。 |
| `bool Nesterov { get; }` | Gets a value indicating whether Nesterov momentum is active. / Nesterov モーメンタムが有効かどうかを取得します。 |

### `class StochasticGradientDescentOptions`

Configures options for `StochasticGradientDescent` (default learning rate 0.01). / `StochasticGradientDescent` の設定オプションを表します（基準学習率の既定値は 0.01）。

- 継承・実装: `StochasticGradientOptions`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `StochasticGradientDescentOptions()` | Initializes a new instance with default SGD options. / 既定の SGD 設定でインスタンスを初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Momentum { get; set; }` | Gets the momentum coefficient μ. / モーメンタム係数 μ を取得します。 |
| `bool Nesterov { get; set; }` | Gets a value indicating whether Nesterov momentum is enabled. / Nesterov モーメンタムを使用するかどうかを取得します。 |

### `abstract class StochasticGradientOptimizer`

Provides a base class for stochastic gradient optimizers that update parameters from supplied gradients. / 与えられた勾配からパラメーターを更新する確率的勾配法オプティマイザーの基底クラスです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double CurrentLearningRate { get; }` | Gets the effective learning rate that will be used on the next `Step` (`LearningRate` multiplied by the schedule multiplier). / 次の `Step` で使用される実効学習率（`LearningRate` × スケジュール倍率）を取得します。 |
| `int Dimension { get; }` | Gets the number of parameters. / パラメーターの数を取得します。 |
| `double LearningRate { get; set; }` | Gets or sets the base learning rate (may be modified between steps). / 基準学習率を取得または設定します（更新の合間に変更できます）。 |
| `ILearningRateSchedule Schedule { get; }` | Gets the learning-rate schedule, or `null` if constant. / 学習率スケジュールを取得します（一定の場合は `null`）。 |
| `long StepCount { get; }` | Gets the number of updates performed so far (reset to 0 by `Reset`). / これまでに行った更新回数を取得します（`Reset` で 0 に戻ります）。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `MinimizationResult Minimize(Func<ReadOnlyVectorSpan<double>, VectorSpan<double>, double> objective, ReadOnlySpan<double> initialPoint, int maxIterations, double gradientTolerance = 0, CancellationToken cancellationToken = default)` | Minimizes a delegate objective function for up to `maxIterations` updates. / デリゲート目的関数を評価しながら、最大 `maxIterations` 回の更新で最小化します。 |
| `MinimizationResult Minimize<TObjective>(TObjective objective, ReadOnlySpan<double> initialPoint, int maxIterations, double gradientTolerance = 0, CancellationToken cancellationToken = default)` | Minimizes a differentiable objective function for up to `maxIterations` updates. / 微分可能な目的関数を評価しながら、最大 `maxIterations` 回の更新で最小化します。 |
| `void Reset()` | Resets the step count and all internal optimizer state (such as moment estimates). / 更新回数とオプティマイザーの内部状態（モーメントなど）を初期化します。 |
| `void Step(VectorSpan<double> parameters, ReadOnlyVectorSpan<double> gradient)` | Performs a single in-place parameter update using the specified gradient. / 指定した勾配を用いてパラメーターをインプレースで1回更新します。 |

### `abstract class StochasticGradientOptimizer<T>`

Updates a fixed set of learnable parameters using their accumulated gradients. / 逆伝播で加算された勾配を使用して、初期化時に指定した学習パラメーターを更新します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double CurrentLearningRate { get; }` | Gets the learning rate for the next update, including the schedule multiplier. / 学習率スケジュールの倍率を反映した次回の学習率を取得します。 |
| `long Dimension { get; }` | Gets the total number of parameter elements. / パラメーターの総要素数を取得します。 |
| `double LearningRate { get; set; }` | Gets or sets the base learning rate. / 学習率スケジュールを適用する前の基準学習率を取得または設定します。 |
| `ParameterSet<T> Parameters { get; }` | Gets the parameter set bound to this optimizer. / このオプティマイザーが更新するパラメーター一式を取得します。 |
| `ILearningRateSchedule Schedule { get; }` | Gets the learning rate schedule, or `null` for a constant learning rate. / 学習率スケジュールを取得します。固定の学習率の場合は `null` です。 |
| `long StepCount { get; }` | Gets the number of completed updates since initialization or the last reset. / 初期化または直近のリセットからの更新回数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Reset()` | Resets the update count and optimizer state. / 更新回数とモーメントなどのオプティマイザーの状態を初期化します。 |
| `void Step()` | Updates all bound parameter values in place using their accumulated gradients. / 加算された勾配に基づき、パラメーターの値をまとめてインプレースで更新します。 |

### `abstract class StochasticGradientOptions`

Provides common configuration options for stochastic gradient optimizers. / 確率的勾配法オプティマイザーに共通する設定オプションの基底クラスです。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `bool DecoupledWeightDecay { get; set; }` | Gets a value indicating whether weight decay is decoupled from the gradient update (as in AdamW). / 重み減衰を勾配更新から切り離して適用するかどうか（AdamW 方式）を取得します。 |
| `double? GradientClipNorm { get; set; }` | Gets the optional maximum Euclidean norm for gradient clipping. / 勾配クリッピングにおける L2 ノルム上限を取得します。 |
| `double LearningRate { get; set; }` | Gets the base learning rate η. / 基準学習率 η を取得します。 |
| `ILearningRateSchedule Schedule { get; set; }` | Gets the optional learning-rate schedule. / 学習率スケジュールを取得します。 |
| `double WeightDecay { get; set; }` | Gets the weight decay coefficient λ. / 重み減衰係数 λ を取得します。 |

## Tuna.QuasiRandom

### `interface IPointSequence`

Represents a deterministic low-discrepancy point sequence in the open unit hypercube `(0, 1)^d` with random-access indexing. / 単位超立方体 `(0, 1)^d` 内の点をインデックスでランダムアクセスできる決定的な点列を表します。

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

### `class SobolSequence`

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
| `Matrix<double> GetPoints(ulong start, int count)` | Writes consecutive points starting at `start` into the columns of `destination` (one point per column). / `start` から始まる連続した点を、`destination` の各列に 1 列あたり 1 点ずつ書き込みます。 |

## Tuna.RandomSource

### `class BoundedCompositionSampler`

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

### `interface IRandomSource`

Represents a thread-safe uniform pseudorandom number generator. / スレッドセーフな一様擬似乱数生成器を表します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Fill(Span<uint> destination)` | Fills the specified span with random 32-bit unsigned integers in the same order as repeated calls to `NextUInt32`. / 指定したスパンを、`NextUInt32` の連続呼び出しと同じ順序の 32 ビット符号なし一様乱数で埋めます。 |
| `void Fill(Span<ulong> destination)` | Fills the specified span with random 64-bit unsigned integers in the same order as repeated calls to `NextUInt64`. / 指定したスパンを、`NextUInt64` の連続呼び出しと同じ順序の 64 ビット符号なし一様乱数で埋めます。 |
| `void Fill(Span<double> destination)  (+1 overloads)` | Fills the specified span with random double-precision floating-point numbers in the same order as repeated calls to `NextDouble`. / 指定したスパンを、`NextDouble` の連続呼び出しと同じ順序の倍精度浮動小数点一様乱数で埋めます。 |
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

### `class Pcg64DxsmRandom`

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

### `readonly struct Pcg64DxsmState`

Represents a serializable snapshot of a `Pcg64DxsmRandom` generator's internal state. / `Pcg64DxsmRandom` の内部状態を保存するためのスナップショットを表します。

- 継承・実装: `IEquatable<Pcg64DxsmState>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Pcg64DxsmState(UInt128 State, UInt128 Increment, int Version = 1)` | Represents a serializable snapshot of a `Pcg64DxsmRandom` generator's internal state. / `Pcg64DxsmRandom` の内部状態を保存するためのスナップショットを表します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `UInt128 Increment { get; set; }` | The 128-bit LCG increment (must be odd). / 128 ビットの LCG 増分（奇数である必要があります）。 |
| `UInt128 State { get; set; }` | The 128-bit LCG state value. / 128 ビットの LCG 状態値。 |
| `int Version { get; set; }` | The state format version (currently `1`). / 状態フォーマットのバージョン（現在は `1`）。 |

### `readonly struct Philox4x32Block`

Represents a 4-word (128-bit) output block produced by Philox4x32-10. / Philox4x32-10 が生成する 4 語（128 ビット）の出力ブロックを表します。

- 継承・実装: `IEquatable<Philox4x32Block>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Philox4x32Block(uint Word0, uint Word1, uint Word2, uint Word3)` | Represents a 4-word (128-bit) output block produced by Philox4x32-10. / Philox4x32-10 が生成する 4 語（128 ビット）の出力ブロックを表します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `uint this[int index] { get; }` | Gets the 32-bit output word at the specified index within the block. / ブロック内の指定したインデックスにある 32 ビット出力語を取得します。 |
| `uint Word0 { get; set; }` | The first 32-bit output word (index 0). / 1 番目の 32 ビット出力語（インデックス 0）。 |
| `uint Word1 { get; set; }` | The second 32-bit output word (index 1). / 2 番目の 32 ビット出力語（インデックス 1）。 |
| `uint Word2 { get; set; }` | The third 32-bit output word (index 2). / 3 番目の 32 ビット出力語（インデックス 2）。 |
| `uint Word3 { get; set; }` | The fourth 32-bit output word (index 3). / 4 番目の 32 ビット出力語（インデックス 3）。 |

### `class Philox4x32Random`

A thread-safe Philox4x32-10 counter-based pseudorandom number generator with 64-bit seed and stream identifiers. / 64 ビットのシードとストリーム識別子を持つ、スレッドセーフなカウンタ方式擬似乱数生成器（Philox4x32-10）です。

- 継承・実装: `RandomGenerator`, `IRandomSource`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Philox4x32Random()` | Initializes a new instance of `Philox4x32Random` with a seed obtained from the operating system's cryptographic random number generator. / OS の暗号論的乱数生成器から取得したシードで `Philox4x32Random` の新しいインスタンスを初期化します。 |
| `Philox4x32Random(Philox4x32State state)` | Initializes a new instance of `Philox4x32Random` restored from a previously saved state. / 保存された状態から `Philox4x32Random` の新しいインスタンスを復元します。 |
| `Philox4x32Random(ulong seed, ulong streamId = 0)` | Initializes a new instance of `Philox4x32Random` starting at block 0, word 0 for the specified seed and stream identifier. / 指定したシードとストリーム識別子で、ブロック 0・語 0 から開始する `Philox4x32Random` の新しいインスタンスを初期化します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static Philox4x32Block GenerateBlock(ulong seed, ulong streamId, ulong blockIndex)` | Computes the output block at the specified counter position without side effects, shared state, or locking. / 副作用・共有状態・ロックなしで、指定したカウンタ位置の出力ブロックを計算します。 |
| `Philox4x32State GetState()` | Captures a consistent snapshot of the current generator state, including the unread word offset. / 未消費の語位置を含む現在の乱数生成器の状態を一貫したスナップショットとして取得します。 |
| `void RestoreState(Philox4x32State state)` | Restores the generator to a previously saved state. / 乱数生成器を保存された状態へ復元します。 |
| `void Seek(ulong blockIndex, int wordIndex = 0)` | Moves the generator to the specified block and word position within the current seed and stream. / 現在のシードとストリームのまま、指定したブロック番号および語位置へ移動します。 |

### `readonly struct Philox4x32State`

Represents a serializable snapshot of a `Philox4x32Random` generator's state. / `Philox4x32Random` の状態を保存するためのスナップショットを表します。

- 継承・実装: `IEquatable<Philox4x32State>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `Philox4x32State(ulong Seed, ulong StreamId, ulong BlockIndex, int WordIndex, int Version = 1)` | Represents a serializable snapshot of a `Philox4x32Random` generator's state. / `Philox4x32Random` の状態を保存するためのスナップショットを表します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ulong BlockIndex { get; set; }` | The zero-based 64-bit block index (lower 64 bits of the 128-bit counter). / 0 から始まる 64 ビットのブロック番号（128 ビットカウンタの下位 64 ビット）。 |
| `ulong Seed { get; set; }` | The 64-bit seed (Philox key). / 64 ビットのシード（Philox のキー）。 |
| `ulong StreamId { get; set; }` | The 64-bit stream identifier (upper 64 bits of the 128-bit counter). / 64 ビットのストリーム識別子（128 ビットカウンタの上位 64 ビット）。 |
| `int Version { get; set; }` | The state format version (currently `1`). / 状態フォーマットのバージョン（現在は `1`）。 |
| `int WordIndex { get; set; }` | The next unread word index in the current block (0 through 4, where 4 indicates the current block is fully consumed). / 現在のブロック内で次に読み出す語の位置（0 以上 4 以下。4 は現在のブロックを消費済みであることを表します）。 |

### `abstract class RandomGenerator`

Provides a thread-safe base implementation of `IRandomSource` with uniform range conversion and per-call synchronization. / 一様乱数の範囲変換と呼び出し単位の同期を提供する、`IRandomSource` のスレッドセーフな基底クラスです。

- 継承・実装: `IRandomSource`

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `void Fill(Span<uint> destination)` | Fills the specified span with random 32-bit unsigned integers in the same order as repeated calls to `NextUInt32`. / 指定したスパンを、`NextUInt32` の連続呼び出しと同じ順序の 32 ビット符号なし一様乱数で埋めます。 |
| `void Fill(Span<ulong> destination)` | Fills the specified span with random 32-bit unsigned integers in the same order as repeated calls to `NextUInt32`. / 指定したスパンを、`NextUInt32` の連続呼び出しと同じ順序の 32 ビット符号なし一様乱数で埋めます。 |
| `void Fill(Span<double> destination)  (+1 overloads)` | Fills the specified span with random 32-bit unsigned integers in the same order as repeated calls to `NextUInt32`. / 指定したスパンを、`NextUInt32` の連続呼び出しと同じ順序の 32 ビット符号なし一様乱数で埋めます。 |
| `void Fill(Span<byte> destination)` | Fills the specified span with random 32-bit unsigned integers in the same order as repeated calls to `NextUInt32`. / 指定したスパンを、`NextUInt32` の連続呼び出しと同じ順序の 32 ビット符号なし一様乱数で埋めます。 |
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

### `static class RandomSourceExtensions`

Provides extension methods for uniformly shuffling and generating random permutations with an `IRandomSource`. / `IRandomSource` を用いて有限列を一様にシャッフルおよび順列生成するための拡張メソッドを提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static void Permutation(IRandomSource random, Span<int> destination)` | Writes a uniformly random permutation of the integers from `0` to `destination.Length - 1` into the specified span. / `0` から `destination.Length - 1` までの整数の一様な順列を指定したスパンに書き込みます。 |
| `static void Shuffle<T>(IRandomSource random, Span<T> values)` | Randomly shuffles the elements of a span in place into a uniformly distributed permutation. / スパンの要素をインプレースで一様な順序にシャッフルします。 |

## Tuna.SignalProcessing

### `abstract class ContinuousWavelet`

Represents a mother wavelet basis (`ψ₀` and its Fourier transform `ψ̂₀`) for continuous wavelet transforms. / 連続ウェーブレット変換の基底（母ウェーブレット `ψ₀` とそのフーリエ変換 `ψ̂₀`）を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double EFoldingTime { get; }` | Gets the e-folding time ratio `τ_s / s` at which edge effects decay by a factor of `e^(-2)`. / 境界効果のパワーが `e^(−2)` に減衰する e-folding 時間とスケールの比 `τ_s / s` を取得します。 |
| `double FourierFactor { get; }` | Gets the scale-to-Fourier-period conversion factor (`period = FourierFactor · s`). / スケールからフーリエ周期への換算係数（`周期 = FourierFactor · s`）を取得します。 |
| `static ContinuousWavelet MexicanHat { get; }` | Gets the Mexican hat (Ricker) wavelet, equivalent to `DerivativeOfGaussian` of order 2. / Mexican hat（Ricker）ウェーブレット（2 次 `DerivativeOfGaussian` と同一）を取得します。 |
| `string Name { get; }` | Gets the wavelet name (for example, `Morlet(6)`, `Paul(4)`, or `DOG(2)`). / ウェーブレット名（`Morlet(6)`、`Paul(4)`、`DOG(2)` など）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static ContinuousWavelet DerivativeOfGaussian(int order)` | Returns the real-valued derivative-of-Gaussian (DOG) wavelet of the specified order. / 指定した階数のガウス関数微分（DOG）実数ウェーブレットを返します。 |
| `Complex Evaluate(double time)` | Evaluates the mother wavelet `ψ₀(η)` at the dimensionless time `time`. / 無次元時刻 `time` における母ウェーブレット `ψ₀(η)` を評価します。 |
| `Complex FourierTransform(double angularFrequency)` | Evaluates the Fourier transform `ψ̂₀(ω)` at the dimensionless scaled angular frequency `angularFrequency`. / 無次元角周波数 `angularFrequency` におけるフーリエ変換 `ψ̂₀(ω)` を評価します。 |
| `static ContinuousWavelet Morlet()` | Returns the default complex Morlet wavelet with central angular frequency `ω₀ = 6`. / 既定の中心角周波数 `ω₀ = 6` の複素 Morlet ウェーブレットを返します。 |
| `static ContinuousWavelet Morlet(double centralFrequency)` | Returns the complex Morlet wavelet with the specified central angular frequency. / 指定した中心角周波数の複素 Morlet ウェーブレットを返します。 |
| `static ContinuousWavelet Paul()` | Returns the default 4th-order complex Paul wavelet. / 既定の 4 次複素 Paul ウェーブレットを返します。 |
| `static ContinuousWavelet Paul(int order)` | Returns the complex Paul wavelet of the specified order. / 指定した次数の複素 Paul ウェーブレットを返します。 |
| `string ToString()` | Returns the wavelet name. / ウェーブレット名を返します。 |

### `enum ConvolutionMethod`

Specifies the algorithm used for convolution, cross-correlation, and autocorrelation. / 畳み込み・相互相関・自己相関の計算方式を指定します。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `Auto` | Deterministically selects FFT for long `Double` and `Complex` inputs, and direct summation otherwise. / 入力長に応じて方式を自動的に選択します。`Double` と `Complex` の長い入力では FFT、それ以外では直接計算を使用します。 |
| `Direct` | Computes the sum directly in O(M·N) time, preserving exact arithmetic for integer types and relative accuracy on small tails. / 定義どおりに直接和を計算します（O(M·N)）。整数型では厳密な結果が得られ、裾の小さな値でも相対精度を保ちます。 |
| `Fourier` | Computes via zero-padded FFT in O((M + N) log(M + N)) time. Supported only for `Double` and `Complex`. / ゼロパディングした FFT で計算します（O((M + N) log(M + N))）。`Double` と `Complex` のみ対応します。 |

### `enum ConvolutionMode`

Specifies the output length mode for convolution and cross-correlation. / 畳み込みおよび相互相関の出力範囲を指定します。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `Full` | All overlapping positions, producing length `M + N - 1`. / 重なりのあるすべての位置を出力します（長さ `M + N − 1`）。 |
| `Same` | The central portion of `Full` with length `max(M, N)`. / `Full` の中央部分を長い方の入力と同じ長さ `max(M, N)` で出力します。 |
| `Valid` | Only positions where the shorter input completely overlaps the longer input, producing length `max(M, N) - min(M, N) + 1`. / 短い方の入力が長い方に完全に重なる位置だけを出力します（長さ `max(M, N) − min(M, N) + 1`）。 |

### `class DiscreteWavelet`

Represents a discrete wavelet filter bank consisting of decomposition and reconstruction low-pass and high-pass filters. / 分解および再構成の低域・高域フィルタ組から成る離散ウェーブレット基底を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlySpan<double> DecompositionHigh { get; }` | Gets the decomposition high-pass filter coefficients. / 分解用の高域フィルタ係数を取得します。 |
| `ReadOnlySpan<double> DecompositionLow { get; }` | Gets the decomposition low-pass filter coefficients. / 分解用の低域フィルタ係数を取得します。 |
| `int FilterLength { get; }` | Gets the filter length shared by all four filters. / 4 つのフィルタに共通のフィルタ長を取得します。 |
| `static DiscreteWavelet Haar { get; }` | Gets the Haar wavelet (identical filter coefficients to `db1`). / Haar ウェーブレット（`db1` と同一のフィルタ係数）を取得します。 |
| `bool IsOrthogonal { get; }` | Gets a value indicating whether this wavelet is orthogonal (`true` for Haar, Daubechies, Symlet, and Coiflet; `false` for biorthogonal families). / 直交ウェーブレットかどうかを取得します（Haar・Daubechies・Symlet・Coiflet は `true`、双直交系は `false`）。 |
| `string Name { get; }` | Gets the canonical wavelet name (such as `haar`, `db4`, `sym8`, `coif3`, `bior4.4`, or `rbio2.2`). / ウェーブレットの標準名（`haar`、`db4`、`sym8`、`coif3`、`bior4.4`、`rbio2.2` など）を取得します。 |
| `ReadOnlySpan<double> ReconstructionHigh { get; }` | Gets the reconstruction high-pass filter coefficients. / 再構成用の高域フィルタ係数を取得します。 |
| `ReadOnlySpan<double> ReconstructionLow { get; }` | Gets the reconstruction low-pass filter coefficients. / 再構成用の低域フィルタ係数を取得します。 |
| `int VanishingMoments { get; }` | Gets the number of vanishing moments of the decomposition wavelet. / 分解側ウェーブレットの消失モーメント数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static DiscreteWavelet Biorthogonal(int reconstructionOrder, int decompositionOrder)` | Returns the Cohen–Daubechies–Feauveau biorthogonal wavelet for the specified order pair. / 指定した次数の組に対応する双直交ウェーブレット（Cohen–Daubechies–Feauveau 系）を返します。 |
| `static DiscreteWavelet Coiflet(int order)` | Returns the Coiflet wavelet of the specified order. / 指定した次数の Coiflet ウェーブレットを返します。 |
| `static DiscreteWavelet Daubechies(int order)` | Returns the Daubechies extremal-phase wavelet of the specified order. / 指定した次数の Daubechies ウェーブレットを返します。 |
| `static DiscreteWavelet FromName(string name)` | Looks up a built-in discrete wavelet by name (case-insensitive, ignoring surrounding whitespace). / 名前から組み込みの離散ウェーブレットを取得します（前後の空白および大文字・小文字を区別しません）。 |
| `static DiscreteWavelet ReverseBiorthogonal(int reconstructionOrder, int decompositionOrder)` | Returns the reverse biorthogonal wavelet obtained by swapping the decomposition and reconstruction filters of `Biorthogonal`. / `Biorthogonal` の分解フィルタと再構成フィルタを入れ替えた逆双直交ウェーブレットを返します。 |
| `static DiscreteWavelet Symlet(int order)` | Returns the Symlet (least-asymmetric Daubechies) wavelet of the specified order. / 指定した次数の Symlet ウェーブレットを返します。 |
| `string ToString()` | Returns the wavelet name. / ウェーブレット名を返します。 |

### `static class Fourier`

Provides discrete Fourier transforms, discrete cosine and sine transforms, chirp-z transforms, and spectral utilities. / 離散フーリエ変換、離散コサイン・サイン変換、チャープ z 変換、およびスペクトル関連ユーティリティを提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static Vector<Complex> ChirpZ(ReadOnlyVectorSpan<Complex> x, int count, Complex ratio, Complex start)` | Evaluates the chirp-z transform of a complex signal along a logarithmic spiral contour `z_k = start · ratio^(-k)`. / 複素平面上の対数らせん点列 `z_k = start · ratio^(−k)` に沿ってチャープ z 変換を評価します。 |
| `static VectorSpan<Complex> ChirpZ(ReadOnlyVectorSpan<Complex> x, Complex ratio, Complex start, VectorSpan<Complex> destination)` | Evaluates the chirp-z transform along `z_k = start · ratio^(-k)` and writes the result to `destination`. / 複素平面上の点列 `z_k = start · ratio^(−k)` に沿ってチャープ z 変換を評価し、`destination` に書き込みます。 |
| `static Vector<double> Cosine(ReadOnlyVectorSpan<double> x, int type)` | Computes the discrete cosine transform (DCT-I through DCT-IV) of a real vector using `Backward`. / 実数ベクトルの離散コサイン変換（DCT-I〜IV）を `Backward` で計算します。 |
| `static Vector<double> Cosine(ReadOnlyVectorSpan<double> x, int type, FourierNormalization normalization)` | Computes the discrete cosine transform (DCT-I through DCT-IV) of a real vector with the specified normalization. / 指定した正規化方式で実数ベクトルの離散コサイン変換（DCT-I〜IV）を計算します。 |
| `static VectorSpan<double> Cosine(ReadOnlyVectorSpan<double> x, int type, VectorSpan<double> destination)` | Computes the discrete cosine transform using `Backward` and writes the result to `destination`. / 実数ベクトルの離散コサイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static VectorSpan<double> Cosine(ReadOnlyVectorSpan<double> x, int type, FourierNormalization normalization, VectorSpan<double> destination)` | Computes the discrete cosine transform with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数ベクトルの離散コサイン変換を計算し、`destination` に書き込みます。 |
| `static Matrix<double> CosineColumns(ReadOnlyMatrixSpan<double> x, int type)` | Computes the discrete cosine transform independently for each column of a matrix using `Backward`. / 実数行列の各列ごとに離散コサイン変換を `Backward` で計算します。 |
| `static Matrix<double> CosineColumns(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization)` | Computes the discrete cosine transform independently for each column of a matrix with the specified normalization. / 指定した正規化方式で実数行列の各列ごとに離散コサイン変換を計算します。 |
| `static MatrixSpan<double> CosineColumns(ReadOnlyMatrixSpan<double> x, int type, MatrixSpan<double> destination)` | Computes the discrete cosine transform independently for each column using `Backward` and writes the result to `destination`. / 実数行列の各列ごとに離散コサイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<double> CosineColumns(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization, MatrixSpan<double> destination)` | Computes the discrete cosine transform independently for each column with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数行列の各列ごとに離散コサイン変換を計算し、`destination` に書き込みます。 |
| `static Matrix<double> CosineRows(ReadOnlyMatrixSpan<double> x, int type)` | Computes the discrete cosine transform independently for each row of a matrix using `Backward`. / 実数行列の各行ごとに離散コサイン変換を `Backward` で計算します。 |
| `static Matrix<double> CosineRows(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization)` | Computes the discrete cosine transform independently for each row of a matrix with the specified normalization. / 指定した正規化方式で実数行列の各行ごとに離散コサイン変換を計算します。 |
| `static MatrixSpan<double> CosineRows(ReadOnlyMatrixSpan<double> x, int type, MatrixSpan<double> destination)` | Computes the discrete cosine transform independently for each row using `Backward` and writes the result to `destination`. / 実数行列の各行ごとに離散コサイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<double> CosineRows(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization, MatrixSpan<double> destination)` | Computes the discrete cosine transform independently for each row with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数行列の各行ごとに離散コサイン変換を計算し、`destination` に書き込みます。 |
| `static Vector<Complex> Forward(ReadOnlyVectorSpan<Complex> x)` | Computes the forward discrete Fourier transform of a complex vector using `Backward`. / 複素数ベクトルの順方向離散フーリエ変換を `Backward` で計算します。 |
| `static Vector<Complex> Forward(ReadOnlyVectorSpan<Complex> x, FourierNormalization normalization)` | Computes the forward discrete Fourier transform of a complex vector with the specified normalization. / 指定した正規化方式で複素数ベクトルの順方向離散フーリエ変換を計算します。 |
| `static VectorSpan<Complex> Forward(ReadOnlyVectorSpan<Complex> x, VectorSpan<Complex> destination)` | Computes the forward discrete Fourier transform of a complex vector using `Backward` and writes the result to `destination`. / 複素数ベクトルの順方向離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static VectorSpan<Complex> Forward(ReadOnlyVectorSpan<Complex> x, FourierNormalization normalization, VectorSpan<Complex> destination)` | Computes the forward discrete Fourier transform of a complex vector with the specified normalization and writes the result to `destination`. / 指定した正規化方式で複素数ベクトルの順方向離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `static Matrix<Complex> Forward2D(ReadOnlyMatrixSpan<Complex> x)` | Computes the two-dimensional forward discrete Fourier transform of a complex matrix using `Backward`. / 複素数行列の 2 次元順方向離散フーリエ変換を `Backward` で計算します。 |
| `static Matrix<Complex> Forward2D(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the two-dimensional forward discrete Fourier transform of a complex matrix with the specified normalization. / 指定した正規化方式で複素数行列の 2 次元順方向離散フーリエ変換を計算します。 |
| `static MatrixSpan<Complex> Forward2D(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Computes the two-dimensional forward discrete Fourier transform using `Backward` and writes the result to `destination`. / 複素数行列の 2 次元順方向離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> Forward2D(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the two-dimensional forward discrete Fourier transform with the specified normalization and writes the result to `destination`. / 指定した正規化方式で複素数行列の 2 次元順方向離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `static Matrix<Complex> ForwardColumns(ReadOnlyMatrixSpan<Complex> x)` | Computes the forward discrete Fourier transform independently for each column of a complex matrix using `Backward`. / 複素数行列の各列ごとに順方向離散フーリエ変換を `Backward` で計算します。 |
| `static Matrix<Complex> ForwardColumns(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the forward discrete Fourier transform independently for each column of a complex matrix with the specified normalization. / 指定した正規化方式で複素数行列の各列ごとに順方向離散フーリエ変換を計算します。 |
| `static MatrixSpan<Complex> ForwardColumns(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Computes the forward discrete Fourier transform independently for each column of a complex matrix using `Backward` and writes the result to `destination`. / 複素数行列の各列ごとに順方向離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> ForwardColumns(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the forward discrete Fourier transform independently for each column of a complex matrix with the specified normalization and writes the result to `destination`. / 指定した正規化方式で複素数行列の各列ごとに順方向離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `static Vector<Complex> ForwardReal(ReadOnlyVectorSpan<double> x)` | Computes the one-sided forward real discrete Fourier transform of a real vector using `Backward`. / 実数ベクトルの片側スペクトルを `Backward` で計算します。 |
| `static Vector<Complex> ForwardReal(ReadOnlyVectorSpan<double> x, FourierNormalization normalization)` | Computes the one-sided forward real discrete Fourier transform of a real vector with the specified normalization. / 指定した正規化方式で実数ベクトルの片側スペクトルを計算します。 |
| `static VectorSpan<Complex> ForwardReal(ReadOnlyVectorSpan<double> x, VectorSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform using `Backward` and writes the result to `destination`. / 実数ベクトルの片側スペクトルを `Backward` で計算し、`destination` に書き込みます。 |
| `static VectorSpan<Complex> ForwardReal(ReadOnlyVectorSpan<double> x, FourierNormalization normalization, VectorSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数ベクトルの片側スペクトルを計算し、`destination` に書き込みます。 |
| `static Matrix<Complex> ForwardReal2D(ReadOnlyMatrixSpan<double> x)` | Computes the two-dimensional forward real discrete Fourier transform using `Backward`, returning the one-sided spectrum along the column axis. / 実数行列の 2 次元順方向実数 FFT を `Backward` で計算し、列方向に片側スペクトルを返します。 |
| `static Matrix<Complex> ForwardReal2D(ReadOnlyMatrixSpan<double> x, FourierNormalization normalization)` | Computes the two-dimensional forward real discrete Fourier transform with the specified normalization, returning the one-sided spectrum along the column axis. / 指定した正規化方式で実数行列の 2 次元順方向実数 FFT を計算し、列方向に片側スペクトルを返します。 |
| `static MatrixSpan<Complex> ForwardReal2D(ReadOnlyMatrixSpan<double> x, MatrixSpan<Complex> destination)` | Computes the two-dimensional forward real discrete Fourier transform using `Backward` and writes the result to `destination`. / 実数行列の 2 次元順方向実数 FFT を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> ForwardReal2D(ReadOnlyMatrixSpan<double> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the two-dimensional forward real discrete Fourier transform with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数行列の 2 次元順方向実数 FFT を計算し、`destination` に書き込みます。 |
| `static Matrix<Complex> ForwardRealColumns(ReadOnlyMatrixSpan<double> x)` | Computes the one-sided forward real discrete Fourier transform independently for each column of a matrix using `Backward`. / 実数行列の各列ごとに片側スペクトルを `Backward` で計算します。 |
| `static Matrix<Complex> ForwardRealColumns(ReadOnlyMatrixSpan<double> x, FourierNormalization normalization)` | Computes the one-sided forward real discrete Fourier transform independently for each column of a matrix with the specified normalization. / 指定した正規化方式で実数行列の各列ごとに片側スペクトルを計算します。 |
| `static MatrixSpan<Complex> ForwardRealColumns(ReadOnlyMatrixSpan<double> x, MatrixSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform independently for each column using `Backward` and writes the result to `destination`. / 実数行列の各列ごとに片側スペクトルを `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> ForwardRealColumns(ReadOnlyMatrixSpan<double> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform independently for each column with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数行列の各列ごとに片側スペクトルを計算し、`destination` に書き込みます。 |
| `static Matrix<Complex> ForwardRealRows(ReadOnlyMatrixSpan<double> x)` | Computes the one-sided forward real discrete Fourier transform independently for each row of a matrix using `Backward`. / 実数行列の各行ごとに片側スペクトルを `Backward` で計算します。 |
| `static Matrix<Complex> ForwardRealRows(ReadOnlyMatrixSpan<double> x, FourierNormalization normalization)` | Computes the one-sided forward real discrete Fourier transform independently for each row of a matrix with the specified normalization. / 指定した正規化方式で実数行列の各行ごとに片側スペクトルを計算します。 |
| `static MatrixSpan<Complex> ForwardRealRows(ReadOnlyMatrixSpan<double> x, MatrixSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform independently for each row using `Backward` and writes the result to `destination`. / 実数行列の各行ごとに片側スペクトルを `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> ForwardRealRows(ReadOnlyMatrixSpan<double> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform independently for each row with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数行列の各行ごとに片側スペクトルを計算し、`destination` に書き込みます。 |
| `static Matrix<Complex> ForwardRows(ReadOnlyMatrixSpan<Complex> x)` | Computes the forward discrete Fourier transform independently for each row of a complex matrix using `Backward`. / 複素数行列の各行ごとに順方向離散フーリエ変換を `Backward` で計算します。 |
| `static Matrix<Complex> ForwardRows(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the forward discrete Fourier transform independently for each row of a complex matrix with the specified normalization. / 指定した正規化方式で複素数行列の各行ごとに順方向離散フーリエ変換を計算します。 |
| `static MatrixSpan<Complex> ForwardRows(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Computes the forward discrete Fourier transform independently for each row of a complex matrix using `Backward` and writes the result to `destination`. / 複素数行列の各行ごとに順方向離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> ForwardRows(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the forward discrete Fourier transform independently for each row of a complex matrix with the specified normalization and writes the result to `destination`. / 指定した正規化方式で複素数行列の各行ごとに順方向離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `static Vector<double> Frequencies(int length, double sampleSpacing = 1)` | Returns the discrete Fourier transform sample frequencies for a complex transform of length `length`. / 長さ `length` の複素 FFT の各スペクトル係数に対応する周波数を返します。 |
| `static Vector<Complex> Inverse(ReadOnlyVectorSpan<Complex> x)` | Computes the inverse discrete Fourier transform of a complex vector using `Backward`. / 複素数ベクトルの逆離散フーリエ変換を `Backward` で計算します。 |
| `static Vector<Complex> Inverse(ReadOnlyVectorSpan<Complex> x, FourierNormalization normalization)` | Computes the inverse discrete Fourier transform of a complex vector with the specified normalization. / 指定した正規化方式で複素数ベクトルの逆離散フーリエ変換を計算します。 |
| `static VectorSpan<Complex> Inverse(ReadOnlyVectorSpan<Complex> x, VectorSpan<Complex> destination)` | Computes the inverse discrete Fourier transform of a complex vector using `Backward` and writes the result to `destination`. / 複素数ベクトルの逆離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static VectorSpan<Complex> Inverse(ReadOnlyVectorSpan<Complex> x, FourierNormalization normalization, VectorSpan<Complex> destination)` | Computes the inverse discrete Fourier transform of a complex vector with the specified normalization and writes the result to `destination`. / 指定した正規化方式で複素数ベクトルの逆離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `static Matrix<Complex> Inverse2D(ReadOnlyMatrixSpan<Complex> x)` | Computes the two-dimensional inverse discrete Fourier transform of a complex matrix using `Backward`. / 複素数行列の 2 次元逆離散フーリエ変換を `Backward` で計算します。 |
| `static Matrix<Complex> Inverse2D(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the two-dimensional inverse discrete Fourier transform of a complex matrix with the specified normalization. / 指定した正規化方式で複素数行列の 2 次元逆離散フーリエ変換を計算します。 |
| `static MatrixSpan<Complex> Inverse2D(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Computes the two-dimensional inverse discrete Fourier transform using `Backward` and writes the result to `destination`. / 複素数行列の 2 次元逆離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> Inverse2D(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the two-dimensional inverse discrete Fourier transform with the specified normalization and writes the result to `destination`. / 指定した正規化方式で複素数行列の 2 次元逆離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `static Matrix<Complex> InverseColumns(ReadOnlyMatrixSpan<Complex> x)` | Computes the inverse discrete Fourier transform independently for each column of a complex matrix using `Backward`. / 複素数行列の各列ごとに逆離散フーリエ変換を `Backward` で計算します。 |
| `static Matrix<Complex> InverseColumns(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the inverse discrete Fourier transform independently for each column of a complex matrix with the specified normalization. / 指定した正規化方式で複素数行列の各列ごとに逆離散フーリエ変換を計算します。 |
| `static MatrixSpan<Complex> InverseColumns(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Computes the inverse discrete Fourier transform independently for each column of a complex matrix using `Backward` and writes the result to `destination`. / 複素数行列の各列ごとに逆離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> InverseColumns(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the inverse discrete Fourier transform independently for each column of a complex matrix with the specified normalization and writes the result to `destination`. / 指定した正規化方式で複素数行列の各列ごとに逆離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `static Vector<double> InverseCosine(ReadOnlyVectorSpan<double> x, int type)` | Computes the inverse discrete cosine transform (IDCT-I through IDCT-IV) of a real vector using `Backward`. / 実数ベクトルの逆離散コサイン変換（IDCT-I〜IV）を `Backward` で計算します。 |
| `static Vector<double> InverseCosine(ReadOnlyVectorSpan<double> x, int type, FourierNormalization normalization)` | Computes the inverse discrete cosine transform (IDCT-I through IDCT-IV) of a real vector with the specified normalization. / 指定した正規化方式で実数ベクトルの逆離散コサイン変換（IDCT-I〜IV）を計算します。 |
| `static VectorSpan<double> InverseCosine(ReadOnlyVectorSpan<double> x, int type, VectorSpan<double> destination)` | Computes the inverse discrete cosine transform using `Backward` and writes the result to `destination`. / 実数ベクトルの逆離散コサイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static VectorSpan<double> InverseCosine(ReadOnlyVectorSpan<double> x, int type, FourierNormalization normalization, VectorSpan<double> destination)` | Computes the inverse discrete cosine transform with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数ベクトルの逆離散コサイン変換を計算し、`destination` に書き込みます。 |
| `static Matrix<double> InverseCosineColumns(ReadOnlyMatrixSpan<double> x, int type)` | Computes the inverse discrete cosine transform independently for each column of a matrix using `Backward`. / 実数行列の各列ごとに逆離散コサイン変換を `Backward` で計算します。 |
| `static Matrix<double> InverseCosineColumns(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization)` | Computes the inverse discrete cosine transform independently for each column of a matrix with the specified normalization. / 指定した正規化方式で実数行列の各列ごとに逆離散コサイン変換を計算します。 |
| `static MatrixSpan<double> InverseCosineColumns(ReadOnlyMatrixSpan<double> x, int type, MatrixSpan<double> destination)` | Computes the inverse discrete cosine transform independently for each column using `Backward` and writes the result to `destination`. / 実数行列の各列ごとに逆離散コサイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<double> InverseCosineColumns(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization, MatrixSpan<double> destination)` | Computes the inverse discrete cosine transform independently for each column with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数行列の各列ごとに逆離散コサイン変換を計算し、`destination` に書き込みます。 |
| `static Matrix<double> InverseCosineRows(ReadOnlyMatrixSpan<double> x, int type)` | Computes the inverse discrete cosine transform independently for each row of a matrix using `Backward`. / 実数行列の各行ごとに逆離散コサイン変換を `Backward` で計算します。 |
| `static Matrix<double> InverseCosineRows(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization)` | Computes the inverse discrete cosine transform independently for each row of a matrix with the specified normalization. / 指定した正規化方式で実数行列の各行ごとに逆離散コサイン変換を計算します。 |
| `static MatrixSpan<double> InverseCosineRows(ReadOnlyMatrixSpan<double> x, int type, MatrixSpan<double> destination)` | Computes the inverse discrete cosine transform independently for each row using `Backward` and writes the result to `destination`. / 実数行列の各行ごとに逆離散コサイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<double> InverseCosineRows(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization, MatrixSpan<double> destination)` | Computes the inverse discrete cosine transform independently for each row with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数行列の各行ごとに逆離散コサイン変換を計算し、`destination` に書き込みます。 |
| `static Vector<double> InverseReal(ReadOnlyVectorSpan<Complex> x, int length)` | Reconstructs a real vector of length `length` from its one-sided spectrum using `Backward`. / 片側スペクトルから長さ `length` の実数ベクトルを `Backward` で逆変換します。 |
| `static VectorSpan<double> InverseReal(ReadOnlyVectorSpan<Complex> x, VectorSpan<double> destination)` | Reconstructs a real vector from its one-sided spectrum using `Backward` and writes the result to `destination`. / 片側スペクトルから実数ベクトルを `Backward` で逆変換し、`destination` に書き込みます。 |
| `static Vector<double> InverseReal(ReadOnlyVectorSpan<Complex> x, int length, FourierNormalization normalization)` | Reconstructs a real vector of length `length` from its one-sided spectrum with the specified normalization. / 指定した正規化方式で片側スペクトルから長さ `length` の実数ベクトルを逆変換します。 |
| `static VectorSpan<double> InverseReal(ReadOnlyVectorSpan<Complex> x, FourierNormalization normalization, VectorSpan<double> destination)` | Reconstructs a real vector from its one-sided spectrum with the specified normalization and writes the result to `destination`. / 指定した正規化方式で片側スペクトルから実数ベクトルを逆変換し、`destination` に書き込みます。 |
| `static Matrix<double> InverseReal2D(ReadOnlyMatrixSpan<Complex> x, int columns)` | Reconstructs a real matrix with `columns` columns from its two-dimensional one-sided spectrum using `Backward`. / 2 次元の片側スペクトルから列数 `columns` の実数行列を `Backward` で逆変換します。 |
| `static MatrixSpan<double> InverseReal2D(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<double> destination)` | Reconstructs a real matrix from its two-dimensional one-sided spectrum using `Backward` and writes the result to `destination`. / 2 次元の片側スペクトルから実数行列を `Backward` で逆変換し、`destination` に書き込みます。 |
| `static Matrix<double> InverseReal2D(ReadOnlyMatrixSpan<Complex> x, int columns, FourierNormalization normalization)` | Reconstructs a real matrix with `columns` columns from its two-dimensional one-sided spectrum with the specified normalization. / 指定した正規化方式で 2 次元の片側スペクトルから列数 `columns` の実数行列を逆変換します。 |
| `static MatrixSpan<double> InverseReal2D(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<double> destination)` | Reconstructs a real matrix from its two-dimensional one-sided spectrum with the specified normalization and writes the result to `destination`. / 指定した正規化方式で 2 次元の片側スペクトルから実数行列を逆変換し、`destination` に書き込みます。 |
| `static Matrix<double> InverseRealColumns(ReadOnlyMatrixSpan<Complex> x, int length)` | Reconstructs real columns of length `length` from their one-sided spectra using `Backward`. / 行列の各列の片側スペクトルから長さ `length` の実数列を `Backward` で逆変換します。 |
| `static MatrixSpan<double> InverseRealColumns(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<double> destination)` | Reconstructs real columns from their one-sided spectra using `Backward` and writes the result to `destination`. / 行列の各列の片側スペクトルから実数列を `Backward` で逆変換し、`destination` に書き込みます。 |
| `static Matrix<double> InverseRealColumns(ReadOnlyMatrixSpan<Complex> x, int length, FourierNormalization normalization)` | Reconstructs real columns of length `length` from their one-sided spectra with the specified normalization. / 指定した正規化方式で行列の各列の片側スペクトルから長さ `length` の実数列を逆変換します。 |
| `static MatrixSpan<double> InverseRealColumns(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<double> destination)` | Reconstructs real columns from their one-sided spectra with the specified normalization and writes the result to `destination`. / 指定した正規化方式で行列の各列の片側スペクトルから実数列を逆変換し、`destination` に書き込みます。 |
| `static Matrix<double> InverseRealRows(ReadOnlyMatrixSpan<Complex> x, int length)` | Reconstructs real rows of length `length` from their one-sided spectra using `Backward`. / 行列の各行の片側スペクトルから長さ `length` の実数列を `Backward` で逆変換します。 |
| `static MatrixSpan<double> InverseRealRows(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<double> destination)` | Reconstructs real rows from their one-sided spectra using `Backward` and writes the result to `destination`. / 行列の各行の片側スペクトルから実数列を `Backward` で逆変換し、`destination` に書き込みます。 |
| `static Matrix<double> InverseRealRows(ReadOnlyMatrixSpan<Complex> x, int length, FourierNormalization normalization)` | Reconstructs real rows of length `length` from their one-sided spectra with the specified normalization. / 指定した正規化方式で行列の各行の片側スペクトルから長さ `length` の実数列を逆変換します。 |
| `static MatrixSpan<double> InverseRealRows(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<double> destination)` | Reconstructs real rows from their one-sided spectra with the specified normalization and writes the result to `destination`. / 指定した正規化方式で行列の各行の片側スペクトルから実数列を逆変換し、`destination` に書き込みます。 |
| `static Matrix<Complex> InverseRows(ReadOnlyMatrixSpan<Complex> x)` | Computes the inverse discrete Fourier transform independently for each row of a complex matrix using `Backward`. / 複素数行列の各行ごとに逆離散フーリエ変換を `Backward` で計算します。 |
| `static Matrix<Complex> InverseRows(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the inverse discrete Fourier transform independently for each row of a complex matrix with the specified normalization. / 指定した正規化方式で複素数行列の各行ごとに逆離散フーリエ変換を計算します。 |
| `static MatrixSpan<Complex> InverseRows(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Computes the inverse discrete Fourier transform independently for each row of a complex matrix using `Backward` and writes the result to `destination`. / 複素数行列の各行ごとに逆離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<Complex> InverseRows(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the inverse discrete Fourier transform independently for each row of a complex matrix with the specified normalization and writes the result to `destination`. / 指定した正規化方式で複素数行列の各行ごとに逆離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `static Vector<T> InverseShift<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Reverses `Shift`, moving the zero-frequency component back to index 0. / `Shift` の逆操作を行い、周波数 0 成分を先頭へ戻します。 |
| `static VectorSpan<T> InverseShift<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Reverses `Shift` and writes the result to `destination`. / 周波数 0 成分を先頭へ戻し、`destination` に書き込みます。 |
| `static Matrix<T> InverseShift2D<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Reverses `Shift2D`, moving the zero-frequency component back to `(0, 0)`. / `Shift2D` の逆操作を行い、周波数 0 成分を先頭 `(0, 0)` へ戻します。 |
| `static MatrixSpan<T> InverseShift2D<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Reverses `Shift2D` and writes the result to `destination`. / 2 次元スペクトルの周波数 0 成分を先頭 `(0, 0)` へ戻し、`destination` に書き込みます。 |
| `static Matrix<T> InverseShiftColumns<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Reverses `ShiftColumns`, moving the zero-frequency component of each column back to row 0. / 行列の各列について周波数 0 成分を先頭行へ戻します。 |
| `static MatrixSpan<T> InverseShiftColumns<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Reverses `ShiftColumns` and writes the result to `destination`. / 行列の各列について周波数 0 成分を先頭行へ戻し、`destination` に書き込みます。 |
| `static Matrix<T> InverseShiftRows<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Reverses `ShiftRows`, moving the zero-frequency component of each row back to column 0. / 行列の各行について周波数 0 成分を先頭列へ戻します。 |
| `static MatrixSpan<T> InverseShiftRows<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Reverses `ShiftRows` and writes the result to `destination`. / 行列の各行について周波数 0 成分を先頭列へ戻し、`destination` に書き込みます。 |
| `static Vector<double> InverseSine(ReadOnlyVectorSpan<double> x, int type)` | Computes the inverse discrete sine transform (IDST-I through IDST-IV) of a real vector using `Backward`. / 実数ベクトルの逆離散サイン変換（IDST-I〜IV）を `Backward` で計算します。 |
| `static Vector<double> InverseSine(ReadOnlyVectorSpan<double> x, int type, FourierNormalization normalization)` | Computes the inverse discrete sine transform (IDST-I through IDST-IV) of a real vector with the specified normalization. / 指定した正規化方式で実数ベクトルの逆離散サイン変換（IDST-I〜IV）を計算します。 |
| `static VectorSpan<double> InverseSine(ReadOnlyVectorSpan<double> x, int type, VectorSpan<double> destination)` | Computes the inverse discrete sine transform using `Backward` and writes the result to `destination`. / 実数ベクトルの逆離散サイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static VectorSpan<double> InverseSine(ReadOnlyVectorSpan<double> x, int type, FourierNormalization normalization, VectorSpan<double> destination)` | Computes the inverse discrete sine transform with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数ベクトルの逆離散サイン変換を計算し、`destination` に書き込みます。 |
| `static Matrix<double> InverseSineColumns(ReadOnlyMatrixSpan<double> x, int type)` | Computes the inverse discrete sine transform independently for each column of a matrix using `Backward`. / 実数行列の各列ごとに逆離散サイン変換を `Backward` で計算します。 |
| `static Matrix<double> InverseSineColumns(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization)` | Computes the inverse discrete sine transform independently for each column of a matrix with the specified normalization. / 指定した正規化方式で実数行列の各列ごとに逆離散サイン変換を計算します。 |
| `static MatrixSpan<double> InverseSineColumns(ReadOnlyMatrixSpan<double> x, int type, MatrixSpan<double> destination)` | Computes the inverse discrete sine transform independently for each column using `Backward` and writes the result to `destination`. / 実数行列の各列ごとに逆離散サイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<double> InverseSineColumns(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization, MatrixSpan<double> destination)` | Computes the inverse discrete sine transform independently for each column with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数行列の各列ごとに逆離散サイン変換を計算し、`destination` に書き込みます。 |
| `static Matrix<double> InverseSineRows(ReadOnlyMatrixSpan<double> x, int type)` | Computes the inverse discrete sine transform independently for each row of a matrix using `Backward`. / 実数行列の各行ごとに逆離散サイン変換を `Backward` で計算します。 |
| `static Matrix<double> InverseSineRows(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization)` | Computes the inverse discrete sine transform independently for each row of a matrix with the specified normalization. / 指定した正規化方式で実数行列の各行ごとに逆離散サイン変換を計算します。 |
| `static MatrixSpan<double> InverseSineRows(ReadOnlyMatrixSpan<double> x, int type, MatrixSpan<double> destination)` | Computes the inverse discrete sine transform independently for each row using `Backward` and writes the result to `destination`. / 実数行列の各行ごとに逆離散サイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<double> InverseSineRows(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization, MatrixSpan<double> destination)` | Computes the inverse discrete sine transform independently for each row with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数行列の各行ごとに逆離散サイン変換を計算し、`destination` に書き込みます。 |
| `static int NextFastLength(int length)` | Returns the smallest FFT-friendly length greater than or equal to `length` whose prime factors are limited to 2, 3, 5, and 7. / `length` 以上で素因数が 2・3・5・7 のみから成る最小の FFT 向け長さを返します。 |
| `static Vector<double> RealFrequencies(int length, double sampleSpacing = 1)` | Returns the discrete Fourier transform sample frequencies for the one-sided spectrum of a real transform of length `length`. / 長さ `length` の実数 FFT の片側スペクトルに対応する周波数を返します。 |
| `static Vector<T> Shift<T>(ReadOnlyVectorSpan<T> x)  (+2 overloads)` | Shifts the zero-frequency component of a vector to the center of the spectrum. / ベクトルの周波数 0 成分をスペクトルの中央へ移動します。 |
| `static VectorSpan<T> Shift<T>(ReadOnlyVectorSpan<T> x, VectorSpan<T> destination)  (+2 overloads)` | Shifts the zero-frequency component of a vector to the center of the spectrum and writes the result to `destination`. / ベクトルの周波数 0 成分を中央へ移動し、`destination` に書き込みます。 |
| `static Matrix<T> Shift2D<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Shifts the zero-frequency component of a 2D spectrum to the center along both axes. / 2 次元スペクトルの周波数 0 成分を両軸の中央へ移動します。 |
| `static MatrixSpan<T> Shift2D<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Shifts the zero-frequency component of a 2D spectrum to the center along both axes and writes the result to `destination`. / 2 次元スペクトルの周波数 0 成分を両軸の中央へ移動し、`destination` に書き込みます。 |
| `static Matrix<T> ShiftColumns<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Shifts the zero-frequency component of each column to the vertical center. / 行列の各列について周波数 0 成分を中央へ移動します。 |
| `static MatrixSpan<T> ShiftColumns<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Shifts the zero-frequency component of each column to the vertical center and writes the result to `destination`. / 行列の各列について周波数 0 成分を中央へ移動し、`destination` に書き込みます。 |
| `static Matrix<T> ShiftRows<T>(ReadOnlyMatrixSpan<T> x)  (+2 overloads)` | Shifts the zero-frequency component of each row to the horizontal center. / 行列の各行について周波数 0 成分を中央へ移動します。 |
| `static MatrixSpan<T> ShiftRows<T>(ReadOnlyMatrixSpan<T> x, MatrixSpan<T> destination)  (+2 overloads)` | Shifts the zero-frequency component of each row to the horizontal center and writes the result to `destination`. / 行列の各行について周波数 0 成分を中央へ移動し、`destination` に書き込みます。 |
| `static Vector<double> Sine(ReadOnlyVectorSpan<double> x, int type)` | Computes the discrete sine transform (DST-I through DST-IV) of a real vector using `Backward`. / 実数ベクトルの離散サイン変換（DST-I〜IV）を `Backward` で計算します。 |
| `static Vector<double> Sine(ReadOnlyVectorSpan<double> x, int type, FourierNormalization normalization)` | Computes the discrete sine transform (DST-I through DST-IV) of a real vector with the specified normalization. / 指定した正規化方式で実数ベクトルの離散サイン変換（DST-I〜IV）を計算します。 |
| `static VectorSpan<double> Sine(ReadOnlyVectorSpan<double> x, int type, VectorSpan<double> destination)` | Computes the discrete sine transform using `Backward` and writes the result to `destination`. / 実数ベクトルの離散サイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static VectorSpan<double> Sine(ReadOnlyVectorSpan<double> x, int type, FourierNormalization normalization, VectorSpan<double> destination)` | Computes the discrete sine transform with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数ベクトルの離散サイン変換を計算し、`destination` に書き込みます。 |
| `static Matrix<double> SineColumns(ReadOnlyMatrixSpan<double> x, int type)` | Computes the discrete sine transform independently for each column of a matrix using `Backward`. / 実数行列の各列ごとに離散サイン変換を `Backward` で計算します。 |
| `static Matrix<double> SineColumns(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization)` | Computes the discrete sine transform independently for each column of a matrix with the specified normalization. / 指定した正規化方式で実数行列の各列ごとに離散サイン変換を計算します。 |
| `static MatrixSpan<double> SineColumns(ReadOnlyMatrixSpan<double> x, int type, MatrixSpan<double> destination)` | Computes the discrete sine transform independently for each column using `Backward` and writes the result to `destination`. / 実数行列の各列ごとに離散サイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<double> SineColumns(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization, MatrixSpan<double> destination)` | Computes the discrete sine transform independently for each column with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数行列の各列ごとに離散サイン変換を計算し、`destination` に書き込みます。 |
| `static Matrix<double> SineRows(ReadOnlyMatrixSpan<double> x, int type)` | Computes the discrete sine transform independently for each row of a matrix using `Backward`. / 実数行列の各行ごとに離散サイン変換を `Backward` で計算します。 |
| `static Matrix<double> SineRows(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization)` | Computes the discrete sine transform independently for each row of a matrix with the specified normalization. / 指定した正規化方式で実数行列の各行ごとに離散サイン変換を計算します。 |
| `static MatrixSpan<double> SineRows(ReadOnlyMatrixSpan<double> x, int type, MatrixSpan<double> destination)` | Computes the discrete sine transform independently for each row using `Backward` and writes the result to `destination`. / 実数行列の各行ごとに離散サイン変換を `Backward` で計算し、`destination` に書き込みます。 |
| `static MatrixSpan<double> SineRows(ReadOnlyMatrixSpan<double> x, int type, FourierNormalization normalization, MatrixSpan<double> destination)` | Computes the discrete sine transform independently for each row with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数行列の各行ごとに離散サイン変換を計算し、`destination` に書き込みます。 |
| `static Vector<Complex> Zoom(ReadOnlyVectorSpan<Complex> x, double firstFrequency, double frequencyStep, int count, double sampleSpacing = 1)` | Evaluates the discrete Fourier transform of a complex signal on an arbitrary uniformly spaced frequency grid (zoom FFT). / 任意の等間隔周波数グリッド上で複素数信号の離散フーリエ変換を評価します（ズーム FFT）。 |
| `static Vector<Complex> Zoom(ReadOnlyVectorSpan<double> x, double firstFrequency, double frequencyStep, int count, double sampleSpacing = 1)` | Evaluates the discrete Fourier transform of a real signal on an arbitrary uniformly spaced frequency grid (zoom FFT). / 任意の等間隔周波数グリッド上で実数信号の離散フーリエ変換を評価します（ズーム FFT）。 |
| `static VectorSpan<Complex> Zoom(ReadOnlyVectorSpan<Complex> x, double firstFrequency, double frequencyStep, double sampleSpacing, VectorSpan<Complex> destination)` | Evaluates the discrete Fourier transform of a complex signal on a uniformly spaced frequency grid and writes the result to `destination`. / 等間隔周波数グリッド上で複素数信号の離散フーリエ変換を評価し、`destination` に書き込みます。 |
| `static VectorSpan<Complex> Zoom(ReadOnlyVectorSpan<double> x, double firstFrequency, double frequencyStep, double sampleSpacing, VectorSpan<Complex> destination)` | Evaluates the discrete Fourier transform of a real signal on a uniformly spaced frequency grid and writes the result to `destination`. / 等間隔周波数グリッド上で実数信号の離散フーリエ変換を評価し、`destination` に書き込みます。 |

#### `static class Fourier.InPlace`

Provides in-place Fourier and trigonometric transforms that overwrite the input buffer (`x ← F(x)`). / 入力バッファを直接書き換えるインプレースのフーリエ変換および三角変換を提供します（`x ← F(x)`）。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static void Forward(VectorSpan<Complex> x)` | Computes the forward discrete Fourier transform of a complex vector in place using `Backward`. / 複素数ベクトルの順方向離散フーリエ変換を `Backward` でインプレース計算します。 |
| `static void Forward(VectorSpan<Complex> x, FourierNormalization normalization)` | Computes the forward discrete Fourier transform of a complex vector in place with the specified normalization. / 指定した正規化方式で複素数ベクトルの順方向離散フーリエ変換をインプレース計算します。 |
| `static void Forward2D(MatrixSpan<Complex> x)` | Computes the two-dimensional forward discrete Fourier transform of a complex matrix in place using `Backward`. / 複素数行列の 2 次元順方向離散フーリエ変換を `Backward` でインプレース計算します。 |
| `static void Forward2D(MatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the two-dimensional forward discrete Fourier transform of a complex matrix in place with the specified normalization. / 指定した正規化方式で複素数行列の 2 次元順方向離散フーリエ変換をインプレース計算します。 |
| `static void ForwardColumns(MatrixSpan<Complex> x)` | Computes the forward discrete Fourier transform independently for each column of a complex matrix in place using `Backward`. / 複素数行列の各列ごとに順方向離散フーリエ変換を `Backward` でインプレース計算します。 |
| `static void ForwardColumns(MatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the forward discrete Fourier transform independently for each column of a complex matrix in place with the specified normalization. / 指定した正規化方式で複素数行列の各列ごとに順方向離散フーリエ変換をインプレース計算します。 |
| `static void ForwardRows(MatrixSpan<Complex> x)` | Computes the forward discrete Fourier transform independently for each row of a complex matrix in place using `Backward`. / 複素数行列の各行ごとに順方向離散フーリエ変換を `Backward` でインプレース計算します。 |
| `static void ForwardRows(MatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the forward discrete Fourier transform independently for each row of a complex matrix in place with the specified normalization. / 指定した正規化方式で複素数行列の各行ごとに順方向離散フーリエ変換をインプレース計算します。 |
| `static void Inverse(VectorSpan<Complex> x)` | Computes the inverse discrete Fourier transform of a complex vector in place using `Backward`. / 複素数ベクトルの逆離散フーリエ変換を `Backward` でインプレース計算します。 |
| `static void Inverse(VectorSpan<Complex> x, FourierNormalization normalization)` | Computes the inverse discrete Fourier transform of a complex vector in place with the specified normalization. / 指定した正規化方式で複素数ベクトルの逆離散フーリエ変換をインプレース計算します。 |
| `static void Inverse2D(MatrixSpan<Complex> x)` | Computes the two-dimensional inverse discrete Fourier transform of a complex matrix in place using `Backward`. / 複素数行列の 2 次元逆離散フーリエ変換を `Backward` でインプレース計算します。 |
| `static void Inverse2D(MatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the two-dimensional inverse discrete Fourier transform of a complex matrix in place with the specified normalization. / 指定した正規化方式で複素数行列の 2 次元逆離散フーリエ変換をインプレース計算します。 |
| `static void InverseColumns(MatrixSpan<Complex> x)` | Computes the inverse discrete Fourier transform independently for each column of a complex matrix in place using `Backward`. / 複素数行列の各列ごとに逆離散フーリエ変換を `Backward` でインプレース計算します。 |
| `static void InverseColumns(MatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the inverse discrete Fourier transform independently for each column of a complex matrix in place with the specified normalization. / 指定した正規化方式で複素数行列の各列ごとに逆離散フーリエ変換をインプレース計算します。 |
| `static void InverseRows(MatrixSpan<Complex> x)` | Computes the inverse discrete Fourier transform independently for each row of a complex matrix in place using `Backward`. / 複素数行列の各行ごとに逆離散フーリエ変換を `Backward` でインプレース計算します。 |
| `static void InverseRows(MatrixSpan<Complex> x, FourierNormalization normalization)` | Computes the inverse discrete Fourier transform independently for each row of a complex matrix in place with the specified normalization. / 指定した正規化方式で複素数行列の各行ごとに逆離散フーリエ変換をインプレース計算します。 |

### `enum FourierNormalization`

Specifies the scaling convention applied to discrete Fourier transforms. / 離散フーリエ変換に適用する正規化（スケーリング）方式を指定します。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `Backward` | No scaling on the forward transform and `1/n` on the inverse transform (default). / 順変換ではスケーリングを行わず、逆変換で `1/n` を掛けます（既定）。 |
| `Orthonormal` | Scales both forward and inverse transforms by `1/√n`, making the transform unitary. / 順変換・逆変換の両方に `1/√n` を掛け、ユニタリ変換にします。 |
| `Forward` | Scales the forward transform by `1/n` and applies no scaling on the inverse transform. / 順変換で `1/n` を掛け、逆変換ではスケーリングを行いません。 |

### `class FourierPlan`

Represents a reusable plan for computing discrete Fourier transforms of complex sequences of a fixed length. / 固定長の複素数列に対する離散フーリエ変換を繰り返し計算するための実行計画を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Length { get; }` | Gets the transform length. / 変換の長さを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static FourierPlan Create(int length)` | Gets or creates a complex Fourier transform plan for the specified length. / 指定した長さの複素フーリエ変換計画を取得または作成します。 |
| `VectorSpan<Complex> Forward(ReadOnlyVectorSpan<Complex> x, VectorSpan<Complex> destination)` | Computes the forward discrete Fourier transform of a complex vector using `Backward` and writes the result to `destination`. / 複素数ベクトルの順方向離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `VectorSpan<Complex> Forward(ReadOnlyVectorSpan<Complex> x, FourierNormalization normalization, VectorSpan<Complex> destination)` | Computes the forward discrete Fourier transform of a complex vector with the specified normalization and writes the result to `destination`. / 指定した正規化方式で複素数ベクトルの順方向離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> ForwardColumns(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Computes the forward discrete Fourier transform independently for each column of a matrix using `Backward`. / 行列の各列ごとに順方向離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> ForwardColumns(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the forward discrete Fourier transform independently for each column of a matrix with the specified normalization. / 指定した正規化方式で行列の各列ごとに順方向離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> ForwardRows(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Computes the forward discrete Fourier transform independently for each row of a matrix using `Backward`. / 行列の各行ごとに順方向離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> ForwardRows(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the forward discrete Fourier transform independently for each row of a matrix with the specified normalization. / 指定した正規化方式で行列の各行ごとに順方向離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `VectorSpan<Complex> Inverse(ReadOnlyVectorSpan<Complex> x, VectorSpan<Complex> destination)` | Computes the inverse discrete Fourier transform of a complex vector using `Backward` and writes the result to `destination`. / 複素数ベクトルの逆離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `VectorSpan<Complex> Inverse(ReadOnlyVectorSpan<Complex> x, FourierNormalization normalization, VectorSpan<Complex> destination)` | Computes the inverse discrete Fourier transform of a complex vector with the specified normalization and writes the result to `destination`. / 指定した正規化方式で複素数ベクトルの逆離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> InverseColumns(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Computes the inverse discrete Fourier transform independently for each column of a matrix using `Backward`. / 行列の各列ごとに逆離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> InverseColumns(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the inverse discrete Fourier transform independently for each column of a matrix with the specified normalization. / 指定した正規化方式で行列の各列ごとに逆離散フーリエ変換を計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> InverseRows(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<Complex> destination)` | Computes the inverse discrete Fourier transform independently for each row of a matrix using `Backward`. / 行列の各行ごとに逆離散フーリエ変換を `Backward` で計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> InverseRows(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the inverse discrete Fourier transform independently for each row of a matrix with the specified normalization. / 指定した正規化方式で行列の各行ごとに逆離散フーリエ変換を計算し、`destination` に書き込みます。 |

### `class RealFourierPlan`

Represents a reusable plan for computing discrete Fourier transforms of real-valued sequences of a fixed length. / 固定長の実数列に対する離散フーリエ変換を繰り返し計算するための実行計画を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Length { get; }` | Gets the length of the real-valued sequence. / 実数列の長さ `n` を取得します。 |
| `int SpectrumLength { get; }` | Gets the length of the one-sided Hermitian-symmetric spectrum. / 片側スペクトルの長さを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static RealFourierPlan Create(int length)` | Gets or creates a real Fourier transform plan for the specified length. / 指定した長さの実数フーリエ変換計画を取得または作成します。 |
| `VectorSpan<Complex> Forward(ReadOnlyVectorSpan<double> x, VectorSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform using `Backward` and writes the result to `destination`. / 実数ベクトルの片側スペクトルを `Backward` で計算し、`destination` に書き込みます。 |
| `VectorSpan<Complex> Forward(ReadOnlyVectorSpan<double> x, FourierNormalization normalization, VectorSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform with the specified normalization and writes the result to `destination`. / 指定した正規化方式で実数ベクトルの片側スペクトルを計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> ForwardColumns(ReadOnlyMatrixSpan<double> x, MatrixSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform independently for each column of a matrix using `Backward`. / 行列の各列ごとに実数 FFT の片側スペクトルを `Backward` で計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> ForwardColumns(ReadOnlyMatrixSpan<double> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform independently for each column of a matrix with the specified normalization. / 指定した正規化方式で行列の各列ごとに実数 FFT の片側スペクトルを計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> ForwardRows(ReadOnlyMatrixSpan<double> x, MatrixSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform independently for each row of a matrix using `Backward`. / 行列の各行ごとに実数 FFT の片側スペクトルを `Backward` で計算し、`destination` に書き込みます。 |
| `MatrixSpan<Complex> ForwardRows(ReadOnlyMatrixSpan<double> x, FourierNormalization normalization, MatrixSpan<Complex> destination)` | Computes the one-sided forward real discrete Fourier transform independently for each row of a matrix with the specified normalization. / 指定した正規化方式で行列の各行ごとに実数 FFT の片側スペクトルを計算し、`destination` に書き込みます。 |
| `VectorSpan<double> Inverse(ReadOnlyVectorSpan<Complex> x, VectorSpan<double> destination)` | Reconstructs a real vector from its one-sided spectrum using `Backward` and writes the result to `destination`. / 片側スペクトルから実数ベクトルを `Backward` で逆変換し、`destination` に書き込みます。 |
| `VectorSpan<double> Inverse(ReadOnlyVectorSpan<Complex> x, FourierNormalization normalization, VectorSpan<double> destination)` | Reconstructs a real vector from its one-sided spectrum with the specified normalization and writes the result to `destination`. / 指定した正規化方式で片側スペクトルから実数ベクトルを逆変換し、`destination` に書き込みます。 |
| `MatrixSpan<double> InverseColumns(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<double> destination)` | Reconstructs real columns from their one-sided spectra using `Backward` and writes the result to `destination`. / 行列の各列の片側スペクトルから実数列を `Backward` で逆変換し、`destination` に書き込みます。 |
| `MatrixSpan<double> InverseColumns(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<double> destination)` | Reconstructs real columns from their one-sided spectra with the specified normalization and writes the result to `destination`. / 指定した正規化方式で行列の各列の片側スペクトルから実数列を逆変換し、`destination` に書き込みます。 |
| `MatrixSpan<double> InverseRows(ReadOnlyMatrixSpan<Complex> x, MatrixSpan<double> destination)` | Reconstructs real rows from their one-sided spectra using `Backward` and writes the result to `destination`. / 行列の各行の片側スペクトルから実数列を `Backward` で逆変換し、`destination` に書き込みます。 |
| `MatrixSpan<double> InverseRows(ReadOnlyMatrixSpan<Complex> x, FourierNormalization normalization, MatrixSpan<double> destination)` | Reconstructs real rows from their one-sided spectra with the specified normalization and writes the result to `destination`. / 指定した正規化方式で行列の各行の片側スペクトルから実数列を逆変換し、`destination` に書き込みます。 |

### `enum WaveletBoundary`

Specifies the signal boundary extension mode used by discrete wavelet transforms. / 離散ウェーブレット変換における信号境界の拡張方式を指定します。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `Symmetric` | Half-point symmetric extension: `… x₂ x₁ \| x₁ … xₙ \| xₙ xₙ₋₁ …` (default). / 半標本対称拡張 `… x₂ x₁ \| x₁ … xₙ \| xₙ xₙ₋₁ …`（既定）。 |
| `Periodization` | Periodization producing minimal coefficient length `⌈n / 2⌉` (duplicates the last sample when `n` is odd). Yields an orthogonal transform for orthogonal wavelets. / 周期化。係数長が最小の `⌈n / 2⌉` となり（`n` が奇数のときは末尾を 1 点複製）、直交ウェーブレットでは変換が直交行列になります。 |
| `Zero` | Zero padding: `… 0 0 \| x₁ … xₙ \| 0 0 …`. / ゼロパディング `… 0 0 \| x₁ … xₙ \| 0 0 …`。 |
| `Constant` | Constant edge replication: `… x₁ x₁ \| x₁ … xₙ \| xₙ xₙ …`. / 端点の定数拡張 `… x₁ x₁ \| x₁ … xₙ \| xₙ xₙ …`。 |
| `Reflect` | Whole-point symmetric extension without repeating edge values: `… x₃ x₂ \| x₁ … xₙ \| xₙ₋₁ xₙ₋₂ …`. Requires `n ≥ 2`. / 全標本対称拡張（端点を繰り返さない）`… x₃ x₂ \| x₁ … xₙ \| xₙ₋₁ xₙ₋₂ …`。`n ≥ 2` が必要です。 |
| `Periodic` | Periodic extension: `… xₙ₋₁ xₙ \| x₁ … xₙ \| x₁ x₂ …`, producing coefficient length `⌊(n + F - 1) / 2⌋`. / 周期拡張 `… xₙ₋₁ xₙ \| x₁ … xₙ \| x₁ x₂ …`（`Periodization` とは異なり係数長は `⌊(n + F − 1) / 2⌋` です）。 |

### `class WaveletDecomposition`

Holds the result of a multilevel 1D discrete wavelet decomposition from `Decompose`. / `Decompose` による多段 1 次元離散ウェーブレット分解の結果を保持します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `Vector<double> Approximation { get; }` | Gets the coarsest-level approximation coefficients (`cA_n`). / 最も粗い段の近似係数（`cA_n`）を取得します。 |
| `WaveletBoundary Boundary { get; }` | Gets the boundary extension mode used for the decomposition. / 分解に使用した境界拡張方式を取得します。 |
| `IReadOnlyList<Vector<double>> Details { get; }` | Gets the detail coefficient vectors ordered from coarsest (`cD_n` at index 0) to finest (`cD_1` at the end). / 粗い段（先頭が `cD_n`）から細かい段（末尾が `cD_1`）の順に並んだ詳細係数の一覧を取得します。 |
| `int Length { get; }` | Gets the length of the original input signal. / 元の入力信号の長さを取得します。 |
| `int Levels { get; }` | Gets the number of decomposition levels. / 分解段数を取得します。 |
| `DiscreteWavelet Wavelet { get; }` | Gets the discrete wavelet used for the decomposition. / 分解に使用した離散ウェーブレットを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Vector<double> Detail(int level)` | Returns the detail coefficients at the specified 1-based level (`1` is the finest level `cD_1`; `Levels` is the coarsest). / 指定した段（1 が最も細かい `cD_1`、`Levels` が最も粗い段）の詳細係数を返します。 |

### `class WaveletDecomposition2D`

Holds the result of a multilevel 2D discrete wavelet decomposition from `Decompose2D`. / `Decompose2D` による多段 2 次元離散ウェーブレット分解の結果を保持します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `Matrix<double> Approximation { get; }` | Gets the coarsest-level approximation coefficients (`cA_n`). / 最も粗い段の近似係数（`cA_n`）を取得します。 |
| `WaveletBoundary Boundary { get; }` | Gets the boundary extension mode used for the decomposition. / 分解に使用した境界拡張方式を取得します。 |
| `int Columns { get; }` | Gets the column count of the original input matrix. / 元の入力行列の列数を取得します。 |
| `IReadOnlyList<(Matrix<double>, Matrix<double>, Matrix<double>)> Details { get; }` | Gets the detail subband triples (Horizontal, Vertical, Diagonal) ordered from coarsest to finest level. / 粗い段から細かい段へ並べた詳細係数（水平・垂直・対角）の組の一覧を取得します。 |
| `int Levels { get; }` | Gets the number of decomposition levels. / 分解段数を取得します。 |
| `int Rows { get; }` | Gets the row count of the original input matrix. / 元の入力行列の行数を取得します。 |
| `DiscreteWavelet Wavelet { get; }` | Gets the discrete wavelet used for the decomposition. / 分解に使用した離散ウェーブレットを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `(Matrix<double>, Matrix<double>, Matrix<double>) Detail(int level)` | Returns the detail subband triple at the specified 1-based level (`1` is the finest level; `Levels` is the coarsest). / 指定した段（1 が最も細かい段、`Levels` が最も粗い段）の詳細係数の組を返します。 |

### `class WaveletPacketTree`

Represents the result of a wavelet packet decomposition returned by `DecomposePackets`. / `DecomposePackets` が返すウェーブレットパケット分解の結果を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `WaveletBoundary Boundary { get; }` | Gets the boundary extension mode used for decomposition. / 分解に使用した境界拡張モードを取得します。 |
| `int Length { get; }` | Gets the length of the original input signal. / 元の入力信号の長さを取得します。 |
| `int Levels { get; }` | Gets the number of decomposition levels (the deepest level index). / 分解段数（最も深い段の番号）を取得します。 |
| `DiscreteWavelet Wavelet { get; }` | Gets the discrete wavelet used for decomposition. / 分解に使用した離散ウェーブレットを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `IReadOnlyList<(int, int)> BestBasis()` | Finds the wavelet packet basis that minimizes total `ShannonEntropy` across the tree. / `ShannonEntropy` の合計を最小にするウェーブレットパケット基底を求めます。 |
| `IReadOnlyList<(int, int)> BestBasis(Func<ReadOnlyVectorSpan<double>, double> cost)` | Finds the wavelet packet basis that minimizes the sum of an additive node cost function across the tree. / 加法的なノードコスト関数の合計を最小にするウェーブレットパケット基底を求めます。 |
| `static int FrequencyIndex(int naturalIndex)` | Converts a zero-based natural-order node index to its corresponding ascending frequency-order index (the inverse of `NaturalIndex`). / 0 始まりの自然順ノード番号を、周波数の昇順の番号（`NaturalIndex` の逆変換）に変換します。 |
| `MatrixSpan<double> Level(int level)` | Returns a writable view of all wavelet packet coefficients at the specified level in natural order. / 指定した段のすべてのウェーブレットパケット係数を自然順で参照する書き込み可能なビューを返します。 |
| `Matrix<double> LevelByFrequency(int level)` | Returns a newly allocated matrix containing all wavelet packet coefficients at the specified level ordered by ascending frequency. / 指定した段のウェーブレットパケット係数を周波数の昇順に並べた新しい行列を返します。 |
| `static int NaturalIndex(int frequencyIndex)` | Converts a zero-based frequency-ordered node index to its corresponding natural-order index using the Gray code `p ^ (p >> 1)`. / 0 始まりの周波数順ノード番号を、グレイ符号 `p ^ (p >> 1)` によって自然順のノード番号に変換します。 |
| `VectorSpan<double> Node(int level, int index)` | Returns a writable contiguous view of the coefficients for the specified node. / 指定したノードの係数を参照する書き込み可能な連続ビューを返します。 |
| `static double ShannonEntropy(ReadOnlyVectorSpan<double> coefficients)` | Computes the unnormalized Shannon entropy of the specified wavelet coefficients. / 指定したウェーブレット係数の非正規化シャノンエントロピーを計算します。 |

### `enum WaveletPadding`

Specifies the boundary padding mode used by the continuous wavelet transform. / 連続ウェーブレット変換における信号境界のパディング方式を指定します。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `Zero` | Zero-pads the signal to `Fourier.NextFastLength(2n - 1)` so edge values do not wrap around (default). / 長さ `Fourier.NextFastLength(2n − 1)` までゼロパディングして FFT を実行し、境界の回り込みを防ぎます（既定）。 |
| `Periodic` | Treats the signal as periodic with period `n` and transforms it directly without padding. / 信号を周期 `n` の周期信号とみなし、パディングなしで長さ `n` の FFT を実行します。 |

### `enum WaveletShrinkage`

Specifies how wavelet detail coefficients are shrunk by a threshold `T`. / しきい値 `T` によるウェーブレット係数の収縮方式を指定します。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `Soft` | Soft thresholding: `sign(x) · max(\|x\| - T, 0)` (default, equivalent to `SoftThreshold`). / 軟判定しきい値処理 `sign(x) · max(\|x\| − T, 0)`（既定。`SoftThreshold` と同一）。 |
| `Hard` | Hard thresholding: sets coefficients with `\|x\| < T` to zero and leaves all others unchanged. / 硬判定しきい値処理。`\|x\| < T` の係数を 0 にし、それ以外はそのまま残します。 |

### `enum WaveletThresholdRule`

Specifies the threshold selection rule used for wavelet denoising. / ウェーブレットノイズ除去におけるしきい値決定規則を指定します。

- 継承・実装: `IComparable`, `IConvertible`, `IFormattable`, `ISpanFormattable`

| 値 | 説明 |
| --- | --- |
| `Bayes` | Selects a subband-adaptive BayesShrink threshold from detail coefficient variance (default). / 詳細係数の分散からサブバンドごとに BayesShrink しきい値を決定します（既定）。 |
| `Universal` | Applies the VisuShrink universal threshold `σ · √(2 ln N)` (Donoho–Johnstone 1994) to all detail subbands, where `N` is the number of signal samples. / VisuShrink（Donoho–Johnstone 1994 の普遍しきい値）を適用し、すべての詳細係数に `σ · √(2 ln N)`（`N` は信号標本数）を使用します。 |

### `static class Wavelets`

Provides discrete, stationary, packet, and continuous wavelet transforms, signal reconstruction, and wavelet denoising. / 離散・定常・パケット・連続ウェーブレット変換、信号の再構成、およびウェーブレットノイズ除去を提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static double BayesThreshold(ReadOnlyVectorSpan<double> detail, double noiseLevel)` | Computes the BayesShrink threshold `sigma^2 / sqrt(max(mean(d_i^2) - sigma^2, eps))` for a 1D detail vector, where `eps = 2^-52`. / 1 次元詳細係数ベクトルに対する BayesShrink のしきい値 `sigma^2 / sqrt(max(mean(d_i^2) - sigma^2, eps))`（`eps = 2^-52`）を計算します。 |
| `static double BayesThreshold(ReadOnlyMatrixSpan<double> detail, double noiseLevel)` | Computes the BayesShrink threshold for a 2D detail coefficient matrix, accumulating squared values in column-major order. / 2 次元詳細係数行列に対する BayesShrink のしきい値を計算します（二乗和は列優先の順に集計します）。 |
| `static int CoefficientLength(int length, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes the length of the approximation or detail coefficient vector produced by a single level of the discrete wavelet transform. / 離散ウェーブレット変換の 1 段で生成される近似係数または詳細係数の長さを計算します。 |
| `static Vector<double> ConeOfInfluence(int length, ContinuousWavelet wavelet, double sampleSpacing)` | Computes the cone of influence (COI) scale boundary at each sample index for a continuous wavelet transform. / 連続ウェーブレット変換の各時刻において境界の影響を受けるスケールの目安（Cone of Influence）を計算します。 |
| `static Matrix<Complex> Continuous(ReadOnlyVectorSpan<double> x, ReadOnlyVectorSpan<double> scales, ContinuousWavelet wavelet, double sampleSpacing)` | Computes the continuous wavelet transform (CWT) of a signal at the specified scales using zero padding. / ゼロパディングを用いて、指定したスケールにおける入力信号の連続ウェーブレット変換（CWT）を計算します。 |
| `static Matrix<Complex> Continuous(ReadOnlyVectorSpan<double> x, ReadOnlyVectorSpan<double> scales, ContinuousWavelet wavelet, double sampleSpacing, WaveletPadding padding)` | Computes the continuous wavelet transform (CWT) of a signal at the specified scales and padding mode. / 指定したスケールとパディング方式で、入力信号の連続ウェーブレット変換（CWT）を計算します。 |
| `static MatrixSpan<Complex> Continuous(ReadOnlyVectorSpan<double> x, ReadOnlyVectorSpan<double> scales, ContinuousWavelet wavelet, double sampleSpacing, WaveletPadding padding, MatrixSpan<Complex> destination)` | Computes the continuous wavelet transform (CWT) of a signal and writes the complex coefficients into `destination`. / 連続ウェーブレット変換（CWT）を計算し、複素係数を `destination` へ書き込みます。 |
| `static WaveletDecomposition Decompose(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet)` | Computes a multi-level discrete wavelet decomposition using the maximum useful level and symmetric boundary extension. / 最大有効段数と対称境界拡張を用いて、入力信号の多段離散ウェーブレット分解を計算します。 |
| `static WaveletDecomposition Decompose(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes a multi-level discrete wavelet decomposition using the maximum useful level and the specified boundary extension. / 最大有効段数と指定した境界拡張モードを用いて、入力信号の多段離散ウェーブレット分解を計算します。 |
| `static WaveletDecomposition Decompose(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, int levels)` | Computes a multi-level discrete wavelet decomposition to the specified number of levels using symmetric boundary extension. / 指定した段数と対称境界拡張を用いて、入力信号の多段離散ウェーブレット分解を計算します。 |
| `static WaveletDecomposition Decompose(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, int levels, WaveletBoundary boundary)` | Computes a multi-level discrete wavelet decomposition to the specified number of levels and boundary extension. / 指定した段数および境界拡張モードで、入力信号の多段離散ウェーブレット分解を計算します。 |
| `static WaveletDecomposition2D Decompose2D(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet)` | Computes a multi-level 2D discrete wavelet decomposition using the maximum useful level and symmetric boundary extension. / 最大有効段数と対称境界拡張を用いて、行列の多段 2 次元離散ウェーブレット分解を計算します。 |
| `static WaveletDecomposition2D Decompose2D(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes a multi-level 2D discrete wavelet decomposition using the maximum useful level and the specified boundary extension. / 最大有効段数と指定した境界拡張モードを用いて、行列の多段 2 次元離散ウェーブレット分解を計算します。 |
| `static WaveletDecomposition2D Decompose2D(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet, int levels)` | Computes a multi-level 2D discrete wavelet decomposition to the specified number of levels using symmetric boundary extension. / 指定した段数と対称境界拡張を用いて、行列の多段 2 次元離散ウェーブレット分解を計算します。 |
| `static WaveletDecomposition2D Decompose2D(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet, int levels, WaveletBoundary boundary)` | Computes a multi-level 2D discrete wavelet decomposition to the specified number of levels and boundary extension. / 指定した段数および境界拡張モードで、行列の多段 2 次元離散ウェーブレット分解を計算します。 |
| `static WaveletPacketTree DecomposePackets(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet)` | Computes the wavelet packet decomposition of a signal using the maximum useful level and symmetric boundary extension. / 最大有効段数と対称境界拡張を用いて、入力信号のウェーブレットパケット分解を計算します。 |
| `static WaveletPacketTree DecomposePackets(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes the wavelet packet decomposition of a signal using the maximum useful level and the specified boundary extension. / 最大有効段数と指定した境界拡張モードを用いて、入力信号のウェーブレットパケット分解を計算します。 |
| `static WaveletPacketTree DecomposePackets(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, int levels)` | Computes the wavelet packet decomposition of a signal to the specified number of levels using symmetric boundary extension. / 指定した段数と対称境界拡張を用いて、入力信号のウェーブレットパケット分解を計算します。 |
| `static WaveletPacketTree DecomposePackets(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, int levels, WaveletBoundary boundary)` | Computes the wavelet packet decomposition of a signal to the specified number of levels and boundary extension. / 指定した段数および境界拡張モードで、入力信号のウェーブレットパケット分解を計算します。 |
| `static Vector<double> Denoise(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet)` | Denoises a 1D signal by wavelet thresholding using BayesShrink and soft thresholding. / BayesShrink と軟判定しきい値処理により、1 次元信号のノイズを除去します。 |
| `static Vector<double> Denoise(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, WaveletThresholdRule rule, WaveletShrinkage shrinkage)` | Denoises a 1D signal by wavelet thresholding using the specified threshold rule and shrinkage function. / 指定したしきい値ルールと縮小方式を用いて、1 次元信号のノイズを除去します。 |
| `static Vector<double> Denoise(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, WaveletThresholdRule rule, WaveletShrinkage shrinkage, int levels)` | Denoises a 1D signal by wavelet thresholding using the specified threshold rule, shrinkage function, and decomposition depth. / 指定したしきい値ルール、縮小方式、および分解段数を用いて、1 次元信号のノイズを除去します。 |
| `static Vector<double> Denoise(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, WaveletThresholdRule rule, WaveletShrinkage shrinkage, int levels, double noiseLevel)` | Denoises a 1D signal by wavelet thresholding using the specified parameters and a known noise standard deviation. / 既知のノイズ標準偏差と指定した設定を用いて、1 次元信号のノイズを除去します。 |
| `static Matrix<double> Denoise2D(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet)` | Denoises a 2D signal matrix by wavelet thresholding using BayesShrink and soft thresholding. / BayesShrink と軟判定しきい値処理により、2 次元信号行列のノイズを除去します。 |
| `static Matrix<double> Denoise2D(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet, WaveletThresholdRule rule, WaveletShrinkage shrinkage)` | Denoises a 2D signal matrix by wavelet thresholding using the specified threshold rule and shrinkage function. / 指定したしきい値ルールと縮小方式を用いて、2 次元信号行列のノイズを除去します。 |
| `static Matrix<double> Denoise2D(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet, WaveletThresholdRule rule, WaveletShrinkage shrinkage, int levels)` | Denoises a 2D signal matrix by wavelet thresholding using the specified threshold rule, shrinkage function, and decomposition depth. / 指定したしきい値ルール、縮小方式、および分解段数を用いて、2 次元信号行列のノイズを除去します。 |
| `static Matrix<double> Denoise2D(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet, WaveletThresholdRule rule, WaveletShrinkage shrinkage, int levels, double noiseLevel)` | Denoises a 2D signal matrix by wavelet thresholding using the specified parameters and a known noise standard deviation. / 既知のノイズ標準偏差と指定した設定を用いて、2 次元信号行列のノイズを除去します。 |
| `static double EstimateNoise(ReadOnlyVectorSpan<double> detail)` | Estimates the noise standard deviation from a 1D detail coefficient vector using the median absolute deviation (MAD). / 中央絶対偏差（MAD）を用いて、1 次元詳細係数ベクトルからノイズの標準偏差を推定します。 |
| `static double EstimateNoise(ReadOnlyMatrixSpan<double> detail)` | Estimates the noise standard deviation from a 2D detail coefficient matrix using the median absolute deviation (MAD). / 中央絶対偏差（MAD）を用いて、2 次元詳細係数行列からノイズの標準偏差を推定します。 |
| `static (Vector<double>, Vector<double>) Forward(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet)` | Computes a single-level discrete wavelet transform using symmetric boundary extension. / 対称境界拡張を用いて 1 段の離散ウェーブレット変換を計算します。 |
| `static (Vector<double>, Vector<double>) Forward(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes a single-level discrete wavelet transform using the specified boundary extension. / 指定した境界拡張モードを用いて 1 段の離散ウェーブレット変換を計算します。 |
| `static void Forward(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, WaveletBoundary boundary, VectorSpan<double> approximation, VectorSpan<double> detail)` | Computes a single-level discrete wavelet transform and writes the coefficients into the specified destination spans. / 1 段の離散ウェーブレット変換を計算し、指定した出力先スパンへ係数を書き込みます。 |
| `static (Matrix<double>, Matrix<double>, Matrix<double>, Matrix<double>) Forward2D(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet)` | Computes a single-level 2D discrete wavelet transform along both axes of a matrix using symmetric boundary extension. / 対称境界拡張を用いて、行列の両軸に対して 1 段の 2 次元離散ウェーブレット変換を計算します。 |
| `static (Matrix<double>, Matrix<double>, Matrix<double>, Matrix<double>) Forward2D(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes a single-level 2D discrete wavelet transform along both axes of a matrix using the specified boundary extension. / 指定した境界拡張モードを用いて、行列の両軸に対して 1 段の 2 次元離散ウェーブレット変換を計算します。 |
| `static (Matrix<double>, Matrix<double>) ForwardColumns(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet)` | Computes a single-level discrete wavelet transform along each column of a matrix using symmetric boundary extension. / 対称境界拡張を用いて、行列の各列に対して 1 段の離散ウェーブレット変換を計算します。 |
| `static (Matrix<double>, Matrix<double>) ForwardColumns(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes a single-level discrete wavelet transform along each column of a matrix using the specified boundary extension. / 指定した境界拡張モードを用いて、行列の各列に対して 1 段の離散ウェーブレット変換を計算します。 |
| `static (Matrix<double>, Matrix<double>) ForwardRows(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet)` | Computes a single-level discrete wavelet transform along each row of a matrix using symmetric boundary extension. / 対称境界拡張を用いて、行列の各行に対して 1 段の離散ウェーブレット変換を計算します。 |
| `static (Matrix<double>, Matrix<double>) ForwardRows(ReadOnlyMatrixSpan<double> x, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes a single-level discrete wavelet transform along each row of a matrix using the specified boundary extension. / 指定した境界拡張モードを用いて、行列の各行に対して 1 段の離散ウェーブレット変換を計算します。 |
| `static Vector<double> GeometricScales(double smallest, double octaveFraction, int count)` | Generates a geometric progression of scales `s_j = s0 * 2^(j * delta_j)` for `j = 0 .. count - 1`. / 等比数列のスケール `s_j = s0 * 2^(j * delta_j)`（`j = 0 .. count - 1`）を生成します。 |
| `static Vector<double> Inverse(ReadOnlyVectorSpan<double> approximation, ReadOnlyVectorSpan<double> detail, DiscreteWavelet wavelet)` | Computes a single-level inverse discrete wavelet transform using symmetric boundary extension. / 対称境界拡張を用いて 1 段の離散ウェーブレット逆変換を計算します。 |
| `static Vector<double> Inverse(ReadOnlyVectorSpan<double> approximation, ReadOnlyVectorSpan<double> detail, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes a single-level inverse discrete wavelet transform using the specified boundary extension. / 指定した境界拡張モードを用いて 1 段の離散ウェーブレット逆変換を計算します。 |
| `static VectorSpan<double> Inverse(ReadOnlyVectorSpan<double> approximation, ReadOnlyVectorSpan<double> detail, DiscreteWavelet wavelet, WaveletBoundary boundary, VectorSpan<double> destination)` | Computes a single-level inverse discrete wavelet transform and writes the reconstructed signal into `destination`. / 1 段の離散ウェーブレット逆変換を計算し、再構成した信号を `destination` へ書き込みます。 |
| `static Matrix<double> Inverse2D(ReadOnlyMatrixSpan<double> approximation, ReadOnlyMatrixSpan<double> horizontal, ReadOnlyMatrixSpan<double> vertical, ReadOnlyMatrixSpan<double> diagonal, DiscreteWavelet wavelet)` | Computes a single-level 2D inverse discrete wavelet transform using symmetric boundary extension. / 対称境界拡張を用いて、1 段の 2 次元離散ウェーブレット逆変換を計算します。 |
| `static Matrix<double> Inverse2D(ReadOnlyMatrixSpan<double> approximation, ReadOnlyMatrixSpan<double> horizontal, ReadOnlyMatrixSpan<double> vertical, ReadOnlyMatrixSpan<double> diagonal, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes a single-level 2D inverse discrete wavelet transform using the specified boundary extension. / 指定した境界拡張モードを用いて、1 段の 2 次元離散ウェーブレット逆変換を計算します。 |
| `static Matrix<double> InverseColumns(ReadOnlyMatrixSpan<double> approximation, ReadOnlyMatrixSpan<double> detail, DiscreteWavelet wavelet)` | Computes a single-level inverse discrete wavelet transform along each column of a matrix using symmetric boundary extension. / 対称境界拡張を用いて、行列の各列に対して 1 段の離散ウェーブレット逆変換を計算します。 |
| `static Matrix<double> InverseColumns(ReadOnlyMatrixSpan<double> approximation, ReadOnlyMatrixSpan<double> detail, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes a single-level inverse discrete wavelet transform along each column of a matrix using the specified boundary extension. / 指定した境界拡張モードを用いて、行列の各列に対して 1 段の離散ウェーブレット逆変換を計算します。 |
| `static Vector<double> InverseContinuous(ReadOnlyMatrixSpan<Complex> coefficients, ReadOnlyVectorSpan<double> scales, ContinuousWavelet wavelet, double sampleSpacing)` | Approximately reconstructs a real-valued signal from its continuous wavelet transform coefficients. / 連続ウェーブレット変換の係数から実数信号を近似的に再構成します。 |
| `static VectorSpan<double> InverseContinuous(ReadOnlyMatrixSpan<Complex> coefficients, ReadOnlyVectorSpan<double> scales, ContinuousWavelet wavelet, double sampleSpacing, VectorSpan<double> destination)` | Approximately reconstructs a real-valued signal from its continuous wavelet transform coefficients into `destination`. / 連続ウェーブレット変換の係数から実数信号を近似的に再構成し、`destination` へ書き込みます。 |
| `static int InverseLength(int coefficientLength, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes the signal length produced by a single level of the inverse discrete wavelet transform. / 離散ウェーブレット逆変換の 1 段で生成される信号の長さを計算します。 |
| `static Vector<double> InverseMaximalOverlap(ReadOnlyMatrixSpan<double> coefficients, DiscreteWavelet wavelet)` | Reconstructs a signal from its maximal overlap discrete wavelet transform (MODWT) coefficients. / 最大重複離散ウェーブレット変換（MODWT）の係数行列から信号を再構成します。 |
| `static VectorSpan<double> InverseMaximalOverlap(ReadOnlyMatrixSpan<double> coefficients, DiscreteWavelet wavelet, VectorSpan<double> destination)` | Reconstructs a signal from its maximal overlap discrete wavelet transform (MODWT) coefficients into `destination`. / 最大重複離散ウェーブレット変換（MODWT）の係数行列から信号を再構成し、`destination` へ書き込みます。 |
| `static Matrix<double> InverseRows(ReadOnlyMatrixSpan<double> approximation, ReadOnlyMatrixSpan<double> detail, DiscreteWavelet wavelet)` | Computes a single-level inverse discrete wavelet transform along each row of a matrix using symmetric boundary extension. / 対称境界拡張を用いて、行列の各行に対して 1 段の離散ウェーブレット逆変換を計算します。 |
| `static Matrix<double> InverseRows(ReadOnlyMatrixSpan<double> approximation, ReadOnlyMatrixSpan<double> detail, DiscreteWavelet wavelet, WaveletBoundary boundary)` | Computes a single-level inverse discrete wavelet transform along each row of a matrix using the specified boundary extension. / 指定した境界拡張モードを用いて、行列の各行に対して 1 段の離散ウェーブレット逆変換を計算します。 |
| `static Vector<double> InverseStationary(ReadOnlyMatrixSpan<double> coefficients, DiscreteWavelet wavelet)` | Reconstructs a signal from its stationary wavelet transform (SWT) coefficients. / 定常ウェーブレット変換（SWT）の係数行列から信号を再構成します。 |
| `static VectorSpan<double> InverseStationary(ReadOnlyMatrixSpan<double> coefficients, DiscreteWavelet wavelet, VectorSpan<double> destination)` | Reconstructs a signal from its stationary wavelet transform (SWT) coefficients into `destination`. / 定常ウェーブレット変換（SWT）の係数行列から信号を再構成し、`destination` へ書き込みます。 |
| `static int MaxLevel(int length, DiscreteWavelet wavelet)` | Computes the maximum useful decomposition level at which at least one coefficient remains free of boundary effects. / 境界の影響を受けない係数が残る最大分解段数を計算します。 |
| `static int MaxLevel(int rows, int columns, DiscreteWavelet wavelet)` | Computes the maximum useful 2D decomposition level at which at least one coefficient remains free of boundary effects along both axes. / 両軸について境界の影響を受けない係数が残る最大分解段数を計算します。 |
| `static Matrix<double> MaximalOverlap(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, int levels)` | Computes the maximal overlap discrete wavelet transform (MODWT) of a signal. / 入力信号の最大重複離散ウェーブレット変換（MODWT）を計算します。 |
| `static MatrixSpan<double> MaximalOverlap(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, MatrixSpan<double> destination)` | Computes the maximal overlap discrete wavelet transform (MODWT) and writes the coefficients into `destination`. / 最大重複離散ウェーブレット変換（MODWT）を計算し、係数を `destination` へ書き込みます。 |
| `static Matrix<double> MaximalOverlapMultiresolution(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, int levels)` | Computes the MODWT multiresolution analysis (MRA) components of a signal. / MODWT による多重解像度解析（MRA）の成分を計算します。 |
| `static Vector<double> Reconstruct(WaveletDecomposition decomposition)` | Reconstructs a signal from its multi-level discrete wavelet decomposition. / 多段離散ウェーブレット分解から元の信号を再構成します。 |
| `static Matrix<double> Reconstruct(WaveletDecomposition2D decomposition)` | Reconstructs a matrix from its multi-level 2D discrete wavelet decomposition. / 多段 2 次元離散ウェーブレット分解から元の行列を再構成します。 |
| `static Vector<double> Reconstruct(WaveletPacketTree tree, IEnumerable<(int, int)> basis)` | Reconstructs a signal from the specified wavelet packet basis. / 指定したウェーブレットパケット基底から信号を再構成します。 |
| `static Vector<double> Reconstruct(WaveletPacketTree tree, int level)` | Reconstructs a signal from all wavelet packet nodes at the specified level. / 指定した段の全ノードから信号を再構成します。 |
| `static void Shrink(VectorSpan<double> coefficients, double threshold, WaveletShrinkage shrinkage)` | Applies thresholding to a vector of wavelet coefficients in place. / ウェーブレット係数のベクトルに対してインプレースでしきい値処理を適用します。 |
| `static void Shrink(MatrixSpan<double> coefficients, double threshold, WaveletShrinkage shrinkage)` | Applies thresholding to a matrix of wavelet coefficients in place. / ウェーブレット係数の行列に対してインプレースでしきい値処理を適用します。 |
| `static Matrix<double> Stationary(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, int levels)` | Computes the undecimated stationary wavelet transform (SWT) of a signal. / 入力信号の定常ウェーブレット変換（SWT）を計算します。 |
| `static MatrixSpan<double> Stationary(ReadOnlyVectorSpan<double> x, DiscreteWavelet wavelet, MatrixSpan<double> destination)` | Computes the undecimated stationary wavelet transform (SWT) and writes the coefficients into `destination`. / 定常ウェーブレット変換（SWT）を計算し、係数を `destination` へ書き込みます。 |
| `static double UniversalThreshold(double noiseLevel, long count)` | Computes the universal (VisuShrink) threshold `sigma * sqrt(2 * ln(N))`. / 普遍しきい値（VisuShrink）`sigma * sqrt(2 * ln(N))` を計算します。 |

### `static class XMathExtensions`

Provides signal processing extension members for `XMath`, including convolution, cross-correlation, and autocorrelation. / 畳み込み・相互相関・自己相関など、`XMath` に対する信号処理の拡張メンバーを提供します。

- 呼び出し形式: `using Tuna.SignalProcessing;` のうえで `XMath.<Method>(...)` として呼び出します（`using static` では解決されません）。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static Vector<T> AutoCorrelate<T>(ReadOnlyVectorSpan<T> x, int maxLag)  (+2 overloads)` | Computes the unnormalized autocorrelation of a vector for lags `0` through `maxLag`. / ベクトルの非正規化自己相関をラグ `0` から `maxLag` まで計算します。 |
| `static Vector<T> AutoCorrelate<T>(ReadOnlyVectorSpan<T> x, int maxLag, ConvolutionMethod method)  (+2 overloads)` | Computes the unnormalized autocorrelation of a vector for lags `0` through `maxLag` using the specified method. / 指定した計算方式でベクトルの非正規化自己相関をラグ `0` から `maxLag` まで計算します。 |
| `static VectorSpan<T> AutoCorrelate<T>(ReadOnlyVectorSpan<T> x, int maxLag, VectorSpan<T> destination)  (+2 overloads)` | Computes the unnormalized autocorrelation of a vector and writes the result to `destination`. / ベクトルの非正規化自己相関を計算し、`destination` に書き込みます。 |
| `static VectorSpan<T> AutoCorrelate<T>(ReadOnlyVectorSpan<T> x, int maxLag, ConvolutionMethod method, VectorSpan<T> destination)  (+2 overloads)` | Computes the unnormalized autocorrelation of a vector using the specified method and writes the result to `destination`. / 指定した計算方式でベクトルの非正規化自己相関を計算し、`destination` に書き込みます。 |
| `static Matrix<T> ColumnAutoCorrelations<T>(ReadOnlyMatrixSpan<T> x, int maxLag)  (+2 overloads)` | Computes the unnormalized autocorrelation independently for each column of a matrix. / 行列の各列ごとに非正規化自己相関を計算します。 |
| `static Matrix<T> ColumnAutoCorrelations<T>(ReadOnlyMatrixSpan<T> x, int maxLag, ConvolutionMethod method)  (+2 overloads)` | Computes the unnormalized autocorrelation independently for each column of a matrix using the specified method. / 指定した計算方式で行列の各列ごとに非正規化自己相関を計算します。 |
| `static MatrixSpan<T> ColumnAutoCorrelations<T>(ReadOnlyMatrixSpan<T> x, int maxLag, MatrixSpan<T> destination)  (+2 overloads)` | Computes the unnormalized autocorrelation independently for each column of a matrix and writes the result to `destination`. / 行列の各列ごとに非正規化自己相関を計算し、`destination` に書き込みます。 |
| `static MatrixSpan<T> ColumnAutoCorrelations<T>(ReadOnlyMatrixSpan<T> x, int maxLag, ConvolutionMethod method, MatrixSpan<T> destination)  (+2 overloads)` | Computes the unnormalized autocorrelation independently for each column of a matrix using the specified method and writes the result to `destination`. / 指定した計算方式で行列の各列ごとに非正規化自己相関を計算し、`destination` に書き込みます。 |
| `static Vector<T> Convolve<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Computes the linear convolution of two vectors using `Full` and `Auto`. / 2 つのベクトルの線形畳み込みを `Full` および `Auto` で計算します。 |
| `static Vector<T> Convolve<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, ConvolutionMode mode)  (+2 overloads)` | Computes the linear convolution of two vectors with the specified output mode. / 指定した出力範囲で 2 つのベクトルの線形畳み込みを計算します。 |
| `static VectorSpan<T> Convolve<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Computes the linear convolution of two vectors using `Full` and writes the result to `destination`. / 2 つのベクトルの線形畳み込みを `Full` で計算し、`destination` に書き込みます。 |
| `static Vector<T> Convolve<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, ConvolutionMode mode, ConvolutionMethod method)  (+2 overloads)` | Computes the linear convolution of two vectors with the specified output mode and computation method. / 指定した出力範囲と計算方式で 2 つのベクトルの線形畳み込みを計算します。 |
| `static VectorSpan<T> Convolve<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, ConvolutionMode mode, VectorSpan<T> destination)  (+2 overloads)` | Computes the linear convolution of two vectors with the specified output mode and writes the result to `destination`. / 指定した出力範囲で 2 つのベクトルの線形畳み込みを計算し、`destination` に書き込みます。 |
| `static VectorSpan<T> Convolve<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, ConvolutionMode mode, ConvolutionMethod method, VectorSpan<T> destination)  (+2 overloads)` | Computes the linear convolution of two vectors with the specified mode and method and writes the result to `destination`. / 指定した出力範囲と計算方式で 2 つのベクトルの線形畳み込みを計算し、`destination` に書き込みます。 |
| `static Vector<T> Correlate<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y)  (+2 overloads)` | Computes the cross-correlation of two vectors using `Full` and `Auto`. / 2 つのベクトルの相互相関を `Full` および `Auto` で計算します。 |
| `static Vector<T> Correlate<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, ConvolutionMode mode)  (+2 overloads)` | Computes the cross-correlation of two vectors with the specified output mode. / 指定した出力範囲で 2 つのベクトルの相互相関を計算します。 |
| `static VectorSpan<T> Correlate<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, VectorSpan<T> destination)  (+2 overloads)` | Computes the cross-correlation of two vectors using `Full` and writes the result to `destination`. / 2 つのベクトルの相互相関を `Full` で計算し、`destination` に書き込みます。 |
| `static Vector<T> Correlate<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, ConvolutionMode mode, ConvolutionMethod method)  (+2 overloads)` | Computes the cross-correlation of two vectors with the specified output mode and computation method. / 指定した出力範囲と計算方式で 2 つのベクトルの相互相関を計算します。 |
| `static VectorSpan<T> Correlate<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, ConvolutionMode mode, VectorSpan<T> destination)  (+2 overloads)` | Computes the cross-correlation of two vectors with the specified output mode and writes the result to `destination`. / 指定した出力範囲で 2 つのベクトルの相互相関を計算し、`destination` に書き込みます。 |
| `static VectorSpan<T> Correlate<T>(ReadOnlyVectorSpan<T> x, ReadOnlyVectorSpan<T> y, ConvolutionMode mode, ConvolutionMethod method, VectorSpan<T> destination)  (+2 overloads)` | Computes the cross-correlation of two vectors with the specified mode and method and writes the result to `destination`. / 指定した出力範囲と計算方式で 2 つのベクトルの相互相関を計算し、`destination` に書き込みます。 |
| `static Matrix<T> RowAutoCorrelations<T>(ReadOnlyMatrixSpan<T> x, int maxLag)  (+2 overloads)` | Computes the unnormalized autocorrelation independently for each row of a matrix. / 行列の各行ごとに非正規化自己相関を計算します。 |
| `static Matrix<T> RowAutoCorrelations<T>(ReadOnlyMatrixSpan<T> x, int maxLag, ConvolutionMethod method)  (+2 overloads)` | Computes the unnormalized autocorrelation independently for each row of a matrix using the specified method. / 指定した計算方式で行列の各行ごとに非正規化自己相関を計算します。 |
| `static MatrixSpan<T> RowAutoCorrelations<T>(ReadOnlyMatrixSpan<T> x, int maxLag, MatrixSpan<T> destination)  (+2 overloads)` | Computes the unnormalized autocorrelation independently for each row of a matrix and writes the result to `destination`. / 行列の各行ごとに非正規化自己相関を計算し、`destination` に書き込みます。 |
| `static MatrixSpan<T> RowAutoCorrelations<T>(ReadOnlyMatrixSpan<T> x, int maxLag, ConvolutionMethod method, MatrixSpan<T> destination)  (+2 overloads)` | Computes the unnormalized autocorrelation independently for each row of a matrix using the specified method and writes the result to `destination`. / 指定した計算方式で行列の各行ごとに非正規化自己相関を計算し、`destination` に書き込みます。 |

## Tuna.Statistics.Distributions

### `readonly struct BernoulliDistribution`

Represents the Bernoulli distribution taking value 1 with probability `p` and 0 with probability `1 - p`. / 確率 `p` で 1、確率 `1 - p` で 0 をとるベルヌーイ分布を表します。

- 継承・実装: `IDiscreteDistribution`, `IUnivariateDistribution<long>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `BernoulliDistribution(double probability)` | Initializes a new instance of `BernoulliDistribution` with the specified success probability. / 成功確率を指定して `BernoulliDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `long Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Probability { get; }` | Gets the success probability `p`. / 成功確率 `p` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `long SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `long SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(long k)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ k)`. / 累積分布関数（CDF）`P(X ≤ k)` を評価します。 |
| `long InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `long InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `long InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `long InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(long k)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ k)`. / 累積分布関数の自然対数 `ln P(X ≤ k)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<long> k)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of Bernoulli log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ベルヌーイ分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode probability, long k)` | Records the Bernoulli log cumulative probability and its derivative with respect to the success probability. / ベルヌーイ分布の対数累積確率と成功確率に関する微分を記録します。 |
| `void LogCdf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the Bernoulli log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ベルヌーイ分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the Bernoulli log cumulative probability for each observation as a single operation. / ベルヌーイ分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the Bernoulli log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてベルヌーイ分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogPmf(long k)` | Evaluates the natural logarithm of the probability mass function at the specified integer. / 指定した整数点で確率質量関数の自然対数を評価します。 |
| `Vector<double> LogPmf(ReadOnlyVectorSpan<long> k)` | Evaluates the log probability mass at each point. / 各評価点で確率質量関数の自然対数を評価します。 |
| `static ScalarNode LogPmf(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of Bernoulli log masses with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ベルヌーイ分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPmf(ScalarNode probability, long k)` | Records the Bernoulli log probability mass and its derivative with respect to the success probability. / ベルヌーイ分布の対数確率質量と成功確率に関する微分を記録します。 |
| `static ScalarNode LogPmf(ScalarNode probability, ReadOnlyVectorSpan<long> observations)` | Records the Bernoulli log likelihood of independent observations as a single operation. / ベルヌーイ分布に従う独立な観測値の対数尤度を 1 回の演算として記録します。 |
| `void LogPmf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log probability mass at each point and writes the results to the destination. / 各評価点で確率質量関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogPmfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the Bernoulli log probability mass for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ベルヌーイ分布の観測ごとの対数確率質量を評価します。 |
| `static VectorNode<double> LogPmfPointwise(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the Bernoulli log mass for each observation as a single operation. / ベルヌーイ分布の観測ごとの対数確率質量を 1 回の演算として記録します。 |
| `static void LogPmfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the Bernoulli log probability mass for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてベルヌーイ分布の観測ごとの対数確率質量を評価し、出力先へ書き込みます。 |
| `double LogSf(long k)` | Evaluates the natural logarithm of the survival function, `ln P(X > k)`. / 生存関数の自然対数 `ln P(X > k)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<long> k)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `static ScalarNode LogSf(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of Bernoulli log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ベルヌーイ分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode probability, long k)` | Records the Bernoulli log survival probability and its derivative with respect to the success probability. / ベルヌーイ分布の対数上側確率と成功確率に関する微分を記録します。 |
| `void LogSf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the Bernoulli log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ベルヌーイ分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the Bernoulli log survival probability for each observation as a single operation. / ベルヌーイ分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the Bernoulli log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてベルヌーイ分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pmf(long k)` | Evaluates the probability mass function (PMF) at the specified integer. / 指定した整数点で確率質量関数（PMF）を評価します。 |
| `long Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<long> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(long k)` | Evaluates the survival function, `P(X > k)`. / 生存関数（上側累積確率）`P(X > k)` を評価します。 |

### `readonly struct BetaDistribution`

Represents the beta distribution on `[0, 1]` with shape parameters `α` and `β`. / 形状パラメーター `α`、`β` を持つ `[0, 1]` 上のベータ分布を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `BetaDistribution(double alpha, double beta)` | Initializes a new instance of `BetaDistribution` with the specified shape parameters. / 2 つの形状パラメーターを指定して `BetaDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Alpha { get; }` | Gets the first shape parameter `α`. / 第 1 形状パラメーター `α` を取得します。 |
| `double Beta { get; }` | Gets the second shape parameter `β`. / 第 2 形状パラメーター `β` を取得します。 |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> alpha, ScalarSetNode<double> beta, ReadOnlyVectorSpan<double> observations)` | Records the sum of beta log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ベータ分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode alpha, ScalarNode beta, ScalarNode x)` | Records the beta log cumulative probability and its derivatives. / ベータ分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> alpha, ScalarSet<double> beta, ReadOnlyVectorSpan<double> observations)` | Evaluates the beta log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ベータ分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> alpha, ScalarSetNode<double> beta, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the beta log cumulative probability for each observation as a single operation. / ベータ分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> alpha, ScalarSet<double> beta, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the beta log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてベータ分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> alpha, ScalarSetNode<double> beta, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of beta log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、ベータ分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode alpha, ScalarNode beta, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the beta log interval probability `ln(F(u) - F(l))` and its derivatives. / ベータ分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> alpha, ScalarSet<double> beta, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the beta log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、ベータ分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> alpha, ScalarSetNode<double> beta, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the beta log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / ベータ分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> alpha, ScalarSet<double> beta, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the beta log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いてベータ分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> alpha, ScalarSetNode<double> beta, ReadOnlyVectorSpan<double> observations)` | Records the sum of beta log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ベータ分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> alpha, ScalarSetNode<double> beta, VectorNode<double> x)` | Records the sum of beta log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点におけるベータ分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode alpha, ScalarNode beta, ScalarNode x)` | Records the beta log density and its derivatives. / ベータ分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode alpha, ScalarNode beta, ReadOnlyVectorSpan<double> observations)` | Records the beta log likelihood of independent observations as a single operation. / ベータ分布に従う独立な観測値の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> alpha, ScalarSetNode<double> beta, VectorNode<double> x)` | Records the beta log density at each differentiable variate as a single operation. / 微分対象の各評価点におけるベータ分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> alpha, ScalarSet<double> beta, ReadOnlyVectorSpan<double> observations)` | Evaluates the beta log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ベータ分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> alpha, ScalarSetNode<double> beta, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the beta log density for each observation as a single operation. / ベータ分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> alpha, ScalarSet<double> beta, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the beta log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてベータ分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> alpha, ScalarSetNode<double> beta, ReadOnlyVectorSpan<double> observations)` | Records the sum of beta log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ベータ分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode alpha, ScalarNode beta, ScalarNode x)` | Records the beta log survival probability and its derivatives. / ベータ分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> alpha, ScalarSet<double> beta, ReadOnlyVectorSpan<double> observations)` | Evaluates the beta log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ベータ分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> alpha, ScalarSetNode<double> beta, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the beta log survival probability for each observation as a single operation. / ベータ分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> alpha, ScalarSet<double> beta, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the beta log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてベータ分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct BinomialDistribution`

Represents the binomial distribution `B(n, p)` for the number of successes in `n` independent Bernoulli trials. / `n` 回の独立なベルヌーイ試行における成功回数の二項分布 `B(n, p)` を表します。

- 継承・実装: `IDiscreteDistribution`, `IUnivariateDistribution<long>`

**フィールド・定数**

| メンバー | 説明 |
| --- | --- |
| `const long MaxTrials` | The maximum supported number of trials (`2⁵³`, the largest exact integer range in `Double`). / サポートされる試行回数の上限（`2⁵³`、`Double` で正確に表現可能な整数範囲）。 |

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `BinomialDistribution(long trials, double probability)` | Initializes a new instance of `BinomialDistribution` with the specified trial count and success probability. / 試行回数と成功確率を指定して `BinomialDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `long Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Probability { get; }` | Gets the success probability `p`. / 成功確率 `p` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `long SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `long SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `long Trials { get; }` | Gets the number of trials `n`. / 試行回数 `n` を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(long k)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ k)`. / 累積分布関数（CDF）`P(X ≤ k)` を評価します。 |
| `long InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `long InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `long InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `long InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(long k)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ k)`. / 累積分布関数の自然対数 `ln P(X ≤ k)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<long> k)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(long trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of binomial log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、二項分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ReadOnlyVectorSpan<long> trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of binomial log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、二項分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(long trials, ScalarNode probability, long k)` | Records the binomial log cumulative probability and its derivatives. / 二項分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the binomial log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、二項分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(long trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the binomial log cumulative probability for each observation as a single operation. / 二項分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static VectorNode<double> LogCdfPointwise(ReadOnlyVectorSpan<long> trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the binomial log cumulative probability for each observation as a single operation. / 二項分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the binomial log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて二項分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogPmf(long k)` | Evaluates the natural logarithm of the probability mass function at the specified integer. / 指定した整数点で確率質量関数の自然対数を評価します。 |
| `Vector<double> LogPmf(ReadOnlyVectorSpan<long> k)` | Evaluates the log probability mass at each point. / 各評価点で確率質量関数の自然対数を評価します。 |
| `void LogPmf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log probability mass at each point and writes the results to the destination. / 各評価点で確率質量関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPmf(long trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of binomial log masses with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、二項分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPmf(ReadOnlyVectorSpan<long> trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of binomial log masses with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、二項分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPmf(long trials, ScalarNode probability, long k)` | Records the binomial log mass and its derivatives. / 二項分布の対数質量とその微分を記録します。 |
| `static ScalarNode LogPmf(long trials, ScalarNode probability, ReadOnlyVectorSpan<long> observations)` | Records the binomial log likelihood of independent observations as a single operation. / 二項分布の対数尤度を 1 回の演算として記録します。 |
| `static Vector<double> LogPmfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the binomial log probability mass for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、二項分布の観測ごとの対数確率質量を評価します。 |
| `static VectorNode<double> LogPmfPointwise(long trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the binomial log mass for each observation as a single operation. / 二項分布の観測ごとの対数確率質量を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPmfPointwise(ReadOnlyVectorSpan<long> trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the binomial log mass for each observation as a single operation. / 二項分布の観測ごとの対数確率質量を 1 回の演算として記録します。 |
| `static void LogPmfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the binomial log probability mass for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて二項分布の観測ごとの対数確率質量を評価し、出力先へ書き込みます。 |
| `double LogSf(long k)` | Evaluates the natural logarithm of the survival function, `ln P(X > k)`. / 生存関数の自然対数 `ln P(X > k)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<long> k)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(long trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of binomial log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、二項分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ReadOnlyVectorSpan<long> trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of binomial log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、二項分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(long trials, ScalarNode probability, long k)` | Records the binomial log survival probability and its derivatives. / 二項分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the binomial log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、二項分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(long trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the binomial log survival probability for each observation as a single operation. / 二項分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static VectorNode<double> LogSfPointwise(ReadOnlyVectorSpan<long> trials, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the binomial log survival probability for each observation as a single operation. / 二項分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<long> trials, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the binomial log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて二項分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pmf(long k)` | Evaluates the probability mass function (PMF) at the specified integer. / 指定した整数点で確率質量関数（PMF）を評価します。 |
| `long Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<long> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(long k)` | Evaluates the survival function, `P(X > k)`. / 生存関数（上側累積確率）`P(X > k)` を評価します。 |

### `class CategoricalDistribution`

Represents the categorical distribution over `0, 1, …, K - 1` with probabilities proportional to the given weights. / 与えられた重みに比例する確率で `0, 1, …, K - 1` の値をとるカテゴリカル分布を表します。

- 継承・実装: `IDiscreteDistribution`, `IUnivariateDistribution<long>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `CategoricalDistribution(ReadOnlySpan<double> weights)` | Initializes a new instance of `CategoricalDistribution` from non-negative category weights. / 非負の重みを指定して `CategoricalDistribution` を初期化します。確率は重みを総和で正規化した値になります。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int CategoryCount { get; }` | Gets the number of categories `K`. / カテゴリ数 `K` を取得します。 |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `long Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `ReadOnlySpan<double> Probabilities { get; }` | Gets a read-only span of the normalized category probabilities. / 正規化された各カテゴリの確率の読み取り専用スパンを取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `long SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `long SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(long k)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ k)`. / 累積分布関数（CDF）`P(X ≤ k)` を評価します。 |
| `static CategoricalDistribution FromLogWeights(ReadOnlySpan<double> logWeights)` | Creates a `CategoricalDistribution` from log-weights without intermediate overflow or underflow. / 重みの自然対数から `CategoricalDistribution` を生成します（対数が極端に大きい場合や小さい場合でもオーバーフローしません）。 |
| `long InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `long InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `long InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `long InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(long k)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ k)`. / 累積分布関数の自然対数 `ln P(X ≤ k)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<long> k)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `static ScalarNode LogCdf(VectorSetNode<double> weights, ReadOnlyVectorSpan<long> observations)` | Records the sum of categorical log cumulative probabilities with shared or per-observation weights as a single operation. / 共通または観測ごとのカテゴリ重みを用いて、カテゴリカル分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ReadOnlySpan<ScalarNode> weights, long k)` | Records the categorical log cumulative probability and its weight derivatives. / カテゴリカル分布の対数累積確率と重みに関する微分を記録します。 |
| `void LogCdf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static VectorNode<double> LogCdfPointwise(VectorSetNode<double> weights, ReadOnlyVectorSpan<long> observations)` | Records one categorical log cumulative probability per observation with shared or per-observation weights as a single operation. / 共通または観測ごとのカテゴリ重みを用いて、カテゴリカル分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static Vector<double> LogCdfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations)` | Evaluates the categorical log cumulative probability for each observation with per-observation weights. / 観測ごとのカテゴリ重みを用いて、カテゴリカル分布の観測ごとの対数累積確率を評価します。 |
| `static void LogCdfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the categorical log cumulative probability for each observation with per-observation weights and writes the results to the destination. / 観測ごとのカテゴリ重みを用いてカテゴリカル分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogPmf(long k)` | Evaluates the natural logarithm of the probability mass function at the specified integer. / 指定した整数点で確率質量関数の自然対数を評価します。 |
| `Vector<double> LogPmf(ReadOnlyVectorSpan<long> k)` | Evaluates the log probability mass at each point. / 各評価点で確率質量関数の自然対数を評価します。 |
| `static ScalarNode LogPmf(VectorSetNode<double> weights, ReadOnlyVectorSpan<long> observations)` | Records the sum of categorical log masses with shared or per-observation weights as a single operation. / 共通または観測ごとのカテゴリ重みを用いて、カテゴリカル分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPmf(ReadOnlySpan<ScalarNode> weights, long k)` | Records the categorical log mass and its weight derivatives. / カテゴリカル分布の対数質量と重みに関する微分を記録します。 |
| `static ScalarNode LogPmf(ReadOnlySpan<ScalarNode> weights, ReadOnlyVectorSpan<long> observations)` | Records the categorical log likelihood of independent observations as a single operation. / カテゴリカル分布の独立な観測値の対数尤度を 1 回の演算として記録します。 |
| `void LogPmf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log probability mass at each point and writes the results to the destination. / 各評価点で確率質量関数の自然対数を評価し、出力先へ書き込みます。 |
| `static VectorNode<double> LogPmfPointwise(VectorSetNode<double> weights, ReadOnlyVectorSpan<long> observations)` | Records one categorical log mass per observation with shared or per-observation weights as a single operation. / 共通または観測ごとのカテゴリ重みを用いて、カテゴリカル分布の観測ごとの対数確率質量を 1 回の演算として記録します。 |
| `static Vector<double> LogPmfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations)` | Evaluates the categorical log probability mass for each observation with per-observation weights. / 観測ごとのカテゴリ重みを用いて、カテゴリカル分布の観測ごとの対数確率質量を評価します。 |
| `static void LogPmfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the categorical log probability mass for each observation with per-observation weights and writes the results to the destination. / 観測ごとのカテゴリ重みを用いてカテゴリカル分布の観測ごとの対数確率質量を評価し、出力先へ書き込みます。 |
| `double LogSf(long k)` | Evaluates the natural logarithm of the survival function, `ln P(X > k)`. / 生存関数の自然対数 `ln P(X > k)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<long> k)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `static ScalarNode LogSf(VectorSetNode<double> weights, ReadOnlyVectorSpan<long> observations)` | Records the sum of categorical log survival probabilities with shared or per-observation weights as a single operation. / 共通または観測ごとのカテゴリ重みを用いて、カテゴリカル分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ReadOnlySpan<ScalarNode> weights, long k)` | Records the categorical log survival probability and its weight derivatives. / カテゴリカル分布の対数生存確率と重みに関する微分を記録します。 |
| `void LogSf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static VectorNode<double> LogSfPointwise(VectorSetNode<double> weights, ReadOnlyVectorSpan<long> observations)` | Records one categorical log survival probability per observation with shared or per-observation weights as a single operation. / 共通または観測ごとのカテゴリ重みを用いて、カテゴリカル分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static Vector<double> LogSfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations)` | Evaluates the categorical log survival probability for each observation with per-observation weights. / 観測ごとのカテゴリ重みを用いて、カテゴリカル分布の観測ごとの対数生存確率を評価します。 |
| `static void LogSfPointwise(ReadOnlyMatrixSpan<double> weights, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the categorical log survival probability for each observation with per-observation weights and writes the results to the destination. / 観測ごとのカテゴリ重みを用いてカテゴリカル分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pmf(long k)` | Evaluates the probability mass function (PMF) at the specified integer. / 指定した整数点で確率質量関数（PMF）を評価します。 |
| `long Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<long> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(long k)` | Evaluates the survival function, `P(X > k)`. / 生存関数（上側累積確率）`P(X > k)` を評価します。 |

### `readonly struct CauchyDistribution`

Represents the Cauchy distribution with location `x₀` and scale `γ`. / 位置 `x₀`、尺度 `γ` を持つコーシー分布を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `CauchyDistribution(double location, double scale)` | Initializes a new instance of `CauchyDistribution` with the specified location and scale. / 位置および尺度パラメーターを指定して `CauchyDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Location { get; }` | Gets the location parameter `x₀`. / 位置パラメーター `x₀` を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Scale { get; }` | Gets the scale parameter `γ`. / 尺度パラメーター `γ` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Cauchy log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、コーシー分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Cauchy log cumulative probability and its derivatives with respect to the location, scale, and variate. / コーシー分布の対数累積確率と、位置・尺度・評価点に関する微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Cauchy log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、コーシー分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Cauchy log cumulative probability for each observation as a single operation. / コーシー分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Cauchy log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてコーシー分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of Cauchy log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、コーシー分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode location, ScalarNode scale, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the Cauchy log interval probability `ln(F(u) - F(l))` and its derivatives. / コーシー分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the Cauchy log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、コーシー分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the Cauchy log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / コーシー分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the Cauchy log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いてコーシー分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Cauchy log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、コーシー分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the sum of Cauchy log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点におけるコーシー分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Cauchy log density and its derivatives with respect to the location, scale, and variate. / コーシー分布の対数密度と、位置・尺度・評価点に関する微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode location, ScalarNode scale, ReadOnlyVectorSpan<double> observations)` | Records the Cauchy log likelihood of independent observations as a single operation. / コーシー分布に従う独立な観測値の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the Cauchy log density at each differentiable variate as a single operation. / 微分対象の各評価点におけるコーシー分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Cauchy log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、コーシー分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Cauchy log density for each observation as a single operation. / コーシー分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Cauchy log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてコーシー分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Cauchy log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、コーシー分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Cauchy log survival probability and its derivatives with respect to the location, scale, and variate. / コーシー分布の対数生存確率と、位置・尺度・評価点に関する微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Cauchy log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、コーシー分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Cauchy log survival probability for each observation as a single operation. / コーシー分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Cauchy log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてコーシー分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct ChiSquaredDistribution`

Represents the chi-squared distribution `χ²(ν)` (equivalent to a gamma distribution with shape `ν/2` and scale 2). / カイ二乗分布 `χ²(ν)`（形状 `ν/2`、尺度 2 のガンマ分布と同値）を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ChiSquaredDistribution(double degreesOfFreedom)` | Initializes a new instance of `ChiSquaredDistribution` with the specified degrees of freedom. / 自由度を指定して `ChiSquaredDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double DegreesOfFreedom { get; }` | Gets the degrees of freedom `ν`. / 自由度 `ν` を取得します。 |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Records the sum of chi-squared log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、カイ二乗分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode degreesOfFreedom, ScalarNode x)` | Records the chi-squared log cumulative probability and its derivatives. / カイ二乗分布の対数累積確率とその微分を記録します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Evaluates the chi-squared log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、カイ二乗分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the chi-squared log cumulative probability for each observation as a single operation. / カイ二乗分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the chi-squared log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてカイ二乗分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> degreesOfFreedom, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of chi-squared log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、カイ二乗分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode degreesOfFreedom, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the chi-squared log interval probability `ln(F(u) - F(l))` and its derivatives. / カイ二乗分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> degreesOfFreedom, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the chi-squared log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、カイ二乗分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> degreesOfFreedom, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the chi-squared log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / カイ二乗分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> degreesOfFreedom, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the chi-squared log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いてカイ二乗分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Records the sum of chi-squared log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、カイ二乗分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> degreesOfFreedom, VectorNode<double> x)` | Records the sum of chi-squared log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点におけるカイ二乗分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode degreesOfFreedom, ScalarNode x)` | Records the chi-squared log density and its derivatives. / カイ二乗分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode degreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Records the chi-squared log likelihood of independent observations as a single operation. / カイ二乗分布に従う独立な観測値の対数尤度を 1 回の演算として記録します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> degreesOfFreedom, VectorNode<double> x)` | Records the chi-squared log density at each differentiable variate as a single operation. / 微分対象の各評価点におけるカイ二乗分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Evaluates the chi-squared log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、カイ二乗分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the chi-squared log density for each observation as a single operation. / カイ二乗分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the chi-squared log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてカイ二乗分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `static ScalarNode LogSf(ScalarSetNode<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Records the sum of chi-squared log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、カイ二乗分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode degreesOfFreedom, ScalarNode x)` | Records the chi-squared log survival probability and its derivatives. / カイ二乗分布の対数生存確率とその微分を記録します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Evaluates the chi-squared log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、カイ二乗分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the chi-squared log survival probability for each observation as a single operation. / カイ二乗分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> degreesOfFreedom, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the chi-squared log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてカイ二乗分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `class DirichletDistribution`

Represents the Dirichlet distribution `Dir(α)` over the probability simplex. / 確率単体上のディリクレ分布 `Dir(α)` を表します。

- 継承・実装: `IMultivariateContinuousDistribution`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `DirichletDistribution(ReadOnlySpan<double> alpha)` | Initializes a new instance of `DirichletDistribution` with the specified concentration parameters. / 集中度パラメーターを指定して `DirichletDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlySpan<double> Alpha { get; }` | Gets a read-only span of the concentration parameters `α`. / 集中度パラメーター `α` の読み取り専用スパンを取得します。 |
| `double Concentration { get; }` | Gets the sum of the concentration parameters `α₀ = Σᵢ αᵢ`. / 集中度パラメーターの総和 `α₀ = Σᵢ αᵢ` を取得します。 |
| `int Dimension { get; }` | Gets the dimension (length of the random vector). / 次元（確率ベクトルの長さ）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<double> GetCovariance()` | Computes the covariance matrix of the distribution. / 分布の共分散行列を計算します。 |
| `Vector<double> GetMean()` | Computes the mean vector of the distribution. / 分布の平均ベクトルを計算します。 |
| `double LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the natural logarithm of the probability density function at the specified vector. / 指定したベクトルで確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyMatrixSpan<double> x, VectorSpan<double> destination)` | Evaluates the natural logarithm of the probability density function for each column of the input matrix. / 入力行列の各列を評価点として、確率密度関数の自然対数を計算します。 |
| `static ScalarNode LogPdf(ReadOnlySpan<ScalarNode> alpha, ReadOnlySpan<ScalarNode> x)` | Records the Dirichlet log density and its derivatives. / ディリクレ分布の対数密度とその微分を記録します。 |
| `double Pdf(ReadOnlyVectorSpan<double> x)` | Evaluates the probability density function (PDF) at the specified vector. / 指定したベクトルで確率密度関数（PDF）を評価します。 |
| `void Sample(IRandomSource random, VectorSpan<double> destination)` | Draws a single random vector from the distribution and writes it to the destination. / 分布に従って標本ベクトルを 1 個生成し、出力先へ書き込みます。 |
| `void Sample(IRandomSource random, MatrixSpan<double> destination)` | Draws a single random vector from the distribution and writes it to the destination. / 分布に従って標本ベクトルを 1 個生成し、出力先へ書き込みます。 |

### `class DirichletMultinomialDistribution`

Represents the Dirichlet-multinomial compound distribution over non-negative integer vectors summing to `n`. / 確率ベクトルがディリクレ分布に従う複合分布（ディリクレ多項分布）を表します。

- 継承・実装: `IMultivariateDiscreteDistribution`

**フィールド・定数**

| メンバー | 説明 |
| --- | --- |
| `const long MaxTrials` | The maximum supported number of trials (`2⁵³`, matching `MaxTrials`). / サポートされる試行回数の上限（`2⁵³`、`MaxTrials` と同一）。 |

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `DirichletMultinomialDistribution(long trials, ReadOnlySpan<double> alpha)` | Initializes a new instance of `DirichletMultinomialDistribution` with the specified trial count and concentration parameters. / 試行回数と集中度パラメーターを指定して `DirichletMultinomialDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlySpan<double> Alpha { get; }` | Gets a read-only span of the concentration parameters `α`. / 集中度パラメーター `α` の読み取り専用スパンを取得します。 |
| `double Concentration { get; }` | Gets the sum of the concentration parameters `α₀ = Σᵢ αᵢ`. / 集中度パラメーターの総和 `α₀ = Σᵢ αᵢ` を取得します。 |
| `int Dimension { get; }` | Gets the dimension (length of the random vector). / 次元（確率ベクトルの長さ）を取得します。 |
| `long Trials { get; }` | Gets the number of trials `n`. / 試行回数 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<double> GetCovariance()` | Computes the covariance matrix of the distribution. / 分布の共分散行列を計算します。 |
| `Vector<double> GetMean()` | Computes the mean vector of the distribution. / 分布の平均ベクトルを計算します。 |
| `double LogPmf(ReadOnlyVectorSpan<long> x)` | Evaluates the natural logarithm of the probability mass function at the specified integer vector. / 指定した整数ベクトルで確率質量関数の自然対数を評価します。 |
| `void LogPmf(ReadOnlyMatrixSpan<long> x, VectorSpan<double> destination)` | Evaluates the natural logarithm of the probability mass function for each column of the input matrix. / 入力行列の各列を評価点として、確率質量関数の自然対数を計算します。 |
| `double Pmf(ReadOnlyVectorSpan<long> x)` | Evaluates the probability mass function (PMF) at the specified integer vector. / 指定した整数ベクトルで確率質量関数（PMF）を評価します。 |
| `void Sample(IRandomSource random, VectorSpan<long> destination)` | Draws a single random integer vector from the distribution and writes it to the destination. / 分布に従って整数標本ベクトルを 1 個生成し、出力先へ書き込みます。 |
| `void Sample(IRandomSource random, MatrixSpan<long> destination)` | Draws a single random integer vector from the distribution and writes it to the destination. / 分布に従って整数標本ベクトルを 1 個生成し、出力先へ書き込みます。 |

### `readonly struct DiscreteUniformDistribution`

Represents the discrete uniform distribution over the closed integer range `[a, b]`. / 閉区間 `[a, b]` 上の整数を等確率でとる離散一様分布を表します。

- 継承・実装: `IDiscreteDistribution`, `IUnivariateDistribution<long>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `DiscreteUniformDistribution(long lower, long upper)` | Initializes a new instance of `DiscreteUniformDistribution` over `[lower, upper]`. / 閉区間 `[lower, upper]` を指定して `DiscreteUniformDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `long Lower { get; }` | Gets the inclusive lower bound `a`. / 下端 `a`（含む）を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `long Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `long SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `long SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `long Upper { get; }` | Gets the inclusive upper bound `b`. / 上端 `b`（含む）を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(long k)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ k)`. / 累積分布関数（CDF）`P(X ≤ k)` を評価します。 |
| `long InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `long InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `long InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `long InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(long k)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ k)`. / 累積分布関数の自然対数 `ln P(X ≤ k)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<long> k)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<long> lower, ScalarSet<long> upper, ReadOnlyVectorSpan<long> observations)` | Evaluates the discrete uniform log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、離散一様分布の観測ごとの対数累積確率を評価します。 |
| `static void LogCdfPointwise(ScalarSet<long> lower, ScalarSet<long> upper, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the discrete uniform log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて離散一様分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogPmf(long k)` | Evaluates the natural logarithm of the probability mass function at the specified integer. / 指定した整数点で確率質量関数の自然対数を評価します。 |
| `Vector<double> LogPmf(ReadOnlyVectorSpan<long> k)` | Evaluates the log probability mass at each point. / 各評価点で確率質量関数の自然対数を評価します。 |
| `void LogPmf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log probability mass at each point and writes the results to the destination. / 各評価点で確率質量関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogPmfPointwise(ScalarSet<long> lower, ScalarSet<long> upper, ReadOnlyVectorSpan<long> observations)` | Evaluates the discrete uniform log probability mass for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、離散一様分布の観測ごとの対数確率質量を評価します。 |
| `static void LogPmfPointwise(ScalarSet<long> lower, ScalarSet<long> upper, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the discrete uniform log probability mass for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて離散一様分布の観測ごとの対数確率質量を評価し、出力先へ書き込みます。 |
| `double LogSf(long k)` | Evaluates the natural logarithm of the survival function, `ln P(X > k)`. / 生存関数の自然対数 `ln P(X > k)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<long> k)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogSfPointwise(ScalarSet<long> lower, ScalarSet<long> upper, ReadOnlyVectorSpan<long> observations)` | Evaluates the discrete uniform log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、離散一様分布の観測ごとの対数生存確率を評価します。 |
| `static void LogSfPointwise(ScalarSet<long> lower, ScalarSet<long> upper, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the discrete uniform log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて離散一様分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pmf(long k)` | Evaluates the probability mass function (PMF) at the specified integer. / 指定した整数点で確率質量関数（PMF）を評価します。 |
| `long Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<long> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(long k)` | Evaluates the survival function, `P(X > k)`. / 生存関数（上側累積確率）`P(X > k)` を評価します。 |

### `class DistributionParameterOutOfRangeException`

Indicates that a differentiable distribution parameter is outside its domain. / 自動微分に対応する分布のパラメータが定義域外であることを示す例外です。

- 継承・実装: `ArgumentOutOfRangeException`, `ISerializable`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `DistributionParameterOutOfRangeException(string paramName, object actualValue, string message)` | Initializes an exception for an out-of-domain distribution parameter. / 定義域外の分布パラメータを示す例外を初期化します。 |

### `readonly struct ExponentialDistribution`

Represents the exponential distribution parameterized by rate `λ` on `[0, ∞)`. / 率パラメーター `λ` でパラメーター化された `[0, ∞)` 上の指数分布を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `ExponentialDistribution(double rate)` | Initializes a new instance of `ExponentialDistribution` with the specified rate parameter. / 率パラメーターを指定して `ExponentialDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Rate { get; }` | Gets the rate parameter `λ`. / 率パラメーター `λ` を取得します。 |
| `double Scale { get; }` | Gets the scale parameter `1/λ`. / 尺度パラメーター `1/λ` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `static ExponentialDistribution FromScale(double scale)` | Creates an `ExponentialDistribution` from its scale (mean) parameter `θ = 1/λ`. / 尺度（平均）パラメーター `θ = 1/λ` を指定して `ExponentialDistribution` を生成します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> rate, ReadOnlyVectorSpan<double> observations)` | Records the sum of exponential log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、指数分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode rate, ScalarNode x)` | Records the exponential log cumulative probability and its derivatives. / 指数分布の対数累積確率とその微分を記録します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<double> observations)` | Evaluates the exponential log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、指数分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> rate, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the exponential log cumulative probability for each observation as a single operation. / 指数分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the exponential log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて指数分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> rate, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of exponential log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、指数分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode rate, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the exponential log interval probability `ln(F(u) - F(l))` and its derivatives. / 指数分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the exponential log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、指数分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> rate, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the exponential log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / 指数分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the exponential log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いて指数分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> rate, ReadOnlyVectorSpan<double> observations)` | Records the sum of exponential log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、指数分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> rate, VectorNode<double> x)` | Records the sum of exponential log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点における指数分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode rate, ScalarNode x)` | Records the exponential log density and its derivatives. / 指数分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode rate, ReadOnlyVectorSpan<double> observations)` | Records the exponential log likelihood of independent observations as a single operation. / 指数分布の対数尤度を 1 回の演算として記録します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> rate, VectorNode<double> x)` | Records the exponential log density at each differentiable variate as a single operation. / 微分対象の各評価点における指数分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<double> observations)` | Evaluates the exponential log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、指数分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> rate, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the exponential log density for each observation as a single operation. / 指数分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the exponential log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて指数分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `static ScalarNode LogSf(ScalarSetNode<double> rate, ReadOnlyVectorSpan<double> observations)` | Records the sum of exponential log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、指数分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode rate, ScalarNode x)` | Records the exponential log survival probability and its derivatives. / 指数分布の対数生存確率とその微分を記録します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<double> observations)` | Evaluates the exponential log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、指数分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> rate, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the exponential log survival probability for each observation as a single operation. / 指数分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the exponential log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて指数分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct FDistribution`

Represents the Fisher–Snedecor F-distribution `F(d₁, d₂)`. / F 分布 `F(d₁, d₂)` を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `FDistribution(double numeratorDegreesOfFreedom, double denominatorDegreesOfFreedom)` | Initializes a new instance of `FDistribution` with the specified degrees of freedom. / 分子・分母の自由度を指定して `FDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double DenominatorDegreesOfFreedom { get; }` | Gets the denominator degrees of freedom `d₂`. / 分母の自由度 `d₂` を取得します。 |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double NumeratorDegreesOfFreedom { get; }` | Gets the numerator degrees of freedom `d₁`. / 分子の自由度 `d₁` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Records the sum of F distribution log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、F 分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode numeratorDegreesOfFreedom, ScalarNode denominatorDegreesOfFreedom, ScalarNode x)` | Records the F log cumulative probability and its derivatives. / F 分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> numeratorDegreesOfFreedom, ScalarSet<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Evaluates the F distribution log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、F 分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the F distribution log cumulative probability for each observation as a single operation. / F 分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> numeratorDegreesOfFreedom, ScalarSet<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the F distribution log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてF 分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of F distribution log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、F 分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode numeratorDegreesOfFreedom, ScalarNode denominatorDegreesOfFreedom, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the F distribution log interval probability `ln(F(u) - F(l))` and its derivatives. / F 分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> numeratorDegreesOfFreedom, ScalarSet<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the F distribution log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、F 分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the F distribution log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / F 分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> numeratorDegreesOfFreedom, ScalarSet<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the F distribution log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いてF 分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Records the sum of F distribution log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、F 分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom, VectorNode<double> x)` | Records the sum of F distribution log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点における F 分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode numeratorDegreesOfFreedom, ScalarNode denominatorDegreesOfFreedom, ScalarNode x)` | Records the F log density and its derivatives. / F 分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode numeratorDegreesOfFreedom, ScalarNode denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Records the F log likelihood of independent observations as a single operation. / F 分布の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom, VectorNode<double> x)` | Records the F distribution log density at each differentiable variate as a single operation. / 微分対象の各評価点における F 分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> numeratorDegreesOfFreedom, ScalarSet<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Evaluates the F distribution log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、F 分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the F distribution log density for each observation as a single operation. / F 分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> numeratorDegreesOfFreedom, ScalarSet<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the F distribution log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてF 分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Records the sum of F distribution log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、F 分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode numeratorDegreesOfFreedom, ScalarNode denominatorDegreesOfFreedom, ScalarNode x)` | Records the F log survival probability and its derivatives. / F 分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> numeratorDegreesOfFreedom, ScalarSet<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations)` | Evaluates the F distribution log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、F 分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> numeratorDegreesOfFreedom, ScalarSetNode<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the F distribution log survival probability for each observation as a single operation. / F 分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> numeratorDegreesOfFreedom, ScalarSet<double> denominatorDegreesOfFreedom, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the F distribution log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてF 分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct GammaDistribution`

Represents the gamma distribution parameterized by shape `k` and scale `θ` on `[0, ∞)`. / 形状 `k` と尺度 `θ` でパラメーター化された `[0, ∞)` 上のガンマ分布を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `GammaDistribution(double shape, double scale)` | Initializes a new instance of `GammaDistribution` with the specified shape and scale. / 形状および尺度パラメーターを指定して `GammaDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Rate { get; }` | Gets the rate parameter `1/θ`. / 率パラメーター `1/θ` を取得します。 |
| `double Scale { get; }` | Gets the scale parameter `θ`. / 尺度パラメーター `θ` を取得します。 |
| `double Shape { get; }` | Gets the shape parameter `k`. / 形状パラメーター `k` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `static GammaDistribution FromShapeRate(double shape, double rate)` | Creates a `GammaDistribution` from shape `k` and rate `β = 1/θ`. / 形状 `k` と率 `β = 1/θ` を指定して `GammaDistribution` を生成します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of gamma log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ガンマ分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode shape, ScalarNode scale, ScalarNode x)` | Records the gamma log cumulative probability and its derivatives. / ガンマ分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the gamma log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ガンマ分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the gamma log cumulative probability for each observation as a single operation. / ガンマ分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the gamma log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてガンマ分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of gamma log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、ガンマ分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode shape, ScalarNode scale, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the gamma log interval probability `ln(F(u) - F(l))` and its derivatives. / ガンマ分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the gamma log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、ガンマ分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the gamma log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / ガンマ分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the gamma log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いてガンマ分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of gamma log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ガンマ分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the sum of gamma log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点におけるガンマ分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode shape, ScalarNode scale, ScalarNode x)` | Records the gamma log density and its derivatives. / ガンマ分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode shape, ScalarNode scale, ReadOnlyVectorSpan<double> observations)` | Records the gamma log likelihood of independent observations as a single operation. / ガンマ分布に従う独立な観測値の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the gamma log density at each differentiable variate as a single operation. / 微分対象の各評価点におけるガンマ分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the gamma log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ガンマ分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the gamma log density for each observation as a single operation. / ガンマ分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the gamma log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてガンマ分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of gamma log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ガンマ分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode shape, ScalarNode scale, ScalarNode x)` | Records the gamma log survival probability and its derivatives. / ガンマ分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the gamma log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ガンマ分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the gamma log survival probability for each observation as a single operation. / ガンマ分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the gamma log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてガンマ分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct GeometricDistribution`

Represents the geometric distribution for the number of failures before the first success. / 初めて成功するまでの失敗回数を表す幾何分布です。

- 継承・実装: `IDiscreteDistribution`, `IUnivariateDistribution<long>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `GeometricDistribution(double probability)` | Initializes a new instance of `GeometricDistribution` with the specified success probability. / 成功確率を指定して `GeometricDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `long Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Probability { get; }` | Gets the per-trial success probability `p`. / 各試行の成功確率 `p` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `long SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `long SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(long k)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ k)`. / 累積分布関数（CDF）`P(X ≤ k)` を評価します。 |
| `long InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `long InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `long InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `long InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(long k)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ k)`. / 累積分布関数の自然対数 `ln P(X ≤ k)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<long> k)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of geometric log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、幾何分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode probability, long k)` | Records the geometric log cumulative probability and its derivatives. / 幾何分布の対数累積確率とその微分を記録します。 |
| `void LogCdf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the geometric log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、幾何分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the geometric log cumulative probability for each observation as a single operation. / 幾何分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the geometric log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて幾何分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogPmf(long k)` | Evaluates the natural logarithm of the probability mass function at the specified integer. / 指定した整数点で確率質量関数の自然対数を評価します。 |
| `Vector<double> LogPmf(ReadOnlyVectorSpan<long> k)` | Evaluates the log probability mass at each point. / 各評価点で確率質量関数の自然対数を評価します。 |
| `static ScalarNode LogPmf(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of geometric log masses with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、幾何分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPmf(ScalarNode probability, long k)` | Records the geometric log mass and its derivatives. / 幾何分布の対数質量とその微分を記録します。 |
| `static ScalarNode LogPmf(ScalarNode probability, ReadOnlyVectorSpan<long> observations)` | Records the geometric log likelihood of independent observations as a single operation. / 幾何分布の対数尤度を 1 回の演算として記録します。 |
| `void LogPmf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log probability mass at each point and writes the results to the destination. / 各評価点で確率質量関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogPmfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the geometric log probability mass for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、幾何分布の観測ごとの対数確率質量を評価します。 |
| `static VectorNode<double> LogPmfPointwise(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the geometric log mass for each observation as a single operation. / 幾何分布の観測ごとの対数確率質量を 1 回の演算として記録します。 |
| `static void LogPmfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the geometric log probability mass for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて幾何分布の観測ごとの対数確率質量を評価し、出力先へ書き込みます。 |
| `double LogSf(long k)` | Evaluates the natural logarithm of the survival function, `ln P(X > k)`. / 生存関数の自然対数 `ln P(X > k)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<long> k)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `static ScalarNode LogSf(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of geometric log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、幾何分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode probability, long k)` | Records the geometric log survival probability and its derivatives. / 幾何分布の対数生存確率とその微分を記録します。 |
| `void LogSf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the geometric log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、幾何分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the geometric log survival probability for each observation as a single operation. / 幾何分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the geometric log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて幾何分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pmf(long k)` | Evaluates the probability mass function (PMF) at the specified integer. / 指定した整数点で確率質量関数（PMF）を評価します。 |
| `long Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<long> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(long k)` | Evaluates the survival function, `P(X > k)`. / 生存関数（上側累積確率）`P(X > k)` を評価します。 |

### `readonly struct GumbelDistribution`

Represents the Gumbel (Type I extreme value for maxima) distribution with location `μ` and scale `β`. / 位置 `μ`、尺度 `β` を持つガンベル分布（最大値の I 型極値分布）を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `GumbelDistribution(double location, double scale)` | Initializes a new instance of `GumbelDistribution` with the specified location and scale. / 位置および尺度パラメーターを指定して `GumbelDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Location { get; }` | Gets the location parameter `μ`. / 位置パラメーター `μ` を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Scale { get; }` | Gets the scale parameter `β`. / 尺度パラメーター `β` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Gumbel log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ガンベル分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Gumbel log cumulative probability and its derivatives. / ガンベル分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Gumbel log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ガンベル分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Gumbel log cumulative probability for each observation as a single operation. / ガンベル分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Gumbel log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてガンベル分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of Gumbel log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、ガンベル分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode location, ScalarNode scale, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the Gumbel log interval probability `ln(F(u) - F(l))` and its derivatives. / ガンベル分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the Gumbel log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、ガンベル分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the Gumbel log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / ガンベル分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the Gumbel log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いてガンベル分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Gumbel log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ガンベル分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the sum of Gumbel log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点におけるガンベル分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Gumbel log density and its derivatives. / ガンベル分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode location, ScalarNode scale, ReadOnlyVectorSpan<double> observations)` | Records the Gumbel log likelihood of independent observations as a single operation. / ガンベル分布の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the Gumbel log density at each differentiable variate as a single operation. / 微分対象の各評価点におけるガンベル分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Gumbel log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ガンベル分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Gumbel log density for each observation as a single operation. / ガンベル分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Gumbel log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてガンベル分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Gumbel log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ガンベル分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Gumbel log survival probability and its derivatives. / ガンベル分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Gumbel log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ガンベル分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Gumbel log survival probability for each observation as a single operation. / ガンベル分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Gumbel log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてガンベル分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `interface IContinuousDistribution`

Represents a continuous univariate probability distribution. / 連続値をとる 1 変量の確率分布を表します。

- 継承・実装: `IUnivariateDistribution<double>`

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |

### `interface IDiscreteDistribution`

Represents a discrete univariate probability distribution over integers. / 整数値をとる 1 変量の離散確率分布を表します。

- 継承・実装: `IUnivariateDistribution<long>`

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double LogPmf(long k)` | Evaluates the natural logarithm of the probability mass function at the specified integer. / 指定した整数点で確率質量関数の自然対数を評価します。 |
| `double Pmf(long k)` | Evaluates the probability mass function (PMF) at the specified integer. / 指定した整数点で確率質量関数（PMF）を評価します。 |

### `interface IMatrixContinuousDistribution`

Represents a continuous probability distribution over matrices. / 行列値をとる連続確率分布を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Columns { get; }` | Gets the number of columns of the random matrix. / 確率行列の列数を取得します。 |
| `int Rows { get; }` | Gets the number of rows of the random matrix. / 確率行列の行数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<double> GetMean()` | Computes the mean matrix of the distribution. / 分布の平均行列を計算します。 |
| `double LogPdf(ReadOnlyMatrixSpan<double> x)` | Evaluates the natural logarithm of the probability density function at the specified matrix. / 指定した行列で確率密度関数の自然対数を評価します。 |
| `double Pdf(ReadOnlyMatrixSpan<double> x)` | Evaluates the probability density function (PDF) at the specified matrix. / 指定した行列で確率密度関数（PDF）を評価します。 |
| `void Sample(IRandomSource random, MatrixSpan<double> destination)` | Draws a single random matrix from the distribution and writes it to the destination. / 分布に従って標本行列を 1 個生成し、出力先へ書き込みます。 |

### `interface IMultivariateContinuousDistribution`

Represents a continuous multivariate probability distribution over real vectors. / 実数ベクトルをとる多変量連続確率分布を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the dimension (length of the random vector). / 次元（確率ベクトルの長さ）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<double> GetCovariance()` | Computes the covariance matrix of the distribution. / 分布の共分散行列を計算します。 |
| `Vector<double> GetMean()` | Computes the mean vector of the distribution. / 分布の平均ベクトルを計算します。 |
| `double LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the natural logarithm of the probability density function at the specified vector. / 指定したベクトルで確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyMatrixSpan<double> x, VectorSpan<double> destination)` | Evaluates the natural logarithm of the probability density function for each column of the input matrix. / 入力行列の各列を評価点として、確率密度関数の自然対数を計算します。 |
| `double Pdf(ReadOnlyVectorSpan<double> x)` | Evaluates the probability density function (PDF) at the specified vector. / 指定したベクトルで確率密度関数（PDF）を評価します。 |
| `void Sample(IRandomSource random, VectorSpan<double> destination)` | Draws a single random vector from the distribution and writes it to the destination. / 分布に従って標本ベクトルを 1 個生成し、出力先へ書き込みます。 |
| `void Sample(IRandomSource random, MatrixSpan<double> destination)` | Draws random vectors from the distribution and writes one sample per column of the destination matrix. / 分布に従って標本ベクトルを生成し、出力先行列の各列に 1 個ずつ書き込みます。 |

### `interface IMultivariateDiscreteDistribution`

Represents a discrete multivariate probability distribution over integer vectors. / 整数ベクトルをとる多変量離散確率分布を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the dimension (length of the random vector). / 次元（確率ベクトルの長さ）を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<double> GetCovariance()` | Computes the covariance matrix of the distribution. / 分布の共分散行列を計算します。 |
| `Vector<double> GetMean()` | Computes the mean vector of the distribution. / 分布の平均ベクトルを計算します。 |
| `double LogPmf(ReadOnlyVectorSpan<long> x)` | Evaluates the natural logarithm of the probability mass function at the specified integer vector. / 指定した整数ベクトルで確率質量関数の自然対数を評価します。 |
| `void LogPmf(ReadOnlyMatrixSpan<long> x, VectorSpan<double> destination)` | Evaluates the natural logarithm of the probability mass function for each column of the input matrix. / 入力行列の各列を評価点として、確率質量関数の自然対数を計算します。 |
| `double Pmf(ReadOnlyVectorSpan<long> x)` | Evaluates the probability mass function (PMF) at the specified integer vector. / 指定した整数ベクトルで確率質量関数（PMF）を評価します。 |
| `void Sample(IRandomSource random, VectorSpan<long> destination)` | Draws a single random integer vector from the distribution and writes it to the destination. / 分布に従って整数標本ベクトルを 1 個生成し、出力先へ書き込みます。 |
| `void Sample(IRandomSource random, MatrixSpan<long> destination)` | Draws random integer vectors from the distribution and writes one sample per column of the destination matrix. / 分布に従って整数標本ベクトルを生成し、出力先行列の各列に 1 個ずつ書き込みます。 |

### `interface IUnivariateDistribution<TValue>`

Represents a univariate probability distribution. / 1 変量の確率分布を表します。

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `TValue Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `TValue SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `TValue SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(TValue x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `TValue InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `TValue InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `TValue InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `TValue InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(TValue x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `double LogSf(TValue x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `TValue Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<TValue> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(TValue x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct InverseGammaDistribution`

Represents the inverse gamma distribution with shape `α` and scale `β` on `(0, ∞)`, where `1/X` follows a gamma distribution with shape `α` and rate `β`. / 形状 `α`、尺度 `β` を持つ `(0, ∞)` 上の逆ガンマ分布（`1/X` が形状 `α`、率 `β` のガンマ分布に従う分布）を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `InverseGammaDistribution(double shape, double scale)` | Initializes a new instance of `InverseGammaDistribution` with the specified shape and scale. / 形状および尺度パラメーターを指定して `InverseGammaDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Scale { get; }` | Gets the scale parameter `β`. / 尺度パラメーター `β` を取得します。 |
| `double Shape { get; }` | Gets the shape parameter `α`. / 形状パラメーター `α` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of inverse gamma log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、逆ガンマ分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode shape, ScalarNode scale, ScalarNode x)` | Records the inverse gamma log cumulative probability and its derivatives. / 逆ガンマ分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the inverse gamma log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、逆ガンマ分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the inverse gamma log cumulative probability for each observation as a single operation. / 逆ガンマ分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the inverse gamma log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて逆ガンマ分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of inverse gamma log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、逆ガンマ分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode shape, ScalarNode scale, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the inverse gamma log interval probability `ln(F(u) - F(l))` and its derivatives. / 逆ガンマ分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the inverse gamma log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、逆ガンマ分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the inverse gamma log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / 逆ガンマ分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the inverse gamma log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いて逆ガンマ分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of inverse gamma log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、逆ガンマ分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the sum of inverse gamma log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点における逆ガンマ分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode shape, ScalarNode scale, ScalarNode x)` | Records the inverse gamma log density and its derivatives. / 逆ガンマ分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode shape, ScalarNode scale, ReadOnlyVectorSpan<double> observations)` | Records the inverse gamma log likelihood of independent observations as a single operation. / 逆ガンマ分布に従う独立な観測値の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the inverse gamma log density at each differentiable variate as a single operation. / 微分対象の各評価点における逆ガンマ分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the inverse gamma log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、逆ガンマ分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the inverse gamma log density for each observation as a single operation. / 逆ガンマ分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the inverse gamma log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて逆ガンマ分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of inverse gamma log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、逆ガンマ分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode shape, ScalarNode scale, ScalarNode x)` | Records the inverse gamma log survival probability and its derivatives. / 逆ガンマ分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the inverse gamma log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、逆ガンマ分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the inverse gamma log survival probability for each observation as a single operation. / 逆ガンマ分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the inverse gamma log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて逆ガンマ分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `class InverseWishartDistribution`

Represents the inverse Wishart distribution `W⁻¹_p(ν, Ψ)` over symmetric positive definite `p × p` matrices, where `X⁻¹ ~ W_p(ν, Ψ⁻¹)`. / 対称正定値 `p × p` 行列上の逆ウィシャート分布 `W⁻¹_p(ν, Ψ)`（`X⁻¹ ~ W_p(ν, Ψ⁻¹)`）を表します。

- 継承・実装: `IMatrixContinuousDistribution`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `InverseWishartDistribution(double degreesOfFreedom, ReadOnlyMatrixSpan<double> scale)` | Initializes a new instance of `InverseWishartDistribution` with the specified degrees of freedom and scale matrix. / 自由度と尺度行列を指定して `InverseWishartDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double DegreesOfFreedom { get; }` | Gets the degrees of freedom `ν`. / 自由度 `ν` を取得します。 |
| `int Dimension { get; }` | Gets the matrix dimension `p` (samples are `p × p` matrices). / 行列の次元 `p`（確率変数は `p × p` 行列）を取得します。 |
| `ReadOnlyMatrixSpan<double> Scale { get; }` | Gets a read-only view of the symmetric scale matrix `Ψ`. / 対称尺度行列 `Ψ` の読み取り専用ビューを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<double> GetMean()` | Computes the mean matrix of the distribution. / 分布の平均行列を計算します。 |
| `Matrix<double> GetVariance()` | Computes the elementwise variance matrix of the distribution. / 分布の各成分の分散行列を計算します。 |
| `double LogPdf(ReadOnlyMatrixSpan<double> x)` | Evaluates the natural logarithm of the probability density function at the specified matrix. / 指定した行列で確率密度関数の自然対数を評価します。 |
| `double Pdf(ReadOnlyMatrixSpan<double> x)` | Evaluates the probability density function (PDF) at the specified matrix. / 指定した行列で確率密度関数（PDF）を評価します。 |
| `void Sample(IRandomSource random, MatrixSpan<double> destination)` | Draws a single random matrix from the distribution and writes it to the destination. / 分布に従って標本行列を 1 個生成し、出力先へ書き込みます。 |

### `readonly struct LaplaceDistribution`

Represents the Laplace (double exponential) distribution with location `μ` and scale `b`. / 位置 `μ`、尺度 `b` を持つラプラス分布（二重指数分布）を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LaplaceDistribution(double location, double scale)` | Initializes a new instance of `LaplaceDistribution` with the specified location and scale. / 位置および尺度パラメーターを指定して `LaplaceDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Location { get; }` | Gets the location parameter `μ`. / 位置パラメーター `μ` を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Scale { get; }` | Gets the scale parameter `b`. / 尺度パラメーター `b` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Laplace log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ラプラス分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Laplace log cumulative probability and its derivatives. / ラプラス分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Laplace log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ラプラス分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Laplace log cumulative probability for each observation as a single operation. / ラプラス分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Laplace log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてラプラス分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of Laplace log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、ラプラス分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode location, ScalarNode scale, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the Laplace log interval probability `ln(F(u) - F(l))` and its derivatives. / ラプラス分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the Laplace log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、ラプラス分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the Laplace log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / ラプラス分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the Laplace log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いてラプラス分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Laplace log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ラプラス分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the sum of Laplace log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点におけるラプラス分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Laplace log density and its derivatives. / ラプラス分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode location, ScalarNode scale, ReadOnlyVectorSpan<double> observations)` | Records the Laplace log likelihood of independent observations as a single operation. / ラプラス分布の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the Laplace log density at each differentiable variate as a single operation. / 微分対象の各評価点におけるラプラス分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Laplace log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ラプラス分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Laplace log density for each observation as a single operation. / ラプラス分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Laplace log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてラプラス分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Laplace log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ラプラス分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Laplace log survival probability and its derivatives. / ラプラス分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Laplace log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ラプラス分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Laplace log survival probability for each observation as a single operation. / ラプラス分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Laplace log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてラプラス分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `class LkjCorrelationDistribution`

Represents the Lewandowski–Kurowicka–Joe (LKJ) distribution over `d × d` correlation matrices. / `d × d` 相関行列上の LKJ（Lewandowski–Kurowicka–Joe）分布を表します。

- 継承・実装: `IMatrixContinuousDistribution`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LkjCorrelationDistribution(int dimension, double shape)` | Initializes a new instance of `LkjCorrelationDistribution` with the specified dimension and shape parameter. / 次元と形状パラメーターを指定して `LkjCorrelationDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the dimension `d` of the correlation matrix. / 相関行列の次元 `d` を取得します。 |
| `double Shape { get; }` | Gets the shape parameter `η`. / 形状パラメーター `η` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<double> GetMean()` | Computes the mean matrix of the distribution. / 分布の平均行列を計算します。 |
| `double LogPdf(ReadOnlyMatrixSpan<double> x)` | Evaluates the natural logarithm of the probability density function at the specified matrix. / 指定した行列で確率密度関数の自然対数を評価します。 |
| `static ScalarNode LogPdf(int dimension, ScalarNode shape, ReadOnlySpan<ScalarNode> correlations)` | Records the LKJ log density of a correlation matrix and its derivatives. / 相関行列に対する LKJ 分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdfCholesky(int dimension, ScalarNode shape, ReadOnlySpan<ScalarNode> lowerFactor)` | Records the LKJ log density in its correlation Cholesky coordinates. / 相関行列の Cholesky 因子を座標とする LKJ 分布の対数密度とその微分を記録します。 |
| `double Pdf(ReadOnlyMatrixSpan<double> x)` | Evaluates the probability density function (PDF) at the specified matrix. / 指定した行列で確率密度関数（PDF）を評価します。 |
| `void Sample(IRandomSource random, MatrixSpan<double> destination)` | Draws a single random matrix from the distribution and writes it to the destination. / 分布に従って標本行列を 1 個生成し、出力先へ書き込みます。 |

### `readonly struct LocationScaleDistribution<TDistribution>`

Represents a location-scale transformation `X = μ + σY` of a continuous distribution. / 連続分布に位置・尺度変換 `X = μ + σY` を適用した分布を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LocationScaleDistribution(TDistribution distribution, double location, double scale)` | Initializes a new instance of `LocationScaleDistribution`. / 元の分布と位置・尺度パラメーターを指定して `LocationScaleDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `TDistribution Distribution { get; }` | Gets the underlying distribution. / 元の連続分布を取得します。 |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Location { get; }` | Gets the location parameter `μ`. / 位置パラメーター `μ` を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Scale { get; }` | Gets the scale parameter `σ`. / 尺度パラメーター `σ` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct LogNormalDistribution`

Represents the log-normal distribution where `ln X ~ N(μ, σ²)`. / `ln X ~ N(μ, σ²)` を満たす対数正規分布を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LogNormalDistribution(double mu, double sigma)` | Initializes a new instance of `LogNormalDistribution` with the mean and standard deviation of the underlying normal distribution. / 対数変換後の正規分布の平均と標準偏差を指定して `LogNormalDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Mu { get; }` | Gets the mean `μ` of `ln X`. / `ln X` の平均 `μ` を取得します。 |
| `double Sigma { get; }` | Gets the standard deviation `σ` of `ln X`. / `ln X` の標準偏差 `σ` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> mu, ScalarSetNode<double> sigma, ReadOnlyVectorSpan<double> observations)` | Records the sum of lognormal log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、対数正規分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode mu, ScalarNode sigma, ScalarNode x)` | Records the lognormal log cumulative probability and its derivatives. / 対数正規分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> mu, ScalarSet<double> sigma, ReadOnlyVectorSpan<double> observations)` | Evaluates the lognormal log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、対数正規分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> mu, ScalarSetNode<double> sigma, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the lognormal log cumulative probability for each observation as a single operation. / 対数正規分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> mu, ScalarSet<double> sigma, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the lognormal log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて対数正規分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> mu, ScalarSetNode<double> sigma, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of lognormal log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、対数正規分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode mu, ScalarNode sigma, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the lognormal log interval probability `ln(F(u) - F(l))` and its derivatives. / 対数正規分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> mu, ScalarSet<double> sigma, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the lognormal log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、対数正規分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> mu, ScalarSetNode<double> sigma, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the lognormal log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / 対数正規分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> mu, ScalarSet<double> sigma, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the lognormal log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いて対数正規分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> mu, ScalarSetNode<double> sigma, ReadOnlyVectorSpan<double> observations)` | Records the sum of lognormal log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、対数正規分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> mu, ScalarSetNode<double> sigma, VectorNode<double> x)` | Records the sum of lognormal log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点における対数正規分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode mu, ScalarNode sigma, ScalarNode x)` | Records the lognormal log density and its derivatives. / 対数正規分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode mu, ScalarNode sigma, ReadOnlyVectorSpan<double> observations)` | Records the lognormal log likelihood of independent observations as a single operation. / 対数正規分布の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> mu, ScalarSetNode<double> sigma, VectorNode<double> x)` | Records the lognormal log density at each differentiable variate as a single operation. / 微分対象の各評価点における対数正規分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> mu, ScalarSet<double> sigma, ReadOnlyVectorSpan<double> observations)` | Evaluates the lognormal log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、対数正規分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> mu, ScalarSetNode<double> sigma, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the lognormal log density for each observation as a single operation. / 対数正規分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> mu, ScalarSet<double> sigma, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the lognormal log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて対数正規分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> mu, ScalarSetNode<double> sigma, ReadOnlyVectorSpan<double> observations)` | Records the sum of lognormal log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、対数正規分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode mu, ScalarNode sigma, ScalarNode x)` | Records the lognormal log survival probability and its derivatives. / 対数正規分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> mu, ScalarSet<double> sigma, ReadOnlyVectorSpan<double> observations)` | Evaluates the lognormal log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、対数正規分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> mu, ScalarSetNode<double> sigma, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the lognormal log survival probability for each observation as a single operation. / 対数正規分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> mu, ScalarSet<double> sigma, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the lognormal log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて対数正規分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct LogisticDistribution`

Represents the logistic distribution with location `μ` and scale `s`. / 位置 `μ`、尺度 `s` を持つロジスティック分布を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `LogisticDistribution(double location, double scale)` | Initializes a new instance of `LogisticDistribution` with the specified location and scale. / 位置および尺度パラメーターを指定して `LogisticDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Location { get; }` | Gets the location parameter `μ`. / 位置パラメーター `μ` を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Scale { get; }` | Gets the scale parameter `s`. / 尺度パラメーター `s` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of logistic log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ロジスティック分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the logistic log cumulative probability and its derivatives. / ロジスティック分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the logistic log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ロジスティック分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the logistic log cumulative probability for each observation as a single operation. / ロジスティック分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the logistic log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてロジスティック分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of logistic log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、ロジスティック分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode location, ScalarNode scale, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the logistic log interval probability `ln(F(u) - F(l))` and its derivatives. / ロジスティック分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the logistic log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、ロジスティック分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the logistic log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / ロジスティック分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the logistic log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いてロジスティック分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of logistic log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ロジスティック分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the sum of logistic log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点におけるロジスティック分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the logistic log density and its derivatives. / ロジスティック分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode location, ScalarNode scale, ReadOnlyVectorSpan<double> observations)` | Records the logistic log likelihood of independent observations as a single operation. / ロジスティック分布の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the logistic log density at each differentiable variate as a single operation. / 微分対象の各評価点におけるロジスティック分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the logistic log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ロジスティック分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the logistic log density for each observation as a single operation. / ロジスティック分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the logistic log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてロジスティック分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of logistic log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ロジスティック分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the logistic log survival probability and its derivatives. / ロジスティック分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the logistic log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ロジスティック分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the logistic log survival probability for each observation as a single operation. / ロジスティック分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the logistic log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてロジスティック分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `class MatrixNormalDistribution`

Represents the matrix normal distribution `MN(M, U, V)` with row covariance `U` and column covariance `V`. / 行共分散 `U` と列共分散 `V` を持つ行列正規分布 `MN(M, U, V)` を表します。

- 継承・実装: `IMatrixContinuousDistribution`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `MatrixNormalDistribution(ReadOnlyMatrixSpan<double> mean, ReadOnlyMatrixSpan<double> rowCovariance, ReadOnlyMatrixSpan<double> columnCovariance)` | Initializes a new instance of `MatrixNormalDistribution` with the specified mean, row covariance, and column covariance. / 平均行列、行共分散行列、および列共分散行列を指定して `MatrixNormalDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<double> ColumnCovariance { get; }` | Gets a read-only view of the symmetric column covariance matrix `V`. / 対称な列共分散行列 `V` の読み取り専用ビューを取得します。 |
| `int Columns { get; }` | Gets the number of columns of the random matrix. / 確率行列の列数を取得します。 |
| `ReadOnlyMatrixSpan<double> Mean { get; }` | Gets a read-only view of the mean matrix `M`. / 平均行列 `M` の読み取り専用ビューを取得します。 |
| `ReadOnlyMatrixSpan<double> RowCovariance { get; }` | Gets a read-only view of the symmetric row covariance matrix `U`. / 対称な行共分散行列 `U` の読み取り専用ビューを取得します。 |
| `int Rows { get; }` | Gets the number of rows of the random matrix. / 確率行列の行数を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<double> GetMean()` | Computes the mean matrix of the distribution. / 分布の平均行列を計算します。 |
| `double LogPdf(ReadOnlyMatrixSpan<double> x)` | Evaluates the natural logarithm of the probability density function at the specified matrix. / 指定した行列で確率密度関数の自然対数を評価します。 |
| `double Pdf(ReadOnlyMatrixSpan<double> x)` | Evaluates the probability density function (PDF) at the specified matrix. / 指定した行列で確率密度関数（PDF）を評価します。 |
| `void Sample(IRandomSource random, MatrixSpan<double> destination)` | Draws a single random matrix from the distribution and writes it to the destination. / 分布に従って標本行列を 1 個生成し、出力先へ書き込みます。 |

### `class MultinomialDistribution`

Represents the multinomial distribution `Mult(n, p)` for category counts across `n` independent trials. / `n` 回の独立試行における各結果の出現回数を表す多項分布 `Mult(n, p)` です。

- 継承・実装: `IMultivariateDiscreteDistribution`

**フィールド・定数**

| メンバー | 説明 |
| --- | --- |
| `const long MaxTrials` | The maximum supported number of trials (`2⁵³`, matching `MaxTrials`). / サポートされる試行回数の上限（`2⁵³`、`MaxTrials` と同一）。 |

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `MultinomialDistribution(long trials, ReadOnlySpan<double> probabilities)` | Initializes a new instance of `MultinomialDistribution` with the specified trial count and category probabilities. / 試行回数と各結果の確率を指定して `MultinomialDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the dimension (length of the random vector). / 次元（確率ベクトルの長さ）を取得します。 |
| `ReadOnlySpan<double> Probabilities { get; }` | Gets a read-only span of the normalized outcome probabilities `p`. / 正規化された各結果の確率 `p` の読み取り専用スパンを取得します。 |
| `long Trials { get; }` | Gets the number of trials `n`. / 試行回数 `n` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<double> GetCovariance()` | Computes the covariance matrix of the distribution. / 分布の共分散行列を計算します。 |
| `Vector<double> GetMean()` | Computes the mean vector of the distribution. / 分布の平均ベクトルを計算します。 |
| `double LogPmf(ReadOnlyVectorSpan<long> x)` | Evaluates the natural logarithm of the probability mass function at the specified integer vector. / 指定した整数ベクトルで確率質量関数の自然対数を評価します。 |
| `void LogPmf(ReadOnlyMatrixSpan<long> x, VectorSpan<double> destination)` | Evaluates the natural logarithm of the probability mass function for each column of the input matrix. / 入力行列の各列を評価点として、確率質量関数の自然対数を計算します。 |
| `double Pmf(ReadOnlyVectorSpan<long> x)` | Evaluates the probability mass function (PMF) at the specified integer vector. / 指定した整数ベクトルで確率質量関数（PMF）を評価します。 |
| `void Sample(IRandomSource random, VectorSpan<long> destination)` | Draws a single random integer vector from the distribution and writes it to the destination. / 分布に従って整数標本ベクトルを 1 個生成し、出力先へ書き込みます。 |
| `void Sample(IRandomSource random, MatrixSpan<long> destination)` | Draws a single random integer vector from the distribution and writes it to the destination. / 分布に従って整数標本ベクトルを 1 個生成し、出力先へ書き込みます。 |

### `static class MultivariateDistributionExtensions`

Provides allocating convenience overloads for multivariate and matrix distributions. / 多変量分布および行列値分布に対して、結果を新規確保して返す拡張メソッドを提供します。

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `static Vector<double> LogPdf(IMultivariateContinuousDistribution distribution, ReadOnlyMatrixSpan<double> x)` | Evaluates the natural logarithm of the probability density function for each column of the input matrix. / 入力行列の各列を評価点として、確率密度関数の自然対数を計算します。 |
| `static Vector<double> LogPmf(IMultivariateDiscreteDistribution distribution, ReadOnlyMatrixSpan<long> x)` | Evaluates the natural logarithm of the probability mass function for each column of the input matrix. / 入力行列の各列を評価点として、確率質量関数の自然対数を計算します。 |
| `static Vector<double> Sample(IMultivariateContinuousDistribution distribution, IRandomSource random)` | Draws a single random vector from the distribution. / 分布に従って標本ベクトルを 1 個生成します。 |
| `static Vector<long> Sample(IMultivariateDiscreteDistribution distribution, IRandomSource random)` | Draws a single random integer vector from the distribution. / 分布に従って整数標本ベクトルを 1 個生成します。 |
| `static Matrix<double> Sample(IMatrixContinuousDistribution distribution, IRandomSource random)` | Draws a single random matrix from the distribution. / 分布に従って標本行列を 1 個生成します。 |
| `static Matrix<double> Sample(IMultivariateContinuousDistribution distribution, IRandomSource random, int count)` | Draws multiple random vectors from the distribution. / 分布に従って複数の標本ベクトルを生成します。 |
| `static Matrix<long> Sample(IMultivariateDiscreteDistribution distribution, IRandomSource random, int count)` | Draws multiple random integer vectors from the distribution. / 分布に従って複数の整数標本ベクトルを生成します。 |

### `class MultivariateNormalDistribution`

Represents the multivariate normal (Gaussian) distribution `N(μ, Σ)`. / 多変量正規分布（ガウス分布）`N(μ, Σ)` を表します。

- 継承・実装: `IMultivariateContinuousDistribution`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `MultivariateNormalDistribution(ReadOnlyVectorSpan<double> mean, ReadOnlyMatrixSpan<double> covariance)` | Initializes a new instance of `MultivariateNormalDistribution` with the specified mean vector and covariance matrix. / 平均ベクトルと共分散行列を指定して `MultivariateNormalDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<double> CholeskyFactor { get; }` | Gets a read-only view of the lower-triangular Cholesky factor `L` (with zeros in the strictly upper triangle). / 共分散行列の下三角コレスキー因子 `L`（狭義上三角は 0）の読み取り専用ビューを取得します。 |
| `ReadOnlyMatrixSpan<double> Covariance { get; }` | Gets a read-only view of the symmetric covariance matrix `Σ`. / 対称共分散行列 `Σ` の読み取り専用ビューを取得します。 |
| `int Dimension { get; }` | Gets the dimension (length of the random vector). / 次元（確率ベクトルの長さ）を取得します。 |
| `double LogDeterminant { get; }` | Gets the natural logarithm of the covariance determinant, `ln det Σ = 2 Σᵢ ln lᵢᵢ`. / 共分散行列の行列式の自然対数 `ln det Σ = 2 Σᵢ ln lᵢᵢ` を取得します。 |
| `ReadOnlyVectorSpan<double> Mean { get; }` | Gets a read-only view of the mean vector `μ`. / 平均ベクトル `μ` の読み取り専用ビューを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `IntegrationResult Cdf(ReadOnlyVectorSpan<double> upper, IntegrationOptions options = null)` | Computes the multivariate cumulative distribution function `P(X ≤ upper)` via numerical integration. / 指定した点までの多変量累積確率 `P(X ≤ upper)` を数値積分で計算します。 |
| `static MultivariateNormalDistribution FromCholeskyFactor(ReadOnlyVectorSpan<double> mean, ReadOnlyMatrixSpan<double> lowerFactor)` | Creates a `MultivariateNormalDistribution` from a mean vector and lower-triangular Cholesky factor `L` such that `Σ = LLᵀ`. / 平均ベクトルと下三角コレスキー因子 `L`（`Σ = LLᵀ`）から `MultivariateNormalDistribution` を生成します。 |
| `Matrix<double> GetCovariance()` | Computes the covariance matrix of the distribution. / 分布の共分散行列を計算します。 |
| `Vector<double> GetMean()` | Computes the mean vector of the distribution. / 分布の平均ベクトルを計算します。 |
| `double LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the natural logarithm of the probability density function at the specified vector. / 指定したベクトルで確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyMatrixSpan<double> x, VectorSpan<double> destination)` | Evaluates the natural logarithm of the probability density function for each column of the input matrix. / 入力行列の各列を評価点として、確率密度関数の自然対数を計算します。 |
| `static ScalarNode LogPdfCholesky(ReadOnlySpan<ScalarNode> mean, ReadOnlySpan<ScalarNode> lowerFactor, ReadOnlySpan<ScalarNode> x)` | Records a multivariate normal log density parameterized by the covariance Cholesky factor. / 共分散の Cholesky 因子を指定し、多変量正規分布の対数密度とその微分を記録します。 |
| `double Pdf(ReadOnlyVectorSpan<double> x)` | Evaluates the probability density function (PDF) at the specified vector. / 指定したベクトルで確率密度関数（PDF）を評価します。 |
| `IntegrationResult Probability(ReadOnlyVectorSpan<double> lower, ReadOnlyVectorSpan<double> upper, IntegrationOptions options = null)` | Computes the hyperrectangle probability `P(lower < X ≤ upper)` via numerical integration. / 指定した超直方体に入る確率 `P(lower < X ≤ upper)` を数値積分で計算します。 |
| `void Sample(IRandomSource random, VectorSpan<double> destination)` | Draws a single random vector from the distribution and writes it to the destination. / 分布に従って標本ベクトルを 1 個生成し、出力先へ書き込みます。 |
| `void Sample(IRandomSource random, MatrixSpan<double> destination)` | Draws a single random vector from the distribution and writes it to the destination. / 分布に従って標本ベクトルを 1 個生成し、出力先へ書き込みます。 |

### `class MultivariateStudentTDistribution`

Represents the multivariate Student's t-distribution `X = μ + Lz √(ν/V)` with degrees of freedom `ν`, location `μ`, and scale matrix `S = LLᵀ`. / 自由度 `ν`、位置 `μ`、尺度行列 `S = LLᵀ` を持つ多変量 t 分布（`X = μ + Lz √(ν/V)`）を表します。

- 継承・実装: `IMultivariateContinuousDistribution`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `MultivariateStudentTDistribution(double degreesOfFreedom, ReadOnlyVectorSpan<double> location, ReadOnlyMatrixSpan<double> scale)` | Initializes a new instance of `MultivariateStudentTDistribution` with the specified degrees of freedom, location vector, and scale matrix. / 自由度、位置ベクトル、および尺度行列を指定して `MultivariateStudentTDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `ReadOnlyMatrixSpan<double> CholeskyFactor { get; }` | Gets a read-only view of the lower-triangular Cholesky factor `L` of `Scale` (with zeros in the strictly upper triangle). / `Scale` の下三角コレスキー因子 `L`（狭義上三角は 0）の読み取り専用ビューを取得します。 |
| `double DegreesOfFreedom { get; }` | Gets the degrees of freedom `ν`. / 自由度 `ν` を取得します。 |
| `int Dimension { get; }` | Gets the dimension (length of the random vector). / 次元（確率ベクトルの長さ）を取得します。 |
| `ReadOnlyVectorSpan<double> Location { get; }` | Gets a read-only view of the location vector `μ`. / 位置ベクトル `μ` の読み取り専用ビューを取得します。 |
| `ReadOnlyMatrixSpan<double> Scale { get; }` | Gets a read-only view of the symmetric scale matrix `S` (distinct from the covariance matrix). / 対称な尺度行列 `S`（共分散行列とは異なります）の読み取り専用ビューを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `IntegrationResult Cdf(ReadOnlyVectorSpan<double> upper, IntegrationOptions options = null)` | Computes the multivariate cumulative distribution function `P(X ≤ upper)` via numerical integration. / 指定した点までの多変量累積確率 `P(X ≤ upper)` を数値積分で計算します。 |
| `static MultivariateStudentTDistribution FromCholeskyFactor(double degreesOfFreedom, ReadOnlyVectorSpan<double> location, ReadOnlyMatrixSpan<double> lowerFactor)` | Creates a `MultivariateStudentTDistribution` from degrees of freedom, location vector, and lower-triangular Cholesky factor `L` such that `S = LLᵀ`. / 自由度、位置ベクトル、および下三角コレスキー因子 `L`（`S = LLᵀ`）から `MultivariateStudentTDistribution` を生成します。 |
| `Matrix<double> GetCovariance()` | Computes the covariance matrix of the distribution. / 分布の共分散行列を計算します。 |
| `Vector<double> GetMean()` | Computes the mean vector of the distribution. / 分布の平均ベクトルを計算します。 |
| `double LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the natural logarithm of the probability density function at the specified vector. / 指定したベクトルで確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyMatrixSpan<double> x, VectorSpan<double> destination)` | Evaluates the natural logarithm of the probability density function for each column of the input matrix. / 入力行列の各列を評価点として、確率密度関数の自然対数を計算します。 |
| `double Pdf(ReadOnlyVectorSpan<double> x)` | Evaluates the probability density function (PDF) at the specified vector. / 指定したベクトルで確率密度関数（PDF）を評価します。 |
| `IntegrationResult Probability(ReadOnlyVectorSpan<double> lower, ReadOnlyVectorSpan<double> upper, IntegrationOptions options = null)` | Computes the hyperrectangle probability `P(lower < X ≤ upper)` via numerical integration. / 指定した超直方体に入る確率 `P(lower < X ≤ upper)` を数値積分で計算します。 |
| `void Sample(IRandomSource random, VectorSpan<double> destination)` | Draws a single random vector from the distribution and writes it to the destination. / 分布に従って標本ベクトルを 1 個生成し、出力先へ書き込みます。 |
| `void Sample(IRandomSource random, MatrixSpan<double> destination)` | Draws a single random vector from the distribution and writes it to the destination. / 分布に従って標本ベクトルを 1 個生成し、出力先へ書き込みます。 |

### `readonly struct NegativeBinomialDistribution`

Represents the negative binomial distribution for the number of failures before `r` successes. / `r` 回の成功に至るまでの失敗回数を表す負の二項分布です。

- 継承・実装: `IDiscreteDistribution`, `IUnivariateDistribution<long>`

**フィールド・定数**

| メンバー | 説明 |
| --- | --- |
| `const double MaxSuccesses` | The maximum supported value for `Successes` (`2⁵²`, keeping `r + k` representable in `Double`). / `Successes` の上限（`2⁵²`。`r + k` を `Double` で扱うための範囲）。 |

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `NegativeBinomialDistribution(double successes, double probability)` | Initializes a new instance of `NegativeBinomialDistribution` with the specified success count and success probability. / 成功回数と成功確率を指定して `NegativeBinomialDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `long Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Probability { get; }` | Gets the per-trial success probability `p`. / 各試行の成功確率 `p` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double Successes { get; }` | Gets the success count (shape) parameter `r`. / 成功回数（形状）パラメーター `r` を取得します。 |
| `long SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `long SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(long k)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ k)`. / 累積分布関数（CDF）`P(X ≤ k)` を評価します。 |
| `static NegativeBinomialDistribution FromMean(double mean, double successes)` | Creates a `NegativeBinomialDistribution` from mean `μ` and dispersion shape `r` (variance `μ + μ²/r`). / 平均 `μ` と形状パラメーター `r`（分散 `μ + μ²/r`）から `NegativeBinomialDistribution` を生成します。 |
| `long InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `long InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `long InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `long InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(long k)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ k)`. / 累積分布関数の自然対数 `ln P(X ≤ k)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<long> k)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> successes, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of negative binomial log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、負の二項分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode successes, ScalarNode probability, long k)` | Records the negative binomial log cumulative probability and its derivatives. / 負の二項分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> successes, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the negative binomial log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、負の二項分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> successes, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the negative binomial log cumulative probability for each observation as a single operation. / 負の二項分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> successes, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the negative binomial log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて負の二項分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogPmf(long k)` | Evaluates the natural logarithm of the probability mass function at the specified integer. / 指定した整数点で確率質量関数の自然対数を評価します。 |
| `Vector<double> LogPmf(ReadOnlyVectorSpan<long> k)` | Evaluates the log probability mass at each point. / 各評価点で確率質量関数の自然対数を評価します。 |
| `void LogPmf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log probability mass at each point and writes the results to the destination. / 各評価点で確率質量関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPmf(ScalarSetNode<double> successes, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of negative binomial log masses with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、負の二項分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPmf(ScalarNode successes, ScalarNode probability, long k)` | Records the negative binomial log mass and its derivatives. / 負の二項分布の対数質量とその微分を記録します。 |
| `static ScalarNode LogPmf(ScalarNode successes, ScalarNode probability, ReadOnlyVectorSpan<long> observations)` | Records the negative binomial log likelihood of independent observations as a single operation. / 負の二項分布の対数尤度を 1 回の演算として記録します。 |
| `static Vector<double> LogPmfPointwise(ScalarSet<double> successes, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the negative binomial log probability mass for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、負の二項分布の観測ごとの対数確率質量を評価します。 |
| `static VectorNode<double> LogPmfPointwise(ScalarSetNode<double> successes, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the negative binomial log mass for each observation as a single operation. / 負の二項分布の観測ごとの対数確率質量を 1 回の演算として記録します。 |
| `static void LogPmfPointwise(ScalarSet<double> successes, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the negative binomial log probability mass for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて負の二項分布の観測ごとの対数確率質量を評価し、出力先へ書き込みます。 |
| `double LogSf(long k)` | Evaluates the natural logarithm of the survival function, `ln P(X > k)`. / 生存関数の自然対数 `ln P(X > k)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<long> k)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> successes, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations)` | Records the sum of negative binomial log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、負の二項分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode successes, ScalarNode probability, long k)` | Records the negative binomial log survival probability and its derivatives. / 負の二項分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> successes, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations)` | Evaluates the negative binomial log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、負の二項分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> successes, ScalarSetNode<double> probability, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the negative binomial log survival probability for each observation as a single operation. / 負の二項分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> successes, ScalarSet<double> probability, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the negative binomial log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて負の二項分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pmf(long k)` | Evaluates the probability mass function (PMF) at the specified integer. / 指定した整数点で確率質量関数（PMF）を評価します。 |
| `long Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<long> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(long k)` | Evaluates the survival function, `P(X > k)`. / 生存関数（上側累積確率）`P(X > k)` を評価します。 |

### `class NegativeMultinomialDistribution`

Represents the negative multinomial distribution for category failure counts before `r` successes. / `r` 回の成功に至るまでの種類別失敗回数を表す負の多項分布です。

- 継承・実装: `IMultivariateDiscreteDistribution`

**フィールド・定数**

| メンバー | 説明 |
| --- | --- |
| `const double MaxSuccesses` | The maximum supported value for `Successes` (`2⁵²`, matching `MaxSuccesses`). / `Successes` の上限（`2⁵²`、`MaxSuccesses` と同一）。 |

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `NegativeMultinomialDistribution(double successes, double successProbability, ReadOnlySpan<double> failureProbabilities)` | Initializes a new instance of `NegativeMultinomialDistribution` with the specified success count, success probability, and failure probabilities. / 成功回数、成功確率、および種類別の失敗確率を指定して `NegativeMultinomialDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `int Dimension { get; }` | Gets the dimension (length of the random vector). / 次元（確率ベクトルの長さ）を取得します。 |
| `ReadOnlySpan<double> FailureProbabilities { get; }` | Gets a read-only span of the normalized failure probabilities `p`. / 正規化された各種類の失敗確率 `p` の読み取り専用スパンを取得します。 |
| `double SuccessProbability { get; }` | Gets the normalized success probability `p₀`. / 正規化された成功確率 `p₀` を取得します。 |
| `double Successes { get; }` | Gets the success count (shape) parameter `r`. / 成功回数（形状）パラメーター `r` を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<double> GetCovariance()` | Computes the covariance matrix of the distribution. / 分布の共分散行列を計算します。 |
| `Vector<double> GetMean()` | Computes the mean vector of the distribution. / 分布の平均ベクトルを計算します。 |
| `double LogPmf(ReadOnlyVectorSpan<long> x)` | Evaluates the natural logarithm of the probability mass function at the specified integer vector. / 指定した整数ベクトルで確率質量関数の自然対数を評価します。 |
| `void LogPmf(ReadOnlyMatrixSpan<long> x, VectorSpan<double> destination)` | Evaluates the natural logarithm of the probability mass function for each column of the input matrix. / 入力行列の各列を評価点として、確率質量関数の自然対数を計算します。 |
| `double Pmf(ReadOnlyVectorSpan<long> x)` | Evaluates the probability mass function (PMF) at the specified integer vector. / 指定した整数ベクトルで確率質量関数（PMF）を評価します。 |
| `void Sample(IRandomSource random, VectorSpan<long> destination)` | Draws a single random integer vector from the distribution and writes it to the destination. / 分布に従って整数標本ベクトルを 1 個生成し、出力先へ書き込みます。 |
| `void Sample(IRandomSource random, MatrixSpan<long> destination)` | Draws a single random integer vector from the distribution and writes it to the destination. / 分布に従って整数標本ベクトルを 1 個生成し、出力先へ書き込みます。 |

### `readonly struct NormalDistribution`

Represents the normal (Gaussian) distribution `N(μ, σ²)`. / 正規分布（ガウス分布）`N(μ, σ²)` を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `NormalDistribution(double mean, double standardDeviation)` | Initializes a new instance of `NormalDistribution` with the specified mean and standard deviation. / 平均と標準偏差を指定して `NormalDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `static NormalDistribution Standard { get; }` | Gets the standard normal distribution `N(0, 1)`. / 標準正規分布 `N(0, 1)` を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> mean, ScalarSetNode<double> standardDeviation, ReadOnlyVectorSpan<double> observations)` | Records the sum of normal log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、正規分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode mean, ScalarNode standardDeviation, ScalarNode x)` | Records the normal log cumulative probability and its derivatives with respect to the mean, standard deviation, and variate. / 正規分布の対数累積確率と、平均・標準偏差・評価点に関する微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> mean, ScalarSet<double> standardDeviation, ReadOnlyVectorSpan<double> observations)` | Evaluates the normal log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、正規分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> mean, ScalarSetNode<double> standardDeviation, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the normal log cumulative probability for each observation as a single operation. / 正規分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> mean, ScalarSet<double> standardDeviation, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the normal log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて正規分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> mean, ScalarSetNode<double> standardDeviation, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of normal log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、正規分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode mean, ScalarNode standardDeviation, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the normal log interval probability `ln(F(u) - F(l))` and its derivatives. / 正規分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> mean, ScalarSet<double> standardDeviation, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the normal log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、正規分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> mean, ScalarSetNode<double> standardDeviation, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the normal log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / 正規分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> mean, ScalarSet<double> standardDeviation, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the normal log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いて正規分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> mean, ScalarSetNode<double> standardDeviation, ReadOnlyVectorSpan<double> observations)` | Records the sum of normal log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、正規分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> mean, ScalarSetNode<double> standardDeviation, VectorNode<double> x)` | Records the sum of normal log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点における正規分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode mean, ScalarNode standardDeviation, ScalarNode x)` | Records the normal log density and its derivatives with respect to the mean, standard deviation, and variate. / 正規分布の対数密度と、平均・標準偏差・評価点に関する微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode mean, ScalarNode standardDeviation, ReadOnlyVectorSpan<double> observations)` | Records the normal log likelihood of independent observations as a single operation. / 正規分布に従う独立な観測値の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> mean, ScalarSetNode<double> standardDeviation, VectorNode<double> x)` | Records the normal log density at each differentiable variate as a single operation. / 微分対象の各評価点における正規分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> mean, ScalarSet<double> standardDeviation, ReadOnlyVectorSpan<double> observations)` | Evaluates the normal log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、正規分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> mean, ScalarSetNode<double> standardDeviation, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the normal log density for each observation as a single operation. / 正規分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> mean, ScalarSet<double> standardDeviation, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the normal log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて正規分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> mean, ScalarSetNode<double> standardDeviation, ReadOnlyVectorSpan<double> observations)` | Records the sum of normal log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、正規分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode mean, ScalarNode standardDeviation, ScalarNode x)` | Records the normal log survival probability and its derivatives with respect to the mean, standard deviation, and variate. / 正規分布の対数上側確率と、平均・標準偏差・評価点に関する微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> mean, ScalarSet<double> standardDeviation, ReadOnlyVectorSpan<double> observations)` | Evaluates the normal log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、正規分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> mean, ScalarSetNode<double> standardDeviation, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the normal log survival probability for each observation as a single operation. / 正規分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> mean, ScalarSet<double> standardDeviation, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the normal log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて正規分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct PoissonDistribution`

Represents the Poisson distribution with rate (mean) `λ`. / 平均（発生率）`λ` を持つポアソン分布を表します。

- 継承・実装: `IDiscreteDistribution`, `IUnivariateDistribution<long>`

**フィールド・定数**

| メンバー | 説明 |
| --- | --- |
| `const double MaxRate` | The maximum supported rate (`10¹⁸`, keeping samples within `Int64` range). / サポートされる平均の上限（`10¹⁸`、標本が `Int64` に収まる範囲）。 |

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `PoissonDistribution(double rate)` | Initializes a new instance of `PoissonDistribution` with the specified rate. / 平均（率）パラメーターを指定して `PoissonDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `long Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Rate { get; }` | Gets the rate (mean) parameter `λ`. / 平均（率）パラメーター `λ` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `long SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `long SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(long k)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ k)`. / 累積分布関数（CDF）`P(X ≤ k)` を評価します。 |
| `long InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `long InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `long InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `long InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(long k)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ k)`. / 累積分布関数の自然対数 `ln P(X ≤ k)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<long> k)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> rate, ReadOnlyVectorSpan<long> observations)` | Records the sum of Poisson log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ポアソン分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode rate, long k)` | Records the Poisson log cumulative probability and its derivatives. / ポアソン分布の対数累積確率とその微分を記録します。 |
| `void LogCdf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<long> observations)` | Evaluates the Poisson log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ポアソン分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> rate, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the Poisson log cumulative probability for each observation as a single operation. / ポアソン分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the Poisson log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてポアソン分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogPmf(long k)` | Evaluates the natural logarithm of the probability mass function at the specified integer. / 指定した整数点で確率質量関数の自然対数を評価します。 |
| `Vector<double> LogPmf(ReadOnlyVectorSpan<long> k)` | Evaluates the log probability mass at each point. / 各評価点で確率質量関数の自然対数を評価します。 |
| `static ScalarNode LogPmf(ScalarSetNode<double> rate, ReadOnlyVectorSpan<long> observations)` | Records the sum of Poisson log masses with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ポアソン分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPmf(ScalarNode rate, long k)` | Records the Poisson log mass and its derivatives. / ポアソン分布の対数質量とその微分を記録します。 |
| `static ScalarNode LogPmf(ScalarNode rate, ReadOnlyVectorSpan<long> observations)` | Records the Poisson log likelihood of independent observations as a single operation. / ポアソン分布の対数尤度を 1 回の演算として記録します。 |
| `void LogPmf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log probability mass at each point and writes the results to the destination. / 各評価点で確率質量関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogPmfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<long> observations)` | Evaluates the Poisson log probability mass for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ポアソン分布の観測ごとの対数確率質量を評価します。 |
| `static VectorNode<double> LogPmfPointwise(ScalarSetNode<double> rate, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the Poisson log mass for each observation as a single operation. / ポアソン分布の観測ごとの対数確率質量を 1 回の演算として記録します。 |
| `static void LogPmfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the Poisson log probability mass for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてポアソン分布の観測ごとの対数確率質量を評価し、出力先へ書き込みます。 |
| `double LogSf(long k)` | Evaluates the natural logarithm of the survival function, `ln P(X > k)`. / 生存関数の自然対数 `ln P(X > k)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<long> k)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `static ScalarNode LogSf(ScalarSetNode<double> rate, ReadOnlyVectorSpan<long> observations)` | Records the sum of Poisson log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ポアソン分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode rate, long k)` | Records the Poisson log survival probability and its derivatives. / ポアソン分布の対数生存確率とその微分を記録します。 |
| `void LogSf(ReadOnlyVectorSpan<long> k, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<long> observations)` | Evaluates the Poisson log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ポアソン分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> rate, ReadOnlyVectorSpan<long> observations, Tape tape = null)` | Records the Poisson log survival probability for each observation as a single operation. / ポアソン分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> rate, ReadOnlyVectorSpan<long> observations, VectorSpan<double> destination)` | Evaluates the Poisson log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてポアソン分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pmf(long k)` | Evaluates the probability mass function (PMF) at the specified integer. / 指定した整数点で確率質量関数（PMF）を評価します。 |
| `long Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<long> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(long k)` | Evaluates the survival function, `P(X > k)`. / 生存関数（上側累積確率）`P(X > k)` を評価します。 |

### `readonly ref struct ScalarSet<T>`

Represents a shared scalar or a read-only vector containing one scalar per point. / 全点で共通のスカラー、または点ごとのスカラーを格納する読み取り専用ベクトルを表します。

**演算子**

`implicit operator ScalarSet<T>(ReadOnlyVectorSpan<T> values)` / `implicit operator ScalarSet<T>(T value)` / `implicit operator ScalarSet<T>(Vector<T> values)` / `implicit operator ScalarSet<T>(VectorSpan<T> values)`

### `readonly struct StudentTDistribution`

Represents the location-scale Student's t-distribution `X = μ + σT`, where `T` has `ν` degrees of freedom. / 位置・尺度付きスチューデントの t 分布（`X = μ + σT`、`T` は自由度 `ν` の標準 t 分布）を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `StudentTDistribution(double degreesOfFreedom, double location = 0, double scale = 1)` | Initializes a new instance of `StudentTDistribution` with the specified degrees of freedom, location, and scale. / 自由度・位置・尺度を指定して `StudentTDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double DegreesOfFreedom { get; }` | Gets the degrees of freedom `ν`. / 自由度 `ν` を取得します。 |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Location { get; }` | Gets the location parameter `μ`. / 位置パラメーター `μ` を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Scale { get; }` | Gets the scale parameter `σ`. / 尺度パラメーター `σ` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Student's t log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、スチューデントの t 分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode degreesOfFreedom, ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Student's t log cumulative probability and its derivatives with respect to the degrees of freedom, location, scale, and variate. / スチューデントの t 分布の対数累積確率と、自由度・位置・尺度・評価点に関する微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Student's t log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、スチューデントの t 分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Student's t log cumulative probability for each observation as a single operation. / スチューデントの t 分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Student's t log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてスチューデントの t 分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of Student's t log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、スチューデントの t 分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode degreesOfFreedom, ScalarNode location, ScalarNode scale, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the Student's t log interval probability `ln(F(u) - F(l))` and its derivatives. / スチューデントの t 分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the Student's t log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、スチューデントの t 分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the Student's t log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / スチューデントの t 分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the Student's t log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いてスチューデントの t 分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Student's t log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、スチューデントの t 分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the sum of Student's t log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点におけるスチューデントの t 分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode degreesOfFreedom, ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Student's t log density and its derivatives with respect to the degrees of freedom, location, scale, and variate. / スチューデントの t 分布の対数密度と、自由度・位置・尺度・評価点に関する微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode degreesOfFreedom, ScalarNode location, ScalarNode scale, ReadOnlyVectorSpan<double> observations)` | Records the Student's t log likelihood of independent observations as a single operation. / スチューデントの t 分布に従う独立な観測値の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the Student's t log density at each differentiable variate as a single operation. / 微分対象の各評価点におけるスチューデントの t 分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Student's t log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、スチューデントの t 分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Student's t log density for each observation as a single operation. / スチューデントの t 分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Student's t log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてスチューデントの t 分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Student's t log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、スチューデントの t 分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode degreesOfFreedom, ScalarNode location, ScalarNode scale, ScalarNode x)` | Records the Student's t log survival probability and its derivatives with respect to the degrees of freedom, location, scale, and variate. / スチューデントの t 分布の対数生存確率と、自由度・位置・尺度・評価点に関する微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Student's t log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、スチューデントの t 分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> degreesOfFreedom, ScalarSetNode<double> location, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Student's t log survival probability for each observation as a single operation. / スチューデントの t 分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> degreesOfFreedom, ScalarSet<double> location, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Student's t log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてスチューデントの t 分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct TruncatedDistribution<TDistribution>`

Represents a continuous distribution conditioned (truncated) to a specified interval. / 連続分布を指定した区間に制限した切断分布（条件付き分布）を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `TruncatedDistribution(TDistribution distribution, double lower, double upper)` | Initializes a new instance of `TruncatedDistribution`. / 元の分布と切断区間を指定して `TruncatedDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `TDistribution Distribution { get; }` | Gets the underlying distribution. / 元の連続分布を取得します。 |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double LogProbability { get; }` | Gets the natural logarithm of the probability that the underlying distribution falls within the truncation interval. / 元の分布において切断区間内に入る確率の自然対数を取得します。 |
| `double LowerBound { get; }` | Gets the specified lower bound `a` (for the effective support lower bound, see `SupportMinimum`). / 指定された下限 `a` を取得します（実際の台の下限は `SupportMinimum` を参照してください）。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Probability { get; }` | Gets the probability that the underlying distribution falls within the truncation interval. / 元の分布において切断区間内に入る確率を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double UpperBound { get; }` | Gets the specified upper bound `b` (for the effective support upper bound, see `SupportMaximum`). / 指定された上限 `b` を取得します（実際の台の上限は `SupportMaximum` を参照してください）。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct UniformDistribution`

Represents the continuous uniform distribution `U(a, b)` on `[a, b]`. / `[a, b]` 上の連続一様分布 `U(a, b)` を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `UniformDistribution(double lower, double upper)` | Initializes a new instance of `UniformDistribution` over the specified interval. / 区間の下端と上端を指定して `UniformDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Lower { get; }` | Gets the lower bound `a`. / 下端 `a` を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Upper { get; }` | Gets the upper bound `b`. / 上端 `b` を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> lower, ScalarSetNode<double> upper, ReadOnlyVectorSpan<double> observations)` | Records the sum of uniform log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、一様分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode lower, ScalarNode upper, ScalarNode x)` | Records the uniform log cumulative probability and its derivatives. / 一様分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> lower, ScalarSet<double> upper, ReadOnlyVectorSpan<double> observations)` | Evaluates the uniform log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、一様分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> lower, ScalarSetNode<double> upper, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the uniform log cumulative probability for each observation as a single operation. / 一様分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> lower, ScalarSet<double> upper, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the uniform log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて一様分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> lower, ScalarSetNode<double> upper, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of uniform log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、一様分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode lower, ScalarNode upper, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the uniform log interval probability `ln(F(u) - F(l))` and its derivatives. / 一様分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> lower, ScalarSet<double> upper, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the uniform log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、一様分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> lower, ScalarSetNode<double> upper, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the uniform log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / 一様分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> lower, ScalarSet<double> upper, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the uniform log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いて一様分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> lower, ScalarSetNode<double> upper, ReadOnlyVectorSpan<double> observations)` | Records the sum of uniform log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、一様分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> lower, ScalarSetNode<double> upper, VectorNode<double> x)` | Records the sum of uniform log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点における一様分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode lower, ScalarNode upper, ScalarNode x)` | Records the uniform log density and its derivatives. / 一様分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode lower, ScalarNode upper, ReadOnlyVectorSpan<double> observations)` | Records the uniform log likelihood of independent observations as a single operation. / 一様分布の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> lower, ScalarSetNode<double> upper, VectorNode<double> x)` | Records the uniform log density at each differentiable variate as a single operation. / 微分対象の各評価点における一様分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> lower, ScalarSet<double> upper, ReadOnlyVectorSpan<double> observations)` | Evaluates the uniform log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、一様分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> lower, ScalarSetNode<double> upper, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the uniform log density for each observation as a single operation. / 一様分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> lower, ScalarSet<double> upper, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the uniform log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて一様分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> lower, ScalarSetNode<double> upper, ReadOnlyVectorSpan<double> observations)` | Records the sum of uniform log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、一様分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode lower, ScalarNode upper, ScalarNode x)` | Records the uniform log survival probability and its derivatives. / 一様分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> lower, ScalarSet<double> upper, ReadOnlyVectorSpan<double> observations)` | Evaluates the uniform log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、一様分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> lower, ScalarSetNode<double> upper, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the uniform log survival probability for each observation as a single operation. / 一様分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> lower, ScalarSet<double> upper, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the uniform log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いて一様分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `readonly struct WeibullDistribution`

Represents the Weibull distribution with shape `k` and scale `λ` on `[0, ∞)`. / 形状 `k`、尺度 `λ` を持つ `[0, ∞)` 上のワイブル分布を表します。

- 継承・実装: `IContinuousDistribution`, `IUnivariateDistribution<double>`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `WeibullDistribution(double shape, double scale)` | Initializes a new instance of `WeibullDistribution` with the specified shape and scale. / 形状および尺度パラメーターを指定して `WeibullDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double Entropy { get; }` | Gets the entropy of the distribution in nats. / 分布のエントロピー（単位: nat）を取得します。 |
| `double ExcessKurtosis { get; }` | Gets the excess kurtosis of the distribution. / 分布の超過尖度を取得します。 |
| `double Mean { get; }` | Gets the mean (expected value) of the distribution. / 分布の平均（期待値）を取得します。 |
| `double Median { get; }` | Gets the median of the distribution. / 分布の中央値を取得します。 |
| `double Scale { get; }` | Gets the scale parameter `λ`. / 尺度パラメーター `λ` を取得します。 |
| `double Shape { get; }` | Gets the shape parameter `k`. / 形状パラメーター `k` を取得します。 |
| `double Skewness { get; }` | Gets the skewness of the distribution. / 分布の歪度を取得します。 |
| `double StandardDeviation { get; }` | Gets the standard deviation of the distribution. / 分布の標準偏差を取得します。 |
| `double SupportMaximum { get; }` | Gets the upper bound of the distribution's support. / 分布の台の上限を取得します。 |
| `double SupportMinimum { get; }` | Gets the lower bound of the distribution's support. / 分布の台の下限を取得します。 |
| `double Variance { get; }` | Gets the variance of the distribution. / 分布の分散を取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `double Cdf(double x)` | Evaluates the cumulative distribution function (CDF), `P(X ≤ x)`. / 累積分布関数（CDF）`P(X ≤ x)` を評価します。 |
| `double InverseCdf(double p)` | Computes the quantile corresponding to the specified cumulative probability. / 指定した累積確率に対応する分位点を計算します。 |
| `double InverseLogCdf(double logP)` | Computes the quantile corresponding to the specified log cumulative probability. / 指定した対数累積確率に対応する分位点を計算します。 |
| `double InverseLogSf(double logQ)` | Computes the quantile corresponding to the specified log upper-tail probability. / 指定した対数上側確率に対応する分位点を計算します。 |
| `double InverseSf(double q)` | Computes the quantile corresponding to the specified upper-tail probability. / 指定した上側確率に対応する分位点を計算します。 |
| `double LogCdf(double x)` | Evaluates the natural logarithm of the cumulative distribution function, `ln P(X ≤ x)`. / 累積分布関数の自然対数 `ln P(X ≤ x)` を評価します。 |
| `Vector<double> LogCdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log cumulative probability at each point. / 各評価点で累積分布関数の自然対数を評価します。 |
| `void LogCdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log cumulative probability at each point and writes the results to the destination. / 各評価点で累積分布関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogCdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Weibull log cumulative probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ワイブル分布の対数累積確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogCdf(ScalarNode shape, ScalarNode scale, ScalarNode x)` | Records the Weibull log cumulative probability and its derivatives. / ワイブル分布の対数累積確率とその微分を記録します。 |
| `static Vector<double> LogCdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Weibull log cumulative probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ワイブル分布の観測ごとの対数累積確率を評価します。 |
| `static VectorNode<double> LogCdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Weibull log cumulative probability for each observation as a single operation. / ワイブル分布の観測ごとの対数累積確率を 1 回の演算として記録します。 |
| `static void LogCdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Weibull log cumulative probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてワイブル分布の観測ごとの対数累積確率を評価し、出力先へ書き込みます。 |
| `double LogIntervalProbability(double lowerLimit, double upperLimit)` | Evaluates the natural logarithm of the probability that the variate lies between two limits, `ln(F(u) - F(l))`. / 確率変数が 2 つの端点の間に入る確率の自然対数 `ln(F(u) - F(l))` を評価します。 |
| `Vector<double> LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `void LogIntervalProbability(ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the log interval probability `ln(F(u) - F(l))` for each pair of limits and writes the results to the destination. / 端点の組ごとに区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogIntervalProbability(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Records the sum of Weibull log interval probabilities `ln(F(u) - F(l))` with shared or per-interval parameters as a single operation. / 共通または区間ごとのパラメータを用いて、ワイブル分布の区間確率の対数 `ln(F(u) - F(l))` の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogIntervalProbability(ScalarNode shape, ScalarNode scale, ScalarNode lowerLimit, ScalarNode upperLimit)` | Records the Weibull log interval probability `ln(F(u) - F(l))` and its derivatives. / ワイブル分布の区間確率の対数 `ln(F(u) - F(l))` とその微分を記録します。 |
| `static Vector<double> LogIntervalProbabilityPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits)` | Evaluates the Weibull log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters. / 共通または区間ごとのパラメータを用いて、ワイブル分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価します。 |
| `static VectorNode<double> LogIntervalProbabilityPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, Tape tape = null)` | Records the Weibull log interval probability `ln(F(u) - F(l))` for each interval as a single operation. / ワイブル分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を 1 回の演算として記録します。 |
| `static void LogIntervalProbabilityPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> lowerLimits, ReadOnlyVectorSpan<double> upperLimits, VectorSpan<double> destination)` | Evaluates the Weibull log interval probability `ln(F(u) - F(l))` for each interval with shared or per-interval parameters and writes the results to the destination. / 共通または区間ごとのパラメータを用いてワイブル分布の区間ごとの区間確率の対数 `ln(F(u) - F(l))` を評価し、出力先へ書き込みます。 |
| `double LogPdf(double x)` | Evaluates the natural logarithm of the probability density function at the specified point. / 指定した点で確率密度関数の自然対数を評価します。 |
| `Vector<double> LogPdf(ReadOnlyVectorSpan<double> x)` | Evaluates the log density at each point. / 各評価点で確率密度関数の自然対数を評価します。 |
| `void LogPdf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log density at each point and writes the results to the destination. / 各評価点で確率密度関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Weibull log densities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ワイブル分布の対数尤度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the sum of Weibull log densities at differentiable variates with shared or per-point parameters as a single operation. / 共通または点ごとのパラメータを用いて、微分対象の評価点におけるワイブル分布の対数密度の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogPdf(ScalarNode shape, ScalarNode scale, ScalarNode x)` | Records the Weibull log density and its derivatives. / ワイブル分布の対数密度とその微分を記録します。 |
| `static ScalarNode LogPdf(ScalarNode shape, ScalarNode scale, ReadOnlyVectorSpan<double> observations)` | Records the Weibull log likelihood of independent observations as a single operation. / ワイブル分布の対数尤度を 1 回の演算として記録します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, VectorNode<double> x)` | Records the Weibull log density at each differentiable variate as a single operation. / 微分対象の各評価点におけるワイブル分布の対数密度を 1 回の演算として記録します。 |
| `static Vector<double> LogPdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Weibull log density for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ワイブル分布の観測ごとの対数密度を評価します。 |
| `static VectorNode<double> LogPdfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Weibull log density for each observation as a single operation. / ワイブル分布の観測ごとの対数密度を 1 回の演算として記録します。 |
| `static void LogPdfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Weibull log density for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてワイブル分布の観測ごとの対数密度を評価し、出力先へ書き込みます。 |
| `double LogSf(double x)` | Evaluates the natural logarithm of the survival function, `ln P(X > x)`. / 生存関数の自然対数 `ln P(X > x)` を評価します。 |
| `Vector<double> LogSf(ReadOnlyVectorSpan<double> x)` | Evaluates the log survival probability at each point. / 各評価点で生存関数の自然対数を評価します。 |
| `void LogSf(ReadOnlyVectorSpan<double> x, VectorSpan<double> destination)` | Evaluates the log survival probability at each point and writes the results to the destination. / 各評価点で生存関数の自然対数を評価し、出力先へ書き込みます。 |
| `static ScalarNode LogSf(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations)` | Records the sum of Weibull log survival probabilities with shared or per-observation parameters as a single operation. / 共通または観測ごとのパラメータを用いて、ワイブル分布の対数生存確率の合計を 1 回の演算として記録します。 |
| `static ScalarNode LogSf(ScalarNode shape, ScalarNode scale, ScalarNode x)` | Records the Weibull log survival probability and its derivatives. / ワイブル分布の対数生存確率とその微分を記録します。 |
| `static Vector<double> LogSfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations)` | Evaluates the Weibull log survival probability for each observation with shared or per-observation parameters. / 共通または観測ごとのパラメータを用いて、ワイブル分布の観測ごとの対数生存確率を評価します。 |
| `static VectorNode<double> LogSfPointwise(ScalarSetNode<double> shape, ScalarSetNode<double> scale, ReadOnlyVectorSpan<double> observations, Tape tape = null)` | Records the Weibull log survival probability for each observation as a single operation. / ワイブル分布の観測ごとの対数生存確率を 1 回の演算として記録します。 |
| `static void LogSfPointwise(ScalarSet<double> shape, ScalarSet<double> scale, ReadOnlyVectorSpan<double> observations, VectorSpan<double> destination)` | Evaluates the Weibull log survival probability for each observation with shared or per-observation parameters and writes the results to the destination. / 共通または観測ごとのパラメータを用いてワイブル分布の観測ごとの対数生存確率を評価し、出力先へ書き込みます。 |
| `double Pdf(double x)` | Evaluates the probability density function (PDF) at the specified point. / 指定した点で確率密度関数（PDF）を評価します。 |
| `double Sample(IRandomSource random)` | Draws a single random sample from the distribution. / 分布に従って標本を 1 個生成します。 |
| `void Sample(IRandomSource random, Span<double> destination)` | Fills a span with random samples drawn from the distribution. / 分布に従って生成した標本をスパンに書き込みます。 |
| `double Sf(double x)` | Evaluates the survival function (complementary CDF), `P(X > x)`. / 生存関数（上側累積確率）`P(X > x)` を評価します。 |

### `class WishartDistribution`

Represents the Wishart distribution `W_p(ν, Σ)` over symmetric positive definite `p × p` matrices. / 対称正定値 `p × p` 行列上のウィシャート分布 `W_p(ν, Σ)` を表します。

- 継承・実装: `IMatrixContinuousDistribution`

**コンストラクタ**

| シグネチャ | 説明 |
| --- | --- |
| `WishartDistribution(double degreesOfFreedom, ReadOnlyMatrixSpan<double> scale)` | Initializes a new instance of `WishartDistribution` with the specified degrees of freedom and scale matrix. / 自由度と尺度行列を指定して `WishartDistribution` を初期化します。 |

**プロパティ**

| メンバー | 説明 |
| --- | --- |
| `double DegreesOfFreedom { get; }` | Gets the degrees of freedom `ν`. / 自由度 `ν` を取得します。 |
| `int Dimension { get; }` | Gets the matrix dimension `p` (samples are `p × p` matrices). / 行列の次元 `p`（確率変数は `p × p` 行列）を取得します。 |
| `ReadOnlyMatrixSpan<double> Scale { get; }` | Gets a read-only view of the symmetric scale matrix `Σ`. / 対称尺度行列 `Σ` の読み取り専用ビューを取得します。 |

**メソッド**

| メソッド | 説明 |
| --- | --- |
| `Matrix<double> GetMean()` | Computes the mean matrix of the distribution. / 分布の平均行列を計算します。 |
| `Matrix<double> GetVariance()` | Computes the elementwise variance matrix of the distribution. / 分布の各成分の分散行列を計算します。 |
| `double LogPdf(ReadOnlyMatrixSpan<double> x)` | Evaluates the natural logarithm of the probability density function at the specified matrix. / 指定した行列で確率密度関数の自然対数を評価します。 |
| `static ScalarNode LogPdf(int order, ScalarNode degreesOfFreedom, ReadOnlySpan<ScalarNode> scale, ReadOnlySpan<ScalarNode> x)` | Records the Wishart log density and its derivatives. / ウィシャート分布の対数密度とその微分を記録します。 |
| `double Pdf(ReadOnlyMatrixSpan<double> x)` | Evaluates the probability density function (PDF) at the specified matrix. / 指定した行列で確率密度関数（PDF）を評価します。 |
| `void Sample(IRandomSource random, MatrixSpan<double> destination)` | Draws a single random matrix from the distribution and writes it to the destination. / 分布に従って標本行列を 1 個生成し、出力先へ書き込みます。 |

