using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Probabilistic.Inference;

/// <summary>
/// Applies a function to every draw of a draws tensor, optionally in parallel and with an independent random stream per draw, to compute expected curves, posterior predictive draws, or pointwise log-likelihoods.
/// <para>標本テンソルのすべての標本に関数を適用し、期待値曲線・事後予測標本・点毎の対数尤度などを計算します。並列実行と、標本ごとに独立した乱数ストリームに対応します。</para>
/// </summary>
/// <remarks>
/// <para>
/// The draws tensor has shape <c>[dimension, draw, chain]</c> like <see cref="SamplingResult.Draws"/>, and the result has shape <c>[outputDimension, draw, chain]</c> with the same draw and chain axes, so a pointwise log-likelihood can be passed directly to <see cref="ModelEvaluation"/>.
/// The mapping is called exactly once for each draw and chain with column views of the draws and the destination, which may be strided.
/// </para>
/// <para>
/// With <c>maxDegreeOfParallelism</c> set to 2 or greater, or to -1 for no limit, draws are mapped concurrently; the default 1 maps them sequentially on the calling thread.
/// Because each draw is mapped independently, the result is bitwise identical regardless of the degree of parallelism.
/// An exception thrown by the mapping propagates as is, without being wrapped in <see cref="AggregateException"/>. After an exception or cancellation, the destination may be partially written.
/// The destination may overlap the draws, including in-place use; the draws are then copied before mapping.
/// </para>
/// <para>
/// The random overloads pass draw <c>t</c> of chain <c>c</c> a <see cref="Philox4x32Random"/> stream determined only by the seed, <c>c</c>, and <c>t</c>, so the streams do not depend on how the work is split.
/// <c>t</c> and <c>c</c> are positions within the draws as passed, not within a tensor they were sliced from: mapping <c>draws[.., 3..6, ..]</c> gives its first draw the same stream as draw 0 of the whole tensor. To map parts separately without reusing streams, use a different seed for each part.
/// These streams are separate from those used by the samplers in this namespace, so <see cref="SamplingResult.Seed"/> can be reused as the seed. The number of chains must not exceed 16,777,216 (<c>2²⁴</c>).
/// </para>
/// <para>
/// 標本テンソルは <see cref="SamplingResult.Draws"/> と同じ <c>[次元, 反復, チェーン]</c> 形状で、結果は反復とチェーンの軸を揃えた <c>[出力次元, 反復, チェーン]</c> 形状になります。そのため、点毎の対数尤度はそのまま <see cref="ModelEvaluation"/> に渡せます。
/// 写像は反復とチェーンの組ごとにちょうど 1 回、標本と出力先の列ビュー（ストライド付きの場合があります）を受け取って呼び出されます。
/// </para>
/// <para>
/// <c>maxDegreeOfParallelism</c> に 2 以上、または上限なしの -1 を指定すると標本を並列に写像し、既定値の 1 では呼び出し元スレッドで逐次実行します。
/// 各標本を独立に写像するため、結果は並列度によらずビット単位で一致します。
/// 写像がスローした例外は <see cref="AggregateException"/> でラップせずにそのまま伝播します。例外やキャンセルで中断した場合、出力先が部分的に書き込まれた状態になることがあります。
/// 出力先は標本と重複していても構いません（インプレースを含む）。重複する場合は、写像の前に標本をコピーします。
/// </para>
/// <para>
/// 乱数を用いるオーバーロードでは、第 <c>c</c> チェーンの第 <c>t</c> 標本に、シード・<c>c</c>・<c>t</c> のみで決まる <see cref="Philox4x32Random"/> のストリームを渡します。ストリームは作業分割や並列度に依存しません。
/// <c>t</c> と <c>c</c> は渡された標本ビュー内での位置であり、スライス元のテンソルでの位置ではありません。たとえば <c>draws[.., 3..6, ..]</c> を渡した場合、先頭の標本には全体の第 0 標本と同じストリームが割り当てられます。標本を分割して処理する際にストリームの重複を避けるには、部分ごとに異なるシードを指定してください。
/// この名前空間のサンプラーが使用するストリームとは区別されるため、シードに <see cref="SamplingResult.Seed"/> を再利用できます。チェーン数は 16,777,216（<c>2²⁴</c>）以下である必要があります。
/// </para>
/// </remarks>
public static class DrawMapping
{
    private const int ChunksPerWorker = 4;

    /// <summary>
    /// Maps every draw with the specified deterministic mapping and returns the outputs as a new tensor.
    /// <para>指定した決定論的な写像をすべての標本に適用し、出力を新しいテンソルとして返します。</para>
    /// </summary>
    /// <typeparam name="TMapping">The mapping type. / 写像の型。</typeparam>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="outputDimension">The length of the output for each draw (0 or greater). / 標本ごとの出力の長さ（0 以上）。</param>
    /// <param name="mapping">The mapping applied to each draw. / 各標本に適用する写像。</param>
    /// <param name="maxDegreeOfParallelism">The maximum number of draws mapped concurrently (1 or greater, or -1 for no limit; default is 1). / 同時に写像する標本数の上限（1 以上、または上限なしの -1。既定値 1）。</param>
    /// <param name="cancellationToken">A token checked before mapping each draw. / 各標本の写像前に確認するキャンセルトークン。</param>
    /// <returns>A new tensor with shape <c>[outputDimension, draw, chain]</c>. / 形状 <c>[出力次元, 反復, チェーン]</c> の新しいテンソル。</returns>
    /// <exception cref="ArgumentNullException"><paramref name="mapping"/> is <see langword="null"/>. / <paramref name="mapping"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="outputDimension"/> is negative, the output dimension times the draws times the chains exceeds <see cref="Array.MaxLength"/>, or <paramref name="maxDegreeOfParallelism"/> is 0 or less than -1. / <paramref name="outputDimension"/> が負の場合、出力次元・反復数・チェーン数の積が <see cref="Array.MaxLength"/> を超える場合、または <paramref name="maxDegreeOfParallelism"/> が 0 または -1 未満の場合。</exception>
    /// <exception cref="OperationCanceledException">Mapping was canceled via <paramref name="cancellationToken"/>. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public static Tensor<double> Map<TMapping>(ReadOnlyTensorSpan<double> draws, int outputDimension, TMapping mapping,
        int maxDegreeOfParallelism = 1, CancellationToken cancellationToken = default)
        where TMapping : IDrawMapping
    {
        RequireMapping(mapping);
        Tensor<double> result = Allocate(draws, outputDimension, maxDegreeOfParallelism);
        Run(draws, result, new DeterministicKernel<TMapping>(mapping), maxDegreeOfParallelism, cancellationToken);
        return result;
    }

    /// <summary>
    /// Maps every draw with the specified deterministic mapping and writes the outputs to the destination.
    /// <para>指定した決定論的な写像をすべての標本に適用し、出力を書き込み先へ書き込みます。</para>
    /// </summary>
    /// <typeparam name="TMapping">The mapping type. / 写像の型。</typeparam>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="mapping">The mapping applied to each draw. / 各標本に適用する写像。</param>
    /// <param name="destination">The destination with shape <c>[outputDimension, draw, chain]</c>, whose first length is the output dimension. / 形状 <c>[出力次元, 反復, チェーン]</c> の書き込み先（第 1 軸の長さが出力次元）。</param>
    /// <param name="maxDegreeOfParallelism">The maximum number of draws mapped concurrently (1 or greater, or -1 for no limit; default is 1). / 同時に写像する標本数の上限（1 以上、または上限なしの -1。既定値 1）。</param>
    /// <param name="cancellationToken">A token checked before mapping each draw. / 各標本の写像前に確認するキャンセルトークン。</param>
    /// <exception cref="ArgumentNullException"><paramref name="mapping"/> is <see langword="null"/>. / <paramref name="mapping"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException">The draw or chain length of <paramref name="destination"/> differs from that of <paramref name="draws"/>. / <paramref name="destination"/> の反復数またはチェーン数が <paramref name="draws"/> と異なる場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxDegreeOfParallelism"/> is 0 or less than -1. / <paramref name="maxDegreeOfParallelism"/> が 0 または -1 未満の場合。</exception>
    /// <exception cref="OperationCanceledException">Mapping was canceled via <paramref name="cancellationToken"/>. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public static void Map<TMapping>(ReadOnlyTensorSpan<double> draws, TMapping mapping, TensorSpan<double> destination,
        int maxDegreeOfParallelism = 1, CancellationToken cancellationToken = default)
        where TMapping : IDrawMapping
    {
        RequireMapping(mapping);
        Validate(draws, destination, maxDegreeOfParallelism);
        Run(draws, destination, new DeterministicKernel<TMapping>(mapping), maxDegreeOfParallelism, cancellationToken);
    }

    /// <summary>
    /// Maps every draw with the specified deterministic delegate and returns the outputs as a new tensor.
    /// <para>指定した決定論的なデリゲートをすべての標本に適用し、出力を新しいテンソルとして返します。</para>
    /// </summary>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="outputDimension">The length of the output for each draw (0 or greater). / 標本ごとの出力の長さ（0 以上）。</param>
    /// <param name="mapping">The delegate that writes the output for the draw in the first argument to the second argument. / 第 1 引数の標本に対する出力を第 2 引数へ書き込むデリゲート。</param>
    /// <param name="maxDegreeOfParallelism">The maximum number of draws mapped concurrently (1 or greater, or -1 for no limit; default is 1). / 同時に写像する標本数の上限（1 以上、または上限なしの -1。既定値 1）。</param>
    /// <param name="cancellationToken">A token checked before mapping each draw. / 各標本の写像前に確認するキャンセルトークン。</param>
    /// <returns>A new tensor with shape <c>[outputDimension, draw, chain]</c>. / 形状 <c>[出力次元, 反復, チェーン]</c> の新しいテンソル。</returns>
    /// <exception cref="ArgumentNullException"><paramref name="mapping"/> is <see langword="null"/>. / <paramref name="mapping"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="outputDimension"/> is negative, the output dimension times the draws times the chains exceeds <see cref="Array.MaxLength"/>, or <paramref name="maxDegreeOfParallelism"/> is 0 or less than -1. / <paramref name="outputDimension"/> が負の場合、出力次元・反復数・チェーン数の積が <see cref="Array.MaxLength"/> を超える場合、または <paramref name="maxDegreeOfParallelism"/> が 0 または -1 未満の場合。</exception>
    /// <exception cref="OperationCanceledException">Mapping was canceled via <paramref name="cancellationToken"/>. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public static Tensor<double> Map(ReadOnlyTensorSpan<double> draws, int outputDimension, Action<ReadOnlyVectorSpan<double>, VectorSpan<double>> mapping,
        int maxDegreeOfParallelism = 1, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(mapping);
        return Map(draws, outputDimension, new DelegateMapping(mapping), maxDegreeOfParallelism, cancellationToken);
    }

    /// <summary>
    /// Maps every draw with the specified deterministic delegate and writes the outputs to the destination.
    /// <para>指定した決定論的なデリゲートをすべての標本に適用し、出力を書き込み先へ書き込みます。</para>
    /// </summary>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="mapping">The delegate that writes the output for the draw in the first argument to the second argument. / 第 1 引数の標本に対する出力を第 2 引数へ書き込むデリゲート。</param>
    /// <param name="destination">The destination with shape <c>[outputDimension, draw, chain]</c>, whose first length is the output dimension. / 形状 <c>[出力次元, 反復, チェーン]</c> の書き込み先（第 1 軸の長さが出力次元）。</param>
    /// <param name="maxDegreeOfParallelism">The maximum number of draws mapped concurrently (1 or greater, or -1 for no limit; default is 1). / 同時に写像する標本数の上限（1 以上、または上限なしの -1。既定値 1）。</param>
    /// <param name="cancellationToken">A token checked before mapping each draw. / 各標本の写像前に確認するキャンセルトークン。</param>
    /// <exception cref="ArgumentNullException"><paramref name="mapping"/> is <see langword="null"/>. / <paramref name="mapping"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException">The draw or chain length of <paramref name="destination"/> differs from that of <paramref name="draws"/>. / <paramref name="destination"/> の反復数またはチェーン数が <paramref name="draws"/> と異なる場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxDegreeOfParallelism"/> is 0 or less than -1. / <paramref name="maxDegreeOfParallelism"/> が 0 または -1 未満の場合。</exception>
    /// <exception cref="OperationCanceledException">Mapping was canceled via <paramref name="cancellationToken"/>. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public static void Map(ReadOnlyTensorSpan<double> draws, Action<ReadOnlyVectorSpan<double>, VectorSpan<double>> mapping, TensorSpan<double> destination,
        int maxDegreeOfParallelism = 1, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(mapping);
        Map(draws, new DelegateMapping(mapping), destination, maxDegreeOfParallelism, cancellationToken);
    }

    /// <summary>
    /// Maps every draw with the specified random mapping and returns the outputs as a new tensor.
    /// <para>乱数を用いる指定した写像をすべての標本に適用し、出力を新しいテンソルとして返します。</para>
    /// </summary>
    /// <typeparam name="TMapping">The mapping type. / 写像の型。</typeparam>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="outputDimension">The length of the output for each draw (0 or greater). / 標本ごとの出力の長さ（0 以上）。</param>
    /// <param name="seed">The seed that determines the random stream of every draw. / すべての標本の乱数ストリームを決めるシード。</param>
    /// <param name="mapping">The mapping applied to each draw. / 各標本に適用する写像。</param>
    /// <param name="maxDegreeOfParallelism">The maximum number of draws mapped concurrently (1 or greater, or -1 for no limit; default is 1). / 同時に写像する標本数の上限（1 以上、または上限なしの -1。既定値 1）。</param>
    /// <param name="cancellationToken">A token checked before mapping each draw. / 各標本の写像前に確認するキャンセルトークン。</param>
    /// <returns>A new tensor with shape <c>[outputDimension, draw, chain]</c>. / 形状 <c>[出力次元, 反復, チェーン]</c> の新しいテンソル。</returns>
    /// <exception cref="ArgumentNullException"><paramref name="mapping"/> is <see langword="null"/>. / <paramref name="mapping"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException"><paramref name="draws"/> has more than 16,777,216 chains. / <paramref name="draws"/> のチェーン数が 16,777,216 を超える場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="outputDimension"/> is negative, the output dimension times the draws times the chains exceeds <see cref="Array.MaxLength"/>, or <paramref name="maxDegreeOfParallelism"/> is 0 or less than -1. / <paramref name="outputDimension"/> が負の場合、出力次元・反復数・チェーン数の積が <see cref="Array.MaxLength"/> を超える場合、または <paramref name="maxDegreeOfParallelism"/> が 0 または -1 未満の場合。</exception>
    /// <exception cref="OperationCanceledException">Mapping was canceled via <paramref name="cancellationToken"/>. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public static Tensor<double> MapRandom<TMapping>(ReadOnlyTensorSpan<double> draws, int outputDimension, ulong seed, TMapping mapping,
        int maxDegreeOfParallelism = 1, CancellationToken cancellationToken = default)
        where TMapping : IRandomDrawMapping
    {
        RequireMapping(mapping);
        RequireStreams(draws);
        Tensor<double> result = Allocate(draws, outputDimension, maxDegreeOfParallelism);
        Run(draws, result, new RandomKernel<TMapping>(mapping, seed), maxDegreeOfParallelism, cancellationToken);
        return result;
    }

    /// <summary>
    /// Maps every draw with the specified random mapping and writes the outputs to the destination.
    /// <para>乱数を用いる指定した写像をすべての標本に適用し、出力を書き込み先へ書き込みます。</para>
    /// </summary>
    /// <typeparam name="TMapping">The mapping type. / 写像の型。</typeparam>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="seed">The seed that determines the random stream of every draw. / すべての標本の乱数ストリームを決めるシード。</param>
    /// <param name="mapping">The mapping applied to each draw. / 各標本に適用する写像。</param>
    /// <param name="destination">The destination with shape <c>[outputDimension, draw, chain]</c>, whose first length is the output dimension. / 形状 <c>[出力次元, 反復, チェーン]</c> の書き込み先（第 1 軸の長さが出力次元）。</param>
    /// <param name="maxDegreeOfParallelism">The maximum number of draws mapped concurrently (1 or greater, or -1 for no limit; default is 1). / 同時に写像する標本数の上限（1 以上、または上限なしの -1。既定値 1）。</param>
    /// <param name="cancellationToken">A token checked before mapping each draw. / 各標本の写像前に確認するキャンセルトークン。</param>
    /// <exception cref="ArgumentNullException"><paramref name="mapping"/> is <see langword="null"/>. / <paramref name="mapping"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException">The draw or chain length of <paramref name="destination"/> differs from that of <paramref name="draws"/>, or <paramref name="draws"/> has more than 16,777,216 chains. / <paramref name="destination"/> の反復数またはチェーン数が <paramref name="draws"/> と異なる場合、または <paramref name="draws"/> のチェーン数が 16,777,216 を超える場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxDegreeOfParallelism"/> is 0 or less than -1. / <paramref name="maxDegreeOfParallelism"/> が 0 または -1 未満の場合。</exception>
    /// <exception cref="OperationCanceledException">Mapping was canceled via <paramref name="cancellationToken"/>. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public static void MapRandom<TMapping>(ReadOnlyTensorSpan<double> draws, ulong seed, TMapping mapping, TensorSpan<double> destination,
        int maxDegreeOfParallelism = 1, CancellationToken cancellationToken = default)
        where TMapping : IRandomDrawMapping
    {
        RequireMapping(mapping);
        RequireStreams(draws);
        Validate(draws, destination, maxDegreeOfParallelism);
        Run(draws, destination, new RandomKernel<TMapping>(mapping, seed), maxDegreeOfParallelism, cancellationToken);
    }

    /// <summary>
    /// Maps every draw with the specified random delegate and returns the outputs as a new tensor.
    /// <para>乱数を用いる指定したデリゲートをすべての標本に適用し、出力を新しいテンソルとして返します。</para>
    /// </summary>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="outputDimension">The length of the output for each draw (0 or greater). / 標本ごとの出力の長さ（0 以上）。</param>
    /// <param name="seed">The seed that determines the random stream of every draw. / すべての標本の乱数ストリームを決めるシード。</param>
    /// <param name="mapping">The delegate that writes the output for the draw in the first argument to the third argument, using the random source in the second argument. / 第 2 引数の乱数源を用いて、第 1 引数の標本に対する出力を第 3 引数へ書き込むデリゲート。</param>
    /// <param name="maxDegreeOfParallelism">The maximum number of draws mapped concurrently (1 or greater, or -1 for no limit; default is 1). / 同時に写像する標本数の上限（1 以上、または上限なしの -1。既定値 1）。</param>
    /// <param name="cancellationToken">A token checked before mapping each draw. / 各標本の写像前に確認するキャンセルトークン。</param>
    /// <returns>A new tensor with shape <c>[outputDimension, draw, chain]</c>. / 形状 <c>[出力次元, 反復, チェーン]</c> の新しいテンソル。</returns>
    /// <exception cref="ArgumentNullException"><paramref name="mapping"/> is <see langword="null"/>. / <paramref name="mapping"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException"><paramref name="draws"/> has more than 16,777,216 chains. / <paramref name="draws"/> のチェーン数が 16,777,216 を超える場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="outputDimension"/> is negative, the output dimension times the draws times the chains exceeds <see cref="Array.MaxLength"/>, or <paramref name="maxDegreeOfParallelism"/> is 0 or less than -1. / <paramref name="outputDimension"/> が負の場合、出力次元・反復数・チェーン数の積が <see cref="Array.MaxLength"/> を超える場合、または <paramref name="maxDegreeOfParallelism"/> が 0 または -1 未満の場合。</exception>
    /// <exception cref="OperationCanceledException">Mapping was canceled via <paramref name="cancellationToken"/>. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public static Tensor<double> MapRandom(ReadOnlyTensorSpan<double> draws, int outputDimension, ulong seed,
        Action<ReadOnlyVectorSpan<double>, IRandomSource, VectorSpan<double>> mapping,
        int maxDegreeOfParallelism = 1, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(mapping);
        return MapRandom(draws, outputDimension, seed, new DelegateRandomMapping(mapping), maxDegreeOfParallelism, cancellationToken);
    }

    /// <summary>
    /// Maps every draw with the specified random delegate and writes the outputs to the destination.
    /// <para>乱数を用いる指定したデリゲートをすべての標本に適用し、出力を書き込み先へ書き込みます。</para>
    /// </summary>
    /// <param name="draws">The draws with shape <c>[dimension, draw, chain]</c>. / 形状 <c>[次元, 反復, チェーン]</c> の標本。</param>
    /// <param name="seed">The seed that determines the random stream of every draw. / すべての標本の乱数ストリームを決めるシード。</param>
    /// <param name="mapping">The delegate that writes the output for the draw in the first argument to the third argument, using the random source in the second argument. / 第 2 引数の乱数源を用いて、第 1 引数の標本に対する出力を第 3 引数へ書き込むデリゲート。</param>
    /// <param name="destination">The destination with shape <c>[outputDimension, draw, chain]</c>, whose first length is the output dimension. / 形状 <c>[出力次元, 反復, チェーン]</c> の書き込み先（第 1 軸の長さが出力次元）。</param>
    /// <param name="maxDegreeOfParallelism">The maximum number of draws mapped concurrently (1 or greater, or -1 for no limit; default is 1). / 同時に写像する標本数の上限（1 以上、または上限なしの -1。既定値 1）。</param>
    /// <param name="cancellationToken">A token checked before mapping each draw. / 各標本の写像前に確認するキャンセルトークン。</param>
    /// <exception cref="ArgumentNullException"><paramref name="mapping"/> is <see langword="null"/>. / <paramref name="mapping"/> が <see langword="null"/> の場合。</exception>
    /// <exception cref="ArgumentException">The draw or chain length of <paramref name="destination"/> differs from that of <paramref name="draws"/>, or <paramref name="draws"/> has more than 16,777,216 chains. / <paramref name="destination"/> の反復数またはチェーン数が <paramref name="draws"/> と異なる場合、または <paramref name="draws"/> のチェーン数が 16,777,216 を超える場合。</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxDegreeOfParallelism"/> is 0 or less than -1. / <paramref name="maxDegreeOfParallelism"/> が 0 または -1 未満の場合。</exception>
    /// <exception cref="OperationCanceledException">Mapping was canceled via <paramref name="cancellationToken"/>. / <paramref name="cancellationToken"/> によりキャンセルされた場合。</exception>
    public static void MapRandom(ReadOnlyTensorSpan<double> draws, ulong seed, Action<ReadOnlyVectorSpan<double>, IRandomSource, VectorSpan<double>> mapping,
        TensorSpan<double> destination, int maxDegreeOfParallelism = 1, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(mapping);
        MapRandom(draws, seed, new DelegateRandomMapping(mapping), destination, maxDegreeOfParallelism, cancellationToken);
    }

    // 構造体の写像をボックス化しない null 検査（ArgumentNullException.ThrowIfNull は object を受け取る）
    private static void RequireMapping<TMapping>(TMapping mapping)
    {
        if (mapping is null)
        {
            throw new ArgumentNullException(nameof(mapping));
        }
    }

    private static void RequireParallelism(int maxDegreeOfParallelism)
    {
        if (maxDegreeOfParallelism is 0 or < -1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxDegreeOfParallelism), "The degree of parallelism must be positive or -1.");
        }
    }

    private static Tensor<double> Allocate(ReadOnlyTensorSpan<double> draws, int outputDimension, int maxDegreeOfParallelism)
    {
        RequireParallelism(maxDegreeOfParallelism);
        ArgumentOutOfRangeException.ThrowIfNegative(outputDimension);
        nint n = draws.Lengths[1], m = draws.Lengths[2];
        long count = (long)n * m;
        if (outputDimension > 0 && count > Array.MaxLength / outputDimension)
        {
            throw new ArgumentOutOfRangeException(nameof(outputDimension), "The output dimension times the draws times the chains must not exceed the maximum array length.");
        }

        return new Tensor<double>(outputDimension, n, m);
    }

    private static void Validate(ReadOnlyTensorSpan<double> draws, TensorSpan<double> destination, int maxDegreeOfParallelism)
    {
        RequireParallelism(maxDegreeOfParallelism);
        if (destination.Lengths[1] != draws.Lengths[1] || destination.Lengths[2] != draws.Lengths[2])
        {
            throw new ArgumentException("The destination must have the same number of draws and chains as the draws.", nameof(destination));
        }
    }

    private static void RequireStreams(ReadOnlyTensorSpan<double> draws)
    {
        if (draws.Lengths[2] > RandomStreams.MaxMappingChains)
        {
            throw new ArgumentException($"Random mappings support at most {RandomStreams.MaxMappingChains} chains.", nameof(draws));
        }
    }

    private static unsafe void Run<TKernel>(ReadOnlyTensorSpan<double> draws, TensorSpan<double> destination, TKernel kernel,
        int maxDegreeOfParallelism, CancellationToken cancellationToken)
        where TKernel : IKernel
    {
        long count = (long)draws.Lengths[1] * draws.Lengths[2];
        if (count == 0)
        {
            return;
        }

        if (draws.Data.Overlaps(destination.Data))
        {
            // 論理要素と参照範囲（ストライド間の要素を含む）の少ない方を退避する。間隔の広いビューは論理要素の方が、
            // ブロードキャストは参照範囲の方が少ない。論理要素数 Lengths[0] × count はオーバーフローしうるため除算で比較する
            draws = draws.Lengths[0] <= draws.Data.Length / count
                ? draws.ToTensor()
                : new ReadOnlyTensorSpan<double>(draws.Data.ToArray(), draws.Lengths.ToArray(), draws.Strides.ToArray());
        }

        if (maxDegreeOfParallelism == 1 || count == 1)
        {
            kernel.Begin();
            RunRange(draws, destination, ref kernel, 0, count, cancellationToken);
            return;
        }

        // チャンク数は同時に動かせるスレッド数の数倍に抑える（並列度に int.MaxValue を指定しても int に収まる）
        int workers = maxDegreeOfParallelism == -1 ? Environment.ProcessorCount : Math.Min(maxDegreeOfParallelism, Environment.ProcessorCount);
        int chunks = (int)Math.Min(count, Math.Max(workers, 2) * ChunksPerWorker);

        // 呼び出し元は全チャンクの終了まで戻らないので、固定した領域を作業スレッドから参照できる
        fixed (double* source = draws.Data, target = destination.Data)
        {
            var runner = new ParallelRun<TKernel>(kernel, draws, source, destination, target, count, chunks, cancellationToken);
            ChainRunner.Run(runner.Chunks, maxDegreeOfParallelism, cancellationToken, runner.RunChunk);
        }
    }

    private static void RunRange<TKernel>(ReadOnlyTensorSpan<double> draws, TensorSpan<double> destination, ref TKernel kernel,
        long first, long end, CancellationToken cancellationToken)
        where TKernel : IKernel
    {
        long n = draws.Lengths[1];
        bool hasInput = draws.Lengths[0] > 0, hasOutput = destination.Lengths[0] > 0;
        for (long p = first; p < end; p++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int c = (int)(p / n), t = (int)(p % n);
            kernel.Invoke(hasInput ? draws.GetVector(t, c) : default, hasOutput ? destination.GetVector(t, c) : default, t, c);
        }
    }

    private interface IKernel
    {
        void Begin();

        void Invoke(ReadOnlyVectorSpan<double> draw, VectorSpan<double> destination, int index, int chain);
    }

    private struct DeterministicKernel<TMapping>(TMapping mapping) : IKernel
        where TMapping : IDrawMapping
    {
        private TMapping mapping = mapping;

        public readonly void Begin()
        {
        }

        public void Invoke(ReadOnlyVectorSpan<double> draw, VectorSpan<double> destination, int index, int chain) =>
            mapping.Map(draw, destination);
    }

    private struct RandomKernel<TMapping>(TMapping mapping, ulong seed) : IKernel
        where TMapping : IRandomDrawMapping
    {
        private TMapping mapping = mapping;
        private Philox4x32Random? random;

        public void Begin() => random = new Philox4x32Random(seed);

        public void Invoke(ReadOnlyVectorSpan<double> draw, VectorSpan<double> destination, int index, int chain)
        {
            random!.RestoreState(RandomStreams.Mapping(seed, chain, index));
            mapping.Map(draw, random, destination);
        }
    }

    private readonly struct DelegateMapping(Action<ReadOnlyVectorSpan<double>, VectorSpan<double>> mapping) : IDrawMapping
    {
        public void Map(ReadOnlyVectorSpan<double> draw, VectorSpan<double> destination) => mapping(draw, destination);
    }

    private readonly struct DelegateRandomMapping(Action<ReadOnlyVectorSpan<double>, IRandomSource, VectorSpan<double>> mapping) : IRandomDrawMapping
    {
        public void Map(ReadOnlyVectorSpan<double> draw, IRandomSource random, VectorSpan<double> destination) => mapping(draw, random, destination);
    }

    // 作業スレッドへ渡すため、固定した標本と出力先をポインターと形状で保持し、チャンクごとにビューを作り直す
    private sealed unsafe class ParallelRun<TKernel> where TKernel : IKernel
    {
        private readonly TKernel kernel;
        private readonly double* source;
        private readonly double* target;
        private readonly nint[] sourceLengths;
        private readonly nint[] sourceStrides;
        private readonly nint[] targetLengths;
        private readonly nint[] targetStrides;
        private readonly long count;
        private readonly CancellationToken cancellationToken;

        public ParallelRun(TKernel kernel, ReadOnlyTensorSpan<double> draws, double* source, TensorSpan<double> destination, double* target,
            long count, int chunks, CancellationToken cancellationToken)
        {
            this.kernel = kernel;
            this.source = source;
            this.target = target;
            sourceLengths = draws.Lengths.ToArray();
            sourceStrides = draws.Strides.ToArray();
            targetLengths = destination.Lengths.ToArray();
            targetStrides = destination.Strides.ToArray();
            this.count = count;
            Chunks = chunks;
            this.cancellationToken = cancellationToken;
        }

        public int Chunks { get; }

        public void RunChunk(int index)
        {
            var draws = ReadOnlyTensorSpan<double>.Create(in *source, sourceLengths, sourceStrides);
            var destination = TensorSpan<double>.Create(ref *target, targetLengths, targetStrides);
            long size = count / Chunks, extra = count % Chunks;
            long first = index * size + Math.Min(index, extra);
            TKernel local = kernel;
            local.Begin();
            RunRange(draws, destination, ref local, first, first + size + (index < extra ? 1 : 0), cancellationToken);
        }
    }
}
