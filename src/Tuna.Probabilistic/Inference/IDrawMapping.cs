using Tuna.LinearAlgebra;
using Tuna.RandomSource;

namespace Tuna.Probabilistic.Inference;

/// <summary>
/// Represents a deterministic function that maps one draw to an output vector, applied to every draw by <see cref="DrawMapping"/>.
/// <para>1 つの標本を出力ベクトルへ写像する決定論的な関数を表します。<see cref="DrawMapping"/> がすべての標本に適用します。</para>
/// </summary>
/// <remarks>
/// <para>
/// The output must depend only on the draw, not on the order of calls or on state shared between calls; otherwise the result depends on the degree of parallelism.
/// When mapping in parallel, implementations must support concurrent calls from multiple threads. Implementing this interface on a struct lets the JIT inline the call.
/// </para>
/// <para>
/// 出力は標本のみに依存させ、呼び出し順や呼び出し間で共有する状態に依存しないようにしてください。そうでない場合、並列度によって結果が変わります。
/// 並列実行する場合は、複数スレッドからの同時呼び出しに対応している必要があります。構造体で実装すると、JIT が呼び出しをインライン展開できます。
/// </para>
/// </remarks>
public interface IDrawMapping
{
    /// <summary>
    /// Computes the output for one draw.
    /// <para>1 つの標本に対する出力を計算します。</para>
    /// </summary>
    /// <param name="draw">The draw, which is one column of the draws tensor. Valid only for the duration of the call. / 標本（標本テンソルの 1 列）。呼び出し中のみ有効なビューです。</param>
    /// <param name="destination">The destination of the output, whose length is the output dimension. Valid only for the duration of the call. / 出力の書き込み先（長さは出力次元）。呼び出し中のみ有効なビューです。</param>
    void Map(ReadOnlyVectorSpan<double> draw, VectorSpan<double> destination);
}

/// <summary>
/// Represents a function that maps one draw to an output vector using random numbers, such as a posterior predictive simulation, applied to every draw by <see cref="DrawMapping"/>.
/// <para>事後予測シミュレーションなど、乱数を用いて 1 つの標本を出力ベクトルへ写像する関数を表します。<see cref="DrawMapping"/> がすべての標本に適用します。</para>
/// </summary>
/// <remarks>
/// <para>
/// <see cref="DrawMapping"/> passes each draw a random source whose stream is determined only by the seed and the positions of the chain and the draw within the draws passed to it.
/// As long as the output depends only on the draw and the numbers taken from that random source, the result is bitwise identical regardless of the degree of parallelism.
/// When mapping in parallel, implementations must support concurrent calls from multiple threads.
/// </para>
/// <para>
/// <see cref="DrawMapping"/> は、シードと渡された標本ビュー内でのチェーンおよび反復の位置のみで決まる乱数ストリームを標本ごとに渡します。
/// 出力が標本とこの乱数源から取得した値のみに依存する限り、並列度によらず結果はビット単位で一致します。
/// 並列実行する場合は、複数スレッドからの同時呼び出しに対応している必要があります。
/// </para>
/// </remarks>
public interface IRandomDrawMapping
{
    /// <summary>
    /// Computes the output for one draw using the specified random source.
    /// <para>指定した乱数源を用いて、1 つの標本に対する出力を計算します。</para>
    /// </summary>
    /// <param name="draw">The draw, which is one column of the draws tensor. Valid only for the duration of the call. / 標本（標本テンソルの 1 列）。呼び出し中のみ有効なビューです。</param>
    /// <param name="random">The random source dedicated to this draw. Do not use it after the call returns. / この標本専用の乱数源。呼び出しから戻った後は使用しないでください。</param>
    /// <param name="destination">The destination of the output, whose length is the output dimension. Valid only for the duration of the call. / 出力の書き込み先（長さは出力次元）。呼び出し中のみ有効なビューです。</param>
    void Map(ReadOnlyVectorSpan<double> draw, IRandomSource random, VectorSpan<double> destination);
}
