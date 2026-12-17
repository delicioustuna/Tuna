using Tuna.Differentiation;
using Tuna.LinearAlgebra;

namespace Tuna.Tests.Differentiation;

/// <summary>
/// <see cref="ParameterSet{T}"/> の値・勾配とフラットなベクトルの一括コピー。並びは集合内の順で、各パラメーターの中は列優先。
/// 長さが総要素数と異なると <see cref="ArgumentException"/>。
/// </summary>
public class ParameterSetCopyTests
{
    [Fact]
    public void CopiesUseSetOrderAndColumnMajorOrderWithinEachParameter()
    {
        var vector = Parameter<float>.Vector(3);
        var matrix = Parameter<float>.Matrix(2, 2);
        var empty = Parameter<float>.Vector(0);
        var tensor = Parameter<float>.Tensor(1, 2, 2);
        var set = new ParameterSet<float>(matrix, empty, vector, tensor);
        float[] values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        Assert.Equal(11, set.Length);

        set.CopyValuesFrom(values);
        Assert.Equal([1f, 2, 3, 4], matrix.Value.ToArray());
        Assert.Equal([5f, 6, 7], vector.Value.ToArray());
        Assert.Equal([8f, 9, 10, 11], tensor.Value.ToArray());
        Assert.Equal(2f, matrix.AsMatrixSpan()[1, 0]);
        Assert.Equal(10f, tensor.AsTensorSpan()[0, 0, 1]);

        var copy = new float[11];
        set.CopyValuesTo(copy);
        Assert.Equal(values, copy);

        // 勾配も同じ並びで、値とは独立に読み書きする。
        float[] gradients = [-1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11];
        set.CopyGradientsFrom(gradients);
        Assert.Equal([-1f, -2, -3, -4], matrix.Gradient.ToArray());
        Assert.Equal([-5f, -6, -7], vector.Gradient.ToArray());
        Assert.Equal([-8f, -9, -10, -11], tensor.Gradient.ToArray());
        set.CopyGradientsTo(copy);
        Assert.Equal(gradients, copy);
        Assert.Equal([5f, 6, 7], vector.Value.ToArray());
    }

    [Fact]
    public void StridedVectorsAreCopiedElementByElement()
    {
        var first = Parameter<double>.Matrix(2, 3);
        var second = Parameter<double>.Vector(2);
        var set = new ParameterSet<double>(first, second);
        var storage = new Matrix<double>(3, 8);
        for (int i = 0; i < 8; i++)
        {
            storage[1, i] = i + 0.5;
        }

        // 行は列優先の行列の中で 3 要素おきに並ぶ。
        set.CopyValuesFrom(storage.AsMatrixSpan().Row(1));
        Assert.Equal([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], first.Value.ToArray());
        Assert.Equal([6.5, 7.5], second.Value.ToArray());
        set.CopyGradientsFrom(storage.AsMatrixSpan().Row(1));
        set.CopyValuesTo(storage.AsMatrixSpan().Row(2));
        set.CopyGradientsTo(storage.AsMatrixSpan().Row(0));
        for (int i = 0; i < 8; i++)
        {
            Assert.Equal(i + 0.5, storage[0, i]);
            Assert.Equal(i + 0.5, storage[2, i]);
        }
    }

    [Fact]
    public void LengthMismatchesThrowWithoutCopying()
    {
        var parameter = Parameter<double>.Vector(3);
        parameter.Value.Fill(1);
        var set = new ParameterSet<double>(parameter, Parameter<double>.Matrix(1, 2));
        var shorter = new double[4];
        var longer = new double[6];
        Assert.Equal("destination", Assert.Throws<ArgumentException>(() => set.CopyValuesTo(shorter)).ParamName);
        Assert.Equal("destination", Assert.Throws<ArgumentException>(() => set.CopyGradientsTo(longer)).ParamName);
        Assert.Equal("source", Assert.Throws<ArgumentException>(() => set.CopyValuesFrom(shorter)).ParamName);
        Assert.Equal("source", Assert.Throws<ArgumentException>(() => set.CopyGradientsFrom(longer)).ParamName);
        Assert.Equal([1.0, 1, 1], parameter.Value.ToArray());
        Assert.Equal(new double[4], shorter);

        // 空の集合は長さ 0 のベクトルと往復する。
        var none = new ParameterSet<double>();
        none.CopyValuesTo(Span<double>.Empty);
        none.CopyGradientsFrom(ReadOnlySpan<double>.Empty);
        Assert.Throws<ArgumentException>(() => none.CopyValuesFrom(new double[1]));
    }

    [Fact]
    public void ExactAliasesAreAllowed()
    {
        // 1 個のパラメーターの集合では、パラメーター自身の値・勾配をそのまま渡せる。
        var parameter = Parameter<double>.Vector(4);
        double[] values = [1.0, -2, 3, -4];
        values.CopyTo(parameter.Value);
        var set = new ParameterSet<double>(parameter);
        set.CopyValuesFrom(parameter.Value);
        set.CopyValuesTo(parameter.Value);
        set.CopyGradientsFrom(parameter.Value);
        Assert.Equal(values, parameter.Value.ToArray());
        Assert.Equal(values, parameter.Gradient.ToArray());
    }
}
