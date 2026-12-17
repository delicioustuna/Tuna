using System.Numerics;
using Tuna.LinearAlgebra;

namespace Tuna.Differentiation;

internal enum MatrixLine : byte
{
    Row,
    Column,
    Diagonal,
}

public static partial class XMathExtensions
{
    internal static VectorNode<T> CopyLine<T>(MatrixNode<T> x, MatrixLine line, int index, int length)
        where T : unmanaged, IFloatingPointIeee754<T>
        => VectorNode<T>.Record(new LineCopy<T>(line, index), [x], length);

    private readonly struct LineCopy<T>(MatrixLine line, int index) : IDifferentiableOperation<T>
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        public void Forward(DifferentiableOperationContext<T> context, MatrixSpan<T> destination)
            => Select(context[0]).CopyTo(destination.Column(0));

        public void PullBack(DifferentiableOperationContext<T> context, ReadOnlyMatrixSpan<T> output, ReadOnlyMatrixSpan<T> outputGradient)
        {
            var target = Select(context.GetGradient(0));
            XMath.Add(target.AsReadOnly(), outputGradient.Column(0), target);
        }

        private ReadOnlyVectorSpan<T> Select(ReadOnlyMatrixSpan<T> x) => line switch
        {
            MatrixLine.Row => x.Row(index),
            MatrixLine.Column => x.Column(index),
            _ => x.Diagonal(),
        };

        private VectorSpan<T> Select(MatrixSpan<T> x) => line switch
        {
            MatrixLine.Row => x.Row(index),
            MatrixLine.Column => x.Column(index),
            _ => x.Diagonal(),
        };
    }
}
