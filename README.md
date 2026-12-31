# Tuna

[![NuGet](https://img.shields.io/nuget/v/Tuna)](https://www.nuget.org/packages/Tuna)
[![Releases](https://img.shields.io/github/release/delicioustuna/Tuna)](https://github.com/delicioustuna/Tuna/releases)

[日本語 (Japanese)](README_ja.md)

**T**iny **U**tilities for **N**umerical **A**nalysis — A pure C#, SIMD-accelerated numerical computing library for .NET 10.

Tuna provides fast linear algebra, special functions, and deterministic random/quasi-random generators with zero native dependencies, together with probability distributions, signal processing, numerical integration, optimization, and reverse-mode automatic differentiation—all in a single package.

## Key Features

- **Pure C# & Zero Native Dependencies**: Runs anywhere .NET 10 runs, with SIMD-accelerated kernels and no native BLAS/LAPACK binaries to deploy.
- **Zero-Copy Views (`readonly ref struct`)**: Transpose (`A.T`), slice (`A[1..3, ..]`), row/column/diagonal views, and explicit zero-copy broadcasting (`v.Broadcast(cols)`) without allocating.
- **Allocation-Aware API**: Elementwise and linear algebra operations in `XMath` provide allocating, `destination`-based, and `XMath.InPlace` overloads—plus reusable decomposition buffers (`Recompute`).
- **Single Package, Organized by Namespace**: One `Tuna` package covers every feature. Each domain has its own namespace (`Tuna.Statistics.Distributions`, `Tuna.SignalProcessing`, `Tuna.Differentiation`, ...), so IntelliSense only shows types from the namespaces you import.

## Installation

This library is distributed via [NuGet](https://www.nuget.org/packages/Tuna) (requires .NET 10).

```bash
dotnet add package Tuna
```

## Namespaces

| Namespace | Description |
| --- | --- |
| `Tuna` | `XMath` (elementwise operations, reductions, special functions via `XMath.Special`, mathematical constants via `XMath.Constants`), plus operator interfaces and Source Generator attributes for custom operations |
| `Tuna.LinearAlgebra` | `Vector<T>`, `Matrix<T>`, `Tensor<T>` and their zero-copy views, BLAS, and decompositions (LU / Cholesky / QR / Eigen / SVD) |
| `Tuna.RandomSource` / `Tuna.QuasiRandom` | Deterministic PRNGs (PCG64 DXSM, Philox) with parallel streams, and Sobol' sequences |
| `Tuna.Statistics.Distributions` | Continuous, discrete, and multivariate probability distributions (PDF / CDF / quantiles / sampling), including automatic differentiation of log densities |
| `Tuna.SignalProcessing` | 1D/2D FFT, real FFT, DCT/DST, convolution, correlation, and discrete/continuous wavelets |
| `Tuna.Integration` | 1D adaptive quadrature, multidimensional cubature, and quasi-Monte Carlo integration |
| `Tuna.Optimization` | L-BFGS / L-BFGS-B (`.Gradient`), SGD / Adam / AdamW and learning rate schedules (`.Stochastic`), and proximal methods FISTA / ADMM / GIST (`.Proximal`) |
| `Tuna.Differentiation` | Tape-based reverse-mode automatic differentiation for scalars, vectors, matrices, tensors, and decompositions |

## Quick Start

### Linear Algebra & Zero-Copy Views

```csharp
using Tuna;
using Tuna.LinearAlgebra;

var A = Matrix<double>.FromRowMajor(3, 3,
[
    4, 1, 0,
    1, 3, 1,
    0, 1, 2,
]);
var b = new Vector<double>([1.0, 2.0, 3.0]);

// Solve A * x = b
Vector<double> x = XMath.Solve(A, b);

// Cholesky decomposition
var chol = A.Cholesky();
double logDet = chol.LogDeterminant;

// Zero-copy transpose, slicing, and broadcasting
Matrix<double> C = A.T * A[0..3, 0..2];
Vector<double> rowMeans = XMath.RowMeans(A);
XMath.Subtract(A, rowMeans.Broadcast(A.Columns), A); // subtract each row mean from every column (row means become ~0)
```

### Allocation Control (`XMath`)

Most `XMath` operations provide three consistent forms:

```csharp
var v = new Vector<double>([0.0, 1.0, 2.0]);
var buffer = new Vector<double>(v.Length);

Vector<double> y = XMath.Exp(v);     // 1. Allocate a new container
XMath.Exp(v, buffer);                // 2. Write into an existing destination buffer
XMath.InPlace.Exp(v);                // 3. Mutate in-place
```

### Special Functions & Deterministic RNG

```csharp
using Tuna;
using Tuna.RandomSource;

double logGamma = XMath.Special.LogGamma(200.0);
double tail = XMath.Special.Erfc(6.0);

var rng = new Pcg64DxsmRandom(seed: 42);
double u = rng.NextDouble();
```

### Reverse-Mode Automatic Differentiation

```csharp
using Tuna;
using Tuna.Differentiation;

var tape = new Tape();
var x = tape.Leaf(2.0);
var y = XMath.Sin(x) + x * x;
tape.Backward(y);
double dydx = tape.GetGradient(x); // cos(2) + 4
```

## Design Highlights

- **Column-Major Layout**: `Matrix<T>` stores elements in column-major order. Datasets follow the convention of **1 column = 1 sample** (`dimensions × samples`).
- **No Implicit Broadcasting**: Shapes must match explicitly; use `v.Broadcast(cols)` / `v.BroadcastRows(rows)` to create zero-copy broadcast views.
- **Strict Aliasing Rules**: Elementwise operations allow exact-match in-place updates (partial overlap throws `ArgumentException`). Matrix products, transposes, and reductions forbid input/output overlap.

## Requirements

- .NET 10 (`net10.0`) or later and C# 14 or later (default language version of the .NET 10 SDK)
- Compatible with trimming and NativeAOT publishing

## Documentation

Detailed guides, design notes, and generated API references are available in [`documents/`](documents/README.md) (Japanese):

- [Getting Started (Containers & Views)](documents/getting-started.md)
- [`XMath` Guide](documents/xmath.md)
- [Linear Algebra & Matrix Decompositions](documents/linear-algebra.md)
- [Special Functions (`XMath.Special`)](documents/special-functions.md)
- [Random & Quasi-Random Generators](documents/random.md)
- [Feature Areas Overview (Statistics, Signal Processing, Optimization, Integration, Autodiff)](documents/feature-areas.md)
- [Automatic Differentiation of Probability Distributions](documents/distribution-differentiation.md)
- [Performance & Memory Optimization](documents/appendix/performance-and-memory.md)
- [Design Notes](documents/design/README.md)
- [API Reference](documents/api/README.md)

## License

This library is licensed under the [MIT License](LICENSE.txt).
