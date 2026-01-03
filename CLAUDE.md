# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

QKMeans is a Python/C++ library implementing fast k-means++ seeding under the manifold hypothesis. The algorithm achieves O(nD) + O(D(k log k)^(1+δ)) runtime compared to O(nkD) for standard k-means++.

Paper: "Faster k-means Seeding Under The Manifold Hypothesis" (Shah, Agrawal, Jaiswal - ICML 2026)

## Build Commands

```bash
# Install from source (editable) - run from qkmeans/ subdirectory
cd qkmeans
pip install -e .

# Install with dev dependencies
pip install -e ".[dev]"

# Install with optional ANNS backends
CMAKE_ARGS="-DQKMEANS_USE_FAISS=ON" pip install -e .
CMAKE_ARGS="-DQKMEANS_USE_HNSWLIB=ON -DHNSWLIB_INCLUDE_DIR=./external/hnswlib" pip install -e .

# Install with OpenMP + AVX2 optimizations
CMAKE_ARGS="-DQKMEANS_USE_OPENMP=ON -DQKMEANS_USE_AVX2=ON" pip install -e .

# macOS with Homebrew libomp (required for OpenMP on macOS)
export LDFLAGS="-L/opt/homebrew/opt/libomp/lib"
export CPPFLAGS="-I/opt/homebrew/opt/libomp/include"
CMAKE_ARGS="-DQKMEANS_USE_OPENMP=ON" pip install -e .
```

## Testing

```bash
# Run all tests (from qkmeans/ directory)
pytest tests/python/ -v

# Run a single test
pytest tests/python/test_qkmeans.py::TestQKMeansSeeding::test_basic_fit -v

# Run benchmarks
python benchmarks/benchmark_seeding.py
```

## Architecture

### Python Layer (`qkmeans/qkmeans/`)
- `__init__.py` - Public API exports: `QKMeansSeeding`, `ANNSType`, `QKMeansConfig`, `QKMeansResult`
- `_qkmeans.py` - scikit-learn compatible `QKMeansSeeding` class wrapping C++ backend via `_qkmeans_cpp`

### C++ Core (`qkmeans/src/`, `qkmeans/include/qkmeans/`)
- `core.hpp/cpp` - Main `QKMeans` class implementing Algorithm 2 (rejection sampling seeding)
- `sampling.hpp/cpp` - `ProposalSampler` for alias method D² proposal distribution
- `distance.hpp/cpp` - SIMD-optimized (AVX2) distance computations
- `bindings.cpp` - pybind11 bindings exposing `qkmeans_seed()`, config structs, and utilities

### ANNS Backends (`qkmeans/include/qkmeans/anns/`, `qkmeans/src/anns/`)
All backends implement `ANNSBase` interface (insert, query, batch_query):
- `lsh.hpp/cpp` - Custom LSH (always available, default)
- `brute_force.cpp` - Exact NN (for debugging/small k)
- `hnsw_backend.hpp/cpp` - hnswlib wrapper (optional, requires `-DQKMEANS_USE_HNSWLIB=ON`)
- `faiss_backend.hpp/cpp` - FAISS wrapper (optional, requires `-DQKMEANS_USE_FAISS=ON`)

### Algorithm Flow
1. **Preprocess** (O(nD)): Center data, compute squared norms
2. **Sample first center**: Uniformly at random
3. **For k-1 remaining centers** (rejection sampling loop):
   - Sample from proposal distribution κ(x|C) using alias method
   - Accept with probability r = cost(x,C) / (2·proposal_weight)
   - If rejected too many times, fall back to uniform sampling
   - Insert accepted point into ANNS structure

## CMake Build Options

| Option | Default | Description |
|--------|---------|-------------|
| `QKMEANS_USE_OPENMP` | OFF | OpenMP parallelization |
| `QKMEANS_USE_AVX2` | OFF | AVX2 SIMD optimizations |
| `QKMEANS_USE_FAISS` | OFF | FAISS backend support |
| `QKMEANS_USE_HNSWLIB` | OFF | hnswlib backend support |

Defaults are OFF for portable wheel builds. Enable for optimized local builds.

## Key Types

```python
# Main estimator - scikit-learn compatible
QKMeansSeeding(n_clusters=8, anns='lsh', anns_params=None, max_rejections=None, random_state=None, n_jobs=None)

# ANNS backends: 'lsh' (default), 'faiss', 'hnsw', 'brute_force'
```

After `fit()`, access `cluster_centers_`, `center_indices_`, `seeding_time_`, `n_rejections_`, `n_fallbacks_`.

## Project Structure

The main library code is in the `qkmeans/` subdirectory which has its own build system. The repository root contains datasets (e.g., `mnist_clip.npy`) for experiments.
