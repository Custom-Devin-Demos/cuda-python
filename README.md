# cuda-python

CUDA Python provides Python bindings for NVIDIA's CUDA platform, enabling GPU-accelerated computing through three main packages: `cuda.core`, `cuda.bindings`, and `cuda.pathfinder`.

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Compatibility](#compatibility)
- [Documentation](#documentation)
- [Related Projects](#related-projects)
- [Contributing](#contributing)
- [License](#license)

## Overview

CUDA Python is a metapackage that aggregates independently versioned subpackages for accessing NVIDIA's CUDA platform from Python. The project enables end-to-end GPU development entirely in Python, from high-level Pythonic interfaces to low-level C API bindings.

### cuda.core

The `cuda.core` package provides idiomatic, Pythonic access to CUDA Runtime and other core functionalities. It is designed to offer developer productivity by enabling end-to-end CUDA development quickly and entirely in Python, flatten the learning curve for CUDA developers, and ease the burden of maintaining and catching up with the latest CUDA features.

Key capabilities include JIT compilation and Link-Time Optimization (LTO), memory management with device memory pools and virtual memory, kernel execution with streams and events, and zero-copy data exchange with PyTorch, CuPy, and NumPy via DLPack.

### cuda.bindings

The `cuda.bindings` package is a standard set of low-level interfaces providing full coverage of and access to the CUDA host APIs from Python. The available interfaces include CUDA Driver, CUDA Runtime, NVRTC, nvJitLink, NVVM, and cuFile.

### cuda.pathfinder

The `cuda.pathfinder` package provides cross-platform utilities for locating CUDA libraries and headers installed in the user's Python environment. It searches site-packages, Conda environments, CUDA Toolkit installations, and system paths to find the required components.

## Installation

### Installing the Metapackage

Install the full CUDA Python metapackage with pip:

```bash
pip install cuda-python
```

### Installing Individual Packages

Each subpackage can be installed independently:

```bash
# Install cuda.core with CUDA 12.x support
pip install cuda-core[cu12]

# Install cuda.core with CUDA 13.x support
pip install cuda-core[cu13]

# Install cuda.bindings
pip install cuda-bindings

# Install cuda.pathfinder
pip install cuda-pathfinder
```

### Verifying Installation

After installation, verify that the packages are working:

```python
import cuda.core
import cuda.bindings
import cuda.pathfinder

print("CUDA Python installed successfully")
```

## Project Structure

```
cuda-python/
├── cuda_core/           # High-level Pythonic CUDA API
│   ├── cuda/core/       # Main package implementation
│   ├── examples/        # Usage examples (PyTorch integration, JIT LTO, etc.)
│   ├── tests/           # Test suite
│   └── docs/            # Package documentation
│
├── cuda_bindings/       # Low-level Cython bindings
│   ├── cuda/bindings/   # Bindings for Driver, Runtime, NVRTC, etc.
│   ├── examples/        # CUDA samples rewritten in Python
│   ├── tests/           # Test suite including Cython tests
│   └── docs/            # Package documentation
│
├── cuda_pathfinder/     # Component discovery utilities
│   ├── cuda/pathfinder/ # Library and header locator
│   ├── tests/           # Test suite
│   └── docs/            # Package documentation
│
├── cuda_python/         # Metapackage
│   └── docs/            # Combined documentation
│
├── CONTRIBUTING.md      # Contribution guidelines
├── LICENSE.md           # License information
└── README.md            # This file
```

## Compatibility

### Python Versions

CUDA Python supports Python 3.10, 3.11, 3.12, 3.13, and 3.14.

### CUDA Versions

The packages support CUDA 12.x and CUDA 13.x. When installing `cuda.core`, specify the CUDA version using the optional dependency:

```bash
# For CUDA 12.x
pip install cuda-core[cu12]

# For CUDA 13.x
pip install cuda-core[cu13]
```

### Platforms

CUDA Python is supported on Linux (x86_64 and aarch64) and Windows (x86_64).

## Documentation

Detailed documentation for each package is available online:

- [cuda.core Documentation](https://nvidia.github.io/cuda-python/cuda-core/latest)
- [cuda.bindings Documentation](https://nvidia.github.io/cuda-python/cuda-bindings/latest)
- [cuda.pathfinder Documentation](https://nvidia.github.io/cuda-python/cuda-pathfinder/latest)
- [CUDA Python Home](https://nvidia.github.io/cuda-python/)

## Related Projects

CUDA Python is part of a broader ecosystem of Python tools for GPU computing:

- [cuda.cccl.cooperative](https://nvidia.github.io/cccl/python/cooperative): CCCL's reusable block-wide and warp-wide device primitives for Numba CUDA kernels
- [cuda.cccl.parallel](https://nvidia.github.io/cccl/python/parallel): CCCL's parallel algorithms (sort, scan, reduce, transform) callable from the host
- [numba.cuda](https://nvidia.github.io/numba-cuda/): Numba's target for CUDA GPU programming
- [nvmath-python](https://docs.nvidia.com/cuda/nvmath-python/latest): Pythonic access to NVIDIA CPU and GPU Math Libraries

## Contributing

Contributions are welcome. Please refer to the [CONTRIBUTING.md](CONTRIBUTING.md) file for guidelines on how to contribute to CUDA Python. Each component has its own contribution guide:

- [cuda.core Contribution Guide](https://nvidia.github.io/cuda-python/cuda-core/latest/contribute.html)
- [cuda.bindings Contribution Guide](https://nvidia.github.io/cuda-python/cuda-bindings/latest/contribute.html)
- [cuda.pathfinder Contribution Guide](https://nvidia.github.io/cuda-python/cuda-pathfinder/latest/contribute.html)

To run pre-commit checks locally:

```bash
pip install pre-commit
pre-commit run --all-files
```

## License

This repository contains components with different licenses:

- `cuda.core` and `cuda.pathfinder`: [Apache 2.0](cuda_core/LICENSE)
- `cuda.bindings` and `cuda-python` metapackage: [NVIDIA Software License](cuda_bindings/LICENSE)

See [LICENSE.md](LICENSE.md) for details.

---

*Originally written and maintained by contributors and [Devin](https://app.devin.ai), with updates from the core team.*
