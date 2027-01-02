# CUDA Kernel Programming

CUDA C++ examples and benchmarks organised by chapter of *Programming Massively Parallel Processors: A Hands-on Approach* (5th edition), by Wen-mei W. Hwu, David B. Kirk and Izzat El Hajj.

## Progress

| Chapter | Topic | Status |
| --- | --- | --- |
| 01 | Introduction | Reading complete |
| 02 | [Heterogeneous data-parallel computing](02-Heterogeneous-Data-Parallel-Computing/) | Examples and benchmarks complete |
| 03 | [Multidimensional grids and data](03-Multidimensional-Grids-and-Data/) | In progress · RGB to grayscale |

## Start with vector addition

The [CPU example](02-Heterogeneous-Data-Parallel-Computing/Examples/Array_work.cpp) adds five pairs of numbers in a loop. The [CUDA version](02-Heterogeneous-Data-Parallel-Computing/Examples/Vector_addition.cu) gives each thread one pair and guards the array access with `i < n`.

Run the CUDA example from the repository root in an **x64 Native Tools Command Prompt for VS 2022** with the CUDA Toolkit on your path. The command targets the RTX 4050 Laptop GPU used here. Change `sm_89` to match your GPU if needed.

```bat
if not exist build mkdir build
nvcc -O2 -arch=sm_89 02-Heterogeneous-Data-Parallel-Computing\Examples\Vector_addition.cu -o build\vector_addition.exe
build\vector_addition.exe
```

The five sums should be **7, 9, 11, 13 and 15**.

## Measuring performance

How long does it take to add a million pairs of floats when both input arrays are already on the GPU? In the first run, the CUDA kernel averaged **0.0219853 ms** and the single-threaded CPU loop averaged **0.538596 ms**. The GPU timing excludes allocation and data transfers.

[Chapter 2](02-Heterogeneous-Data-Parallel-Computing/#benchmark-results) documents the timing boundaries, input differences and a repeat run. The [measurements](02-Heterogeneous-Data-Parallel-Computing/Experiments/benchmarks.csv) are also available as CSV.

## Test system

| Component | Configuration |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB, compute capability 8.9 |
| CPU | Intel Core Ultra 7 155H |
| CUDA | CUDA Toolkit 13.0, NVCC and Visual Studio 2022 MSVC |
| CPU examples | MinGW-w64 G++ 15.1, C++17 |
| Platform | Windows, VS Code |
