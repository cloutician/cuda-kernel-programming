# Chapter 2 · Heterogeneous data-parallel computing

[Repository home](../) · [Examples](Examples/) · [Experiments](Experiments/) · [Benchmark data](Experiments/benchmarks.csv)

## From a loop to a grid

In the sequential implementation, a loop counter selects the next output element. In the CUDA kernel, each thread computes its own index using `blockIdx.x * blockDim.x + threadIdx.x`. Both versions perform the same addition, `C[i] = A[i] + B[i]`.

| Program | What to look for |
| --- | --- |
| [Array_work.cpp](Examples/Array_work.cpp) | Enter two vectors of five values and check each sum on the CPU. |
| [Device_properties.cu](Examples/Device_properties.cu) | Query the GPU's SM count, warp size, block limits and memory. |
| [Vector_addition.cu](Examples/Vector_addition.cu) | Follow allocation, two input copies, a kernel launch and one result copy. |
| [Vector_addition_CPU_measured.cpp](Experiments/Vector_addition_CPU_measured.cpp) | Time a single-threaded loop and verify every result against its inputs. |
| [Vector_addition_measured.cu](Experiments/Vector_addition_measured.cu) | Time repeated kernel launches with CUDA events and print the first ten results. |

### Why the bounds check matters

The benchmark uses 256 threads per block. For 1,000,000 elements, 3,906 full blocks cover 999,936 positions. The remaining 64 elements need one more block.

| Quantity | Value |
| --- | ---: |
| Blocks launched | 3,907 |
| Threads launched | 1,000,192 |
| Threads that write a result | 1,000,000 |
| Threads that skip the write | 192 |

In block 3,906, local threads 0 through 63 write the last 64 sums. Threads 64 through 255 compute indices outside the array and skip the assignment.

## Benchmark results

Each run includes one warm-up followed by 100 timed repetitions on the same buffers. Times are averages per vector addition.

| Run | Elements | CPU loop (ms) | CUDA kernel (ms) | CPU time / kernel time |
| --- | ---: | ---: | ---: | ---: |
| Initial | 1,000,000 | 0.538596 | 0.0219853 | 24.50× |
| Repeat | 1,000,000 | 0.631218 | 0.0222003 | 28.43× |

- **CPU.** A `std::chrono::steady_clock` interval surrounds the loop of 100 calls. The inputs repeat 1–5 and 6–10. Verification runs after the timer stops.
- **GPU.** CUDA events bracket the 100 launches. The inputs are all 1.0 and 2.0. The program waits for the stop event before reading the elapsed time. The ten displayed sums should all equal 3.0.
- **Scope.** Both tests process the same number of floats with different input values. The ratio compares the CPU loop with the GPU kernel while the data is already on the device. It excludes allocation, host-device transfers and output. Reusing the same arrays can also affect cache behaviour.

To measure the time for a single operation starting and ending in CPU memory, time both uploads, the kernel and the completed download together with a host clock.

## Build and run on Windows

Use an **x64 Native Tools Command Prompt for VS 2022** from the repository root. These commands use CUDA Toolkit 13.0 and MinGW-w64 G++. For an ordinary Command Prompt in VS Code, initialise the MSVC environment once per terminal session with the following command for Visual Studio 2022 Community.

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
```

Build all five programs. The CUDA target is compute capability 8.9.

```bat
set "CH=02-Heterogeneous-Data-Parallel-Computing"
if not exist build mkdir build
g++ -O2 -std=c++17 %CH%\Examples\Array_work.cpp -o build\array_work.exe
nvcc -O2 -arch=sm_89 %CH%\Examples\Device_properties.cu -o build\device_properties.exe
nvcc -O2 -arch=sm_89 %CH%\Examples\Vector_addition.cu -o build\vector_addition.exe
g++ -O2 -std=c++17 %CH%\Experiments\Vector_addition_CPU_measured.cpp -o build\cpu_measured.exe
nvcc -O2 -arch=sm_89 %CH%\Experiments\Vector_addition_measured.cu -o build\gpu_measured.exe
```

The first command supplies the same inputs that the small CUDA example uses.

```bat
echo 1 2 3 4 5 6 7 8 9 10 | build\array_work.exe
build\vector_addition.exe
build\device_properties.exe
build\cpu_measured.exe
build\gpu_measured.exe
```

Both five-element examples produce `7, 9, 11, 13, 15`. The CPU benchmark prints a verification message. The GPU benchmark prints a sample of ten outputs, so that check alone cannot verify the entire array.

Run the memory check separately. Instrumentation adds overhead to the kernel timing.

```bat
compute-sanitizer --tool memcheck --leak-check full build\gpu_measured.exe
```

## Two details worth checking

- **Counting blocks.** In `(N + threadsPerBlock - 1) / threadsPerBlock`, the addition before integer division accounts for a partial block. Multiply the resulting block count by the block size to find the number of threads launched.
- **Recording time.** Creating an event gives it a handle. Recording the event marks a point in the stream. Both start and stop must be recorded before `cudaEventElapsedTime` can measure the interval.

[Back to the chapter list](../#progress)
