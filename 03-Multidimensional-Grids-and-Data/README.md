# Chapter 3 · Multidimensional grids and data

The [grayscale kernel](Experiments/Color_to_grayscale.cu) maps a 16 × 16 block of threads to a tile of pixels. Each thread computes its pixel index as `row * width + col`, reads three consecutive RGB bytes and writes one grayscale byte. This experiment follows Figure 3.4 in PMPP.

## Run on Windows

From the repository root, open an x64 Native Tools Command Prompt for VS 2022. Put a copy of your own PNG in `Experiments` named `Screenshot 2026-10-24 162853.png`. Both programs look for that filename in the working directory. The original image stays local. The [stb](https://github.com/nothings/stb) headers are included with their licences.

```bat
cd 03-Multidimensional-Grids-and-Data\Experiments
nvcc -O2 -arch=sm_89 Color_to_grayscale.cu -o gray.exe
gray.exe
nvcc -O2 -Xcompiler=/O2 -arch=sm_89 Color_to_grayscale_measured.cu -o gray_measured.exe
gray_measured.exe
```

The programs write `grayscale.png` and `grayscale_measured.png`. The [benchmark](Experiments/Color_to_grayscale_measured.cu) launches the kernel 500,000 times. Reduce `repetitions` before compiling for a shorter run. Adjust `sm_89` for other GPUs.

## Benchmark results

On an RTX 4050 Laptop GPU, the 2880 × 1800 image needed 180 × 113 blocks. The bounds check skipped 23,040 threads in the bottom row of blocks.

| Stage | Time (ms) |
| --- | ---: |
| CPU conversion, one timed run after warm-up | 6.661100 |
| Host to device | 3.210900 |
| GPU kernel, mean per launch | 0.064023 |
| Device to host | 1.744600 |
| Estimated GPU time including both transfers | 5.019523 |

The kernel alone was **104.04×** faster than the CPU conversion. Adding the two separately timed transfers reduced the estimated speedup to **1.33×**. Both comparisons exclude allocation, PNG decoding and encoding.

The kernel requested 20.736 MB per launch, giving 323.88 GB/s of effective bandwidth. Reusing the same buffers can allow cache hits, so this figure does not measure physical DRAM traffic. All 5,184,000 pixels agreed with the CPU result within one intensity level. [Full measurements](Experiments/benchmarks.csv)
