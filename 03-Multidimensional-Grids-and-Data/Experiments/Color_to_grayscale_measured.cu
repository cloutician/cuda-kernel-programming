#include <cuda_runtime.h>
#include <iostream>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cmath>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"


// ======================================================
// CUDA ERROR CHECKING
// ======================================================

void check(cudaError_t err)
{
    if (err != cudaSuccess)
    {
        std::cerr << cudaGetErrorString(err) << '\n';
        std::exit(1);
    }
}


// ======================================================
// GPU GRAYSCALE CONVERSION
// ======================================================

__global__ void colorToGrayscaleConversion(
    unsigned char* Pout,
    const unsigned char* Pin,
    int width,
    int height)
{
    // Calculate global thread coordinates.
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds checking.
    if (col < width && row < height)
    {
        // Linearise the pixel coordinates.
        int grayOffset = row * width + col;

        // Each RGB pixel occupies three bytes.
        int rgbOffset = grayOffset * 3;

        // Extract colour channels.
        unsigned char r = Pin[rgbOffset];
        unsigned char g = Pin[rgbOffset + 1];
        unsigned char b = Pin[rgbOffset + 2];

        // Calculate grayscale intensity.
        Pout[grayOffset] = (unsigned char)(
            0.21f * r + 0.71f * g + 0.07f * b
        );
    }
}


// ======================================================
// CPU GRAYSCALE CONVERSION
// ======================================================

void colorToGrayscaleCPU(
    unsigned char* Pout,
    const unsigned char* Pin,
    int width,
    int height)
{
    // Traverse every row and column sequentially.
    for (int row = 0; row < height; ++row)
    {
        for (int col = 0; col < width; ++col)
        {
            int grayOffset = row * width + col;
            int rgbOffset = grayOffset * 3;

            unsigned char r = Pin[rgbOffset];
            unsigned char g = Pin[rgbOffset + 1];
            unsigned char b = Pin[rgbOffset + 2];

            Pout[grayOffset] = (unsigned char)(
                0.21f * r + 0.71f * g + 0.07f * b
            );
        }
    }
}


// ======================================================
// HOST CODE
// ======================================================

int main()
{
    const int repetitions = 500000;

    // Use a monotonic CPU clock for host measurements.
    using Clock = std::chrono::steady_clock;

    // --------------------------------------------------
    // 1. Load the original image.
    // --------------------------------------------------

    int width, height;

    unsigned char* Pin_h = stbi_load(
        "Screenshot 2026-10-24 162853.png",
        &width,
        &height,
        nullptr,
        3
    );

    if (!Pin_h)
    {
        std::cerr << stbi_failure_reason() << '\n';
        return 1;
    }

    // Calculate pixel count and memory requirements.
    size_t pixels = size_t(width) * height;

    size_t inputBytes = pixels * 3;
    size_t outputBytes = pixels;

    // Separate output arrays for CPU and GPU results.
    std::vector<unsigned char> Pout_h(pixels);
    std::vector<unsigned char> Pout_CPU(pixels);


    // --------------------------------------------------
    // 2. Measure CPU execution time.
    // --------------------------------------------------

    // Warm-up execution.
    colorToGrayscaleCPU(
        Pout_CPU.data(), Pin_h, width, height
    );

    auto cpuStart = Clock::now();

    colorToGrayscaleCPU(
        Pout_CPU.data(), Pin_h, width, height
    );

    auto cpuStop = Clock::now();

    // Convert elapsed time into milliseconds.
    double cpuTime =
        std::chrono::duration<double, std::milli>(
            cpuStop - cpuStart
        ).count();


    // --------------------------------------------------
    // 3. Allocate GPU memory.
    // --------------------------------------------------

    unsigned char* Pin_d = nullptr;
    unsigned char* Pout_d = nullptr;

    check(cudaMalloc(&Pin_d, inputBytes));
    check(cudaMalloc(&Pout_d, outputBytes));


    // --------------------------------------------------
    // 4. Configure the execution dimensions.
    // --------------------------------------------------

    dim3 block(16, 16);

    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y
    );


    // --------------------------------------------------
    // 5. Create CUDA timing events.
    // --------------------------------------------------

    cudaEvent_t start, stop;

    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    float totalKernelTime = 0.0f;


    // --------------------------------------------------
    // 6. Measure host-to-device transfer time.
    // --------------------------------------------------

    check(cudaDeviceSynchronize());

    auto h2dStart = Clock::now();

    check(cudaMemcpy(
        Pin_d,
        Pin_h,
        inputBytes,
        cudaMemcpyHostToDevice
    ));

    // Ensure the transfer has completed.
    check(cudaDeviceSynchronize());

    auto h2dStop = Clock::now();

    double h2dTime =
        std::chrono::duration<double, std::milli>(
            h2dStop - h2dStart
        ).count();


    // --------------------------------------------------
    // 7. Warm up the GPU.
    // --------------------------------------------------

    colorToGrayscaleConversion<<<grid, block>>>(
        Pout_d, Pin_d, width, height
    );

    check(cudaGetLastError());
    check(cudaDeviceSynchronize());


    // --------------------------------------------------
    // 8. Measure GPU kernel execution time.
    // --------------------------------------------------

    check(cudaEventRecord(start));

    // Execute the kernel 1,000 times.
    for (int i = 0; i < repetitions; ++i)
    {
        colorToGrayscaleConversion<<<grid, block>>>(
            Pout_d, Pin_d, width, height
        );
    }

    check(cudaEventRecord(stop));

    // Check for kernel launch errors.
    check(cudaGetLastError());

    // Wait until the GPU reaches the stop event.
    check(cudaEventSynchronize(stop));

    // Obtain total elapsed time in milliseconds.
    check(cudaEventElapsedTime(
        &totalKernelTime, start, stop
    ));

    double averageKernelTime =
        double(totalKernelTime) / repetitions;


    // --------------------------------------------------
    // 9. Measure device-to-host transfer time.
    // --------------------------------------------------

    auto d2hStart = Clock::now();

    check(cudaMemcpy(
        Pout_h.data(),
        Pout_d,
        outputBytes,
        cudaMemcpyDeviceToHost
    ));

    auto d2hStop = Clock::now();

    double d2hTime =
        std::chrono::duration<double, std::milli>(
            d2hStop - d2hStart
        ).count();


    // --------------------------------------------------
    // 10. Calculate performance metrics.
    // --------------------------------------------------

    // Total requested bytes per kernel execution.
    double totalBytes = double(inputBytes + outputBytes);

    // Convert milliseconds into seconds.
    double kernelSeconds = averageKernelTime / 1000.0;

    // Effective memory bandwidth in GB/s.
    double bandwidth =
        (totalBytes / kernelSeconds) / 1e9;

    // Kernel-only speedup.
    double kernelSpeedup = cpuTime / averageKernelTime;

    // Estimated time including both memory transfers.
    double totalGPUTime =
        h2dTime + averageKernelTime + d2hTime;

    // Estimated speedup including memory transfers.
    double overallSpeedup = cpuTime / totalGPUTime;


    // --------------------------------------------------
    // 11. Verify the GPU results against the CPU.
    // --------------------------------------------------

    size_t mismatches = 0;

    for (size_t i = 0; i < pixels; ++i)
    {
        // Allow a difference of one intensity level
        // for floating-point rounding differences.
        if (std::abs(int(Pout_CPU[i]) -
                     int(Pout_h[i])) > 1)
        {
            ++mismatches;
        }
    }


    // --------------------------------------------------
    // 12. Display benchmark results.
    // --------------------------------------------------

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "\n===== IMAGE INFORMATION =====\n";

    std::cout << "Width: " << width << '\n';
    std::cout << "Height: " << height << '\n';
    std::cout << "Total pixels: " << pixels << '\n';

    std::cout << "Input size: "
              << inputBytes / 1e6 << " MB\n";

    std::cout << "Output size: "
              << outputBytes / 1e6 << " MB\n";


    std::cout << "\n===== EXECUTION CONFIGURATION =====\n";

    std::cout << "Threads per block: "
              << block.x * block.y << '\n';

    std::cout << "Total blocks: "
              << grid.x * grid.y << '\n';

    std::cout << "Total threads: "
              << grid.x * grid.y * block.x * block.y
              << '\n';

    std::cout << "Kernel repetitions: "
              << repetitions << '\n';


    std::cout << "\n===== PERFORMANCE RESULTS =====\n";

    std::cout << "CPU execution time: "
              << cpuTime << " ms\n";

    std::cout << "Host-to-device time: "
              << h2dTime << " ms\n";

    std::cout << "Total kernel time: "
              << totalKernelTime << " ms\n";

    std::cout << "Average kernel time: "
              << averageKernelTime << " ms\n";

    std::cout << "Device-to-host time: "
              << d2hTime << " ms\n";

    std::cout << "Estimated total GPU time: "
              << totalGPUTime << " ms\n";

    std::cout << "Effective bandwidth: "
              << bandwidth << " GB/s\n";

    std::cout << "Kernel-only speedup: "
              << kernelSpeedup << "x\n";

    std::cout << "Estimated overall speedup: "
              << overallSpeedup << "x\n";


    std::cout << "\n===== VERIFICATION =====\n";

    std::cout << "Mismatched pixels: "
              << mismatches << '\n';

    if (mismatches == 0)
    {
        std::cout << "Verification successful.\n";
    }
    else
    {
        std::cout << "Verification failed.\n";
    }


    // --------------------------------------------------
    // 13. Save the grayscale image.
    // --------------------------------------------------

    int saved = stbi_write_png(
        "grayscale_measured.png",
        width,
        height,
        1,
        Pout_h.data(),
        width
    );

    if (!saved)
    {
        std::cerr << "Could not save image.\n";
    }


    // --------------------------------------------------
    // 14. Release allocated resources.
    // --------------------------------------------------

    stbi_image_free(Pin_h);

    check(cudaFree(Pin_d));
    check(cudaFree(Pout_d));

    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));

    return (mismatches == 0 && saved) ? 0 : 1;
}