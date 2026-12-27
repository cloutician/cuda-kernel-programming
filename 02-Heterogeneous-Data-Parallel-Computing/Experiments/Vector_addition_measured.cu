#include <iostream>
#include <cuda_runtime.h>
#include <cstdlib>
#include <vector>

//Check whether a CUDA operation succeeded.
void check(cudaError_t err){
    if (err != cudaSuccess){
        std::cerr << cudaGetErrorString(err) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

//Device code
__global__ void vecAddKernel(
        float *A, float* B, float* C, int n){
        
        //Calculate the global thread index.
        int i = blockIdx.x * blockDim.x + threadIdx.x;

        //Prevent out-of-bounds memory access.
        if (i < n){
            C[i] = A[i] + B[i];
        }
    }

int main(){
    const int N = 1000000;

    //Calulate the memory required for one array.
    size_t bytes = N * sizeof(float);

    //Host arrays
    std::vector<float> A_h(N, 1.0f);
    std::vector<float> B_h(N, 2.0f);
    std::vector<float> C_h(N);

    //Device pointers
    float* A_d = nullptr;
    float* B_d = nullptr;
    float* C_d = nullptr;

    //Allocate GPU memory.
    check(cudaMalloc(&A_d, bytes));
    check(cudaMalloc(&B_d, bytes));
    check(cudaMalloc(&C_d, bytes));

    //Copy input arrays from CPU to GPU.
    check(cudaMemcpy(A_d, A_h.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(B_d, B_h.data(), bytes, cudaMemcpyHostToDevice));

    //Configure the kernel.
    int threadsPerBlock = 256;

    //In C++ divinding two integers discards the the fractional componment, 
    //so we need to round it up to four blocks
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    //Warm up the GPU
    vecAddKernel<<<blocksPerGrid, threadsPerBlock>>>(A_d, B_d, C_d, N);

    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    const int repetitions = 100;

// Start measuring.
check(cudaEventRecord(start));

// Execute the kernel 100 times.
for (int i = 0; i < repetitions; ++i) {

    vecAddKernel<<<blocksPerGrid, threadsPerBlock>>>(
        A_d, B_d, C_d, N);
}

// Stop measuring.
check(cudaEventRecord(stop));

check(cudaGetLastError());

// Wait until GPU reaches the stop event.
check(cudaEventSynchronize(stop));

// Retrieve elapsed time in milliseconds.
float milliseconds = 0;

check(cudaEventElapsedTime(&milliseconds, start, stop));

// Calculate average execution time.
std::cout << "Average kernel time: "
          << milliseconds / repetitions << " ms\n";

    //Release the events.
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));

    //Copy the result back to the CPU memory.
    check(cudaMemcpy(C_h.data(), C_d, bytes, cudaMemcpyDeviceToHost));

    //Display the results.
    for(int i = 0; i < 10; ++i){
        std::cout << A_h[i] << " + "
                  << B_h[i] << " = "
                  << C_h[i] << "\n";
    }

    //Release GPU memory.
    check(cudaFree(A_d));
    check(cudaFree(B_d));
    check(cudaFree(C_d));

    return 0;


}