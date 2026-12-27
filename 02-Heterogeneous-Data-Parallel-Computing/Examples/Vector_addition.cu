#include <iostream>
#include <cuda_runtime.h>
#include <cstdlib>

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
    const int N = 5;

    //Calulate the memory required for one array.
    size_t bytes = N * sizeof(float);

    //Host arrays
    float A_h[N] = {1, 2, 3, 4, 5};
    float B_h[N] = {6, 7, 8, 9, 10};
    float C_h[N];

    //Device pointers
    float* A_d = nullptr;
    float* B_d = nullptr;
    float* C_d = nullptr;

    //Allocate GPU memory.
    check(cudaMalloc(&A_d, bytes));
    check(cudaMalloc(&B_d, bytes));
    check(cudaMalloc(&C_d, bytes));

    //Copy input arrays from CPU to GPU.
    check(cudaMemcpy(A_d, A_h, bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(B_d, B_h, bytes, cudaMemcpyHostToDevice));

    //Configure the kernel.
    int threadsPerBlock = 256;

    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    //Launch the kernel.
    vecAddKernel<<<blocksPerGrid, threadsPerBlock>>>(A_d, B_d, C_d, N);

    //Check for launch and execution errors.
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    //Copy the result back to the CPU memory.
    check(cudaMemcpy(C_h, C_d, bytes, cudaMemcpyDeviceToHost));

    //Display the results.
    for(int i = 0; i < N; ++i){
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