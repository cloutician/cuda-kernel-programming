#include <iostream>
#include <cuda_runtime.h>

int main(){
    //Structure that stores GPU hardware properties
    cudaDeviceProp prop{};

    //Retrieve the properties of GPU 0.
    cudaError err = cudaGetDeviceProperties(&prop, 0);

    //Check whether the operation succeded.
    if (err != cudaSuccess){
        std::cerr << cudaGetErrorString(err) << '\n';
        return 1;
    }

    //Display GPU hardware information.
    std::cout << "GPU: "
              << prop.name << '\n';
    
    std::cout << "Streaming multiprocessirs: "
              << prop.multiProcessorCount << '\n';

    std::cout << "Maximum threads per block: "
              << prop.maxThreadsPerBlock << '\n';

    std::cout << "Maximum threads per SM: "
              << prop.maxThreadsPerMultiProcessor << '\n';

    std::cout << "Warp size: "
              << prop.warpSize << '\n';

    std::cout << "Compute capability: "
              << prop.major << "." << prop.minor << '\n';
              
    std::cout << "Global memory (MiB): "
              << prop.totalGlobalMem / (1024 * 1024) << '\n';

    return 0;         

}