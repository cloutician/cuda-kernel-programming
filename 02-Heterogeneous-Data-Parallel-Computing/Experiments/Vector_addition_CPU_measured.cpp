#include <iostream>
#include <chrono>
#include <iomanip>
#include <vector>

//CPU vector addition function.
void vecAdd(float* A, float* B, float* C, int n){

    //Sequentially process each element.
    for(int i = 0; i < n; ++i){
        C[i] = A[i] + B[i];
    }
}

int main(){
    //Number of elemetns in eaach array.
    const int N = 1000000;

    //Number of times the computation wil;l be repeated.
    const int repititions = 100;

    //Allocate host memory.
    std::vector<float> A_h(N);
    std::vector<float> B_h(N);
    std::vector<float> C_h(N);

    //Initialise the input arrays.
    for (int i = 0; i < N; ++i){
        A_h[i] = (i % 5) + 1;
        B_h[i] = (i % 5) + 6;
    }

    //Warm up the CPU
    vecAdd(A_h.data(), B_h.data(), C_h.data(), N);
    
    //Prevent the compiler from eliminating repeated calls.
    auto volatile run = &vecAdd;

    //Record the starting time.
    auto start = std::chrono::steady_clock::now();

    //Repeat the vector addition operation.
    for (int i = 0; i < repititions; ++i){
        run(A_h.data(), B_h.data(), C_h.data(), N);
    }

    //Record the stopping time.
    auto stop = std::chrono::steady_clock::now();

    //  Calculate elapsed time in milliseconds.
    std::chrono::duration<double, std::milli> elapsed = stop - start;

    //Calculate average execution time.
    double averageTime = elapsed.count() / repititions;

    //Display timing information.
    std::cout <<std::fixed << std::setprecision(9);

    std::cout << "Number of elements: " << N << '\n';

    std::cout << "Number of repitions: " << repititions << '\n';

    std::cout << "Total execution time: " << elapsed.count() << " ms\n";

    std::cout << "Average CPU execution time: " << averageTime << " ms\n";

    //Verify correctness outside the time section.
    for (int  i = 0; i < N; ++i){
        if (C_h[i] != A_h[i] + B_h[i]){
            std::cerr << "Incorrect result at index " << i << '\n';
            return 1;
        }
    }
    

    std::cout << "Verification successful.\n";

    return 0;
}