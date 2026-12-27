#include <iostream>

// The suffix _h means host (CPU memory).
// Each float* points to the first element of an array.
// n represents the number of elements in each array.
void vecAdd(float* A_h, float* B_h, float* C_h, int n) {

    // Iterate through every element in the arrays.
    // Array indexing starts at 0 and ends at n - 1.
    for (int i = 0; i < n; ++i) {

        // Add corresponding elements and store the result in C.
        C_h[i] = A_h[i] + B_h[i];
    }
}

int main() {

    // Number of elements in each vector.
    const int N = 5;

    // Allocate memory for three arrays of floating-point numbers.
    float A[N];  // First input vector
    float B[N];  // Second input vector
    float C[N];  // Output vector

    // Read N values from the user into array A.
    std::cout << "Enter " << N << " numbers for A\n";

    for (int i = 0; i < N; ++i) {
        if (!(std::cin >> A[i])) {
            std::cerr << "Expected a number for A[" << i << "].\n";
            return 1;
        }
    }

    // Read N values from the user into array B.
    std::cout << "Enter " << N << " numbers for B\n";

    for (int i = 0; i < N; ++i) {
        if (!(std::cin >> B[i])) {
            std::cerr << "Expected a number for B[" << i << "].\n";
            return 1;
        }
    }

    // Pass the addresses of the arrays and their length
    // to the vector addition function.
    vecAdd(A, B, C, N);

    // Display each individual addition.
    for (int i = 0; i < N; ++i) {
        std::cout << "C[" << i << "] = " << A[i]
                  << " + " << B[i]
                  << " = " << C[i] << '\n';
    }

    // Program completed successfully.
    // Local arrays are automatically released.
    return 0;
}