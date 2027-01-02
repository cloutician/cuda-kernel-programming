#include <cuda_runtime.h>
#include <iostream>
#include <cstdlib>
#include <vector>

//Enable implementation of the image-loading library
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

//Enable the implementation of the image-writing library
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"


// DEVICE CODE
__global__ void colorToGrayscaleConversion(unsigned char* Pout, unsigned char* Pin, int width, int height){
    //Calculate the global column and row indices.
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    //Prevent threads from accessing pixels outside the image.
    if (col < width && row < height){
        //Linearise the 2D coordinates into a 1D array index.

        int grayOffset = row * width + col;

        //Each RGB pixel occupies three consecutive bytes.
        int rgbOffset = grayOffset * 3;

        //Extract the indiviual colur channel values.
        unsigned char r =Pin[rgbOffset];
        unsigned char g = Pin[rgbOffset + 1];
        unsigned char b = Pin[rgbOffset + 2];

        //Calculate the weighted grayscale intensity.
        //Convert the final result to an unsigned char.
    
        Pout[grayOffset] = (unsigned char)(0.21f * r + 0.71f * g + 0.07f * b);
    }

}

void check(cudaError_t err){
    if(err != cudaSuccess){
        std::cerr << cudaGetErrorString(err) << '\n';
        std::exit(1);
    }
}

int main(){
    int width, height;

    unsigned char* Pin_h = stbi_load("Screenshot 2026-10-24 162853.png", &width, &height, nullptr, 3);

    //Check whether the image loaded successfully.
    if(!Pin_h){
        std::cerr << stbi_failure_reason() << '\n';
        return 1;
    }

    //Calculate the number of pixels
    size_t pixels = size_t(width) * height;

    //Alloacte host memoty for the grayscale output
    //Each grayscale pixel requires one byte.
    std::vector<unsigned char> Pout_h(pixels);

    //Declare device pointers.

    unsigned char* Pin_d = nullptr;
    unsigned char* Pout_d = nullptr;

    //Allocaete GPU memory

    //RBG input requires three bytes per pixel.
    check(cudaMalloc(&Pin_d, 3 * pixels));

    //Grayscale output requires one byte per pixel.
    check(cudaMalloc(&Pout_d, pixels));

    //Transfer the RGB image to the GPU.

    check(cudaMemcpy(Pin_d, Pin_h, 3 * pixels, cudaMemcpyHostToDevice));

    //Release the original CPU image allocation.
    stbi_image_free(Pin_h);

    // Configure the execution dimensions
    dim3 block(16, 16);

    //Calculate the required number of blocks independently along both dimension.
    dim3 grid((width + 15) / 16, (height + 15) / 16);

    colorToGrayscaleConversion<<<grid, block>>>(Pout_d, Pin_d, width, height);

    //Check for kernel launch errors
    check(cudaGetLastError());

    check(cudaMemcpy(Pout_h.data(), Pout_d, pixels, cudaMemcpyDeviceToHost));

    //Release GPU memory
    check(cudaFree(Pin_d));
    check(cudaFree(Pout_d));

    //Save the grayscale image
    if(!stbi_write_png("grayscale.png", width, height, 1, Pout_h.data(), width)){
        std::cerr << "Could not save grayscale.png\n";
        return 1;
    }

    std::cout << "Saved grayscale.png (" << width << " x " << height << ")\n";
    return 0;

}