#include <torch/torch.h>
#include <iostream>

int main() {
    std::cout << "CUDA available: " << (torch::cuda::is_available() ? "Yes" : "No") << std::endl;
    if (torch::cuda::is_available()) {
        torch::Tensor tensor = torch::rand({2, 3}, torch::kCUDA);
        std::cout << tensor << std::endl;
    }
    return 0;
}
