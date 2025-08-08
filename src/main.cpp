#include "lib.h"
int main() {
    // 创建网络 (输入2维，隐藏层3个神经元，输出1维)
    Net model(2, 10, 1);
    
    // XOR数据集
    std::vector<std::vector<double>> inputs = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1}
    };
    std::vector<std::vector<double>> targets = {
        {0}, {1}, {1}, {0}
    };
    
    // 训练
    train(model, inputs, targets, 1000, 0.01);
    
    // 测试
    for (const auto& input : inputs) {
        auto in_tensor = std::make_shared<Tensor>(input, std::vector<size_t>{1, 2});
        auto pred = model.forward(in_tensor);
        std::cout << "Input: [" << input[0] << ", " << input[1] << "] -> "
                  << "Output: " << pred->data[0] << std::endl;
    }
    
    return 0;
}