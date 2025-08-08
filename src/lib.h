#include <memory>
#include <vector>
#include <functional>
#include <iostream>
#include <cmath>
#include <unordered_set>
#include <algorithm>
#include <random>

// 添加随机数生成器
static std::random_device rd;
static std::mt19937 gen(rd());

double uniform(double low, double high) {
    std::uniform_real_distribution<double> dis(low, high);
    return dis(gen);
}
class Tensor {
public:
    std::vector<double> data;
    std::vector<size_t> shape;
    std::vector<double> grad;
    bool requires_grad;
    std::function<void()> backward_fn;
    std::vector<std::shared_ptr<Tensor>> children;

    // 构造函数
    Tensor(std::vector<double> data, std::vector<size_t> shape, bool requires_grad = false)
        : data(std::move(data)), shape(shape), requires_grad(requires_grad) {
        grad.resize(this->data.size(), 0.0);
    }

    // 创建叶子节点（参数）
    static std::shared_ptr<Tensor> create_parameter(
        std::vector<double> data, std::vector<size_t> shape) 
    {
        auto t = std::make_shared<Tensor>(data, shape, true);
        return t;
    }

    // 反向传播
    void backward() {
        std::unordered_set<std::shared_ptr<Tensor>> visited;
        std::vector<std::shared_ptr<Tensor>> order;
        // 修复类型不匹配问题，将this转换为shared_ptr
        auto self = std::shared_ptr<Tensor>(this, [](Tensor*){}); 
        build_topo(self, order, visited);

        // 初始化梯度
        grad = std::vector<double>(data.size(), 0.0);
        grad[0] = 1.0;  // 假设输出是标量

        // 反向遍历计算图
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            if ((*it)->backward_fn) {
                (*it)->backward_fn();
            }
        }
    }

private:
    // 拓扑排序
    static void build_topo(
        const std::shared_ptr<Tensor>& v,
        std::vector<std::shared_ptr<Tensor>>& order,
        std::unordered_set<std::shared_ptr<Tensor>>& visited)
    {
        if (visited.find(v) == visited.end()) {
            visited.insert(v);
            for (const auto& child : v->children) {
                build_topo(child, order, visited);
            }
            order.push_back(v);
        }
    }
};
// 矩阵乘法 (全连接层核心)
std::shared_ptr<Tensor> matmul(
    const std::shared_ptr<Tensor>& a, 
    const std::shared_ptr<Tensor>& b) 
{
    size_t n = a->shape[0], m = a->shape[1], p = b->shape[1];
    std::vector<double> out_data(n * p, 0.0);

    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < m; ++k) {
            for (size_t j = 0; j < p; ++j) {
                out_data[i * p + j] += a->data[i * m + k] * b->data[k * p + j];
            }
        }
    }

    auto out = std::make_shared<Tensor>(out_data, std::vector<size_t>{n, p});
    out->children = {a, b};

    // 设置反向传播函数
    out->backward_fn = [a, b, out, n, m, p]() {
        // 对a的梯度
        for (size_t i = 0; i < n; ++i) {
            for (size_t k = 0; k < m; ++k) {
                double grad = 0.0;
                for (size_t j = 0; j < p; ++j) {
                    grad += out->grad[i * p + j] * b->data[k * p + j];
                }
                a->grad[i * m + k] += grad;
            }
        }

        // 对b的梯度
        for (size_t k = 0; k < m; ++k) {
            for (size_t j = 0; j < p; ++j) {
                double grad = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    grad += a->data[i * m + k] * out->grad[i * p + j];
                }
                b->grad[k * p + j] += grad;
            }
        }
    };

    return out;
}

// ReLU激活函数
std::shared_ptr<Tensor> relu(const std::shared_ptr<Tensor>& x) {
    std::vector<double> out_data(x->data.size());
    for (size_t i = 0; i < x->data.size(); ++i) {
        out_data[i] = std::max(0.0, x->data[i]);
    }

    auto out = std::make_shared<Tensor>(out_data, x->shape);
    out->children = {x};

    out->backward_fn = [x, out]() {
        for (size_t i = 0; i < x->data.size(); ++i) {
            x->grad[i] += (x->data[i] > 0) ? out->grad[i] : 0.0;
        }
    };

    return out;
}

// 均方误差损失
std::shared_ptr<Tensor> mse_loss(
    const std::shared_ptr<Tensor>& pred,
    const std::shared_ptr<Tensor>& target) 
{
    double loss_val = 0.0;
    for (size_t i = 0; i < pred->data.size(); ++i) {
        double diff = pred->data[i] - target->data[i];
        loss_val += diff * diff;
    }
    loss_val /= pred->data.size();

    auto loss = std::make_shared<Tensor>(
        std::vector<double>{loss_val}, std::vector<size_t>{1});
    loss->children = {pred};

    loss->backward_fn = [pred, target, loss]() {
        for (size_t i = 0; i < pred->data.size(); ++i) {
            pred->grad[i] += 2.0 * (pred->data[i] - target->data[i]) 
                            * loss->grad[0] / pred->data.size();
        }
    };

    return loss;
}
class Linear {
public:
    std::shared_ptr<Tensor> weight;
    std::shared_ptr<Tensor> bias;
    size_t input_dim;
    size_t output_dim;

    Linear(size_t in_dim, size_t out_dim) 
        : input_dim(in_dim), output_dim(out_dim) 
    {
        // Xavier初始化
        double stdv = 1.0 / std::sqrt(in_dim);
        std::vector<double> w_data(in_dim * out_dim);
        for (auto& x : w_data) x = uniform(-stdv, stdv);
        
        weight = Tensor::create_parameter(
            w_data, {in_dim, out_dim});
        
        std::vector<double> b_data(out_dim, 0.0);
        bias = Tensor::create_parameter(b_data, {out_dim});
    }

    std::shared_ptr<Tensor> operator()(const std::shared_ptr<Tensor>& x) {
        auto wx = matmul(x, weight);
        // 广播加法
        auto out = std::make_shared<Tensor>(wx->data, wx->shape);
        for (size_t i = 0; i < out->shape[0]; ++i) {
            for (size_t j = 0; j < out->shape[1]; ++j) {
                out->data[i * out->shape[1] + j] += bias->data[j];
            }
        }
        
        // 保存this指针的成员变量引用
        auto bias_ref = bias;
        
        // 设置反向传播（需手动实现加法广播的梯度）
        out->children = {wx, bias};
        // 修复捕获问题，使用bias_ref而不是bias
        out->backward_fn = [wx, bias_ref, out]() {
            // wx梯度
            std::copy(out->grad.begin(), out->grad.end(), wx->grad.begin());
            
            // bias梯度 (按列求和)
            for (size_t j = 0; j < bias_ref->grad.size(); ++j) {
                for (size_t i = 0; i < out->shape[0]; ++i) {
                    bias_ref->grad[j] += out->grad[i * bias_ref->grad.size() + j];
                }
            }
        };
        
        return out;
    }
};
class Net {
public:
    Linear fc1;
    Linear fc2;

    Net(size_t input_size, size_t hidden_size, size_t output_size)
        : fc1(input_size, hidden_size),
          fc2(hidden_size, output_size) {}

    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& x) {
        auto h = relu(fc1(x));
        return fc2(h);
    }

    std::vector<std::shared_ptr<Tensor>> parameters() {
        return {fc1.weight, fc1.bias, fc2.weight, fc2.bias};
    }
};
void train(Net& model, 
           const std::vector<std::vector<double>>& inputs,
           const std::vector<std::vector<double>>& targets,
           size_t epochs = 100,
           double lr = 0.01) 
{
    auto params = model.parameters();
    
    for (size_t epoch = 0; epoch < epochs; ++epoch) {
        double total_loss = 0.0;
        
        for (size_t i = 0; i < inputs.size(); ++i) {
            // 前向传播
            auto input_tensor = std::make_shared<Tensor>(
                inputs[i], std::vector<size_t>{1, inputs[i].size()});
            auto pred = model.forward(input_tensor);
            auto target_tensor = std::make_shared<Tensor>(
                targets[i], std::vector<size_t>{1, targets[i].size()});
            auto loss = mse_loss(pred, target_tensor);
            
            // 反向传播
            loss->backward();
            total_loss += loss->data[0];
            
            // 参数更新 (SGD)
            for (auto& p : params) {
                for (size_t j = 0; j < p->data.size(); ++j) {
                    p->data[j] -= lr * p->grad[j];
                }
                // 重置梯度
                std::fill(p->grad.begin(), p->grad.end(), 0.0);
            }
        }
        
        std::cout << "Epoch " << epoch 
                  << ", Loss: " << total_loss / inputs.size() << std::endl;
    }
}