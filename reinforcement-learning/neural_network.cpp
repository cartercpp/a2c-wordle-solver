//
// Created by cartercpp on 12/24/26.
//

#include "neural_network.hpp"
#include <fstream>
#include <string>
#include <stdexcept>
#include <vector>
#include <mdspan>
#include <ranges>
#include <utility>
#include <algorithm>
#include <random>
#include <cstddef>
#include <cmath>

float neural_network::Relu(float x) noexcept
{
    return (x > 0.0f) ? x : 0.0f;
}

float neural_network::ReluDerivative(float x) noexcept
{
    return (x > 0.0f) ? 1.0f : 0.0f;
}

std::vector<float> neural_network::OuterProduct(const std::vector<float>& lArg, const std::vector<float>& rArg)
{
    const std::size_t rows = lArg.size(),
                      columns = rArg.size();

    std::vector<float> output(rows * columns, 0.0f);
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t i2 = 0; i2 < columns; ++i2)
            std::mdspan(output.data(), rows, columns)[i, i2] = lArg[i] * rArg[i2];

    return output;
}

std::vector<float> neural_network::MatrixMatrix(Matrix lArg, Matrix rArg)
{
    const std::size_t rows = lArg.extent(0),
                      columns = rArg.extent(1),
                      iterCount = lArg.extent(1);

    std::vector<float> output(rows * columns, 0.0f);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            for (std::size_t iter = 0; iter < iterCount; ++iter)
                std::mdspan(output.data(), rows, columns)[row, column] = lArg[row, iter] * rArg[iter, column];

    return output;
}

std::vector<float> neural_network::MatrixVector(Matrix mat, const std::vector<float>& vec)
{
    const std::size_t rows = mat.extent(0),
                      iterCount = vec.size();

    std::vector<float> output(rows, 0.0f);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t iter = 0; iter < iterCount; ++iter)
            output[row] += mat[row, iter] * vec[iter];

    return output;
}

std::vector<float> neural_network::VectorMatrix(const std::vector<float>& vec, Matrix mat)
{
    const std::size_t columns = mat.extent(1),
                      iterCount = vec.size();

    std::vector<float> output(columns, 0.0f);
    for (std::size_t iter = 0; iter < iterCount; ++iter)
        for (std::size_t column = 0; column < columns; ++column)
            output[column] += vec[iter] * mat[iter, column];

    return output;
}

std::vector<std::vector<float>> neural_network::forward(const std::vector<float>& input) const
{
    std::vector<std::vector<float>> activations;
    activations.reserve(m_layerSizes.size());
    activations.push_back(input);

    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        std::vector<float> layerActivations = MatrixVector(
            Matrix{m_weights[weightIndex].data(), m_layerSizes[weightIndex + 1], m_layerSizes[weightIndex]},
            activations[weightIndex]
        );

        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
        {
            layerActivations[neuron] += m_biases[weightIndex][neuron];

            if (weightIndex + 1 < m_weights.size())
                layerActivations[neuron] = Relu(layerActivations[neuron]);
        }

        activations.emplace_back(std::move(layerActivations));
    }

    return activations;
}

std::vector<float> neural_network::backward(
    const std::vector<std::vector<float>>& activations,
    std::vector<float> gradient
)
{
    for (std::size_t weightIndex = m_weights.size(); weightIndex-- > 0;)
    {
        if (weightIndex + 1 < m_weights.size())
            for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
                gradient[neuron] *= ReluDerivative(activations[weightIndex + 1][neuron]);

        const std::vector<float> weightGradient{OuterProduct(gradient, activations[weightIndex])};
        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1] * m_layerSizes[weightIndex]; ++neuron)
            m_weightGradients[weightIndex][neuron] += weightGradient[neuron];

        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
            m_biasGradients[weightIndex][neuron] += gradient[neuron];

        gradient = VectorMatrix(
            gradient,
            Matrix{m_weights[weightIndex].data(), m_layerSizes[weightIndex + 1], m_layerSizes[weightIndex]}
        );
    }

    return gradient;
}

void neural_network::scale_gradients(float scale)
{
    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        std::ranges::for_each(m_weightGradients[weightIndex], [scale](float& gradientRef){gradientRef *= scale;});
        std::ranges::for_each(m_biasGradients[weightIndex], [scale](float& gradientRef){gradientRef *= scale;});
    }
}

void neural_network::update_weights_and_biases()
{
    constexpr float beta1 = 0.9f, beta2 = 0.999f, epsilon = 1e-8f;

    // All weights and biases share one time step per batch.
    ++m_adamStep;
    const float correction1 = static_cast<float>(1.0 / (1.0 - std::pow(beta1, m_adamStep)));
    const float correction2 = static_cast<float>(1.0 / (1.0 - std::pow(beta2, m_adamStep)));

    const auto update = [&](std::vector<float>& parameters, std::vector<float>& gradients, AdamMoments& moments)
    {
        for (std::size_t i = 0; i < parameters.size(); ++i)
        {
            const float g = gradients[i];
            moments.first[i] = beta1 * moments.first[i] + (1.0f - beta1) * g;
            moments.second[i] = beta2 * moments.second[i] + (1.0f - beta2) * g * g;

            const float mHat = moments.first[i] * correction1;
            const float vHat = moments.second[i] * correction2;
            parameters[i] -= m_learningRate * mHat / (std::sqrt(vHat) + epsilon);
            gradients[i] = 0.0f;
        }
    };

    for (std::size_t layer = 0; layer < m_weights.size(); ++layer)
    {
        update(m_weights[layer], m_weightGradients[layer], m_weightMoments[layer]);
        update(m_biases[layer], m_biasGradients[layer], m_biasMoments[layer]);
    }
}

void neural_network::zero_gradients()
{
    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        std::ranges::for_each(m_weightGradients[weightIndex], [](float& gradientRef){gradientRef = 0.0f;});
        std::ranges::for_each(m_biasGradients[weightIndex], [](float& gradientRef){gradientRef = 0.0f;});
    }
}

neural_network::neural_network(
    const std::vector<std::size_t>& layerSizes,
    float learningRate
)
    : m_layerSizes{layerSizes},
      m_learningRate{learningRate}
{
    m_weights.reserve(m_layerSizes.size() - 1);
    m_weightGradients.reserve(m_layerSizes.size() - 1);
    m_biases.reserve(m_layerSizes.size() - 1);
    m_biasGradients.reserve(m_layerSizes.size() - 1);
    m_weightMoments.reserve(m_layerSizes.size() - 1);
    m_biasMoments.reserve(m_layerSizes.size() - 1);

    std::mt19937_64 m_rng{std::random_device{}()};

    for (std::size_t layer = 1; layer < m_layerSizes.size(); ++layer)
    {
        const std::size_t layerSize = m_layerSizes[layer],
                          prevLayerSize = m_layerSizes[layer - 1];

        const float bound = std::sqrt(6.0f / static_cast<float>(prevLayerSize));
        std::uniform_real_distribution<float> dist(-bound, bound);

        std::vector<float> layerWeights(layerSize * prevLayerSize, 0.0f);
        std::ranges::for_each(layerWeights, [&](float& weightRef){weightRef = dist(m_rng);});

        m_weights.emplace_back(std::move(layerWeights));
        m_weightGradients.emplace_back(layerSize * prevLayerSize, 0.0f);
        m_biases.emplace_back(layerSize, 0.0f);
        m_biasGradients.emplace_back(layerSize, 0.0f);
        m_weightMoments.emplace_back(layerSize * prevLayerSize);
        m_biasMoments.emplace_back(layerSize);
    }
}

void neural_network::save_weights(const std::string& filepath)
{
    std::ofstream file(filepath, std::ios::binary);

    if (!file)
        throw std::runtime_error("Failed to open weights file");

    for (const auto& layer : m_weights)
        file.write(
            reinterpret_cast<const char*>(layer.data()),
            layer.size() * sizeof(float)
        );

    file.close();

    if (!file)
        throw std::runtime_error("Failed to save weights");
}

void neural_network::save_biases(const std::string& filepath)
{
    std::ofstream file(filepath, std::ios::binary);

    if (!file)
        throw std::runtime_error("Failed to open biases file");

    for (const auto& layer : m_biases)
        file.write(
            reinterpret_cast<const char*>(layer.data()),
            layer.size() * sizeof(float)
        );

    file.close();

    if (!file)
        throw std::runtime_error("Failed to save biases");
}

void neural_network::load_weights(const std::string& filepath)
{
    std::ifstream file(filepath, std::ios::binary);

    if (!file)
        throw std::runtime_error("Failed to open weights file");

    auto weights = m_weights;

    for (auto& layer : weights)
        file.read(
            reinterpret_cast<char*>(layer.data()),
            layer.size() * sizeof(float)
        );

    if (!file || file.peek() != EOF)
        throw std::runtime_error("Invalid weights file");

    m_weights.swap(weights);
}

void neural_network::load_biases(const std::string& filepath)
{
    std::ifstream file(filepath, std::ios::binary);

    if (!file)
        throw std::runtime_error("Failed to open biases file");

    auto biases = m_biases;

    for (auto& layer : biases)
        file.read(
            reinterpret_cast<char*>(layer.data()),
            layer.size() * sizeof(float)
        );

    if (!file || file.peek() != EOF)
        throw std::runtime_error("Invalid biases file");

    m_biases.swap(biases);
}

void neural_network::reset_critic_head()
{
    const std::size_t prevLayerSize = m_layerSizes[m_layerSizes.size() - 2];

    std::fill(
        m_weights.back().end() - prevLayerSize,
        m_weights.back().end(),
        0.0f
    );

    m_biases.back().back() = 0.0f;
}