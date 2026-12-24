//
// Created by cartercpp on 12/24/26.
//

#pragma once

#include <string>
#include <vector>
#include <mdspan>
#include <cstddef>

class neural_network
{
public:

    // CONSTRUCTORS

    explicit neural_network(
        const std::vector<std::size_t>& layerSizes,
        float learningRate
    );
        //pre(layerSizes.size() >= 3)
        //pre((learningRate > 0.0f) && (learningRate < 1.0f));

    // METHODS

    std::vector<std::vector<float>> forward(const std::vector<float>& input) const;
        //pre(input.size() == m_layerSizes[0]);

    std::vector<float> backward(
        const std::vector<std::vector<float>>& activations,
        std::vector<float> gradient
    );
        //pre(activations.size() == m_layerSizes.size())
        //pre(gradient.size() == m_layerSizes.back());

    void scale_gradients(float scale);
    // Apply one Adam step to the accumulated gradients, then clear them.
    void update_weights_and_biases();
    // Keep the Adam moments and step counter intact.
    void zero_gradients();

    void load_weights(const std::string& filepath);
    void load_biases(const std::string& filepath);
    void reset_critic_head();

    void save_weights(const std::string& filepath);
    void save_biases(const std::string& filepath);

private:

    static float Relu(float x) noexcept;
    static float ReluDerivative(float x) noexcept;
    static std::vector<float> OuterProduct(const std::vector<float>& lArg, const std::vector<float>& rArg);

    using Matrix = std::mdspan<const float, std::dextents<std::size_t, 2>>;

    static std::vector<float> MatrixMatrix(Matrix lArg, Matrix rArg);
        //pre(lArg.extent(1) == rArg.extent(0));

    static std::vector<float> MatrixVector(Matrix mat, const std::vector<float>& vec);
        //pre(mat.extent(1) == vec.size());

    static std::vector<float> VectorMatrix(const std::vector<float>& vec, Matrix mat);
        //pre(vec.size() == mat.extent(0));

    struct AdamMoments
    {
        explicit AdamMoments(std::size_t count)
            : first(count, 0.0f), second(count, 0.0f) {}

        std::vector<float> first, second;
    };

    std::vector<AdamMoments> m_weightMoments, m_biasMoments;
    std::size_t m_adamStep = 0;

    std::vector<std::vector<float>> m_weights,
                                    m_weightGradients,
                                    m_biases,
                                    m_biasGradients;
    std::vector<std::size_t> m_layerSizes;
    float m_learningRate;
};