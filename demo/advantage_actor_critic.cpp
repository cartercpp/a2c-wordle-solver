//
// Created by cartercpp on 12/24/26.
//

#include "advantage_actor_critic.hpp"
#include <vector>
#include <span>
#include <random>
#include <mutex>
#include <ranges>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include "neural_network.hpp"
#include "experience.hpp"

void ApplySoftmax(std::span<float> data)
{
    const float maxValue = std::ranges::max(data);

    float expSum = 0.0f;
    for (float& valueRef : data)
    {
        valueRef -= maxValue;
        valueRef = std::exp(valueRef);
        expSum += valueRef;
    }

    for (float& valueRef : data)
        valueRef /= expSum;
}

std::vector<std::vector<float>> advantage_actor_critic::forward(const std::vector<float>& state) const
{
    return m_predictor.forward(state);
}

void advantage_actor_critic::store_episode(const std::vector<experience>& episode)
{
    std::lock_guard<std::mutex> lck{m_mtx};
    m_episodes.push_back(episode);
}

void advantage_actor_critic::train()
{
    std::lock_guard<std::mutex> lck{m_mtx};

    std::size_t experiences = 0;
    for (const std::vector<experience>& episode : m_episodes)
    {
        float discountedReturn = 0.0f;

        for (const auto& [activations, actionTaken, reward, predictedDiscountedReturn] : episode | std::views::reverse)
        {
            discountedReturn = reward + discountedReturn * m_gamma;
            const float advantage = discountedReturn - predictedDiscountedReturn;

            std::vector<float> outputLayer{activations.back()}; // *copied* to apply softmax to all but last neuron
            std::span<float> actionProbabilities(outputLayer.data(), outputLayer.size() - 1);
            ApplySoftmax(actionProbabilities);

            std::vector<float> gradient(m_actions + 1, 0.0f);
            for (std::size_t action = 0; action < m_actions; ++action)
                gradient[action] = advantage * (actionProbabilities[action] - ((action == actionTaken) ? 1.0f : 0.0f));
            gradient[m_actions] = -advantage;

            m_predictor.backward(activations, gradient);
        }

        experiences += episode.size();
    }

    m_predictor.scale_gradients(1.0f / static_cast<float>(experiences));
    m_predictor.update_weights_and_biases();
    m_episodes.clear();
}

advantage_actor_critic::advantage_actor_critic(
    const std::vector<std::size_t>& layerSizes,
    std::size_t actions,
    float learningRate,
    float gamma
)
    : m_predictor{layerSizes, learningRate},
    m_actions{actions},
    m_gamma{gamma},
    m_rng{std::random_device{}()}
{
}

void advantage_actor_critic::load_weights(const std::string& filepath)
{
    m_predictor.load_weights(filepath);
}

void advantage_actor_critic::load_biases(const std::string& filepath)
{
    m_predictor.load_biases(filepath);
}

void advantage_actor_critic::save_weights(const std::string& filepath)
{
    m_predictor.save_weights(filepath);
}

void advantage_actor_critic::save_biases(const std::string& filepath)
{
    m_predictor.save_biases(filepath);
}

void advantage_actor_critic::reset_critic_head()
{
    m_predictor.reset_critic_head();
}