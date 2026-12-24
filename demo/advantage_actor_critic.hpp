//
// Created by cartercpp on 12/24/26.
//

#pragma once

#include <vector>
#include <span>
#include <mutex>
#include <random>
#include <cstddef>
#include "neural_network.hpp"
#include "experience.hpp"

class advantage_actor_critic
{
public:

    // CONSTRUCTORS

    explicit advantage_actor_critic(
        const std::vector<std::size_t>& layerSizes,
        std::size_t actions,
        float learningRate,
        float gamma
    );
        //pre(layerSizes.size() >= 3)
        //pre(layerSizes.back() == actions + 1)
        //pre((learningRate > 0.0f) && (learningRate < 1.0f));

    // METHODS

    std::vector<std::vector<float>> forward(const std::vector<float>& state) const;
    void store_episode(const std::vector<experience>& episode);
    void train();

    void load_weights(const std::string& filepath);
    void load_biases(const std::string& filepath);
    void reset_critic_head();

    void save_weights(const std::string& filepath);
    void save_biases(const std::string& filepath);

private:

    neural_network m_predictor;
    std::vector<std::vector<experience>> m_episodes;
    std::mutex m_mtx;
    std::mt19937_64 m_rng;
    std::size_t m_actions;
    float m_gamma;
};