//
// Created by cartercpp on 12/24/26.
//

#pragma once

#include <vector>
#include <cstddef>

struct experience
{
    std::vector<std::vector<float>> m_activations;
    std::size_t m_actionTaken;
    float m_reward,
          m_predictedDiscountedReturn;
};