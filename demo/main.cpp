#include <iostream>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>
#include <span>
#include <algorithm>
#include <ranges>
#include <random>
#include <thread>
#include <chrono>
#include <stop_token>
#include "advantage_actor_critic.hpp"

enum class COLOR { GREEN, YELLOW, BLACK };

static std::array<COLOR, 5> Evaluate(std::string_view word, std::string_view solution)
{
    std::array<COLOR, 5> colors;
    colors.fill(COLOR::BLACK);
    std::array<int, 26> remaining{};

    // Mark greens and count unmatched solution letters.
    for (std::size_t i = 0; i < 5; ++i) {
        if (word[i] == solution[i]) {
            colors[i] = COLOR::GREEN;
        } else {
            ++remaining[solution[i] - 'a'];
        }
    }

    // Mark yellows using the remaining letter counts.
    for (std::size_t i = 0; i < 5; ++i) {
        if (colors[i] == COLOR::GREEN)
            continue;

        if (remaining[word[i] - 'a'] > 0) {
            colors[i] = COLOR::YELLOW;
            --remaining[word[i] - 'a'];
        }
    }

    return colors;
}

void ApplySoftmax(std::span<float> data);

int main()
{
    std::vector<std::string> words;
    words.reserve(2315);

    {
        std::string word;
        std::ifstream file{"wordle-solutions.txt"};
        while (file >> word)
            words.push_back(word);
    }

    constexpr float learningRate = 0.0f,
                    gamma = 0.9f;

    advantage_actor_critic a2cAgent(
        {words.size(), 512, 256, words.size() + 1},
        words.size(),
        learningRate,
        gamma
    );

    a2cAgent.load_weights("weights.txt");
    a2cAgent.load_biases("biases.txt");

    std::cout << "\033[?25l";

    {
        std::jthread thr{[&](std::stop_token st) {
            std::mt19937_64 rng{std::random_device{}()};
            std::uniform_int_distribution<std::size_t> wordDist(0, words.size() - 1);

            while (!st.stop_requested())
            {
                const std::string &solution{words[wordDist(rng)]};
                std::vector<float> possibleSolutions(words.size(), 1.0f);

                std::cout << "\033[2J\033[0H";

                for (int iter = 0; iter < 6; ++iter)
                {
                    std::vector<std::vector<float>> activations{a2cAgent.forward(possibleSolutions)}; // non-const so it can be moved later
                    std::vector<float> outputLayer{activations.back()}; // *copied* to apply softmax to all but last neuron
                    std::span<float> actionProbabilities(outputLayer.data(), words.size());
                    ApplySoftmax(actionProbabilities);

                    const std::size_t action = std::ranges::max_element(actionProbabilities) - std::ranges::begin(actionProbabilities);
                    const std::string &guess{words[action]};
                    const std::array<COLOR, 5> guessColors{Evaluate(guess, solution)};

                    for (int i = 0; i < 5; ++i)
                    {
                        switch (guessColors[i])
                        {
                            case COLOR::BLACK:
                                std::cout << "\033[38;2;255;0;0m";
                                break;
                            case COLOR::YELLOW:
                                std::cout << "\033[38;2;255;255;0m";
                                break;
                            case COLOR::GREEN:
                                std::cout << "\033[38;2;0;255;0m";
                                break;
                        }

                        std::cout << guess[i];
                    }
                    std::cout << '\n';
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));

                    if (guess == solution)
                    {
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                        break;
                    }

                    for (std::size_t wordIndex = 0; wordIndex < words.size(); ++wordIndex)
                        if (possibleSolutions[wordIndex] == 1.0f)
                        {
                            const std::string &word{words[wordIndex]};
                            const std::array<COLOR, 5> wordColors{Evaluate(guess, word)};

                            if (wordColors != guessColors)
                                possibleSolutions[wordIndex] = 0.0f;
                        }
                }
            }
        }};
        std::cin.get();
    }
}
