#include <iostream>
#include <fstream>
#include <string>
#include <string_view>
#include <format>
#include <vector>
#include <set>
#include <span>
#include <random>
#include <utility>
#include <algorithm>
#include <ranges>
#include <limits>
#include <mutex>
#include <thread>
#include <stop_token>
#include "thread_pool.hpp"
#include "experience.hpp"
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

    constexpr std::size_t episodeBatchSize = 64;
    constexpr float learningRate = 0.0003f,
                    gamma = 0.9f;

    advantage_actor_critic a2cAgent(
        {words.size(), 512, 256, words.size() + 1},
        words.size(),
        learningRate,
        gamma
    );

    //a2cAgent.load_weights("weights.txt");
    //a2cAgent.load_biases("biases.txt");

    thread_pool pool(std::thread::hardware_concurrency() - 1);

    {
        std::jthread thr{[&](std::stop_token st) {
            while (!st.stop_requested())
            {
                std::mutex mtx;
                float totalRewardFromBatch = 0.0f;

                for (std::size_t episodeNumber = 0; episodeNumber < episodeBatchSize; ++episodeNumber)
                    pool.deploy([&]() {
                        std::mt19937_64 rng{std::random_device{}()};
                        std::uniform_int_distribution<std::size_t> wordDist(0, words.size() - 1);

                        const std::string& solution{words[wordDist(rng)]};
                        std::vector<float> possibleSolutions(words.size(), 1.0f);
                        std::vector<experience> episode;
                        float totalReward = 0.0f;
                        std::set<std::string> guesses;

                        for (int iter = 0; iter < 6; ++iter)
                        {
                            std::vector<std::vector<float>> activations{a2cAgent.forward(possibleSolutions)}; // non-const so it can be moved later
                            std::vector<float> outputLayer{activations.back()}; // *copied* to apply softmax to all but last neuron
                            std::span<float> actionProbabilities(outputLayer.data(), words.size());
                            ApplySoftmax(actionProbabilities);

                            std::size_t actionTaken = [&]() {
                                float highestValidActionProbability = std::numeric_limits<float>::lowest();
                                std::size_t validAction = 0;

                                for (std::size_t action = 0; action < possibleSolutions.size(); ++action)
                                    if ((possibleSolutions[action] != 0.0f)
                                        && (actionProbabilities[action] > highestValidActionProbability))
                                    {
                                        highestValidActionProbability = actionProbabilities[action];
                                        validAction = action;
                                    }

                                return validAction;
                            }();
                            const std::string& guess{words[actionTaken]};
                            const std::array<COLOR, 5> guessColors{Evaluate(guess, solution)};

                            const bool repeatedGuess = guesses.contains(guess);
                            guesses.insert(guess);

                            const std::size_t previousCount = std::ranges::count(possibleSolutions, 1.0f);
                            for (std::size_t wordIndex = 0; wordIndex < words.size(); ++wordIndex)
                                if (possibleSolutions[wordIndex] == 1.0f)
                                {
                                    const std::string& word{words[wordIndex]};
                                    const std::array<COLOR, 5> wordColors{Evaluate(guess, word)};

                                    if (wordColors != guessColors)
                                        possibleSolutions[wordIndex] = 0.0f;
                                }
                            const std::size_t currentCount = std::ranges::count(possibleSolutions, 1.0f);
                            const float informationGain = std::log2(
                                static_cast<float>(previousCount) / static_cast<float>(currentCount)
                            );

                            const float reward = [&]() {
                                if (std::ranges::all_of(guessColors, [](COLOR color){return color == COLOR::GREEN;}))
                                    return 10.0f;
                                else
                                    return (iter < 5) ? -1.0f : -10.0f;
                            }() + informationGain + (repeatedGuess ? -5.0f : 0.0f);
                            totalReward += reward;

                            experience ex{
                                .m_activations = std::move(activations),
                                .m_actionTaken = actionTaken,
                                .m_reward = reward,
                                .m_predictedDiscountedReturn = outputLayer.back()
                            };
                            episode.emplace_back(std::move(ex));

                            if (guess == solution)
                                break;
                        }

                        a2cAgent.store_episode(episode);
                        std::lock_guard<std::mutex> lck{mtx};
                        totalRewardFromBatch += totalReward;
                    });

                pool.wait();
                a2cAgent.train();

                std::cout << std::format("Total reward: {}\n", totalRewardFromBatch);
            }
        }};
        std::cin.get();
    }

    a2cAgent.save_weights("weights.txt");
    a2cAgent.save_biases("biases.txt");
}
