# A2C Wordle Solver

An Advantage Actor-Critic (A2C) agent that plays Wordle, implemented from scratch in modern C++ with no external ML libraries.

## The game

- 2,315 possible solutions (`wordle-solutions.txt`), 6 guesses per game.
- Feedback follows real Wordle rules: greens are marked first, then yellows are assigned from the remaining letter counts, so duplicate letters are handled correctly.
- After every guess, any word inconsistent with the observed color pattern is eliminated from the candidate set.

## The agent

- State: a 2,315-dimensional binary mask of the words still possible (1.0 = still possible).
- One shared MLP: 2315 → 512 → 256 → 2316. The first 2,315 outputs are action logits, one per word; the last output is the critic's value estimate. ReLU hidden layers, numerically stable softmax (max-subtracted) over the policy head.
- A2C update: advantage = discounted return (γ = 0.9) − predicted value. Policy gradient is advantage × (p − one-hot(action)); critic gradient is −advantage. Gradients are averaged over every experience in the batch, then one Adam step (β1 0.9, β2 0.999, ε 1e-8), learning rate 0.0003.
- Episodes run in parallel on a thread pool (`hardware_concurrency` − 1 workers), 64 episodes per batch.
- Reward: +10 for solving, −1 per wrong guess (−10 on the final guess), + log2 information gain from shrinking the candidate set, −5 for repeating a guess.

## The three stages

Each folder is a standalone stage with its own copy of the code and weights:

- `pretraining/` — trains from random weights with greedy action selection (highest-probability still-valid word). Saves `weights.txt` / `biases.txt` when you press Enter to stop.
- `reinforcement-learning/` — loads the pretrained weights, resets the critic head (its weights and bias zeroed), then trains with actions sampled from the policy. Saves on Enter.
- `demo/` — learning rate 0, loads the trained weights and plays endless random games in the terminal with colored letters (green / yellow / red), 250 ms per guess, 1 s pause on a solve. Press Enter to quit.

## Files (in each stage)

`main.cpp`, `advantage_actor_critic.hpp` / `.cpp`, `neural_network.hpp` / `.cpp`, `thread_pool.hpp` / `.cpp`, `experience.hpp`, `wordle-solutions.txt`, `weights.txt`, `biases.txt`.

## Build & run

No build-system files — compile a stage's sources directly, e.g.:

```
g++ -std=c++26 -O2 *.cpp -o wordle
```

Run from inside that stage's folder so it can find `wordle-solutions.txt`, `weights.txt`, and `biases.txt`.
