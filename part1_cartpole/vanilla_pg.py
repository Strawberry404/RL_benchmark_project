"""Policy gradient (REINFORCE with normalised returns) on CartPole-v1.

Usage: python vanilla_pg.py [seed]
"""
import sys

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
LR = 1e-3
GAMMA = 0.99
EPISODES = 500


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 2),
        )

    def forward(self, state):
        return torch.distributions.Categorical(logits=self.net(state))


def discounted_returns(rewards, gamma=GAMMA):
    returns, G = [], 0.0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.append(G)
    return returns[::-1]


def run_episode(env, policy, state):
    log_probs, rewards, done = [], [], False
    while not done:
        dist = policy(torch.tensor(state, dtype=torch.float32))
        action = dist.sample()
        log_probs.append(dist.log_prob(action))
        state, reward, terminated, truncated, _ = env.step(action.item())
        rewards.append(reward)
        done = terminated or truncated
    return log_probs, rewards


def main():
    torch.manual_seed(SEED)
    env = gym.make("CartPole-v1")
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=LR)
    lengths = []

    state, _ = env.reset(seed=SEED)
    for episode in range(EPISODES):
        log_probs, rewards = run_episode(env, policy, state)
        state, _ = env.reset()
        lengths.append(len(rewards))

        returns = torch.tensor(discounted_returns(rewards), dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        loss = -(torch.stack(log_probs) * returns).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if episode % 20 == 0:
            print(episode, "length:", len(rewards))

    np.save(f"results/vanilla_seed{SEED}lr{LR}.npy", np.array(lengths))
    plt.plot(lengths)
    plt.xlabel("episode")
    plt.ylabel("episode length")
    plt.title(f"Policy gradient, lr={LR}, seed={SEED}")
    plt.savefig(f"results/vanilla_pg_seed{SEED}lr{LR}.png")


if __name__ == "__main__":
    main()