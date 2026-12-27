"""PPO on CartPole-v1.

Usage: python ppo_cartpole.py [seed]
"""
import sys

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
LR = 3e-4
GAMMA, LAM, CLIP_EPS = 0.99, 0.95, 0.2
ITERATIONS, STEPS_PER_BATCH, EPOCHS, MINIBATCH = 60, 2048, 10, 64


def mlp(out):
    return nn.Sequential(
        nn.Linear(4, 64), nn.Tanh(),
        nn.Linear(64, 64), nn.Tanh(),
        nn.Linear(64, out),
    )


def collect(env, actor, critic, state, ep_len):
    """Play STEPS_PER_BATCH steps. ep_len carries an unfinished episode across batches."""
    S, A, LP, R, V, D, ep_lens = [], [], [], [], [], [], []
    for _ in range(STEPS_PER_BATCH):
        s = torch.tensor(state, dtype=torch.float32)
        with torch.no_grad():
            dist = torch.distributions.Categorical(logits=actor(s))
            a = dist.sample()
            v = critic(s).item()
        state, r, term, trunc, _ = env.step(a.item())
        done = term or trunc

        # Time limit reached, pole still up: add the value of what would have followed.
        if trunc and not term:
            with torch.no_grad():
                r += GAMMA * critic(torch.tensor(state, dtype=torch.float32)).item()

        S.append(s)
        A.append(a)
        LP.append(dist.log_prob(a))
        R.append(r)
        V.append(v)
        D.append(float(done))

        ep_len += 1
        if done:
            ep_lens.append(ep_len)
            ep_len = 0
            state, _ = env.reset()

    with torch.no_grad():
        last_v = critic(torch.tensor(state, dtype=torch.float32)).item()
    batch = (torch.stack(S), torch.stack(A), torch.stack(LP),
             torch.tensor(R, dtype=torch.float32), torch.tensor(V), torch.tensor(D))
    return batch, state, ep_len, last_v, ep_lens


def compute_gae(rewards, values, dones, last_value):
    adv = torch.zeros(len(rewards))
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_v = last_value if t == len(rewards) - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + GAMMA * next_v * nonterminal - values[t]
        gae = delta + GAMMA * LAM * nonterminal * gae
        adv[t] = gae
    return adv


def update(actor, critic, opt, S, A, old_lp, adv, returns):
    for _ in range(EPOCHS):
        perm = torch.randperm(len(S))
        for i in range(0, len(S), MINIBATCH):
            idx = perm[i:i + MINIBATCH]
            dist = torch.distributions.Categorical(logits=actor(S[idx]))
            ratio = torch.exp(dist.log_prob(A[idx]) - old_lp[idx])
            surr1 = ratio * adv[idx]
            surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv[idx]
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = (critic(S[idx]).squeeze(-1) - returns[idx]).pow(2).mean()
            loss = policy_loss + 0.5 * value_loss - 0.01 * dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def main():
    torch.manual_seed(SEED)
    env = gym.make("CartPole-v1")
    actor, critic = mlp(2), mlp(1)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=LR)

    state, _ = env.reset(seed=SEED)
    ep_len, history = 0, []
    for it in range(ITERATIONS):
        (S, A, old_lp, R, V, D), state, ep_len, last_v, ep_lens = collect(
            env, actor, critic, state, ep_len)
        adv = compute_gae(R, V, D, last_v)
        returns = adv + V
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        update(actor, critic, opt, S, A, old_lp, adv, returns)

        history.append(sum(ep_lens) / max(len(ep_lens), 1))
        print(it, "mean episode length:", round(history[-1], 1))

    np.save(f"results/ppo_seed{SEED}.npy", np.array(history))
    plt.plot(history)
    plt.xlabel(f"iteration ({STEPS_PER_BATCH} steps each)")
    plt.ylabel("mean episode length")
    plt.title(f"PPO, CartPole-v1, seed={SEED}")
    plt.savefig(f"results/ppo_cartpole_seed{SEED}.png")


if __name__ == "__main__":
    main()