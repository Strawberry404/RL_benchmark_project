# Same CartPole, two ways to learn: policy gradient vs PPO
<p>  <img src="results/3_after.gif" width="100%" alt="Double pendulum after training">
</p>

A policy picks the actions. The actions decide which states the agent sees. So the policy is also choosing its own
training data, and a bad policy collects bad data.

That is what I wanted to see with my own eyes: **when the policy gets one bad update, can it come back?**

I wrote both algorithms by hand in PyTorch and ran each one on 5 seeds.

![Policy gradient and PPO on CartPole, 5 seeds each](results/comparison_by_seed.png)

## The short answer

- **PPO reached 500 steps (the maximum) and stayed there on 5 seeds out of 5.**
- **Policy gradient at lr=0.01 did not hold 500 to the end on any seed.** Two seeds never learned, one fell almost
  immediately, one reached 500 and then dropped to about 10 steps, and one kept going up and down.

About 10 steps is worse than pushing at random, which lasts about 20. My guess is that the policy became almost certain
and kept pushing the same way, so it stopped exploring. I haven't checked that yet.

<!-- RESULTS:START -->
| Method | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| PPO, lr=0.0003 | 500 (123k) | 500 (123k) | 500 (123k) | 500 (123k) | 500 (123k) |
| Policy gradient, lr=0.01 | 9 (19k) | 9 (5k) | 9 (5k) | 131 (116k) | 9 (5k) |
| Policy gradient, lr=0.001 | 125 (84k) | 482 (138k) | 448 (132k) | 500 (125k) | 381 (114k) |

Mean episode length over the last 10% of training (500 is the maximum). In brackets: how many environment steps the run played.
<!-- RESULTS:END -->

## The task

A pole stands on a cart. At every step the agent pushes left or right, and it gets 1 point for each step the pole stays
up. An episode stops when the pole tips too far, when the cart leaves the track, or after 500 steps.

| Word | What it means here |
|---|---|
| Policy | The network that turns a state into probabilities for left and right |
| Episode | One attempt, from the start to the fall (or 500 steps) |
| Return | The rewards that came after an action, with later ones counting less |
| Critic | A second network that predicts the return from a state |
| Seed | The number that fixes the randomness, so a run can be repeated |

## Policy gradient: push what worked

Which way do I change the weights θ so that the expected return goes up?

```
∇J(θ) = E[ Σₜ ∇θ log πθ(aₜ|sₜ) · Gₜ ]
```

- `∇θ log πθ(aₜ|sₜ)` is the direction that makes the action I took more likely in that state.
- `Gₜ` is the discounted reward from that action until the end of the episode.

Multiply the two, and the push is as strong as things went well afterwards.

In code it is one line: `-(log_probs * returns).sum()`. The minus is there because the optimizer minimizes and I want to
maximize.

One detail: I normalize the returns. In CartPole every return is positive, so without this every action would get pushed
up, just some more than others. After normalizing, the below-average ones get pushed down.

**The weak spot:** nothing limits how far one update can move the policy.

## GAE: how much did we impress the critic?

A reward of 1 per step says nothing about whether an action was good. The advantage does: it is how much better things
went than the critic expected.

```
δₜ = rₜ + γV(sₜ₊₁) − V(sₜ)
Aₜ = δₜ + γλ · Aₜ₊₁
```

- `δₜ` is the surprise for one step: what I got, minus what the critic predicted.
- `γ` (0.99) sets how far-sighted the agent is. A reward 100 steps away is worth about 0.37 of a reward now.
- `λ` (0.95) sets who I trust more, the critic or the real rewards. At 0 I look one step ahead and inherit the critic's
  mistakes. At 1 I add up all the surprises, which is less biased but noisier.

It is computed backwards, from the last step to the first, and it resets at the end of an episode so that one attempt
doesn't get credit for the next one.

## PPO: learn, but don't drift too far

PPO reuses the same batch for 10 epochs. That only makes sense if the policy stays close to the one that played it.

```
ratio = πθ(aₜ|sₜ) / π_old(aₜ|sₜ)
L = E[ min( ratio · Aₜ, clip(ratio, 0.8, 1.2) · Aₜ ) ]
```

- The ratio measures the drift. 1 means no change, 1.2 means the action is now 20% more likely.
- Once a sample has moved past the clip in the direction that helps it, its gradient is zero. It stops pushing.

## My first PPO was wrong

<p>
  <img src="results/ppo_cartpole.png" width="48%" alt="First PPO run, swinging between about 170 and 500">
  <img src="results/ppo_cartpole_seed0.png" width="48%" alt="PPO after the fixes, holding 500">
</p>

The first version (left) kept swinging between about 170 and 500. I could have written "PPO is unstable". The problem
was my code:

1. A hidden layer had 6 neurons instead of 64. A typo.
2. An episode cut between two batches was counted as a short one.
3. Reaching the 500-step limit was treated like a fall, so the critic learned that surviving ends badly.

After fixing all three (right), it holds 500. I changed them together, so I can't say which one mattered most.

## Every seed

**PPO, lr=0.0003**

<p>
  <img src="results/ppo_cartpole_seed0.png" width="19%" alt="PPO seed 0">
  <img src="results/ppo_cartpole_seed1.png" width="19%" alt="PPO seed 1">
  <img src="results/ppo_cartpole_seed2.png" width="19%" alt="PPO seed 2">
  <img src="results/ppo_cartpole_seed3.png" width="19%" alt="PPO seed 3">
  <img src="results/ppo_cartpole_seed4.png" width="19%" alt="PPO seed 4">
</p>

**Policy gradient, lr=0.01** (the vertical scales differ: seeds 1, 2 and 4 never get near 500)

<p>
  <img src="results/vanilla_pg_seed0.png" width="19%" alt="Policy gradient lr 0.01 seed 0">
  <img src="results/vanilla_pg_seed1.png" width="19%" alt="Policy gradient lr 0.01 seed 1">
  <img src="results/vanilla_pg_seed2.png" width="19%" alt="Policy gradient lr 0.01 seed 2">
  <img src="results/vanilla_pg_seed3.png" width="19%" alt="Policy gradient lr 0.01 seed 3">
  <img src="results/vanilla_pg_seed4.png" width="19%" alt="Policy gradient lr 0.01 seed 4">
</p>

**Policy gradient, lr=0.001**

<p>
  <img src="results/vanilla_pg_seed0lr0.001.png" width="19%" alt="Policy gradient lr 0.001 seed 0">
  <img src="results/vanilla_pg_seed1lr0.001.png" width="19%" alt="Policy gradient lr 0.001 seed 1">
  <img src="results/vanilla_pg_seed2lr0.001.png" width="19%" alt="Policy gradient lr 0.001 seed 2">
  <img src="results/vanilla_pg_seed3lr0.001.png" width="19%" alt="Policy gradient lr 0.001 seed 3">
  <img src="results/vanilla_pg_seed4lr0.001.png" width="19%" alt="Policy gradient lr 0.001 seed 4">
</p>

<!-- TODO (Strawberry): one or two sentences on what lr=0.001 changed. -->

## What I can't claim yet

- **That the clip is the reason.** My PPO also has a critic, GAE, an entropy bonus and a different learning rate. The
  fair test is PPO with and without the clip, and nothing else changed.
- **That both had the same practice.** PPO played 122,880 steps. The lr=0.01 policy gradient runs stopped after 500
  episodes, so a seed stuck at 10 steps only played about 5,000. The table shows the steps for each run.
- **That this holds elsewhere.** CartPole is small, and 5 seeds is a start.

## Run it

```bash
pip install torch gymnasium numpy matplotlib
mkdir -p results
python ppo_cartpole.py 0     # the number is the seed
python vanilla_pg.py 0
python summarize.py          # table above + results/comparison.png
```

## Bonus: a harder pole

The same idea on a double pendulum in MuJoCo, this time with TorchRL instead of my own PPO: before, halfway through and
after a short training. It gets better, and it still falls.

<p>
  <img src="results/1_before.gif" width="32%" alt="Double pendulum before training">
  <img src="results/2_middle.gif" width="32%" alt="Double pendulum halfway through training">
  <img src="results/3_after.gif" width="32%" alt="Double pendulum after training">
</p>

## Next

PPO without the clip, then several agents learning at the same time (IPPO).