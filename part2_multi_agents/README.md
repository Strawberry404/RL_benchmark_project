# Many agents learning together: IPPO, MAPPO, IDDPG and MADDPG

In [part 1](../part1_cartpole/README.md) one agent chose its own training data. Here there are several, and each one also
changes what the others see. While I learn, the others learn too.

I tried it in two situations:

| Together: IPPO and MAPPO | Against each other: IDDPG and MADDPG |
|---|---|
| <img src="results/benchmark_ppo/ippo_N10_seed0/trained.gif" width="400" alt="10 agents after IPPO training, each heading for its own goal"> | <img src="results/benchmark_ddpg_vmas/maddpg_16v4_seed0/trained.gif" width="400" alt="16 chasers against 4 prey after MADDPG training"> |
| Each agent goes to its own goal without hitting the others. Here, 10 agents trained with IPPO. | Chasers (red) try to touch the prey (green). Here, 16 against 4, trained with MADDPG. |
| From 3 to 100 agents | 4 vs 1, 8 vs 2 and 16 vs 4 |

Each pair has the same difference. In IPPO and IDDPG, the critic listens to one agent. In MAPPO and MADDPG, it sees the
whole team.

So the question is: **does it help if the critic sees the whole team, and does that still hold when the team grows?**

![IPPO and MAPPO with 10 agents](results/benchmark_ppo/compare_N10.png)

## The short answer

- **No clear winner.** With 3 and 10 agents the two curves are almost the same. With 50 and 75 IPPO ends higher, with 100
  MAPPO does. That is one seed each, so I can't call it a difference.
- **The reward goes up in every run, but it hides the real result.** With 100 agents it reaches 55 to 60, and fewer than
  1 agent in 100 is on its goal at the end.
- **The policy trained with 3 agents does better at 10 than the ones trained with 10.** It puts 39% (IPPO) and 48%
  (MAPPO) of the agents on their goal, against 7%, without any retraining.
- **Chasers against prey: the critic that sees the team stands out only in the biggest game.** With 16 vs 4, MADDPG
  chasers touch the same prey 6 to 13 times more than IDDPG chasers. With 4 vs 1 and 8 vs 2 they don't.

<!-- RESULTS:START -->
| Agents | Method | Final reward | On goal | Distance left | Collisions per agent | Training time |
|---|---|---|---|---|---|---|
| 3 | IPPO | 2.8 | 18.3% | 0.48 | 0 | 0.8 min |
| 3 | MAPPO | 2.7 | 16.7% | 0.52 | 0 | 0.9 min |
| 10 | IPPO | 10.4 | 7.5% | 0.56 | 0 | 1.4 min |
| 10 | MAPPO | 10.5 | 7.0% | 0.56 | 0.020 | 1.4 min |
| 50 | IPPO | 44.0 | 0.1% | 3.24 | 0.016 | 13.3 min |
| 50 | MAPPO | 37.9 | 0.1% | 3.37 | 0.008 | 13.3 min |
| 75 | IPPO | 48.6 | 0.07% | 4.37 | 0.003 | 26.7 min |
| 75 | MAPPO | 33.6 | 0.07% | 4.67 | 0.001 | 25.7 min |
| 100 | IPPO | 54.5 | 0.15% | 5.26 | 0 | 45.6 min |
| 100 | MAPPO | 60.1 | 0.05% | 5.24 | 0 | 43.5 min |

Final reward: last training iteration, with exploration. The other scores: 20 test episodes without exploration, measured
at step 100. Seed 0 only.
<!-- RESULTS:END -->

## The task

VMAS `navigation`. Every agent has its own goal and must reach it without hitting the others. An episode stops when the
whole team is on its goals, or after 100 steps.

| Word | What it means here |
|---|---|
| Observation | My position, my speed, the vector to my goal, and 12 lidar rays that see other agents nearby |
| Reward | How much closer **the whole team** got to its goals, minus 1 when I collide |
| Shared policy | One network used by every agent, each with its own observation |
| On goal | Less than 0.1 from the goal at the last step |
| Zero-shot | Tested on a team size it was never trained on |

When the team grows I make the arena bigger, so that the density of agents stays the same.

## IPPO and MAPPO: who does the critic listen to?

Both use the PPO from part 1: same clip, same GAE. The policy only ever sees its own agent's observation. One thing
changes:

| | The critic sees | In code |
|---|---|---|
| IPPO | One agent's observation | `centralised=False` |
| MAPPO | The observations of the whole team, side by side | `centralised=True` |

The critic is only needed for training. Once trained, MAPPO agents act alone too.

**The price of MAPPO:** the critic's input grows with the team. With 100 agents it reads 100 observations at once.

## The reward that looked too good

From 3 to 100 agents, the final reward goes from about 3 to about 55. That is not 20 times better.

**The reward is a sum over the team.** Each agent gets the progress of everybody added up, so more agents means a bigger
number. What I care about is how much of the way each agent covered:

| Agents | Distance at the start | Left after IPPO | Left after MAPPO | Left going straight |
|---|---|---|---|---|
| 3 | 1.11 | 0.48 | 0.52 | 0.00 |
| 10 | 1.89 | 0.56 | 0.56 | 0.02 |
| 50 | 4.33 | 3.24 | 3.37 | 1.24 |
| 75 | 5.27 | 4.37 | 4.67 | 2.02 |
| 100 | 6.05 | 5.26 | 5.24 | 2.74 |

The last column is an agent that drives straight to its goal, with collisions switched off. It learns nothing: it only
shows what is possible in 100 steps.

- **Part of the problem is my setup.** The arena grows but the episode stays at 100 steps. With 100 agents, even going
  straight only puts 22% of them on their goal.
- **The rest is learning.** There is still a big gap between 5.2 and 2.74.

My guess is that the shared reward is to blame: with 100 agents, my own progress is one voice in a hundred, so it is hard
to know if my action was good. I haven't tested that yet.

## Train small, play big

I took the policy trained with 3 agents and put it in the bigger teams, without retraining.

| Agents | Method | On goal: trained at this size | On goal: trained with 3 | Distance left: this size | Distance left: with 3 | Collisions: this size | Collisions: with 3 |
|---|---|---|---|---|---|---|---|
| 10 | IPPO | 7.5% | **39.0%** | 0.56 | **0.41** | **0** | 0.030 |
| 10 | MAPPO | 7.0% | **48.0%** | 0.56 | **0.48** | **0.020** | 0.070 |
| 50 | IPPO | 0.1% | **3.5%** | **3.24** | 3.49 | **0.016** | 0.128 |
| 50 | MAPPO | 0.1% | **8.4%** | **3.37** | 3.86 | **0.008** | 0.068 |
| 75 | IPPO | 0.07% | **2.3%** | **4.37** | 4.67 | **0.003** | 0.303 |
| 75 | MAPPO | 0.07% | **4.5%** | **4.67** | 5.14 | **0.001** | 0.123 |
| 100 | IPPO | 0.15% | **0.8%** | **5.26** | 5.70 | **0** | 0.382 |
| 100 | MAPPO | 0.05% | **2.7%** | **5.24** | 6.20 | **0** | 0.213 |

- **With 10 agents it wins on goals and distance**, and pays with a few more collisions.
- **From 50 agents it is a trade.** More agents finish, but the average agent ends further away and collides more. It
  learned in a small arena and never saw goals that far.

## Every team size

**Training curves** (the vertical scales differ, because the reward grows with the team)

<p>
  <img src="results/benchmark_ppo/compare_N3.png" width="19%" alt="IPPO and MAPPO, 3 agents">
  <img src="results/benchmark_ppo/compare_N10.png" width="19%" alt="IPPO and MAPPO, 10 agents">
  <img src="results/benchmark_ppo/compare_N50.png" width="19%" alt="IPPO and MAPPO, 50 agents">
  <img src="results/benchmark_ppo/compare_N75.png" width="19%" alt="IPPO and MAPPO, 75 agents">
  <img src="results/benchmark_ppo/compare_N100.png" width="19%" alt="IPPO and MAPPO, 100 agents">
</p>

**IPPO after training: 3, 10 and 100 agents**

<p>
  <img src="results/benchmark_ppo/ippo_N3_seed0/trained.gif" width="32%" alt="IPPO with 3 agents">
  <img src="results/benchmark_ppo/ippo_N10_seed0/trained.gif" width="32%" alt="IPPO with 10 agents">
  <img src="results/benchmark_ppo/ippo_N100_seed0/trained.gif" width="32%" alt="IPPO with 100 agents">
</p>

**MAPPO after training: 3, 10 and 100 agents**

<p>
  <img src="results/benchmark_ppo/mappo_N3_seed0/trained.gif" width="32%" alt="MAPPO with 3 agents">
  <img src="results/benchmark_ppo/mappo_N10_seed0/trained.gif" width="32%" alt="MAPPO with 10 agents">
  <img src="results/benchmark_ppo/mappo_N100_seed0/trained.gif" width="32%" alt="MAPPO with 100 agents">
</p>

## Chasers and prey: IDDPG vs MADDPG

<!-- DDPG:START -->
So far everybody was on the same side. Now there are two: **chasers** want to touch the prey, **prey** want to get away.
What is good for one is bad for the other, so each side is a moving target for the other.

I also changed the kind of algorithm. PPO is on-policy. DDPG is **off-policy** and **deterministic**.

### On-policy and off-policy

The difference is what happens to the data after an update.

**On-policy (IPPO, MAPPO): learn from it, then throw it away**

```mermaid
flowchart LR
    P["Current policy"] -->|"plays 6,000 steps"| B["Fresh batch"]
    B -->|"30 epochs"| U["PPO update"]
    U -->|"new policy"| P
    B -.->|"after the update"| T["Thrown away"]
```

**Off-policy (IDDPG, MADDPG): keep it and come back to it**

```mermaid
flowchart LR
    P["Current policy + noise"] -->|"plays 6,000 steps"| R[("Replay buffer<br/>last 100,000 steps")]
    R -->|"100 random batches of 256"| U["DDPG update"]
    U -->|"new policy"| P
    R -.->|"when full, oldest first"| T["Thrown away"]
```

PPO compares the new policy with the one that played the data. If the data is too old, that comparison means nothing.
DDPG doesn't need it: its critic asks "what is this action worth in this state?", and an old step can still help to
answer that, whoever played it.

### The replay buffer

It is a big memory of single steps:

```math
\mathcal{D} = \{(o,\ a,\ r,\ o',\ d)\}
```

what I saw, what I did, what I got, what I saw next, and whether the episode ended there.

```python
buffers[g] = ReplayBuffer(storage=LazyTensorStorage(100_000, device="cpu"),
                          sampler=RandomSampler(), batch_size=256)
buffers[g].extend(batch)       # the new steps go in, the old ones stay
data = buffers[g].sample()     # 256 random steps, from any time
```

- **It mixes.** Steps played one after the other look alike. Random ones don't, so the updates are less biased towards
  what just happened.
- **It remembers.** 100,000 steps is about the last 17 iterations.
- **The catch with opponents:** the buffer also remembers how the *old* prey moved. The chasers partly train against prey
  that no longer exist.

One surprise when I counted: here a step is reused about 4 times before it leaves the buffer. PPO uses each one 30 times,
then drops it. Off-policy *allows* more reuse, but my settings don't use it much.

### DDPG: one action, not a distribution

PPO draws an action from probabilities. DDPG always gives the same action for the same observation:

```math
a = \mu_\theta(o)
```

Such a policy never tries anything new, so while it plays I add noise, which shrinks from 0.9 to 0.1 during the first
half of the training:

```math
a = \mu_\theta(o) + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2)
```

**The critic** learns what an action is worth. Its target is the reward plus what comes next:

```math
y = r + \gamma\,(1 - d)\;Q_{\bar\phi}\big(o',\ \mu_\theta(o')\big)
\qquad
L(\phi) = \mathbb{E}_{\mathcal{D}}\Big[\big(Q_\phi(o, a) - y\big)^2\Big]
```

**The policy** moves towards the actions the critic likes:

```math
L(\theta) = -\,\mathbb{E}_{\mathcal{D}}\Big[Q_\phi\big(o,\ \mu_\theta(o)\big)\Big]
```

**The target critic** $`\bar\phi`$ is a slow copy. Without it, the critic would chase its own predictions:

```math
\bar\phi \leftarrow \tau\,\phi + (1 - \tau)\,\bar\phi, \qquad \tau = 0.005
```

```python
loss = DDPGLoss(actor_network=policy, value_network=critic, delay_value=True, loss_function="l2")
loss.make_value_estimator(ValueEstimators.TD0, gamma=0.99)
target = SoftUpdate(loss, tau=0.005)
```

### IDDPG and MADDPG: the same question again

| | The critic of agent *i* | In code |
|---|---|---|
| IDDPG | $`Q(o_i,\ a_i)`$ | `centralised=False` |
| MADDPG | $`Q(o_1, \dots, o_n,\ a_1, \dots, a_n)`$ | `centralised=True` |

```mermaid
flowchart LR
    subgraph play["Playing: each agent alone"]
        O1["observation 1"] --> A1["policy"] --> C1["action 1"]
        O2["observation 2"] --> A2["policy"] --> C2["action 2"]
    end
    subgraph train["Training only"]
        Q["MADDPG critic<br/>sees the whole team"]
    end
    O1 & O2 & C1 & C2 -.-> Q
```

Here *n* is **my own team**, not the opponents. The original MADDPG critic also gets the opponents' actions, so mine is a
smaller version of it.

### The task

VMAS `simple_tag`. The prey are faster (1.3 against 1.0), the chasers are more numerous, and there are obstacles.

| Chasers | Prey | Obstacles |
|---|---|---|
| 4 | 1 | 2 |
| 8 | 2 | 4 |
| 16 | 4 | 8 |

Every step where a chaser touches a prey gives +10 to **all** the chasers and −10 to that prey. A prey stuck against a
wall is therefore counted again at every step, and the reward explodes.

### What happened

| Teams | Method | Contacts per prey, last 10 iterations | Lowest and highest | Training time |
|---|---|---|---|---|
| 4 vs 1 | IDDPG | 20.6 | 0.3 to 65.6 | 14.3 min |
| 4 vs 1 | MADDPG | 0.4 | 0.1 to 1.8 | 11.0 min |
| 8 vs 2 | IDDPG | 8.2 | 3.4 to 17.4 | 28.9 min |
| 8 vs 2 | MADDPG | 10.7 | 5.2 to 17.8 | 27.5 min |
| 16 vs 4 | IDDPG | 3.8 | 1.8 to 6.0 | 85.4 min |
| 16 vs 4 | MADDPG | **36.7** | 26.9 to 58.1 | 108.5 min |

One contact = one chaser touching one prey during one step, per episode, measured during training with the noise on.
Seed 0 only.

<p>
  <img src="results/benchmark_ddpg_vmas/compare_4v1.png" width="32%" alt="IDDPG and MADDPG, 4 chasers against 1 prey">
  <img src="results/benchmark_ddpg_vmas/compare_8v2.png" width="32%" alt="IDDPG and MADDPG, 8 chasers against 2 prey">
  <img src="results/benchmark_ddpg_vmas/compare_16v4.png" width="32%" alt="IDDPG and MADDPG, 16 chasers against 4 prey">
</p>

*Reward per training iteration: chasers on the left of each image, prey on the right.*

**With 4 vs 1 and 8 vs 2, the curves never settle.** With 4 vs 1, the IDDPG chasers get almost nothing from iteration 4
to 37, climb to 656 at iteration 46, and are back at 37 at the end.

**With 16 vs 4, the two methods split.** Both jump around at first. From iteration 21, the MADDPG chasers climb from 90 to
2,322, and they are still climbing when the training stops. The IDDPG chasers go the other way: up to 1,042 at iteration
10, then down to 186. Over the last 10 iterations, a MADDPG prey gets touched about 10 times more than an IDDPG one.

**The two curves are a mirror.** What the chasers win, the prey lose. So a high reward can mean good chasers or bad prey,
and the curve can't tell me which. The matches at the end help with that.

So I looked at the agents.

**IDDPG: 4 vs 1, 8 vs 2 and 16 vs 4** (chasers in red, prey in green)

<p>
  <img src="results/benchmark_ddpg_vmas/iddpg_4v1_seed0/trained.gif" width="32%" alt="IDDPG, 4 chasers against 1 prey">
  <img src="results/benchmark_ddpg_vmas/iddpg_8v2_seed0/trained.gif" width="32%" alt="IDDPG, 8 chasers against 2 prey">
  <img src="results/benchmark_ddpg_vmas/iddpg_16v4_seed0/trained.gif" width="32%" alt="IDDPG, 16 chasers against 4 prey">
</p>

**MADDPG: 4 vs 1, 8 vs 2 and 16 vs 4**

<p>
  <img src="results/benchmark_ddpg_vmas/maddpg_4v1_seed0/trained.gif" width="32%" alt="MADDPG, 4 chasers against 1 prey">
  <img src="results/benchmark_ddpg_vmas/maddpg_8v2_seed0/trained.gif" width="32%" alt="MADDPG, 8 chasers against 2 prey">
  <img src="results/benchmark_ddpg_vmas/maddpg_16v4_seed0/trained.gif" width="32%" alt="MADDPG, 16 chasers against 4 prey">
</p>

Each GIF is a single episode, so this is what I see, not a score:

- **Often, the chasers don't chase.** They go to a wall or a corner and stay there, whatever the prey does. With IDDPG 16
  vs 4, all 16 end up in the same corner.
- **MADDPG 16 vs 4 is the exception.** Most of the chasers gather on the top wall with the four prey squeezed between
  them. A few others stay stuck on the right.
- **The prey help.** They run to the wall by themselves, and once there they are easy to hold.

My guess for the corners: the reward only comes on contact, so most steps say nothing about the direction to take, and the
policy ends up pushing at full speed one way. With 16 chasers and 4 prey, contacts by luck are more frequent, so there is
more to learn from. A small reward for getting closer (`shape_adversary_rew=True`) would test that.

### Who beats whom

The fair comparison is to mix them: the chasers of one method against the prey of the other.

| Teams | IDDPG chasers, IDDPG prey | IDDPG chasers, MADDPG prey | MADDPG chasers, IDDPG prey | MADDPG chasers, MADDPG prey |
|---|---|---|---|---|
| 4 vs 1 | 3.2 | 34.9 | 2.3 | 0.2 |
| 8 vs 2 | 51.6 | 15.2 | 34.9 | 19.6 |
| 16 vs 4 | 19.9 | 21.6 | **121.4** | **286.6** |

*Contacts per episode, all prey together, over 100 episodes without noise. Raw scores:
[cross_play.csv](results/benchmark_ddpg_vmas/cross_play.csv).*

- **With 16 vs 4, the MADDPG chasers score more against both kinds of prey.** They touch 6 times more than the IDDPG
  chasers against the IDDPG prey (121 against 20), and 13 times more against the MADDPG prey (287 against 22).
- **But part of their big reward came from their own prey.** The same chasers get 287 against the MADDPG prey and 121
  against the IDDPG ones.
- **In the smaller games there is no winner.** With 4 vs 1 the IDDPG chasers do better against both prey. With 8 vs 2 it
  depends on who they meet.
- **Being good against your training partner is not being good.** With 4 vs 1, the MADDPG prey is almost never touched by
  the chasers it trained with (0.2), and 35 times per episode by chasers it had never met.

**The 12 fights** (chasers in red, prey in green). In each row, the four fights start from the same positions.

| Teams | IDDPG chasers, IDDPG prey | IDDPG chasers, MADDPG prey | MADDPG chasers, IDDPG prey | MADDPG chasers, MADDPG prey |
|---|---|---|---|---|
| 4 vs 1 | <img src="results/benchmark_ddpg_vmas/who_beats_whom/4v1_iddpg_chasers_vs_iddpg_prey_seed0.gif" width="200" alt="4 vs 1, IDDPG chasers against IDDPG prey"> | <img src="results/benchmark_ddpg_vmas/who_beats_whom/4v1_iddpg_chasers_vs_maddpg_prey_seed0.gif" width="200" alt="4 vs 1, IDDPG chasers against MADDPG prey"> | <img src="results/benchmark_ddpg_vmas/who_beats_whom/4v1_maddpg_chasers_vs_iddpg_prey_seed0.gif" width="200" alt="4 vs 1, MADDPG chasers against IDDPG prey"> | <img src="results/benchmark_ddpg_vmas/who_beats_whom/4v1_maddpg_chasers_vs_maddpg_prey_seed0.gif" width="200" alt="4 vs 1, MADDPG chasers against MADDPG prey"> |
| 8 vs 2 | <img src="results/benchmark_ddpg_vmas/who_beats_whom/8v2_iddpg_chasers_vs_iddpg_prey_seed0.gif" width="200" alt="8 vs 2, IDDPG chasers against IDDPG prey"> | <img src="results/benchmark_ddpg_vmas/who_beats_whom/8v2_iddpg_chasers_vs_maddpg_prey_seed0.gif" width="200" alt="8 vs 2, IDDPG chasers against MADDPG prey"> | <img src="results/benchmark_ddpg_vmas/who_beats_whom/8v2_maddpg_chasers_vs_iddpg_prey_seed0.gif" width="200" alt="8 vs 2, MADDPG chasers against IDDPG prey"> | <img src="results/benchmark_ddpg_vmas/who_beats_whom/8v2_maddpg_chasers_vs_maddpg_prey_seed0.gif" width="200" alt="8 vs 2, MADDPG chasers against MADDPG prey"> |
| 16 vs 4 | <img src="results/benchmark_ddpg_vmas/who_beats_whom/16v4_iddpg_chasers_vs_iddpg_prey_seed0.gif" width="200" alt="16 vs 4, IDDPG chasers against IDDPG prey"> | <img src="results/benchmark_ddpg_vmas/who_beats_whom/16v4_iddpg_chasers_vs_maddpg_prey_seed0.gif" width="200" alt="16 vs 4, IDDPG chasers against MADDPG prey"> | <img src="results/benchmark_ddpg_vmas/who_beats_whom/16v4_maddpg_chasers_vs_iddpg_prey_seed0.gif" width="200" alt="16 vs 4, MADDPG chasers against IDDPG prey"> | <img src="results/benchmark_ddpg_vmas/who_beats_whom/16v4_maddpg_chasers_vs_maddpg_prey_seed0.gif" width="200" alt="16 vs 4, MADDPG chasers against MADDPG prey"> |

**The chasers often go to the same place, whoever the prey are.** With 4 vs 1, the MADDPG chasers end in the top left
corner in both fights. With 16 vs 4, the IDDPG chasers go down and the MADDPG ones go to the right side, both times.

So a high score is not always a good hunt. The 287 comes with prey that run to the same side as the chasers: they meet at
the wall. These are single episodes, so I can't say how much of the score is chasing and how much is luck of the corner.
<!-- DDPG:END -->

## What I can't claim yet

**Why I stopped here:** my GPU is a small one (6 GB). The 16 trainings in this page already took about 7 and a half hours,
so I kept one seed and short runs. Most of the points below need more training time, not a new idea.

- **That IPPO and MAPPO are equal.** I have one seed. Part 1 showed how much a seed can change.
- **That they finished learning.** Each run is 10 iterations (60,000 team steps), and most curves are still going up.
- **That big teams are harder to coordinate.** The arena grows with the team and the 100 steps don't, so the distance and
  the team size change together.
- **That the critics learned the right thing.** The simulator reports the 100-step limit as a real ending, and I didn't
  correct it. It is the same mistake as in part 1, and it touches all four methods here.
- **That MADDPG learned to hunt with 16 vs 4.** It scores more against both kinds of prey, but it is one seed, and the
  GIFs look more like a favourite wall than a chase.
- **That "on goal" is fair with 3 agents.** When the whole team arrives, the episode restarts with new goals. A team that
  finishes early can then be measured in the middle of its next attempt, so 18% probably undersells it.

## Run it

```bash
pip install torch torchrl tensordict vmas numpy matplotlib pillow tqdm
python Ippo_mmap_impleentation.py --quick                          # smoke test
python Ippo_mmap_impleentation.py                                  # everything, seed 0
python Ippo_mmap_impleentation.py --agents 3 10 --seeds 0 1 2      # small teams, more seeds
python reach_check.py                                              # the "going straight" column
python fighting_agents_ddpg.py                                     # IDDPG vs MADDPG
python who_beats_whom.py                                           # the mixed matches and their GIFs
```

Finished runs are skipped, so it can be stopped and restarted. Scores go to `results/benchmark_ppo/summary.csv` and
`results/benchmark_ddpg_vmas/cross_play.csv`.

## Next

First, the 100-step limit handled properly in both benchmarks. Then more seeds on 3 and 10 agents, each agent rewarded
for its own progress only (`shared_rew=False`), and episodes that get longer when the arena grows. For the chasers, a
reward for getting closer.
