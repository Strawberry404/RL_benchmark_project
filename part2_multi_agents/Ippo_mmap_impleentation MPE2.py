"""IPPO vs MAPPO on MPE2 simple_tag (chasers against prey).

python benchmark_tag.py --quick    # smoke test
python benchmark_tag.py            # full run
"""
import argparse, csv, json, os, time

import matplotlib
matplotlib.use("Agg")  # no window: plots are saved to files
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torchrl.collectors import Collector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage

from tensordict.nn import TensorDictSequential

from mpe2 import simple_tag_v4
from torchrl.envs import PettingZooWrapper, RewardSum, SerialEnv, TransformedEnv

from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import MultiAgentMLP, ProbabilisticActor, TanhNormal
from torchrl.objectives import ClipPPOLoss, ValueEstimators
from tqdm import tqdm

device = torch.device("cpu")  # MPE2 runs on CPU and the networks are small
ALGOS = {"ippo": False, "mappo": True}  # value = centralised critic?
GROUPS = ("adversary", "agent")  # chasers, prey

CFG = dict(
    max_steps=100, frames_per_batch=6_000, n_iters=50,
    num_epochs=10, minibatch_size=400, lr=3e-4, max_grad_norm=1.0,
    clip_epsilon=0.2, gamma=0.99, lmbda=0.9, entropy_eps=1e-2,
)

CONFIGS = [(3, 1), (6, 2), (9, 3)]  # (poursuivants, proies)

def make_env(n_adv, n_good, seed=0):
    raw = simple_tag_v4.parallel_env(
        num_good=n_good, num_adversaries=n_adv, num_obstacles=2,
        max_cycles=CFG["max_steps"], continuous_actions=True, render_mode="rgb_array")
    raw.reset(seed=seed)
    env = PettingZooWrapper(env=raw, return_state=False, group_map={
        "adversary": [f"adversary_{i}" for i in range(n_adv)],
        "agent": [f"agent_{i}" for i in range(n_good)],
    })
    env.set_seed(seed)
    return env


def mlp(env, group, n_out, centralised):
    return MultiAgentMLP(
        n_agent_inputs=env.observation_spec[group, "observation"].shape[-1],
        n_agent_outputs=n_out, n_agents=env.observation_spec[group, "observation"].shape[-2], centralised=centralised,
        share_params=True, device=device, depth=2, num_cells=256,
        activation_class=torch.nn.Tanh,
    )


def make_policy(env, group):
    spec = env.full_action_spec_unbatched[group, "action"]
    net = torch.nn.Sequential(mlp(env, group, 2 * spec.shape[-1], False), NormalParamExtractor())
    policy = ProbabilisticActor(
        module=TensorDictModule(net, in_keys=[(group, "observation")],
                                out_keys=[(group, "loc"), (group, "scale")]),
        spec=spec,
        in_keys=[(group, "loc"), (group, "scale")],
        out_keys=[(group, "action")],
        distribution_class=TanhNormal,
        distribution_kwargs={"low": spec.space.low, "high": spec.space.high},
        return_log_prob=True,
        log_prob_key=(group, "sample_log_prob"),
    )
    return net, policy


def load_policies(env, states):
    """states = {"adversary": state_dict, "agent": state_dict}"""
    policies = []
    for g in GROUPS:
        net, policy = make_policy(env, g)
        net.load_state_dict(states[g])
        policies.append(policy)
    return TensorDictSequential(*policies)


def train(algo, n_adv, n_good, seed):
    torch.manual_seed(seed)
    fpb = CFG["frames_per_batch"]
    env = SerialEnv(10, [lambda i=i: make_env(n_adv, n_good, seed * 100 + i)
                         for i in range(10)])
    env = TransformedEnv(env, RewardSum(
        in_keys=list(env.reward_keys),
        out_keys=[(g, "episode_reward") for g, _ in env.reward_keys]))

    nets, policies, losses, optims = {}, [], {}, {}

    for g in ("adversary", "agent"):              # la boucle commence ici
        nets[g], policy = make_policy(env, g)
        policies.append(policy)

        critic = TensorDictModule(mlp(env, g, 1, ALGOS[algo]),
                                  in_keys=[(g, "observation")],
                                  out_keys=[(g, "state_value")])

        loss = ClipPPOLoss(actor_network=policy, critic_network=critic,
                           clip_epsilon=CFG["clip_epsilon"],
                           entropy_coeff=CFG["entropy_eps"],
                           normalize_advantage=False)

        loss.set_keys(reward=(g, "reward"), action=(g, "action"),
                      sample_log_prob=(g, "sample_log_prob"),
                      value=(g, "state_value"),
                      advantage=(g, "advantage"),          # <-- les deux
                      value_target=(g, "value_target"),    # <-- nouvelles clés
                      done=(g, "done"), terminated=(g, "terminated"))

        loss.make_value_estimator(ValueEstimators.GAE,
                                  gamma=CFG["gamma"], lmbda=CFG["lmbda"])
        losses[g] = loss
        optims[g] = torch.optim.Adam(loss.parameters(), CFG["lr"])
                                                  # la boucle finit ici

    collector = Collector(env, TensorDictSequential(*policies), device=device,
                          storing_device=device, frames_per_batch=fpb,
                          total_frames=fpb * CFG["n_iters"])
    buffer = ReplayBuffer(storage=LazyTensorStorage(fpb, device=device),
                          sampler=SamplerWithoutReplacement(),
                          batch_size=CFG["minibatch_size"])
    rewards = {g: [] for g in losses}
    for data in tqdm(collector, total=CFG["n_iters"], desc=f"{algo} {n_adv}v{n_good}"):
        with torch.no_grad():
            for loss in losses.values():
                loss.value_estimator(data, params=loss.critic_network_params,
                                     target_params=loss.target_critic_network_params)
        buffer.extend(data.reshape(-1))
        for _ in range(CFG["num_epochs"]):
            for _ in range(fpb // CFG["minibatch_size"]):
                batch = buffer.sample()
                for g, loss in losses.items():
                    vals = loss(batch)
                    (vals["loss_objective"] + vals["loss_critic"] + vals["loss_entropy"]).backward()
                    torch.nn.utils.clip_grad_norm_(loss.parameters(), CFG["max_grad_norm"])
                    optims[g].step()
                    optims[g].zero_grad()
        collector.update_policy_weights_()
        for g in losses:
            done = data["next", g, "done"]
            rewards[g].append(data["next", g, "episode_reward"][done].mean().item())
    collector.shutdown()
    return {g: nets[g].state_dict() for g in nets}, rewards  # weights, not modules


def catches(states, n_adv, n_good, episodes=50, seed=1000):
    """Catches per episode: each chaser gets +10 for every chaser/prey contact."""
    env = make_env(n_adv, n_good, seed)
    policy = load_policies(env, states)
    total = []
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        for _ in range(episodes):
            roll = env.rollout(CFG["max_steps"], policy=policy)
            total.append(roll["next", "adversary", "reward"][:, 0].sum().item() / 10)
    env.close()
    return float(np.mean(total))


def record_gif(states, n_adv, n_good, path, seed=2000):
    env = make_env(n_adv, n_good, seed)
    frames = []
    try:
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            env.rollout(CFG["max_steps"], policy=load_policies(env, states),
                        callback=lambda e, td: frames.append(Image.fromarray(e.render())))
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0)
    except Exception as err:
        print(f"  GIF skipped: {type(err).__name__}: {err}")
    env.close()


def plot_comparisons(out):
    runs = []
    for name in sorted(os.listdir(out)):
        path = os.path.join(out, name, "metrics.json")
        if os.path.exists(path):
            with open(path) as f:
                runs.append(json.load(f))
    for conf in sorted({r["config"] for r in runs}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, g in zip(axes, GROUPS):
            for algo in ALGOS:
                curves = [r["rewards"][g] for r in runs if r["config"] == conf and r["algo"] == algo]
                if curves:
                    c = np.array(curves)
                    ax.plot(np.arange(1, c.shape[1] + 1), c.mean(0), label=algo.upper())
            ax.set_title(f"{g}, {conf}")
            ax.set_xlabel("Training iteration")
            ax.legend()
        axes[0].set_ylabel("Episode reward mean")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"compare_{conf}.png"), dpi=150)
        plt.close(fig)


def cross_play(out, configs, seeds, episodes):
    """Chasers of one algorithm against prey of the other: the fair comparison."""
    rows = []
    for n_adv, n_good in configs:
        for seed in seeds:
            for a in ALGOS:
                for b in ALGOS:
                    pa = os.path.join(out, f"{a}_{n_adv}v{n_good}_seed{seed}", "policy.pt")
                    pb = os.path.join(out, f"{b}_{n_adv}v{n_good}_seed{seed}", "policy.pt")
                    states = {"adversary": torch.load(pa)["adversary"], "agent": torch.load(pb)["agent"]}
                    rows.append(dict(config=f"{n_adv}v{n_good}", seed=seed, chasers=a, prey=b,
                                     catches=catches(states, n_adv, n_good, episodes)))
    with open(os.path.join(out, "cross_play.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["config", "seed", "chasers", "prey", "catches"])
        w.writeheader()
        w.writerows(rows)


def benchmark(configs=CONFIGS, seeds=(0,), out="results/benchmark_tag", gifs=True, episodes=50):
    os.makedirs(out, exist_ok=True)
    for seed in seeds:
        for n_adv, n_good in configs:
            for algo in ALGOS:
                d = os.path.join(out, f"{algo}_{n_adv}v{n_good}_seed{seed}")
                if os.path.exists(os.path.join(d, "metrics.json")):
                    print("already done:", d)
                    continue
                os.makedirs(d, exist_ok=True)
                start = time.time()
                states, rewards = train(algo, n_adv, n_good, seed)
                torch.save(states, os.path.join(d, "policy.pt"))
                res = dict(algo=algo, config=f"{n_adv}v{n_good}", seed=seed, rewards=rewards,
                           minutes=round((time.time() - start) / 60, 1))
                if gifs:
                    record_gif(states, n_adv, n_good, os.path.join(d, "trained.gif"))
                with open(os.path.join(d, "metrics.json"), "w") as f:
                    json.dump(res, f, indent=2)
                plot_comparisons(out)
                print(f"  {d}: {res['minutes']} min")
    cross_play(out, configs, seeds, episodes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-gifs", action="store_true")
    a = p.parse_args()
    if a.quick:
        CFG.update(n_iters=2, num_epochs=1, frames_per_batch=2_000)
        benchmark([(3, 1), (6, 2)], a.seeds, "results/quick_tag", not a.no_gifs, episodes=3)
    else:
        benchmark(CONFIGS, a.seeds, gifs=not a.no_gifs)