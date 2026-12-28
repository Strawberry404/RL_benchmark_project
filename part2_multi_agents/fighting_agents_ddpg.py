"""IDDPG vs MADDPG on simple_tag (chasers against prey), VMAS or MPE2. Off-policy.

python benchmark_ddpg.py --quick    # smoke test
python benchmark_ddpg.py            # full run on VMAS: 5, 10 and 20 agents
python benchmark_ddpg.py --mpe2     # same thing on MPE2 (CPU simulator)
Finished runs are skipped, so you can stop (Ctrl+C) and restart.
"""
import argparse, csv, json, math, os, time
from functools import partial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tensordict.nn import TensorDictModule, TensorDictSequential
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, RandomSampler, ReplayBuffer
from torchrl.envs import (ExplorationType, PettingZooWrapper, RewardSum, SerialEnv,
                          TransformedEnv, set_exploration_type)
from torchrl.envs.libs.vmas import VmasEnv
from torchrl.modules import AdditiveGaussianModule, MultiAgentMLP, ProbabilisticActor, TanhDelta
from torchrl.objectives import DDPGLoss, SoftUpdate, ValueEstimators
from tqdm import tqdm

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
GROUPS = ("adversary", "agent")                    # chasers, prey
ALGOS = {"iddpg": False, "maddpg": True}           # value = centralised critic?
CONFIGS = [(4, 1, 2), (8, 2, 4), (16, 4, 8)]       # (chasers, prey, obstacles)

CFG = dict(
    max_steps=100, frames_per_batch=6_000, n_iters=50,
    n_optimiser_steps=100, train_batch_size=256, memory_size=100_000,
    mpe2_envs=10, lr=3e-4, max_grad_norm=1.0, gamma=0.99, polyak_tau=0.005,
)


def make_mpe2_env(n_adv, n_good, n_obs, seed):
    """One MPE2 world (imported here so that VMAS runs don't need mpe2)."""
    from mpe2 import simple_tag_v4
    raw = simple_tag_v4.parallel_env(
        num_good=n_good, num_adversaries=n_adv, num_obstacles=n_obs,
        max_cycles=CFG["max_steps"], continuous_actions=True, render_mode="rgb_array")
    raw.reset(seed=seed)
    env = PettingZooWrapper(env=raw, return_state=False, group_map={
        "adversary": [f"adversary_{i}" for i in range(n_adv)],
        "agent": [f"agent_{i}" for i in range(n_good)],
    })
    env.set_seed(seed)
    return env


def make_env(n_adv, n_good, n_obs, num_envs, seed, use_vmas):
    if use_vmas:
        bound = math.sqrt((n_adv + n_good) / 5)  # bigger arena, same density of agents
        env = VmasEnv(
            scenario="simple_tag", num_envs=num_envs, continuous_actions=True,
            max_steps=CFG["max_steps"], device=device, seed=seed,
            num_good_agents=n_good, num_adversaries=n_adv, num_landmarks=n_obs, bound=bound,
        )
    else:  # MPE2: not vectorised and no `bound`, so several copies run one after another
        build = partial(make_mpe2_env, n_adv, n_good, n_obs, seed)
        env = build() if num_envs == 1 else SerialEnv(num_envs, build)
        env.set_seed(seed)
    keys = list(env.reward_keys)
    return TransformedEnv(env, RewardSum(in_keys=keys,
                                         out_keys=[(g, "episode_reward") for g, _ in keys]))


def mlp(n_in, n_out, n_agents, centralised):
    return MultiAgentMLP(
        n_agent_inputs=n_in, n_agent_outputs=n_out, n_agents=n_agents,
        centralised=centralised, share_params=True, device=device,
        depth=2, num_cells=256, activation_class=torch.nn.Tanh,
    )


def sizes(env, group):
    n_agents, obs_dim = env.observation_spec[group, "observation"].shape[-2:]
    return n_agents, obs_dim, env.full_action_spec[group, "action"].shape[-1]


def make_policy(env, group):
    """Deterministic actor: one precise action per observation."""
    n_agents, obs_dim, act_dim = sizes(env, group)
    net = mlp(obs_dim, act_dim, n_agents, False)
    spec = env.full_action_spec_unbatched[group, "action"]
    policy = ProbabilisticActor(
        module=TensorDictModule(net, in_keys=[(group, "observation")],
                                out_keys=[(group, "param")]),
        spec=spec,
        in_keys=[(group, "param")],
        out_keys=[(group, "action")],
        distribution_class=TanhDelta,
        distribution_kwargs={"low": spec.space.low, "high": spec.space.high},
        return_log_prob=False,
    )
    return net, policy


def make_critic(env, group, centralised):
    """Q(observation, action). centralised=True: MADDPG, the critic sees the whole team."""
    n_agents, obs_dim, act_dim = sizes(env, group)
    cat = TensorDictModule(lambda o, a: torch.cat([o, a], dim=-1),
                           in_keys=[(group, "observation"), (group, "action")],
                           out_keys=[(group, "obs_action")])
    q = TensorDictModule(mlp(obs_dim + act_dim, 1, n_agents, centralised),
                         in_keys=[(group, "obs_action")],
                         out_keys=[(group, "state_action_value")])
    return TensorDictSequential(cat, q)


def train(algo, n_adv, n_good, n_obs, seed, use_vmas=True):
    torch.manual_seed(seed)
    fpb = CFG["frames_per_batch"]
    num_envs = fpb // CFG["max_steps"] if use_vmas else CFG["mpe2_envs"]
    env = make_env(n_adv, n_good, n_obs, num_envs, seed, use_vmas)
    nets, policies, explore, losses, targets, optims, buffers = {}, {}, {}, {}, {}, {}, {}
    for g in GROUPS:
        nets[g], policies[g] = make_policy(env, g)
        # Exploration = the deterministic action plus noise that shrinks over time
        explore[g] = TensorDictSequential(policies[g], AdditiveGaussianModule(
            spec=policies[g].spec, action_key=(g, "action"), sigma_init=0.9, sigma_end=0.1,
            annealing_num_steps=fpb * CFG["n_iters"] // 2, device=device))
        losses[g] = DDPGLoss(actor_network=policies[g],
                             value_network=make_critic(env, g, ALGOS[algo]),
                             delay_value=True, loss_function="l2")
        losses[g].set_keys(state_action_value=(g, "state_action_value"), reward=(g, "reward"),
                           done=(g, "done"), terminated=(g, "terminated"))
        losses[g].make_value_estimator(ValueEstimators.TD0, gamma=CFG["gamma"])
        targets[g] = SoftUpdate(losses[g], tau=CFG["polyak_tau"])
        optims[g] = {
            "loss_actor": torch.optim.Adam(
                losses[g].actor_network_params.flatten_keys().values(), lr=CFG["lr"]),
            "loss_value": torch.optim.Adam(
                losses[g].value_network_params.flatten_keys().values(), lr=CFG["lr"]),
        }
        # Off-policy: this buffer keeps old experience across iterations
        buffers[g] = ReplayBuffer(storage=LazyTensorStorage(CFG["memory_size"], device="cpu"),
                                  sampler=RandomSampler(), batch_size=CFG["train_batch_size"])

    env_device = device if use_vmas else torch.device("cpu")  # MPE2 only runs on CPU
    collector = Collector(env, TensorDictSequential(*explore.values()),
                          env_device=env_device, policy_device=device, storing_device=env_device,
                          frames_per_batch=fpb, total_frames=fpb * CFG["n_iters"])
    rewards = {g: [] for g in GROUPS}
    for batch in tqdm(collector, total=CFG["n_iters"], desc=f"{algo} {n_adv}v{n_good} seed={seed}"):
        for g in GROUPS:  # the estimator needs done/terminated per agent
            shape = (*batch.get_item_shape(g), 1)
            for key in ("done", "terminated"):
                batch.set(("next", g, key), batch.get(("next", key)).unsqueeze(-1).expand(shape))
        for g in GROUPS:
            other = [o for o in GROUPS if o != g]
            buffers[g].extend(batch.exclude(*other, *[("next", o) for o in other]).reshape(-1))
            for _ in range(CFG["n_optimiser_steps"]):
                vals = losses[g](buffers[g].sample().to(device))
                for name, optim in optims[g].items():
                    vals[name].backward()
                    torch.nn.utils.clip_grad_norm_(optim.param_groups[0]["params"],
                                                   CFG["max_grad_norm"])
                    optim.step()
                    optim.zero_grad()
                targets[g].step()
            explore[g][-1].step(batch.numel())
        for g in GROUPS:
            done = batch["next", g, "done"]
            rewards[g].append(batch["next", g, "episode_reward"][done].mean().item())
    collector.shutdown()
    return {g: nets[g].state_dict() for g in GROUPS}, rewards


def load_policies(env, states):
    policies = []
    for g in GROUPS:
        net, policy = make_policy(env, g)
        net.load_state_dict(states[g])
        policies.append(policy)
    return TensorDictSequential(*policies)


def catches(states, n_adv, n_good, n_obs, use_vmas, episodes=100, seed=1000):
    """Catches per episode, no exploration noise (+10 per contact, shared by all chasers)."""
    num_envs = episodes if use_vmas else min(episodes, CFG["mpe2_envs"])
    env = make_env(n_adv, n_good, n_obs, num_envs, seed, use_vmas)
    policy = load_policies(env, states)
    totals = []
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        for _ in range(math.ceil(episodes / num_envs)):
            roll = env.rollout(CFG["max_steps"], policy=policy,
                               auto_cast_to_device=True, break_when_any_done=False)
            totals.append(roll["next", "adversary", "reward"][..., 0, 0].sum(-1).reshape(-1))
    env.close()
    return torch.cat(totals).mean().item() / 10


def record_gif(states, n_adv, n_good, n_obs, path, use_vmas, seed=2000):
    env = make_env(n_adv, n_good, n_obs, 1, seed, use_vmas)
    frames = []

    def snapshot(e, td):
        frame = e.render(mode="rgb_array") if use_vmas else e.render()
        frames.append(Image.fromarray(frame))

    try:
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            env.rollout(CFG["max_steps"], policy=load_policies(env, states),
                        auto_cast_to_device=True, break_when_any_done=False, callback=snapshot)
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0)
    except Exception as err:  # a rendering problem must not lose a training run
        print(f"  GIF skipped: {type(err).__name__}: {err}")
    finally:
        if use_vmas:
            viewer = getattr(env.base_env._env, "viewer", None)
            if viewer is not None:
                viewer.close()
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


def cross_play(out, configs, seeds, episodes, use_vmas):
    """Chasers of one algorithm against prey of the other: the fair comparison."""
    rows = []
    for n_adv, n_good, n_obs in configs:
        conf = f"{n_adv}v{n_good}"
        for seed in seeds:
            states = {a: torch.load(os.path.join(out, f"{a}_{conf}_seed{seed}", "policy.pt"),
                                    map_location=device) for a in ALGOS}
            for a in ALGOS:
                for b in ALGOS:
                    mix = {"adversary": states[a]["adversary"], "agent": states[b]["agent"]}
                    rows.append(dict(config=conf, obstacles=n_obs, seed=seed, chasers=a, prey=b,
                                     catches=catches(mix, n_adv, n_good, n_obs, use_vmas, episodes)))
    with open(os.path.join(out, "cross_play.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def benchmark(configs=CONFIGS, seeds=(0,), out=None, gifs=True, episodes=100, use_vmas=True):
    out = out or f"results/benchmark_ddpg_{'vmas' if use_vmas else 'mpe2'}"  # never mixed
    os.makedirs(out, exist_ok=True)
    print(f"simulator: {'VMAS' if use_vmas else 'MPE2'}, networks on {device}")
    for seed in seeds:
        for n_adv, n_good, n_obs in configs:
            for algo in ALGOS:
                d = os.path.join(out, f"{algo}_{n_adv}v{n_good}_seed{seed}")
                if os.path.exists(os.path.join(d, "metrics.json")):
                    print("already done:", d)
                    continue
                os.makedirs(d, exist_ok=True)
                start = time.time()
                states, rewards = train(algo, n_adv, n_good, n_obs, seed, use_vmas)
                torch.save(states, os.path.join(d, "policy.pt"))
                res = dict(algo=algo, config=f"{n_adv}v{n_good}", obstacles=n_obs, seed=seed,
                           rewards=rewards, minutes=round((time.time() - start) / 60, 1))
                if gifs:
                    record_gif(states, n_adv, n_good, n_obs, os.path.join(d, "trained.gif"), use_vmas)
                with open(os.path.join(d, "metrics.json"), "w") as f:
                    json.dump(res, f, indent=2)
                plot_comparisons(out)
                print(f"  {d}: {res['minutes']} min")
    cross_play(out, configs, seeds, episodes, use_vmas)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--mpe2", action="store_true", help="use MPE2 instead of VMAS")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-gifs", action="store_true")
    a = p.parse_args()
    use_vmas = not a.mpe2
    if a.quick:
        CFG.update(n_iters=2, frames_per_batch=1_000, n_optimiser_steps=5)
        benchmark([CONFIGS[0], CONFIGS[2]], a.seeds, f"results/quick_ddpg_{'vmas' if use_vmas else 'mpe2'}",
                  not a.no_gifs, episodes=10, use_vmas=use_vmas)
    else:
        benchmark(CONFIGS, a.seeds, gifs=not a.no_gifs, use_vmas=use_vmas)