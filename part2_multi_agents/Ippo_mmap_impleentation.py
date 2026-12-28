"""Benchmark IPPO vs MAPPO on VMAS navigation, for several team sizes.

python benchmark_ppo.py --quick            # smoke test, a few minutes
python benchmark_ppo.py                    # full grid, 1 seed
python benchmark_ppo.py --agents 3 10 --seeds 0 1 2
Finished runs are skipped, so you can stop (Ctrl+C) and restart.
"""
import argparse, csv, json, math, os, time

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
from torchrl.envs import RewardSum, TransformedEnv
from torchrl.envs.libs.vmas import VmasEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import MultiAgentMLP, ProbabilisticActor, TanhNormal
from torchrl.objectives import ClipPPOLoss, ValueEstimators
from tqdm import tqdm

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ALGOS = {"ippo": False, "mappo": True}  # value = centralised critic?

CFG = dict(
    scenario="navigation", max_steps=100, frames_per_batch=6_000, n_iters=10,
    num_epochs=30, minibatch_size=400, lr=3e-4, max_grad_norm=1.0,
    clip_epsilon=0.2, gamma=0.99, lmbda=0.9, entropy_eps=1e-4,
)


def make_env(n_agents, num_envs, seed):
    side = math.sqrt(n_agents / 3)  # same density of agents for every team size
    env = VmasEnv(
        scenario=CFG["scenario"], num_envs=num_envs, continuous_actions=True,
        max_steps=CFG["max_steps"], device=device, seed=seed, n_agents=n_agents,
        world_spawning_x=side, world_spawning_y=side,
    )
    return TransformedEnv(env, RewardSum(in_keys=[env.reward_key],
                                         out_keys=[("agents", "episode_reward")]))


def mlp(env, n_out, centralised):
    return MultiAgentMLP(
        n_agent_inputs=env.observation_spec["agents", "observation"].shape[-1],
        n_agent_outputs=n_out, n_agents=env.n_agents, centralised=centralised,
        share_params=True, device=device, depth=2, num_cells=256,
        activation_class=torch.nn.Tanh,
    )


def make_policy(env):
    act_dim = env.full_action_spec[env.action_key].shape[-1]
    net = torch.nn.Sequential(mlp(env, 2 * act_dim, False), NormalParamExtractor())
    spec = env.full_action_spec_unbatched
    policy = ProbabilisticActor(
        module=TensorDictModule(net, in_keys=[("agents", "observation")],
                                out_keys=[("agents", "loc"), ("agents", "scale")]),
        spec=spec,
        in_keys=[("agents", "loc"), ("agents", "scale")],
        out_keys=[env.action_key],
        distribution_class=TanhNormal,
        distribution_kwargs={"low": spec[env.action_key].space.low,
                             "high": spec[env.action_key].space.high},
        return_log_prob=True,
        log_prob_key=("agents", "sample_log_prob"),
    )
    return net, policy


def train(algo, n_agents, seed):
    torch.manual_seed(seed)
    fpb, T = CFG["frames_per_batch"], CFG["max_steps"]
    env = make_env(n_agents, fpb // T, seed)
    net, policy = make_policy(env)
    critic = TensorDictModule(mlp(env, 1, ALGOS[algo]),
                              in_keys=[("agents", "observation")],
                              out_keys=[("agents", "state_value")])
    collector = Collector(env, policy, device=device, storing_device=device,
                          frames_per_batch=fpb, total_frames=fpb * CFG["n_iters"])
    buffer = ReplayBuffer(storage=LazyTensorStorage(fpb, device=device),
                          sampler=SamplerWithoutReplacement(),
                          batch_size=CFG["minibatch_size"])
    loss = ClipPPOLoss(actor_network=policy, critic_network=critic,
                       clip_epsilon=CFG["clip_epsilon"], entropy_coeff=CFG["entropy_eps"],
                       normalize_advantage=False)
    loss.set_keys(reward=env.reward_key, action=env.action_key,
                  sample_log_prob=("agents", "sample_log_prob"),
                  value=("agents", "state_value"),
                  done=("agents", "done"), terminated=("agents", "terminated"))
    loss.make_value_estimator(ValueEstimators.GAE, gamma=CFG["gamma"], lmbda=CFG["lmbda"])
    optim = torch.optim.Adam(loss.parameters(), CFG["lr"])

    rewards = []
    for data in tqdm(collector, total=CFG["n_iters"], desc=f"{algo} N={n_agents} seed={seed}"):
        shape = data.get_item_shape(("next", env.reward_key))
        for key in ("done", "terminated"):
            data.set(("next", "agents", key),
                     data.get(("next", key)).unsqueeze(-1).expand(shape))
        with torch.no_grad():
            loss.value_estimator(data, params=loss.critic_network_params,
                                 target_params=loss.target_critic_network_params)
        buffer.extend(data.reshape(-1))
        for _ in range(CFG["num_epochs"]):
            for _ in range(fpb // CFG["minibatch_size"]):
                vals = loss(buffer.sample())
                (vals["loss_objective"] + vals["loss_critic"] + vals["loss_entropy"]).backward()
                torch.nn.utils.clip_grad_norm_(loss.parameters(), CFG["max_grad_norm"])
                optim.step()
                optim.zero_grad()
        collector.update_policy_weights_()
        done = data.get(("next", "agents", "done"))
        rewards.append(data.get(("next", "agents", "episode_reward"))[done].mean().item())
    collector.shutdown()
    return net, rewards


def evaluate(net_state, n_agents, num_envs=20, seed=1000):
    """Metrics that do not depend on how the reward is scaled."""
    env = make_env(n_agents, num_envs, seed)
    net, policy = make_policy(env)
    net.load_state_dict(net_state)
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        roll = env.rollout(CFG["max_steps"], policy=policy, auto_cast_to_device=True,
                           break_when_any_done=False)
    agents = env.base_env._env.agents
    dist = torch.stack([(a.state.pos - a.goal.state.pos).norm(dim=-1) for a in agents], -1)
    out = dict(
        on_goal=(dist < agents[0].shape.radius).float().mean().item(),
        final_distance=dist.mean().item(),
        collisions_per_agent=-roll["next", "agents", "info", "agent_collisions"]
        .sum(1).mean().item(),
    )
    env.close()
    return out


def record_gif(net_state, n_agents, path, seed=2000):
    env = make_env(n_agents, 1, seed)
    net, policy = make_policy(env)
    net.load_state_dict(net_state)
    frames = []
    try:
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            env.rollout(CFG["max_steps"], policy=policy, auto_cast_to_device=True,
                        break_when_any_done=False,
                        callback=lambda e, td: frames.append(
                            Image.fromarray(e.render(mode="rgb_array"))))
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0)
    except Exception as err:  # a rendering problem must not lose a training run
        print(f"  GIF skipped: {type(err).__name__}: {err}")
    finally:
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
    if not runs:
        return
    for n in sorted({r["n_agents"] for r in runs}):
        plt.figure()
        for algo in ALGOS:
            curves = [r["rewards"] for r in runs if r["n_agents"] == n and r["algo"] == algo]
            if not curves:
                continue
            c = np.array(curves)
            x = np.arange(1, c.shape[1] + 1)
            plt.plot(x, c.mean(0), label=f"{algo.upper()} ({len(curves)} seed)")
            if len(curves) > 1:
                plt.fill_between(x, c.min(0), c.max(0), alpha=0.2)
        plt.title(f"navigation, {n} agents")
        plt.xlabel("Training iteration")
        plt.ylabel("Episode reward mean")
        plt.legend()
        plt.savefig(os.path.join(out, f"compare_N{n}.png"), dpi=150)
        plt.close()
    cols = ["algo", "n_agents", "seed", "minutes", "on_goal", "final_distance",
            "collisions_per_agent", "zero_on_goal", "zero_final_distance",
            "zero_collisions_per_agent"]
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(runs, key=lambda r: (r["n_agents"], r["algo"], r["seed"])))


#def benchmark(agents=(3, 10, 50, 75, 100), seeds=(0,), out="results/benchmark_ppo", gifs=True):
def benchmark(agents=(3, 10, 50, 75, 100), seeds=(0,), out="results/benchmark_ppo", gifs=True):

    os.makedirs(out, exist_ok=True)
    print(f"device: {device}")
    for seed in seeds:
        for n in sorted(agents):  # small teams first
            for algo in ALGOS:
                d = os.path.join(out, f"{algo}_N{n}_seed{seed}")
                if os.path.exists(os.path.join(d, "metrics.json")):
                    print("already done:", d)
                    continue
                os.makedirs(d, exist_ok=True)
                start = time.time()
                net, rewards = train(algo, n, seed)
                state = net.state_dict()
                torch.save(state, os.path.join(d, "policy.pt"))
                res = dict(algo=algo, n_agents=n, seed=seed, rewards=rewards,
                           minutes=round((time.time() - start) / 60, 1))
                res.update(evaluate(state, n))
                # Zero-shot: the policy trained with 3 agents, never retrained
                base = os.path.join(out, f"{algo}_N3_seed{seed}", "policy.pt")
                if n != 3 and os.path.exists(base):
                    zero = evaluate(torch.load(base, map_location=device), n)
                    res.update({f"zero_{k}": v for k, v in zero.items()})
                if gifs:
                    record_gif(state, n, os.path.join(d, "trained.gif"))
                with open(os.path.join(d, "metrics.json"), "w") as f:
                    json.dump(res, f, indent=2)
                plot_comparisons(out)
                print(f"  {d}: {res['minutes']} min, on_goal={res['on_goal']:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agents", type=int, nargs="+", default=[3, 10, 50, 75, 100])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-gifs", action="store_true")
    a = p.parse_args()
    out = "results/benchmark_ppo"
    if a.quick:
        CFG.update(n_iters=2, num_epochs=1)
        a.agents, out = [3, 10], "results/quick_test"
    benchmark(a.agents, a.seeds, out, gifs=not a.no_gifs)