"""Redraw the GIFs from saved policy.pt files, bigger, without retraining.

python regif.py                          # every run in results/benchmark_ppo
python regif.py --size 1600 --zoom 2     # more pixels, wider view
Put this file next to benchmark_ppo.py.
"""
import argparse, glob, json, os, time

import torch
from PIL import Image
from torchrl.envs.utils import ExplorationType, set_exploration_type

from Ippo_mmap_impleentation import CFG, device, make_env, make_policy

p = argparse.ArgumentParser()
p.add_argument("--results", default="results/benchmark_ppo")
p.add_argument("--size", type=int, default=1200, help="image width and height in pixels")
p.add_argument("--zoom", type=float, default=None, help="bigger number = wider view")
a = p.parse_args()

for metrics in sorted(glob.glob(os.path.join(a.results, "*", "metrics.json"))):
    run = os.path.dirname(metrics)
    with open(metrics) as f:
        n = json.load(f)["n_agents"]
    start = time.time()
    env = make_env(n, 1, seed=2000)  # same seed as the first GIF: same episode
    net, policy = make_policy(env)
    net.load_state_dict(torch.load(os.path.join(run, "policy.pt"), map_location=device))

    scenario = env.base_env._env.scenario
    scenario.viewer_size = (a.size, a.size)
    if a.zoom:
        scenario.viewer_zoom = a.zoom

    frames = []
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        env.rollout(CFG["max_steps"], policy=policy, auto_cast_to_device=True,
                    break_when_any_done=False,
                    callback=lambda e, td: frames.append(
                        Image.fromarray(e.render(mode="rgb_array"))))
    path = os.path.join(run, "trained_big.gif")  # the first GIF is kept
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0)
    viewer = env.base_env._env.viewer
    if viewer is not None:
        viewer.close()
    env.close()
    print(f"{path}: {time.time() - start:.0f} s")