"""How far can agents get in 100 steps? Straight line to the goal, no collisions, no learning (CPU).

python reach_check.py
"""
import math,torch,vmas
torch.manual_seed(0)
for n in (3,10,50,75,100):
    s=math.sqrt(n/3); B=60
    e=vmas.make_env('navigation',num_envs=B,device='cpu',seed=1000,n_agents=n,collisions=False,world_spawning_x=s,world_spawning_y=s)
    D=lambda: torch.stack([(a.state.pos-a.goal.state.pos).norm(dim=-1) for a in e.agents],-1)
    d0=D(); p0=torch.stack([a.state.pos.clone() for a in e.agents],1)
    for _ in range(100):
        acts=[]
        for a in e.agents:
            u=4*(a.goal.state.pos-a.state.pos)-2*a.state.vel
            acts.append(u/u.norm(dim=-1,keepdim=True).clamp(min=1))
        e.step(acts)
    d=D(); moved=(torch.stack([a.state.pos for a in e.agents],1)-p0).norm(dim=-1)
    print(f'N={n} half-side={s:.2f} start={d0.mean():.2f} | straight line, 100 steps: final={d.mean():.2f} on_goal={(d<.1).float().mean():.2f} farthest travelled={moved.max():.2f}',flush=True)
