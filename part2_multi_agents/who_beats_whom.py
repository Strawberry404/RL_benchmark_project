"""Chasers of one method against prey of the other, from the saved policies. No training.

python who_beats_whom.py                  # every team size whose two policies are saved
python who_beats_whom.py --teams 4v1 8v2  # only these
python who_beats_whom.py --no-gifs        # scores only
Prints the README table and saves one GIF per fight in <out>/who_beats_whom/.
Scores already in cross_play.csv and GIFs already saved are not made again.
"""
import argparse, csv, os, time

TEAMS = {"4v1": (4, 1, 2), "8v2": (8, 2, 4), "16v4": (16, 4, 8)}  # chasers, prey, obstacles
ALGOS = ("iddpg", "maddpg")
COLS = ["config", "obstacles", "seed", "chasers", "prey", "catches"]


def read_scores(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {(r["config"], int(r["seed"]), r["chasers"], r["prey"]): float(r["catches"])
                for r in csv.DictReader(f)}


def save_score(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, COLS)
        if new:
            w.writeheader()
        w.writerow(row)


def play(out, teams, seed, episodes, scores, path, gifs=True):
    gif_dir = os.path.join(out, "who_beats_whom")
    todo = []
    for team in teams:
        for chasers in ALGOS:
            for prey in ALGOS:
                gif = os.path.join(gif_dir, f"{team}_{chasers}_chasers_vs_{prey}_prey_seed{seed}.gif")
                need_score = (team, seed, chasers, prey) not in scores
                need_gif = gifs and not os.path.exists(gif)
                if need_score or need_gif:
                    todo.append((team, chasers, prey, gif, need_score, need_gif))
    if not todo:
        return
    import torch  # slow imports, only when there is something to play
    from fighting_agents_ddpg import catches, device, record_gif
    for team, chasers, prey, gif, need_score, need_gif in todo:
        files = {a: os.path.join(out, f"{a}_{team}_seed{seed}", "policy.pt") for a in (chasers, prey)}
        missing = [f for f in files.values() if not os.path.exists(f)]
        if missing:
            print(f"skipped {team}, {chasers} vs {prey}: no {missing[0]} yet")
            continue
        name = f"{team}, {chasers} chasers vs {prey} prey"
        mix = {"adversary": torch.load(files[chasers], map_location=device)["adversary"],
               "agent": torch.load(files[prey], map_location=device)["agent"]}
        if need_score:
            start = time.time()
            score = catches(mix, *TEAMS[team], use_vmas=True, episodes=episodes)
            scores[team, seed, chasers, prey] = score
            save_score(path, dict(config=team, obstacles=TEAMS[team][2], seed=seed,
                                  chasers=chasers, prey=prey, catches=score))
            print(f"{name}: {score:.1f} ({time.time() - start:.0f} s)")
        if need_gif:  # one episode, same start for the four fights of a team size
            start = time.time()
            os.makedirs(gif_dir, exist_ok=True)
            record_gif(mix, *TEAMS[team], gif, use_vmas=True)
            if os.path.exists(gif):
                print(f"  {gif} ({time.time() - start:.0f} s)")


def print_table(scores, seed):
    pairs = [(a, b) for a in ALGOS for b in ALGOS]
    print("\n| Teams | " + " | ".join(f"{a.upper()} chasers, {b.upper()} prey" for a, b in pairs) + " |")
    print("|---" * (len(pairs) + 1) + "|")
    for team in TEAMS:
        cells = [f"{scores[team, seed, a, b]:.1f}" if (team, seed, a, b) in scores else "TODO"
                 for a, b in pairs]
        print(f"| {team.replace('v', ' vs ')} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--teams", nargs="+", choices=list(TEAMS), default=list(TEAMS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--no-gifs", action="store_true")
    p.add_argument("--out", default="results/benchmark_ddpg_vmas")
    a = p.parse_args()
    path = os.path.join(a.out, "cross_play.csv")
    scores = read_scores(path)
    play(a.out, a.teams, a.seed, a.episodes, scores, path, gifs=not a.no_gifs)
    print_table(scores, a.seed)
