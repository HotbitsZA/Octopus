#!/usr/bin/env python3
"""Generate a synthetic but learnable Octopus dataset.

The point is to have data that exercises the whole pipeline (train -> save ->
load -> predict -> evaluate) out of the box, with a genuine signal so accuracy
lands comfortably above the 1/3 random baseline. Swap in real data later; the
on-disk format is identical.

Record format (one per line):

    homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam[,result]

`result` is 1 (home win), 2 (draw), 3 (away win) and is only present in the
training/evaluation files.

Usage:
    python3 tools/generate_sample_data.py [--out DIR] [--teams N] [--train N] ...
"""

import argparse
import math
import os
import random

TEAM_NAMES = [
    "Barcelona", "Real Madrid", "Atletico", "Sevilla", "Villarreal",
    "Real Sociedad", "Athletic", "Betis", "Valencia", "Osasuna",
    "Celta", "Rayo", "Mallorca", "Getafe", "Alaves",
    "Espanyol", "Cadiz", "Granada", "Almeria", "Las Palmas",
]


def safe_odds(p, floor=1.05):
    return max(floor, 1.0 / max(p, 1e-6))


def make_team_count(n):
    if n <= len(TEAM_NAMES):
        return TEAM_NAMES[:n]
    return [f"Team{i:02d}" for i in range(1, n + 1)]


def generate(teams, count, rng):
    """Return a list of (features_string, result)."""
    n = len(teams)
    # Latent strength per team id (1..n); higher is better.
    strength = {i: rng.uniform(0.0, 1.0) for i in range(1, n + 1)}
    # League position derived from strength (best strength -> position 1).
    order = sorted(range(1, n + 1), key=lambda t: -strength[t])
    position = {team: idx + 1 for idx, team in enumerate(order)}

    rows = []
    for _ in range(count):
        home = rng.randint(1, n)
        away = rng.randint(1, n)
        while away == home:
            away = rng.randint(1, n)

        # Slight noise so positions are not a perfect function of strength.
        hpos = min(n, max(1, position[home] + rng.randint(-2, 2)))
        apos = min(n, max(1, position[away] + rng.randint(-2, 2)))

        # Latent expected goals: strength gap + home advantage.
        home_edge = (strength[home] - strength[away]) + 0.35
        p_home = 1.0 / (1.0 + math.exp(-2.2 * home_edge))
        p_away = 1.0 / (1.0 + math.exp(-2.2 * -home_edge))
        # Draw probability is largest when teams are evenly matched.
        p_draw = 0.30 * (1.0 - abs(p_home - p_away)) + 0.12
        total = p_home + p_draw + p_away
        p_home, p_draw, p_away = p_home / total, p_draw / total, p_away / total

        home_odds = safe_odds(p_home) * rng.uniform(0.95, 1.05)
        draw_odds = safe_odds(p_draw) * rng.uniform(0.95, 1.05)
        away_odds = safe_odds(p_away) * rng.uniform(0.95, 1.05)

        r = rng.random()
        if r < p_home:
            result = 1
        elif r < p_home + p_draw:
            result = 2
        else:
            result = 3

        features = [
            str(home), str(hpos),
            f"{home_odds:.2f}", f"{draw_odds:.2f}", f"{away_odds:.2f}",
            str(apos), str(away),
        ]
        rows.append((features, result))
    return rows


def write_rows(path, rows, with_result):
    with open(path, "w") as f:
        f.write("# homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam"
                + (",result" if with_result else "") + "\n")
        for features, result in rows:
            line = ",".join(features)
            if with_result:
                line += f",{result}"
            f.write(line + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.join(os.path.dirname(here), "data")
    parser.add_argument("--out", default=default_out, help="output directory")
    parser.add_argument("--teams", type=int, default=20, help="number of teams")
    parser.add_argument("--train", type=int, default=2000, help="training rows")
    parser.add_argument("--test", type=int, default=500, help="test rows")
    parser.add_argument("--predict", type=int, default=40, help="unlabelled prediction rows")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    teams = make_team_count(args.teams)
    os.makedirs(args.out, exist_ok=True)

    write_rows(os.path.join(args.out, "sample_train.csv"), generate(teams, args.train, rng), True)
    write_rows(os.path.join(args.out, "sample_test.csv"), generate(teams, args.test, rng), True)
    write_rows(os.path.join(args.out, "sample_predict.csv"), generate(teams, args.predict, rng), False)

    with open(os.path.join(args.out, "teams_sample.csv"), "w") as f:
        f.write("# team name,id\n")
        for idx, name in enumerate(teams, start=1):
            f.write(f"{name},{idx}\n")

    print(f"wrote sample data to {args.out}:")
    print(f"  sample_train.csv   ({args.train} labelled rows)")
    print(f"  sample_test.csv    ({args.test} labelled rows)")
    print(f"  sample_predict.csv ({args.predict} feature-only rows)")
    print(f"  teams_sample.csv   ({len(teams)} teams)")


if __name__ == "__main__":
    main()
