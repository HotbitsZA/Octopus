#!/usr/bin/env python3
"""Extract per-league team name -> id maps from the original Octopus Fix.h headers.

The original project declares each league's teams as a C++ enum whose first
member is explicitly 1 and the rest increment, e.g.

    enum LaLigaTeams { ATHLETIC_BILBAO = 1, DERPORTIVO_ALAVES, ... };

The identifiers (ATHLETIC_BILBAO, ...) are also the exact tokens used in the
original fixture data, so we keep them verbatim. The output is a plain
`NAME,ID` CSV which the new pipeline consumes via `--teams`.

Usage:
    python3 tools/extract_team_maps.py
    python3 tools/extract_team_maps.py --fix-dir /path/to/Octopus/Octopus --out data
"""

import argparse
import os
import re

# header file -> output basename. Names match octopus::League in Types.h.
LEAGUE_FILES = {
    "LaLigaFix.h": "LaLiga",
    "SeriaAFix.h": "SeriaA",
    "EPLFix.h": "EPL",
    "BundesLigaFix.h": "Bundesliga",
    "Ligue1Fix.h": "Ligue1",
}

ENUM_RE = re.compile(r"enum\s+\w+\s*\{(.*?)\}", re.DOTALL)


def extract_enum(body):
    """Return the {identifier: id} map for the first enum in `body`."""
    match = ENUM_RE.search(body)
    if not match:
        raise ValueError("no enum found")

    text = match.group(1)
    # Drop // line comments.
    text = re.sub(r"//[^\n]*", "", text)

    teams = {}
    next_id = 1
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" in item:
            name, value = item.split("=", 1)
            name = name.strip()
            next_id = int(value.strip())
        else:
            name = item
        if not name:
            continue
        teams[name] = next_id
        next_id += 1
    return teams


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_src = os.path.normpath(os.path.join(here, "..", "..", "Octopus", "Octopus"))
    default_out = os.path.normpath(os.path.join(here, "..", "data"))

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fix-dir", default=default_src, help="directory holding the *Fix.h headers")
    parser.add_argument("--out", default=default_out, help="output directory for the team maps")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print(f"reading headers from {args.fix_dir}")

    for header, league in LEAGUE_FILES.items():
        path = os.path.join(args.fix_dir, header)
        if not os.path.exists(path):
            print(f"  ! skipping {header} (not found)")
            continue

        with open(path) as f:
            teams = extract_enum(f.read())

        out_path = os.path.join(args.out, f"{league}_teams.csv")
        with open(out_path, "w") as f:
            f.write(f"# {league} team name,id map (extracted from {header})\n")
            f.write("# name,id\n")
            for name, team_id in teams.items():
                f.write(f"{name},{team_id}\n")

        print(f"  {league:<11} {len(teams):>2} teams -> {os.path.relpath(out_path)}")


if __name__ == "__main__":
    main()
