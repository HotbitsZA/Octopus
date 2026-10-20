#!/usr/bin/env python3
"""Combine the legacy <League>Fix.dat / <League>Res.dat files into <League>_train.csv.

Legacy format (see the original FixtureHelper.cpp):
  * fixtures are read as whitespace separated tokens, each token being seven
    comma separated numbers: homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam
    (team fields are already numeric ids);
  * results are read as whitespace separated tokens, each token being a comma
    separated list of outcomes (1/2/3); all tokens are flattened into one list.

New format (one row per match):
    homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam,result

The script verifies that the number of fixtures equals the number of results
before writing anything, and aborts if any record is malformed.

Usage:
    python3 tools/build_train_csv.py
    python3 tools/build_train_csv.py --data data
"""

import argparse
import os
import sys

# (legacy file prefix, output league name). They differ only for the Bundesliga,
# whose legacy files use "BundesLiga" while every other asset uses "Bundesliga".
LEAGUES = [
    ("LaLiga", "LaLiga"),
    ("SeriaA", "SeriaA"),
    ("EPL", "EPL"),
    ("BundesLiga", "Bundesliga"),
    ("Ligue1", "Ligue1"),
]

FEATURE_FIELDS = 7


def read_tokens(path):
    """Yield whitespace separated tokens from a file."""
    with open(path) as f:
        for token in f.read().split():
            yield token


def read_fixtures(path):
    fixtures = []
    for token in read_tokens(path):
        parts = [p for p in token.split(",") if p != ""]
        if len(parts) != FEATURE_FIELDS:
            raise ValueError(f"{path}: fixture has {len(parts)} values, expected {FEATURE_FIELDS}: '{token}'")
        fixtures.append(parts)
    return fixtures


def read_results(path):
    results = []
    for token in read_tokens(path):
        for part in token.split(","):
            part = part.strip()
            if part == "":
                continue
            results.append(int(part))
    return results


def fmt_odds(value):
    """Shortest representation keeping up to 6 decimals, no trailing zeros."""
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text if text else "0"


def fmt_int(value):
    return str(int(round(float(value))))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_data = os.path.normpath(os.path.join(here, "..", "data"))
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=default_data, help="directory holding the .dat files")
    args = parser.parse_args()

    ok = True
    summary = []

    for src, league in LEAGUES:
        fix_path = os.path.join(args.data, f"{src}Fix.dat")
        res_path = os.path.join(args.data, f"{src}Res.dat")
        if not os.path.exists(fix_path) or not os.path.exists(res_path):
            print(f"{league:<12} SKIP (missing {os.path.basename(fix_path)} or {os.path.basename(res_path)})")
            ok = False
            continue

        try:
            fixtures = read_fixtures(fix_path)
            results = read_results(res_path)
        except Exception as ex:  # noqa: BLE001 - report and continue
            print(f"{league:<12} ERROR {ex}")
            ok = False
            continue

        match = len(fixtures) == len(results)
        bad_results = [r for r in results if r not in (1, 2, 3)]
        summary.append((src, league, len(fixtures), len(results), match, len(bad_results)))

        if not match or bad_results:
            ok = False

    # Report the verification first.
    print(f"{'league':<12}{'fixtures':>10}{'results':>10}  {'match':<6}{'bad results':>12}")
    for _src, league, nfix, nres, match, nbad in summary:
        print(f"{league:<12}{nfix:>10}{nres:>10}  {'yes' if match else 'NO':<6}{nbad:>12}")

    if not ok:
        print("\nAborting: counts do not match (or data is invalid). No files written.")
        return 1

    print("\nCounts match for every league - writing training files:")
    for src, league, nfix, _nres, _match, _bad in summary:
        fixtures = read_fixtures(os.path.join(args.data, f"{src}Fix.dat"))
        results = read_results(os.path.join(args.data, f"{src}Res.dat"))

        out_path = os.path.join(args.data, f"{league}_train.csv")
        with open(out_path, "w") as f:
            f.write(f"# {league} training data combined from {src}Fix.dat + {src}Res.dat\n")
            f.write("# homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam,result\n")
            for fix, res in zip(fixtures, results):
                home_team, home_pos, home_odds, draw_odds, away_odds, away_pos, away_team = fix
                row = ",".join([
                    fmt_int(home_team),
                    fmt_int(home_pos),
                    fmt_odds(float(home_odds)),
                    fmt_odds(float(draw_odds)),
                    fmt_odds(float(away_odds)),
                    fmt_int(away_pos),
                    fmt_int(away_team),
                    str(res),
                ])
                f.write(row + "\n")
        print(f"  {os.path.basename(out_path):<24} {nfix} rows")

    return 0


if __name__ == "__main__":
    sys.exit(main())
