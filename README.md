# Octopus (cross-platform)

A portable rewrite of the Octopus football-match predictor.

The original project was a Windows service built against a private, missing
Gaussian-Naive-Bayes header with hard-coded `C:\Users\...` include paths. This
version:

* builds on **macOS and Linux** with **CMake** (no Windows APIs, no service code);
* trains and predicts with **dlib** (multiclass linear SVM);
* keeps the agreed 7-field feature format end to end, and derives pre-match
  Elo and recent-form features without treating team ids as quantities;
* ships a small **JSON HTTP server** as an optional extra.

---

## The feature format

Every fixture is exactly seven numbers, in this order:

| # | field        | meaning                          |
|---|--------------|----------------------------------|
| 0 | `homeTeam`   | home team id                     |
| 1 | `homePos`    | home team league position        |
| 2 | `homeOdds`   | home win decimal odds            |
| 3 | `drawOdds`   | draw decimal odds                |
| 4 | `awayOdds`   | away win decimal odds            |
| 5 | `awayPos`    | away team league position        |
| 6 | `awayTeam`   | away team id                     |

A **training sample** appends the actual outcome: `1` = home win, `2` = draw,
`3` = away win (the same convention the original used).

On disk that is one record per line; `#` comments and blank lines are ignored.
The delimiter is auto-detected (comma, semicolon, tab, else whitespace), so
fields may contain spaces:

```
# fixture: homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam
1,3,1.50,4.00,8.00,10,2

# sample adds the result
1,3,1.50,4.00,8.00,10,2,1
```

Team fields may be numeric ids (canonical) **or** names, if you pass a team map
(`--teams FILE`, lines of `Name,Id`). Team ids identify fixtures and key each
team's Elo rating. The SVM sees the two positions, three odds, the
home-minus-away Elo difference, and each team's average points-above-market-
expectation over its last five completed games. It never sees raw numeric ids,
which have no meaningful ordering.

Elo starts each team at 1500, uses a 60-point home advantage, and updates after
each training row (home win = 1, draw = 0.5, away win = 0; K = 20). Recent-form
points are adjusted by the team's expected points from the match odds, after
removing the bookmaker margin. This gives more credit for an away result when
the odds made it less likely. Training rows need to be chronological; the CSV
format has no dates, so Octopus uses file order. Append new finished matches at
the end. Existing CSV files remain compatible, and models must be retrained to
use these history-based features.

### Bundled team maps

Extracted from the original `Octopus/Octopus/*Fix.h` enums (via
`tools/extract_team_maps.py`), keeping the identifiers exactly as they appear in
the old fixture data:

| file | league | teams |
|------|--------|-------|
| `data/LaLiga_teams.csv`    | LaLiga     | 27 |
| `data/SeriaA_teams.csv`    | SeriaA     | 27 |
| `data/EPL_teams.csv`       | EPL        | 29 |
| `data/Bundesliga_teams.csv`| Bundesliga | 22 |
| `data/Ligue1_teams.csv`    | Ligue1     | 26 |

Regenerate at any time (e.g. after the headers change):

```sh
python3 tools/extract_team_maps.py
```

### Bundled training data

The legacy per-league `*Fix.dat` (fixtures) / `*Res.dat` (results) pairs were
folded into one row-per-match training file per league. Add new matches to these
files as they are played — they are the canonical training data going forward.

| file | rows |
|------|------|
| `data/LaLiga_train.csv`    | 1494 |
| `data/SeriaA_train.csv`    | 1526 |
| `data/EPL_train.csv`       | 1433 |
| `data/Bundesliga_train.csv`| 1231 |
| `data/Ligue1_train.csv`    | 1161 |

Team ids are numeric and match the bundled team maps (same enum numbering). To
re-run the migration from the original `.dat` files:

```sh
python3 tools/build_train_csv.py
```

The tool first verifies that each fixture file has exactly as many records as its
results file, and aborts without writing if anything is off.

## How it works

* `octopus_core` loads records (`DataLoader`), projects each one onto the five
  existing inputs plus pre-match Elo and market-adjusted recent-form differences, standardises
  them (mean / std-dev fitted on the training set) and trains a **dlib
  `svm_multiclass_linear_trainer`**. Decision values are turned into
  probabilities with a softmax and calibrated with a scalar temperature from a
  later chronological calibration block, so the tool can report confidence and emit an
  optional two-way hedge (`12` / `13` / `23`) when the top two classes are too
  close to separate.
* The standardiser and SVM are serialised together into a single model file, so
  prediction only needs that file.
* This replaces the original random-search "bias hill-climb": any hedging is now
  driven purely by the model's own probabilities.

By default, `train` uses the oldest portion to fit the model, the next 10% to
calibrate its probabilities, and the newest 20% for an untouched chronological
comparison against margin-adjusted market probabilities. It then retrains on
all rows and carries the calibration temperature into the saved model. Small
datasets skip this calibration report.

## Build

Requirements: CMake ≥ 3.16, a C++17 compiler, and a dlib source tree.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

By default CMake looks for dlib at
`../Repository/OpenSource/dlib/19.24`. Point it elsewhere if needed:

```sh
cmake -S . -B build -DOCTOPUS_DLIB_DIR=/path/to/dlib
```

Targets:

* `octopus` – the command line tool
* `octopus-server` – the HTTP server (only built when the vendored
  simple-web-server / asio / rapidjson trees are present; disable with
  `-DOCTOPUS_BUILD_SERVER=OFF`)
* `octopus_tests` – unit tests (`ctest --test-dir build`)

### dlib note

dlib 19.24 trips a newer-Clang diagnostic in `find_max_global.h`. The build
silences that single warning (`-Wno-missing-template-arg-list-after-template-kw`,
Clang only). Nothing in dlib is modified.

## CLI usage

```sh
# Generate a synthetic but learnable sample dataset
python3 tools/generate_sample_data.py

# Train (optionally report a held-out score)
./build/octopus train --data data/sample_train.csv --model octopus.model --holdout 0.2

# Tune C / epsilon with cross-validation, then train on everything
./build/octopus tune --data data/sample_train.csv --model octopus.model

# Evaluate a saved model
./build/octopus evaluate --model octopus.model --data data/sample_test.csv

# Predict; --hedge emits a 2-way pick when the top two classes are close
./build/octopus predict --model octopus.model --fixtures data/sample_predict.csv --hedge 0.1
./build/octopus predict --model octopus.model --fixtures data/sample_predict.csv --json

# Add --teams to label the table with home/away names
./build/octopus predict --model octopus.model --fixtures data/sample_predict.csv \
                        --teams data/teams_sample.csv

# Write value/upset/backtest/team-accuracy reports for a league
./build/octopus report --league EPL
# -> data/EPL_report.csv and data/EPL_report.json
```

Run `./build/octopus help` for all options. Useful training knobs: `--c`,
`--epsilon`, `--max-iter`, `--threads`, `--holdout`, `--seed`. Use `octopus tune`
(see below) to pick `--c` and `--epsilon` from the data instead of guessing.

## Derived reports

`octopus report` turns the saved model, the pending fixtures and the finished
matches into one CSV and one JSON report per league. It contains:

* **Prediction value** — margin-adjusted market probabilities, model
  probabilities, edge and expected value for each outcome of every pending
  fixture.
* **Value picks** — positive-EV picks across all `1`/`2`/`3` outcomes, ranked
  by `probability × decimal odds − 1`. Fractional prices are converted with
  `decimal = odds + 1`.
* **Upset watchlist** — pending fixtures where the model's top call differs
  from the bookmaker favourite, filtered by `--upset-min-prob` (default 0.30)
  and `--upset-min-gap` (default 0.10) and ranked by model probability.
* **Actual vs market** — a strictly chronological fit/calibration/holdout
  comparison of model and market accuracy, log loss, Brier score and draw
  recall, plus the model's confusion matrix.
* **Team prediction accuracy** — both teams are credited in every evaluated
  match; a match counts as correct when the model's `1`/`2`/`3` call matched
  the actual win, draw or loss. Rows are sorted by descending percentage, with
  correct count, matches played and name as tie-breakers.

```sh
./build/octopus report --league LaLiga
./build/octopus report --league LaLiga --json   # also print the JSON to stdout

# Explicit files instead of --league
./build/octopus report --model data/EPL.model \
                       --data data/EPL_train.csv \
                       --fixtures data/EPL_predict.csv \
                       --teams data/EPL_teams.csv \
                       --out-prefix /tmp/epl_report
```

The same report is available in OctopusUI through the Reports tab and the
`POST|GET /api/leagues/{league}/report` endpoints.

## Tuning hyper-parameters

`octopus tune` searches `C` and `epsilon` with k-fold cross-validation *before*
the final training run, then trains and saves the model on the full dataset using
the winning values. It follows the Golddigger tuner: a global search (dlib's
`global_function_search`) rather than a blind grid, over logarithmically spaced
values.

```sh
# Tune, then save a ready-to-use model
./build/octopus tune --data data/LaLiga_train.csv --model laliga.model

# Report the best values only, then train yourself
./build/octopus tune --data data/LaLiga_train.csv --no-final-train
./build/octopus train --data data/LaLiga_train.csv --model laliga.model \
                      --c <C from above> --epsilon <epsilon from above>

# League shortcut: reads data/LaLiga_train.csv and writes data/LaLiga.model
./build/octopus tune --league LaLiga

# More folds and a wider budget -> more stable estimate
./build/octopus tune --league LaLiga --folds 5 --max-calls 80

# Pin the search space instead of deriving it from the data
./build/octopus tune --data data/LaLiga_train.csv \
                     --c-range 0.01:100 --epsilon-range 1e-5:1e-2

# Machine-readable
./build/octopus tune --league LaLiga --json
```

| option | meaning |
|---|---|
| `--folds N` | cross-validation folds (default 3) |
| `--max-calls N` | candidate evaluations, including the default (default 50) |
| `--tuning-samples N` | cap rows used while searching (default 5000; `0` = all) |
| `--c-range MIN:MAX` | manual C range (default: derived from feature scale) |
| `--epsilon-range MIN:MAX` | manual epsilon range (default: derived from data) |
| `--seed N` | fixes the hyper-parameter search seed |
| `--no-final-train` | report the best values only, write nothing |

The objective is chronological out-of-fold log loss, with accuracy as a small
tie-breaker. Each test block follows its training history, and observed results
update Elo and recent form before the next test fixture. A `train` run reserves
the newest matches for probability calibration and a separate holdout report;
it compares the calibrated model against margin-adjusted probabilities implied
by the odds. When training data is small, it skips the report and uses an
uncalibrated temperature of 1.

**A caution about noise.** Match outcomes are noisy and the signal in these
features is weak, so the difference between plausible hyper-parameters is often
smaller than the cross-validation error. On the bundled LaLiga data, CV accuracy
moves by only a couple of points across C from 0.01 to 100, and the tuned model
is *not* reliably better than the default on a held-out split. Tuning is useful
for avoiding a badly-scaled C and for choosing a sensible epsilon; it cannot
create signal that the features do not contain. Use `--folds 5` and a larger
`--max-calls` if you want a more stable estimate.

One more caveat: dlib's structural SVM adapts part of its work to measured
runtimes, so the same candidate can score slightly differently from run to run.
That is a property of the trainer, not of the tuner.

## Adding fixtures by name

`octopus add` resolves team **names** to ids for you, so you never have to look
up numbers. It also swallows the C++ initialiser style you may already have:

```
const std::vector<std::vector<double>> LaLigaNewFix {
    {LEVANTE,14,0.83,2.80,3.20,12,CADIZ},

    {CELTA_VIGO,8,2.25,2.75,1.10,6,REAL_BETIS},
    {REAL_MADRID,2,0.45,3.75,5.50,7,VILLAREAL},
};
```

Blank lines, `//` comments and the braces/trailing commas are ignored. A record
is **7 fields** (an upcoming fixture) or **8 fields** (7 + the result 1/2/3).
Names are matched forgivingly: `REAL_MADRID`, `Real Madrid` and `real madrid`
all work.

```sh
# Preview what would happen (writes nothing)
./build/octopus add --league LaLiga --fixtures new_fix.txt --dry-run

# Upcoming fixtures (no result) -> resolved numeric file for `predict`
./build/octopus add --league LaLiga --fixtures new_fix.txt
./build/octopus predict --model laliga.model --fixtures data/LaLiga_predict.csv \
                        --teams data/LaLiga_teams.csv

# Completed match(es) with a result -> appended to the league training file
./build/octopus add --league LaLiga --fixtures played.txt      # rows end in ,1 / ,2 / ,3
./build/octopus add --league LaLiga --fixtures today.txt --result 1   # force the label
```

Passing `--teams` to `predict` labels each row with the home/away team names
(otherwise the table is index-only):

```
idx  home                away                result  p(1)    p(2)    p(3)    hedge
0    LAZIO               TORINO              1       0.376   0.323   0.301
6    NAPOLI              VERONA              1       0.575   0.203   0.222
7    BOLOGNA             JUVENTUS            3       0.235   0.211   0.554
```

Complete recipe for a fresh league:

```sh
./build/octopus train  --data data/SeriaA_train.csv --model SeriaA.model --holdout 0.2
./build/octopus add    --league SeriaA --fixtures new_fix.txt      # -> data/SeriaA_predict.csv
./build/octopus predict --model SeriaA.model --fixtures data/SeriaA_predict.csv \
                        --teams data/SeriaA_teams.csv
```

With `--league NAME`, the files are taken from `--data-dir` (default `data`):
`<NAME>_teams.csv`, `<NAME>_train.csv` and `<NAME>_predict.csv`. `--league` is
forgiving too (`laliga`, `La Liga`, `Serie A`, `Ligue 1`, ... all resolve). Use
`--teams FILE`, `--data FILE` and `--out FILE` instead if you keep data
elsewhere. Input can also come from stdin (`--fixtures -`).

## HTTP server

```sh
./build/octopus-server --model /abs/path/octopus.model --port 9001 \
                      --train-file data/feedback.csv --hedge 0.1
```

| method | path                      | body / notes |
|--------|---------------------------|--------------|
| GET    | `/health`                 | liveness |
| GET    | `/models`                 | loaded model names |
| POST   | `/predict?league=NAME`    | `{"fixtures": [[7 numbers], ...]}` or `{"fixtures":[{...named fields...}]}` |
| PUT    | `/fixtures`               | `{"samples":[{"fixture":[7 numbers],"result":1}, ...]}` appends to `--train-file` |

Multiple models can be registered with repeated `--model NAME=FILE`; requests
pick one with `?league=NAME` (falling back to the default). Rows appended via
`PUT /fixtures` use the exact training CSV format, so retraining is just
`octopus train --data <that file>`.

Example:

```sh
curl -s -X POST localhost:9001/predict \
     -d '{"fixtures":[[1,3,1.50,4.00,8.00,10,2]]}'
```

## Layout

```
CMakeLists.txt
include/octopus/   Types, TeamMap, DataLoader, FixtureIO, Model, Predictor, Tuner, Json, Log, StringUtil
src/               library sources, CLI (main.cpp), server (server_main.cpp)
tests/             test_core.cpp (plain asserts, wired into CTest)
tools/             generate_sample_data.py, extract_team_maps.py, build_train_csv.py
data/              sample data, per-league team maps, per-league *_train.csv
```

The CLI subcommands are `train`, `tune`, `predict`, `evaluate`, `add` (author
fixtures by name) plus `help` / `version`.

## Accuracy expectations

On the bundled synthetic data the linear model reaches roughly 53% — which is
near the ceiling for that generator, since outcomes are sampled from
probabilities the features only partly determine (draws in particular are rarely
the arg-max). Real performance depends entirely on the data you feed it; the
pipeline is what this refactor delivers.

## Migration note

The legacy `.dat` files already stored fixtures/teams as numeric ids, using the
same numbering as the `*Fix.h` enums, so no remapping is needed. Their
`<League>Fix.dat` + `<League>Res.dat` pairs have been folded into the per-league
`data/*_train.csv` files (see `tools/build_train_csv.py`), which are now the
canonical training data. Team-name support via `--teams` remains available if you
ever want to author fixtures by name — and `octopus add --league NAME` is the
easy way to append new matches or emit prediction input without looking up ids.
See "Adding fixtures by name" above.
