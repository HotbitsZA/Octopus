# OctopusUI

A small web front end for the [Octopus](../) football predictor.

It lists the leagues that live in the data directory, lets you add fixtures
(team, league position and betting odds), writes them to the pending fixture
file so the prediction pipeline picks them up, records the results of finished
matches and keeps the training files up to date.

There is **no database**. Everything is the set of CSV files the rest of the
Octopus tooling already uses.

```
OctopusUI/
├── CMakeLists.txt
├── main.cc                     server start up, static file serving
├── controllers/
│   ├── OctopusController.h      the JSON API
│   └── OctopusController.cc
├── services/
│   ├── AppPaths.h/.cc           where the data and the web files live
│   └── DataStore.h/.cc          all the file reading and writing
├── web/                        the single page application
│   ├── index.html
│   └── static/{app.js,style.css}
└── test/                       unit tests + HTTP level tests
```

## Requirements

* A C++17 (or newer) compiler
* [Drogon](https://github.com/drogonframework/drogon) 1.9.x
* The dlib tree the rest of the project uses (see `OCTOPUS_DLIB_DIR`)

On macOS with Homebrew:

```sh
brew install drogon
```

## Build

As part of the parent project (this is the recommended way, the core library
and dlib are then built only once):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

The `OctopusUI` target is only added when Drogon is found; without Drogon the
rest of the project still builds.

On its own:

```sh
cmake -S OctopusUI -B OctopusUI/build -DCMAKE_BUILD_TYPE=Release
cmake --build OctopusUI/build -j8
```

## Run

```sh
./build/OctopusUI                       # http://localhost:5555
./build/OctopusUI --port 8080
./build/OctopusUI --data /path/to/data --web /path/to/web
./build/OctopusUI --routes              # print the registered routes
```

| option | environment variable | default |
| --- | --- | --- |
| `--port` | `OCTOPUS_UI_PORT` | `5555` |
| `--data` | `OCTOPUS_DATA_DIR` | `<project>/data` |
| `--web` | `OCTOPUS_UI_WEB_DIR` | `<project>/OctopusUI/web` |
| `--routes` | `OCTOPUS_UI_SHOW_ROUTES` | off |

## The data files

One league is one set of files in the data directory. The league name is the
file name prefix:

| file | content |
| --- | --- |
| `<League>_teams.csv` | `name,id` map, the input for the team drop downs |
| `<League>_train.csv` | finished matches: 7 features + the result (1 home, 2 draw, 3 away) |
| `<League>_predict.csv` | the pending fixtures: 7 features, no result yet |
| `<League>_predictions.csv` | the output of the last prediction run |
| `<League>.model` | the trained model |

The seven features of a fixture are, in this order:

```
homeTeam, homePos, homeOdds, drawOdds, awayOdds, awayPos, awayTeam
```

The team ids identify fixtures, drive the team names in the UI, and key the
outcome-derived Elo ratings and recent form adjusted by odds-implied expected
points. The SVM uses `homePos`, `homeOdds`, `drawOdds`, `awayOdds`, `awayPos`,
pre-match home-minus-away Elo, and each team's average points above expectation
over its last five games. Elo includes a home advantage, so away results earn
more rating when they exceed expectation. Raw ids are not model inputs.
Training rows must be in chronological order because the files do not contain
dates; ratings and form update in file order. Existing CSV rows remain unchanged.

The pending fixture file is the hand-off point to the prediction pipeline. It
is written in exactly the format the command line tool expects, so the two
can be used together:

```sh
octopus predict --model EPL.model \
                --fixtures data/EPL_predict.csv \
                --teams data/EPL_teams.csv
```

Recording a result moves the row from `<League>_predict.csv` into
`<League>_train.csv`.

### Top picks

After a prediction run the Predictions tab ranks up to three positive-value
picks across pending fixtures. A pick must match the model's predicted outcome;
the other outcomes in that fixture are not considered. At most one pick is
shown per match:

* **value** is the expected profit per unit staked:
  `probability * decimal odds - 1`;
Picks are ranked by expected value itself, so the expected profit per unit stake
is the same quantity used for ordering. This estimate is only useful when the
model probabilities are well calibrated; training reports now compare them with
a chronological holdout and a margin-adjusted market baseline.

The bundled real-league files store fractional (UK) odds, where `0.93` means
decimal `1.93`; the sample file uses decimal odds. A league is treated as
fractional when any price in its training data is below `1.0`, and the ranking
converts its prices with `decimal = odds + 1` before computing the value.

The predicted fixtures are ranked and the top three shown. The same ranking is
written as `# pick ...` comments at the top of `<League>_predictions.csv`; the
data rows are unchanged.

## Reports

The **Reports** tab generates a league report and renders four sections:

* **Value picks** — positive expected value across every `1`/`2`/`3` outcome,
  not only the model's primary call.
* **Upset watchlist** — pending fixtures where the model's top pick differs
  from the market favourite.
* **Actual vs market** — a chronological holdout comparison of model and
  market accuracy, log loss, Brier score and draw recall, plus a confusion
  matrix.
* **Team prediction accuracy** — every evaluated match credits both teams. A
  match is correct when the model's predicted `1`/`2`/`3` result matched the
  actual one (win, draw or loss). The table is sorted by descending percentage.

Generating a report writes `<League>_report.csv` and `<League>_report.json`
next to the league files. `POST /api/leagues/{league}/report` accepts optional
`upsetMinProbability`, `upsetMinGap`, `maxPicks`, `maxUpsets` and
`useModelState` fields; `GET` returns the latest saved JSON report. The
league list also exposes `reportCsvPath` and `reportJsonPath`.

## The API

Everything the front end does is available as JSON as well.

| method | path | purpose |
| --- | --- | --- |
| `GET` | `/api/leagues` | list the leagues with their counters |
| `GET` | `/api/leagues/{league}/teams` | the teams of a league |
| `GET` | `/api/leagues/{league}/fixtures` | the pending fixtures |
| `POST` | `/api/leagues/{league}/fixtures` | add a pending fixture |
| `PUT` / `PATCH` | `/api/leagues/{league}/fixtures/{index}` | edit the odds of a pending fixture |
| `DELETE` | `/api/leagues/{league}/fixtures/{index}` | drop a pending fixture |
| `POST` | `/api/leagues/{league}/results` | record the result of a fixture |
| `POST` | `/api/leagues/{league}/results/manual` | append a finished match |
| `GET` | `/api/leagues/{league}/training` | the rows of the training file |
| `POST` | `/api/leagues/{league}/train` | train the league model |
| `POST` | `/api/leagues/{league}/predict` | predict the pending fixtures |
| `POST` | `/api/leagues/{league}/report` | build and write the derived report |
| `GET` | `/api/leagues/{league}/report` | read the latest saved report |

A fixture is posted like this (odds must be positive):

```json
{
  "homeId": 1, "awayId": 2,
  "homePos": 3, "homeOdds": 1.90, "drawOdds": 3.50, "awayOdds": 4.20,
  "awayPos": 5
}
```

Odds often move after a fixture has been added. Send a `PUT` (or `PATCH`) to the
fixture index with any subset of the three prices; the others are left alone and
the row is rewritten in place in `<League>_predict.csv`:

```sh
curl -X PUT http://localhost:5555/api/leagues/EPL/fixtures/0 \
  -H 'Content-Type: application/json' \
  -d '{"homeOdds":1.75,"awayOdds":5.20}'
```

The UI exposes the same operation with the editable odds fields and the
**Save odds** button in the Pending fixtures table. Teams and positions cannot
be changed this way - remove the fixture and add it again instead.

The prediction response contains the per-fixture predictions, the ranked picks
and the path of the written file:

```json
{
  "predictions": [
    { "index": 0, "home": "ARSENAL", "away": "ASTON_VILLA", "result": 1,
      "probHome": 0.53, "probDraw": 0.24, "probAway": 0.23,
      "homeOdds": 0.9, "drawOdds": 2.5, "awayOdds": 3.2,
      "fractionalOdds": true, "hedge": "" }
  ],
  "bestPicks": [
    { "rank": 1, "index": 0, "home": "ARSENAL", "away": "ASTON_VILLA",
      "outcome": 1, "probability": 0.53, "odds": 0.9, "decimalOdds": 1.9,
      "expectedValue": 0.007, "score": 0.007 }
  ],
  "path": "/path/to/data/EPL_predictions.csv"
}
```

Errors are reported as `400` with `{"error": "..."}`.

## Tests

```sh
ctest --test-dir build --output-on-failure
```

The tests come in two kinds:

* `test/data_store_test.cc` - the file handling, in a throw away directory.
* `test/api_test.cc` - the HTTP API, against a real server that the test
  binary starts on a free port. These tests also check that the routes are
  actually registered.

The real data files are never touched by the tests.

### A word of warning about Drogon versions

Drogon registers its routes with inline templates. When the headers and the
library that is linked do not match, the routes are silently dropped and
every request is answered with a `404` - the server looks like it works, but
the front end stays empty.

That is why the build sets `CMAKE_NO_SYSTEM_FROM_IMPORTED` and puts the
Drogon include directory on the regular include path: on macOS a second copy
of the Drogon headers in `/usr/local/include` would otherwise be searched
before the ones of the library that is linked.

`test/api_test.cc` is the guard against this: it fails loudly when the route
table is empty.
