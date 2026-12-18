/**
  Octopus - command line interface.

  Subcommands:

    octopus train    --data FILE --model FILE [options]
    octopus predict  --model FILE --fixtures FILE [options]
    octopus evaluate --model FILE --data FILE [options]
    octopus help | version

  Run `octopus help` for the full option list.
*/

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "octopus/DataLoader.h"
#include "octopus/FixtureIO.h"
#include "octopus/Json.h"
#include "octopus/Log.h"
#include "octopus/Model.h"
#include "octopus/Predictor.h"
#include "octopus/Report.h"
#include "octopus/StringUtil.h"
#include "octopus/TeamMap.h"
#include "octopus/Tuner.h"
#include "octopus/Types.h"

namespace
{
  namespace fs = std::filesystem;

  constexpr const char *kVersion = "0.1.0";

  struct Options
  {
    std::map<std::string, std::string> kv;
    std::vector<std::string> positional;

    bool has(const std::string &key) const { return kv.find(key) != kv.end(); }

    std::string value(const std::string &key, const std::string &fallback = "") const
    {
      auto it = kv.find(key);
      return it == kv.end() ? fallback : it->second;
    }

    double number(const std::string &key, double fallback) const
    {
      if (!has(key))
        return fallback;
      double v = 0.0;
      if (!octopus::strutil::parseNumber(value(key), v))
        throw std::runtime_error("option --" + key + " expects a number, got '" + value(key) + "'");
      return v;
    }

    long integer(const std::string &key, long fallback) const
    {
      if (!has(key))
        return fallback;
      long v = 0;
      try
      {
        v = std::stol(value(key));
      }
      catch (const std::exception &)
      {
        throw std::runtime_error("option --" + key + " expects an integer, got '" + value(key) + "'");
      }
      return v;
    }
  };

  const std::set<std::string> kBooleanFlags = {"json", "verbose", "quiet", "help", "version", "dry-run",
                                               "no-final-train"};

  Options parseOptions(int argc, char **argv, int start)
  {
    Options opts;
    for (int i = start; i < argc; ++i)
    {
      std::string arg = argv[i];
      if (arg.rfind("--", 0) == 0)
      {
        std::string body = arg.substr(2);
        auto eq = body.find('=');
        if (eq != std::string::npos)
        {
          opts.kv[body.substr(0, eq)] = body.substr(eq + 1);
        }
        else if (kBooleanFlags.count(body))
        {
          opts.kv[body] = "true";
        }
        else
        {
          if (i + 1 >= argc)
            throw std::runtime_error("option --" + body + " requires a value");
          opts.kv[body] = argv[++i];
        }
      }
      else
      {
        opts.positional.push_back(arg);
      }
    }
    return opts;
  }

  void applyLogOptions(const Options &opts)
  {
    if (opts.has("quiet"))
      octopus::log::setLevel(octopus::log::Level::Error);
    else if (opts.has("verbose"))
      octopus::log::setLevel(octopus::log::Level::Debug);
  }

  void printUsage()
  {
    std::cout << "Octopus " << kVersion << " - cross-platform football match prediction\n"
                                           "\n"
                                           "USAGE:\n"
                                           "  octopus train    --data FILE [--model FILE] [options]\n"
                                           "  octopus tune     --data FILE [--model FILE] [options]\n"
                                           "  octopus predict  --model FILE --fixtures FILE [options]\n"
                                           "  octopus evaluate --model FILE --data FILE [options]\n"
                                           "  octopus report   --league NAME [--data-dir DIR] [options]\n"
                                           "  octopus add      (--league NAME | --teams FILE) [options]\n"
                                           "  octopus help | version\n"
                                           "\n"
                                           "COMMON OPTIONS:\n"
                                           "  --teams FILE     team name<->id map (allow names instead of numeric ids)\n"
                                           "  --verbose        debug logging\n"
                                           "  --quiet          errors only\n"
                                           "\n"
                                           "TRAIN OPTIONS:\n"
                                           "  --model FILE     output model path (default: octopus.model)\n"
                                           "  --c X            SVM C / regularisation (default: 1.0)\n"
                                           "  --epsilon X      optimiser tolerance (default: 0.001)\n"
                                           "  --max-iter N     max optimiser iterations (default: 10000)\n"
                                           "  --threads N      training threads (default: 4)\n"
                                           "  --holdout F      newest fraction for chronological evaluation (default: 0.2)\n"
                                           "\n"
                                           "TUNE OPTIONS (cross-validate C and epsilon, then train the final model):\n"
                                           "  --data FILE      labelled training CSV (or use --league)\n"
                                           "  --model FILE     where to save the model trained with the best params\n"
                                           "  --league NAME    shortcut for <data-dir>/<NAME>_train.csv, _teams.csv and .model\n"
                                           "  --folds N        cross-validation folds (default: 3)\n"
                                           "  --max-calls N    hyper-parameter evaluations, incl. the default (default: 50)\n"
                                           "  --tuning-samples N  cap rows used while searching (default: 5000, 0 = all)\n"
                                           "  --c-range MIN:MAX       manual C range (default: derived from the data)\n"
                                           "  --epsilon-range MIN:MAX manual tolerance range (default: derived from the data)\n"
                                           "  --max-iter N     iteration budget per candidate (default: 10000)\n"
                                           "  --threads N      threads per candidate (default: 1; >1 makes scores jittery)\n"
                                           "  --seed N         hyper-parameter search seed (default: 1234)\n"
                                           "  --no-final-train report the best params only, save nothing\n"
                                           "  --json           emit JSON instead of a human-readable report\n"
                                           "\n"
                                           "PREDICT OPTIONS:\n"
                                           "  --fixtures FILE  input fixtures (7 numeric fields per line)\n"
                                           "  --hedge X        emit a 2-way hedge when top-two gap <= X (e.g. 0.1)\n"
                                           "  --json           emit JSON instead of a table\n"
                                           "  --out FILE       write output to FILE instead of stdout\n"
                                           "\n"
                                           "REPORT OPTIONS:\n"
                                           "  --league NAME    shortcut: use <data-dir>/<NAME>_teams.csv, _train.csv, _predict.csv, .model\n"
                                           "  --data-dir DIR   where the league files live (default: data)\n"
                                           "  --model FILE     trained model (required without --league)\n"
                                           "  --data FILE      chronological training CSV (required without --league)\n"
                                           "  --fixtures FILE  pending fixtures (required without --league)\n"
                                           "  --teams FILE     team name<->id map for labels\n"
                                           "  --out-prefix PFX report file prefix (default: <data-dir>/<league>)\n"
                                           "  --picks N        max value picks (default: 3)\n"
                                           "  --max-upsets N   max upset flags (default: 10)\n"
                                           "  --upset-min-prob X  min model probability for an upset (default: 0.30)\n"
                                           "  --upset-min-gap X   min model-market probability gap (default: 0.10)\n"
                                           "  --json           emit the JSON report to stdout as well\n"
                                           "\n"
                                           "ADD OPTIONS (author fixtures with team names):\n"
                                           "  --league NAME    shortcut: use <data-dir>/<NAME>_teams.csv, _train.csv, _predict.csv\n"
                                           "  --data-dir DIR   where the league files live (default: data)\n"
                                           "  --teams FILE     team name<->id map (alternative to --league)\n"
                                           "  --fixtures FILE  fixtures to add, name based (default: stdin, '-' = stdin)\n"
                                           "  --result R       label every fixture 1/2/3 (else use the 8th field)\n"
                                           "  --data FILE      training CSV to append labelled fixtures to\n"
                                           "  --out FILE       write unlabelled fixtures here (for 'octopus predict')\n"
                                           "  --dry-run        resolve and preview only, write nothing\n"
                                           "\n"
                                           "DATA FORMAT (one record per line, '#' comments ignored):\n"
                                           "  fixture : homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam\n"
                                           "  sample  : <fixture>,result     where result is 1 (home) 2 (draw) 3 (away)\n"
                                            "  team ids identify teams and key outcome-derived Elo ratings;\n"
                                            "  raw ids are not model inputs.\n";
  }

  /// Keep training, calibration and evaluation strictly chronological.
  bool splitChronological(const std::vector<octopus::Sample> &samples, double holdout,
                          std::vector<octopus::Sample> &fit,
                          std::vector<octopus::Sample> &calibration,
                          std::vector<octopus::Sample> &test)
  {
    if (holdout <= 0.0 || holdout >= 0.5 || samples.size() < 90)
      return false;
    const std::size_t testCount = std::max<std::size_t>(30,
        (std::size_t)std::llround(holdout * (double)samples.size()));
    const std::size_t calibrationCount = std::max<std::size_t>(30, samples.size() / 10);
    if (testCount + calibrationCount + 2 >= samples.size())
      return false;
    const std::size_t testStart = samples.size() - testCount;
    const std::size_t calibrationStart = testStart - calibrationCount;
    fit.assign(samples.begin(), samples.begin() + calibrationStart);
    calibration.assign(samples.begin() + calibrationStart, samples.begin() + testStart);
    test.assign(samples.begin() + testStart, samples.end());
    bool seen[4] = {false, false, false, false};
    int classes = 0;
    for (const auto &sample : fit)
      if (octopus::isOutcome(sample.result) && !seen[sample.result])
      {
        seen[sample.result] = true;
        ++classes;
      }
    return classes >= 2;
  }

  bool usesFractionalOdds(const std::vector<octopus::Sample> &samples)
  {
    for (const auto &sample : samples)
      if (sample.features[octopus::kHomeOdds] < 1.0 ||
          sample.features[octopus::kDrawOdds] < 1.0 ||
          sample.features[octopus::kAwayOdds] < 1.0)
        return true;
    return false;
  }

  double fitDeploymentTemperature(const std::vector<octopus::Sample> &samples,
                                  const octopus::TrainParams &params)
  {
    if (samples.size() < 90)
      return 1.0;
    const std::size_t calibrationCount = std::max<std::size_t>(30, samples.size() / 10);
    if (calibrationCount + 2 >= samples.size())
      return 1.0;
    std::vector<octopus::Sample> fit(samples.begin(), samples.end() - (long)calibrationCount);
    std::vector<octopus::Sample> calibration(samples.end() - (long)calibrationCount, samples.end());
    bool seen[4] = {false, false, false, false};
    int classes = 0;
    for (const auto &sample : fit)
      if (octopus::isOutcome(sample.result) && !seen[sample.result])
      {
        seen[sample.result] = true;
        ++classes;
      }
    if (classes < 2)
      return 1.0;
    octopus::Model model;
    model.train(fit, params);
    model.calibrate(calibration);
    return model.temperature();
  }

  int commandTrain(const Options &opts)
  {
    if (!opts.has("data"))
    {
      octopus::log::error("train: --data FILE is required");
      return 2;
    }
    const std::string dataPath = opts.value("data");
    const std::string modelPath = opts.value("model", "octopus.model");

    octopus::TeamMap teamMap;
    const octopus::TeamMap *mapPtr = nullptr;
    if (opts.has("teams"))
    {
      teamMap = octopus::TeamMap::load(opts.value("teams"));
      mapPtr = &teamMap;
      octopus::log::info("train: loaded " + std::to_string(teamMap.size()) + " team mappings");
    }

    std::vector<octopus::Sample> samples = octopus::loadSamples(dataPath, mapPtr);
    octopus::log::info("train: loaded " + std::to_string(samples.size()) + " samples from " + dataPath);
    if (samples.empty())
    {
      octopus::log::error("train: no samples loaded");
      return 1;
    }

    octopus::TrainParams params;
    params.c = opts.number("c", params.c);
    params.epsilon = opts.number("epsilon", params.epsilon);
    params.maxIterations = (unsigned long)std::max(1L, opts.integer("max-iter", (long)params.maxIterations));
    params.numThreads = (unsigned long)std::max(1L, opts.integer("threads", (long)params.numThreads));
    params.verbose = opts.has("verbose");

    std::vector<octopus::Sample> fitSet, calibrationSet, testSet;
    const double holdout = opts.number("holdout", 0.2);
    const bool canValidate = splitChronological(samples, holdout, fitSet, calibrationSet, testSet);
    double temperature = 1.0;
    if (canValidate)
    {
      octopus::Model validationModel;
      validationModel.train(fitSet, params);
      validationModel.calibrate(calibrationSet);
      temperature = validationModel.temperature();
      const auto metrics = octopus::evaluateForecasts(
          validationModel, testSet, usesFractionalOdds(samples));
      octopus::TrainParams previousParams = params;
      previousParams.homeAdvantage = 0.0;
      previousParams.marketAdjustedForm = false;
      octopus::Model previousModel;
      previousModel.train(fitSet, previousParams);
      previousModel.calibrate(calibrationSet);
      const auto previous = octopus::evaluateForecasts(
          previousModel, testSet, usesFractionalOdds(samples));
      std::cout << "chronological holdout (" << metrics.total << " matches; calibrated temperature "
                << std::fixed << std::setprecision(2) << temperature << "):\n"
                << "  model:  accuracy " << (100.0 * metrics.modelCorrect / metrics.total)
                << "%, log loss " << metrics.modelLogLoss << ", Brier " << metrics.modelBrier << "\n"
                << "          draw recall " << (100.0 * metrics.modelDrawRecall()) << "%\n"
                << "  previous model: log loss " << previous.modelLogLoss << ", draw recall "
                << (100.0 * previous.modelDrawRecall()) << "%\n"
                << "  market: accuracy " << (100.0 * metrics.marketCorrect / metrics.total)
                << "%, log loss " << metrics.marketLogLoss << ", Brier " << metrics.marketBrier << "\n";
    }

    octopus::Model model;
    model.train(samples, params);
    model.setTemperature(temperature);

    std::cout << "trained on " << samples.size() << " matches; probability temperature "
              << std::fixed << std::setprecision(2) << temperature << "\n";

    model.save(modelPath);
    octopus::log::info("train: saved model to " + modelPath);
    return 0;
  }

  /// Parse a "MIN:MAX" option value.
  void parseRange(const std::string &text, double &lo, double &hi, const std::string &option)
  {
    const auto colon = text.find(':');
    if (colon == std::string::npos)
      throw std::runtime_error("option --" + option + " expects MIN:MAX, got '" + text + "'");

    double a = 0.0;
    double b = 0.0;
    if (!octopus::strutil::parseNumber(text.substr(0, colon), a) ||
        !octopus::strutil::parseNumber(text.substr(colon + 1), b))
      throw std::runtime_error("option --" + option + " expects MIN:MAX, got '" + text + "'");
    if (!(a > 0.0) || !(b > a))
      throw std::runtime_error("option --" + option + " expects 0 < MIN < MAX, got '" + text + "'");

    lo = a;
    hi = b;
  }

  int commandTune(const Options &opts)
  {
    std::string dataPath = opts.value("data");
    std::string teamsPath = opts.value("teams");
    std::string modelPath = opts.value("model");
    const std::string dataDir = opts.value("data-dir", "data");

    if (opts.has("league"))
    {
      octopus::League league{};
      if (!octopus::leagueFromName(opts.value("league"), league))
      {
        octopus::log::error("tune: unknown league '" + opts.value("league") + "'");
        return 2;
      }
      const std::string stem = dataDir + "/" + octopus::leagueName(league);
      if (dataPath.empty())
        dataPath = stem + "_train.csv";
      if (teamsPath.empty())
        teamsPath = stem + "_teams.csv";
      if (modelPath.empty())
        modelPath = stem + ".model";
    }

    if (dataPath.empty())
    {
      octopus::log::error("tune: --data FILE (or --league NAME) is required");
      return 2;
    }
    if (modelPath.empty())
      modelPath = "octopus.model";

    octopus::TeamMap teamMap;
    const octopus::TeamMap *mapPtr = nullptr;
    if (!teamsPath.empty())
    {
      teamMap = octopus::TeamMap::load(teamsPath);
      mapPtr = &teamMap;
      octopus::log::info("tune: loaded " + std::to_string(teamMap.size()) + " team mappings");
    }

    const std::vector<octopus::Sample> samples = octopus::loadSamples(dataPath, mapPtr);
    octopus::log::info("tune: loaded " + std::to_string(samples.size()) + " samples from " + dataPath);
    if (samples.empty())
    {
      octopus::log::error("tune: no samples loaded");
      return 1;
    }

    octopus::TuneParams tp;
    tp.folds = opts.integer("folds", tp.folds);
    tp.maxCalls = opts.integer("max-calls", tp.maxCalls);
    tp.maxSamples = (std::size_t)std::max(0L, opts.integer("tuning-samples", (long)tp.maxSamples));
    tp.seed = (uint32_t)std::max(0L, opts.integer("seed", (long)tp.seed));
    tp.maxIterations = (unsigned long)std::max(1L, opts.integer("max-iter", (long)tp.maxIterations));
    tp.numThreads = (unsigned long)std::max(1L, opts.integer("threads", (long)tp.numThreads));
    tp.verbose = opts.has("verbose");

    if (opts.has("c-range"))
    {
      tp.autoCRange = false;
      parseRange(opts.value("c-range"), tp.cMin, tp.cMax, "c-range");
    }
    if (opts.has("epsilon-range"))
    {
      tp.autoEpsilonRange = false;
      parseRange(opts.value("epsilon-range"), tp.epsilonMin, tp.epsilonMax, "epsilon-range");
    }

    const bool jsonOut = opts.has("json");
    octopus::TuneProgress progress;
    if (!jsonOut)
    {
      progress = [](const octopus::TuneResult &best, const octopus::TrainParams &candidate,
                    std::size_t evaluation)
      {
        std::cerr << "  [" << evaluation << "] C=" << std::defaultfloat << std::setprecision(4)
                  << candidate.c << " epsilon=" << candidate.epsilon
                  << "  best cv accuracy " << std::fixed << std::setprecision(2)
                  << (best.cvAccuracy * 100.0) << "%\n";
      };
    }

    const octopus::TuneResult result = octopus::tune(samples, tp, progress);

    bool trained = false;
    double finalTemperature = 1.0;
    if (!opts.has("no-final-train"))
    {
      finalTemperature = fitDeploymentTemperature(samples, result.best);
      octopus::Model model;
      model.train(samples, result.best);
      model.setTemperature(finalTemperature);
      model.save(modelPath);
      trained = true;
      octopus::log::info("tune: trained final model and saved to " + modelPath);
    }

    auto describeRange = [](double lo, double hi, bool automatic)
    {
      std::ostringstream s;
      s << std::defaultfloat << std::setprecision(4) << "[" << lo << ", " << hi << "]"
        << (automatic ? " (auto)" : " (manual)");
      return s.str();
    };

    std::ostringstream out;
    if (jsonOut)
    {
      out << "{\n";
      out << "  \"data\": " << octopus::json::str(dataPath) << ",\n";
      out << "  \"samples\": " << result.samples << ",\n";
      out << "  \"tuning_samples\": " << result.tuningSamples << ",\n";
      out << "  \"folds\": " << result.folds << ",\n";
      out << "  \"evaluations\": " << result.evaluations << ",\n";
      out << "  \"best\": {\"c\": " << octopus::json::number(result.best.c)
          << ", \"epsilon\": " << octopus::json::number(result.best.epsilon)
          << ", \"cv_accuracy\": " << octopus::json::number(result.cvAccuracy)
          << ", \"cv_log_loss\": " << octopus::json::number(result.cvLogLoss) << "},\n";
      out << "  \"ranges\": {\n";
      out << "    \"c\": {\"min\": " << octopus::json::number(result.cMin)
          << ", \"max\": " << octopus::json::number(result.cMax)
          << ", \"auto\": " << (result.cRangeAuto ? "true" : "false") << "},\n";
      out << "    \"epsilon\": {\"min\": " << octopus::json::number(result.epsilonMin)
          << ", \"max\": " << octopus::json::number(result.epsilonMax)
          << ", \"auto\": " << (result.epsilonRangeAuto ? "true" : "false") << "}\n";
      out << "  }";
      if (trained)
      {
        out << ",\n  \"final\": {\"model\": " << octopus::json::str(modelPath)
            << ", \"temperature\": " << octopus::json::number(finalTemperature) << "}\n";
      }
      else
      {
        out << "\n";
      }
      out << "}\n";
    }
    else
    {
      out << "tuning: " << dataPath << "\n";
      out << "  samples " << result.samples;
      if (result.tuningSamples != result.samples)
        out << " (tuning on " << result.tuningSamples << ")";
      out << ", " << result.folds << " folds, " << result.evaluations << " evaluations\n";
      out << "  C range       " << describeRange(result.cMin, result.cMax, result.cRangeAuto) << "\n";
      out << "  epsilon range " << describeRange(result.epsilonMin, result.epsilonMax, result.epsilonRangeAuto)
          << "\n";
      out << "best hyper-parameters:\n";
      out << "  C       = " << std::defaultfloat << std::setprecision(6) << result.best.c << "\n";
      out << "  epsilon = " << result.best.epsilon << "\n";
      out << "  cv accuracy = " << std::fixed << std::setprecision(2)
          << (result.cvAccuracy * 100.0) << "%\n";
      out << "  cv log loss = " << std::setprecision(4) << result.cvLogLoss << "\n";
      if (trained)
      {
        out << "final model: " << modelPath << "\n";
        out << "  probability temperature = " << std::fixed << std::setprecision(2)
            << finalTemperature << "\n";
      }
      else
      {
        out << "no final model written (--no-final-train); pass these to 'octopus train':\n";
        out << "  --c " << std::defaultfloat << std::setprecision(6) << result.best.c
            << " --epsilon " << result.best.epsilon << "\n";
      }
    }

    std::cout << out.str();
    return 0;
  }

  int commandPredict(const Options &opts)
  {
    if (!opts.has("model") || !opts.has("fixtures"))
    {
      octopus::log::error("predict: --model FILE and --fixtures FILE are required");
      return 2;
    }

    octopus::TeamMap teamMap;
    const octopus::TeamMap *mapPtr = nullptr;
    if (opts.has("teams"))
    {
      teamMap = octopus::TeamMap::load(opts.value("teams"));
      mapPtr = &teamMap;
    }

    const octopus::Model model = octopus::Model::load(opts.value("model"));
    const std::vector<octopus::FeatureVector> fixtures = octopus::loadFixtures(opts.value("fixtures"), mapPtr);

    octopus::Predictor predictor(model, opts.number("hedge", 0.0));

    std::vector<octopus::PredictionResult> results;
    results.reserve(fixtures.size());
    for (const auto &f : fixtures)
      results.push_back(predictor.predict(f));

    std::ostringstream out;

    // When a team map is available, label each row with the team names so the
    // results are readable without counting lines.
    const bool showTeams = (mapPtr != nullptr);
    auto nameOf = [&](int id) -> std::string
    {
      std::string name;
      if (mapPtr != nullptr && mapPtr->tryName(id, name))
        return name;
      return std::to_string(id);
    };

    if (opts.has("json"))
    {
      out << "{\n";
      out << "  \"count\": " << results.size() << ",\n";
      out << "  \"predictions\": [\n";
      for (std::size_t i = 0; i < results.size(); ++i)
      {
        const auto &r = results[i];
        out << "    {\"index\": " << i;
        if (showTeams)
        {
          out << ", \"home\": " << octopus::json::str(nameOf((int)fixtures[i][octopus::kHomeTeam]))
              << ", \"away\": " << octopus::json::str(nameOf((int)fixtures[i][octopus::kAwayTeam]));
        }
        out << ", \"result\": " << (int)r.primary
            << ", \"probabilities\": {\"1\": " << octopus::json::number(r.probs[1])
            << ", \"2\": " << octopus::json::number(r.probs[2])
            << ", \"3\": " << octopus::json::number(r.probs[3]) << "}";
        if (!r.hedge.empty())
          out << ", \"hedge\": " << octopus::json::str(r.hedge);
        out << "}" << (i + 1 < results.size() ? "," : "") << "\n";
      }
      out << "  ]\n";
      out << "}\n";
    }
    else
    {
      out << std::left << std::setw(5) << "idx";
      if (showTeams)
        out << std::setw(20) << "home" << std::setw(20) << "away";
      out << std::setw(8) << "result"
          << std::setw(8) << "p(1)" << std::setw(8) << "p(2)" << std::setw(8) << "p(3)"
          << "hedge\n";
      for (std::size_t i = 0; i < results.size(); ++i)
      {
        const auto &r = results[i];
        out << std::left << std::setw(5) << i;
        if (showTeams)
          out << std::setw(20) << nameOf((int)fixtures[i][octopus::kHomeTeam])
              << std::setw(20) << nameOf((int)fixtures[i][octopus::kAwayTeam]);
        out << std::setw(8) << (int)r.primary
            << std::fixed << std::setprecision(3)
            << std::setw(8) << r.probs[1] << std::setw(8) << r.probs[2] << std::setw(8) << r.probs[3]
            << r.hedge << "\n";
      }
    }

    if (opts.has("out"))
    {
      std::ofstream file(opts.value("out"));
      if (!file)
      {
        octopus::log::error("predict: cannot write to " + opts.value("out"));
        return 1;
      }
      file << out.str();
    }
    else
    {
      std::cout << out.str();
    }
    return 0;
  }

  int commandEvaluate(const Options &opts)
  {
    if (!opts.has("model") || !opts.has("data"))
    {
      octopus::log::error("evaluate: --model FILE and --data FILE are required");
      return 2;
    }

    octopus::TeamMap teamMap;
    const octopus::TeamMap *mapPtr = nullptr;
    if (opts.has("teams"))
    {
      teamMap = octopus::TeamMap::load(opts.value("teams"));
      mapPtr = &teamMap;
    }

    octopus::Model model = octopus::Model::load(opts.value("model"));
    const std::vector<octopus::Sample> samples = octopus::loadSamples(opts.value("data"), mapPtr);
    const auto metrics = octopus::evaluateForecasts(model, samples, usesFractionalOdds(samples));
    if (metrics.total)
      std::cout << "chronological evaluation (" << metrics.total << " matches):\n"
                << "  model:  accuracy " << std::fixed << std::setprecision(2)
                << (100.0 * metrics.modelCorrect / metrics.total) << "%, log loss "
                << metrics.modelLogLoss << ", Brier " << metrics.modelBrier
                << ", draw recall " << (100.0 * metrics.modelDrawRecall()) << "%\n"
                << "  market: accuracy " << (100.0 * metrics.marketCorrect / metrics.total)
                << "%, log loss " << metrics.marketLogLoss << ", Brier " << metrics.marketBrier
                << ", draw recall " << (100.0 * metrics.marketDrawRecall()) << "%\n";
    return 0;
  }

  int commandReport(const Options &opts)
  {
    const std::string dataDir = opts.value("data-dir", "data");
    std::string league = opts.value("league");
    std::string modelPath = opts.value("model");
    std::string dataPath = opts.value("data");
    std::string fixturesPath = opts.value("fixtures");
    std::string teamsPath = opts.value("teams");
    std::string reportPrefix = opts.value("out-prefix");

    if (!league.empty())
    {
      octopus::League known{};
      if (!octopus::leagueFromName(league, known))
      {
        octopus::log::error("report: unknown league '" + league + "'");
        return 2;
      }
      league = octopus::leagueName(known);
      const std::string stem = dataDir + "/" + league;
      if (modelPath.empty())
        modelPath = stem + ".model";
      if (dataPath.empty())
        dataPath = stem + "_train.csv";
      if (fixturesPath.empty())
        fixturesPath = stem + "_predict.csv";
      if (teamsPath.empty())
        teamsPath = stem + "_teams.csv";
      if (reportPrefix.empty())
        reportPrefix = stem;
    }

    if (modelPath.empty() || dataPath.empty() || fixturesPath.empty())
    {
      octopus::log::error("report: --league NAME or --model, --data and --fixtures are required");
      return 2;
    }
    if (reportPrefix.empty())
      reportPrefix = (fs::path(dataPath).parent_path() / "octopus_report").string();

    octopus::TeamMap teamMap;
    const octopus::TeamMap *mapPtr = nullptr;
    if (!teamsPath.empty() && fs::exists(teamsPath))
    {
      teamMap = octopus::TeamMap::load(teamsPath);
      mapPtr = &teamMap;
    }

    const octopus::Model model = octopus::Model::load(modelPath);
    const auto training = octopus::loadSamples(dataPath, mapPtr);
    const auto fixtures = octopus::loadFixtures(fixturesPath, mapPtr);

    octopus::ReportOptions options;
    options.league = league.empty() ? fs::path(modelPath).stem().string() : league;
    options.training = training;
    options.fixtures = fixtures;
    options.teams = mapPtr;
    options.fractionalOdds = usesFractionalOdds(training);
    options.maxPicks = static_cast<std::size_t>(std::max(0L, opts.integer("picks", 3L)));
    options.maxUpsets = static_cast<std::size_t>(std::max(0L, opts.integer("max-upsets", 10L)));
    options.upsetMinProbability = opts.number("upset-min-prob", options.upsetMinProbability);
    options.upsetMinGap = opts.number("upset-min-gap", options.upsetMinGap);

    octopus::LeagueReport report;
    const bool hasBacktest = octopus::buildReport(model, options, report);
    const std::string csvText = octopus::reportToCsv(report);
    const std::string jsonText = octopus::reportToJson(report);

    const std::string csvPath = reportPrefix + "_report.csv";
    const std::string jsonPath = reportPrefix + "_report.json";
    std::error_code ec;
    fs::create_directories(fs::path(csvPath).parent_path(), ec);
    {
      std::ofstream out(csvPath, std::ios::binary | std::ios::trunc);
      if (!out)
      {
        octopus::log::error("report: cannot write to " + csvPath);
        return 1;
      }
      out << csvText;
    }
    {
      std::ofstream out(jsonPath, std::ios::binary | std::ios::trunc);
      if (!out)
      {
        octopus::log::error("report: cannot write to " + jsonPath);
        return 1;
      }
      out << jsonText;
    }

    if (opts.has("json"))
    {
      std::cout << jsonText;
    }
    else
    {
      const auto &summary = report.actualVsMarket;
      std::cout << "report: " << options.league << "\n"
                << "  fixtures " << report.fixtures.size()
                << ", value picks " << report.valuePicks.size()
                << ", upsets " << report.upsets.size() << "\n";
      if (hasBacktest)
      {
        std::cout << "  actual vs market (" << summary.samples << " matches): model "
                  << std::fixed << std::setprecision(1) << (100.0 * summary.modelAccuracy)
                  << "%, market " << (100.0 * summary.marketAccuracy) << "%\n";
        if (!summary.teamAccuracy.empty())
        {
          const auto &best = summary.teamAccuracy.front();
          std::cout << "  most correctly predicted: " << best.team << " ("
                    << std::setprecision(1) << (100.0 * best.accuracy) << "% of "
                    << best.matches << " matches)\n";
        }
      }
      else
      {
        std::cout << "  no chronological backtest: need at least 90 training rows\n";
      }
      std::cout << "  wrote " << csvPath << " and " << jsonPath << "\n";
    }
    return 0;
  }

  /// `octopus add`: resolve name-based fixtures and either append them to a
  /// league training CSV (when a result is known) or write them out as numeric
  /// prediction input (when it is not).
  int commandAdd(const Options &opts)
  {
    std::string teamsPath = opts.value("teams");
    std::string trainPath = opts.value("data");
    std::string outPath = opts.value("out");
    const std::string dataDir = opts.value("data-dir", "data");

    if (opts.has("league"))
    {
      octopus::League league{};
      if (!octopus::leagueFromName(opts.value("league"), league))
      {
        octopus::log::error("add: unknown league '" + opts.value("league") + "'");
        return 2;
      }
      const std::string stem = dataDir + "/" + octopus::leagueName(league);
      if (teamsPath.empty())
        teamsPath = stem + "_teams.csv";
      if (trainPath.empty())
        trainPath = stem + "_train.csv";
      if (outPath.empty())
        outPath = stem + "_predict.csv";
    }

    if (teamsPath.empty())
    {
      octopus::log::error("add: --teams FILE (or --league NAME) is required to resolve names");
      return 2;
    }

    const octopus::TeamMap teamMap = octopus::TeamMap::load(teamsPath);
    octopus::log::info("add: loaded " + std::to_string(teamMap.size()) + " team mappings from " + teamsPath);

    // Read the (possibly pasted C++) fixture text from a file or stdin.
    const std::string inputPath = opts.value("fixtures");
    std::string text;
    if (inputPath.empty() || inputPath == "-")
    {
      std::ostringstream ss;
      ss << std::cin.rdbuf();
      text = ss.str();
    }
    else
    {
      std::ifstream in(inputPath, std::ios::binary);
      if (!in)
      {
        octopus::log::error("add: cannot open '" + inputPath + "'");
        return 1;
      }
      std::ostringstream ss;
      ss << in.rdbuf();
      text = ss.str();
    }

    std::vector<octopus::Sample> records;
    try
    {
      records = octopus::parseFixtureList(text, &teamMap);
    }
    catch (const std::exception &ex)
    {
      octopus::log::error(std::string("add: ") + ex.what());
      return 1;
    }

    if (records.empty())
    {
      octopus::log::error("add: no fixtures found in the input");
      return 1;
    }

    if (opts.has("result"))
    {
      const long r = opts.integer("result", 0);
      if (r != 1 && r != 2 && r != 3)
      {
        octopus::log::error("add: --result must be 1, 2 or 3");
        return 2;
      }
      for (auto &s : records)
        s.result = (uint8_t)r;
    }

    std::vector<octopus::Sample> labelled;
    std::vector<octopus::Sample> unlabelled;
    for (const auto &s : records)
    {
      if (s.result == 0)
        unlabelled.push_back(s);
      else
        labelled.push_back(s);
    }

    if (!labelled.empty() && trainPath.empty())
    {
      octopus::log::error("add: " + std::to_string(labelled.size()) +
                          " fixture(s) have a result but no --data FILE was given to append them to");
      return 2;
    }
    if (!unlabelled.empty() && outPath.empty())
    {
      octopus::log::error("add: " + std::to_string(unlabelled.size()) +
                          " fixture(s) have no result; pass --result 1|2|3 to label them "
                          "or --out FILE to write prediction input");
      return 2;
    }

    const bool dryRun = opts.has("dry-run");
    std::cout << "resolved " << records.size() << " fixture(s): " << labelled.size()
              << " labelled, " << unlabelled.size() << " unlabelled\n";

    if (!labelled.empty())
    {
      std::cout << (dryRun ? "[dry-run] would append to " : "append to ") << trainPath << ":\n";
      for (const auto &s : labelled)
        std::cout << "  " << octopus::formatSample(s) << "\n";
    }
    if (!unlabelled.empty())
    {
      std::cout << (dryRun ? "[dry-run] would write to " : "write to ") << outPath << ":\n";
      for (const auto &s : unlabelled)
        std::cout << "  " << octopus::formatFixture(s.features) << "\n";
    }

    if (dryRun)
      return 0;

    if (!labelled.empty())
    {
      for (const auto &s : labelled)
        octopus::appendLine(trainPath, octopus::formatSample(s));
      octopus::log::info("add: appended " + std::to_string(labelled.size()) + " row(s) to " + trainPath);
    }

    if (!unlabelled.empty())
    {
      std::ofstream out(outPath, std::ios::trunc);
      if (!out)
      {
        octopus::log::error("add: cannot write to '" + outPath + "'");
        return 1;
      }
      out << "# fixtures resolved from team names by 'octopus add'\n";
      out << "# feed to: octopus predict --model <model> --fixtures " << outPath << "\n";
      out << "# homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam\n";
      for (const auto &s : unlabelled)
        out << octopus::formatFixture(s.features) << "\n";
      octopus::log::info("add: wrote " + std::to_string(unlabelled.size()) + " fixture(s) to " + outPath);
    }

    return 0;
  }
} // namespace

int main(int argc, char **argv)
{
  if (argc < 2)
  {
    printUsage();
    return 1;
  }

  const std::string command = argv[1];
  try
  {
    if (command == "help" || command == "--help" || command == "-h")
    {
      printUsage();
      return 0;
    }
    if (command == "version" || command == "--version")
    {
      std::cout << "octopus " << kVersion << "\n";
      return 0;
    }

    const Options opts = parseOptions(argc, argv, 2);
    applyLogOptions(opts);
    if (opts.has("help"))
    {
      printUsage();
      return 0;
    }

    if (command == "train")
      return commandTrain(opts);
    if (command == "tune")
      return commandTune(opts);
    if (command == "predict")
      return commandPredict(opts);
    if (command == "evaluate")
      return commandEvaluate(opts);
    if (command == "report")
      return commandReport(opts);
    if (command == "add")
      return commandAdd(opts);

    octopus::log::error("unknown command '" + command + "'");
    printUsage();
    return 2;
  }
  catch (const std::exception &ex)
  {
    octopus::log::error(std::string("fatal: ") + ex.what());
    return 1;
  }
}
