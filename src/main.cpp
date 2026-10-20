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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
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
#include "octopus/StringUtil.h"
#include "octopus/TeamMap.h"
#include "octopus/Types.h"

namespace
{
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

  const std::set<std::string> kBooleanFlags = {"json", "verbose", "quiet", "help", "version", "dry-run"};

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
                                           "  octopus predict  --model FILE --fixtures FILE [options]\n"
                                           "  octopus evaluate --model FILE --data FILE [options]\n"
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
                                           "  --holdout F      fraction held out for evaluation, e.g. 0.2\n"
                                           "  --seed N         RNG seed for the holdout split (default: 1234)\n"
                                           "\n"
                                           "PREDICT OPTIONS:\n"
                                           "  --fixtures FILE  input fixtures (7 numeric fields per line)\n"
                                           "  --hedge X        emit a 2-way hedge when top-two gap <= X (e.g. 0.1)\n"
                                           "  --json           emit JSON instead of a table\n"
                                           "  --out FILE       write output to FILE instead of stdout\n"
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
                                           "  sample  : <fixture>,result     where result is 1 (home) 2 (draw) 3 (away)\n";
  }

  /// Deterministic shuffle + split for holdout evaluation.
  void splitHoldout(std::vector<octopus::Sample> &samples, double holdout, uint32_t seed,
                    std::vector<octopus::Sample> &train, std::vector<octopus::Sample> &test)
  {
    std::mt19937 rng(seed);
    std::shuffle(samples.begin(), samples.end(), rng);
    std::size_t testCount = (std::size_t)std::llround(holdout * (double)samples.size());
    if (testCount == 0 && !samples.empty())
      testCount = 1;
    if (testCount >= samples.size())
      testCount = samples.size() / 2; // never leave the training set empty
    test.assign(samples.begin(), samples.begin() + testCount);
    train.assign(samples.begin() + testCount, samples.end());
  }

  void printConfusion(const octopus::EvalResult &r, std::ostream &out)
  {
    out << "confusion (rows = actual, cols = predicted 1/2/3):\n";
    out << "        pred1  pred2  pred3\n";
    for (int a = 1; a <= 3; ++a)
    {
      out << "actual" << a << "  ";
      for (int p = 1; p <= 3; ++p)
        out << std::setw(6) << r.confusion[a][p] << " ";
      out << "\n";
    }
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

    std::vector<octopus::Sample> trainSet = samples;
    std::vector<octopus::Sample> testSet;
    const double holdout = opts.number("holdout", 0.0);
    if (holdout > 0.0)
    {
      splitHoldout(samples, holdout, (uint32_t)opts.integer("seed", 1234), trainSet, testSet);
      octopus::log::info("train: holdout split -> " + std::to_string(trainSet.size()) + " train / " +
                         std::to_string(testSet.size()) + " test");
    }

    octopus::Model model;
    model.train(trainSet, params);

    const octopus::EvalResult trainEval = octopus::evaluate(model, trainSet);
    std::cout << "train accuracy: " << std::fixed << std::setprecision(2)
              << (trainEval.accuracy() * 100.0) << "% (" << trainEval.correct << "/" << trainEval.total << ")\n";
    if (!testSet.empty())
    {
      const octopus::EvalResult testEval = octopus::evaluate(model, testSet);
      std::cout << "holdout accuracy: " << (testEval.accuracy() * 100.0) << "% ("
                << testEval.correct << "/" << testEval.total << ")\n";
      printConfusion(testEval, std::cout);
    }

    model.save(modelPath);
    octopus::log::info("train: saved model to " + modelPath);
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

    const octopus::Model model = octopus::Model::load(opts.value("model"));
    const std::vector<octopus::Sample> samples = octopus::loadSamples(opts.value("data"), mapPtr);

    const octopus::EvalResult r = octopus::evaluate(model, samples);
    std::cout << "accuracy: " << std::fixed << std::setprecision(2) << (r.accuracy() * 100.0)
              << "% (" << r.correct << "/" << r.total << ")\n";
    printConfusion(r, std::cout);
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
    if (command == "predict")
      return commandPredict(opts);
    if (command == "evaluate")
      return commandEvaluate(opts);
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
