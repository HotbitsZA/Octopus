/**
  Octopus - core unit tests.

  Deliberately dependency-free (no gtest): each CHECK increments a failure
  counter and the process returns non-zero if anything failed, so CTest can
  consume it directly.
*/

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "octopus/DataLoader.h"
#include "octopus/FixtureIO.h"
#include "octopus/Model.h"
#include "octopus/Predictor.h"
#include "octopus/Report.h"
#include "octopus/StringUtil.h"
#include "octopus/TeamMap.h"
#include "octopus/Tuner.h"
#include "octopus/Types.h"

namespace
{
  int g_failures = 0;

  void check(bool condition, const std::string &what)
  {
    if (condition)
    {
      std::cout << "  ok   : " << what << "\n";
    }
    else
    {
      ++g_failures;
      std::cout << "  FAIL : " << what << "\n";
    }
  }

  bool nearlyEqual(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

  void testStringUtil()
  {
    std::cout << "[StringUtil]\n";
    check(octopus::strutil::trim("  hi  ") == "hi", "trim");
    auto tokens = octopus::strutil::tokenize("1, 2, 3, 4");
    check(tokens.size() == 4, "tokenize splits comma records");
    check(tokens.size() == 4 && tokens[3] == "4", "tokenize value");
    auto ws = octopus::strutil::tokenize("1 2   3 4");
    check(ws.size() == 4, "tokenize falls back to whitespace");
    auto named = octopus::strutil::tokenize("Real Madrid,2");
    check(named.size() == 2 && named[0] == "Real Madrid", "tokenize keeps spaces inside names");

    double v = 0.0;
    check(octopus::strutil::parseNumber("3.5", v) && nearlyEqual(v, 3.5), "parseNumber works");
    check(!octopus::strutil::parseNumber("3.5x", v), "parseNumber rejects trailing junk");
    check(octopus::strutil::isInteger("12"), "isInteger true");
    check(!octopus::strutil::isInteger("12.5"), "isInteger false for decimals");
  }

  void testParseFixture()
  {
    std::cout << "[parseFixture]\n";
    octopus::FeatureVector fv{};
    std::string err;
    // Canonical numeric form: exactly the agreed 7-field order.
    check(octopus::parseFixture("1,3,0.14,7.50,16.00,8,2", fv, nullptr, err), "numeric fixture parses");
    check(fv[octopus::kHomeTeam] == 1.0 && fv[octopus::kHomeOdds] == 0.14 &&
              fv[octopus::kDrawOdds] == 7.50 && fv[octopus::kAwayTeam] == 2.0,
          "feature order preserved");

    check(!octopus::parseFixture("1,3,0.14", fv, nullptr, err), "too few fields rejected");

    // Named form via a team map.
    octopus::TeamMap map;
    {
      std::ofstream f("test_teams.tmp");
      f << "Barcelona,1\nReal Madrid,2\n";
    }
    map = octopus::TeamMap::load("test_teams.tmp");
    check(octopus::parseFixture("Barcelona,3,0.14,7.50,16.00,8,Real Madrid", fv, &map, err),
          "named fixture parses via map");
    check(fv[octopus::kHomeTeam] == 1.0 && fv[octopus::kAwayTeam] == 2.0, "names resolved to ids");
    std::remove("test_teams.tmp");
  }

  void testLeagueNames()
  {
    std::cout << "[League names]\n";
    octopus::League l{};
    check(octopus::leagueFromName("LaLiga", l) && l == octopus::League::LaLiga, "canonical name");
    check(octopus::leagueFromName("laliga", l) && l == octopus::League::LaLiga, "lower case");
    check(octopus::leagueFromName("La Liga", l) && l == octopus::League::LaLiga, "spaced name");
    check(octopus::leagueFromName("Ligue 1", l) && l == octopus::League::Ligue1, "ligue 1");
    check(octopus::leagueFromName("SeriaA", l) && l == octopus::League::SeriaA, "canonical seriaa");
    check(octopus::leagueFromName("Serie A", l) && l == octopus::League::SeriaA, "serie a alias");
    check(!octopus::leagueFromName("Nope", l), "unknown league rejected");
  }

  void testNormalizeKey()
  {
    std::cout << "[normalizeKey]\n";
    using octopus::strutil::normalizeKey;
    check(normalizeKey("Real Madrid") == "REAL_MADRID", "spaces become underscore");
    check(normalizeKey("real madrid") == "REAL_MADRID", "case folded");
    check(normalizeKey("REAL_MADRID") == "REAL_MADRID", "existing underscores kept");
    check(normalizeKey("Real-Madrid") == "REAL_MADRID", "dashes collapsed");
    check(normalizeKey("Mainz 05") == "MAINZ_05", "digits kept");
    check(normalizeKey("  PSG  ") == "PSG", "leading/trailing separators dropped");
  }

  void testTeamMapFuzzy()
  {
    std::cout << "[TeamMap fuzzy]\n";
    {
      std::ofstream f("test_teams_fuzzy.tmp");
      f << "REAL_MADRID,15\nBARCELONA,4\n";
    }
    const octopus::TeamMap map = octopus::TeamMap::load("test_teams_fuzzy.tmp");

    int id = 0;
    check(map.tryId("REAL_MADRID", id) && id == 15, "exact name lookup");
    check(map.tryId("Real Madrid", id) && id == 15, "display name lookup");
    check(map.tryId("real madrid", id) && id == 15, "lower-case lookup");
    check(map.tryId("Real-Madrid", id) && id == 15, "punctuated lookup");
    check(map.has("barcelona"), "has() is forgiving too");
    check(!map.tryId("NOPE", id), "unknown name fails");
    std::remove("test_teams_fuzzy.tmp");
  }

  void testFixtureIO()
  {
    std::cout << "[FixtureIO]\n";
    {
      std::ofstream f("test_teams_io.tmp");
      f << "LEVANTE,11\nCADIZ,22\nCELTA_VIGO,5\nREAL_BETIS,14\nBARCELONA,4\n";
    }
    const octopus::TeamMap map = octopus::TeamMap::load("test_teams_io.tmp");

    // Verbatim paste of an old C++ initialiser block, including scaffolding.
    const std::string block =
        "const std::vector<std::vector<double>> LaLigaNewFix {\n"
        "    {LEVANTE,14,0.83,2.80,3.20,12,CADIZ},\n"
        "\n"
        "    {CELTA_VIGO,8,2.25,2.75,1.10,6,Real Betis},\n"
        "    // a stray comment\n"
        "    {BARCELONA,1,0.15,6.93,16.26,18,LEVANTE},\n"
        "};\n";

    const auto records = octopus::parseFixtureList(block, &map);
    check(records.size() == 3, "three fixtures parsed from the pasted block");
    check(records[0].result == 0, "unlabelled record has result 0");
    check(records[0].features[octopus::kHomeTeam] == 11.0 &&
              records[0].features[octopus::kAwayTeam] == 22.0,
          "team names resolved to ids");
    check(records[1].features[octopus::kAwayTeam] == 14.0, "display name with a space resolved");

    const auto labelled = octopus::parseFixtureList("LEVANTE,14,0.83,2.80,3.20,12,CADIZ,1\n", &map);
    check(labelled.size() == 1 && labelled[0].result == 1, "labelled record keeps its result");

    check(octopus::formatSample(labelled[0]) == "11,14,0.83,2.8,3.2,12,22,1", "formatSample");
    check(octopus::formatFixture(records[0].features) == "11,14,0.83,2.8,3.2,12,22", "formatFixture");

    bool threw = false;
    try
    {
      octopus::parseFixtureList("LEVANTE,14,0.83\n", &map);
    }
    catch (const std::exception &)
    {
      threw = true;
    }
    check(threw, "malformed record is reported");

    std::remove("test_append.tmp");
    octopus::appendLine("test_append.tmp", "row-1");
    octopus::appendLine("test_append.tmp", "row-2");
    {
      std::ifstream in("test_append.tmp");
      std::string l1, l2;
      std::getline(in, l1);
      std::getline(in, l2);
      check(l1 == "row-1" && l2 == "row-2", "appendLine appends one row per line");
    }
    std::remove("test_append.tmp");

    std::remove("test_teams_io.tmp");
  }

  /// Build a linearly separable synthetic set so the SVM should fit it well.
  /// Labels depend only on (awayPos - homePos), which a linear model can express
  /// exactly: diff > 3 -> home, diff < -3 -> away, otherwise draw.
  std::vector<octopus::Sample> makeSynthetic(std::size_t n)
  {
    std::vector<octopus::Sample> samples;
    samples.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
    {
      octopus::Sample s;
      const int home = (int)((i * 13 + 1) % 20) + 1;
      const int away = (int)((i * 7 + 5) % 20) + 1;
      const int homePos = (int)(i % 20) + 1;
      const int awayPos = (int)((i / 20) % 20) + 1;

      s.features[octopus::kHomeTeam] = home;
      s.features[octopus::kHomePosition] = homePos;
      s.features[octopus::kHomeOdds] = 1.0 + homePos * 0.2;
      s.features[octopus::kDrawOdds] = 3.5;
      s.features[octopus::kAwayOdds] = 1.0 + awayPos * 0.2;
      s.features[octopus::kAwayPosition] = awayPos;
      s.features[octopus::kAwayTeam] = away;

      const int diff = awayPos - homePos;
      s.result = diff > 3 ? 1 : (diff < -3 ? 3 : 2);
      samples.push_back(s);
    }
    return samples;
  }

  void testModelTrainSaveLoad()
  {
    std::cout << "[Model]\n";
    auto samples = makeSynthetic(400);

    octopus::Model model;
    octopus::TrainParams params;
    params.numThreads = 2;
    params.c = 100.0;
    params.epsilon = 1e-6;
    params.maxIterations = 200000;
    model.train(samples, params);
    check(model.trained(), "model reports trained");

    const auto eval = octopus::evaluate(model, samples);
    check(eval.accuracy() > 0.9,
          "high train accuracy on separable data (got " +
              std::to_string((int)(eval.accuracy() * 100.0)) + "%)");

    // Probabilities sum to ~1.
    const auto p = model.predict(samples[0].features);
    const double sum = p.probs[1] + p.probs[2] + p.probs[3];
    check(nearlyEqual(sum, 1.0, 1e-6), "probabilities sum to 1");

    model.save("test_model.tmp");
    octopus::Model loaded = octopus::Model::load("test_model.tmp");

    bool identical = true;
    for (std::size_t i = 0; i < samples.size() && identical; ++i)
    {
      const auto a = model.predict(samples[i].features);
      const auto b = loaded.predict(samples[i].features);
      if (a.result != b.result || !nearlyEqual(a.probs[1], b.probs[1], 1e-9))
        identical = false;
    }
    check(identical, "save/load round-trip preserves predictions");
    std::remove("test_model.tmp");
  }

  void testModelIgnoresTeamIds()
  {
    std::cout << "[Model team ids]\n";

    // The record -> model-input projection keeps the positions and odds and
    // drops the two team ids.
    octopus::FeatureVector f{};
    f[octopus::kHomeTeam] = 7.0;
    f[octopus::kHomePosition] = 2.0;
    f[octopus::kHomeOdds] = 1.5;
    f[octopus::kDrawOdds] = 3.4;
    f[octopus::kAwayOdds] = 4.5;
    f[octopus::kAwayPosition] = 5.0;
    f[octopus::kAwayTeam] = 9.0;

    const octopus::ModelFeatureVector m = octopus::toModelFeatures(f);
    check(m.size() == octopus::kBaseModelFeatureCount && m[0] == 2.0 && m[1] == 1.5 &&
              m[2] == 3.4 && m[3] == 4.5 && m[4] == 5.0,
          "toModelFeatures selects positions and odds only");

    auto samples = makeSynthetic(400);
    octopus::Model model;
    octopus::TrainParams params;
    params.numThreads = 2;
    params.c = 100.0;
    params.epsilon = 1e-6;
    params.maxIterations = 200000;
    model.train(samples, params);

    // Raw ids are not numeric features: two unseen teams both start at 1500 Elo.
    bool identical = true;
    octopus::FeatureVector first = samples[0].features;
    octopus::FeatureVector second = first;
    first[octopus::kHomeTeam] = 9999.0;
    first[octopus::kAwayTeam] = 9998.0;
    second[octopus::kHomeTeam] = 12345.0;
    second[octopus::kAwayTeam] = 54321.0;
    const auto a = model.predict(first);
    const auto b = model.predict(second);
    for (int k = 1; k <= 3; ++k)
      if (!nearlyEqual(a.probs[k], b.probs[k], 1e-12))
        identical = false;
    check(identical, "raw team ids are not numeric model inputs");
  }

  void testPredictorHedge()
  {
    std::cout << "[Predictor]\n";
    auto samples = makeSynthetic(200);
    octopus::Model model;
    octopus::TrainParams params;
    params.numThreads = 2;
    params.maxIterations = 2000;
    model.train(samples, params);

    octopus::Predictor strict(model, 0.0);
    octopus::Predictor loose(model, 1.0); // huge margin -> always hedges
    const auto &f = samples[0].features;
    check(strict.predict(f).hedge.empty(), "no hedge when margin disabled");
    check(!loose.predict(f).hedge.empty(), "hedge emitted when margin is large");
  }

  void testReportMath()
  {
    std::cout << "[Report]\n";
    // Decimal odds: 2/3.5/4 -> raw 0.5/0.2857/0.25, margin removed.
    const auto market = octopus::marketProbabilities({{2.0, 3.5, 4.0}}, false);
    const double total = 0.5 + 1.0 / 3.5 + 0.25;
    check(nearlyEqual(market[0], 0.5 / total) && nearlyEqual(market[1], (1.0 / 3.5) / total) &&
              nearlyEqual(market[2], 0.25 / total),
          "bookmaker margin is removed from market probabilities");
    check(nearlyEqual(market[0] + market[1] + market[2], 1.0, 1e-12),
          "market probabilities sum to one");
    check(nearlyEqual(octopus::toDecimalOdds(0.93, true), 1.93),
          "fractional price converts to decimal");
    check(nearlyEqual(octopus::toDecimalOdds(1.93, false), 1.93),
          "decimal price is passed through");

    // Upsets and value picks are derived from model probabilities vs market.
    auto samples = makeSynthetic(400);
    octopus::Model model;
    octopus::TrainParams params;
    params.numThreads = 2;
    params.maxIterations = 2000;
    model.train(samples, params);

    octopus::ReportOptions options;
    options.league = "Test";
    options.training = samples;
    options.fixtures = {samples[0].features, samples[1].features};
    options.upsetMinProbability = 0.0;
    options.upsetMinGap = 0.0;
    octopus::LeagueReport report;
    const bool backtest = octopus::buildReport(model, options, report);
    check(backtest, "chronological backtest is available on a larger sample");
    check(report.fixtures.size() == 2, "every fixture is reported");
    check(report.actualVsMarket.samples > 0, "backtest evaluates the newest block");
    check(!report.actualVsMarket.teamAccuracy.empty(),
          "team accuracy table contains both sides of evaluated matches");
    if (!report.actualVsMarket.teamAccuracy.empty())
    {
      check(report.actualVsMarket.teamAccuracy.front().accuracy >=
                report.actualVsMarket.teamAccuracy.back().accuracy,
            "team accuracy is sorted descending");
    }
    for (std::size_t i = 1; i < report.actualVsMarket.teamAccuracy.size(); ++i)
    {
      const auto &a = report.actualVsMarket.teamAccuracy[i - 1];
      const auto &b = report.actualVsMarket.teamAccuracy[i];
      check(a.accuracy > b.accuracy || (a.correct > b.correct) ||
                (a.matches > b.matches) || (a.team < b.team),
            "team accuracy ties are broken deterministically");
    }

    const std::string csv = octopus::reportToCsv(report);
    const std::string json = octopus::reportToJson(report);
    check(csv.find("team prediction accuracy") != std::string::npos,
          "CSV report includes the team accuracy section");
    check(json.find("\"team_accuracy\"") != std::string::npos,
          "JSON report includes the team accuracy section");
    check(json.find("\"market_log_loss\"") != std::string::npos,
          "JSON report includes the market comparison metrics");

    const auto pickReport = report;
    for (const auto &pick : pickReport.valuePicks)
      check(pick.expectedValue > 0.0, "value picks have positive expected value");
  }

  void testTuner()
  {
    std::cout << "[Tuner]\n";
    auto samples = makeSynthetic(400);

    octopus::TuneParams params;
    params.folds = 3;
    params.maxCalls = 6;
    params.maxSamples = 200;
    params.numThreads = 1; // deterministic
    params.seed = 42;

    const octopus::TuneResult r = octopus::tune(samples, params);

    check(r.folds == 3, "tuner reports the fold count");
    check(r.samples == 400, "tuner reports all supplied samples");
    check(r.tuningSamples == 200, "tuner honours the sample cap");
    check(r.evaluations >= 2, "tuner evaluates the default plus at least one candidate");
    check(r.cvAccuracy > 0.8,
          "tuner finds a strong model on separable data (got " +
              std::to_string((int)(r.cvAccuracy * 100.0)) + "%)");
    check(r.best.c >= r.cMin && r.best.c <= r.cMax,
          "best C lies inside the searched range (got " + std::to_string(r.best.c) + " in [" +
              std::to_string(r.cMin) + ", " + std::to_string(r.cMax) + "])");
    check(r.best.epsilon >= r.epsilonMin && r.best.epsilon <= r.epsilonMax,
          "best epsilon lies inside the searched range");
    check(r.cRangeAuto && r.epsilonRangeAuto, "ranges default to automatic");

    // dlib's structural SVM adapts its subgradient accumulation to measured
    // wall-clock timings, so a repeated run is not bit-identical. Check that it
    // still lands on a good model rather than claiming exact reproducibility.
    const octopus::TuneResult again = octopus::tune(samples, params);
    check(again.cvAccuracy > 0.8, "a repeated tuning run also finds a strong model");

    // Manual ranges must be used verbatim.
    octopus::TuneParams manual = params;
    manual.autoCRange = false;
    manual.cMin = 0.5;
    manual.cMax = 2.0;
    manual.autoEpsilonRange = false;
    manual.epsilonMin = 1e-4;
    manual.epsilonMax = 1e-2;
    const octopus::TuneResult m = octopus::tune(samples, manual);
    check(!m.cRangeAuto && nearlyEqual(m.cMin, 0.5) && nearlyEqual(m.cMax, 2.0),
          "manual C range is respected");
    check(m.best.c >= 0.5 && m.best.c <= 2.0, "best C honours the manual range");

    // Sanity checks on bad input.
    bool threw = false;
    try
    {
      octopus::tune(std::vector<octopus::Sample>{}, params);
    }
    catch (const std::exception &)
    {
      threw = true;
    }
    check(threw, "tuner rejects empty input");
  }
} // namespace

int main()
{
  testStringUtil();
  testParseFixture();
  testLeagueNames();
  testNormalizeKey();
  testTeamMapFuzzy();
  testFixtureIO();
  testModelTrainSaveLoad();
  testModelIgnoresTeamIds();
  testPredictorHedge();
  testReportMath();
  testTuner();

  if (g_failures == 0)
  {
    std::cout << "\nALL TESTS PASSED\n";
    return 0;
  }
  std::cout << "\n" << g_failures << " TEST(S) FAILED\n";
  return 1;
}
