#include "octopus/Report.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "octopus/Json.h"
#include "octopus/Log.h"

namespace octopus
{
  namespace
  {
    constexpr double kMinOdds = 1.0;

    struct TeamTally
    {
      std::size_t matches = 0;
      std::size_t correct = 0;
    };

    std::string teamName(const TeamMap *map, int id)
    {
      std::string name;
      if (map != nullptr && map->tryName(id, name) && !name.empty())
        return name;
      return std::to_string(id);
    }

    int teamKey(const FeatureVector &features, std::size_t index)
    {
      return static_cast<int>(std::llround(features[index]));
    }

    bool validProbabilities(const std::array<double, 3> &probabilities)
    {
      double total = 0.0;
      for (double value : probabilities)
      {
        if (!(value > 0.0) || !std::isfinite(value))
          return false;
        total += value;
      }
      return std::fabs(total - 1.0) < 1e-9;
    }

    std::array<double, 3> storedOdds(const FeatureVector &features)
    {
      return {{features[kHomeOdds], features[kDrawOdds], features[kAwayOdds]}};
    }

    uint8_t argmax(const std::array<double, 3> &values)
    {
      uint8_t best = 1;
      for (std::size_t i = 1; i < values.size(); ++i)
        if (values[i] > values[best - 1])
          best = static_cast<uint8_t>(i + 1);
      return best;
    }

    struct ChronologicalSplit
    {
      std::vector<Sample> fit;
      std::vector<Sample> calibration;
      std::vector<Sample> test;
    };

    ChronologicalSplit split(const std::vector<Sample> &samples, double holdout)
    {
      ChronologicalSplit split;
      if (!(holdout > 0.0) || !(holdout < 0.5) || samples.size() < 90)
        return split;
      const std::size_t testCount = std::max<std::size_t>(
          30, static_cast<std::size_t>(std::llround(holdout * (double)samples.size())));
      const std::size_t calibrationCount = std::max<std::size_t>(30, samples.size() / 10);
      if (testCount + calibrationCount + 2 >= samples.size())
        return split;
      const std::size_t testStart = samples.size() - testCount;
      const std::size_t calibrationStart = testStart - calibrationCount;
      split.fit.assign(samples.begin(), samples.begin() + calibrationStart);
      split.calibration.assign(samples.begin() + calibrationStart, samples.begin() + testStart);
      split.test.assign(samples.begin() + testStart, samples.end());
      return split;
    }

    bool hasTwoClasses(const std::vector<Sample> &samples)
    {
      bool seen[4] = {false, false, false, false};
      int classes = 0;
      for (const auto &sample : samples)
        if (isOutcome(sample.result) && !seen[sample.result])
        {
          seen[sample.result] = true;
          ++classes;
        }
      return classes >= 2;
    }

    void tallyTeams(const Prediction &prediction, const Sample &sample,
                    std::map<int, TeamTally> &tallies)
    {
      const int home = teamKey(sample.features, kHomeTeam);
      const int away = teamKey(sample.features, kAwayTeam);
      ++tallies[home].matches;
      ++tallies[away].matches;
      if (prediction.result == sample.result)
      {
        ++tallies[home].correct;
        ++tallies[away].correct;
      }
    }

    void rankTeams(const std::map<int, TeamTally> &tallies, const TeamMap *map,
                   std::vector<TeamAccuracyRow> &out)
    {
      out.clear();
      out.reserve(tallies.size());
      for (const auto &entry : tallies)
      {
        if (entry.second.matches == 0)
          continue;
        TeamAccuracyRow row;
        row.teamId = entry.first;
        row.team = teamName(map, entry.first);
        row.matches = entry.second.matches;
        row.correct = entry.second.correct;
        row.accuracy = (double)entry.second.correct / (double)entry.second.matches;
        out.push_back(row);
      }
      std::sort(out.begin(), out.end(),
                [](const TeamAccuracyRow &a, const TeamAccuracyRow &b)
                {
                  if (a.accuracy != b.accuracy)
                    return a.accuracy > b.accuracy;
                  if (a.correct != b.correct)
                    return a.correct > b.correct;
                  if (a.matches != b.matches)
                    return a.matches > b.matches;
                  return a.team < b.team;
                });
      for (std::size_t i = 0; i < out.size(); ++i)
        out[i].rank = i + 1;
    }

    std::string csvField(const std::string &value)
    {
      if (value.find_first_of(",\"\n\r") == std::string::npos)
        return value;
      std::string out = "\"";
      for (char c : value)
      {
        if (c == '"')
          out += "\"\"";
        else
          out += c;
      }
      out += '"';
      return out;
    }

    std::string decimal(double value)
    {
      std::ostringstream out;
      out << std::fixed << std::setprecision(6) << value;
      return out.str();
    }

    void appendArray(std::ostringstream &out, const std::array<double, 3> &values)
    {
      out << '[';
      for (std::size_t i = 0; i < values.size(); ++i)
      {
        if (i)
          out << ", ";
        out << json::number(values[i]);
      }
      out << ']';
    }

    void appendOutcomeArray(std::ostringstream &out, const std::array<OutcomeValue, 3> &values)
    {
      out << '[';
      for (std::size_t i = 0; i < values.size(); ++i)
      {
        if (i)
          out << ", ";
        const auto &value = values[i];
        out << "{\"outcome\": " << (int)value.outcome
            << ", \"model_probability\": " << json::number(value.modelProbability)
            << ", \"market_probability\": " << json::number(value.marketProbability)
            << ", \"edge\": " << json::number(value.edge)
            << ", \"decimal_odds\": " << json::number(value.decimalOdds)
            << ", \"expected_value\": " << json::number(value.expectedValue) << '}';
      }
      out << ']';
    }
  } // namespace

  double toDecimalOdds(double storedOdds, bool fractionalOdds)
  {
    return fractionalOdds ? storedOdds + 1.0 : storedOdds;
  }

  std::array<double, 3> marketProbabilities(const std::array<double, 3> &storedOdds,
                                            bool fractionalOdds)
  {
    std::array<double, 3> out{};
    std::array<double, 3> raw{};
    double total = 0.0;
    for (std::size_t i = 0; i < raw.size(); ++i)
    {
      const double decimal = toDecimalOdds(storedOdds[i], fractionalOdds);
      if (!(decimal > kMinOdds) || !std::isfinite(decimal))
        return out;
      raw[i] = 1.0 / decimal;
      total += raw[i];
    }
    if (!(total > 0.0))
      return out;
    for (std::size_t i = 0; i < raw.size(); ++i)
      out[i] = raw[i] / total;
    return out;
  }

  bool buildReport(const Model &model, const ReportOptions &options, LeagueReport &out)
  {
    if (!model.trained())
      throw std::runtime_error("buildReport: the model is not trained");

    out = LeagueReport{};
    out.league = options.league;
    out.temperature = model.temperature();

    // ------------------------------------------------------------------
    // Pending fixtures: model probabilities vs margin-removed market.
    // ------------------------------------------------------------------
    out.fixtures.reserve(options.fixtures.size());
    for (std::size_t i = 0; i < options.fixtures.size(); ++i)
    {
      const auto &features = options.fixtures[i];
      const auto prediction = model.predict(features);
      const auto prices = storedOdds(features);
      std::array<double, 3> decimal{};
      for (std::size_t k = 0; k < decimal.size(); ++k)
        decimal[k] = toDecimalOdds(prices[k], options.fractionalOdds);
      const auto marketProb = marketProbabilities(prices, options.fractionalOdds);
      if (!validProbabilities(marketProb))
        continue;

      FixtureReport row;
      row.index = i;
      row.home = teamName(options.teams, teamKey(features, kHomeTeam));
      row.away = teamName(options.teams, teamKey(features, kAwayTeam));
      row.modelProbability = {{prediction.probs[1], prediction.probs[2], prediction.probs[3]}};
      row.marketProbability = marketProb;
      row.decimalOdds = decimal;
      row.primary = prediction.result;
      row.marketFavourite = argmax(row.marketProbability);
      row.hedge = Predictor(model).predict(features).hedge;
      for (std::size_t k = 0; k < 3; ++k)
      {
        auto &value = row.outcomes[k];
        value.outcome = static_cast<uint8_t>(k + 1);
        value.modelProbability = row.modelProbability[k];
        value.marketProbability = row.marketProbability[k];
        value.edge = value.modelProbability - value.marketProbability;
        value.decimalOdds = decimal[k];
        value.expectedValue = value.modelProbability * decimal[k] - 1.0;
      }
      out.fixtures.push_back(row);
    }

    // ------------------------------------------------------------------
    // Value picks: positive EV across every outcome, one per fixture.
    // ------------------------------------------------------------------
    std::vector<ValuePick> picks;
    for (const auto &fixture : out.fixtures)
    {
      std::size_t best = 0;
      for (std::size_t k = 1; k < 3; ++k)
        if (fixture.outcomes[k].expectedValue > fixture.outcomes[best].expectedValue)
          best = k;
      const auto &value = fixture.outcomes[best];
      if (!(value.expectedValue > 0.0))
        continue;
      ValuePick pick;
      pick.fixtureIndex = fixture.index;
      pick.home = fixture.home;
      pick.away = fixture.away;
      pick.outcome = value.outcome;
      pick.probability = value.modelProbability;
      pick.decimalOdds = value.decimalOdds;
      pick.expectedValue = value.expectedValue;
      picks.push_back(pick);
    }
    std::sort(picks.begin(), picks.end(),
              [](const ValuePick &a, const ValuePick &b)
              {
                if (a.expectedValue != b.expectedValue)
                  return a.expectedValue > b.expectedValue;
                if (a.probability != b.probability)
                  return a.probability > b.probability;
                return a.fixtureIndex < b.fixtureIndex;
              });
    if (picks.size() > options.maxPicks)
      picks.resize(options.maxPicks);
    out.valuePicks = std::move(picks);

    // ------------------------------------------------------------------
    // Upsets: the model's top pick differs from the market favourite.
    // ------------------------------------------------------------------
    std::vector<UpsetFlag> upsets;
    for (const auto &fixture : out.fixtures)
    {
      if (fixture.primary == fixture.marketFavourite)
        continue;
      const std::size_t modelIndex = static_cast<std::size_t>(fixture.primary) - 1;
      const auto &modelValue = fixture.outcomes[modelIndex];
      const double gap = modelValue.modelProbability - modelValue.marketProbability;
      if (!(modelValue.modelProbability >= options.upsetMinProbability) ||
          !(gap >= options.upsetMinGap))
        continue;
      UpsetFlag flag;
      flag.fixtureIndex = fixture.index;
      flag.home = fixture.home;
      flag.away = fixture.away;
      flag.marketFavourite = fixture.marketFavourite;
      flag.modelPick = fixture.primary;
      flag.marketProbability = modelValue.marketProbability;
      flag.modelProbability = modelValue.modelProbability;
      flag.probabilityGap = gap;
      flag.decimalOdds = modelValue.decimalOdds;
      flag.expectedValue = modelValue.expectedValue;
      upsets.push_back(flag);
    }
    std::sort(upsets.begin(), upsets.end(),
              [](const UpsetFlag &a, const UpsetFlag &b)
              {
                if (a.modelProbability != b.modelProbability)
                  return a.modelProbability > b.modelProbability;
                if (a.probabilityGap != b.probabilityGap)
                  return a.probabilityGap > b.probabilityGap;
                return a.fixtureIndex < b.fixtureIndex;
              });
    if (upsets.size() > options.maxUpsets)
      upsets.resize(options.maxUpsets);
    out.upsets = std::move(upsets);

    // ------------------------------------------------------------------
    // Actual vs market: chronological fit / calibration / untouched test.
    // ------------------------------------------------------------------
    const auto parts = split(options.training, options.holdout);
    if (parts.test.empty() || !hasTwoClasses(parts.fit))
      return false;

    Model evaluationModel = model;
    evaluationModel.train(parts.fit);
    evaluationModel.calibrate(parts.calibration);

    PredictionMarketSummary summary;
    summary.samples = parts.test.size();
    std::map<int, TeamTally> tallies;
    double modelLogLoss = 0.0;
    double marketLogLoss = 0.0;
    for (const auto &sample : parts.test)
    {
      const auto prediction = evaluationModel.predict(sample.features);
      const auto prices = storedOdds(sample.features);
      const auto marketProb = marketProbabilities(prices, options.fractionalOdds);
      if (!validProbabilities(marketProb))
        continue;
      const uint8_t marketPick = argmax(marketProb);
      if (prediction.result == sample.result)
        ++summary.modelCorrect;
      if (marketPick == sample.result)
        ++summary.marketCorrect;
      if (sample.result == (uint8_t)Outcome::Draw)
      {
        ++summary.actualDraws;
        if (prediction.result == sample.result)
          ++summary.modelCorrectDraws;
        if (marketPick == sample.result)
          ++summary.marketCorrectDraws;
      }
      modelLogLoss -= std::log(std::max(prediction.probs[sample.result], 1e-12));
      marketLogLoss -= std::log(std::max(marketProb[sample.result - 1], 1e-12));
      for (uint8_t k = 1; k <= 3; ++k)
      {
        const double actual = sample.result == k ? 1.0 : 0.0;
        const double modelDiff = prediction.probs[k] - actual;
        const double marketDiff = marketProb[k - 1] - actual;
        summary.modelBrier += modelDiff * modelDiff;
        summary.marketBrier += marketDiff * marketDiff;
      }
      if (sample.result >= 1 && sample.result <= 3 && prediction.result >= 1 && prediction.result <= 3)
        ++summary.confusion[sample.result][prediction.result];
      tallyTeams(prediction, sample, tallies);
    }
    summary.modelLogLoss = modelLogLoss / (double)summary.samples;
    summary.marketLogLoss = marketLogLoss / (double)summary.samples;
    summary.modelBrier /= (double)summary.samples;
    summary.marketBrier /= (double)summary.samples;
    summary.modelAccuracy = (double)summary.modelCorrect / (double)summary.samples;
    summary.marketAccuracy = (double)summary.marketCorrect / (double)summary.samples;
    rankTeams(tallies, options.teams, summary.teamAccuracy);
    out.actualVsMarket = std::move(summary);
    return true;
  }

  std::string reportToCsv(const LeagueReport &report)
  {
    std::ostringstream out;
    out << "# report for " << report.league << ", temperature " << decimal(report.temperature) << "\n";
    out << "# actual vs market\n";
    out << "samples,model_correct,market_correct,model_accuracy,market_accuracy,model_log_loss,"
        << "market_log_loss,model_brier,market_brier,model_draw_recall,market_draw_recall\n";
    const auto &summary = report.actualVsMarket;
    out << summary.samples << ',' << summary.modelCorrect << ',' << summary.marketCorrect << ','
        << decimal(summary.modelAccuracy) << ',' << decimal(summary.marketAccuracy) << ','
        << decimal(summary.modelLogLoss) << ',' << decimal(summary.marketLogLoss) << ','
        << decimal(summary.modelBrier) << ',' << decimal(summary.marketBrier) << ','
        << decimal(summary.modelDrawRecall()) << ',' << decimal(summary.marketDrawRecall()) << "\n\n";

    out << "# model confusion, rows actual 1/2/3, columns predicted 1/2/3\n";
    out << "actual,predicted_1,predicted_2,predicted_3\n";
    for (uint8_t actual = 1; actual <= 3; ++actual)
    {
      out << (int)actual;
      for (uint8_t predicted = 1; predicted <= 3; ++predicted)
        out << ',' << summary.confusion[actual][predicted];
      out << '\n';
    }
    out << '\n';

    out << "# prediction value\n";
    out << "fixture,home,away,model_pick,market_favourite,model_home,model_draw,model_away,"
        << "market_home,market_draw,market_away,edge_home,edge_draw,edge_away,ev_home,ev_draw,ev_away\n";
    for (const auto &fixture : report.fixtures)
    {
      out << fixture.index << ',' << csvField(fixture.home) << ',' << csvField(fixture.away) << ','
          << (int)fixture.primary << ',' << (int)fixture.marketFavourite;
      for (const auto &value : fixture.modelProbability)
        out << ',' << decimal(value);
      for (const auto &value : fixture.marketProbability)
        out << ',' << decimal(value);
      for (const auto &value : fixture.outcomes)
        out << ',' << decimal(value.edge);
      for (const auto &value : fixture.outcomes)
        out << ',' << decimal(value.expectedValue);
      out << '\n';
    }
    out << '\n';

    out << "# value picks, descending by expected value\n";
    out << "rank,fixture,home,away,outcome,probability,decimal_odds,expected_value\n";
    for (std::size_t i = 0; i < report.valuePicks.size(); ++i)
    {
      const auto &pick = report.valuePicks[i];
      out << (i + 1) << ',' << pick.fixtureIndex << ',' << csvField(pick.home) << ','
          << csvField(pick.away) << ',' << (int)pick.outcome << ',' << decimal(pick.probability)
          << ',' << decimal(pick.decimalOdds) << ',' << decimal(pick.expectedValue) << '\n';
    }
    out << '\n';

    out << "# upset watchlist, model vs market favourite\n";
    out << "rank,fixture,home,away,market_favourite,model_pick,market_probability,model_probability,"
        << "probability_gap,decimal_odds,expected_value\n";
    for (std::size_t i = 0; i < report.upsets.size(); ++i)
    {
      const auto &upset = report.upsets[i];
      out << (i + 1) << ',' << upset.fixtureIndex << ',' << csvField(upset.home) << ','
          << csvField(upset.away) << ',' << (int)upset.marketFavourite << ','
          << (int)upset.modelPick << ',' << decimal(upset.marketProbability) << ','
          << decimal(upset.modelProbability) << ',' << decimal(upset.probabilityGap) << ','
          << decimal(upset.decimalOdds) << ',' << decimal(upset.expectedValue) << '\n';
    }
    out << '\n';

    out << "# team prediction accuracy, descending (both teams credited per evaluated match)\n";
    out << "rank,team_id,team,matches,correct,accuracy\n";
    for (const auto &row : summary.teamAccuracy)
    {
      out << row.rank << ',' << row.teamId << ',' << csvField(row.team) << ',' << row.matches << ','
          << row.correct << ',' << decimal(row.accuracy) << '\n';
    }
    return out.str();
  }

  std::string reportToJson(const LeagueReport &report)
  {
    const auto &summary = report.actualVsMarket;
    std::ostringstream out;
    out << "{\n";
    out << "  \"league\": " << json::str(report.league) << ",\n";
    out << "  \"temperature\": " << json::number(report.temperature) << ",\n";
    out << "  \"actual_vs_market\": {\n";
    out << "    \"samples\": " << summary.samples << ",\n";
    out << "    \"model_correct\": " << summary.modelCorrect << ",\n";
    out << "    \"market_correct\": " << summary.marketCorrect << ",\n";
    out << "    \"model_accuracy\": " << json::number(summary.modelAccuracy) << ",\n";
    out << "    \"market_accuracy\": " << json::number(summary.marketAccuracy) << ",\n";
    out << "    \"model_log_loss\": " << json::number(summary.modelLogLoss) << ",\n";
    out << "    \"model_brier\": " << json::number(summary.modelBrier) << ",\n";
    out << "    \"market_log_loss\": " << json::number(summary.marketLogLoss) << ",\n";
    out << "    \"market_brier\": " << json::number(summary.marketBrier) << ",\n";
    out << "    \"model_draw_recall\": " << json::number(summary.modelDrawRecall()) << ",\n";
    out << "    \"market_draw_recall\": " << json::number(summary.marketDrawRecall()) << ",\n";
    out << "    \"confusion\": [\n";
    for (uint8_t actual = 1; actual <= 3; ++actual)
    {
      out << "      [";
      for (uint8_t predicted = 1; predicted <= 3; ++predicted)
      {
        if (predicted > 1)
          out << ", ";
        out << summary.confusion[actual][predicted];
      }
      out << ']' << (actual == 3 ? "\n" : ",\n");
    }
    out << "    ]\n  },\n";

    out << "  \"fixtures\": [\n";
    for (std::size_t i = 0; i < report.fixtures.size(); ++i)
    {
      const auto &fixture = report.fixtures[i];
      out << "    {\"index\": " << fixture.index
          << ", \"home\": " << json::str(fixture.home)
          << ", \"away\": " << json::str(fixture.away)
          << ", \"model_pick\": " << (int)fixture.primary
          << ", \"market_favourite\": " << (int)fixture.marketFavourite
          << ", \"model_probabilities\": ";
      appendArray(out, fixture.modelProbability);
      out << ", \"market_probabilities\": ";
      appendArray(out, fixture.marketProbability);
      out << ", \"decimal_odds\": ";
      appendArray(out, fixture.decimalOdds);
      out << ", \"outcomes\": ";
      appendOutcomeArray(out, fixture.outcomes);
      out << "}" << (i + 1 < report.fixtures.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    out << "  \"value_picks\": [\n";
    for (std::size_t i = 0; i < report.valuePicks.size(); ++i)
    {
      const auto &pick = report.valuePicks[i];
      out << "    {\"rank\": " << (i + 1)
          << ", \"fixture\": " << pick.fixtureIndex
          << ", \"home\": " << json::str(pick.home)
          << ", \"away\": " << json::str(pick.away)
          << ", \"outcome\": " << (int)pick.outcome
          << ", \"probability\": " << json::number(pick.probability)
          << ", \"decimal_odds\": " << json::number(pick.decimalOdds)
          << ", \"expected_value\": " << json::number(pick.expectedValue) << '}'
          << (i + 1 < report.valuePicks.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    out << "  \"upsets\": [\n";
    for (std::size_t i = 0; i < report.upsets.size(); ++i)
    {
      const auto &upset = report.upsets[i];
      out << "    {\"rank\": " << (i + 1)
          << ", \"fixture\": " << upset.fixtureIndex
          << ", \"home\": " << json::str(upset.home)
          << ", \"away\": " << json::str(upset.away)
          << ", \"market_favourite\": " << (int)upset.marketFavourite
          << ", \"model_pick\": " << (int)upset.modelPick
          << ", \"market_probability\": " << json::number(upset.marketProbability)
          << ", \"model_probability\": " << json::number(upset.modelProbability)
          << ", \"probability_gap\": " << json::number(upset.probabilityGap)
          << ", \"decimal_odds\": " << json::number(upset.decimalOdds)
          << ", \"expected_value\": " << json::number(upset.expectedValue) << '}'
          << (i + 1 < report.upsets.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    out << "  \"team_accuracy\": [\n";
    for (std::size_t i = 0; i < summary.teamAccuracy.size(); ++i)
    {
      const auto &row = summary.teamAccuracy[i];
      out << "    {\"rank\": " << row.rank
          << ", \"team_id\": " << row.teamId
          << ", \"team\": " << json::str(row.team)
          << ", \"matches\": " << row.matches
          << ", \"correct\": " << row.correct
          << ", \"accuracy\": " << json::number(row.accuracy) << '}'
          << (i + 1 < summary.teamAccuracy.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    return out.str();
  }
} // namespace octopus
