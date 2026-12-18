#pragma once

/**
  Octopus - derived reports and upset detection.

  A report combines what the model predicts for pending fixtures with what the
  market odds imply and how both compared with known results in a strictly
  chronological evaluation block. It also ranks teams by how often the model
  called their matches correctly (home win, draw or away win).
*/

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "octopus/Model.h"
#include "octopus/Predictor.h"
#include "octopus/TeamMap.h"
#include "octopus/Types.h"

namespace octopus
{
  struct ReportOptions
  {
    std::string league = "Octopus";
    std::vector<octopus::Sample> training;      ///< chronological training rows
    std::vector<octopus::FeatureVector> fixtures; ///< pending fixtures
    const octopus::TeamMap *teams = nullptr;
    bool fractionalOdds = false;
    std::size_t maxPicks = 3;
    std::size_t maxUpsets = 10;
    double upsetMinProbability = 0.30;
    double upsetMinGap = 0.10;
    double holdout = 0.2; ///< newest fraction used for actual-vs-market
  };

  struct OutcomeValue
  {
    uint8_t outcome = 0;       ///< 1, 2 or 3
    double modelProbability = 0.0;
    double marketProbability = 0.0;
    double edge = 0.0;         ///< model - market
    double decimalOdds = 0.0;
    double expectedValue = 0.0; ///< p * decimal odds - 1
  };

  struct FixtureReport
  {
    std::size_t index = 0;
    std::string home;
    std::string away;
    std::array<double, 3> modelProbability{};  ///< indexed 0..2 for 1/2/3
    std::array<double, 3> marketProbability{}; ///< margin-removed market probs
    std::array<double, 3> decimalOdds{};
    uint8_t primary = 0;
    uint8_t marketFavourite = 0;
    std::string hedge;
    std::array<OutcomeValue, 3> outcomes{};
  };

  struct ValuePick
  {
    std::size_t fixtureIndex = 0;
    std::string home;
    std::string away;
    uint8_t outcome = 0;
    double probability = 0.0;
    double decimalOdds = 0.0;
    double expectedValue = 0.0;
  };

  struct UpsetFlag
  {
    std::size_t fixtureIndex = 0;
    std::string home;
    std::string away;
    uint8_t marketFavourite = 0;
    uint8_t modelPick = 0;
    double marketProbability = 0.0;
    double modelProbability = 0.0;
    double probabilityGap = 0.0;
    double decimalOdds = 0.0;
    double expectedValue = 0.0;
  };

  struct TeamAccuracyRow
  {
    std::size_t rank = 0;
    int teamId = 0;
    std::string team;
    std::size_t matches = 0;
    std::size_t correct = 0;
    double accuracy = 0.0;
  };

  struct PredictionMarketSummary
  {
    std::size_t samples = 0;
    std::size_t modelCorrect = 0;
    std::size_t marketCorrect = 0;
    double modelAccuracy = 0.0;
    double marketAccuracy = 0.0;
    double modelLogLoss = 0.0;
    double marketLogLoss = 0.0;
    double modelBrier = 0.0;
    double marketBrier = 0.0;
    std::size_t actualDraws = 0;
    std::size_t modelCorrectDraws = 0;
    std::size_t marketCorrectDraws = 0;
    std::array<std::array<std::size_t, 4>, 4> confusion{}; ///< actual/predicted, 1..3

    double modelDrawRecall() const
    {
      return actualDraws ? (double)modelCorrectDraws / (double)actualDraws : 0.0;
    }
    double marketDrawRecall() const
    {
      return actualDraws ? (double)marketCorrectDraws / (double)actualDraws : 0.0;
    }
    std::vector<TeamAccuracyRow> teamAccuracy;
  };

  struct LeagueReport
  {
    std::string league;
    std::vector<FixtureReport> fixtures;
    std::vector<ValuePick> valuePicks;
    std::vector<UpsetFlag> upsets;
    PredictionMarketSummary actualVsMarket;
    double temperature = 1.0;
  };

  /// Remove the bookmaker margin from the three stored prices.
  /// `storedOdds` is indexed 0..2 for home/draw/away.
  std::array<double, 3> marketProbabilities(const std::array<double, 3> &storedOdds,
                                            bool fractionalOdds);

  /// Convert a stored price to decimal odds.
  double toDecimalOdds(double storedOdds, bool fractionalOdds);

  /// Build a report. The model should already be loaded/trained with its
  /// deployment temperature. Returns false when the chronological evaluation
  /// block was too small; prediction value is still available in that case.
  bool buildReport(const Model &model, const ReportOptions &options, LeagueReport &out);

  /// Serialisers. Both are deterministic apart from the report's own inputs.
  std::string reportToCsv(const LeagueReport &report);
  std::string reportToJson(const LeagueReport &report);
} // namespace octopus
