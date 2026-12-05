#pragma once

/**
  Octopus - cross-platform football match prediction.

  Core shared types.

  A fixture is represented by exactly seven numeric features, in this order:

      [ home team id,
        home league position,
        home odds,
        draw odds,
        away odds,
        away position,
        away team id ]

  A training sample is that vector plus the actual outcome (1 = home, 2 = draw,
  3 = away).

  The team ids are part of the record so that a fixture can be identified (and
  displayed). They key outcome-derived Elo ratings but are never model inputs.
  A team id is a label, not a quantity:
  feeding it to the SVM would imply that team 7 is "more" than team 6 and is
  "twice" team 3. The model learns from positions, odds, and a pre-match Elo
  difference (see kModelFeatureCount / toModelFeatures).
*/

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace octopus
{
  /// Number of features per fixture record. Kept explicit because the data
  /// loader and the HTTP layer all have to agree on it. This is the on-disk /
  /// on-the-wire size and includes the team ids.
  constexpr std::size_t kFeatureCount = 7;

  /// Number of original numeric model inputs (positions and odds).
  constexpr std::size_t kBaseModelFeatureCount = 5;
  /// Five original inputs plus pre-match Elo and recent-form differences.
  constexpr std::size_t kModelFeatureCount = 7;

  /// Named indices into the feature vector. Use these instead of magic numbers.
  enum FeatureIndex : std::size_t
  {
    kHomeTeam = 0,
    kHomePosition = 1,
    kHomeOdds = 2,
    kDrawOdds = 3,
    kAwayOdds = 4,
    kAwayPosition = 5,
    kAwayTeam = 6
  };

  /// Index of each model feature within the fixture record, in model input
  /// order. Team ids are deliberately absent.
  inline constexpr std::array<std::size_t, kBaseModelFeatureCount> kModelFeatureIndices = {
      kHomePosition, kHomeOdds, kDrawOdds, kAwayOdds, kAwayPosition};

  /// Outcome codes. These deliberately match the original Octopus convention
  /// (1/2/3 rather than 0/1/2) and double as the model's class labels.
  enum class Outcome : uint8_t
  {
    Home = 1,
    Draw = 2,
    Away = 3
  };

  /// A single fixture's feature vector (the full record, team ids included).
  using FeatureVector = std::array<double, kFeatureCount>;

  /// The original position and odds inputs (Elo is calculated from history).
  using ModelFeatureVector = std::array<double, kBaseModelFeatureCount>;

  /// Extract the original position and odds inputs from a fixture record.
  inline ModelFeatureVector toModelFeatures(const FeatureVector &features)
  {
    ModelFeatureVector out{};
    for (std::size_t i = 0; i < kBaseModelFeatureCount; ++i)
      out[i] = features[kModelFeatureIndices[i]];
    return out;
  }

  /// A labelled training sample (features + actual result).
  struct Sample
  {
    FeatureVector features{};
    uint8_t result = 0; ///< 1, 2 or 3
  };

  /// True when the value is a valid outcome code.
  inline bool isOutcome(uint8_t v)
  {
    return v == (uint8_t)Outcome::Home || v == (uint8_t)Outcome::Draw || v == (uint8_t)Outcome::Away;
  }

  /// The leagues the tool knows about. Extend this (and the name tables) to add
  /// more competitions - the rest of the pipeline is league agnostic.
  enum class League : uint8_t
  {
    LaLiga = 0,
    SeriaA,
    EPL,
    Bundesliga,
    Ligue1,
    Jupiler,
    Eredivisie,
    Primeira,
    Count
  };

  /// Canonical (file/JSON friendly) name of a league, e.g. "LaLiga".
  const char *leagueName(League league);

  /// Parse a league from its name. Forgiving about case and separators, so
  /// "LaLiga", "La Liga" and "laliga" all resolve. Returns false if unknown.
  bool leagueFromName(const std::string &name, League &out);

  /// All leagues in enum order (excludes the sentinel).
  std::vector<League> allLeagues();
} // namespace octopus
