#pragma once

/**
  Octopus - training/fixture data loading.

  Accepted file format: plain text, one record per line.

    * Blank lines and lines starting with '#' are ignored.
    * Fields may be separated by commas, semicolons, tabs or runs of spaces.
    * The first non-comment line may be a header row (non-numeric); it is
      detected and skipped automatically when no TeamMap is supplied.

  Fixtures  : exactly 7 fields
              homeTeam, homePos, homeOdds, drawOdds, awayOdds, awayPos, awayTeam

  Samples   : the 7-field fixture record + the actual result (1/2/3) as the
              8th field:
              homeTeam, ..., awayTeam, result

  Team fields may be numeric ids (canonical) or names, provided a TeamMap is
  given. All other fields must be numeric.
*/

#include <string>
#include <vector>

#include "octopus/TeamMap.h"
#include "octopus/Types.h"

namespace octopus
{
  /// Read labelled training samples. Throws std::runtime_error on parse errors.
  std::vector<Sample> loadSamples(const std::string &path, const TeamMap *teamMap = nullptr);

  /// Read unlabelled fixtures for prediction.
  std::vector<FeatureVector> loadFixtures(const std::string &path, const TeamMap *teamMap = nullptr);

  /// Parse a single fixture record string (used by the HTTP layer / tests).
  /// Returns false and fills `error` on failure.
  bool parseFixture(const std::string &record, FeatureVector &out, const TeamMap *teamMap, std::string &error);
} // namespace octopus
