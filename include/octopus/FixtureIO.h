#pragma once

/**
  Octopus - forgiving fixture text parsing and CSV writing.

  New fixtures are usually authored with team *names* rather than numeric ids,
  often by pasting an initialiser block straight out of the old C++ source:

      const std::vector<std::vector<double>> LaLigaNewFix {
          {LEVANTE,14,0.83,2.80,3.20,12,CADIZ},

          {CELTA_VIGO,8,2.25,2.75,1.10,6,REAL_BETIS},
          {EIBAR,20,4.75,3.75,0.50,3,BARCELONA},
      };

  `parseFixtureList` accepts that verbatim: blank lines, '#' / '//' comments and
  the surrounding braces / trailing commas are ignored. A record may have

    * 7 fields -> an unlabelled fixture (result 0), or
    * 8 fields -> 7 features plus the result (1 home, 2 draw, 3 away).

  Team fields may be names (resolved through a TeamMap) or numeric ids.
*/

#include <string>
#include <vector>

#include "octopus/TeamMap.h"
#include "octopus/Types.h"

namespace octopus
{
  /// Parse forgiving fixture text into samples, in input order. Unlabelled
  /// records have `result == 0`. Throws std::runtime_error on a malformed data
  /// line (structural C++ scaffolding is skipped rather than reported).
  std::vector<Sample> parseFixtureList(const std::string &text, const TeamMap *teamMap);

  /// Format one fixture as a 7-field comma separated line.
  std::string formatFixture(const FeatureVector &features);

  /// Format a labelled sample as an 8-field comma separated line.
  std::string formatSample(const Sample &sample);

  /// Append `line` to `path` (a trailing newline is always written), creating
  /// the file when missing and adding a separator newline when the existing
  /// file does not end with one. Throws std::runtime_error on I/O failure.
  void appendLine(const std::string &path, const std::string &line);
} // namespace octopus
