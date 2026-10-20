#pragma once

/**
  Octopus - small string helpers shared by the loaders.
*/

#include <string>
#include <vector>

namespace octopus::strutil
{
  /// Trim leading/trailing ASCII whitespace.
  std::string trim(const std::string &s);

  /// Split a record into fields. The delimiter is chosen from the line itself:
  /// the first of comma, semicolon or tab that appears, otherwise runs of
  /// whitespace. Choosing a single delimiter this way means fields may contain
  /// spaces (e.g. "Real Madrid"). Empty tokens are dropped and surrounding
  /// quotes are stripped.
  std::vector<std::string> tokenize(const std::string &line);

  /// Canonical key for forgiving name matching: upper-cased, with any run of
  /// non-alphanumeric characters collapsed to a single underscore and leading /
  /// trailing underscores removed. So "Real Madrid", "real madrid", "REAL_MADRID"
  /// and "Real-Madrid" all become "REAL_MADRID".
  std::string normalizeKey(const std::string &s);

  /// Strict full-token number parse. Returns false if the whole token is not a
  /// valid number (so "1x" or "" fail).
  bool parseNumber(const std::string &token, double &out);

  /// True when the whole token represents a non-negative integer.
  bool isInteger(const std::string &token);

  /// Case-insensitive lowercase copy.
  std::string toLower(const std::string &s);
} // namespace octopus::strutil
