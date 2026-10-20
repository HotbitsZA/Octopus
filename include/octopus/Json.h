#pragma once

/**
  Octopus - minimal JSON output helpers.

  Only what the CLI needs to emit well-formed JSON: string escaping and number
  formatting. Kept dependency-free on purpose; the HTTP layer (phase 2) uses a
  real parser for input, but output like this does not need one.
*/

#include <sstream>
#include <string>

namespace octopus::json
{
  /// Escape a string for inclusion between double quotes.
  std::string escape(const std::string &s);

  /// Format a double without trailing noise (still valid JSON).
  std::string number(double v);

  /// Convenience: build a JSON string literal (including the quotes).
  inline std::string str(const std::string &s) { return "\"" + escape(s) + "\""; }
} // namespace octopus::json
