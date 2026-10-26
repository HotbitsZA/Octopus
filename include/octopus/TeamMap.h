#pragma once

/**
  Octopus - team name <-> id mapping.

  The canonical data record uses numeric team ids (per the agreed feature
  format) so a fixture can be identified. Those ids are *not* fed to the model:
  the SVM learns from the positions and odds only. Human-readable data files may
  instead use team names; a TeamMap resolves those names to ids at load time.

  File format (one mapping per line, comma/semicolon/whitespace separated):

      # comment
      Barcelona,1
      Real Madrid,2

  The numeric token may appear before or after the name; if it parses as an
  integer it is treated as the id and the other token as the name. This keeps
  the loader forgiving of either column order.

  Lookups are forgiving about spelling: the exact name is tried first, then a
  normalised form (case-insensitive, any run of non-alphanumerics treated as a
  single underscore). So a map entry "REAL_MADRID" also matches "Real Madrid",
  "real madrid" and "Real-Madrid".
*/

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace octopus
{
  class TeamMap
  {
  public:
    TeamMap() = default;

    /// Parse a mapping file. Throws std::runtime_error on malformed input.
    static TeamMap load(const std::string &path);

    /// True when a name is known.
    bool has(const std::string &name) const;

    /// Resolve a name to an id. Returns false when unknown.
    bool tryId(const std::string &name, int &out) const;

    /// Reverse lookup. Returns false when unknown.
    bool tryName(int id, std::string &out) const;

    /// Convenience: id or -1.
    int id(const std::string &name) const;

    /// Number of mapped teams.
    std::size_t size() const { return m_nameToId.size(); }

  private:
    std::unordered_map<std::string, int> m_nameToId;
    std::unordered_map<std::string, int> m_normalizedToId;
    std::unordered_map<int, std::string> m_idToName;
  };
} // namespace octopus
