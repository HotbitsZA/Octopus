#include "octopus/Types.h"

#include <cctype>
#include <cstring>

namespace octopus
{
  namespace
  {
    const char *const kLeagueNames[] = {
        "LaLiga", "SeriaA", "EPL", "Bundesliga", "Ligue1",
        "Jupiler", "Eredivisie", "Primeira"};

    static_assert(sizeof(kLeagueNames) / sizeof(kLeagueNames[0]) == (size_t)League::Count,
                  "league name table out of sync with League enum");

    /// Alphanumeric-only, lower-cased key so that "LaLiga", "La Liga", "laliga"
    /// and "Ligue 1" all compare equal.
    std::string leagueKey(const std::string &s)
    {
      std::string out;
      out.reserve(s.size());
      for (char c : s)
      {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc))
          out.push_back((char)std::tolower(uc));
      }
      return out;
    }

    /// Extra accepted spellings, keyed the same way as leagueKey. The name table
    /// keeps the original project's spelling ("SeriaA"), but people also write
    /// the correct "Serie A".
    struct LeagueAlias
    {
      const char *key;
      League league;
    };

    const LeagueAlias kLeagueAliases[] = {
        {"seriea", League::SeriaA},
    };
  } // namespace

  const char *leagueName(League league)
  {
    const auto idx = (size_t)league;
    if (idx >= (size_t)League::Count)
      return "Unknown";
    return kLeagueNames[idx];
  }

  bool leagueFromName(const std::string &name, League &out)
  {
    const std::string key = leagueKey(name);
    for (size_t i = 0; i < (size_t)League::Count; ++i)
    {
      if (key == leagueKey(kLeagueNames[i]))
      {
        out = (League)i;
        return true;
      }
    }
    for (const auto &alias : kLeagueAliases)
    {
      if (key == alias.key)
      {
        out = alias.league;
        return true;
      }
    }
    return false;
  }

  std::vector<League> allLeagues()
  {
    std::vector<League> result;
    result.reserve((size_t)League::Count);
    for (size_t i = 0; i < (size_t)League::Count; ++i)
      result.push_back((League)i);
    return result;
  }
} // namespace octopus
