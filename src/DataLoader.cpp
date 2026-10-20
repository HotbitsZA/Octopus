#include "octopus/DataLoader.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include "octopus/StringUtil.h"

namespace octopus
{
  namespace
  {
    // Resolve a token that should be a team id. Numeric ids are used verbatim;
    // non-numeric tokens are resolved through the optional TeamMap.
    bool resolveTeam(const std::string &token, const TeamMap *teamMap, double &out, std::string &error)
    {
      double numeric = 0.0;
      if (strutil::parseNumber(token, numeric))
      {
        out = numeric;
        return true;
      }
      if (teamMap != nullptr)
      {
        int id = -1;
        if (teamMap->tryId(token, id))
        {
          out = (double)id;
          return true;
        }
        error = "unknown team name '" + token + "' (not present in the team map)";
        return false;
      }
      error = "team token '" + token + "' is not numeric and no team map was supplied";
      return false;
    }

    bool readNumeric(const std::string &token, double &out, std::string &error)
    {
      if (!strutil::parseNumber(token, out))
      {
        error = "expected a number but found '" + token + "'";
        return false;
      }
      return true;
    }

    bool looksLikeHeader(const std::vector<std::string> &tokens, const TeamMap *teamMap)
    {
      if (tokens.empty())
        return false;
      const std::string &first = tokens[0];
      double dummy = 0.0;
      // A numeric first token is real data, never a header.
      if (strutil::parseNumber(first, dummy))
        return false;
      // A name that the team map knows is real data too.
      if (teamMap != nullptr && teamMap->has(first))
        return false;
      // Anything else (e.g. "home_team") is treated as a header row.
      return true;
    }
  } // namespace

  bool parseFixture(const std::string &record, FeatureVector &out, const TeamMap *teamMap, std::string &error)
  {
    auto tokens = strutil::tokenize(record);
    if (tokens.size() != kFeatureCount)
    {
      std::ostringstream oss;
      oss << "expected " << kFeatureCount << " fields but found " << tokens.size();
      error = oss.str();
      return false;
    }

    for (std::size_t i = 0; i < kFeatureCount; ++i)
    {
      if (i == kHomeTeam || i == kAwayTeam)
      {
        if (!resolveTeam(tokens[i], teamMap, out[i], error))
          return false;
      }
      else
      {
        if (!readNumeric(tokens[i], out[i], error))
          return false;
      }
    }
    return true;
  }

  std::vector<FeatureVector> loadFixtures(const std::string &path, const TeamMap *teamMap)
  {
    std::ifstream in(path);
    if (!in)
      throw std::runtime_error("loadFixtures: cannot open '" + path + "'");

    std::vector<FeatureVector> fixtures;
    std::string line;
    std::size_t lineNo = 0;
    bool firstContent = true;

    while (std::getline(in, line))
    {
      ++lineNo;
      std::string trimmed = strutil::trim(line);
      if (trimmed.empty() || trimmed[0] == '#')
        continue;

      auto tokens = strutil::tokenize(trimmed);
      if (firstContent)
      {
        firstContent = false;
        if (looksLikeHeader(tokens, teamMap))
          continue; // header row
      }

      FeatureVector fv{};
      std::string error;
      if (!parseFixture(trimmed, fv, teamMap, error))
        throw std::runtime_error("loadFixtures: " + path + ":" + std::to_string(lineNo) + ": " + error);
      fixtures.push_back(fv);
    }
    return fixtures;
  }

  std::vector<Sample> loadSamples(const std::string &path, const TeamMap *teamMap)
  {
    std::ifstream in(path);
    if (!in)
      throw std::runtime_error("loadSamples: cannot open '" + path + "'");

    std::vector<Sample> samples;
    std::string line;
    std::size_t lineNo = 0;
    bool firstContent = true;

    while (std::getline(in, line))
    {
      ++lineNo;
      std::string trimmed = strutil::trim(line);
      if (trimmed.empty() || trimmed[0] == '#')
        continue;

      auto tokens = strutil::tokenize(trimmed);
      if (firstContent)
      {
        firstContent = false;
        if (looksLikeHeader(tokens, teamMap))
          continue;
      }

      if (tokens.size() != kFeatureCount + 1)
      {
        throw std::runtime_error("loadSamples: " + path + ":" + std::to_string(lineNo) +
                                 ": expected " + std::to_string(kFeatureCount + 1) +
                                 " fields (7 features + result) but found " +
                                 std::to_string(tokens.size()));
      }

      Sample sample;
      std::string error;
      // Re-serialise the first 7 tokens so parseFixture can validate them.
      std::string features = tokens[0];
      for (std::size_t i = 1; i < kFeatureCount; ++i)
        features += "," + tokens[i];
      if (!parseFixture(features, sample.features, teamMap, error))
        throw std::runtime_error("loadSamples: " + path + ":" + std::to_string(lineNo) + ": " + error);

      double result = 0.0;
      if (!readNumeric(tokens[kFeatureCount], result, error))
        throw std::runtime_error("loadSamples: " + path + ":" + std::to_string(lineNo) + ": result " + error);
      uint8_t outcome = (uint8_t)result;
      if (!isOutcome(outcome))
        throw std::runtime_error("loadSamples: " + path + ":" + std::to_string(lineNo) +
                                 ": result must be 1, 2 or 3 but found " + tokens[kFeatureCount]);
      sample.result = outcome;
      samples.push_back(sample);
    }
    return samples;
  }
} // namespace octopus
