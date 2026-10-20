#include "octopus/FixtureIO.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "octopus/DataLoader.h"
#include "octopus/StringUtil.h"

namespace octopus
{
  namespace
  {
    /// Render a number the way the data files do: integers without a decimal
    /// point, everything else with up to six significant digits and no trailing
    /// zeros.
    std::string formatNumber(double v)
    {
      if (std::isfinite(v) && std::floor(v) == v && std::fabs(v) < 1e15)
      {
        std::ostringstream ss;
        ss << (long long)v;
        return ss.str();
      }
      std::ostringstream ss;
      ss << std::setprecision(6) << std::defaultfloat << v;
      return ss.str();
    }

    std::string joinCsv(const double *values, std::size_t count)
    {
      std::string out;
      for (std::size_t i = 0; i < count; ++i)
      {
        if (i > 0)
          out += ",";
        out += formatNumber(values[i]);
      }
      return out;
    }

    /// True for lines that are C++ scaffolding rather than data (declarations,
    /// closing braces, ...). Used only to decide whether an unparseable line is
    /// skipped or reported as an error.
    bool looksLikeScaffolding(const std::string &raw)
    {
      static const char *const kFragments[] = {"{", "}", "<", ">", ";", "=", "//"};
      for (const char *frag : kFragments)
      {
        if (raw.find(frag) != std::string::npos)
          return true;
      }
      return false;
    }
  } // namespace

  std::vector<Sample> parseFixtureList(const std::string &text, const TeamMap *teamMap)
  {
    std::vector<Sample> samples;
    std::istringstream stream(text);
    std::string raw;
    std::size_t lineNo = 0;

    while (std::getline(stream, raw))
    {
      ++lineNo;
      std::string line = strutil::trim(raw);
      if (line.empty() || line[0] == '#')
        continue;

      // Drop a trailing // comment.
      auto comment = line.find("//");
      if (comment != std::string::npos)
        line = strutil::trim(line.substr(0, comment));
      if (line.empty())
        continue;

      // Strip the C++ initialiser braces and any trailing comma/semicolon.
      std::string cleaned;
      cleaned.reserve(line.size());
      for (char c : line)
      {
        if (c == '{' || c == '}')
          continue;
        cleaned += c;
      }
      cleaned = strutil::trim(cleaned);
      while (!cleaned.empty() &&
             (cleaned.back() == ',' || cleaned.back() == ';' || cleaned.back() == ' '))
        cleaned.pop_back();
      if (cleaned.empty())
        continue;

      auto tokens = strutil::tokenize(cleaned);
      if (tokens.size() != kFeatureCount && tokens.size() != kFeatureCount + 1)
      {
        if (looksLikeScaffolding(raw))
          continue;
        std::ostringstream oss;
        oss << "line " << lineNo << ": expected " << kFeatureCount << " fields (or "
            << (kFeatureCount + 1) << " with a result) but found " << tokens.size();
        throw std::runtime_error(oss.str());
      }

      // Re-serialise the first seven tokens so parseFixture can validate them.
      std::string features = tokens[0];
      for (std::size_t i = 1; i < kFeatureCount; ++i)
        features += "," + tokens[i];

      Sample sample;
      std::string error;
      if (!parseFixture(features, sample.features, teamMap, error))
      {
        std::ostringstream oss;
        oss << "line " << lineNo << ": " << error;
        throw std::runtime_error(oss.str());
      }

      if (tokens.size() == kFeatureCount + 1)
      {
        double result = 0.0;
        if (!strutil::parseNumber(tokens[kFeatureCount], result))
        {
          std::ostringstream oss;
          oss << "line " << lineNo << ": result '" << tokens[kFeatureCount] << "' is not a number";
          throw std::runtime_error(oss.str());
        }
        const uint8_t outcome = (uint8_t)result;
        if (!isOutcome(outcome))
        {
          std::ostringstream oss;
          oss << "line " << lineNo << ": result must be 1, 2 or 3 but found " << tokens[kFeatureCount];
          throw std::runtime_error(oss.str());
        }
        sample.result = outcome;
      }

      samples.push_back(sample);
    }

    return samples;
  }

  std::string formatFixture(const FeatureVector &features)
  {
    return joinCsv(features.data(), features.size());
  }

  std::string formatSample(const Sample &sample)
  {
    std::string out = joinCsv(sample.features.data(), sample.features.size());
    out += ",";
    out += std::to_string((int)sample.result);
    return out;
  }

  void appendLine(const std::string &path, const std::string &line)
  {
    bool needsSeparator = false;
    {
      std::ifstream in(path, std::ios::binary);
      if (in)
      {
        in.seekg(0, std::ios::end);
        const std::streamoff size = in.tellg();
        if (size > 0)
        {
          in.seekg(size - 1);
          char last = '\0';
          in.get(last);
          needsSeparator = last != '\n';
        }
      }
    }

    std::ofstream out(path, std::ios::app | std::ios::binary);
    if (!out)
      throw std::runtime_error("appendLine: cannot write to '" + path + "'");
    if (needsSeparator)
      out << "\n";
    out << line << "\n";
  }
} // namespace octopus
