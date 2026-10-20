#include "octopus/StringUtil.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>

namespace octopus::strutil
{
  namespace
  {
    bool isSpace(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }
  } // namespace

  std::string trim(const std::string &s)
  {
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && isSpace(s[b]))
      ++b;
    while (e > b && isSpace(s[e - 1]))
      --e;
    return s.substr(b, e - b);
  }

  std::vector<std::string> tokenize(const std::string &line)
  {
    // Pick a single delimiter for the whole record. A comma/semicolon/tab takes
    // precedence so that fields are allowed to contain spaces; only when none
    // of those appear do we treat runs of whitespace as the delimiter.
    char delim = '\0';
    if (line.find(',') != std::string::npos)
      delim = ',';
    else if (line.find(';') != std::string::npos)
      delim = ';';
    else if (line.find('\t') != std::string::npos)
      delim = '\t';

    std::vector<std::string> tokens;
    std::string current;
    auto flush = [&]()
    {
      std::string t = trim(current);
      current.clear();
      if (t.empty())
        return;
      // Strip matching surrounding quotes.
      if (t.size() >= 2 && ((t.front() == '"' && t.back() == '"') || (t.front() == '\'' && t.back() == '\'')))
        t = t.substr(1, t.size() - 2);
      t = trim(t);
      if (!t.empty())
        tokens.push_back(t);
    };

    for (char c : line)
    {
      if (delim != '\0')
      {
        if (c == delim)
          flush();
        else
          current += c;
      }
      else if (isSpace(c))
      {
        flush();
      }
      else
      {
        current += c;
      }
    }
    flush();
    return tokens;
  }

  std::string normalizeKey(const std::string &s)
  {
    std::string out;
    out.reserve(s.size());
    bool pendingSeparator = false;
    for (char c : s)
    {
      const unsigned char uc = static_cast<unsigned char>(c);
      if (std::isalnum(uc))
      {
        if (pendingSeparator && !out.empty())
          out.push_back('_');
        pendingSeparator = false;
        out.push_back((char)std::toupper(uc));
      }
      else
      {
        pendingSeparator = true;
      }
    }
    return out;
  }

  bool parseNumber(const std::string &token, double &out)
  {
    std::string t = trim(token);
    if (t.empty())
      return false;
    errno = 0;
    const char *begin = t.c_str();
    char *end = nullptr;
    double v = std::strtod(begin, &end);
    if (end != begin + t.size())
      return false;
    if (errno == ERANGE)
      return false;
    out = v;
    return true;
  }

  bool isInteger(const std::string &token)
  {
    double v = 0.0;
    if (!parseNumber(token, v))
      return false;
    if (v != (double)(long long)v)
      return false;
    return true;
  }

  std::string toLower(const std::string &s)
  {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c)
                   { return (char)std::tolower(c); });
    return out;
  }
} // namespace octopus::strutil
