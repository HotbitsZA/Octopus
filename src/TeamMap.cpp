#include "octopus/TeamMap.h"

#include <fstream>
#include <stdexcept>

#include "octopus/StringUtil.h"

namespace octopus
{
  TeamMap TeamMap::load(const std::string &path)
  {
    std::ifstream in(path);
    if (!in)
      throw std::runtime_error("TeamMap: cannot open '" + path + "'");

    TeamMap map;
    std::string line;
    std::size_t lineNo = 0;
    while (std::getline(in, line))
    {
      ++lineNo;
      std::string trimmed = strutil::trim(line);
      if (trimmed.empty() || trimmed[0] == '#')
        continue;

      auto tokens = strutil::tokenize(trimmed);
      if (tokens.size() != 2)
        throw std::runtime_error("TeamMap: line " + std::to_string(lineNo) +
                                 " must contain exactly a name and an id");

      const bool firstIsInt = strutil::isInteger(tokens[0]);
      const bool secondIsInt = strutil::isInteger(tokens[1]);
      std::string name;
      int id = 0;
      if (firstIsInt && !secondIsInt)
      {
        id = (int)std::strtol(tokens[0].c_str(), nullptr, 10);
        name = tokens[1];
      }
      else if (secondIsInt && !firstIsInt)
      {
        id = (int)std::strtol(tokens[1].c_str(), nullptr, 10);
        name = tokens[0];
      }
      else
      {
        throw std::runtime_error("TeamMap: line " + std::to_string(lineNo) +
                                 " must have exactly one numeric id");
      }

      map.m_nameToId[name] = id;
      map.m_normalizedToId[strutil::normalizeKey(name)] = id;
      map.m_idToName[id] = name;
    }
    return map;
  }

  bool TeamMap::has(const std::string &name) const
  {
    return m_nameToId.find(name) != m_nameToId.end() ||
           m_normalizedToId.find(strutil::normalizeKey(name)) != m_normalizedToId.end();
  }

  bool TeamMap::tryId(const std::string &name, int &out) const
  {
    auto it = m_nameToId.find(name);
    if (it != m_nameToId.end())
    {
      out = it->second;
      return true;
    }
    auto nit = m_normalizedToId.find(strutil::normalizeKey(name));
    if (nit != m_normalizedToId.end())
    {
      out = nit->second;
      return true;
    }
    return false;
  }

  bool TeamMap::tryName(int id, std::string &out) const
  {
    auto it = m_idToName.find(id);
    if (it == m_idToName.end())
      return false;
    out = it->second;
    return true;
  }

  int TeamMap::id(const std::string &name) const
  {
    int out = -1;
    return tryId(name, out) ? out : -1;
  }
} // namespace octopus
