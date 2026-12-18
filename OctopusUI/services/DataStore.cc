#include "DataStore.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "octopus/DataLoader.h"
#include "octopus/Log.h"
#include "octopus/Model.h"
#include "octopus/Predictor.h"
#include "octopus/StringUtil.h"

namespace octopusui
{
  namespace fs = std::filesystem;

  namespace
  {
    /// Render a number the way the data files do: integers without a decimal
    /// point, everything else with up to six significant digits.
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

    std::string formatProbability(double v)
    {
      std::ostringstream ss;
      ss << std::fixed << std::setprecision(4) << v;
      return ss.str();
    }

    std::string nowStamp()
    {
      const auto now = std::chrono::system_clock::now();
      const std::time_t t = std::chrono::system_clock::to_time_t(now);
      std::tm tm{};
#if defined(_WIN32)
      localtime_s(&tm, &t);
#else
      localtime_r(&t, &tm);
#endif
      char buffer[32];
      std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", &tm);
      return std::string(buffer);
    }

    bool fileExists(const std::string &path)
    {
      std::error_code ec;
      return fs::is_regular_file(path, ec);
    }

    /// The bundled real-league files store fractional (UK) odds: 0.93 means a
    /// 0.93 profit per unit staked, i.e. decimal 1.93. A fractional league
    /// always has at least one price below 1.0 (the favourite), while a
    /// decimal league does not. That makes a sub-1.0 price a reliable marker
    /// for the league's convention.
    bool usesFractionalOdds(const std::string &trainPath, const octopus::TeamMap &teamMap)
    {
      if (!fileExists(trainPath))
        return false;
      for (const auto &sample : octopus::loadSamples(trainPath, &teamMap))
      {
        if (sample.features[octopus::kHomeOdds] < 1.0 ||
            sample.features[octopus::kDrawOdds] < 1.0 ||
            sample.features[octopus::kAwayOdds] < 1.0)
          return true;
      }
      return false;
    }

    bool hasTwoOutcomes(const std::vector<octopus::Sample> &samples)
    {
      bool seen[4] = {false, false, false, false};
      int classes = 0;
      for (const auto &sample : samples)
        if (octopus::isOutcome(sample.result) && !seen[sample.result])
        {
          seen[sample.result] = true;
          ++classes;
        }
      return classes >= 2;
    }

    /// Capitalise a single word unless it looks like an acronym we want to
    /// keep ("FC", "AC", "SV", "PSG", ...).
    std::string prettifyWord(const std::string &word)
    {
      if (word.empty())
        return word;
      bool allUpper = true;
      for (char c : word)
      {
        if (std::isalpha(static_cast<unsigned char>(c)) &&
            std::islower(static_cast<unsigned char>(c)))
        {
          allUpper = false;
          break;
        }
      }
      if (allUpper && word.size() <= 3)
        return word;

      std::string out = word;
      out[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(out[0])));
      for (std::size_t i = 1; i < out.size(); ++i)
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(out[i])));
      return out;
    }

    /// Read every line of a file. Returns an empty vector when the file does
    /// not exist.
    std::vector<std::string> readLines(const std::string &path)
    {
      std::vector<std::string> lines;
      std::ifstream in(path);
      if (!in)
        return lines;
      std::string line;
      while (std::getline(in, line))
      {
        if (!line.empty() && line.back() == '\r')
          line.pop_back();
        lines.push_back(line);
      }
      return lines;
    }

    void writeLines(const std::string &path, const std::vector<std::string> &lines)
    {
      std::ofstream out(path, std::ios::trunc | std::ios::binary);
      if (!out)
        throw std::runtime_error("cannot write '" + path + "'");
      for (const auto &line : lines)
        out << line << "\n";
    }

    void ensureParentDirectory(const std::string &path)
    {
      const fs::path parent = fs::path(path).parent_path();
      if (parent.empty())
        return;
      std::error_code ec;
      fs::create_directories(parent, ec);
    }

    void appendLineTo(const std::string &path, const std::string &line)
    {
      ensureParentDirectory(path);
      octopus::appendLine(path, line);
    }
  } // namespace

  std::string displayName(const std::string &rawName)
  {
    std::vector<std::string> words;
    std::string current;
    for (char c : rawName)
    {
      if (c == '_' || c == '-' || c == ' ')
      {
        if (!current.empty())
        {
          words.push_back(prettifyWord(current));
          current.clear();
        }
      }
      else
      {
        current += c;
      }
    }
    if (!current.empty())
      words.push_back(prettifyWord(current));

    std::string out;
    for (const auto &word : words)
    {
      if (!out.empty())
        out += " ";
      out += word;
    }
    return out.empty() ? rawName : out;
  }

  std::vector<BestPick> bestPicks(const std::vector<FixturePrediction> &predictions,
                                  std::size_t count)
  {
    if (count == 0)
      return {};
    std::vector<BestPick> candidates;
    candidates.reserve(predictions.size());

    for (const auto &prediction : predictions)
    {
      const std::array<double, 3> probabilities{
          prediction.pHome, prediction.pDraw, prediction.pAway};
      const std::array<double, 3> odds{
          prediction.homeOdds, prediction.drawOdds, prediction.awayOdds};
      if (prediction.primary < 1 || prediction.primary > 3)
        continue;
      const std::size_t i = static_cast<std::size_t>(prediction.primary - 1);
      if (!(odds[i] > 0.0) || !(probabilities[i] >= 0.0) ||
          !std::isfinite(probabilities[i]))
        continue;
      const double decimalOdds = prediction.fractionalOdds ? odds[i] + 1.0 : odds[i];
      const double expectedValue = probabilities[i] * decimalOdds - 1.0;
      if (!(expectedValue > 0.0))
        continue;

      BestPick candidate;
      candidate.fixtureIndex = prediction.index;
      candidate.homeName = prediction.homeName;
      candidate.awayName = prediction.awayName;
      candidate.outcome = static_cast<int>(i + 1);
      candidate.probability = probabilities[i];
      candidate.odds = odds[i];
      candidate.decimalOdds = decimalOdds;
      candidate.expectedValue = expectedValue;
      candidate.score = expectedValue;
      candidates.push_back(candidate);
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const BestPick &a, const BestPick &b)
              {
                if (a.expectedValue != b.expectedValue)
                  return a.expectedValue > b.expectedValue;
                if (a.probability != b.probability)
                  return a.probability > b.probability;
                return a.fixtureIndex < b.fixtureIndex;
              });

    std::vector<BestPick> ranked;
    ranked.reserve(std::min(count, candidates.size()));
    for (const auto &candidate : candidates)
    {
      const bool alreadySelected = std::any_of(ranked.begin(), ranked.end(),
          [&](const BestPick &pick) { return pick.fixtureIndex == candidate.fixtureIndex; });
      if (alreadySelected)
        continue;
      ranked.push_back(candidate);
      if (ranked.size() == count)
        break;
    }
    return ranked;
  }

  DataStore::DataStore(std::string dataDir) : m_dataDir(std::move(dataDir))
  {
    if (m_dataDir.empty())
      throw std::runtime_error("DataStore: the data directory must not be empty");
    std::error_code ec;
    fs::create_directories(m_dataDir, ec);
    if (!fs::is_directory(m_dataDir, ec))
      throw std::runtime_error("DataStore: '" + m_dataDir + "' is not a directory");
  }

  DataStore::LeaguePaths DataStore::pathsFor(const std::string &league) const
  {
    LeaguePaths paths;
    const std::string stem = m_dataDir + "/" + league;
    paths.teams = stem + "_teams.csv";
    paths.train = stem + "_train.csv";
    paths.predict = stem + "_predict.csv";
    paths.model = stem + ".model";
    paths.predictions = stem + "_predictions.csv";
    paths.reportCsv = stem + "_report.csv";
    paths.reportJson = stem + "_report.json";

    if (!fileExists(paths.teams))
      throw std::runtime_error("unknown league '" + league + "'");
    return paths;
  }

  std::vector<TeamInfo> DataStore::parseTeamFile(const std::string &path) const
  {
    std::vector<TeamInfo> teams;
    for (const auto &raw : readLines(path))
    {
      const std::string line = octopus::strutil::trim(raw);
      if (line.empty() || line[0] == '#')
        continue;

      const auto tokens = octopus::strutil::tokenize(line);
      if (tokens.size() < 2)
        continue;

      // The numeric token is the id, the other one the name - whichever order
      // the file happens to use.
      std::string name;
      std::string idToken;
      for (const auto &token : tokens)
      {
        double value = 0.0;
        if (octopus::strutil::parseNumber(token, value) && idToken.empty())
          idToken = token;
        else if (name.empty())
          name = token;
      }
      if (name.empty() || idToken.empty())
        continue;

      double id = 0.0;
      if (!octopus::strutil::parseNumber(idToken, id))
        continue;

      TeamInfo info;
      info.id = static_cast<int>(id);
      info.name = name;
      info.display = displayName(name);
      teams.push_back(info);
    }

    std::sort(teams.begin(), teams.end(),
              [](const TeamInfo &a, const TeamInfo &b)
              { return a.id < b.id; });
    return teams;
  }

  octopus::TeamMap DataStore::loadTeamMap(const std::string &path) const
  {
    return octopus::TeamMap::load(path);
  }

  std::vector<LeagueInfo> DataStore::leagues() const
  {
    std::lock_guard<std::mutex> lock(m_mutex);

    std::vector<LeagueInfo> result;
    std::error_code ec;
    if (!fs::is_directory(m_dataDir, ec))
      return result;

    std::vector<std::string> stems;
    for (const auto &entry : fs::directory_iterator(m_dataDir, ec))
    {
      if (!entry.is_regular_file())
        continue;
      const std::string filename = entry.path().filename().string();
      const std::string suffix = "_teams.csv";
      if (filename.size() <= suffix.size())
        continue;
      if (filename.compare(filename.size() - suffix.size(), suffix.size(), suffix) != 0)
        continue;
      stems.push_back(filename.substr(0, filename.size() - suffix.size()));
    }
    std::sort(stems.begin(), stems.end());

    for (const auto &stem : stems)
    {
      LeagueInfo info;
      info.name = stem;
      info.teamsPath = m_dataDir + "/" + stem + "_teams.csv";
      info.trainPath = m_dataDir + "/" + stem + "_train.csv";
      info.predictPath = m_dataDir + "/" + stem + "_predict.csv";
      info.modelPath = m_dataDir + "/" + stem + ".model";
      info.predictionsPath = m_dataDir + "/" + stem + "_predictions.csv";
      info.reportCsvPath = m_dataDir + "/" + stem + "_report.csv";
      info.reportJsonPath = m_dataDir + "/" + stem + "_report.json";

      info.teamCount = parseTeamFile(info.teamsPath).size();
      info.hasModel = fileExists(info.modelPath);

      try
      {
        const auto teamMap = loadTeamMap(info.teamsPath);
        if (fileExists(info.trainPath))
          info.trainRows = octopus::loadSamples(info.trainPath, &teamMap).size();
        if (fileExists(info.predictPath))
          info.pending = readPending(info.predictPath, teamMap).features.size();
      }
      catch (const std::exception &ex)
      {
        // A broken file must not hide the whole league from the UI.
        octopus::log::warn("league " + stem + ": " + ex.what());
      }

      result.push_back(info);
    }
    return result;
  }

  LeagueInfo DataStore::leagueInfo(const std::string &league) const
  {
    std::lock_guard<std::mutex> lock(m_mutex);

    LeagueInfo info;
    info.name = league;
    info.teamsPath = m_dataDir + "/" + league + "_teams.csv";
    info.trainPath = m_dataDir + "/" + league + "_train.csv";
    info.predictPath = m_dataDir + "/" + league + "_predict.csv";
    info.modelPath = m_dataDir + "/" + league + ".model";
    info.predictionsPath = m_dataDir + "/" + league + "_predictions.csv";
    info.reportCsvPath = m_dataDir + "/" + league + "_report.csv";
    info.reportJsonPath = m_dataDir + "/" + league + "_report.json";

    if (!fileExists(info.teamsPath))
      throw std::runtime_error("unknown league '" + league + "'");

    info.teamCount = parseTeamFile(info.teamsPath).size();
    info.hasModel = fileExists(info.modelPath);

    const auto teamMap = loadTeamMap(info.teamsPath);
    if (fileExists(info.trainPath))
      info.trainRows = octopus::loadSamples(info.trainPath, &teamMap).size();
    if (fileExists(info.predictPath))
      info.pending = readPending(info.predictPath, teamMap).features.size();

    return info;
  }

  std::vector<TeamInfo> DataStore::teams(const std::string &league) const
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto paths = pathsFor(league);
    return parseTeamFile(paths.teams);
  }

  DataStore::PendingFile DataStore::readPending(const std::string &path,
                                                const octopus::TeamMap &teamMap) const
  {
    PendingFile file;
    file.lines = readLines(path);

    std::size_t lineNo = 0;
    for (const auto &raw : file.lines)
    {
      ++lineNo;
      const std::string line = octopus::strutil::trim(raw);
      if (line.empty() || line[0] == '#')
        continue;

      octopus::FeatureVector features{};
      std::string error;
      if (!octopus::parseFixture(line, features, &teamMap, error))
      {
        throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": " + error);
      }
      file.dataLines.push_back(lineNo - 1);
      file.features.push_back(features);
    }
    return file;
  }

  void DataStore::writePending(const std::string &path, const PendingFile &file) const
  {
    writeLines(path, file.lines);
  }

  std::vector<FixtureInfo> DataStore::pendingFixtures(const std::string &league) const
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto paths = pathsFor(league);
    const auto teamMap = loadTeamMap(paths.teams);
    const auto pending = readPending(paths.predict, teamMap);

    std::vector<FixtureInfo> fixtures;
    for (std::size_t i = 0; i < pending.features.size(); ++i)
    {
      FixtureInfo info;
      info.index = i;
      info.features = pending.features[i];
      info.homeId = static_cast<int>(pending.features[i][octopus::kHomeTeam]);
      info.awayId = static_cast<int>(pending.features[i][octopus::kAwayTeam]);
      teamMap.tryName(info.homeId, info.homeName);
      teamMap.tryName(info.awayId, info.awayName);
      fixtures.push_back(info);
    }
    return fixtures;
  }

  std::vector<TrainingRow> DataStore::readTraining(const std::string &path,
                                                   const octopus::TeamMap &teamMap) const
  {
    std::vector<TrainingRow> rows;
    if (!fileExists(path))
      return rows;

    const auto samples = octopus::loadSamples(path, &teamMap);
    std::size_t index = 0;
    for (const auto &sample : samples)
    {
      TrainingRow row;
      row.index = index++;
      row.features = sample.features;
      row.result = sample.result;
      row.homeId = static_cast<int>(sample.features[octopus::kHomeTeam]);
      row.awayId = static_cast<int>(sample.features[octopus::kAwayTeam]);
      teamMap.tryName(row.homeId, row.homeName);
      teamMap.tryName(row.awayId, row.awayName);
      rows.push_back(row);
    }
    return rows;
  }

  TrainingPage DataStore::trainingRows(const std::string &league,
                                       std::size_t limit,
                                       std::size_t offset) const
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto paths = pathsFor(league);
    const auto teamMap = loadTeamMap(paths.teams);
    const auto rows = readTraining(paths.train, teamMap);

    TrainingPage page;
    page.total = rows.size();
    if (offset >= rows.size())
      return page;
    const std::size_t end = (limit == 0) ? rows.size() : std::min(rows.size(), offset + limit);
    for (std::size_t i = offset; i < end; ++i)
      page.rows.push_back(rows[i]);
    return page;
  }

  namespace
  {
    /// Shared validation for a fixture the user typed in by hand.
    void validateFixture(const octopus::FeatureVector &features, const octopus::TeamMap &teamMap)
    {
      const int homeId = static_cast<int>(features[octopus::kHomeTeam]);
      const int awayId = static_cast<int>(features[octopus::kAwayTeam]);

      std::string name;
      if (!teamMap.tryName(homeId, name))
        throw std::runtime_error("unknown home team id " + std::to_string(homeId));
      if (!teamMap.tryName(awayId, name))
        throw std::runtime_error("unknown away team id " + std::to_string(awayId));
      if (homeId == awayId)
        throw std::runtime_error("a team cannot play itself");

      const double homePos = features[octopus::kHomePosition];
      const double awayPos = features[octopus::kAwayPosition];
      if (homePos < 1 || awayPos < 1)
        throw std::runtime_error("league positions start at 1");

      const double homeOdds = features[octopus::kHomeOdds];
      const double drawOdds = features[octopus::kDrawOdds];
      const double awayOdds = features[octopus::kAwayOdds];
      if (homeOdds <= 0.0 || drawOdds <= 0.0 || awayOdds <= 0.0)
        throw std::runtime_error("decimal odds have to be greater than 0.0");
    }
  } // namespace

  FixtureInfo DataStore::addFixture(const std::string &league, const octopus::FeatureVector &features)
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto paths = pathsFor(league);
    const auto teamMap = loadTeamMap(paths.teams);
    validateFixture(features, teamMap);

    if (!fileExists(paths.predict))
    {
      std::vector<std::string> header = {
          "# pending fixtures for " + league + " (added by OctopusUI)",
          "# feed to: octopus predict --model " + league + ".model --fixtures " + paths.predict +
              " --teams " + paths.teams,
          "# homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam",
      };
      writeLines(paths.predict, header);
    }

    appendLineTo(paths.predict, octopus::formatFixture(features));

    FixtureInfo info;
    info.index = readPending(paths.predict, teamMap).features.size() - 1;
    info.features = features;
    info.homeId = static_cast<int>(features[octopus::kHomeTeam]);
    info.awayId = static_cast<int>(features[octopus::kAwayTeam]);
    teamMap.tryName(info.homeId, info.homeName);
    teamMap.tryName(info.awayId, info.awayName);
    return info;
  }

  FixtureInfo DataStore::updateFixtureOdds(const std::string &league,
                                           std::size_t index,
                                           std::optional<double> homeOdds,
                                           std::optional<double> drawOdds,
                                           std::optional<double> awayOdds)
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto paths = pathsFor(league);
    const auto teamMap = loadTeamMap(paths.teams);
    auto pending = readPending(paths.predict, teamMap);

    if (index >= pending.features.size())
      throw std::runtime_error("no such fixture (index " + std::to_string(index) + ")");

    octopus::FeatureVector features = pending.features[index];
    if (homeOdds)
      features[octopus::kHomeOdds] = *homeOdds;
    if (drawOdds)
      features[octopus::kDrawOdds] = *drawOdds;
    if (awayOdds)
      features[octopus::kAwayOdds] = *awayOdds;

    const std::array<double, 3> prices{
        features[octopus::kHomeOdds],
        features[octopus::kDrawOdds],
        features[octopus::kAwayOdds]};
    for (const double price : prices)
    {
      if (!std::isfinite(price) || price <= 0.0)
        throw std::runtime_error("decimal odds have to be greater than 0.0");
    }

    // Replace just this data line: the comments and the order of the other
    // fixtures stay exactly as they are in the file.
    pending.lines[pending.dataLines[index]] = octopus::formatFixture(features);
    pending.features[index] = features;
    writePending(paths.predict, pending);

    FixtureInfo info;
    info.index = index;
    info.features = features;
    info.homeId = static_cast<int>(features[octopus::kHomeTeam]);
    info.awayId = static_cast<int>(features[octopus::kAwayTeam]);
    teamMap.tryName(info.homeId, info.homeName);
    teamMap.tryName(info.awayId, info.awayName);
    return info;
  }

  void DataStore::removeFixture(const std::string &league, std::size_t index)
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto paths = pathsFor(league);
    const auto teamMap = loadTeamMap(paths.teams);
    auto pending = readPending(paths.predict, teamMap);

    if (index >= pending.dataLines.size())
      throw std::runtime_error("no such fixture (index " + std::to_string(index) + ")");

    const std::size_t line = pending.dataLines[index];
    pending.lines.erase(pending.lines.begin() + static_cast<long>(line));
    pending.dataLines.erase(pending.dataLines.begin() + static_cast<long>(index));
    pending.features.erase(pending.features.begin() + static_cast<long>(index));
    writePending(paths.predict, pending);
  }

  TrainingRow DataStore::appendTrainingRow(const std::string &league,
                                           const octopus::FeatureVector &features,
                                           int result)
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto paths = pathsFor(league);
    const auto teamMap = loadTeamMap(paths.teams);
    validateFixture(features, teamMap);

    if (result != 1 && result != 2 && result != 3)
      throw std::runtime_error("the result has to be 1 (home), 2 (draw) or 3 (away)");

    if (!fileExists(paths.train))
    {
      std::vector<std::string> header = {
          "# " + league + " training data (rows added by OctopusUI)",
          "# homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam,result",
      };
      writeLines(paths.train, header);
    }

    octopus::Sample sample;
    sample.features = features;
    sample.result = static_cast<uint8_t>(result);
    appendLineTo(paths.train, octopus::formatSample(sample));

    TrainingRow row;
    row.index = readTraining(paths.train, teamMap).size() - 1;
    row.features = features;
    row.result = result;
    row.homeId = static_cast<int>(features[octopus::kHomeTeam]);
    row.awayId = static_cast<int>(features[octopus::kAwayTeam]);
    teamMap.tryName(row.homeId, row.homeName);
    teamMap.tryName(row.awayId, row.awayName);
    return row;
  }

  TrainingRow DataStore::recordResult(const std::string &league, std::size_t index, int result)
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto paths = pathsFor(league);
    const auto teamMap = loadTeamMap(paths.teams);
    auto pending = readPending(paths.predict, teamMap);

    if (index >= pending.features.size())
      throw std::runtime_error("no such fixture (index " + std::to_string(index) + ")");

    const octopus::FeatureVector features = pending.features[index];

    // Append first: if that fails the fixture stays pending, so no result is
    // ever lost.
    octopus::Sample sample;
    sample.features = features;
    sample.result = static_cast<uint8_t>(result);
    if (result != 1 && result != 2 && result != 3)
      throw std::runtime_error("the result has to be 1 (home), 2 (draw) or 3 (away)");
    if (!fileExists(paths.train))
    {
      std::vector<std::string> header = {
          "# " + league + " training data (rows added by OctopusUI)",
          "# homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam,result",
      };
      writeLines(paths.train, header);
    }
    appendLineTo(paths.train, octopus::formatSample(sample));

    // ...and drop it from the pending file.
    const std::size_t line = pending.dataLines[index];
    pending.lines.erase(pending.lines.begin() + static_cast<long>(line));
    pending.dataLines.erase(pending.dataLines.begin() + static_cast<long>(index));
    pending.features.erase(pending.features.begin() + static_cast<long>(index));
    writePending(paths.predict, pending);

    TrainingRow row;
    row.index = readTraining(paths.train, teamMap).size() - 1;
    row.features = features;
    row.result = result;
    row.homeId = static_cast<int>(features[octopus::kHomeTeam]);
    row.awayId = static_cast<int>(features[octopus::kAwayTeam]);
    teamMap.tryName(row.homeId, row.homeName);
    teamMap.tryName(row.awayId, row.awayName);
    return row;
  }

  TrainReport DataStore::trainModel(const std::string &league)
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto paths = pathsFor(league);

    if (!fileExists(paths.train))
      throw std::runtime_error("no training data for '" + league + "' (" + paths.train + ")");

    const auto teamMap = loadTeamMap(paths.teams);
    const auto samples = octopus::loadSamples(paths.train, &teamMap);
    if (samples.size() < 2)
      throw std::runtime_error("at least two finished matches are needed to train a model");

    octopus::TrainParams params;
    params.numThreads = 4;
    double temperature = 1.0;
    octopus::ForecastMetrics validation;
    octopus::ForecastMetrics previousValidation;
    const bool fractionalOdds = usesFractionalOdds(paths.train, teamMap);
    bool hasValidation = false;
    if (samples.size() >= 90)
    {
      const std::size_t testCount = std::max<std::size_t>(30, samples.size() / 5);
      const std::size_t calibrationCount = std::max<std::size_t>(30, samples.size() / 10);
      if (testCount + calibrationCount + 2 < samples.size())
      {
        const std::size_t testStart = samples.size() - testCount;
        const std::size_t calibrationStart = testStart - calibrationCount;
        std::vector<octopus::Sample> fit(samples.begin(), samples.begin() + calibrationStart);
        std::vector<octopus::Sample> calibration(samples.begin() + calibrationStart,
                                                  samples.begin() + testStart);
        std::vector<octopus::Sample> test(samples.begin() + testStart, samples.end());
        if (hasTwoOutcomes(fit) && hasTwoOutcomes(calibration) && hasTwoOutcomes(test))
        {
          octopus::Model validationModel;
          validationModel.train(fit, params);
          validationModel.calibrate(calibration);
          temperature = validationModel.temperature();
          validation = octopus::evaluateForecasts(
              validationModel, test, fractionalOdds);
          octopus::TrainParams previousParams = params;
          previousParams.homeAdvantage = 0.0;
          previousParams.marketAdjustedForm = false;
          octopus::Model previousModel;
          previousModel.train(fit, previousParams);
          previousModel.calibrate(calibration);
          previousValidation = octopus::evaluateForecasts(
              previousModel, test, fractionalOdds);
          hasValidation = true;
        }
      }
    }

    octopus::Model model;
    model.train(samples, params);
    model.setTemperature(temperature);
    model.save(paths.model);

    TrainReport report;
    report.samples = samples.size();
    report.temperature = temperature;
    if (hasValidation)
    {
      report.validationSamples = validation.total;
      report.accuracy = (double)validation.modelCorrect / validation.total;
      report.marketAccuracy = (double)validation.marketCorrect / validation.total;
      report.modelLogLoss = validation.modelLogLoss;
      report.marketLogLoss = validation.marketLogLoss;
      report.modelBrier = validation.modelBrier;
      report.marketBrier = validation.marketBrier;
      report.drawRecall = validation.modelDrawRecall();
      report.baselineAccuracy = (double)previousValidation.modelCorrect / previousValidation.total;
      report.baselineLogLoss = previousValidation.modelLogLoss;
      report.baselineDrawRecall = previousValidation.modelDrawRecall();
    }
    report.modelPath = paths.model;
    return report;
  }

  std::vector<FixturePrediction> DataStore::runPrediction(const std::string &league,
                                                          double hedgeMargin)
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto paths = pathsFor(league);

    if (!fileExists(paths.model))
      throw std::runtime_error("no model for '" + league + "' - train one first");
    if (!fileExists(paths.predict))
      throw std::runtime_error("no pending fixtures for '" + league + "'");

    const auto teamMap = loadTeamMap(paths.teams);
    const auto pending = readPending(paths.predict, teamMap);
    if (pending.features.empty())
      throw std::runtime_error("no pending fixtures for '" + league + "'");

    // Fractional and decimal prices are both stored as plain numbers. Detect
    // the league's convention once so the pick valuation is meaningful.
    const bool fractionalOdds = usesFractionalOdds(paths.train, teamMap);

    const octopus::Model model = octopus::Model::load(paths.model);
    const octopus::Predictor predictor(model, hedgeMargin);

    std::vector<FixturePrediction> predictions;
    predictions.reserve(pending.features.size());
    for (std::size_t i = 0; i < pending.features.size(); ++i)
    {
      const auto result = predictor.predict(pending.features[i]);
      FixturePrediction prediction;
      prediction.index = i;
      prediction.primary = result.primary;
      prediction.pHome = result.probs[1];
      prediction.pDraw = result.probs[2];
      prediction.pAway = result.probs[3];
      prediction.homeOdds = pending.features[i][octopus::kHomeOdds];
      prediction.drawOdds = pending.features[i][octopus::kDrawOdds];
      prediction.awayOdds = pending.features[i][octopus::kAwayOdds];
      prediction.fractionalOdds = fractionalOdds;
      prediction.hedge = result.hedge;
      teamMap.tryName(static_cast<int>(pending.features[i][octopus::kHomeTeam]), prediction.homeName);
      teamMap.tryName(static_cast<int>(pending.features[i][octopus::kAwayTeam]), prediction.awayName);
      predictions.push_back(prediction);
    }

    // Write the predictions next to the data so the CLI and other tools can
    // pick them up as well.
    std::vector<std::string> lines;
    lines.push_back("# predictions for " + league + " (generated by OctopusUI on " + nowStamp() + ")");
    lines.push_back("# homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam,result,probHome,probDraw,probAway,hedge");
    for (const auto &team : parseTeamFile(paths.teams))
      lines.push_back("# team " + std::to_string(team.id) + " = " + team.name);

    // Rank the handful of bets that combine value with probability. Written as
    // comments so the row format stays exactly what the CLI expects.
    const auto picks = bestPicks(predictions, 3);
    for (std::size_t i = 0; i < picks.size(); ++i)
    {
      const auto &pick = picks[i];
      std::ostringstream line;
      line << "# pick " << (i + 1) << ": " << pick.homeName << " vs " << pick.awayName
           << " -> " << pick.outcome
           << " (p=" << formatProbability(pick.probability)
           << ", odds=" << formatNumber(pick.odds)
           << ", value=" << std::showpos << std::fixed << std::setprecision(2)
           << (pick.expectedValue * 100.0) << std::noshowpos << "%)";
      lines.push_back(line.str());
    }

    for (std::size_t i = 0; i < predictions.size(); ++i)
    {
      const auto &features = pending.features[i];
      const auto &prediction = predictions[i];
      std::ostringstream row;
      row << formatNumber(features[octopus::kHomeTeam]) << ","
          << formatNumber(features[octopus::kHomePosition]) << ","
          << formatNumber(features[octopus::kHomeOdds]) << ","
          << formatNumber(features[octopus::kDrawOdds]) << ","
          << formatNumber(features[octopus::kAwayOdds]) << ","
          << formatNumber(features[octopus::kAwayPosition]) << ","
          << formatNumber(features[octopus::kAwayTeam]) << ","
          << static_cast<int>(prediction.primary) << ","
          << formatProbability(prediction.pHome) << ","
          << formatProbability(prediction.pDraw) << ","
          << formatProbability(prediction.pAway) << ","
          << prediction.hedge;
      lines.push_back(row.str());
    }
    writeLines(paths.predictions, lines);

    return predictions;
  }

  octopus::LeagueReport DataStore::buildReport(const std::string &league,
                                               double upsetMinProbability,
                                               double upsetMinGap,
                                               std::size_t maxPicks,
                                               std::size_t maxUpsets,
                                               bool useModelState)
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto paths = pathsFor(league);
    if (!fileExists(paths.train))
      throw std::runtime_error("no training data for '" + league + "' (" + paths.train + ")");
    if (!fileExists(paths.model))
      throw std::runtime_error("no model for '" + league + "' - train one first");

    const auto teamMap = loadTeamMap(paths.teams);
    const auto samples = octopus::loadSamples(paths.train, &teamMap);
    std::vector<octopus::FeatureVector> fixtures;
    if (fileExists(paths.predict))
      fixtures = octopus::loadFixtures(paths.predict, &teamMap);

    octopus::Model model = octopus::Model::load(paths.model);
    if (!useModelState)
    {
      if (samples.size() < 2)
        throw std::runtime_error("at least two finished matches are needed to report");
      const double temperature = model.temperature();
      model.train(samples);
      model.setTemperature(temperature);
    }

    octopus::ReportOptions options;
    options.league = league;
    options.training = samples;
    options.fixtures = fixtures;
    options.teams = &teamMap;
    options.fractionalOdds = usesFractionalOdds(paths.train, teamMap);
    options.maxPicks = maxPicks;
    options.maxUpsets = maxUpsets;
    options.upsetMinProbability = upsetMinProbability;
    options.upsetMinGap = upsetMinGap;

    octopus::LeagueReport report;
    octopus::buildReport(model, options, report);
    writeLines(paths.reportCsv, {octopus::reportToCsv(report)});
    writeLines(paths.reportJson, {octopus::reportToJson(report)});
    return report;
  }
} // namespace octopusui
