/**
  Tests for the file backed data store.

  Everything happens in a throw away directory, so the tests never touch the
  real data files.
*/

#include <drogon/drogon_test.h>

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "services/DataStore.h"

namespace fs = std::filesystem;

namespace
{
  /// A tiny league: two teams and a few finished matches.
  class TempLeague
  {
  public:
    TempLeague()
    {
      m_dir = fs::temp_directory_path() / ("octopusui-test-" + std::to_string(::getpid()) +
                                           "-" + std::to_string(counter++));
      fs::create_directories(m_dir);

      write("Test_teams.csv",
            "# name,id\n"
            "ALPHA,1\n"
            "BETA,2\n");
      write("Test_train.csv",
            "# homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam,result\n"
            "1,1,1.50,4.00,8.00,2,2,1\n"
            "2,2,6.00,3.50,1.40,1,1,3\n"
            "1,2,1.80,3.60,4.50,1,2,1\n"
            "2,1,5.00,3.80,1.70,2,1,3\n"
            "1,3,3.00,3.30,2.20,4,2,2\n");
    }

    ~TempLeague()
    {
      std::error_code ec;
      fs::remove_all(m_dir, ec);
    }

    std::string path() const { return m_dir.string(); }

    std::string file(const std::string &name) const { return (m_dir / name).string(); }

    void write(const std::string &name, const std::string &content) const
    {
      std::ofstream out(m_dir / name, std::ios::trunc);
      out << content;
    }

    std::string read(const std::string &name) const
    {
      std::ifstream in(m_dir / name);
      return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }

  private:
    fs::path m_dir;
    static int counter;
  };

  int TempLeague::counter = 0;

  octopus::FeatureVector fixture(int homeId, int homePos, double homeOdds, double drawOdds,
                                 double awayOdds, int awayPos, int awayId)
  {
    octopus::FeatureVector features{};
    features[octopus::kHomeTeam] = homeId;
    features[octopus::kHomePosition] = homePos;
    features[octopus::kHomeOdds] = homeOdds;
    features[octopus::kDrawOdds] = drawOdds;
    features[octopus::kAwayOdds] = awayOdds;
    features[octopus::kAwayPosition] = awayPos;
    features[octopus::kAwayTeam] = awayId;
    return features;
  }
} // namespace

DROGON_TEST(DataStoreLeagues)
{
  TempLeague league;
  octopusui::DataStore store(league.path());

  const auto leagues = store.leagues();
  REQUIRE(leagues.size() == 1);
  CHECK(leagues[0].name == "Test");
  CHECK(leagues[0].teamCount == 2);
  CHECK(leagues[0].trainRows == 5);
  CHECK(leagues[0].pending == 0);
  CHECK(leagues[0].hasModel == false);

  const auto teams = store.teams("Test");
  REQUIRE(teams.size() == 2);
  CHECK(teams[0].id == 1);
  CHECK(teams[0].name == "ALPHA");
  CHECK(teams[0].display == "Alpha");
}

DROGON_TEST(DataStoreAddFixture)
{
  TempLeague league;
  octopusui::DataStore store(league.path());

  const auto added = store.addFixture("Test", fixture(1, 3, 1.90, 3.50, 4.20, 5, 2));
  CHECK(added.index == 0);
  CHECK(added.homeName == "ALPHA");
  CHECK(added.awayName == "BETA");

  const auto pending = store.pendingFixtures("Test");
  REQUIRE(pending.size() == 1);
  CHECK(pending[0].features[octopus::kHomeOdds] == 1.90);

  // The fixture has to be in the file the prediction pipeline reads.
  const auto content = league.read("Test_predict.csv");
  CHECK(content.find("1,3,1.9,3.5,4.2,5,2") != std::string::npos);

  // A team cannot play itself and the odds have to make sense.
  CHECK_THROWS(store.addFixture("Test", fixture(1, 3, 1.90, 3.50, 4.20, 5, 1)));
  CHECK_THROWS(store.addFixture("Test", fixture(1, 3, 0.50, 3.50, 4.20, 5, 2)));
  CHECK_THROWS(store.addFixture("Test", fixture(99, 3, 1.90, 3.50, 4.20, 5, 2)));
}

DROGON_TEST(DataStoreRecordResult)
{
  TempLeague league;
  octopusui::DataStore store(league.path());

  store.addFixture("Test", fixture(1, 3, 1.90, 3.50, 4.20, 5, 2));
  const auto row = store.recordResult("Test", 0, 1);
  CHECK(row.result == 1);
  CHECK(row.homeName == "ALPHA");

  // The fixture left the pending file and landed in the training file.
  CHECK(store.pendingFixtures("Test").size() == 0);
  CHECK(store.trainingRows("Test", 100, 0).total == 6);

  const auto train = league.read("Test_train.csv");
  CHECK(train.find("1,3,1.9,3.5,4.2,5,2,1") != std::string::npos);

  const auto pending = league.read("Test_predict.csv");
  CHECK(pending.find("1,3,1.9,3.5,4.2,5,2\n") == std::string::npos);
}

DROGON_TEST(DataStoreTrainAndPredict)
{
  TempLeague league;
  octopusui::DataStore store(league.path());

  store.addFixture("Test", fixture(1, 1, 1.20, 5.00, 9.00, 3, 2));

  const auto report = store.trainModel("Test");
  CHECK(report.samples == 5);
  CHECK(report.accuracy >= 0.0);
  CHECK(store.leagueInfo("Test").hasModel == true);

  const auto predictions = store.runPrediction("Test", 0.1);
  REQUIRE(predictions.size() == 1);
  CHECK(predictions[0].primary >= 1);
  CHECK(predictions[0].primary <= 3);
  CHECK(predictions[0].pHome > 0.0);
  CHECK(predictions[0].pDraw > 0.0);
  CHECK(predictions[0].pAway > 0.0);

  const auto written = league.read("Test_predictions.csv");
  CHECK(written.find("1,1,1.2,5,9,3,2") != std::string::npos);
}

DROGON_TEST(DataStoreRemoveFixture)
{
  TempLeague league;
  octopusui::DataStore store(league.path());

  store.addFixture("Test", fixture(1, 3, 1.90, 3.50, 4.20, 5, 2));
  store.addFixture("Test", fixture(2, 4, 5.00, 3.50, 1.80, 6, 1));
  CHECK(store.pendingFixtures("Test").size() == 2);

  store.removeFixture("Test", 0);
  const auto pending = store.pendingFixtures("Test");
  REQUIRE(pending.size() == 1);
  CHECK(pending[0].homeName == "BETA");
}
