/**
  Tests for the file backed data store.

  Everything happens in a throw away directory, so the tests never touch the
  real data files.
*/

#include <drogon/drogon_test.h>

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <cmath>
#include <limits>
#include <optional>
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
  CHECK_THROWS(store.addFixture("Test", fixture(1, 3, 0.00, 3.50, 4.20, 5, 2)));
  CHECK_THROWS(store.addFixture("Test", fixture(99, 3, 1.90, 3.50, 4.20, 5, 2)));
}

DROGON_TEST(DataStoreUpdateFixtureOdds)
{
  TempLeague league;
  octopusui::DataStore store(league.path());
  store.addFixture("Test", fixture(1, 3, 1.90, 3.50, 4.20, 5, 2));
  store.addFixture("Test", fixture(2, 4, 5.00, 3.50, 1.80, 6, 1));

  // Only the supplied prices change; the draw price and the other fixture stay.
  const auto updated =
      store.updateFixtureOdds("Test", 0, 2.10, std::nullopt, 4.75);
  CHECK(updated.index == 0);
  CHECK(updated.homeName == "ALPHA");
  CHECK(updated.features[octopus::kHomeOdds] == 2.10);
  CHECK(updated.features[octopus::kDrawOdds] == 3.50);
  CHECK(updated.features[octopus::kAwayOdds] == 4.75);

  const auto pending = store.pendingFixtures("Test");
  REQUIRE(pending.size() == 2);
  CHECK(pending[0].features[octopus::kAwayOdds] == 4.75);
  CHECK(pending[1].features[octopus::kHomeOdds] == 5.00);

  const auto content = league.read("Test_predict.csv");
  CHECK(content.find("1,3,2.1,3.5,4.75,5,2") != std::string::npos);
  CHECK(content.find("2,4,5,3.5,1.8,6,1") != std::string::npos);
  CHECK(content.find("# homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam") !=
        std::string::npos);

  // Invalid updates are rejected without damaging the file.
  CHECK_THROWS(store.updateFixtureOdds("Test", 99, 2.0, std::nullopt, std::nullopt));
  CHECK_THROWS(store.updateFixtureOdds("Test", 0, -1.0, std::nullopt, std::nullopt));
  CHECK_THROWS(store.updateFixtureOdds("Test", 0, std::nullopt, 0.0, std::nullopt));
  CHECK_THROWS(store.updateFixtureOdds(
      "Test", 0, std::nullopt, std::nullopt,
      std::numeric_limits<double>::quiet_NaN()));
  CHECK(store.pendingFixtures("Test")[0].features[octopus::kHomeOdds] == 2.10);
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

  // The value ranking is derived from the same run and uses the predicted
  // outcome, never the other two outcomes of the match.
  const auto picks = octopusui::bestPicks(predictions, 3);
  REQUIRE(picks.size() == 1);
  CHECK(picks[0].fixtureIndex == predictions[0].index);
  CHECK(picks[0].outcome == predictions[0].primary);
  CHECK(picks[0].odds > 0.0);
  CHECK(std::fabs(picks[0].expectedValue -
                  (picks[0].probability * picks[0].odds - 1.0)) < 1e-12);
  CHECK(written.find("# pick 1:") != std::string::npos);
}

DROGON_TEST(BestPicksComeFromThePredictions)
{
  // The model predicts ALPHA to win. The away outcome has a much better value
  // score, but it is not the prediction, so it must not be picked.
  octopusui::FixturePrediction prediction;
  prediction.index = 0;
  prediction.homeName = "ALPHA";
  prediction.awayName = "BETA";
  prediction.primary = 1;
  prediction.pHome = 0.50;
  prediction.pDraw = 0.30;
  prediction.pAway = 0.20;
  prediction.homeOdds = 1.80; // EV -0.10
  prediction.drawOdds = 4.00;
  prediction.awayOdds = 8.00; // EV +0.60, but the model says home

  const std::vector<octopusui::FixturePrediction> one{prediction};
  const auto picks = octopusui::bestPicks(one, 3);
  REQUIRE(picks.size() == 1);
  CHECK(picks[0].outcome == 1);
  CHECK(picks[0].homeName == "ALPHA");
  CHECK(picks[0].odds == 1.80);
  CHECK(std::fabs(picks[0].expectedValue - (-0.10)) < 1e-12);
}

DROGON_TEST(BestPicksConvertFractionalOdds)
{
  // The real-league files store fractional odds: 0.93 is decimal 1.93. The
  // value has to use the decimal payout, otherwise every favourite looks like
  // a terrible bet.
  octopusui::FixturePrediction prediction;
  prediction.primary = 1;
  prediction.pHome = 0.60;
  prediction.pDraw = 0.25;
  prediction.pAway = 0.15;
  prediction.homeOdds = 0.93;
  prediction.drawOdds = 2.40;
  prediction.awayOdds = 3.60;
  prediction.fractionalOdds = true;

  const std::vector<octopusui::FixturePrediction> one{prediction};
  const auto picks = octopusui::bestPicks(one, 1);
  REQUIRE(picks.size() == 1);
  CHECK(picks[0].odds == 0.93);
  CHECK(std::fabs(picks[0].decimalOdds - 1.93) < 1e-12);
  CHECK(std::fabs(picks[0].expectedValue - (0.60 * 1.93 - 1.0)) < 1e-12);
}

DROGON_TEST(BestPicksRankValueAndProbability)
{
  std::vector<octopusui::FixturePrediction> predictions(4);

  // A: predicted home win with negative value.
  predictions[0].index = 0;
  predictions[0].homeName = "ALPHA";
  predictions[0].awayName = "BETA";
  predictions[0].primary = 1;
  predictions[0].pHome = 0.50;
  predictions[0].pDraw = 0.30;
  predictions[0].pAway = 0.20;
  predictions[0].homeOdds = 1.80; // EV -0.10 -> score -0.05
  predictions[0].drawOdds = 4.00;
  predictions[0].awayOdds = 8.00;

  // B: predicted home win, a likely favourite with a modest edge.
  predictions[1].index = 1;
  predictions[1].homeName = "GAMMA";
  predictions[1].awayName = "DELTA";
  predictions[1].primary = 1;
  predictions[1].pHome = 0.60;
  predictions[1].pDraw = 0.25;
  predictions[1].pAway = 0.15;
  predictions[1].homeOdds = 1.90; // EV +0.14 -> score 0.084
  predictions[1].drawOdds = 3.50;
  predictions[1].awayOdds = 7.00;

  // C: predicted home win long shot. Its EV (+0.20) beats B's, but its
  // probability is too low to outrank B.
  predictions[2].index = 2;
  predictions[2].homeName = "EPSILON";
  predictions[2].awayName = "ZETA";
  predictions[2].primary = 1;
  predictions[2].pHome = 0.10;
  predictions[2].pDraw = 0.20;
  predictions[2].pAway = 0.70;
  predictions[2].homeOdds = 12.00; // EV +0.20 -> score 0.02
  predictions[2].drawOdds = 4.00;
  predictions[2].awayOdds = 1.20;

  // D: predicted away win with a small, marginal edge.
  predictions[3].index = 3;
  predictions[3].homeName = "ETA";
  predictions[3].awayName = "THETA";
  predictions[3].primary = 3;
  predictions[3].pHome = 0.40;
  predictions[3].pDraw = 0.30;
  predictions[3].pAway = 0.30;
  predictions[3].homeOdds = 2.50;
  predictions[3].drawOdds = 3.20;
  predictions[3].awayOdds = 3.50; // EV +0.05 -> score 0.015

  const auto picks = octopusui::bestPicks(predictions, 3);
  REQUIRE(picks.size() == 3);

  CHECK(picks[0].homeName == "GAMMA");
  CHECK(picks[0].outcome == 1);
  CHECK(picks[1].homeName == "EPSILON");
  CHECK(picks[1].outcome == 1);
  CHECK(picks[2].homeName == "ETA");
  CHECK(picks[2].outcome == 3);
  CHECK(std::fabs(picks[2].expectedValue - 0.05) < 1e-12);

  // Every pick is the predicted outcome of its fixture.
  for (const auto &pick : picks)
  {
    REQUIRE(pick.fixtureIndex < predictions.size());
    CHECK(pick.outcome == predictions[pick.fixtureIndex].primary);
  }

  // Asking for fewer picks simply truncates the ranking.
  const auto topTwo = octopusui::bestPicks(predictions, 2);
  REQUIRE(topTwo.size() == 2);
  CHECK(topTwo[0].homeName == "GAMMA");
  CHECK(topTwo[1].homeName == "EPSILON");

  // No predictions, no picks.
  const auto none =
      octopusui::bestPicks(std::vector<octopusui::FixturePrediction>{}, 3);
  CHECK(none.empty());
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
