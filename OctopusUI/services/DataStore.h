#pragma once

/**
  OctopusUI - the file backed data store.

  There is no database. Everything lives in the data directory as CSV files
  that the rest of the Octopus tooling already understands:

      <League>_teams.csv        name,id map (input for the team drop downs)
      <League>_train.csv        labelled rows (7 features + result 1/2/3)
      <League>_predict.csv      pending fixtures (7 features, no result yet)
      <League>_predictions.csv  the output of the last prediction run
      <League>.model            the trained model

  The pending fixture file is the hand-off point to the prediction pipeline: it
  is written in exactly the format `octopus predict --fixtures` expects, so the
  CLI (or any other watcher) can pick it up unchanged.
*/

#include <cstddef>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "octopus/FixtureIO.h"
#include "octopus/Report.h"
#include "octopus/TeamMap.h"
#include "octopus/Types.h"

namespace octopusui
{
  /// A team of a league.
  struct TeamInfo
  {
    int id = 0;
    std::string name;    ///< as written in the team map, e.g. "REAL_MADRID"
    std::string display; ///< human friendly, e.g. "Real Madrid"
  };

  /// A pending fixture (no result yet).
  struct FixtureInfo
  {
    std::size_t index = 0; ///< position in the pending file
    octopus::FeatureVector features{};
    int homeId = 0;
    int awayId = 0;
    std::string homeName;
    std::string awayName;
  };

  /// A finished match, i.e. one row of the training file.
  struct TrainingRow
  {
    std::size_t index = 0;
    octopus::FeatureVector features{};
    int result = 0; ///< 1 home, 2 draw, 3 away
    int homeId = 0;
    int awayId = 0;
    std::string homeName;
    std::string awayName;
  };

  /// A window of the training file plus the total number of rows.
  struct TrainingPage
  {
    std::size_t total = 0;
    std::vector<TrainingRow> rows;
  };

  /// Everything the UI shows about one league.
  struct LeagueInfo
  {
    std::string name;
    std::string teamsPath;
    std::string trainPath;
    std::string predictPath;
    std::string modelPath;
    std::string predictionsPath;
    std::string reportCsvPath;
    std::string reportJsonPath;
    std::size_t teamCount = 0;
    std::size_t trainRows = 0;
    std::size_t pending = 0;
    bool hasModel = false;
  };

  /// The outcome of one predicted fixture.
  struct FixturePrediction
  {
    std::size_t index = 0;
    std::string homeName;
    std::string awayName;
    uint8_t primary = 0; ///< 1 home, 2 draw, 3 away
    double pHome = 0.0;
    double pDraw = 0.0;
    double pAway = 0.0;
    double homeOdds = 0.0; ///< the odds exactly as stored in the fixture file
    double drawOdds = 0.0;
    double awayOdds = 0.0;
    /// True when the league stores fractional (UK) odds, e.g. 0.93 rather than
    /// the decimal 1.93. The bundled real-league files do; the sample does not.
    bool fractionalOdds = false;
    std::string hedge; ///< "12", "13", "23" or empty
  };

  /// One recommended bet: an outcome of a predicted fixture.
  struct BestPick
  {
    std::size_t fixtureIndex = 0; ///< index of the fixture in the pending file
    std::string homeName;
    std::string awayName;
    int outcome = 0;         ///< 1 home, 2 draw, 3 away
    double probability = 0.0;
    double odds = 0.0;        ///< the odds exactly as stored in the fixture file
    double decimalOdds = 0.0; ///< payout odds used for the value (1 + odds if fractional)
    double expectedValue = 0.0; ///< expected profit per unit staked: p * decimalOdds - 1
    double score = 0.0;      ///< same ranking value as expectedValue
  };

  /// Rank the best `count` predictions of a league.
  ///
  /// Rank only each fixture's predicted outcome when its expected profit per
  /// unit staked (`p * decimalOdds - 1`) is positive. Fractional odds are
  /// converted to decimal (`odds + 1`) before value is computed.
  std::vector<BestPick> bestPicks(const std::vector<FixturePrediction> &predictions,
                                  std::size_t count = 3);

  /// Result of a training run.
  struct TrainReport
  {
    std::size_t samples = 0;
    std::size_t validationSamples = 0;
    double accuracy = 0.0;
    double marketAccuracy = 0.0;
    double modelLogLoss = 0.0;
    double marketLogLoss = 0.0;
    double modelBrier = 0.0;
    double marketBrier = 0.0;
    double drawRecall = 0.0;
    double baselineAccuracy = 0.0;
    double baselineLogLoss = 0.0;
    double baselineDrawRecall = 0.0;
    double temperature = 1.0;
    std::string modelPath;
  };

  class DataStore
  {
  public:
    explicit DataStore(std::string dataDir);

    const std::string &dataDir() const { return m_dataDir; }

    /// All leagues found in the data directory (one per <League>_teams.csv).
    std::vector<LeagueInfo> leagues() const;

    /// Summary for one league. Throws std::runtime_error when unknown.
    LeagueInfo leagueInfo(const std::string &league) const;

    /// The teams of a league, ordered by id.
    std::vector<TeamInfo> teams(const std::string &league) const;

    /// The pending fixtures of a league, in file order.
    std::vector<FixtureInfo> pendingFixtures(const std::string &league) const;

    /// A window of the training rows, newest last.
    TrainingPage trainingRows(const std::string &league,
                              std::size_t limit,
                              std::size_t offset) const;

    /// Add a pending fixture. Throws std::runtime_error on invalid input.
    FixtureInfo addFixture(const std::string &league, const octopus::FeatureVector &features);

    /// Change the odds of a pending fixture. Only the supplied odds are
    /// changed; absent values keep the price already in the file. Throws
    /// std::runtime_error on an invalid index or non-positive odds.
    FixtureInfo updateFixtureOdds(const std::string &league,
                                  std::size_t index,
                                  std::optional<double> homeOdds,
                                  std::optional<double> drawOdds,
                                  std::optional<double> awayOdds);

    /// Drop a pending fixture.
    void removeFixture(const std::string &league, std::size_t index);

    /// Append a finished match to <League>_train.csv.
    TrainingRow appendTrainingRow(const std::string &league,
                                  const octopus::FeatureVector &features,
                                  int result);

    /// Record the result of a pending fixture: the row moves from the pending
    /// file into <League>_train.csv.
    TrainingRow recordResult(const std::string &league, std::size_t index, int result);

    /// Train <League>.model from <League>_train.csv.
    TrainReport trainModel(const std::string &league);

    /// Predict every pending fixture with <League>.model and write the result
    /// to <League>_predictions.csv.
    std::vector<FixturePrediction> runPrediction(const std::string &league, double hedgeMargin);

    /// Build derived reports (value, upsets, chronological validation and
    /// team accuracy) and write <League>_report.csv/.json. When `useModelState`
    /// is true the saved model's ratings/form are used for pending fixtures;
    /// otherwise the model is retrained on all finished rows first.
    octopus::LeagueReport buildReport(const std::string &league,
                                      double upsetMinProbability = 0.30,
                                      double upsetMinGap = 0.10,
                                      std::size_t maxPicks = 3,
                                      std::size_t maxUpsets = 10,
                                      bool useModelState = true);

  private:
    struct LeaguePaths
    {
      std::string teams;
      std::string train;
      std::string predict;
      std::string model;
      std::string predictions;
      std::string reportCsv;
      std::string reportJson;
    };

    struct PendingFile
    {
      std::vector<std::string> lines;     ///< every line, verbatim
      std::vector<std::size_t> dataLines; ///< indices of the fixture rows
      std::vector<octopus::FeatureVector> features;
    };

    LeaguePaths pathsFor(const std::string &league) const;
    std::vector<TeamInfo> parseTeamFile(const std::string &path) const;
    octopus::TeamMap loadTeamMap(const std::string &path) const;
    PendingFile readPending(const std::string &path, const octopus::TeamMap &teamMap) const;
    void writePending(const std::string &path, const PendingFile &file) const;
    std::vector<TrainingRow> readTraining(const std::string &path, const octopus::TeamMap &teamMap) const;

    mutable std::mutex m_mutex;
    std::string m_dataDir;
  };

  /// "REAL_MADRID" -> "Real Madrid". Short all-caps tokens (FC, AC, SV, ...)
  /// are kept as they are.
  std::string displayName(const std::string &rawName);
} // namespace octopusui
