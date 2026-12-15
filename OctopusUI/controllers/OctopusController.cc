#include "OctopusController.h"

#include <json/json.h>

#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

#include "octopus/Types.h"
#include "services/AppPaths.h"
#include "services/DataStore.h"

namespace octopusui
{
  namespace
  {
    /// The single, process wide store. It is created on first use so the
    /// resolved data directory is the one chosen at start up.
    DataStore &store()
    {
      static DataStore instance(appPaths().dataDir);
      return instance;
    }

    drogon::HttpResponsePtr jsonError(const std::string &message,
                                      drogon::HttpStatusCode code = drogon::k400BadRequest)
    {
      Json::Value body;
      body["error"] = message;
      auto response = drogon::HttpResponse::newHttpJsonResponse(body);
      response->setStatusCode(code);
      return response;
    }

    Json::Value fixtureJson(const FixtureInfo &fixture)
    {
      Json::Value value;
      value["index"] = static_cast<Json::UInt64>(fixture.index);
      value["homeId"] = fixture.homeId;
      value["awayId"] = fixture.awayId;
      value["home"] = fixture.homeName;
      value["away"] = fixture.awayName;
      value["homePos"] = fixture.features[octopus::kHomePosition];
      value["homeOdds"] = fixture.features[octopus::kHomeOdds];
      value["drawOdds"] = fixture.features[octopus::kDrawOdds];
      value["awayOdds"] = fixture.features[octopus::kAwayOdds];
      value["awayPos"] = fixture.features[octopus::kAwayPosition];
      return value;
    }

    Json::Value trainingJson(const TrainingRow &row)
    {
      Json::Value value;
      value["index"] = static_cast<Json::UInt64>(row.index);
      value["homeId"] = row.homeId;
      value["awayId"] = row.awayId;
      value["home"] = row.homeName;
      value["away"] = row.awayName;
      value["homePos"] = row.features[octopus::kHomePosition];
      value["homeOdds"] = row.features[octopus::kHomeOdds];
      value["drawOdds"] = row.features[octopus::kDrawOdds];
      value["awayOdds"] = row.features[octopus::kAwayOdds];
      value["awayPos"] = row.features[octopus::kAwayPosition];
      value["result"] = row.result;
      return value;
    }

    /// Read a number from a JSON object. Both numbers and numeric strings are
    /// accepted so the front end can post what the user typed.
    bool readNumber(const Json::Value &body, const char *key, double &out, std::string &error)
    {
      if (!body.isMember(key))
      {
        error = std::string("'") + key + "' is missing";
        return false;
      }
      const Json::Value &value = body[key];
      if (value.isNumeric())
      {
        out = value.asDouble();
        return true;
      }
      if (value.isString())
      {
        try
        {
          std::size_t used = 0;
          const std::string text = value.asString();
          out = std::stod(text, &used);
          if (used != text.size())
            throw std::invalid_argument("trailing characters");
          return true;
        }
        catch (const std::exception &)
        {
          error = std::string("'") + key + "' is not a number";
          return false;
        }
      }
      error = std::string("'") + key + "' is not a number";
      return false;
    }

    bool readInt(const Json::Value &body, const char *key, int &out, std::string &error)
    {
      double value = 0.0;
      if (!readNumber(body, key, value, error))
        return false;
      out = static_cast<int>(value);
      return true;
    }

    /// Build the 7 feature vector from a JSON body.
    bool readFeatures(const Json::Value &body,
                      octopus::FeatureVector &features,
                      std::string &error)
    {
      int homeId = 0;
      int awayId = 0;
      if (!readInt(body, "homeId", homeId, error))
        return false;
      if (!readInt(body, "awayId", awayId, error))
        return false;

      features[octopus::kHomeTeam] = homeId;
      features[octopus::kAwayTeam] = awayId;

      if (!readNumber(body, "homePos", features[octopus::kHomePosition], error))
        return false;
      if (!readNumber(body, "homeOdds", features[octopus::kHomeOdds], error))
        return false;
      if (!readNumber(body, "drawOdds", features[octopus::kDrawOdds], error))
        return false;
      if (!readNumber(body, "awayOdds", features[octopus::kAwayOdds], error))
        return false;
      if (!readNumber(body, "awayPos", features[octopus::kAwayPosition], error))
        return false;
      return true;
    }

    Json::Value reportJson(const octopus::LeagueReport &report)
    {
      Json::Value body;
      Json::CharReaderBuilder builder;
      std::istringstream input(octopus::reportToJson(report));
      std::string errors;
      if (!Json::parseFromStream(builder, input, &body, &errors))
        throw std::runtime_error("could not serialise report: " + errors);

      const auto info = store().leagueInfo(report.league);
      body["paths"] = Json::Value(Json::objectValue);
      body["paths"]["csv"] = info.reportCsvPath;
      body["paths"]["json"] = info.reportJsonPath;
      return body;
    }

    /// Wrap a handler body so that every exception becomes a JSON error.
    template <typename Function>
    void handle(const std::function<void(const drogon::HttpResponsePtr &)> &callback,
                Function &&body)
    {
      try
      {
        body();
      }
      catch (const std::exception &ex)
      {
        callback(jsonError(ex.what()));
      }
    }
  } // namespace

  void OctopusController::listLeagues(const drogon::HttpRequestPtr & /*req*/,
                                      std::function<void(const drogon::HttpResponsePtr &)> &&callback)
  {
    handle(callback, [&]()
           {
      Json::Value body;
      body["dataDir"] = store().dataDir();
      Json::Value leagues(Json::arrayValue);
      for (const auto &league : store().leagues())
      {
        Json::Value entry;
        entry["name"] = league.name;
        entry["teamCount"] = static_cast<Json::UInt64>(league.teamCount);
        entry["trainRows"] = static_cast<Json::UInt64>(league.trainRows);
        entry["pending"] = static_cast<Json::UInt64>(league.pending);
        entry["hasModel"] = league.hasModel;
        entry["teamsPath"] = league.teamsPath;
        entry["trainPath"] = league.trainPath;
        entry["predictPath"] = league.predictPath;
        entry["modelPath"] = league.modelPath;
        entry["predictionsPath"] = league.predictionsPath;
        entry["reportCsvPath"] = league.reportCsvPath;
        entry["reportJsonPath"] = league.reportJsonPath;
        leagues.append(entry);
      }
      body["leagues"] = leagues;
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }

  void OctopusController::listTeams(const drogon::HttpRequestPtr & /*req*/,
                                    std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                    std::string league)
  {
    handle(callback, [&]()
           {
      Json::Value body;
      Json::Value teams(Json::arrayValue);
      for (const auto &team : store().teams(league))
      {
        Json::Value entry;
        entry["id"] = team.id;
        entry["name"] = team.name;
        entry["display"] = team.display;
        teams.append(entry);
      }
      body["teams"] = teams;
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }

  void OctopusController::listFixtures(const drogon::HttpRequestPtr & /*req*/,
                                       std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                       std::string league)
  {
    handle(callback, [&]()
           {
      Json::Value body;
      Json::Value fixtures(Json::arrayValue);
      for (const auto &fixture : store().pendingFixtures(league))
        fixtures.append(fixtureJson(fixture));
      body["fixtures"] = fixtures;
      body["path"] = store().leagueInfo(league).predictPath;
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }

  void OctopusController::addFixture(const drogon::HttpRequestPtr &req,
                                     std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                     std::string league)
  {
    handle(callback, [&]()
           {
      const auto json = req->getJsonObject();
      if (!json)
      {
        callback(jsonError("the request body has to be a JSON object"));
        return;
      }

      octopus::FeatureVector features{};
      std::string error;
      if (!readFeatures(*json, features, error))
      {
        callback(jsonError(error));
        return;
      }

      const auto fixture = store().addFixture(league, features);
      Json::Value body;
      body["fixture"] = fixtureJson(fixture);
      body["path"] = store().leagueInfo(league).predictPath;
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }

  void OctopusController::updateFixtureOdds(const drogon::HttpRequestPtr &req,
                                            std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                            std::string league,
                                            int index)
  {
    handle(callback, [&]()
           {
      if (index < 0)
      {
        callback(jsonError("the fixture index has to be positive"));
        return;
      }

      const auto json = req->getJsonObject();
      if (!json)
      {
        callback(jsonError("the request body has to be a JSON object"));
        return;
      }

      // Only the three prices can change. Teams and positions would need a
      // different workflow (a new fixture), so they are deliberately ignored.
      std::optional<double> homeOdds;
      std::optional<double> drawOdds;
      std::optional<double> awayOdds;
      std::string error;
      double value = 0.0;
      if (json->isMember("homeOdds"))
      {
        if (!readNumber(*json, "homeOdds", value, error))
        {
          callback(jsonError(error));
          return;
        }
        homeOdds = value;
      }
      if (json->isMember("drawOdds"))
      {
        if (!readNumber(*json, "drawOdds", value, error))
        {
          callback(jsonError(error));
          return;
        }
        drawOdds = value;
      }
      if (json->isMember("awayOdds"))
      {
        if (!readNumber(*json, "awayOdds", value, error))
        {
          callback(jsonError(error));
          return;
        }
        awayOdds = value;
      }

      if (!homeOdds && !drawOdds && !awayOdds)
      {
        callback(jsonError("at least one of 'homeOdds', 'drawOdds' or 'awayOdds' is required"));
        return;
      }

      const auto fixture = store().updateFixtureOdds(
          league, static_cast<std::size_t>(index), homeOdds, drawOdds, awayOdds);
      Json::Value body;
      body["fixture"] = fixtureJson(fixture);
      body["path"] = store().leagueInfo(league).predictPath;
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }

  void OctopusController::deleteFixture(const drogon::HttpRequestPtr & /*req*/,
                                        std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                        std::string league,
                                        int index)
  {
    handle(callback, [&]()
           {
      if (index < 0)
      {
        callback(jsonError("the fixture index has to be positive"));
        return;
      }
      store().removeFixture(league, static_cast<std::size_t>(index));
      Json::Value body;
      body["ok"] = true;
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }

  void OctopusController::recordResult(const drogon::HttpRequestPtr &req,
                                       std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                       std::string league)
  {
    handle(callback, [&]()
           {
      const auto json = req->getJsonObject();
      if (!json)
      {
        callback(jsonError("the request body has to be a JSON object"));
        return;
      }

      std::string error;
      int index = 0;
      if (!readInt(*json, "index", index, error))
      {
        callback(jsonError(error));
        return;
      }
      int result = 0;
      if (!readInt(*json, "result", result, error))
      {
        callback(jsonError(error));
        return;
      }
      if (index < 0)
      {
        callback(jsonError("the fixture index has to be positive"));
        return;
      }

      const auto row = store().recordResult(league, static_cast<std::size_t>(index), result);
      Json::Value body;
      body["row"] = trainingJson(row);
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }

  void OctopusController::addManualResult(const drogon::HttpRequestPtr &req,
                                          std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                          std::string league)
  {
    handle(callback, [&]()
           {
      const auto json = req->getJsonObject();
      if (!json)
      {
        callback(jsonError("the request body has to be a JSON object"));
        return;
      }

      octopus::FeatureVector features{};
      std::string error;
      if (!readFeatures(*json, features, error))
      {
        callback(jsonError(error));
        return;
      }
      int result = 0;
      if (!readInt(*json, "result", result, error))
      {
        callback(jsonError(error));
        return;
      }

      const auto row = store().appendTrainingRow(league, features, result);
      Json::Value body;
      body["row"] = trainingJson(row);
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }

  void OctopusController::listTraining(const drogon::HttpRequestPtr &req,
                                       std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                       std::string league)
  {
    handle(callback, [&]()
           {
      std::size_t limit = 50;
      std::size_t offset = 0;
      if (const auto value = req->getParameter("limit"); !value.empty())
        limit = static_cast<std::size_t>(std::strtoul(value.c_str(), nullptr, 10));
      if (const auto value = req->getParameter("offset"); !value.empty())
        offset = static_cast<std::size_t>(std::strtoul(value.c_str(), nullptr, 10));

      const auto page = store().trainingRows(league, limit, offset);
      Json::Value body;
      body["total"] = static_cast<Json::UInt64>(page.total);
      Json::Value rows(Json::arrayValue);
      for (const auto &row : page.rows)
        rows.append(trainingJson(row));
      body["rows"] = rows;
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }

  void OctopusController::trainModel(const drogon::HttpRequestPtr & /*req*/,
                                     std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                     std::string league)
  {
    handle(callback, [&]()
           {
      const auto report = store().trainModel(league);
      Json::Value body;
      body["samples"] = static_cast<Json::UInt64>(report.samples);
      body["accuracy"] = report.accuracy;
      body["marketAccuracy"] = report.marketAccuracy;
      body["validationSamples"] = static_cast<Json::UInt64>(report.validationSamples);
      body["modelLogLoss"] = report.modelLogLoss;
      body["marketLogLoss"] = report.marketLogLoss;
      body["modelBrier"] = report.modelBrier;
      body["marketBrier"] = report.marketBrier;
      body["drawRecall"] = report.drawRecall;
      body["baselineAccuracy"] = report.baselineAccuracy;
      body["baselineLogLoss"] = report.baselineLogLoss;
      body["baselineDrawRecall"] = report.baselineDrawRecall;
      body["temperature"] = report.temperature;
      body["model"] = report.modelPath;
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }

  void OctopusController::runPrediction(const drogon::HttpRequestPtr &req,
                                        std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                        std::string league)
  {
    handle(callback, [&]()
           {
      double hedge = 0.1;
      if (const auto json = req->getJsonObject())
      {
        std::string error;
        double value = 0.0;
        if (json->isMember("hedge") && readNumber(*json, "hedge", value, error))
          hedge = value;
      }

      const auto predictions = store().runPrediction(league, hedge);
      Json::Value body;
      Json::Value list(Json::arrayValue);
      for (const auto &prediction : predictions)
      {
        Json::Value entry;
        entry["index"] = static_cast<Json::UInt64>(prediction.index);
        entry["home"] = prediction.homeName;
        entry["away"] = prediction.awayName;
        entry["result"] = static_cast<int>(prediction.primary);
        entry["probHome"] = prediction.pHome;
        entry["probDraw"] = prediction.pDraw;
        entry["probAway"] = prediction.pAway;
        entry["homeOdds"] = prediction.homeOdds;
        entry["drawOdds"] = prediction.drawOdds;
        entry["awayOdds"] = prediction.awayOdds;
        entry["fractionalOdds"] = prediction.fractionalOdds;
        entry["hedge"] = prediction.hedge;
        list.append(entry);
      }

      Json::Value picks(Json::arrayValue);
      int rank = 0;
      for (const auto &pick : bestPicks(predictions, 3))
      {
        Json::Value entry;
        entry["rank"] = ++rank;
        entry["index"] = static_cast<Json::UInt64>(pick.fixtureIndex);
        entry["home"] = pick.homeName;
        entry["away"] = pick.awayName;
        entry["outcome"] = pick.outcome;
        entry["probability"] = pick.probability;
        entry["odds"] = pick.odds;
        entry["decimalOdds"] = pick.decimalOdds;
        entry["expectedValue"] = pick.expectedValue;
        entry["score"] = pick.score;
        picks.append(entry);
      }

      body["predictions"] = list;
      body["bestPicks"] = picks;
      body["path"] = store().leagueInfo(league).predictionsPath;
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }

  void OctopusController::buildReport(const drogon::HttpRequestPtr &req,
                                      std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                      std::string league)
  {
    handle(callback, [&]()
           {
      double minProbability = 0.30;
      double minGap = 0.10;
      int maxPicks = 3;
      int maxUpsets = 10;
      bool useModelState = true;
      if (const auto json = req->getJsonObject())
      {
        std::string error;
        if (json->isMember("upsetMinProbability") &&
            readNumber(*json, "upsetMinProbability", minProbability, error))
        {
          // accepted
        }
        if (json->isMember("upsetMinGap") && readNumber(*json, "upsetMinGap", minGap, error))
        {
          // accepted
        }
        if (json->isMember("maxPicks") && readInt(*json, "maxPicks", maxPicks, error))
        {
          // accepted
        }
        if (json->isMember("maxUpsets") && readInt(*json, "maxUpsets", maxUpsets, error))
        {
          // accepted
        }
        if (json->isMember("useModelState"))
          useModelState = (*json)["useModelState"].asBool();
      }

      const auto report = store().buildReport(
          league, minProbability, minGap,
          static_cast<std::size_t>(std::max(0, maxPicks)),
          static_cast<std::size_t>(std::max(0, maxUpsets)), useModelState);
      callback(drogon::HttpResponse::newHttpJsonResponse(reportJson(report))); });
  }

  void OctopusController::getReport(const drogon::HttpRequestPtr & /*req*/,
                                    std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                                    std::string league)
  {
    handle(callback, [&]()
           {
      const auto info = store().leagueInfo(league);
      std::ifstream input(info.reportJsonPath);
      if (!input)
        throw std::runtime_error("no report for '" + league + "' - generate one first");
      std::ostringstream bufferStream;
      bufferStream << input.rdbuf();
      std::istringstream buffer(bufferStream.str());

      Json::Value body;
      Json::CharReaderBuilder builder;
      std::string errors;
      if (!Json::parseFromStream(builder, buffer, &body, &errors))
        throw std::runtime_error("could not read report: " + errors);
      body["paths"] = Json::Value(Json::objectValue);
      body["paths"]["csv"] = info.reportCsvPath;
      body["paths"]["json"] = info.reportJsonPath;
      callback(drogon::HttpResponse::newHttpJsonResponse(body)); });
  }
} // namespace octopusui
