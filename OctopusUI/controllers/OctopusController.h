#pragma once

/**
  OctopusUI - the JSON API.

  Everything the front end needs is served from here. There is no database:
  the endpoints read and write the CSV files in the data directory.

      GET    /api/leagues                        list the available leagues
      GET    /api/leagues/{league}/teams         the teams of a league
      GET    /api/leagues/{league}/fixtures      the pending fixtures
      POST   /api/leagues/{league}/fixtures      add a pending fixture
      PUT    /api/leagues/{league}/fixtures/{i}  edit the odds of a pending fixture
      DELETE /api/leagues/{league}/fixtures/{i}  drop a pending fixture
      POST   /api/leagues/{league}/results       record the result of a fixture
      POST   /api/leagues/{league}/results/manual  append a finished match
      GET    /api/leagues/{league}/training      rows of the training file
      POST   /api/leagues/{league}/train         train the league model
      POST   /api/leagues/{league}/predict       predict the pending fixtures
*/

#include <drogon/HttpController.h>

#include <string>

namespace octopusui
{
  class OctopusController : public drogon::HttpController<OctopusController>
  {
  public:
    METHOD_LIST_BEGIN
    ADD_METHOD_TO(OctopusController::listLeagues, "/api/leagues", drogon::Get);
    ADD_METHOD_TO(OctopusController::listTeams, "/api/leagues/{league}/teams", drogon::Get);
    ADD_METHOD_TO(OctopusController::listFixtures, "/api/leagues/{league}/fixtures", drogon::Get);
    ADD_METHOD_TO(OctopusController::addFixture, "/api/leagues/{league}/fixtures", drogon::Post);
    ADD_METHOD_TO(OctopusController::updateFixtureOdds, "/api/leagues/{league}/fixtures/{index}", drogon::Put);
    ADD_METHOD_TO(OctopusController::updateFixtureOdds, "/api/leagues/{league}/fixtures/{index}", drogon::Patch);
    ADD_METHOD_TO(OctopusController::deleteFixture, "/api/leagues/{league}/fixtures/{index}", drogon::Delete);
    ADD_METHOD_TO(OctopusController::recordResult, "/api/leagues/{league}/results", drogon::Post);
    ADD_METHOD_TO(OctopusController::addManualResult, "/api/leagues/{league}/results/manual", drogon::Post);
    ADD_METHOD_TO(OctopusController::listTraining, "/api/leagues/{league}/training", drogon::Get);
    ADD_METHOD_TO(OctopusController::trainModel, "/api/leagues/{league}/train", drogon::Post);
    ADD_METHOD_TO(OctopusController::runPrediction, "/api/leagues/{league}/predict", drogon::Post);
    ADD_METHOD_TO(OctopusController::buildReport, "/api/leagues/{league}/report", drogon::Post);
    ADD_METHOD_TO(OctopusController::getReport, "/api/leagues/{league}/report", drogon::Get);
    METHOD_LIST_END

    void listLeagues(const drogon::HttpRequestPtr &req,
                     std::function<void(const drogon::HttpResponsePtr &)> &&callback);

    void listTeams(const drogon::HttpRequestPtr &req,
                   std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                   std::string league);

    void listFixtures(const drogon::HttpRequestPtr &req,
                      std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                      std::string league);

    void addFixture(const drogon::HttpRequestPtr &req,
                    std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                    std::string league);

    void updateFixtureOdds(const drogon::HttpRequestPtr &req,
                           std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                           std::string league,
                           int index);

    void deleteFixture(const drogon::HttpRequestPtr &req,
                       std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                       std::string league,
                       int index);

    void recordResult(const drogon::HttpRequestPtr &req,
                      std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                      std::string league);

    void addManualResult(const drogon::HttpRequestPtr &req,
                         std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                         std::string league);

    void listTraining(const drogon::HttpRequestPtr &req,
                      std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                      std::string league);

    void trainModel(const drogon::HttpRequestPtr &req,
                    std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                    std::string league);

    void runPrediction(const drogon::HttpRequestPtr &req,
                       std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                       std::string league);

    void buildReport(const drogon::HttpRequestPtr &req,
                     std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                     std::string league);

    void getReport(const drogon::HttpRequestPtr &req,
                   std::function<void(const drogon::HttpResponsePtr &)> &&callback,
                   std::string league);
  };
} // namespace octopusui
