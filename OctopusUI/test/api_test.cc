/**
  HTTP level tests.

  These tests talk to a real drogon server over a socket. They are the
  guard against the silent failure mode of this project: when the drogon
  headers and the drogon library do not match, every route is dropped and
  the server answers with a 404 instead of the JSON the front end expects.
*/

#include <drogon/drogon.h>
#include <drogon/drogon_test.h>

#include <string>

#include "test_env.h"

using octopusui::test::HttpReply;
using octopusui::test::TempLeague;

namespace
{
  const char *fixtureJson =
      "{\"homeId\":1,\"awayId\":2,\"homePos\":3,\"homeOdds\":1.90,"
      "\"drawOdds\":3.50,\"awayOdds\":4.20,\"awayPos\":5}";
} // namespace

DROGON_TEST(ApiRoutesAreRegistered)
{
  // The route table has to contain the API. When it is empty every request
  // is answered with a 404 and the front end is empty.
  const auto routes = drogon::app().getHandlersInfo();
  REQUIRE(routes.size() >= 10);

  bool found = false;
  for (const auto &route : routes)
  {
    if (std::get<0>(route) == "/api/leagues")
      found = true;
  }
  CHECK(found);
}

DROGON_TEST(ApiLeaguesAreListed)
{
  TempLeague league;

  const auto reply = octopusui::test::get("/api/leagues");
  CHECK(reply.result == drogon::ReqResult::Ok);
  CHECK(reply.status == drogon::k200OK);
  REQUIRE(reply.hasJson);
  REQUIRE(reply.json["leagues"].isArray());

  bool found = false;
  for (const auto &entry : reply.json["leagues"])
  {
    if (entry["name"].asString() == league.name())
    {
      found = true;
      CHECK(entry["teamCount"].asInt() == 2);
      CHECK(entry["trainRows"].asInt() == 5);
      CHECK(entry["pending"].asInt() == 0);
      CHECK(entry["hasModel"].asBool() == false);
    }
  }
  CHECK(found);
}

DROGON_TEST(ApiTeamsAreListed)
{
  TempLeague league;

  const auto reply =
      octopusui::test::get("/api/leagues/" + league.name() + "/teams");
  CHECK(reply.result == drogon::ReqResult::Ok);
  CHECK(reply.status == drogon::k200OK);
  REQUIRE(reply.hasJson);
  REQUIRE(reply.json["teams"].size() == 2);
  CHECK(reply.json["teams"][0]["id"].asInt() == 1);
  CHECK(reply.json["teams"][0]["name"].asString() == "ALPHA");
  CHECK(reply.json["teams"][0]["display"].asString() == "Alpha");
  CHECK(reply.json["teams"][1]["id"].asInt() == 2);
}

DROGON_TEST(ApiAddFixture)
{
  TempLeague league;

  const auto reply =
      octopusui::test::post("/api/leagues/" + league.name() + "/fixtures", fixtureJson);
  CHECK(reply.result == drogon::ReqResult::Ok);
  CHECK(reply.status == drogon::k200OK);
  REQUIRE(reply.hasJson);
  REQUIRE(reply.json["fixture"].isObject());
  CHECK(reply.json["fixture"]["index"].asInt() == 0);
  CHECK(reply.json["fixture"]["home"].asString() == "ALPHA");
  CHECK(reply.json["fixture"]["away"].asString() == "BETA");
  CHECK(reply.json["fixture"]["homeOdds"].asDouble() > 1.89);
  CHECK(reply.json["fixture"]["homeOdds"].asDouble() < 1.91);

  // The fixture has to be in the pending file, in the format the CLI reads.
  const auto pending = league.read("_predict.csv");
  CHECK(pending.find("1,3,1.9,3.5,4.2,5,2") != std::string::npos);

  // And it has to be listed again.
  const auto listed =
      octopusui::test::get("/api/leagues/" + league.name() + "/fixtures");
  CHECK(listed.status == drogon::k200OK);
  REQUIRE(listed.hasJson);
  CHECK(listed.json["fixtures"].size() == 1);
  CHECK(listed.json["fixtures"][0]["home"].asString() == "ALPHA");
}

DROGON_TEST(ApiDeleteFixture)
{
  TempLeague league;

  octopusui::test::post("/api/leagues/" + league.name() + "/fixtures", fixtureJson);
  octopusui::test::post("/api/leagues/" + league.name() + "/fixtures", fixtureJson);

  const auto deleted =
      octopusui::test::del("/api/leagues/" + league.name() + "/fixtures/0");
  CHECK(deleted.result == drogon::ReqResult::Ok);
  CHECK(deleted.status == drogon::k200OK);

  const auto listed =
      octopusui::test::get("/api/leagues/" + league.name() + "/fixtures");
  REQUIRE(listed.hasJson);
  CHECK(listed.json["fixtures"].size() == 1);
}

DROGON_TEST(ApiRecordResult)
{
  TempLeague league;

  octopusui::test::post("/api/leagues/" + league.name() + "/fixtures", fixtureJson);

  const auto reply = octopusui::test::post(
      "/api/leagues/" + league.name() + "/results", "{\"index\":0,\"result\":1}");
  CHECK(reply.result == drogon::ReqResult::Ok);
  CHECK(reply.status == drogon::k200OK);
  REQUIRE(reply.hasJson);
  REQUIRE(reply.json["row"].isObject());
  CHECK(reply.json["row"]["result"].asInt() == 1);
  CHECK(reply.json["row"]["home"].asString() == "ALPHA");

  // The fixture left the pending file and landed in the training file.
  const auto pending = league.read("_predict.csv");
  CHECK(pending.find("1,3,1.9,3.5,4.2,5,2") == std::string::npos);

  const auto train = league.read("_train.csv");
  CHECK(train.find("1,3,1.9,3.5,4.2,5,2,1") != std::string::npos);

  const auto listed =
      octopusui::test::get("/api/leagues/" + league.name() + "/fixtures");
  REQUIRE(listed.hasJson);
  CHECK(listed.json["fixtures"].size() == 0);
}

DROGON_TEST(ApiManualResult)
{
  TempLeague league;

  const auto reply = octopusui::test::post(
      "/api/leagues/" + league.name() + "/results/manual",
      "{\"homeId\":2,\"awayId\":1,\"homePos\":4,\"homeOdds\":5.00,\"drawOdds\":3.50,"
      "\"awayOdds\":1.80,\"awayPos\":6,\"result\":3}");
  CHECK(reply.result == drogon::ReqResult::Ok);
  CHECK(reply.status == drogon::k200OK);
  REQUIRE(reply.hasJson);
  CHECK(reply.json["row"]["result"].asInt() == 3);
  CHECK(reply.json["row"]["home"].asString() == "BETA");

  const auto train = league.read("_train.csv");
  CHECK(train.find("2,4,5,3.5,1.8,6,1,3") != std::string::npos);
}

DROGON_TEST(ApiTrainingIsListed)
{
  TempLeague league;

  const auto reply =
      octopusui::test::get("/api/leagues/" + league.name() + "/training?limit=2");
  CHECK(reply.result == drogon::ReqResult::Ok);
  CHECK(reply.status == drogon::k200OK);
  REQUIRE(reply.hasJson);
  CHECK(reply.json["total"].asInt() == 5);
  CHECK(reply.json["rows"].size() == 2);
  CHECK(reply.json["rows"][0]["home"].asString() == "ALPHA");
}

DROGON_TEST(ApiTrainAndPredict)
{
  TempLeague league;

  octopusui::test::post("/api/leagues/" + league.name() + "/fixtures", fixtureJson);

  const auto trained =
      octopusui::test::post("/api/leagues/" + league.name() + "/train", "{}");
  CHECK(trained.result == drogon::ReqResult::Ok);
  CHECK(trained.status == drogon::k200OK);
  REQUIRE(trained.hasJson);
  CHECK(trained.json["samples"].asInt() == 5);
  CHECK(league.exists(".model"));

  const auto predicted =
      octopusui::test::post("/api/leagues/" + league.name() + "/predict", "{\"hedge\":0.1}");
  CHECK(predicted.result == drogon::ReqResult::Ok);
  CHECK(predicted.status == drogon::k200OK);
  REQUIRE(predicted.hasJson);
  REQUIRE(predicted.json["predictions"].size() == 1);
  CHECK(predicted.json["predictions"][0]["home"].asString() == "ALPHA");
  CHECK(predicted.json["predictions"][0]["result"].asInt() >= 1);
  CHECK(predicted.json["predictions"][0]["result"].asInt() <= 3);

  REQUIRE(predicted.json["bestPicks"].size() == 1);
  const Json::Value &pick = predicted.json["bestPicks"][0];
  CHECK(pick["rank"].asInt() == 1);
  CHECK(pick["home"].asString() == "ALPHA");
  // The pick has to be the prediction, not another outcome of the fixture.
  CHECK(pick["outcome"].asInt() == predicted.json["predictions"][0]["result"].asInt());
  CHECK(pick["probability"].asDouble() > 0.0);
  CHECK(pick["odds"].asDouble() > 0.0);
  CHECK(pick["expectedValue"].asDouble() ==
        pick["probability"].asDouble() * pick["odds"].asDouble() - 1.0);

  const auto written = league.read("_predictions.csv");
  CHECK(written.find("1,3,1.9,3.5,4.2,5,2") != std::string::npos);
}

DROGON_TEST(ApiErrors)
{
  TempLeague league;

  // An unknown league is an error, not an empty list.
  const auto unknown = octopusui::test::get("/api/leagues/Nope/teams");
  CHECK(unknown.status == drogon::k400BadRequest);
  REQUIRE(unknown.hasJson);
  CHECK(unknown.json["error"].asString() == "unknown league 'Nope'");

  // A body that is not JSON.
  const auto notJson = octopusui::test::post(
      "/api/leagues/" + league.name() + "/fixtures", "this is not json");
  CHECK(notJson.status == drogon::k400BadRequest);

  // A missing field.
  const auto missing = octopusui::test::post(
      "/api/leagues/" + league.name() + "/fixtures", "{\"homeId\":1}");
  CHECK(missing.status == drogon::k400BadRequest);
  REQUIRE(missing.hasJson);
  CHECK(missing.json["error"].asString() == "'awayId' is missing");

  // A result that is not 1, 2 or 3.
  octopusui::test::post("/api/leagues/" + league.name() + "/fixtures", fixtureJson);
  const auto badResult = octopusui::test::post(
      "/api/leagues/" + league.name() + "/results", "{\"index\":0,\"result\":9}");
  CHECK(badResult.status == drogon::k400BadRequest);
  REQUIRE(badResult.hasJson);
  CHECK(badResult.json["error"].asString() ==
        "the result has to be 1 (home), 2 (draw) or 3 (away)");

  // A fixture that does not exist.
  const auto noFixture = octopusui::test::post(
      "/api/leagues/" + league.name() + "/results", "{\"index\":99,\"result\":1}");
  CHECK(noFixture.status == drogon::k400BadRequest);
  REQUIRE(noFixture.hasJson);
  CHECK(noFixture.json["error"].asString() == "no such fixture (index 99)");
}
