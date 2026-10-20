/**
  Octopus - optional HTTP prediction server (phase 2).

  A small JSON API in front of the model, mirroring the useful parts of the
  original Windows service without any platform-specific code:

    GET  /health                 liveness probe
    GET  /models                 list loaded model names
    POST /predict?league=NAME    predict a batch of fixtures
    PUT  /fixtures               append labelled samples to the training file

  POST /predict body (either form is accepted):

    {"fixtures": [[h,hp,ho,do,ao,ap,a], ...]}
    {"fixtures": [{"homeTeam":..,"homePos":..,"homeOdds":..,"drawOdds":..,
                   "awayOdds":..,"awayPos":..,"awayTeam":..}, ...]}

  PUT /fixtures body:

    {"samples": [{"fixture":[7 numbers], "result":1}, ...]}

  Models are selected by name (query parameter / path). Rows land in the
  training file in the exact on-disk CSV format used by the CLI, so retraining
  is simply running `octopus train --data <that file>`.
*/

#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <rapidjson/document.h>
#include <rapidjson/error/en.h>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>

#include "server_http.hpp"

#include "octopus/Json.h"
#include "octopus/Log.h"
#include "octopus/Model.h"
#include "octopus/Predictor.h"
#include "octopus/StringUtil.h"
#include "octopus/TeamMap.h"
#include "octopus/Types.h"

using HttpServer = SimpleWeb::Server<SimpleWeb::HTTP>;

namespace
{
  constexpr const char *kVersion = "0.1.0";

  const struct
  {
    const char *name;
    std::size_t index;
  } kFeatureNames[] = {
      {"homeTeam", octopus::kHomeTeam},
      {"homePos", octopus::kHomePosition},
      {"homeOdds", octopus::kHomeOdds},
      {"drawOdds", octopus::kDrawOdds},
      {"awayOdds", octopus::kAwayOdds},
      {"awayPos", octopus::kAwayPosition},
      {"awayTeam", octopus::kAwayTeam},
  };

  struct ServerOptions
  {
    unsigned short port = 9001;
    std::string host = "0.0.0.0";
    double hedge = 0.0;
    std::string trainFile;
    std::string defaultModel = "default";
    std::vector<std::pair<std::string, std::string>> models; // name -> path
  };

  std::string readBody(const std::shared_ptr<HttpServer::Request> &request)
  {
    std::stringstream ss;
    ss << request->content.rdbuf();
    return ss.str();
  }

  void sendJson(const std::shared_ptr<HttpServer::Response> &response,
                SimpleWeb::StatusCode code, const std::string &body)
  {
    response->write(code, body, {{"Content-Type", "application/json"}});
  }

  void sendError(const std::shared_ptr<HttpServer::Response> &response,
                 SimpleWeb::StatusCode code, const std::string &message)
  {
    sendJson(response, code, "{\"error\":" + octopus::json::str(message) + "}");
  }

  // Extract a named numeric field from a fixture object.
  bool readNumberField(const rapidjson::Value &obj, const char *key, double &out, std::string &error)
  {
    auto it = obj.FindMember(key);
    if (it == obj.MemberEnd() || !it->value.IsNumber())
    {
      error = std::string("missing or non-numeric field '") + key + "'";
      return false;
    }
    out = it->value.GetDouble();
    return true;
  }

  bool parseFixtureJson(const rapidjson::Value &value, octopus::FeatureVector &out, std::string &error)
  {
    out = octopus::FeatureVector{};
    if (value.IsArray())
    {
      if (value.Size() != octopus::kFeatureCount)
      {
        error = "fixture array must contain exactly " + std::to_string(octopus::kFeatureCount) + " numbers";
        return false;
      }
      for (rapidjson::SizeType i = 0; i < value.Size(); ++i)
      {
        if (!value[i].IsNumber())
        {
          error = "fixture array element " + std::to_string(i) + " is not a number";
          return false;
        }
        out[i] = value[i].GetDouble();
      }
      return true;
    }
    if (value.IsObject())
    {
      for (const auto &f : kFeatureNames)
      {
        if (!readNumberField(value, f.name, out[f.index], error))
          return false;
      }
      return true;
    }
    error = "each fixture must be an array of 7 numbers or an object with named fields";
    return false;
  }

  std::string leagueFromQuery(const std::string &query)
  {
    // query_string looks like "league=LaLiga&x=1"
    std::size_t pos = 0;
    while (pos < query.size())
    {
      std::size_t amp = query.find('&', pos);
      std::string pair = query.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
      auto eq = pair.find('=');
      if (eq != std::string::npos && pair.substr(0, eq) == "league")
        return pair.substr(eq + 1);
      if (amp == std::string::npos)
        break;
      pos = amp + 1;
    }
    return "";
  }

  struct App
  {
    ServerOptions options;
    std::map<std::string, octopus::Model> models;
    std::mutex trainFileMutex;

    const octopus::Model *selectModel(const std::string &league, std::string &used) const
    {
      std::string key = league.empty() ? options.defaultModel : league;
      auto it = models.find(key);
      if (it == models.end())
      {
        // Fall back to the default model when a specific league is unknown.
        it = models.find(options.defaultModel);
        if (it == models.end())
          return nullptr;
      }
      used = it->first;
      return &it->second;
    }
  };

  void handlePredict(App &app, const std::shared_ptr<HttpServer::Response> &response,
                     const std::shared_ptr<HttpServer::Request> &request)
  {
    try
    {
      const std::string body = readBody(request);
      rapidjson::Document doc;
      doc.Parse(body.c_str(), body.size());
      if (doc.HasParseError())
      {
        sendError(response, SimpleWeb::StatusCode::client_error_bad_request,
                  std::string("invalid JSON: ") + rapidjson::GetParseError_En(doc.GetParseError()));
        return;
      }

      const rapidjson::Value *fixtures = nullptr;
      if (doc.IsArray())
        fixtures = &doc;
      else if (doc.IsObject() && doc.HasMember("fixtures") && doc["fixtures"].IsArray())
        fixtures = &doc["fixtures"];

      if (fixtures == nullptr)
      {
        sendError(response, SimpleWeb::StatusCode::client_error_bad_request,
                  "expected a JSON array or an object with a 'fixtures' array");
        return;
      }

      // League: body field wins, then query string, then default.
      std::string league;
      if (doc.IsObject() && doc.HasMember("league") && doc["league"].IsString())
        league = doc["league"].GetString();
      if (league.empty())
        league = leagueFromQuery(request->query_string);

      std::string used;
      const octopus::Model *model = app.selectModel(league, used);
      if (model == nullptr)
      {
        sendError(response, SimpleWeb::StatusCode::server_error_internal_server_error, "no model loaded");
        return;
      }

      const octopus::Predictor predictor(*model, app.options.hedge);

      rapidjson::StringBuffer buffer;
      rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
      writer.StartObject();
      writer.Key("league");
      writer.String(used.c_str());
      writer.Key("count");
      writer.Uint(fixtures->Size());
      writer.Key("predictions");
      writer.StartArray();
      for (rapidjson::SizeType i = 0; i < fixtures->Size(); ++i)
      {
        octopus::FeatureVector fv;
        std::string error;
        if (!parseFixtureJson((*fixtures)[i], fv, error))
        {
          sendError(response, SimpleWeb::StatusCode::client_error_bad_request,
                    "fixture " + std::to_string(i) + ": " + error);
          return;
        }
        const auto result = predictor.predict(fv);
        writer.StartObject();
        writer.Key("index");
        writer.Uint(i);
        writer.Key("result");
        writer.Uint(result.primary);
        writer.Key("probabilities");
        writer.StartObject();
        writer.Key("1");
        writer.Double(result.probs[1]);
        writer.Key("2");
        writer.Double(result.probs[2]);
        writer.Key("3");
        writer.Double(result.probs[3]);
        writer.EndObject();
        if (!result.hedge.empty())
        {
          writer.Key("hedge");
          writer.String(result.hedge.c_str());
        }
        writer.EndObject();
      }
      writer.EndArray();
      writer.EndObject();

      sendJson(response, SimpleWeb::StatusCode::success_ok, buffer.GetString());
    }
    catch (const std::exception &ex)
    {
      sendError(response, SimpleWeb::StatusCode::server_error_internal_server_error, ex.what());
    }
  }

  void handleAddFixtures(App &app, const std::shared_ptr<HttpServer::Response> &response,
                         const std::shared_ptr<HttpServer::Request> &request)
  {
    try
    {
      if (app.options.trainFile.empty())
      {
        sendError(response, SimpleWeb::StatusCode::server_error_internal_server_error,
                  "server not started with --train-file");
        return;
      }

      const std::string body = readBody(request);
      rapidjson::Document doc;
      doc.Parse(body.c_str(), body.size());
      if (doc.HasParseError() || !doc.IsObject() || !doc.HasMember("samples") || !doc["samples"].IsArray())
      {
        sendError(response, SimpleWeb::StatusCode::client_error_bad_request,
                  "expected {\"samples\": [{\"fixture\": [7 numbers], \"result\": 1}, ...]}");
        return;
      }

      std::ostringstream lines;
      const rapidjson::Value &samples = doc["samples"];
      for (rapidjson::SizeType i = 0; i < samples.Size(); ++i)
      {
        const rapidjson::Value &s = samples[i];
        const rapidjson::Value *fix = nullptr;
        if (s.IsObject() && s.HasMember("fixture"))
          fix = &s["fixture"];
        else if (s.IsArray())
          fix = &s;

        octopus::FeatureVector fv;
        std::string error;
        if (fix == nullptr || !parseFixtureJson(*fix, fv, error))
        {
          sendError(response, SimpleWeb::StatusCode::client_error_bad_request,
                    "sample " + std::to_string(i) + ": " + (error.empty() ? "missing 'fixture'" : error));
          return;
        }

        int result = 0;
        if (s.IsArray())
        {
          if (s.Size() != octopus::kFeatureCount + 1 || !s[octopus::kFeatureCount].IsInt())
          {
            sendError(response, SimpleWeb::StatusCode::client_error_bad_request,
                      "sample " + std::to_string(i) + ": array form needs 7 features + integer result");
            return;
          }
          result = s[octopus::kFeatureCount].GetInt();
        }
        else
        {
          auto it = s.FindMember("result");
          if (it == s.MemberEnd() || !it->value.IsInt())
          {
            sendError(response, SimpleWeb::StatusCode::client_error_bad_request,
                      "sample " + std::to_string(i) + ": missing integer 'result'");
            return;
          }
          result = it->value.GetInt();
        }
        if (result < 1 || result > 3)
        {
          sendError(response, SimpleWeb::StatusCode::client_error_bad_request,
                    "sample " + std::to_string(i) + ": result must be 1, 2 or 3");
          return;
        }

        for (std::size_t j = 0; j < octopus::kFeatureCount; ++j)
          lines << fv[j] << (j + 1 < octopus::kFeatureCount ? "," : "");
        lines << "," << result << "\n";
      }

      {
        std::lock_guard<std::mutex> lock(app.trainFileMutex);
        std::ofstream out(app.options.trainFile, std::ios::app);
        if (!out)
        {
          sendError(response, SimpleWeb::StatusCode::server_error_internal_server_error,
                    "cannot open training file for append");
          return;
        }
        out << lines.str();
      }

      sendJson(response, SimpleWeb::StatusCode::success_ok,
               "{\"appended\":" + std::to_string(samples.Size()) + "}");
    }
    catch (const std::exception &ex)
    {
      sendError(response, SimpleWeb::StatusCode::server_error_internal_server_error, ex.what());
    }
  }

  bool parseServerArgs(int argc, char **argv, ServerOptions &options)
  {
    for (int i = 1; i < argc; ++i)
    {
      std::string arg = argv[i];
      auto need = [&](std::string &out)
      {
        if (i + 1 >= argc)
          throw std::runtime_error("option " + arg + " requires a value");
        out = argv[++i];
      };
      if (arg == "--port")
      {
        std::string v;
        need(v);
        options.port = (unsigned short)std::stoi(v);
      }
      else if (arg == "--host")
      {
        need(options.host);
      }
      else if (arg == "--hedge")
      {
        std::string v;
        need(v);
        options.hedge = std::stod(v);
      }
      else if (arg == "--train-file")
      {
        need(options.trainFile);
      }
      else if (arg == "--default-model")
      {
        need(options.defaultModel);
      }
      else if (arg == "--model")
      {
        std::string v;
        need(v);
        auto eq = v.find('=');
        if (eq == std::string::npos)
          options.models.emplace_back("default", v);
        else
          options.models.emplace_back(v.substr(0, eq), v.substr(eq + 1));
      }
      else if (arg == "--verbose")
      {
        octopus::log::setLevel(octopus::log::Level::Debug);
      }
      else if (arg == "--quiet")
      {
        octopus::log::setLevel(octopus::log::Level::Error);
      }
      else if (arg == "--help" || arg == "-h")
      {
        return false;
      }
      else
      {
        throw std::runtime_error("unknown option '" + arg + "'");
      }
    }
    return true;
  }

  void printUsage()
  {
    std::cout << "octopus-server " << kVersion << " - HTTP prediction server\n"
                                                  "\n"
                                                  "USAGE:\n"
                                                  "  octopus-server --model [NAME=]FILE [--model NAME=FILE ...] [options]\n"
                                                  "\n"
                                                  "OPTIONS:\n"
                                                  "  --model [NAME=]FILE   load a model; NAME defaults to 'default' (repeatable)\n"
                                                  "  --default-model NAME  model used when a request names no league\n"
                                                  "  --port N              listen port (default 9001)\n"
                                                  "  --host ADDR           bind address (default 0.0.0.0)\n"
                                                  "  --hedge X             enable 2-way hedging when top-two gap <= X\n"
                                                  "  --train-file FILE     enables PUT /fixtures to append training rows\n"
                                                  "  --verbose | --quiet   logging level\n";
  }
} // namespace

int main(int argc, char **argv)
{
  ServerOptions options;
  try
  {
    if (!parseServerArgs(argc, argv, options))
    {
      printUsage();
      return 0;
    }
  }
  catch (const std::exception &ex)
  {
    octopus::log::error(std::string("fatal: ") + ex.what());
    return 2;
  }

  if (options.models.empty())
  {
    octopus::log::error("at least one --model is required");
    printUsage();
    return 2;
  }

  App app;
  app.options = options;
  try
  {
    for (const auto &m : options.models)
    {
      app.models.emplace(m.first, octopus::Model::load(m.second));
      octopus::log::info("loaded model '" + m.first + "' from " + m.second);
    }
  }
  catch (const std::exception &ex)
  {
    octopus::log::error(std::string("failed to load models: ") + ex.what());
    return 1;
  }

  HttpServer server;
  server.config.port = options.port;
  server.config.address = options.host;

  server.resource["^/health$"]["GET"] = [](const std::shared_ptr<HttpServer::Response> &response,
                                           const std::shared_ptr<HttpServer::Request> &)
  {
    sendJson(response, SimpleWeb::StatusCode::success_ok,
             std::string("{\"status\":\"ok\",\"version\":\"") + kVersion + "\"}");
  };

  server.resource["^/models$"]["GET"] = [&app](const std::shared_ptr<HttpServer::Response> &response,
                                               const std::shared_ptr<HttpServer::Request> &)
  {
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    writer.StartObject();
    writer.Key("default");
    writer.String(app.options.defaultModel.c_str());
    writer.Key("models");
    writer.StartArray();
    for (const auto &m : app.models)
      writer.String(m.first.c_str());
    writer.EndArray();
    writer.EndObject();
    sendJson(response, SimpleWeb::StatusCode::success_ok, buffer.GetString());
  };

  server.resource["^/predict$"]["POST"] = [&app](const std::shared_ptr<HttpServer::Response> &response,
                                                 const std::shared_ptr<HttpServer::Request> &request)
  {
    handlePredict(app, response, request);
  };

  server.resource["^/predict/([A-Za-z0-9_]+)$"]["POST"] =
      [&app](const std::shared_ptr<HttpServer::Response> &response,
             const std::shared_ptr<HttpServer::Request> &request)
  {
    handlePredict(app, response, request);
  };

  server.resource["^/fixtures$"]["PUT"] = [&app](const std::shared_ptr<HttpServer::Response> &response,
                                                 const std::shared_ptr<HttpServer::Request> &request)
  {
    handleAddFixtures(app, response, request);
  };

  server.on_error = [](const std::shared_ptr<HttpServer::Request> &, const SimpleWeb::error_code &ec)
  {
    // EOF / reset are normal when clients close keep-alive connections.
    if (ec && ec != SimpleWeb::errc::operation_canceled && ec != asio::error::eof &&
        ec != asio::error::connection_reset)
      octopus::log::warn("connection error: " + ec.message());
  };

  octopus::log::info("octopus-server listening on " + options.host + ":" + std::to_string(options.port));
  server.start();
  return 0;
}
