#pragma once

/**
  Shared helpers for the HTTP level tests.

  The tests talk to a real drogon server that is started by the test binary
  itself: it listens on a free port on the loop back interface and reads its
  leagues from a throw away directory. The real data files of the project are
  never touched.
*/

#include <drogon/HttpResponse.h>
#include <drogon/HttpTypes.h>
#include <json/json.h>

#include <cstdint>
#include <string>

namespace octopusui::test
{
  /// Start the test server. It serves the leagues of `dataDir` and listens on
  /// a free port. Returns the port it uses.
  std::uint16_t startTestServer(const std::string &dataDir);

  /// Stop the test server again.
  void stopTestServer();

  /// The port the test server listens on.
  std::uint16_t serverPort();

  /// The directory the test server reads the leagues from.
  const std::string &dataDir();

  /// A league inside the shared data directory.
  ///
  /// Every instance gets its own name so the tests do not interfere with each
  /// other, no matter in which order they are run.
  class TempLeague
  {
  public:
    TempLeague();
    ~TempLeague();

    /// The name of the league, e.g. "ApiTest3".
    const std::string &name() const { return m_name; }

    /// The content of one of the league files, e.g. "ApiTest3_predict.csv".
    std::string read(const std::string &suffix) const;

    /// True when the file exists.
    bool exists(const std::string &suffix) const;

  private:
    std::string m_name;
    std::string m_dir;
  };

  /// The answer of a request to the test server.
  struct HttpReply
  {
    drogon::ReqResult result = drogon::ReqResult::Ok;
    drogon::HttpStatusCode status = drogon::k200OK;
    std::string body;
    Json::Value json;
    bool hasJson = false;
  };

  /// Send a request to the test server and wait for the answer.
  HttpReply request(const drogon::HttpMethod method,
                    const std::string &path,
                    const std::string &body = std::string(),
                    const std::string &contentType = "application/json");

  HttpReply get(const std::string &path);
  HttpReply post(const std::string &path, const std::string &body);
  HttpReply put(const std::string &path, const std::string &body);
  HttpReply del(const std::string &path);
} // namespace octopusui::test
