#include "test_env.h"

#include <drogon/drogon.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <sstream>
#include <thread>

#include "services/AppPaths.h"

namespace octopusui::test
{
  namespace fs = std::filesystem;

  namespace
  {
    std::uint16_t g_port = 0;
    std::string g_dataDir;
    std::atomic<int> g_leagueCounter{0};
    std::thread g_thread;

    /// Ask the operating system for a port nobody uses.
    std::uint16_t freePort()
    {
      const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
      if (fd < 0)
        return 0;

      sockaddr_in address{};
      address.sin_family = AF_INET;
      address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      address.sin_port = 0;

      std::uint16_t port = 0;
      if (::bind(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0)
      {
        socklen_t length = sizeof(address);
        if (::getsockname(fd, reinterpret_cast<sockaddr *>(&address), &length) == 0)
          port = ntohs(address.sin_port);
      }
      ::close(fd);
      return port;
    }

    /// Wait until the server accepts connections.
    bool waitForPort(std::uint16_t port, std::chrono::milliseconds timeout)
    {
      const auto deadline = std::chrono::steady_clock::now() + timeout;
      while (std::chrono::steady_clock::now() < deadline)
      {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0)
          return false;

        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(port);

        const bool connected =
            ::connect(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0;
        ::close(fd);
        if (connected)
          return true;

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      return false;
    }

    drogon::HttpClientPtr client()
    {
      static drogon::HttpClientPtr instance =
          drogon::HttpClient::newHttpClient("127.0.0.1", g_port);
      return instance;
    }

    const char *teamsFile =
        "# name,id\n"
        "ALPHA,1\n"
        "BETA,2\n";

    const char *trainFile =
        "# homeTeam,homePos,homeOdds,drawOdds,awayOdds,awayPos,awayTeam,result\n"
        "1,1,1.50,4.00,8.00,2,2,1\n"
        "2,2,6.00,3.50,1.40,1,1,3\n"
        "1,2,1.80,3.60,4.50,1,2,1\n"
        "2,1,5.00,3.80,1.70,2,1,3\n"
        "1,3,3.00,3.30,2.20,4,2,2\n";
  } // namespace

  std::uint16_t startTestServer(const std::string &dataDir)
  {
    g_dataDir = dataDir;
    g_port = freePort();

    // The controller builds its store from the data directory, so it has to be
    // set before the first request is handled. The environment variable is
    // set as well: it is the last line of defence against a test that would
    // otherwise read or write the real data files.
    ::setenv("OCTOPUS_DATA_DIR", dataDir.c_str(), 1);
    octopusui::setAppDataDir(dataDir);

    auto &app = drogon::app();
    app.addListener("127.0.0.1", g_port);
    app.setThreadNum(2);

    auto ready = std::make_shared<std::promise<void>>();
    auto future = ready->get_future();
    g_thread = std::thread([ready]() {
      drogon::app().getLoop()->queueInLoop([ready]() { ready->set_value(); });
      drogon::app().run();
    });
    future.get();

    if (!waitForPort(g_port, std::chrono::seconds(5)))
    {
      stopTestServer();
      return 0;
    }
    return g_port;
  }

  void stopTestServer()
  {
    drogon::app().getLoop()->queueInLoop([]() { drogon::app().quit(); });
    if (g_thread.joinable())
      g_thread.join();
  }

  std::uint16_t serverPort()
  {
    return g_port;
  }

  const std::string &dataDir()
  {
    return g_dataDir;
  }

  TempLeague::TempLeague()
  {
    const int index = ++g_leagueCounter;
    m_name = "ApiTest" + std::to_string(index);
    m_dir = g_dataDir;

    std::ofstream teams(fs::path(m_dir) / (m_name + "_teams.csv"), std::ios::trunc);
    teams << teamsFile;

    std::ofstream train(fs::path(m_dir) / (m_name + "_train.csv"), std::ios::trunc);
    train << trainFile;
  }

  TempLeague::~TempLeague()
  {
    const char *suffixes[] = {"_teams.csv", "_train.csv", "_predict.csv",
                               "_predictions.csv", ".model"};
    for (const char *suffix : suffixes)
    {
      std::error_code ec;
      fs::remove(fs::path(m_dir) / (m_name + suffix), ec);
    }
  }

  std::string TempLeague::read(const std::string &suffix) const
  {
    std::ifstream in(fs::path(m_dir) / (m_name + suffix));
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  }

  bool TempLeague::exists(const std::string &suffix) const
  {
    std::error_code ec;
    return fs::is_regular_file(fs::path(m_dir) / (m_name + suffix), ec);
  }

  HttpReply request(const drogon::HttpMethod method,
                    const std::string &path,
                    const std::string &body,
                    const std::string &contentType)
  {
    auto req = drogon::HttpRequest::newHttpRequest();
    req->setMethod(method);
    req->setPath(path);
    if (!body.empty())
    {
      req->setContentTypeString(contentType);
      req->setBody(body);
    }

    HttpReply reply;
    const auto answer = client()->sendRequest(req, 10.0);
    reply.result = answer.first;
    if (answer.second)
    {
      reply.status = answer.second->statusCode();
      reply.body = std::string(answer.second->getBody());
      if (const auto &json = answer.second->getJsonObject())
      {
        reply.json = *json;
        reply.hasJson = true;
      }
    }
    return reply;
  }

  HttpReply get(const std::string &path)
  {
    return request(drogon::Get, path);
  }

  HttpReply post(const std::string &path, const std::string &body)
  {
    return request(drogon::Post, path, body);
  }

  HttpReply put(const std::string &path, const std::string &body)
  {
    return request(drogon::Put, path, body);
  }

  HttpReply del(const std::string &path)
  {
    return request(drogon::Delete, path);
  }
} // namespace octopusui::test
