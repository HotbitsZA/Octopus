/**
  OctopusUI - the web front end of the Octopus predictor.

  The server exposes a small JSON API (see controllers/OctopusController.h) and
  serves the static single page application from the web directory. Everything
  is file backed, there is no database.

  Usage:
      OctopusUI [--port N] [--data DIR] [--web DIR]

  The directories can also be set with the environment variables
  OCTOPUS_DATA_DIR and OCTOPUS_UI_WEB_DIR.
*/

#include <drogon/drogon.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "services/AppPaths.h"

namespace
{
  namespace fs = std::filesystem;

  std::string contentTypeFor(const fs::path &path)
  {
    const std::string extension = path.extension().string();
    if (extension == ".html" || extension == ".htm")
      return "text/html; charset=utf-8";
    if (extension == ".css")
      return "text/css; charset=utf-8";
    if (extension == ".js")
      return "application/javascript; charset=utf-8";
    if (extension == ".json")
      return "application/json; charset=utf-8";
    if (extension == ".svg")
      return "image/svg+xml";
    if (extension == ".png")
      return "image/png";
    if (extension == ".jpg" || extension == ".jpeg")
      return "image/jpeg";
    if (extension == ".ico")
      return "image/x-icon";
    if (extension == ".woff2")
      return "font/woff2";
    if (extension == ".txt")
      return "text/plain; charset=utf-8";
    return "application/octet-stream";
  }

  /// Serve a file below `webDir`. Paths that try to escape the directory are
  /// rejected.
  drogon::HttpResponsePtr serveFile(const std::string &webDir, const std::string &relative)
  {
    std::error_code ec;
    const fs::path base = fs::weakly_canonical(fs::path(webDir), ec);
    if (ec)
      return nullptr;

    fs::path target = base / relative;
    target = target.lexically_normal();
    const std::string targetString = target.string();
    const std::string baseString = base.string();
    if (targetString.compare(0, baseString.size(), baseString) != 0)
      return nullptr;

    if (!fs::is_regular_file(target, ec))
      return nullptr;

    std::ifstream in(target, std::ios::binary);
    if (!in)
      return nullptr;
    std::ostringstream buffer;
    buffer << in.rdbuf();

    auto response = drogon::HttpResponse::newHttpResponse();
    response->setContentTypeString(contentTypeFor(target));
    response->setBody(buffer.str());
    response->addHeader("Cache-Control", "no-cache");
    return response;
  }

  drogon::HttpResponsePtr notFound()
  {
    auto response = drogon::HttpResponse::newHttpResponse();
    response->setStatusCode(drogon::k404NotFound);
    response->setContentTypeString("text/plain; charset=utf-8");
    response->setBody("not found\n");
    return response;
  }
} // namespace

int main(int argc, char *argv[])
{
  octopusui::initAppPaths(argc > 0 ? argv[0] : "");

  int port = 5555;
  if (const char *env = std::getenv("OCTOPUS_UI_PORT"))
    port = std::atoi(env);

  bool showRoutes = std::getenv("OCTOPUS_UI_SHOW_ROUTES") != nullptr;

  std::string dataDir = octopusui::appPaths().dataDir;
  std::string webDir = octopusui::appPaths().webDir;

  for (int i = 1; i < argc; ++i)
  {
    const std::string argument = argv[i];
    const bool hasValue = (i + 1) < argc;
    if (argument == "--port" || argument == "-p")
    {
      if (hasValue)
        port = std::atoi(argv[++i]);
    }
    else if (argument == "--data")
    {
      if (hasValue)
        dataDir = argv[++i];
    }
    else if (argument == "--web")
    {
      if (hasValue)
        webDir = argv[++i];
    }
    else if (argument == "--routes")
    {
      showRoutes = true;
    }
    else if (argument == "--help" || argument == "-h")
    {
      std::cout << "OctopusUI [--port N] [--data DIR] [--web DIR] [--routes]\n"
                << "  --port   port to listen on (default 5555, env OCTOPUS_UI_PORT)\n"
                << "  --data   directory with the league csv files (env OCTOPUS_DATA_DIR)\n"
                << "  --web    directory with the static front end (env OCTOPUS_UI_WEB_DIR)\n"
                << "  --routes print the registered routes on start up (env OCTOPUS_UI_SHOW_ROUTES)\n";
      return 0;
    }
  }

  if (!fs::is_directory(webDir))
  {
    std::cerr << "OctopusUI: the web directory '" << webDir << "' does not exist\n";
    return 1;
  }

  octopusui::setAppDataDir(dataDir);

  std::cout << "OctopusUI listening on http://0.0.0.0:" << port << "\n"
            << "  data directory: " << dataDir << "\n"
            << "  web directory : " << webDir << std::endl;

  auto &app = drogon::app();
  app.addListener("0.0.0.0", port);
  app.setDocumentRoot(webDir);
  app.setThreadNum(2);

  // The single page application.
  app.registerHandler(
      "/",
      [webDir](const drogon::HttpRequestPtr & /*req*/,
               std::function<void(const drogon::HttpResponsePtr &)> &&callback)
      {
        auto response = serveFile(webDir, "index.html");
        callback(response ? response : notFound());
      },
      {drogon::Get});

  // Its assets.
  app.registerHandler(
      "/static/{1}",
      [webDir](const drogon::HttpRequestPtr & /*req*/,
               std::function<void(const drogon::HttpResponsePtr &)> &&callback,
               const std::string &name)
      {
        auto response = serveFile(webDir, "static/" + name);
        callback(response ? response : notFound());
      },
      {drogon::Get});

  // Optional: show the routes the server answers. Handy when a request ends
  // up with a 404 because of a typo in a path.
  if (showRoutes)
  {
    app.registerBeginningAdvice([]()
                                {
      std::cout << "--- registered routes ---" << std::endl;
      for (const auto &info : drogon::app().getHandlersInfo())
      {
        std::cout << "  " << std::get<0>(info)
                  << "  method=" << static_cast<int>(std::get<1>(info))
                  << "  " << std::get<2>(info) << std::endl;
      }
      std::cout << "--------------------------" << std::endl; });
  }

  app.run();
  return 0;
}
