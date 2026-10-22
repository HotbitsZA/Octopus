#include "AppPaths.h"

#include <cstdlib>
#include <filesystem>
#include <system_error>
#include <vector>

namespace octopusui
{
  namespace
  {
    std::string envValue(const char *name)
    {
      const char *value = std::getenv(name);
      return value != nullptr ? std::string(value) : std::string();
    }

    /// Directory the executable was started from, best effort. argv[0] is
    /// resolved against the working directory; when that fails we simply keep
    /// the working directory.
    std::string executableDir(const std::string &argv0)
    {
      std::error_code ec;
      if (argv0.empty())
      {
        const auto cwd = std::filesystem::current_path(ec);
        return ec ? std::string(".") : cwd.string();
      }

      std::filesystem::path exe(argv0);
      if (exe.has_parent_path())
      {
        const auto parent = std::filesystem::absolute(exe.parent_path(), ec);
        if (!ec)
          return parent.string();
      }

      const auto cwd = std::filesystem::current_path(ec);
      return ec ? std::string(".") : cwd.string();
    }

    /// First existing directory from the candidate list, else the first entry.
    std::string firstExisting(const std::vector<std::string> &candidates)
    {
      std::error_code ec;
      for (const auto &candidate : candidates)
      {
        if (candidate.empty())
          continue;
        if (std::filesystem::is_directory(candidate, ec))
          return candidate;
      }
      return candidates.empty() ? std::string() : candidates.front();
    }

    AppPaths resolve(const std::string &exeDir)
    {
      AppPaths paths;

      const std::string dataEnv = envValue("OCTOPUS_DATA_DIR");
      const std::string webEnv = envValue("OCTOPUS_UI_WEB_DIR");

#ifdef OCTOPUS_DEFAULT_DATA_DIR
      const std::string dataDefault = OCTOPUS_DEFAULT_DATA_DIR;
#else
      const std::string dataDefault;
#endif
#ifdef OCTOPUS_UI_WEB_DIR
      const std::string webDefault = OCTOPUS_UI_WEB_DIR;
#else
      const std::string webDefault;
#endif

      paths.dataDir = firstExisting({
          dataEnv,
          dataDefault,
          exeDir + "/../data",
          exeDir + "/data",
          "data",
      });

      paths.webDir = firstExisting({
          webEnv,
          webDefault,
          exeDir + "/../web",
          exeDir + "/web",
          "web",
      });

      return paths;
    }

    AppPaths &instance()
    {
      static AppPaths paths = resolve(".");
      return paths;
    }

    bool initialised = false;
  } // namespace

  void initAppPaths(const std::string &argv0)
  {
    if (initialised)
      return;
    initialised = true;
    instance() = resolve(executableDir(argv0));
  }

  const AppPaths &appPaths()
  {
    return instance();
  }

  void setAppDataDir(const std::string &dir)
  {
    if (!dir.empty())
      instance().dataDir = dir;
  }
} // namespace octopusui
