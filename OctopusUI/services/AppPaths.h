#pragma once

/**
  OctopusUI - runtime paths.

  The UI is file backed: every league lives in the data directory as a set of
  CSV files and there is no database. Both directories can be overridden with
  environment variables so the same binary can be pointed at another data set:

      OCTOPUS_DATA_DIR   directory with <League>_teams.csv / _train.csv / ...
      OCTOPUS_UI_WEB_DIR directory with the static front end (index.html, ...)
*/

#include <string>

namespace octopusui
{
  struct AppPaths
  {
    std::string dataDir; ///< league csv files
    std::string webDir;  ///< static front end
  };

  /// Give the path resolver a hint about where the binary lives. Called from
  /// main() with argv[0] so the "next to the executable" fallbacks work.
  void initAppPaths(const std::string &argv0);

  /// Override the data directory (e.g. from the --data command line option).
  void setAppDataDir(const std::string &dir);

  /// Resolve (once) and return the process wide paths.
  const AppPaths &appPaths();
} // namespace octopusui
