#pragma once

/**
  Octopus - tiny logging helpers.

  Everything goes to stderr so that primary command output (tables / JSON) can be
  piped cleanly on stdout. No dependency on any platform logging framework.
*/

#include <cstdio>
#include <string>

namespace octopus::log
{
  enum class Level
  {
    Debug = 0,
    Info,
    Warn,
    Error,
    Silent
  };

  /// Process-wide minimum level. Defaults to Info.
  void setLevel(Level level);
  Level level();

  /// Emit unconditionally (subject to the configured level).
  void write(Level level, const std::string &message);

  void debug(const std::string &message);
  void info(const std::string &message);
  void warn(const std::string &message);
  void error(const std::string &message);
} // namespace octopus::log
