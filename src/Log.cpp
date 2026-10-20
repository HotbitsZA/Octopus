#include "octopus/Log.h"

#include <atomic>
#include <mutex>

namespace octopus::log
{
  namespace
  {
    std::atomic<Level> g_level{Level::Info};
    std::mutex g_mutex;

    const char *tag(Level level)
    {
      switch (level)
      {
      case Level::Debug:
        return "DEBUG";
      case Level::Info:
        return "INFO ";
      case Level::Warn:
        return "WARN ";
      case Level::Error:
        return "ERROR";
      default:
        return "";
      }
    }
  } // namespace

  void setLevel(Level level) { g_level.store(level, std::memory_order_relaxed); }
  Level level() { return g_level.load(std::memory_order_relaxed); }

  void write(Level msgLevel, const std::string &message)
  {
    if (msgLevel < g_level.load(std::memory_order_relaxed))
      return;

    std::lock_guard<std::mutex> lock(g_mutex);
    std::fprintf(stderr, "[%s] %s\n", tag(msgLevel), message.c_str());
    std::fflush(stderr);
  }

  void debug(const std::string &m) { write(Level::Debug, m); }
  void info(const std::string &m) { write(Level::Info, m); }
  void warn(const std::string &m) { write(Level::Warn, m); }
  void error(const std::string &m) { write(Level::Error, m); }
} // namespace octopus::log
