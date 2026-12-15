cmake_minimum_required(VERSION 3.16)

project(octopus
  VERSION 0.1.0
  DESCRIPTION "Cross-platform football match prediction (dlib based)"
  LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to a Release build when the user did not pick one.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(OCTOPUS_BUILD_TESTS "Build the unit tests" ON)
option(OCTOPUS_BUILD_SERVER "Build the optional HTTP server" ON)

find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# dlib
#
# Only dlib's ML/serialization pieces are needed. They are almost header-only,
# but a small amount of code lives in dlib/all/source.cpp (thread pool, timers,
# ...), so we compile that single translation unit into a small static library
# instead of pulling in dlib's full CMake project.
# ---------------------------------------------------------------------------
set(OCTOPUS_DLIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../Repository/OpenSource/dlib/19.24"
    CACHE PATH "Path to a dlib source tree (must contain dlib/all/source.cpp)")

if(NOT EXISTS "${OCTOPUS_DLIB_DIR}/dlib/all/source.cpp")
  message(FATAL_ERROR
    "dlib was not found at '${OCTOPUS_DLIB_DIR}'.\n"
    "Point CMake at your dlib source tree, e.g.\n"
    "  cmake -S . -B build -DOCTOPUS_DLIB_DIR=/path/to/dlib")
endif()

message(STATUS "Using dlib from ${OCTOPUS_DLIB_DIR}")

add_library(octopus_dlib STATIC "${OCTOPUS_DLIB_DIR}/dlib/all/source.cpp")
target_include_directories(octopus_dlib PUBLIC "${OCTOPUS_DLIB_DIR}")
target_compile_definitions(octopus_dlib PUBLIC DLIB_NO_GUI_SUPPORT)
target_link_libraries(octopus_dlib PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

# dlib 19.24 relies on a construct that newer Clang treats as an error. Silence
# that one diagnostic (Clang only; GCC does not have it).
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(octopus_dlib PUBLIC -Wno-missing-template-arg-list-after-template-kw)
endif()

# ---------------------------------------------------------------------------
# Core library: data loading, model, prediction.
# ---------------------------------------------------------------------------
add_library(octopus_core STATIC
  src/Types.cpp
  src/Log.cpp
  src/StringUtil.cpp
  src/TeamMap.cpp
  src/DataLoader.cpp
  src/FixtureIO.cpp
  src/Model.cpp
  src/Predictor.cpp
  src/Report.cpp
  src/Tuner.cpp
  src/Json.cpp)

target_include_directories(octopus_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(octopus_core PUBLIC octopus_dlib)
target_compile_options(octopus_core PRIVATE -Wall -Wextra)

# ---------------------------------------------------------------------------
# Command line tool.
# ---------------------------------------------------------------------------
add_executable(octopus src/main.cpp)
target_link_libraries(octopus PRIVATE octopus_core)
target_compile_options(octopus PRIVATE -Wall -Wextra)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(OCTOPUS_BUILD_TESTS)
  enable_testing()
  add_executable(octopus_tests tests/test_core.cpp)
  target_link_libraries(octopus_tests PRIVATE octopus_core)
  target_compile_options(octopus_tests PRIVATE -Wall -Wextra)
  add_test(NAME core COMMAND octopus_tests)
endif()

# ---------------------------------------------------------------------------
# OctopusUI: the drogon based web front end.
#
# It is a separate application that shares the core library with the command
# line tool. Skipped automatically when drogon is not installed.
#
# CMAKE_NO_SYSTEM_FROM_IMPORTED has to be set before drogon is found: the
# imported drogon target exports its include directory as a system include
# directory, and a second copy of the drogon headers can then shadow the ones
# of the library that is linked. The symptom is a silent one: every route is
# dropped and the server answers with a 404. See OctopusUI/CMakeLists.txt.
# ---------------------------------------------------------------------------
set(CMAKE_NO_SYSTEM_FROM_IMPORTED ON)
find_package(Drogon CONFIG QUIET)
if(Drogon_FOUND)
  add_subdirectory(OctopusUI)
else()
  message(STATUS "Drogon not found - skipping OctopusUI "
                 "(install drogon to build the web front end)")
endif()

# ---------------------------------------------------------------------------
# Optional HTTP server.
#
# Uses the vendored simple-web-server (header only) + standalone asio +
# rapidjson. Skipped automatically when those trees are not present.
# ---------------------------------------------------------------------------
if(OCTOPUS_BUILD_SERVER)
  set(OCTOPUS_SIMPLE_WEB_SERVER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../Repository/OpenSource/simple-web-server"
      CACHE PATH "Path to the simple-web-server source tree")
  set(OCTOPUS_ASIO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../Repository/OpenSource/asio/asio-1.36.0"
      CACHE PATH "Path to a standalone asio tree")
  set(OCTOPUS_RAPIDJSON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../Repository/OpenSource/json/rapidjson-1.1.0"
      CACHE PATH "Path to a rapidjson tree")

  if(EXISTS "${OCTOPUS_SIMPLE_WEB_SERVER_DIR}/server_http.hpp"
     AND EXISTS "${OCTOPUS_ASIO_DIR}/include/asio.hpp"
     AND EXISTS "${OCTOPUS_RAPIDJSON_DIR}/include/rapidjson/document.h")
    add_executable(octopus-server src/server_main.cpp)
    target_link_libraries(octopus-server PRIVATE octopus_core)
    target_include_directories(octopus-server PRIVATE
      "${OCTOPUS_SIMPLE_WEB_SERVER_DIR}"
      "${OCTOPUS_ASIO_DIR}/include"
      "${OCTOPUS_RAPIDJSON_DIR}/include")
    target_compile_definitions(octopus-server PRIVATE ASIO_STANDALONE)
    target_compile_options(octopus-server PRIVATE -Wall -Wextra)
  else()
    message(STATUS "HTTP server dependencies not found - skipping octopus-server "
                   "(set OCTOPUS_SIMPLE_WEB_SERVER_DIR / OCTOPUS_ASIO_DIR / OCTOPUS_RAPIDJSON_DIR to enable)")
  endif()
endif()
