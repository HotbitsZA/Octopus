cmake_minimum_required(VERSION 3.16)
project(OctopusUI CXX)

# Custom file extension configuration
if(NOT DEFINED DEFAULT_SOURCE_EXTENSION)
    set(DEFAULT_SOURCE_EXTENSION "cc" CACHE STRING "Default source file extension (e.g., cc, cpp, cxx)")
endif()
if(NOT DEFINED DEFAULT_HEADER_EXTENSION)
    set(DEFAULT_HEADER_EXTENSION "h" CACHE STRING "Default header file extension (e.g., h, hpp, hxx)")
endif()

include(CheckIncludeFileCXX)

check_include_file_cxx(any HAS_ANY)
check_include_file_cxx(string_view HAS_STRING_VIEW)
check_include_file_cxx(coroutine HAS_COROUTINE)
if (NOT "${CMAKE_CXX_STANDARD}" STREQUAL "")
    # Do nothing
elseif (HAS_ANY AND HAS_STRING_VIEW AND HAS_COROUTINE)
    set(CMAKE_CXX_STANDARD 20)
elseif (HAS_ANY AND HAS_STRING_VIEW)
    set(CMAKE_CXX_STANDARD 17)
else ()
    set(CMAKE_CXX_STANDARD 14)
endif ()

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ##############################################################################
# The Octopus core library.
#
# When this project is built on its own the few core sources it needs are
# compiled here. When it is added to the parent project (add_subdirectory) the
# already built `octopus_core` target is reused instead, so dlib is only built
# once.
# ##############################################################################
set(OCTOPUS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "Root of the Octopus project")
set(OCTOPUS_DLIB_DIR "${OCTOPUS_ROOT}/../Repository/OpenSource/dlib/19.24"
    CACHE PATH "Path to a dlib source tree (must contain dlib/all/source.cpp)")

find_package(Threads REQUIRED)

if(TARGET octopus_core)
    set(OCTOPUS_UI_CORE_TARGET octopus_core)
    message(STATUS "OctopusUI: using the octopus_core target of the parent project")
else()
    if(NOT EXISTS "${OCTOPUS_DLIB_DIR}/dlib/all/source.cpp")
        message(FATAL_ERROR
            "dlib was not found at '${OCTOPUS_DLIB_DIR}'.\n"
            "Point CMake at your dlib source tree, e.g.\n"
            "  cmake -S . -B build -DOCTOPUS_DLIB_DIR=/path/to/dlib")
    endif()

    message(STATUS "OctopusUI: building dlib from ${OCTOPUS_DLIB_DIR}")

    add_library(octopus_ui_dlib STATIC "${OCTOPUS_DLIB_DIR}/dlib/all/source.cpp")
    target_include_directories(octopus_ui_dlib PUBLIC "${OCTOPUS_DLIB_DIR}")
    target_compile_definitions(octopus_ui_dlib PUBLIC DLIB_NO_GUI_SUPPORT)
    target_link_libraries(octopus_ui_dlib PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
    # dlib 19.24 trips a newer Clang diagnostic; silence that single warning.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(octopus_ui_dlib PUBLIC -Wno-missing-template-arg-list-after-template-kw)
    endif()

    add_library(octopus_ui_core STATIC
        "${OCTOPUS_ROOT}/src/Types.cpp"
        "${OCTOPUS_ROOT}/src/Log.cpp"
        "${OCTOPUS_ROOT}/src/StringUtil.cpp"
        "${OCTOPUS_ROOT}/src/TeamMap.cpp"
        "${OCTOPUS_ROOT}/src/DataLoader.cpp"
        "${OCTOPUS_ROOT}/src/FixtureIO.cpp"
        "${OCTOPUS_ROOT}/src/Model.cpp"
        "${OCTOPUS_ROOT}/src/Predictor.cpp"
        "${OCTOPUS_ROOT}/src/Report.cpp")
    target_include_directories(octopus_ui_core PUBLIC "${OCTOPUS_ROOT}/include")
    target_link_libraries(octopus_ui_core PUBLIC octopus_ui_dlib)
    target_compile_options(octopus_ui_core PRIVATE -Wall -Wextra)

    set(OCTOPUS_UI_CORE_TARGET octopus_ui_core)
endif()

# ##############################################################################
# Drogon
# ##############################################################################
# Drogon
#
# The imported drogon targets export their include directory as a SYSTEM
# include directory. On macOS a second copy of the drogon headers can live in
# /usr/local/include, and that one is searched before the system directories
# of an imported target. The inline templates of drogon (the route
# registration for example) are then compiled against a different version of
# the library than the one that is linked. The mismatch is silent: the routes
# never reach the router and every request is answered with a 404.
#
# CMAKE_NO_SYSTEM_FROM_IMPORTED puts the include directories of the imported
# targets on the regular include path, which is searched before the default
# system directories, so the headers of the library we link against win.
set(CMAKE_NO_SYSTEM_FROM_IMPORTED ON)

# When this project is built on its own the drogon package is looked up here.
# When it is added to the parent project the package has already been found
# there and the imported targets exist; finding it a second time would try to
# create the very same imported targets again and fail.
if(NOT TARGET Drogon::Drogon)
    find_package(Drogon CONFIG REQUIRED)
endif()

get_target_property(OCTOPUS_DROGON_INCLUDE_DIRS
                    Drogon::Drogon INTERFACE_INCLUDE_DIRECTORIES)
if(OCTOPUS_DROGON_INCLUDE_DIRS)
    message(STATUS "OctopusUI: drogon headers from ${OCTOPUS_DROGON_INCLUDE_DIRS}")
endif()

add_executable(${PROJECT_NAME} main.${DEFAULT_SOURCE_EXTENSION})
target_link_libraries(${PROJECT_NAME} PRIVATE Drogon::Drogon)
if(OCTOPUS_DROGON_INCLUDE_DIRS)
    target_include_directories(${PROJECT_NAME} BEFORE PRIVATE
                               ${OCTOPUS_DROGON_INCLUDE_DIRS})
endif()

# ##############################################################################
# If you include the drogon source code locally in your project, use this method
# to add drogon
# add_subdirectory(drogon)
# target_link_libraries(${PROJECT_NAME} PRIVATE drogon)
#
# and comment out the following lines
# find_package(Drogon CONFIG REQUIRED)
# target_link_libraries(${PROJECT_NAME} PRIVATE Drogon::Drogon)

# ##############################################################################

if (CMAKE_CXX_STANDARD LESS 17)
    message(FATAL_ERROR "c++17 or higher is required")
elseif (CMAKE_CXX_STANDARD LESS 20)
    message(STATUS "use c++17")
else ()
    message(STATUS "use c++20")
endif ()

aux_source_directory(controllers CTL_SRC)
aux_source_directory(filters FILTER_SRC)
aux_source_directory(plugins PLUGIN_SRC)
aux_source_directory(models MODEL_SRC)
aux_source_directory(services SRV_SRC)

# The file backed store lives in its own library so that the tests can use it
# without pulling in the web server.
add_library(octopus_ui_services STATIC ${SRV_SRC})
target_include_directories(octopus_ui_services PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(octopus_ui_services PUBLIC ${OCTOPUS_UI_CORE_TARGET})
target_compile_options(octopus_ui_services PRIVATE -Wall -Wextra)

# The default locations of the data files and of the static front end. Both can
# be overridden at runtime (environment variables or command line options).
#
# They have to be set on the services library and not on the executable:
# AppPaths.cc lives in the library and is the one that reads them. Without
# them the server would only find its directories by accident, depending on
# where the executable happens to be.
target_compile_definitions(octopus_ui_services PUBLIC
    OCTOPUS_DEFAULT_DATA_DIR="${OCTOPUS_ROOT}/data"
    OCTOPUS_UI_WEB_DIR="${CMAKE_CURRENT_SOURCE_DIR}/web")

drogon_create_views(${PROJECT_NAME} ${CMAKE_CURRENT_SOURCE_DIR}/views
                    ${CMAKE_CURRENT_BINARY_DIR})

target_include_directories(${PROJECT_NAME}
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
                                   ${CMAKE_CURRENT_SOURCE_DIR}/models)
target_sources(${PROJECT_NAME}
               PRIVATE
               ${SRC_DIR}
               ${CTL_SRC}
               ${FILTER_SRC}
               ${PLUGIN_SRC}
               ${MODEL_SRC})
target_link_libraries(${PROJECT_NAME} PRIVATE octopus_ui_services)

target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra)

# ##############################################################################
# uncomment the following line for dynamically loading views
# set_property(TARGET ${PROJECT_NAME} PROPERTY ENABLE_EXPORTS ON)

# ##############################################################################

enable_testing()
add_subdirectory(test)
