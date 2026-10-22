#define DROGON_TEST_MAIN
#include <drogon/drogon_test.h>
#include <drogon/drogon.h>

#include <unistd.h>

#include <filesystem>
#include <string>

#include "test_env.h"

DROGON_TEST(BasicTest)
{
    // The server itself is started by main() before the tests run, so there
    // is nothing to do here.
    CHECK(true);
}

int main(int argc, char** argv)
{
    using namespace drogon;

    // Everything happens in a throw away directory: the real data files of
    // the project are never touched by the tests.
    const auto dataDir = std::filesystem::temp_directory_path() /
                         ("octopusui-apitest-" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(dataDir, ec);
    std::filesystem::create_directories(dataDir);

    octopusui::test::startTestServer(dataDir.string());

    const int status = test::run(argc, argv);

    octopusui::test::stopTestServer();

    std::filesystem::remove_all(dataDir, ec);
    return status;
}
