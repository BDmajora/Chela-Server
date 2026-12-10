// SPDX-License-Identifier: Apache-2.0
// The engine is C++17: it concatenates std::filesystem::path::u8string() with std::string, which
// C++20 turns into std::u8string. A compiler that defaults to C++20 (GCC 16) must still build C++17.
#include <filesystem>
#include <string>
#include <type_traits>

static_assert(std::is_same_v<decltype(std::filesystem::path().u8string()), std::string>,
              "path::u8string() returns std::string, as the engine's sources expect");

int main() {
    return 0;
}
