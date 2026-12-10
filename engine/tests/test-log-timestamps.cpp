// With --log-prefix --log-timestamps, a line starts with the local time and its level; a piece that
// continues a line has no prefix.

#include "log.h"

#include <cstdio>
#include <ctime>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>

#define CHECK(condition) do { if (!(condition)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 1; } } while (0)

int main() {
    const std::string path = "test-log-timestamps.log";
    const std::time_t before = std::time(nullptr);

    common_log * log = common_log_init();
    common_log_set_file(log, path.c_str());
    common_log_set_prefix(log, true);
    common_log_set_timestamps(log, true);
    common_log_add(log, GGML_LOG_LEVEL_INFO, "srv    load_model: loading model '%s'\n", "m.gguf");
    common_log_add(log, GGML_LOG_LEVEL_WARN, "[ssd_cpu_prefill_admission_audit] layer=%d candidates=", 3);
    common_log_add(log, GGML_LOG_LEVEL_CONT, "%d:%d", 7, 16);
    common_log_add(log, GGML_LOG_LEVEL_CONT, "\n");
    common_log_free(log); // writes what is queued and closes the file

    std::ifstream file(path);
    std::stringstream text;
    text << file.rdbuf();
    file.close();
    std::remove(path.c_str());

    std::smatch match;
    const std::string written = text.str();
    const std::regex lines(R"(^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.\d{3} I srv    load_model: loading model 'm\.gguf'\n)"
                           R"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3} W \[ssd_cpu_prefill_admission_audit\] layer=3 candidates=7:16\n$)");
    CHECK(std::regex_match(written, match, lines));

    // The time is the local time of now, not the time since the program started.
    char stamp[32];
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &before);
#else
    localtime_r(&before, &local);
#endif
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%d %H:%M:%S", &local);
    CHECK(match[1].str() >= std::string(stamp));

    std::printf("test-log-timestamps: OK\n");
    return 0;
}
