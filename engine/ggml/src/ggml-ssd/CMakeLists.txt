# Chela Server core modules depend only on ggml-base and platform facilities.
add_library(ggml-ssd INTERFACE)
target_link_libraries(ggml-ssd INTERFACE ggml-base)
target_include_directories(ggml-ssd INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
add_subdirectory(host)
target_link_libraries(ggml-ssd INTERFACE ggml-ssd-host)
add_subdirectory(settings)
target_link_libraries(ggml-ssd INTERFACE ggml-ssd-settings)
add_subdirectory(platform)
target_link_libraries(ggml-ssd INTERFACE ggml-ssd-platform)

if (LLAMA_SSD_STORE)
    # These constraints belong to production executor integration, not the pure index.
    if (NOT GGML_CPU)
        message(FATAL_ERROR "LLAMA_SSD_STORE requires GGML_CPU=ON for the CPU sink executor")
    endif()
    if (GGML_BACKEND_DL OR GGML_CPU_ALL_VARIANTS)
        message(FATAL_ERROR "LLAMA_SSD_STORE requires GGML_BACKEND_DL=OFF and GGML_CPU_ALL_VARIANTS=OFF; the currently supported store build profile uses direct backend linkage")
    endif()
    add_subdirectory(store)
endif()
# Read rings and the expert-pack reader, on every OS.
add_subdirectory(io)

add_subdirectory(stream)
target_link_libraries(ggml-ssd INTERFACE ggml-ssd-stream)
