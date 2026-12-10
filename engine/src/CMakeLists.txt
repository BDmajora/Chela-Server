llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp" "models/ported/*.cpp")

add_library(llama
            ../include/llama.h
            ../include/llama-ssd.h
            ssd/options.cpp
            ssd/model-adapter.cpp
            ssd/model-source.cpp
            ssd/model-facts.cpp
            ssd/model-pages.cpp
            ssd/dense-homes.cpp
            ssd/expert-homes.cpp
            ssd/kv-backing.cpp
            ssd/ple-reader.cpp
            ssd/ple-warmer.cpp
            llama.cpp
            llama-adapter.cpp
            llama-arch.cpp
            llama-batch.cpp
            llama-chat.cpp
            llama-context.cpp
            llama-cparams.cpp
            llama-grammar.cpp
            llama-graph.cpp
            llama-hparams.cpp
            llama-impl.cpp
            llama-io.cpp
            llama-kv-cache.cpp
            llama-kv-cache-iswa.cpp
            llama-kv-cache-dsa.cpp
            llama-kv-cache-dsv4.cpp
            chelaserver/state-range.cpp
            chelaserver/state-iswa.cpp
            chelaserver/state-dsv4.cpp
            chelaserver/state-dsv4-constants.h
            llama-memory.cpp
            llama-memory-hybrid-idx.cpp
            llama-memory-hybrid.cpp
            llama-memory-hybrid-iswa.cpp
            llama-memory-recurrent.cpp
            llama-mmap.cpp
            llama-model-loader.cpp
            llama-model-saver.cpp
            llama-model.cpp
            llama-quant.cpp
            llama-sampler.cpp
            llama-vocab.cpp
            unicode-data.cpp
            unicode.cpp
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_INSTALL_VERSION}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
)

target_include_directories(llama PRIVATE .)
target_include_directories(llama PRIVATE ../ggml/src/ggml-cpu)
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

target_link_libraries(llama PUBLIC ggml)
target_link_libraries(llama PRIVATE ggml-ssd)
target_include_directories(llama PRIVATE ../ggml/src)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

# llama owns each context's source index; the CPU sink and the CUDA transport borrow its source view.
if (LLAMA_SSD_STORE)
    target_link_libraries(llama PRIVATE ggml-ssd-c0-store)
    target_compile_definitions(llama PRIVATE LLAMA_SSD_STORE=1)
endif()
