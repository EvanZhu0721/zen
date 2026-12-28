cmake_minimum_required(VERSION 3.20)
project(zen LANGUAGES CXX)
if(NOT MINGW OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "Zen requires 64-bit MinGW-w64 on Windows")
endif()

# Use the pinned upstream source list and model unity builds. Replace only
# the modified translation units. No edits in the supplied checkout.
set(BUILD_SHARED_LIBS ON)
set(LLAMA_VERSION_BASE 1.1.1)
set(LLAMA_VERSION_MAJOR 1)
set(LLAMA_BUILD_COMMIT b13171)
function(llama_add_compile_flags)
endfunction()
add_library(ggml INTERFACE)
target_include_directories(ggml INTERFACE "${LLAMA_SRC}/ggml/include")
target_link_libraries(ggml INTERFACE "${RUNTIME}/ggml.dll" "${RUNTIME}/ggml-cpu-zen4.dll" "${RUNTIME}/ggml-base.dll")
add_subdirectory("${LLAMA_SRC}/src" upstream)
get_target_property(units llama SOURCES)
list(FILTER units EXCLUDE REGEX "(^|/)(llama-context|llama-memory-recurrent|llama-graph|llama-mmap|qwen4exp)\\.cpp$")
set_property(TARGET llama PROPERTY SOURCES "${units}")

set(gen "${CMAKE_BINARY_DIR}/generated")
set(trunk "${CMAKE_SOURCE_DIR}/native/trunk.cpp")
if(ZEN_SWELL)
    set(trunk "${gen}/trunk.cpp")
endif()
set(added "${gen}/llama-context.cpp" "${gen}/llama-memory-recurrent.cpp"
          "${gen}/llama-mmap.cpp" "${gen}/llama-graph.cpp"
          "${gen}/qwen4exp.cpp" "${gen}/schedule.cpp" "${trunk}")
target_sources(llama PRIVATE ${added})
set_source_files_properties(${added} TARGET_DIRECTORY llama PROPERTIES
    SKIP_UNITY_BUILD_INCLUSION ON COMPILE_OPTIONS "-O3")
target_include_directories(llama PRIVATE "${gen}" native "${LLAMA_SRC}/src/models" "${LLAMA_SRC}/ggml/src")
target_compile_definitions(llama PRIVATE _WIN32_WINNT=0x0A00)
target_link_options(llama PRIVATE -static)
set_target_properties(llama PROPERTIES PREFIX "" OUTPUT_NAME trunk RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
