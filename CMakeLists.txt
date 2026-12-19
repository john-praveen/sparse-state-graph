cmake_minimum_required(VERSION 3.16)
project(sparse_state_graph VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SSG_BUILD_TESTS "Build the GoogleTest unit tests" ON)
option(SSG_BUILD_BENCHMARKS "Build the benchmarks" ON)
option(SSG_SANITIZE "Build with AddressSanitizer (+ UBSan on GCC/Clang)" OFF)

# Single-config generators (Makefiles, Ninja) build an unoptimised binary unless told otherwise.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Sanitizers have to be switched on for everything (our code, GoogleTest, ...), so this is global.
if(SSG_SANITIZE)
  if(MSVC)
    # MSVC only has AddressSanitizer, and it does not work together with the /RTC checks.
    string(REGEX REPLACE "/RTC[1csu]+" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
    add_compile_options(/fsanitize=address)
  else()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
    add_link_options(-fsanitize=address,undefined)
  endif()
endif()

# Turn on warnings for our own targets only.
function(ssg_enable_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endfunction()

# ---- the library -------------------------------------------------------------
add_library(ssg
  src/tokenizer.cpp
  src/graph.cpp
  src/compact_graph.cpp
  src/hybrid_graph.cpp
  src/util.cpp
)
target_include_directories(ssg PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
ssg_enable_warnings(ssg)

# ---- the command line tool ---------------------------------------------------
add_executable(ssg_cli src/main.cpp)
target_link_libraries(ssg_cli PRIVATE ssg)
set_target_properties(ssg_cli PROPERTIES OUTPUT_NAME ssg)
ssg_enable_warnings(ssg_cli)

# ---- tests -------------------------------------------------------------------
if(SSG_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)  # use the same C runtime as our code on Windows
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  include(GoogleTest)
  add_executable(ssg_tests
    tests/tokenizer_test.cpp
    tests/graph_test.cpp
    tests/model_test.cpp
    tests/compact_graph_test.cpp
    tests/hybrid_graph_test.cpp
    tests/persistence_test.cpp
    tests/util_test.cpp
  )
  target_link_libraries(ssg_tests PRIVATE ssg GTest::gtest_main)
  ssg_enable_warnings(ssg_tests)
  gtest_discover_tests(ssg_tests)
endif()

# ---- benchmarks --------------------------------------------------------------
if(SSG_BUILD_BENCHMARKS)
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(WARNING "Benchmarks in a Debug build are 5-10x slower and meaningless. Use -DCMAKE_BUILD_TYPE=Release.")
  endif()
  include(FetchContent)
  FetchContent_Declare(benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.8.3)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)

  # Google Benchmark micro-benchmarks (learn / query speed, with synthetic text).
  add_executable(ssg_micro_bench benchmarks/micro_bench.cpp)
  target_link_libraries(ssg_micro_bench PRIVATE ssg benchmark::benchmark)
  ssg_enable_warnings(ssg_micro_bench)

  # The TinyShakespeare report: speed, latency, memory and perplexity, engine vs baseline.
  add_executable(ssg_report benchmarks/report.cpp)
  target_link_libraries(ssg_report PRIVATE ssg)
  if(WIN32)
    target_link_libraries(ssg_report PRIVATE psapi)
  endif()
  ssg_enable_warnings(ssg_report)
endif()
