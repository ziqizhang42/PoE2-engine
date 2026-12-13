add_library(poe2_mcts_engine STATIC
  src/net.cpp
  src/puct.cpp
  src/search.cpp
)

# The engine protocol and its options are the native programs'; the browser package searches only.
if(POE2_BUILD_NATIVE_APPS)
  target_sources(poe2_mcts_engine PRIVATE src/engine.cpp src/options.cpp)
  target_link_libraries(poe2_mcts_engine PRIVATE poe2::engine_stdio)
endif()

add_library(poe2::mcts_engine ALIAS poe2_mcts_engine)

configure_file(
  src/engine_version.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/poe2/mcts/engine_version.hpp
  @ONLY
)

# The built-in net is the net file nets/default.poe2net, compiled in byte for byte and loaded
# like any other net file. `poe2-train handoff --apply` on an MCTS recipe replaces that file.
set(POE2_MCTS_BUILT_IN_NET "${CMAKE_CURRENT_SOURCE_DIR}/nets/default.poe2net")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${POE2_MCTS_BUILT_IN_NET}")
file(READ "${POE2_MCTS_BUILT_IN_NET}" POE2_MCTS_BUILT_IN_NET_HEX HEX)
string(LENGTH "${POE2_MCTS_BUILT_IN_NET_HEX}" POE2_MCTS_BUILT_IN_NET_HEX_LENGTH)
math(EXPR POE2_MCTS_BUILT_IN_NET_SIZE "${POE2_MCTS_BUILT_IN_NET_HEX_LENGTH} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," POE2_MCTS_BUILT_IN_NET_BYTES
       "${POE2_MCTS_BUILT_IN_NET_HEX}")
configure_file(
  src/built_in_net_bytes.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/poe2/mcts/built_in_net_bytes.hpp
  @ONLY
)

target_include_directories(poe2_mcts_engine
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}/generated
)

# The net value scores positions with minimax's pattern-gain evaluator and nets.
target_link_libraries(poe2_mcts_engine
  PUBLIC
    poe2::engine_common
    poe2::minimax_engine
)

target_compile_features(poe2_mcts_engine PUBLIC cxx_std_23)

# A fused multiply-add rounds once where a multiply and an add round twice, and only a build for
# a processor that has one uses it (the release build's -march=native). Selection compares
# floating-point means, so one such difference changes the rest of a search: without this, a
# search's result would depend on the build (docs/mcts.md, Limits). Without errno to set, a square
# root is one instruction instead of a branch around a library call, with the same value.
target_compile_options(poe2_mcts_engine PRIVATE -ffp-contract=off -fno-math-errno)

# The browser package searches with the library; the programs and self-play are native only.
if(NOT POE2_BUILD_NATIVE_APPS)
  return()
endif()

add_executable(poe2_mcts
  src/main.cpp
)

target_link_libraries(poe2_mcts
  PRIVATE
    poe2::engine_stdio
    poe2::mcts_engine
)

target_compile_features(poe2_mcts PRIVATE cxx_std_23)

add_executable(poe2_mcts_infer
  src/infer_main.cpp
)

target_link_libraries(poe2_mcts_infer
  PRIVATE
    poe2::mcts_engine
)

target_compile_features(poe2_mcts_infer PRIVATE cxx_std_23)

find_package(Threads REQUIRED)
include(${PROJECT_SOURCE_DIR}/cmake/GitState.cmake)
poe2_git_state(POE2_MCTS_GIT_COMMIT POE2_MCTS_GIT_DIRTY)

configure_file(
  src/selfplay_build.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/poe2/mcts/selfplay_build.hpp
  @ONLY
)

add_library(poe2_mcts_selfplay STATIC
  src/selfplay.cpp
)

add_library(poe2::mcts_selfplay ALIAS poe2_mcts_selfplay)

target_include_directories(poe2_mcts_selfplay
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}/generated
)

target_link_libraries(poe2_mcts_selfplay
  PUBLIC
    poe2::mcts_engine
  PRIVATE
    poe2::minimax_labeling
    Threads::Threads
)

target_compile_features(poe2_mcts_selfplay PUBLIC cxx_std_23)

# Self-play steers its moves by the search's floating-point results, as the search does.
target_compile_options(poe2_mcts_selfplay PRIVATE -ffp-contract=off)
