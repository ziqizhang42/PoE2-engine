add_library(poe2_mcts_engine STATIC
  src/engine.cpp
  src/net.cpp
  src/options.cpp
  src/puct.cpp
  src/search.cpp
)

add_library(poe2::mcts_engine ALIAS poe2_mcts_engine)

configure_file(
  src/engine_version.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/poe2/mcts/engine_version.hpp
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
# search's result would depend on the build (docs/mcts.md, Limits).
target_compile_options(poe2_mcts_engine PRIVATE -ffp-contract=off)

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
