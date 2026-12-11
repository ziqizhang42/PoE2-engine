set(POE2_WASM_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
configure_file(
  include/poe2/wasm/version.hpp.in
  "${POE2_WASM_GENERATED_INCLUDE_DIR}/poe2/wasm/version.hpp"
  @ONLY
)

add_library(poe2_wasm_adapter STATIC
  src/adapter.cpp
)

add_library(poe2::wasm_adapter ALIAS poe2_wasm_adapter)

target_include_directories(poe2_wasm_adapter
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${POE2_WASM_GENERATED_INCLUDE_DIR}
)

target_link_libraries(poe2_wasm_adapter
  PUBLIC
    poe2::mcts_engine
    poe2::minimax_engine
    poe2::solved
)

target_compile_features(poe2_wasm_adapter PUBLIC cxx_std_23)

if(NOT POE2_BUILD_WASM)
  return()
endif()

set(POE2_WASM_PACKAGE_DIR "${CMAKE_BINARY_DIR}/package")
file(MAKE_DIRECTORY "${POE2_WASM_PACKAGE_DIR}")

configure_file(
  package/package.json.in
  "${POE2_WASM_PACKAGE_DIR}/package.json"
  @ONLY
)
configure_file(
  package/index.d.ts.in
  "${POE2_WASM_PACKAGE_DIR}/index.d.ts"
  @ONLY
)
configure_file(
  package/index.mjs
  "${POE2_WASM_PACKAGE_DIR}/index.mjs"
  COPYONLY
)
configure_file(
  package/README.md
  "${POE2_WASM_PACKAGE_DIR}/README.md"
  COPYONLY
)
configure_file(
  "${PROJECT_SOURCE_DIR}/engines/solved/tables/5x5.poe2table"
  "${POE2_WASM_PACKAGE_DIR}/poe2-table-5x5.bin"
  COPYONLY
)

add_executable(poe2_engine_wasm
  src/bindings.cpp
)

target_link_libraries(poe2_engine_wasm
  PRIVATE
    poe2::wasm_adapter
)

target_compile_features(poe2_engine_wasm PRIVATE cxx_std_23)

# A helper thread runs in a Worker from a pool that the module makes before it resolves:
# `poe2HelperThreads` Workers, one for each helper, which index.mjs passes, none for an engine on
# one thread. A thread that starts while the calling thread does not return to the event loop needs
# a Worker from the pool, so an empty pool is an error (POOL_SIZE_STRICT=2) instead of a thread that
# never starts. Each search joins its helpers before it returns, which gives their Workers back to
# the pool at once.
#
# The memory is shared, so it cannot move when it grows, and a browser sets aside its largest size
# when it is made. index.mjs makes it (`wasmMemory`) with the largest size the engine's options
# need; MAXIMUM_MEMORY bounds what that may be, and INITIAL_MEMORY is the least it may start at,
# which must hold the engine's data and the calling thread's stack. INITIAL_HEAP cannot be used
# with shared memory. The JavaScript that growing slows only converts requests and results.
# MAXIMUM_MEMORY is the most a 32-bit WebAssembly memory can address, which holds the largest table
# (2048 MiB) beside both boards and the most threads.
#
# A search needs about 0.65 KiB of each thread's stack a ply, 32 KiB at 49 plies, and WebAssembly
# has no guard page to catch an overflow, so each helper gets the calling thread's 1 MiB.
target_link_options(poe2_engine_wasm
  PRIVATE
    --no-entry
    -lembind
    -pthread
    -sMODULARIZE=1
    -sEXPORT_ES6=1
    -sEXPORT_NAME=createPoe2EngineModule
    -sENVIRONMENT=web,worker,node
    -sFILESYSTEM=0
    -sALLOW_MEMORY_GROWTH=1
    -sMAXIMUM_MEMORY=4294967296
    -sINITIAL_MEMORY=16777216
    -sSTACK_SIZE=1048576
    -sDEFAULT_PTHREAD_STACK_SIZE=1048576
    -sNO_EXIT_RUNTIME=1
    -sASSERTIONS=0
    -sINCOMING_MODULE_JS_API=[locateFile,mainScriptUrlOrBlob,wasmMemory]
    -sEXPORTED_RUNTIME_METHODS=[PThread]
    "-sPTHREAD_POOL_SIZE=Module['poe2HelperThreads']"
    -sPTHREAD_POOL_SIZE_STRICT=2
    -Wno-pthreads-mem-growth
)

set_target_properties(poe2_engine_wasm PROPERTIES
  OUTPUT_NAME "poe2-engine"
  SUFFIX ".mjs"
  RUNTIME_OUTPUT_DIRECTORY "${POE2_WASM_PACKAGE_DIR}"
)

add_custom_command(TARGET poe2_engine_wasm POST_BUILD
  COMMAND ${CMAKE_COMMAND} -DSCRIPT=$<TARGET_FILE:poe2_engine_wasm>
    -P ${CMAKE_CURRENT_SOURCE_DIR}/thread_start.cmake
  VERBATIM
)

add_custom_target(poe2_engine_wasm_package
  DEPENDS poe2_engine_wasm
)

if(BUILD_TESTING)
  find_program(POE2_NODE_EXECUTABLE NAMES node nodejs REQUIRED)
  add_test(
    NAME wasm_smoke
    COMMAND
      ${POE2_NODE_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/smoke.mjs
      ${POE2_WASM_PACKAGE_DIR}/index.mjs
      ${POE2_WASM_PACKAGE_DIR}/package.json
      ${POE2_WASM_PACKAGE_DIR}/poe2-engine.wasm
      ${PROJECT_VERSION}
      ${PROJECT_SOURCE_DIR}/engines/minimax/nets/default.poe2net
      ${PROJECT_SOURCE_DIR}/tests/fixtures/nets/pattern-gain-v2/reference.poe2net
      ${POE2_WASM_PACKAGE_DIR}/poe2-table-5x5.bin
  )

  # Both kinds of layer code give the same analyses, and so do the shared table's stores whether
  # they are stores or exchanges, so only the engine file's instructions show what was compiled in.
  find_program(POE2_WASM_OBJDUMP NAMES llvm-objdump HINTS "${EMSCRIPTEN_ROOT_PATH}/../bin" REQUIRED)
  add_test(
    NAME wasm_engine_instructions
    COMMAND
      ${CMAKE_COMMAND}
      -DOBJDUMP=${POE2_WASM_OBJDUMP}
      -DWASM=${POE2_WASM_PACKAGE_DIR}/poe2-engine.wasm
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/engine_instructions.cmake
  )
endif()
