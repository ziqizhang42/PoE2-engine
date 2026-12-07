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
    poe2::minimax_engine
    poe2::solved
)

target_compile_features(poe2_wasm_adapter PUBLIC cxx_std_23)

if(NOT POE2_BUILD_WASM)
  return()
endif()

set(POE2_WASM_PACKAGE_DIR "${CMAKE_BINARY_DIR}/package")
file(MAKE_DIRECTORY "${POE2_WASM_PACKAGE_DIR}")

# The engine file that searches on several threads. WebAssembly with threads needs every object
# compiled for shared memory, so it compiles the engine's sources again, with -pthread. A site
# loads it only when it asks for threads and the page can run them. Without it the package
# searches on one thread everywhere.
option(POE2_WASM_THREADS "Build the browser package's engine file that searches on threads" ON)
if(POE2_WASM_THREADS)
  set(POE2_WASM_THREADED_ENGINE_FILES [[{
  script: new URL("./poe2-engine-threads.mjs", import.meta.url),
  wasm: new URL("./poe2-engine-threads.wasm", import.meta.url),
}]])
  set(POE2_WASM_THREADED_ENGINE_EXPORTS "
    \"./poe2-engine-threads.mjs\": \"./poe2-engine-threads.mjs\",
    \"./poe2-engine-threads.wasm\": \"./poe2-engine-threads.wasm\",")
  set(POE2_WASM_THREADED_ENGINE_PACKAGE_FILES "
    \"poe2-engine-threads.mjs\",
    \"poe2-engine-threads.wasm\",")
else()
  set(POE2_WASM_THREADED_ENGINE_FILES "undefined")
  set(POE2_WASM_THREADED_ENGINE_EXPORTS "")
  set(POE2_WASM_THREADED_ENGINE_PACKAGE_FILES "")
endif()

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
  @ONLY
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

target_link_options(poe2_engine_wasm
  PRIVATE
    --no-entry
    -lembind
    -sMODULARIZE=1
    -sEXPORT_ES6=1
    -sEXPORT_NAME=createPoe2EngineModule
    -sENVIRONMENT=web,worker,node
    -sFILESYSTEM=0
    -sALLOW_MEMORY_GROWTH=1
    -sINITIAL_HEAP=33554432
    -sSTACK_SIZE=1048576
    -sNO_EXIT_RUNTIME=1
    -sASSERTIONS=0
)

set_target_properties(poe2_engine_wasm PROPERTIES
  OUTPUT_NAME "poe2-engine"
  SUFFIX ".mjs"
  RUNTIME_OUTPUT_DIRECTORY "${POE2_WASM_PACKAGE_DIR}"
)

if(POE2_WASM_THREADS)
  include(threads.cmake)
endif()

add_custom_target(poe2_engine_wasm_package
  DEPENDS poe2_engine_wasm $<$<BOOL:${POE2_WASM_THREADS}>:poe2_engine_wasm_threads>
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

  # Both kinds of layer code give the same analyses, so only the engine file's instructions show
  # that the vector code was compiled in.
  find_program(POE2_WASM_OBJDUMP NAMES llvm-objdump HINTS "${EMSCRIPTEN_ROOT_PATH}/../bin" REQUIRED)
  add_test(
    NAME wasm_vector_instructions
    COMMAND
      ${CMAKE_COMMAND}
      -DOBJDUMP=${POE2_WASM_OBJDUMP}
      -DWASM=${POE2_WASM_PACKAGE_DIR}/poe2-engine.wasm
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/vector_instructions.cmake
  )
  if(POE2_WASM_THREADS)
    add_test(
      NAME wasm_threads_vector_instructions
      COMMAND
        ${CMAKE_COMMAND}
        -DOBJDUMP=${POE2_WASM_OBJDUMP}
        -DWASM=${POE2_WASM_PACKAGE_DIR}/poe2-engine-threads.wasm
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/vector_instructions.cmake
    )
  endif()
endif()
