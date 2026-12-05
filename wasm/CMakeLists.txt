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

# Two engine files that differ only in the gain layer of design pattern-gain-v2:
# poe2-engine.wasm has no vector instructions, so that every browser can load it, and
# poe2-engine-simd.wasm computes the layer with WebAssembly's 128-bit vector instructions, which
# Emscripten makes from the layer's SSE4.1 code. Each is linked to JavaScript glue of its own, and
# the package ships one, so the build stops unless the two are the same.
set(POE2_WASM_SIMD_DIR "${CMAKE_CURRENT_BINARY_DIR}/simd")

function(poe2_add_engine_file target output_dir)
  add_library(${target}_gain_layer OBJECT
    "${PROJECT_SOURCE_DIR}/engines/minimax/src/gain_layer.cpp"
  )
  target_link_libraries(${target}_gain_layer PRIVATE poe2::minimax_engine)
  target_compile_options(${target}_gain_layer PRIVATE ${ARGN})

  add_executable(${target}
    src/bindings.cpp
  )

  target_link_libraries(${target}
    PRIVATE
      poe2::wasm_adapter
      ${target}_gain_layer
  )

  target_compile_features(${target} PRIVATE cxx_std_23)

  target_link_options(${target}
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

  set_target_properties(${target} PROPERTIES
    OUTPUT_NAME "poe2-engine"
    SUFFIX ".mjs"
    RUNTIME_OUTPUT_DIRECTORY "${output_dir}"
  )
endfunction()

poe2_add_engine_file(poe2_engine_wasm "${POE2_WASM_PACKAGE_DIR}")
poe2_add_engine_file(poe2_engine_wasm_simd "${POE2_WASM_SIMD_DIR}" -msimd128 -msse4.1)

add_custom_command(
  OUTPUT "${POE2_WASM_PACKAGE_DIR}/poe2-engine-simd.wasm"
  COMMAND
    ${CMAKE_COMMAND} -E compare_files
    "${POE2_WASM_PACKAGE_DIR}/poe2-engine.mjs"
    "${POE2_WASM_SIMD_DIR}/poe2-engine.mjs"
  COMMAND
    ${CMAKE_COMMAND} -E copy
    "${POE2_WASM_SIMD_DIR}/poe2-engine.wasm"
    "${POE2_WASM_PACKAGE_DIR}/poe2-engine-simd.wasm"
  DEPENDS poe2_engine_wasm poe2_engine_wasm_simd
  COMMENT "Checking that both engine files use the same JavaScript glue"
  VERBATIM
)

add_custom_target(poe2_engine_wasm_package ALL
  DEPENDS "${POE2_WASM_PACKAGE_DIR}/poe2-engine-simd.wasm"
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
      ${POE2_WASM_PACKAGE_DIR}/poe2-engine-simd.wasm
      ${PROJECT_SOURCE_DIR}/tests/fixtures/nets/pattern-gain-v1/reference.poe2net
  )

  find_program(POE2_WASM_OBJDUMP NAMES llvm-objdump HINTS "${EMSCRIPTEN_ROOT_PATH}/../bin" REQUIRED)
  foreach(engine_file IN ITEMS poe2-engine poe2-engine-simd)
    if(engine_file STREQUAL "poe2-engine")
      set(expect_vectors OFF)
    else()
      set(expect_vectors ON)
    endif()
    add_test(
      NAME wasm_vector_instructions_${engine_file}
      COMMAND
        ${CMAKE_COMMAND}
        -DOBJDUMP=${POE2_WASM_OBJDUMP}
        -DWASM=${POE2_WASM_PACKAGE_DIR}/${engine_file}.wasm
        -DEXPECT_VECTORS=${expect_vectors}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/vector_instructions.cmake
    )
  endforeach()
endif()
