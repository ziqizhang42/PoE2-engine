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

# The nets a list names (nets.csv for minimax, mcts-nets.csv for MCTS), copied into the package
# from their archive in models/, and their manifest entries, appended to the variable named by
# entries_var, and package.json lines, appended to POE2_WASM_NET_EXPORTS and POE2_WASM_NET_FILES.
# The test "the browser package's nets match their records" checks the lists' other columns.
set(POE2_WASM_NET_EXPORTS "")
set(POE2_WASM_NET_FILES "")
function(poe2_wasm_package_nets list built_in_net entries_var)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${list}")
  file(SHA256 "${built_in_net}" built_in_sha256)
  file(STRINGS "${list}" rows REGEX "^[^#]")
  list(POP_FRONT rows)
  set(entries "")
  set(exports "${POE2_WASM_NET_EXPORTS}")
  set(files "${POE2_WASM_NET_FILES}")
  foreach(row IN LISTS rows)
    string(REPLACE "," ";" fields "${row}")
    list(LENGTH fields field_count)
    if(NOT field_count EQUAL 8)
      message(FATAL_ERROR "${list}: a row needs 8 columns: ${row}")
    endif()
    list(GET fields 0 name)
    list(GET fields 1 id)
    list(GET fields 2 design)
    list(GET fields 3 sha256)
    list(GET fields 4 gate_against)
    list(GET fields 5 gate_games)
    list(GET fields 6 gate_score_percent)
    list(GET fields 7 gate_book)
    # models/ names a net by its identity hash, which the ID begins.
    file(GLOB archived "${PROJECT_SOURCE_DIR}/models/candidate-sha256-${id}*.poe2net")
    list(LENGTH archived archived_count)
    if(NOT archived_count EQUAL 1)
      message(FATAL_ERROR "${list}: ${name} is not archived in models/ as ${id}")
    endif()
    file(SHA256 "${archived}" archived_sha256)
    if(NOT archived_sha256 STREQUAL sha256)
      message(FATAL_ERROR "${archived} is not the file of ${name}: its SHA-256 differs")
    endif()
    string(REPLACE "/" "-" packaged_stem "${name}")
    set(packaged "nets/${packaged_stem}.poe2net")
    configure_file("${archived}" "${POE2_WASM_PACKAGE_DIR}/${packaged}" COPYONLY)
    if(sha256 STREQUAL built_in_sha256)
      set(built_in true)
    else()
      set(built_in false)
    endif()
    string(APPEND entries
      "  Object.freeze({\n"
      "    name: \"${name}\",\n"
      "    id: \"${id}\",\n"
      "    sha256: \"${sha256}\",\n"
      "    design: \"${design}\",\n"
      "    file: \"./${packaged}\",\n"
      "    builtIn: ${built_in},\n"
      "    gate: Object.freeze({\n"
      "      against: \"${gate_against}\",\n"
      "      games: ${gate_games},\n"
      "      scorePercent: ${gate_score_percent},\n"
      "      book: \"${gate_book}\",\n"
      "    }),\n"
      "  }),\n")
    string(APPEND exports "    \"./${packaged}\": \"./${packaged}\",\n")
    string(APPEND files "    \"${packaged}\",\n")
  endforeach()
  set(${entries_var} "${entries}" PARENT_SCOPE)
  set(POE2_WASM_NET_EXPORTS "${exports}" PARENT_SCOPE)
  set(POE2_WASM_NET_FILES "${files}" PARENT_SCOPE)
endfunction()

poe2_wasm_package_nets("${CMAKE_CURRENT_SOURCE_DIR}/nets.csv"
                       "${PROJECT_SOURCE_DIR}/engines/minimax/nets/default.poe2net"
                       POE2_WASM_NET_ENTRIES)
poe2_wasm_package_nets("${CMAKE_CURRENT_SOURCE_DIR}/mcts-nets.csv"
                       "${PROJECT_SOURCE_DIR}/engines/mcts/nets/default.poe2net"
                       POE2_WASM_MCTS_NET_ENTRIES)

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
  package/nets.mjs.in
  "${POE2_WASM_PACKAGE_DIR}/nets.mjs"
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
      ${PROJECT_SOURCE_DIR}/tests/fixtures/nets/pattern-gain-v3/reference.poe2net
      ${PROJECT_SOURCE_DIR}/tests/fixtures/nets/pattern-gain-v4/reference.poe2net
      ${POE2_WASM_PACKAGE_DIR}/poe2-table-5x5.bin
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/net_searches.txt
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/mcts_net_searches.txt
      ${PROJECT_SOURCE_DIR}/tests/fixtures/mcts-nets/mcts-v3/reference.poe2net
      ${PROJECT_SOURCE_DIR}/tests/fixtures/mcts-nets/mcts-v4/reference.poe2net
      ${PROJECT_SOURCE_DIR}/tests/fixtures/mcts-nets/mcts-v5/reference.poe2net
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
