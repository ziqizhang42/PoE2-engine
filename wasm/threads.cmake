add_executable(poe2_engine_wasm_threads
  src/bindings.cpp
)

# The sources of every library the plain engine file links, with the include directories,
# definitions, and per-file options they are compiled with there.
foreach(library IN ITEMS poe2_game poe2_minimax_engine poe2_solved poe2_wasm_adapter)
  get_target_property(library_directory ${library} SOURCE_DIR)
  get_target_property(library_sources ${library} SOURCES)
  foreach(source IN LISTS library_sources)
    cmake_path(ABSOLUTE_PATH source BASE_DIRECTORY "${library_directory}")
    get_source_file_property(source_options "${source}" DIRECTORY "${library_directory}"
                             COMPILE_OPTIONS)
    if(source_options)
      set_source_files_properties("${source}" PROPERTIES COMPILE_OPTIONS "${source_options}")
    endif()
    target_sources(poe2_engine_wasm_threads PRIVATE "${source}")
  endforeach()
  target_include_directories(poe2_engine_wasm_threads
    PRIVATE $<TARGET_PROPERTY:${library},INCLUDE_DIRECTORIES>
  )
  target_compile_definitions(poe2_engine_wasm_threads
    PRIVATE $<TARGET_PROPERTY:${library},COMPILE_DEFINITIONS>
  )
  target_compile_options(poe2_engine_wasm_threads
    PRIVATE $<TARGET_PROPERTY:${library},COMPILE_OPTIONS>
  )
endforeach()

target_compile_features(poe2_engine_wasm_threads PRIVATE cxx_std_23)
target_compile_options(poe2_engine_wasm_threads PRIVATE -pthread)

# A helper thread runs in a Worker from a pool that the module makes before it resolves:
# `poe2HelperThreads` Workers, one for each helper, which index.mjs passes. A thread that starts
# while the calling thread does not return to the event loop needs a Worker from the pool, so an
# empty pool is an error (POOL_SIZE_STRICT=2) instead of a thread that never starts. Each search
# joins its helpers before it returns, which gives their Workers back to the pool at once.
#
# The memory is shared, so it is declared with its largest size, 2 GiB as in the other file, and
# starts at about the other file's size; INITIAL_HEAP cannot be used with shared memory. It grows
# for the tables before any search, and the JavaScript that growing slows only converts requests
# and results.
#
# A search needs about 0.65 KiB of each thread's stack a ply, 32 KiB at 49 plies, and WebAssembly
# has no guard page to catch an overflow, so each helper gets the calling thread's 1 MiB.
target_link_options(poe2_engine_wasm_threads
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
    -sMAXIMUM_MEMORY=2147483648
    -sINITIAL_MEMORY=35651584
    -sSTACK_SIZE=1048576
    -sDEFAULT_PTHREAD_STACK_SIZE=1048576
    -sNO_EXIT_RUNTIME=1
    -sASSERTIONS=0
    -sINCOMING_MODULE_JS_API=[locateFile,mainScriptUrlOrBlob]
    "-sPTHREAD_POOL_SIZE=Module['poe2HelperThreads']"
    -sPTHREAD_POOL_SIZE_STRICT=2
    -Wno-pthreads-mem-growth
)

set_target_properties(poe2_engine_wasm_threads PROPERTIES
  OUTPUT_NAME "poe2-engine-threads"
  SUFFIX ".mjs"
  RUNTIME_OUTPUT_DIRECTORY "${POE2_WASM_PACKAGE_DIR}"
)
