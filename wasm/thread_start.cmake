# Has the engine file's script tell a Worker of the threads in Node without a top-level await.
# cmake -DSCRIPT=<poe2-engine.mjs> -P thread_start.cmake
#
# Emscripten ends the script (EXPORT_ES6 with Node) with a top-level await that reads the Worker's
# workerData in Node. A bundler cannot put a module with a top-level await into a classic Worker's
# script (Vite's default worker format, iife), where a site that bundles index.mjs gets this script
# too. In Node the Worker's instance now starts once the import resolves, and there the Worker's name
# decides nothing, as before, so a runtime that has both starts one instance; in a browser the name
# decides at once, as before.
file(READ "${SCRIPT}" script)
set(awaited_test
  "if[ \t]*\\(isNode\\)[ \t]*isPthread[ \t]*=[ \t]*\\(await import\\([\"']node:worker_threads[\"']\\)\\)\\.workerData[ \t]*===[ \t]*[\"']em-pthread[\"']")
string(REGEX MATCHALL "${awaited_test}" found "${script}")
list(LENGTH found count)
if(NOT count EQUAL 1)
  message(FATAL_ERROR "${SCRIPT} has ${count} Node thread tests with a top-level await, not 1")
endif()
string(REGEX REPLACE "${awaited_test}"
  [[if(isNode){isPthread=false;import("node:worker_threads").then((threads)=>threads.workerData==="em-pthread"&&createPoe2EngineModule())}]]
  script "${script}")
if(script MATCHES "await import\\([\"']node:worker_threads")
  message(FATAL_ERROR "${SCRIPT} still awaits node:worker_threads")
endif()
file(WRITE "${SCRIPT}" "${script}")
