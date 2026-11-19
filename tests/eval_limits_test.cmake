if(NOT DEFINED RUNNER OR NOT DEFINED BUILD_DIR OR NOT DEFINED SOURCE_DIR OR
   NOT DEFINED TEST_ROOT)
  message(FATAL_ERROR "missing eval limits-test path")
endif()

file(REMOVE_RECURSE "${TEST_ROOT}")

function(expect_recorded_limits label depth move_time nodes)
  execute_process(
    COMMAND "${RUNNER}" eval
            --new-build "${BUILD_DIR}"
            --base "${BUILD_DIR}"
            --new-engine poe2_greedy
            --base-engine poe2_greedy
            --games 2
            --opening-book "${SOURCE_DIR}/eval/openings/development.txt"
            --shuffle-openings
            --opening-seed 1
            --run-root "${TEST_ROOT}/${label}"
            --kind smoke
            --no-ledger
            ${ARGN}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE runner_output
    ERROR_VARIABLE runner_error
  )
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "eval ${label} returned ${result}\n${runner_output}\n${runner_error}")
  endif()

  file(GLOB manifests "${TEST_ROOT}/${label}/*/manifest.json")
  list(LENGTH manifests manifest_count)
  if(NOT manifest_count EQUAL 1)
    message(FATAL_ERROR "eval ${label} wrote ${manifest_count} manifests, expected 1")
  endif()
  list(GET manifests 0 manifest)
  file(READ "${manifest}" manifest_text)
  foreach(expected "\"go_depth\": ${depth}," "\"go_movetime_ms\": ${move_time},"
                   "\"go_nodes\": ${nodes}")
    string(FIND "${manifest_text}" "${expected}" position)
    if(position EQUAL -1)
      message(FATAL_ERROR "eval ${label} did not record ${expected}:\n${manifest_text}")
    endif()
  endforeach()
endfunction()

expect_recorded_limits(no-limit null 100 null)
expect_recorded_limits(nodes null null 200 --go-nodes 200)
expect_recorded_limits(depth 1 null null --go-depth 1)
expect_recorded_limits(nodes-and-time null 50 200 --go-nodes 200 --go-movetime-ms 50)
