if(NOT DEFINED RUNNER OR NOT DEFINED ENGINE OR NOT DEFINED SOURCE_DIR OR NOT DEFINED TEST_ROOT
   OR NOT DEFINED NODES)
  message(FATAL_ERROR "missing plausible-openings test path")
endif()

file(REMOVE_RECURSE "${TEST_ROOT}")
file(MAKE_DIRECTORY "${TEST_ROOT}")

function(run_runner)
  execute_process(
    COMMAND "${RUNNER}" openings ${ARGN}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE runner_output
    ERROR_VARIABLE runner_error
  )
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "openings ${ARGV0} returned ${result}\n${runner_output}\n${runner_error}")
  endif()
endfunction()

# Games to 7 points: the handicap comes from the runs' manifests, and the correction and its books
# record it.
file(COPY "${SOURCE_DIR}/tests/fixtures/opening-balance-run/" DESTINATION "${TEST_ROOT}/run-14")
file(WRITE "${TEST_ROOT}/run-14/manifest.json" "{\n  \"handicap_half_points\": 14\n}\n")
run_runner(fit-balance
  --run "${TEST_ROOT}/run-14"
  --engine "${ENGINE}"
  --nodes ${NODES}
  --hash-mb 1
  --min-openings 4
  --out "${TEST_ROOT}/correction-14.txt"
)
file(STRINGS "${TEST_ROOT}/correction-14.txt" handicap_line REGEX "^handicap_half_points=14$")
if(NOT handicap_line)
  message(FATAL_ERROR "a correction does not record the handicap its games were played to")
endif()
execute_process(
  COMMAND "${RUNNER}" openings fit-balance
          --run "${TEST_ROOT}/run-14"
          --run "${SOURCE_DIR}/tests/fixtures/opening-balance-run"
          --engine "${ENGINE}"
          --nodes ${NODES}
          --hash-mb 1
          --min-openings 4
          --out "${TEST_ROOT}/correction-mixed.txt"
  RESULT_VARIABLE mixed_result
  OUTPUT_QUIET
  ERROR_VARIABLE mixed_error
)
string(FIND "${mixed_error}" "different handicaps" refused)
if(mixed_result EQUAL 0 OR refused EQUAL -1 OR EXISTS "${TEST_ROOT}/correction-mixed.txt")
  message(FATAL_ERROR "a correction was fitted on games to different handicaps\n${mixed_error}")
endif()

foreach(workers 1 3)
  run_runner(generate-balanced
    --development-out "${TEST_ROOT}/plausible-${workers}/development.txt"
    --holdout-out "${TEST_ROOT}/plausible-${workers}/holdout.txt"
    --correction "${TEST_ROOT}/correction-14.txt"
    --engine "${ENGINE}"
    --plies 4
    --per-length 6
    --threshold 30
    --seed 7
    --sources random,plausible
    --plausible-nodes 50
    --previous-development "${SOURCE_DIR}/eval/openings/development.txt"
    --previous-development "${SOURCE_DIR}/eval/openings/development-v2.txt"
    --previous-holdout "${SOURCE_DIR}/eval/openings/holdout.txt"
    --previous-holdout "${SOURCE_DIR}/eval/openings/holdout-v2.txt"
    --workers ${workers}
  )
  run_runner(generate-candidates
    --out "${TEST_ROOT}/candidates-${workers}.txt"
    --engine "${ENGINE}"
    --hash-mb 1
    --plies 2,4
    --per-length 6
    --seed 7
    --plausible-nodes 50
    --workers ${workers}
  )
endforeach()
foreach(book plausible-1/development plausible-1/holdout candidates-1)
  string(REPLACE "-1" "-3" other "${book}")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E compare_files "${TEST_ROOT}/${book}.txt" "${TEST_ROOT}/${other}.txt"
    RESULT_VARIABLE book_differs
  )
  if(NOT book_differs EQUAL 0)
    message(FATAL_ERROR "the ${book} book depends on the number of workers")
  endif()
endforeach()
file(READ "${TEST_ROOT}/plausible-1/development.txt" plausible_book)
foreach(expected "# handicap_half_points=14\n" "# sources=random,plausible\n"
                 "# plausible_nodes=50 plausible_moves=4 plausible_window=2.00\n"
                 "# stratum_4_plausible=3 " "# stratum_4_random=3 " "# depth_count_4=6 "
                 " source=plausible\n" " source=random\n"
                 "/eval/openings/development.txt fnv1a64:553d3b06c145a713\n# previous_development="
                 "/eval/openings/development-v2.txt fnv1a64:7d1344d4c57abc5e\n")
  string(FIND "${plausible_book}" "${expected}" found)
  if(found EQUAL -1)
    message(FATAL_ERROR "the balanced book does not hold ${expected}:\n${plausible_book}")
  endif()
endforeach()
file(READ "${TEST_ROOT}/candidates-1.txt" candidates)
foreach(expected "# generator=candidates\n" "# count=321\n" "# stratum_2_systematic=315\n"
                 "# stratum_4_plausible=3\n" "# stratum_4_random=3\n" "  # source=plausible\n")
  string(FIND "${candidates}" "${expected}" found)
  if(found EQUAL -1)
    message(FATAL_ERROR "the candidate book does not hold ${expected}:\n${candidates}")
  endif()
endforeach()
