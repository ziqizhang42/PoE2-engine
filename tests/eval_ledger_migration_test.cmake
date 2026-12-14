if(NOT DEFINED RUNNER OR NOT DEFINED BUILD_DIR OR NOT DEFINED SOURCE_DIR OR
   NOT DEFINED TEST_ROOT)
  message(FATAL_ERROR "missing ledger migration-test path")
endif()

file(REMOVE_RECURSE "${TEST_ROOT}")
file(MAKE_DIRECTORY "${TEST_ROOT}")
configure_file(
  "${SOURCE_DIR}/tests/fixtures/eval-results-v1.csv"
  "${TEST_ROOT}/results.csv"
  COPYONLY
)
execute_process(
  COMMAND "${RUNNER}" eval
          --new-build "${BUILD_DIR}"
          --base "${BUILD_DIR}"
          --new-engine poe2_greedy
          --base-engine poe2_greedy
          --games 2
          --workers 2
          --timeout-ms 1000
          --go-depth 1
          --opening-book "${SOURCE_DIR}/eval/openings/development.txt"
          --shuffle-openings
          --opening-seed 1
          --run-root "${TEST_ROOT}/runs"
          --kind smoke
          --ledger "${TEST_ROOT}/results.csv"
          --handicap-half-points 11
  RESULT_VARIABLE result
  OUTPUT_VARIABLE runner_output
  ERROR_VARIABLE runner_error
)
if(NOT result EQUAL 0)
  message(FATAL_ERROR
    "ledger eval returned ${result}, expected 0\n${runner_output}\n${runner_error}"
  )
endif()

file(STRINGS "${TEST_ROOT}/results.csv" rows)
list(LENGTH rows row_count)
if(NOT row_count EQUAL 3)
  message(FATAL_ERROR "migrated ledger has ${row_count} rows, expected 3")
endif()
list(GET rows 0 header)
list(GET rows 1 historical)
list(GET rows 2 current)
foreach(column valid opening_seed sequential_model sequential_bound_unit sequential_llr normalized_elo
               workers_requested workers_used games_discarded new_engine_version new_net_name
               new_net_id new_net_sha256 base_engine_version base_net_name base_net_id
               base_net_sha256 handicap_half_points)
  string(FIND "${header}" "${column}" position)
  if(position EQUAL -1)
    message(FATAL_ERROR "migrated ledger header is missing ${column}")
  endif()
endforeach()
string(FIND "${historical}" "historical-run" historical_id)
string(FIND "${historical}" "paired_betting_eprocess,score_rate" historical_model)
string(FIND "${current}" "paired_normalized_elo_gsprt,normalized_elo" current_model)
if(historical_id EQUAL -1 OR historical_model EQUAL -1 OR current_model EQUAL -1)
  message(FATAL_ERROR "ledger migration did not preserve and classify its rows")
endif()
# Greedy engines report no net, so the current row's net columns are empty too. Every earlier row
# was played to 5.5 points, and this eval was too.
set(no_nets ",,,,,,,,")
if(NOT historical MATCHES ",1,1,0${no_nets},11$" OR NOT current MATCHES ",2,1,0${no_nets},11$")
  message(FATAL_ERROR "ledger migration did not record worker and net metadata")
endif()

set(net_columns
    ",new_engine_version,new_net_name,new_net_id,new_net_sha256,base_engine_version,base_net_name,base_net_id,base_net_sha256")
string(REGEX REPLACE
       ",workers_requested,workers_used,games_discarded${net_columns},handicap_half_points$" ""
       previous_header "${header}")
string(REGEX REPLACE ",1,1,0${no_nets},11$" "" previous_historical "${historical}")
set(previous_ledger "${TEST_ROOT}/previous-results.csv")
file(WRITE "${previous_ledger}" "${previous_header}\n${previous_historical}\n")
execute_process(
  COMMAND "${RUNNER}" eval
          --new-build "${BUILD_DIR}"
          --base "${BUILD_DIR}"
          --new-engine poe2_greedy
          --base-engine poe2_greedy
          --games 2
          --workers 2
          --timeout-ms 1000
          --go-depth 1
          --opening-book "${SOURCE_DIR}/eval/openings/development.txt"
          --shuffle-openings
          --opening-seed 1
          --run-root "${TEST_ROOT}/previous-runs"
          --kind smoke
          --ledger "${previous_ledger}"
          --handicap-half-points 11
  RESULT_VARIABLE previous_result
  OUTPUT_VARIABLE previous_output
  ERROR_VARIABLE previous_error
)
if(NOT previous_result EQUAL 0)
  message(FATAL_ERROR
    "previous ledger eval returned ${previous_result}\n${previous_output}\n${previous_error}"
  )
endif()
file(STRINGS "${previous_ledger}" previous_rows)
list(LENGTH previous_rows previous_row_count)
list(GET previous_rows 0 migrated_previous_header)
list(GET previous_rows 1 migrated_previous_historical)
list(GET previous_rows 2 previous_current)
if(NOT previous_row_count EQUAL 3 OR NOT migrated_previous_header STREQUAL header OR
   NOT migrated_previous_historical MATCHES ",1,1,0${no_nets},11$" OR
   NOT previous_current MATCHES ",2,1,0${no_nets},11$")
  message(FATAL_ERROR "previous ledger schema was not migrated with worker metadata")
endif()

string(REGEX REPLACE "${net_columns},handicap_half_points$" "" workers_header "${header}")
string(REGEX REPLACE "${no_nets},11$" "" workers_historical "${historical}")
set(workers_ledger "${TEST_ROOT}/workers-results.csv")
file(WRITE "${workers_ledger}" "${workers_header}\n${workers_historical}\n")
execute_process(
  COMMAND "${RUNNER}" eval
          --new-build "${BUILD_DIR}"
          --base "${BUILD_DIR}"
          --new-engine poe2_greedy
          --base-engine poe2_greedy
          --games 2
          --workers 2
          --timeout-ms 1000
          --go-depth 1
          --opening-book "${SOURCE_DIR}/eval/openings/development.txt"
          --shuffle-openings
          --opening-seed 1
          --run-root "${TEST_ROOT}/workers-runs"
          --kind smoke
          --ledger "${workers_ledger}"
          --handicap-half-points 11
  RESULT_VARIABLE workers_result
  OUTPUT_VARIABLE workers_output
  ERROR_VARIABLE workers_error
)
if(NOT workers_result EQUAL 0)
  message(FATAL_ERROR
    "workers ledger eval returned ${workers_result}\n${workers_output}\n${workers_error}"
  )
endif()
file(STRINGS "${workers_ledger}" workers_rows)
list(LENGTH workers_rows workers_row_count)
list(GET workers_rows 0 migrated_workers_header)
list(GET workers_rows 1 migrated_workers_historical)
if(NOT workers_row_count EQUAL 3 OR NOT migrated_workers_header STREQUAL header OR
   NOT migrated_workers_historical STREQUAL historical)
  message(FATAL_ERROR "ledger with worker columns was not migrated with empty net columns")
endif()

# A ledger with net columns and no handicap column, as through 0.17, gains the column.
string(REGEX REPLACE ",handicap_half_points$" "" nets_header "${header}")
string(REGEX REPLACE ",11$" "" nets_historical "${historical}")
set(nets_ledger "${TEST_ROOT}/nets-results.csv")
file(WRITE "${nets_ledger}" "${nets_header}\n${nets_historical}\n")
execute_process(
  COMMAND "${RUNNER}" eval
          --new-build "${BUILD_DIR}"
          --base "${BUILD_DIR}"
          --new-engine poe2_greedy
          --base-engine poe2_greedy
          --games 2
          --workers 2
          --timeout-ms 1000
          --go-depth 1
          --opening-book "${SOURCE_DIR}/eval/openings/development.txt"
          --shuffle-openings
          --opening-seed 1
          --run-root "${TEST_ROOT}/nets-runs"
          --kind smoke
          --ledger "${nets_ledger}"
  RESULT_VARIABLE nets_result
  OUTPUT_VARIABLE nets_output
  ERROR_VARIABLE nets_error
)
if(NOT nets_result EQUAL 0)
  message(FATAL_ERROR "nets ledger eval returned ${nets_result}\n${nets_output}\n${nets_error}")
endif()
file(STRINGS "${nets_ledger}" nets_rows)
list(LENGTH nets_rows nets_row_count)
list(GET nets_rows 0 migrated_nets_header)
list(GET nets_rows 1 migrated_nets_historical)
list(GET nets_rows 2 nets_current)
if(NOT nets_row_count EQUAL 3 OR NOT migrated_nets_header STREQUAL header OR
   NOT migrated_nets_historical STREQUAL historical OR NOT nets_current MATCHES ",14$")
  message(FATAL_ERROR "a ledger with net columns was not migrated with the handicap column")
endif()
