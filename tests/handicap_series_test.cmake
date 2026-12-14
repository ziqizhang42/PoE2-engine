if(NOT DEFINED RUNNER OR NOT DEFINED BUILD_DIR OR NOT DEFINED GREEDY_ENGINE OR
   NOT DEFINED FIRST_LEGAL_ENGINE OR NOT DEFINED SOURCE_DIR OR NOT DEFINED TEST_ROOT)
  message(FATAL_ERROR "missing handicap-test path")
endif()

file(REMOVE_RECURSE "${TEST_ROOT}")

function(run_series output_name)
  execute_process(
    COMMAND "${RUNNER}" series
            --engine-one "${GREEDY_ENGINE}"
            --engine-two "${FIRST_LEGAL_ENGINE}"
            --games 6
            --fixed-sides
            --timeout-ms 1000
            --go-depth 1
            --opening-book "${SOURCE_DIR}/eval/openings/systematic-2ply-v1.txt"
            --shuffle-openings
            --opening-seed 7
            ${ARGN}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE runner_output
    ERROR_VARIABLE runner_error
  )
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "series ${ARGN} returned ${result}\n${runner_output}\n${runner_error}")
  endif()
  string(FIND "${runner_output}" "normal=6 " normal)
  if(normal EQUAL -1)
    message(FATAL_ERROR "series ${ARGN} had abnormal games:\n${runner_output}")
  endif()
  set(${output_name} "${runner_output}" PARENT_SCOPE)
endfunction()

function(game_scores output text)
  string(REGEX MATCHALL "opening_line=[0-9]+ reason=normal winner=[a-z_]+ p1=[0-9]+ p2=[0-9]+"
         games "${text}")
  string(REGEX REPLACE "winner=[a-z_]+ " "" scores "${games}")
  set(${output} "${scores}" PARENT_SCOPE)
endfunction()

run_series(standard)
run_series(none --handicap-half-points 0)
run_series(hopeless --handicap-half-points 1000)

string(FIND "${standard}" "handicap_half_points=14" named)
if(named EQUAL -1)
  message(FATAL_ERROR "a standard series did not name its handicap:\n${standard}")
endif()
string(FIND "${hopeless}" "handicap_half_points=1000" named)
if(named EQUAL -1)
  message(FATAL_ERROR "a series did not name its handicap:\n${hopeless}")
endif()

# Neither engine's moves depend on the handicap, so every game scores the same.
game_scores(standard_scores "${standard}")
game_scores(none_scores "${none}")
game_scores(hopeless_scores "${hopeless}")
if(NOT standard_scores STREQUAL none_scores OR NOT standard_scores STREQUAL hopeless_scores)
  message(FATAL_ERROR "the handicap changed the games:\n${standard}\n${none}\n${hopeless}")
endif()

string(FIND "${hopeless}" "engine_one_wins=0 engine_two_wins=6" all_to_player_two)
if(all_to_player_two EQUAL -1)
  message(FATAL_ERROR "player one won against 500 points:\n${hopeless}")
endif()

# Without a handicap the player with more points wins, and equal points are a draw.
string(REGEX MATCHALL "winner=[a-z_]+ p1=[0-9]+ p2=[0-9]+" none_games "${none}")
foreach(game IN LISTS none_games)
  string(REGEX MATCH "winner=([a-z_]+) p1=([0-9]+) p2=([0-9]+)" parts "${game}")
  set(winner "${CMAKE_MATCH_1}")
  if(CMAKE_MATCH_2 GREATER CMAKE_MATCH_3)
    set(expected engine_one)
  elseif(CMAKE_MATCH_2 LESS CMAKE_MATCH_3)
    set(expected engine_two)
  else()
    set(expected none)
  endif()
  if(NOT winner STREQUAL expected)
    message(FATAL_ERROR "without a handicap ${game} should be won by ${expected}:\n${none}")
  endif()
endforeach()

execute_process(
  COMMAND "${RUNNER}" eval
          --new-build "${BUILD_DIR}"
          --base "${BUILD_DIR}"
          --new-engine poe2_greedy
          --base-engine poe2_greedy
          --games 2
          --go-depth 1
          --opening-book "${SOURCE_DIR}/eval/openings/development.txt"
          --shuffle-openings
          --opening-seed 1
          --run-root "${TEST_ROOT}/eval"
          --kind smoke
          --no-ledger
          --handicap-half-points 41
  RESULT_VARIABLE result
  OUTPUT_VARIABLE runner_output
  ERROR_VARIABLE runner_error
)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "eval at a handicap returned ${result}\n${runner_output}\n${runner_error}")
endif()
file(GLOB manifests "${TEST_ROOT}/eval/*__handicap_41/manifest.json")
list(LENGTH manifests manifest_count)
if(NOT manifest_count EQUAL 1)
  message(FATAL_ERROR "eval at a handicap wrote ${manifest_count} manifests in a run named for it")
endif()
list(GET manifests 0 manifest)
file(READ "${manifest}" manifest_text)
string(FIND "${manifest_text}" "\"handicap_half_points\": 41," recorded)
if(recorded EQUAL -1)
  message(FATAL_ERROR "eval did not record its handicap:\n${manifest_text}")
endif()
get_filename_component(run_dir "${manifest}" DIRECTORY)
file(READ "${run_dir}/command.txt" command_text)
string(FIND "${command_text}" " --handicap-half-points 41 " named)
if(named EQUAL -1)
  message(FATAL_ERROR "eval's command does not name its handicap:\n${command_text}")
endif()

execute_process(
  COMMAND "${RUNNER}" eval
          --new-build "${BUILD_DIR}"
          --base "${BUILD_DIR}"
          --new-engine poe2_greedy
          --base-engine poe2_greedy
          --games 2
          --go-depth 1
          --opening-book "${SOURCE_DIR}/eval/openings/development.txt"
          --shuffle-openings
          --run-root "${TEST_ROOT}/ledger"
          --ledger "${TEST_ROOT}/ledger.csv"
          --kind smoke
          --handicap-half-points 41
  RESULT_VARIABLE result
  OUTPUT_VARIABLE runner_output
  ERROR_VARIABLE runner_error
)
if(result EQUAL 0 OR EXISTS "${TEST_ROOT}/ledger.csv")
  message(FATAL_ERROR "eval recorded a handicap game in a ledger\n${runner_output}")
endif()

# The ledger records 5.5-point games only, so an eval at the standard handicap must not write it.
execute_process(
  COMMAND "${RUNNER}" eval
          --new-build "${BUILD_DIR}"
          --base "${BUILD_DIR}"
          --new-engine poe2_greedy
          --base-engine poe2_greedy
          --games 2
          --go-depth 1
          --opening-book "${SOURCE_DIR}/eval/openings/development.txt"
          --shuffle-openings
          --run-root "${TEST_ROOT}/standard-ledger"
          --ledger "${TEST_ROOT}/standard-ledger.csv"
          --kind smoke
  RESULT_VARIABLE result
  OUTPUT_VARIABLE runner_output
  ERROR_VARIABLE runner_error
)
if(result EQUAL 0 OR EXISTS "${TEST_ROOT}/standard-ledger.csv")
  message(FATAL_ERROR "eval recorded a 7-point game in the 5.5-point ledger\n${runner_output}")
endif()
