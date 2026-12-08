# The 3x3 table in the repository is what docs/solved-boards.md says makes it: a database of the
# whole game, cut through the full board.
if(NOT DEFINED TABLE_TOOL OR NOT DEFINED TABLE OR NOT DEFINED WORK)
  message(FATAL_ERROR "missing solved-table-3x3 test path")
endif()

file(REMOVE_RECURSE "${WORK}")

function(run_table_tool)
  execute_process(
    COMMAND "${TABLE_TOOL}" ${ARGN}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE command_output
    ERROR_VARIABLE command_error
  )
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "poe2_solved_table ${ARGN} returned ${result}\n${command_output}\n${command_error}")
  endif()
  message(STATUS "${command_output}")
endfunction()

run_table_tool(database 3 "${WORK}/database" --memory-gb 1 --threads 1)
run_table_tool(cut 3 "${WORK}/database" 9 "${WORK}/3x3.poe2table")

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E compare_files "${WORK}/3x3.poe2table" "${TABLE}"
  RESULT_VARIABLE differs
)
if(NOT differs EQUAL 0)
  message(FATAL_ERROR "the table cut from a new 3x3 database differs from ${TABLE}")
endif()
file(REMOVE_RECURSE "${WORK}")
