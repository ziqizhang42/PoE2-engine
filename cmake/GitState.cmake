# Sets <commit_variable> to the source tree's commit and <dirty_variable> to true when the tree has
# changes, at configure time, for the data a build makes to record which build made it.
function(poe2_git_state commit_variable dirty_variable)
  set(commit "unknown")
  set(dirty false)
  find_package(Git QUIET)
  if(Git_FOUND)
    execute_process(
      COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
      OUTPUT_VARIABLE commit
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    execute_process(
      COMMAND ${GIT_EXECUTABLE} status --porcelain --untracked-files=normal
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
      OUTPUT_VARIABLE status
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(status)
      set(dirty true)
    endif()
  endif()
  set(${commit_variable} "${commit}" PARENT_SCOPE)
  set(${dirty_variable} ${dirty} PARENT_SCOPE)
endfunction()
