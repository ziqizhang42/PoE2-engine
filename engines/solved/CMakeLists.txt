add_library(poe2_solved STATIC
  src/analysis.cpp
  src/solver.cpp
  src/table.cpp
)

add_library(poe2::solved ALIAS poe2_solved)

target_include_directories(poe2_solved
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(poe2_solved PUBLIC cxx_std_23)

if(POE2_BUILD_NATIVE_APPS)
  find_package(Threads REQUIRED)

  add_library(poe2_solved_database STATIC
    src/database.cpp
  )

  add_library(poe2::solved_database ALIAS poe2_solved_database)

  target_link_libraries(poe2_solved_database
    PUBLIC
      poe2::solved
    PRIVATE
      Threads::Threads
  )

  target_compile_features(poe2_solved_database PUBLIC cxx_std_23)

  add_executable(poe2_solved_table
    src/table_main.cpp
  )

  target_link_libraries(poe2_solved_table
    PRIVATE
      poe2::solved_database
  )

  target_compile_features(poe2_solved_table PRIVATE cxx_std_23)
endif()
