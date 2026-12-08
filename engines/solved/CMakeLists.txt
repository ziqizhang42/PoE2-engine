add_library(poe2_solved STATIC
  src/analysis.cpp
  src/built_in_table.cpp
  src/solver.cpp
  src/table.cpp
)

add_library(poe2::solved ALIAS poe2_solved)

# The table of the whole 3x3 game is the file tables/3x3.poe2table, compiled in byte for byte.
set(POE2_SOLVED_3X3_TABLE "${CMAKE_CURRENT_SOURCE_DIR}/tables/3x3.poe2table")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${POE2_SOLVED_3X3_TABLE}")
file(READ "${POE2_SOLVED_3X3_TABLE}" POE2_SOLVED_3X3_TABLE_HEX HEX)
string(LENGTH "${POE2_SOLVED_3X3_TABLE_HEX}" POE2_SOLVED_3X3_TABLE_HEX_LENGTH)
math(EXPR POE2_SOLVED_3X3_TABLE_SIZE "${POE2_SOLVED_3X3_TABLE_HEX_LENGTH} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," POE2_SOLVED_3X3_TABLE_BYTES
       "${POE2_SOLVED_3X3_TABLE_HEX}")
configure_file(
  src/built_in_table_bytes.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/poe2/solved/built_in_table_bytes.hpp
  @ONLY
)

target_include_directories(poe2_solved
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}/generated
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
