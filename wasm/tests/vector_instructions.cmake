# Fails unless a WebAssembly file has the gain layer's vector code: every file is compiled for
# vector instructions, but only the layer's _mm_madd_epi16 makes i32x4.dot_i16x8_s.
# cmake -DOBJDUMP=<llvm-objdump> -DWASM=<file> -P vector_instructions.cmake
execute_process(
  COMMAND "${OBJDUMP}" --disassemble "${WASM}"
  OUTPUT_VARIABLE disassembly
  ERROR_VARIABLE errors
  RESULT_VARIABLE result
)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "${OBJDUMP} could not disassemble ${WASM}: ${errors}")
endif()
string(REGEX MATCHALL "[ \t]i32x4\\.dot_i16x8_s" products "${disassembly}")
list(LENGTH products count)
message(STATUS "${WASM}: ${count} vector multiply-adds of the gain layer")
if(count EQUAL 0)
  message(FATAL_ERROR "${WASM} has no vector multiply-add of the gain layer")
endif()
