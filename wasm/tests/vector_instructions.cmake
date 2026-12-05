# Fails unless a WebAssembly file has vector instructions.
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
string(REGEX MATCHALL "[ \t](v128|i8x16|i16x8|i32x4|i64x2|f32x4|f64x2)\\.[a-z_0-9]+" vectors
  "${disassembly}")
list(LENGTH vectors count)
message(STATUS "${WASM}: ${count} vector instructions")
if(count EQUAL 0)
  message(FATAL_ERROR "${WASM} has no vector instructions")
endif()
