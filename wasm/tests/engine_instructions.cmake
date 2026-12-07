# Fails unless a WebAssembly file has the instructions that only its speed would show otherwise:
# the gain layer's vector code (every file is compiled for vector instructions, but only the
# layer's _mm_madd_epi16 makes i32x4.dot_i16x8_s) and the shared table's stores as exchanges (only
# the table exchanges 64-bit words; Emscripten's locks exchange 32-bit ones).
# cmake -DOBJDUMP=<llvm-objdump> -DWASM=<file> -P engine_instructions.cmake
execute_process(
  COMMAND "${OBJDUMP}" --disassemble "${WASM}"
  OUTPUT_VARIABLE disassembly
  ERROR_VARIABLE errors
  RESULT_VARIABLE result
)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "${OBJDUMP} could not disassemble ${WASM}: ${errors}")
endif()

function(require_instruction mnemonic meaning)
  string(REGEX MATCHALL "[ \t]${mnemonic}" found "${disassembly}")
  list(LENGTH found count)
  message(STATUS "${WASM}: ${count} ${meaning}")
  if(count EQUAL 0)
    message(FATAL_ERROR "${WASM} has no ${meaning}")
  endif()
endfunction()

require_instruction("i32x4\\.dot_i16x8_s" "vector multiply-adds of the gain layer")
require_instruction("i64\\.atomic\\.rmw\\.xchg" "exchanges that store the shared table's words")
