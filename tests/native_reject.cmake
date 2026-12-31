# WILL_FAIL accepts any nonzero status, including malformed input and runtime errors.
execute_process(
    COMMAND "${BINARY}" verify ${CONTEXT} 183 "${PROOF}"
    RESULT_VARIABLE status
    OUTPUT_VARIABLE reply
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT status STREQUAL "1" OR NOT reply STREQUAL "Invalid proof.")
    message(FATAL_ERROR "Expected proof rejection (exit 1), got ${status} with '${reply}'")
endif()
