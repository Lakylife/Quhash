cmake_minimum_required(VERSION 3.20)
project(Quhash VERSION 0.8.0 LANGUAGES CXX)

find_package(Threads REQUIRED)
find_package(OpenSSL 3.0 REQUIRED COMPONENTS Crypto)
add_library(quhash STATIC native/quhash.cpp)
add_library(Quhash::quhash ALIAS quhash)
target_link_libraries(quhash PUBLIC OpenSSL::Crypto Threads::Threads)
target_include_directories(quhash PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/native>")
target_compile_features(quhash PUBLIC cxx_std_17)

add_executable(quhash-native native/main.cpp)
target_link_libraries(quhash-native PRIVATE Quhash::quhash)

foreach(target quhash quhash-native)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
endforeach()

include(CTest)
if(BUILD_TESTING)
    set(demo demo 1 4096
        828c118cb720c73b885008935b976cca98b49b5eff08445e8ba3cde0394eac5d
        ea35635673629c562b2cf12d6cfa7a0e40713e387768d3c8f651f70995dec3e8
        00ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff)
    set(proof 00e9d8cc813393721ae3f93a2c5df0fc32a6b577ca21ab9524beaf52e32c24fa)
    add_test(NAME native.digest COMMAND quhash-native digest ${demo} 182)
    set_tests_properties(native.digest PROPERTIES PASS_REGULAR_EXPRESSION "${proof}")
    add_test(NAME native.proof COMMAND quhash-native verify ${demo} 182 ${proof})
    add_test(NAME native.reject COMMAND "${CMAKE_COMMAND}"
        "-DBINARY=$<TARGET_FILE:quhash-native>" "-DCONTEXT=${demo}" "-DPROOF=${proof}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_reject.cmake")
    add_test(NAME native.full COMMAND quhash-native batch ${demo} 182 1 full)
    set_tests_properties(native.full PROPERTIES PASS_REGULAR_EXPRESSION "${proof}")

    add_test(NAME native.scan COMMAND quhash-native scan ${demo} 0 256 full 3)
    set_tests_properties(native.scan PROPERTIES PASS_REGULAR_EXPRESSION
        "\"nonce\":\"182\",\"digest\":\"${proof}\"")

    add_executable(quhash-epoch-reuse tests/epoch_reuse.cpp)
    target_link_libraries(quhash-epoch-reuse PRIVATE Quhash::quhash)
    set_target_properties(quhash-epoch-reuse PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME native.epoch_reuse COMMAND quhash-epoch-reuse)

    find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME native.interoperability COMMAND "${CMAKE_COMMAND}" -E env
            "QUHASH_NATIVE=$<TARGET_FILE:quhash-native>"
            "${Python3_EXECUTABLE}" -B -m unittest -v tests.test_native tests.test_scan)
        set_tests_properties(native.interoperability PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 120)
    endif()
endif()
