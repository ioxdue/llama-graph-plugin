cmake_minimum_required(VERSION 3.18)
project(passthrough_qwen4 C)

set(SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../sdk" CACHE PATH "Path to exported llama-graph-plugin SDK")

add_library(passthrough_qwen4 SHARED passthrough_qwen4.c)
target_include_directories(passthrough_qwen4 PRIVATE "${SDK_DIR}/include")
target_compile_definitions(passthrough_qwen4 PRIVATE GGML_SHARED GGML_BACKEND_SHARED)
target_link_libraries(passthrough_qwen4 PRIVATE "${SDK_DIR}/lib/ggml.lib" "${SDK_DIR}/lib/ggml-base.lib")
set_target_properties(passthrough_qwen4 PROPERTIES C_STANDARD 11 PREFIX "")
