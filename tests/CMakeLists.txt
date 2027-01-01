cmake_minimum_required(VERSION 3.20)
project(TransformerDecoderBenchmark LANGUAGES CXX)

# Resolve LibTorch ONCE in the top-level project. The fetched Transformer
# library will inherit this exact Torch_DIR instead of discovering another copy.
find_package(Torch CONFIG REQUIRED)

message(STATUS "Benchmark LibTorch version : ${TORCH_VERSION}")
message(STATUS "Benchmark Torch_DIR        : ${Torch_DIR}")
message(STATUS "Benchmark Torch libraries  : ${TORCH_LIBRARIES}")

# Torch_DIR is normally <libtorch-root>/share/cmake/Torch.
get_filename_component(_TORCH_ROOT "${Torch_DIR}/../../.." ABSOLUTE)
message(STATUS "Benchmark LibTorch root    : ${_TORCH_ROOT}")

include(FetchContent)

FetchContent_Declare(
    TransformerDecoder
    GIT_REPOSITORY https://github.com/Jinoasbel/Transformer-Decoder.git
    GIT_TAG v1.0.0
)

FetchContent_MakeAvailable(TransformerDecoder)

add_executable(transformer_benchmark main.cpp)
target_compile_features(transformer_benchmark PRIVATE cxx_std_17)
target_include_directories(transformer_benchmark PRIVATE ${TORCH_INCLUDE_DIRS})

# Apply LibTorch's required compiler flags and explicitly link the same Torch
# libraries discovered above, in addition to the Transformer's exported target.
if(TORCH_CXX_FLAGS)
    separate_arguments(_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(transformer_benchmark PRIVATE ${_TORCH_CXX_FLAGS})
endif()

target_link_libraries(transformer_benchmark PRIVATE
    TransformerDecoder::TransformerDecoder
    ${TORCH_LIBRARIES}
)

# A minimal executable that tests torch::nn::Embedding without the custom
# Transformer library. This helps isolate LibTorch/runtime issues.
add_executable(torch_embedding_smoke torch_embedding_smoke.cpp)
target_compile_features(torch_embedding_smoke PRIVATE cxx_std_17)
target_include_directories(torch_embedding_smoke PRIVATE ${TORCH_INCLUDE_DIRS})
if(TORCH_CXX_FLAGS)
    target_compile_options(torch_embedding_smoke PRIVATE ${_TORCH_CXX_FLAGS})
endif()
target_link_libraries(torch_embedding_smoke PRIVATE ${TORCH_LIBRARIES})

# Put the DLLs belonging to the exact Torch package found above next to each
# executable. The executable directory is searched before PATH on Windows.
if(WIN32)
    file(GLOB _TORCH_DLLS
        "${_TORCH_ROOT}/lib/*.dll"
        "${_TORCH_ROOT}/bin/*.dll"
    )

    foreach(_target transformer_benchmark torch_embedding_smoke)
        if(_TORCH_DLLS)
            add_custom_command(TARGET ${_target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    ${_TORCH_DLLS}
                    $<TARGET_FILE_DIR:${_target}>
                COMMAND_EXPAND_LISTS
                VERBATIM
            )
        endif()
    endforeach()
endif()
