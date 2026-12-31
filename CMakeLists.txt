cmake_minimum_required(VERSION 3.20)
project(TRANSFORMER_DECODER VERSION 0.3 LANGUAGES CXX)

# Point CMake at LibTorch on the command line, for example:
#   -DCMAKE_PREFIX_PATH=D:/Library/libtorch
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

include(GNUInstallDirs)
include(GenerateExportHeader)

# static .lib by default; -DBUILD_SHARED_LIBS=ON builds a DLL
option(BUILD_SHARED_LIBS "Build the decoder as a DLL / shared library" OFF)

# tests and example are skipped when another project uses add_subdirectory()
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(top_level ON)
else()
    set(top_level OFF)
endif()
option(TRANSFORMER_DECODER_BUILD_APPS "Build the tests and example" ${top_level})

add_library(TRANSFORMER_DECODER
    src/transformer.cpp
    src/embedding.cpp
    src/positionalEncoder.cpp
    src/decoder.cpp
    src/feedForwardNN.cpp
    src/attention.cpp
    src/heads.cpp
)
add_library(TransformerDecoder::TransformerDecoder ALIAS TRANSFORMER_DECODER)

set_target_properties(TRANSFORMER_DECODER PROPERTIES
    EXPORT_NAME TransformerDecoder
    CXX_VISIBILITY_PRESET hidden)

# writes transformer_decoder_export.h (dllexport / dllimport on Windows)
generate_export_header(TRANSFORMER_DECODER)
get_target_property(library_type TRANSFORMER_DECODER TYPE)
if(library_type STREQUAL "STATIC_LIBRARY")
    target_compile_definitions(TRANSFORMER_DECODER PUBLIC TRANSFORMER_DECODER_STATIC_DEFINE)
endif()

# minimum standard; newer LibTorch versions raise it to C++20 themselves
target_compile_features(TRANSFORMER_DECODER PUBLIC cxx_std_17)
target_include_directories(TRANSFORMER_DECODER PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/transformer_decoder>)
target_link_libraries(TRANSFORMER_DECODER PUBLIC ${TORCH_LIBRARIES})
if(MSVC)
    target_compile_options(TRANSFORMER_DECODER PUBLIC /wd4251)  # harmless DLL member warning
endif()

# ---- install, so other projects can use find_package(TransformerDecoder) ----
set(config_dir ${CMAKE_INSTALL_LIBDIR}/cmake/TransformerDecoder)
install(TARGETS TRANSFORMER_DECODER EXPORT TransformerDecoderTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/transformer_decoder)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/transformer_decoder_export.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/transformer_decoder)
install(EXPORT TransformerDecoderTargets NAMESPACE TransformerDecoder:: DESTINATION ${config_dir})
install(FILES cmake/TransformerDecoderConfig.cmake DESTINATION ${config_dir})

# ---- tests and example ----
if(TRANSFORMER_DECODER_BUILD_APPS)
    add_executable(decoder_tests tests/test_decoder.cpp)
    add_executable(decoder_example examples/main.cpp)
    target_link_libraries(decoder_tests PRIVATE TRANSFORMER_DECODER)
    target_link_libraries(decoder_example PRIVATE TRANSFORMER_DECODER)

    if(MSVC)
        # Windows needs the LibTorch DLLs next to the executables.
        # ONE target does the copy, so parallel builds cannot collide.
        file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
        add_custom_target(copy_torch_dlls
            COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:decoder_tests>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS} $<TARGET_FILE_DIR:decoder_tests>
            VERBATIM)
        add_dependencies(decoder_tests copy_torch_dlls)
        add_dependencies(decoder_example copy_torch_dlls)
    endif()

    enable_testing()
    add_test(NAME decoder_tests COMMAND decoder_tests)
endif()
