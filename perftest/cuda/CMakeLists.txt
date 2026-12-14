# perf-gpu.sh and the perf page build this directory inside trees that predate
# FINUFFT_GPU_LANG; those build CUDA.
if(NOT DEFINED FINUFFT_GPU_LANG)
    set(FINUFFT_GPU_LANG CUDA)
endif()
set_source_files_properties(cuperftest.cu binsize_sweep.cu PROPERTIES LANGUAGE ${FINUFFT_GPU_LANG})
find_package(Threads REQUIRED)
add_executable(cuperftest cuperftest.cu)
# std::thread reaches cuperftest through a header; only cudart linked pthread for it.
target_link_libraries(cuperftest PRIVATE cufinufft Threads::Threads)
# Named rather than inherited: the docs page builds this harness against every
# release it plots, and the older cufinufft targets export no include directory.
target_include_directories(cuperftest PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_compile_features(cuperftest PRIVATE cxx_std_17)
set_target_properties(
    cuperftest
    PROPERTIES
        LINKER_LANGUAGE ${FINUFFT_GPU_LANG}
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        ${FINUFFT_GPU_LANG}_STANDARD 17
        ${FINUFFT_GPU_LANG}_STANDARD_REQUIRED ON
)

add_executable(binsize_sweep binsize_sweep.cu)
target_link_libraries(binsize_sweep PRIVATE cufinufft)
target_compile_features(binsize_sweep PRIVATE cxx_std_17)
set_target_properties(
    binsize_sweep
    PROPERTIES
        LINKER_LANGUAGE ${FINUFFT_GPU_LANG}
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        ${FINUFFT_GPU_LANG}_STANDARD 17
        ${FINUFFT_GPU_LANG}_STANDARD_REQUIRED ON
)
