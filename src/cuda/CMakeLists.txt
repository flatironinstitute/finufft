include(staticAnalysis)

set(SRC_CUDA
    fft.cu
    heuristics.cu
    makeplan.cu
    setpts.cu
    execute.cu
    spread_blockgather_inst.cu
    # No kernels, but their signatures carry thrust::complex, whose mangled name
    # holds an inline namespace only nvcc tags with the target architectures: a
    # host-compiled TU would call symbols no .cu file defines.
    c_interface.cu
    spreadinterp.cu
)
set(SRC ${SRC_CUDA})

# Per-method per-dim instantiation TUs. Each *_inst.cu is compiled once
# per dim (1, 2, 3) with -DCUFINUFFT_DIM=<dim> via configure_file copies
# in the build dir. Splitting per (method, dim) maximizes nvcc parallelism
# without duplicating source files in the tree.
set(CUFINUFFT_PER_DIM_METHODS
    spread_nupts_driven
    spread_subprob
    spread_output_driven
    interp_nupts_driven
    interp_subprob
)
foreach(method ${CUFINUFFT_PER_DIM_METHODS})
    foreach(dim 1 2 3)
        set(_gen ${CMAKE_CURRENT_BINARY_DIR}/${method}_${dim}d.cu)
        configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${method}_inst.cu ${_gen} COPYONLY)
        set_source_files_properties(
            ${_gen}
            PROPERTIES COMPILE_DEFINITIONS "CUFINUFFT_DIM=${dim}" LANGUAGE ${FINUFFT_GPU_LANG}
        )
        list(APPEND SRC ${_gen})
    endforeach()
endforeach()

set(CUFINUFFT_INCLUDE_DIRS
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/contrib>
    $<INSTALL_INTERFACE:include>
)
if(FINUFFT_GPU STREQUAL "CUDA")
    list(
        APPEND CUFINUFFT_INCLUDE_DIRS
        $<TARGET_PROPERTY:CUDA::cudart,INTERFACE_INCLUDE_DIRECTORIES>
        $<TARGET_PROPERTY:CUDA::cufft,INTERFACE_INCLUDE_DIRECTORIES>
    )
else()
    # The CUDA-named headers that map to HIP (see cmake/hip_setup.cmake).
    list(
        APPEND CUFINUFFT_INCLUDE_DIRS
        $<BUILD_INTERFACE:${FINUFFT_HIP_SHIM_DIR}>
        $<TARGET_PROPERTY:roc::rocthrust,INTERFACE_INCLUDE_DIRECTORIES>
        $<TARGET_PROPERTY:roc::rocprim,INTERFACE_INCLUDE_DIRECTORIES>
    )
endif()

set(CUFINUFFT_INCLUDE_DIRS ${CUFINUFFT_INCLUDE_DIRS} PARENT_SCOPE)

list(APPEND FINUFFT_CUDA_FLAGS $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --extra-device-vectorization>)
# -Wextra / -Wall are GCC/Clang spellings; nvcc forwards them to the host
# compiler via -forward-unknown-to-host-compiler, where MSVC rejects /Wextra
# with D8021. Only emit them when the host compiler understands them.
if(NOT MSVC)
    list(APPEND FINUFFT_CUDA_FLAGS $<$<COMPILE_LANGUAGE:CUDA>:-Wextra -Wall>)
endif()

if(FINUFFT_SHARED_LINKING)
    add_library(cufinufft SHARED ${SRC})
else()
    add_library(cufinufft STATIC ${SRC})
endif()
set_source_files_properties(${SRC_CUDA} PROPERTIES LANGUAGE ${FINUFFT_GPU_LANG})

enable_static_analysis(cufinufft)
set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION ${FINUFFT_INTERPROCEDURAL_OPTIMIZATION})
add_library(finufft::cufinufft ALIAS cufinufft)
target_include_directories(cufinufft PUBLIC ${CUFINUFFT_INCLUDE_DIRS})
# Generated per-dim instantiation TUs in build dir need to find
# spreadinterp_common.cuh (shared device-helper header) in the source dir.
target_include_directories(cufinufft PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# set target build location
set_target_properties(cufinufft PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

if(FINUFFT_SHARED_LINKING AND FINUFFT_BUILD_TESTS)
    set(FINUFFT_CUDA_VISIBILITY_PRESET default)
else()
    set(FINUFFT_CUDA_VISIBILITY_PRESET hidden)
endif()

set_target_properties(
    cufinufft
    PROPERTIES
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        # RDC is disabled: no cross-TU __device__ calls exist (all device
        # helpers are inline/__forceinline__/template in headers, all
        # __global__ kernels are launched from the same TU that defines
        # them). Turning this off skips the device-link step, enables
        # whole-program inlining within each TU, and avoids MSVC + nvcc
        # toolchain quirks. Reintroduce only if a future feature genuinely
        # needs cross-TU device calls.
        CUDA_SEPARABLE_COMPILATION OFF
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        INTERPROCEDURAL_OPTIMIZATION ${FINUFFT_INTERPROCEDURAL_OPTIMIZATION}
        POSITION_INDEPENDENT_CODE ${FINUFFT_POSITION_INDEPENDENT_CODE}
        LINKER_LANGUAGE ${FINUFFT_GPU_LANG}
        CXX_VISIBILITY_PRESET ${FINUFFT_CUDA_VISIBILITY_PRESET}
        CUDA_VISIBILITY_PRESET ${FINUFFT_CUDA_VISIBILITY_PRESET}
        VISIBILITY_INLINES_HIDDEN YES
        CUDA_RUNTIME_LIBRARY Shared
        WINDOWS_EXPORT_ALL_SYMBOLS NO
)

# The interface stays at C++17 in every build, so the installed package asks a consumer
# for the same standard whether or not it was built in CI.
target_compile_features(cufinufft PUBLIC cxx_std_17)
if(DEFINED ENV{GITHUB_ACTIONS} AND "$ENV{GITHUB_ACTIONS}" STREQUAL "true" AND MSVC)
    message(STATUS "GITHUB_ACTIONS on Windows using c++20 for cufinufft")
    target_compile_features(cufinufft PRIVATE cxx_std_20 cuda_std_20)
else()
    string(TOLOWER ${FINUFFT_GPU_LANG} gpu_lang)
    target_compile_features(cufinufft PRIVATE ${gpu_lang}_std_17)
endif()
target_compile_options(cufinufft PUBLIC ${FINUFFT_CUDA_FLAGS})

if(FINUFFT_SHARED_LINKING)
    target_compile_definitions(cufinufft PRIVATE FINUFFT_DLL)
    if(WIN32)
        target_compile_definitions(cufinufft PRIVATE dll_EXPORTS)
    endif()
endif()

# BUILD_INTERFACE exposes deps to the library itself and to all build consumers
# (tests, examples) without requiring them to list dependencies explicitly.
# Shared library consumers don't need these re-exposed: the .so encodes its own
# runtime deps and CCCL is header-only with nothing to link.
target_link_libraries(
    cufinufft
    PUBLIC "$<BUILD_INTERFACE:${FINUFFT_GPU_LIBS}>" $<BUILD_INTERFACE:finufft_common> $<BUILD_INTERFACE:poet::poet>
)

if(FINUFFT_ENABLE_INSTALL AND FINUFFT_STATIC_LINKING)
    target_link_libraries(
        cufinufft
        INTERFACE "$<INSTALL_INTERFACE:${FINUFFT_GPU_RUNTIME_LIBS}>" $<INSTALL_INTERFACE:finufft_common>
    )
endif()

check_cxx_compiler_flag(-Wno-deprecated-declarations FINUFFT_HAS_NO_DEPRECATED_DECLARATIONS)
# disable deprecated warnings for tests if supported
if(FINUFFT_HAS_NO_DEPRECATED_DECLARATIONS)
    target_compile_options(cufinufft PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-declarations>)
endif()

target_sources(
    cufinufft
    PUBLIC
        FILE_SET HEADERS
            BASE_DIRS ${PROJECT_SOURCE_DIR}/include
            FILES
                ${PROJECT_SOURCE_DIR}/include/cufinufft.h
                ${PROJECT_SOURCE_DIR}/include/cufinufft_opts.h
                ${PROJECT_SOURCE_DIR}/include/finufft_errors.h
                ${PROJECT_SOURCE_DIR}/include/finufft_common/defines.h
)
