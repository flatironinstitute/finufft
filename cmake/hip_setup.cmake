# cmake/hip_setup

include_guard(GLOBAL)

# The src/cuda sources compile as HIP. Each CUDA header they include becomes a
# header in the build tree that includes src/cuda/cuda_hip.h, which maps each
# CUDA name to HIP.
# CMAKE_HIP_ARCHITECTURES unset: CMake asks rocm_agent_enumerator for the GPUs it sees.
enable_language(HIP)
find_package(hip REQUIRED)
find_package(hipfft REQUIRED)
find_package(rocthrust REQUIRED)

set(FINUFFT_HIP_SHIM_DIR ${CMAKE_BINARY_DIR}/hip-shim)
foreach(
    header
    cuComplex.h
    cuda.h
    cuda_runtime.h
    cufft.h
    cuda/std/array
    cuda/std/tuple
)
    file(
        CONFIGURE
        OUTPUT ${FINUFFT_HIP_SHIM_DIR}/${header}
        CONTENT "#include \"${PROJECT_SOURCE_DIR}/src/cuda/cuda_hip.h\"\n"
    )
endforeach()
# rocThrust's thrust/system/cuda needs CUB; its HIP backend has the same
# policies (par, par_nosync) under thrust::hip. This one stays apart from
# cuda_hip.h: rocThrust's policy header needs the thrust headers before it.
file(
    CONFIGURE
    OUTPUT ${FINUFFT_HIP_SHIM_DIR}/thrust/system/cuda/execution_policy.h
    CONTENT "#include <thrust/system/hip/execution_policy.h>\nnamespace thrust { namespace cuda = hip; }\n"
)

# HIP declares hipError_t [[nodiscard]] and warns on inline kernels; the CUDA
# sources ignore some runtime return codes and mark a few kernels inline, both
# of which nvcc accepts silently.
add_compile_options($<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-result> $<$<COMPILE_LANGUAGE:HIP>:-Wno-cuda-compat>)

set(FINUFFT_GPU_LANG HIP)
# Not roc::rocthrust: it links hip::device, which adds -x hip to the C and C++
# files too. src/cuda takes rocThrust's include directories instead.
set(FINUFFT_GPU_LIBS hip::host hip::hipfft)
# What a static libcufinufft consumer links.
set(FINUFFT_GPU_RUNTIME_LIBS hip::host hip::hipfft)
