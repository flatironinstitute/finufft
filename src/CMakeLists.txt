include(staticAnalysis)

if((APPLE) AND (CMAKE_CXX_COMPILER_ID STREQUAL "GNU"))
    add_link_options("-ld_classic")
endif()

set(FINUFFT_FFTW_LIBRARIES)
include(setupXSIMD)
if(FINUFFT_USE_DUCC0)
    include(setupDUCC)
else()
    include(setupFFTW)
endif()

# Sources compiled per-precision (once for float, once for double).
# spreadinterp_Nd.cpp files each instantiate spread_subproblem_Nd + interpSorted_Nd
# for their dimension, giving 6 TUs total (3 dims × 2 precisions).
set(FINUFFT_PRECISION_SOURCES
    makeplan.cpp
    setpts.cpp
    execute.cpp
    spreadinterp.cpp
    spreadinterp_1d.cpp
    spreadinterp_2d.cpp
    spreadinterp_3d.cpp
)

# Plan code that handles both precisions internally. FINUFFT_DISPATCH builds it and
# FINUFFT_PRECISION_SOURCES again for each tier.
set(FINUFFT_TIER_SOURCES fft.cpp heuristics.cpp)
# Sources compiled once (handle both precisions internally)
set(FINUFFT_COMMON_SOURCES c_interface.cpp utils.cpp)

if(FINUFFT_BUILD_FORTRAN)
    list(APPEND FINUFFT_COMMON_SOURCES ${PROJECT_SOURCE_DIR}/fortran/finufftfort.cpp)
endif()

# Helper: apply common compile settings to a target (including all option-driven defines)
function(finufft_apply_compile_settings target)
    target_link_libraries(${target} PRIVATE $<BUILD_INTERFACE:finufft_fftlibs xsimd finufft_common poet::poet>)
    target_include_directories(${target} PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>)
    target_compile_features(${target} PUBLIC cxx_std_17)
    target_compile_options(${target} PRIVATE ${FINUFFT_ARCH_FLAGS})
    target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:${FINUFFT_CXX_FLAGS_RELEASE}>)
    target_compile_options(${target} PRIVATE $<$<CONFIG:RelWithDebInfo>:${FINUFFT_CXX_FLAGS_RELWITHDEBINFO}>)
    target_compile_options(${target} PRIVATE $<$<CONFIG:Debug>:${FINUFFT_CXX_FLAGS_DEBUG}>)
    target_compile_options(${target} PRIVATE ${FINUFFT_CXX_FLAGS_WARNINGS})
    # the library copies finufft_opts, so its own sources drop the field deprecations
    target_compile_definitions(${target} PRIVATE FINUFFT_NO_DEPRECATED_FIELDS)
    set_target_properties(
        ${target}
        PROPERTIES
            POSITION_INDEPENDENT_CODE ${FINUFFT_POSITION_INDEPENDENT_CODE}
            INTERPROCEDURAL_OPTIMIZATION ${FINUFFT_INTERPROCEDURAL_OPTIMIZATION}
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN YES
            # Pairs with the warning flags above; MSVC also warns at its default level.
            COMPILE_WARNING_AS_ERROR ${FINUFFT_WARNINGS_AS_ERRORS}
    )
    if(FINUFFT_USE_OPENMP)
        target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
        # Remove to fix compilation with Apple Clang, OpenMP::OpenMP_CXX should already be handling this for modern CMake
        # target_link_options(${target} PRIVATE ${OpenMP_CXX_FLAGS})
        # target_include_directories(${target} PRIVATE $<BUILD_INTERFACE:${OpenMP_CXX_INCLUDE_DIR}>)
    endif()
    if(MSVC)
        target_compile_options(${target} PRIVATE /bigobj)
    endif()
    if(FINUFFT_BUILD_TESTS)
        target_compile_definitions(${target} PRIVATE FINUFFT_BUILD_TESTS)
    endif()
    if(FINUFFT_USE_DUCC0)
        target_compile_definitions(${target} PRIVATE FINUFFT_USE_DUCC0)
    endif()
    if(FINUFFT_DISPATCH)
        target_compile_definitions(${target} PRIVATE FINUFFT_DISPATCH)
    endif()
    if(FINUFFT_SHARED_LINKING)
        target_compile_definitions(${target} PRIVATE FINUFFT_DLL)
        if(WIN32)
            target_compile_definitions(${target} PRIVATE dll_EXPORTS)
        endif()
    endif()
endfunction()

# Single-precision object library: compile precision sources with FINUFFT_SINGLE
add_library(finufft_f32 OBJECT ${FINUFFT_PRECISION_SOURCES})
target_compile_definitions(finufft_f32 PRIVATE FINUFFT_SINGLE)
finufft_apply_compile_settings(finufft_f32)
enable_static_analysis(finufft_f32)
enable_asan(finufft_f32)

# Main library: double-precision precision sources + common sources + f32 objects
set(FINUFFT_SOURCES ${FINUFFT_PRECISION_SOURCES} ${FINUFFT_TIER_SOURCES} ${FINUFFT_COMMON_SOURCES})

if(FINUFFT_STATIC_LINKING)
    add_library(finufft STATIC ${FINUFFT_SOURCES})
else()
    add_library(finufft SHARED ${FINUFFT_SOURCES})
endif()
target_sources(finufft PRIVATE $<TARGET_OBJECTS:finufft_f32>)

enable_static_analysis(finufft)
add_library(finufft::finufft ALIAS finufft)

finufft_apply_compile_settings(finufft)

if(FINUFFT_USE_OPENMP)
    if(NOT FINUFFT_STATIC_LINKING)
        target_link_libraries(finufft INTERFACE OpenMP::OpenMP_CXX)
    endif()
endif()

# For a STATIC build, finufft.a bundles the FFT library built here (DUCC0 or a
# downloaded FFTW) but not finufft_common or a system FFTW, so an installed consumer
# links those through the install interface and the finufftTargets export. (A SHARED
# build bakes everything in.) xsimd is header-only and never needed downstream.
if(FINUFFT_STATIC_LINKING)
    target_link_libraries(finufft INTERFACE $<INSTALL_INTERFACE:finufft_common>)
    foreach(lib IN LISTS FINUFFT_FFT_BUNDLE)
        target_sources(finufft PRIVATE $<TARGET_OBJECTS:${lib}>)
    endforeach()
    if(FINUFFT_USE_DUCC0 AND NOT OpenMP_CXX_FOUND)
        find_package(Threads REQUIRED)
        target_link_libraries(finufft PRIVATE Threads::Threads)
    endif()
    if(FINUFFT_FFTW_FIND_MODULE)
        target_link_libraries(finufft INTERFACE $<INSTALL_INTERFACE:finufft_fftlibs>)
        list(APPEND INSTALL_TARGETS finufft_fftlibs)
    endif()
endif()
find_library(MATH_LIBRARY m)
if(MATH_LIBRARY)
    # Wrap in BUILD_INTERFACE so the absolute /usr/lib/.../libm.so path is not
    # baked into the installed package's INTERFACE_LINK_LIBRARIES (which would
    # happen for a STATIC archive and break relocatability).
    target_link_libraries(finufft PRIVATE $<BUILD_INTERFACE:${MATH_LIBRARY}>)
endif()

target_include_directories(finufft SYSTEM INTERFACE $<INSTALL_INTERFACE:include>)

if(FINUFFT_DISPATCH)
    finufft_add_dispatch_tiers()
endif()

enable_asan(finufft)

target_sources(
    finufft
    PUBLIC
        FILE_SET HEADERS
            BASE_DIRS ${PROJECT_SOURCE_DIR}/include
            FILES
                ${PROJECT_SOURCE_DIR}/include/finufft.h
                ${PROJECT_SOURCE_DIR}/include/finufft_opts.h
                ${PROJECT_SOURCE_DIR}/include/finufft_errors.h
                ${PROJECT_SOURCE_DIR}/include/finufft/finufft_eitherprec.h
                ${PROJECT_SOURCE_DIR}/include/finufft_common/defines.h
)

set(_targets ${INSTALL_TARGETS})
list(APPEND _targets finufft)
set(INSTALL_TARGETS "${_targets}" PARENT_SCOPE)
