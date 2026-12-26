# FINUFFT_DISPATCH: the ISA tiers, their flags and the targets that build them. The overview
# is in docs/devnotes.rst. src/c_interface.cpp lists the same tiers as xsimd archs.
#
# Third-party code. Header-only libraries (xsimd, poet) build inside the tier sources. FFTW
# builds once: it checks the CPU before its SIMD codelets run. The ducc0 FFT is in headers
# that src/fft.cpp, a tier source, includes (src/fft.cpp tells why aarch64 does not). The
# rest of ducc0 builds once, at the floor. A new library that does not check the CPU itself
# goes into a tier source the same way.

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(FINUFFT_TIERS v3 v4)
    if(MSVC)
        # MSVC and clang-cl: x64 is SSE2 without a flag. xsimd reads /arch:AVX2 as fma3<avx2>.
        set(FINUFFT_ARCH_FLAGS "")
        set(FINUFFT_TIER_FLAGS_v3 /arch:AVX2)
        set(FINUFFT_TIER_FLAGS_v4 /arch:AVX512)
    else()
        set(FINUFFT_ARCH_FLAGS -march=x86-64)
        set(FINUFFT_TIER_FLAGS_v3 -march=x86-64-v3)
        set(FINUFFT_TIER_FLAGS_v4 -march=x86-64-v4)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # xsimd fixes the SVE length at compile time: sve<N> runs only where the vector length is
    # N bits, other CPUs run NEON. sve128 has the NEON width and no measured gain, so it stays
    # out. gcc rejects poet's push_options _Pragma at SVE widths.
    set(FINUFFT_ARCH_FLAGS -march=armv8-a)
    set(FINUFFT_TIERS sve256 sve512)
    foreach(bits 256 512)
        set(FINUFFT_TIER_FLAGS_sve${bits} -march=armv8.2-a+sve -msve-vector-bits=${bits} -DPOET_DISABLE_PUSH_OPTIMIZE)
    endforeach()
else()
    message(FATAL_ERROR "FINUFFT_DISPATCH has no tiers for ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
endif()
message(STATUS "FINUFFT_DISPATCH: floor '${FINUFFT_ARCH_FLAGS}', tiers ${FINUFFT_TIERS}")

# Each tier builds the plan sources again with its own flags. cmake/rename_tier.cmake then
# gives the symbols of the tier a suffix, so no inline or template copy (std, xsimd, ducc0
# included) of one tier binds to the code of another. One tier runs per process, so the
# per-tier copies of function-local statics (the FFTW planner mutex) never meet.
function(finufft_add_dispatch_tiers)
    # The binutils that CMake found with the compiler: mingw gcc needs GNU objcopy, the one that
    # renames COFF sections. Else LLVM's, from the compiler's directory (Homebrew LLVM on
    # macOS, which has no objcopy) or the PATH.
    get_filename_component(bin ${CMAKE_CXX_COMPILER} DIRECTORY)
    foreach(tool nm objcopy objdump)
        string(TOUPPER CMAKE_${tool} var)
        find_program(${var} NAMES llvm-${tool} ${tool} HINTS ${bin} REQUIRED)
    endforeach()
    foreach(tag ${FINUFFT_TIERS})
        set(f32 finufft_${tag}_f32)
        set(f64 finufft_${tag}_f64)
        add_library(${f32} OBJECT ${FINUFFT_PRECISION_SOURCES})
        add_library(${f64} OBJECT ${FINUFFT_PRECISION_SOURCES} ${FINUFFT_TIER_SOURCES})
        target_compile_definitions(${f32} PRIVATE FINUFFT_SINGLE)
        set(renamed "")
        foreach(lib ${f32} ${f64})
            finufft_apply_compile_settings(${lib})
            enable_asan(${lib})
            # After FINUFFT_ARCH_FLAGS, so these flags win.
            target_compile_options(${lib} PRIVATE ${FINUFFT_TIER_FLAGS_${tag}})
            get_target_property(sources ${lib} SOURCES)
            list(TRANSFORM sources REPLACE ".+" "${lib}_\\0${CMAKE_CXX_OUTPUT_EXTENSION}")
            list(APPEND renamed ${sources})
        endforeach()
        set(dir ${CMAKE_CURRENT_BINARY_DIR}/tier_${tag})
        file(MAKE_DIRECTORY ${dir})
        list(TRANSFORM renamed PREPEND ${dir}/ OUTPUT_VARIABLE outputs)
        set(objects "$<TARGET_OBJECTS:${f32}>;$<TARGET_OBJECTS:${f64}>")
        set(script ${PROJECT_SOURCE_DIR}/cmake/rename_tier.cmake)
        add_custom_command(
            OUTPUT ${outputs}
            COMMAND
                ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DOBJCOPY=${CMAKE_OBJCOPY} -DOBJDUMP=${CMAKE_OBJDUMP} -DTAG=${tag}
                "-DOBJECTS=${objects}" "-DRENAMED=${renamed}" -P ${script}
            WORKING_DIRECTORY ${dir}
            # The target names order the build under Makefile generators; Ninja needs the files.
            DEPENDS ${f32} ${f64} ${objects} ${script}
            VERBATIM
        )
        target_sources(finufft PRIVATE ${outputs})
    endforeach()
endfunction()
