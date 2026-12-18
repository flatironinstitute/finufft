# FINUFFT_DISPATCH: the library builds at a floor ISA, and the plan sources build again per
# wider tier. At the first makeplan of each precision, src/c_interface.cpp picks the widest
# tier the CPU runs with xsimd::dispatch; it lists the same tiers as xsimd archs.
#
# Third-party code. Header-only libraries (xsimd, poet) build inside the tier sources. FFTW,
# from the system or from cmake/setupFFTW.cmake, builds once: it checks the CPU before its
# SIMD codelets run. cmake/setupDUCC.cmake builds ducc0 from its sources with a target of
# its own and does not use the multiarch build of ducc0. src/fft.cpp, a tier source,
# includes the ducc0 FFT code, and each x86-64 tier builds it (src/fft.cpp tells why aarch64
# does not). The ducc0 target holds the remaining ducc0 code at the floor. A new library
# without its own dispatch goes into a tier source the same way.
#
# cmake/toolchain.cmake includes this file for the tier map. src/CMakeLists.txt calls
# finufft_add_dispatch_tiers() once the finufft target exists.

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
# prefixes every symbol a tier defines, except tier_entry, with finufft_tier_<tag>_, so no
# inline or template copy (std, xsimd, ducc0 included) of one tier binds to another tier's
# code.
# One tier runs per process, so the per-tier copies of function-local statics (the FFTW
# planner mutex) never meet.
function(finufft_add_dispatch_tiers)
    # The binutils of the toolchain where CMake found them: mingw gcc needs GNU objcopy, the
    # one that renames COFF sections. Else LLVM's, from the compiler's directory (Homebrew
    # LLVM on macOS, which has no objcopy) or the PATH.
    get_filename_component(bin ${CMAKE_CXX_COMPILER} DIRECTORY)
    foreach(tool NM OBJCOPY OBJDUMP)
        string(TOLOWER ${tool} name)
        if(CMAKE_${tool})
            set(FINUFFT_${tool} ${CMAKE_${tool}} CACHE FILEPATH "")
        endif()
        find_program(FINUFFT_${tool} NAMES llvm-${name} ${name} HINTS ${bin} REQUIRED)
    endforeach()
    foreach(tag ${FINUFFT_TIERS})
        set(renamed "")
        foreach(prec f32 f64)
            set(lib finufft_${tag}_${prec})
            if(prec STREQUAL f32)
                add_library(${lib} OBJECT ${FINUFFT_PRECISION_SOURCES})
                target_compile_definitions(${lib} PRIVATE FINUFFT_SINGLE)
            else()
                add_library(${lib} OBJECT ${FINUFFT_PRECISION_SOURCES} ${FINUFFT_PLAN_SOURCES})
            endif()
            finufft_apply_compile_settings(${lib})
            enable_asan(${lib})
            # After FINUFFT_ARCH_FLAGS, so these flags win.
            target_compile_options(${lib} PRIVATE ${FINUFFT_TIER_FLAGS_${tag}})
            get_target_property(srcs ${lib} SOURCES)
            foreach(src IN LISTS srcs)
                list(
                    APPEND renamed
                    ${CMAKE_CURRENT_BINARY_DIR}/tier_${tag}/${lib}.dir/${src}${CMAKE_CXX_OUTPUT_EXTENSION}
                )
            endforeach()
        endforeach()
        file(
            GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/tier_${tag}.list
            CONTENT "$<JOIN:$<TARGET_OBJECTS:finufft_${tag}_f32>,\n>\n$<JOIN:$<TARGET_OBJECTS:finufft_${tag}_f64>,\n>\n"
        )
        add_custom_command(
            OUTPUT ${renamed}
            COMMAND
                ${CMAKE_COMMAND} -DNM=${FINUFFT_NM} -DOBJCOPY=${FINUFFT_OBJCOPY} -DOBJDUMP=${FINUFFT_OBJDUMP}
                -DTAG=${tag} -DLIST=${CMAKE_CURRENT_BINARY_DIR}/tier_${tag}.list
                -DOUT=${CMAKE_CURRENT_BINARY_DIR}/tier_${tag} -P ${PROJECT_SOURCE_DIR}/cmake/rename_tier.cmake
            # The target names order the build under Makefile generators; Ninja needs the files.
            DEPENDS
                finufft_${tag}_f32
                finufft_${tag}_f64
                $<TARGET_OBJECTS:finufft_${tag}_f32>
                $<TARGET_OBJECTS:finufft_${tag}_f64>
                ${CMAKE_CURRENT_BINARY_DIR}/tier_${tag}.list
                ${PROJECT_SOURCE_DIR}/cmake/rename_tier.cmake
            VERBATIM
        )
        target_sources(finufft PRIVATE ${renamed})
    endforeach()
    target_compile_definitions(finufft PRIVATE FINUFFT_DISPATCH)
    # A shared library keeps the tier copies of default-visibility names (std templates) out
    # of its exports. A DLL exports only its dllexport names, so it needs nothing.
    if(NOT FINUFFT_STATIC_LINKING)
        if(APPLE)
            target_link_options(finufft PRIVATE "LINKER:-unexported_symbol,finufft_tier_*")
        elseif(NOT WIN32)
            file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/tiers.map "{ local: finufft_tier_*; };\n")
            target_link_options(finufft PRIVATE -Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/tiers.map)
        endif()
    endif()
endfunction()
