# cmake -DNM=<nm> -DOBJCOPY=<objcopy> -DOBJDUMP=<objdump> -DTAG=<tier> "-DOBJECTS=<object>;..."
#       "-DRENAMED=<object>;..." -P rename_tier.cmake
# Copies each of OBJECTS, all the objects of one tier, to its name in RENAMED. Each symbol that
# they define, except tier_entry and COFF's @feat.00, gets the suffix .finufft_tier_<TAG>, which
# debuggers and profilers demangle like a compiler clone. One map covers all the objects, so a
# reference follows its definition. The map holds local symbols too: a local COMDAT group
# signature without the suffix lets the link fold one tier's group into another's.
cmake_minimum_required(VERSION 3.20)
set(suffix .finufft_tier_${TAG})

# Sets <result> to the symbols that the given objects define, without the two exceptions.
function(defined_symbols result)
    # -P (POSIX format, "name type value") is in every nm; --format=just-symbols is not.
    execute_process(COMMAND "${NM}" --defined-only -P ${ARGN} OUTPUT_VARIABLE out COMMAND_ERROR_IS_FATAL ANY)
    if(NOT out MATCHES "tier_entry")
        message(
            FATAL_ERROR
            "rename_tier: ${NM} finds no tier_entry in tier ${TAG}. Are its objects LTO bytecode (-flto)?"
        )
    endif()
    # Drop the "<object>:" lines, then all but the name.
    string(REGEX REPLACE "[^\n]+:\n| [^\n]*" "" out "${out}")
    if(out MATCHES "[][;]")
        message(FATAL_ERROR "rename_tier: a symbol holds [, ] or ;, which a CMake list cannot carry")
    endif()
    string(REPLACE "\n" ";" out "${out}")
    list(FILTER out EXCLUDE REGEX "^$|tier_entry|@feat\\.00")
    set(${result} "${out}" PARENT_SCOPE)
endfunction()

defined_symbols(symbols ${OBJECTS})
list(REMOVE_DUPLICATES symbols)

# mingw gcc puts each COMDAT in a section <base>$<symbol>, and GNU ld matches COMDATs by the
# symbol of that section, so the section gets the suffix too. Every other section keeps its name,
# also in the symbols, where GNU nm lists the COFF sections.
# Section headers in objdump -h: "<index> <name> <size> ...".
execute_process(COMMAND "${OBJDUMP}" -h ${OBJECTS} OUTPUT_VARIABLE out COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "\n *[0-9]+ +[^ \n]+" sections "${out}")
list(TRANSFORM sections REPLACE "^\n *[0-9]+ +" "")
list(REMOVE_DUPLICATES sections)
list(REMOVE_ITEM symbols ${sections})
set(comdats "")
foreach(section IN LISTS sections)
    if(section MATCHES "^[^$]+\\$(.+)$" AND CMAKE_MATCH_1 IN_LIST symbols)
        list(APPEND comdats "${section}")
    endif()
endforeach()

list(TRANSFORM comdats REPLACE ".+" "--rename-section\n\\0=\\0${suffix}" OUTPUT_VARIABLE args)
list(JOIN args "\n" args)
file(WRITE args "${args}\n")
list(APPEND symbols ${comdats})
list(TRANSFORM symbols REPLACE ".+" "\\0 \\0${suffix}")
list(JOIN symbols "\n" map)
file(WRITE map "${map}\n")
foreach(object renamed IN ZIP_LISTS OBJECTS RENAMED)
    execute_process(
        COMMAND "${OBJCOPY}" --redefine-syms=map @args "${object}" "${renamed}"
        COMMAND_ERROR_IS_FATAL ANY
    )
endforeach()

# Read the result back: a symbol without the suffix binds to the floor copy or to another tier.
defined_symbols(left ${RENAMED})
list(FILTER left EXCLUDE REGEX "\\.finufft_tier_${TAG}$")
list(REMOVE_ITEM left ${sections})
if(left)
    list(SUBLIST left 0 5 left)
    message(FATAL_ERROR "rename_tier: tier ${TAG} keeps unrenamed symbols, among them ${left}")
endif()
