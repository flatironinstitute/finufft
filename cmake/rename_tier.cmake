# cmake -DNM=<nm> -DOBJCOPY=<objcopy> -DOBJDUMP=<objdump> -DTAG=<tier> -DLIST=<file> -DOUT=<dir>
#       -P rename_tier.cmake
# LIST holds one object of the tier per line. Each symbol that a tier object defines, except
# tier_entry and COFF's @feat.00, gets the prefix finufft_tier_<TAG>_. One map covers all objects
# of the tier, so a reference follows its definition. The map holds local symbols too: a
# local COMDAT group signature without the prefix lets the link fold one tier's group into
# another's. mingw gcc puts each COMDAT in a section <base>$<symbol>, and GNU ld matches
# COMDATs by the symbol of that section, so the section and its symbol become
# <base>$finufft_tier_<TAG>_<symbol>. Only GNU objcopy renames COFF sections. Object
# <dir>/<lib>.dir/<obj> goes to OUT/<lib>.dir/<obj>.
cmake_minimum_required(VERSION 3.20)
file(STRINGS "${LIST}" objects)
# -P (POSIX format, "name type value") is in every nm; --format=just-symbols is not.
execute_process(COMMAND "${NM}" --defined-only -P ${objects} OUTPUT_VARIABLE out COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${OBJDUMP}" -h ${objects} OUTPUT_VARIABLE heads COMMAND_ERROR_IS_FATAL ANY)
if(out MATCHES "[][;]" OR heads MATCHES "[][;]")
    message(FATAL_ERROR "rename_tier: a name holds [, ] or ;, which a CMake list cannot carry")
endif()
string(REGEX REPLACE " [^\n]*" "" out "${out}")
string(REPLACE "\n" ";" names "${out}")
list(FILTER names EXCLUDE REGEX ":$|^$|tier_entry|@feat\\.00")
list(REMOVE_DUPLICATES names)
list(LENGTH names n)
if(n EQUAL 0)
    message(FATAL_ERROR "rename_tier: tier ${TAG} defines no symbol")
endif()
# Section headers: "<index> <name> <size> ...". A section symbol (GNU nm lists them for COFF)
# keeps the name of its section.
string(REGEX MATCHALL "\n *[0-9]+ +[^ \n]+" sections "${heads}")
list(TRANSFORM sections REPLACE "^\n *[0-9]+ +" "")
list(REMOVE_DUPLICATES sections)
list(REMOVE_ITEM names ${sections})
set(map "")
set(args "")
foreach(s IN LISTS sections)
    if(s MATCHES "^([^$]+)\\$(.+)$")
        set(base "${CMAKE_MATCH_1}")
        set(sym "${CMAKE_MATCH_2}")
        if(sym IN_LIST names)
            string(APPEND map "${s} ${base}$finufft_tier_${TAG}_${sym}\n")
            string(APPEND args "--rename-section\n${s}=${base}$finufft_tier_${TAG}_${sym}\n")
        endif()
    endif()
endforeach()
list(TRANSFORM names REPLACE "^.+$" "\\0 finufft_tier_${TAG}_\\0")
list(JOIN names "\n" symbols)
file(MAKE_DIRECTORY "${OUT}")
file(WRITE "${OUT}/map" "${map}${symbols}\n")
set(rename_sections "")
if(args)
    file(WRITE "${OUT}/sections" "${args}")
    set(rename_sections "@${OUT}/sections")
endif()
foreach(o IN LISTS objects)
    cmake_path(SET o NORMALIZE "${o}") # TARGET_OBJECTS paths hold a /./
    get_filename_component(dir "${o}" DIRECTORY)
    get_filename_component(lib "${dir}" NAME)
    get_filename_component(src "${o}" NAME)
    file(MAKE_DIRECTORY "${OUT}/${lib}")
    execute_process(
        COMMAND "${OBJCOPY}" "--redefine-syms=${OUT}/map" ${rename_sections} "${o}" "${OUT}/${lib}/${src}"
        COMMAND_ERROR_IS_FATAL ANY
    )
    list(APPEND renamed "${OUT}/${lib}/${src}")
endforeach()
# Read the result back: a symbol that objcopy left unrenamed binds to the floor copy or to
# another tier.
execute_process(COMMAND "${NM}" --defined-only -P ${renamed} OUTPUT_VARIABLE out COMMAND_ERROR_IS_FATAL ANY)
string(REGEX REPLACE " [^\n]*" "" out "${out}")
string(REPLACE "\n" ";" left "${out}")
list(FILTER left EXCLUDE REGEX ":$|^$|tier_entry|@feat\\.00|^finufft_tier_${TAG}_|\\$finufft_tier_${TAG}_")
list(REMOVE_ITEM left ${sections})
if(left)
    list(SUBLIST left 0 5 left)
    message(FATAL_ERROR "rename_tier: tier ${TAG} keeps unrenamed symbols, among them ${left}")
endif()
