file(GLOB test_src "*.c*")

foreach(srcfile ${test_src})
    string(REGEX REPLACE "\\.c.?" "" executable ${srcfile})
    get_filename_component(executable ${executable} NAME)
    add_executable(${executable} ${srcfile})
    # All transitive dependencies (CUDA::cudart, CUDA::cufft, CCCL::CCCL,
    # finufft_common) are exposed by cufinufft via BUILD_INTERFACE.
    target_link_libraries(${executable} PRIVATE cufinufft)
    if(MATH_LIBRARY)
        target_link_libraries(${executable} PRIVATE ${MATH_LIBRARY})
    endif()
    target_compile_features(${executable} PUBLIC cxx_std_17)
    set_target_properties(
        ${executable}
        PROPERTIES LINKER_LANGUAGE CUDA CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    )
    message(
        STATUS
        "Adding test ${executable}"
        " with CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}"
        " and INCLUDE=${CUFINUFFT_INCLUDE_DIRS}"
    )
endforeach()

function(add_tests PREC REQ_TOL CHECK_TOL UPSAMP)
    add_test(
        NAME cufinufft1d1_test_auto_${PREC}_${UPSAMP}
        COMMAND cufinufft1d_test 0 1 2e3 4e3 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft1d1_test_GM_${PREC}_${UPSAMP}
        COMMAND cufinufft1d_test 1 1 2e3 4e3 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft1d1_test_SM_${PREC}_${UPSAMP}
        COMMAND cufinufft1d_test 2 1 2e3 4e3 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft1d1_test_OD_${PREC}_${UPSAMP}
        COMMAND cufinufft1d_test 3 1 2e3 4e3 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft1d2_test_auto_${PREC}_${UPSAMP}
        COMMAND cufinufft1d_test 0 2 2e3 4e3 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft1d2_test_GM_${PREC}_${UPSAMP}
        COMMAND cufinufft1d_test 1 2 2e3 4e3 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft1d2_test_SM_${PREC}_${UPSAMP}
        COMMAND cufinufft1d_test 2 2 2e3 4e3 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft1d3_test_auto_${PREC}_${UPSAMP}
        COMMAND cufinufft1d_test 0 3 2e3 4e3 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft1d3_test_GM_${PREC}_${UPSAMP}
        COMMAND cufinufft1d_test 1 3 2e3 4e3 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d1_test_auto_${PREC}_${UPSAMP}
        COMMAND cufinufft2d_test 0 1 1e2 2e2 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d1_test_GM_${PREC}_${UPSAMP}
        COMMAND cufinufft2d_test 1 1 1e2 2e2 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d1_test_SM_${PREC}_${UPSAMP}
        COMMAND cufinufft2d_test 2 1 1e2 2e2 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d1_test_OD_${PREC}_${UPSAMP}
        COMMAND cufinufft2d_test 3 1 1e2 2e2 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d2_test_auto_${PREC}_${UPSAMP}
        COMMAND cufinufft2d_test 0 2 1e2 2e2 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d2_test_GM_${PREC}_${UPSAMP}
        COMMAND cufinufft2d_test 1 2 1e2 2e2 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d2_test_SM_${PREC}_${UPSAMP}
        COMMAND cufinufft2d_test 2 2 1e2 2e2 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d3_test_auto_${PREC}_${UPSAMP}
        COMMAND cufinufft2d_test 0 3 1e2 2e2 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d3_test_SM_${PREC}_${UPSAMP}
        COMMAND cufinufft2d_test 2 3 1e2 2e2 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d3_test_OD_${PREC}_${UPSAMP}
        COMMAND cufinufft2d_test 3 3 1e2 2e2 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d1many_test_GM_${PREC}_${UPSAMP}
        COMMAND cufinufft2dmany_test 1 1 1e2 2e2 5 0 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d1many_test_SM_${PREC}_${UPSAMP}
        COMMAND cufinufft2dmany_test 2 1 1e2 2e2 5 0 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )
    add_test(
        NAME cufinufft2d1many_test_OD_${PREC}_${UPSAMP}
        COMMAND cufinufft2dmany_test 3 1 1e2 2e2 5 0 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d2many_test_GM_${PREC}_${UPSAMP}
        COMMAND cufinufft2dmany_test 1 2 1e2 2e2 5 0 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d2many_test_SM_${PREC}_${UPSAMP}
        COMMAND cufinufft2dmany_test 2 2 1e2 2e2 5 0 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d3many_test_GM_${PREC}_${UPSAMP}
        COMMAND cufinufft2dmany_test 1 3 1e2 2e2 5 0 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d3many_test_SM_${PREC}_${UPSAMP}
        COMMAND cufinufft2dmany_test 2 3 1e2 2e2 5 0 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft2d3many_test_OD_${PREC}_${UPSAMP}
        COMMAND cufinufft2dmany_test 3 3 1e2 2e2 5 0 2e4 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft3d1_test_auto_${PREC}_${UPSAMP}
        COMMAND cufinufft3d_test 0 1 2 5 10 20 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft3d1_test_GM_${PREC}_${UPSAMP}
        COMMAND cufinufft3d_test 1 1 2 5 10 20 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    # can be done only if req_tol is >= 1e-11
    if(${REQ_TOL} GREATER 1e-11 AND ${UPSAMP} EQUAL 2.0 OR ${REQ_TOL} GREATER 1e-7 AND ${UPSAMP} EQUAL 2.0)
        add_test(
            NAME cufinufft3d1_test_OD_${PREC}_${UPSAMP}
            COMMAND cufinufft3d_test 3 1 2 5 10 20 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
        )
    endif()

    if(${PREC} STREQUAL "float")
        add_test(
            NAME cufinufft3d1_test_SM_${PREC}_${UPSAMP}
            COMMAND cufinufft3d_test 2 1 2 5 10 20 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
        )

        add_test(
            NAME cufinufft3d1_test_block_${PREC}_${UPSAMP}
            COMMAND cufinufft3d_test 4 1 2 5 10 20 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
        )

        add_test(
            NAME cufinufft3d2_test_SM_${PREC}_${UPSAMP}
            COMMAND cufinufft3d_test 2 2 2 5 10 20 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
        )

        add_test(
            NAME cufinufft3d3_test_SM_${PREC}_${UPSAMP}
            COMMAND cufinufft3d_test 2 3 2 5 10 30 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
        )
    endif()

    add_test(
        NAME cufinufft3d2_test_auto_${PREC}_${UPSAMP}
        COMMAND cufinufft3d_test 0 2 2 5 10 20 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft3d2_test_GM_${PREC}_${UPSAMP}
        COMMAND cufinufft3d_test 1 2 2 5 10 20 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft3d3_test_auto_${PREC}_${UPSAMP}
        COMMAND cufinufft3d_test 0 3 2 5 10 30 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )

    add_test(
        NAME cufinufft3d3_test_GM_${PREC}_${UPSAMP}
        COMMAND cufinufft3d_test 1 3 2 3 7 20 ${REQ_TOL} ${CHECK_TOL} ${PREC} ${UPSAMP}
    )
endfunction()

add_test(NAME cufinufft_public_api COMMAND public_api_test)
add_test(NAME cufinufft_makeplan COMMAND test_makeplan)
add_test(NAME cufinufft_max_nf COMMAND test_max_nf)
add_test(NAME cufinufft_bin_counts COMMAND test_bin_counts)
add_test(NAME cufinufft_error_handling COMMAND cufinufft_error_handling)
add_test(NAME cufinufft_heuristics COMMAND cufinufft_heuristics_test)
add_test(NAME cufinufft_simple_test COMMAND cufinufft_simple_test)
add_test(NAME cufinufft_dumbinputs COMMAND cufinufft_dumbinputs)
add_test(NAME cufinufft_t3_batch COMMAND cufinufft_t3_batch_test)
# GPU twin of the CPU run_tolsweep_{float,double}: same tol ladder and error floors.
add_test(NAME cutolsweep_float COMMAND cutolsweep f 1)
add_test(NAME cutolsweep_double COMMAND cutolsweep d 1)
add_test(NAME cufinufft_multigpu COMMAND cufinufft_multigpu_test)
# Returns 77 when only one device is visible: the cross-device path cannot run.
set_tests_properties(cufinufft_multigpu PROPERTIES SKIP_RETURN_CODE 77)
add_test(
    NAME cufinufft1dspreadinterponly_double_test
    COMMAND cufinufft1dspreadinterponly_test 1e3 1e6 1e-6 1e-5 d 2.00
)
add_test(
    NAME cufinufft1dspreadinterponly_float_test
    COMMAND cufinufft1dspreadinterponly_test 1e3 1e6 1e-5 1e-4 f 1.25
)

add_tests(float 1e-4 2e-3 2.0)
add_tests(double 1e-12 1e-11 2.0)
add_tests(float 1e-4 2e-3 1.25)
add_tests(double 1e-8 1e-7 1.25)
# the upsamp is appended to the testname, ctest does not allows multiple tests
# to share the same testname hence we use the trick 0. and 0.f to differentiate
# the tests and allow them to run in the future we should add the precision to
# the test
add_tests(float 1e-4 2e-3 0.f)
add_tests(double 1e-12 1e-11 0.f)
add_tests(float 1e-4 2e-3 0.)
add_tests(double 1e-8 1e-7 0.)
