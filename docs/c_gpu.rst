.. _c_gpu:

C interface (GPU)
=================

The simplest way to call cuFINUFFT from C is the simple interface: one call does a whole transform on GPU arrays, as ``finufft1d1`` does on the CPU.
For more control, the guru (plan) interface splits this call into four steps.

This API matches very closely that of FINUFFT, whose plan interface is in turn modeled on those of FFTW and NFFT.
Here is the full documentation for these functions.
They have double (``cufinufft``) and single (``cufinufftf``) precision versions, which we document together.
The mathematical transforms are exactly as performed by FINUFFT, to which we refer for their definitions.

You will also want to read the examples in ``examples/cuda`` and ``test/cuda/cufinufft*.cu``, and may want to read extra documentation in the source at ``src/cuda/c_interface.cpp``.

*Note*: The interface to cuFINUFFT has changed between versions 1.3 and 2.2.
Please see :ref:`Migration to cuFINUFFT v2.2<cufinufft_migration>` for details.

Getting started
---------------

cuFINUFFT has a C interface that takes raw device pointers, so any GPU array works.
Here is a 1D type-1 transform in single precision with the simple interface, in C, from ``examples/cuda/simple1d1cf.c``.
C has no Thrust, so the code calls the CUDA runtime directly: ``cudaMalloc``, ``cudaMemcpy`` and ``cudaFree``.
This needs no C++ compiler for the user code, only a C99 compiler and the CUDA runtime.
First include the headers, and define :math:`\pi` for the demo:

.. literalinclude:: ../examples/cuda/simple1d1cf.c
  :language: c
  :start-after: docs-start: simple1d1cf-includes
  :end-before: docs-end: simple1d1cf-includes

With ``M`` nonuniform points ``x`` and complex strengths ``c`` filled on the CPU, copy them to the GPU and make room for the ``N`` output modes:

.. literalinclude:: ../examples/cuda/simple1d1cf.c
  :language: c
  :dedent: 2
  :start-after: docs-start: simple1d1cf-device
  :end-before: docs-end: simple1d1cf-device

``float complex`` and ``cuFloatComplex`` have the same layout, so the copies need no conversion.
Now do the NUFFT (with default options, indicated by the ``NULL``).
The ``cufinufftf`` prefix selects single precision (``cufinufft1d1`` is the double-precision call):

.. literalinclude:: ../examples/cuda/simple1d1cf.c
  :language: c
  :dedent: 2
  :start-after: docs-start: simple1d1cf-call
  :end-before: docs-end: simple1d1cf-call

Then copy ``f`` back to the CPU and free the GPU arrays:

.. literalinclude:: ../examples/cuda/simple1d1cf.c
  :language: c
  :dedent: 2
  :start-after: docs-start: simple1d1cf-copy
  :end-before: docs-end: simple1d1cf-copy

As on the CPU, ``f`` holds the modes with frequency indices from ``-N/2`` up to ``N/2-1``,
so frequency ``k`` is in ``f[N/2 + k]``.

The simple interface fits when each set of nonuniform points is used for only one transform.
For more control, the guru interface splits this call into four steps: 1) making a plan, 2) setting the nonuniform points in this plan, 3) executing one or more transforms using the current nonuniform points, then, when all is done, 4) destroying the plan.
The simplest case is to call them in order, i.e., 1234.
However, it is possible to repeat 3 with new strength or coefficient data, or to repeat 2 to choose new nonuniform points in order to do one or more step 3's again, before destroying.
For instance, 123334 and 1232334 are allowed.
Use the guru interface when the same nonuniform points repeat across transforms, so the plan setup runs only once.
If non-standard algorithm options are desired, an extra function is needed before making the plan; see bottom of this page for options.

Here is the same transform with the guru interface, in C, from ``examples/cuda/getting_started.c``, which has the same headers.
Create random nonuniform points ``x`` and complex strengths ``c`` on the CPU:

.. literalinclude:: ../examples/cuda/getting_started.c
  :language: c
  :dedent: 2
  :start-after: docs-start: getting_started-data
  :end-before: docs-end: getting_started-data

Copy them to the GPU:

.. literalinclude:: ../examples/cuda/getting_started.c
  :language: c
  :dedent: 2
  :start-after: docs-start: getting_started-device
  :end-before: docs-end: getting_started-device

With ``N`` as the desired number of Fourier mode coefficients,
allocate their output arrays on the CPU and the GPU:

.. literalinclude:: ../examples/cuda/getting_started.c
  :language: c
  :dedent: 2
  :start-after: docs-start: getting_started-alloc
  :end-before: docs-end: getting_started-alloc

Step 1: make a plan giving the transform type, dimension, number of modes, sign of the exponential, number of transforms and tolerance, but no data.
cuFINUFFT expects the number of modes as an ``int64_t`` array:

.. literalinclude:: ../examples/cuda/getting_started.c
  :language: c
  :dedent: 2
  :start-after: docs-start: getting_started-makeplan
  :end-before: docs-end: getting_started-makeplan

Step 2: send in the ``M`` nonuniform points on the GPU:

.. literalinclude:: ../examples/cuda/getting_started.c
  :language: c
  :dedent: 2
  :start-after: docs-start: getting_started-setpts
  :end-before: docs-end: getting_started-setpts

The user should not change ``d_x`` from here on.

Step 3: do the planned transform to the ``d_c`` strength data, output to ``d_f``:

.. literalinclude:: ../examples/cuda/getting_started.c
  :language: c
  :dedent: 2
  :start-after: docs-start: getting_started-execute
  :end-before: docs-end: getting_started-execute

You could now send in new points, and/or do transforms with new ``d_c`` data.

Step 4: when done, copy the result to the CPU and free the plan and the GPU arrays:

.. literalinclude:: ../examples/cuda/getting_started.c
  :language: c
  :dedent: 2
  :start-after: docs-start: getting_started-destroy
  :end-before: docs-end: getting_started-destroy

In C++ this is a bit less painful.
``thrust::device_vector``, which comes with the CUDA toolkit, allocates GPU memory, copies a host vector on assignment, and frees the memory when it goes out of scope.
Here is the simple-interface transform again, in C++, from ``examples/cuda/simple1d1f.cu``.
With ``x`` and ``c`` filled on the host, copy them to the GPU and make room for the output ``F``:

.. literalinclude:: ../examples/cuda/simple1d1f.cu
  :language: c++
  :dedent: 2
  :start-after: docs-start: simple1d1f-device
  :end-before: docs-end: simple1d1f-device

``std::complex<float>`` and ``cuFloatComplex`` have the same layout, so a cast passes the arrays to cuFINUFFT.
Now do the NUFFT (with default options, indicated by the ``nullptr``).
The ``cufinufftf`` prefix selects single precision (``cufinufft1d1`` is the double-precision call):

.. literalinclude:: ../examples/cuda/simple1d1f.cu
  :language: c++
  :dedent: 2
  :start-after: docs-start: simple1d1f-call
  :end-before: docs-end: simple1d1f-call

Then copy ``F`` back to the CPU:

.. literalinclude:: ../examples/cuda/simple1d1f.cu
  :language: c++
  :dedent: 2
  :start-after: docs-start: simple1d1f-copy
  :end-before: docs-end: simple1d1f-copy

The complete examples, with a math check, are in ``examples/cuda``.

Full documentation
------------------

Simple interface
~~~~~~~~~~~~~~~~

For users who only need to perform a single transform per plan, cuFINUFFT
provides one-shot wrappers that combine all four plan steps (make, setpts,
execute, destroy) into a single call. These mirror the CPU ``finufft1d1``
family (see :ref:`c`) and follow the same naming and argument order; the
only difference is that all input/output array pointers refer to memory on
the GPU. They have double (``cufinufft``) and single (``cufinufftf``)
precision versions, which we document together.

For each dimension ``d`` (1, 2, or 3) and transform type ``t`` (1, 2, or 3),
there are four entry points::

    cufinufft{d}d{t}(...);            // double precision, single transform
    cufinufftf{d}d{t}(...);           // single precision, single transform
    cufinufft{d}d{t}many(n_transf, ...);   // double precision, many transforms
    cufinufftf{d}d{t}many(n_transf, ...);  // single precision, many transforms

This gives 36 entry points in total. The full prototypes are declared in
``include/cufinufft.h``. As an example, the 1D type-1 simple call in single
precision is:

.. code-block:: c

    int cufinufftf1d1(int64_t nj, const float *xj, const cuFloatComplex *cj,
                      int iflag, float eps, int64_t ms, cuFloatComplex *fk,
                      const cufinufft_opts *opts);

Inputs:

* ``nj`` — number of nonuniform points
* ``xj`` — length-``nj`` device array of NU point coordinates (in :math:`[-\pi,\pi)`,
  values outside are folded)
* ``cj`` — length-``nj`` device array of NU strengths
* ``iflag`` — sign in the complex exponential (>=0 for +, <0 for -)
* ``eps`` — requested relative tolerance
* ``ms`` — number of Fourier modes
* ``fk`` — length-``ms`` device array, output
* ``opts`` — optional options pointer (NULL for defaults)

Returns ``0`` on success, otherwise an error code (see ``finufft_errors.h``).

Type-3 calls also take the number ``nk`` of frequency targets and their
device arrays (``s`` for 1D, ``s,t`` for 2D, ``s,t,u`` for 3D), exactly as in
the CPU API. The 1D type-3 call in single precision is:

.. code-block:: c

    int cufinufftf1d3(int64_t nj, const float *xj, const cuFloatComplex *cj,
                      int iflag, float eps, int64_t nk, const float *s,
                      cuFloatComplex *fk, const cufinufft_opts *opts);

Here ``s`` is a length-``nk`` device array of target frequencies, and ``fk`` is
a length-``nk`` device array, output. The ``many``
variants take an ``n_transf`` parameter as the first argument and use the
same set of NU points for ``n_transf`` consecutive transforms (with input
and output arrays sized accordingly).

This is a convenience layer over the 4-step plan interface, which remains the
primary API and is unchanged. The simple interface is intended for cases where
the plan would otherwise be used exactly once; when the same NU points are
reused across several transforms, use the 4-step plan interface below to avoid
repeating the plan setup.

Plan
~~~~

Given the user's desired dimension, number of Fourier modes in each direction, sign in the exponential, number of transforms, tolerance, and desired batch size, and (possibly) an options struct, this creates a new plan object.

.. code-block:: c

    int cufinufft_makeplan(int type, int dim, const int64_t *nmodes, int iflag,
            int ntr, double tol, cufinufft_plan *plan, const cufinufft_opts *opts)

    int cufinufftf_makeplan(int type, int dim, const int64_t *nmodes, int iflag,
            int ntr, float tol, cufinufftf_plan *plan, const cufinufft_opts *opts)

::

    Inputs:

    type            type of the transform, 1, 2 or 3
    dim             overall dimension of the transform, 1, 2 or 3
    nmodes          a length-dim integer array: nmodes[d] is the number of Fourier modes in
                    (zero-indexed) direction d. Specifically,
                    in 1D: nmodes[0]=N1,
                    in 2D: nmodes[0]=N1, nmodes[1]=N2,
                    in 3D: nmodes[0]=N1, nmodes[1]=N2, nmodes[2]=N3.
    iflag           if >=0, uses + sign in complex exponential, otherwise - sign
    ntr             number of transforms to perform in the execute stage (>=1). This
                    controls the number of input/output data expected for c and fk.
    tol             relative tolerance requested
                    (must be >1e-16 for double precision, >1e-8 for single precision)
    opts            optional pointer to options-setting struct. If NULL, uses defaults.
                    See cufinufft_default_opts below for the non-NULL case.

    Input/Output:

    plan            a pointer to an instance of a cufinufft_plan (in double precision)
                    or cufinufftf_plan (in single precision).

    Returns:

    status          zero if success, otherwise an error occurred


Note: under the hood, in double precision, a ``cufinufft_plan`` object is simply a pointer to a ``cufinufft_plan_s`` struct (or in single precision, a ``cufinufftf_plan`` is a pointer to a ``cufinufftf_plan_s`` struct).
The struct contains the actual planning arrays, some of which live on the GPU.
This extra level of indirection leads to a simpler interface, and follows the approach of FFTW and FINUFFT.
See definitions in ``include/cufinufft.h``

Set nonuniform points
~~~~~~~~~~~~~~~~~~~~~

This tells cuFINUFFT where to look for the coordinates of nonuniform points, and, if appropriate, creates an internal sorting index array to choose a good order to sweep through these points.
For types 1 and 3 the points ``x, y, z`` are "sources", but for type 2, "targets".
For type 3, ``s, t, u`` are the "target" frequencies.

.. code-block:: c

    int cufinufft_setpts(cufinufft_plan plan, int64_t M, const double *x,
            const double *y, const double *z, int N, const double *s,
            const double *t, const double *u)

    int cufinufftf_setpts(cufinufftf_plan plan, int64_t M, const float *x,
            const float *y, const float *z, int N, const float *s,
            const float *t, const float *u)

::

    Input:

    M           number of nonuniform points
    x, y, z     length-M GPU arrays of x (in 1D), x, y (in 2D), or x, y, z (in 3D) coordinates of
                nonuniform points. In each dimension they refer to a periodic domain
                [-pi,pi), but values outside will be folded back correctly
                into this domain. In dimension 1, y and z are ignored. In dimension 2, z is
                ignored.
    N, s, t, u  Nonuniform points in frequency space for type 3 (unused for type 1 or 2).

    Input/Output:

    plan        the plan object from the above plan stage

    Returns:

    status      zero if success, otherwise an error occurred

Note: The user must not change the contents of the GPU arrays ``x``, ``y``, or ``z`` between this step and the below execution step. They are read in the execution step also.

Note: Here we pass in the actual plan handle, not its pointer as in ``cufinufft_makeplan``. The same goes for the other functions below.

Execute
~~~~~~~

This reads the strength (for type 1) or coefficient (for type 2) data and carries out one or more transforms (as specified in the plan stage), using the current nonuniform points chosen in the previous step.
Multiple transforms use the same set of nonuniform points.
The result is written into whichever array was not the input (the roles of these two swap for type 1 vs type 2 transforms).

.. code-block:: c

    int cufinufft_execute(cufinufft_plan plan, cuDoubleComplex* c, cuDoubleComplex* f)

    int cufinufftf_execute(cufinufftf_plan plan, cuFloatComplex* c, cuFloatComplex* f)

::

    Input/Output:

    plan     the plan object
    c        If type 1, the input strengths at the nonuniform point sources
             (size M*ntransf complex array).
             If type 2, the output values at the nonuniform point targets
             (size M*ntransf complex array).
             If type 3, the input strengths at the nonuniform point sources
             (size M*ntransf complex array).
    f        If type 1, the output Fourier mode coefficients (size N1*N2*ntransf
             or N1*N2*N3*ntransf complex array, when dim = 2 or 3 respectively).
             If type 2, the input Fourier mode coefficients (size N1*N2*ntransf
             or N1*N2*N3*ntransf complex array, when dim = 2 or 3 respectively).
             If type 3, the output values at the nonuniform frequency targets
             (size N*ntransf complex array).

    Returns:

    status   zero if success, otherwise an error occurred

Note: The contents of the arrays ``x``, ``y``, and ``z`` must not have changed since the ``cufinufft_setpts`` call that read them.
The execution rereads them (this way of doing business saves RAM).

Note: ``f`` and ``c`` are contiguous Fortran-style arrays with the transform number being the "slowest" (outer) dimension, if ``ntr>1``. For the ``f`` array, ``x`` is "fastest", then ``y``, then (if relevant) ``z`` is "slowest".

Destroy
~~~~~~~

.. code-block:: c

    int cufinufft_destroy(cufinufft_plan plan)

    int cufinufftf_destroy(cufinufftf_plan plan)

::

    Input:

    plan     the cufinufft plan object

    Returns:

    status   zero if success, otherwise an error occurred

This deallocates all arrays inside the ``plan`` struct, freeing all internal memory used in the above three stages.
Note: the plan (being just a pointer to the plan struct) is not actually "destroyed"; rather, its internal struct is destroyed.
There is no need for further deallocation of the plan.

.. _opts_gpu:

Options for GPU code
--------------------

The last argument in the above plan stage accepts a pointer to an options structure, which is the same in both single and double precision.
To create such a structure, use:

.. code-block:: c

    cufinufft_opts opts;
    cufinufft_default_opts(&opts);

Then you may change fields of ``opts`` by hand, finally pass ``&opts`` in as the last argument to ``cufinufft_makeplan`` or ``cufinufftf_makeplan``. Here are the options, with the important user-controllable ones documented. For their default values, scroll to the bottom.

Data handling options
~~~~~~~~~~~~~~~~~~~~~

**modeord**: Fourier coefficient frequency index ordering; see the CPU option of the same name :ref:`modeord<modeord>`.
As a reminder, ``modeord=0`` selects increasing frequencies (negative through positive) in each dimension,
while ``modeord=1`` selects FFT-style ordering starting at zero and wrapping over to negative frequencies half way through.

**gpu_device_id**: CUDA device ordinal (as in ``cudaSetDevice``) that the plan lives on. It defaults to ``0``, *not* to the caller's current device: if your code works on another device you must set this field, otherwise the plan is built and executed on device 0. Every library call (``makeplan``, ``setpts``, ``execute``, ``destroy``) makes this device current for its duration and restores the caller's device before returning, so the caller's device is never changed behind its back. All device pointers you hand to ``setpts`` and ``execute``, and ``opts.gpu_stream`` if you set it, must belong to this device; the plan's own memory is allocated there. Plans on different devices are independent and may be used concurrently from different host threads. An invalid or unusable device id makes ``cufinufft_makeplan`` return ``FINUFFT_ERR_CUDA_FAILURE``.

**gpu_spreadinterponly**: [Only has effect for type 1 or 2.] For experts only. If ``0`` do the NUFFT as intended. If ``1``, do *only* spreading (if ``type=1``) or *only* interpolation (if ``type=2``), using kernel shape parameters set by ``tol`` and ``upsampfac``; the result is not upsampled and is not a NUFFT.
It is analogous to the CPU option named :ref:`spreadinterponly<sionly>` (please read that documentation!). [This flag is also internally used for GPU type 3 transforms, although it was originally a debug flag.]


Diagnostic options
~~~~~~~~~~~~~~~~~~~

**debug**: Controls the amount of debug output to stdout. Unlike the CPU option of the same name (see :ref:`debug<debug>`), the GPU code prints plan-setup diagnostics only, during plan creation and ``setpts``; it has no timing output.

* ``debug=0`` : silent (the default)

* ``debug=1`` : prints the chosen spreading kernel parameters, the auto-chosen ``upsampfac`` (if it was left at its ``0`` auto default), the fine-grid size ``(nf1,nf2,nf3)``, and the chosen spreading method, bin sizes and batch size.

* ``debug=2`` : prints more, including a classification of the GPU (name, compute capability, shared-memory sizes) and the shared-memory footprint of the chosen method configuration.


Algorithm performance options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**gpu_method**: Spreader/interpolator algorithm.

* ``gpu_method=0`` : makes an automatic choice of one of the below methods, based on our heuristics.

* ``gpu_method=1`` : uses a nonuniform points-driven method, either unsorted which is referred to as GM in our paper, or sorted which is called GM-sort in our paper, depending on option ``gpu_sort`` below.

* ``gpu_method=2`` : for spreading only, ie, type 1 transforms, uses a shared memory output-block driven method, referred to as SM in our paper. Has no effect for interpolation (type 2 transforms).

* ``gpu_method=3`` : for spreading only, ie, type 1 transforms, uses a shared memory output-block driven method with a different algorithm referred as OD.

* ``gpu_method>3`` : (various upsupported experimental methods due to Melody Shih, not for regular users. (``4`` is a block gather method of possible interest.)

**gpu_sort**: ``0`` do not sort nonuniform points, ``1`` do sort nonuniform points. Only has an effect when ``gpu_method=1`` (or if this method has been internally chosen when ``gpu_method=0``). Unlike the CPU code, there is no auto-choice since in our experience sorting is fast and always helps. It is possible for structured NU point inputs that ``gpu_sort=0`` may be the faster.

**gpu_kerevalmeth**: ``0`` use direct (reference) kernel evaluation, which is not recommended for speed (however, it allows nonstandard ``opts.upsampfac`` to be used). ``1`` use Horner piecewise polynomial evaluation (recommended, only valid for ``upsampfac=2.0`` or ``1.25``).

**upsampfac**: set upsampling factor. ``0.0`` (default) auto-chooses ``2.0`` or ``1.25``. For the recommended ``gpu_kerevalmeth=1`` you must choose the standard ``upsampfac=2.0`` or ``1.25``. If you are willing to risk a slower kernel evaluation, you may set any ``upsampfac>1.0``, but this is experimental and unsupported. A value ``<=1.0`` is invalid.

**gpu_maxsubprobsize**: maximum number of NU points to be handled in a single subproblem in the spreading SM method (``gpu_method=2`` only)

**gpu_binsize{x,y,z}**: bin sizes, in fine-grid points, used to group nonuniform points by the spreading methods. The ``gpu_binsize*`` fields set the sorting boxes of the sorted nonuniform-points method (GM-sort: "GM" for the points-driven method of ``gpu_method=1``, "-sort" when ``gpu_sort=1``) and the work-subproblem size of the shared-memory (SM, ``gpu_method=2``) and output-driven (OD, ``gpu_method=3``) methods; these names are from our paper [S21] in the :doc:`references <refs>`. A value of ``0`` (the default, recommended) picks heuristic bin sizes from the kernel width and the device's shared-memory size — leave this alone unless you know what you're doing.

**gpu_obinsize{x,y,z}**: unsupported. Output-block sizes ("o" for output) of the experimental 3D block-gather method (``gpu_method=4``), and used by no other method. Each ``gpu_obinsize`` must divide the fine-grid size and be a multiple of the corresponding ``gpu_binsize``. A value of ``0`` (the default) selects 8.

**gpu_maxbatchsize**: for the vectorized (many-transforms with same NU points) interface, the largest batch of transforms to process per FFT. ``0`` (default) chooses it heuristically from the fine-grid size and the device's L2 cache size; a positive value is used as given, capped at ``ntransf``. Negative values are invalid.

**gpu_stream**: ``cudaStream_t`` (cast to ``void*``) on which all of the plan's work is issued; ``nullptr`` (the default) means the default stream. See :ref:`CUDA streams<gpu_streams>`.

**gpu_np**: Min batch size used for ``method 3`` (output-driven, OD). It has to be a multiple of 16. It controls how much of shared memory is left as GPU cache instead of being manually populated. Default is usually best.

**gpu_deterministic**: ``0`` (default) uses fast floating-point atomics for type 1 and type 3 spreading (results may vary in the last bits across runs due to parallel reduction order). ``1`` uses fixed-point integer atomics for bit-reproducible type 1 and type 3 spreading across repeated runs, sorting settings (``gpu_sort=0`` vs ``1``), and spreading methods (``gpu_method=1`` vs ``2``). Supported for ``gpu_method=0`` (auto), ``1`` (GM), and ``2`` (SM); explicitly requesting ``gpu_method=3`` or ``4`` with ``gpu_deterministic=1`` returns ``FINUFFT_ERR_METHOD_NOTVALID``. Has no effect on type 2 transforms, which are already deterministic. Notes when ``gpu_deterministic=1``:

* *Quantization error*: fixed-point rounding is **absolute** relative to the per-transform maximum strength magnitude ``c_max = max(|Re c|, |Im c|)`` (in type 3, ``c_max`` is computed over the pre-phased strengths). Individual grid contributions below roughly :math:`2^{-(B+1)} c_{\max}` (in single precision or double 1-limb mode, where :math:`B = 61 - \lceil\log_2 M\rceil`) or :math:`2^{-(2B+1)} c_{\max}` (in double 2-limb mode, where :math:`B = \min(61 - \lceil\log_2 M\rceil, 45)`) round to zero. Single precision (``float``) uses a single 1-limb accumulator without a dynamic-range spike fallback, so inputs dominated by an extreme single-point spike at very large :math:`M` can exceed tight ``float`` tolerances.
* *Scope of reproducibility*: bit-reproducible on a given GPU and CUDA/CCCL build. Across different GPUs or toolchains, results may differ in the last bits because devices with ``FP32:FP64 >= 16:1`` (e.g., consumer GPUs) select a double-word (float-float) kernel path for double precision when ``gpu_kerevalmeth=1``, ``upsampfac=2.0``, and ``ns <= 12`` rather than native FP64, the double-precision adaptive 1-limb vs. 2-limb heuristic uses a parallel ``thrust`` reduction whose rounding near the threshold can vary across devices or CCCL builds, and compiler FMA contractions may vary across CUDA versions.
* *Synchronization*: each transform blocks the host for a synchronous scaling readback (once per transform, or twice if a double-precision 2-limb SM transform falls back to GM), which breaks CUDA graph capture and full host-side asynchrony; spreading, FFT, and deconvolution remain asynchronously queued afterward, so callers must still synchronize the stream before reading outputs.
* *Extra device memory*: allocates temporary fixed-point grid storage of ``nf * 16`` bytes (single precision), ``nf * 32`` bytes (double precision 2-limb), or ``0`` bytes (double precision 1-limb, accumulated in place in the fine-grid buffer), where ``nf = nf1 * nf2 * nf3`` is the total number of fine-grid cells.
* *Non-finite inputs*: if any input strength is ``NaN`` or ``Inf``, that transform falls back to the standard floating-point spreading path so non-finite values propagate faithfully; because that fallback uses floating-point atomics, such a transform is **not** bit-reproducible on remaining finite cells (including under ``gpu_spreadinterponly=1``).


Default options for GPU
~~~~~~~~~~~~~~~~~~~~~~~

For all GPU option default values we refer to the source code in
``src/cuda/c_interface.cpp:cufinufft_default_opts``:

.. literalinclude:: ../src/cuda/c_interface.cpp
   :language: c++
   :start-after: @gpu_defopts_start
   :end-before: @gpu_defopts_end

For examples of advanced options-switching usage, see ``test/cuda/cufinufft*.cu`` and ``perftest/cuda/cuperftest.cu``.

The GPU code's debug output (``opts.debug``, see above) is more limited than the CPU library's, to avoid excessive CUDA-side stdout writes. Please help us out by extending it.


.. _gpu_streams:

CUDA streams
------------

Set ``opts.gpu_stream`` before ``cufinufft_makeplan`` to run a plan on your own
stream::

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cufinufft_default_opts(&opts);
    opts.gpu_stream = (void *)stream;

The handle is read once, at plan creation; changing ``opts`` afterwards has no
effect. Every kernel and memory operation issued by ``setpts`` and ``execute``
then goes on that stream, so transforms overlap with work on other streams.
Points to note:

* A plan owns one device workspace, which ``setpts`` and ``execute`` overwrite.
  Use one plan per stream; do not drive a single plan from several streams or
  host threads at once.

* ``cufinufft_execute`` is asynchronous: synchronize the stream before reading
  its output on the host. When ``gpu_deterministic=1``, ``execute`` blocks the
  host for a scaling readback (once per transform, or twice if a double-precision
  2-limb SM transform falls back to GM), while spreading, FFT, and deconvolution
  remain asynchronously queued afterward so callers must still synchronize the
  stream before reading outputs. The same applies to the one-shot calls of the
  simple interface, which run the four plan stages internally.

* ``cufinufft_setpts`` is not: it waits on the plan's stream to read back
  device-computed sizes, once for ``gpu_method=2`` and ``3``, twice for ``4``,
  and once per dimension per point set for type 3. Only ``gpu_method=1``
  (nonuniform points-driven, types 1 and 2) is free of this. It blocks the
  calling host thread, not other streams.

* Internal workspaces use ``cudaMallocAsync``/``cudaFreeAsync`` on the plan's
  stream. This needs device memory-pool support
  (``cudaDevAttrMemoryPoolsSupported``); without it cuFINUFFT falls back to
  ``cudaMalloc``/``cudaFree``, which are not stream-ordered: they synchronize
  implicitly and remove the overlap you set the stream up for. A warning is
  printed once in that case.

* The plan stores the stream handle but does not own it: destroy the plan before
  the stream.

For a worked example overlapping host-device transfers with transforms on two
streams, see ``python/cufinufft/examples/example3d2many_async_cupy.py``.
