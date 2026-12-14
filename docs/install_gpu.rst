.. _install_gpu:

Installation (GPU)
==================

.. note::

    Python users may install the cuFINUFFT package using ``pip install cufinufft``, which contains binary wheels built with CUDA 12.4; they need a CUDA 12 runtime (``libcudart.so.12`` and ``libcufft.so.11``) on the system. If these requirements do not work for your use case, please see the detailed instructions below.

Building from source is supported with CUDA 11.8 and newer. CI runs the GPU test suite on every commit with CUDA 11.8 on Nvidia V100 (``sm_70``), CUDA 12.4 and 13.0 on A100 (``sm_80``) and CUDA 12.8 on RTX PRO 6000 Blackwell (``sm_120``).

The GPU version of FINUFFT is called cuFINUFFT,
and it uses CUDA kernels (often exploiting fast GPU shared memory)
to speed up spreading/interpolation operations, as well as cuFFT.
It operates on GPU arrays, which enables low-overhead integration with other GPU processing pipelines, but does requires the user to transfer their data between the host (CPU) and the device (GPU).
See the main :ref:`overview page<index>` and :ref:`reference<refs>` [S21] for more details.
It is currently being tested on the Linux platform, but you should be able to adapt the instructions below to work on other platforms, such as Windows and macOS.

CMake installation
------------------

To automate the installation process, we use ``cmake``. To use this, run

.. code-block:: bash

    mkdir build
    cd build
    cmake -D FINUFFT_GPU=CUDA ..
    cmake --build . --parallel

The ``libcufinufft.so`` (along with ``libfinufft.so``) will now be present in your ``build`` directory. Note that for this to work, you must have the Nvidia CUDA toolchain installed (such as the ``nvcc`` compiler, among others). To speed up the compilation, you could replace the last command by ``cmake --build . -j`` to use all threads,
or ``cmake --build . -j8`` to specify using 8 threads, for example.
To avoid building the CPU library (``libfinufft.so``), you can set the ``FINUFFT_USE_CPU`` flag to ``OFF``.

In order to configure cuFINUFFT for a specific compute capability, use the ``CMAKE_CUDA_ARCHITECTURES`` flag. For example, to compile for compute capability 8.0 (supported by Nvidia A100), replace the 3rd command above by

.. code-block:: bash

    cmake -D FINUFFT_GPU=CUDA -D CMAKE_CUDA_ARCHITECTURES=80 ..

To find out your own device's compute capability without having to look it up on the web, use:

.. code-block:: bash

    nvidia-smi --query-gpu=compute_cap --format=csv,noheader

This will return a text string such as ``8.6`` which would incidate
``sm_86`` architecture, thus to use ``CMAKE_CUDA_ARCHITECTURES=86``.


If you leave ``CMAKE_CUDA_ARCHITECTURES`` unset, CMake queries ``nvidia-smi`` for the compute capability of every GPU visible at configure time and builds for the highest one found.
This is not portable, so set this flag explicitly when building for multiple systems. A good alternative is ``all-major`` which will compile for all major compute capabilities.
If ``nvidia-smi`` is missing or no GPU is visible at configure time (an HPC login node, or a container build), we fall back to ``all-major`` for you.

``FINUFFT_GPU`` selects the GPU backend: ``OFF`` (the default), ``CUDA`` or ``HIP``.
The older ``FINUFFT_USE_CUDA=ON`` is deprecated; it still selects ``CUDA`` and prints a deprecation warning.

AMD GPUs (HIP)
--------------

cuFINUFFT also builds for AMD GPUs with HIP, from the same sources.
This needs ROCm with hipFFT and rocThrust (the ``hip-devel``, ``hipfft-devel`` and ``rocthrust-devel`` packages):

.. code-block:: bash

    cmake -D FINUFFT_GPU=HIP -D CMAKE_HIP_ARCHITECTURES=gfx90a ..

``CMAKE_HIP_ARCHITECTURES`` names the GPU target, which ``rocminfo | grep gfx`` prints (``gfx90a`` is the MI210 and MI250).
The library name and the C API do not change. In ``cufinufft.h``, ``cuFloatComplex`` and ``cuDoubleComplex`` are HIP's ``hipFloatComplex`` and ``hipDoubleComplex``, and ``opts.gpu_stream`` takes a ``hipStream_t``.

Consuming an installed cuFINUFFT from CMake
--------------------------------------------

Once cuFINUFFT is built and installed (``cmake --install build --prefix <prefix>``
after the configure above), a downstream project finds it with ``find_package``
and links ``finufft::cufinufft``:

.. literalinclude:: ../examples/quick-start/cuda/CMakeLists.txt
    :language: cmake
    :start-after: docs-start: find_package_cuda
    :end-before: docs-end: find_package_cuda

The full recipe, with a runnable ``main.cu`` that checks its result against a
direct sum, is ``examples/quick-start/cuda/``; configure
it with ``cmake -S examples/quick-start/cuda -B build-app -DCMAKE_PREFIX_PATH=/path/to/install && cmake --build build-app``.
The recipe builds for the GPU of this machine. To build for other GPUs, pass
``-DCMAKE_CUDA_ARCHITECTURES=<arch>``.


.. _install_gpu_sites:

Building on HPC clusters
------------------------

Site-specific settings live in ``CMakePresets.json`` at the repository root
(see :ref:`presets <cmake-presets>`), which replaces the ``site=``/``target=``
``sites/make.inc.*`` mechanism of the legacy standalone cufinufft repository.
Two GPU presets cover every site we know of (the same sites also have
``make.inc`` files for the :ref:`make route <install_gpu_make>`):

======================  =========================================================
Preset                  When to use it
======================  =========================================================
``gpu-fat``             Any cluster whose GPU nodes are not all the same model,
                        or where you configure on a login node with no GPU
                        (Flatiron ``rusty``, CIMS, most university clusters).
``gpu-perlmutter``      NERSC Perlmutter: Cray ``cc``/``CC`` wrappers, A100
                        (``sm_80``).
======================  =========================================================

On Perlmutter, from a login node:

.. code-block:: bash

    module load PrgEnv-gnu gpu cudatoolkit cmake
    cmake --preset gpu-perlmutter
    cmake --build --preset gpu-perlmutter -j

Elsewhere, load the site's CUDA toolkit and a host compiler that ``nvcc``
accepts, then:

.. code-block:: bash

    cmake --preset gpu-fat
    cmake --build --preset gpu-fat -j

If you know the GPU you will run on, override the architecture to cut compile
time and binary size, e.g. ``cmake --preset gpu-fat -D
CMAKE_CUDA_ARCHITECTURES=80`` (A100) or ``90`` (H100).

.. note::

    The CPU library is compiled with ``-march=native`` by default. If your
    login node and your GPU nodes have different CPUs, either build on a GPU
    node (``srun``/``salloc`` an interactive job) or pass a portable
    ``-D FINUFFT_ARCH_FLAGS=-march=x86-64-v3``, otherwise the CPU part of the
    build may die with an illegal instruction at run time.

The legacy presets for NERSC Cori, Cori-GPU and OLCF Summit are not
reproduced: those machines have been retired (Cori in 2023, Summit in 2024),
and their settings were only a compute capability plus paths that CMake's
``find_package(CUDAToolkit)`` now discovers by itself.


.. _install_gpu_make:

Classic GNU make route
----------------------

CMake is the tested route (it is what CI builds), but the makefile also builds
the GPU library, for sites where a ``make.inc`` is the path of least
resistance:

.. code-block:: bash

    make cufinufft -j       # lib/libcufinufft.so and lib-static/libcufinufft.a
    make checkgpu           # compile and run 1d/2d/3d GPU math tests (needs a GPU)

Settings are overridden as usual by copying one of ``make-platforms/make.inc.*``
to ``make.inc`` in the repository root. The site files ``make.inc.FI``,
``make.inc.CIMS`` and ``make.inc.nersc_perlmutter`` are ported from the legacy
standalone cufinufft's ``sites/`` directory. The GPU-specific variables are:

=================  ==========================================================
Variable           Meaning (default)
=================  ==========================================================
``NVCC``           CUDA compiler (``nvcc``).
``NVARCH``         Architecture flags (``-arch=all-major``, ie a fat binary
                   that needs no GPU present to build). For a single known
                   GPU use eg ``-arch=sm_80``, which compiles much faster.
``CXX``            also used as ``nvcc``'s host compiler (``-ccbin``).
=================  ==========================================================

This route builds the same sources with equivalent flags, but does not handle
CCCL version pinning (it uses the CUDA toolkit's own copy), installation, or
the Python/MATLAB GPU interfaces; use CMake for those.


Testing
-------

To test your cuFINUFFT package, configure it with the ``BUILD_TESTING`` and ``FINUFFT_BUILD_TESTS`` flags set to ``ON``. In other words, run

.. code-block:: bash

    cmake -D FINUFFT_GPU=CUDA -D BUILD_TESTING=ON -D FINUFFT_BUILD_TESTS=ON ..

Then after compiling as above with ``cmake --build . --parallel``, you execute the tests using

.. code-block:: bash

    cmake --build . -t test

This runs a suite of GPU accuracy (mathematical correctness) and interface API tests. See the ``test/cuda/`` directory for individual usage and documentation of these tests.


Python interface
----------------

.. _install-python-gpu:

In addition to the C interface, cuFINUFFT also comes with a Python interface. As mentioned above, this can be most easily installed by running ``pip install cufinufft``, but it can also be installed from source. The Python interface code is located in the ``python/cufinufft`` subdirectory, so to install it, you first build the shared library as seen above, then run

.. code-block:: bash

    pip install python/cufinufft

Note that since cuFINUFFT supports a number of different GPU frameworks (CuPy, Numba, PyTorch, and PyCuda), it does not install any of these automatically as a dependency.
You must therefore install one of these manually.
For example, for CuPy, you would run

.. code-block:: bash

    pip install cupy-cuda12x

for the CUDA 12.x version of CuPy (use ``cupy-cuda11x`` with a CUDA 11 toolkit).
Assuming ``pytest`` is installed (otherwise, just run ``pip install pytest``), you can now test the installation by running

.. code-block:: bash

    pytest --framework=cupy python/cufinufft/tests

In contrast to the C interface tests, these check for correctness, so a successful test run signifies that the library is working correctly.
Note that you can specify other framework (``pycuda``, ``torch``, or ``numba``) for testing using the ``--framework`` argument.

Building inside a conda environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

conda is not an officially supported way to install cuFINUFFT. Building from source
inside a conda environment gets the CUDA toolkit and CuPy from conda-forge instead of
a system install; conda-forge packages CUDA 12.0 and newer, so a CUDA 11.8 build needs
a system toolkit and follows the sections above instead. The environment file and the
install script live next to the package they build, in ``python/cufinufft``. The conda
solver picks the newest CUDA toolkit the driver's major version allows; to build
against a specific version, add ``cuda-version=X.Y`` to the file and re-create the
environment.

.. code-block:: bash

  bash python/cufinufft/conda-install.sh

.. literalinclude:: ../python/cufinufft/conda-install.sh
   :language: bash
   :start-after: @conda_cufinufft_start
   :end-before: @conda_cufinufft_end

.. literalinclude:: ../python/cufinufft/environment.yml
   :language: yaml


Matlab interface
----------------

.. _install-matlab-gpu:

As of version 2.4, cuFINUFFT also comes with a MATLAB GPU ``gpuArray`` interface. To install this, you first build the shared library.
For example, assuming in the root directory of FINUFFT, then run

.. code-block:: bash

    cmake -S . -B build -D FINUFFT_GPU=CUDA -D FINUFFT_STATIC_LINKING=OFF -D CMAKE_VERBOSE_MAKEFILE:BOOL=ON -D CMAKE_CUDA_ARCHITECTURES=native

You may adjust ``CMAKE_CUDA_ARCHITECTURES`` to generate the code for different compute capabilities, e.g., use ``all-major`` which will compile for all major compute capabilities.
Then build the binary library

.. code-block:: bash

    cmake --build build

Then, to compile (on Linux or OSX platforms, at least) the MATLAB mexcuda executable, open MATLAB in the FINUFFT root directory and run

.. code-block:: matlab

    mexcuda -v 'LINKLIBS=$LINKLIBS -Wl,-rpath,/absolute/path/to/finufft/build -Lbuild -lcufinufft' matlab/cufinufft.cu -Iinclude -DR2008OO -largeArrayDims -output matlab/cufinufft

``-Lbuild`` specifies the relative path where ``libcufinufft.so`` is placed during the linking stage. ``-Wl,-rpath,/absolute/path/to/finufft/build`` specifies the absolute path where ``libcufinufft.so`` is, so that MATLAB can find it during runtime; change ``/absolute/path/to/finufft/build`` accordingly. You may remove ``-Wl,-rpath,/absolute/path/to/finufft/build``, you then need to export `LD_LIBRARY_PATH` to include path to `libcufinufft.so` so that MATLAB can find it during runtime.

You should now test your installation by opening MATLAB, then
``addpath matlab`` then ``run matlab/test/fullmathtest``, which should
complete CPU (if present) and GPU tests in a couple of seconds.

.. note::

   Before trying the above, certainly make sure you are able to ``mexcuda``, and then test, the MathWorks-supplied test code ``mexGPUExample.cu`` as per https://www.mathworks.com/help/parallel-computing/run-mex-functions-containing-cuda-code.html This may involve changing your GCC or CUDA versions.

.. note::

    Depending on your MATLAB version, ``mexcuda`` compiles the CUDA code using the NVIDIA ``nvcc`` compiler installed with MATLAB. If the MATLAB default one does not work, you may specify the location of ``nvcc`` on your system by storing it in the environment variable ``MW_NVCC_PATH``, eg via ``setenv("MW_NVCC_PATH","/path/to/CUDA/bin")`` and ``setenv("MW_ALLOW_ANY_CUDA","true")``. You may also check `toolbox/parallel/gpu/extern/src/mex/glnxa64/nvcc_g++.xml` to see how MATLAB finds the ``nvcc`` compiler.

.. note::

   We do not have a ``makefile`` task for building the MATLAB GPU interface, since ``libcufinufft.so`` is built in CMake instead of the makefile. A CMake mexcuda task for the above, and the Windows commands, are on the to-do list.
