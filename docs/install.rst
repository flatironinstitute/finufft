.. _install:

Installation
============

There are two main routes to compile the library from source:
via CMake (the recommended modern way, being more platform-independent, and the
only route for the Python/MATLAB GPU interfaces),
or via a GNU ``makefile`` (which has settings for platforms on linux, OSX, Windows).
Both can build the GPU library (see :ref:`Installation (GPU) <install_gpu>`).
We currently support both, and detail them in that order in the text below.
The main language requirements are a C/C++ compiler supporting OpenMP and the
C++17 standard.
The CPU and CUDA spread/interpolate paths dispatch through `POET <https://github.com/flatironinstitute/poet>`_,
a header-only library that, like ``xsimd`` and ``DUCC0``, is fetched automatically
by the build (into the ``deps`` subdirectory), so there is nothing to install by hand.
In practice, SIMD code generation also depends on the compiler version and
target CPU. FINUFFT builds with no issues on Linux and MacOS using current
compilers. We do not recommend any GCC version prior to 9 on x86_64, due to
vectorization issues.

.. note::
  There are now two choices of FFT library for the CPU build:

    * `FFTW3 <https://www.fftw.org>`_ (its single- and double-precision libraries must then already be installed), or
    * `DUCC0 FFT <https://gitlab.mpcdf.mpg.de/mtr/ducc>`_ (which is automatically installed into the ``deps`` subdirectory by CMake or GNU make).

  Both are available in either CMake or GNU make build routes. Currently FFTW3 is the default in both routes, since DUCC0 is new as of FINUFFT v2.3 and not as well tested. DUCC0 is from the same author as `PocketFFT <https://gitlab.mpcdf.mpg.de/mtr/pocketfft>`_ (used, for instance, by `scipy <https://scipy.org/>`_); however, DUCC0 FFT is more optimized than PocketFFT. Choosing DUCC0 also exploits the block-sparsity structure in 2D and 3D transforms, and is generally faster than FFTW3 in those cases. In 1D, the relative speed of FFTW3 and DUCC0 varies depending on `N` and the batch size. DUCC0 has no plan stage, whereas FFTW3 requires a plan stage. Some idea of their relative performance can be found in `this discussion <https://github.com/flatironinstitute/finufft/pull/463#issuecomment-2223988300>`_. We encourage the power user to try switching to DUCC to see if it is faster in their setting.

.. include:: _generated/platforms.rst

If you cannot get FINUFFT to compile (see details below), as a last resort you might find
a precompiled binary for your platform under Assets for various
`releases <https://github.com/flatironinstitute/finufft/releases>`_.
Please post an `Issue <https://github.com/flatironinstitute/finufft/issues>`_
to document your installation problem.

Python-only users can simply install via ``pip install finufft`` which downloads a generic binary from PyPI. If you prefer a local Python package build, see :ref:`below<install-python>`.

MATLAB-only users can similarly skip building from source by installing a precompiled MEX interface via `mip <https://mip.sh>`_, a package manager for MATLAB: ``mip install finufft`` then ``mip load finufft``. See the :ref:`MATLAB docs <matlab>` for details.

.. note::
    Here are some overall notes about Windows. On Windows, MSVC works fine. However, the LLVM toolchain included in Visual Studio does not seem to have OpenMP, but it is still possible to build single-threaded FINUFFT.
    The official windows LLVM distribution builds FINUFFT with no issues, but debug builds using sanitizers break.
    On Windows with MSVC, FINUFFT also requires ``VCOMP140D.DLL`` which is part of the `Microsoft Visual C++ Redistributable <https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170>`_.
    It is likely to be already installed in your system.
    If the library is built on Windows with LLVM, it requires ``libomp140.x86.64.dll``; see `here <https://devblogs.microsoft.com/cppblog/improved-openmp-support-for-cpp-in-visual-studio/>`_.
    On Windows the default CMake generator is Visual Studio (multi-config); see :ref:`multi-config` for the required ``--config`` flag, or use a :ref:`preset <cmake-presets>`.


Including FINUFFT into your own CMake project
---------------------------------------------

This is the easiest way to install and use FINUFFT if you already use
CMake in your own project, since CMake automates all aspects of
installation and compilation.
There are two options: CPM or FetchContent.
We recommend the first.

1) **CPM**. First include `CPM <https://github.com/cpm-cmake/CPM.cmake>`_ to your project, by following the `instructions <https://github.com/cpm-cmake/CPM.cmake/wiki/Downloading-CPM.cmake-in-CMake>`_ to automatically add CPM to CMake.
Then add the following to your ``CMakeLists.txt``:

.. code-block:: cmake

  # short version
  CPMAddPackage("gh:flatironinstitute/finufft#v2.6.0")

  # alternative in case custom options are needed
  CPMAddPackage(
    NAME             Finufft
    GIT_REPOSITORY   https://github.com/flatironinstitute/finufft.git
    GIT_TAG          v2.6.0
    GIT_SHALLOW      Yes
    GIT_PROGRESS     Yes
    EXCLUDE_FROM_ALL Yes
    SYSTEM
  )

  target_link_libraries(your_executable [PUBLIC|PRIVATE|INTERFACE] finufft::finufft)

Then CMake will automatically download FINUFFT and link it to your executable.

2) **FetchContent**: This tool is provided directly by CMake.
Add the following to your ``CMakeLists.txt``:

.. literalinclude:: ../examples/quick-start/fetchcontent/CMakeLists.txt
    :language: cmake
    :start-after: docs-start: fetchcontent
    :end-before: docs-end: fetchcontent

The full recipe is ``examples/quick-start/fetchcontent/CMakeLists.txt`` in the
source tree; configure and build it with ``cmake -S examples/quick-start/fetchcontent -B build-app && cmake --build build-app``.
Then CMake will automatically download FINUFFT and link it to your executable.

3) **Installed package via** ``find_package``. If FINUFFT has been built and
installed (see :ref:`below <cmake-install>`), a downstream project can consume
the installed package directly:

.. literalinclude:: ../examples/quick-start/find_package/CMakeLists.txt
    :language: cmake
    :start-after: docs-start: find_package
    :end-before: docs-end: find_package

The full recipe is ``examples/quick-start/find_package/CMakeLists.txt``; configure
it with ``cmake -S examples/quick-start/find_package -B build-app -DCMAKE_PREFIX_PATH=/path/to/install && cmake --build build-app``.

Point CMake at the install prefix when configuring your project, e.g.
``-DCMAKE_PREFIX_PATH=/path/to/install`` (or ``-Dfinufft_DIR=/path/to/install/lib/cmake/finufft``).
The installed package exports its public headers as a file set, so the
consumer needs CMake 3.23 or later.
The package config pulls in the required dependencies automatically
(OpenMP, and for a *static* install the FFT backend). A **shared** install is
fully self-contained — everything, including the FFT backend, is baked into the
library (``libfinufft.so``/``.dylib`` or ``finufft.dll``), so only the OpenMP
runtime is needed at link time. A **static** ``libfinufft.a`` bundles the DUCC0
or downloaded FFTW it was built with; for a *system* FFTW the install ships the
``FindFFTW`` module that located it, which ``find_package(finufft)`` re-runs to
find the same FFTW in the consumer.

FINUFFT installs itself only when it is the top-level project. When FINUFFT
enters a build as a subproject (``add_subdirectory``, FetchContent, CPM), the
default of ``FINUFFT_ENABLE_INSTALL`` is OFF, and ``cmake --install`` on the
parent project installs the parent alone. Configure with
``-DFINUFFT_ENABLE_INSTALL=ON`` to install FINUFFT from a subproject build.

4) **vcpkg**. FINUFFT is not in the vcpkg registry yet. The overlay port in
``tools/vcpkg`` builds FINUFFT from a clone of this repository. In classic mode:

.. code-block:: bash

    git clone https://github.com/flatironinstitute/finufft.git
    vcpkg install finufft --overlay-ports=finufft/tools/vcpkg

Then configure the project with the vcpkg toolchain,
``-DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake``, and
use ``find_package(finufft)`` as in 3). In manifest mode, add ``"finufft"`` to
the ``dependencies`` of the project's ``vcpkg.json``, and give the overlay in
``vcpkg-configuration.json``:

.. code-block:: json

    { "overlay-ports": ["/path/to/finufft/tools/vcpkg"] }

The default features are ``fftw`` and ``openmp``; ``finufft[core,ducc0,openmp]``
uses DUCC0 instead of FFTW. CPM downloads xsimd, POET, findFFTW and DUCC0 during
the build, so the install needs network access. vcpkg's binary cache does not
see changes to the clone. After a ``git pull``, install again with
``--binarysource=clear`` (in classic mode, run ``vcpkg remove finufft`` first).
CI runs both modes on x64-linux with ``tools/ci/vcpkg-port-test.sh``.

CMake based installation and compilation
----------------------------------------

Make sure you have ``cmake`` version at least 3.23 (the presets file needs 3.25).

.. _cmake-presets:

Quick start with CMake presets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

FINUFFT ships a ``CMakePresets.json`` at the repository root that captures
the canonical configurations used by CI and recommended for end users.
Presets work identically across Linux, macOS, and Windows, and are picked
up automatically by Visual Studio, VS Code (CMake Tools), and CLion.

The recommended developer workflow is three commands:

.. code-block:: bash

  cmake --preset dev
  cmake --build --preset dev
  ctest --preset dev

List all available presets with ``cmake --list-presets all``. The most
useful ones are:

=================== =================================================================
Preset               When to use it
=================== =================================================================
``default``          End-user Release build (Ninja, single-config).
``dev``              Contributor default: RelWithDebInfo, tests and examples on.
``dev-ducc``         Same as ``dev`` but uses DUCC0 instead of FFTW.
``ninja-multi``      Multi-config build; works the same on every OS (see below).
``sanitizers``       Debug build with ASAN/UBSAN enabled.
``static-analysis``  clang-tidy + cppcheck inline (matches the CI static-analysis job).
``fortran``          Build the Fortran wrappers and examples.
``matlab``           Build the MATLAB MEX interface.
``docs``             Build the sphinx HTML docs; the ``web`` target serves them.
``dev-docs``         Same as ``dev`` plus the sphinx docs targets.
``gpu``              Build the cuFINUFFT GPU library (CUDA toolchain required).
``gpu-fat``          GPU build for mixed GPU models, or a login node with no GPU
                     (see :ref:`HPC clusters <install_gpu_sites>`).
``gpu-perlmutter``   GPU build on NERSC Perlmutter (Cray wrappers, A100).
``all``              CPU + GPU + tests in one configuration.
``all-wrappers``     Every CPU language wrapper at once (MATLAB + Fortran + DUCC0).
=================== =================================================================

See the `cmake-presets(7) <https://cmake.org/cmake/help/latest/manual/cmake-presets.7.html>`_
manual for the full preset reference.

.. _cmake-install:

Quick start without presets
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The basic quick download, default building, and test and install
is then done by:

.. code-block:: bash

  git clone https://github.com/flatironinstitute/finufft.git
  cd finufft
  cmake -S . -B build -DFINUFFT_BUILD_TESTS=ON --install-prefix /path/to/install
  cmake --build build --parallel
  ctest --test-dir build
  cmake --install build

In ``build``, this creates the static library (``libfinufft.a`` on linux or OSX), and runs a test that should take a
couple of seconds and report something like ``100% tests passed, 0 tests failed out of 17``. It then attempts to install the library.
To instead build a shared library, see the ``FINUFFT_STATIC_LINKING`` CMake option below.

.. _multi-config:

Multi-configuration generators (Visual Studio, Xcode, Ninja Multi-Config)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

CMake generators come in two flavors. *Single-config* generators
(Unix Makefiles, Ninja) bake the build type into the build directory:
``-DCMAKE_BUILD_TYPE=Release`` at configure time determines what ``cmake
--build`` produces. *Multi-config* generators (Visual Studio, Xcode,
Ninja Multi-Config) ignore ``CMAKE_BUILD_TYPE`` and instead require the
configuration to be chosen at build, test, and install time.

This matters on Windows in particular, where CMake's default generator
is Visual Studio. You can tell which generator was selected from the
configure output (look for the ``-- Generator: ...`` line).

With a multi-config generator, every command that operates on the build
tree must specify ``--config <cfg>``:

.. code-block:: bash

  cmake -S . -B build -DFINUFFT_BUILD_TESTS=ON
  cmake --build build --config Release --parallel
  ctest   --test-dir build --build-config Release
  cmake --install build --config Release

Omitting ``--config`` on ``ctest`` typically reports::

  Test not available without configuration. (Missing "-C <config>"?)

The easier alternative is the ``ninja-multi`` preset, which works the
same way on every platform:

.. code-block:: bash

  cmake --preset ninja-multi
  cmake --build --preset ninja-multi
  ctest --preset ninja-multi

If you prefer a traditional single-config build on Windows, force a
single-config generator explicitly:

.. code-block:: bash

  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFINUFFT_BUILD_TESTS=ON
  cmake --build build --parallel
  ctest --test-dir build

.. note::

   The use of ``--install-prefix`` and the final install command are optional, if the user is happy working with the static library in ``build``. If you don't supply ``--install-prefix``, it will default to ``/usr/local`` on most systems. If you don't have root access for your install directory, it will complain. If you supply a prefix, make sure it is one you can write to, such as ``$HOME/local``.

To use the library, link against either the static or dynamic library in ``build``, or your installed version
(i.e. ``/path/to/install/lib64/libfinufft.so`` or ``/path/to/install/lib/libfinufft.so``). If you link to the shared library, you should also tell your compiled binary to store
the location of that library in its ``RPATH``. Let's say you installed with the prefix ``$HOME/local``, your
system prefers the ``lib64`` library directory, and you're still in the build directory. Then...

.. code-block:: bash

  g++ -o simple1d1 ../examples/simple1d1.cpp -I$HOME/local/include -L$HOME/local/lib64 -Wl,-rpath $HOME/local/lib64 -lfinufft -O2


will manually build the executable for our ``simple1d1`` example, and drop it in the current directory.

Here are our CMake build options, showing name, explanatory text, and default value, straight from the ``CMakeLists.txt`` file:

.. literalinclude:: ../CMakeLists.txt
   :language: cmake
   :start-after: @cmake_opts_start
   :end-before: @cmake_opts_end

After a CMake MATLAB build, the MEX executable and associated M-files will be in ``build/matlab``. There is currently no CTest for MATLAB. Instead, open MATLAB by hand, add this ``build/matlab`` directory to your path,
cd to ``matlab/test`` and run ``fullmathtest`` which should run for 1 second
and pass.

Octave, instead of (or as well as) MATLAB, can be built the same CMake way by setting
``-DFINUFFT_BUILD_OCTAVE=ON``; this needs ``mkoctfile``, ``octave`` and
``octave-config`` on ``PATH`` (install ``octave`` and ``liboctave-dev``/``octave-devel``).
It builds ``finufft.mex`` as a native CMake module library into ``build/octave`` and, if
``FINUFFT_BUILD_TESTS`` is also ``ON``, registers the Octave ``.m`` scripts as individual
CTest entries under the ``octave`` label.


One library for different CPUs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default CMake builds for the CPU of the build machine. To build one library that runs well on different CPUs, configure with ``-DFINUFFT_DISPATCH=ON`` (x86-64, or aarch64 on Linux). The library then holds the plan code for several instruction sets, and the first plan picks the widest one that the CPU runs. With ``opts.debug=1`` each plan prints its instruction set.

The rest of the code uses the default instruction set of the compiler, which must be the lowest one. Do not raise it with ``-march`` in ``CMAKE_CXX_FLAGS``. If the compiler itself targets a newer CPU, add ``-DCMAKE_C_FLAGS=-march=x86-64 -DCMAKE_CXX_FLAGS=-march=x86-64``. Do not add ``-flto``: the build stops with an error.

Notes on compiler flags for various systems
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These apply to CMake (as above), or GNU make (as below).

.. warning::
    On x86_64, GCC 8.5 may fail in ``xsimd`` when ``-march=native`` enables
    AVX-512 on an AVX-512-capable CPU. The workaround is to disable AVX-512
    explicitly, for instance by adding ``CFLAGS += -mno-avx512f`` to
    ``make.inc`` for the GNU make route, or by configuring CMake with
    ``-DFINUFFT_ARCH_FLAGS='-march=native;-mno-avx512f'`` to preserve native
    tuning while masking AVX-512. For this reason we recommend GCC 9 or newer
    on x86_64.

.. warning::
    Using ``--fast-math`` or ``/fp:fast`` can break FINUFFT and its tests.
    On windows with msvc cl, ``DUCC0 FFT`` has to compile with ``/fp:fast``, otherwise some tests (run_finufft3d_test_float, run_finufft3dmany_test_float) may fail because of the resulting error is larger than the tolerance.
    On the other hand, finufft on Windows with msvc cl should not compile with flag ``/fp:fast``, with ``/fp:fast`` the test run_dumbinputs_double will result in segfault, because ``/fp:fast`` makes values (NaN, +infinity, -infinity, -0.0) may not be propagated or behave strictly according to the IEEE-754 standard.

.. warning::

  Intel compilers (unlike GPU compilers) currently engage ``fastmath`` behavior with ``-O2`` or ``-O3``, which can interfere with ``std::isfinite`` in FINUFFT's source and tests. For ``icpx``, CMake adds ``-fno-fast-math`` and ``-fcomplex-arithmetic=basic`` so its Release flags match gcc and clang; for the GNU make route, ``cp make-platforms/make.inc.icpx make.inc`` applies the same flags.


Classic GNU make based route
----------------------------

Below we deal with the three standard OSes in order: 1) **linux**, 2) **Mac OSX**, 3) **Windows**.
We have some users contributing settings for other platforms, for instance
PowerPC. The general procedure to download, then compile for a particular platform is, illustrating with the PowerPC case::

  git clone https://github.com/flatironinstitute/finufft.git
  cd finufft
  cp make-platforms/make.inc.powerpc make.inc
  make test -j

Have a look in ``make-platforms/`` to see what is available, and/or edit your ``make.inc`` based on looking in the ``makefile`` and quirks of your local platform. We have continuous integration which tests the default (linux) settings in this ``makefile``, plus those in three OS-specific settings, currently::

  make-platforms/make.inc.macosx_clang
  make-platforms/make.inc.macosx_gcc
  make-platforms/make.inc.windows_msys

Thus, those are the recommended files for OSX or Windows users to try as their ``make.inc``.
The makefile also builds the GPU library via ``make cufinufft``; see
:ref:`the GPU make route <install_gpu_make>`.

.. note::

  If your makefile compilation fails after updating FINUFFT (especially with ``xsimd``-related errors), do ``make setupclean`` to remove any old versions of dependencies (xsimd, ducc, etc), as well as ``make clean``, before doing ``make test``.

If there is an error in testing on what you consider a standard set-up,
please file a detailed bug report as a New Issue at https://github.com/flatironinstitute/finufft/issues

Quick linux GNU make install instructions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Unless you select ``FFT=DUCC``, make sure you have packages ``fftw3`` and ``fftw3-dev`` (or their equivalent on your distro) installed.
Then ``cd`` into your FINUFFT directory and do ``make test -j``.
This should compile the dynamic library in ``lib/`` (taking around 10-30 seconds, mostly due to templated SIMD code), some C++ test drivers in ``test/``, then run them,
printing terminal output that ends in a ``0 segfaults`` line and a ``0 fails`` line.
The test count in those two lines is 13 for double precision on linux or macOS:
``test/check_finufft.sh`` runs 11 tests unconditionally, adds ``error_handling``
in double precision only, and adds ``threadsafe_execute`` everywhere except
Windows. Single precision therefore reports 12, and Windows one fewer again.

As of v2.5 the tests have become more extensive, and now take around 10-20 seconds to run.
This output repeats for double then single precision (hence, scroll up to check the double also gave no fails).
If this fails, see the more detailed instructions/tips below.
If it succeeds,
please look in ``examples/``, ``test/``, and the rest of this manual,
for examples of how to call and link to the library.

Make build tasks and options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Here are the GNU make tasks and options, taken from the current ``makefile`` output:

.. literalinclude:: makefile.doc

The variables ``OMP`` and ``FFT`` need to be used consistently for downstream make tasks
(e.g: ``make test -j && make examples FFT=DUCC`` will fail).
They can instead be set in your ``make.inc``.
A ``make objclean`` (eg, via ``make clean``) is needed before changing use of such variables.
As usual, user environment variables are also visible to GNU make.


Dependencies
~~~~~~~~~~~~

This library is fully supported for unix/linux, and partially for
Mac OSX for Windows (eg under MSYS or WSL using MinGW compilers).

For the basic libraries you must have:

* C++ compiler supporting C++17, such ``g++`` in GCC, or ``clang`` (version >=3.4)
* GNU ``make`` and other standard unix/POSIX tools such as ``bash``

Optionally you need:

* By default (unless ``FFT=DUCC``) FFTW3 (version at least 3.3.6) including its development libraries
* for Fortran wrappers: compiler such as ``gfortran`` in GCC
* for MATLAB wrappers: MATLAB (versions at least R2016b up to current work)
* for Octave wrappers: recent Octave version at least 4.4, and its development libraries
* for the python wrappers you will need ``python`` version at least 3.10 (python 2 is unsupported), with ``numpy``.


1) Linux: tips for installing dependencies and compiling
-------------------------------------------------------------------

On a Fedora/CentOS linux system, the base dependencies (including optional FFTW3) can be installed by::

  sudo yum install make gcc gcc-c++ fftw-devel libgomp

To add Fortran and Octave language interfaces also do::

  sudo yum install gcc-gfortran octave octave-devel

.. note::

  We are not exactly sure how to install ``python3`` and ``pip3`` using ``yum``. You may prefer to use ``conda`` or ``virtualenv`` to set up a python environment anyway (see bottom).

Alternatively, on Ubuntu linux, base dependencies are::

  sudo apt-get install make build-essential libfftw3-dev

and for Fortran, Python, and Octave language interfaces also do::

  sudo apt-get install gfortran python3 python3-pip octave liboctave-dev

In older distros you may have to compile ``octave`` from source to get the needed >=4.4 version.

You should then compile and test the library via various ``make`` tasks, as discussed above.
The make tasks (eg ``make lib``) compiles double and single precision functions,
which live simultaneously in ``libfinufft``, with distinct function names.

The make variable ``OMP=OFF`` builds a single-threaded library without
reference to OpenMP.
Since you may always set ``opts.nthreads=1`` when calling the multithreaded
library, the point of having a single-threaded library is
mostly for small repeated problems to avoid *any* OpenMP overhead, or
for debugging purposes.
You *must* do at least ``make objclean`` before changing this threading
option.

**Testing**. The initial test is ``test/basicpassfail`` which is the most basic double-precision smoke test,
producing the exit code 0 if success, nonzero if fail.
You can check the exit code thus::

  test/basicpassfail; echo $?

The single-precision version is ``test/basicpassfailf``.
The make task also runs ``(cd test; OMP_NUM_THREADS=4 ./check_finufft.sh)`` which is the main
validation of the library in double precision, and
``(cd test; OMP_NUM_THREADS=4 ./check_finufft.sh SINGLE)`` which does it in single precision.
Since these call many tiny problem sizes, they will (due to openmp and fftw thread-wise overheads)
run much faster with less than the full thread count, explaining our use of 4 threads.
Text (and stderr) outputs are written into ``test/results/*.out``.

Use ``make perftest`` for larger spread/interpolation and NUFFT tests taking 30=60 seconds. This writes log files into ``test/results/``.

Run ``make`` without arguments for full list of possible make tasks (see above).

**High-level interfaces**.
See :ref:`below<install-python>` for python compilation.

``make matlab`` to compile the MEX interface to matlab,
then within MATLAB add the ``matlab`` directory to your path,
cd to ``matlab/test`` and run ``fullmathtest`` which should run for 1 second
and pass.

.. note::

   If this MATLAB test crashes, it is most likely to do with incompatible versions of OpemMP. Thus, you will want to make (or add to) a file ``make.inc`` the line::

      OMPLIBS=/usr/local/MATLAB/R2020a/sys/os/glnxa64/libiomp5.so

   or appropriate to your MATLAB version. You'll want to check this shared
   object exists. Then ``make clean`` and ``make test -j``, finally
   ``make matlab`` again.

``make octave`` to compile and test the MEX-like interface to Octave.



2) Mac OSX: tips for installing dependencies and compiling
-----------------------------------------------------------

.. note::

   The below has been tested on 10.14 (Mojave) with both clang and gcc-8, and 10.15 (Catalina) with clang. The notes are a couple of years out of date (as of 2024).

First you'll want to set up Homebrew, as follows. We assume a fresh OSX machine.
If you don't have Xcode, install Command Line Tools
(which is a few hundred MB download, much smaller than the now
10 GB size of Xcode),
by opening a terminal (from ``/Applications/Utilities/``) and typing::

  xcode-select --install

You will be asked for an administrator password.
Then, also as an administrator,
install Homebrew by pasting the installation command from
https://brew.sh

Then install the packages the macOS clang CI arm installs:

.. code-block:: bash

   brew install libomp fftw

This happens to also install the latest GCC (which was 8.2.0 in Mojave,
and 10.2.0 in Catalina, in our tests).

If you are python-only, use::

     brew install python3
     pip3 install finufft

Or, for experts to compile python interfaces locally using either clang or gcc,
see :ref:`below<install-python>`.

Now to compiling the library for C++/C/fortran/MATLAB/octave use.
There are now two options for compilers: 1) the native ``clang`` which
works with octave but will *not*
so far allow you to link against fortran applications, or 2) GCC, which
will allow fortran linking with ``gfortran``, but currently fails with
octave.

The clang route (default)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Once you have downloaded FINUFFT from github, go to its top directory.
You now need to decide if you will be wanting to call FINUFFT from
MATLAB (and currently have MATLAB installed). If so, do::

  cp make-platforms/make.inc.macosx_clang_matlab make.inc

Else if you don't have MATLAB, copy the file the CI arm copies:

.. code-block:: bash

   cp make-platforms/make.inc.macosx_clang make.inc

.. note::

  The difference here is the version of OpenMP linked: MATLAB crashes when ``gomp`` is linked, so for MATLAB users the OpenMP version used by MATLAB must be linked against (``iomp5``), not ``gomp``.

Whichever you picked, now try ``make test -j``, and clang should compile and you should get ``0 fails``.

**clang MATLAB setup**. Assuming you chose the MATLAB clang variant above,
you should now ``make matlab``. You may need to do ``make matlab -j``; see
https://github.com/flatironinstitute/finufft/issues/157 which needs attention.
To test, open MATLAB, ``addpath matlab``,
``cd matlab/test``, and ``fullmathtest``, which should pass in about 1 second.

.. note::

   Unfortunately OSX+MATLAB+mex is notoriously poorly supported, and you may need to search the web for help on that, then `check you are able to compile a simple mex file first <https://www.mathworks.com/help/matlab/matlab_external/getting-started.html>`_.
   For instance, on Catalina (10.15.6), ``make matlab`` fails with a warning involving Xcode ``license has not been accepted``, and then an error with ``no supported compiler was found``. Eventually `this property file hack worked <https://www.mathworks.com/matlabcentral/answers/307362-mex-on-macosx-without-xcode>`_, which simply requires typing ``/usr/libexec/PlistBuddy -c 'Add :IDEXcodeVersionForAgreedToGMLicense string 10.0' ~/Library/Preferences/com.apple.dt.Xcode.plist``
   Please also read our https://github.com/flatironinstitute/finufft/issues and if you *are* able to mex compile, but ``make matlab`` fails, post a new Issue.

Octave interfaces work out of the box (this also runs a self-test)::

  brew install octave
  make octave

The GCC route
~~~~~~~~~~~~~~

This is less recommended, unless you need to link from ``gfortran``, when it
appears to be essential. Install the compiler and copy the matching
``make.inc``, as the macOS GCC CI arm does:

.. code-block:: bash

   brew install gcc fftw
   cp make-platforms/make.inc.macosx_gcc make.inc

The unversioned ``gcc`` formula always holds the newest GCC major, so its
``bin`` dir holds exactly one version of each compiler and
``make.inc.macosx_gcc`` needs no edit on a GCC major bump. To pin a GCC major,
pass ``CXX=g++-15 CC=gcc-15`` on the make line instead.

Then ``make test -j`` as above, which CI also runs. ``make fortran`` compiles
and tests the fortran interfaces; CI reaches those through
``cmake --preset fortran`` instead, so that target is not covered here.
Linking from ``gfortran`` needs ``make fortran``.

.. note::

   A problem between GCC and the new XCode 15 requires a workaround to add ``LDFLAGS+=-ld64`` to force the old linker to be used. See the above file ``make.inc.macosx_gcc``.

We find python may be built as :ref:`below<install-python>`.
We found that octave interfaces do not work with GCC; please help.
For MATLAB, the MEX settings may need to be
overridden: edit the file ``mex_C++_maci64.xml`` in the MATLAB distro,
to read, for instance::

  CC="gcc-8"
  CXX="g++-8"
  CFLAGS="-ansi -D_GNU_SOURCE -fexceptions -fPIC -fno-omit-frame-pointer -pthread"
  CXXFLAGS="-ansi -D_GNU_SOURCE -fPIC -fno-omit-frame-pointer -pthread"

These settings are copied from the ``glnxa64`` case. Here you will want to replace the compilers by whatever version of GCC you have installed, eg via brew.
For pre-2016 MATLAB Mac OSX versions you'll instead want to edit the ``maci64``
section of ``mexopts.sh``.

.. note::

   GCC with OSX is only partially supported. Please help us if you can!



3) Windows GNU make: tips for compiling
------------------------------------------

We have users who have adjusted the makefile to work - at least to some extent - on Windows 10. We suggest switching to the above CMake route instead for Windows, since we will not invest much effort supporting the ``makefile`` for Windows. If you are only interested in calling from Octave (which already comes with MinGW-w64 and FFTW), then we have been told this can be done very simply: from within Octave, go to the ``finufft`` directory and do ``system('make octave')``. You may have to tweak ``OCTAVE`` in your ``make.inc`` in a similar fashion to below.

More generally, please make sure to have a recent version of Mingw at hand, preferably with a 64bit version of gnu-make like the WinLibs standalone build of GCC and MinGW-w64 for Windows. Note that most MinGW-w64 distributions, such as TDM-GCC, do not feature the 64bit gnu-make. Fortunately, this limitation is only relevant to run the tests. To prepare the build of the static and dynamic libraries run::

  copy make-platforms/make.inc.windows_mingw make.inc

Subsequently, open this ``make.inc`` file with the text editor of your choice and assign the parent directories of the FFTW header file to ``FFTW_H_DIR``, of the FFTW libraries to ``FFTW_LIB_DIR``, and of the GCC OpenMP library lgomp.dll to ``LGOMP_DIR``. Note that you need the last-mentioned only if you plan to build the MEX-interface for MATLAB. Now, you should be able to run::

  make lib

If the command ``make`` cannot be found and the MinGW binaries are part of your system PATH: Keep in mind that the MinGW installation contains only a file called mingw32-make.exe, not make.exe. Create a copy of this file, call it make.exe, and make sure the corresponding parent folder is part of your system PATH. If the library is compiled successfully, you can try to run the tests. Note that your system has to fulfill the following prerequisites to this end: A Linux distribution set up via WSL (has been tested with Ubuntu 20.04 LTS from the Windows Store) and the 64bit gnu-make mentioned before. Further, make sure that the directory containing the FFTW-DLLs is part of your system PATH. Otherwise the executables built will not run. As soon as you have everything set up, run the following command::

  make test

In a similar fashion, the examples can now be build with ``make examples``. This rule of the makefile does neither require WSL nor the 64bit gnu-make and should hopefully work out-of-the-box. Finally, it is also possible to build the MEX file needed to call FINUFFT from MATLAB. Since the MinGW support of MATLAB is somewhat limited, you will probably have to define the environment variable ``MW_MINGW64_LOC`` and assign the path of your MinGW installation. Hint to avoid misunderstandings: The last-mentioned directory contains folders named ``bin``, ``include``, and ``lib`` among others. Then, the following command should generate the required MEX-file::

  make matlab

For users who work with Windows using MSYS and MinGW compilers, please
try::

  cp make-platforms/make.inc.windows_msys make.inc
  make test -j

Also see https://github.com/flatironinstitute/finufft/issues




.. _install-python:

Building a Python interface to a locally compiled library
---------------------------------------------------------

Recall that the basic user may simply ``pip install finufft``,
then check it worked via either (if you have ``pytest`` installed)::

  pytest python/finufft/test

or the older-style eyeball check with::

  python3 python/finufft/test/run_accuracy_tests.py

which should report errors around ``1e-6`` and throughputs around 1-10 million points/sec.

However, better performance will result by locally compiling the library on your CPU into a Python module. This can better exploit your CPU's capabilities than the ``pypi`` distribution that ``pip install finufft`` downloads.
We assume ``python`` (hence ``pip``; make sure you have that installed), at least version 3.10. We now use the modern ``pyproject.toml`` build system,
which locally compiles with cmake (giving you native performance on your CPU).
For this, run::

  pip install python/finufft

which compiles the library from source then installs the Python module.
If you see a complaint about missing ``setup.py``, you need a more recent version of pip/python.
You should then run the above tests. You could also run tests and examples via ``make python``.

An additional performance test you could then do is::

  python python/finufft/test/run_speed_tests.py

.. note::

   On OSX, if trouble with python with clang: we have found that the above may fail with an error about ``-lstdc++``, in which case you should try setting an environment variable like::

     export MACOSX_DEPLOYMENT_TARGET=10.14

   where you should replace 10.14 by your OSX number.

.. note::

   As of v2.0.1, our python interface is quite different from Dan Foreman-Mackey's original repo that wrapped finufft: `python-finufft <https://github.com/dfm/python-finufft>`_, or Jeremy Magland's wrapper. The interface is simpler, and the existing shared binary is linked to (no recompilation). Under the hood we achieve this via ``ctypes`` instead of ``pybind11``.


Building inside a conda environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

conda is not an officially supported way to install FINUFFT;
Building from source inside a conda environment gives a library tuned
to the machine's CPU (the wheels target baseline ``x86-64``). The environment file and
the install script live next to the package they build, in ``python/finufft``:

.. code-block:: bash

  bash python/finufft/conda-install.sh

.. literalinclude:: ../python/finufft/conda-install.sh
   :language: bash
   :start-after: @conda_finufft_start
   :end-before: @conda_finufft_end

.. literalinclude:: ../python/finufft/environment.yml
   :language: yaml

``pip install .`` builds this checkout, not the PyPI package. Add
``--config-settings=cmake.define.FINUFFT_USE_DUCC0=ON`` to the script's ``pip install``
line to use the bundled DUCC0 FFT instead of FFTW. This recipe is from
`@remy-abergel <https://github.com/flatironinstitute/finufft/discussions/649#discussioncomment-12969277>`_
(issue #668). The GPU package follows the same pattern; see :ref:`install_gpu`.

A few words about python environments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

There can be confusion and conflicts between various versions of python and installed packages. It is therefore a very good idea to use virtual environments. Here's a simple way to do it from a shell in the FINUFFT top directory (after installing ``python-virtualenv``)::

  virtualenv -p /usr/bin/python3 env1
  source env1/bin/activate

Now you are in a virtual environment that starts from scratch. All pip installed packages will go inside the ``env1`` directory. (You can get out of the environment by typing ``deactivate``). Also see documentation for ``conda``. In both cases ``python`` will call the version of python you set up. To get the packages FINUFFT needs, install the requirements of whichever
interface you want, ``python/finufft/requirements.txt`` for the CPU package or
``python/cufinufft/requirements.txt`` for the GPU one::

  pip install -r python/finufft/requirements.txt
  # or, for the GPU package: pip install -r python/cufinufft/requirements.txt

Then ``pip install finufft`` or build as above.
