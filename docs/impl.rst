Code implementation details
===========================

This file explains the algorithms and optimizations of the library. The GPU sections
come first, then the CPU spreader and interpolator.

.. note::

   This is a living document, started in 2025 (v 2.4.1). Implementation details are subject to change as
   performance and accuracy improvements are integrated.

GPU spreading and interpolation
-------------------------------

``gpu_method`` selects the GPU spreader, see :doc:`c_gpu`. This section covers the
output-driven spreader, ``gpu_method=3``.

Output driven
~~~~~~~~~~~~~

The **output-driven spreading strategy** is designed to reduce global memory traffic and
exploit shared memory locality. A CUDA block corresponds to a spatial tile in the output
grid, and shared memory is used to accumulate updates from multiple nonuniform points.
The original approach was developed by Juan Ignacio Polanco in
`NonuniformFFTs.jl <https://github.com/jipolanco/NonuniformFFTs.jl>`_.

The process follows three main stages:

1. **Per-thread kernel evaluation:**

   Each thread takes care of a single NU point and calculates all kernel values for that point.
   Kernel values are stored into shared memory (``kerevals``) in a batched layout,
   allowing reuse by all threads in the block.
   ``kerevals`` is a 3D array with shape ``(Np, dim, ns)``, where ``Np`` is the number of NUFFT points.
   Using CUDA parallelism it is possible to evaluate all the kernel values in parallel accessing
   ``kerevals(thread.id, dim, 0)``.
   The third parameter is always 0 because ``eval_kernel_vec``
   takes a pointer and writes ``ns`` values in one go.
   This corresponds to:

   .. code-block:: cpp

      eval_kernel_vec<T, ns>(&kerevals(i, 0, 0), x1, es_c, es_beta);

2. **Thread-cooperative accumulation in shared memory:**

   - Instead of assigning 1 thread per point (which would lead to shared memory collisions),
     all threads iterate over a small batch (``Np``) of NUFFT points.
     That is, the points are not processed in parallel, but the inner loop (tensor product) is.

     The **Shared Memory (SM) approach** does:

     .. code-block:: none

        parallel for point = 0 to NumPoints
          ...
          for x = 0 to ns
            for y = 0 to ns
              for z = 0 to ns
                ...

     The **Output-driven approach** does:

     For each point:

     - Loop over NUFFT points sequentially.
     - Parallelize over kernel grid entries using a flattened loop up to ``ns^{dim}``.

     Example pseudocode:

     .. code-block:: none

        for point = 0 to NumPoints, point+=np
          ...
          parallel for i = 0 to pow(ns, dim)
            ...
          ...

     The parallelism is flipped: SM parallelizes the outer loop (over points), while
     Output-driven parallelizes the inner loop (over the kernel values).
     There is no collision because the local grid tile (``local_subgrid``) is accessed by ``(ix, iy, iz)`` — and these
     are unique per thread as determined by the thread ID.
     This removes the need for ``AtomicAdd`` on the local subgrid.

3. **Atomic addition to global memory:**

   Unchanged from SM: once all points have been processed and accumulated into ``local_subgrid``,
   the block performs an atomic write to global memory (``fw``). Since this step is
   amortized over many points, its overhead is negligible.

Memory organization
^^^^^^^^^^^^^^^^^^^

- ``kerevals``:
  Stores kernel weights in shape ``(Np, dim, ns)``. Threads access only their assigned batch rows.

- ``local_subgrid``:
  A padded shared-memory grid with shape ``(bin_size + padding)^{dim}``.
  Where passing is ``padding = 2((ns+1)/2)``.
  Threads write to disjoint sections during accumulation to avoid races.

Design insights
^^^^^^^^^^^^^^^

This hybrid parallelization combines **per-point parallelism** (step 1) and **spatial parallelism**
(step 2):

- Threads collaborate rather than compete on shared memory access.
- Batching (``Np``) controls memory footprint and allows tuning for hardware constraints.
- Synchronization barriers ensure correctness before accessing shared buffers.

CPU spreading and interpolation
-------------------------------

This section describes how the CPU spreader and interpolator divide the work into
subproblems and assign the subproblems to threads.
:doc:`opts` describes the option fields.

Terms
~~~~~

The figure shows the main terms on a 2D fine grid.

.. image:: pics/spread_tile_subproblem.svg
   :width: 100%
   :alt: the fine grid divided into cubic cache tiles, one subproblem per non-empty tile

fine grid, cell
   The fine grid is the oversampled uniform grid of ``nf1 x nf2 x nf3`` points. A cell
   is one point of the fine grid, which holds one complex value.
``M``, strength
   ``M`` is the number of nonuniform points. The strength of a point is its complex
   value: the input of spreading and the output of interpolation.
``ns``
   The kernel width in fine grid points (``spopts.nspread``).
``nthr``, ``ntrans``, batch
   ``nthr`` is the number of threads, and ``ntrans`` the number of vectors of one
   transform. A batch is the group of vectors that one pass of ``execute`` handles.
subproblem, ``nb``
   A subproblem is a contiguous run of the sorted point list. One thread spreads or
   interpolates it. ``nb`` is the number of subproblems of one vector.
halo
   The border of ``ns/2`` fine grid points added on each side of the bounding box of a
   subproblem's points. The kernel of a point at the edge of the box reaches into it.
subgrid
   The box of the fine grid that one subproblem touches: the bounding box of its points,
   grown by the halo. ``get_subgrid`` computes it, so every kernel of every point lands
   in the subgrid.
tile, ``edge``
   A tile is a cube of the fine grid with side ``edge``. The sort bins the points by
   tile.
tile layout
   The tiles of the last sort and their ranges in the sorted point list.
add back, gather
   Spreading adds its subgrid into the fine grid (add back). Interpolation copies its
   subgrid out of the fine grid (gather).
write guard
   The lock or the atomic writes that protect the add back when threads share one fine
   grid.

The decomposition
~~~~~~~~~~~~~~~~~

Both directions of ``spopts.spread_direction`` use the same decomposition. Sec. 5.2 of
the FINUFFT paper (see :doc:`refs`) describes it for one vector. The sorted points are
divided into subproblems. Each subproblem is spread into its subgrid, and the subgrid is
added back under one ``omp critical``. The division aims at load balance: every thread
gets a similar number of points, independently of the point distribution.

The size of the subgrid has two costs.

**Residency.** The subgrid is the working set of one thread. A subgrid that fits one
core's L2 stays there for the whole subproblem. A larger subgrid does not fit L2: the
kernel writes go to L3 or to memory, and the subgrid evicts the other data of that core
from L2.

**Traffic.** ``add_wrapped_subgrid`` adds every cell of the subgrid back into the fine
grid and zeroes the cell in the same pass. The next subproblem thus starts from a zero
buffer. The pass covers the whole subgrid, so its empty regions also move under the
write guard. Interpolation has the same traffic once, in the gather.

Parallelism over the batch
~~~~~~~~~~~~~~~~~~~~~~~~~~

The paper's scheme parallelizes one vector. ``makeplan`` sets the batch size from
``ntrans``, ``nthr`` and ``opts.maxbatchsize``. The batch gives the threads a second axis.

The subproblems come from plan state alone, so every vector of a batch has the same
subproblems. The (vector, subproblem) pairs thus form a rectangle. One ``omp parallel``
region with ``collapse(2) schedule(dynamic, 1)`` hands the pairs to the threads, so the
load balance holds at any ``ntrans``. Spreading and interpolation both use this scheme.

Two subproblems collide only when they add back into the fine grid of the same vector.
The paper's process-wide ``omp critical`` therefore becomes one write guard per fine
grid.

A subproblem is one cache tile
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The sort bins the points by tile, and each tile that holds points is one subproblem.
This gives three properties.

**The subgrid size does not depend on N1.** The side of the subgrid is ``edge + ns``.
``spread_tile_cell_bits`` doubles ``edge`` while two conditions hold. The padded subgrid
fits one core's L2. The strengths of the points expected in one tile fit a quarter of
L2. The subgrid thus stays in L2 at every transform size.

**No subgrid wraps.** A two-level count-sort key holds the tile index in its high bits
and the cell in the tile in its low bits. The points of one tile are thus contiguous in the sorted list,
and their bounding box lies inside the tile. No tile crosses the periodic edge. At that
edge only the halo wraps. ``for_each_wrapped_run`` splits the add back or the gather into
runs, so no kernel wraps.

**Empty space costs nothing.** A tile without points gives no subproblem. A tile with few
points gives a subgrid bounded by those points, not by the tile. The add back thus never
touches a cell that the points cannot reach.

``opts.spread_debug=2`` prints the subgrids. Here is a 2D type-1 spread of one million
uniform points onto a 512 x 512 fine grid, with four threads and ``tol=1e-6``
(``ns=7``)::

    spread tiles of 64 grid pts per edge, cells of 32
    spread 2D (M=1000000; N1=512,N2=512,N3=1), nthr=4, batch=1
    cache tiles: 64 subprobs over 81 tiles, cap 31250 pts
    subgrid: off 61,-3       siz 72,71      #NU 15627
    subgrid: off -3,-3       siz 72,71      #NU 15656
    ...

and on the 4096 x 4096 fine grid::

    spread tiles of 256 grid pts per edge, cells of 32
    cache tiles: 256 subprobs over 289 tiles, cap 7812 pts
    subgrid: off -3,-3       siz 264,263    #NU 3996
    ...

The subgrids are 72 x 71 and 264 x 263, at most 1.1 MB per subproblem. No subgrid is
wider than its grid. On the
larger grid ``edge`` grows from 64 to 256: the tile size rule trades tile volume against
halo cost.

Two limits cap the points of one subproblem: twice the mean occupancy of a filled tile,
and the point budget ``L2 / (4 * 16 bytes)``. A tile over the cap is split into several
subproblems. Each one calls ``get_subgrid`` on its own points, so its subgrid is bounded
by the tile and by its points. A split thus cannot widen a subgrid. A split does repeat
the halo once per subproblem. The cap drops below the budget only when the filled tiles
cannot give the four subproblems per thread that the schedule needs for load balance.
The cache sets the subproblem size.

Without a sort there are no tiles. This is the case with ``opts.sort=-1``, and by
default for a 1D fine grid that fits in L2. The tile layout is then one tile over the
whole fine grid, the box that an unsorted point list spans anyway. The division cuts the
point list into equal chunks of at most ``max(point budget, fine grid cells)`` points,
and of at most one thread's share.

``indexSort`` writes the tile layout, and only ``setpts`` calls ``indexSort``. Every
spread and interpolation until the next ``setpts`` uses the same layout. A later
``setpts`` can resize the fine grid, and so change the sort decision. A type-3 plan sizes
the grid from its points. A type-1 or type-2 plan with automatic ``upsampfac`` re-plans
when the point density changes. ``indexSort`` therefore clears the layout first, so the
tiles of a sorted call never reach a later unsorted call.

The table gives the largest subgrid and **cells**, the sum of ``size1 * size2`` over
the subproblems. **cells** is the area the add back covers for one vector::

    distribution         largest box   cells
    uniform                  72 x 71      327k
    16 tight clusters        18 x 16       16k
    8 radial spokes          72 x 71      146k
    one tight cluster        36 x 29       27k

The padded subgrid
^^^^^^^^^^^^^^^^^^

``Subgrid`` holds the offsets, the extents ``size1``, ``size2``, ``size3``, the row
stride ``padded_size1`` and the ``tail``. ``set_row_layout`` sets ``size1``,
``padded_size1`` and ``tail`` together. The buffer has two kinds of padding: one tail
after the last row, and one or two extra cache lines in the row stride.

.. image:: pics/spread_subgrid_padding.svg
   :width: 100%
   :alt: the subgrid buffer: three rows of halo, tile interior and halo, with one
         SIMD tail past the last row and one or two optional extra cache lines per row

The **tail** holds the cells that the innermost SIMD store writes past the end of a row.
The kernel lanes past the end are zero, so the store adds zero to the next row. Only the
last row writes past the buffer, so ``cells()`` adds one tail for the whole buffer. The
buffer stays zero between subproblems: the add back zeroes every cell a run reaches. The
cells that no run reaches, the tail and the extra lines, keep their value, because the
store writes back what it read.

The tile size rule counts both kinds of padding. Its L2 limit is
``(edge + ns + pad) * (edge + ns)^(d-1) + tail`` cells, where ``pad`` is one cache line,
or two in 3D.

The **anti-alias padding** is the extra cache line in the row stride. The rule assumes
64-byte lines and a 4 KiB L1 set period, the L1 size over its ways. The number of ways
does not change it. A stride of a multiple of eight cache lines then puts every row on
the same eight L1 sets.
``set_row_layout`` adds one line to such a stride. In 3D it adds one more line when a
plane, or a plane less one row, is within two cache lines of a multiple of 4 KiB. Such a
plane stride puts the ``ns`` planes that the kernel reads on the same L1 sets.

The write guard
^^^^^^^^^^^^^^^

Only spreading writes the fine grid. The halos of neighbouring tiles overlap, so two
threads can add back into the same cells. The add back thus needs a write guard. The
threads that work on one vector stay in the vector's window of subproblems. At most
``min(nthr, nb)`` threads thus write one fine grid, and this count selects the guard. Up
to ``opts.spread_nthr_atomic`` writers, the guard is one lock per fine grid. Above that,
the add back uses atomic writes. These cost per cell, but the writers share the work.
One subproblem per vector, or one thread, needs no guard.

Interpolation only reads the fine grid, so it needs no guard. It also needs no buffer of
gathered strengths: each result goes to the index that its point had before the sort.

TODO
^^^^

* Colouring the tiles, so that no two neighbours run at the same time, would remove both
  guards from the add back (``spreadSorted``, ``include/finufft/spreadinterp.hpp``).
* A tile includes its halo at any occupancy, and empty tiles cost nothing. The remaining
  gain is an ``edge`` chosen against the halo cost (``spread_tile_cell_bits``,
  ``include/finufft/spread.hpp``).
* Both directions copy the coordinates of each subproblem into per-thread buffers
  before the kernels run (``spreadSorted`` and ``interpSorted``).
