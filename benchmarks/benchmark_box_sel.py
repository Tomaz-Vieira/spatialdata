# pyright: reportPrivateUsage=false

"""Benchmark Points.box_sel (dask ops) vs Points.box_sel_njit (numba kernel per partition).

This is a standalone script, not an asv benchmark (it defines no `time_*` functions). Run it from the repo root with
the JIT enabled:

    python benchmarks/benchmark_box_sel.py                  # everything
    python benchmarks/benchmark_box_sel.py --foreign-only   # only foreign_box_sel
"""


from __future__ import annotations

import re
import sys
import time
from collections.abc import Callable
from typing import Any

import dask
import dask.dataframe as dd
import numba as nb
import numpy as np
import numpy.typing as npt
import pandas as pd

from spatialdata._core.transformation_manager import transformations_facade as tf
from spatialdata._core.transformation_manager.transformations_facade import AxisAlignedBoundingBox, Extent, Points
from spatialdata.transformations._graph import AffineEdge, Axis, CoordSystem

Y = Axis.from_spatialdata_axis_name("y")
X = Axis.from_spatialdata_axis_name("x")
Z = Axis.from_spatialdata_axis_name("z")

REPEATS = 5


# Variants of tf._inside_box_kernel for comparison. They read the columns directly instead of going through an affine
# matrix (the facade passes the identity for a plain box selection).


@nb.njit(cache=True)
def _inside_box_kernel__no_branch[T: np.number[Any]](
    columns: tuple[npt.NDArray[T], ...], starts: tuple[float, ...], stops: tuple[float, ...]
) -> npt.NDArray[np.bool_]:
    n_rows = columns[0].shape[0]
    out = np.empty(n_rows, dtype=np.bool_)
    for i in range(n_rows):
        inside = True
        for j in range(len(columns)):
            v = columns[j][i]
            inside &= (starts[j] <= v) & (v <= stops[j])
        out[i] = inside
    return out


# Same as _inside_box_kernel__no_branch but with an early break, which prevents SIMD vectorization.
@nb.njit(cache=True)
def _inside_box_kernel__branchy[T: np.number[Any]](
    columns: tuple[npt.NDArray[T], ...], starts: tuple[float, ...], stops: tuple[float, ...]
) -> npt.NDArray[np.bool_]:
    n_rows = columns[0].shape[0]
    out = np.empty(n_rows, dtype=np.bool_)
    for i in range(n_rows):
        inside = True
        for j in range(len(columns)):
            v = columns[j][i]
            if not (starts[j] <= v <= stops[j]):
                inside = False
                break
        out[i] = inside
    return out


_inside_box_kernel_nogil = nb.njit(cache=True, nogil=True)(tf._inside_box_kernel.py_func) # pyright: ignore [reportPrivateUsage]


def _identity(ndim: int) -> npt.NDArray[np.float64]:
    return np.eye(ndim, ndim + 1, dtype=np.float64)


# name -> (columns, starts, stops) -> mask
KERNELS: dict[str, Callable[[tuple[npt.NDArray[np.float64], ...], tuple[float, ...], tuple[float, ...]], Any]] = {
    "identity_affine": lambda c, s, t: tf._inside_box_kernel(c, _identity(len(c)), s, t), # pyright: ignore [reportPrivateUsage]
    "direct": _inside_box_kernel__no_branch,
    "direct_branchy": _inside_box_kernel__branchy,
    "identity_nogil": lambda c, s, t: _inside_box_kernel_nogil(c, _identity(len(c)), s, t),
}
# for the assembly check
DISPATCHERS = {
    "facade_kernel": tf._inside_box_kernel, # pyright: ignore [reportPrivateUsage]
    "direct": _inside_box_kernel__no_branch,
    "direct_branchy": _inside_box_kernel__branchy,
}

def make_points(n_rows: int, npartitions: int, ndim: int, mixed: bool) -> tuple[Points, AxisAlignedBoundingBox]:
    rng = np.random.default_rng(0)
    axes = [Z, Y, X][-ndim:]
    data: dict[str, Any] = {ax.name: rng.uniform(0, 1000, n_rows) for ax in axes}
    if mixed:
        data["x"] = data["x"].astype(np.int32)
    data["gene"] = rng.integers(0, 100, n_rows)
    df = dd.from_pandas(pd.DataFrame(data), npartitions=npartitions) # pyright: ignore [reportUnknownVariableType, reportUnknownMemberType]
    assert isinstance(df, dd.DataFrame)
    # ~ 40% of the range per axis
    box = AxisAlignedBoundingBox(extents={ax: Extent.from_min_max(300, 700) for ax in axes})
    return Points.parse(df, CoordSystem(axes=tuple(axes)), feature_key=None, instance_key=None), box


def best_of(fn: Callable[[], object]) -> float:
    times: list[float] = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def rotation_affine(cs: CoordSystem, degrees: float) -> AffineEdge:
    th = np.radians(degrees)
    linear = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return AffineEdge(linear=linear, translation=np.array([10.0, -5.0]), input=cs, output=CoordSystem.create_dummy(axes=cs.axes))


def scale_affine(cs: CoordSystem) -> AffineEdge:
    return AffineEdge(
        linear=np.diag([2.0, 0.5]), translation=np.array([10.0, -5.0]), input=cs, output=CoordSystem.create_dummy(axes=cs.axes)
    )


def bench_pandas_vs_njit() -> None:
    """foreign_box_sel (inverse + intrinsic prefilter + transform + second mask) vs the fused njit kernel."""
    print("\n=== foreign_box_sel vs foreign_box_sel_njit (synchronous scheduler) ===")
    with dask.config.set(scheduler="synchronous"):
        for kind in ("rotation_30", "scale_translation"):
            for num_points in (100_000, 1_000_000, 10_000_000):
                for num_partitions in (1, 8, 32):
                    pts, _ = make_points(num_points, num_partitions, 2, False)
                    affine = rotation_affine(pts.intrinsic, 30) if kind == "rotation_30" else scale_affine(pts.intrinsic)
                    box = AxisAlignedBoundingBox(
                        extents={Y: Extent.from_min_max(300, 700), X: Extent.from_min_max(200, 600)}
                    )

                    def default() -> pd.DataFrame:
                        return pts.foreign_box_sel(foreign_box=box, intrinsic_to_foreign=affine)._dataframe.compute() # pyright: ignore[reportUnknownMemberType]

                    def njit() -> pd.DataFrame:
                        return pts.foreign_box_sel_njit(foreign_box=box, intrinsic_to_foreign=affine)._dataframe.compute()

                    pd.testing.assert_frame_equal(default(), njit())
                    t_default, t_njit = best_of(default), best_of(njit)
                    print(
                        f"{kind:17s} n={num_points:>10,} p={num_partitions:>2}  {t_default * 1e3:8.1f}ms vs {t_njit * 1e3:8.1f}ms "
                        f"({t_default / t_njit:4.1f}x)",
                        flush=True,
                    )

    print("\n=== raw affine kernels, 10M rows, 2D, rotation ===")
    rng = np.random.default_rng(0)
    cols = tuple(rng.uniform(0, 1000, 10_000_000) for _ in range(2))
    th = np.radians(30)
    affine = np.array([[np.cos(th), -np.sin(th), 10.0], [np.sin(th), np.cos(th), -5.0]])
    starts, stops = (300.0, 200.0), (700.0, 600.0)

    def numpy_unfused() -> npt.NDArray[np.bool_]:
        # transform everything first, then compare (what `transformed` + `inside_box_mask` amount to)
        foreign = np.stack(cols, axis=1) @ affine[:, :2].T + affine[:, 2]
        return np.all((foreign >= starts) & (foreign <= stops), axis=1)

    ref = numpy_unfused()
    assert np.array_equal(tf._inside_box_kernel(cols, affine, starts, stops), ref)
    print(f"For reference, numpy unfused:     {best_of(numpy_unfused) * 1e3:7.1f}ms")


def check_asm() -> None:
    print("\n=== compiled signatures and vectorization (only meaningful for freshly compiled code, not cache loads) ===")
    for name, kernel in DISPATCHERS.items():
        for sig in kernel.signatures:
            asm = kernel.inspect_asm(sig)
            packed = len(re.findall(r"\bv?cmp\w*p[sd]\b.*[yz]mm", asm))
            scalar = len(re.findall(r"\bv?u?comis[sd]\b", asm))
            print(f"{name:18s} {str(sig)[:90]:90s} packed_cmp(ymm/zmm)={packed} scalar_cmp={scalar}")


def main() -> None:
    print(sys.version.split()[0], "numba", nb.__version__, "numpy", np.__version__, "dask", dask.__version__)
    if "--pandas-vs-njit-only" in sys.argv:
        bench_pandas_vs_njit()
        check_asm()
        return

    # Cold: first call including compile (cache=True may already have it on disk from a previous run).
    pts, box = make_points(1000, 1, 2, False)
    t = time.perf_counter()
    pts.inside_box_mask_njit(intrinsic_box=box).compute()
    print(f"cold first njit call (compile or cache load): {time.perf_counter() - t:.3f}s")

    rows = []
    configs = [
        (num_points, num_partitions, ndim, mixed)
        for num_points in (100_000, 1_000_000, 10_000_000)
        for num_partitions in (1, 8, 32)
        for ndim, mixed in ((2, False), (3, False), (2, True))
    ]
    for scheduler in ("synchronous", "threads"):
        with dask.config.set(scheduler=scheduler):
            for n, p, ndim, mixed in configs:
                pts, box = make_points(n, p, ndim, mixed)

                # warm up both (compiles this signature) and check equality
                m_default = pts.inside_box_mask(intrinsic_box=box).compute()
                m_njit = pts.inside_box_mask_njit(intrinsic_box=box).compute()
                pd.testing.assert_series_equal(m_default, m_njit, check_names=False)

                row = dict(sched=scheduler, rows=n, parts=p, ndim=ndim, mixed=mixed)
                row["mask_default"] = best_of(lambda: pts.inside_box_mask(intrinsic_box=box).compute())
                row["mask_njit"] = best_of(lambda: pts.inside_box_mask_njit(intrinsic_box=box).compute())
                row["box_sel (default)"] = best_of(lambda: pts.box_sel(intrinsic_box=box)._dataframe.compute())
                row["box_sel (njit)"] = best_of(lambda: pts.box_sel_njit(intrinsic_box=box)._dataframe.compute())
                rows.append(row)
                print(
                    f"{scheduler:11s} n={n:>10,} p={p:>2} ndim={ndim} mixed={mixed!s:5s} "
                    f"mask: {row['mask_default'] * 1e3:8.1f}ms vs {row['mask_njit'] * 1e3:8.1f}ms "
                    f"({row['mask_default'] / row['mask_njit']:4.1f}x)  "
                    f"sel: {row['box_sel (default)'] * 1e3:8.1f}ms vs {row['box_sel (njit)'] * 1e3:8.1f}ms "
                    f"({row['box_sel (default)'] / row['box_sel (njit)']:4.1f}x)",
                    flush=True,
                )

    # Raw kernel comparison on plain numpy arrays (no dask/pandas overhead).
    print("\n=== raw kernels, 10M rows, single-threaded ===")
    rng = np.random.default_rng(0)
    for ndim in (2, 3):
        cols = tuple(rng.uniform(0, 1000, 10_000_000) for _ in range(ndim))
        starts = (300.0,) * ndim
        stops = (700.0,) * ndim

        def numpy_ops() -> npt.NDArray[np.bool_]:
            m = np.ones(cols[0].shape[0], dtype=bool)
            for j, c in enumerate(cols):
                m &= (c >= starts[j]) & (c <= stops[j])
            return m

        ref = numpy_ops()
        print(f"ndim={ndim} numpy ops        {best_of(numpy_ops) * 1e3:7.1f}ms")
        for name, kernel in KERNELS.items():
            assert np.array_equal(kernel(cols, starts, stops), ref)
            print(f"ndim={ndim} {name:16s} {best_of(lambda: kernel(cols, starts, stops)) * 1e3:7.1f}ms")

    # Threaded raw kernels: does releasing the GIL matter?
    print("\n=== raw kernels over 32 chunks of 10M rows on a thread pool (8 workers) ===")
    from concurrent.futures import ThreadPoolExecutor

    chunks = [tuple(rng.uniform(0, 1000, 10_000_000 // 32) for _ in range(2)) for _ in range(32)]
    starts, stops = (300.0, 300.0), (700.0, 700.0)
    with ThreadPoolExecutor(8) as ex:
        for name in ("identity_affine", "identity_nogil"):
            kernel = KERNELS[name]
            print(f"{name:16s} {best_of(lambda: list(ex.map(lambda c: kernel(c, starts, stops), chunks))) * 1e3:7.1f}ms")

    bench_pandas_vs_njit()
    check_asm()


if __name__ == "__main__":
    main()
