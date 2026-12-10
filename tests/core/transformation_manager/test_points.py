# pyright: reportPrivateUsage=false

from __future__ import annotations

import math
from pathlib import Path
from collections.abc import Sequence
from typing import Literal

import dask.config
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest

from spatialdata._core.transformation_manager.transformations_facade import (
    AxisAlignedBoundingBox,
    Extent,
    Points,
    SpatialDataCore,
)
from spatialdata.models.types import ElementKey
from spatialdata.transformations._graph import (
    AffineEdge,
    Axis,
    CoordSystem,
    TranslationEdge,
)
from spatialdata.transformations._graph.graph import UserCreated

Y = Axis.from_spatialdata_axis_name("y")
X = Axis.from_spatialdata_axis_name("x")
Z = Axis.from_spatialdata_axis_name("z")
CS_YX = CoordSystem(axes=(Y, X))
CS_XY = CoordSystem(axes=(X, Y))

NPARTITIONS = pytest.mark.parametrize("npartitions", [1, 3])


def _example_df() -> pd.DataFrame:
    """
    12 points scattered over [0, 9] x [0, 9]. `id` is the row's position, so `df.iloc[ids]` gives the expected rows.
    The index is deliberately not 0..n-1, so that tests also check that it is preserved.
    """
    df = pd.DataFrame(
        {
            "y":    [0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.5, 5.0, 6.0, 8.0, 9.0],
            "x":    [0.0, 9.0, 4.0, 2.0, 5.0, 4.0, 7.5, 1.0, 5.0, 8.0, 3.0, 9.0],
            "id":   [0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11],
            "gene": ["a", "b", "c", "d", "a", "b", "c", "d", "a", "b", "c", "d"],
            "cell": [0,   0,   0,   1,   1,   1,   2,   2,   2,   3,   3,   3],
        },
        index=pd.Index([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110], name="point_index"),
    )  # fmt: skip
    # round-trip through dask so that dtypes (e.g. dask's string conversion) match what the tests compute
    return _compute(_dd_from_pandas(df, npartitions=1))


def _dd_from_pandas(df: pd.DataFrame, *, npartitions: int) -> dd.DataFrame:
    data = dd.from_pandas(df, npartitions=npartitions)  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    assert isinstance(data, dd.DataFrame)
    return data


def _compute(data: dd.DataFrame) -> pd.DataFrame:
    computed = data.compute()  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    assert isinstance(computed, pd.DataFrame)
    return computed


def _ids(points: Points) -> list[int]:
    return _compute(points._dataframe)["id"].to_list()


def _rotation_linear(degrees: float) -> np.ndarray:
    theta = math.radians(degrees)
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


# ---------------------------------------------------------------------------------------------------------------- parse


def test_parse_rejects_missing_axis_column() -> None:
    df = _example_df().drop(columns=["x"])
    with pytest.raises(ValueError, match="Axis x"):
        _ = Points.parse(_dd_from_pandas(df, npartitions=1), CS_YX, feature_key="gene", instance_key="cell")


def test_parse_rejects_non_numeric_axis_column() -> None:
    df = _example_df().assign(x="not a number")
    with pytest.raises(ValueError, match="`x`"):
        _ = Points.parse(_dd_from_pandas(df, npartitions=1), CS_YX, feature_key="gene", instance_key="cell")


@pytest.mark.parametrize("key_kind", ["feature_key", "instance_key"])
def test_parse_rejects_unknown_keys(key_kind: Literal["feature_key", "instance_key"]) -> None:
    data = _dd_from_pandas(_example_df(), npartitions=1)
    with pytest.raises(ValueError, match="not a name of any column"):
        match key_kind:
            case "feature_key":
                _ = Points.parse(data, CS_YX, feature_key="nope", instance_key=None)
            case "instance_key":
                _ = Points.parse(data, CS_YX, feature_key=None, instance_key="nope")


# ------------------------------------------------------------------------------------- inside_box_mask / masked / box_sel

type BoxSelImpl = Literal["default", "njit"]
BOX_SEL_IMPLEMENTATIONS = pytest.mark.parametrize("impl", ["default", "njit"])


def _inside_box_mask(points: Points, impl: BoxSelImpl, *, intrinsic_box: AxisAlignedBoundingBox) -> dd.Series:
    match impl:
        case "default":
            return points.inside_box_mask(intrinsic_box=intrinsic_box)
        case "njit":
            return points.inside_box_mask_njit(intrinsic_box=intrinsic_box)


def _box_sel(points: Points, impl: BoxSelImpl, *, intrinsic_box: AxisAlignedBoundingBox) -> Points:
    match impl:
        case "default":
            return points.box_sel(intrinsic_box=intrinsic_box)
        case "njit":
            return points.box_sel_njit(intrinsic_box=intrinsic_box)


def _foreign_box_sel(
    points: Points, impl: BoxSelImpl, *, foreign_box: AxisAlignedBoundingBox, intrinsic_to_foreign: AffineEdge
) -> Points:
    match impl:
        case "default":
            return points.foreign_box_sel(foreign_box=foreign_box, intrinsic_to_foreign=intrinsic_to_foreign)
        case "njit":
            return points.foreign_box_sel_njit(foreign_box=foreign_box, intrinsic_to_foreign=intrinsic_to_foreign)


@NPARTITIONS
@BOX_SEL_IMPLEMENTATIONS
def test_inside_box_mask(npartitions: int, impl: BoxSelImpl) -> None:
    df = _example_df()
    points = Points.parse(_dd_from_pandas(df, npartitions=npartitions), CS_YX, feature_key="gene", instance_key="cell")

    box = AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(2, 5), X: Extent.from_min_max(2, 5)})
    mask = _inside_box_mask(points, impl, intrinsic_box=box).compute()  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    assert isinstance(mask, pd.Series)

    assert mask.dtype == np.bool_
    #                     ids:  0      1      2      3     4     5     6      7      8     9      10     11
    assert mask.to_list() == [False, False, False, True, True, True, False, False, True, False, False, False]
    pd.testing.assert_index_equal(mask.index, df.index)


@NPARTITIONS
@BOX_SEL_IMPLEMENTATIONS
def test_box_sel_keeps_expected_rows_and_metadata(npartitions: int, impl: BoxSelImpl) -> None:
    df = _example_df()
    points = Points.parse(_dd_from_pandas(df, npartitions=npartitions), CS_YX, feature_key="gene", instance_key="cell")

    selected = _box_sel(points, impl,
        intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(2, 5), X: Extent.from_min_max(2, 5)})
    )

    assert selected.intrinsic == points.intrinsic
    assert selected.feature_key == "gene"
    assert selected.instance_key == "cell"
    pd.testing.assert_frame_equal(_compute(selected._dataframe), df.iloc[[3, 4, 5, 8]])


@NPARTITIONS
@BOX_SEL_IMPLEMENTATIONS
def test_box_sel_bounds_are_inclusive(npartitions: int, impl: BoxSelImpl) -> None:
    points = Points.parse(
        _dd_from_pandas(_example_df(), npartitions=npartitions), CS_YX, feature_key="gene", instance_key="cell"
    )

    # point 3 (2, 2) is on the box's corner, point 5 (3, 4) is on its opposite corner; point 4 (2, 5) is just outside
    assert _ids(
        _box_sel(points, impl,
            intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(2, 3), X: Extent.from_min_max(2, 4)})
        )
    ) == [3, 5]


@BOX_SEL_IMPLEMENTATIONS
def test_box_sel_axis_order_does_not_matter(impl: BoxSelImpl) -> None:
    points = Points.parse(_dd_from_pandas(_example_df(), npartitions=2), CS_YX, feature_key="gene", instance_key="cell")

    box_yx = AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1, 3), X: Extent.from_min_max(6, 8)})
    box_xy = AxisAlignedBoundingBox(extents={X: Extent.from_min_max(6, 8), Y: Extent.from_min_max(1, 3)})

    assert _ids(_box_sel(points, impl, intrinsic_box=box_yx)) == [6]
    assert _ids(_box_sel(points, impl, intrinsic_box=box_xy)) == [6]


@BOX_SEL_IMPLEMENTATIONS
def test_box_sel_with_coord_system_axis_order_different_from_columns(impl: BoxSelImpl) -> None:
    # columns are stored as y, x
    points = Points.parse(_dd_from_pandas(_example_df(), npartitions=2), CS_XY, feature_key="gene", instance_key="cell")

    assert _ids(
        _box_sel(points, impl,
            intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(0, 1), X: Extent.from_min_max(8, 9)})
        )
    ) == [1]


@NPARTITIONS
@BOX_SEL_IMPLEMENTATIONS
def test_box_sel_partially_outside_is_clipped(npartitions: int, impl: BoxSelImpl) -> None:
    points = Points.parse(
        _dd_from_pandas(_example_df(), npartitions=npartitions), CS_YX, feature_key="gene", instance_key="cell"
    )

    assert _ids(
        _box_sel(points, impl,
            intrinsic_box=AxisAlignedBoundingBox(
                extents={Y: Extent.from_min_max(-50, 1), X: Extent.from_min_max(3.5, 50)}
            )
        )
    ) == [1, 2]


@NPARTITIONS
@BOX_SEL_IMPLEMENTATIONS
def test_box_sel_fully_outside_is_empty(npartitions: int, impl: BoxSelImpl) -> None:
    df = _example_df()
    points = Points.parse(_dd_from_pandas(df, npartitions=npartitions), CS_YX, feature_key="gene", instance_key="cell")

    selected = _compute(
        _box_sel(points, impl,
            intrinsic_box=AxisAlignedBoundingBox(
                extents={Y: Extent.from_min_max(100, 110), X: Extent.from_min_max(100, 110)}
            )
        )._dataframe
    )

    assert len(selected) == 0
    assert list(selected.columns) == list(df.columns)


@BOX_SEL_IMPLEMENTATIONS
def test_box_sel_with_wrong_axes_fails(impl: BoxSelImpl) -> None:
    points = Points.parse(_dd_from_pandas(_example_df(), npartitions=1), CS_YX, feature_key="gene", instance_key="cell")
    box_zx = AxisAlignedBoundingBox(extents={Z: Extent.from_min_max(0, 1), X: Extent.from_min_max(0, 1)})

    with pytest.raises(AssertionError):
        _ = _box_sel(points, impl, intrinsic_box=box_zx)


@BOX_SEL_IMPLEMENTATIONS
def test_box_sel_does_not_modify_original(impl: BoxSelImpl) -> None:
    df = _example_df()
    points = Points.parse(_dd_from_pandas(df, npartitions=3), CS_YX, feature_key="gene", instance_key="cell")

    _ = _compute(
        _box_sel(points, impl,
            intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(2, 5), X: Extent.from_min_max(2, 5)})
        )._dataframe
    )

    pd.testing.assert_frame_equal(_compute(points._dataframe), df)


@BOX_SEL_IMPLEMENTATIONS
@NPARTITIONS
def test_box_sel_with_mixed_axis_dtypes_and_nan(npartitions: int, impl: BoxSelImpl) -> None:
    df = pd.DataFrame(
        {
            "y":  [0.0, 1.0,    2.0, 3.0, 4.0],
            "x":  [0,   1,      2,   3,   4],
            "id": [0,   1,      2,   3,   4],
        }
    ).astype({"x": np.int32})  # fmt: skip
    df.loc[2, "y"] = np.nan
    points = Points.parse(_dd_from_pandas(df, npartitions=npartitions), CS_YX, feature_key=None, instance_key=None)

    selected = _box_sel(
        points,
        impl,
        intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1, 3), X: Extent.from_min_max(1, 3)}),
    )

    assert _ids(selected) == [1, 3]


# --------------------------------------------------------------------------------------------------------- transformed


@pytest.mark.parametrize(
    ("linear", "translation"),
    [
        (np.eye(2), np.array([10.0, -20.0])),
        (np.diag([2.0, 0.5]), np.zeros(2)),
        (np.array([[0.0, -1.0], [1.0, 0.0]]), np.array([1.0, 2.0])),
        (np.array([[1.0, 0.3], [0.0, 1.0]]), np.array([0.0, 5.0])),
    ],
    ids=["translation", "scale", "rotation", "shear"],
)
@NPARTITIONS
def test_transformed_applies_affine(linear: np.ndarray, translation: np.ndarray, npartitions: int) -> None:
    df = _example_df()
    points = Points.parse(_dd_from_pandas(df, npartitions=npartitions), CS_YX, feature_key="gene", instance_key="cell")
    cs_out = CoordSystem.create_dummy(axes=(Y, X))
    affine = AffineEdge(linear=linear, translation=translation, input=CS_YX, output=cs_out)

    transformed = points.transformed(intrinsic_to_foreign=affine)
    result = _compute(transformed._dataframe)

    assert transformed.intrinsic == cs_out
    assert transformed.feature_key == "gene"
    assert transformed.instance_key == "cell"
    expected_coords = df[["y", "x"]].to_numpy() @ linear.T + translation
    np.testing.assert_allclose(result[["y", "x"]].to_numpy(), expected_coords)
    # non-axis columns and the index are untouched
    pd.testing.assert_frame_equal(result[["id", "gene", "cell"]], df[["id", "gene", "cell"]])


def test_transformed_with_coord_system_axis_order_different_from_columns() -> None:
    df = _example_df()  # columns are stored as y, x
    points = Points.parse(_dd_from_pandas(df, npartitions=2), CS_XY, feature_key="gene", instance_key="cell")
    # x' = 2x, y' = y + 100, expressed in (x, y) order
    affine = AffineEdge(linear=np.diag([2.0, 1.0]), translation=np.array([0.0, 100.0]), input=CS_XY, output=CS_XY)

    result = _compute(points.transformed(intrinsic_to_foreign=affine)._dataframe)

    np.testing.assert_allclose(result["x"].to_numpy(), 2 * df["x"].to_numpy())
    np.testing.assert_allclose(result["y"].to_numpy(), df["y"].to_numpy() + 100)


def test_transformed_with_duplicate_index_across_partitions() -> None:
    """Partitions whose index each restarts at 0 (e.g. read from several parquet files) must not get misaligned."""
    df = _example_df().reset_index(drop=True)
    halves = [df.iloc[:6], df.iloc[6:].reset_index(drop=True)]
    data = dd.concat([_dd_from_pandas(half, npartitions=2) for half in halves])  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    assert isinstance(data, dd.DataFrame)
    points = Points.parse(data, CS_YX, feature_key="gene", instance_key="cell")
    linear, translation = _rotation_linear(30), np.array([3.0, 4.0])
    affine = AffineEdge(linear=linear, translation=translation, input=CS_YX, output=CS_YX)

    result = _compute(points.transformed(intrinsic_to_foreign=affine)._dataframe)

    np.testing.assert_allclose(result[["y", "x"]].to_numpy(), df[["y", "x"]].to_numpy() @ linear.T + translation)
    assert result["id"].to_list() == df["id"].to_list()


def test_transformed_with_mismatched_input_fails() -> None:
    points = Points.parse(_dd_from_pandas(_example_df(), npartitions=1), CS_YX, feature_key="gene", instance_key="cell")
    affine = AffineEdge(linear=np.eye(2), input=CS_XY, output=CS_XY)

    with pytest.raises(AssertionError):
        _ = points.transformed(intrinsic_to_foreign=affine)


# ----------------------------------------------------------------------------------------------------- foreign_box_sel


@NPARTITIONS
@BOX_SEL_IMPLEMENTATIONS
def test_foreign_box_sel_axis_aligned_matches_box_sel(npartitions: int, impl: BoxSelImpl) -> None:
    df = _example_df()
    points = Points.parse(_dd_from_pandas(df, npartitions=npartitions), CS_YX, feature_key="gene", instance_key="cell")
    affine = AffineEdge(
        linear=np.diag([2.0, 0.5]),
        translation=np.array([10.0, 20.0]),
        input=CS_YX,
        output=CoordSystem.create_dummy(axes=(Y, X)),
    )

    # y: ([14, 20] - 10) / 2 -> [2, 5];  x: ([21, 22.5] - 20) / 0.5 -> [2, 5]
    selected = _foreign_box_sel(points, impl,
        foreign_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(14, 20), X: Extent.from_min_max(21, 22.5)}),
        intrinsic_to_foreign=affine,
    )

    # coordinates are still the intrinsic ones
    assert selected.intrinsic == CS_YX
    pd.testing.assert_frame_equal(_compute(selected._dataframe), df.iloc[[3, 4, 5, 8]])


@pytest.mark.parametrize(
    ("affine", "foreign_box", "expected_ids"),
    [
        (
            AffineEdge(
                linear=_rotation_linear(30),
                translation=np.array([3.0, -2.0]),
                input=CS_YX,
                output=CoordSystem.create_dummy(axes=(Y, X)),
            ),
            AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1.5, 6.5), X: Extent.from_min_max(1.5, 7)}),
            [2, 4, 5, 6, 8],
        ),
        (
            AffineEdge(
                linear=_rotation_linear(90) @ np.diag([1.0, 2.0]),
                translation=np.array([3.0, -2.0]),
                input=CS_YX,
                output=CoordSystem.create_dummy(axes=(Y, X)),
            ),
            AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(-9.25, -4.25), X: Extent.from_min_max(0.25, 5.75)}),
            [5, 8],
        ),
        (
            AffineEdge(
                linear=np.array([[1.0, 0.7], [0.0, 1.0]]),
                translation=np.array([3.0, -2.0]),
                input=CS_YX,
                output=CoordSystem.create_dummy(axes=(Y, X)),
            ),
            AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(7.75, 12.75), X: Extent.from_min_max(0.25, 5.75)}),
            [4, 5, 6, 8],
        ),
        (
            AffineEdge(
                linear=np.array([[-1.0, 0.0], [0.4, 1.0]]),
                translation=np.array([3.0, -2.0]),
                input=CS_YX,
                output=CoordSystem.create_dummy(axes=(Y, X)),
            ),
            AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(-4.5, 0.5), X: Extent.from_min_max(2, 7.5)}),
            [5, 6, 8],
        ),
    ],
    ids=["rotation_30", "rotation_90_scaled", "shear", "reflection_shear"],
)
@NPARTITIONS
@BOX_SEL_IMPLEMENTATIONS
def test_foreign_box_sel_non_axis_aligned(
    affine: AffineEdge,
    foreign_box: AxisAlignedBoundingBox,
    expected_ids: list[int],
    npartitions: int,
    impl: BoxSelImpl,
) -> None:
    df = _example_df()
    points = Points.parse(_dd_from_pandas(df, npartitions=npartitions), CS_YX, feature_key="gene", instance_key="cell")

    selected = _foreign_box_sel(points, impl, foreign_box=foreign_box, intrinsic_to_foreign=affine)

    # cross-check the hardcoded expectation against a brute-force selection in the foreign coordinate system
    foreign_coords = df[["y", "x"]].to_numpy() @ affine.linear_np().T + affine.translation_np()
    (y_lo, x_lo), (y_hi, x_hi) = foreign_box.to_start_stop([Y, X])
    in_box = np.all((foreign_coords >= [y_lo, x_lo]) & (foreign_coords <= [y_hi, x_hi]), axis=1)
    assert np.flatnonzero(in_box).tolist() == expected_ids

    assert selected.intrinsic == CS_YX
    pd.testing.assert_frame_equal(_compute(selected._dataframe), df.iloc[expected_ids])


@BOX_SEL_IMPLEMENTATIONS
def test_foreign_box_sel_rotation_excludes_points_inside_intrinsic_bounding_box(impl: BoxSelImpl) -> None:
    """The intrinsic AABB of a rotated box contains extra points; they must be removed by the second filter."""
    points = Points.parse(_dd_from_pandas(_example_df(), npartitions=3), CS_YX, feature_key="gene", instance_key="cell")
    affine = AffineEdge(linear=_rotation_linear(45), input=CS_YX, output=CoordSystem.create_dummy(axes=(Y, X)))
    foreign_box = AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(-1.5, 1.5), X: Extent.from_min_max(3, 8)})
    inverse = affine.inverse()
    assert inverse is not None

    assert _ids(points.box_sel(intrinsic_box=foreign_box.transformed(inverse))) == [3, 4, 5, 8]
    assert _ids(_foreign_box_sel(points, impl, foreign_box=foreign_box, intrinsic_to_foreign=affine)) == [5, 8]


@NPARTITIONS
@BOX_SEL_IMPLEMENTATIONS
def test_foreign_box_sel_after_filtering(npartitions: int, impl: BoxSelImpl) -> None:
    """Chained selections leave gaps in the index; the second (rotated) selection must still be row-aligned."""
    df = _example_df()
    points = Points.parse(_dd_from_pandas(df, npartitions=npartitions), CS_YX, feature_key="gene", instance_key="cell")
    points = points.box_sel(
        intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1, 9), X: Extent.from_min_max(0, 8)})
    )
    assert _ids(points) == [2, 3, 4, 5, 6, 7, 8, 9, 10]
    affine = AffineEdge(linear=_rotation_linear(30), input=CS_YX, output=CoordSystem.create_dummy(axes=(Y, X)))

    selected = _foreign_box_sel(points, impl,
        foreign_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(-1, 4), X: Extent.from_min_max(2, 7)}),
        intrinsic_to_foreign=affine,
    )

    pd.testing.assert_frame_equal(_compute(selected._dataframe), df.iloc[[3, 4, 5, 7, 8]])


@BOX_SEL_IMPLEMENTATIONS
def test_foreign_box_sel_box_axis_order_does_not_matter(impl: BoxSelImpl) -> None:
    points = Points.parse(_dd_from_pandas(_example_df(), npartitions=2), CS_YX, feature_key="gene", instance_key="cell")
    box_yx = AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1.5, 6.5), X: Extent.from_min_max(1.5, 7)})
    box_xy = AxisAlignedBoundingBox(extents={X: Extent.from_min_max(1.5, 7), Y: Extent.from_min_max(1.5, 6.5)})

    for box in (box_yx, box_xy):
        selected = _foreign_box_sel(points, impl, foreign_box=box, intrinsic_to_foreign=_ROTATED_AFFINE)
        assert _ids(selected) == _ROTATED_EXPECTED_IDS


@BOX_SEL_IMPLEMENTATIONS
def test_foreign_box_sel_with_output_axes_in_different_order(impl: BoxSelImpl) -> None:
    """The same transform as `_ROTATED_AFFINE`, but with its output axes (and matrix rows) listed as x, y."""
    points = Points.parse(_dd_from_pandas(_example_df(), npartitions=2), CS_YX, feature_key="gene", instance_key="cell")
    affine_xy = AffineEdge(
        linear=_ROTATED_AFFINE.linear_np()[::-1],
        translation=_ROTATED_AFFINE.translation_np()[::-1],
        input=CS_YX,
        output=CoordSystem.create_dummy(axes=(X, Y)),
    )
    # Not square, so that mixing up the y and x bounds selects different points ([3, 4, 5, 7]).
    foreign_box = AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(0, 4), X: Extent.from_min_max(2, 9)})

    for affine in (_ROTATED_AFFINE, affine_xy):
        selected = _foreign_box_sel(points, impl, foreign_box=foreign_box, intrinsic_to_foreign=affine)
        assert _ids(selected) == [4, 5, 6]


def test_foreign_box_sel_non_invertible_fails() -> None:
    points = Points.parse(_dd_from_pandas(_example_df(), npartitions=1), CS_YX, feature_key="gene", instance_key="cell")
    affine = AffineEdge(linear=np.array([[1.0, 1.0], [1.0, 1.0]]), input=CS_YX, output=CS_YX)

    with pytest.raises(ValueError, match="not invertible"), pytest.warns(RuntimeWarning, match="condition number"):
        _ = points.foreign_box_sel(
            foreign_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(0, 1), X: Extent.from_min_max(0, 1)}),
            intrinsic_to_foreign=affine,
        )


def test_foreign_box_sel_njit_works_for_non_invertible() -> None:
    """The njit version never inverts the transform, so a non-invertible one is fine."""
    df = _example_df()
    points = Points.parse(_dd_from_pandas(df, npartitions=2), CS_YX, feature_key="gene", instance_key="cell")
    # both output axes are y + x
    affine = AffineEdge(linear=np.array([[1.0, 1.0], [1.0, 1.0]]), input=CS_YX, output=CS_YX)

    selected = points.foreign_box_sel_njit(
        foreign_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(5, 9), X: Extent.from_min_max(5, 9)}),
        intrinsic_to_foreign=affine,
    )

    expected = np.flatnonzero(((df["y"] + df["x"]) >= 5) & ((df["y"] + df["x"]) <= 9)).tolist()
    assert expected == [1, 2, 4, 5, 7]
    assert _ids(selected) == expected


# ------------------------------------------------------------------------------------------------ bounding_box_query


@pytest.mark.parametrize("edge_direction", ["intrinsic_to_target", "target_to_intrinsic"])
def test_bounding_box_query_crops_points(
    edge_direction: Literal["intrinsic_to_target", "target_to_intrinsic"],
) -> None:
    df = _example_df()
    points = Points.parse(_dd_from_pandas(df, npartitions=2), CS_YX, feature_key="gene", instance_key="cell")
    key = ElementKey.plain("points")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, points)
    global_cs = sdata.add_cs(CS_YX, UserCreated("global"))
    match edge_direction:
        case "intrinsic_to_target":
            sdata.add_transformation(
                source=intrinsic,
                target=global_cs,
                transf=TranslationEdge(translation=np.array([100, 200], dtype=float), input=CS_YX, output=CS_YX),
                name=None,
            )
        case "target_to_intrinsic":
            sdata.add_transformation(
                source=global_cs,
                target=intrinsic,
                transf=TranslationEdge(translation=np.array([-100, -200], dtype=float), input=CS_YX, output=CS_YX),
                name=None,
            )

    # intrinsic box: y in [1.5, 4], x in [2.5, 5.5]
    queried = sdata.bounding_box_query(
        global_cs,
        AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(101.5, 104), X: Extent.from_min_max(202.5, 205.5)}),
    )

    pd.testing.assert_frame_equal(_compute(queried._points[key]._dataframe), df.iloc[[4, 5]])


# ------------------------------------------------------------------------------------------- dask partitioning edge cases
#
# The reference implementation (`spatialdata._core.operations.transform`, the DaskDataFrame overload) carries several
# workarounds for dask quirks. The tests below make sure that `Points` handles the same situations:
#   * indices that restart at 0 in every partition (multi-file parquet), which make index alignment fail with
#     "cannot reindex on an axis with duplicate labels";
#   * non-monotonic indices, which would get scrambled by anything that sorts by index (e.g. `dd.from_pandas`);
#   * dask's "tune" optimization collapsing small parquet partitions at compute time, which makes the partition
#     structure of the data and of a mask derived from it disagree (length mismatches / misaligned rows).

IndexKind = Literal["restarting", "restarting_non_contiguous", "non_monotonic"]
INDEX_KINDS: list[IndexKind] = ["restarting", "restarting_non_contiguous", "non_monotonic"]

# a 30 degree rotation and a box that, in the intrinsic coordinate system, does not line up with the axes. This forces
# `foreign_box_sel` to go through `transformed` and to apply a mask computed on a different dask expression.
_ROTATED_AFFINE = AffineEdge(
    linear=_rotation_linear(30),
    translation=np.array([3.0, -2.0]),
    input=CS_YX,
    output=CoordSystem.create_dummy(axes=(Y, X)),
)
_ROTATED_FOREIGN_BOX = AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1.5, 6.5), X: Extent.from_min_max(1.5, 7)})
_ROTATED_EXPECTED_IDS = [2, 4, 5, 6, 8]


def _split_with_index(df: pd.DataFrame, *, nparts: int, index_kind: IndexKind) -> list[pd.DataFrame]:
    """Split `df` into `nparts` row-ordered chunks and give them an index of the requested kind."""
    chunks = [df.iloc[rows] for rows in np.array_split(np.arange(len(df)), nparts)]
    out: list[pd.DataFrame] = []
    for chunk_idx, chunk in enumerate(chunks):
        match index_kind:
            case "restarting":
                labels = list(range(len(chunk)))
            case "restarting_non_contiguous":
                labels = list(range(len(chunk)))[:-1] + [100]
            case "non_monotonic":
                # unique across the whole frame, but descending inside and across chunks
                labels = [1000 - 10 * (chunk_idx * 100 + i) for i in range(len(chunk))]
        out.append(chunk.set_axis(pd.Index(labels, name=df.index.name), axis=0))
    return out


def _ddf_from_parts(parts: list[pd.DataFrame]) -> dd.DataFrame:
    """One dask partition per part, keeping the given index and row order (unlike `dd.from_pandas`, which sorts)."""
    data = dd.from_map(lambda part: part, parts)  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType, reportUnknownLambdaType]
    assert isinstance(data, dd.DataFrame)
    return data


def _expected_rows(parts: list[pd.DataFrame], ids: Sequence[int]) -> pd.DataFrame:
    full = pd.concat(parts)
    return full[full["id"].isin(ids)]


def _write_parquet_files(parts: list[pd.DataFrame], directory: Path) -> dd.DataFrame:
    """Write one parquet file per part and read them back, like e.g. Xenium transcripts are read."""
    directory.mkdir()
    for idx, part in enumerate(parts):
        part.to_parquet(directory / f"part_{idx:03}.parquet")
    data = dd.read_parquet(directory)  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    assert isinstance(data, dd.DataFrame)
    return data


@pytest.mark.parametrize("index_kind", INDEX_KINDS)
def test_box_sel_with_unusual_index(index_kind: IndexKind) -> None:
    parts = _split_with_index(_example_df(), nparts=3, index_kind=index_kind)
    points = Points.parse(_ddf_from_parts(parts), CS_YX, feature_key="gene", instance_key="cell")

    selected = points.box_sel(
        intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(2, 5), X: Extent.from_min_max(2, 5)})
    )

    pd.testing.assert_frame_equal(_compute(selected._dataframe), _expected_rows(parts, [3, 4, 5, 8]))


@pytest.mark.parametrize("index_kind", INDEX_KINDS)
def test_transformed_with_unusual_index(index_kind: IndexKind) -> None:
    parts = _split_with_index(_example_df(), nparts=3, index_kind=index_kind)
    full = pd.concat(parts)
    points = Points.parse(_ddf_from_parts(parts), CS_YX, feature_key="gene", instance_key="cell")
    result = _compute(points.transformed(intrinsic_to_foreign=_ROTATED_AFFINE)._dataframe)

    np.testing.assert_allclose(
        result[["y", "x"]].to_numpy(),
        full[["y", "x"]].to_numpy() @ _ROTATED_AFFINE.linear_np().T + _ROTATED_AFFINE.translation_np(),
    )
    pd.testing.assert_frame_equal(result[["id", "gene", "cell"]], full[["id", "gene", "cell"]])


@pytest.mark.parametrize("index_kind", INDEX_KINDS)
@BOX_SEL_IMPLEMENTATIONS
def test_foreign_box_sel_with_unusual_index(index_kind: IndexKind, impl: BoxSelImpl) -> None:
    """The mask is computed on the transformed points and applied to the untransformed ones: rows must line up."""
    parts = _split_with_index(_example_df(), nparts=3, index_kind=index_kind)
    points = Points.parse(_ddf_from_parts(parts), CS_YX, feature_key="gene", instance_key="cell")

    selected = _foreign_box_sel(points, impl, foreign_box=_ROTATED_FOREIGN_BOX, intrinsic_to_foreign=_ROTATED_AFFINE)

    pd.testing.assert_frame_equal(_compute(selected._dataframe), _expected_rows(parts, _ROTATED_EXPECTED_IDS))


@pytest.mark.parametrize("index_kind", INDEX_KINDS)
@BOX_SEL_IMPLEMENTATIONS
def test_foreign_box_sel_with_empty_partitions(index_kind: IndexKind, impl: BoxSelImpl) -> None:
    """A first selection that empties whole partitions must not cause length mismatches in a second one."""
    parts = _split_with_index(_example_df(), nparts=4, index_kind=index_kind)
    # ids 0..2 and 9..11 are in the first and last partitions; this box drops all of them (and nothing else)
    points = Points.parse(_ddf_from_parts(parts), CS_YX, feature_key="gene", instance_key="cell").box_sel(
        intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(2, 5), X: Extent.from_min_max(0, 9)})
    )
    assert _ids(points) == [3, 4, 5, 6, 7, 8]

    selected = _foreign_box_sel(points, impl, foreign_box=_ROTATED_FOREIGN_BOX, intrinsic_to_foreign=_ROTATED_AFFINE)

    pd.testing.assert_frame_equal(_compute(selected._dataframe), _expected_rows(parts, [4, 5, 6, 8]))


@pytest.mark.parametrize("tune", [True, False])
@pytest.mark.parametrize("index_kind", INDEX_KINDS)
@BOX_SEL_IMPLEMENTATIONS
def test_foreign_box_sel_on_multi_file_parquet(tmp_path: Path, index_kind: IndexKind, tune: bool, impl: BoxSelImpl) -> None:
    """
    Many tiny parquet files are what dask's "tune" optimization likes to collapse into fewer partitions at compute
    time. This must not misalign the mask with the data, whether or not the optimization is active.
    """
    parts = _split_with_index(_example_df(), nparts=6, index_kind=index_kind)
    data = _write_parquet_files(parts, tmp_path / "points")
    npartitions = data.npartitions  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    assert npartitions == 6
    points = Points.parse(data, CS_YX, feature_key="gene", instance_key="cell")

    with dask.config.set({"optimization.tune.active": tune}):
        selected = _foreign_box_sel(points, impl, foreign_box=_ROTATED_FOREIGN_BOX, intrinsic_to_foreign=_ROTATED_AFFINE)
        result = _compute(selected._dataframe)

    expected = _expected_rows(parts, _ROTATED_EXPECTED_IDS)
    # parquet round-trips may change string dtypes; values, order and index are what matters here
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)
