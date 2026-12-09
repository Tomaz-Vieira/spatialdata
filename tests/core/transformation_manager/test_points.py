# pyright: reportPrivateUsage=false

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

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
    return _compute_df(_to_dask(df, npartitions=1))


def _to_dask(df: pd.DataFrame, *, npartitions: int) -> dd.DataFrame:
    data = dd.from_pandas(df, npartitions=npartitions)  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    assert isinstance(data, dd.DataFrame)
    return data


def _compute_df(data: dd.DataFrame) -> pd.DataFrame:
    computed = data.compute()  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    assert isinstance(computed, pd.DataFrame)
    return computed


def _make_points(df: pd.DataFrame, *, npartitions: int, cs: CoordSystem = CS_YX) -> Points:
    return Points.parse(_to_dask(df, npartitions=npartitions), cs, feature_key="gene", instance_key="cell")


def _ids(points: Points) -> list[int]:
    return _compute_df(points._dataframe)["id"].to_list()


def _rows(df: pd.DataFrame, ids: Sequence[int]) -> pd.DataFrame:
    return df.iloc[list(ids)]


def _rotation_linear(degrees: float) -> np.ndarray:
    theta = math.radians(degrees)
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


# ---------------------------------------------------------------------------------------------------------------- parse


def test_parse_rejects_missing_axis_column() -> None:
    df = _example_df().drop(columns=["x"])
    with pytest.raises(ValueError, match="Axis x"):
        _ = _make_points(df, npartitions=1)


def test_parse_rejects_non_numeric_axis_column() -> None:
    df = _example_df().assign(x="not a number")
    with pytest.raises(ValueError, match="`x`"):
        _ = _make_points(df, npartitions=1)


@pytest.mark.parametrize("key_kind", ["feature_key", "instance_key"])
def test_parse_rejects_unknown_keys(key_kind: Literal["feature_key", "instance_key"]) -> None:
    data = _to_dask(_example_df(), npartitions=1)
    with pytest.raises(ValueError, match="not a name of any column"):
        match key_kind:
            case "feature_key":
                _ = Points.parse(data, CS_YX, feature_key="nope", instance_key=None)
            case "instance_key":
                _ = Points.parse(data, CS_YX, feature_key=None, instance_key="nope")


# ------------------------------------------------------------------------------------- inside_box_mask / masked / box_sel


@NPARTITIONS
def test_inside_box_mask(npartitions: int) -> None:
    df = _example_df()
    points = _make_points(df, npartitions=npartitions)

    box = AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(2, 5), X: Extent.from_min_max(2, 5)})
    mask = points.inside_box_mask(intrinsic_box=box).compute()  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    assert isinstance(mask, pd.Series)

    assert mask.dtype == np.bool_
    #                     ids:  0      1      2      3     4     5     6      7      8     9      10     11
    assert mask.to_list() == [False, False, False, True, True, True, False, False, True, False, False, False]
    pd.testing.assert_index_equal(mask.index, df.index)


@NPARTITIONS
def test_box_sel_keeps_expected_rows_and_metadata(npartitions: int) -> None:
    df = _example_df()
    points = _make_points(df, npartitions=npartitions)

    selected = points.box_sel(
        intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(2, 5), X: Extent.from_min_max(2, 5)})
    )

    assert selected.intrinsic == points.intrinsic
    assert selected.feature_key == "gene"
    assert selected.instance_key == "cell"
    pd.testing.assert_frame_equal(_compute_df(selected._dataframe), _rows(df, [3, 4, 5, 8]))


@NPARTITIONS
def test_box_sel_bounds_are_inclusive(npartitions: int) -> None:
    points = _make_points(_example_df(), npartitions=npartitions)

    # point 3 (2, 2) is on the box's corner, point 5 (3, 4) is on its opposite corner; point 4 (2, 5) is just outside
    assert _ids(
        points.box_sel(
            intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(2, 3), X: Extent.from_min_max(2, 4)})
        )
    ) == [3, 5]


def test_box_sel_axis_order_does_not_matter() -> None:
    points = _make_points(_example_df(), npartitions=2)

    box_yx = AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1, 3), X: Extent.from_min_max(6, 8)})
    box_xy = AxisAlignedBoundingBox(extents={X: Extent.from_min_max(6, 8), Y: Extent.from_min_max(1, 3)})

    assert _ids(points.box_sel(intrinsic_box=box_yx)) == [6]
    assert _ids(points.box_sel(intrinsic_box=box_xy)) == [6]


def test_box_sel_with_coord_system_axis_order_different_from_columns() -> None:
    points = _make_points(_example_df(), npartitions=2, cs=CS_XY)  # columns are stored as y, x

    assert _ids(
        points.box_sel(
            intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(0, 1), X: Extent.from_min_max(8, 9)})
        )
    ) == [1]


@NPARTITIONS
def test_box_sel_partially_outside_is_clipped(npartitions: int) -> None:
    points = _make_points(_example_df(), npartitions=npartitions)

    assert _ids(
        points.box_sel(
            intrinsic_box=AxisAlignedBoundingBox(
                extents={Y: Extent.from_min_max(-50, 1), X: Extent.from_min_max(3.5, 50)}
            )
        )
    ) == [1, 2]


@NPARTITIONS
def test_box_sel_fully_outside_is_empty(npartitions: int) -> None:
    df = _example_df()
    points = _make_points(df, npartitions=npartitions)

    selected = _compute_df(
        points.box_sel(
            intrinsic_box=AxisAlignedBoundingBox(
                extents={Y: Extent.from_min_max(100, 110), X: Extent.from_min_max(100, 110)}
            )
        )._dataframe
    )

    assert len(selected) == 0
    assert list(selected.columns) == list(df.columns)


def test_box_sel_with_wrong_axes_fails() -> None:
    points = _make_points(_example_df(), npartitions=1)
    box_zx = AxisAlignedBoundingBox(extents={Z: Extent.from_min_max(0, 1), X: Extent.from_min_max(0, 1)})

    with pytest.raises(AssertionError):
        _ = points.box_sel(intrinsic_box=box_zx)


def test_box_sel_does_not_modify_original() -> None:
    df = _example_df()
    points = _make_points(df, npartitions=3)

    _ = _compute_df(
        points.box_sel(
            intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(2, 5), X: Extent.from_min_max(2, 5)})
        )._dataframe
    )

    pd.testing.assert_frame_equal(_compute_df(points._dataframe), df)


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
    points = _make_points(df, npartitions=npartitions)
    cs_out = CoordSystem.create_dummy(axes=(Y, X))
    affine = AffineEdge(linear=linear, translation=translation, input=CS_YX, output=cs_out)

    transformed = points.transformed(intrinsic_to_foreign=affine)
    result = _compute_df(transformed._dataframe)

    assert transformed.intrinsic == cs_out
    assert transformed.feature_key == "gene"
    assert transformed.instance_key == "cell"
    expected_coords = df[["y", "x"]].to_numpy() @ linear.T + translation
    np.testing.assert_allclose(result[["y", "x"]].to_numpy(), expected_coords)
    # non-axis columns and the index are untouched
    pd.testing.assert_frame_equal(result[["id", "gene", "cell"]], df[["id", "gene", "cell"]])


def test_transformed_with_coord_system_axis_order_different_from_columns() -> None:
    df = _example_df()  # columns are stored as y, x
    points = _make_points(df, npartitions=2, cs=CS_XY)
    # x' = 2x, y' = y + 100, expressed in (x, y) order
    affine = AffineEdge(linear=np.diag([2.0, 1.0]), translation=np.array([0.0, 100.0]), input=CS_XY, output=CS_XY)

    result = _compute_df(points.transformed(intrinsic_to_foreign=affine)._dataframe)

    np.testing.assert_allclose(result["x"].to_numpy(), 2 * df["x"].to_numpy())
    np.testing.assert_allclose(result["y"].to_numpy(), df["y"].to_numpy() + 100)


def test_transformed_with_duplicate_index_across_partitions() -> None:
    """Partitions whose index each restarts at 0 (e.g. read from several parquet files) must not get misaligned."""
    df = _example_df().reset_index(drop=True)
    halves = [df.iloc[:6], df.iloc[6:].reset_index(drop=True)]
    data = dd.concat([_to_dask(half, npartitions=2) for half in halves])  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    assert isinstance(data, dd.DataFrame)
    points = Points.parse(data, CS_YX, feature_key="gene", instance_key="cell")
    linear, translation = _rotation_linear(30), np.array([3.0, 4.0])
    affine = AffineEdge(linear=linear, translation=translation, input=CS_YX, output=CS_YX)

    result = _compute_df(points.transformed(intrinsic_to_foreign=affine)._dataframe)

    np.testing.assert_allclose(result[["y", "x"]].to_numpy(), df[["y", "x"]].to_numpy() @ linear.T + translation)
    assert result["id"].to_list() == df["id"].to_list()


def test_transformed_with_mismatched_input_fails() -> None:
    points = _make_points(_example_df(), npartitions=1)
    affine = AffineEdge(linear=np.eye(2), input=CS_XY, output=CS_XY)

    with pytest.raises(AssertionError):
        _ = points.transformed(intrinsic_to_foreign=affine)


# ----------------------------------------------------------------------------------------------------- foreign_box_sel


@NPARTITIONS
def test_foreign_box_sel_axis_aligned_matches_box_sel(npartitions: int) -> None:
    df = _example_df()
    points = _make_points(df, npartitions=npartitions)
    affine = AffineEdge(
        linear=np.diag([2.0, 0.5]),
        translation=np.array([10.0, 20.0]),
        input=CS_YX,
        output=CoordSystem.create_dummy(axes=(Y, X)),
    )

    # y: ([14, 20] - 10) / 2 -> [2, 5];  x: ([21, 22.5] - 20) / 0.5 -> [2, 5]
    selected = points.foreign_box_sel(
        foreign_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(14, 20), X: Extent.from_min_max(21, 22.5)}),
        intrinsic_to_foreign=affine,
    )

    # coordinates are still the intrinsic ones
    assert selected.intrinsic == CS_YX
    pd.testing.assert_frame_equal(_compute_df(selected._dataframe), _rows(df, [3, 4, 5, 8]))


@pytest.mark.parametrize(
    ("linear", "foreign_box", "expected_ids"),
    [
        (
            _rotation_linear(30),
            AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1.5, 6.5), X: Extent.from_min_max(1.5, 7)}),
            [2, 4, 5, 6, 8],
        ),
        (
            _rotation_linear(90) @ np.diag([1.0, 2.0]),
            AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(-9.25, -4.25), X: Extent.from_min_max(0.25, 5.75)}),
            [5, 8],
        ),
        (
            np.array([[1.0, 0.7], [0.0, 1.0]]),
            AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(7.75, 12.75), X: Extent.from_min_max(0.25, 5.75)}),
            [4, 5, 6, 8],
        ),
        (
            np.array([[-1.0, 0.0], [0.4, 1.0]]),
            AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(-4.5, 0.5), X: Extent.from_min_max(2, 7.5)}),
            [5, 6, 8],
        ),
    ],
    ids=["rotation_30", "rotation_90_scaled", "shear", "reflection_shear"],
)
@NPARTITIONS
def test_foreign_box_sel_non_axis_aligned(
    linear: np.ndarray, foreign_box: AxisAlignedBoundingBox, expected_ids: list[int], npartitions: int
) -> None:
    df = _example_df()
    points = _make_points(df, npartitions=npartitions)
    translation = np.array([3.0, -2.0])
    affine = AffineEdge(
        linear=linear, translation=translation, input=CS_YX, output=CoordSystem.create_dummy(axes=(Y, X))
    )

    selected = points.foreign_box_sel(foreign_box=foreign_box, intrinsic_to_foreign=affine)

    # cross-check the hardcoded expectation against a brute-force selection in the foreign coordinate system
    foreign_coords = df[["y", "x"]].to_numpy() @ linear.T + translation
    (y_lo, x_lo), (y_hi, x_hi) = foreign_box.to_start_stop()
    in_box = np.all((foreign_coords >= [y_lo, x_lo]) & (foreign_coords <= [y_hi, x_hi]), axis=1)
    assert np.flatnonzero(in_box).tolist() == expected_ids

    assert selected.intrinsic == CS_YX
    pd.testing.assert_frame_equal(_compute_df(selected._dataframe), _rows(df, expected_ids))


def test_foreign_box_sel_rotation_excludes_points_inside_intrinsic_bounding_box() -> None:
    """The intrinsic AABB of a rotated box contains extra points; they must be removed by the second filter."""
    points = _make_points(_example_df(), npartitions=3)
    affine = AffineEdge(linear=_rotation_linear(45), input=CS_YX, output=CoordSystem.create_dummy(axes=(Y, X)))
    foreign_box = AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(-1.5, 1.5), X: Extent.from_min_max(3, 8)})
    inverse = affine.inverse()
    assert inverse is not None

    assert _ids(points.box_sel(intrinsic_box=foreign_box.transformed(inverse))) == [3, 4, 5, 8]
    assert _ids(points.foreign_box_sel(foreign_box=foreign_box, intrinsic_to_foreign=affine)) == [5, 8]


@NPARTITIONS
def test_foreign_box_sel_after_filtering(npartitions: int) -> None:
    """Chained selections leave gaps in the index; the second (rotated) selection must still be row-aligned."""
    df = _example_df()
    points = _make_points(df, npartitions=npartitions).box_sel(
        intrinsic_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1, 9), X: Extent.from_min_max(0, 8)})
    )
    assert _ids(points) == [2, 3, 4, 5, 6, 7, 8, 9, 10]
    affine = AffineEdge(linear=_rotation_linear(30), input=CS_YX, output=CoordSystem.create_dummy(axes=(Y, X)))

    selected = points.foreign_box_sel(
        foreign_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(-1, 4), X: Extent.from_min_max(2, 7)}),
        intrinsic_to_foreign=affine,
    )

    pd.testing.assert_frame_equal(_compute_df(selected._dataframe), _rows(df, [3, 4, 5, 7, 8]))


def test_foreign_box_sel_non_invertible_fails() -> None:
    points = _make_points(_example_df(), npartitions=1)
    affine = AffineEdge(linear=np.array([[1.0, 1.0], [1.0, 1.0]]), input=CS_YX, output=CS_YX)

    with pytest.raises(ValueError, match="not invertible"), pytest.warns(RuntimeWarning, match="condition number"):
        _ = points.foreign_box_sel(
            foreign_box=AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(0, 1), X: Extent.from_min_max(0, 1)}),
            intrinsic_to_foreign=affine,
        )


# ------------------------------------------------------------------------------------------------ bounding_box_query


@pytest.mark.parametrize("edge_direction", ["intrinsic_to_target", "target_to_intrinsic"])
def test_bounding_box_query_crops_points(
    edge_direction: Literal["intrinsic_to_target", "target_to_intrinsic"],
) -> None:
    df = _example_df()
    points, key = _make_points(df, npartitions=2), ElementKey.plain("points")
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

    pd.testing.assert_frame_equal(_compute_df(queried._points[key]._dataframe), _rows(df, [4, 5]))
