from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr

from spatialdata.transformations._graph import AffineEdge, Axis, CoordSystem, SequenceEdge
from spatialdata.transformations._graph.edges.ngff_aligned_edges import PointArray

Y = Axis.from_spatialdata_axis_name("y")
X = Axis.from_spatialdata_axis_name("x")
Z = Axis.from_spatialdata_axis_name("z")
CS_YX = CoordSystem(axes=(Y, X))
CS_ZYX = CoordSystem(axes=(Z, Y, X))


def _random_affines(num_axes: int, count: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed=1234 + num_axes)
    linears: list[np.ndarray] = []
    while len(linears) < count:
        candidate = rng.uniform(-3, 3, size=(num_axes, num_axes))
        if np.linalg.cond(candidate) < 50:
            linears.append(candidate)
    return linears


def _affine(linear: np.ndarray, translation: np.ndarray | None = None) -> AffineEdge:
    cs = CS_YX if linear.shape[0] == 2 else CS_ZYX
    return AffineEdge(linear=linear, translation=translation, input=cs, output=cs)


@pytest.mark.parametrize("linear", _random_affines(2, 8) + _random_affines(3, 8))
def test_decompose_full_reconstructs_and_has_expected_structure(linear: np.ndarray) -> None:
    translation = np.arange(1.0, linear.shape[0] + 1)
    affine = _affine(linear, translation)

    rotation, shear, reflection, scale, translation_edge = affine.decompose_full()

    recomposed = SequenceEdge(transformations=[rotation, shear, reflection, scale, translation_edge]).to_affine()
    np.testing.assert_allclose(recomposed.affine, affine.affine, atol=1e-10)

    # chained input -> ... -> output
    assert rotation.input == affine.input
    assert translation_edge.output == affine.output
    for before, after in [(rotation, shear), (shear, reflection), (reflection, scale), (scale, translation_edge)]:
        assert before.output == after.input

    rot = np.asarray(rotation.linear_np())
    np.testing.assert_allclose(rot @ rot.T, np.eye(len(rot)), atol=1e-10)
    assert np.linalg.det(rot) == pytest.approx(1.0)

    sh = np.asarray(shear.linear_np())
    np.testing.assert_allclose(np.tril(sh, k=-1), 0, atol=1e-10)
    np.testing.assert_allclose(np.diag(sh), 1, atol=1e-10)

    assert np.all(np.abs(reflection.to_affine().linear_np().diagonal()) == 1)
    assert np.all(scale.to_affine().linear_np().diagonal() > 0)
    np.testing.assert_allclose(translation_edge.to_affine().translation_np(), translation)


def test_decompose_full_negative_determinant_uses_reflection() -> None:
    affine = _affine(np.diag([-2.0, 3.0]))

    rotation, shear, reflection, scale, _ = affine.decompose_full()

    assert np.prod(reflection.to_affine().linear_np().diagonal()) == -1
    assert rotation.is_identity()
    assert shear.is_identity()
    np.testing.assert_allclose(scale.to_affine().linear_np().diagonal(), [2.0, 3.0])


@pytest.mark.parametrize(
    "linear",
    [np.eye(2), np.diag([2.0, 0.25])],
    ids=["translation_only", "scale"],
)
def test_decompose_full_axis_aligned_has_identity_rotation_and_shear(linear: np.ndarray) -> None:
    rotation, shear, _, _, _ = _affine(linear, np.array([5.0, -7.0])).decompose_full()

    assert rotation.is_identity()
    assert shear.is_identity()


def test_decompose_full_pure_rotation_has_identity_shear() -> None:
    theta = math.radians(37)
    linear = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])

    rotation, shear, _, scale, _ = _affine(linear).decompose_full()

    assert not rotation.is_identity()
    assert shear.is_identity()
    np.testing.assert_allclose(scale.to_affine().linear_np().diagonal(), [1.0, 1.0])


def test_decompose_full_non_square_fails() -> None:
    affine = AffineEdge(linear=np.ones((2, 3)), input=CS_ZYX, output=CS_YX)

    assert not affine.is_square()
    with pytest.raises(ValueError, match="non-square"):
        _ = affine.decompose_full()


def test_is_identity_and_is_square() -> None:
    assert _affine(np.eye(2)).is_identity()
    assert _affine(np.eye(2)).is_square()
    assert not _affine(np.eye(2), np.array([0.0, 1.0])).is_identity()
    assert not _affine(np.diag([1.0, 2.0])).is_identity()
    assert not AffineEdge(linear=np.eye(3)[:2], input=CS_ZYX, output=CS_YX).is_identity()


# ---------------------------------------------------------------------------------------------------------- PointArray


@pytest.mark.parametrize("axes_container", [tuple, list])
@pytest.mark.parametrize("axes_dim_index", [0, 1])
def test_point_array_xarray_round_trip(axes_container: type, axes_dim_index: int) -> None:
    points_by_axes = np.arange(10.0).reshape(5, 2)
    data = points_by_axes if axes_dim_index == 1 else points_by_axes.T
    assert axes_dim_index in (0, 1)
    point_array = PointArray(data=data, axes=axes_container([Y, X]), axes_dim_index=axes_dim_index)

    as_xr = point_array.as_xarray(points_dim_name="points", axes_dim_name="axes")

    assert as_xr.sizes == {"points": 5, "axes": 2}
    # FIXME: xarray's annotation for `sel`'s `tolerance` parameter is incomplete
    x_column = as_xr.sel(axes=X).to_numpy()  # pyright: ignore [reportUnknownMemberType]
    np.testing.assert_array_equal(x_column, points_by_axes[:, 1])

    round_tripped = PointArray.from_xarray(as_xr, axes_dim_name="axes")
    assert list(round_tripped.axes) == [Y, X]
    assert round_tripped.axes_dim_index == axes_dim_index
    np.testing.assert_array_equal(np.asarray(round_tripped.data), data)


def test_point_array_from_transposed_xarray() -> None:
    arr = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=["axes", "points"], coords={"axes": [Y, X]})

    point_array = PointArray.from_xarray(arr, axes_dim_name="axes")

    assert point_array.axes_dim_index == 0
    assert list(point_array.axes) == [Y, X]


def test_transform_labeled_points_with_tuple_axes() -> None:
    theta = math.radians(90)
    affine = _affine(
        np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]), np.array([1.0, 0.0])
    )
    points = PointArray(data=np.array([[1.0, 0.0], [0.0, 1.0]]), axes=CS_YX.axes, axes_dim_index=1)

    out = affine.transform_labeled_points(points).as_xarray(points_dim_name="points", axes_dim_name="axes")

    np.testing.assert_allclose(out.transpose("points", "axes").to_numpy(), [[1.0, 1.0], [0.0, 0.0]], atol=1e-12)
