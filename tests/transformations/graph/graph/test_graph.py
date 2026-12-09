#!/usr/bin/env python3
from __future__ import annotations

import numpy as np
import pytest

from spatialdata.literals import NgffAxisType
from spatialdata.transformations._graph import (
    AffineEdge,
    Axis,
    BaseTransformationEdge,
    CoordinateSystemNotFoundError,
    CoordSystem,
    ScaleEdge,
    TransformationGraph,
    TransformationNotFoundError,
    TranslationEdge,
)
from spatialdata.transformations._graph.exceptions import CoordinateSystemHasTransformationsError
from spatialdata.transformations._graph.graph import CsVert, Edge, EdgeAttrs, EdgeKey, EdgePath, EdgePaths, UserCreated

CS_XY = CoordSystem(
    axes=(
        Axis(name="x", type=NgffAxisType.SPACE, unit="micrometer", discrete=None),
        Axis(name="y", type=NgffAxisType.SPACE, unit="micrometer", discrete=None),
    ),
)


def test_add_coordinate_system():
    """Test adding a coordinate system."""
    tm = TransformationGraph()

    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    assert v1 in tm.verts().collect(list)
    assert v1.coord_system == CS_XY
    assert v1.name == "cs1"


def test_add_coordinate_system_duplicate():
    """Test adding a user-created coordinate system with an already existing name"""
    tm = TransformationGraph()

    tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    with pytest.raises(ValueError, match="There is another node with the same name"):
        tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))


def test_remove_coordinate_system():
    """Test removing a coordinate system."""
    tm = TransformationGraph()

    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    tm.remove_vert(v1)

    assert v1 not in tm.verts().collect(list)


def test_remove_coordinate_system_nonexistent():
    """Test that removing a non-existent coordinate system raises CoordinateSystemNotFoundError."""
    tm = TransformationGraph()

    # Add the coordinate system first
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))

    # Remove it
    tm.remove_vert(v1)

    # Try to remove it again - should raise CoordinateSystemNotFoundError
    with pytest.raises(CoordinateSystemNotFoundError):
        tm.remove_vert(v1)


def test_coordinate_system_with_associated_transformations():
    """
    Test that asserting that a coordinate system with associated transformations has no transformations raises
    CoordinateSystemHasTransformationsError.
    """
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    tm.add_edge(v1, v2, TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY), name=None)

    with pytest.raises(CoordinateSystemHasTransformationsError, match="has transformations"):
        tm.assert_coordinate_system_has_no_transformations(v1)

    with pytest.raises(CoordinateSystemHasTransformationsError, match="has transformations"):
        tm.assert_coordinate_system_has_no_transformations(v2)


def test_list_coordinate_systems():
    """Test listing all coordinate systems."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))

    systems = tm.verts().collect(list)
    assert len(systems) == 2
    assert v1 in systems
    assert v2 in systems


def test_add_transformation():
    """Test adding a transformation between coordinate systems."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    transform_edge = TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY)

    edge_key = tm.add_edge(v1, v2, transform_edge, name=None)

    [edge] = tm.edges(fro=v1, to=v2).collect(list)
    assert edge.key == edge_key
    assert edge.attrs["transform"] is transform_edge


def test_add_transformation_existing_edge():
    """Test adding a transformation between coordinate systems that already have an edge."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    transform_edge = TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, transform_edge, name=None)
    assert len(tm.edges(fro=v1, to=v2).collect(list)) == 1

    # Add same transformation again between the same coordinate systems
    tm.add_edge(v1, v2, transform_edge, name=None)

    assert len(tm.edges(fro=v1, to=v2).collect(list)) == 2


def test_add_transformation_nonexistent_cs():
    """Test that adding a transformation with non-existent coordinate systems raises CoordinateSystemNotFoundError."""
    tm = TransformationGraph()
    transform_edge = TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY)

    # verts that were never added to `tm`
    v1 = CsVert(CS_XY, UserCreated("cs1"))
    v2 = CsVert(CS_XY, UserCreated("cs2"))

    expected_msg = "Coordinate system .* not found in the transformation manager."
    with pytest.raises(CoordinateSystemNotFoundError, match=expected_msg):
        tm.add_edge(v1, v2, transform_edge, name=None)

    # Add one coordinate system
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))

    with pytest.raises(CoordinateSystemNotFoundError, match=expected_msg):
        tm.add_edge(v1, v2, transform_edge, name=None)


def test_get_direct_transformations():
    """Test getting an existing transformation."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    transform_edge = TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, transform_edge, name=None)

    retrieved = tm.edges(fro=v1, to=v2).collect(list)
    assert len(retrieved) == 1
    assert retrieved[0].attrs["transform"] is transform_edge


def test_get_direct_transformations_nonexistent():
    """Test getting a non-existent transformation."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))

    retrieved = tm.edges(fro=v1, to=v2).collect(list)
    assert retrieved == []


def test_remove_all_transformations_between_coordinate_systems():
    """Test removing all transformations  between coordinate systems."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))

    tm.add_edge(v1, v2, TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY), name=None)
    assert tm.edges_between(v1, v2).any()

    tm.remove_all_transformations_between_coordinate_systems(v1, v2)
    assert not tm.edges_between(v1, v2).any()


def test_remove_all_transformation_nonexistent():
    """Test that removing non-existent transformations between coordinate systems removes nothing."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))

    tm.remove_all_transformations_between_coordinate_systems(v1, v2)
    assert not tm.edges_between(v1, v2).any()
    assert tm.verts().collect(list) == [v1, v2]


def test_remove_specific_transformation_between_coordinate_systems():
    """Test removing specific transformation between coordinate systems."""
    tm = TransformationGraph()
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v5 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs5"))

    edge_key6 = tm.add_edge(v3, v5, ScaleEdge(scale=np.array([2, 2]), input=CS_XY, output=CS_XY), name=None)
    edge_key7 = tm.add_edge(
        v3,
        v5,
        AffineEdge(linear=np.identity(2), translation=np.array([0, 0]), input=CS_XY, output=CS_XY),
        name=None,
    )

    edge7 = next(tm.edges(fro=v3, to=v5).filter(lambda e, _: e.key == edge_key7))
    tm.remove_transformation(edge7)

    remaining_keys = [e.key for e in tm.edges(fro=v3, to=v5)]
    assert remaining_keys == [edge_key6]


def test_remove_specific_transformation_between_coordinate_systems_non_existent():
    """
    Test that removing non-existent specific transformation between coordinate systems raises
    TransformationNotFoundError.
    """
    tm = TransformationGraph()
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v5 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs5"))

    edge = Edge(
        origin=v3,
        target=v5,
        attrs=EdgeAttrs(
            name=None,
            transform=AffineEdge(linear=np.identity(2), translation=np.array([0, 0]), input=CS_XY, output=CS_XY),
        ),
        key=EdgeKey.create(),
    )
    with pytest.raises(TransformationNotFoundError, match="Transformation from 'cs3' to 'cs5' not found"):
        tm.remove_transformation(edge)


def assert_paths_equivalent(
    result_paths: EdgePaths, expected_transform_lists: list[list[BaseTransformationEdge]]
) -> None:
    found = [tuple(e.attrs["transform"] for e in path.edges) for path in result_paths]
    assert len(found) == len(expected_transform_lists)
    assert set(found) == set(map(tuple, expected_transform_lists))


def test_shortest_paths_direct():
    """Test getting all shortest paths for a direct transformation path."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    cs1_to_cs2 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs2_to_cs3 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs1_to_cs3 = TranslationEdge(translation=np.array([4.0, 6.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, cs1_to_cs2, name=None)
    tm.add_edge(v2, v3, cs2_to_cs3, name=None)
    tm.add_edge(v1, v3, cs1_to_cs3, name=None)

    assert_paths_equivalent(tm.shortest_paths(v1, v3), [[cs1_to_cs3]])


def test_shortest_paths_indirect_one_path():
    """Test getting all shortest paths for one indirect transformation path."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    cs1_to_cs2 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs2_to_cs3 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, cs1_to_cs2, name=None)
    tm.add_edge(v2, v3, cs2_to_cs3, name=None)

    assert_paths_equivalent(tm.shortest_paths(v1, v3), [[cs1_to_cs2, cs2_to_cs3]])


def test_shortest_paths_indirect_two_paths():
    """Test getting all shortest paths for two indirect transformation paths."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    cs1_to_cs2 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs2_to_cs3 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs1_to_cs4 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs4_to_cs3 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, cs1_to_cs2, name=None)
    tm.add_edge(v2, v3, cs2_to_cs3, name=None)
    tm.add_edge(v1, v4, cs1_to_cs4, name=None)
    tm.add_edge(v4, v3, cs4_to_cs3, name=None)

    assert_paths_equivalent(tm.shortest_paths(v1, v3), [[cs1_to_cs4, cs4_to_cs3], [cs1_to_cs2, cs2_to_cs3]])


def test_shortest_paths_no_path():
    """Test that shortest paths between disconnected coordinate systems is empty."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))

    tm.add_edge(v1, v2, TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v2, v3, TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY), name=None)

    assert tm.shortest_paths(v1, v4).first() is None
    # edges are directed, so there is no path back either
    assert tm.shortest_paths(v3, v1).first() is None


def _build_graph_with_parallel_edges() -> tuple[
    TransformationGraph, CsVert, CsVert, list[BaseTransformationEdge], EdgeKey, EdgeKey
]:
    """cs1 -> {cs2, cs4} -> cs3 => cs5, with two parallel edges (scale and affine) between cs3 and cs5."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    v5 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs5"))
    transforms: list[BaseTransformationEdge] = [
        TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY),  # cs1_to_cs2
        TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY),  # cs2_to_cs3
        TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY),  # cs1_to_cs4
        TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY),  # cs4_to_cs3
        ScaleEdge(scale=np.array([2, 2]), input=CS_XY, output=CS_XY),  # cs3_to_cs5_scale
        AffineEdge(linear=np.identity(2), translation=np.array([0, 0]), input=CS_XY, output=CS_XY),  # cs3_to_cs5_affine
    ]
    tm.add_edge(v1, v2, transforms[0], name=None)
    tm.add_edge(v2, v3, transforms[1], name=None)
    tm.add_edge(v1, v4, transforms[2], name=None)
    tm.add_edge(v4, v3, transforms[3], name=None)
    scale_key = tm.add_edge(v3, v5, transforms[4], name=None)
    affine_key = tm.add_edge(v3, v5, transforms[5], name=None)
    return tm, v1, v5, transforms, scale_key, affine_key


def test_shortest_paths_multiple_paths_multiple_edges_yields_every_combination():
    """Parallel edges along a shortest path produce one EdgePath per combination of edges."""
    tm, v1, v5, t, _, _ = _build_graph_with_parallel_edges()
    cs1_to_cs2, cs2_to_cs3, cs1_to_cs4, cs4_to_cs3, scale, affine = t

    assert_paths_equivalent(
        tm.shortest_paths(v1, v5),
        [
            [cs1_to_cs2, cs2_to_cs3, scale],
            [cs1_to_cs2, cs2_to_cs3, affine],
            [cs1_to_cs4, cs4_to_cs3, scale],
            [cs1_to_cs4, cs4_to_cs3, affine],
        ],
    )


def test_shortest_paths_multiple_paths_multiple_edges_filtered_by_edge_key():
    """Filtering on an edge key disambiguates between parallel edges."""
    tm, v1, v5, t, scale_key, _ = _build_graph_with_parallel_edges()
    cs1_to_cs2, cs2_to_cs3, cs1_to_cs4, cs4_to_cs3, scale, _ = t

    paths = tm.shortest_paths(v1, v5).filter(lambda path, _g: any(e.key == scale_key for e in path.edges))
    assert_paths_equivalent(paths, [[cs1_to_cs2, cs2_to_cs3, scale], [cs1_to_cs4, cs4_to_cs3, scale]])


def test_edge_paths_map_respects_filters():
    tm, v1, v5, _, scale_key, affine_key = _build_graph_with_parallel_edges()

    def last_key(path: EdgePath) -> EdgeKey:
        return path.edges[-1].key

    last_keys = list(
        tm.shortest_paths(v1, v5).filter(lambda path, _g: path.edges[-1].key == scale_key).map(last_key)
    )
    assert last_keys == [scale_key, scale_key]
    assert affine_key not in last_keys


def test_edges_map_respects_filters():
    tm, _, v5, _, scale_key, _ = _build_graph_with_parallel_edges()
    keys = list(tm.edges(to=v5).filter(lambda e, _g: e.key == scale_key).map(lambda e: e.key))
    assert keys == [scale_key]
