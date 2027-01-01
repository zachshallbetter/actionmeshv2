import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh

from actionmeshv2.representations.mesh.surface import extract_surface


def test_sparse_sphere_preserves_surface_and_winding():
    center = np.array([13.25, 12.5, 14.75])
    xyz = np.moveaxis(np.indices((30, 30, 30)), 0, -1)
    radius = np.linalg.norm(xyz - center, axis=-1)
    dense_field = np.asarray(8 - radius, dtype=np.float32)
    sparse_field = np.where(np.abs(dense_field) < 3, dense_field, np.nan)
    dense_vertices, dense_faces = extract_surface(torch.from_numpy(dense_field))
    vertices, faces = extract_surface(torch.from_numpy(sparse_field))
    np.testing.assert_array_equal(vertices, dense_vertices)
    np.testing.assert_array_equal(faces, dense_faces)
    mesh = trimesh.Trimesh(vertices.numpy(), faces.numpy()[:, ::-1], process=False)
    assert mesh.is_watertight
    assert mesh.volume > 0
    assert np.max(np.abs(np.linalg.norm(mesh.vertices - center, axis=1) - 8)) < 0.03


def test_missing_grid_does_not_invent_surface():
    field = torch.full((4, 4, 4), float("nan"))
    field[1, 1, 1] = 0
    with pytest.raises(ValueError, match="no complete cells"):
        extract_surface(field)



def test_flash_geometry_uses_explicit_extractor_without_importing_diso(monkeypatch):
    monkeypatch.setitem(sys.modules, "diso", None)
    from triposg.inference_utils import flash_extract_geometry

    class SphereVAE:
        decoder = SimpleNamespace(set_topk=lambda enabled: None)

        def decode(self, latents, points):
            sdf = torch.linalg.vector_norm(points, dim=-1, keepdim=True) - 0.5
            return SimpleNamespace(sample=sdf)

    calls = []

    def extract(field):
        calls.append(field.shape)
        return extract_surface(field)

    [(vertices, faces)] = flash_extract_geometry(
        torch.zeros((1, 2, 3)),
        SphereVAE(),
        bounds=1.0,
        octree_depth=5,
        surface_extractor=extract,
    )
    assert len(calls) == 1
    assert (vertices is not None and faces is not None)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert mesh.is_watertight and mesh.volume > 0
