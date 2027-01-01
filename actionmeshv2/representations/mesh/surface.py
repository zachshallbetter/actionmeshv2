# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CPU surface extraction from TripoSG's sparse signed field."""

import numpy as np
import torch
from skimage.measure import marching_cubes


def extract_surface(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return vertices in voxel units and faces in TripoSG's extractor winding."""
    values = field.detach().cpu().numpy()
    known = np.isfinite(values)
    cells = np.zeros_like(known)
    # Marching cubes reads the cell mask at the final corner of each cube.
    complete = cells[1:, 1:, 1:]
    complete[:] = True
    x_size, y_size, z_size = values.shape
    for x in range(2):
        for y in range(2):
            for z in range(2):
                complete &= known[x : x_size - 1 + x, y : y_size - 1 + y, z : z_size - 1 + z]

    if not complete.any():
        raise ValueError("The mesh field has no complete cells")
    vertices, faces, _, _ = marching_cubes(
        np.where(known, values, np.float32(-1)),
        level=0,
        mask=cells,
        allow_degenerate=False,
    )
    return torch.from_numpy(vertices.copy()), torch.from_numpy(faces.astype(np.int64))
