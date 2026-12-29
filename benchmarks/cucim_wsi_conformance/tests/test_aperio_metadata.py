# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import numpy as np
import pytest


@pytest.mark.parametrize("mpp", ["0.25", "0.25junk", "nan", "0"])
def test_aperio_uses_tiled_levels_and_vendor_calibration(tmp_path, mpp):
    if os.environ.get("ENABLE_CUSLIDE2") != "1":
        pytest.skip("this regression test exercises the cuslide2 plugin")
    cupy = pytest.importorskip("cupy")
    if not cupy.is_available():
        pytest.skip("nvTIFF metadata retrieval needs a CUDA device and driver")
    tifffile = pytest.importorskip("tifffile")
    cucim = pytest.importorskip("cucim")
    openslide = pytest.importorskip("openslide")
    path = tmp_path / "aperio.svs"
    with tifffile.TiffWriter(path) as writer:
        writer.write(
            np.zeros((96, 128, 3), dtype=np.uint8),
            description=f"Aperio test|MPP={mpp}",
            resolution=(20000, 10000),
            resolutionunit="CENTIMETER",
            tile=(32, 32),
            photometric="rgb",
            metadata=None,
        )
        for shape, tile, subfiletype in (
            ((12, 16), None, 1),
            ((48, 64), (16, 16), 1),
            ((20, 22), None, 0),
            ((12, 14), None, 1),
        ):
            writer.write(
                np.zeros((*shape, 3), dtype=np.uint8),
                tile=tile,
                subfiletype=subfiletype,
                photometric="rgb",
                metadata=None,
            )
    with openslide.OpenSlide(str(path)) as reference:
        slide = cucim.CuImage(str(path))
        assert (
            slide.resolutions["level_dimensions"] == reference.level_dimensions
        )
        assert slide.resolutions["level_downsamples"] == pytest.approx(
            reference.level_downsamples
        )
        assert (
            set(slide.associated_images)
            == set(reference.associated_images)
            == {
                "thumbnail",
                "label",
            }
        )
        if mpp == "0.25":
            expected = [
                float(reference.properties["openslide.mpp-x"]),
                float(reference.properties["openslide.mpp-y"]),
            ]
        else:
            expected = [0.5, 1.0]
        assert slide.spacing("XY") == pytest.approx(expected)
