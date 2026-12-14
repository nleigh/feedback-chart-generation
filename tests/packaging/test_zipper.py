from __future__ import annotations

import os
import zipfile
from tempfile import TemporaryDirectory

import pytest
from tests.package_fixtures import package_members

from src.packaging.zipper import create_sloppak


def test_create_sloppak():
    """Verify that a Sloppak archive is correctly generated with relative paths."""
    with TemporaryDirectory() as temp_dir:
        output_zip = os.path.join(temp_dir, "test.sloppak")

        # Create a mock stem file to write
        mock_stem_path = os.path.join(temp_dir, "mock_guitar.wav")
        with open(mock_stem_path, "wb") as f:
            f.write(package_members()["stems/guitar.wav"])

        manifest_data = package_members()["manifest.yaml"].decode()
        json_files = {"arrangements/lead.json": '{"notes": []}'}
        stem_files = {"stems/guitar.wav": mock_stem_path}

        create_sloppak(
            output_path=output_zip,
            manifest_str=manifest_data,
            json_files=json_files,
            stem_files=stem_files,
        )

        # Verify the zip contents
        assert os.path.exists(output_zip)

        with zipfile.ZipFile(output_zip, "r") as zf:
            files_in_zip = zf.namelist()

            # Check files exist
            assert "manifest.yaml" in files_in_zip
            assert "arrangements/lead.json" in files_in_zip
            assert "stems/guitar.wav" in files_in_zip

            # Verify paths are strictly relative (no absolute paths or leading slashes)
            for f in files_in_zip:
                assert not f.startswith("/")
                assert not f.startswith("\\")

            # Verify content
            assert zf.read("manifest.yaml").decode("utf-8") == manifest_data
            assert zf.read("arrangements/lead.json").decode("utf-8") == '{"notes": []}'
            assert zf.read("stems/guitar.wav") == package_members()["stems/guitar.wav"]


@pytest.mark.parametrize(
    "invalid_arcname",
    [
        "../evil.json",
        "arrangements/../../evil.json",
        "/absolute.json",
        r"C:\absolute.json",
    ],
)
def test_create_sloppak_rejects_non_relative_entry_paths(invalid_arcname: str) -> None:
    """Verify that unsafe archive entry paths are rejected."""
    with TemporaryDirectory() as temp_dir:
        output_zip = os.path.join(temp_dir, "test.sloppak")
        mock_stem_path = os.path.join(temp_dir, "mock_guitar.wav")
        with open(mock_stem_path, "wb") as f:
            f.write(package_members()["stems/guitar.wav"])

        with pytest.raises(ValueError, match="relative to the archive root"):
            create_sloppak(
                output_path=output_zip,
                manifest_str="version: 1.0\ntitle: Test",
                json_files={invalid_arcname: '{"notes": []}'},
                stem_files={"stems/guitar.wav": mock_stem_path},
            )


def test_create_preview_clip():
    import numpy as np
    from src.packaging.zipper import create_preview_clip

    audio = np.ones((44100 * 40, 2), dtype=np.float32)
    with TemporaryDirectory() as temp_dir:
        out_path = os.path.join(temp_dir, "preview.wav")
        res_path = create_preview_clip(
            audio, 44100, out_path, start_sec=10.0, duration_sec=5.0
        )
        assert os.path.exists(res_path)


def test_create_preview_clip_equal_power():
    import numpy as np
    from src.packaging.zipper import create_preview_clip

    audio = np.ones((44100 * 30, 2), dtype=np.float32)
    with TemporaryDirectory() as temp_dir:
        out_path = os.path.join(temp_dir, "preview_eq.wav")
        res_path = create_preview_clip(
            audio,
            44100,
            out_path,
            start_sec=5.0,
            duration_sec=10.0,
            fade_shape="equal_power",
        )
        assert os.path.exists(res_path)
