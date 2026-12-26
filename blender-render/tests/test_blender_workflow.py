"""Automated tests for the Blender Cycles -> Google Colab (colab-mcp) workflow."""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile

import pytest

WORKFLOW_ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = WORKFLOW_ROOT / "colab"
WINDOWS_DIR = WORKFLOW_ROOT / "windows"

for p in (COLAB_DIR, WINDOWS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import blend_version  # noqa: E402
import blender_installer  # noqa: E402
import prepare_and_sync  # noqa: E402
import render_runner  # noqa: E402


# ---------------------------------------------------------------------------
# 1. .blend header parsing (Blender 4.x 12-byte & 5.x 17-byte, raw/gzip/zstd)
# ---------------------------------------------------------------------------


def test_parse_classic_12byte_headers():
    info_42 = blend_version.parse_blend_header_bytes(b"BLENDER-v402REND\x00\x00")
    assert (info_42.major, info_42.minor) == (4, 2)
    assert info_42.header_format == "classic_12"
    assert info_42.major_minor == "4.2"

    info_45 = blend_version.parse_blend_header_bytes(b"BLENDER_v405")
    assert (info_45.major, info_45.minor) == (4, 5)
    assert info_45.header_format == "classic_12"


def test_parse_modern_blender5_17byte_headers():
    info_50 = blend_version.parse_blend_header_bytes(b"BLENDER17-01v0500EXTRA")
    assert (info_50.major, info_50.minor) == (5, 0)
    assert info_50.header_format == "modern_17"
    assert info_50.major_minor == "5.0"

    info_53 = blend_version.parse_blend_header_bytes(b"BLENDER17-01V0503")
    assert (info_53.major, info_53.minor) == (5, 3)
    assert info_53.header_format == "modern_17"


def test_read_gzip_and_uncompressed_blend_files(tmp_path: Path):
    raw_blend = tmp_path / "scene_50.blend"
    raw_blend.write_bytes(b"BLENDER17-01v0500" + b"\x00" * 64)
    raw_info = blend_version.read_blend_header(raw_blend)
    assert (raw_info.major, raw_info.minor) == (5, 0)
    assert raw_info.compression == "none"

    gz_blend = tmp_path / "scene_45.blend"
    with gzip.open(gz_blend, "wb") as gfh:
        gfh.write(b"BLENDER-v405" + b"\x00" * 64)
    gz_info = blend_version.read_blend_header(gz_blend)
    assert (gz_info.major, gz_info.minor) == (4, 5)
    assert gz_info.compression == "gzip"


def test_read_zstd_blend_file_if_zstd_present(tmp_path: Path):
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        pytest.skip("zstd CLI not installed in test environment")

    raw_file = tmp_path / "raw.bin"
    raw_file.write_bytes(b"BLENDER17-01v0502" + b"\x00" * 128)
    zst_blend = tmp_path / "scene_52_zst.blend"
    subprocess.run([zstd_bin, "-q", "-f", str(raw_file), "-o", str(zst_blend)], check=True)

    info = blend_version.read_blend_header(zst_blend)
    assert (info.major, info.minor) == (5, 2)
    assert info.header_format == "modern_17"
    assert info.compression == "zstd"


def test_detect_blend_version_with_manifest_parity(tmp_path: Path):
    blend = tmp_path / "hero.blend"
    blend.write_bytes(b"BLENDER-v405" + b"\x00" * 32)

    # Matching major.minor preserves exact patch from manifest
    manifest = tmp_path / "render_job.json"
    manifest.write_text(json.dumps({"blender_version": "4.5.3"}), encoding="utf-8")
    info = blend_version.detect_blend_version(blend)
    assert info.exact_version == "4.5.3"
    assert info.source == "manifest+blend_header"

    # Mismatched manifest falls back to actual .blend header major.minor
    manifest.write_text(json.dumps({"blender_version": "5.0.1"}), encoding="utf-8")
    info_mismatch = blend_version.detect_blend_version(blend)
    assert (info_mismatch.major, info_mismatch.minor, info_mismatch.patch) == (4, 5, None)


def test_parse_release_index_html_picks_numeric_highest_patch_and_sha256():
    sample_html = """
    <html><body>
      <a href="blender-4.5.2-linux-x64.tar.xz">blender-4.5.2</a>
      <a href="blender-4.5.10-linux-x64.tar.xz">blender-4.5.10</a>
      <a href="blender-4.5.10.sha256">sha</a>
      <a href="blender-4.5.3-linux-x64.tar.xz">blender-4.5.3</a>
      <a href="blender-4.5.3.sha256">sha</a>
    </body></html>
    """
    latest = blend_version.parse_release_index_html(
        sample_html, 4, 5, "https://download.blender.org/release/Blender4.5/"
    )
    assert latest.version == "4.5.10"
    assert latest.sha256_url == "https://download.blender.org/release/Blender4.5/blender-4.5.10.sha256"

    exact = blend_version.parse_release_index_html(
        sample_html, 4, 5, "https://download.blender.org/release/Blender4.5/", requested_patch=3
    )
    assert exact.version == "4.5.3"
    assert exact.sha256_url == "https://download.blender.org/release/Blender4.5/blender-4.5.3.sha256"


# ---------------------------------------------------------------------------
# 2. GPU classification & Drive-cached Blender installer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "vram_mb", "expected_tier", "expected_backend"),
    [
        ("Tesla T4", 15360, "T4", "OPTIX"),
        ("NVIDIA L4", 23034, "L4", "OPTIX"),
        ("NVIDIA A100-SXM4-40GB", 40960, "A100-40GB", "OPTIX"),
        ("NVIDIA A100-SXM4-80GB", 81920, "A100-80GB", "OPTIX"),
        ("Tesla V100-SXM2-16GB", 16384, "V100", "CUDA"),
    ],
)
def test_classify_gpu(name: str, vram_mb: int, expected_tier: str, expected_backend: str):
    tier, cu_rate, backend = blender_installer.classify_gpu(name, vram_mb)
    assert tier == expected_tier
    assert backend == expected_backend
    assert cu_rate > 0


def test_ensure_blender_restores_from_drive_cache_and_verifies_sha256(tmp_path: Path, monkeypatch):
    # Create a fake blender-5.0.1-linux-x64.tar.xz in a simulated Drive cache
    stage_dir = tmp_path / "stage" / "blender-5.0.1-linux-x64"
    stage_dir.mkdir(parents=True)
    fake_bin = stage_dir / "blender"
    fake_bin.write_text("#!/bin/sh\necho 'Blender 5.0.1'\n", encoding="utf-8")
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    cache_dir = tmp_path / "drive_cache"
    cache_dir.mkdir()
    archive_path = cache_dir / "blender-5.0.1-linux-x64.tar.xz"
    with tarfile.open(archive_path, "w:xz") as tf:
        tf.add(stage_dir, arcname="blender-5.0.1-linux-x64")

    expected_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()

    fake_release = blend_version.BlenderRelease(
        major=5,
        minor=0,
        patch=1,
        filename="blender-5.0.1-linux-x64.tar.xz",
        download_url="https://example.invalid/blender-5.0.1-linux-x64.tar.xz",
        sha256_url="https://example.invalid/blender-5.0.1.sha256",
    )

    monkeypatch.setattr(blender_installer, "resolve_linux_download", lambda *a, **kw: fake_release)
    monkeypatch.setattr(blender_installer, "fetch_expected_sha256", lambda *a, **kw: expected_sha)

    install_root = tmp_path / "install"
    result_bin = blender_installer.ensure_blender(
        version_override="5.0.1",
        drive_cache_dir=cache_dir,
        install_root=install_root,
        verify_sha256=True,
        install_linux_deps=False,
    )
    assert result_bin == install_root / "blender-5.0.1-linux-x64" / "blender"
    assert result_bin.is_file()


# ---------------------------------------------------------------------------
# 3. Render runner: validation, atomic copy, resume skipping & partial rescue
# ---------------------------------------------------------------------------


def _valid_png_bytes() -> bytes:
    return b"\x89PNG\r\n\x1a\n" + (b"\x00" * 512)


def test_is_valid_rendered_frame_magic_and_size(tmp_path: Path):
    good_png = tmp_path / "frame_0001.png"
    good_png.write_bytes(_valid_png_bytes())
    assert render_runner.is_valid_rendered_frame(good_png)

    tiny_png = tmp_path / "frame_0002.png"
    tiny_png.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert not render_runner.is_valid_rendered_frame(tiny_png)

    corrupt_png = tmp_path / "frame_0003.png"
    corrupt_png.write_bytes(b"NOT_A_PNG" * 100)
    assert not render_runner.is_valid_rendered_frame(corrupt_png)

    good_exr = tmp_path / "frame_0004.exr"
    good_exr.write_bytes(b"v/1\x01" + b"\x00" * 512)
    assert render_runner.is_valid_rendered_frame(good_exr)


def _create_mock_blender(tmp_path: Path, fail_on_frame: int | None = None) -> Path:
    """Create a tiny executable Python script pretending to be headless Blender."""
    mock_bin = tmp_path / "mock_blender.py"
    mock_bin.write_text(
        f"""#!{sys.executable}
import json, sys
from pathlib import Path

args = sys.argv[1:]
if "--inspect-only" in args:
    report = {{
        "blender_version": "5.0.1",
        "scene_name": "Scene",
        "engine": "CYCLES",
        "camera": "Camera",
        "frame_start": 1,
        "frame_end": 4,
        "frame_step": 1,
        "fps": 24,
        "resolution_x": 1920,
        "resolution_y": 1080,
        "resolution_percentage": 100,
        "cycles_samples": 64,
        "cycles_use_denoising": True,
        "cycles_denoiser": "OPTIX",
        "file_format": "PNG",
        "file_extension": ".png",
        "total_images": 2,
        "packed_images": 2,
        "missing_external_files": [],
    }}
    print("COLAB_SCENE_REPORT_JSON=" + json.dumps(report))
    sys.exit(0)

out_pattern = args[args.index("-o") + 1]
frame_spec = args[args.index("-f") + 1]
fail_frame = {fail_on_frame!r}
for token in frame_spec.split(","):
    fnum = int(token)
    if fail_frame is not None and fnum == fail_frame:
        sys.stderr.write(f"Simulated crash on frame {{fnum}}\\n")
        sys.exit(1)
    dest = Path(out_pattern.replace("####", f"{{fnum:04d}}") + ".png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"\\x89PNG\\r\\n\\x1a\\n" + (b"\\x42" * 512))
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)
    return mock_bin


def test_resumable_batch_render_skips_valid_and_rescues_partial_chunks(tmp_path: Path):
    blend = tmp_path / "scene.blend"
    blend.write_bytes(b"BLENDER17-01v0500" + b"\x00" * 32)
    out_dir = tmp_path / "output"
    out_dir.mkdir()

    # Pre-populate frame 1 (valid -> should skip) and frame 2 (corrupt -> must re-render)
    (out_dir / "frame_0001.png").write_bytes(_valid_png_bytes())
    (out_dir / "frame_0002.png").write_bytes(b"corrupt")

    # Simulate crash on frame 4 inside chunk [3, 4] -> frame 3 should still be rescued!
    mock_blender = _create_mock_blender(tmp_path, fail_on_frame=4)

    summary = render_runner.run_batch_render(
        blender_bin=mock_blender,
        blend_path=blend,
        output_dir=out_dir,
        frame_start=1,
        frame_end=4,
        chunk_size=2,
        skip_existing=True,
        local_tmp_dir=tmp_path / "local_tmp",
    )

    assert summary.total_requested_frames == 4
    assert summary.skipped_existing_frames == 1  # frame 1 skipped
    assert summary.rendered_frames == 2  # frames 2 and 3 rescued/rendered
    assert summary.failed_frames == [4]  # frame 4 failed
    assert render_runner.is_valid_rendered_frame(out_dir / "frame_0002.png")
    assert render_runner.is_valid_rendered_frame(out_dir / "frame_0003.png")
    assert not (out_dir / "frame_0004.png").exists()
    assert (out_dir / "render_summary.json").is_file()


def test_sanity_check_projects_cost_and_saves_preview(tmp_path: Path):
    blend = tmp_path / "scene.blend"
    blend.write_bytes(b"BLENDER17-01v0500" + b"\x00" * 32)
    out_dir = tmp_path / "output"
    mock_blender = _create_mock_blender(tmp_path)

    res = render_runner.run_sanity_check(
        blender_bin=mock_blender,
        blend_path=blend,
        output_dir=out_dir,
        sanity_samples=16,
        sanity_res_percent=50,
        estimated_cu_per_hour=1.6,
        local_tmp_dir=tmp_path / "local_sanity",
    )
    assert res.frame == 1
    assert res.total_target_frames == 4
    assert render_runner.is_valid_rendered_frame(res.output_path)
    assert res.estimated_cu_cost >= 0.0


# ---------------------------------------------------------------------------
# 4. Windows prep & sync utility
# ---------------------------------------------------------------------------


def test_prepare_and_sync_job_skip_pack_syncs_manifest_and_scripts(tmp_path: Path):
    src_blend = tmp_path / "Hero Scene!.blend"
    src_blend.write_bytes(b"BLENDER17-01v0500" + b"\x00" * 64)
    drive_root = tmp_path / "DriveBlenderRender"

    manifest = prepare_and_sync.prepare_and_sync_job(
        src_blend,
        drive_root=drive_root,
        skip_pack=True,
        mode="SINGLE_FRAME",
        samples_override=256,
        max_cu_budget=10.0,
    )

    assert manifest["job_name"] == "Hero_Scene"
    assert manifest["blend_header_major_minor"] == "5.0"
    assert manifest["samples"] == 256
    assert (drive_root / "jobs" / "Hero_Scene" / "render_job.json").is_file()
    assert (drive_root / "jobs" / "Hero_Scene" / "Hero Scene!.blend").is_file()
    assert (drive_root / "_scripts" / "render_runner.py").is_file()
    assert (drive_root / "_scripts" / "blend_version.py").is_file()

    # Second sync should detect unchanged scripts (0 copied)
    second_sync = prepare_and_sync.sync_colab_scripts(drive_root)
    assert second_sync == []


# ---------------------------------------------------------------------------
# 5. Notebook, Blender add-on, and MCP config syntax/schema validation
# ---------------------------------------------------------------------------


def test_colab_notebook_valid_json_and_python_syntax():
    nb_path = COLAB_DIR / "blender_cycles_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6

    for idx, cell in enumerate(code_cells, start=1):
        lines = [
            "" if line.lstrip().startswith("!") else line
            for line in cell["source"]
        ]
        ast.parse("".join(lines), filename=f"notebook_cell_{idx}.py")


def test_blender_scripts_parse_cleanly():
    for py_path in (
        COLAB_DIR / "cycles_gpu_config.py",
        WINDOWS_DIR / "blender_addon" / "colab_cycles_bridge.py",
    ):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        assert tree.body


def test_mcp_config_templates_valid():
    for cfg_name in ("gemini-cli-settings.json", "antigravity-mcp-config.json"):
        cfg_path = WINDOWS_DIR / "mcp_configs" / cfg_name
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        server = data["mcpServers"]["colab-mcp"]
        assert server["command"] == "uvx"
        assert "git+https://github.com/pary87/colab-mcp" in server["args"]
