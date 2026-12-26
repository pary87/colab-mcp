"""Resumable headless Cycles GPU render orchestrator with Compute Unit hygiene.

Features:
- Preflight scene inspection (warns/aborts on missing unpacked textures or missing camera).
- 1-frame low-sample sanity check with wall-time, full-batch ETA, and CU cost projection.
- Resumable animation rendering: skips valid completed frames using size + magic-byte checks.
- Atomic Google Drive writes: renders to fast local SSD first, verifies image integrity,
  then copies via ``.tmp`` -> ``os.replace`` into Google Drive.
- Time and Compute Unit budget guardrails (stops cleanly between frames).
- Safe Colab shutdown helper: flushes Google Drive before calling ``runtime.unassign()``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CYCLES_CONFIG_SCRIPT = SCRIPT_DIR / "cycles_gpu_config.py"

IMAGE_MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".exr": (b"v/1\x01",),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".tiff": (b"II*\x00", b"MM\x00*"),
    ".bmp": (b"BM",),
    ".webp": (b"RIFF",),
}

FORMAT_TO_EXT: dict[str, str] = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "OPEN_EXR": ".exr",
    "OPEN_EXR_MULTILAYER": ".exr",
    "TIFF": ".tif",
    "BMP": ".bmp",
    "WEBP": ".webp",
}


@dataclass
class SceneReport:
    blender_version: str
    scene_name: str
    engine: str
    camera: str | None
    frame_start: int
    frame_end: int
    frame_step: int
    fps: int
    resolution_x: int
    resolution_y: int
    resolution_percentage: int
    cycles_samples: int | None
    cycles_use_denoising: bool | None
    cycles_denoiser: str | None
    file_format: str
    file_extension: str
    total_images: int
    packed_images: int
    missing_external_files: list[str] = field(default_factory=list)


@dataclass
class SanityCheckResult:
    frame: int
    output_path: str
    elapsed_seconds: float
    sanity_samples: int
    sanity_res_percent: int
    target_samples: int
    target_res_percent: int
    estimated_full_frame_seconds: float
    total_target_frames: int
    estimated_batch_minutes: float
    estimated_cu_cost: float


@dataclass
class BatchRenderSummary:
    blend_file: str
    output_dir: str
    total_requested_frames: int
    skipped_existing_frames: int
    rendered_frames: int
    failed_frames: list[int]
    elapsed_seconds: float
    estimated_cu_used: float
    stopped_early_reason: str | None = None
    mp4_path: str | None = None


def resolve_frame_list(
    frame_start: int,
    frame_end: int,
    frame_step: int = 1,
    explicit_frames: list[int] | None = None,
) -> list[int]:
    """Return sorted deduplicated list of frame numbers to render."""
    if explicit_frames is not None:
        return sorted(set(int(f) for f in explicit_frames))
    if frame_step < 1:
        raise ValueError(f"frame_step must be >= 1, got {frame_step}")
    if frame_end < frame_start:
        raise ValueError(
            f"frame_end ({frame_end}) must be >= frame_start ({frame_start})"
        )
    return list(range(int(frame_start), int(frame_end) + 1, int(frame_step)))


def frame_output_path(
    output_dir: str | Path,
    frame_prefix: str,
    frame_number: int,
    extension: str,
    digits: int = 4,
) -> Path:
    """Compute canonical output frame path (matches Blender's #### padding)."""
    ext = extension if extension.startswith(".") else f".{extension}"
    return Path(output_dir) / f"{frame_prefix}{frame_number:0{digits}d}{ext}"


def is_valid_rendered_frame(path: str | Path, *, min_bytes: int = 256) -> bool:
    """Verify a rendered frame exists, meets minimum size, and has valid image magic bytes."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        size = p.stat().st_size
        if size < min_bytes:
            return False
        signatures = IMAGE_MAGIC_SIGNATURES.get(p.suffix.lower())
        if not signatures:
            return True
        with p.open("rb") as fh:
            head = fh.read(16)
        return any(head.startswith(sig) for sig in signatures)
    except OSError:
        return False


def atomic_copy_to_drive(local_file: Path, drive_dest: Path) -> Path:
    """Copy a completed local frame into Google Drive atomically (.tmp -> os.replace)."""
    drive_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = drive_dest.with_name(f".{drive_dest.name}.tmp")
    shutil.copy2(local_file, tmp_dest)
    os.replace(tmp_dest, drive_dest)
    return drive_dest


def inspect_scene(
    blender_bin: str | Path,
    blend_path: str | Path,
    *,
    config_script: str | Path = DEFAULT_CYCLES_CONFIG_SCRIPT,
) -> SceneReport:
    """Inspect .blend metadata without rendering (camera, frame range, missing files)."""
    cmd = [
        str(blender_bin),
        "-b",
        str(blend_path),
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(config_script),
        "--",
        "--inspect-only",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender scene inspection failed (rc={proc.returncode}):\n"
            f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
        )

    prefix = "COLAB_SCENE_REPORT_JSON="
    for line in proc.stdout.splitlines():
        if line.startswith(prefix):
            payload = json.loads(line[len(prefix) :])
            return SceneReport(**payload)

    raise RuntimeError(
        "Blender inspection did not emit COLAB_SCENE_REPORT_JSON.\n"
        f"Output tail:\n{proc.stdout[-1500:]}"
    )


def _run_blender_frames(
    blender_bin: str | Path,
    blend_path: str | Path,
    frame_numbers: list[int],
    local_output_pattern: str,
    *,
    config_script: Path,
    device_backend: str = "AUTO",
    require_gpu: bool = True,
    samples: int | None = None,
    res_percent: int | None = None,
    denoiser: str = "KEEP",
    file_format: str | None = None,
    camera: str | None = None,
    persistent_data: bool = True,
    verbose: bool = False,
) -> float:
    """Invoke headless Blender to render one or more frames in a single process.

    Passing multiple frames via ``-f 1,2,3`` lets Blender keep geometry/BVH loaded in
    GPU VRAM via ``use_persistent_data`` across the chunk, while keeping chunks small
    enough for frequent atomic Google Drive checkpoints and CU budget checks.
    """
    frame_spec = ",".join(str(int(f)) for f in frame_numbers)
    cmd = [
        str(blender_bin),
        "-b",
        str(blend_path),
        "-noaudio",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(config_script),
        "-o",
        local_output_pattern,
        "-f",
        frame_spec,
        "--",
        "--device-backend",
        device_backend,
        "--denoiser",
        denoiser,
    ]
    if require_gpu:
        cmd.append("--require-gpu")
    if samples is not None:
        cmd.extend(["--samples", str(samples)])
    if res_percent is not None:
        cmd.extend(["--res-percent", str(res_percent)])
    if file_format:
        cmd.extend(["--file-format", file_format])
    if camera:
        cmd.extend(["--camera", camera])
    if not persistent_data:
        cmd.append("--no-persistent-data")

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        capture_output=not verbose,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        tail = ""
        if not verbose:
            tail = f"\nSTDOUT tail:\n{proc.stdout[-1500:]}\nSTDERR tail:\n{proc.stderr[-1500:]}"
        raise RuntimeError(
            f"Blender render failed on frames {frame_spec} (rc={proc.returncode}).{tail}"
        )
    return elapsed


def estimate_full_frame_seconds(
    sanity_seconds: float,
    sanity_samples: int,
    sanity_res_percent: int,
    target_samples: int,
    target_res_percent: int,
    *,
    startup_overhead_seconds: float = 4.0,
) -> float:
    """Roughly extrapolate full-quality single-frame render time from a sanity frame."""
    pure_render = max(0.5, sanity_seconds - startup_overhead_seconds)
    sample_ratio = max(1.0, target_samples / max(1, sanity_samples))
    pixel_ratio = max(
        1.0,
        (target_res_percent / max(1, sanity_res_percent)) ** 2,
    )
    return startup_overhead_seconds + pure_render * sample_ratio * pixel_ratio


def run_sanity_check(
    blender_bin: str | Path,
    blend_path: str | Path,
    output_dir: str | Path,
    *,
    frame: int | None = None,
    sanity_samples: int = 16,
    sanity_res_percent: int = 50,
    target_samples: int | None = None,
    target_res_percent: int | None = None,
    target_frame_count: int | None = None,
    estimated_cu_per_hour: float = 1.60,
    device_backend: str = "AUTO",
    require_gpu: bool = True,
    camera: str | None = None,
    file_format: str | None = None,
    config_script: str | Path = DEFAULT_CYCLES_CONFIG_SCRIPT,
    local_tmp_dir: str | Path = "/content/render_tmp/sanity",
    fail_on_missing_textures: bool = True,
) -> SanityCheckResult:
    """Run a quick 1-frame low-sample sanity render and project full-batch CU cost."""
    report = inspect_scene(blender_bin, blend_path, config_script=config_script)
    print(
        f"[PREFLIGHT] Scene='{report.scene_name}' | Camera={report.camera} | "
        f"Frames={report.frame_start}..{report.frame_end} (step {report.frame_step}) | "
        f"Res={report.resolution_x}x{report.resolution_y} ({report.resolution_percentage}%) | "
        f"Samples={report.cycles_samples} | Images={report.packed_images}/{report.total_images} packed"
    )

    if not (camera or report.camera):
        raise RuntimeError("No active camera found in scene. Set a camera before rendering.")

    if report.missing_external_files:
        msg = "Missing unpacked external assets detected (would render pink/broken):\n  - " + "\n  - ".join(
            report.missing_external_files
        )
        if fail_on_missing_textures:
            raise RuntimeError(msg)
        print(f"[WARNING] {msg}")

    chosen_frame = frame if frame is not None else report.frame_start
    ext = FORMAT_TO_EXT.get(file_format, report.file_extension) if file_format else report.file_extension

    tmp_dir = Path(local_tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_pattern = str(tmp_dir / "sanity_####")
    local_frame = frame_output_path(tmp_dir, "sanity_", chosen_frame, ext)
    local_frame.unlink(missing_ok=True)

    print(
        f"[SANITY CHECK] Rendering frame {chosen_frame} at {sanity_samples} samples, "
        f"{sanity_res_percent}% resolution..."
    )
    elapsed = _run_blender_frames(
        blender_bin,
        blend_path,
        [chosen_frame],
        local_pattern,
        config_script=Path(config_script),
        device_backend=device_backend,
        require_gpu=require_gpu,
        samples=sanity_samples,
        res_percent=sanity_res_percent,
        denoiser="AUTO",
        file_format=file_format,
        camera=camera,
        persistent_data=False,
    )

    if not is_valid_rendered_frame(local_frame):
        raise RuntimeError(f"Sanity frame was not written or appears corrupt: {local_frame}")

    sanity_dest = frame_output_path(Path(output_dir) / "_sanity", "sanity_", chosen_frame, ext)
    atomic_copy_to_drive(local_frame, sanity_dest)

    eff_target_samples = target_samples or report.cycles_samples or 128
    eff_target_res = target_res_percent or report.resolution_percentage or 100
    eff_frame_count = (
        target_frame_count
        if target_frame_count is not None
        else len(resolve_frame_list(report.frame_start, report.frame_end, report.frame_step))
    )

    est_frame_sec = estimate_full_frame_seconds(
        elapsed,
        sanity_samples,
        sanity_res_percent,
        eff_target_samples,
        eff_target_res,
    )
    est_batch_min = (est_frame_sec * eff_frame_count) / 60.0
    est_cu = (est_batch_min / 60.0) * estimated_cu_per_hour

    result = SanityCheckResult(
        frame=chosen_frame,
        output_path=str(sanity_dest),
        elapsed_seconds=round(elapsed, 2),
        sanity_samples=sanity_samples,
        sanity_res_percent=sanity_res_percent,
        target_samples=eff_target_samples,
        target_res_percent=eff_target_res,
        estimated_full_frame_seconds=round(est_frame_sec, 1),
        total_target_frames=eff_frame_count,
        estimated_batch_minutes=round(est_batch_min, 1),
        estimated_cu_cost=round(est_cu, 2),
    )

    print(
        f"[SANITY OK] Saved {sanity_dest} in {result.elapsed_seconds:.1f}s | "
        f"Rough full-quality estimate: ~{result.estimated_full_frame_seconds:.0f}s/frame, "
        f"~{result.estimated_batch_minutes:.1f} min for {result.total_target_frames} frame(s), "
        f"~{result.estimated_cu_cost:.2f} CU (@ {estimated_cu_per_hour:.2f} CU/hr)"
    )
    return result


def assemble_mp4(
    output_dir: str | Path,
    frame_prefix: str,
    extension: str,
    fps: int,
    start_frame: int,
    mp4_name: str = "preview.mp4",
) -> Path | None:
    """Optionally encode rendered PNG/JPEG sequence into an H.264 MP4 preview via ffmpeg."""
    if extension.lower() not in {".png", ".jpg", ".jpeg"}:
        return None
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("[MP4] ffmpeg not installed; skipping MP4 preview assembly.")
        return None

    out_dir = Path(output_dir)
    input_pattern = str(out_dir / f"{frame_prefix}%04d{extension}")
    local_mp4 = Path("/content/render_tmp") / mp4_name
    local_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-framerate",
        str(fps),
        "-start_number",
        str(start_frame),
        "-i",
        input_pattern,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        str(local_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not local_mp4.is_file():
        print(f"[MP4 WARN] ffmpeg failed (rc={proc.returncode}); frames are still safely saved.")
        return None

    drive_mp4 = atomic_copy_to_drive(local_mp4, out_dir / mp4_name)
    local_mp4.unlink(missing_ok=True)
    print(f"[MP4 OK] Assembled preview video -> {drive_mp4}")
    return drive_mp4


def run_batch_render(
    blender_bin: str | Path,
    blend_path: str | Path,
    output_dir: str | Path,
    *,
    frame_start: int | None = None,
    frame_end: int | None = None,
    frame_step: int = 1,
    explicit_frames: list[int] | None = None,
    frame_prefix: str = "frame_",
    samples: int | None = None,
    res_percent: int | None = None,
    denoiser: str = "KEEP",
    file_format: str | None = None,
    camera: str | None = None,
    device_backend: str = "AUTO",
    require_gpu: bool = True,
    persistent_data: bool = True,
    chunk_size: int = 5,
    skip_existing: bool = True,
    max_runtime_minutes: float | None = None,
    max_cu_budget: float | None = None,
    estimated_cu_per_hour: float = 1.60,
    make_mp4: bool = False,
    config_script: str | Path = DEFAULT_CYCLES_CONFIG_SCRIPT,
    local_tmp_dir: str | Path = "/content/render_tmp/batch",
    verbose_blender: bool = False,
) -> BatchRenderSummary:
    """Render single frame or resumable multi-frame animation with atomic Drive sync."""
    report = inspect_scene(blender_bin, blend_path, config_script=config_script)
    f_start = frame_start if frame_start is not None else report.frame_start
    f_end = frame_end if frame_end is not None else report.frame_end
    f_step = frame_step if frame_step is not None else report.frame_step
    frames = resolve_frame_list(f_start, f_end, f_step, explicit_frames=explicit_frames)

    ext = FORMAT_TO_EXT.get(file_format, report.file_extension) if file_format else report.file_extension
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(local_tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_pattern = str(tmp_dir / f"{frame_prefix}####")

    pending_frames: list[int] = []
    skipped = 0
    for f in frames:
        dest = frame_output_path(out_dir, frame_prefix, f, ext)
        if skip_existing and is_valid_rendered_frame(dest):
            skipped += 1
        else:
            pending_frames.append(f)

    eff_chunk = max(1, int(chunk_size))
    print(
        f"[BATCH] Total={len(frames)} frame(s) | Already done (skipped)={skipped} | "
        f"Remaining={len(pending_frames)} | ChunkSize={eff_chunk} | Output={out_dir}"
    )

    batch_start = time.monotonic()
    rendered_count = 0
    failed_frames: list[int] = []
    processed_count = 0
    stopped_reason: str | None = None

    for chunk_start in range(0, len(pending_frames), eff_chunk):
        chunk = pending_frames[chunk_start : chunk_start + eff_chunk]
        elapsed_min = (time.monotonic() - batch_start) / 60.0
        est_cu_now = (elapsed_min / 60.0) * estimated_cu_per_hour

        if max_runtime_minutes is not None and elapsed_min >= max_runtime_minutes:
            stopped_reason = f"Reached max_runtime_minutes guard ({max_runtime_minutes} min)."
            print(f"[GUARD STOP] {stopped_reason}")
            break
        if max_cu_budget is not None and est_cu_now >= max_cu_budget:
            stopped_reason = f"Reached max_cu_budget guard (~{est_cu_now:.2f} / {max_cu_budget:.2f} CU)."
            print(f"[GUARD STOP] {stopped_reason}")
            break

        for f in chunk:
            frame_output_path(tmp_dir, frame_prefix, f, ext).unlink(missing_ok=True)

        chunk_error: Exception | None = None
        chunk_t0 = time.monotonic()
        try:
            _run_blender_frames(
                blender_bin,
                blend_path,
                chunk,
                local_pattern,
                config_script=Path(config_script),
                device_backend=device_backend,
                require_gpu=require_gpu,
                samples=samples,
                res_percent=res_percent,
                denoiser=denoiser,
                file_format=file_format,
                camera=camera,
                persistent_data=persistent_data,
                verbose=verbose_blender,
            )
        except Exception as exc:  # noqa: BLE001
            chunk_error = exc
        chunk_dur = time.monotonic() - chunk_t0

        # Validate & atomically copy every valid frame produced in this chunk (rescues partial chunks!)
        chunk_saved = 0
        for f in chunk:
            local_frame = frame_output_path(tmp_dir, frame_prefix, f, ext)
            if is_valid_rendered_frame(local_frame):
                drive_dest = frame_output_path(out_dir, frame_prefix, f, ext)
                atomic_copy_to_drive(local_frame, drive_dest)
                local_frame.unlink(missing_ok=True)
                rendered_count += 1
                chunk_saved += 1
            else:
                failed_frames.append(f)

        processed_count += len(chunk)
        total_elapsed_now = time.monotonic() - batch_start
        avg_sec = total_elapsed_now / max(1, rendered_count)
        remaining = len(pending_frames) - processed_count
        eta_min = (remaining * avg_sec) / 60.0
        cu_used = (total_elapsed_now / 3600.0) * estimated_cu_per_hour

        if chunk_error is not None:
            print(
                f"  [CHUNK WARN] Frames {chunk[0]}..{chunk[-1]} errored after {chunk_dur:.1f}s "
                f"(rescued {chunk_saved}/{len(chunk)} frames): {chunk_error}"
            )
        else:
            label = f"{chunk[0]:04d}" if len(chunk) == 1 else f"{chunk[0]:04d}..{chunk[-1]:04d}"
            print(
                f"  [{processed_count}/{len(pending_frames)}] Frames {label} synced "
                f"({chunk_dur:.1f}s chunk | avg {avg_sec:.1f}s/frame | "
                f"ETA {eta_min:.1f}m | ~{cu_used:.2f} CU)"
            )

    total_elapsed = time.monotonic() - batch_start
    total_cu = (total_elapsed / 3600.0) * estimated_cu_per_hour

    mp4_path: Path | None = None
    if make_mp4 and len(frames) > 1 and not failed_frames and stopped_reason is None:
        mp4_path = assemble_mp4(
            out_dir,
            frame_prefix=frame_prefix,
            extension=ext,
            fps=report.fps,
            start_frame=frames[0],
        )

    summary = BatchRenderSummary(
        blend_file=str(blend_path),
        output_dir=str(out_dir),
        total_requested_frames=len(frames),
        skipped_existing_frames=skipped,
        rendered_frames=rendered_count,
        failed_frames=failed_frames,
        elapsed_seconds=round(total_elapsed, 2),
        estimated_cu_used=round(total_cu, 3),
        stopped_early_reason=stopped_reason,
        mp4_path=str(mp4_path) if mp4_path else None,
    )

    summary_path = out_dir / "render_summary.json"
    tmp_summary = out_dir / ".render_summary.json.tmp"
    tmp_summary.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    os.replace(tmp_summary, summary_path)

    print(
        f"[BATCH DONE] Rendered={rendered_count}, Skipped={skipped}, Failed={len(failed_frames)} | "
        f"Wall={total_elapsed / 60.0:.1f} min | Est. CU=~{total_cu:.2f}"
    )
    return summary


def safe_shutdown_colab(
    *,
    flush_drive: bool = True,
    unassign: bool = True,
    grace_seconds: int = 10,
) -> None:
    """Flush pending Google Drive writes and release the Colab GPU runtime to stop CU burn."""
    if flush_drive:
        try:
            from google.colab import drive  # type: ignore[import-not-found]

            print("[HYGIENE] Flushing and unmounting Google Drive to guarantee frame persistence...")
            drive.flush_and_unmount()
        except ImportError:
            print("[HYGIENE] Not running inside Google Colab; skipping drive.flush_and_unmount().")
        except Exception as exc:  # noqa: BLE001
            print(f"[HYGIENE WARN] drive.flush_and_unmount() reported: {exc}")

    if unassign:
        if grace_seconds > 0:
            print(
                f"[HYGIENE] Unassigning Colab GPU runtime in {grace_seconds}s "
                "(interrupt cell now to keep runtime alive)..."
            )
            time.sleep(grace_seconds)
        try:
            from google.colab import runtime  # type: ignore[import-not-found]

            print("[HYGIENE] Calling runtime.unassign() — stopping Compute Unit burn now.")
            runtime.unassign()
        except ImportError:
            print("[HYGIENE] Not running inside Google Colab; skipping runtime.unassign().")
