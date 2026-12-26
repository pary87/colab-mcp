"""Blender headless Python script to enable Cycles GPU (OptiX/CUDA) and apply render overrides.

Invoked inside Blender across Blender 4.2 LTS through 5.x:
    blender -b scene.blend --python-exit-code 1 --python cycles_gpu_config.py -- \\
        --device-backend AUTO --samples 64 --res-percent 100
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import bpy  # type: ignore[import-not-found]


def parse_script_args() -> argparse.Namespace:
    """Parse arguments passed after '--' on the Blender command line."""
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Configure Cycles GPU rendering in headless Blender.")
    parser.add_argument(
        "--device-backend",
        choices=["AUTO", "OPTIX", "CUDA", "CPU"],
        default="AUTO",
        help="Cycles compute backend. AUTO prefers OPTIX, then falls back to CUDA.",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        default=False,
        help="Abort with exit code 1 if no GPU Cycles device can be activated.",
    )
    parser.add_argument(
        "--use-cpu-with-gpu",
        action="store_true",
        default=False,
        help="Keep CPU enabled alongside GPU (off by default to avoid Xeon bottlenecks on Colab).",
    )
    parser.add_argument("--samples", type=int, default=None, help="Override Cycles sample count.")
    parser.add_argument(
        "--res-percent",
        type=int,
        default=None,
        help="Override render resolution percentage (1-100+).",
    )
    parser.add_argument(
        "--denoiser",
        choices=["KEEP", "AUTO", "OPTIX", "OPENIMAGEDENOISE", "OFF"],
        default="KEEP",
        help="Cycles denoising mode.",
    )
    parser.add_argument(
        "--file-format",
        default=None,
        help="Override image format (e.g. PNG, OPEN_EXR, JPEG, TIFF).",
    )
    parser.add_argument("--camera", default=None, help="Override active camera object name.")
    parser.add_argument(
        "--persistent-data",
        dest="persistent_data",
        action="store_true",
        default=True,
        help="Keep static scene data loaded in GPU VRAM between frames.",
    )
    parser.add_argument(
        "--no-persistent-data",
        dest="persistent_data",
        action="store_false",
        help="Disable persistent VRAM data (useful if scene is near VRAM ceiling).",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        default=False,
        help="Print JSON scene inspection report and exit without modifying/rendering.",
    )
    return parser.parse_args(argv)


def find_missing_external_files() -> list[str]:
    """Check for unpacked external images/libraries that do not exist on this Linux machine."""
    missing: list[str] = []
    for img in bpy.data.images:
        if img.source not in {"FILE", "SEQUENCE", "MOVIE"}:
            continue
        if img.packed_file is not None:
            continue
        if not img.filepath:
            continue
        resolved = bpy.path.abspath(img.filepath)
        if not os.path.exists(resolved):
            missing.append(f"Image '{img.name}': {img.filepath}")

    for lib in bpy.data.libraries:
        if getattr(lib, "packed_file", None) is not None:
            continue
        resolved = bpy.path.abspath(lib.filepath)
        if not os.path.exists(resolved):
            missing.append(f"Library '{lib.name}': {lib.filepath}")

    return missing


def inspect_scene() -> dict:
    """Collect a structured report of the active .blend scene."""
    scene = bpy.context.scene
    render = scene.render
    ext_map = {
        "PNG": ".png",
        "JPEG": ".jpg",
        "OPEN_EXR": ".exr",
        "OPEN_EXR_MULTILAYER": ".exr",
        "TIFF": ".tif",
        "BMP": ".bmp",
        "WEBP": ".webp",
    }
    file_format = render.image_settings.file_format
    file_ext = ext_map.get(file_format, render.file_extension or ".png")

    report = {
        "blender_version": ".".join(str(v) for v in bpy.app.version),
        "scene_name": scene.name,
        "engine": render.engine,
        "camera": scene.camera.name if scene.camera else None,
        "frame_start": int(scene.frame_start),
        "frame_end": int(scene.frame_end),
        "frame_step": int(scene.frame_step),
        "fps": int(render.fps),
        "resolution_x": int(render.resolution_x),
        "resolution_y": int(render.resolution_y),
        "resolution_percentage": int(render.resolution_percentage),
        "cycles_samples": int(scene.cycles.samples) if hasattr(scene, "cycles") else None,
        "cycles_use_denoising": bool(scene.cycles.use_denoising) if hasattr(scene, "cycles") else None,
        "cycles_denoiser": str(scene.cycles.denoiser) if hasattr(scene, "cycles") else None,
        "file_format": file_format,
        "file_extension": file_ext,
        "total_images": len(bpy.data.images),
        "packed_images": sum(1 for img in bpy.data.images if img.packed_file is not None),
        "missing_external_files": find_missing_external_files(),
    }
    return report


def configure_cycles_devices(
    requested_backend: str,
    *,
    use_cpu_with_gpu: bool = False,
    require_gpu: bool = False,
) -> tuple[str, list[str]]:
    """Enable NVIDIA OPTIX or CUDA devices in Cycles preferences across Blender 4.2-5.x."""
    if requested_backend == "CPU":
        for scene in bpy.data.scenes:
            scene.render.engine = "CYCLES"
            scene.cycles.device = "CPU"
        return "CPU", ["CPU"]

    cycles_addon = bpy.context.preferences.addons.get("cycles")
    if cycles_addon is None:
        raise RuntimeError("Cycles add-on is not enabled in this Blender installation.")
    prefs = cycles_addon.preferences

    candidates = ["OPTIX", "CUDA"] if requested_backend == "AUTO" else [requested_backend]

    active_backend = "CPU"
    active_devices: list[str] = []

    for backend in candidates:
        try:
            prefs.compute_device_type = backend
            # Refresh devices (get_devices() populates prefs.devices in Blender 4.x and 5.x)
            prefs.get_devices()
        except Exception as exc:  # noqa: BLE001
            print(f"[COLAB-CYCLES] Backend {backend} unavailable: {exc}")
            continue

        gpu_devices = [dev for dev in prefs.devices if dev.type == backend]
        if not gpu_devices:
            print(f"[COLAB-CYCLES] No devices reported for backend {backend}.")
            continue

        for dev in prefs.devices:
            if dev.type == backend:
                dev.use = True
            elif dev.type == "CPU":
                dev.use = bool(use_cpu_with_gpu)
            else:
                dev.use = False

        active_backend = backend
        active_devices = [f"{dev.name} ({dev.type})" for dev in prefs.devices if dev.use]
        break

    if active_backend == "CPU" and require_gpu:
        raise RuntimeError(
            f"Requested Cycles GPU rendering (backend={requested_backend}), "
            "but no OPTIX or CUDA GPU devices were found by Blender."
        )

    for scene in bpy.data.scenes:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "GPU" if active_backend != "CPU" else "CPU"

    return active_backend, active_devices


def apply_overrides(args: argparse.Namespace, active_backend: str) -> None:
    """Apply optional per-run overrides (samples, resolution %, denoiser, camera, format)."""
    scene = bpy.context.scene
    render = scene.render
    cycles = scene.cycles

    if args.camera:
        cam_obj = bpy.data.objects.get(args.camera)
        if cam_obj is None or cam_obj.type != "CAMERA":
            raise ValueError(f"Camera {args.camera!r} not found in scene.")
        scene.camera = cam_obj

    if args.samples is not None:
        cycles.samples = int(args.samples)
        if hasattr(cycles, "use_adaptive_sampling") and args.samples <= 32:
            # For quick low-sample sanity checks, disable adaptive noise threshold overhead
            cycles.use_adaptive_sampling = False

    if args.res_percent is not None:
        render.resolution_percentage = int(args.res_percent)

    if args.file_format:
        render.image_settings.file_format = args.file_format

    if args.denoiser == "OFF":
        cycles.use_denoising = False
    elif args.denoiser != "KEEP":
        cycles.use_denoising = True
        if args.denoiser == "AUTO":
            cycles.denoiser = "OPTIX" if active_backend == "OPTIX" else "OPENIMAGEDENOISE"
        else:
            cycles.denoiser = args.denoiser

    if hasattr(render, "use_persistent_data"):
        render.use_persistent_data = bool(args.persistent_data)

    # Ensure image sequences overwrite atomically only when requested by runner
    render.use_overwrite = True
    render.use_placeholder = False


def main() -> None:
    args = parse_script_args()

    if args.inspect_only:
        report = inspect_scene()
        print("COLAB_SCENE_REPORT_JSON=" + json.dumps(report))
        return

    backend, devices = configure_cycles_devices(
        args.device_backend,
        use_cpu_with_gpu=args.use_cpu_with_gpu,
        require_gpu=args.require_gpu,
    )
    apply_overrides(args, backend)

    scene = bpy.context.scene
    render = scene.render
    w = int(render.resolution_x * render.resolution_percentage / 100)
    h = int(render.resolution_y * render.resolution_percentage / 100)
    print(
        f"[COLAB-CYCLES] Blender={'.'.join(map(str, bpy.app.version))} | "
        f"Backend={backend} | Devices={devices} | "
        f"Camera={scene.camera.name if scene.camera else 'NONE'} | "
        f"Res={w}x{h} ({render.resolution_percentage}%) | "
        f"Samples={scene.cycles.samples} | "
        f"Denoiser={'ON:' + scene.cycles.denoiser if scene.cycles.use_denoising else 'OFF'} | "
        f"PersistentData={getattr(render, 'use_persistent_data', False)}"
    )


if __name__ == "__main__":
    main()
