"""Colab GPU verification and headless Linux Blender installer with Drive caching."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request

from blend_version import (
    BlenderRelease,
    detect_blend_version,
    parse_version_string,
    resolve_linux_download,
)

logger = logging.getLogger(__name__)

# Community-measured approximate Colab Compute Units per hour (for budgeting only).
# Google does not publish fixed CU/hr rates; these estimates help avoid accidental burn.
ESTIMATED_CU_PER_HOUR: dict[str, float] = {
    "T4": 1.15,
    "L4": 1.60,
    "V100": 3.50,
    "A100-40GB": 5.40,
    "A100-80GB": 7.20,
    "G4": 10.50,
    "H100": 18.00,
}

HEADLESS_LINUX_PACKAGES: tuple[str, ...] = (
    "zstd",
    "libxkbcommon0",
    "libxi6",
    "libxrender1",
    "libxxf86vm1",
    "libxfixes3",
    "libgl1",
    "libsm6",
)


@dataclass(frozen=True)
class GPUInfo:
    """Detected NVIDIA GPU hardware and Cycles budgeting metadata."""

    name: str
    vram_mb: int
    driver_version: str
    tier: str
    estimated_cu_per_hour: float
    recommended_backend: str

    @property
    def vram_gb(self) -> float:
        return round(self.vram_mb / 1024.0, 1)


def classify_gpu(name: str, vram_mb: int) -> tuple[str, float, str]:
    """Classify an NVIDIA GPU name into a Colab tier, CU/hr estimate, and Cycles backend."""
    upper = name.upper()
    if "T4" in upper:
        return "T4", ESTIMATED_CU_PER_HOUR["T4"], "OPTIX"
    if "L4" in upper:
        return "L4", ESTIMATED_CU_PER_HOUR["L4"], "OPTIX"
    if "A100" in upper:
        if vram_mb >= 60000:
            return "A100-80GB", ESTIMATED_CU_PER_HOUR["A100-80GB"], "OPTIX"
        return "A100-40GB", ESTIMATED_CU_PER_HOUR["A100-40GB"], "OPTIX"
    if "H100" in upper:
        return "H100", ESTIMATED_CU_PER_HOUR["H100"], "OPTIX"
    if "RTX PRO 6000" in upper or "BLACKWELL" in upper or "G4" in upper:
        return "G4", ESTIMATED_CU_PER_HOUR["G4"], "OPTIX"
    if "V100" in upper:
        return "V100", ESTIMATED_CU_PER_HOUR["V100"], "CUDA"
    if any(token in upper for token in ("RTX", "ADA", "AMPERE", "TURING", "HOPPER")):
        return "NVIDIA-RTX", 2.0, "OPTIX"
    return "NVIDIA-GPU", 2.0, "CUDA"


def check_gpu(*, require_gpu: bool = True) -> GPUInfo | None:
    """Verify NVIDIA GPU availability via nvidia-smi and report tier/CU rate."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        if require_gpu:
            raise RuntimeError(
                "No NVIDIA GPU detected (nvidia-smi not found). "
                "In Colab, go to Runtime -> Change runtime type -> select T4, L4, or A100 GPU."
            )
        return None

    result = subprocess.run(
        [
            nvidia_smi,
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        if require_gpu:
            raise RuntimeError(
                f"nvidia-smi failed (rc={result.returncode}): {result.stderr.strip()}. "
                "Switch Colab to a GPU runtime before rendering."
            )
        return None

    first_line = result.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    name = parts[0]
    vram_mb = int(float(parts[1])) if len(parts) > 1 else 0
    driver = parts[2] if len(parts) > 2 else "unknown"
    tier, cu_rate, backend = classify_gpu(name, vram_mb)

    info = GPUInfo(
        name=name,
        vram_mb=vram_mb,
        driver_version=driver,
        tier=tier,
        estimated_cu_per_hour=cu_rate,
        recommended_backend=backend,
    )
    print(
        f"[GPU OK] {info.name} ({info.vram_gb} GB VRAM, driver {info.driver_version}) | "
        f"Tier={info.tier} | Est. ~{info.estimated_cu_per_hour:.2f} CU/hr | "
        f"Recommended Cycles backend={info.recommended_backend}"
    )
    return info


def ensure_linux_deps(*, quiet: bool = True) -> None:
    """Install minimal Linux headless libraries (and zstd) when running as root on Debian/Ubuntu."""
    if not sys.platform.startswith("linux"):
        return
    if os.geteuid() != 0 or not shutil.which("apt-get"):
        return

    # Quick check: skip apt-get if zstd and libgl1/libxkbcommon0 are already present
    dpkg_check = subprocess.run(
        ["dpkg", "-s", *HEADLESS_LINUX_PACKAGES],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if dpkg_check.returncode == 0:
        return

    print("[SETUP] Installing minimal headless Linux dependencies for Blender...")
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    stdout = subprocess.DEVNULL if quiet else None
    subprocess.run(["apt-get", "update", "-qq"], env=env, stdout=stdout, check=False)
    subprocess.run(
        ["apt-get", "install", "-y", "-qq", *HEADLESS_LINUX_PACKAGES],
        env=env,
        stdout=stdout,
        check=False,
    )


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 1 MB chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_expected_sha256(release: BlenderRelease, timeout: int = 20) -> str | None:
    """Fetch expected SHA-256 checksum for release.filename from Blender's .sha256 manifest."""
    if not release.sha256_url:
        return None
    try:
        req = urllib.request.Request(
            release.sha256_url,
            headers={"User-Agent": "colab-mcp-blender-cycles/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError) as exc:
        logger.warning("Could not fetch checksum file %s: %s", release.sha256_url, exc)
        return None

    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1].lstrip("*") == release.filename:
            return parts[0].lower()
    return None


def _download_file(url: str, dest_path: Path) -> None:
    """Download URL atomically to dest_path with simple progress reporting."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "colab-mcp-blender-cycles/1.0"},
    )
    print(f"[DOWNLOAD] {url}")
    with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        last_pct = -10
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                if pct >= last_pct + 20:
                    print(
                        f"  ... {pct}% ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)"
                    )
                    last_pct = pct
    os.replace(tmp_path, dest_path)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _extract_tarball(archive_path: Path, install_root: Path) -> None:
    install_root.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] Unpacking {archive_path.name} -> {install_root}")
    # Prefer native `tar` when available because it is much faster on Colab SSDs
    tar_bin = shutil.which("tar")
    if tar_bin:
        subprocess.run(
            [tar_bin, "-xf", str(archive_path), "-C", str(install_root)],
            check=True,
        )
    else:
        with tarfile.open(archive_path, "r:xz") as tf:
            tf.extractall(path=install_root)


def ensure_blender(
    blend_path: str | Path | None = None,
    *,
    version_override: str | None = None,
    drive_cache_dir: str | Path | None = "/content/drive/MyDrive/BlenderRender/_cache/blender",
    install_root: str | Path = "/content/blender",
    verify_sha256: bool = True,
    install_linux_deps: bool = True,
) -> Path:
    """Ensure headless Linux Blender matching the .blend file (or override) is installed.

    Caches the downloaded ``.tar.xz`` archive in Google Drive (when mounted) so subsequent
    Colab sessions copy from Drive instead of re-downloading ~380 MB from blender.org.
    """
    if install_linux_deps:
        ensure_linux_deps()

    if version_override:
        major, minor, patch = parse_version_string(version_override)
        print(f"[VERSION] Using explicit override: Blender {version_override}")
    elif blend_path is not None:
        vinfo = detect_blend_version(blend_path)
        major, minor, patch = vinfo.major, vinfo.minor, vinfo.patch
        print(
            f"[VERSION] Auto-detected Blender {vinfo.exact_version or vinfo.major_minor} "
            f"(format={vinfo.header_format}, compression={vinfo.compression}, source={vinfo.source})"
        )
    else:
        raise ValueError("Provide either blend_path or version_override.")

    release = resolve_linux_download(major, minor, patch)
    install_dir = Path(install_root)
    blender_bin = install_dir / release.folder_name / "blender"

    if blender_bin.is_file():
        print(f"[BLENDER READY] Using already-installed {blender_bin}")
        return blender_bin

    local_archive = install_dir / release.filename
    cache_archive: Path | None = None
    if drive_cache_dir is not None:
        cache_root = Path(drive_cache_dir)
        # Only use Drive cache if Drive is actually mounted (or parent exists)
        if cache_root.exists() or Path("/content/drive/MyDrive").exists():
            cache_archive = cache_root / release.filename

    expected_sha = fetch_expected_sha256(release) if verify_sha256 else None

    # 1. Try restoring tarball from Google Drive cache
    if cache_archive is not None and cache_archive.is_file():
        print(f"[CACHE HIT] Copying cached {cache_archive.name} from Google Drive...")
        _atomic_copy(cache_archive, local_archive)
        if expected_sha:
            actual = compute_sha256(local_archive)
            if actual != expected_sha:
                print(
                    "[CACHE WARN] Cached tarball SHA-256 mismatch; re-downloading fresh copy."
                )
                local_archive.unlink(missing_ok=True)
            else:
                print(f"[VERIFY OK] SHA-256 matched ({actual[:12]}...)")

    # 2. Download from official Blender mirror if not locally available
    if not local_archive.is_file():
        _download_file(release.download_url, local_archive)
        if expected_sha:
            actual = compute_sha256(local_archive)
            if actual != expected_sha:
                local_archive.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA-256 verification failed for {release.filename}: "
                    f"expected {expected_sha}, got {actual}"
                )
            print(f"[VERIFY OK] SHA-256 matched ({actual[:12]}...)")

        # Save to Google Drive cache for future sessions
        if cache_archive is not None:
            try:
                print(f"[CACHE SAVE] Caching {release.filename} to Google Drive...")
                _atomic_copy(local_archive, cache_archive)
            except OSError as exc:
                logger.warning("Could not write Blender archive to Drive cache: %s", exc)

    _extract_tarball(local_archive, install_dir)

    # Free local Colab SSD space now that tarball is extracted (Drive cache still holds it)
    local_archive.unlink(missing_ok=True)

    if not blender_bin.is_file():
        raise RuntimeError(f"Expected Blender executable not found at {blender_bin}")

    ver_out = subprocess.run(
        [str(blender_bin), "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    first_line = ver_out.stdout.strip().splitlines()[0] if ver_out.stdout else release.version
    print(f"[BLENDER READY] {first_line} at {blender_bin}")
    return blender_bin


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Verify Colab GPU and install matching headless Linux Blender."
    )
    parser.add_argument("--blend", help="Path to .blend file for auto version detection")
    parser.add_argument("--version", help="Explicit Blender version override (e.g. 4.5.3 or 5.0)")
    parser.add_argument(
        "--cache-dir",
        default="/content/drive/MyDrive/BlenderRender/_cache/blender",
        help="Google Drive directory to cache Blender tarballs",
    )
    parser.add_argument("--allow-cpu", action="store_true", help="Do not fail if no GPU found")
    args = parser.parse_args()

    check_gpu(require_gpu=not args.allow_cpu)
    bin_path = ensure_blender(
        blend_path=args.blend,
        version_override=args.version,
        drive_cache_dir=args.cache_dir,
    )
    print(f"BLENDER_BIN={bin_path}")
