"""Controlled video degradation utilities using ffmpeg (for robustness experiments)."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict


@dataclass(frozen=True)
class DegradationSpec:
    """Defines one reproducible video degradation condition."""

    name: str
    description: str
    vf_filter: str | None
    crf: int
    preset: str = "veryfast"


# Standard controlled degradation suite aligned with Section 7.6 of the proposal
DEGRADATIONS: Dict[str, DegradationSpec] = {
    "clean": DegradationSpec(
        name="clean",
        description="Original FF++ C23 video (no added degradation)",
        vf_filter=None,
        crf=23,
    ),
    "comp_crf36": DegradationSpec(
        name="comp_crf36",
        description="Moderate-heavy H.264 re-compression (CRF 36)",
        vf_filter=None,
        crf=36,
    ),
    "comp_crf42": DegradationSpec(
        name="comp_crf42",
        description="Severe H.264 re-compression (CRF 42)",
        vf_filter=None,
        crf=42,
    ),
    "blur_mod": DegradationSpec(
        name="blur_mod",
        description="Moderate Gaussian blur (sigma=2.0)",
        vf_filter="gblur=sigma=2.0",
        crf=23,
    ),
    "blur_sev": DegradationSpec(
        name="blur_sev",
        description="Strong Gaussian blur (sigma=4.0)",
        vf_filter="gblur=sigma=4.0",
        crf=23,
    ),
    "lowres_sev": DegradationSpec(
        name="lowres_sev",
        description="Downscaled spatial resolution (0.25x width and height)",
        vf_filter="scale=trunc(iw*0.25/2)*2:trunc(ih*0.25/2)*2",
        crf=23,
    ),
    "dark_sev": DegradationSpec(
        name="dark_sev",
        description="Severe low-light darkening (0.28x luminance)",
        vf_filter="lutyuv=y='clip(val*0.28,0,255)'",
        crf=23,
    ),
}


def degrade_video(
    src_path: str | Path,
    dst_path: str | Path,
    spec_name: str,
    threads: int = 1,
    overwrite: bool = False,
) -> Path:
    """Apply a named DegradationSpec to src_path and save an MP4 at dst_path."""
    if spec_name not in DEGRADATIONS:
        raise ValueError(f"Unknown degradation '{spec_name}'. Choices: {list(DEGRADATIONS)}")

    src = Path(src_path)
    dst = Path(dst_path)
    if spec_name == "clean":
        return src

    if dst.exists() and dst.stat().st_size > 0 and not overwrite:
        return dst

    spec = DEGRADATIONS[spec_name]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(".tmp.mp4")

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-threads",
        str(threads),
        "-i",
        str(src),
    ]
    if spec.vf_filter:
        cmd.extend(["-vf", spec.vf_filter])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            spec.preset,
            "-crf",
            str(spec.crf),
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(tmp_dst),
        ]
    )

    env = os.environ.copy()
    local_lib = Path.home() / ".local" / "lib"
    if local_lib.exists():
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        if str(local_lib) not in cur_ld:
            env["LD_LIBRARY_PATH"] = f"{local_lib}:{cur_ld}" if cur_ld else str(local_lib)

    subprocess.run(cmd, check=True, env=env)
    os.replace(tmp_dst, dst)
    return dst
