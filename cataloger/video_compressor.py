import math
import os
import shutil
import subprocess
import tempfile


def is_ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _probe_duration_seconds(input_path: str) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        input_path,
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return max(float(out), 1.0)


def compress_for_whatsapp(
    video_bytes: bytes,
    filename: str = "video.mp4",
    target_mb: float = 15.0,
    max_height: int = 1080,
) -> tuple[bytes, str]:
    """Compress video to fit WhatsApp sharing while preserving quality."""
    if not is_ffmpeg_available():
        raise RuntimeError("ffmpeg / ffprobe not found on PATH.")

    ext = os.path.splitext(filename)[1].lower() or ".mp4"
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, f"input{ext}")
        out_path = os.path.join(tmpdir, "whatsapp_ready.mp4")

        with open(in_path, "wb") as f:
            f.write(video_bytes)

        duration = _probe_duration_seconds(in_path)
        audio_kbps = 96
        target_total_kbps = max(250, (target_mb * 8192.0) / duration)
        video_kbps = max(180, int(target_total_kbps - audio_kbps))

        vf_filter = f"scale=-2:'min({max_height},ih)'"

        # Two-pass H.264 for accurate file-size targeting without blocky artifacts
        passlog = os.path.join(tmpdir, "ffmpeg2pass")
        null_sink = "NUL" if os.name == "nt" else "/dev/null"

        pass1 = [
            "ffmpeg",
            "-y",
            "-i",
            in_path,
            "-vf",
            vf_filter,
            "-c:v",
            "libx264",
            "-b:v",
            f"{video_kbps}k",
            "-maxrate",
            f"{int(video_kbps * 1.25)}k",
            "-bufsize",
            f"{int(video_kbps * 2)}k",
            "-preset",
            "medium",
            "-pass",
            "1",
            "-passlogfile",
            passlog,
            "-an",
            "-f",
            "mp4",
            null_sink,
        ]
        subprocess.run(pass1, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        pass2 = [
            "ffmpeg",
            "-y",
            "-i",
            in_path,
            "-vf",
            vf_filter,
            "-c:v",
            "libx264",
            "-b:v",
            f"{video_kbps}k",
            "-maxrate",
            f"{int(video_kbps * 1.25)}k",
            "-bufsize",
            f"{int(video_kbps * 2)}k",
            "-preset",
            "medium",
            "-pass",
            "2",
            "-passlogfile",
            passlog,
            "-c:a",
            "aac",
            "-b:a",
            f"{audio_kbps}k",
            "-movflags",
            "+faststart",
            out_path,
        ]
        subprocess.run(pass2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        with open(out_path, "rb") as f:
            compressed = f.read()

    stem = os.path.splitext(filename)[0] or "video"
    return compressed, f"{stem}_whatsapp.mp4"
