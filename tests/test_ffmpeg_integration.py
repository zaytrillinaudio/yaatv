from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import wave
from io import StringIO
from pathlib import Path

import pytest
from PIL import Image

from yaatv.cli import run
from yaatv.ffmpeg.command import YAATV_PROVENANCE
from yaatv.ffmpeg.runner import probe_output, verify_output_stats

pytestmark = pytest.mark.integration


def test_cli_encodes_valid_mp4_with_ffmpeg(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _require_ffmpeg_tools()

    audio_path = tmp_path / "tone.wav"
    image_path = tmp_path / "cover.jpg"
    output_path = tmp_path / "output.mp4"

    _write_sine_wave(audio_path)
    Image.new("RGB", (320, 240), (24, 84, 128)).save(image_path, "JPEG")

    stderr = StringIO()
    exit_code = run(
        [
            "--audio",
            str(audio_path),
            "--image",
            str(image_path),
            "--output",
            str(output_path),
            "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert f"Created {output_path}" in stderr.getvalue()
    assert "Verified: 1920x1080" in stderr.getvalue()
    assert "AAC 48kHz" in stderr.getvalue()
    assert "File:" in stderr.getvalue()

    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1920, 1080), max_duration=3)


def test_cli_converts_rgb_artwork_to_bt709_limited_values(tmp_path: Path) -> None:
    ffmpeg, _ = _require_ffmpeg_tools()

    audio_path = tmp_path / "tone.wav"
    image_path = tmp_path / "red.png"
    output_path = tmp_path / "red-output.mp4"

    _write_sine_wave(audio_path)
    Image.new("RGB", (160, 90), (255, 0, 0)).save(image_path, "PNG")

    stderr = StringIO()
    exit_code = run(
        [
            "--audio",
            str(audio_path),
            "--image",
            str(image_path),
            "--output",
            str(output_path),
            "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0

    decoded = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(output_path),
            "-vf",
            "crop=2:2:0:0,format=yuv444p",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-",
        ],
        check=False,
        capture_output=True,
    )
    assert decoded.returncode == 0, decoded.stderr.decode("utf-8", errors="replace")
    assert len(decoded.stdout) == 12

    y_plane = decoded.stdout[0:4]
    u_plane = decoded.stdout[4:8]
    v_plane = decoded.stdout[8:12]
    assert 58 <= sum(y_plane) / len(y_plane) <= 68
    assert 98 <= sum(u_plane) / len(u_plane) <= 106
    assert 236 <= sum(v_plane) / len(v_plane) <= 244


def test_cli_composites_transparent_png_artwork_onto_bg_color(tmp_path: Path) -> None:
    """Regression test for #164: transparent PNG artwork must reveal --bg-color.

    A 320x240 fixture (4:3) scales to 1440x1080 centered, so x=100 is the
    solid-color margin and x=960 is inside the artwork; the fixture's top half
    is opaque and its bottom half fully transparent (boundary at y=540).
    """
    ffmpeg, ffprobe = _require_ffmpeg_tools()

    audio_path = tmp_path / "tone.wav"
    _write_sine_wave(audio_path)

    rgba_path = tmp_path / "rgba.png"
    rgba = Image.new("RGBA", (320, 240), (0, 0, 0, 0))
    for yy in range(120):
        for xx in range(320):
            rgba.putpixel((xx, yy), (0, 255, 0, 255))
    rgba.save(rgba_path)

    output_path = tmp_path / "rgba-output.mp4"
    stderr = StringIO()
    exit_code = run(
        [
            "--audio", str(audio_path), "--image", str(rgba_path),
            "--bg-color", "#FF0000", "--output", str(output_path), "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )
    assert exit_code == 0, stderr.getvalue()
    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1920, 1080), max_duration=3)
    # Solid-color margin is red, opaque artwork stays green, fully transparent
    # artwork reveals the red background instead of rendering black.
    _assert_rgb_close(_sample_rgb(ffmpeg, output_path, 100, 270), (255, 0, 0), "margin")
    _assert_rgb_close(_sample_rgb(ffmpeg, output_path, 960, 270), (0, 255, 0), "opaque artwork")
    _assert_rgb_close(_sample_rgb(ffmpeg, output_path, 960, 810), (255, 0, 0), "transparent artwork")

    # Partially transparent artwork blends with the background color.
    half_path = tmp_path / "half.png"
    Image.new("RGBA", (320, 240), (255, 255, 255, 128)).save(half_path)
    half_output = tmp_path / "half-output.mp4"
    assert run(
        [
            "--audio", str(audio_path), "--image", str(half_path),
            "--bg-color", "#FF0000", "--output", str(half_output), "--no-warn",
        ],
        stdin=StringIO(),
        stderr=StringIO(),
    ) == 0
    _assert_rgb_close(_sample_rgb(ffmpeg, half_output, 960, 540), (255, 128, 128), "half-alpha blend")

    # Indexed PNG transparency (tRNS): palette index 0 is black and transparent,
    # index 1 is opaque green. The transparent half must still reveal the red.
    indexed_path = tmp_path / "indexed.png"
    indexed = Image.new("P", (320, 240), 0)
    indexed.putpalette([0, 0, 0, 0, 255, 0, 0, 0, 255] + [0, 0, 0] * 253)
    for yy in range(120):
        for xx in range(320):
            indexed.putpixel((xx, yy), 1)
    indexed.save(indexed_path, transparency=0)
    indexed_output = tmp_path / "indexed-output.mp4"
    assert run(
        [
            "--audio", str(audio_path), "--image", str(indexed_path),
            "--bg-color", "#FF0000", "--output", str(indexed_output), "--no-warn",
        ],
        stdin=StringIO(),
        stderr=StringIO(),
    ) == 0
    _assert_rgb_close(_sample_rgb(ffmpeg, indexed_output, 960, 270), (0, 255, 0), "indexed opaque")
    _assert_rgb_close(_sample_rgb(ffmpeg, indexed_output, 960, 810), (255, 0, 0), "indexed transparent")

    # Opaque PNG and JPEG artwork keep their existing behavior.
    for name, image_path in (
        ("opaque png", tmp_path / "opaque.png"),
        ("jpeg", tmp_path / "opaque.jpg"),
    ):
        Image.new("RGB", (320, 240), (0, 0, 255)).save(
            image_path, "PNG" if name == "opaque png" else "JPEG"
        )
        opaque_output = tmp_path / f"{name.replace(' ', '-')}-output.mp4"
        assert run(
            [
                "--audio", str(audio_path), "--image", str(image_path),
                "--bg-color", "#FF0000", "--output", str(opaque_output), "--no-warn",
            ],
            stdin=StringIO(),
            stderr=StringIO(),
        ) == 0
        _assert_rgb_close(_sample_rgb(ffmpeg, opaque_output, 100, 270), (255, 0, 0), f"{name} margin")
        _assert_rgb_close(_sample_rgb(ffmpeg, opaque_output, 960, 540), (0, 0, 255), f"{name} artwork")


def test_cli_encodes_unicode_filenames_with_ffmpeg(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _require_ffmpeg_tools()

    audio_path = tmp_path / "café-déjà-vu-夢.wav"
    image_path = tmp_path / "cover_꿈속에서.png"
    output_path = tmp_path / "output_夢みたい.mp4"

    _write_sine_wave(audio_path)
    Image.new("RGB", (320, 240), (128, 84, 24)).save(image_path, "PNG")

    stderr = StringIO()
    exit_code = run(
        [
            "--audio",
            str(audio_path),
            "--image",
            str(image_path),
            "--output",
            str(output_path),
            "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0
    assert output_path.exists()
    assert f"Created {output_path}" in stderr.getvalue()
    assert "Verified: 1920x1080" in stderr.getvalue()

    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1920, 1080), max_duration=3)


def test_cli_encodes_square_mp4_with_ffmpeg(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _require_ffmpeg_tools()

    audio_path = tmp_path / "tone.wav"
    image_path = tmp_path / "cover.jpg"
    output_path = tmp_path / "square.mp4"

    _write_sine_wave(audio_path)
    Image.new("RGB", (320, 240), (24, 84, 128)).save(image_path, "JPEG")

    stderr = StringIO()
    exit_code = run(
        [
            "--audio",
            str(audio_path),
            "--image",
            str(image_path),
            "--aspect",
            "square",
            "--output",
            str(output_path),
            "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0
    assert output_path.exists()
    assert "Verified: 1080x1080" in stderr.getvalue()
    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1080, 1080), max_duration=3)


def test_cli_encodes_vertical_mp4_with_ffmpeg(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _require_ffmpeg_tools()
    audio_path = tmp_path / "tone.wav"
    image_path = tmp_path / "cover.jpg"
    output_path = tmp_path / "vertical.mp4"
    _write_sine_wave(audio_path)
    Image.new("RGB", (320, 240), (24, 84, 128)).save(image_path, "JPEG")
    stderr = StringIO()

    exit_code = run(
        [
            "--audio", str(audio_path), "--image", str(image_path),
            "--aspect", "9:16", "--output", str(output_path), "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0, stderr.getvalue()
    assert output_path.exists()
    assert "Verified: 1080x1920" in stderr.getvalue()
    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1080, 1920), max_duration=3)


def test_cli_encodes_valid_mov_with_ffmpeg(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _require_ffmpeg_tools()

    audio_path = tmp_path / "tone.wav"
    image_path = tmp_path / "cover.jpg"
    output_path = tmp_path / "output.mov"

    _write_sine_wave(audio_path)
    Image.new("RGB", (320, 240), (24, 84, 128)).save(image_path, "JPEG")

    stderr = StringIO()
    exit_code = run(
        [
            "--audio",
            str(audio_path),
            "--image",
            str(image_path),
            "--output",
            str(output_path),
            "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert f"Created {output_path}" in stderr.getvalue()
    assert "note: .mov output uses ProRes 422 HQ; file sizes will be very large" in stderr.getvalue()
    assert "Verified: 1920x1080, ProRes 422 HQ/yuv422p10le" in stderr.getvalue()
    assert "PCM 24-bit 48kHz" in stderr.getvalue()
    assert "File:" in stderr.getvalue()

    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1920, 1080), max_duration=3, is_prores=True)


def test_cli_encodes_with_background_image(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _require_ffmpeg_tools()
    audio_path = tmp_path / "tone.wav"
    image_path = tmp_path / "cover.jpg"
    background_path = tmp_path / "background.jpg"
    output_path = tmp_path / "background-output.mp4"

    _write_sine_wave(audio_path)
    Image.new("RGB", (320, 240), (24, 84, 128)).save(image_path, "JPEG")
    Image.new("RGB", (640, 360), (80, 24, 128)).save(background_path, "JPEG")

    stderr = StringIO()
    exit_code = run(
        [
            "--audio",
            str(audio_path),
            "--image",
            str(image_path),
            "--bg-image",
            str(background_path),
            "--output",
            str(output_path),
            "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0
    assert "Verified: 1920x1080" in stderr.getvalue()
    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1920, 1080), max_duration=3)


def test_cli_encodes_with_blurred_background(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _require_ffmpeg_tools()
    audio_path = tmp_path / "tone.wav"
    image_path = tmp_path / "cover.jpg"
    output_path = tmp_path / "blur-output.mp4"

    _write_sine_wave(audio_path)
    Image.new("RGB", (320, 240), (24, 84, 128)).save(image_path, "JPEG")

    stderr = StringIO()
    exit_code = run(
        [
            "--audio",
            str(audio_path),
            "--image",
            str(image_path),
            "--bg-blur",
            "--output",
            str(output_path),
            "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0
    assert "Verified: 1920x1080" in stderr.getvalue()
    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1920, 1080), max_duration=3)


def test_cli_encodes_color_only_output(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _require_ffmpeg_tools()
    audio_path = tmp_path / "tone.wav"
    output_path = tmp_path / "color-output.mp4"

    _write_sine_wave(audio_path)

    stderr = StringIO()
    exit_code = run(
        [
            "--audio",
            str(audio_path),
            "--bg-color",
            "white",
            "--output",
            str(output_path),
            "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0
    assert "Verified: 1920x1080" in stderr.getvalue()
    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1920, 1080), max_duration=3)


def test_cli_encodes_with_padding(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _require_ffmpeg_tools()
    audio_path = tmp_path / "tone.wav"
    image_path = tmp_path / "cover.jpg"
    output_path = tmp_path / "pad-output.mp4"

    _write_sine_wave(audio_path)
    Image.new("RGB", (320, 240), (24, 84, 128)).save(image_path, "JPEG")

    stderr = StringIO()
    exit_code = run(
        [
            "--audio",
            str(audio_path),
            "--image",
            str(image_path),
            "--pad",
            "1",
            "--output",
            str(output_path),
            "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0
    assert "Verified: 1920x1080" in stderr.getvalue()
    duration = _output_duration(ffprobe, output_path)
    assert 2 <= duration <= 4
    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1920, 1080), max_duration=4)


def test_cli_preserves_metadata_and_provenance_in_mp4(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _require_ffmpeg_tools()

    audio_path = tmp_path / "track.flac"
    image_path = tmp_path / "cover.jpg"
    output_path = tmp_path / "output.mp4"

    subprocess.run(
        [
            ffmpeg,
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=1",
            "-metadata",
            "title=Integration Song",
            "-metadata",
            "artist=Integration Artist",
            "-metadata",
            "album=Integration Album",
            "-y",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
    )
    Image.new("RGB", (320, 240), (24, 84, 128)).save(image_path, "JPEG")

    stderr = StringIO()
    exit_code = run(
        [
            "--audio",
            str(audio_path),
            "--image",
            str(image_path),
            "--output",
            str(output_path),
            "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0
    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1920, 1080), max_duration=3)

    tags = _probe_format_tags(ffprobe, output_path)
    assert tags.get("title") == "Integration Song"
    assert tags.get("artist") == "Integration Artist"
    assert tags.get("album") == "Integration Album"
    assert tags.get("comment") == YAATV_PROVENANCE
    assert "copyright" not in tags
    assert "owner" not in tags
    assert "publisher" not in tags


def test_cli_preserves_metadata_and_provenance_in_mov(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _require_ffmpeg_tools()

    audio_path = tmp_path / "track.flac"
    image_path = tmp_path / "cover.jpg"
    output_path = tmp_path / "output.mov"

    subprocess.run(
        [
            ffmpeg,
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=1",
            "-metadata",
            "title=ProRes Song",
            "-metadata",
            "artist=ProRes Artist",
            "-metadata",
            "album=ProRes Album",
            "-y",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
    )
    Image.new("RGB", (320, 240), (24, 84, 128)).save(image_path, "JPEG")

    stderr = StringIO()
    exit_code = run(
        [
            "--audio",
            str(audio_path),
            "--image",
            str(image_path),
            "--output",
            str(output_path),
            "--no-warn",
        ],
        stdin=StringIO(),
        stderr=stderr,
    )

    assert exit_code == 0
    _assert_valid_output(ffmpeg, ffprobe, output_path, expected_size=(1920, 1080), max_duration=3, is_prores=True)

    tags = _probe_format_tags(ffprobe, output_path)
    assert tags.get("title") == "ProRes Song"
    assert tags.get("artist") == "ProRes Artist"
    assert tags.get("album") == "ProRes Album"
    assert tags.get("comment") == YAATV_PROVENANCE
    assert "copyright" not in tags
    assert "owner" not in tags
    assert "publisher" not in tags


def _sample_rgb(ffmpeg: str, video_path: Path, x: int, y: int, *, width: int = 1920) -> tuple[int, int, int]:
    decoded = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            "format=rgb24",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    offset = (y * width + x) * 3
    return (
        decoded.stdout[offset],
        decoded.stdout[offset + 1],
        decoded.stdout[offset + 2],
    )


def _assert_rgb_close(actual: tuple[int, int, int], expected: tuple[int, int, int], label: str) -> None:
    # yuv420p round-trip shifts flat interior colors by a few levels.
    for got, want in zip(actual, expected, strict=True):
        assert abs(got - want) <= 12, f"{label}: decoded {actual}, expected {expected}"


def _probe_format_tags(ffprobe: str, output_path: Path) -> dict[str, str]:
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format_tags",
            "-of",
            "json",
            str(output_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    tags: dict[str, str] = json.loads(res.stdout).get("format", {}).get("tags", {})
    return tags


def _require_ffmpeg_tools() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("FFmpeg/FFprobe is not installed")
    return ffmpeg, ffprobe


def _output_duration(ffprobe: str, output_path: Path) -> float:
    duration = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(output_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return float(duration.stdout.strip())


def _assert_valid_output(
    ffmpeg: str,
    ffprobe: str,
    output_path: Path,
    *,
    expected_size: tuple[int, int],
    max_duration: float,
    is_prores: bool = False,
) -> None:
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert _output_duration(ffprobe, output_path) <= max_duration
    stats = probe_output(ffprobe, output_path)
    assert (stats.width, stats.height) == expected_size
    verify_output_stats(stats, expected_size, is_prores=is_prores)
    if is_prores:
        assert stats.video_codec == "prores"
        assert stats.video_profile == "HQ"
        assert stats.pixel_format == "yuv422p10le"
        assert stats.audio_codec == "pcm_s24le"
        assert stats.audio_bits_per_sample in {None, 24}
    else:
        assert stats.video_codec == "h264"
        assert stats.video_profile == "High"
        assert stats.pixel_format == "yuv420p"
        assert stats.audio_codec == "aac"
        assert stats.audio_profile in {None, "LC"}

    verification = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(output_path), "-f", "null", "-"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert verification.returncode == 0, verification.stderr


def _write_sine_wave(path: Path, duration: float = 1.25, sample_rate: int = 44_100) -> None:
    frame_count = int(duration * sample_rate)
    frames = bytearray()

    for index in range(frame_count):
        sample = int(32767 * 0.2 * math.sin(2 * math.pi * 440 * index / sample_rate))
        frames.extend(struct.pack("<h", sample))

    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(frames)
