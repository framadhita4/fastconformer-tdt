"""Audio decoding, resampling, FLAC encoding, and noise/RIR bank loading."""

import io
import json
import math
import os
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

AUDIO_EXTENSIONS: Tuple[str, ...] = (".wav", ".flac", ".ogg", ".mp3", ".opus")
AUDIO_EXT_SET = set(AUDIO_EXTENSIONS)


def resample_waveform(wav: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    """Convert waveform tensor to mono float32 and resample to `target_sr`."""
    if wav.ndim > 1:
        if wav.shape[0] <= 8 and wav.shape[0] < wav.shape[-1]:
            wav = wav.mean(dim=0)
        else:
            wav = wav.mean(dim=-1)
    wav = wav.float().view(-1)
    if sr != target_sr and wav.numel() > 0:
        try:
            import torchaudio

            wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, target_sr).squeeze(0)
        except ImportError:
            new_len = max(1, int(round(wav.shape[0] * target_sr / sr)))
            wav = F.interpolate(
                wav.view(1, 1, -1), size=new_len, mode="linear", align_corners=False
            ).view(-1)
    return wav


def load_audio_mono(path: str, target_sr: int = 16000) -> torch.Tensor:
    """Load an audio file as a 1D float32 tensor at `target_sr`."""
    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32")
        return resample_waveform(torch.from_numpy(data), int(sr), target_sr)
    except Exception:
        import torchaudio

        wav, sr = torchaudio.load(path)
        return resample_waveform(wav, int(sr), target_sr)


def load_audio_bytes_mono(raw_bytes: bytes, target_sr: int = 16000) -> torch.Tensor:
    """Decode raw audio bytes (wav/flac/ogg/mp3) from memory as a 1D float32 tensor."""
    bio = io.BytesIO(raw_bytes)
    try:
        import soundfile as sf

        data, sr = sf.read(bio, dtype="float32")
        return resample_waveform(torch.from_numpy(data), int(sr), target_sr)
    except Exception:
        import torchaudio

        bio.seek(0)
        wav, sr = torchaudio.load(bio)
        return resample_waveform(wav, int(sr), target_sr)


def _decode_with_av_or_ffmpeg(raw_bytes_or_path: Any, target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """Fallback decoder for WebM/Opus containers using PyAV (`av`) or `ffmpeg` CLI."""
    try:
        import av

        src_av = (
            io.BytesIO(raw_bytes_or_path)
            if isinstance(raw_bytes_or_path, (bytes, bytearray))
            else str(raw_bytes_or_path)
        )
        with av.open(src_av) as container:
            stream = container.streams.audio[0]
            out_sr = int(target_sr or stream.rate or 16000)
            resampler = av.AudioResampler(format="flt", layout="mono", rate=out_sr)
            chunks: List[np.ndarray] = []
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))
            for resampled in resampler.resample(None):
                chunks.append(resampled.to_ndarray().reshape(-1))
        arr = np.concatenate(chunks).astype(np.float32, copy=False) if chunks else np.zeros(0, dtype=np.float32)
        return arr, out_sr
    except Exception:
        import subprocess

        out_sr = int(target_sr or 16000)
        is_bytes = isinstance(raw_bytes_or_path, (bytes, bytearray))
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0" if is_bytes else str(raw_bytes_or_path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(out_sr),
            "pipe:1",
        ]
        proc = subprocess.run(
            cmd,
            input=(bytes(raw_bytes_or_path) if is_bytes else None),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        return arr, out_sr


def decode_audio_to_float32_mono(raw_bytes_or_path: Any) -> Tuple[np.ndarray, int, float]:
    """Decode local audio path or raw bytes into `(1D float32 numpy array, sample_rate, duration_sec)`."""
    if isinstance(raw_bytes_or_path, (bytes, bytearray)):
        head = raw_bytes_or_path[:12]
        # WebM/Matroska (EBML) or MP4/M4A (ftyp) are unsupported by soundfile; decode directly with PyAV/ffmpeg.
        if head.startswith(b"\x1a\x45\xdf\xa3") or head[4:8] == b"ftyp":
            arr, sr_int = _decode_with_av_or_ffmpeg(raw_bytes_or_path, target_sr=16000)
            return arr, sr_int, float(len(arr) / float(sr_int)) if sr_int > 0 else 0.0
    try:
        import soundfile as sf

        src = io.BytesIO(raw_bytes_or_path) if isinstance(raw_bytes_or_path, (bytes, bytearray)) else str(raw_bytes_or_path)
        arr, sr = sf.read(src, dtype="float32")
        if arr.ndim > 1:
            if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[-1]:
                arr = arr.mean(axis=0)
            else:
                arr = arr.mean(axis=-1)
        arr = np.asarray(arr, dtype=np.float32)
        sr_int = int(sr)
        return arr, sr_int, float(len(arr) / float(sr_int))
    except Exception:
        try:
            import torchaudio

            src = io.BytesIO(raw_bytes_or_path) if isinstance(raw_bytes_or_path, (bytes, bytearray)) else str(raw_bytes_or_path)
            wav, sr = torchaudio.load(src)
            if wav.ndim > 1:
                wav = wav.mean(dim=0)
            arr = wav.detach().cpu().numpy().astype(np.float32)
            sr_int = int(sr)
            return arr, sr_int, float(len(arr) / float(sr_int))
        except Exception:
            arr, sr_int = _decode_with_av_or_ffmpeg(raw_bytes_or_path, target_sr=16000)
            return arr, sr_int, float(len(arr) / float(sr_int))


def probe_audio_bytes_info(raw_bytes: bytes) -> Tuple[Optional[int], Optional[int], Optional[float]]:
    """Inspect `(sample_rate, channels, duration_sec)` from raw audio bytes without full decode."""
    try:
        import soundfile as sf

        info = sf.info(io.BytesIO(raw_bytes))
        sr = int(info.samplerate)
        dur = float(info.frames / float(sr)) if sr > 0 else None
        return sr, int(info.channels), dur
    except Exception:
        return None, None, None


def resample_audio_array_mono(arr, sr: int, target_sr: int = 16000) -> np.ndarray:
    """Convert NumPy audio array to mono float32 and resample to `target_sr`."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[-1]:
            arr = arr.mean(axis=0, dtype=np.float32)
        else:
            arr = arr.mean(axis=-1, dtype=np.float32)

    sr_int = int(sr)
    if sr_int != target_sr and len(arr) > 0:
        g = math.gcd(sr_int, target_sr)
        up = target_sr // g
        down = sr_int // g
        resampled = None
        if up <= 1000 and down <= 1000:
            try:
                from scipy.signal import resample_poly

                resampled = resample_poly(arr, up, down).astype(np.float32, copy=False)
            except ImportError:
                resampled = None
        if resampled is None:
            new_len = max(1, int(round(len(arr) * float(target_sr) / float(sr_int))))
            x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            resampled = np.interp(x_new, x_old, arr).astype(np.float32)
        arr = resampled
    return arr


def array_to_16k_flac(arr, sr: int, target_sr: int = 16000) -> bytes:
    """Normalize array to mono `target_sr` and encode as FLAC bytes."""
    import soundfile as sf

    mono_16k = resample_audio_array_mono(arr, sr, target_sr=target_sr)
    audio_buf = io.BytesIO()
    sf.write(audio_buf, mono_16k, target_sr, format="FLAC")
    return audio_buf.getvalue()


def encode_audio_bytes_to_16k_flac(raw_bytes: bytes, target_sr: int = 16000) -> bytes:
    """Decode raw audio bytes, normalize to mono `target_sr`, and encode as FLAC."""
    arr, sr, _ = decode_audio_to_float32_mono(raw_bytes)
    return array_to_16k_flac(arr, sr, target_sr=target_sr)


def _to_float32_clip(tensor: torch.Tensor) -> torch.Tensor:
    t = tensor.detach().cpu().view(-1)
    if t.dtype == torch.int16:
        return t.float() / 32768.0
    if t.dtype == torch.int32:
        return t.float() / 2147483648.0
    return t.float()


def load_audio_bank(
    source: str,
    target_sr: int = 16000,
    max_clips: Optional[int] = None,
) -> List[torch.Tensor]:
    """Load a noise or RIR bank from a packed `.pt` file, `.jsonl` manifest, or folder."""
    if not os.path.exists(source):
        raise FileNotFoundError(f"Audio bank source not found: {source}")

    clips: List[torch.Tensor] = []
    lower = source.lower()

    if os.path.isfile(source) and lower.endswith((".pt", ".pth")):
        payload = torch.load(source, map_location="cpu", weights_only=False)
        raw_clips = payload["clips"] if isinstance(payload, dict) and "clips" in payload else payload
        saved_sr = int(payload.get("sample_rate", target_sr)) if isinstance(payload, dict) else target_sr
        for raw in raw_clips:
            clip = _to_float32_clip(raw)
            if clip.numel() == 0:
                continue
            if saved_sr != target_sr:
                clip = resample_waveform(clip, saved_sr, target_sr)
            clips.append(clip)
            if max_clips is not None and len(clips) >= max_clips:
                break
        return clips

    audio_paths: List[str] = []
    if os.path.isfile(source) and lower.endswith(".jsonl"):
        base_dir = os.path.dirname(os.path.abspath(source))
        with open(source, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                apath = str(obj.get("audio_path") or "").strip()
                if not apath:
                    continue
                if not os.path.isabs(apath) and not os.path.exists(apath):
                    cand = os.path.join(base_dir, apath)
                    if os.path.exists(cand):
                        apath = cand
                if os.path.exists(apath):
                    audio_paths.append(apath)
    elif os.path.isdir(source):
        for root, _, files in os.walk(source):
            for fname in sorted(files):
                if fname.lower().endswith(AUDIO_EXTENSIONS):
                    audio_paths.append(os.path.join(root, fname))
        audio_paths.sort()
    elif os.path.isfile(source):
        audio_paths.append(source)

    for apath in audio_paths:
        clip = load_audio_mono(apath, target_sr=target_sr)
        if clip.numel() > 0:
            clips.append(clip)
            if max_clips is not None and len(clips) >= max_clips:
                break
    return clips
