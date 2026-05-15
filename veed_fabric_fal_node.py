# -*- coding: utf-8 -*-
"""ComfyUI: VEED Fabric 1.0 via fal (image + audio → video, último fotograma para encadenar)."""

from __future__ import annotations

import io
import json
import logging
import mimetypes
import os
import tempfile
import uuid
from typing import Any, Dict, Optional
from urllib.request import Request, urlopen

import numpy as np
import torch
from PIL import Image

import folder_paths

try:
    import fal_client
except ImportError:  # pragma: no cover
    fal_client = None  # type: ignore

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore

try:
    import torchaudio
except ImportError:  # pragma: no cover
    torchaudio = None  # type: ignore

import av

log = logging.getLogger(__name__)

MODEL_ID = "veed/fabric-1.0"

try:
    from comfy_api.latest._input_impl.video_types import VideoFromFile as _VideoFromFile

    _VIDEO_TYPE = "VIDEO"
except Exception:
    try:
        from comfy_api.input_impl.video_types import VideoFromFile as _VideoFromFile

        _VIDEO_TYPE = "VIDEO"
    except Exception:
        _VideoFromFile = None  # type: ignore[misc, assignment]
        _VIDEO_TYPE = "STRING"


def _video_from_path(path: str) -> Any:
    """Objeto VIDEO de Comfy (MP4 con pista de audio si viene en el archivo)."""
    if _VideoFromFile is not None:
        return _VideoFromFile(path)
    return path


def _tensor_hwc_to_pil_rgb(img: torch.Tensor) -> Image.Image:
    t = img
    if t.dim() == 4:
        t = t[0]
    t = t.detach().cpu().clamp(0.0, 1.0)
    arr = (t.numpy() * 255.0).round().astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    return pil


def _audio_dict_to_wav_path(audio: Dict[str, Any]) -> str:
    if torchaudio is None:
        raise RuntimeError("torchaudio es necesario para convertir AUDIO a WAV. Instálalo con tu entorno de ComfyUI.")
    w = audio.get("waveform")
    if w is None:
        raise ValueError("El dict AUDIO no contiene 'waveform'.")
    if not isinstance(w, torch.Tensor):
        raise TypeError("waveform debe ser un torch.Tensor.")
    if w.dim() == 3:
        w = w[0]
    sr = int(audio.get("sample_rate") or audio.get("sampler_rate") or 44100)
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="fabric_audio_")
    os.close(fd)
    torchaudio.save(path, w.cpu().float(), sr, encoding="PCM_S", bits_per_sample=16)
    return path


def _download_url_to_path(url: str, dest: str) -> None:
    req = Request(url, headers={"User-Agent": "ComfyUI-VeedFabric/1.0"})
    with urlopen(req, timeout=600) as resp:
        data = resp.read()
    with open(dest, "wb") as f:
        f.write(data)


def _last_frame_rgb_from_video(path: str) -> torch.Tensor:
    container = av.open(path)
    try:
        vstream = container.streams.video[0]
        last_rgb: Optional[np.ndarray] = None
        for packet in container.demux(vstream):
            for frame in packet.decode():
                last_rgb = frame.to_ndarray(format="rgb24")
        if last_rgb is None:
            raise RuntimeError("No se pudo decodificar ningún fotograma del vídeo.")
        t = torch.from_numpy(last_rgb.astype(np.float32) / 255.0).unsqueeze(0)
        return t
    finally:
        container.close()


def _resolve_audio_path(audio_path: str) -> str:
    p = (audio_path or "").strip()
    if not p:
        raise ValueError("audio_path vacío.")
    if folder_paths.exists_annotated_filepath(p):
        return folder_paths.get_annotated_filepath(p)
    if os.path.isfile(p):
        return p
    raise FileNotFoundError(f"No se encuentra el audio: {p}")


def _cdn_upload_auth_failed(exc: BaseException) -> bool:
    """401/403 al pedir token de almacenamiento fal (upload_image/upload_file)."""
    if httpx is not None and isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code in (401, 403)
    err = str(exc).lower()
    return "401" in err and "unauthorized" in err


def _image_to_data_uri_png(pil: Image.Image) -> str:
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    if fal_client is None:
        raise RuntimeError("fal_client no disponible")
    return fal_client.encode(buf.getvalue(), "image/png")


def _bytes_file_to_data_uri(path: str) -> str:
    with open(path, "rb") as f:
        raw = f.read()
    mime, _ = mimetypes.guess_type(path)
    if not mime:
        ext = os.path.splitext(path)[1].lower()
        mime = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".flac": "audio/flac"}.get(
            ext, "application/octet-stream"
        )
    if fal_client is None:
        raise RuntimeError("fal_client no disponible")
    return fal_client.encode(raw, mime)


def _resolve_media_urls(
    client: Any,
    pil: Image.Image,
    audio_url_source: str,
    *,
    mode: str,
) -> tuple[str, str]:
    """
    mode: auto | data_uri_only | cdn_only
    auto: intenta CDN; si 401/403 en upload, usa data URI (API Fabric lo acepta).
    """
    mode = (mode or "auto").strip().lower()
    if mode not in ("auto", "data_uri_only", "cdn_only"):
        mode = "auto"

    if mode == "data_uri_only":
        img_uri = _image_to_data_uri_png(pil)
        aud_uri = _bytes_file_to_data_uri(audio_url_source)
        log.info("[fal/veed] media_upload=data_uri_only (sin fal CDN)")
        return img_uri, aud_uri

    if mode == "cdn_only":
        return client.upload_image(pil, format="png"), client.upload_file(audio_url_source)

    # auto
    try:
        return client.upload_image(pil, format="png"), client.upload_file(audio_url_source)
    except BaseException as e:
        if not _cdn_upload_auth_failed(e):
            raise
        log.warning(
            "[fal/veed] Upload a fal CDN no autorizado (%s). Reintentando con data URI. "
            "Si falla el modelo, revisa que fal_api_key sea una clave de https://fal.ai (no otras plataformas).",
            e,
        )
        return _image_to_data_uri_png(pil), _bytes_file_to_data_uri(audio_url_source)


def _get_fal_key(api_key: str) -> str:
    k = (api_key or "").strip()
    if k:
        return k
    env = (os.environ.get("FAL_KEY") or os.environ.get("FAL_API_KEY") or "").strip()
    if env:
        return env
    raise RuntimeError(
        "Falta la API key: define la variable de entorno FAL_KEY o rellena el campo opcional fal_api_key."
    )


def _assert_fal_key_plausible(key: str) -> None:
    """
    Falla antes de llamar a la API si la clave es claramente de otro proveedor (p. ej. Replicate).
    Las claves de fal.ai se crean en el panel: https://fal.ai/dashboard
    """
    k = (key or "").strip()
    if not k:
        return
    low = k.lower()
    if low.startswith("r8_") or low.startswith("r8-"):
        raise RuntimeError(
            "La clave parece un token de Replicate (prefijo r8_). Este nodo usa la API de fal.ai, no Replicate. "
            "Crea una clave en https://fal.ai/dashboard (Keys / API Keys), cópiala en fal_api_key o define "
            "la variable de entorno FAL_KEY con ese valor, y quita el token r8_ del nodo."
        )
    if low.startswith("sk-ant-"):
        raise RuntimeError(
            "La clave parece de Anthropic (sk-ant-). Necesitas una clave de fal.ai: https://fal.ai/dashboard"
        )
    if low.startswith("sk-proj-"):
        raise RuntimeError(
            "La clave parece de OpenAI (sk-proj-). Necesitas una clave de fal.ai: https://fal.ai/dashboard"
        )


def _raise_fal_auth_help(exc: BaseException) -> None:
    msg = str(exc).strip()
    raise RuntimeError(
        f"fal.ai rechazó la petición ({msg}). "
        "Comprueba que usas una API key creada en https://fal.ai/dashboard (no tokens de Replicate, OpenAI, etc.). "
        "En Windows puedes definir FAL_KEY en variables de entorno del sistema o en el script que arranca ComfyUI. "
        "Si el campo fal_api_key del nodo está vacío, se usa FAL_KEY del entorno; si está relleno, debe ser la clave de fal."
    ) from exc


class VeedFabricFal10:
    """Imagen + audio → vídeo MP4 (fal); devuelve ruta local, URL y último fotograma para encadenar."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "resolution": (["720p", "480p"], {"default": "720p"}),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "veed_fabric",
                        "tooltip": "Prefijo del MP4 guardado en la carpeta de salida de ComfyUI (video+audio mux).",
                    },
                ),
            },
            "optional": {
                "audio": ("AUDIO",),
                "audio_path": ("STRING", {"default": "", "multiline": False}),
                "fal_api_key": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Obligatorio para inferencia: clave creada en https://fal.ai/dashboard. "
                        "NO uses token Replicate (r8_...). Vacío = variable de entorno FAL_KEY.",
                    },
                ),
                "client_timeout_sec": (
                    "FLOAT",
                    {"default": 1800.0, "min": 60.0, "max": 7200.0, "step": 30.0},
                ),
                "media_upload": (
                    ["auto", "data_uri_only", "cdn_only"],
                    {
                        "default": "auto",
                        "tooltip": "auto: CDN fal; si 401 en almacenamiento, data URI. data_uri_only: sin CDN. "
                        "cdn_only: solo CDN. Clave válida: fal.ai (FAL_KEY).",
                    },
                ),
            },
        }

    RETURN_TYPES = (_VIDEO_TYPE, "STRING", "STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("video", "saved_video_path", "video_url", "info_json", "last_frame")
    FUNCTION = "generate"
    CATEGORY = "api/video"
    OUTPUT_NODE = False
    DESCRIPTION = (
        "VEED Fabric 1.0 (fal): imagen + audio → vídeo MP4 (vídeo+audio). "
        "Salida video compatible con nodos de vídeo de Comfy; saved_video_path es la ruta en disco. "
        "Conecta last_frame al image del siguiente nodo para encadenar. "
        "Requiere pip install fal-client y clave de fal.ai: FAL_KEY o fal_api_key. "
        "Si el CDN da 401, usa media_upload=auto (por defecto) o data_uri_only."
    )

    def generate(
        self,
        image: torch.Tensor,
        resolution: str,
        filename_prefix: str,
        audio: Optional[Dict[str, Any]] = None,
        audio_path: str = "",
        fal_api_key: str = "",
        client_timeout_sec: float = 1800.0,
        media_upload: str = "auto",
    ):
        if fal_client is None:
            raise RuntimeError(
                "No está instalado fal-client. En el entorno de ComfyUI ejecuta: pip install fal-client"
            )

        key = _get_fal_key(fal_api_key)
        _assert_fal_key_plausible(key)
        client = fal_client.SyncClient(key=key, default_timeout=float(client_timeout_sec))

        pil = _tensor_hwc_to_pil_rgb(image)

        wav_path: Optional[str] = None
        audio_file_for_urls: str
        try:
            if audio is not None and isinstance(audio, dict) and audio.get("waveform") is not None:
                wav_path = _audio_dict_to_wav_path(audio)
                audio_file_for_urls = wav_path
            elif (audio_path or "").strip():
                audio_file_for_urls = _resolve_audio_path(audio_path)
            else:
                raise ValueError("Indica audio (conexión AUDIO) o audio_path (ruta a wav/mp3/etc.).")

            image_url, audio_url = _resolve_media_urls(
                client, pil, audio_file_for_urls, mode=media_upload
            )

            def _on_q(update: Any) -> None:
                logs = getattr(update, "logs", None) or []
                for row in logs:
                    if isinstance(row, dict):
                        msg = row.get("message")
                    else:
                        msg = getattr(row, "message", None)
                    if msg:
                        log.info("[fal/veed] %s", msg)

            try:
                result = client.subscribe(
                    MODEL_ID,
                    arguments={
                        "image_url": image_url,
                        "audio_url": audio_url,
                        "resolution": resolution,
                    },
                    with_logs=True,
                    on_queue_update=_on_q,
                )
            except Exception as sub_exc:
                err_s = str(sub_exc).lower()
                if (
                    type(sub_exc).__name__ == "FalClientError"
                    or "401" in str(sub_exc)
                    or "authentication" in err_s
                    or "unauthorized" in err_s
                ):
                    _raise_fal_auth_help(sub_exc)
                raise
        finally:
            if wav_path and os.path.isfile(wav_path):
                try:
                    os.remove(wav_path)
                except OSError:
                    pass

        video = result.get("video") or {}
        video_url = str(video.get("url") or "").strip()
        if not video_url:
            raise RuntimeError(f"Respuesta inesperada de fal (sin video.url): {result!r}")

        out_dir = folder_paths.get_output_directory()
        os.makedirs(out_dir, exist_ok=True)
        safe_prefix = (filename_prefix or "veed_fabric").strip().replace(" ", "_")
        local_name = f"{safe_prefix}_{uuid.uuid4().hex}.mp4"
        saved_video_path = os.path.join(out_dir, local_name)
        _download_url_to_path(video_url, saved_video_path)

        last_frame = _last_frame_rgb_from_video(saved_video_path)
        info = {
            "model": MODEL_ID,
            "resolution": resolution,
            "media_upload": media_upload,
            "saved_video_path": saved_video_path,
            "video_url": video_url,
            "last_frame_shape": list(last_frame.shape),
        }
        return (
            _video_from_path(saved_video_path),
            saved_video_path,
            video_url,
            json.dumps(info, ensure_ascii=False),
            last_frame,
        )


NODE_CLASS_MAPPINGS = {"VeedFabricFal10": VeedFabricFal10}
NODE_DISPLAY_NAME_MAPPINGS = {"VeedFabricFal10": "VEED Fabric 1.0 (fal)"}
