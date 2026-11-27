"""Image generation with optional providers and validated image output."""
from __future__ import annotations

import os
import random
import time
import subprocess
import tempfile
from urllib.parse import quote
from pathlib import Path

import httpx

DEAPI_SUBMIT_URL = "https://api.deapi.ai/api/v1/client/txt2img"
DEAPI_POLL_URL = "https://api.deapi.ai/api/v1/client/request-status"

STYLE_SUFFIX = (
    ", cinematic digital illustration, detailed scene art, strong composition, "
    "professional youtube visual quality, no text, no captions, no watermark, no logos"
)

DEFAULT_NEGATIVE = (
    "blurry, low quality, watermark, logo, text, title, signature, ugly, grainy, "
    "gore, blood, nudity, child-unsafe"
)


def full_visual_prompt(scene: str, style_suffix: str | None = None) -> str:
    """Combine the scene description with a channel-specific style suffix."""
    return f"{scene.strip()}{(style_suffix or STYLE_SUFFIX)}"


def _deapi_generate(
    prompt: str,
    *,
    api_key: str,
    width: int,
    height: int,
    model: str,
    max_polls: int = 30,
    poll_interval: float = 3.0,
) -> bytes:
    """Submit image job, poll until done, download result."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    # Step 1: Submit
    payload = {
        "prompt": prompt,
        "model": model,
        "width": width,
        "height": height,
        "steps": 4,
        "seed": random.randint(1, 999999),
    }

    with httpx.Client(timeout=60.0) as client:
        # Submit with retry on 429
        for submit_try in range(5):
            resp = client.post(DEAPI_SUBMIT_URL, json=payload, headers=headers)
            if resp.status_code == 429:
                wait = 15 * (submit_try + 1)
                print(f"      DeAPI 429 on submit — waiting {wait}s (try {submit_try + 1}/5)…")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            break
        else:
            raise RuntimeError("DeAPI: 429 on submit after 5 retries")

        data = resp.json()

        request_id = data.get("data", {}).get("request_id")
        if not request_id:
            raise RuntimeError(f"No request_id in DeAPI response: {data}")
        print(f"      DeAPI submitted (id: {request_id})")

        # Step 2: Poll
        poll_headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        }

        for attempt in range(1, max_polls + 1):
            time.sleep(poll_interval)

            poll_resp = client.get(
                f"{DEAPI_POLL_URL}/{request_id}",
                headers=poll_headers,
                timeout=30.0,
            )
            poll_resp.raise_for_status()
            poll_data = poll_resp.json()

            status = poll_data.get("data", {}).get("status", "")

            if status in ("completed", "success", "done"):
                image_url = poll_data["data"].get("result_url")
                if not image_url:
                    raise RuntimeError(f"Completed but no result_url: {poll_data}")

                img_resp = client.get(image_url, timeout=60.0)
                img_resp.raise_for_status()
                print(f"      DeAPI done (polled {attempt}x)")
                return img_resp.content

            if status in ("failed", "error"):
                raise RuntimeError(f"DeAPI image failed: {poll_data}")

            # Still processing — keep polling

        raise RuntimeError(f"DeAPI timed out after {max_polls} polls for {request_id}")


# Avoid repeatedly calling a failed provider for every scene in one run.
_DISABLED_PROVIDERS: set[str] = set()


def _pollinations(prompt: str, width: int, height: int) -> bytes:
    key = os.environ.get("POLLINATIONS_API_KEY", "").strip()
    if not key:
        raise RuntimeError("POLLINATIONS_API_KEY not set")
    url = "https://gen.pollinations.ai/image/" + quote(prompt, safe="")
    response = httpx.get(
        url, params={"model": "flux", "width": width, "height": height,
                     "seed": random.randint(1, 999999)},
        headers={"Authorization": f"Bearer {key}"},
        timeout=60.0, follow_redirects=True,
    )
    response.raise_for_status()
    return response.content


def _huggingface(prompt: str, width: int, height: int) -> bytes:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN not set")
    model = os.environ.get("HF_IMAGE_MODEL", "black-forest-labs/FLUX.1-schnell")
    response = httpx.post(
        "https://router.huggingface.co/hf-inference/models/" + model,
        headers={"Authorization": f"Bearer {token}"},
        json={"inputs": prompt, "parameters": {"width": width, "height": height}},
        timeout=60.0,
    )
    response.raise_for_status()
    return response.content


def _stock_image(prompt: str) -> bytes:
    key = os.environ.get("PEXELS_API_KEY", "").strip()
    if not key:
        raise RuntimeError("PEXELS_API_KEY not set")
    query = prompt.split(",")[0][:100]
    response = httpx.get(
        "https://api.pexels.com/v1/search",
        headers={"Authorization": key},
        params={"query": query, "per_page": 5, "orientation": "portrait"},
        timeout=20.0,
    )
    response.raise_for_status()
    photos = response.json().get("photos", [])
    if not photos:
        raise RuntimeError("No matching stock photos")
    photo = photos[0]
    result = httpx.get(photo["src"]["large"], timeout=30.0, follow_redirects=True)
    result.raise_for_status()
    print(f"      Pexels photo: {photo.get('url', '')} by {photo.get('photographer', '')}")
    return result.content


def _save_valid_image(data: bytes, out_path: Path) -> None:
    # FFmpeg is already installed by the workflow. Decode and normalize to PNG.
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "source"
        target = Path(folder) / "validated.png"
        source.write_bytes(data)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(source),
             "-frames:v", "1", str(target)],
            check=True, capture_output=True, timeout=30,
        )
        out_path.write_bytes(target.read_bytes())


def save_scene_image(
    index: int,
    prompt: str,
    out_path: Path,
    *,
    width: int = 768,
    height: int = 768,
    negative: str = DEFAULT_NEGATIVE,
) -> tuple[str, str]:
    """Try configured providers in order; never silently use a blank image."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    providers = [
        ("deapi", "DEAPI_TOKEN", lambda: _deapi_generate(
            prompt, api_key=os.environ["DEAPI_TOKEN"].strip(),
            width=width, height=height,
            model=os.environ.get("DEAPI_MODEL", "Flux_2_Klein_4B_BF16"),
            max_polls=15,
        )),
        ("pollinations", "POLLINATIONS_API_KEY", lambda: _pollinations(prompt, width, height)),
        ("huggingface", "HF_TOKEN", lambda: _huggingface(prompt, width, height)),
        ("pexels", "PEXELS_API_KEY", lambda: _stock_image(prompt)),
    ]
    errors = []
    for name, secret, generate in providers:
        if not os.environ.get(secret, "").strip():
            errors.append(f"{secret} not set")
            continue
        if name in _DISABLED_PROVIDERS:
            errors.append(f"{name} unavailable earlier in run")
            continue
        try:
            print(f"      Image {index}: trying {name}", flush=True)
            _save_valid_image(generate(), out_path)
            return "ok", name
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            errors.append(f"{name}: HTTP {status}")
            if status in (401, 402, 403, 404, 429):
                _DISABLED_PROVIDERS.add(name)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}")
        print(f"      Image {index}: {errors[-1]}; trying fallback", flush=True)
    return "fail", "; ".join(errors)
