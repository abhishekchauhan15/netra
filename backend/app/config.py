"""Settings, read from backend/.env (git-ignored) or the environment."""

from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    # ---- Vision + reasoning: which provider looks at the frame and answers.
    netra_vision_provider: Literal["claude", "openai", "gemini"] = "gemini"
    # Asked in this order when that provider fails in a way another could fix (busy, out of quota, too slow, key rejected,
    # unreachable, garbled answer), e.g. "openai" or "openai,claude". Only providers whose key is set are used; empty: none.
    netra_vision_fallbacks: str = ""

    @field_validator("netra_vision_fallbacks")
    @classmethod
    def _known_fallbacks(cls, v: str) -> str:
        names = [p.strip().lower() for p in v.split(",") if p.strip()]
        unknown = [p for p in names if p not in ("claude", "openai", "gemini")]
        if unknown:
            raise ValueError(f"NETRA_VISION_FALLBACKS has {', '.join(unknown)}: use claude, openai or gemini, comma-separated.")
        return ",".join(names)

    # Claude
    anthropic_api_key: str = ""
    netra_model: str = "claude-opus-5-5"
    # low keeps a spoken answer fast; raise to "medium" if answers on tiny print get sloppy.
    netra_effort: str = "low"
    # Server-side refusal fallback (re-runs a declined request on another model inside the same call).
    netra_refusal_fallback: bool = True

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    # "high" reads small print (medicine strips) far better; "low" is faster and cheaper.
    openai_image_detail: Literal["low", "high", "auto"] = "high"

    # Google Gemini. Either an AI Studio key (GEMINI_API_KEY), or Vertex AI (GEMINI_VERTEX_PROJECT +
    # optional GEMINI_VERTEX_CREDENTIALS file; without the file, your own gcloud application-default login).
    gemini_api_key: str = ""
    # gemini-3.5-flash-lite: Google's fastest stable multimodal model (checked 2026-11-30); 2.5-flash is deprecated.
    gemini_model: str = "gemini-3.5-flash-lite"
    # Tried when the main model is overloaded (Google 503 "high demand", seen 2026-12-09): same request, other model.
    gemini_fallback_model: str = "gemini-3.6-flash"
    # minimal = near-off thinking, lowest latency. Raise to "low" if small print gets misread.
    gemini_thinking: Literal["minimal", "low", "medium", "high"] = "minimal"
    # Memory search: finds notes by meaning across languages (checked 2026-12-11: Kannada/Hindi questions, English notes).
    gemini_embedding_model: str = "gemini-embedding-001"
    memory_search_after: int = 30   # up to this many notes, all of them go to the model and no search is needed
    memory_search_top: int = 12
    gemini_vertex_project: str = ""
    gemini_vertex_location: str = "global"
    gemini_vertex_credentials: str = ""

    # ---- Speech: "sarvam" (STT + TTS), "deepgram_elevenlabs" (Deepgram STT + ElevenLabs TTS),
    # or "browser" (the page does both itself).
    netra_speech_provider: Literal["sarvam", "deepgram_elevenlabs", "browser"] = "deepgram_elevenlabs"
    # Voice only, overriding the pair above: e.g. "sarvam" keeps Deepgram listening but speaks with Sarvam. Empty = follow the pair.
    netra_tts_provider: Literal["", "sarvam", "elevenlabs", "mac", "browser"] = ""

    sarvam_api_key: str = ""
    sarvam_stt_model: str = "saaras:v4"
    # Speak with this Mac's built-in Indian voices (free, offline) when no paid voice is set. macOS servers only.
    netra_mac_voice: bool = False
    sarvam_tts_model: str = "bulbul:v3"
    sarvam_tts_speaker: str = "priya"
    sarvam_tts_pace: float = 1.1

    deepgram_api_key: str = ""
    # nova-3 with language=multi is the Deepgram model that covers Kannada + Hindi + English (code-switching).
    deepgram_model: str = "nova-3"

    elevenlabs_api_key: str = ""
    # eleven_v4_turbo: lowest-latency ElevenLabs model that lists Kannada (flash_v2_5 has no Kannada).
    elevenlabs_tts_model: str = "eleven_v4_turbo"
    elevenlabs_voice_id: str = ""

    # Guide mode: the phone also sends small pictures here to RF-DETR nano (detector.py), which corrects what its own
    # small detector calls things. The model (~103 MB) downloads on first start. false = phone-only detection.
    netra_server_detector: bool = True
    # dfine_m_obj2coco (D-FINE medium, Objects365, 79 MB, ~190 ms, default), dfine_s_obj2coco (small, ~95 ms), dfine_s
    # (small COCO, the old default) or rfdetr_nano: see detector.py for the measurements.
    netra_detector_model: Literal["dfine_m_obj2coco", "dfine_s_obj2coco", "dfine_s", "rfdetr_nano"] = "dfine_m_obj2coco"

    # Web search for AI (free tier). Empty = the keyless search in lookup.py.
    tavily_api_key: str = ""

    # Reading aloud ("read this"): Firecrawl OCRs the picture first and the vision model turns its text into the reply
    # (ocr.py). Empty key, or any Firecrawl failure: the vision model reads the picture itself. Key: firecrawl.dev.
    firecrawl_api_key: str = ""
    # They wait in silence, and a failure still costs the model's own read after it.
    firecrawl_timeout_s: float = 6.0

    data_dir: Path = BACKEND_DIR / "data"
    history_turns: int = 6

    # Private hosted deployments: when set, every /api/ call except /api/health must send this code in the
    # X-Netra-Code header (the app asks for it once), so a public URL can't spend the owner's API keys.
    netra_access_code: str = ""


settings = Settings()
