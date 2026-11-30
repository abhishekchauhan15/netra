"""Settings, read from backend/.env (git-ignored) or the environment."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    # ---- Vision + reasoning: which provider looks at the frame and answers.
    netra_vision_provider: Literal["claude", "openai", "gemini"] = "gemini"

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
    # minimal = near-off thinking, lowest latency. Raise to "low" if small print gets misread.
    gemini_thinking: Literal["minimal", "low", "medium", "high"] = "minimal"
    gemini_vertex_project: str = ""
    gemini_vertex_location: str = "global"
    gemini_vertex_credentials: str = ""

    # ---- Speech: "sarvam" (STT + TTS), "deepgram_elevenlabs" (Deepgram STT + ElevenLabs TTS),
    # or "browser" (the page does both itself).
    netra_speech_provider: Literal["sarvam", "deepgram_elevenlabs", "browser"] = "deepgram_elevenlabs"

    sarvam_api_key: str = ""
    sarvam_stt_model: str = "saaras:v4"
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

    data_dir: Path = BACKEND_DIR / "data"
    history_turns: int = 6


settings = Settings()
