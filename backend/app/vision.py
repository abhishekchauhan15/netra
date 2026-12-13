"""Netra's brain: one model call that looks at the frame and answers the spoken question.

Interchangeable providers (NETRA_VISION_PROVIDER): Claude, OpenAI or Gemini. All get the same prompt, history,
memory and frame, and must return the same JSON answer (prompts.ANSWER_SCHEMA). NETRA_VISION_FALLBACKS lists the
providers asked next when the main one fails in a way another could fix (see FALLBACK_ON).
"""

import asyncio
import time
import base64
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import anthropic
import httpx
import httpx2
import openai
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from google.oauth2 import service_account

from .config import settings
from .prompts import ANSWER_SCHEMA, SYSTEM_PROMPT, memory_block

# google-genai sends through its own copy of httpx (httpx2), whose errors are not httpx's: a Gemini timeout went uncaught
# and crashed the question with a 500 (2026-12-12). Catch both everywhere Gemini is called.
GEMINI_TIMEOUT = (httpx.TimeoutException, httpx2.TimeoutException)
GEMINI_NETWORK = (httpx.HTTPError, httpx2.HTTPError)

log = logging.getLogger("netra.vision")
IST = timezone(timedelta(hours=5, minutes=30))


class VisionError(Exception):
    """A failure the user should hear about. `message` is safe to speak/show; `status` is the HTTP code."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass
class Turn:
    user: str
    reply: str
    scene: str


@dataclass
class Answer:
    reply: str
    reply_language: str
    status: str
    intent: str
    scene: str
    details: list[dict] = field(default_factory=list)
    remember_label: str = ""
    remember_description: str = ""
    memory_match: str = ""
    action: dict = field(default_factory=dict)
    model: str = ""
    filler: str = ""   # the model's own line to say while a lookup runs ("Let me check the weather in Hubballi."), or ""
    switch_mode: str = ""   # "walk" / "guide": the mode this question moves the phone to; "stay" or "" for none


# Answer fields the model may leave out (listed as required in the schema only because strict providers want that)
OPTIONAL = ("filler", "switch_mode")
PROVIDERS = ("claude", "openai", "gemini")
# Failures another provider could fix: busy or out of quota (429/503), too slow (504), key rejected or service down
# (503), a garbled or cut-off answer (502). Not 422: a refusal would be refused elsewhere too.
FALLBACK_ON = frozenset({429, 502, 503, 504})


def provider_label(p: str | None = None) -> str:
    p = p or settings.netra_vision_provider
    if p == "openai":
        return settings.openai_model
    if p == "gemini":
        return settings.gemini_model
    return settings.netra_model


def provider_ready(p: str | None = None) -> bool:
    p = p or settings.netra_vision_provider
    if p == "openai":
        return bool(settings.openai_api_key)
    if p == "gemini":
        return bool(settings.gemini_api_key or settings.gemini_vertex_project)
    return bool(settings.anthropic_api_key)


# ---------------------------------------------------------------- shared prompt pieces
def _context(question: str, language_hint: str) -> str:
    now = datetime.now(IST)
    return (
        f"Today is {now:%A %d %B %Y}, {now:%H:%M} IST. "
        f"Speech-to-text heard language: {language_hint or 'unknown'}.\n"
        f'User said: "{question}"'
    )


def _frame_note(has_frame: bool, camera: str = "environment") -> str:
    if not has_frame:
        return "No camera frame this time (camera off or unavailable).\n"
    # Explicit edge -> move tables: models mix up "swap left and right" (measured 2026-11-30), not a lookup.
    if camera == "user":
        # A laptop webcam faces the user and the photo is not mirrored, so the image's left is their right.
        return ("Camera frame captured as they finished speaking. This camera FACES THE USER (laptop webcam), "
                "so it sees them from the front. Text in the image reads normally. For directions use exactly "
                "this table: object cut off at the image's RIGHT edge -> tell them to move it to THEIR RIGHT; "
                "cut off at the image's LEFT edge -> move it to THEIR LEFT; cut off at the top -> move it down; "
                "cut off at the bottom -> move it up. Because it faces them, it shows the user and what is "
                "BEHIND them, not what is in front of them: for questions about their surroundings, say that "
                "first in one short phrase, then describe what you can see.\n")
    if camera == "photo":
        return "This is a photo the user uploaded, not a live camera view. Don't give framing directions.\n"
    return ("Camera frame captured as they finished speaking. The camera faces outward from their chest. "
            "For directions use exactly this table: object cut off at the image's RIGHT edge -> tell them to "
            "move it to THEIR LEFT; cut off at the image's LEFT edge -> move it to THEIR RIGHT; cut off at the "
            "top -> move it down; cut off at the bottom -> move it up.\n")


def _parse(text: str | None, request_id: str, model: str) -> Answer:
    if not text:
        log.error("No text in model response %s", request_id)
        raise VisionError("Netra didn't come up with an answer. Please ask again.", 502)
    try:
        data = json.loads(text)
        fields = {k: data[k] for k in ANSWER_SCHEMA["required"] if k not in OPTIONAL}
        return Answer(**fields, **{k: data.get(k) or "" for k in OPTIONAL}, model=model)
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        log.error("Model answer was not the expected JSON (request %s): %r", request_id, text[:500], exc_info=e)
        raise VisionError("Netra's answer came back garbled. Please ask again.", 502) from e


# ---------------------------------------------------------------- Claude
_claude: anthropic.AsyncAnthropic | None = None


def get_client() -> anthropic.AsyncAnthropic:
    global _claude
    if not settings.anthropic_api_key:
        raise VisionError(
            "Netra's vision service isn't set up: ANTHROPIC_API_KEY is missing. "
            "Add it to backend/.env and restart the server.",
            status=503,
        )
    if _claude is None:
        # Spoken answers must be quick: fail fast and retry once instead of hanging for minutes.
        _claude = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key, timeout=30.0, max_retries=1)
    return _claude


def build_messages(
    question: str, language_hint: str, image_jpeg_b64: str | None, history: list[Turn], camera: str = "environment"
) -> list[dict]:
    """Claude-format messages."""
    messages: list[dict] = []
    for t in history:
        messages.append({"role": "user", "content": t.user})
        messages.append({"role": "assistant", "content": json.dumps({"reply": t.reply, "scene": t.scene})})
    text = _frame_note(bool(image_jpeg_b64), camera) + _context(question, language_hint)
    content: list[dict] = []
    if image_jpeg_b64:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_jpeg_b64}})
    content.append({"type": "text", "text": text})
    messages.append({"role": "user", "content": content})
    return messages


async def _answer_claude(question, language_hint, image_jpeg_b64, history, memory_items, camera="environment") -> Answer:
    client = get_client()
    system = [
        {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": memory_block(memory_items)},
    ]
    kwargs: dict = dict(
        model=settings.netra_model,
        max_tokens=4000,
        system=system,
        messages=build_messages(question, language_hint, image_jpeg_b64, history, camera),
        output_config={"effort": settings.netra_effort, "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
    )
    try:
        if settings.netra_refusal_fallback:
            resp = await client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            resp = await client.messages.create(**kwargs)
    except anthropic.AuthenticationError as e:
        log.error("Claude rejected the API key", exc_info=e)
        raise VisionError("Netra's vision key was rejected. Check ANTHROPIC_API_KEY in backend/.env.", 503) from e
    except anthropic.RateLimitError as e:
        log.warning("Claude rate limited", exc_info=e)
        raise VisionError("Netra is getting too many questions right now. Wait a few seconds and ask again.", 429) from e
    except anthropic.BadRequestError as e:
        log.error("Claude rejected the request: %s", e.message, exc_info=e)
        raise VisionError("Netra couldn't read that picture. Please ask again.", 502) from e
    except anthropic.APIStatusError as e:
        log.error("Claude returned HTTP %s", e.status_code, exc_info=e)
        raise VisionError("Netra's vision service had a problem. Please ask again in a moment.", 502) from e
    except anthropic.APITimeoutError as e:
        log.warning("Claude timed out", exc_info=e)
        raise VisionError("Netra took too long to look. Please ask again.", 504) from e
    except anthropic.APIConnectionError as e:
        log.warning("Could not reach Claude", exc_info=e)
        raise VisionError("Netra can't reach the internet right now. Check the connection and ask again.", 503) from e

    if resp.stop_reason == "refusal":
        log.warning("Claude declined: %s", getattr(resp, "stop_details", None))
        raise VisionError("Netra can't help with that one.", 422)
    if resp.stop_reason == "max_tokens":
        log.error("Answer cut off at max_tokens (request %s)", resp._request_id)
        raise VisionError("Netra's answer got cut off. Please ask a shorter question.", 502)
    text = next((b.text for b in resp.content if b.type == "text"), None)
    return _parse(text, resp._request_id, resp.model)


# ---------------------------------------------------------------- OpenAI
_openai: openai.AsyncOpenAI | None = None


def get_openai() -> openai.AsyncOpenAI:
    global _openai
    if not settings.openai_api_key:
        raise VisionError(
            "Netra's vision service isn't set up: OPENAI_API_KEY is missing. "
            "Add it to backend/.env and restart the server.",
            status=503,
        )
    if _openai is None:
        _openai = openai.AsyncOpenAI(api_key=settings.openai_api_key, timeout=30.0, max_retries=1)
    return _openai


def build_openai_messages(
    question: str, language_hint: str, image_jpeg_b64: str | None, history: list[Turn], memory_items: list[dict],
    camera: str = "environment",
) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + memory_block(memory_items)}]
    for t in history:
        messages.append({"role": "user", "content": t.user})
        messages.append({"role": "assistant", "content": json.dumps({"reply": t.reply, "scene": t.scene})})
    content: list[dict] = []
    if image_jpeg_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + image_jpeg_b64, "detail": settings.openai_image_detail},
        })
    content.append({"type": "text", "text": _frame_note(bool(image_jpeg_b64), camera) + _context(question, language_hint)})
    messages.append({"role": "user", "content": content})
    return messages


async def _answer_openai(question, language_hint, image_jpeg_b64, history, memory_items, camera="environment") -> Answer:
    client = get_openai()
    try:
        resp = await client.chat.completions.create(
            model=settings.openai_model,
            max_completion_tokens=1200,
            messages=build_openai_messages(question, language_hint, image_jpeg_b64, history, memory_items, camera),
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "netra_answer", "strict": True, "schema": ANSWER_SCHEMA},
            },
        )
    except openai.AuthenticationError as e:
        log.error("OpenAI rejected the API key", exc_info=e)
        raise VisionError("Netra's vision key was rejected. Check OPENAI_API_KEY in backend/.env.", 503) from e
    except openai.RateLimitError as e:
        log.warning("OpenAI rate limited or out of quota", exc_info=e)
        raise VisionError("Netra is getting too many questions right now. Wait a few seconds and ask again.", 429) from e
    except openai.BadRequestError as e:
        log.error("OpenAI rejected the request: %s", e.message, exc_info=e)
        raise VisionError("Netra couldn't read that picture. Please ask again.", 502) from e
    except openai.APITimeoutError as e:
        log.warning("OpenAI timed out", exc_info=e)
        raise VisionError("Netra took too long to look. Please ask again.", 504) from e
    except openai.APIConnectionError as e:
        log.warning("Could not reach OpenAI", exc_info=e)
        raise VisionError("Netra can't reach the internet right now. Check the connection and ask again.", 503) from e
    except openai.APIStatusError as e:
        log.error("OpenAI returned HTTP %s", e.status_code, exc_info=e)
        raise VisionError("Netra's vision service had a problem. Please ask again in a moment.", 502) from e

    choice = resp.choices[0]
    if getattr(choice.message, "refusal", None):
        log.warning("OpenAI declined (request %s): %s", resp.id, choice.message.refusal)
        raise VisionError("Netra can't help with that one.", 422)
    if choice.finish_reason == "length":
        log.error("OpenAI answer cut off at max_tokens (request %s)", resp.id)
        raise VisionError("Netra's answer got cut off. Please ask a shorter question.", 502)
    return _parse(choice.message.content, resp.id, resp.model)


# ---------------------------------------------------------------- Gemini
_gemini: genai.Client | None = None


def get_gemini() -> genai.Client:
    global _gemini
    if _gemini is not None:
        return _gemini
    http = genai_types.HttpOptions(timeout=12_000)  # ms; they're waiting in silence, and normal answers take 1-7 s
    if settings.gemini_api_key:
        _gemini = genai.Client(api_key=settings.gemini_api_key, http_options=http)
    elif settings.gemini_vertex_project:
        creds = None
        if settings.gemini_vertex_credentials:
            creds = service_account.Credentials.from_service_account_file(
                settings.gemini_vertex_credentials, scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
        _gemini = genai.Client(vertexai=True, project=settings.gemini_vertex_project,
                               location=settings.gemini_vertex_location, credentials=creds, http_options=http)
    else:
        raise VisionError(
            "Netra's vision service isn't set up: GEMINI_API_KEY is missing. "
            "Get a free key at aistudio.google.com, add it to backend/.env and restart the server.",
            status=503,
        )
    return _gemini


def build_gemini_contents(
    question: str, language_hint: str, image_jpeg_b64: str | None, history: list[Turn], camera: str = "environment",
    wav: bytes | None = None, around: dict | None = None,
) -> list[genai_types.Content]:
    contents: list[genai_types.Content] = []
    for t in history:
        contents.append(genai_types.Content(role="user", parts=[genai_types.Part(text=t.user)]))
        contents.append(genai_types.Content(role="model", parts=[genai_types.Part(text=json.dumps({"reply": t.reply, "scene": t.scene}))]))
    parts: list[genai_types.Part] = []
    if image_jpeg_b64:
        parts.append(genai_types.Part.from_bytes(data=base64.b64decode(image_jpeg_b64), mime_type="image/jpeg"))
    parts.append(genai_types.Part(text=_frame_note(bool(image_jpeg_b64), camera) + _context(question, language_hint)))
    if around and around.get("city"):
        parts.append(genai_types.Part(text=f"(They are in {around['city']}. Places there: {', '.join(around['names'][:150])}. If they name a "
                                           "place that really sounds like one of these, use this spelling. If none does, give the name as you hear it; never "
                                           "swap it for a different place just because it is on this list.)"))
    if wav:
        parts.append(genai_types.Part.from_bytes(data=wav, mime_type="audio/wav"))
        parts.append(genai_types.Part(text="(That is the recording of what they said. The transcript is automatic and often gets Indian names of "
                                           "people and places wrong. Where they differ, trust what you hear.)"))
    contents.append(genai_types.Content(role="user", parts=parts))
    return contents


async def _answer_gemini(question, language_hint, image_jpeg_b64, history, memory_items, camera="environment", wav=None, around=None,
                         quick_fail: bool = False) -> Answer:
    """quick_fail: another provider is asked next, so a busy (5xx) or slow Gemini fails at once instead of being retried.
    Its 503s came after ~2.4 s each and its timeouts after 12 s (log, 2026-12-13): a retry on top of that is a long
    silence for a blind user, while the next provider is a fresh queue. 429 still tries the other Gemini model (own quota,
    and it fails fast)."""
    client = get_gemini()
    config = genai_types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT + "\n\n" + memory_block(memory_items),
        response_mime_type="application/json",
        response_json_schema=ANSWER_SCHEMA,
        max_output_tokens=4000,   # a whole page read aloud (intent "read")
        thinking_config=genai_types.ThinkingConfig(thinking_level=settings.gemini_thinking.upper()),
    )
    contents = build_gemini_contents(question, language_hint, image_jpeg_b64, history, camera, wav, around)
    # Overloaded (5xx): retry the same model once after a short pause, then the fallback model.
    # Out of quota (429): straight to the fallback, which has its own free quota (15 requests a minute per model).
    attempts = [settings.gemini_model, settings.gemini_model, settings.gemini_fallback_model]
    out_of_quota = set()
    try:
        for i, model in enumerate(attempts):
            if model in out_of_quota:
                continue
            t0 = time.perf_counter()
            took = lambda: int((time.perf_counter() - t0) * 1000)  # noqa: E731
            try:
                resp = await client.aio.models.generate_content(model=model, contents=contents, config=config)
                usage = getattr(resp, "usage_metadata", None)
                log.info("gemini model=%s try=%d %d ms tokens in=%s thinking=%s out=%s", model, i + 1, took(),
                         getattr(usage, "prompt_token_count", None), getattr(usage, "thoughts_token_count", None),
                         getattr(usage, "candidates_token_count", None))
                break
            except GEMINI_TIMEOUT:
                # Slow today: one go on the other model, not a second wait on this one.
                if quick_fail or model == attempts[-1] or not attempts[-1]:
                    log.warning("Gemini %s timed out after %d ms (%s)", model, took(), "another provider is next" if quick_fail else "last try")
                    raise
                log.warning("Gemini %s took too long (%d ms), trying %s", model, took(), attempts[-1])
                out_of_quota.add(model)
            except genai_errors.ServerError as e:
                if quick_fail or i == len(attempts) - 1 or not model:
                    raise
                log.warning("Gemini %s busy (HTTP %s) after %d ms, retrying with %s", model, e.code, took(), attempts[i + 1])
                await asyncio.sleep(0.6)
            except genai_errors.ClientError as e:
                if e.code != 429 or attempts[-1] in ("", model):
                    raise
                log.warning("Gemini %s is out of quota for now, trying %s", model, attempts[-1])
                out_of_quota.add(model)
    except genai_errors.ClientError as e:
        log.error("Gemini rejected the request: HTTP %s %s %s", e.code, e.status, e.message, exc_info=e)
        if e.code in (401, 403):
            raise VisionError("Netra's vision key was rejected. Check GEMINI_API_KEY in backend/.env.", 503) from e
        if e.code == 429:
            raise VisionError("Netra is getting too many questions right now. Wait a few seconds and ask again.", 429) from e
        if e.code == 404:
            raise VisionError(f"The Gemini model {settings.gemini_model} isn't available. Set GEMINI_MODEL in backend/.env.", 503) from e
        raise VisionError("Netra couldn't read that picture. Please ask again.", 502) from e
    except genai_errors.ServerError as e:
        log.error("Gemini server error HTTP %s", e.code, exc_info=e)
        raise VisionError("Netra's vision service had a problem. Please ask again in a moment.", 502) from e
    except GEMINI_TIMEOUT as e:
        log.warning("Gemini timed out", exc_info=e)
        raise VisionError("Netra took too long to look. Please ask again.", 504) from e
    except GEMINI_NETWORK as e:
        log.warning("Could not reach Gemini", exc_info=e)
        raise VisionError("Netra can't reach the internet right now. Check the connection and ask again.", 503) from e

    feedback = getattr(resp, "prompt_feedback", None)
    if feedback is not None and getattr(feedback, "block_reason", None):
        log.warning("Gemini blocked the prompt: %s", feedback.block_reason)
        raise VisionError("Netra can't help with that one.", 422)
    cand = (resp.candidates or [None])[0]
    reason = str(getattr(cand, "finish_reason", "") or "")
    if reason.endswith("MAX_TOKENS"):
        log.error("Gemini answer cut off at max_output_tokens")
        raise VisionError("Netra's answer got cut off. Please ask a shorter question.", 502)
    if any(reason.endswith(r) for r in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY")):
        log.warning("Gemini stopped for %s", reason)
        raise VisionError("Netra can't help with that one.", 422)
    return _parse(resp.text, getattr(resp, "response_id", "") or "gemini", getattr(resp, "model_version", None) or settings.gemini_model)


async def answer(
    question: str,
    language_hint: str,
    image_jpeg_b64: str | None,
    history: list[Turn],
    memory_items: list[dict],
    camera: str = "environment",
    wav: bytes | None = None,
    around: dict | None = None,
) -> Answer:
    """wav: their recording, so a misheard name can still be understood (only Gemini can listen).
    around: {city, names} of places near them, for the same reason.
    camera: "environment" (faces outward: the device, a phone's back camera), "user" (webcam facing the
    user, so left/right are swapped for directions) or "photo" (an uploaded picture).
    The main provider first, then NETRA_VISION_FALLBACKS (only those with a key) when it fails with a FALLBACK_ON status;
    the recording and place names are Gemini-only hints, so a fallback answers from the transcript alone. When every
    provider fails, the main one's error is raised (each failure is logged)."""
    providers = chain()
    failed: list[tuple[str, VisionError]] = []
    for i, p in enumerate(providers):
        more = i < len(providers) - 1
        t0 = time.perf_counter()
        try:
            if p == "openai":
                ans = await _answer_openai(question, language_hint, image_jpeg_b64, history, memory_items, camera)
            elif p == "gemini":
                ans = await _answer_gemini(question, language_hint, image_jpeg_b64, history, memory_items, camera, wav, around,
                                           quick_fail=more)
            else:
                ans = await _answer_claude(question, language_hint, image_jpeg_b64, history, memory_items, camera)
        except VisionError as e:
            failed.append((p, e))
            if e.status not in FALLBACK_ON:
                raise   # a refusal: another model would refuse too
            if more:
                log.warning("%s failed after %d ms (HTTP %s: %s); asking %s instead", provider_label(p),
                            int((time.perf_counter() - t0) * 1000), e.status, e.message, provider_label(providers[i + 1]))
                continue
            if len(failed) > 1:
                log.error("Every vision provider failed: %s", "; ".join(f"{provider_label(q)} HTTP {x.status} ({x.message})" for q, x in failed))
            raise failed[0][1]
        if failed:
            log.info("answered by the fallback %s after %s failed", ans.model, ", ".join(provider_label(q) for q, _ in failed))
        return ans
    raise VisionError("Netra has no vision provider set up. Set NETRA_VISION_PROVIDER in backend/.env.", 503)


def chain() -> list[str]:
    """The main provider, then each NETRA_VISION_FALLBACKS provider that has a key, in that order."""
    order = [settings.netra_vision_provider]
    for p in (x for x in settings.netra_vision_fallbacks.split(",") if x):
        if p not in order and provider_ready(p):
            order.append(p)
    return order


def fallback_labels() -> list[str]:
    """The models asked when the main one fails, for /api/health."""
    return [provider_label(p) for p in chain()[1:]]
