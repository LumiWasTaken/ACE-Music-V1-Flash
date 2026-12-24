# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""Generation options of one request, as the command line, the service and saved songs hold them."""

import math
import os
import re
import secrets

from .lm.contract import MAX_DURATION_SECONDS, prepare_user_prompt, usable_caption
from .solver import DEFAULT_SAMPLER, default_steps


# Default language-model sampling per stage. The window
# penalty multiplies (negative) or divides (positive) the logit of every token among the last
# `window` tokens of the stage by `penalty` once per occurrence; window 0 turns it off.
SAMPLING_DEFAULTS = {
    "plan": {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0},
    "abc": {"temperature": 0.7, "top_k": 30, "top_p": 0.9, "penalty": 1.005, "window": 100},
    "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2, "window": 50},
}
SAMPLING_RANGES = {
    "temperature": (0.05, 2.0),
    "top_k": (1, 1000),
    "top_p": (0.01, 1.0),
    "penalty": (1.0, 2.0),
    "window": (0, 100),
}


def validate_sampling(values: dict) -> dict:
    """Sampling of every stage: the request's values where given, the defaults elsewhere.

    A request names them either nested (``{"sampling": {"music": {"top_k": 50}}}``) or flat, as
    a form posts them (``{"sampling.music.top_k": "50"}``).
    """
    nested = values.get("sampling") or {}
    out = {}
    for stage, defaults in SAMPLING_DEFAULTS.items():
        out[stage] = {}
        for name, default in defaults.items():
            value = (nested.get(stage) or {}).get(name, values.get(f"sampling.{stage}.{name}"))
            value = default if value is None or value == "" else float(value)
            low, high = SAMPLING_RANGES[name]
            if not low <= value <= high:
                raise ValueError(f"sampling {name} must be between {low} and {high}")
            if isinstance(default, int):
                if not float(value).is_integer():
                    raise ValueError(f"sampling {name} must be a whole number")
                value = int(value)
            out[stage][name] = value
    return out


def score_metas(abc: str) -> dict:
    """Key, metre and tempo of an ABC score, written the way the plan writes them.

    The plan spells keys as "B♭ major" or "F# minor", gives the metre as its numerator and the
    tempo in quarter notes per minute. A header the plan has no spelling for is left out. The
    key's mode may stand apart ("K:D minor") and the tempo may name its note value ("Q:3/8=180")
    or stand alone in quarter notes ("Q:60"), as the song page reads them; a header neither form
    matches is left out.
    """
    metas = {}
    key = re.search(r"^K:\s*([A-G])([#b]?)\s*(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', '♭')} {mode}"
    metre = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:\s*(?:(\d+)/(\d+)\s*=\s*)?(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo:
        bpm = float(tempo[3]) * (4 * int(tempo[1]) / int(tempo[2]) if tempo[1] else 1)
        metas["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
    return metas


def resolve_seed(seed):
    """Draw a missing or negative seed once so the saved inputs are reproducible."""
    return secrets.randbits(32) if seed is None or seed == "" or int(seed) < 0 else int(seed)


def validate_options(values: dict) -> dict:
    """Validate request controls before starting any model."""
    out = {
        "caption": str(values.get("caption") or "").strip(),
        "lyrics": str(values.get("lyrics") or "").strip(),
        "abc": bool(values.get("abc", True)),
        "music": bool(values.get("music", True)),
    }
    if not out["caption"]:
        raise ValueError("caption is required")
    if os.environ.get("ACEMUSIC_UNLIMITED_TEXT") != "1":
        for field_name in ("caption", "lyrics"):
            if len(out[field_name]) > 4096:
                raise ValueError(f"{field_name} must fit 4096 characters")
    for name in ("duration", "max_duration"):
        value = values.get(name)
        if value is None or value == "":
            out[name] = None
            continue
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0.08:
            raise ValueError(f"{name} must be finite and at least 0.08")
        out[name] = min(seconds, MAX_DURATION_SECONDS)
    # A user can set a shorter ceiling for this song.
    if out["duration"] is not None and out["max_duration"] is not None:
        out["duration"] = min(out["duration"], out["max_duration"])
    bpm = values.get("bpm")
    out["bpm"] = None if bpm is None or bpm == "" else float(bpm)
    if out["bpm"] is not None and not 0.08 <= out["bpm"] <= 300:
        raise ValueError("bpm must be finite and between 0.08 and 300")
    for name in ("keyscale", "timesignature"):
        out[name] = str(values.get(name) or "").strip() or None
        # Each override is placed on one line of the model's plan.
        if out[name] and re.search(r"[\r\n]|</?think>|<\|[^|]*\|>", out[name]):
            raise ValueError(f"{name} must be a single value without model markers")
    # The plan's vocal language, a code such as "en". Only kept when given, like plan_caption.
    raw_language = str(values.get("language") or "").strip()
    if raw_language:
        if re.search(r"[\r\n]|</?think>|<\|[^|]*\|>", raw_language):
            raise ValueError("language must be a single value without model markers")
        language = raw_language.lower()
        if not re.fullmatch(r"[a-z]{2,3}", language):
            raise ValueError("language must be a code such as en or ko")
        out["language"] = language
    # A description that replaces the one the model writes in its plan. The DiT is conditioned
    # on the plan's description, and the music tokens follow the plan. Only kept when given, so
    # requests without it keep their stored options unchanged.
    # A boolean only: a string such as "false" must not switch on a change to generation.
    caption_prompt = values.get("plan_caption_prompt", False)
    if caption_prompt is None:
        caption_prompt = False
    if not isinstance(caption_prompt, bool):
        raise ValueError("plan_caption_prompt must be true or false")
    plan_caption = " ".join(str(values.get("plan_caption") or "").split())
    if plan_caption:
        if len(plan_caption) > 2048:
            raise ValueError("plan_caption must fit 2048 characters")
        # The model drops a placeholder caption, and the DiT would fall back to the original.
        if usable_caption(plan_caption) is None:
            raise ValueError("plan_caption must be a description, not a placeholder such as N/A")
        # Model markers would end the plan early or break its YAML.
        if re.search(r"</?think>|<\|[^|]*\|>", plan_caption):
            raise ValueError("plan_caption cannot contain model markers such as </think>")
        out["plan_caption"] = plan_caption
        # Also put it in the model's prompt in place of the caption once the plan is written,
        # so the score and music tokens see only the given description. The whole prompt
        # must fit: past 4096 characters it would lose lyrics without a word.
        if caption_prompt:
            prepare_user_prompt(plan_caption, out["lyrics"], strict=True)
            out["plan_caption_prompt"] = True
    elif caption_prompt:
        raise ValueError("plan_caption_prompt needs plan_caption")
    out["seed"] = resolve_seed(values.get("seed"))
    out["redo"] = int(values.get("redo", 16))
    if out["redo"] not in (12, 16, 32):
        raise ValueError("redo must be 12, 16 or 32")
    out["sampler"] = values.get("sampler", DEFAULT_SAMPLER)
    if out["sampler"] not in ("euler", "euler50", "euler16", "ab3", "midpoint"):
        raise ValueError("unknown sampler")
    raw_steps = float(values.get("steps") or default_steps(out["sampler"]))
    if not 1 <= raw_steps <= 100 or not raw_steps.is_integer():
        raise ValueError("DiT steps must be an integer from 1 to 100")
    out["steps"] = int(raw_steps)
    if values.get("flash_precision") in ("BF16", "8-bit", "4-bit", "FP8", "MXFP8"):
        out["flash_precision"] = values["flash_precision"]
    if values.get("fixed_window") is True:
        out["fixed_window"] = True
    # Streaming renders windows while the music tokens arrive; otherwise the whole song is
    # rendered once after the last token.
    out["streaming"] = values.get("streaming", True) not in (False, "false", "off", "0", 0)
    raw_cfg = values.get("cfg_scale")
    out["cfg_scale"] = 1.0 if raw_cfg in (None, "") else float(raw_cfg)  # evaluated: no guidance
    if not 1 <= out["cfg_scale"] <= 20:
        raise ValueError("DiT guidance scale must be between 1 and 20")
    raw_shift = values.get("shift")
    if raw_shift not in (None, ""):
        shift_val = float(raw_shift)
        if not 0.1 <= shift_val <= 5.0:
            raise ValueError("DiT shift must be between 0.1 and 5.0")
        out["shift"] = shift_val
    if "enable_refiner" in values and values.get("enable_refiner") is not None:
        if not isinstance(values["enable_refiner"], bool):
            raise ValueError("enable_refiner must be true or false")
        out["enable_refiner"] = values["enable_refiner"]
    raw_static_gate = values.get("static_gate")
    if raw_static_gate not in (None, ""):
        gate_val = float(raw_static_gate)
        if not math.isfinite(gate_val) or not 0.0 <= gate_val <= 1.0:
            raise ValueError("static_gate must be between 0 and 1")
        if gate_val > 0.0:
            out["static_gate"] = gate_val
    raw_qc_retries = values.get("qc_retries")
    if raw_qc_retries not in (None, ""):
        retries_val = float(raw_qc_retries)
        if not retries_val.is_integer() or not 0 <= int(retries_val) <= 8:
            raise ValueError("qc_retries must be a whole number from 0 to 8")
        out["qc_retries"] = int(retries_val)
    # The optional filter after the audio decoder; kept only when on.
    strength = values.get("hissyfilter")
    strength = 0.0 if strength in (None, "", False) else float(strength)
    if not 0 <= strength <= 1:
        raise ValueError("Hissyfilter strength must be between 0 and 1")
    if strength:
        out["hissyfilter"] = strength
    out["sampling"] = validate_sampling(values)
    # A given musical score (ABC), for a cover: the language model writes its plan, then takes
    # this score in place of writing one, and goes on to the music tokens.
    score = str(values.get("score") or "").strip()
    if score:
        from .lm.stages import completed_abc_prefix

        # A cover for another voice: the whole score can move to another key by semitones, and
        # the vocal line by whole octaves (up one to have a man's song sung by a woman). The
        # moved score is what is kept with the song, so the shifts themselves are not stored
        # and a retake does not move it again.
        from .cover.transpose import shift_vocal, transpose

        for name, limit in (("score_semitones", 12), ("score_octaves", 2)):
            amount = values.get(name) or 0
            if not float(amount).is_integer() or not -limit <= int(amount) <= limit:
                raise ValueError(f"{name} must be a whole number from -{limit} to {limit}")
        score = transpose(score, int(values.get("score_semitones") or 0))
        score = shift_vocal(score, int(values.get("score_octaves") or 0))
        complete = completed_abc_prefix(score + "\n")
        if not complete:
            raise ValueError("The musical score needs a K: header and at least one complete bar")
        out["score"] = complete
        out["abc"] = True
        for name, value in score_metas(complete).items():
            if out.get(name) is None:
                out[name] = value

    if values.get("reference_tokens") is not None:
        out["reference_tokens"] = values["reference_tokens"]
    # Concurrency: how many queued new songs may be generated at once (the language model
    # decodes them together); 1 makes them one after another.
    out["concurrency"] = int(values.get("concurrency") or 1)
    if not 1 <= out["concurrency"] <= 4:
        raise ValueError("Concurrency must be 1 to 4")
    out["score_batch"] = int(values.get("score_batch", 4))
    if out["score_batch"] not in (4, 8):
        raise ValueError("ABC render batch must be 4 or 8 bars")
    return out
