"""ACE Music Studio v8 — Staged Cover & Song Workbench (`127.0.0.1:7860`).

Implements the 3-Stage Consumer & Creator Iteration Loop:
  1. `AI Cover Workbench` — (1) Instant Range Analysis & Preset Recommendations -> (2) Fast 18s Chorus Audition
     (3 takes side-by-side in ~6s) -> (3) Full Render + `<0.25s` Live Stem Mixer (Vocal Gain, Compression, Reverb,
     Backing Harmonies toggle) + `3s` Surgical Vocal Glitch Fixer (`[start_sec..end_sec]`).
  2. `Generate`           — Uncapped Full-Song Stock ACE (`--no-refiner` default) + Dual-Tier `RVC v2 48k` / `YingMusic-SVC`.
  3. `Surgical Inpaint`   — Seamless lyric/melody phrase replacement + focused 22s Before/After Excerpts (`0.0` outside diff).
  4. `Extend`             — Blip-free `380 ms` valley-aligned sliding-context streaming continuation (`0%` static).
  5. `Understand`         — Reverse audio understanding -> BPM, Key, Time Signature, Caption, ABC, Lyrics.
  6. `VoiceBank & RVC v2` — Instant Zero-Shot enrollment + 1-click Dedicated 48 kHz RVC v2 + FAISS index training.

Safety: ALL `<audio>` / `gr.Audio` components strictly enforce `autoplay=False`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

try:
    import gradio_client.snippet  # noqa: F401
except ModuleNotFoundError:
    _snip = types.ModuleType("gradio_client.snippet")
    _snip.generate_code_snippets = lambda *a, **k: {}  # type: ignore[attr-defined]
    sys.modules["gradio_client.snippet"] = _snip

import gradio as gr
import torch

from .cli import (
    run_cover_workflow,
    run_extend_workflow,
    run_generate_workflow,
    run_inpaint_workflow,
    understand_audio_file,
)
from .cover_pipeline import (
    analyze_cover_and_recommend,
    audition_chorus_takes,
    mix_project_stems_fast,
    reroll_vocal_region_fast,
)
from .paths import outputs_root
from .voicebank_v2 import DEFAULT_VOICE_SOURCES, VoiceBankV2

DARK_STUDIO_CSS = """
.gradio-container { background-color: #0b0f17 !important; color: #e6edf3 !important; max-width: 1240px !important; }
.studio-header { border-bottom: 1px solid #21262d; padding-bottom: 0.6rem; margin-bottom: 0.8rem; }
"""


def _voice_choices(vb_dir: str | None = None) -> list[str]:
    vb = VoiceBankV2(root_dir=vb_dir if vb_dir else None)
    enrolled = [v["voice_name"] for v in vb.list_voices() if "voice_name" in v]
    preferred: list[str] = []
    avail_defaults = [k for k in preferred if (k in enrolled) or (k in DEFAULT_VOICE_SOURCES and DEFAULT_VOICE_SOURCES[k].exists())]
    seen = set()
    out: list[str] = ["(None)"]
    seen.add("(None)")
    for name in [*avail_defaults, *enrolled]:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _ui_preview_voice_key(voice_choice: str) -> str:
    if not voice_choice or voice_choice == "(None)":
        return "Auto (Model Plan)"
    try:
        prof = VoiceBankV2().resolve_or_enroll(voice_choice)
        return f"{prof.recommended_keyscale} ({prof.voice_gender} {prof.vocal_register}, f0={prof.median_f0_hz}->{prof.target_singing_f0_hz} Hz)"
    except Exception:
        return "Auto (Enroll on first run)"


def _new_ui_run_dir(prefix: str) -> Path:
    base = outputs_root() / "studio_ui_runs"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{prefix}_", dir=str(base)))


def _resolve_src(src_audio: str | None, src_url: str) -> str:
    src = src_url.strip() if (src_url and src_url.strip()) else src_audio
    if not src:
        raise gr.Error("Upload a song file or paste a local path / URL first.")
    return src


def _handle_analyze_cover(src_audio: str | None, src_url: str, voice_choice: str) -> tuple[str, float, str]:
    src = _resolve_src(src_audio, src_url)
    if not voice_choice or voice_choice == "(None)":
        raise gr.Error("Select a target singer voice first.")
    rep = analyze_cover_and_recommend(src, voice_choice)
    lines = [f"### Range & Mix Diagnosis\n{rep['summary_advice']}\n", "**Recommended Presets:**"]
    for p in rep["recommended_presets"]:
        lines.append(
            f"- **{p['label']}** -> `pitch_mode={p['pitch_mode']}`, `engine={p['svc_variant']}`, "
            f"`harmonies={p['harmony_mode']}` (chorus p90 `{p['expected_p90_f0_hz']} Hz`)"
        )
    return "\n".join(lines), float(rep["chorus_window_sec"][0]), json.dumps(rep, indent=2)


def _handle_audition_chorus(
    src_audio: str | None,
    src_url: str,
    voice_choice: str,
    chorus_start_sec: float,
) -> tuple[str | None, str | None, str | None, str]:
    src = _resolve_src(src_audio, src_url)
    if not voice_choice or voice_choice == "(None)":
        raise gr.Error("Select a target singer voice first.")
    out_dir = _new_ui_run_dir("audition")
    rep = audition_chorus_takes(
        src,
        voice_choice,
        out_dir,
        start_sec=(float(chorus_start_sec) if chorus_start_sec and float(chorus_start_sec) > 0 else None),
        duration_sec=18.0,
    )
    takes = rep.get("takes", [])
    a1 = takes[0]["flac"] if len(takes) > 0 else None
    a2 = takes[1]["flac"] if len(takes) > 1 else None
    a3 = takes[2]["flac"] if len(takes) > 2 else None
    return a1, a2, a3, json.dumps(rep, indent=2)


def _resolve_voice_input(voice_choice: str, inline_voice_audio: str | None = None) -> str | None:
    if inline_voice_audio and str(inline_voice_audio).strip():
        return str(inline_voice_audio).strip()
    if not voice_choice or voice_choice == "(None)":
        return None
    return voice_choice


def _require_rights_confirmation(confirmed: bool) -> None:
    if not confirmed:
        raise gr.Error(
            "Please check the Rights & Voice Consent confirmation box at the top before uploading or processing "
            "songs/voices. Only use your own original audio, your own voice, or sources you have explicit legal permission for."
        )


def _handle_cover(
    src_audio: str | None,
    src_url: str,
    mode: str,
    voice_choice: str,
    inline_voice_audio: str | None,
    pitch_mode: str,
    svc_variant: str,
    harmony_mode: str,
    lead_gain_db: float,
    semitone_shift: int,
    prompt: str,
    lyrics: str,
    strength: float,
    fireflow: bool,
    steps: int,
    cfg_scale: float,
    seed: int,
    rights_confirmed: bool = False,
) -> tuple[str | None, str, str]:
    _require_rights_confirmation(rights_confirmed)
    src = _resolve_src(src_audio, src_url)
    out_dir = _new_ui_run_dir("cover")
    v_target = _resolve_voice_input(voice_choice, inline_voice_audio)
    ns = argparse.Namespace(
        source=src,
        mode=mode,
        voice=v_target,
        voice_mode="svc_3stem",
        pitch_mode="sweetspot_key" if mode == "sweetspot_key" else pitch_mode,
        svc_variant=svc_variant or "rvc_v2",
        harmony_mode=harmony_mode,
        lead_gain_db=float(lead_gain_db),
        semitone_shift=int(semitone_shift),
        refiner=False,
        prompt=prompt or "High-fidelity studio cover",
        lyrics=lyrics or "",
        strength=float(strength),
        fireflow_inversion=bool(fireflow),
        candidates=3,
        steps=int(steps),
        cfg_scale=float(cfg_scale),
        seed=int(seed),
        voicebank_dir=None,
        out_dir=str(out_dir),
    )
    rep = run_cover_workflow(ns)
    flac_out = rep.get("outputs", {}).get("flac") or rep.get("outputs", {}).get("final_master_flac")
    # Locate mix_cache project dir for instant <0.25s post-mix faders
    proj_dir = str(out_dir)
    if not (out_dir / "_mix_cache").is_dir() and rep.get("svc_3stem_telemetry", {}).get("mix_cache_dir"):
        proj_dir = str(Path(rep["svc_3stem_telemetry"]["mix_cache_dir"]).parent)
    return flac_out, proj_dir, json.dumps(rep, indent=2)


def _handle_live_mix(
    project_dir: str,
    harmony_mode: str,
    lead_gain_db: float,
    reverb_wet_db: float,
    comp_amount: float,
    duck_db: float,
) -> tuple[str | None, str]:
    if not project_dir or not Path(project_dir).is_dir():
        raise gr.Error("Render a full cover first so cached stems are available.")
    rep = mix_project_stems_fast(
        project_dir,
        harmony_mode=harmony_mode,
        lead_gain_db=float(lead_gain_db),
        reverb_wet_db=float(reverb_wet_db),
        comp_amount=float(comp_amount),
        duck_db=float(duck_db),
    )
    return rep["outputs"]["flac"], json.dumps(rep, indent=2)


def _handle_region_reroll(
    project_dir: str,
    start_sec: float,
    end_sec: float,
    svc_variant: str,
    extra_semitone: int,
) -> tuple[str | None, str]:
    if not project_dir or not Path(project_dir).is_dir():
        raise gr.Error("Render a full cover first so cached stems are available.")
    if float(end_sec) <= float(start_sec) + 0.3:
        raise gr.Error("Enter a valid region (End Sec must be at least 0.3s after Start Sec).")
    rep = reroll_vocal_region_fast(
        project_dir,
        start_sec=float(start_sec),
        end_sec=float(end_sec),
        svc_variant=svc_variant,
        extra_semitone_shift=int(extra_semitone),
    )
    return rep["outputs"]["flac"], json.dumps(rep, indent=2)


def _handle_generate(
    prompt: str,
    lyrics: str,
    instrumental: bool,
    voice_choice: str,
    inline_voice_audio: str | None,
    svc_variant: str,
    pitch_mode: str,
    enable_refiner: bool,
    keyscale_override: str,
    bpm: int,
    duration: int,
    steps: int,
    cfg_scale: float,
    seed: int,
    rights_confirmed: bool = False,
) -> tuple[str | None, str]:
    if not instrumental and (inline_voice_audio or (voice_choice and voice_choice != "(None)")):
        _require_rights_confirmation(rights_confirmed)
    out_dir = _new_ui_run_dir("gen")
    v_target = None if instrumental else _resolve_voice_input(voice_choice, inline_voice_audio)
    ns = argparse.Namespace(
        prompt=prompt or "Modern studio production",
        lyrics=lyrics or "",
        instrumental=bool(instrumental),
        voice=v_target,
        voice_ref=None,
        voice_mode="svc_3stem",
        svc_variant=svc_variant or "rvc_v2",
        pitch_mode=pitch_mode or "auto_comfort",
        harmony_mode="auto",
        lead_gain_db=0.0,
        refiner=bool(enable_refiner),
        semitone_shift=0,
        beat_ref=None,
        bpm=int(bpm) if bpm and int(bpm) > 0 else None,
        keyscale=keyscale_override.strip() or None,
        duration=int(duration) if duration and int(duration) > 0 else None,
        candidates=3,
        seed=int(seed),
        steps=int(steps),
        cfg_scale=float(cfg_scale),
        existing_mix=None,
        voicebank_dir=None,
        out_dir=str(out_dir),
    )
    rep = run_generate_workflow(ns)
    return rep["outputs"]["final_master_flac"], json.dumps(rep, indent=2)


def _handle_inpaint(
    src_audio: str,
    start_sec: float,
    end_sec: float,
    voice_choice: str,
    prompt: str,
    lyrics: str,
    best_of_k: int,
    splice_ms: float,
    steps: int,
    cfg_scale: float,
    seed: int,
    rights_confirmed: bool = False,
) -> tuple[str | None, str | None, str]:
    _require_rights_confirmation(rights_confirmed)
    if not src_audio:
        raise gr.Error("Please upload an audio track to surgically inpaint.")
    out_dir = _new_ui_run_dir("inpaint")
    ns = argparse.Namespace(
        source=src_audio,
        start_sec=float(start_sec),
        end_sec=float(end_sec),
        voice=None if (not voice_choice or voice_choice == "(None)") else voice_choice,
        voice_mode="svc_3stem",
        refiner=False,
        prompt=prompt or "Studio section replacement",
        lyrics=lyrics or "",
        best_of_k=int(best_of_k),
        splice_ms=float(splice_ms),
        replacement_audio=None,
        steps=int(steps),
        cfg_scale=float(cfg_scale),
        seed=int(seed),
        voicebank_dir=None,
        out_dir=str(out_dir),
    )
    rep = run_inpaint_workflow(ns)
    return rep["outputs"]["excerpt_after_flac"], rep["outputs"]["master_flac"], json.dumps(rep, indent=2)


def _handle_extend(
    src_audio: str,
    extend_sec: float,
    voice_choice: str,
    prompt: str,
    lyrics: str,
    seed: int,
    rights_confirmed: bool = False,
) -> tuple[str | None, str | None, str]:
    _require_rights_confirmation(rights_confirmed)
    if not src_audio:
        raise gr.Error("Please upload an audio track to extend.")
    out_dir = _new_ui_run_dir("extend")
    ns = argparse.Namespace(
        source=src_audio,
        extend_sec=float(extend_sec),
        cut_sec=None,
        voice=None if (not voice_choice or voice_choice == "(None)") else voice_choice,
        voice_mode="svc_3stem",
        refiner=False,
        prompt=prompt or "Seamless studio continuation",
        lyrics=lyrics or "",
        seed=int(seed),
        voicebank_dir=None,
        out_dir=str(out_dir),
    )
    rep = run_extend_workflow(ns)
    return rep["outputs"]["seam_preview_flac"], rep["outputs"]["flac"], json.dumps(rep, indent=2)


def _handle_understand(src_audio: str) -> tuple[str, str]:
    if not src_audio:
        raise gr.Error("Please upload an audio track to analyze.")
    out_dir = _new_ui_run_dir("understand")
    rep = understand_audio_file(src_audio, out_dir=out_dir)
    md = (out_dir / "understand_report.md").read_text(encoding="utf-8")
    return md, json.dumps(rep, indent=2)


def _handle_enroll(
    voice_name: str,
    uploaded_audio: str | None,
    folder_path: str,
    subtitle_file: str | None,
    delivery_mode: str,
    scale_mode: str,
    train_rvc: bool,
    rvc_steps: int,
    rights_confirmed: bool = False,
) -> tuple[str | None, str]:
    _require_rights_confirmation(rights_confirmed)
    source: str | None = folder_path.strip() if folder_path and folder_path.strip() else uploaded_audio
    if not source:
        raise gr.Error("Provide either an uploaded voice clip or a local directory path of 1..50 character clips.")
    prof = VoiceBankV2().enroll(
        source=source,
        voice_name=voice_name.strip() or None,
        subtitle_path=subtitle_file or None,
        delivery_mode=delivery_mode,
        preferred_scale_mode=scale_mode,
        force=True,
    )
    out_meta: dict[str, Any] = {"voice_profile": prof.to_dict()}
    if train_rvc:
        from .rvc_v2_48k import ensure_rvc_v2_voice_trained

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        out_meta["rvc_v2_48k"] = ensure_rvc_v2_voice_trained(prof, device=dev, total_steps=int(rvc_steps), force_retrain=True)
    new_choices = _voice_choices()
    return (
        prof.clean_ref_48k_wav,
        json.dumps(out_meta, indent=2),
        gr.update(choices=new_choices, value=prof.voice_name),
        gr.update(choices=new_choices, value=prof.voice_name),
        gr.update(choices=new_choices),
        gr.update(choices=new_choices),
    )


def build_studio_app() -> gr.Blocks:
    """Construct the modern dark-mode Studio Workbench (all audio components strictly `autoplay=False`)."""
    with gr.Blocks(title="ACE Music Studio — Local AI Music & Voice Workbench") as demo:
        gr.Markdown(
            "<div class='studio-header'><h2>ACE Music Studio — Local AI Song, Instrumental &amp; Voice Workbench (Experimental)</h2>"
            "<p>48 kHz RVC v2 + Karaoke De-Harmony • Auto Rap / Singing / Creature / Duck Modes • 18s Chorus Audition • &lt;0.25s Live Stem Mixer</p></div>"
        )
        with gr.Accordion("Experimental Tuning Wizard & Known Song Edge-Cases (Click to Expand)", open=False):
            gr.Markdown(
                "### Quick Troubleshooting Wizard (Experimental Release)\n"
                "Full-song diffusion + local 4-stem vocal timbre conversion has per-song edge-cases. Default settings aim for clean general results, "
                "and every project caches its stems so you can fix most quirks in **`~0.2 s` on CPU** without re-generating the song:\n\n"
                "- **Intro/Chorus Sounds Muffled After Voice Conversion (Choir Stabs or Hype Ad-Libs Missing):** "
                "`lead_only` harmony safety mutes the backing vocal stem to block duet bleed. On songs with instrumental choir stabs or rap ad-libs, "
                "open **Step 3: Live Stem Mixer** and switch **Harmony Mode -> `original_harmonies`** (`0.2 s` instant re-mix).\n"
                "- **Rap / Spoken Voice Sounds Too Deep or 'Not Like Them':** "
                "`auto_octave` shifts in whole `±12` semitone octaves to keep sung melodies in key, which can drop an energetic `210 Hz` rap take down to `105 Hz`. "
                "For rap/spoken voices, set **Pitch Mode -> `manual`** and try **`-4` to `-6` semitones** (rap doesn't clash with chord keys!).\n"
                "- **High Notes Crack or Sound Strained:** "
                "Run **Step 2: 18s Chorus Audition** first, or shift **Semitone Shift** by `-2` to `-3` semitones with `sweetspot_key`.\n"
                "- **Brushed Jazz Cymbals / Hi-Hats Sound Metallic or Washy:** "
                "Certain diffusion seeds smear `6–14 kHz` cymbal transients — re-roll with a new **Seed** or toggle **SpecRefiner-4096** ON.\n"
                "- **Found a New Edge-Case?** Check `post_gen_advisories` in the JSON report box — feedback and edge-case reports are super welcome!"
            )
        rights_confirmed = gr.Checkbox(
            label=(
                "Rights & Consent Attestation (Required for Uploads/Voices): I confirm I own or hold explicit legal "
                "permission/consent for every song, audio file, and voice reference I upload or process here "
                "(recommended: use only your own original songs, your own voice, or synthetic/public-domain audio), "
                "and I will not imitate any real singer or person without their explicit consent."
            ),
            value=False,
        )
        c_proj_state = gr.State(value="")

        with gr.Tabs():
            with gr.Tab("AI Cover Workbench"):
                with gr.Row():
                    with gr.Column(scale=2):
                        c_src = gr.Audio(label="Source Song (WAV / FLAC / MP3 / M4A)", type="filepath", autoplay=False)
                        c_url = gr.Textbox(label="Or Local Audio File Path", placeholder="Drop local song file above or enter local path")
                        c_voice = gr.Dropdown(label="Target Voice", choices=_voice_choices(), value="(None)")
                        c_inline_voice = gr.Audio(label="Or Drop Any New Voice Clip Directly (Auto-Trains RVC v2!)", type="filepath", autoplay=False)
                        c_ana_btn = gr.Button("1. Analyze Song & Range (<2s cached)")
                        c_advice_md = gr.Markdown("Drop a song + pick or drop a voice to check vocal range & duet overlap.")
                    with gr.Column(scale=3):
                        with gr.Row():
                            c_mode = gr.Dropdown(
                                label="Cover Style",
                                choices=["stem_svc", "faithful_remix", "ace_reimagine"],
                                value="stem_svc",
                            )
                            c_pitch_mode = gr.Dropdown(
                                label="Key / Register Strategy",
                                choices=["smart_deadzone", "auto_octave", "sweetspot_key", "manual"],
                                value="smart_deadzone",
                            )
                            c_harm = gr.Dropdown(
                                label="Backing Vocals",
                                choices=["auto", "lead_only", "converted_doubles", "original_harmonies"],
                                value="auto",
                            )
                        with gr.Accordion("Chorus Audition (Fast 18s Multi-Take Preview before Full Song)", open=True):
                            with gr.Row():
                                c_chorus_t0 = gr.Number(label="Chorus Start Sec (0 = auto-peak)", value=0.0)
                                c_aud_btn = gr.Button("2. Preview 18s Chorus Takes")
                            with gr.Row():
                                c_take1 = gr.Audio(label="Take 1 (Recommended Comfort Key)", type="filepath", autoplay=False)
                                c_take2 = gr.Audio(label="Take 2 (Strict Original Key)", type="filepath", autoplay=False)
                                c_take3 = gr.Audio(label="Take 3 (Sweet-Spot Key)", type="filepath", autoplay=False)
                        with gr.Accordion("Advanced & Style Remix Settings", open=False):
                            with gr.Row():
                                c_svc_var = gr.Dropdown(label="Voice Engine", choices=["rvc_v2", "auto", "ying_blend"], value="rvc_v2")
                                c_lead_gain = gr.Slider(label="Lead Vocal Trim (dB)", minimum=-6.0, maximum=6.0, step=0.5, value=0.0)
                                c_semi = gr.Slider(label="Key Shift Offset (Semitones)", minimum=-12, maximum=12, step=1, value=0)
                            c_prompt = gr.Textbox(label="Remix / Reimagine Style Prompt (used for faithful_remix / ace_reimagine)", value="High-fidelity studio vocal cover")
                            c_lyrics = gr.Textbox(label="Lyrics Override (blank = auto Whisper)", lines=2)
                            with gr.Row():
                                c_strength = gr.Slider(label="FlowEdit Depth", minimum=0.25, maximum=0.80, step=0.02, value=0.52)
                                c_steps = gr.Slider(label="DiT Steps", minimum=16, maximum=64, step=2, value=48)
                                c_cfg = gr.Slider(label="CFG", minimum=1.0, maximum=2.5, step=0.05, value=1.45)
                            c_fireflow = gr.Checkbox(label="FireFlow Inversion Lock", value=False)
                            c_seed = gr.Number(label="Seed", value=202612, precision=0)
                        c_btn = gr.Button("3. Render Full Song Cover (-14 LUFS 24-bit Master)", variant="primary")

                c_out_aud = gr.Audio(label="Full Song Cover Master (-14 LUFS, 24-bit 48 kHz)", type="filepath", autoplay=False)

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Instant Post-Render Stem Mixer (<0.25s on CPU — Zero GPU Re-Render)")
                        with gr.Row():
                            m_harm = gr.Dropdown(
                                label="Backing Harmonies",
                                choices=["auto", "lead_only", "converted_doubles", "original_harmonies"],
                                value="auto",
                            )
                            m_gain = gr.Slider(label="Vocal Loudness Trim (dB)", minimum=-6.0, maximum=6.0, step=0.5, value=0.0)
                        with gr.Row():
                            m_comp = gr.Slider(label="Vocal Optical Compression", minimum=0.0, maximum=1.0, step=0.05, value=0.65)
                            m_rev = gr.Slider(label="Reverb Wetness (dB)", minimum=-28.0, maximum=-10.0, step=1.0, value=-18.0)
                            m_duck = gr.Slider(label="1-4kHz Inst Pocket Duck (dB)", minimum=0.0, maximum=4.0, step=0.2, value=1.8)
                        m_btn = gr.Button("Update Mix Instantly (<0.25s)")
                    with gr.Column():
                        gr.Markdown("#### Surgical Vocal Phrase Re-Roll (~3s — Keeps all Instrumental)")
                        with gr.Row():
                            r_t0 = gr.Number(label="Start Sec", value=0.0)
                            r_t1 = gr.Number(label="End Sec", value=5.0)
                        with gr.Row():
                            r_eng = gr.Dropdown(label="Engine for Region", choices=["rvc_v2", "ying_blend"], value="rvc_v2")
                            r_st = gr.Slider(label="Extra Semitone Shift", minimum=-12, maximum=12, step=1, value=0)
                        r_btn = gr.Button("Re-Roll Vocal Region (~3s)")

                with gr.Accordion("Technical Telemetry Report", open=False):
                    c_json = gr.Code(label="Workbench Telemetry & Stem Cache Report", language="json")

                c_ana_btn.click(_handle_analyze_cover, inputs=[c_src, c_url, c_voice], outputs=[c_advice_md, c_chorus_t0, c_json])
                c_aud_btn.click(_handle_audition_chorus, inputs=[c_src, c_url, c_voice, c_chorus_t0], outputs=[c_take1, c_take2, c_take3, c_json])
                c_btn.click(
                    _handle_cover,
                    inputs=[c_src, c_url, c_mode, c_voice, c_inline_voice, c_pitch_mode, c_svc_var, c_harm, c_lead_gain, c_semi, c_prompt, c_lyrics, c_strength, c_fireflow, c_steps, c_cfg, c_seed, rights_confirmed],
                    outputs=[c_out_aud, c_proj_state, c_json],
                )
                m_btn.click(_handle_live_mix, inputs=[c_proj_state, m_harm, m_gain, m_rev, m_comp, m_duck], outputs=[c_out_aud, c_json])
                r_btn.click(_handle_region_reroll, inputs=[c_proj_state, r_t0, r_t1, r_eng, r_st], outputs=[c_out_aud, c_json])

            with gr.Tab("Generate Song / Instrumental"):
                with gr.Row():
                    with gr.Column(scale=3):
                        g_prompt = gr.Textbox(label="Style & Instrumentation Prompt (supports singing, rap, or pure instrumental)", value="Dreamy indie synth-pop ballad, warm Rhodes electric piano, crisp drums")
                        g_lyrics = gr.Textbox(label="Lyrics / Section Tags (leave blank if Instrumental Only)", lines=6, placeholder="[Verse 1]\n...")
                        g_inst = gr.Checkbox(label="Instrumental Only (Pure Music, Zero Vocals)", value=False)
                    with gr.Column(scale=2):
                        g_voice = gr.Dropdown(label="Character / Rapper / Creature Voice", choices=_voice_choices(), value="(None)")
                        g_inline_voice = gr.Audio(label="Or Drop Any Voice Clip Directly", type="filepath", autoplay=False)
                        g_auto_key = gr.Textbox(label="Auto Register & Keyscale", value="Auto (Model Plan)", interactive=False)
                        with gr.Accordion("Advanced Generation Settings", open=False):
                            g_svc_var = gr.Dropdown(label="Voice Engine", choices=["rvc_v2", "auto"], value="rvc_v2")
                            g_pmode = gr.Dropdown(label="Register Strategy", choices=["auto_comfort", "smart_deadzone", "auto_octave"], value="auto_comfort")
                            g_refiner = gr.Checkbox(label="Experimental SpecRefiner (OFF = Crisp Stock ACE)", value=False)
                            g_key = gr.Textbox(label="Keyscale Override (blank = auto)", value="")
                            with gr.Row():
                                g_bpm = gr.Number(label="BPM (0 = auto)", value=0, precision=0)
                                g_dur = gr.Number(label="Duration sec (0 = full song)", value=0, precision=0)
                            with gr.Row():
                                g_steps = gr.Slider(label="DiT Steps", minimum=16, maximum=64, step=2, value=48)
                                g_cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=4.0, step=0.05, value=1.65)
                            g_seed = gr.Number(label="Seed", value=202612, precision=0)
                        g_btn = gr.Button("Generate Best-of-3 Studio Master (-14 LUFS)", variant="primary")
                g_voice.change(_ui_preview_voice_key, inputs=[g_voice], outputs=[g_auto_key])
                g_audio = gr.Audio(label="Mastered 24-bit 48 kHz Output", type="filepath", autoplay=False)
                with gr.Accordion("Technical QC & Mastering Report", open=False):
                    g_json = gr.Code(label="Studio QC & Mastering Report", language="json")
                g_btn.click(
                    _handle_generate,
                    inputs=[g_prompt, g_lyrics, g_inst, g_voice, g_inline_voice, g_svc_var, g_pmode, g_refiner, g_key, g_bpm, g_dur, g_steps, g_cfg, g_seed, rights_confirmed],
                    outputs=[g_audio, g_json],
                )

            with gr.Tab("Surgical Inpaint"):
                with gr.Row():
                    i_src = gr.Audio(label="Original Track", type="filepath", autoplay=False)
                    with gr.Column():
                        with gr.Row():
                            i_t0 = gr.Number(label="Start Sec (t_a)", value=24.0)
                            i_t1 = gr.Number(label="End Sec (t_b)", value=34.0)
                        i_voice = gr.Dropdown(label="Singer Voice ((None) = Keep Original Voice)", choices=_voice_choices(), value="(None)")
                        i_prompt = gr.Textbox(label="Section Style (match surrounding verse/chorus)", value="Cinematic symphonic acoustic ballad")
                        i_lyrics = gr.Textbox(label="Replacement Lyrics", lines=3)
                        with gr.Accordion("Advanced Inpaint Settings", open=False):
                            with gr.Row():
                                i_k = gr.Slider(label="Best-of-K Suffix Candidates", minimum=1, maximum=16, step=1, value=8)
                                i_splice = gr.Slider(label="Raised-Cosine Splice (ms)", minimum=15.0, maximum=80.0, step=5.0, value=35.0)
                            with gr.Row():
                                i_steps = gr.Slider(label="Steps", minimum=16, maximum=64, step=2, value=48)
                                i_cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=3.0, step=0.1, value=1.5)
                            i_seed = gr.Number(label="Seed", value=202612, precision=0)
                        i_btn = gr.Button("Inpaint & Sample-Exact Splice", variant="primary")
                with gr.Row():
                    i_ex_aud = gr.Audio(label="Focused 22s Excerpt (Edit at 0:06-0:16)", type="filepath", autoplay=False)
                    i_out_aud = gr.Audio(label="Full Surgically Spliced Song (0.0 diff outside edit)", type="filepath", autoplay=False)
                with gr.Accordion("Inpaint Forensics Report", open=False):
                    i_json = gr.Code(label="Inpaint Forensics Report", language="json")
                i_btn.click(
                    _handle_inpaint,
                    inputs=[i_src, i_t0, i_t1, i_voice, i_prompt, i_lyrics, i_k, i_splice, i_steps, i_cfg, i_seed, rights_confirmed],
                    outputs=[i_ex_aud, i_out_aud, i_json],
                )

            with gr.Tab("Extend"):
                with gr.Row():
                    x_src = gr.Audio(label="External MP3 / FLAC / WAV Song", type="filepath", autoplay=False)
                    with gr.Column():
                        x_sec = gr.Slider(label="Extend Duration (seconds)", minimum=5.0, maximum=120.0, step=5.0, value=30.0)
                        x_voice = gr.Dropdown(label="Singer Voice ((None) = Match Original)", choices=_voice_choices(), value="(None)")
                        x_prompt = gr.Textbox(label="Continuation Style Prompt", value="Seamless studio continuation")
                        x_lyrics = gr.Textbox(label="Continuation Lyrics", lines=3)
                        x_seed = gr.Number(label="Seed", value=202612, precision=0)
                        x_btn = gr.Button("Extend Track (Blip-Free Valley Seam)", variant="primary")
                with gr.Row():
                    x_seam_aud = gr.Audio(label="45s Seam Preview (Seam around 0:12)", type="filepath", autoplay=False)
                    x_out_aud = gr.Audio(label="Full Extended Master (-14 LUFS)", type="filepath", autoplay=False)
                with gr.Accordion("Extend Report", open=False):
                    x_json = gr.Code(label="Extend Report", language="json")
                x_btn.click(_handle_extend, inputs=[x_src, x_sec, x_voice, x_prompt, x_lyrics, x_seed, rights_confirmed], outputs=[x_seam_aud, x_out_aud, x_json])

            with gr.Tab("Understand"):
                u_src = gr.Audio(label="Song to Analyze", type="filepath", autoplay=False)
                u_btn = gr.Button("Analyze BPM, Key, Time Signature, ABC & Lyrics", variant="primary")
                u_md = gr.Markdown(label="Lead-Sheet & Musical Analysis")
                u_json = gr.Code(label="Structured JSON Metadata", language="json")
                u_btn.click(_handle_understand, inputs=[u_src], outputs=[u_md, u_json])

            with gr.Tab("VoiceBank & RVC v2 Train"):
                with gr.Row():
                    e_aud = gr.Audio(label="Single Voice Clip (WAV / FLAC / MP3)", type="filepath", autoplay=False)
                    with gr.Column():
                        e_name = gr.Textbox(label="Voice Profile Name", placeholder="e.g. neuro_custom")
                        e_folder = gr.Textbox(label="Or Local Multi-Shot Character Folder (1..50 clips)", placeholder="/path/to/character_clips")
                        e_sub = gr.File(label="Optional .srt / .vtt / .json / .txt Subtitles", file_types=[".srt", ".vtt", ".json", ".txt"], type="filepath")
                        with gr.Row():
                            e_deliv = gr.Radio(label="Input Delivery", choices=["auto", "spoken", "sung"], value="auto")
                            e_scale = gr.Radio(label="Preferred Scale", choices=["auto", "minor", "major"], value="auto")
                        with gr.Row():
                            e_train_rvc = gr.Checkbox(label="Train Dedicated 48 kHz RVC v2 + FAISS Index (~30s)", value=True)
                            e_rvc_steps = gr.Slider(label="Max RVC Steps (auto-capped to optimal 30-40 epochs)", minimum=200, maximum=700, step=50, value=550)
                        e_btn = gr.Button("Enroll Voice & Update Dropdowns", variant="primary")
                e_clean = gr.Audio(label="Stitched Clean 48 kHz Reference Preview", type="filepath", autoplay=False)
                e_json = gr.Code(label="Enrolled VoiceProfileV2 & RVC v2 Metadata", language="json")
                e_btn.click(
                    _handle_enroll,
                    inputs=[e_name, e_aud, e_folder, e_sub, e_deliv, e_scale, e_train_rvc, e_rvc_steps, rights_confirmed],
                    outputs=[e_clean, e_json, c_voice, g_voice, i_voice, x_voice],
                )

        gr.Markdown(
            "<hr style='border-color:#21262d;margin-top:1.5rem;'/>"
            "<p style='font-size:0.88rem;color:#8b949e;'>"
            "Open, fully local community derivative built on the community-licensed weights of "
            "<a href='https://acemusic.ai' target='_blank' rel='noopener noreferrer' style='color:#58a6ff;font-weight:600;'>ACE Music</a> "
            "(ACE Music v1 Flash Community License Agreement, Copyright &copy; 2026 TimeDomain, Inc. All Rights Reserved). "
            "Runs offline on your own hardware — this is not the hosted acemusic.ai cloud service and is not affiliated with or endorsed by TimeDomain, Inc. "
            "Acceptable Use: do not imitate any real singer or individual's voice without explicit prior consent."
            "</p>"
        )

    return demo


def launch_studio_ui(host: str = "127.0.0.1", port: int = 7860, share: bool = False) -> None:
    app = build_studio_app()
    launch_kwargs: dict[str, Any] = {"server_name": host, "server_port": int(port), "share": bool(share)}
    try:
        app.launch(**launch_kwargs, css=DARK_STUDIO_CSS, theme=gr.themes.Base(primary_hue="blue", neutral_hue="slate"))
    except TypeError:
        app.launch(**launch_kwargs)


if __name__ == "__main__":
    launch_studio_ui()
