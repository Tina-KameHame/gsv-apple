from __future__ import annotations

import math
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any, Mapping, Sequence
import wave

import numpy as np

from gsv_apple.core.contract import ensure_output_outside_git_worktree, validate_manifest_file
from gsv_apple.plugins.backend_coreml.runtime_worker import _load_model


_ATTN_MASK_VALUE: float = -10000.0
_DTYPE_MAP: dict[str, np.dtype[Any]] = {
    "int32": np.dtype("<i4"),
    "int64": np.dtype("<i8"),
    "float16": np.dtype("<f2"),
    "float32": np.dtype("<f4"),
}


def _peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _select_bucket(buckets: Sequence[int], length: int, stage_label: str) -> int:
    for cap in buckets:
        if cap >= length:
            return int(cap)
    raise ValueError(
        f"{stage_label} length {length} exceeds maximum bucket {max(buckets)} (buckets={list(buckets)})"
    )


def _resolve_template(template: str, bucket: int) -> str:
    return template.replace("{B}", str(bucket))


def _build_prefill_attention_bias(
    text_length: int,
    prompt_length: int,
    bucket: int,
) -> np.ndarray:
    l0 = text_length + prompt_length
    if l0 > bucket:
        raise ValueError(f"L0={l0} exceeds prefill bucket {bucket}")
    blocked = np.ones((bucket, bucket), dtype=bool)
    blocked[:text_length, :text_length] = False
    blocked[text_length:l0, :text_length] = False
    blocked[text_length:l0, text_length:l0] = np.triu(
        np.ones((prompt_length, prompt_length), dtype=bool), k=1
    )
    # Padded queries attend to themselves so softmax stays finite.
    for idx in range(l0, bucket):
        blocked[idx, idx] = False
    return np.where(blocked, _ATTN_MASK_VALUE, 0.0).astype(np.float32)[None, None]


def _build_prefill_pack(
    combined_phones: np.ndarray,
    prompts: np.ndarray,
    bucket: int,
) -> dict[str, np.ndarray]:
    text_length = int(combined_phones.size)
    prompt_length = int(prompts.size)
    l0 = text_length + prompt_length
    if l0 > bucket:
        raise ValueError(f"L0={l0} exceeds prefill bucket {bucket}")

    token_ids = np.zeros((1, bucket), dtype=np.int32)
    pos_ids = np.zeros((1, bucket), dtype=np.int32)
    is_audio = np.zeros((1, bucket), dtype=np.float32)

    token_ids[0, :text_length] = combined_phones.reshape(-1)
    token_ids[0, text_length:l0] = prompts.reshape(-1)
    pos_ids[0, :text_length] = np.arange(text_length, dtype=np.int32)
    pos_ids[0, text_length:l0] = np.arange(prompt_length, dtype=np.int32)
    is_audio[0, text_length:l0] = 1.0

    return {
        "token_ids": token_ids,
        "pos_ids": pos_ids,
        "is_audio": is_audio,
        "attention_bias": _build_prefill_attention_bias(text_length, prompt_length, bucket),
        "logit_pos": np.asarray([l0 - 1], dtype=np.int32),
    }


def _load_voice_tensors(
    bundle_dir: Path,
    manifest: Mapping[str, Any],
    voice_name: str,
) -> dict[str, np.ndarray]:
    prompts = manifest["voices"]["prompts"]
    if voice_name not in prompts:
        raise ValueError(
            f"Voice {voice_name!r} not found in bundle manifest (available: {sorted(prompts.keys())})"
        )
    entry = prompts[voice_name]
    bin_path = (bundle_dir / entry["path"]).resolve()
    raw = bin_path.read_bytes()
    if len(raw) != int(entry["bytes"]):
        raise ValueError(
            f"Voice prompt {voice_name!r} byte size mismatch: expected {entry['bytes']}, got {len(raw)}"
        )

    tensors: dict[str, np.ndarray] = {}
    for name, desc in entry["tensors"].items():
        dtype = _DTYPE_MAP[str(desc["dtype"])]
        shape = tuple(int(d) for d in desc["shape"])
        offset = int(desc["offset"])
        byte_len = int(desc["byte_length"])
        arr = np.frombuffer(raw, dtype=dtype, count=int(math.prod(shape)), offset=offset).copy()
        if arr.nbytes != byte_len:
            raise ValueError(f"Voice tensor {name!r} decoded byte count {arr.nbytes} != {byte_len}")
        tensors[name] = arr.reshape(shape)
    return tensors


def _compute_candidate_distribution(
    logits: np.ndarray,
    history: Sequence[int],
    *,
    step_idx: int,
    eos_token: int,
    top_k: int,
    top_p: float,
    temperature: float,
    repetition_penalty: float,
    min_tokens: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    vec = np.asarray(logits, dtype=np.float64).reshape(-1)
    if vec.size == 0:
        raise ValueError("Empty logits vector")
    if not bool(np.all(np.isfinite(vec))):
        raise ValueError(f"Non-finite logits at decode step {step_idx}")

    vocab = vec.size
    suppress_eos = (step_idx < min_tokens) and (0 <= eos_token < vocab) and (vocab > 1)
    effective_k = min(max(1, int(top_k)), vocab - (1 if suppress_eos else 0))
    divisor = max(float(temperature), 1e-5)

    if top_p < 1.0:
        # Exact pinned upstream GPT-SoVITS (`AR/models/utils.py:147-189` + `t2s_model.py:900-916`)
        # order matching Swift `SplitMix64Sampler`:
        # min_tokens EOS mask -> once-per-unique repetition_penalty -> eos_argmax
        # -> full-vocab unscaled Float32 softmax + cum_probs > top_p (keep rank 0, no right-shift)
        # -> top_k truncation -> / temperature -> ascending-ID final softmax.
        scores32 = vec.astype(np.float32, copy=True)
        if suppress_eos:
            scores32[eos_token] = -np.float32(np.finfo(np.float32).max)

        if repetition_penalty > 1.0 and history:
            rp32 = np.float32(repetition_penalty)
            seen: set[int] = set()
            for tok in history:
                if 0 <= tok < vocab and tok not in seen and not (suppress_eos and tok == eos_token):
                    seen.add(tok)
                    s = scores32[tok]
                    scores32[tok] = s * rp32 if s < 0.0 else s / rp32

        eos_argmax = (not suppress_eos) and (int(np.argmax(scores32)) == eos_token)

        active_indices = np.arange(vocab, dtype=np.int64)
        if suppress_eos:
            active_indices = active_indices[active_indices != eos_token]
        active_scores = scores32[active_indices]

        if active_indices.size <= 1:
            return active_indices, np.ones(active_indices.size, dtype=np.float64), eos_argmax

        # Sort descending by unscaled score, breaking ties by smaller token index.
        sort_order = np.lexsort((active_indices, -active_scores))
        sorted_indices = active_indices[sort_order]
        sorted_scores = active_scores[sort_order]

        shifted_full = sorted_scores - sorted_scores[0]
        exp_full = np.exp(shifted_full, dtype=np.float32)
        full_sum = np.sum(exp_full, dtype=np.float32)
        if float(full_sum) > 0.0 and math.isfinite(float(full_sum)):
            full_probs = exp_full / full_sum
        else:
            full_probs = np.full(sorted_indices.size, np.float32(1.0 / sorted_indices.size), dtype=np.float32)

        cum_probs = np.cumsum(full_probs, dtype=np.float32)
        exceed = np.flatnonzero(cum_probs[1:] > np.float32(top_p))
        kept = (int(exceed[0]) + 1) if exceed.size > 0 else int(sorted_indices.size)
        cand_count = min(kept, effective_k)

        cand_indices = sorted_indices[:cand_count]
        if cand_count <= 1:
            return cand_indices, np.ones(cand_count, dtype=np.float64), eos_argmax

        cand_scores = (sorted_scores[:cand_count] / np.float32(divisor)).astype(np.float32)
        sort_by_id = np.argsort(cand_indices, kind="stable")
        cand_indices = cand_indices[sort_by_id]
        cand_scores = cand_scores[sort_by_id]

        shifted = cand_scores - np.max(cand_scores)
        exp_cand = np.exp(shifted, dtype=np.float32)
        prob_sum = np.sum(exp_cand, dtype=np.float32)
        if float(prob_sum) > 0.0 and math.isfinite(float(prob_sum)):
            probs = (exp_cand / prob_sum).astype(np.float64)
        else:
            probs = np.full(cand_indices.size, 1.0 / float(cand_indices.size), dtype=np.float64)
        return cand_indices, probs, eos_argmax

    scores = vec.copy()
    if suppress_eos:
        scores[eos_token] = -1e30

    if repetition_penalty > 1.0 and history:
        seen = set()
        for tok in history:
            if 0 <= tok < vocab and tok not in seen and not (suppress_eos and tok == eos_token):
                seen.add(tok)
                s = scores[tok]
                scores[tok] = s * repetition_penalty if s < 0.0 else s / repetition_penalty

    eos_argmax = (not suppress_eos) and (int(np.argmax(scores)) == eos_token)
    scores /= divisor

    # Break ties in favor of smaller token index to match SplitMix64Sampler / torch.topk.
    order = np.lexsort((np.arange(vocab, dtype=np.int64), -scores))
    if suppress_eos:
        order = order[order != eos_token]
    cand_indices = order[:effective_k]
    cand_scores = scores[cand_indices]

    sort_by_id = np.argsort(cand_indices, kind="stable")
    cand_indices = cand_indices[sort_by_id]
    cand_scores = cand_scores[sort_by_id]

    shifted = cand_scores - float(np.max(cand_scores))
    probs = np.exp(shifted)
    prob_sum = float(np.sum(probs))
    if prob_sum > 0.0 and math.isfinite(prob_sum):
        probs /= prob_sum
    else:
        probs = np.full(cand_indices.size, 1.0 / float(cand_indices.size), dtype=np.float64)
    return cand_indices, probs, eos_argmax


def _sample_next_token(
    logits: np.ndarray,
    history: Sequence[int],
    *,
    step_idx: int,
    eos_token: int,
    top_k: int,
    top_p: float,
    temperature: float,
    repetition_penalty: float,
    min_tokens: int,
    rng: np.random.Generator,
) -> tuple[int, bool]:
    cand_indices, probs, eos_argmax = _compute_candidate_distribution(
        logits,
        history,
        step_idx=step_idx,
        eos_token=eos_token,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        min_tokens=min_tokens,
    )

    u = float(rng.random())
    cdf = np.cumsum(probs)
    pos = int(np.searchsorted(cdf, u, side="right"))
    pos = min(pos, cand_indices.size - 1)
    chosen = int(cand_indices[pos])
    finished = eos_argmax or (chosen == eos_token)
    return chosen, finished


def _write_pcm16_mono_wav(path: Path, waveform: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(np.asarray(waveform, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def _extract_segments(case: Mapping[str, Any]) -> list[np.ndarray]:
    if "segments" in case and case["segments"] is not None:
        segs = [np.asarray(seg, dtype=np.int32).reshape(-1) for seg in case["segments"]]
    elif "phone_ids" in case and case["phone_ids"] is not None:
        segs = [np.asarray(case["phone_ids"], dtype=np.int32).reshape(-1)]
    else:
        raise ValueError(f"Case {case.get('case_id')!r} missing 'segments' or 'phone_ids'")
    segs = [s for s in segs if s.size > 0]
    if not segs:
        raise ValueError(f"Case {case.get('case_id')!r} has no non-empty phoneme segments")
    for s in segs:
        if bool(np.any(s < 0)):
            raise ValueError(f"Case {case.get('case_id')!r} contains negative phoneme IDs")
    return segs


def synthesize_bundle_cases(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    bundle_dir = Path(payload["bundle_dir"]).resolve()
    output_dir = ensure_output_outside_git_worktree(Path(payload["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = validate_manifest_file(bundle_dir / "bundle_manifest.json", verify_files=True)
    if manifest["family"]["id"] != "gsv-vits":
        raise ValueError(
            f"Mac audition synth_worker currently supports 'gsv-vits', got {manifest['family']['id']!r}"
        )

    voice_name = str(payload.get("voice") or manifest["voices"]["default_voice"])
    voice_tensors = _load_voice_tensors(bundle_dir, manifest, voice_name)
    for req_key in ("prompt_phone_ids", "prompt_codes", "ge", "ge_text"):
        if req_key not in voice_tensors:
            raise ValueError(f"Voice prompt {voice_name!r} missing required tensor {req_key!r}")

    prompt_phone_ids = voice_tensors["prompt_phone_ids"].astype(np.int32, copy=False).reshape(-1)
    prompt_codes = voice_tensors["prompt_codes"].astype(np.int32, copy=False).reshape(-1)
    ge = voice_tensors["ge"].astype(np.float32, copy=False)
    ge_text = voice_tensors["ge_text"].astype(np.float32, copy=False)

    artifacts = manifest["artifacts"]
    pipeline = manifest["pipeline"]
    sem_cfg = pipeline["semantic"]
    ac_cfg = pipeline["acoustic"]
    voc_cfg = pipeline["vocoder"]
    sample_rate = int(manifest["audio"]["sample_rate"])

    sem_art = artifacts[sem_cfg["artifact"]]
    ac_art = artifacts[ac_cfg["artifact"]]
    voc_art = artifacts[voc_cfg["artifact"]]

    sem_path = (bundle_dir / sem_art["path"]).resolve()
    ac_path = (bundle_dir / ac_art["path"]).resolve()
    voc_path = (bundle_dir / voc_art["path"]).resolve()

    cu_override = dict(payload.get("compute_units_override") or {})
    sem_cu = str(cu_override.get("semantic", sem_art["compute_units"]))
    ac_cu = str(cu_override.get("acoustic", ac_art["compute_units"]))
    voc_cu = str(cu_override.get("vocoder", voc_art["compute_units"]))

    prefill_buckets = [int(b) for b in sem_cfg["prefill_buckets"]]
    prefill_tmpl = str(sem_cfg["functions"]["prefill"])
    step_fn = str(sem_cfg["functions"]["step"])
    eos_token = int(sem_cfg["eos_token"])
    kv_capacity = int(sem_art.get("state", {}).get("kv_capacity", 1024))
    max_new_tokens = (
        int(payload["max_new_tokens"])
        if payload.get("max_new_tokens") is not None
        else int(sem_cfg["max_new_tokens"])
    )

    sdef = sem_cfg["sampler_defaults"]
    top_k = int(payload["top_k"]) if payload.get("top_k") is not None else int(sdef["top_k"])
    top_p = float(payload["top_p"]) if payload.get("top_p") is not None else float(sdef["top_p"])
    temperature = (
        float(payload["temperature"])
        if payload.get("temperature") is not None
        else float(sdef["temperature"])
    )
    repetition_penalty = (
        float(payload["repetition_penalty"])
        if payload.get("repetition_penalty") is not None
        else float(sdef.get("repetition_penalty", 1.35))
    )
    requested_min_tokens = (
        int(payload["min_tokens"]) if payload.get("min_tokens") is not None else 11
    )

    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if repetition_penalty < 1.0:
        raise ValueError(f"repetition_penalty must be >= 1.0, got {repetition_penalty}")
    if requested_min_tokens < 0:
        raise ValueError(f"min_tokens must be >= 0, got {requested_min_tokens}")

    ac_buckets = [int(b) for b in ac_cfg["buckets"]]
    max_ac_bucket = max(ac_buckets)
    prior_tmpl = str(ac_cfg["functions"]["prior"])
    flow_tmpl = str(ac_cfg["functions"]["flow"])
    latent_frames_per_code = int(ac_cfg["latent_frames_per_code"])

    voc_fn = str(voc_cfg.get("function", "main"))
    hop_samples = int(voc_cfg["hop_samples"])
    core_frames = int(voc_cfg["window"]["core"])
    halo_frames = int(voc_cfg["window"]["halo"])
    window_frames = int(voc_cfg["window"]["frames"])

    model_cache: dict[tuple[str, str | None, str], Any] = {}

    def _get_model(path: Path, fn_name: str | None, cu: str) -> Any:
        key = (str(path), fn_name, cu)
        if key not in model_cache:
            model_cache[key] = _load_model(path, fn_name, cu)
        return model_cache[key]

    cases = list(payload.get("cases") or [])
    if not cases:
        raise ValueError("synthesize_bundle_cases requires at least one case")

    case_results: list[dict[str, Any]] = []
    for case_idx, case in enumerate(cases):
        case_id = str(case["case_id"])
        case_seed = int(case["seed"])
        segments = _extract_segments(case)

        t0 = time.perf_counter()
        ttfa_ms: float | None = None
        wav_chunks: list[np.ndarray] = []
        total_codes = 0
        total_windows = 0
        used_prefill_buckets: list[int] = []
        used_ac_buckets: list[int] = []

        case_ss = np.random.SeedSequence(case_seed)
        seg_seeds = case_ss.spawn(len(segments))

        for seg_phones, seg_ss in zip(segments, seg_seeds):
            tok_ss, noise_ss = seg_ss.spawn(2)
            tok_rng = np.random.default_rng(tok_ss)
            noise_rng = np.random.default_rng(noise_ss)

            combined_phones = np.concatenate([prompt_phone_ids, seg_phones])
            text_len = int(combined_phones.size)
            prompt_code_len = int(prompt_codes.size)
            l0 = text_len + prompt_code_len

            prefill_b = _select_bucket(prefill_buckets, l0, "semantic_prefill")
            used_prefill_buckets.append(prefill_b)

            kv_remaining = max(0, kv_capacity - l0)
            max_steps = min(max_new_tokens, kv_remaining, max_ac_bucket)
            if max_steps <= 0:
                raise ValueError(
                    f"Case {case_id!r} semantic KV budget exhausted: l0={l0}, kv_capacity={kv_capacity}, "
                    f"max_new_tokens={max_new_tokens}, max_acoustic_bucket={max_ac_bucket}"
                )

            prefill_pack = _build_prefill_pack(combined_phones, prompt_codes, prefill_b)
            prefill_model = _get_model(sem_path, _resolve_template(prefill_tmpl, prefill_b), sem_cu)
            step_model = _get_model(sem_path, step_fn, sem_cu)

            state = prefill_model.make_state()
            sem_out = prefill_model.predict(prefill_pack, state=state)
            logits = np.asarray(sem_out["logits"], dtype=np.float32).reshape(-1)

            history: list[int] = [int(c) for c in prompt_codes.tolist()]
            generated: list[int] = []
            effective_min_tokens = min(requested_min_tokens, max(0, max_steps - 1))

            for step_idx in range(max_steps):
                tok, finished = _sample_next_token(
                    logits,
                    history,
                    step_idx=step_idx,
                    eos_token=eos_token,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    min_tokens=effective_min_tokens,
                    rng=tok_rng,
                )
                if finished:
                    break
                generated.append(tok)
                history.append(tok)
                if step_idx + 1 < max_steps:
                    step_out = step_model.predict(
                        {
                            "token": np.asarray([[tok]], dtype=np.int32),
                            "audio_pos": np.asarray([prompt_code_len + step_idx], dtype=np.int32),
                            "cache_pos": np.asarray([l0 + step_idx], dtype=np.int32),
                        },
                        state=state,
                    )
                    logits = np.asarray(step_out["logits"], dtype=np.float32).reshape(-1)

            if not generated:
                raise ValueError(f"Case {case_id!r} produced zero semantic codes before EOS")

            n_codes = len(generated)
            n_phones = int(seg_phones.size)
            total_codes += n_codes

            ac_b = _select_bucket(ac_buckets, max(n_codes, n_phones), "acoustic")
            used_ac_buckets.append(ac_b)
            frame_cap = latent_frames_per_code * ac_b
            valid_frames = latent_frames_per_code * n_codes

            codes_arr = np.zeros((1, 1, ac_b), dtype=np.int32)
            codes_arr[0, 0, :n_codes] = np.asarray(generated, dtype=np.int32)
            phones_arr = np.zeros((1, ac_b), dtype=np.int32)
            phones_arr[0, :n_phones] = seg_phones
            code_len_arr = np.asarray([n_codes], dtype=np.int32)
            phone_len_arr = np.asarray([n_phones], dtype=np.int32)

            prior_model = _get_model(ac_path, _resolve_template(prior_tmpl, ac_b), ac_cu)
            prior_out = prior_model.predict(
                {
                    "codes": codes_arr,
                    "phones": phones_arr,
                    "ge_text": ge_text,
                    "code_lengths": code_len_arr,
                    "phone_lengths": phone_len_arr,
                }
            )
            mean = np.asarray(prior_out["mean"], dtype=np.float32)
            log_scale = np.asarray(prior_out["log_scale"], dtype=np.float32)
            mask = np.asarray(prior_out["mask"], dtype=np.float32)
            inter_channels = int(mean.shape[1])

            noise = np.zeros((1, inter_channels, frame_cap), dtype=np.float32)
            noise[:, :, :valid_frames] = noise_rng.standard_normal(
                (1, inter_channels, valid_frames)
            ).astype(np.float32)

            flow_model = _get_model(ac_path, _resolve_template(flow_tmpl, ac_b), ac_cu)
            flow_out = flow_model.predict(
                {
                    "mean": mean,
                    "log_scale": log_scale,
                    "noise": noise,
                    "mask": mask,
                    "ge": ge,
                }
            )
            latent_full = np.asarray(flow_out["latent"], dtype=np.float32)
            valid_latent = latent_full[:, :, :valid_frames]
            if not bool(np.all(np.isfinite(valid_latent))):
                raise ValueError(f"Case {case_id!r} produced non-finite acoustic latent")

            voc_model = _get_model(voc_path, voc_fn, voc_cu)
            num_windows = math.ceil(valid_frames / core_frames)
            total_windows += num_windows

            for win_idx in range(num_windows):
                core_start = win_idx * core_frames
                core_end = min(core_start + core_frames, valid_frames)
                valid_core = core_end - core_start

                win_start = core_start - halo_frames
                win_end = core_start + core_frames + halo_frames

                win_latent = np.zeros((1, inter_channels, window_frames), dtype=np.float32)
                win_mask = np.zeros((1, 1, window_frames), dtype=np.float32)

                src_start = max(0, win_start)
                src_end = min(valid_frames, win_end)
                dst_start = src_start - win_start
                dst_end = dst_start + (src_end - src_start)
                win_latent[:, :, dst_start:dst_end] = valid_latent[:, :, src_start:src_end]
                win_mask[:, :, dst_start:dst_end] = 1.0

                voc_out = voc_model.predict(
                    {
                        "latent": win_latent,
                        "mask": win_mask,
                        "ge": ge,
                    }
                )
                wav_win = np.asarray(voc_out["waveform"], dtype=np.float32).reshape(-1)
                s0 = halo_frames * hop_samples
                s1 = (halo_frames + valid_core) * hop_samples
                if s1 > wav_win.size:
                    raise ValueError(
                        f"Vocoder waveform length {wav_win.size} smaller than required core slice [{s0}:{s1}]"
                    )
                chunk = wav_win[s0:s1]
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - t0) * 1000.0
                wav_chunks.append(chunk)

        waveform = np.concatenate(wav_chunks, axis=0) if wav_chunks else np.zeros(0, dtype=np.float32)
        total_ms = (time.perf_counter() - t0) * 1000.0
        all_finite = bool(waveform.size > 0 and np.all(np.isfinite(waveform)))
        if not all_finite:
            raise ValueError(f"Case {case_id!r} produced empty or non-finite waveform")

        audio_duration_s = float(waveform.size) / float(sample_rate)
        rtf = (total_ms / 1000.0) / audio_duration_s if audio_duration_s > 0.0 else None
        wav_path = output_dir / f"{case_id}.wav"
        _write_pcm16_mono_wav(wav_path, waveform, sample_rate)

        case_results.append(
            {
                "case_id": case_id,
                "wav_path": str(wav_path),
                "warm_state": "cold" if case_idx == 0 else "warm",
                "ttfa_ms": round(float(ttfa_ms if ttfa_ms is not None else total_ms), 3),
                "total_ms": round(float(total_ms), 3),
                "audio_duration_s": round(audio_duration_s, 4),
                "rtf": round(float(rtf), 4) if rtf is not None else None,
                "peak_rss_mb": round(_peak_rss_mb(), 2),
                "sample_rate": sample_rate,
                "num_samples": int(waveform.size),
                "num_codes": int(total_codes),
                "num_windows": int(total_windows),
                "selected_buckets": {
                    "semantic_prefill": used_prefill_buckets,
                    "acoustic": used_ac_buckets,
                },
                "all_finite": all_finite,
                "seed": case_seed,
            }
        )

    return {
        "pid": os.getpid(),
        "bundle_id": str(manifest["bundle_id"]),
        "voice": voice_name,
        "sample_rate": sample_rate,
        "peak_rss_mb": round(_peak_rss_mb(), 2),
        "cases": case_results,
    }
