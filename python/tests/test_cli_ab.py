from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Sequence
import unittest
import wave

import numpy as np

from gsv_apple.cli.ab import (
    DEFAULT_AB_CASES,
    _compute_max_target_phones,
    _resolve_case_segments_for_bundle,
    handle_ab_command,
    register_ab_subparser,
)
from gsv_apple.core.contract import (
    OutputPathFirewallError,
    validate_manifest,
    validate_manifest_file,
)
from gsv_apple.core.interfaces import FrontendSegment, StageExportSpec
from gsv_apple.core.metrics import NumericReport, QualityGate
from gsv_apple.core.process_runner import SubprocessStageRunner


_SHA_ZERO = "0" * 64


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_pcm16_wav(path: Path, sample_rate: int = 32000, duration_s: float = 0.25, freq_hz: float = 440.0) -> None:
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    sig = 0.25 * np.sin(2.0 * math.pi * freq_hz * t)
    pcm16 = np.clip(sig * 32767.0, -32768.0, 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def _write_float32_wav(path: Path, samples: np.ndarray, sample_rate: int = 32000) -> None:
    payload = np.ascontiguousarray(samples, dtype="<f4").tobytes()
    channels = 1
    bits = 32
    byte_rate = sample_rate * channels * (bits // 8)
    block_align = channels * (bits // 8)
    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,
        3,  # IEEE float
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits,
    )
    data_chunk = struct.pack("<4sI", b"data", len(payload)) + payload
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(riff + fmt_chunk + data_chunk)


def _write_empty_wav(path: Path, sample_rate: int = 32000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"")


def _make_mock_bundle(
    bundle_dir: Path,
    *,
    bundle_id: str,
    numeric_status: str = "pass",
    vocoder_core: int = 32,
    vocoder_halo: int = 16,
    vocoder_cu: str = "all",
    max_resident_buckets: int = 2,
    extra_pad_bytes: int = 0,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    voice_path = bundle_dir / "voices" / "default.bin"
    voice_path.parent.mkdir(parents=True, exist_ok=True)

    p_phones = np.asarray([1, 2, 3, 4], dtype="<i4")
    p_codes = np.asarray([[5, 6, 7, 8]], dtype="<i4")
    ge = np.zeros((1, 16, 1), dtype="<f4")
    ge_text = np.zeros((1, 16, 1), dtype="<f4")

    parts = [p_phones.tobytes(), p_codes.tobytes(), ge.tobytes(), ge_text.tobytes()]
    offsets = [0]
    for p in parts[:-1]:
        offsets.append(offsets[-1] + len(p))
    blob = b"".join(parts)
    voice_path.write_bytes(blob)

    models_dir = bundle_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for stage in ("semantic", "acoustic", "vocoder"):
        stage_dir = models_dir / f"{stage}.mlmodelc"
        stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "stub.txt").write_bytes(b"x" * (64 + (extra_pad_bytes if stage == "vocoder" else 0)))

    policy_obj = {
        "policy_version": 1,
        "profile": "ab_mock",
        "buckets": {"strategy": "fixed", "semantic_prefill": [32, 64], "acoustic": [16, 32]},
        "vocoder_window": {
            "core_frames": vocoder_core,
            "halo_frames": vocoder_halo,
            "safety_margin_frames": 4,
        },
        "precision": {"semantic": "fp16", "acoustic": "fp16", "vocoder": "fp16"},
        "compute_units": {"semantic": "cpu_and_gpu", "acoustic": "cpu_and_gpu", "vocoder": vocoder_cu},
    }
    policy_sha = _sha256_bytes(json.dumps(policy_obj, sort_keys=True).encode("utf-8"))

    manifest: dict[str, Any] = {
        "schema": "gsv-voicebundle/1.0",
        "requires_runtime": "0.1",
        "bundle_id": bundle_id,
        "family": {"id": "gsv-vits", "variant": "v2ProPlus", "config_version": 1},
        "audio": {"sample_rate": 32000, "channels": 1, "sample_format": "float32"},
        "frontend": {"id": "ja-openjtalk", "symbol_set": "gsv-symbols-v2"},
        "backend": {
            "id": "coreml",
            "min_os": {"iOS": "18.0", "macOS": "15.0"},
            "required_capabilities": ["stateful_kv", "multifunction"],
        },
        "artifacts": {
            "semantic": {
                "path": "models/semantic.mlmodelc",
                "format": "mlmodelc",
                "sha256": _SHA_ZERO,
                "bytes": 64,
                "precision": "fp16",
                "compute_units": "cpu_and_gpu",
                "functions": ["prefill_32", "prefill_64", "step"],
                "state": {"kv_capacity": 128, "dtype": "fp16", "bytes": 1024},
            },
            "acoustic": {
                "path": "models/acoustic.mlmodelc",
                "format": "mlmodelc",
                "sha256": _SHA_ZERO,
                "bytes": 64,
                "precision": "fp16",
                "compute_units": "cpu_and_gpu",
                "functions": ["prior_16", "flow_16", "prior_32", "flow_32"],
            },
            "vocoder": {
                "path": "models/vocoder.mlmodelc",
                "format": "mlmodelc",
                "sha256": _SHA_ZERO,
                "bytes": 64 + extra_pad_bytes,
                "precision": "fp16",
                "compute_units": vocoder_cu,
            },
        },
        "pipeline": {
            "semantic": {
                "artifact": "semantic",
                "prefill_buckets": [32, 64],
                "functions": {"prefill": "prefill_{B}", "step": "step"},
                "vocab_size": 1025,
                "eos_token": 1024,
                "max_new_tokens": 64,
                "sampler_defaults": {"top_k": 15, "top_p": 1.0, "temperature": 1.0},
            },
            "acoustic": {
                "artifact": "acoustic",
                "buckets": [16, 32],
                "functions": {"prior": "prior_{B}", "flow": "flow_{B}"},
                "bucket_key": "max_codes_phones",
                "latent_frames_per_code": 2,
            },
            "vocoder": {
                "artifact": "vocoder",
                "input": "latent",
                "hop_samples": 640,
                "receptive_field_frames": 12,
                "window": {
                    "frames": vocoder_core + 2 * vocoder_halo,
                    "core": vocoder_core,
                    "halo": vocoder_halo,
                },
            },
        },
        "voices": {
            "default_voice": "default",
            "tensor_schema": {
                "prompt_phone_ids": "int32[P]",
                "prompt_codes": "int32[1,T]",
                "ge": "float32[1,16,1]",
                "ge_text": "float32[1,16,1]",
            },
            "prompts": {
                "default": {
                    "path": "voices/default.bin",
                    "sha256": _sha256_bytes(blob),
                    "bytes": len(blob),
                    "tensors": {
                        "prompt_phone_ids": {
                            "dtype": "int32",
                            "shape": [4],
                            "offset": offsets[0],
                            "byte_length": len(parts[0]),
                        },
                        "prompt_codes": {
                            "dtype": "int32",
                            "shape": [1, 4],
                            "offset": offsets[1],
                            "byte_length": len(parts[1]),
                        },
                        "ge": {
                            "dtype": "float32",
                            "shape": [1, 16, 1],
                            "offset": offsets[2],
                            "byte_length": len(parts[2]),
                        },
                        "ge_text": {
                            "dtype": "float32",
                            "shape": [1, 16, 1],
                            "offset": offsets[3],
                            "byte_length": len(parts[3]),
                        },
                    },
                }
            },
        },
        "memory_policy": {
            "max_resident_buckets": max_resident_buckets,
            "prewarm": {"enabled": True, "strategy": "predicted_bucket", "min_available_mb": 256},
            "kv_state": {"retain_between_utterances": True},
            "pressure_response": {
                "warning": ["evict_idle_buckets", "shrink_scratch"],
                "critical": ["evict_idle_buckets", "release_kv_state", "release_all_models"],
            },
        },
        "resolved_policy": {
            "policy_version": 1,
            "profile": "ab_mock",
            "policy_sha256": policy_sha,
            "buckets": {"strategy": "fixed", "semantic_prefill": [32, 64], "acoustic": [16, 32]},
            "vocoder_window": {
                "core_frames": vocoder_core,
                "halo_frames": vocoder_halo,
                "safety_margin_frames": 4,
            },
            "precision": {"semantic": "fp16", "acoustic": "fp16", "vocoder": "fp16"},
            "compute_units": {"semantic": "cpu_and_gpu", "acoustic": "cpu_and_gpu", "vocoder": vocoder_cu},
        },
        "quality_gate": {
            "numeric": {
                "status": numeric_status,
                "summary": {"max_abs": 0.001, "snr_db": 55.0, "high_band_lsd_db": 0.2},
            },
            "ear_review": "pending",
        },
        "provenance": {
            "tool_version": "gsv-apple 0.1.0",
            "created_at": "2026-11-28T00:00:00Z",
            "source_sha256": {"gpt": _SHA_ZERO, "sovits": _SHA_ZERO},
        },
    }
    validate_manifest(manifest, bundle_dir=bundle_dir, verify_files=True)
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bundle_dir


def _run_ab(argv: Sequence[str]) -> dict[str, Any]:
    parser = argparse.ArgumentParser(prog="gsv-apple")
    sub = parser.add_subparsers(dest="command", required=True)
    register_ab_subparser(sub)
    args = parser.parse_args(list(argv))
    return handle_ab_command(args)


class _StubTinyFrontend:
    @property
    def frontend_id(self) -> str:
        return "ja-openjtalk"

    @property
    def symbol_set(self) -> str:
        return "gsv-symbols-v2"

    def text_to_segments(self, text: str, language: str | None = None) -> Sequence[FrontendSegment]:
        ids = tuple(1 + (ord(ch) % 24) for ch in text) or (1, 2, 3, 4)
        return (FrontendSegment(text=text, phone_ids=ids, language=language or "ja"),)

    def verify_assets(self, assets_dir: Path | None = None) -> bool:
        return True


# Executed strictly inside a role="pytorch" subprocess for the end-to-end --synthesize test.
def _prepare_tiny_bundle_pytorch(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    from gsv_apple.plugins.family_vits import VITSFamilyPlugin

    seed = int(payload["seed"])
    policy = dict(payload["policy"])
    bundle_dir = Path(payload["bundle_dir"])
    ckpt_dir = work_dir / "ckpts"
    wrappers_dir = work_dir / "wrappers"

    family = VITSFamilyPlugin(use_subprocess=False)
    frontend = _StubTinyFrontend()
    ckpt_paths = family.make_tiny_model(seed=seed, output_dir=ckpt_dir, variant="v2ProPlus")
    insp = family.inspect_checkpoints(ckpt_paths)
    stage_specs = family.build_export_wrappers(ckpt_paths, wrappers_dir, policy)

    ref_wav = work_dir / "ref.wav"
    _write_pcm16_wav(ref_wav, sample_rate=insp.sample_rate, duration_s=0.3)
    voice_prompt = family.extract_voice_prompt(
        checkpoint_paths=ckpt_paths,
        ref_audio_path=ref_wav,
        ref_text="おはよう",
        frontend=frontend,
        output_bin_path=bundle_dir / "voices" / "default.bin",
    )

    return {
        "inspection": {
            "family_id": insp.family_id,
            "variant": insp.variant,
            "sample_rate": insp.sample_rate,
            "hop_samples": insp.hop_samples,
            "receptive_field_frames": insp.receptive_field_frames,
            "source_sha256": dict(insp.source_sha256),
            "model_config": dict(insp.model_config),
        },
        "upstream_commit": family.upstream_commit,
        "voice_prompt": dict(voice_prompt),
        "stages": [
            {
                "stage_name": s.stage_name,
                "wrapper_path": str(s.wrapper_path),
                "input_specs": dict(s.input_specs),
                "compute_units": s.compute_units,
                "precision": s.precision,
                "metadata": dict(s.metadata),
            }
            for s in stage_specs
        ],
    }


def _build_tiny_coreml_bundle(
    runner: SubprocessStageRunner,
    tmp_dir: Path,
    bundle_dir: Path,
    *,
    bundle_id: str,
    seed: int,
    vocoder_cu: str,
    max_resident_buckets: int,
) -> tuple[Path, int]:
    from gsv_apple.plugins.backend_coreml import CoreMLBackendPlugin

    policy: dict[str, Any] = {
        "policy_version": 1,
        "profile": f"tiny_ab_{bundle_id.replace('-', '_')}",
        "backend": "coreml",
        "buckets": {
            "strategy": "fixed",
            "semantic_prefill": [32, 64],
            "acoustic": [16, 32],
        },
        "vocoder_window": {
            "core_frames": 16,
            "halo_frames": 16,
            "safety_margin_frames": 4,
        },
        "precision": {"semantic": "fp16", "acoustic": "fp16", "vocoder": "fp16"},
        "compute_units": {
            "semantic": "cpu_and_gpu",
            "acoustic": "cpu_and_gpu",
            "vocoder": vocoder_cu,
        },
    }
    models_dir = bundle_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    pt_work = tmp_dir / f"pt_{bundle_id}"
    pt_work.mkdir(parents=True, exist_ok=True)

    pt_res = runner.run_stage(
        role="pytorch",
        entrypoint="tests.test_cli_ab:_prepare_tiny_bundle_pytorch",
        payload={"seed": seed, "policy": policy, "bundle_dir": str(bundle_dir)},
        work_dir=pt_work,
    )
    insp = pt_res.payload["inspection"]
    cfg = insp["model_config"]
    gpt_cfg = cfg["gpt"]

    backend = CoreMLBackendPlugin(timeout_s=300.0)
    compiled_artifacts: dict[str, dict[str, Any]] = {}
    for raw_spec in pt_res.payload["stages"]:
        meta = dict(raw_spec["metadata"])
        meta["path_prefix"] = "models"
        spec = StageExportSpec(
            stage_name=str(raw_spec["stage_name"]),
            wrapper_path=Path(raw_spec["wrapper_path"]),
            input_specs=dict(raw_spec["input_specs"]),
            compute_units=str(raw_spec["compute_units"]),
            precision=str(raw_spec["precision"]),
            metadata=meta,
        )
        compiled_artifacts[spec.stage_name] = dict(
            backend.capture_and_compile(
                spec,
                work_dir=tmp_dir / f"compile_{bundle_id}_{spec.stage_name}",
                output_dir=models_dir,
            )
        )

    gate = QualityGate.evaluate(
        NumericReport(max_abs=0.001, snr_db=52.0, high_band_lsd_db=0.15, all_finite=True)
    )
    policy_sha = _sha256_bytes(json.dumps(policy, sort_keys=True).encode("utf-8"))
    core_frames = int(policy["vocoder_window"]["core_frames"])
    halo_frames = int(policy["vocoder_window"]["halo_frames"])

    manifest: dict[str, Any] = {
        "schema": "gsv-voicebundle/1.0",
        "requires_runtime": "0.1",
        "bundle_id": bundle_id,
        "family": {"id": insp["family_id"], "variant": insp["variant"], "config_version": 1},
        "audio": {"sample_rate": int(insp["sample_rate"]), "channels": 1, "sample_format": "float32"},
        "frontend": {"id": "ja-openjtalk", "symbol_set": "gsv-symbols-v2"},
        "backend": {
            "id": "coreml",
            "min_os": {"iOS": "18.0", "macOS": "15.0"},
            "required_capabilities": ["stateful_kv", "multifunction"],
        },
        "artifacts": compiled_artifacts,
        "pipeline": {
            "semantic": {
                "artifact": "semantic",
                "prefill_buckets": list(policy["buckets"]["semantic_prefill"]),
                "functions": {"prefill": "prefill_{B}", "step": "step"},
                "vocab_size": int(gpt_cfg["vocab_size"]),
                "eos_token": int(gpt_cfg["eos_token"]),
                "max_new_tokens": 20,
                "sampler_defaults": {"top_k": 15, "top_p": 1.0, "temperature": 1.0},
            },
            "acoustic": {
                "artifact": "acoustic",
                "buckets": list(policy["buckets"]["acoustic"]),
                "functions": {"prior": "prior_{B}", "flow": "flow_{B}"},
                "bucket_key": "max_codes_phones",
                "latent_frames_per_code": int(cfg["latent_frames_per_code"]),
            },
            "vocoder": {
                "artifact": "vocoder",
                "input": "latent",
                "hop_samples": int(insp["hop_samples"]),
                "receptive_field_frames": int(insp["receptive_field_frames"]),
                "window": {
                    "frames": core_frames + 2 * halo_frames,
                    "core": core_frames,
                    "halo": halo_frames,
                },
            },
        },
        "voices": {
            "default_voice": "default",
            "tensor_schema": {
                "prompt_phone_ids": "int32[P]",
                "prompt_codes": "int32[1,T]",
                "ge": f"float32[1,{int(cfg['gin_channels'])},1]",
                "ge_text": f"float32[1,{int(cfg['ge_text_channels'])},1]",
            },
            "prompts": {"default": pt_res.payload["voice_prompt"]},
        },
        "memory_policy": {
            "max_resident_buckets": max_resident_buckets,
            "prewarm": {"enabled": True, "strategy": "predicted_bucket", "min_available_mb": 256},
            "kv_state": {"retain_between_utterances": True},
            "pressure_response": {
                "warning": ["evict_idle_buckets", "shrink_scratch"],
                "critical": ["evict_idle_buckets", "release_kv_state", "release_all_models"],
            },
        },
        "resolved_policy": {
            "policy_version": 1,
            "profile": policy["profile"],
            "policy_sha256": policy_sha,
            "buckets": {
                "strategy": "fixed",
                "semantic_prefill": list(policy["buckets"]["semantic_prefill"]),
                "acoustic": list(policy["buckets"]["acoustic"]),
            },
            "vocoder_window": {
                "core_frames": core_frames,
                "halo_frames": halo_frames,
                "safety_margin_frames": 4,
            },
            "precision": dict(policy["precision"]),
            "compute_units": dict(policy["compute_units"]),
        },
        "quality_gate": gate,
        "provenance": {
            "tool_version": "gsv-apple 0.1.0",
            "created_at": "2026-11-28T00:00:00Z",
            "upstream_commit": pt_res.payload["upstream_commit"],
            "source_sha256": dict(insp["source_sha256"]),
        },
    }
    validate_manifest(manifest, bundle_dir=bundle_dir, verify_files=True)
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bundle_dir, pt_res.pid


class CliABTests(unittest.TestCase):
    def test_zero_torch_imports_in_ab_and_synth_worker(self) -> None:
        cli_dir = Path(__file__).resolve().parents[1] / "gsv_apple" / "cli"
        for filename in ("ab.py", "synth_worker.py"):
            tree = ast.parse((cli_dir / filename).read_text(encoding="utf-8"), filename=filename)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertNotIn(top, {"torch", "torchaudio", "torchvision"})
                        if filename == "ab.py":
                            self.assertNotIn(top, {"coremltools", "coreai_torch"})
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".", 1)[0]
                    self.assertNotIn(top, {"torch", "torchaudio", "torchvision"})
                    if filename == "ab.py":
                        self.assertNotIn(top, {"coremltools", "coreai_torch"})

    def test_fixed_seed_determinism_zero_leakage_and_l4_firewall(self) -> None:
        runner = SubprocessStageRunner()
        repo_root = Path(__file__).resolve().parents[2]
        with runner.external_workspace(prefix="gsv_ab_det_") as tmp:
            b_dir = _make_mock_bundle(tmp / "base.gsvbundle", bundle_id="base-v1")
            c_dir = _make_mock_bundle(
                tmp / "cand.gsvbundle",
                bundle_id="cand-v1",
                vocoder_cu="cpu_and_gpu",
                extra_pad_bytes=512,
            )
            cases_path = tmp / "cases.json"
            cases_path.write_text(
                json.dumps(
                    [
                        {"case_id": "S1", "text": "こんにちは。"},
                        {"case_id": "S2", "text": "今日は晴れています。"},
                        {"case_id": "S3", "text": "テスト三番目です。"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            base_wav_dir = tmp / "wavs_base"
            cand_wav_dir = tmp / "wavs_cand"
            for idx, cid in enumerate(("S1", "S2", "S3")):
                _write_pcm16_wav(base_wav_dir / f"{cid}.wav", freq_hz=440.0 + idx * 50.0)
                _write_pcm16_wav(cand_wav_dir / f"{cid}.wav", freq_hz=880.0 + idx * 50.0)

            # L4 firewall must reject any output directory inside the git worktree.
            forbidden_out = repo_root / "ab_forbidden_session"
            with self.assertRaises(OutputPathFirewallError):
                _run_ab(
                    [
                        "ab",
                        "create",
                        "--baseline",
                        str(b_dir),
                        "--candidate",
                        str(c_dir),
                        "--cases",
                        str(cases_path),
                        "--baseline-audio-dir",
                        str(base_wav_dir),
                        "--candidate-audio-dir",
                        str(cand_wav_dir),
                        "--seed",
                        "123",
                        "--out",
                        str(forbidden_out),
                    ]
                )
            self.assertFalse(forbidden_out.exists())

            sess1 = tmp / "sess_1"
            sess2 = tmp / "sess_2"
            res1 = _run_ab(
                [
                    "ab",
                    "create",
                    "--baseline",
                    str(b_dir),
                    "--candidate",
                    str(c_dir),
                    "--cases",
                    str(cases_path),
                    "--baseline-audio-dir",
                    str(base_wav_dir),
                    "--candidate-audio-dir",
                    str(cand_wav_dir),
                    "--seed",
                    "123",
                    "--session-id",
                    "det-run-1",
                    "--out",
                    str(sess1),
                ]
            )
            _run_ab(
                [
                    "ab",
                    "create",
                    "--baseline",
                    str(b_dir),
                    "--candidate",
                    str(c_dir),
                    "--cases",
                    str(cases_path),
                    "--baseline-audio-dir",
                    str(base_wav_dir),
                    "--candidate-audio-dir",
                    str(cand_wav_dir),
                    "--seed",
                    "123",
                    "--session-id",
                    "det-run-2",
                    "--out",
                    str(sess2),
                ]
            )

            key1 = json.loads((sess1 / "sealed_key.json").read_text(encoding="utf-8"))
            key2 = json.loads((sess2 / "sealed_key.json").read_text(encoding="utf-8"))
            self.assertEqual(key1["assignment"], key2["assignment"])
            for cid in ("S1", "S2", "S3"):
                self.assertEqual(
                    (sess1 / "blind" / f"{cid}_A.wav").read_bytes(),
                    (sess2 / "blind" / f"{cid}_A.wav").read_bytes(),
                )
                self.assertEqual(
                    (sess1 / "blind" / f"{cid}_B.wav").read_bytes(),
                    (sess2 / "blind" / f"{cid}_B.wav").read_bytes(),
                )

            # Verify zero side-mapping / config-diff / bundle-ID leakage in blind_manifest.json and create output.
            blind_text = (sess1 / "blind_manifest.json").read_text(encoding="utf-8")
            blind_doc = json.loads(blind_text)
            self.assertEqual(set(blind_doc.keys()), {"schema", "session_id", "created_at", "seed", "cases"})
            for forbidden_token in ("baseline", "candidate", "config_diff", "base-v1", "cand-v1", "assignment"):
                self.assertNotIn(forbidden_token, blind_text)
                self.assertNotIn(forbidden_token, json.dumps(res1))

            # Verify GSV_OUTPUT_ROOT controls the default session root when --out is omitted.
            prev_root = os.environ.get("GSV_OUTPUT_ROOT")
            os.environ["GSV_OUTPUT_ROOT"] = str(tmp / "default_out_root")
            try:
                res_env = _run_ab(
                    [
                        "ab",
                        "create",
                        "--baseline",
                        str(b_dir),
                        "--candidate",
                        str(c_dir),
                        "--cases",
                        str(cases_path),
                        "--baseline-audio-dir",
                        str(base_wav_dir),
                        "--candidate-audio-dir",
                        str(cand_wav_dir),
                        "--seed",
                        "123",
                        "--session-id",
                        "env-root-run",
                    ]
                )
            finally:
                if prev_root is None:
                    os.environ.pop("GSV_OUTPUT_ROOT", None)
                else:
                    os.environ["GSV_OUTPUT_ROOT"] = prev_root
            expected_env_dir = (tmp / "default_out_root" / "ab-sessions" / "env-root-run").resolve()
            self.assertEqual(Path(res_env["session_dir"]).resolve(), expected_env_dir)
            self.assertTrue((expected_env_dir / "blind_manifest.json").is_file())

    def test_blind_before_reveal_tie_flow_and_unmeasured_device_metrics(self) -> None:
        runner = SubprocessStageRunner()
        with runner.external_workspace(prefix="gsv_ab_tie_") as tmp:
            b_dir = _make_mock_bundle(
                tmp / "base.gsvbundle",
                bundle_id="base-balanced",
                vocoder_core=32,
                vocoder_cu="all",
                max_resident_buckets=2,
            )
            c_dir = _make_mock_bundle(
                tmp / "cand.gsvbundle",
                bundle_id="cand-lowmem",
                vocoder_core=48,
                vocoder_cu="cpu_and_gpu",
                max_resident_buckets=1,
                extra_pad_bytes=2048,
            )
            cases_path = tmp / "cases.txt"
            cases_path.write_text("# comment\nテスト一\nテスト二\n", encoding="utf-8")

            base_wav_dir = tmp / "wavs_base"
            cand_wav_dir = tmp / "wavs_cand"
            for cid in ("C01", "C02"):
                _write_pcm16_wav(base_wav_dir / f"{cid}.wav", freq_hz=400.0)
                _write_pcm16_wav(cand_wav_dir / f"{cid}.wav", freq_hz=400.0)

            dev_base = tmp / "iphone_base.json"
            dev_base.write_text(
                json.dumps({"device": "iPhone17,1", "ttfa_ms": 210.5}),
                encoding="utf-8",
            )

            sess_dir = tmp / "session_tie"
            _run_ab(
                [
                    "ab",
                    "create",
                    "--baseline",
                    str(b_dir),
                    "--candidate",
                    str(c_dir),
                    "--cases",
                    str(cases_path),
                    "--baseline-audio-dir",
                    str(base_wav_dir),
                    "--candidate-audio-dir",
                    str(cand_wav_dir),
                    "--device-metrics-baseline",
                    str(dev_base),
                    "--seed",
                    "7",
                    "--out",
                    str(sess_dir),
                ]
            )

            # Reveal must fail before all cases are labeled.
            with self.assertRaises(ValueError):
                _run_ab(["ab", "reveal", "--session", str(sess_dir)])

            # Decide must fail before reveal (even with --confirm).
            with self.assertRaises(ValueError):
                _run_ab(
                    [
                        "ab",
                        "decide",
                        "--session",
                        str(sess_dir),
                        "--decision",
                        "approve",
                        "--confirm",
                    ]
                )

            # Label C01 via single-case args and verify partial reveal check still blocks default reveal.
            lbl1 = _run_ab(
                [
                    "ab",
                    "label",
                    "--session",
                    str(sess_dir),
                    "--case",
                    "C01",
                    "--preference",
                    "tie",
                    "--notes",
                    "听不出差别，齿音均干净",
                ]
            )
            self.assertEqual(lbl1["status"], "blind_pending")
            self.assertEqual(lbl1["remaining_cases"], ["C02"])
            self.assertNotIn("assignment", json.dumps(lbl1))

            with self.assertRaises(ValueError):
                _run_ab(["ab", "reveal", "--session", str(sess_dir)])

            # Label C02 via batch --labels-json.
            labels_json = tmp / "labels.json"
            labels_json.write_text(
                json.dumps({"C02": {"preference": "tie", "notes": "接缝自然"}}),
                encoding="utf-8",
            )
            lbl2 = _run_ab(
                [
                    "ab",
                    "label",
                    "--session",
                    str(sess_dir),
                    "--labels-json",
                    str(labels_json),
                ]
            )
            self.assertEqual(lbl2["status"], "labeled")
            self.assertEqual(lbl2["remaining_cases"], [])

            # Reveal now succeeds and exposes config diff, size delta, and explicit "unmeasured" device fields.
            report = _run_ab(["ab", "reveal", "--session", str(sess_dir)])
            self.assertFalse(report["partial"])
            self.assertEqual(report["summary"]["ties"], 2)
            self.assertEqual(report["summary"]["baseline_wins"], 0)
            self.assertEqual(report["summary"]["candidate_wins"], 0)
            self.assertTrue((sess_dir / "reveal_report.json").is_file())

            changed = set(report["config_diff"]["changed_dimensions"])
            self.assertEqual(changed, {"vocoder_window", "compute_units", "memory_policy"})
            self.assertEqual(
                report["bundle_size_comparison"]["by_artifact"]["vocoder"]["delta_bytes"],
                2048,
            )
            self.assertGreaterEqual(report["bundle_size_comparison"]["delta_bytes"], 2048)

            # Baseline device JSON had partial fields; missing fields & entire candidate must be "unmeasured".
            self.assertEqual(report["device_metrics"]["baseline"]["status"], "measured")
            self.assertEqual(report["device_metrics"]["baseline"]["ttfa_ms"], 210.5)
            self.assertEqual(report["device_metrics"]["baseline"]["phys_footprint_mb"], "unmeasured")
            self.assertEqual(report["device_metrics"]["candidate"]["status"], "unmeasured")
            self.assertEqual(report["device_metrics"]["candidate"]["ttfa_ms"], "unmeasured")
            self.assertEqual(report["device_metrics"]["candidate"]["peak_rss_mb"], "unmeasured")

            # Labeling after reveal is forbidden.
            with self.assertRaises(ValueError):
                _run_ab(
                    [
                        "ab",
                        "label",
                        "--session",
                        str(sess_dir),
                        "--case",
                        "C01",
                        "--preference",
                        "A",
                    ]
                )

            # Post-reveal adoption after all-tie based on speed/memory/size metrics.
            dec = _run_ab(
                [
                    "ab",
                    "decide",
                    "--session",
                    str(sess_dir),
                    "--decision",
                    "approve",
                    "--confirm",
                    "--notes",
                    "听不出差别，但低内存策略更稳，采用候选",
                    "--update-candidate-manifest",
                ]
            )
            self.assertEqual(dec["ear_review"], "approved")
            self.assertTrue(dec["candidate_manifest_updated"])
            updated = validate_manifest_file(c_dir / "bundle_manifest.json", verify_files=True)
            self.assertEqual(updated["quality_gate"]["ear_review"], "approved")
            self.assertIn("reviewed_at", updated["quality_gate"])

    def test_confirm_required_and_numeric_fail_blocks_approve(self) -> None:
        runner = SubprocessStageRunner()
        with runner.external_workspace(prefix="gsv_ab_gate_") as tmp:
            b_dir = _make_mock_bundle(tmp / "base.gsvbundle", bundle_id="base-ok", numeric_status="pass")
            c_dir = _make_mock_bundle(tmp / "cand.gsvbundle", bundle_id="cand-fail", numeric_status="fail")
            cases_path = tmp / "cases.txt"
            cases_path.write_text("短いテスト\n", encoding="utf-8")

            base_wav_dir = tmp / "wavs_base"
            cand_wav_dir = tmp / "wavs_cand"
            _write_pcm16_wav(base_wav_dir / "C01.wav")
            _write_pcm16_wav(cand_wav_dir / "C01.wav")

            sess_dir = tmp / "session_gate"
            _run_ab(
                [
                    "ab",
                    "create",
                    "--baseline",
                    str(b_dir),
                    "--candidate",
                    str(c_dir),
                    "--cases",
                    str(cases_path),
                    "--baseline-audio-dir",
                    str(base_wav_dir),
                    "--candidate-audio-dir",
                    str(cand_wav_dir),
                    "--out",
                    str(sess_dir),
                ]
            )
            # Test --allow-partial reveal on unlabeled session.
            rev = _run_ab(["ab", "reveal", "--session", str(sess_dir), "--allow-partial"])
            self.assertTrue(rev["partial"])
            self.assertEqual(rev["summary"]["unlabeled"], 1)

            # Omitting --confirm raises PermissionError and leaves ear_review untouched.
            with self.assertRaises(PermissionError):
                _run_ab(
                    [
                        "ab",
                        "decide",
                        "--session",
                        str(sess_dir),
                        "--decision",
                        "reject",
                        "--update-candidate-manifest",
                    ]
                )
            still_pending = validate_manifest_file(c_dir / "bundle_manifest.json", verify_files=True)
            self.assertEqual(still_pending["quality_gate"]["ear_review"], "pending")

            # Numeric fail blocks approve even with --confirm.
            with self.assertRaises(ValueError):
                _run_ab(
                    [
                        "ab",
                        "decide",
                        "--session",
                        str(sess_dir),
                        "--decision",
                        "approve",
                        "--confirm",
                        "--update-candidate-manifest",
                    ]
                )

            # Explicit reject with --confirm succeeds and transitions ear_review -> "rejected".
            rej = _run_ab(
                [
                    "ab",
                    "decide",
                    "--session",
                    str(sess_dir),
                    "--decision",
                    "reject",
                    "--confirm",
                    "--notes",
                    "Numeric gate failed",
                    "--update-candidate-manifest",
                ]
            )
            self.assertEqual(rej["ear_review"], "rejected")
            rejected_manifest = validate_manifest_file(c_dir / "bundle_manifest.json", verify_files=True)
            self.assertEqual(rejected_manifest["quality_gate"]["ear_review"], "rejected")

    def test_missing_empty_and_nonfinite_wav_preserves_failure_without_corrupting_baseline(self) -> None:
        runner = SubprocessStageRunner()
        with runner.external_workspace(prefix="gsv_ab_waverr_") as tmp:
            b_dir = _make_mock_bundle(tmp / "base.gsvbundle", bundle_id="base-safe")
            c_dir = _make_mock_bundle(tmp / "cand.gsvbundle", bundle_id="cand-broken")
            cases_path = tmp / "cases.txt"
            cases_path.write_text("ケース1\nケース2\n", encoding="utf-8")

            base_wav_dir = tmp / "wavs_base"
            cand_wav_dir = tmp / "wavs_cand"
            _write_pcm16_wav(base_wav_dir / "C01.wav")
            _write_pcm16_wav(base_wav_dir / "C02.wav")
            _write_pcm16_wav(cand_wav_dir / "C01.wav")
            # C02.wav missing on candidate side.

            base_manifest_before = (b_dir / "bundle_manifest.json").read_bytes()
            base_c01_before = (base_wav_dir / "C01.wav").read_bytes()

            sess_missing = tmp / "sess_missing"
            with self.assertRaises(ValueError):
                _run_ab(
                    [
                        "ab",
                        "create",
                        "--baseline",
                        str(b_dir),
                        "--candidate",
                        str(c_dir),
                        "--cases",
                        str(cases_path),
                        "--baseline-audio-dir",
                        str(base_wav_dir),
                        "--candidate-audio-dir",
                        str(cand_wav_dir),
                        "--out",
                        str(sess_missing),
                    ]
                )
            failed_doc = json.loads((sess_missing / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(failed_doc["status"], "failed")
            self.assertTrue(failed_doc["baseline_usable"])
            self.assertEqual(len(failed_doc["failures"]), 1)
            self.assertEqual(failed_doc["failures"][0]["side"], "candidate")
            self.assertEqual(failed_doc["failures"][0]["case_id"], "C02")
            self.assertFalse((sess_missing / "blind_manifest.json").exists())

            # Baseline remains completely untouched.
            self.assertEqual((b_dir / "bundle_manifest.json").read_bytes(), base_manifest_before)
            self.assertEqual((base_wav_dir / "C01.wav").read_bytes(), base_c01_before)

            # Test empty WAV and non-finite IEEE float WAV rejection.
            _write_empty_wav(cand_wav_dir / "C01.wav")
            _write_float32_wav(
                cand_wav_dir / "C02.wav",
                np.asarray([0.1, float("nan"), -0.2, 0.0], dtype=np.float32),
            )
            sess_corrupt = tmp / "sess_corrupt"
            with self.assertRaises(ValueError):
                _run_ab(
                    [
                        "ab",
                        "create",
                        "--baseline",
                        str(b_dir),
                        "--candidate",
                        str(c_dir),
                        "--cases",
                        str(cases_path),
                        "--baseline-audio-dir",
                        str(base_wav_dir),
                        "--candidate-audio-dir",
                        str(cand_wav_dir),
                        "--out",
                        str(sess_corrupt),
                    ]
                )
            corrupt_doc = json.loads((sess_corrupt / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(corrupt_doc["status"], "failed")
            self.assertTrue(corrupt_doc["baseline_usable"])
            self.assertEqual(len(corrupt_doc["failures"]), 2)
            self.assertIn("Non-finite", corrupt_doc["failure_reason"])

    def test_e2e_synthesize_tiny_coreml_bundles_full_loop(self) -> None:
        runner = SubprocessStageRunner(default_timeout_s=300.0)
        with runner.external_workspace(prefix="gsv_ab_e2e_") as tmp:
            base_bundle, pt_pid_base = _build_tiny_coreml_bundle(
                runner,
                tmp,
                tmp / "base_tiny.gsvbundle",
                bundle_id="tiny-base",
                seed=301,
                vocoder_cu="cpu_and_gpu",
                max_resident_buckets=2,
            )
            cand_bundle, pt_pid_cand = _build_tiny_coreml_bundle(
                runner,
                tmp,
                tmp / "cand_tiny.gsvbundle",
                bundle_id="tiny-cand",
                seed=301,
                vocoder_cu="all",
                max_resident_buckets=1,
            )

            cases_path = tmp / "synth_cases.json"
            cases_path.write_text(
                json.dumps(
                    [
                        {"case_id": "K1", "text": "短句测试", "phone_ids": [1, 2, 3, 4, 5, 6]},
                        {
                            "case_id": "K2",
                            "text": "跨窗测试",
                            "phone_ids": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            sess_dir = tmp / "ab_synth_session"
            created = _run_ab(
                [
                    "ab",
                    "create",
                    "--baseline",
                    str(base_bundle),
                    "--candidate",
                    str(cand_bundle),
                    "--cases",
                    str(cases_path),
                    "--synthesize",
                    "--seed",
                    "99",
                    "--min-tokens",
                    "12",
                    "--max-new-tokens",
                    "18",
                    "--out",
                    str(sess_dir),
                ]
            )
            self.assertEqual(created["status"], "blind_pending")
            self.assertEqual(created["case_count"], 2)

            for cid in ("K1", "K2"):
                for side in ("A", "B"):
                    wav_path = sess_dir / "blind" / f"{cid}_{side}.wav"
                    self.assertTrue(wav_path.is_file())
                    with wave.open(str(wav_path), "rb") as wf:
                        self.assertEqual(wf.getnchannels(), 1)
                        self.assertEqual(wf.getsampwidth(), 2)
                        self.assertEqual(wf.getframerate(), 32000)
                        self.assertGreater(wf.getnframes(), 0)

            sealed = json.loads((sess_dir / "sealed_key.json").read_text(encoding="utf-8"))
            mac = sealed["mac_audition_metrics"]
            self.assertEqual(mac["mode"], "synthesized")

            base_pid = mac["baseline"]["worker_pid"]
            cand_pid = mac["candidate"]["worker_pid"]
            self.assertNotEqual(base_pid, os.getpid())
            self.assertNotEqual(cand_pid, os.getpid())
            self.assertNotEqual(base_pid, cand_pid)
            self.assertNotIn(base_pid, {pt_pid_base, pt_pid_cand})
            self.assertNotIn(cand_pid, {pt_pid_base, pt_pid_cand})

            for side_key in ("baseline", "candidate"):
                side_metrics = mac[side_key]
                self.assertEqual(len(side_metrics["cases"]), 2)
                self.assertEqual(side_metrics["cases"][0]["warm_state"], "cold")
                self.assertEqual(side_metrics["cases"][1]["warm_state"], "warm")
                self.assertGreater(side_metrics["peak_rss_mb"], 0.0)
                self.assertIsInstance(side_metrics["warm_summary"]["mean_ttfa_ms"], float)
                for c_stat in side_metrics["cases"]:
                    self.assertTrue(c_stat["all_finite"])
                    self.assertGreater(c_stat["ttfa_ms"], 0.0)
                    self.assertGreaterEqual(c_stat["total_ms"], c_stat["ttfa_ms"])
                    self.assertGreater(c_stat["audio_duration_s"], 0.0)
                    self.assertGreater(c_stat["rtf"], 0.0)
                    self.assertGreaterEqual(c_stat["num_codes"], 12)
                    # 12+ codes -> 24+ latent frames > core_frames=16 -> exercises >= 2 sliding windows.
                    self.assertGreaterEqual(c_stat["num_windows"], 2)

            # Label -> reveal -> decide -> verify candidate manifest updated cleanly.
            _run_ab(["ab", "label", "--session", str(sess_dir), "--case", "K1", "--preference", "A"])
            _run_ab(["ab", "label", "--session", str(sess_dir), "--case", "K2", "--preference", "tie"])
            revealed = _run_ab(["ab", "reveal", "--session", str(sess_dir)])
            self.assertEqual(revealed["summary"]["labeled_cases"], 2)
            self.assertEqual(revealed["summary"]["ties"], 1)
            self.assertEqual(
                set(revealed["config_diff"]["changed_dimensions"]),
                {"compute_units", "memory_policy"},
            )
            self.assertEqual(revealed["device_metrics"]["baseline"]["status"], "unmeasured")
            self.assertEqual(revealed["device_metrics"]["candidate"]["status"], "unmeasured")

            decided = _run_ab(
                [
                    "ab",
                    "decide",
                    "--session",
                    str(sess_dir),
                    "--decision",
                    "approve",
                    "--confirm",
                    "--update-candidate-manifest",
                ]
            )
            self.assertEqual(decided["ear_review"], "approved")
            cand_manifest = validate_manifest_file(
                cand_bundle / "bundle_manifest.json", verify_files=True
            )
            self.assertEqual(cand_manifest["quality_gate"]["ear_review"], "approved")

    def test_main_cli_dispatch_json_and_exit_codes(self) -> None:
        from gsv_apple.cli.main import main as cli_main

        runner = SubprocessStageRunner()
        repo_root = Path(__file__).resolve().parents[2]
        with runner.external_workspace(prefix="gsv_ab_main_") as tmp:
            b_dir = _make_mock_bundle(tmp / "base.gsvbundle", bundle_id="main-base")
            c_dir = _make_mock_bundle(tmp / "cand.gsvbundle", bundle_id="main-cand")
            cases_path = tmp / "cases.txt"
            cases_path.write_text("テスト\n", encoding="utf-8")
            b_wav = tmp / "b_wavs"
            c_wav = tmp / "c_wavs"
            _write_pcm16_wav(b_wav / "C01.wav")
            _write_pcm16_wav(c_wav / "C01.wav")

            def _invoke(argv: list[str]) -> tuple[int, str, str]:
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    rc = cli_main(argv)
                return rc, out_buf.getvalue(), err_buf.getvalue()

            # L4 firewall -> exit code 2.
            rc_fw, _, err_fw = _invoke(
                [
                    "--json",
                    "ab",
                    "create",
                    "--baseline",
                    str(b_dir),
                    "--candidate",
                    str(c_dir),
                    "--cases",
                    str(cases_path),
                    "--baseline-audio-dir",
                    str(b_wav),
                    "--candidate-audio-dir",
                    str(c_wav),
                    "--out",
                    str(repo_root / "ab_cli_forbidden"),
                ]
            )
            self.assertEqual(rc_fw, 2)
            self.assertEqual(json.loads(err_fw)["error_type"], "OutputPathFirewallError")

            # Global --json before subcommand on create.
            sess = tmp / "main_sess"
            rc_c, out_c, _ = _invoke(
                [
                    "--json",
                    "ab",
                    "create",
                    "--baseline",
                    str(b_dir),
                    "--candidate",
                    str(c_dir),
                    "--cases",
                    str(cases_path),
                    "--baseline-audio-dir",
                    str(b_wav),
                    "--candidate-audio-dir",
                    str(c_wav),
                    "--out",
                    str(sess),
                ]
            )
            self.assertEqual(rc_c, 0)
            self.assertEqual(json.loads(out_c)["status"], "blind_pending")

            # Per-subcommand --json after subcommand on label & reveal.
            rc_l, out_l, _ = _invoke(
                ["ab", "label", "--session", str(sess), "--case", "C01", "--preference", "A", "--json"]
            )
            self.assertEqual(rc_l, 0)
            self.assertEqual(json.loads(out_l)["status"], "labeled")

            rc_r, out_r, _ = _invoke(["ab", "reveal", "--session", str(sess), "--json"])
            self.assertEqual(rc_r, 0)
            self.assertEqual(json.loads(out_r)["summary"]["labeled_cases"], 1)

            # Missing --confirm -> PermissionError -> exit code 4.
            rc_nc, _, err_nc = _invoke(
                ["ab", "decide", "--session", str(sess), "--decision", "approve", "--json"]
            )
            self.assertEqual(rc_nc, 4)
            self.assertEqual(json.loads(err_nc)["error_type"], "PermissionError")

            rc_d, out_d, _ = _invoke(
                [
                    "ab",
                    "decide",
                    "--session",
                    str(sess),
                    "--decision",
                    "approve",
                    "--confirm",
                    "--json",
                ]
            )
            self.assertEqual(rc_d, 0)
            self.assertEqual(json.loads(out_d)["ear_review"], "approved")

    def test_t5_splitting_for_short_interactive_and_bundle_frontend_forwarding(self) -> None:
        from unittest import mock

        runner = SubprocessStageRunner()
        with runner.external_workspace(prefix="gsv_ab_fe_") as tmp:
            # Build a short_interactive-shaped manifest (prefill=[256, 384], acoustic=[64, 96, 128, 192]).
            short_dir = _make_mock_bundle(tmp / "short.gsvbundle", bundle_id="short-interactive")
            manifest = json.loads((short_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
            manifest["artifacts"]["semantic"]["functions"] = ["prefill_256", "prefill_384", "step"]
            manifest["artifacts"]["semantic"]["state"]["kv_capacity"] = 1024
            manifest["pipeline"]["semantic"]["prefill_buckets"] = [256, 384]
            manifest["pipeline"]["semantic"]["max_new_tokens"] = 1000
            manifest["artifacts"]["acoustic"]["functions"] = [
                f"{fn}_{b}" for b in (64, 96, 128, 192) for fn in ("prior", "flow")
            ]
            manifest["pipeline"]["acoustic"]["buckets"] = [64, 96, 128, 192]
            manifest["resolved_policy"]["buckets"]["semantic_prefill"] = [256, 384]
            manifest["resolved_policy"]["buckets"]["acoustic"] = [64, 96, 128, 192]
            validate_manifest(manifest, bundle_dir=short_dir, verify_files=True)
            (short_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            # Prompt has 4 phones + 4 codes = 8 -> min(384-8, floor((1024-8)/3.5), floor(192/2.5), floor(1000/2.5)) = 76.
            budget = _compute_max_target_phones(manifest, "default")
            self.assertEqual(budget, 76)

            # Verify four-wall spec table values on balanced_dialogue-shaped manifest.
            balanced = json.loads(json.dumps(manifest))
            balanced["pipeline"]["semantic"]["prefill_buckets"] = [256, 384, 512, 640]
            balanced["pipeline"]["acoustic"]["buckets"] = [96, 128, 192, 256, 384, 512]
            for phones, codes, expected in ((85, 190, 204), (160, 290, 164), (230, 400, 10)):
                balanced["voices"]["prompts"]["default"]["tensors"]["prompt_phone_ids"]["shape"] = [phones]
                balanced["voices"]["prompts"]["default"]["tensors"]["prompt_codes"]["shape"] = [1, codes]
                self.assertEqual(_compute_max_target_phones(balanced, "default"), expected)

            # Resolve DEFAULT_AB_CASES (T1..T5) with real pyopenjtalk and verify T5 splits <= 76.
            segs_list, meta = _resolve_case_segments_for_bundle(
                DEFAULT_AB_CASES,
                bundle_dir=short_dir,
                manifest=manifest,
                voice_name="default",
            )
            self.assertTrue(meta["used_frontend"])
            self.assertEqual(meta["max_target_phones"], 76)
            self.assertFalse(meta["bundle_dict_used"])
            self.assertFalse(meta["bundle_user_dict_used"])
            self.assertEqual(len(segs_list), 5)
            # T5 (index 4) has >76 phones unsplit, so it must split into >= 2 segments all <= 76.
            self.assertGreaterEqual(len(segs_list[4]), 2)
            for case_segs in segs_list:
                for seg in case_segs:
                    self.assertGreater(len(seg), 0)
                    self.assertLessEqual(len(seg), 76)

            # Exhausted budget (ref_total >= max_prefill) must fail clearly.
            exhausted = json.loads(json.dumps(manifest))
            exhausted["voices"]["prompts"]["default"]["tensors"]["prompt_phone_ids"]["shape"] = [200]
            exhausted["voices"]["prompts"]["default"]["tensors"]["prompt_codes"]["shape"] = [1, 200]
            with self.assertRaises(ValueError):
                _compute_max_target_phones(exhausted, "default")

            # Bundle-local frontend/open_jtalk_dic_utf_8-1.11 (with sys.dic) and frontend/user.dict
            # must be auto-discovered and forwarded to JapaneseOpenJTalkFrontendPlugin.
            bundle_dict = short_dir / "frontend" / "open_jtalk_dic_utf_8-1.11"
            bundle_dict.mkdir(parents=True, exist_ok=True)
            (bundle_dict / "sys.dic").write_bytes(b"stub-dic")
            bundle_user_dict = short_dir / "frontend" / "user.dict"
            bundle_user_dict.write_bytes(b"stub-user-dict")

            captured_kwargs: list[dict[str, Any]] = []

            class _SpyFrontend:
                def __init__(self, **kwargs: Any) -> None:
                    captured_kwargs.append(dict(kwargs))

                def text_to_segments(self, text: str, language: str | None = None) -> Sequence[FrontendSegment]:
                    return (FrontendSegment(text=text, phone_ids=(1, 2, 3), language=language or "ja"),)

            with mock.patch(
                "gsv_apple.plugins.frontend_ja_openjtalk.JapaneseOpenJTalkFrontendPlugin",
                side_effect=_SpyFrontend,
            ):
                segs_fwd, meta_fwd = _resolve_case_segments_for_bundle(
                    [
                        {"case_id": "TXT", "text": "テスト", "language": "ja"},
                        {"case_id": "PRE", "text": "固定", "phone_ids": [9, 8, 7]},
                    ],
                    bundle_dir=short_dir,
                    manifest=manifest,
                    voice_name="default",
                )

            self.assertEqual(len(captured_kwargs), 1)
            self.assertEqual(captured_kwargs[0]["dict_dir"], bundle_dict.resolve())
            self.assertEqual(captured_kwargs[0]["user_dict"], bundle_user_dict.resolve())
            self.assertEqual(captured_kwargs[0]["max_target_phones"], 76)
            self.assertTrue(meta_fwd["bundle_dict_used"])
            self.assertTrue(meta_fwd["bundle_user_dict_used"])
            # Precomputed phone_ids stay verbatim.
            self.assertEqual(segs_fwd[0], [[1, 2, 3]])
            self.assertEqual(segs_fwd[1], [[9, 8, 7]])

    def test_synth_worker_rejects_zero_max_new_tokens(self) -> None:
        from gsv_apple.cli.synth_worker import synthesize_bundle_cases

        runner = SubprocessStageRunner()
        with runner.external_workspace(prefix="gsv_sw_zero_") as tmp:
            b_dir = _make_mock_bundle(tmp / "base.gsvbundle", bundle_id="sw-zero")
            out_dir = tmp / "wav_out"
            with self.assertRaisesRegex(ValueError, "max_new_tokens"):
                synthesize_bundle_cases(
                    {
                        "bundle_dir": str(b_dir),
                        "output_dir": str(out_dir),
                        "max_new_tokens": 0,
                        "cases": [{"case_id": "Z1", "text": "x", "phone_ids": [1, 2, 3]}],
                    },
                    tmp,
                )

    def test_synth_worker_top_p_upstream_golden_parity(self) -> None:
        from gsv_apple.cli.synth_worker import _compute_candidate_distribution, _sample_next_token

        logits_32 = [0.0] * 32
        logits_32[2] = 2.6
        logits_32[5] = 2.1
        logits_32[9] = 1.7
        logits_32[14] = 1.4
        logits_32[19] = 1.1
        logits_32[25] = 0.9
        for i in range(32):
            if logits_32[i] == 0.0:
                logits_32[i] = -0.3 - 0.05 * i

        exact_logits = [math.log(0.5), math.log(0.25), math.log(0.125), math.log(0.125)]
        order_logits = [2.0, 1.0, 0.0, -1.0]
        denom_logits = [2.0, 1.9] + [0.0] * 100
        neg_logits = [-1.5, -2.0, -2.2, -2.5, -3.0, -3.5, -4.0, -5.0, -6.0, -1.8]
        logits_eos = list(logits_32)
        logits_eos[31] = 10.0

        golden_cases = [
            (
                "default_topP1_temp1_topK15",
                logits_32,
                [],
                15,
                31,
                15,
                1.0,
                1.0,
                1.0,
                0,
                False,
                [
                    (0, 0.0177413),
                    (1, 0.0168761),
                    (2, 0.3224331),
                    (3, 0.0152701),
                    (4, 0.0145254),
                    (5, 0.1955656),
                    (6, 0.0131431),
                    (7, 0.0125021),
                    (8, 0.0118924),
                    (9, 0.1310915),
                    (10, 0.0107607),
                    (11, 0.0102358),
                    (14, 0.0971150),
                    (19, 0.0719446),
                    (25, 0.0589032),
                ],
            ),
            (
                "order_topP_before_temp_highT",
                order_logits,
                [],
                5,
                3,
                4,
                0.70,
                3.0,
                1.0,
                0,
                False,
                [(0, 1.0)],
            ),
            (
                "full_vocab_softmax_denom_vs_topK",
                denom_logits,
                [],
                15,
                101,
                2,
                0.50,
                1.0,
                1.0,
                0,
                False,
                [(0, 0.5249792), (1, 0.4750208)],
            ),
            (
                "boundary_exact_eq_topP075",
                exact_logits,
                [],
                5,
                3,
                4,
                0.75,
                1.0,
                1.0,
                0,
                False,
                [(0, 0.6666667), (1, 0.3333333)],
            ),
            (
                "boundary_just_below_topP074",
                exact_logits,
                [],
                5,
                3,
                4,
                0.74,
                1.0,
                1.0,
                0,
                False,
                [(0, 1.0)],
            ),
            (
                "all_negative_rp135_topP08_temp07",
                neg_logits,
                [0, 9, 0, 1],
                10,
                9,
                8,
                0.8,
                0.7,
                1.35,
                0,
                False,
                [(0, 0.3512666), (2, 0.2735667), (3, 0.1782120), (9, 0.1969548)],
            ),
            (
                "minTokens_eos_masked_topP08_temp08",
                logits_eos,
                [2, 5, 2],
                3,
                31,
                15,
                0.8,
                0.8,
                1.35,
                11,
                False,
                [
                    (0, 0.0166978),
                    (1, 0.0156862),
                    (2, 0.2698014),
                    (3, 0.0138430),
                    (5, 0.1698173),
                    (9, 0.2034212),
                    (14, 0.1398092),
                    (19, 0.0960894),
                    (25, 0.0748345),
                ],
            ),
        ]

        for name, lvec, hist, step_idx, eos_tok, tk, tp, temp, rp, mt, exp_eos, exp_probs in golden_cases:
            with self.subTest(case=name):
                indices, probs, eos_argmax = _compute_candidate_distribution(
                    np.asarray(lvec, dtype=np.float32),
                    hist,
                    step_idx=step_idx,
                    eos_token=eos_tok,
                    top_k=tk,
                    top_p=tp,
                    temperature=temp,
                    repetition_penalty=rp,
                    min_tokens=mt,
                )
                self.assertEqual(eos_argmax, exp_eos)
                self.assertEqual(indices.tolist(), [idx for idx, _ in exp_probs])
                for actual_p, (_, expected_p) in zip(probs.tolist(), exp_probs):
                    self.assertAlmostEqual(actual_p, expected_p, delta=1e-5)

                # Confirm _sample_next_token only draws from the surviving candidate set.
                rng = np.random.default_rng(1234)
                allowed_ids = {idx for idx, _ in exp_probs}
                for _ in range(32):
                    tok, finished = _sample_next_token(
                        np.asarray(lvec, dtype=np.float32),
                        hist,
                        step_idx=step_idx,
                        eos_token=eos_tok,
                        top_k=tk,
                        top_p=tp,
                        temperature=temp,
                        repetition_penalty=rp,
                        min_tokens=mt,
                        rng=rng,
                    )
                    self.assertIn(tok, allowed_ids)
                    self.assertEqual(finished, exp_eos or (tok == eos_tok))


if __name__ == "__main__":
    unittest.main()
