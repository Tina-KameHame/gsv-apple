from __future__ import annotations

import ast
import pathlib
import re
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "python" / "gsv_apple" / "core"
SWIFT_SOURCES_DIR = REPO_ROOT / "swift" / "GSVKit" / "Sources"
SWIFT_RUNTIME_DIR = SWIFT_SOURCES_DIR / "GSVRuntime"
SWIFT_AUDIO_DIR = SWIFT_SOURCES_DIR / "GSVAudio"

FORBIDDEN_PY_PREFIXES = (
    "torch",
    "torchaudio",
    "torchvision",
    "coremltools",
    "coreai_torch",
    "gsv_apple.plugins",
)

ALLOWED_GSV_RUNTIME_IMPORTS = frozenset(
    {
        "Accelerate",
        "CryptoKit",
        "Darwin",
        "Dispatch",
        "Foundation",
        "Synchronization",
        "os",
    }
)

ALLOWED_GSV_AUDIO_IMPORTS = ALLOWED_GSV_RUNTIME_IMPORTS | frozenset(
    {
        "AVFAudio",
        "AVFoundation",
        "AudioToolbox",
        "CoreAudio",
        "GSVRuntime",
    }
)

SWIFT_IMPORT_RE = re.compile(
    r"^\s*(?:@[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?\s+)*import\s+"
    r"(?:(?:typealias|struct|class|enum|protocol|let|var|func)\s+)?"
    r"([A-Za-z_][A-Za-z0-9_]*)"
)
SWIFT_CAN_IMPORT_RE = re.compile(r"\bcanImport\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")

FORBIDDEN_SWIFT_BASE_MODULES = frozenset(
    {
        "AppKit",
        "COpenJTalk",
        "CoreAI",
        "CoreML",
        "GSVTestSupport",
        "SwiftUI",
        "UIKit",
    }
)

HARDCODED_MODEL_FACT_PATTERNS = (
    ("sample_rate_literal", re.compile(r"(?<![A-Za-z0-9_.])(?:24_?000|32_?000|48_?000)(?![A-Za-z0-9_])")),
    (
        "model_or_dict_identifier",
        re.compile(
            r"\b(?:semantic|acoustic|vocoder)\.(?:mlpackage|mlmodelc|mlmodel|aimodel|aimodelc)\b"
            r"|\b(?:open_jtalk_dic|naist-jdic|gsv-symbols-v\d+)\b"
        ),
    ),
)

HOT_PATH_EXISTENTIAL_RE = re.compile(
    r"\bany\s+(?:GSVRuntime\.)?"
    r"(?:InferenceBackend|ModelFamilyPipeline|CompiledFunction|TensorHandle|KVStateHandle|TextFrontend)\b"
)


def _strip_comments_preserve_lines(text: str, *, is_swift: bool) -> list[str]:
    out: list[str] = []
    in_block = False
    for line in text.splitlines():
        if not is_swift:
            code = line.split("#", 1)[0]
            out.append(code)
            continue
        buf: list[str] = []
        i = 0
        n = len(line)
        in_str = False
        while i < n:
            if in_block:
                end = line.find("*/", i)
                if end == -1:
                    i = n
                else:
                    in_block = False
                    i = end + 2
                continue
            ch = line[i]
            if in_str:
                buf.append(ch)
                if ch == "\\" and i + 1 < n:
                    buf.append(line[i + 1])
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                buf.append(ch)
                i += 1
            elif line.startswith("//", i):
                break
            elif line.startswith("/*", i):
                in_block = True
                i += 2
            else:
                buf.append(ch)
                i += 1
        out.append("".join(buf))
    return out


def _scan_swift_imports(source: str, rel: str, allowed: frozenset[str]) -> list[str]:
    violations: list[str] = []
    for lineno, line in enumerate(_strip_comments_preserve_lines(source, is_swift=True), 1):
        m = SWIFT_IMPORT_RE.match(line)
        if m:
            mod = m.group(1)
            if (
                mod not in allowed
                or mod in FORBIDDEN_SWIFT_BASE_MODULES
                or mod.startswith(("GSVBackend", "GSVFamily", "GSVFrontend"))
            ):
                violations.append(f"{rel}:{lineno}: forbidden import {mod}")
        for cm in SWIFT_CAN_IMPORT_RE.finditer(line):
            mod = cm.group(1)
            if mod in FORBIDDEN_SWIFT_BASE_MODULES or mod.startswith(
                ("GSVBackend", "GSVFamily", "GSVFrontend")
            ):
                violations.append(f"{rel}:{lineno}: forbidden canImport({mod})")
    return violations


def _scan_hardcoded_facts(source: str, rel: str, *, is_swift: bool) -> list[str]:
    violations: list[str] = []
    for lineno, line in enumerate(_strip_comments_preserve_lines(source, is_swift=is_swift), 1):
        for rule_name, pat in HARDCODED_MODEL_FACT_PATTERNS:
            m = pat.search(line)
            if m:
                violations.append(f"{rel}:{lineno}: {rule_name} ({m.group(0)})")
    return violations


def _scan_hot_path_existentials(source: str, rel: str) -> list[str]:
    violations: list[str] = []
    for lineno, line in enumerate(_strip_comments_preserve_lines(source, is_swift=True), 1):
        m = HOT_PATH_EXISTENTIAL_RE.search(line)
        if m:
            violations.append(f"{rel}:{lineno}: forbidden hot-path existential ({m.group(0)})")
    return violations


class ImportBoundaryTest(unittest.TestCase):
    def test_core_has_zero_forbidden_imports(self) -> None:
        py_files = sorted(CORE_DIR.rglob("*.py"))
        self.assertGreater(len(py_files), 0)

        violations: list[str] = []
        for py_file in py_files:
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
            rel = py_file.relative_to(REPO_ROOT).as_posix()

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(
                            alias.name == p or alias.name.startswith(p + ".")
                            for p in FORBIDDEN_PY_PREFIXES
                        ):
                            violations.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if any(mod == p or mod.startswith(p + ".") for p in FORBIDDEN_PY_PREFIXES):
                        violations.append(f"{rel}:{node.lineno}: from {mod} import ...")
                    if mod == "gsv_apple":
                        for alias in node.names:
                            if alias.name == "plugins":
                                violations.append(f"{rel}:{node.lineno}: from gsv_apple import plugins")
                elif isinstance(node, ast.Call):
                    if (
                        isinstance(node.func, ast.Name)
                        and node.func.id == "__import__"
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        target = node.args[0].value
                        if any(
                            target == p or target.startswith(p + ".")
                            for p in FORBIDDEN_PY_PREFIXES
                        ):
                            violations.append(f"{rel}:{node.lineno}: __import__({target!r})")

        self.assertEqual(violations, [])

    def test_swift_immutable_base_has_zero_forbidden_imports(self) -> None:
        targets = (
            (SWIFT_RUNTIME_DIR, ALLOWED_GSV_RUNTIME_IMPORTS),
            (SWIFT_AUDIO_DIR, ALLOWED_GSV_AUDIO_IMPORTS),
        )
        violations: list[str] = []
        for directory, allowed in targets:
            swift_files = sorted(directory.rglob("*.swift"))
            self.assertGreater(len(swift_files), 0)
            for sf in swift_files:
                rel = sf.relative_to(REPO_ROOT).as_posix()
                violations.extend(_scan_swift_imports(sf.read_text(encoding="utf-8"), rel, allowed))
        self.assertEqual(violations, [])

    def test_immutable_base_has_zero_hardcoded_model_facts(self) -> None:
        violations: list[str] = []
        for py_file in sorted(CORE_DIR.rglob("*.py")):
            rel = py_file.relative_to(REPO_ROOT).as_posix()
            violations.extend(
                _scan_hardcoded_facts(py_file.read_text(encoding="utf-8"), rel, is_swift=False)
            )
        for directory in (SWIFT_RUNTIME_DIR, SWIFT_AUDIO_DIR):
            for sf in sorted(directory.rglob("*.swift")):
                rel = sf.relative_to(REPO_ROOT).as_posix()
                violations.extend(
                    _scan_hardcoded_facts(sf.read_text(encoding="utf-8"), rel, is_swift=True)
                )
        self.assertEqual(violations, [])

    def test_swift_sources_forbid_hot_path_protocol_existentials(self) -> None:
        swift_files = [
            sf
            for sf in sorted(SWIFT_SOURCES_DIR.rglob("*.swift"))
            if "GSVTestSupport" not in sf.parts
        ]
        self.assertGreater(len(swift_files), 0)
        violations: list[str] = []
        for sf in swift_files:
            rel = sf.relative_to(REPO_ROOT).as_posix()
            violations.extend(_scan_hot_path_existentials(sf.read_text(encoding="utf-8"), rel))
        self.assertEqual(violations, [])

    def test_guard_scanners_catch_synthetic_violations(self) -> None:
        self.assertTrue(
            _scan_swift_imports(
                "@preconcurrency import CoreML\n#if canImport(GSVFamilyVITS)\n#endif",
                "GSVRuntime/Fake.swift",
                ALLOWED_GSV_RUNTIME_IMPORTS,
            )
        )
        self.assertEqual(
            _scan_swift_imports(
                "// import CoreML\n/* import CoreAI */\nimport Foundation\n",
                "GSVRuntime/Clean.swift",
                ALLOWED_GSV_RUNTIME_IMPORTS,
            ),
            [],
        )
        self.assertEqual(len(_scan_hardcoded_facts("let sr = 32000\n", "Fake.swift", is_swift=True)), 1)
        self.assertEqual(
            len(_scan_hardcoded_facts('let f = "semantic.mlmodelc"\n', "Fake.py", is_swift=False)),
            1,
        )
        self.assertEqual(
            len(_scan_hot_path_existentials("var b: any InferenceBackend\n", "Fake.swift")),
            1,
        )


if __name__ == "__main__":
    unittest.main()
