#!/usr/bin/env python3
"""Lists all fork heuristics, their policy/rule files, documented thresholds, and unit tests."""

import pathlib
import re
import sys

CONST_RE = re.compile(
    r"^\s*(?:static\s+|inline\s+)*constexpr\s+([A-Za-z0-9_:<>]+)\s+([A-Z][A-Z0-9_]+)\s*=\s*([^;]+);"
)

# Authoritative registry of fork heuristics (domain, class/name, primary file, test file).
HEURISTICS = [
    ("Core/Timing", "ClockGovernorPolicy", "src/core/heuristics/clock_governor_policy.h", "src/tests/core/core_timing.cpp"),
    ("Core/Memory", "GuardPolicy", "src/core/memory/guard_policy.h", "src/tests/core/memory/gpu_guard.cpp"),
    ("Audio", "OutputPacer", "src/audio_core/output_pacer.cpp", ""),
    ("PICA", "ListRepeatPolicy", "src/video_core/pica/list_repeat_policy.h", "src/tests/video_core/pica_policies.cpp"),
    ("PICA", "WideScreenPolicy", "src/video_core/pica/wide_screen_policy.h", "src/tests/video_core/pica_policies.cpp"),
    ("PICA", "CoverCache", "src/video_core/pica/cover_cache.h", ""),
    ("WorkRules", "TwinPassRule", "src/video_core/work_rules/twin_pass_rule.h", "src/tests/video_core/work_rules.cpp"),
    ("WorkRules", "RepeatedEyeRule", "src/video_core/work_rules/repeated_eye_rule.h", "src/tests/video_core/work_rules.cpp"),
    ("WorkRules", "RepeatedRunRule", "src/video_core/work_rules/repeated_run_rule.h", "src/tests/video_core/work_rules.cpp"),
    ("Liveness", "LivenessGraphSolver", "src/video_core/liveness/frame_graph.h", "src/tests/video_core/frame_liveness.cpp"),
    ("Liveness", "LivenessTrustPolicy", "src/video_core/liveness/trust_policy.h", "src/tests/video_core/frame_liveness.cpp"),
    ("Liveness", "ColumnUseTracker/DepthUseTracker", "src/video_core/liveness/column_use.h", "src/tests/video_core/renderer_policies.cpp"),
    ("VideoCore", "ScalePolicy", "src/video_core/heuristics/scale_policy.h", "src/tests/video_core/renderer_policies.cpp"),
    ("VideoCore", "DownscaledTargetPolicy", "src/video_core/heuristics/downscaled_target_policy.h", "src/tests/video_core/renderer_policies.cpp"),
    ("VideoCore", "LateReadbackPolicy", "src/video_core/heuristics/late_readback_policy.h", "src/tests/video_core/renderer_policies.cpp"),
    ("VideoCore", "PacingPolicy", "src/video_core/heuristics/pacing_policy.h", "src/tests/video_core/renderer_policies.cpp"),
    ("VideoCore", "ResolutionPolicy", "src/video_core/heuristics/resolution_policy.h", "src/tests/video_core/renderer_policies.cpp"),
    ("Vulkan", "DepthFirstPolicy", "src/video_core/renderer_vulkan/vk_depth_first_policy.h", "src/tests/video_core/renderer_policies.cpp"),
    ("Vulkan", "DrawReusePolicy", "src/video_core/renderer_vulkan/vk_draw_reuse_policy.h", "src/tests/video_core/renderer_policies.cpp"),
    ("Vulkan", "DepthStorePolicy", "src/video_core/renderer_vulkan/vk_render_pass_policy.h", "src/tests/video_core/renderer_policies.cpp"),
    ("Vulkan", "PassSuspendPolicy", "src/video_core/renderer_vulkan/vk_render_pass_policy.h", "src/tests/video_core/renderer_policies.cpp"),
    ("Vulkan", "InPlaceData", "src/video_core/renderer_vulkan/vk_in_place_policy.h", "src/tests/video_core/renderer_policies.cpp"),
    ("Vulkan", "StandIn", "src/video_core/renderer_vulkan/vk_rasterizer_stand_in.cpp", ""),
]


def count_thresholds(path: pathlib.Path) -> tuple[int, int]:
    if not path.is_file():
        return 0, 0
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    total = 0
    commented = 0
    for idx, line in enumerate(lines):
        if not CONST_RE.match(line):
            continue
        total += 1
        j = idx - 1
        while j >= 0 and lines[j].strip().startswith("//"):
            j -= 1
        if j < idx - 1:
            commented += 1
    return total, commented


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent

    # Auto-discover any *policy*.h or *_rule.h not in HEURISTICS so the registry never goes stale.
    registered_files = {f for _, _, f, _ in HEURISTICS}
    unregistered = []
    for p in sorted((root / "src").rglob("*.h")):
        rel = p.relative_to(root).as_posix()
        if ("policy" in p.name or p.name.endswith("_rule.h")) and rel not in registered_files:
            unregistered.append(rel)

    print("| Domain | Heuristic | File | Thresholds | Unit Test |")
    print("|---|---|---|---:|---|")
    tested = 0
    for domain, name, rel_file, rel_test in HEURISTICS:
        total, commented = count_thresholds(root / rel_file)
        th_str = f"{commented}/{total}" if total else "-"
        test_ok = bool(rel_test) and (root / rel_test).is_file()
        if test_ok:
            tested += 1
        test_str = pathlib.Path(rel_test).name if test_ok else "(none)"
        print(f"| {domain} | `{name}` | `{rel_file}` | {th_str} | {test_str} |")

    print(f"\nTotal heuristics: {len(HEURISTICS)} ({tested} with headless Catch2 unit tests)")
    if unregistered:
        print("WARNING: Unregistered policy/rule headers found:", ", ".join(unregistered))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
