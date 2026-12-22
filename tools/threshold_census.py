#!/usr/bin/env python3
"""C4 threshold census: lists named heuristic thresholds and their provenance comments."""

import argparse
import pathlib
import re
import sys

DEFAULT_PATHS = [
    "src/core/heuristics/auto_frame_delay_policy.h",
    "src/core/heuristics/clock_governor_policy.h",
    "src/core/heuristics/run_ahead_policy.h",
    "src/core/memory/guard_policy.h",
    "src/core/memory/gpu_guard.h",
    "src/core/memory/late_writes.h",
    "src/video_core/work_rules.h",
    "src/video_core/work_rules/repeated_eye_rule.h",
    "src/video_core/work_rules/repeated_run_rule.h",
    "src/video_core/work_rules/twin_pass_rule.h",
    "src/video_core/heuristics/blur_target_policy.h",
    "src/video_core/heuristics/downscaled_target_policy.h",
    "src/video_core/heuristics/front_buffer_pacing_policy.h",
    "src/video_core/heuristics/late_readback_policy.h",
    "src/video_core/heuristics/low_latency_pacing_policy.h",
    "src/video_core/heuristics/pacing_policy.h",
    "src/video_core/heuristics/resolution_policy.h",
    "src/video_core/heuristics/run_ahead_gpu_skip_policy.h",
    "src/video_core/heuristics/scale_policy.h",
    "src/video_core/heuristics/subpixel_cull_policy.h",
    "src/video_core/liveness/column_use.h",
    "src/video_core/liveness/frame_graph.h",
    "src/video_core/liveness/memory_ranges.h",
    "src/video_core/liveness/trust_policy.h",
    "src/video_core/frame_liveness.h",
    "src/video_core/frame_liveness.cpp",
    "src/video_core/pica/pica_core_internal.h",
    "src/video_core/pica/list_repeat_policy.h",
    "src/video_core/pica/list_repeat.cpp",
    "src/video_core/pica/texture_usage_policy.h",
    "src/video_core/pica/viewport_cover_policy.h",
    "src/video_core/pica/wide_screen_policy.h",
    "src/video_core/pica/program_analysis.h",
    "src/video_core/pica/list_handover.h",
    "src/video_core/renderer_vulkan/vk_depth_first_policy.h",
    "src/video_core/renderer_vulkan/vk_draw_reuse_policy.h",
    "src/video_core/renderer_vulkan/vk_memory_budget_policy.h",
    "src/video_core/renderer_vulkan/vk_render_pass_policy.h",
    "src/video_core/renderer_vulkan/vk_rasterizer_stand_in.cpp",
    "src/video_core/gpu.cpp",
]

CONST_RE = re.compile(
    r"^\s*(?:static\s+|inline\s+)*constexpr\s+([A-Za-z0-9_:<>]+)\s+([A-Z][A-Z0-9_]+)\s*=\s*([^;]+);"
)


def collect_files(root: pathlib.Path, paths: list[str]) -> list[pathlib.Path]:
    result: list[pathlib.Path] = []
    for rel in paths:
        p = root / rel
        if p.is_file():
            result.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.suffix in (".h", ".cpp"):
                    result.append(child)
    return result


def scan_file(root: pathlib.Path, path: pathlib.Path) -> list[tuple[str, int, str, str, str]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    entries: list[tuple[str, int, str, str, str]] = []
    rel = path.relative_to(root).as_posix()
    for idx, line in enumerate(lines):
        m = CONST_RE.match(line)
        if not m:
            continue
        name = m.group(2)
        value = m.group(3).strip()
        comment = ""
        j = idx - 1
        while j >= 0 and lines[j].strip().startswith("//"):
            comment = lines[j].strip().lstrip("/").strip() + (" " + comment if comment else "")
            j -= 1
        entries.append((rel, idx + 1, name, value, comment.strip()))
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--missing-only", action="store_true", help="Only show thresholds without comments")
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    files = collect_files(root, DEFAULT_PATHS)
    total = 0
    commented = 0
    for f in files:
        for rel, lineno, name, value, comment in scan_file(root, f):
            total += 1
            if comment:
                commented += 1
            if args.missing_only and comment:
                continue
            note = comment[:90] + ("..." if len(comment) > 90 else "")
            print(f"{rel}:{lineno:4d}  {name:<28s} = {value:<18s}  {note}")

    print(f"\nTotal named thresholds: {total} ({commented} with provenance comment, {total - commented} without)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
