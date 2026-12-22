# Agent Guidelines

## Heuristic & Policy Standard

Every new or modified runtime heuristic (renderer, rasterizer cache, PICA, Vulkan, timing/memory) **must** follow the Phase 2 policy-isolation standard established in `src/video_core/heuristics/` and `src/core/heuristics/`:

1. **Isolated pure-C++ policy class:**
   - Place renderer/cache heuristics in `src/video_core/heuristics/<name>_policy.h` (or `src/core/heuristics/`, `src/video_core/pica/<name>_policy.h`, `src/video_core/renderer_vulkan/vk_<name>_policy.h` when scoped to that subsystem) and add the header to its `CMakeLists.txt`.
   - Keep policy headers pure C++ with **no** Vulkan, OpenGL, `RasterizerCache`, or `PicaCore` dependencies so they compile and run headlessly in unit tests.
   - Keep callers (`PicaCore`, `RasterizerCache`, `RasterizerVulkan`, etc.) thin: extract inputs, delegate decisions to the policy, and act on its returned decision struct.

2. **Named `Thresholds` with provenance comments:**
   - Put all tuning constants inside a nested `struct Thresholds` as `static constexpr` `UPPER_SNAKE_CASE` members, each with a `///` provenance comment explaining why that bound exists.
   - Add the new policy file to `DEFAULT_PATHS` in `tools/threshold_census.py` and verify `python tools/threshold_census.py --missing-only` reports **0 without**.

3. **Bounded state & clean `Reset()` lifecycle:**
   - Bound all tables with an explicit cap and eviction rule (e.g. LRU) and expire address-keyed entries when VRAM can be reused across scenes.
   - Provide `Reset()` and wire it into reset / save-state-load paths (`RasterizerCache::ClearAll(!flush)`, `PicaCore::ResetHeuristics()`, etc.).
   - Prefer general structural signals over title-ID checks; include explicit opt-out guards (e.g. depth usage, screen-sized buffers, MSAA) where applicable.

4. **Headless unit tests:**
   - Add Catch2 unit tests in `src/tests/video_core/renderer_policies.cpp` (or `pica_policies.cpp` / `src/tests/core/`) covering positive detection, rejection guards, opt-out/expiry, capacity/LRU eviction, and `Reset()`.
   - Run the `[video_core]` (or relevant) test suite and confirm all assertions pass before finishing.

5. **Diagnostic switches:**
   - Do not add permanent legacy fallback switches; keep `python tools/switch_census.py` clean (`asked for nowhere: 0`).
