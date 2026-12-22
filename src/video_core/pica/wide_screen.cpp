// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// The top screen at 16:9: finding the projection a game draws its scene with and the scale
// that widens it (WideScreenPolicy).

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>
#include "common/file_util.h"
#include "common/logging/log.h"
#include "video_core/pica/pica_core.h"
#include "video_core/pica/wide_screen_policy.h"
#include "video_core/rasterizer_interface.h"

namespace Pica {

s8 WideScreenPolicy::FindProjectionAxis(const Uniforms& uniforms,
                                        const std::array<f32, 4>& ratios) {
    for (std::size_t base = 0; base + 3 < uniforms.f.size(); base++) {
        const auto& last = uniforms.f[base + 3];
        if (last.x.ToFloat32() != 0.f || last.y.ToFloat32() != 0.f ||
            std::abs(std::abs(last.z.ToFloat32()) - 1.f) > Thresholds::PROJECTION_Z_TOLERANCE ||
            last.w.ToFloat32() != 0.f) {
            continue;
        }
        const f32 first_x = uniforms.f[base].x.ToFloat32();
        const f32 first_y = uniforms.f[base].y.ToFloat32();
        const f32 second_x = uniforms.f[base + 1].x.ToFloat32();
        const f32 second_y = uniforms.f[base + 1].y.ToFloat32();
        const bool turned = first_x == 0.f && first_y != 0.f && second_x != 0.f && second_y == 0.f;
        const bool upright = first_x != 0.f && first_y == 0.f && second_x == 0.f && second_y != 0.f;
        if (!turned && !upright) {
            continue;
        }
        const f32 one = std::abs(turned ? first_y : first_x);
        const f32 other = std::abs(turned ? second_x : second_y);
        const f32 ratio = std::max(one, other) / std::min(one, other);
        const bool known = std::ranges::any_of(ratios, [ratio](f32 wanted) {
            return wanted > 0.f && std::abs(ratio - wanted) <= Thresholds::RATIO_TOLERANCE * wanted;
        });
        if (!known) {
            continue;
        }
        return one < other ? s8{0} : s8{1};
    }
    return -1;
}

#ifdef CITRA_ENABLE_TRACE_MARKERS
void WideScreenPolicy::NoteDecision(f32 current_factor, const WideScales& out) {
    stats.counts[1] += axis >= 0;
    stats.counts[2] += out.flat != 1.f;
    if (++stats.counts[0] == Thresholds::STATS_LOG_EVERY) {
        LOG_INFO(HW_GPU,
                 "Top screen of another shape (factor {:.4f}): of the last {} draws {} carried "
                 "the game's projection and have their vertices with perspective squeezed, {} "
                 "onto the whole top screen have those without squeezed about the middle, {} "
                 "small ones are left to fill the screen from side to side, {} flat ones take a "
                 "picture the GPU made and are left as they are; besides those, {} onto the "
                 "bottom screen are left as they are",
                 current_factor, stats.counts[0], stats.counts[1], stats.counts[2], stats.counts[3],
                 stats.counts[5], stats.counts[4]);
        stats.counts = {};
    }
}
#endif

void WideScreenPolicy::ParseConfig(std::string_view text) {
    std::size_t at = 0;
    while (at < text.size()) {
        std::size_t end = text.find('\n', at);
        if (end == std::string_view::npos) {
            end = text.size();
        }
        std::string_view line = text.substr(at, end - at);
        at = end + 1;
        if (const std::size_t comment = line.find('#'); comment != std::string_view::npos) {
            line = line.substr(0, comment);
        }
        std::string compact;
        for (const char c : line) {
            if (c != ' ' && c != '\t' && c != '\r') {
                compact += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
        }
        if (compact == "widen=off") {
            enabled = false;
        } else if (compact == "hud=stretch") {
            keeps_flat_shape = false;
        } else if (compact.starts_with("ratio=")) {
            const f32 ratio = std::strtof(compact.c_str() + 6, nullptr);
            for (f32& entry : ratios) {
                if (ratio >= 1.f && entry == 0.f) {
                    entry = ratio;
                    break;
                }
            }
        }
    }
}

void WideScreenPolicy::LoadPatch(u64 program_id) {
    enabled = true;
    keeps_flat_shape = true;
    epoch_seen = 0;
    ratios = {5.f / 3.f, 0.f, 0.f, 0.f};
    // Games whose projection is not in the console's plain 5:3.
    struct KnownGame {
        u64 program_id;
        f32 ratio;
    };
    static constexpr std::array<KnownGame, 1> KNOWN_GAMES{{
        // Luigi's Mansion: Dark Moon (USA) draws its scene in two halves, one above the
        // other, each at twice the height.
        {0x0004000000055F00ull, 10.f / 3.f},
    }};
    for (const KnownGame& game : KNOWN_GAMES) {
        if (game.program_id == program_id) {
            ratios[1] = game.ratio;
        }
    }
    const std::string path =
        fmt::format("{}mods/{:016X}/widescreen.txt",
                    FileUtil::GetUserPath(FileUtil::UserPath::LoadDir), program_id);
    std::string text;
    if (FileUtil::ReadFileToString(true, path, text) == 0) {
        return;
    }
    ParseConfig(text);
    LOG_INFO(HW_GPU, "{}: the scene is {}, what is drawn flat {}", path,
             enabled ? "drawn for the shape the top screen is shown at" : "left as it is",
             enabled && keeps_flat_shape ? "keeps its proportions" : "is stretched");
}

WideScales PicaCore::DecideWideScales(bool is_indexed) {
    return wide_screen.Decide(
        regs.internal, vs_setup,
        [this]() {
            const auto textures = regs.internal.texturing.GetTextures();
            return std::ranges::any_of(textures, [this](const auto& texture) {
                using Format = TexturingRegs::TextureFormat;
                if (!texture.enabled || texture.format >= Format::ETC1) {
                    return false;
                }
                const u32 size = texture.config.width * texture.config.height *
                                 TexturingRegs::NibblesPerPixel(texture.format) / 2;
                return size != 0 &&
                       this->rasterizer->HoldsNewer(texture.config.GetPhysicalAddress(), size);
            });
        },
        [this, is_indexed](DrawBox& box) { return SmallDrawBox(is_indexed, box, false); },
        [this, is_indexed]() { return IsMultiQuadFullScreenFlat(is_indexed); });
}

} // namespace Pica
