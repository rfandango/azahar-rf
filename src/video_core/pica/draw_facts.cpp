// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// What the rules that leave work out get to ask about a draw, and the tests of a draw's
// geometry behind the answers: whether its triangles cover the viewport, what its few vertices
// come out as, which rows and texels it reads. Part of PicaCore (pica_core.h).

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <nihstro/shader_bytecode.h>
#include "common/arch.h"
#include "common/archives.h"
#include "common/checked.h"
#include "common/diagnostics.h"
#include "common/file_util.h"
#include "common/hash.h"
#include "common/hitch_tracker.h"
#include "common/math_util.h"
#include "common/microprofile.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/trace_markers.h"
#include "core/core.h"
#include "core/memory.h"
#include "video_core/debug_utils/debug_utils.h"
#include "video_core/frame_state_dump.h"
#include "video_core/pica/output_vertex.h"
#include "video_core/pica/pica_core.h"
#include "video_core/pica/pica_core_internal.h"
#include "video_core/pica/texture_usage_policy.h"
#include "video_core/pica/used_of_light.h"
#include "video_core/pica/vertex_loader.h"
#include "video_core/pica/viewport_cover_policy.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/shader/debug_data.h"
#include "video_core/shader/shader.h"
#include "video_core/shader/shader_interpreter.h"
#include "video_core/work_rules.h"

namespace Pica {

using namespace DebugUtils;

u64 PicaCore::TwinState(bool clears, bool light_vectors) {
    const auto& array = regs.internal.reg_array;
    u64 state = clears ? 1 : light_vectors ? 2 : 3;
    ForTwinRegisters(
        clears,
        [&](u32 from, u32 to) {
            state = Common::HashCombine(
                state, Common::ComputeHash64(&array[from], (to - from) * sizeof(u32)));
        },
        light_vectors);
    if (regs.internal.texturing.fog_mode != TexturingRegs::FogMode::None) {
        state = Common::HashCombine(state, Common::ComputeHash64(fog.lut.data(), sizeof(fog.lut)));
    }
    if (clears) {
        return state;
    }
    state = Common::HashCombine(
        state, program_analysis.RunnableHash(vs_setup, regs.internal.vs.main_offset));
    if (regs.internal.pipeline.use_gs != PipelineRegs::UseGS::No) {
        state = Common::HashCombine(
            state, program_analysis.RunnableHash(gs_setup, regs.internal.gs.main_offset));
    }
    return state;
}

std::optional<u64> PicaCore::SmallDrawOutputs(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 =
        memory.GpuRead(base_address + index_info.offset, count * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return std::nullopt;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    u64 hash = 0;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        // What the rasterizer is given of it, as the output map takes it
        const OutputVertex shaded{regs.internal.rasterizer, output};
        hash = Common::HashCombine(hash, Common::ComputeHash64(&shaded, sizeof(shaded)));
    }
    return hash;
}

bool PicaCore::SmallDrawTextureSpan(bool is_indexed, u32 which, Common::Vec2<f32>& low,
                                    Common::Vec2<f32>& high) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() ||
        count == 0 || count > 6 || which > 2) {
        return false;
    }
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    low = {std::numeric_limits<f32>::max(), std::numeric_limits<f32>::max()};
    high = {std::numeric_limits<f32>::lowest(), std::numeric_limits<f32>::lowest()};
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{regs.internal.rasterizer, output};
        const auto& tc = which == 0 ? shaded.tc0 : which == 1 ? shaded.tc1 : shaded.tc2;
        const f32 u = tc.x.ToFloat32();
        const f32 v = tc.y.ToFloat32();
        if (!std::isfinite(u) || !std::isfinite(v)) {
            return false;
        }
        low = {std::min(low.x, u), std::min(low.y, v)};
        high = {std::max(high.x, u), std::max(high.y, v)};
    }
    return true;
}

ShaderEngine& PicaCore::EngineForFewVertices() {
    if (shader_engine->SetupBatchIfReady(vs_setup, regs.internal.vs.main_offset)) {
        return *shader_engine;
    }
    few_vertices_engine->SetupBatch(vs_setup, regs.internal.vs.main_offset);
    return *few_vertices_engine;
}

float PicaCore::SmallDrawViewportShare(bool is_indexed) {
    DrawBox box;
    if (!SmallDrawBox(is_indexed, box)) {
        return 1.f;
    }
    if (!(box.right > box.left && box.top > box.bottom)) {
        return 0.f;
    }
    return (box.right - box.left) * (box.top - box.bottom) / 4.f;
}

bool PicaCore::SmallDrawBox(bool is_indexed, DrawBox& box, bool apply_wide) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() ||
        count == 0 || count > 6) {
        return false;
    }

    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();

    // The box around the vertices, cut to the viewport, which goes from -1 to 1 both ways
    f32 left = 1.f;
    f32 right = -1.f;
    f32 bottom = 1.f;
    f32 top = -1.f;
    f32 max_abs_ndc = 0.f;
    f32 min_w = std::numeric_limits<f32>::max();
    f32 max_w = 0.f;
    f32 min_z = std::numeric_limits<f32>::max();
    f32 max_z = std::numeric_limits<f32>::lowest();
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        OutputVertex shaded{regs.internal.rasterizer, output};
        if (apply_wide) {
            WidenShaded(wide_screen.GetScales(), shaded);
        }

        // A triangle with a vertex behind the eye can reach anywhere
        const f32 w = shaded.pos.w.ToFloat32();
        const f32 x = shaded.pos.x.ToFloat32() / w;
        const f32 y = shaded.pos.y.ToFloat32() / w;
        const f32 z = shaded.pos.z.ToFloat32() / w;
        if (!(w > 0.f) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            return false;
        }
        left = std::min(left, std::clamp(x, -1.f, 1.f));
        right = std::max(right, std::clamp(x, -1.f, 1.f));
        bottom = std::min(bottom, std::clamp(y, -1.f, 1.f));
        top = std::max(top, std::clamp(y, -1.f, 1.f));
        max_abs_ndc = std::max({max_abs_ndc, std::abs(x), std::abs(y)});
        min_w = std::min(min_w, w);
        max_w = std::max(max_w, w);
        min_z = std::min(min_z, z);
        max_z = std::max(max_z, z);
    }
    box = DrawBox{left, right, bottom, top, max_abs_ndc, min_w, max_w, min_z, max_z};
    return true;
}

bool PicaCore::IsMultiQuadFullScreenFlat(bool is_indexed) {
    if (!primitive_assembler.IsEmpty() ||
        !WideScreenPolicy::MayBeMultiQuadFullScreenFlat(regs.internal)) {
        return false;
    }
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, count * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    WideScreenPolicy::MultiQuadFlatClassifier classifier;

    for (u32 quad_start = 0; quad_start < count; quad_start += 6u) {
        classifier.BeginQuad();
        for (u32 i = 0; i < 6u; ++i) {
            const u32 index = quad_start + i;
            const u32 vertex = is_indexed
                                   ? (index_u16 ? index_address_16[index] : index_address_8[index])
                                   : (index + pipeline.vertex_offset);
            AttributeBuffer input;
            loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
            shader_unit.LoadInput(regs.internal.vs, input);
            engine.Run(vs_setup, shader_unit);
            AttributeBuffer output;
            shader_unit.WriteOutput(regs.internal.vs, output);
            const OutputVertex shaded{regs.internal.rasterizer, output};
            classifier.AddVertex(shaded.pos.x.ToFloat32(), shaded.pos.y.ToFloat32(),
                                 shaded.pos.z.ToFloat32(), shaded.pos.w.ToFloat32());
        }
        if (!classifier.FinishQuad()) {
            return false;
        }
    }
    return classifier.CoversViewport();
}

bool PicaCore::CoversViewport(bool is_indexed, bool* exactly) {
    using Topology = PipelineRegs::TriangleTopology;
    const auto& pipeline = regs.internal.pipeline;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty()) {
        return false;
    }
    const Topology topology = pipeline.triangle_topology;
    const u32 count = pipeline.num_vertices;
    const bool is_list = topology == Topology::List || topology == Topology::Shader;
    if (count != (is_list ? 6u : 4u)) {
        return MeshCoversViewport(is_indexed, exactly);
    }

    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();

    // A full-screen pass is often drawn a fraction of a pixel off the viewport. It replaces
    // what the target holds as long as its triangles cover the centre of every pixel, which
    // they do with each vertex less than half a pixel inside of its corner. A pixel is one
    // of the console's here: that is where the game means the triangles to end.
    const f32 width = f24::FromRaw(regs.internal.rasterizer.viewport_size_x).ToFloat32() * 2.f;
    const f32 height = f24::FromRaw(regs.internal.rasterizer.viewport_size_y).ToFloat32() * 2.f;
    if (!(width >= 1.f && height >= 1.f)) {
        return false;
    }
    constexpr f32 MAX_INSIDE = 0.45f;
    constexpr f32 MAX_OUTSIDE = 1.f;
    constexpr f32 DEPTH_TOLERANCE = 1e-4f;
    // How far inside still counts as at the corner itself
    constexpr f32 MAX_INSIDE_EXACTLY = 0.01f;
    bool at_corners = true;

    // Where each vertex ends up, in pixels from the corner it is at (positive to the outside),
    // and that corner: bit 0 for the right, bit 1 for the top
    std::array<Common::Vec2<f32>, 6> offsets{};
    std::array<Common::Vec2<f32>, 6> positions{};
    std::array<u32, 6> corners{};
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        OutputVertex shaded{regs.internal.rasterizer, output};
        WidenShaded(wide_screen.GetScales(), shaded);

        // What follows is the quick way, for two triangles with their corners at those of
        // the viewport, which is how nearly every full-screen pass is drawn. Two triangles
        // that are not that may cover the viewport all the same (New Super Mario Bros. 2
        // clears with a quad many times its size): the way for any small mesh finds out,
        // which cuts triangles at the depth range and at the viewport as the GPU does.
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return MeshCoversViewport(is_indexed, exactly);
        }
        // A vertex in front of or behind the depth range has its triangle cut
        const f32 z = shaded.pos.z.ToFloat32() / w;
        if (!(z <= DEPTH_TOLERANCE && z >= -1.f - DEPTH_TOLERANCE)) {
            return MeshCoversViewport(is_indexed, exactly);
        }
        const f32 x = shaded.pos.x.ToFloat32() / w;
        const f32 y = shaded.pos.y.ToFloat32() / w;
        const Common::Vec2<f32> offset{(std::abs(x) - 1.f) * width / 2.f,
                                       (std::abs(y) - 1.f) * height / 2.f};
        if (!(offset.x >= -MAX_INSIDE && offset.y >= -MAX_INSIDE)) {
            // Inside the viewport: with a corner of theirs in it two triangles leave a part of
            // it uncovered (but for one of them covering it alone, which no game was seen to
            // draw). This is where every sprite ends, without more being asked of it.
            CITRA_FRAME_DUMP("  draw: vertex {} at {},{} is {},{} pixels off a corner of the "
                             "viewport",
                             index, x, y, offset.x, offset.y);
            return false;
        }
        if (!(offset.x <= MAX_OUTSIDE && offset.y <= MAX_OUTSIDE)) {
            CITRA_FRAME_DUMP("  draw: vertex {} at {},{} is {},{} pixels outside of the "
                             "viewport: looked at as a mesh",
                             index, x, y, offset.x, offset.y);
            return MeshCoversViewport(is_indexed, exactly);
        }
        offsets[index] = offset;
        positions[index] = {x, y};
        corners[index] = (x > 0.f ? 1u : 0u) | (y > 0.f ? 2u : 0u);
        at_corners =
            at_corners && offset.x >= -MAX_INSIDE_EXACTLY && offset.y >= -MAX_INSIDE_EXACTLY;
    }

    const std::array<u32, 3> first{0, 1, 2};
    const std::array<u32, 3> second = is_list                       ? std::array<u32, 3>{3, 4, 5}
                                      : topology == Topology::Strip ? std::array<u32, 3>{1, 2, 3}
                                                                    : std::array<u32, 3>{0, 2, 3};
    // The corner a triangle lacks, if its vertices are at three different ones
    const auto lacking = [&corners](const std::array<u32, 3>& triangle) -> s32 {
        const u32 present = (1u << corners[triangle[0]]) | (1u << corners[triangle[1]]) |
                            (1u << corners[triangle[2]]);
        return std::popcount(present) == 3 ? std::countr_zero(~present & 0xFu) : -1;
    };
    // Two halves of the viewport along a diagonal lack corners opposite each other
    const s32 first_lacks = lacking(first);
    const s32 second_lacks = lacking(second);
    if (first_lacks < 0 || second_lacks < 0 || (first_lacks ^ second_lacks) != 3) {
        return MeshCoversViewport(is_indexed, exactly);
    }
    // No gap along that diagonal: the two triangles end in the same places
    for (const u32 a : first) {
        for (const u32 b : second) {
            if (corners[a] == corners[b] && offsets[a] != offsets[b]) {
                return MeshCoversViewport(is_indexed, exactly);
            }
        }
    }
    // A triangle that faces away from what is kept is not drawn at all. Which way it faces is
    // what the software rasterizer goes by: the sign of its area on the screen, with the
    // vertices in the order the triangle is put together in (a strip takes those of every
    // other triangle the other way round).
    using CullMode = RasterizerRegs::CullMode;
    const CullMode cull_mode = regs.internal.rasterizer.cull_mode;
    if (cull_mode == CullMode::KeepClockWise || cull_mode == CullMode::KeepCounterClockWise) {
        const std::array<u32, 3> second_as_drawn =
            topology == Topology::Strip ? std::array<u32, 3>{2, 1, 3} : second;
        const auto area = [&positions](const std::array<u32, 3>& triangle) {
            const auto ab = positions[triangle[1]] - positions[triangle[0]];
            const auto ac = positions[triangle[2]] - positions[triangle[0]];
            return ab.x * ac.y - ab.y * ac.x;
        };
        const f32 kept = cull_mode == CullMode::KeepCounterClockWise ? 1.f : -1.f;
        if (!(area(first) * kept > 0.f && area(second_as_drawn) * kept > 0.f)) {
            CITRA_FRAME_DUMP("  draw: covers the viewport but faces away, cull mode {}",
                             static_cast<u32>(cull_mode));
            return false;
        }
    }
    if (exactly != nullptr) {
        *exactly = at_corners;
    }
    return true;
}

namespace {

using Point = Common::Vec2<f32>;
/// A convex polygon
using Polygon = boost::container::small_vector<Point, 10>;

f32 Cross(const Point& a, const Point& b, const Point& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

/// The part of the polygon to the left of the line from a to b, or to its right
Polygon SideOf(const Polygon& polygon, const Point& a, const Point& b, bool left) {
    Polygon part;
    const auto side = [&](const Point& point) {
        const f32 cross = Cross(a, b, point);
        return left ? cross : -cross;
    };
    for (std::size_t i = 0; i < polygon.size(); i++) {
        const Point& from = polygon[i];
        const Point& to = polygon[(i + 1) % polygon.size()];
        const f32 from_side = side(from);
        const f32 to_side = side(to);
        if (from_side >= 0.f) {
            part.push_back(from);
        }
        if ((from_side > 0.f && to_side < 0.f) || (from_side < 0.f && to_side > 0.f)) {
            const f32 along = from_side / (from_side - to_side);
            part.push_back(
                Point{from.x + (to.x - from.x) * along, from.y + (to.y - from.y) * along});
        }
    }
    return part;
}

f32 AreaOf(const Polygon& polygon) {
    f32 twice = 0.f;
    for (std::size_t i = 0; i < polygon.size(); i++) {
        const Point& from = polygon[i];
        const Point& to = polygon[(i + 1) % polygon.size()];
        twice += from.x * to.y - to.x * from.y;
    }
    return std::abs(twice) / 2.f;
}

/// Pieces smaller than this, in pixels of the console, are what rounding leaves along the
/// edges two triangles share
constexpr f32 SLIVER = 1e-3f;

f32 SignedAreaOf(const Polygon& polygon) {
    f32 twice = 0.f;
    for (std::size_t i = 0; i < polygon.size(); i++) {
        const Point& from = polygon[i];
        const Point& to = polygon[(i + 1) % polygon.size()];
        twice += from.x * to.y - to.x * from.y;
    }
    return twice / 2.f;
}

/// Takes the convex shape away from the pieces
void TakeAway(std::vector<Polygon>& pieces, Polygon shape) {
    // Counter-clockwise, so that its inside is to the left of each of its edges
    if (SignedAreaOf(shape) < 0.f) {
        std::reverse(shape.begin(), shape.end());
    }
    std::vector<Polygon> left_over;
    for (Polygon& piece : pieces) {
        Polygon inside = std::move(piece);
        for (std::size_t i = 0; i < shape.size() && inside.size() >= 3; i++) {
            const Point& from = shape[i];
            const Point& to = shape[(i + 1) % shape.size()];
            // (Cutting leaves corners that fall together: no edge between those)
            if (std::abs(to.x - from.x) + std::abs(to.y - from.y) < 1e-6f) {
                continue;
            }
            Polygon outside = SideOf(inside, from, to, false);
            if (outside.size() >= 3 && AreaOf(outside) > SLIVER) {
                left_over.push_back(std::move(outside));
            }
            inside = SideOf(inside, from, to, true);
        }
    }
    pieces = std::move(left_over);
}

/// A vertex as the vertex shader puts it out, and a convex polygon of such
using ClipPoint = Common::Vec4<f32>;
using ClipPolygon = boost::container::small_vector<ClipPoint, 8>;

/// The part of the polygon where the value is not negative
template <typename Value>
ClipPolygon KeepWhere(const ClipPolygon& polygon, Value&& value) {
    ClipPolygon part;
    for (std::size_t i = 0; i < polygon.size(); i++) {
        const ClipPoint& from = polygon[i];
        const ClipPoint& to = polygon[(i + 1) % polygon.size()];
        const f32 from_value = value(from);
        const f32 to_value = value(to);
        if (from_value >= 0.f) {
            part.push_back(from);
        }
        if ((from_value > 0.f && to_value < 0.f) || (from_value < 0.f && to_value > 0.f)) {
            const f32 along = from_value / (from_value - to_value);
            part.push_back(
                ClipPoint{from.x + (to.x - from.x) * along, from.y + (to.y - from.y) * along,
                          from.z + (to.z - from.z) * along, from.w + (to.w - from.w) * along});
        }
    }
    return part;
}

} // Anonymous namespace

template <typename Sink>
bool PicaCore::ForDrawnTriangles(bool is_indexed, u32 most_vertices, f32& width, f32& height,
                                 Sink&& sink) {
    using Topology = PipelineRegs::TriangleTopology;
    const auto& pipeline = regs.internal.pipeline;
    const Topology topology = pipeline.triangle_topology;
    const u32 count = pipeline.num_vertices;
    const bool is_list = topology == Topology::List || topology == Topology::Shader;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > most_vertices || (is_list && count % 3 != 0)) {
        return false;
    }

    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    // A mesh is shaded with the vertex shader made into host code, which is made for it here
    // once if the host has not been shading on the CPU with it: hundreds of vertices with
    // every frame are too many for the interpreter that a few vertices are given to
    const bool mesh = count > MAX_COVER_VERTICES;
    if (mesh) {
        shader_engine->SetupBatch(vs_setup, regs.internal.vs.main_offset);
    }
    ShaderEngine& engine = mesh ? *shader_engine : EngineForFewVertices();

    // In pixels of the console, from the corner of the viewport
    width = f24::FromRaw(regs.internal.rasterizer.viewport_size_x).ToFloat32() * 2.f;
    height = f24::FromRaw(regs.internal.rasterizer.viewport_size_y).ToFloat32() * 2.f;
    if (!(width >= 1.f && height >= 1.f)) {
        return false;
    }
    constexpr f32 DEPTH_TOLERANCE = 1e-4f;

    boost::container::small_vector<ClipPoint, MAX_COVER_VERTICES> at(count);
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        OutputVertex shaded{regs.internal.rasterizer, output};
        WidenShaded(wide_screen.GetScales(), shaded);
        at[index] = ClipPoint{shaded.pos.x.ToFloat32(), shaded.pos.y.ToFloat32(),
                              shaded.pos.z.ToFloat32(), shaded.pos.w.ToFloat32()};
        if (!std::isfinite(at[index].x) || !std::isfinite(at[index].y) ||
            !std::isfinite(at[index].z) || !std::isfinite(at[index].w)) {
            return false;
        }
    }

    using CullMode = RasterizerRegs::CullMode;
    const CullMode cull_mode = regs.internal.rasterizer.cull_mode;
    const bool culls =
        cull_mode == CullMode::KeepClockWise || cull_mode == CullMode::KeepCounterClockWise;
    const f32 kept = cull_mode == CullMode::KeepCounterClockWise ? 1.f : -1.f;
    const u32 triangles = is_list ? count / 3 : count - 2;
    for (u32 triangle = 0; triangle < triangles; triangle++) {
        std::array<u32, 3> corner;
        if (is_list) {
            corner = {triangle * 3, triangle * 3 + 1, triangle * 3 + 2};
        } else if (topology == Topology::Strip) {
            // A strip takes the vertices of every other triangle the other way round
            corner = triangle % 2 == 0 ? std::array<u32, 3>{triangle, triangle + 1, triangle + 2}
                                       : std::array<u32, 3>{triangle + 1, triangle, triangle + 2};
        } else {
            corner = {0, triangle + 1, triangle + 2};
        }
        // A triangle that is wholly beyond one side of the viewport covers nothing of it, and
        // neither does what the cuts below leave of it: no more is done with it. Of a backdrop
        // around the camera most triangles are such. (That this changes no pixel was checked
        // against the path without it on two million triangles: cover_test.cpp, kept with the
        // notes of 2026-11-22.)
        {
            const ClipPoint& a = at[corner[0]];
            const ClipPoint& b = at[corner[1]];
            const ClipPoint& c = at[corner[2]];
            if ((a.x > a.w && b.x > b.w && c.x > c.w) || (a.x < -a.w && b.x < -b.w && c.x < -c.w) ||
                (a.y > a.w && b.y > b.w && c.y > c.w) || (a.y < -a.w && b.y < -b.w && c.y < -c.w)) {
                continue;
            }
        }
        // What is in front of the depth range, behind it or behind the eye is cut off, as the
        // console and the host do (a box around the scene, as a game may clear with, has faces
        // that reach behind the range). As far outside of it as CoversViewport lets a vertex
        // be still counts as inside.
        ClipPolygon drawn{at[corner[0]], at[corner[1]], at[corner[2]]};
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w - 1e-6f; });
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w * DEPTH_TOLERANCE - p.z; });
        drawn = KeepWhere(drawn,
                          [](const ClipPoint& p) { return p.z + p.w * (1.f + DEPTH_TOLERANCE); });
        // And what lies far beside the viewport, a band of a quarter of it left around: a
        // corner close to the plane of the eye lands millions of pixels out, too far to say
        // where its edges pass a pixel (FAR_OUT below), and its triangle was then not counted
        // on, though what it covers of the viewport is plain. A backdrop around the camera has
        // such triangles whenever the camera turns one of them edge on.
        constexpr f32 BAND = 1.5f;
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w * BAND - p.x; });
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w * BAND + p.x; });
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w * BAND - p.y; });
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w * BAND + p.y; });
        if (drawn.size() < 3) {
            continue;
        }
        Polygon shape;
        // (A corner too far out to say where its edges pass to a part of a pixel: such a
        // triangle is not counted on)
        constexpr f32 FAR_OUT = 1e5f;
        for (const ClipPoint& p : drawn) {
            const Point point{(p.x / p.w + 1.f) * width / 2.f, (p.y / p.w + 1.f) * height / 2.f};
            if (!(std::abs(point.x) < FAR_OUT && std::abs(point.y) < FAR_OUT)) {
                shape.clear();
                break;
            }
            shape.push_back(point);
        }
        if (shape.size() < 3) {
            continue;
        }
        // Which way it faces, as in CoversViewport
        const f32 area = SignedAreaOf(shape);
        if (culls && !(area * kept > 0.f)) {
            continue;
        }
        if (!(std::abs(area) > SLIVER)) {
            continue;
        }
        if (!sink(std::move(shape))) {
            break;
        }
    }
    return true;
}

#ifdef CITRA_ENABLE_TRACE_MARKERS
void PicaCore::LogLeftOutDraw(bool is_indexed) {
    VideoCore::RasterizerInterface::LeftOutDraw left;
    if (!rasterizer->TakeLeftOutDraw(left)) {
        return;
    }
    static const bool wanted = [] {
        const auto value = Common::Diagnostics::Property("debug.azahar.left_out");
        return value && !value->empty() && *value != "0";
    }();
    if (!wanted) {
        return;
    }
    // What the draw would have covered: its triangles as far as they face the viewer and lie
    // within the viewport and the depth range. What other draws hide of them counts: a shader
    // that discards or writes depth is run for those pixels too.
    f32 width = 0.f;
    f32 height = 0.f;
    f64 area = 0.0;
    u32 triangles = 0;
    const bool shaded = ForDrawnTriangles(is_indexed, 0x10000, width, height, [&](Polygon&& shape) {
        Polygon inside = SideOf(shape, Point{0.f, 0.f}, Point{width, 0.f}, true);
        inside = SideOf(inside, Point{width, 0.f}, Point{width, height}, true);
        inside = SideOf(inside, Point{width, height}, Point{0.f, height}, true);
        inside = SideOf(inside, Point{0.f, height}, Point{0.f, 0.f}, true);
        if (inside.size() >= 3) {
            area += AreaOf(inside);
            triangles++;
        }
        return true;
    });
    const auto& r = regs.internal;
    if (!shaded) {
        width = f24::FromRaw(r.rasterizer.viewport_size_x).ToFloat32() * 2.f;
        height = f24::FromRaw(r.rasterizer.viewport_size_y).ToFloat32() * 2.f;
    }
    using Stage = TexturingRegs::TevStageConfig;
    u32 stages = 0;
    for (const auto& stage : r.texturing.GetTevStages()) {
        const bool passes_on = stage.color_op == Stage::Operation::Replace &&
                               stage.alpha_op == Stage::Operation::Replace &&
                               stage.color_source1 == Stage::Source::Previous &&
                               stage.alpha_source1 == Stage::Source::Previous &&
                               stage.color_modifier1 == Stage::ColorModifier::SourceColor &&
                               stage.alpha_modifier1 == Stage::AlphaModifier::SourceAlpha &&
                               stage.GetColorMultiplier() == 1 && stage.GetAlphaMultiplier() == 1;
        stages += passes_on ? 0 : 1;
    }
    u32 units = 0;
    const auto textures = r.texturing.GetTextures();
    for (u32 unit = 0; unit < textures.size(); unit++) {
        units |= textures[unit].enabled ? 1u << unit : 0;
    }
    const auto& merger = r.framebuffer.output_merger;
    const bool lit = !r.lighting.disable;
    LOG_INFO(HW_GPU,
             "Left out: frame {} pipeline {:016X} why {} target {:08X} viewport {:.0f}x{:.0f} "
             "vertices {} triangles {} area {:.0f} share {:.2f} known {} | lit {} lights {} "
             "lconfig {} bump {} | stages {} units {} t0type {} proctex {} fog {} atest {} "
             "blend {} dtest {} dwrite {} shadow {} gs {}",
             left.frame, left.pipeline, left.why,
             r.framebuffer.framebuffer.GetColorBufferPhysicalAddress(), width, height,
             static_cast<u32>(r.pipeline.num_vertices), triangles, area,
             width * height > 0.f ? area / (static_cast<f64>(width) * height) * 100.0 : 0.0,
             shaded ? 1 : 0, lit ? 1 : 0,
             lit ? static_cast<u32>(r.lighting.max_light_index.Value()) + 1 : 0,
             lit ? static_cast<u32>(r.lighting.config0.config.Value()) : 0,
             lit ? static_cast<u32>(r.lighting.config0.bump_mode.Value()) : 0, stages, units,
             static_cast<u32>(textures[0].config.type.Value()),
             r.texturing.main_config.texture3_enable.Value() != 0 ? 1 : 0,
             static_cast<u32>(r.texturing.fog_mode.Value()),
             merger.alpha_test.enable != 0 ? static_cast<u32>(merger.alpha_test.func.Value()) + 1
                                           : 0,
             merger.alphablend_enable != 0 ? 1 : 0, merger.depth_test_enable != 0 ? 1 : 0,
             merger.depth_write_enable != 0 ? 1 : 0, r.framebuffer.IsShadowRendering() ? 1 : 0,
             r.pipeline.use_gs == PipelineRegs::UseGS::No ? 0 : 1);
}
#endif

bool PicaCore::MeshCoversViewport(bool is_indexed, bool* exactly) {
    // As in CoversViewport: every pixel is covered whose middle is, so the triangles may end
    // up to nearly half a pixel inside of the viewport
    constexpr f32 MAX_INSIDE = 0.45f;
    constexpr f32 MAX_INSIDE_EXACTLY = 0.01f;
    // What may be left uncovered in all, as rounding leaves it
    constexpr f32 LEFT_BY_ROUNDING = 1e-2f;
    constexpr std::size_t MOST_PIECES = 256;

    // What of the viewport is not covered yet: all of it but a hair at its edges, from which
    // what is drawn of each triangle is taken away
    f32 width = 0.f;
    f32 height = 0.f;
    std::vector<Polygon> pieces;
    bool begun = false;
    bool too_many = false;
    u32 triangles = 0;
    const bool shaded =
        ForDrawnTriangles(is_indexed, MAX_COVER_VERTICES, width, height, [&](Polygon&& shape) {
            if (!begun) {
                begun = true;
                pieces.push_back(
                    Polygon{Point{MAX_INSIDE_EXACTLY, MAX_INSIDE_EXACTLY},
                            Point{width - MAX_INSIDE_EXACTLY, MAX_INSIDE_EXACTLY},
                            Point{width - MAX_INSIDE_EXACTLY, height - MAX_INSIDE_EXACTLY},
                            Point{MAX_INSIDE_EXACTLY, height - MAX_INSIDE_EXACTLY}});
            }
            triangles++;
            TakeAway(pieces, std::move(shape));
            too_many = pieces.size() > MOST_PIECES;
            return !too_many && !pieces.empty();
        });
#ifdef CITRA_ENABLE_TRACE_MARKERS
    // For the log of builds that say more: a backdrop (a mesh drawn with the depth test at
    // always that writes depth) found not to cover its viewport, and by what
    static u32 backdrops_told = 0;
    const auto& merger = regs.internal.framebuffer.output_merger;
    const bool backdrop = merger.depth_test_enable && merger.depth_write_enable &&
                          merger.depth_test_func == FramebufferRegs::CompareFunc::Always &&
                          regs.internal.pipeline.num_vertices >= 8;
#endif
    if (!shaded || !begun || too_many) {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        if (backdrop && backdrops_told < 24) {
            backdrops_told++;
            LOG_INFO(HW_GPU,
                     "Cover test: a backdrop of {} vertices is not taken to cover its viewport: "
                     "shaded {}, a triangle of it drawn {}, too many pieces {} ({} triangles gone "
                     "through, {} pieces left)",
                     static_cast<u32>(regs.internal.pipeline.num_vertices), shaded, begun,
                     too_many, triangles, pieces.size());
        }
#endif
        return false;
    }
    f32 left = 0.f;
    for (const Polygon& piece : pieces) {
        left += AreaOf(piece);
    }
    if (left <= LEFT_BY_ROUNDING) {
        CITRA_FRAME_DUMP("  draw: its {} triangles cover the viewport", triangles);
        if (exactly != nullptr) {
            *exactly = true;
        }
        return true;
    }
    // Not up to the edges: whether at least to the middles of the pixels there
    const Point low{MAX_INSIDE, MAX_INSIDE};
    const Point high{width - MAX_INSIDE, height - MAX_INSIDE};
    left = 0.f;
    for (Polygon& piece : pieces) {
        piece = SideOf(piece, low, Point{high.x, low.y}, true);
        piece = SideOf(piece, Point{high.x, low.y}, high, true);
        piece = SideOf(piece, high, Point{low.x, high.y}, true);
        piece = SideOf(piece, Point{low.x, high.y}, low, true);
        if (piece.size() >= 3) {
            left += AreaOf(piece);
        }
    }
    CITRA_FRAME_DUMP(
        "  draw: its {} triangles leave {:.2f} square pixels of the viewport uncovered", triangles,
        left);
    // What is left may be seams. Each triangle is cut on its own, at the depth range and beside
    // the viewport, and where two that share an edge are cut, the cuts come out a rounding
    // error apart: a gap a hundred-thousandth of a pixel wide and as long as the edge, which
    // adds up to more than rounding is allowed here. A seam is no hole, since no pixel's middle
    // lies in it (the GPU draws the triangles uncut, and their shared edge is one edge). So
    // where little is left, the pixels' middles are asked one by one, as of a large mesh.
    // (Star Fox 64 3D begins each eye's image with a backdrop of 34 vertices that resets colour
    // and depth: after the two of its triangles that span the viewport, 0.01 to 0.02 square
    // pixels were left along the edge they share in some frames and none in others, as the
    // craft turned. In the frames with a seam the image counted as made from the depth the
    // other eye's draws had left, and where those were left out as unseen that was a wrong
    // guess, four in 75 seconds of flight.)
    constexpr f32 SEAMS_AT_MOST = 1.f;
    if (left > LEFT_BY_ROUNDING && left <= SEAMS_AT_MOST &&
        LargeMeshCoversPixels(is_indexed, TwinState(false))) {
        left = 0.f;
    }
    if (left > LEFT_BY_ROUNDING) {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        if (backdrop && backdrops_told < 24) {
            backdrops_told++;
            f32 x0 = width;
            f32 y0 = height;
            f32 x1 = 0.f;
            f32 y1 = 0.f;
            for (const Polygon& piece : pieces) {
                for (const Point& point : piece) {
                    x0 = std::min(x0, point.x);
                    y0 = std::min(y0, point.y);
                    x1 = std::max(x1, point.x);
                    y1 = std::max(y1, point.y);
                }
            }
            LOG_INFO(HW_GPU,
                     "Cover test: a backdrop of {} vertices leaves {:.2f} square pixels of its "
                     "viewport of {}x{} uncovered after {} triangles, within {:.1f},{:.1f} to "
                     "{:.1f},{:.1f}",
                     static_cast<u32>(regs.internal.pipeline.num_vertices), left, width, height,
                     triangles, x0, y0, x1, y1);
        }
#endif
        return false;
    }
    if (exactly != nullptr) {
        *exactly = false;
    }
    return true;
}

bool PicaCore::LargeMeshCoversPixels(bool is_indexed, u64 state, bool* exact_edges) {
    if (exact_edges != nullptr) {
        *exact_edges = false;
    }
    // A mesh that was found not to cover its viewport a few times running is not looked at
    // for a while: looking shades all its vertices, and one that covers nothing would cost
    // that with every frame. (One that does cover is looked at every time: that it did the
    // frame before says nothing of this one.)
    constexpr u32 MISSES_BEFORE_REST = 3;
    constexpr u32 REST = 512;
    CoverCache::CoverMiss* known = nullptr;
    for (CoverCache::CoverMiss& miss : cover_cache.misses) {
        if (miss.state == state) {
            known = &miss;
        }
    }
    if (known != nullptr && known->rest != 0) {
        known->rest--;
        return false;
    }

    // A pixel of the console for a bit, set where the middle of the pixel is within a
    // triangle that is drawn, or a hair outside of it: where two triangles meet, the middle
    // of a pixel on their edge belongs to one of them.
    constexpr f32 HAIR = 1e-3f;
    constexpr u32 MOST_ACROSS = 1024;
    f32 width = 0.f;
    f32 height = 0.f;
    u32 columns = 0;
    u32 rows = 0;
    u32 words = 0;
    bool usable = true;
    u32 triangles = 0;
    ViewportEdgeCoverage edge_coverage;
    const bool shaded = ForDrawnTriangles(
        is_indexed, MAX_COVER_VERTICES_LARGE, width, height, [&](Polygon&& shape) {
            if (rows == 0) {
                columns = static_cast<u32>(std::lround(width));
                rows = static_cast<u32>(std::lround(height));
                if (columns == 0 || rows == 0 || columns > MOST_ACROSS || rows > MOST_ACROSS ||
                    std::abs(width - static_cast<f32>(columns)) > HAIR ||
                    std::abs(height - static_cast<f32>(rows)) > HAIR) {
                    usable = false;
                    return false;
                }
                words = (columns + 63) / 64;
                cover_cache.bits.assign(std::size_t{rows} * words, 0);
            }
            triangles++;
            if (exact_edges != nullptr) {
                edge_coverage.AddPolygon(shape.data(), shape.size(), width, height);
            }
            // Its edges, each from its lower end to its upper one, with how far it goes
            // sideways for each row it goes up: a row asks every edge where it is at the
            // row's height, which is then a multiplication and no division
            struct Edge {
                f32 low;
                f32 high;
                f32 x_low;
                f32 x_high;
                f32 slope;
            };
            std::array<Edge, 12> edges;
            if (shape.size() > edges.size()) {
                // (Not counted on)
                return true;
            }
            f32 lowest = shape[0].y;
            f32 highest = shape[0].y;
            for (std::size_t i = 0; i < shape.size(); i++) {
                const Point& from = shape[i];
                const Point& to = shape[(i + 1) % shape.size()];
                const Point& lower = from.y <= to.y ? from : to;
                const Point& upper = from.y <= to.y ? to : from;
                edges[i] =
                    Edge{lower.y, upper.y, lower.x, upper.x,
                         upper.y != lower.y ? (upper.x - lower.x) / (upper.y - lower.y) : 0.f};
                lowest = std::min(lowest, from.y);
                highest = std::max(highest, from.y);
            }
            const std::size_t edge_count = shape.size();
            const s32 first_row =
                std::max<s32>(0, static_cast<s32>(std::ceil(lowest - 0.5f - HAIR)));
            const s32 last_row = std::min<s32>(static_cast<s32>(rows) - 1,
                                               static_cast<s32>(std::floor(highest - 0.5f + HAIR)));
            for (s32 row = first_row; row <= last_row; row++) {
                // Where the line through the middles of this row's pixels is inside the shape
                const f32 y = static_cast<f32>(row) + 0.5f;
                f32 left = std::numeric_limits<f32>::max();
                f32 right = std::numeric_limits<f32>::lowest();
                for (std::size_t i = 0; i < edge_count; i++) {
                    const Edge& edge = edges[i];
                    if (!(edge.low <= y && edge.high >= y)) {
                        continue;
                    }
                    if (edge.low == edge.high) {
                        left = std::min({left, edge.x_low, edge.x_high});
                        right = std::max({right, edge.x_low, edge.x_high});
                    } else {
                        const f32 x = edge.x_low + (y - edge.low) * edge.slope;
                        left = std::min(left, x);
                        right = std::max(right, x);
                    }
                }
                if (!(right >= left)) {
                    continue;
                }
                const s32 first = std::max<s32>(0, static_cast<s32>(std::ceil(left - 0.5f - HAIR)));
                const s32 last = std::min<s32>(static_cast<s32>(columns) - 1,
                                               static_cast<s32>(std::floor(right - 0.5f + HAIR)));
                u64* const line = &cover_cache.bits[static_cast<std::size_t>(row) * words];
                for (s32 word = first / 64; first <= last && word <= last / 64; word++) {
                    const s32 from_bit = std::max(first, word * 64) - word * 64;
                    const s32 to_bit = std::min(last, word * 64 + 63) - word * 64;
                    const u64 upto = to_bit == 63 ? ~u64{0} : (u64{1} << (to_bit + 1)) - 1;
                    line[word] |= upto & ~((u64{1} << from_bit) - 1);
                }
            }
            return true;
        });

    bool covers = shaded && usable && rows != 0;
    for (u32 row = 0; covers && row < rows; row++) {
        for (u32 word = 0; word < words; word++) {
            const u32 bits_here = std::min<u32>(64, columns - word * 64);
            const u64 all = bits_here == 64 ? ~u64{0} : (u64{1} << bits_here) - 1;
            if ((cover_cache.bits[std::size_t{row} * words + word] & all) != all) {
                covers = false;
                break;
            }
        }
    }
    CITRA_FRAME_DUMP("  draw: a mesh of {} triangles drawn {} every pixel of its viewport",
                     triangles, covers ? "covers" : "does not cover");

    if (covers) {
        if (exact_edges != nullptr) {
            *exact_edges = edge_coverage.CoversAllEdges(width, height);
        }
        if (known != nullptr) {
            known->misses = 0;
        }
        return true;
    }
    if (known == nullptr) {
        known = &cover_cache.misses[cover_cache.miss_next++ % cover_cache.misses.size()];
        *known = CoverCache::CoverMiss{.state = state};
    }
    if (++known->misses >= MISSES_BEFORE_REST) {
        known->misses = 0;
        known->rest = REST;
    }
    return false;
}

bool PicaCore::SmallDrawOutputHash(bool is_indexed, u64& hash) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() ||
        count == 0 || count > MAX_COVER_VERTICES) {
        return false;
    }
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    // The output registers that are switched on, which is what the rasterizer is given of a
    // vertex, in their order
    const std::size_t outputs = std::min<std::size_t>(
        std::popcount(static_cast<u32>(regs.internal.vs.output_mask)), AttributeBuffer{}.size());
    u64 result = Common::HashCombine(u64{count}, u64{outputs});
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        result = Common::HashCombine(
            result, Common::ComputeHash64(output.data(), outputs * sizeof(output[0])));
    }
    hash = result;
    return true;
}

std::optional<std::array<u8, 4>> PicaCore::VertexColourOfDraw(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6) {
        return std::nullopt;
    }
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return std::nullopt;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    std::array<u8, 4> colour{};
    std::array<f24, 4> first{};
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        // (Taken as the host's vertex shader takes it: its size, no more than one)
        const OutputVertex shaded{regs.internal.rasterizer, output};
        for (u32 c = 0; c < 4; c++) {
            if (index == 0) {
                first[c] = shaded.color[c];
                // The fragment shader rounds it to a byte: only where it is well away from
                // halfway between two, so that the GPU's interpolation cannot tip it
                const f32 scaled = shaded.color[c].ToFloat32() * 255.f;
                const f32 nearest = std::round(scaled);
                if (!std::isfinite(scaled) || std::abs(scaled - nearest) > 0.25f) {
                    return std::nullopt;
                }
                colour[c] = static_cast<u8>(std::clamp(nearest, 0.f, 255.f));
            } else if (shaded.color[c].ToFloat32() != first[c].ToFloat32()) {
                return std::nullopt;
            }
        }
    }
    return colour;
}

std::optional<float> PicaCore::VertexDepthOfDraw(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const auto& rasterizer = regs.internal.rasterizer;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6 || rasterizer.depthmap_enable == RasterizerRegs::DepthBuffering::WBuffering) {
        return std::nullopt;
    }
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return std::nullopt;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    // As the fragment shader and the viewport's depth range work it out (see
    // Pica::Shader::FSConfig): z/w times the scale plus the offset
    const f32 scale = f24::FromRaw(rasterizer.viewport_depth_range).ToFloat32();
    const f32 offset = f24::FromRaw(rasterizer.viewport_depth_near_plane).ToFloat32();
    std::optional<f32> depth;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return std::nullopt;
        }
        // Only the two depths every format and every way of working it out hold exactly: a
        // clear then writes the very bits the draw would
        const f32 vertex_depth = shaded.pos.z.ToFloat32() / w * scale + offset;
        if ((vertex_depth != 0.f && vertex_depth != 1.f) || (depth && *depth != vertex_depth)) {
            return std::nullopt;
        }
        depth = vertex_depth;
    }
    return depth;
}

u32 PicaCore::OwnPixelUnitsOfDraw(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const auto& texturing = regs.internal.texturing;
    const auto& target = regs.internal.framebuffer.framebuffer;
    const auto& rasterizer = regs.internal.rasterizer;
    // The units that take the colour buffer the draw goes into. (A target that is turned over is
    // not laid out as a texture of its memory is.)
    const PAddr color_address = target.GetColorBufferPhysicalAddress();
    if (color_address == 0 || target.IsFlipped() || regs.internal.framebuffer.IsShadowRendering()) {
        return 0;
    }
    const u32 width = target.GetWidth();
    const u32 height = target.GetHeight();
    const u32 sampled_units = TextureUsagePolicy::SampledUnits(regs.internal);
    const auto textures = texturing.GetTextures();
    u32 units = 0;
    for (u32 unit = 0; unit < textures.size(); unit++) {
        const auto& texture = textures[unit];
        if (((sampled_units >> unit) & 1u) == 0 ||
            texture.config.GetPhysicalAddress() != color_address) {
            continue;
        }
        if ((unit == 0 && texture.config.type != TexturingRegs::TextureConfig::Texture2D) ||
            texture.config.width != width || texture.config.height != height) {
            // (It takes the buffer some other way: none is told of)
            return 0;
        }
        units |= 1u << unit;
    }
    const u32 count = pipeline.num_vertices;
    if (units == 0 || pipeline.use_gs != PipelineRegs::UseGS::No ||
        !primitive_assembler.IsEmpty() || count < 3 || count > 6) {
        return 0;
    }

    // Each vertex takes the texel at the place it is put at, all at one distance: so does every
    // pixel between them
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return 0;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    const f32 half_width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32();
    const f32 half_height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32();
    // Of a pixel of the console: at a resolution scale the texel beside comes into a filtered
    // sample by no more than this times the scale
    constexpr f32 TOLERANCE = 1.f / 128.f;
    f32 first_w = 0.f;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return 0;
        }
        if (index == 0) {
            first_w = w;
        } else if (std::abs(w - first_w) > 1e-5f * first_w) {
            return 0;
        }
        const f32 x = (shaded.pos.x.ToFloat32() / w + 1.f) * half_width +
                      static_cast<f32>(rasterizer.viewport_corner.x);
        const f32 y = (shaded.pos.y.ToFloat32() / w + 1.f) * half_height +
                      static_cast<f32>(rasterizer.viewport_corner.y);
        for (u32 unit = 0; unit < textures.size(); unit++) {
            if (((units >> unit) & 1) == 0) {
                continue;
            }
            const auto& coordinate = unit == 0 ? shaded.tc0
                                     : (unit == 1 || texturing.main_config.texture2_use_coord1 != 0)
                                         ? shaded.tc1
                                         : shaded.tc2;
            const f32 texel_x = coordinate.x.ToFloat32() * static_cast<f32>(width);
            const f32 texel_y = coordinate.y.ToFloat32() * static_cast<f32>(height);
            if (!(std::abs(texel_x - x) <= TOLERANCE) || !(std::abs(texel_y - y) <= TOLERANCE)) {
                return 0;
            }
        }
    }
    return units;
}

u32 PicaCore::TexelStepUnitsOfDraw(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const auto& texturing = regs.internal.texturing;
    const auto& rasterizer = regs.internal.rasterizer;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6) {
        return 0;
    }
    // Pre-check that at least two units share the same small 2D texture before shading vertices.
    const u32 sampled_units = TextureUsagePolicy::SampledUnits(regs.internal);
    const auto textures = texturing.GetTextures();
    using Filter = TexturingRegs::TextureConfig::TextureFilter;
    VideoCore::MultiUnitFilterDetector::Draw filter_draw{};
    filter_draw.count = count;
    for (u32 u = 0; u < textures.size(); ++u) {
        const auto& tex = textures[u];
        auto& info = filter_draw.units[u];
        info.enabled = ((sampled_units >> u) & 1u) != 0;
        info.is_2d = tex.config.type == TexturingRegs::TextureConfig::Texture2D;
        info.linear_filter =
            tex.config.min_filter == Filter::Linear && tex.config.mag_filter == Filter::Linear;
        info.addr = tex.config.GetPhysicalAddress();
        info.width = tex.config.width;
        info.height = tex.config.height;
        info.format = static_cast<u32>(tex.format);
    }
    const u32 candidate_units = VideoCore::MultiUnitFilterDetector::CandidateUnits(filter_draw);
    if (candidate_units == 0) {
        return 0;
    }

    // Where each vertex takes each of them, in texels, all vertices at one distance.
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return 0;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    f32 first_w = 0.f;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return 0;
        }
        if (index == 0) {
            first_w = w;
        } else if (std::abs(w - first_w) > 1e-5f * first_w) {
            return 0;
        }
        for (u32 unit = 0; unit < textures.size(); unit++) {
            if (((candidate_units >> unit) & 1) == 0) {
                continue;
            }
            const auto& coordinate = unit == 0 ? shaded.tc0
                                     : (unit == 1 || texturing.main_config.texture2_use_coord1 != 0)
                                         ? shaded.tc1
                                         : shaded.tc2;
            filter_draw.units[unit].tx[index] =
                coordinate.x.ToFloat32() * static_cast<f32>(textures[unit].config.width);
            filter_draw.units[unit].ty[index] =
                coordinate.y.ToFloat32() * static_cast<f32>(textures[unit].config.height);
        }
    }

    return VideoCore::MultiUnitFilterDetector::DetectUnits(filter_draw);
}

u32 PicaCore::MultiDrawTexelStepUnits(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const auto& texturing = regs.internal.texturing;
    const auto& framebuffer = regs.internal.framebuffer;
    const auto& target = framebuffer.framebuffer;
    const auto& merger = framebuffer.output_merger;
    const auto& rasterizer = regs.internal.rasterizer;
    const u32 count = pipeline.num_vertices;
    using Thresholds = VideoCore::BlurTapDetector::Thresholds;

    const PAddr dst_addr = target.GetColorBufferPhysicalAddress();
    const u32 dst_w = target.GetWidth();
    const u32 dst_h = target.GetHeight();
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6 || framebuffer.IsShadowRendering() || dst_addr == 0 ||
        u64{dst_w} * dst_h > Thresholds::MAX_BLUR_PIXELS || merger.depth_test_enable != 0 ||
        merger.depth_write_enable != 0 || merger.alphablend_enable == 0) {
        blur_tap_detector.Reset();
        return 0;
    }

    const u32 sampled_units = TextureUsagePolicy::SampledUnits(regs.internal);
    const auto textures = texturing.GetTextures();
    u32 active_unit = 3;
    for (u32 unit = 0; unit < textures.size(); ++unit) {
        if (((sampled_units >> unit) & 1u) == 0) {
            continue;
        }
        if (active_unit != 3) {
            blur_tap_detector.Reset();
            return 0;
        }
        active_unit = unit;
    }
    if (active_unit == 3) {
        blur_tap_detector.Reset();
        return 0;
    }
    const auto& tex = textures[active_unit];
    const PAddr src_addr = tex.config.GetPhysicalAddress();
    const u32 src_w = tex.config.width;
    const u32 src_h = tex.config.height;
    if ((active_unit == 0 && tex.config.type != TexturingRegs::TextureConfig::Texture2D) ||
        src_addr == 0 || u64{src_w} * src_h > Thresholds::MAX_BLUR_PIXELS) {
        blur_tap_detector.Reset();
        return 0;
    }

    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        blur_tap_detector.Reset();
        return 0;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    const f32 half_width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32();
    const f32 half_height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32();

    VideoCore::BlurTapDetector::TapDraw draw{
        .dst_addr = dst_addr,
        .dst_width = dst_w,
        .dst_height = dst_h,
        .src_addr = src_addr,
        .src_width = src_w,
        .src_height = src_h,
        .src_format = static_cast<u32>(tex.format),
        .vp_width = std::abs(half_width) * 2.f,
        .vp_height = std::abs(half_height) * 2.f,
        .count = count,
    };
    f32 first_w = 0.f;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            blur_tap_detector.Reset();
            return 0;
        }
        if (index == 0) {
            first_w = w;
        } else if (std::abs(w - first_w) > 1e-5f * first_w) {
            blur_tap_detector.Reset();
            return 0;
        }
        draw.px[index] = (shaded.pos.x.ToFloat32() / w + 1.f) * half_width +
                         static_cast<f32>(rasterizer.viewport_corner.x);
        draw.py[index] = (shaded.pos.y.ToFloat32() / w + 1.f) * half_height +
                         static_cast<f32>(rasterizer.viewport_corner.y);
        const auto& coord = active_unit == 0 ? shaded.tc0
                            : (active_unit == 1 || texturing.main_config.texture2_use_coord1 != 0)
                                ? shaded.tc1
                                : shaded.tc2;
        draw.tx[index] = coord.x.ToFloat32() * static_cast<f32>(src_w);
        draw.ty[index] = coord.y.ToFloat32() * static_cast<f32>(src_h);
    }

    return blur_tap_detector.NoteDraw(draw) ? (1u << active_unit) : 0;
}

VideoCore::SubpixelCullPolicy::Decision PicaCore::SubpixelCullFlatDraw(bool is_indexed) {
    using Policy = VideoCore::SubpixelCullPolicy;
    using Thresholds = Policy::Thresholds;
    const auto& pipeline = regs.internal.pipeline;
    const auto& framebuffer = regs.internal.framebuffer;
    const auto& rasterizer = regs.internal.rasterizer;
    const u32 count = pipeline.num_vertices;
    const auto topology = pipeline.triangle_topology.Value();

    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() ||
        (topology != PipelineRegs::TriangleTopology::List &&
         topology != PipelineRegs::TriangleTopology::Shader) ||
        count < 3 || count > Thresholds::MAX_VERTICES || (count % 3) != 0 ||
        regs.internal.lighting.disable == 0 || framebuffer.output_merger.depth_test_enable != 0 ||
        framebuffer.IsShadowRendering()) {
        return {};
    }

    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 =
        is_indexed ? memory.GpuRead(base_address + index_info.offset,
                                    count * (index_info.format != 0 ? 2 : 1))
                   : nullptr;
    if (is_indexed && index_address_8 == nullptr) {
        return {};
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    const f32 half_width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32();
    const f32 half_height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32();
    const f32 corner_x = static_cast<f32>(rasterizer.viewport_corner.x);
    const f32 corner_y = static_cast<f32>(rasterizer.viewport_corner.y);

    std::array<f32, Thresholds::MAX_VERTICES> px{};
    std::array<f32, Thresholds::MAX_VERTICES> py{};
    std::array<f32, Thresholds::MAX_VERTICES> w{};
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 vw = shaded.pos.w.ToFloat32();
        if (!(vw > 0.f)) {
            return {};
        }
        w[index] = vw;
        px[index] = (shaded.pos.x.ToFloat32() / vw + 1.f) * half_width + corner_x;
        py[index] = (shaded.pos.y.ToFloat32() / vw + 1.f) * half_height + corner_y;
    }

    return Policy::EvaluateTriangleList({px.data(), count}, {py.data(), count}, {w.data(), count});
}

bool PicaCore::TexelBoundsOfDraw(bool is_indexed, VideoCore::DrawTexelBounds& bounds) {
    const auto [first, last] = rasterizer->MemoryWithPartsLeftBehind();
    if (first == last) [[likely]] {
        return false;
    }
    const auto& pipeline = regs.internal.pipeline;
    const auto& texturing = regs.internal.texturing;
    const auto& rasterizer_regs = regs.internal.rasterizer;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6) {
        return false;
    }
    // The units that take such memory, as a 2D image
    const auto textures = texturing.GetTextures();
    u32 units = 0;
    for (u32 unit = 0; unit < textures.size(); unit++) {
        const auto& texture = textures[unit];
        const PAddr address = texture.config.GetPhysicalAddress();
        if (texture.enabled && address >= first && address < last &&
            (unit != 0 || texture.config.type == TexturingRegs::TextureConfig::Texture2D)) {
            units |= 1u << unit;
        }
    }
    if (units == 0) {
        return false;
    }

    // What a pixel of a triangle takes lies between what its vertices take, with all of them in
    // front of the viewer; and coordinates within the texture are not wrapped, mirrored or
    // clamped anywhere else
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer_regs, output};
        if (!(shaded.pos.w.ToFloat32() > 0.f)) {
            return false;
        }
        for (u32 unit = 0; unit < textures.size(); unit++) {
            if (((units >> unit) & 1) == 0) {
                continue;
            }
            const auto& coordinate = unit == 0 ? shaded.tc0
                                     : (unit == 1 || texturing.main_config.texture2_use_coord1 != 0)
                                         ? shaded.tc1
                                         : shaded.tc2;
            const f32 s = coordinate.x.ToFloat32();
            const f32 t = coordinate.y.ToFloat32();
            if (!(s >= 0.f && s <= 1.f && t >= 0.f && t <= 1.f)) {
                units &= ~(1u << unit);
                continue;
            }
            const f32 x = s * static_cast<f32>(textures[unit].config.width);
            const f32 y = t * static_cast<f32>(textures[unit].config.height);
            if (index == 0) {
                bounds.x0[unit] = bounds.x1[unit] = x;
                bounds.y0[unit] = bounds.y1[unit] = y;
            } else {
                bounds.x0[unit] = std::min(bounds.x0[unit], x);
                bounds.x1[unit] = std::max(bounds.x1[unit], x);
                bounds.y0[unit] = std::min(bounds.y0[unit], y);
                bounds.y1[unit] = std::max(bounds.y1[unit], y);
            }
        }
        if (units == 0) {
            return false;
        }
    }
    for (u32 unit = 0; unit < textures.size(); unit++) {
        bounds.known[unit] = ((units >> unit) & 1) != 0;
    }
    return true;
}

bool PicaCore::TextureRowsOfDraw(bool is_indexed, VideoCore::DrawTextureRows& rows) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6) {
        return false;
    }
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();

    const auto& rasterizer = regs.internal.rasterizer;
    const f32 height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32() * 2.f;
    // The row each vertex ends up in and its three texture coordinates along the rows
    std::array<f32, 6> row{};
    std::array<std::array<f32, 3>, 6> coordinate{};
    f32 first_w = 0.f;
    u32 lowest = 0;
    u32 highest = 0;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};

        // With all vertices at one distance, what goes in a straight line with the rows at
        // the vertices does so at every pixel between them
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return false;
        }
        if (index == 0) {
            first_w = w;
        } else if (std::abs(w - first_w) > 1e-5f * first_w) {
            return false;
        }
        row[index] = (shaded.pos.y.ToFloat32() / w + 1.f) * height / 2.f +
                     static_cast<f32>(rasterizer.viewport_corner.y);
        if (!std::isfinite(row[index])) {
            return false;
        }
        coordinate[index] = {shaded.tc0.y.ToFloat32(), shaded.tc1.y.ToFloat32(),
                             shaded.tc2.y.ToFloat32()};
        if (row[index] < row[lowest]) {
            lowest = index;
        }
        if (row[index] > row[highest]) {
            highest = index;
        }
    }
    const f32 span = row[highest] - row[lowest];
    if (!(span >= 1.f)) {
        return false;
    }
    // (All vertices are in front of the viewer, so what is drawn lies between them)
    rows.span_known = true;
    rows.bottom = row[lowest];
    rows.top = row[highest];

    // The line through the lowest and the highest vertex has to pass through all the
    // others, to within a small part of a texel of the largest texture there is
    constexpr f32 TOLERANCE = 1.f / 16384.f;
    bool any = false;
    for (u32 set = 0; set < 3; ++set) {
        const f32 scale = (coordinate[highest][set] - coordinate[lowest][set]) / span;
        const f32 offset = coordinate[lowest][set] - scale * row[lowest];
        bool on_the_line = std::isfinite(scale) && std::isfinite(offset);
        for (u32 index = 0; index < count && on_the_line; ++index) {
            on_the_line =
                std::abs(scale * row[index] + offset - coordinate[index][set]) <= TOLERANCE;
        }
        rows.known[set] = on_the_line;
        rows.scale[set] = scale;
        rows.offset[set] = offset;
        any = any || on_the_line;
    }
    return any || rows.span_known;
}

bool PicaCore::PixelCopyOfDraw(bool is_indexed, VideoCore::DrawPixelCopy& copy) {
    using Stage = TexturingRegs::TevStageConfig;
    const auto& pipeline = regs.internal.pipeline;
    const auto& texturing = regs.internal.texturing;
    const auto& target = regs.internal.framebuffer.framebuffer;
    const auto& merger = regs.internal.framebuffer.output_merger;
    const auto& rasterizer = regs.internal.rasterizer;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6) {
        return false;
    }

    // Every pixel of the viewport is written, all of it, and nothing else is: no depth, no
    // stencil
    if (!MayOverwriteArea(regs.internal).color ||
        (merger.depth_write_enable && target.allow_depth_stencil_write != 0) ||
        (regs.internal.framebuffer.HasStencil() && merger.stencil_test.enable)) {
        return false;
    }
    // What is written is the texel and nothing but it: the first combiner stage takes it as it
    // is, the others pass on what they are given, and no fog comes over it
    const auto stages = texturing.GetTevStages();
    for (std::size_t i = 0; i < stages.size(); i++) {
        const Stage& stage = stages[i];
        const Stage::Source source = i == 0 ? Stage::Source::Texture0 : Stage::Source::Previous;
        if (stage.color_source1 != source || stage.alpha_source1 != source ||
            stage.color_modifier1 != Stage::ColorModifier::SourceColor ||
            stage.alpha_modifier1 != Stage::AlphaModifier::SourceAlpha ||
            stage.color_op != Stage::Operation::Replace ||
            stage.alpha_op != Stage::Operation::Replace || stage.GetColorMultiplier() != 1 ||
            stage.GetAlphaMultiplier() != 1) {
            return false;
        }
    }
    if (texturing.fog_mode != TexturingRegs::FogMode::None) {
        return false;
    }
    // The texture is an image laid out as the target is, of which the texel nearest is taken.
    // (Colour buffers are kept the way textures are, in tiles of 8x8 pixels.)
    const auto& texture = texturing.texture0;
    const u32 width = target.GetWidth();
    const u32 height = target.GetHeight();
    if (!texturing.main_config.texture0_enable ||
        texture.type != TexturingRegs::TextureConfig::Texture2D ||
        texturing.texture0_format != TexturingRegs::TextureFormat::RGBA8 ||
        target.color_format != FramebufferRegs::ColorFormat::RGBA8 || texture.width != width ||
        texture.height != height || texture.mag_filter != TexturingRegs::TextureConfig::Nearest ||
        texture.min_filter != TexturingRegs::TextureConfig::Nearest || texture.lod.min_level != 0 ||
        target.IsFlipped()) {
        return false;
    }
    // The area: the viewport, whole tiles of it inside the target
    const auto viewport = rasterizer.GetViewportRect();
    if (viewport.left < 0 || viewport.bottom < 0 || viewport.right <= viewport.left ||
        viewport.top <= viewport.bottom || static_cast<u32>(viewport.right) > width ||
        static_cast<u32>(viewport.top) > height ||
        ((viewport.left | viewport.right | viewport.bottom | viewport.top) & 7) != 0 ||
        (width & 7) != 0 || (height & 7) != 0) {
        return false;
    }

    // Each vertex takes the texel at the place it is put at, all at one distance: so does every
    // pixel between them
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    const f32 half_width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32();
    const f32 half_height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32();
    constexpr f32 TOLERANCE = 1.f / 128.f;
    f32 first_w = 0.f;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return false;
        }
        if (index == 0) {
            first_w = w;
        } else if (std::abs(w - first_w) > 1e-5f * first_w) {
            return false;
        }
        const f32 x = (shaded.pos.x.ToFloat32() / w + 1.f) * half_width +
                      static_cast<f32>(rasterizer.viewport_corner.x);
        const f32 y = (shaded.pos.y.ToFloat32() / w + 1.f) * half_height +
                      static_cast<f32>(rasterizer.viewport_corner.y);
        const f32 texel_x = shaded.tc0.x.ToFloat32() * static_cast<f32>(width);
        const f32 texel_y = shaded.tc0.y.ToFloat32() * static_cast<f32>(height);
        if (!(std::abs(texel_x - x) <= TOLERANCE) || !(std::abs(texel_y - y) <= TOLERANCE)) {
            return false;
        }
    }
    bool exactly = false;
    if (!CoversViewport(is_indexed, &exactly) || !exactly) {
        return false;
    }

    // As memory: rows of tiles, the topmost first, 64 pixels of 4 bytes to a tile
    const u32 row_stride = width * 8 * 4;
    const u32 offset = (height - static_cast<u32>(viewport.top)) / 8 * row_stride +
                       static_cast<u32>(viewport.left) * 8 * 4;
    copy.source = texture.GetPhysicalAddress() + offset;
    copy.dest = target.GetColorBufferPhysicalAddress() + offset;
    copy.row_bytes = static_cast<u32>(viewport.right - viewport.left) * 8 * 4;
    copy.stride_bytes = row_stride;
    copy.rows = static_cast<u32>(viewport.top - viewport.bottom) / 8;
    // It is carried out as a texture copy, which moves 16 bytes at a time
    // (GPU::CarryOutPixelCopy): a draw it could not stand for is drawn
    if (((copy.source | copy.dest) & 15) != 0) {
        return false;
    }
    // What is read is not what is written
    const u32 extent = copy.DestEnd() - copy.dest;
    return copy.source + extent <= copy.dest || copy.dest + extent <= copy.source;
}

} // namespace Pica
