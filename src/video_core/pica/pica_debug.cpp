// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// Dumps of a draw for looking at by hand, in builds with trace markers. Part of PicaCore
// (pica_core.h).

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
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
#include "video_core/pica/pica_debug.h"
#include "video_core/pica/used_of_light.h"
#include "video_core/pica/vertex_loader.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/shader/debug_data.h"
#include "video_core/shader/shader.h"
#include "video_core/shader/shader_interpreter.h"
#include "video_core/work_rules.h"

namespace Pica {

using namespace DebugUtils;

#ifdef CITRA_ENABLE_TRACE_MARKERS
namespace PicaDebug {

void DumpGeometryProgram(PicaCore& pica) {
    const auto& regs = pica.regs;
    auto& gs_setup = pica.gs_setup;
    auto& vs_setup = pica.vs_setup;
    const auto& pipeline = regs.internal.pipeline;
    if (pipeline.use_gs != PipelineRegs::UseGS::Yes) {
        return;
    }
    const auto& gs = regs.internal.gs;
    const auto& vs = regs.internal.vs;
    // Once for each program as it is configured
    static std::array<u64, 16> listed{};
    static u32 next_listed = 0;
    u64 key = gs_setup.GetProgramCodeHash() ^ (gs_setup.GetSwizzleDataHash() * 3);
    key ^= u64{gs.main_offset} << 48 ^ u64 { gs.input_buffer_config } << 16 ^ gs.output_mask;
    key ^= u64{pipeline.gs_config.mode.Value() == PipelineRegs::GSMode::Point ? 1u : 2u} << 40;
    key ^= u64{pipeline.vs_outmap_total_minus_1_a} << 44;
    if (std::ranges::find(listed, key) != listed.end()) {
        return;
    }
    listed[next_listed++ % listed.size()] = key;

    std::string inputs;
    for (u32 attr = 0; attr <= gs.max_input_attribute_index; attr++) {
        inputs += fmt::format("{}v{}", attr == 0 ? "" : ",", gs.GetRegisterForAttribute(attr));
    }
    std::string vs_inputs;
    for (u32 attr = 0; attr <= vs.max_input_attribute_index; attr++) {
        vs_inputs += fmt::format("{}v{}", attr == 0 ? "" : ",", vs.GetRegisterForAttribute(attr));
    }
    std::string ints;
    for (const auto& values : gs.int_uniforms) {
        ints += fmt::format(" ({},{},{})", values.x.Value(), values.y.Value(), values.z.Value());
    }
    CITRA_FRAME_DUMP(
        "  gs program {:016X} swizzle {:016X} main={} mode={} vs_outputs={} vs_output_mask={:04X} "
        "gs_inputs={} [{}] gs_output_mask={:04X} exclusive={} variable={} fixed_vertices={} "
        "stride={} start={} main_vertices={} input_to_uniform={} bools={:04X} ints={} | vs "
        "{:016X} main={} inputs [{}] | outmap total {}",
        gs_setup.GetProgramCodeHash(), gs_setup.GetSwizzleDataHash(), gs.main_offset.Value(),
        static_cast<u32>(pipeline.gs_config.mode.Value()),
        pipeline.vs_outmap_total_minus_1_a.Value() + 1, vs.output_mask.Value(),
        gs.max_input_attribute_index.Value() + 1, inputs, gs.output_mask.Value(),
        pipeline.gs_unit_exclusive_configuration.Value(), pipeline.variable_primitive.Value(),
        pipeline.gs_config.fixed_vertex_num_minus_1.Value() + 1,
        pipeline.gs_config.stride_minus_1.Value() + 1, pipeline.gs_config.start_index.Value(),
        pipeline.variable_vertex_main_num_minus_1 + 1, gs.input_to_uniform.Value(),
        gs.bool_uniforms.Value(), ints, vs_setup.GetProgramCodeHash(), vs.main_offset.Value(),
        vs_inputs, regs.internal.rasterizer.vs_output_total.Value());
    for (u32 i = 0; i < regs.internal.rasterizer.vs_output_total && i < 7; i++) {
        const auto& map = regs.internal.rasterizer.vs_output_attributes[i];
        CITRA_FRAME_DUMP("  gs outmap {}: {} {} {} {}", i, static_cast<u32>(map.map_x.Value()),
                         static_cast<u32>(map.map_y.Value()), static_cast<u32>(map.map_z.Value()),
                         static_cast<u32>(map.map_w.Value()));
    }
    const auto words = [](std::string_view name, std::span<const u32> data) {
        std::size_t last = data.size();
        while (last > 0 && data[last - 1] == 0) {
            last--;
        }
        for (std::size_t at = 0; at < last; at += 8) {
            std::string line;
            for (std::size_t i = at; i < std::min(at + 8, last); i++) {
                line += fmt::format(" {:08X}", data[i]);
            }
            CITRA_FRAME_DUMP("  gs {} {:04X}:{}", name, at, line);
        }
    };
    words("code", gs_setup.GetProgramCode());
    words("operands", gs_setup.GetSwizzleData());
    // The float uniforms it has now, which tell what its constants are
    for (u32 i = 0; i < 96; i++) {
        const auto& value = gs_setup.uniforms.f[i];
        if (value.x.ToFloat32() != 0.f || value.y.ToFloat32() != 0.f ||
            value.z.ToFloat32() != 0.f || value.w.ToFloat32() != 0.f) {
            CITRA_FRAME_DUMP("  gs c{}: {} {} {} {}", i, value.x.ToFloat32(), value.y.ToFloat32(),
                             value.z.ToFloat32(), value.w.ToFloat32());
        }
    }
}

void DumpMeshDraw(PicaCore& pica, Memory::MemorySystem& memory, ShaderEngine& shader_engine,
                  bool is_indexed) {
    const auto& regs = pica.regs;
    auto& vs_setup = pica.vs_setup;
    auto& input_default_attributes = pica.input_default_attributes;
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const bool index_u16 = index_info.format != 0;
    const u8* index_address_8 =
        memory.GpuRead(base_address + index_info.offset, count * (index_u16 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        VideoCore::FrameStateDump::Line("  draw mesh: its indices are not in memory");
        return;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    shader_engine.SetupBatch(vs_setup, regs.internal.vs.main_offset);

    const auto& rasterizer = regs.internal.rasterizer;
    const f32 width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32() * 2.f;
    const f32 height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32() * 2.f;
    f32 lowest[4] = {1e30f, 1e30f, 1e30f, 1e30f};
    f32 highest[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    u32 behind = 0;
    u32 broken = 0;
    u32 lowest_vertex = 0xFFFFFFFF;
    u32 highest_vertex = 0;
    std::string first;
    // Inputs that are no ordinary numbers: the console multiplies an infinity by zero to zero,
    // a host GPU to "not a number", so these are where a mesh can differ between the two
    std::array<u32, 12> infinite_inputs{};
    std::array<u32, 12> nan_inputs{};
    std::array<f32, 12> largest_input{};
    std::string odd_vertex;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        lowest_vertex = std::min(lowest_vertex, vertex);
        highest_vertex = std::max(highest_vertex, vertex);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        for (u32 attribute = 0; attribute < 12; attribute++) {
            bool odd = false;
            for (u32 component = 0; component < 4; component++) {
                const f32 value = input[attribute][component].ToFloat32();
                if (value != value) {
                    nan_inputs[attribute]++;
                    odd = true;
                } else if (std::abs(value) > 3.0e38f) {
                    infinite_inputs[attribute]++;
                    odd = true;
                } else {
                    largest_input[attribute] = std::max(largest_input[attribute], std::abs(value));
                }
            }
            if (odd && odd_vertex.empty()) {
                odd_vertex =
                    fmt::format(" the first: vertex #{} a{}=({},{},{},{})", vertex, attribute,
                                input[attribute].x.ToFloat32(), input[attribute].y.ToFloat32(),
                                input[attribute].z.ToFloat32(), input[attribute].w.ToFloat32());
            }
        }
        shader_unit.LoadInput(regs.internal.vs, input);
        shader_engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        const f32 values[4] = {
            (shaded.pos.x.ToFloat32() / w + 1.f) * width / 2.f +
                static_cast<f32>(rasterizer.viewport_corner.x),
            (shaded.pos.y.ToFloat32() / w + 1.f) * height / 2.f +
                static_cast<f32>(rasterizer.viewport_corner.y),
            shaded.pos.z.ToFloat32() / w,
            w,
        };
        if (!(values[0] == values[0]) || !(values[1] == values[1]) || !(values[2] == values[2]) ||
            !(w == w)) {
            broken++;
        } else {
            behind += w <= 0.f;
            for (u32 i = 0; i < 4; i++) {
                lowest[i] = std::min(lowest[i], values[i]);
                highest[i] = std::max(highest[i], values[i]);
            }
        }
        if (index < 3) {
            first += fmt::format(" #{} in", vertex);
            for (u32 attribute = 0; attribute < 8; attribute++) {
                first +=
                    fmt::format("({:.3f},{:.3f},{:.3f},{:.3f})", input[attribute].x.ToFloat32(),
                                input[attribute].y.ToFloat32(), input[attribute].z.ToFloat32(),
                                input[attribute].w.ToFloat32());
            }
            first += fmt::format(
                " out pos({:.3f},{:.3f},{:.3f},{:.3f}) colour({:.3f},{:.3f},"
                "{:.3f},{:.3f}) tc0({:.4f},{:.4f})",
                shaded.pos.x.ToFloat32(), shaded.pos.y.ToFloat32(), shaded.pos.z.ToFloat32(), w,
                shaded.color.x.ToFloat32(), shaded.color.y.ToFloat32(), shaded.color.z.ToFloat32(),
                shaded.color.w.ToFloat32(), shaded.tc0.x.ToFloat32(), shaded.tc0.y.ToFloat32());
        }
    }
    std::string loaders;
    for (const auto& attribute_loader : pipeline.vertex_attributes.attribute_loaders) {
        if (attribute_loader.component_count != 0 && attribute_loader.byte_count != 0) {
            loaders += fmt::format(" +{:X}/{}x{}", attribute_loader.data_offset.Value(),
                                   attribute_loader.byte_count.Value(),
                                   attribute_loader.component_count.Value());
        }
    }
    // The attributes as the game declares them: b, ub, s or f and how many, or "fixed" for
    // one that has the same value for every vertex
    std::string attributes;
    for (u32 n = 0; n < pipeline.vertex_attributes.GetNumTotalAttributes(); n++) {
        if (pipeline.vertex_attributes.IsDefaultAttribute(n)) {
            attributes += fmt::format(" a{}=fixed", n);
            continue;
        }
        static constexpr std::array<const char*, 4> names{"b", "ub", "s", "f"};
        attributes += fmt::format(
            " a{}={}{}", n, names[static_cast<u32>(pipeline.vertex_attributes.GetFormat(n)) & 3],
            pipeline.vertex_attributes.GetNumElements(n));
    }
    // And the register of the shader each goes to, for as many as the shader takes
    attributes +=
        fmt::format("; the shader takes {}:", regs.internal.vs.max_input_attribute_index + 1);
    for (u32 n = 0; n <= regs.internal.vs.max_input_attribute_index; n++) {
        attributes += fmt::format(" a{}>v{}", n, regs.internal.vs.GetRegisterForAttribute(n));
    }
    VideoCore::FrameStateDump::Line(fmt::format(
        "  draw mesh, shaded here: x {:.1f} to {:.1f}, y {:.1f} to {:.1f} (pixels of the target), "
        "depth {:.4f} to {:.4f}, w {:.3f} to {:.3f}; {} of {} vertices behind the viewer, {} not "
        "numbers; vertices {} to {}; base {:08X} indices at {:08X} ({} bytes each) loaders{}; "
        "attributes{}",
        lowest[0], highest[0], lowest[1], highest[1], lowest[2], highest[2], lowest[3], highest[3],
        behind, count, broken, lowest_vertex, highest_vertex, base_address,
        base_address + index_info.offset, index_u16 ? 2 : 1, loaders, attributes));
    VideoCore::FrameStateDump::Line("  draw mesh, its first vertices:" + first);
    std::string odd_inputs = "  draw mesh, inputs that are no ordinary numbers:";
    bool any_odd = false;
    for (u32 attribute = 0; attribute < 12; attribute++) {
        if (infinite_inputs[attribute] != 0 || nan_inputs[attribute] != 0) {
            odd_inputs += fmt::format(" a{}: {} infinite, {} not numbers;", attribute,
                                      infinite_inputs[attribute], nan_inputs[attribute]);
            any_odd = true;
        }
    }
    for (u32 i = 0; i < 96; i++) {
        const auto& value = vs_setup.uniforms.f[i];
        for (u32 component = 0; component < 4; component++) {
            const f32 number = value[component].ToFloat32();
            if (number != number || std::abs(number) > 3.0e38f) {
                odd_inputs +=
                    fmt::format(" c{}=({},{},{},{});", i, value.x.ToFloat32(), value.y.ToFloat32(),
                                value.z.ToFloat32(), value.w.ToFloat32());
                any_odd = true;
                break;
            }
        }
    }
    if (!any_odd) {
        odd_inputs += " none";
    }
    odd_inputs += odd_vertex;
    odd_inputs += "; largest ordinary value of each attribute:";
    for (u32 attribute = 0; attribute < pipeline.vertex_attributes.GetNumTotalAttributes();
         attribute++) {
        odd_inputs += fmt::format(" a{} {:.4g}", attribute, largest_input[attribute]);
    }
    VideoCore::FrameStateDump::Line(std::move(odd_inputs));
    std::string uniforms = "  draw uniforms: bools";
    for (u32 i = 0; i < 16; i++) {
        uniforms += vs_setup.uniforms.b[i] ? '1' : '0';
    }
    for (u32 i = 0; i < 4; i++) {
        const auto& value = vs_setup.uniforms.i[i];
        uniforms += fmt::format(" i{}=({},{},{},{})", i, value.x, value.y, value.z, value.w);
    }
    u32 shown = 0;
    for (u32 i = 0; i < 96; i++) {
        const auto& value = vs_setup.uniforms.f[i];
        // All of the last ones, where games keep constants, and the others while there is room
        if (i < 88 && shown >= 64) {
            continue;
        }
        if (value.x.ToFloat32() != 0.f || value.y.ToFloat32() != 0.f ||
            value.z.ToFloat32() != 0.f || value.w.ToFloat32() != 0.f) {
            uniforms += fmt::format(" c{}=({:.3f},{:.3f},{:.3f},{:.3f})", i, value.x.ToFloat32(),
                                    value.y.ToFloat32(), value.z.ToFloat32(), value.w.ToFloat32());
            shown++;
        }
    }
    VideoCore::FrameStateDump::Line(std::move(uniforms));
}

void DumpSmallDraw(PicaCore& pica, Memory::MemorySystem& memory, ShaderEngine& shader_engine,
                   bool is_indexed) {
    const auto& regs = pica.regs;
    auto& vs_setup = pica.vs_setup;
    auto& input_default_attributes = pica.input_default_attributes;
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || count == 0) {
        return;
    }
    if (count > PicaCore::MAX_COVER_VERTICES) {
        DumpMeshDraw(pica, memory, shader_engine, is_indexed);
        return;
    }
    // Of a mesh only where its vertices end up
    const bool whole = count <= 6;
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    shader_engine.SetupBatch(vs_setup, regs.internal.vs.main_offset);

    const auto& rasterizer = regs.internal.rasterizer;
    const f32 width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32() * 2.f;
    const f32 height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32() * 2.f;
    std::string text =
        whole ? "  draw vertices (pixel in the target; texture coordinates 0, 1, 2; colour; depth):"
              : "  draw vertices (pixel in the target; depth):";
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        shader_engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        const f32 x = (shaded.pos.x.ToFloat32() / w + 1.f) * width / 2.f +
                      static_cast<f32>(rasterizer.viewport_corner.x);
        const f32 y = (shaded.pos.y.ToFloat32() / w + 1.f) * height / 2.f +
                      static_cast<f32>(rasterizer.viewport_corner.y);
        if (!whole) {
            text += fmt::format(" [{:.2f},{:.2f}; {:.4f}]", x, y, shaded.pos.z.ToFloat32() / w);
            continue;
        }
        text += fmt::format(
            " [{:.2f},{:.2f}; {:.4f},{:.4f}; {:.4f},{:.4f}; {:.4f},{:.4f}; "
            "{:.3f},{:.3f},{:.3f},{:.3f}; {:.6f}]",
            x, y, shaded.tc0.x.ToFloat32(), shaded.tc0.y.ToFloat32(), shaded.tc1.x.ToFloat32(),
            shaded.tc1.y.ToFloat32(), shaded.tc2.x.ToFloat32(), shaded.tc2.y.ToFloat32(),
            shaded.color.x.ToFloat32(), shaded.color.y.ToFloat32(), shaded.color.z.ToFloat32(),
            shaded.color.w.ToFloat32(), shaded.pos.z.ToFloat32() / w);
    }
    VideoCore::FrameStateDump::Line(std::move(text));
    if (!whole) {
        return;
    }
    // What went into the shader: the vertices as loaded (which of them, and their first
    // attributes) and the float uniforms that are not zero. Tells a draw whose data is wrong
    // from one whose constants are.
    std::string inputs =
        fmt::format("  draw inputs: base {:08X} indices at {:08X} ({} bytes each) loaders",
                    base_address, base_address + index_info.offset, index_u16 ? 2 : 1);
    for (const auto& attribute_loader : pipeline.vertex_attributes.attribute_loaders) {
        if (attribute_loader.component_count != 0 && attribute_loader.byte_count != 0) {
            inputs += fmt::format(" +{:X}/{}", attribute_loader.data_offset.Value(),
                                  attribute_loader.byte_count.Value());
        }
    }
    inputs += " |";
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        inputs += fmt::format(" #{}", vertex);
        for (u32 attribute = 0; attribute < 3; attribute++) {
            inputs += fmt::format("({:.3f},{:.3f},{:.3f},{:.3f})", input[attribute].x.ToFloat32(),
                                  input[attribute].y.ToFloat32(), input[attribute].z.ToFloat32(),
                                  input[attribute].w.ToFloat32());
        }
    }
    VideoCore::FrameStateDump::Line(std::move(inputs));
    std::string uniforms = "  draw uniforms:";
    u32 shown = 0;
    for (u32 i = 0; i < 96 && shown < 48; i++) {
        const auto& value = vs_setup.uniforms.f[i];
        if (value.x.ToFloat32() != 0.f || value.y.ToFloat32() != 0.f ||
            value.z.ToFloat32() != 0.f || value.w.ToFloat32() != 0.f) {
            uniforms += fmt::format(" c{}=({:.3f},{:.3f},{:.3f},{:.3f})", i, value.x.ToFloat32(),
                                    value.y.ToFloat32(), value.z.ToFloat32(), value.w.ToFloat32());
            shown++;
        }
    }
    VideoCore::FrameStateDump::Line(std::move(uniforms));
}

} // namespace PicaDebug
#endif

} // namespace Pica
