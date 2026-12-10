// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// What a shader program reads and what can make a difference to what it puts out, found by
// following its code. Part of PicaCore (pica_core.h).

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
#include "video_core/pica/used_of_light.h"
#include "video_core/pica/vertex_loader.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/shader/debug_data.h"
#include "video_core/shader/shader.h"
#include "video_core/shader/shader_interpreter.h"
#include "video_core/work_rules.h"

namespace Pica {

using namespace DebugUtils;

u64 ProgramAnalysis::RunnableHash(ShaderSetup& setup, u32 main) {
    const u64 key =
        Common::HashCombine(setup.GetProgramCodeHash(), setup.GetSwizzleDataHash(), u64{main});
    auto& [known, hash] = runnable_hashes[(key * 0x9E3779B97F4A7C15ull) >> 56];
    if (known == key) {
        return hash;
    }
    const auto& code = setup.GetProgramCode();
    const auto& swizzles = setup.GetSwizzleData();
    const u32 size = static_cast<u32>(code.size());
    // Everything that can be reached, whichever way the branches go
    std::vector<bool> seen(size);
    std::vector<std::pair<u32, u32>> stretches{{main, size}};
    while (!stretches.empty()) {
        auto [at, end] = stretches.back();
        stretches.pop_back();
        for (; at < end && at < size; at++) {
            const u32 word = code[at];
            const u32 opcode = word >> 26;
            const bool was_seen = seen[at];
            seen[at] = true;
            if (opcode == 0x22) {
                // END
                break;
            }
            if (was_seen) {
                continue;
            }
            const u32 dest = (word >> 10) & 0xFFF;
            const u32 count = word & 0xFF;
            switch (opcode) {
            case 0x24: // CALL
            case 0x25: // CALLC
            case 0x26: // CALLU
                stretches.emplace_back(dest, dest + count);
                break;
            case 0x27: // IFU
            case 0x28: // IFC
                // The part for the other case, and what follows both, which the part gone
                // through here may not come to
                stretches.emplace_back(dest, dest + count);
                stretches.emplace_back(dest + count, end);
                break;
            case 0x29: // LOOP
                stretches.emplace_back(dest + 1, end);
                break;
            case 0x2C: // JMPC
            case 0x2D: // JMPU
                stretches.emplace_back(dest, size);
                break;
            default:
                break;
            }
        }
    }
    u64 result = 0;
    for (u32 at = 0; at < size; at++) {
        if (!seen[at]) {
            continue;
        }
        const u32 word = code[at];
        const u32 opcode = word >> 26;
        result = Common::HashCombine(result, (u64{at} << 32) | word);
        if (opcode < 0x20 || opcode > 0x2D) {
            // Not one that only controls the flow: it has operands
            const u32 pattern = opcode >= 0x30 ? word & 0x1F : word & 0x7F;
            result = Common::HashCombine(result, u64{swizzles[pattern]});
        }
    }
    known = key;
    hash = result;
    return result;
}

bool ProgramAnalysis::WalkUniformsRead(std::span<const u32> code, u32 main, u32 bools,
                                       bool by_bools, UniformSet& set, bool& indexed_read,
                                       u32& ints_read) {
    set = {};
    indexed_read = false;
    // (The int uniforms a loop that is reached counts by, a bit for each)
    ints_read = 0;
    const u32 size = static_cast<u32>(code.size());
    std::vector<bool> seen(size);
    u64 steps = 0;
    // Stretches of the program still to go through: from, up to
    std::vector<std::pair<u32, u32>> stretches{{main, size}};
    while (!stretches.empty()) {
        auto [at, end] = stretches.back();
        stretches.pop_back();
        for (; at < end && at < size; at++) {
            if (++steps > u64{size} * 64) {
                return false;
            }
            const u32 word = code[at];
            const u32 opcode = word >> 26;
            if (opcode == 0x22) {
                // END
                break;
            }
            const bool was_seen = seen[at];
            seen[at] = true;
            if (opcode >= 0x20 && opcode <= 0x2D) {
                // Flow. What a call or a jump leads to is gone through as well; what an IF or a
                // LOOP covers follows it and is gone through anyway, but for an IF on a bool
                // uniform, of which only one part runs.
                const u32 dest = (word >> 10) & 0xFFF;
                const u32 count = word & 0xFF;
                const bool on = ((bools >> ((word >> 22) & 0xF)) & 1) != 0;
                bool leaves = false;
                switch (opcode) {
                case 0x24: // CALL
                case 0x25: // CALLC
                    if (!was_seen) {
                        stretches.emplace_back(dest, dest + count);
                    }
                    break;
                case 0x26: // CALLU
                    if ((on || !by_bools) && !was_seen) {
                        stretches.emplace_back(dest, dest + count);
                    }
                    break;
                case 0x27: // IFU: from here to dest if it is on, the count from dest if not
                    if (by_bools && dest > at) {
                        if (on) {
                            stretches.emplace_back(dest + count, end);
                            end = dest;
                        } else {
                            at = dest - 1;
                        }
                    }
                    break;
                case 0x29: // LOOP: counts by an int uniform
                    ints_read |= 1u << ((word >> 22) & 3);
                    break;
                case 0x2C: // JMPC
                    if (!was_seen) {
                        stretches.emplace_back(dest, size);
                    }
                    break;
                case 0x2D: { // JMPU: taken if the bool is what the count's lowest bit asks
                    const bool taken = on == ((count & 1) == 0);
                    if ((taken || !by_bools) && !was_seen) {
                        stretches.emplace_back(dest, size);
                    }
                    leaves = by_bools && taken;
                    break;
                }
                default:
                    break;
                }
                if (leaves) {
                    break;
                }
                continue;
            }
            if (was_seen) {
                continue;
            }
            // The operand that can be a float uniform, and whether it is indexed
            u32 reg = 0;
            u32 indexed = 0;
            if (opcode >= 0x38) {
                // MAD
                reg = (word >> 10) & 0x7F;
                indexed = (word >> 22) & 3;
            } else if (opcode >= 0x30) {
                // MADI
                reg = (word >> 5) & 0x7F;
                indexed = (word >> 22) & 3;
            } else if (opcode >= 0x18 && opcode <= 0x1B) {
                // The instructions with the operands the other way round
                reg = (word >> 7) & 0x7F;
                indexed = (word >> 19) & 3;
            } else {
                reg = (word >> 12) & 0x7F;
                indexed = (word >> 19) & 3;
            }
            if (reg < 0x20) {
                continue;
            }
            if (indexed != 0) {
                indexed_read = true;
                continue;
            }
            const u32 i = reg - 0x20;
            set[i / 64] |= u64{1} << (i % 64);
        }
    }
    return true;
}

const ProgramAnalysis::UniformSet& ProgramAnalysis::FloatUniformsRead(ShaderSetup& vs_setup,
                                                                      u32 main) {
    // The shader's bool uniforms decide which of its branches run: a game has one program
    // serve many kinds of draw, and switches parts of it on and off with them. The part that
    // is off may read uniforms the game does not set for this kind of draw at all, which hold
    // what another draw left there (New Super Mario Bros. 2: the first draws of each eye's run
    // would read uniform 14 on a branch they do not take, and it is not the same before the
    // two runs). So what is read is found for the bool uniforms as they are.
    u32 bools = 0;
    for (u32 i = 0; i < vs_setup.uniforms.b.size(); i++) {
        bools |= (vs_setup.uniforms.b[i] ? 1u : 0u) << i;
    }
    const u64 key =
        Common::HashCombine(RunnableHash(vs_setup, main), u64{main} | (u64{bools} << 32));
    for (std::size_t i = 0; i < uniforms_read.size(); i++) {
        if (uniforms_read[i].first == key) {
            last_int_uniforms_read = int_uniforms_read[i];
            return uniforms_read[i].second;
        }
    }
    // An indexed read picks from a table (the bones of a skinned model). How far into it is
    // not known here, and what lies beyond a model's own bones is what other models left
    // there: tables are not compared.
    UniformSet set{};
    bool indexed = false;
    u32 ints = 0;
    if (!WalkUniformsRead(vs_setup.GetProgramCode(), main, bools, true, set, indexed, ints) &&
        !WalkUniformsRead(vs_setup.GetProgramCode(), main, bools, false, set, indexed, ints)) {
        // (Not gone through to the end: every int uniform may count a loop)
        ints = 0xF;
    }
    if (uniforms_read.size() >= Thresholds::UNIFORMS_READ_CAP) {
        uniforms_read.clear();
        int_uniforms_read.clear();
    }
    int_uniforms_read.push_back(static_cast<u8>(ints));
    last_int_uniforms_read = static_cast<u8>(ints);
    return uniforms_read.emplace_back(key, set).second;
}

u32 ProgramAnalysis::IntUniformsRead(ShaderSetup& vs_setup, u32 main) {
    FloatUniformsRead(vs_setup, main);
    return last_int_uniforms_read;
}

namespace {

/// What a value in a shader register depends on: which float uniforms, and whether the
/// vertex's own data
struct Taint {
    static constexpr u64 VERTEX = u64{1} << 63;
    u64 low{};
    /// Uniforms 64 to 95 in the low bits, the vertex in the top one
    u64 high{};

    static Taint Uniform(u32 index) {
        Taint taint;
        (index < 64 ? taint.low : taint.high) = u64{1} << (index % 64);
        return taint;
    }
    static Taint Vertex() {
        Taint taint;
        taint.high = VERTEX;
        return taint;
    }
    bool OfVertex() const {
        return (high & VERTEX) != 0;
    }
    Taint& operator|=(const Taint& other) {
        low |= other.low;
        high |= other.high;
        return *this;
    }
    friend Taint operator|(Taint a, const Taint& b) {
        return a |= b;
    }
};
using Taint4 = std::array<Taint, 4>;

/// What every register of a vertex shader depends on at one point of its run
struct TaintState {
    std::array<Taint4, 16> temporary{};
    std::array<Taint4, 16> output{};
    std::array<Taint, 2> condition{};
    std::array<Taint, 2> address{};

    /// Either this or the other: a register depends on what it depends on in one of them
    void Join(const TaintState& other) {
        for (std::size_t reg = 0; reg < temporary.size(); reg++) {
            for (std::size_t i = 0; i < 4; i++) {
                temporary[reg][i] |= other.temporary[reg][i];
                output[reg][i] |= other.output[reg][i];
            }
        }
        for (std::size_t i = 0; i < 2; i++) {
            condition[i] |= other.condition[i];
            address[i] |= other.address[i];
        }
    }
};

} // Anonymous namespace

const ProgramAnalysis::UniformsThatMatter* ProgramAnalysis::FloatUniformsThatMatter(
    const RegsInternal& regs, ShaderSetup& vs_setup, ShaderEngine& interpreter) {
    using nihstro::Instruction;
    using nihstro::OpCode;
    using nihstro::RegisterType;
    using nihstro::SourceRegister;
    using nihstro::SwizzlePattern;
    using Record = Shader::DebugDataRecord;

    const u32 main = regs.vs.main_offset;
    const auto& uniforms = vs_setup.uniforms;
    u32 bools = 0;
    for (u32 i = 0; i < uniforms.b.size(); i++) {
        bools |= (uniforms.b[i] ? 1u : 0u) << i;
    }
    // The program, where it begins, and what else decides its way besides float uniforms
    // (and what decides which of its outputs the fragments are made of, see the end)
    const u64 key = Common::HashCombine(
        RunnableHash(vs_setup, main), u64{main} | (u64{bools} << 32),
        Common::ComputeHash64(&uniforms.i, sizeof(uniforms.i)), u64{regs.vs.output_mask},
        Common::ComputeHash64(&regs.reg_array[0x4F], 8 * sizeof(u32)),
        u64{regs.reg_array[0x80]} | (u64{regs.lighting.disable} << 32));
    const auto values_of = [&](const UniformSet& set) {
        u64 hash = 0;
        for (u32 i = 0; i < uniforms.f.size(); i++) {
            if ((set[i / 64] >> (i % 64) & 1) != 0) {
                hash = Common::HashCombine(
                    hash, Common::ComputeHash64(&uniforms.f[i], sizeof(uniforms.f[i])));
            }
        }
        return hash;
    };
    // A program has a result for each set of values of the uniforms its way depends on (a
    // few: what a game has differ from model to model). Most results of one program go by
    // the same uniforms, so their values are hashed once.
    {
        const UniformSet* hashed = nullptr;
        u64 hash = 0;
        for (const UniformsThatMatter& entry : uniforms_that_matter) {
            if (entry.key != key) {
                continue;
            }
            if (hashed == nullptr || *hashed != entry.control) {
                hashed = &entry.control;
                hash = values_of(entry.control);
            }
            if (entry.control_values == hash) {
                return entry.known ? &entry : nullptr;
            }
        }
    }

    // One run of the program, on a vertex of nothing but zeroes, with every instruction it
    // came by noted. What each register depends on is then followed along that run.
    //
    // A branch that depends only on uniforms goes the same way for every vertex, and for
    // other values of the other uniforms: those it depends on are kept with what they held
    // and count among those that matter. A branch that depends on the vertex goes the other
    // way for other vertices: the side this run did not take is gone through as well, if it
    // is plain arithmetic, and where the two sides meet a register depends on what it
    // depends on in either. Anything else that depends on the vertex, and nothing is told.
    //
    // A product with a uniform that holds zero is zero whatever the other factor is (on the
    // console also for an infinite one; not for one that is not a number, which a shader
    // gets from nothing a game gives it), and so depends on that uniform being zero and on
    // nothing else. That is how a game switches a part of its shader off: New Super Mario
    // Bros. 2 moves every vertex sideways for its eye by a term that ends in a product with
    // the depth of the 3D effect, and with that at nothing the uniform the term begins with
    // is not even set for the left eye.
    //
    // A table read at a place the vertex picks (the bones of a skinned model) is not
    // followed into, as in FloatUniformsRead.
    interpreter.SetupBatch(vs_setup, main);
    AttributeBuffer nothing;
    nothing.fill(Common::Vec4<f24>::AssignToAll(f24::Zero()));
    const auto trace = static_cast<const Shader::InterpreterEngine&>(interpreter)
                           .ProduceDebugInfo(vs_setup, nothing, regs.vs);
    const auto& code = vs_setup.GetProgramCode();
    const auto& swizzles = vs_setup.GetSwizzleData();

    TaintState state;
    std::array<s32, 2> address_value{};
    Common::Vec4<u8> loop{};
    // The uniforms that pin the way this run went and what it found (the branches that depend
    // on uniforms alone, the factors that are zero, where tables are read): with other values
    // in them another run has to be followed. And those a branch depends on together with
    // the vertex: both of its sides are followed, so they pin nothing, but which side a
    // vertex takes depends on them.
    Taint control;
    Taint influence;
    // What a reciprocal is taken of: there the sign of a zero is the sign of an infinity
    Taint reciprocal;
    bool known = true;
    // While the side of a branch that the run did not take is gone through: an address
    // register that is set there holds a value this run does not have. That is no matter
    // where the vertex picks it (what is read through it is a table that is not followed
    // into); anything else read through it cannot be told.
    bool other_side = false;
    std::array<bool, 2> address_unknown{};

    struct Source {
        Taint4 taints{};
        /// A float uniform read at its own place, and which
        bool uniform{};
        u32 index{};
    };
    const auto is_zero = [&](const Source& from, u32 component) {
        return from.uniform && uniforms.f[from.index][component].ToFloat32() == 0.f;
    };
    // What one arithmetic instruction makes of what the registers depend on
    const auto apply = [&](const Instruction& instr, TaintState& on) {
        const auto source = [&](const SourceRegister& reg, u32 address_index) {
            Source from;
            const u32 index = static_cast<u32>(reg.GetIndex());
            switch (reg.GetRegisterType()) {
            case RegisterType::Input:
                from.taints.fill(Taint::Vertex());
                break;
            case RegisterType::Temporary:
                from.taints = on.temporary[index % on.temporary.size()];
                break;
            case RegisterType::FloatUniform: {
                Taint whole;
                if (address_index == 0) {
                    if (index < 96) {
                        whole = Taint::Uniform(index);
                        from.uniform = true;
                        from.index = index;
                    }
                } else if (address_index == 3) {
                    // By the loop's counter: one of the registers the loop goes through
                    for (u32 turn = 0; turn <= loop.x; turn++) {
                        s32 offset = static_cast<s32>(loop.y) + static_cast<s32>(turn * loop.z);
                        if (offset > 127) {
                            offset = 0;
                        }
                        const u32 at = (index + static_cast<u32>(offset)) & 0x7F;
                        if (at < 96) {
                            whole |= Taint::Uniform(at);
                        }
                    }
                } else if (!on.address[address_index - 1].OfVertex()) {
                    if (address_unknown[address_index - 1]) {
                        known = false;
                    }
                    s32 offset = address_value[address_index - 1];
                    if (offset < -128 || offset > 127) {
                        offset = 0;
                    }
                    const u32 at = (index + static_cast<u32>(offset)) & 0x7F;
                    if (at < 96) {
                        whole = Taint::Uniform(at);
                    }
                    // (Where it reads depends on what the address was worked out from)
                    whole |= on.address[address_index - 1];
                    control |= on.address[address_index - 1];
                }
                from.taints.fill(whole);
                break;
            }
            default:
                break;
            }
            return from;
        };
        const auto destination = [&](const nihstro::DestRegister& reg) -> Taint4* {
            if (reg < 0x10) {
                return &on.output[reg.GetIndex() % on.output.size()];
            }
            if (reg < 0x20) {
                return &on.temporary[reg.GetIndex() % on.temporary.size()];
            }
            return nullptr;
        };
        const OpCode opcode = instr.opcode.Value();
        if (opcode.GetInfo().type == OpCode::Type::MultiplyAdd) {
            const SwizzlePattern swizzle = {swizzles[instr.mad.operand_desc_id]};
            const bool inverted = opcode.EffectiveOpCode() == OpCode::Id::MADI;
            const Source s1 = source(instr.mad.GetSrc1(inverted), 0);
            const Source s2 = source(instr.mad.GetSrc2(inverted),
                                     inverted ? 0 : instr.mad.address_register_index);
            const Source s3 = source(instr.mad.GetSrc3(inverted),
                                     inverted ? instr.mad.address_register_index : 0);
            const std::array<u32, 4> pick1 = {static_cast<u32>(swizzle.src1_selector_0.Value()),
                                              static_cast<u32>(swizzle.src1_selector_1.Value()),
                                              static_cast<u32>(swizzle.src1_selector_2.Value()),
                                              static_cast<u32>(swizzle.src1_selector_3.Value())};
            const std::array<u32, 4> pick2 = {static_cast<u32>(swizzle.src2_selector_0.Value()),
                                              static_cast<u32>(swizzle.src2_selector_1.Value()),
                                              static_cast<u32>(swizzle.src2_selector_2.Value()),
                                              static_cast<u32>(swizzle.src2_selector_3.Value())};
            const std::array<u32, 4> pick3 = {static_cast<u32>(swizzle.src3_selector_0.Value()),
                                              static_cast<u32>(swizzle.src3_selector_1.Value()),
                                              static_cast<u32>(swizzle.src3_selector_2.Value()),
                                              static_cast<u32>(swizzle.src3_selector_3.Value())};
            if (Taint4* const into = destination(instr.mad.dest.Value())) {
                for (u32 i = 0; i < 4; i++) {
                    if (!swizzle.DestComponentEnabled(i)) {
                        continue;
                    }
                    Taint product = s1.taints[pick1[i]] | s2.taints[pick2[i]];
                    for (const auto& [factor, component] :
                         {std::pair{&s1, pick1[i]}, std::pair{&s2, pick2[i]}}) {
                        if (is_zero(*factor, component)) {
                            product = Taint::Uniform(factor->index);
                            control |= product;
                        }
                    }
                    (*into)[i] = product | s3.taints[pick3[i]];
                }
            }
            return;
        }
        const SwizzlePattern swizzle = {swizzles[instr.common.operand_desc_id]};
        const bool inverted = (opcode.GetInfo().subtype & OpCode::Info::SrcInversed) != 0;
        const Source s1 = source(instr.common.GetSrc1(inverted),
                                 inverted ? 0 : instr.common.address_register_index);
        const Source s2 = source(instr.common.GetSrc2(inverted),
                                 inverted ? instr.common.address_register_index : 0);
        const std::array<u32, 4> pick1 = {static_cast<u32>(swizzle.src1_selector_0.Value()),
                                          static_cast<u32>(swizzle.src1_selector_1.Value()),
                                          static_cast<u32>(swizzle.src1_selector_2.Value()),
                                          static_cast<u32>(swizzle.src1_selector_3.Value())};
        const std::array<u32, 4> pick2 = {static_cast<u32>(swizzle.src2_selector_0.Value()),
                                          static_cast<u32>(swizzle.src2_selector_1.Value()),
                                          static_cast<u32>(swizzle.src2_selector_2.Value()),
                                          static_cast<u32>(swizzle.src2_selector_3.Value())};
        Taint4 a{};
        Taint4 b{};
        for (u32 i = 0; i < 4; i++) {
            a[i] = s1.taints[pick1[i]];
            b[i] = s2.taints[pick2[i]];
        }
        Taint4 result{};
        switch (opcode.EffectiveOpCode()) {
        case OpCode::Id::CMP:
            on.condition[0] = a[0] | b[0];
            on.condition[1] = a[1] | b[1];
            return;
        case OpCode::Id::MOVA:
            for (u32 i = 0; i < 2; i++) {
                if (swizzle.DestComponentEnabled(i)) {
                    on.address[i] = a[i];
                    address_unknown[i] = other_side;
                }
            }
            return;
        case OpCode::Id::MUL:
            for (u32 i = 0; i < 4; i++) {
                result[i] = a[i] | b[i];
                for (const auto& [factor, component] :
                     {std::pair{&s1, pick1[i]}, std::pair{&s2, pick2[i]}}) {
                    if (is_zero(*factor, component)) {
                        result[i] = Taint::Uniform(factor->index);
                        control |= result[i];
                    }
                }
            }
            break;
        case OpCode::Id::ADD:
        case OpCode::Id::MAX:
        case OpCode::Id::MIN:
        case OpCode::Id::SGE:
        case OpCode::Id::SGEI:
        case OpCode::Id::SLT:
        case OpCode::Id::SLTI:
            for (u32 i = 0; i < 4; i++) {
                result[i] = a[i] | b[i];
            }
            break;
        case OpCode::Id::MOV:
        case OpCode::Id::FLR:
            result = a;
            break;
        case OpCode::Id::RCP:
        case OpCode::Id::RSQ:
            reciprocal |= a[0];
            result.fill(a[0]);
            break;
        case OpCode::Id::EX2:
        case OpCode::Id::LG2:
            result.fill(a[0]);
            break;
        case OpCode::Id::DP3:
            result.fill(a[0] | a[1] | a[2] | b[0] | b[1] | b[2]);
            break;
        default:
            // DP4, DPH and whatever else: by all of both
            result.fill(a[0] | a[1] | a[2] | a[3] | b[0] | b[1] | b[2] | b[3]);
            break;
        }
        if (Taint4* const into = destination(instr.common.dest.Value())) {
            for (u32 i = 0; i < 4; i++) {
                if (swizzle.DestComponentEnabled(i)) {
                    (*into)[i] = result[i];
                }
            }
        }
    };
    const auto is_arithmetic = [](const Instruction& instr) {
        const auto type = instr.opcode.Value().GetInfo().type;
        return type == OpCode::Type::Arithmetic || type == OpCode::Type::MultiplyAdd;
    };

    // Where the two sides of a branch that depends on the vertex meet again, and what the
    // registers depend on if the side this run did not take is taken
    struct Meeting {
        u32 at;
        TaintState other;
    };
    std::vector<Meeting> meetings;

    for (const Record& record : trace.records) {
        if (!known) {
            break;
        }
        if ((record.mask & Record::CUR_INSTR) == 0 || record.instruction_offset >= code.size()) {
            continue;
        }
        const u32 pc = record.instruction_offset;
        std::erase_if(meetings, [&](const Meeting& meeting) {
            if (meeting.at != pc) {
                return false;
            }
            state.Join(meeting.other);
            return true;
        });
        Instruction instr{};
        instr.hex = code[pc];
        const OpCode opcode = instr.opcode.Value();
        if (is_arithmetic(instr)) {
            apply(instr, state);
            if (opcode.EffectiveOpCode() == OpCode::Id::MOVA &&
                (record.mask & Record::ADDR_REG_OUT) != 0) {
                address_value = {record.address_registers[0], record.address_registers[1]};
            }
            continue;
        }
        switch (opcode.EffectiveOpCode()) {
        case OpCode::Id::IFC:
        case OpCode::Id::JMPC:
        case OpCode::Id::CALLC:
        case OpCode::Id::BREAKC: {
            using Op = Instruction::FlowControlType::Op;
            const auto& flow = instr.flow_control;
            const Taint by = flow.op == Op::JustX   ? state.condition[0]
                             : flow.op == Op::JustY ? state.condition[1]
                                                    : state.condition[0] | state.condition[1];
            if (!by.OfVertex()) {
                control |= by;
                break;
            }
            influence |= by;
            if ((record.mask & Record::COND_CMP_IN) == 0) {
                known = false;
                break;
            }
            const bool x = flow.refx.Value() == record.cond_cmp[0];
            const bool y = flow.refy.Value() == record.cond_cmp[1];
            const bool taken = flow.op == Op::Or      ? x || y
                               : flow.op == Op::And   ? x && y
                               : flow.op == Op::JustX ? x
                                                      : y;
            const u32 dest = flow.dest_offset;
            const u32 count = flow.num_instructions;
            // The side that was not run, from and up to, and where the run goes on after
            u32 from = 0;
            u32 to = 0;
            u32 meet = 0;
            switch (opcode.EffectiveOpCode()) {
            case OpCode::Id::IFC:
                meet = dest + count;
                from = taken ? dest : pc + 1;
                to = taken ? dest + count : dest;
                break;
            case OpCode::Id::JMPC:
                known = dest > pc;
                meet = dest;
                from = pc + 1;
                to = taken ? dest : pc + 1;
                break;
            case OpCode::Id::CALLC:
                meet = pc + 1;
                from = dest;
                to = taken ? dest : dest + count;
                break;
            default:
                known = false;
                break;
            }
            if (!known || to > code.size()) {
                known = false;
                break;
            }
            Meeting meeting{meet, state};
            other_side = true;
            for (u32 at = from; at < to && known; at++) {
                Instruction there{};
                there.hex = code[at];
                if (there.opcode.Value().EffectiveOpCode() == OpCode::Id::NOP) {
                    continue;
                }
                if (!is_arithmetic(there)) {
                    known = false;
                    break;
                }
                apply(there, meeting.other);
            }
            other_side = false;
            // (Where the sides meet the registers may hold either side's addresses: one that
            // was set on the other side stays unknown for what follows, unless the vertex
            // picks it)
            meetings.push_back(std::move(meeting));
            break;
        }
        case OpCode::Id::LOOP:
            if ((record.mask & Record::LOOP_INT_IN) != 0) {
                loop = record.loop_int;
            }
            break;
        default:
            break;
        }
    }
    // (The program ended before two sides met)
    for (const Meeting& meeting : meetings) {
        state.Join(meeting.other);
    }

    // What matters of what the program puts out is what the fragments are made of. A program
    // made for many kinds of draw puts out texture coordinates for three textures and what
    // lighting needs, from uniforms the game sets only for a draw that has those textures or
    // is lit: the output map says what each component is, and the registers which of them a
    // fragment of this draw is given.
    const auto& config = regs.texturing.main_config;
    const bool lit = !regs.lighting.disable;
    const bool procedural = config.texture3_enable != 0;
    const std::array<bool, 3> coordinates = {
        config.texture0_enable != 0 || (procedural && config.texture3_coordinates == 0),
        config.texture1_enable != 0 ||
            (config.texture2_enable != 0 && config.texture2_use_coord1 != 0) ||
            (procedural && config.texture3_coordinates == 1),
        (config.texture2_enable != 0 && config.texture2_use_coord1 == 0) ||
            (procedural && config.texture3_coordinates == 2),
    };
    const auto fragments_use = [&](u32 meaning) {
        using Semantic = RasterizerRegs::VSOutputAttributes::Semantic;
        switch (meaning) {
        case Semantic::QUATERNION_X:
        case Semantic::QUATERNION_Y:
        case Semantic::QUATERNION_Z:
        case Semantic::QUATERNION_W:
        case Semantic::VIEW_X:
        case Semantic::VIEW_Y:
        case Semantic::VIEW_Z:
            return lit;
        case Semantic::TEXCOORD0_U:
        case Semantic::TEXCOORD0_V:
        case Semantic::TEXCOORD0_W:
            return coordinates[0];
        case Semantic::TEXCOORD1_U:
        case Semantic::TEXCOORD1_V:
            return coordinates[1];
        case Semantic::TEXCOORD2_U:
        case Semantic::TEXCOORD2_V:
            return coordinates[2];
        default:
            // Position and colour, and whatever is not known here; a component that is
            // mapped to nothing goes nowhere
            return meaning <= Semantic::TEXCOORD2_V;
        }
    };
    Taint matter = control | influence;
    const u32 outputs_on = regs.vs.output_mask;
    const u32 mapped = std::min<u32>(regs.rasterizer.vs_output_total, 7);
    u32 slot = 0;
    for (u32 reg = 0; reg < state.output.size(); reg++) {
        if ((outputs_on >> reg & 1) == 0) {
            continue;
        }
        // (The outputs that are switched on are taken in their order by the map's entries)
        if (slot < mapped) {
            const auto& map = regs.rasterizer.vs_output_attributes[slot];
            const std::array<u32, 4> meanings = {map.map_x, map.map_y, map.map_z, map.map_w};
            for (u32 i = 0; i < 4; i++) {
                if (fragments_use(meanings[i])) {
                    matter |= state.output[reg][i];
                }
            }
        }
        slot++;
    }
    if (uniforms_that_matter.size() >= Thresholds::UNIFORMS_MATTER_CAP) {
        uniforms_that_matter.clear();
    }
    UniformsThatMatter& entry = uniforms_that_matter.emplace_back();
    entry.key = key;
    entry.control = {control.low, control.high & ~Taint::VERTEX};
    entry.control_values = values_of(entry.control);
    entry.known = known;
    entry.matter = {matter.low, matter.high & ~Taint::VERTEX};
    entry.zero_sign = {reciprocal.low, reciprocal.high & ~Taint::VERTEX};

    // What was found, for whoever asks why two draws did not compare alike
    static std::atomic<u32> told{};
    if ((Common::TraceMarkers::Experiments3() & Common::TraceMarkers::ExplainScenePasses) != 0 &&
        told.fetch_add(1, std::memory_order_relaxed) < 40) {
        const auto list = [](Taint taint) {
            std::string text;
            for (u32 i = 0; i < 96; i++) {
                if (((i < 64 ? taint.low : taint.high) >> (i % 64) & 1) != 0) {
                    text += fmt::format("{}{}", text.empty() ? "" : " ", i);
                }
            }
            return (text.empty() ? std::string{"none"} : text) +
                   (taint.OfVertex() ? " and the vertex" : "");
        };
        std::string by_output;
        for (u32 reg = 0; reg < state.output.size(); reg++) {
            if ((outputs_on >> reg & 1) == 0) {
                continue;
            }
            Taint all;
            for (const Taint& taint : state.output[reg]) {
                all |= taint;
            }
            by_output += fmt::format("; o{} by {}", reg, list(all));
        }
        // The run itself, once for each program and set of bool uniforms: place, instruction
        // and operand pattern of each instruction it came by, to be read with a disassembler
        static std::array<u64, 8> runs_told{};
        static std::atomic<u32> runs{};
        const u64 run_key =
            Common::HashCombine(vs_setup.GetProgramCodeHash(), u64{main}, u64{bools});
        if (std::ranges::find(runs_told, run_key) == runs_told.end() && runs.load() < 8) {
            runs_told[runs.fetch_add(1) % runs_told.size()] = run_key;
            std::string words;
            for (const Record& record : trace.records) {
                if ((record.mask & Record::CUR_INSTR) == 0 ||
                    record.instruction_offset >= code.size()) {
                    continue;
                }
                const u32 word = code[record.instruction_offset];
                const u32 pattern = (word >> 26) >= 0x30 ? word & 0x1F : word & 0x7F;
                words += fmt::format(" {:03X}:{:08X}:{:08X}", record.instruction_offset, word,
                                     swizzles[pattern]);
            }
            LOG_INFO(HW_GPU, "Vertex shader {:016X} from {:X}, bool uniforms {:04X}, its run:{}",
                     vs_setup.GetProgramCodeHash(), main, bools, words);
        }
        const UniformSet& read = FloatUniformsRead(vs_setup, main);
        LOG_INFO(HW_GPU,
                 "Vertex shader {:016X} from {:X}, bool uniforms {:04X}, traced over {} "
                 "instructions: {}; its way and what it multiplies by nothing go by uniforms "
                 "{}{}; in all {} of the {} uniforms it reads matter",
                 vs_setup.GetProgramCodeHash(), main, bools, trace.records.size(),
                 known ? "followed to its end"
                       : "not followed, it depends on the vertex where "
                         "that cannot be gone into: nothing told",
                 list(control), by_output,
                 std::popcount(entry.matter[0]) + std::popcount(entry.matter[1]),
                 std::popcount(read[0]) + std::popcount(read[1]));
    }
    return known ? &entry : nullptr;
}

const ProgramAnalysis::UniformSet& ProgramAnalysis::FloatUniformsCompared(
    const RegsInternal& regs, ShaderSetup& vs_setup, ShaderEngine& interpreter) {
    if ((Common::TraceMarkers::Experiments3() & Common::TraceMarkers::AllUniformsRead) == 0) {
        if (const UniformsThatMatter* const found =
                FloatUniformsThatMatter(regs, vs_setup, interpreter)) {
            return found->matter;
        }
    }
    return FloatUniformsRead(vs_setup, regs.vs.main_offset);
}

const ProgramAnalysis::UniformSet& ProgramAnalysis::FloatUniformsZeroSign(
    const RegsInternal& regs, ShaderSetup& vs_setup, ShaderEngine& interpreter) {
    static constexpr UniformSet ALL{~u64{0}, ~u64{0}};
    if ((Common::TraceMarkers::Experiments3() & Common::TraceMarkers::AllUniformsRead) == 0) {
        if (const UniformsThatMatter* const found =
                FloatUniformsThatMatter(regs, vs_setup, interpreter)) {
            return found->zero_sign;
        }
    }
    return ALL;
}

namespace {

/**
 * The temporaries a shader program can read before it has written all four of their components:
 * what the shader unit held in them before can make a difference to it. A bit for each of r0 to
 * r15. Arithmetic, multiply-add and comparisons are followed, IF (both parts), LOOP (its body,
 * which runs at least once) and CALL; a program that jumps or breaks out of a loop counts as
 * reading all of them.
 */
class TemporariesReadFirst {
public:
    TemporariesReadFirst(std::span<const u32> code_, std::span<const u32> swizzles_)
        : code{code_}, swizzles{swizzles_} {}

    u32 From(u32 main) {
        Walk(main, static_cast<u32>(code.size()), 0, 0);
        return gave_up ? 0xFFFF : read_first;
    }

private:
    /// Goes from `at` up to `end`, with the temporaries in `written` written in full; gives
    /// those written in full after it
    u32 Walk(u32 at, u32 end, u32 written, u32 depth) {
        using nihstro::OpCode;
        if (depth > ProgramAnalysis::Thresholds::MAX_TEMP_WALK_DEPTH) {
            gave_up = true;
            return written;
        }
        for (; at < end && at < code.size() && !gave_up; at++) {
            const nihstro::Instruction instr = {code[at]};
            const OpCode opcode = instr.opcode.Value();
            const u32 id = static_cast<u32>(opcode.EffectiveOpCode());
            const u32 dest = (code[at] >> 10) & 0xFFF;
            const u32 count = code[at] & 0xFF;
            switch (id) {
            case 0x21: // NOP
            case 0x2A: // EMIT
            case 0x2B: // SETEMIT
                continue;
            case 0x22: // END
                ended = true;
                return written;
            case 0x24: // CALL
                written = Walk(dest, dest + count, written, depth + 1);
                ended = false;
                continue;
            case 0x25: // CALLC
            case 0x26: // CALLU
                Walk(dest, dest + count, written, depth + 1);
                ended = false;
                continue;
            case 0x27:   // IFU
            case 0x28: { // IFC: up to dest if it holds, the count from dest if not
                if (dest <= at) {
                    gave_up = true;
                    return written;
                }
                const u32 when = Walk(at + 1, dest, written, depth + 1);
                const u32 otherwise = Walk(dest, dest + count, written, depth + 1);
                ended = false;
                written = when & otherwise;
                at = dest + count - 1;
                continue;
            }
            case 0x29: // LOOP: the instructions after it up to dest, at least once
                if (dest < at) {
                    gave_up = true;
                    return written;
                }
                written = Walk(at + 1, dest + 1, written, depth + 1);
                ended = false;
                at = dest;
                continue;
            default:
                break;
            }
            if (opcode.GetInfo().type == OpCode::Type::Arithmetic) {
                const u32 subtype = opcode.GetInfo().subtype;
                const bool inverted = (subtype & OpCode::Info::SrcInversed) != 0;
                if ((subtype & OpCode::Info::Src1) != 0) {
                    Read(instr.common.GetSrc1(inverted), written);
                }
                if ((subtype & OpCode::Info::Src2) != 0) {
                    Read(instr.common.GetSrc2(inverted), written);
                }
                if ((subtype & OpCode::Info::Dest) != 0) {
                    written |= Written(instr.common.dest.Value(), instr.common.operand_desc_id);
                }
                continue;
            }
            if (opcode.GetInfo().type == OpCode::Type::MultiplyAdd) {
                const bool inverted = opcode.EffectiveOpCode() == OpCode::Id::MADI;
                Read(instr.mad.GetSrc1(inverted), written);
                Read(instr.mad.GetSrc2(inverted), written);
                Read(instr.mad.GetSrc3(inverted), written);
                written |= Written(instr.mad.dest.Value(), instr.mad.operand_desc_id);
                continue;
            }
            // A jump, a break, or what is not known
            gave_up = true;
            return written;
        }
        return written;
    }

    void Read(const nihstro::SourceRegister& reg, u32 written) {
        if (reg.GetRegisterType() == nihstro::RegisterType::Temporary) {
            const u32 bit = 1u << (reg.GetIndex() & 0xF);
            if ((written & bit) == 0) {
                read_first |= bit;
            }
        }
    }

    u32 Written(const nihstro::DestRegister& reg, u32 operand_desc_id) const {
        if (reg < 0x10 || reg >= 0x20) {
            return 0;
        }
        const nihstro::SwizzlePattern swizzle = {swizzles[operand_desc_id & 0x7F]};
        for (u32 i = 0; i < 4; i++) {
            if (!swizzle.DestComponentEnabled(i)) {
                return 0;
            }
        }
        return 1u << (reg.GetIndex() & 0xF);
    }

    std::span<const u32> code;
    std::span<const u32> swizzles;
    u32 read_first{};
    bool gave_up{};
    bool ended{};
};

} // Anonymous namespace

u32 ProgramAnalysis::ComputeTemporariesReadFirst(std::span<const u32> code,
                                                 std::span<const u32> swizzles, u32 main) {
    return TemporariesReadFirst{code, swizzles}.From(main);
}

u32 ProgramAnalysis::GsTemporariesReadFirst(ShaderSetup& gs_setup, u32 main) {
    const u64 key = Common::HashCombine(RunnableHash(gs_setup, main), u64{main});
    auto& known = gs_temporaries_read_first;
    for (const auto& [program, read_first] : known) {
        if (program == key) {
            return read_first;
        }
    }
    const u32 read_first =
        ComputeTemporariesReadFirst(gs_setup.GetProgramCode(), gs_setup.GetSwizzleData(), main);
    LOG_INFO(HW_GPU, "Geometry program {:016X} at {}: temporaries read before written {:04X}", key,
             main, read_first);
    if (known.size() >= Thresholds::GS_TEMPS_CACHE_CAP) {
        known.clear();
    }
    known.emplace_back(key, read_first);
    return read_first;
}

ProgramAnalysis::UniformSet ProgramAnalysis::ProgramUniformsRead(ShaderSetup& setup,
                                                                 u32 main) {
    u32 bools = 0;
    for (u32 i = 0; i < setup.uniforms.b.size(); i++) {
        bools |= (setup.uniforms.b[i] ? 1u : 0u) << i;
    }
    const u64 key = Common::HashCombine(RunnableHash(setup, main), u64{main} | (u64{bools} << 32));
    auto& known = program_uniforms_read;
    for (const auto& [program, set] : known) {
        if (program == key) {
            return set;
        }
    }
    UniformSet set{};
    bool indexed = false;
    const auto& code = setup.GetProgramCode();
    // (Which int uniforms its loops count by is not asked here)
    u32 ints = 0;
    if (!WalkUniformsRead(code, main, bools, true, set, indexed, ints)) {
        WalkUniformsRead(code, main, bools, false, set, indexed, ints);
    }
    if (indexed) {
        // Which of a table it reads is not known here: all of them
        set = {~u64{0}, ~u64{0}};
    }
    if (known.size() >= Thresholds::UNIFORMS_READ_CAP) {
        known.clear();
    }
    known.emplace_back(key, set);
    return set;
}

} // namespace Pica
