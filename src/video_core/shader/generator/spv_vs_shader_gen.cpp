// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <array>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <nihstro/shader_bytecode.h>
#include <sirit/sirit.h>

#include "common/assert.h"
#include "common/common_types.h"
#include "common/logging/log.h"
#include "video_core/pica/regs_rasterizer.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/shader/generator/shader_gen.h"
#include "video_core/shader/generator/spv_vs_shader_gen.h"

namespace Pica::Shader::Generator::SPIRV {

namespace {

using nihstro::DestRegister;
using nihstro::Instruction;
using nihstro::OpCode;
using nihstro::RegisterType;
using nihstro::SourceRegister;
using nihstro::SwizzlePattern;
using Pica::ProgramCode;
using Pica::SwizzleData;
using Sirit::Id;
using VSOutputAttributes = Pica::RasterizerRegs::VSOutputAttributes;

constexpr u32 SPIRV_VERSION_1_3 = 0x00010300;
constexpr u32 PROGRAM_END = Pica::MAX_PROGRAM_CODE_LENGTH;

class DecompileFail : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class ExitMethod {
    Undetermined,
    AlwaysReturn,
    Conditional,
    AlwaysEnd,
};

struct Subroutine {
    u32 begin;
    u32 end;
    ExitMethod exit_method{ExitMethod::Undetermined};
    std::set<u32> labels;

    bool operator<(const Subroutine& rhs) const {
        return std::tie(begin, end) < std::tie(rhs.begin, rhs.end);
    }
};

using KnownBools = Pica::ShaderSetup::BoolSpecialization;

std::optional<bool> ResolveBoolTest(Instruction instr, KnownBools known_bools) {
    const OpCode::Id opcode = instr.opcode.Value();
    if (opcode != OpCode::Id::CALLU && opcode != OpCode::Id::IFU && opcode != OpCode::Id::JMPU) {
        return std::nullopt;
    }
    const u32 bit = 1u << instr.flow_control.bool_uniform_id;
    if (!(known_bools.mask & bit)) {
        return std::nullopt;
    }
    const bool value = (known_bools.values & bit) != 0;
    const bool inverted = opcode == OpCode::Id::JMPU && (instr.flow_control.num_instructions & 1);
    return value != inverted;
}

/// Converts a quaternion `q = (x, y, z, w)` into sign-invariant rotated basis vectors:
///   normal  = rotate(normalize(q), (0, 0, 1)) = (s*(xz + yw), s*(yz - xw), 1 - s*(x^2 + y^2))
///   tangent = rotate(normalize(q), (1, 0, 0)) = (1 - s*(y^2 + z^2), s*(xy + zw), s*(xz - yw))
/// where s = (dot(q, q) > 0) ? 2 / dot(q, q) : 0.
/// Quadratic in q so R(+q) == R(-q) identically, eliminating hemisphere-flip artifacts.
std::pair<Id, Id> EmitQuaternionToBasis(Sirit::Module& m, Id bool_id, Id f32_id, Id vec3_id, Id q) {
    const Id c0 = m.Constant(f32_id, 0.f);
    const Id c1 = m.Constant(f32_id, 1.f);
    const Id c2 = m.Constant(f32_id, 2.f);
    const Id q_x = m.OpCompositeExtract(f32_id, q, 0u);
    const Id q_y = m.OpCompositeExtract(f32_id, q, 1u);
    const Id q_z = m.OpCompositeExtract(f32_id, q, 2u);
    const Id q_w = m.OpCompositeExtract(f32_id, q, 3u);

    const Id len_sq = m.OpDot(f32_id, q, q);
    const Id valid = m.OpFOrdGreaterThan(bool_id, len_sq, c0);
    const Id safe_len_sq = m.OpSelect(f32_id, valid, len_sq, c1);
    const Id s = m.OpSelect(f32_id, valid, m.OpFDiv(f32_id, c2, safe_len_sq), c0);

    const Id sx = m.OpFMul(f32_id, s, q_x);
    const Id sy = m.OpFMul(f32_id, s, q_y);
    const Id sz = m.OpFMul(f32_id, s, q_z);

    const Id xx = m.OpFMul(f32_id, sx, q_x);
    const Id yy = m.OpFMul(f32_id, sy, q_y);
    const Id zz = m.OpFMul(f32_id, sz, q_z);
    const Id xy = m.OpFMul(f32_id, sx, q_y);
    const Id xz = m.OpFMul(f32_id, sx, q_z);
    const Id xw = m.OpFMul(f32_id, sx, q_w);
    const Id yz = m.OpFMul(f32_id, sy, q_z);
    const Id yw = m.OpFMul(f32_id, sy, q_w);
    const Id zw = m.OpFMul(f32_id, sz, q_w);

    const Id normal = m.OpCompositeConstruct(vec3_id, m.OpFAdd(f32_id, xz, yw),
                                             m.OpFSub(f32_id, yz, xw),
                                             m.OpFSub(f32_id, c1, m.OpFAdd(f32_id, xx, yy)));
    const Id tangent = m.OpCompositeConstruct(vec3_id, m.OpFSub(f32_id, c1, m.OpFAdd(f32_id, yy, zz)),
                                              m.OpFAdd(f32_id, xy, zw),
                                              m.OpFSub(f32_id, xz, yw));
    return {normal, tangent};
}

class ControlFlowAnalyzer {
public:
    ControlFlowAnalyzer(const ProgramCode& program_code_, u32 main_offset, KnownBools known_bools_)
        : program_code{program_code_}, known_bools{known_bools_} {
        const Subroutine& program_main = AddSubroutine(main_offset, PROGRAM_END);
        if (program_main.exit_method != ExitMethod::AlwaysEnd) {
            throw DecompileFail("Program does not always end");
        }
    }

    std::set<Subroutine> MoveSubroutines() {
        return std::move(subroutines);
    }

private:
    const Subroutine& AddSubroutine(u32 begin, u32 end) {
        auto iter = subroutines.find(Subroutine{begin, end});
        if (iter != subroutines.end()) {
            return *iter;
        }
        Subroutine subroutine{begin, end};
        subroutine.exit_method = Scan(begin, end, subroutine.labels);
        if (subroutine.exit_method == ExitMethod::Undetermined) {
            throw DecompileFail("Recursive function detected");
        }
        return *subroutines.insert(std::move(subroutine)).first;
    }

    static ExitMethod ParallelExit(ExitMethod a, ExitMethod b) {
        if (a == ExitMethod::Undetermined) {
            return b;
        }
        if (b == ExitMethod::Undetermined) {
            return a;
        }
        if (a == b) {
            return a;
        }
        return ExitMethod::Conditional;
    }

    static ExitMethod SeriesExit(ExitMethod a, ExitMethod b) {
        DEBUG_ASSERT(a != ExitMethod::AlwaysEnd);
        if (a == ExitMethod::Undetermined) {
            return ExitMethod::Undetermined;
        }
        if (a == ExitMethod::AlwaysReturn) {
            return b;
        }
        if (b == ExitMethod::Undetermined || b == ExitMethod::AlwaysEnd) {
            return ExitMethod::AlwaysEnd;
        }
        return ExitMethod::Conditional;
    }

    ExitMethod Scan(u32 begin, u32 end, std::set<u32>& labels) {
        auto [iter, inserted] =
            exit_method_map.emplace(std::make_pair(begin, end), ExitMethod::Undetermined);
        ExitMethod& exit_method = iter->second;
        if (!inserted) {
            return exit_method;
        }

        for (u32 offset = begin; offset != end && offset != PROGRAM_END; ++offset) {
            const Instruction instr = {program_code[offset]};
            switch (instr.opcode.Value()) {
            case OpCode::Id::END:
                return exit_method = ExitMethod::AlwaysEnd;
            case OpCode::Id::JMPC:
            case OpCode::Id::JMPU: {
                if (const auto jumps = ResolveBoolTest(instr, known_bools)) {
                    if (!*jumps) {
                        break;
                    }
                    labels.insert(instr.flow_control.dest_offset);
                    return exit_method = Scan(instr.flow_control.dest_offset, end, labels);
                }
                labels.insert(instr.flow_control.dest_offset);
                ExitMethod no_jmp = Scan(offset + 1, end, labels);
                ExitMethod jmp = Scan(instr.flow_control.dest_offset, end, labels);
                return exit_method = ParallelExit(no_jmp, jmp);
            }
            case OpCode::Id::CALL: {
                const auto& call = AddSubroutine(instr.flow_control.dest_offset,
                                                 instr.flow_control.dest_offset +
                                                     instr.flow_control.num_instructions);
                if (call.exit_method == ExitMethod::AlwaysEnd) {
                    return exit_method = ExitMethod::AlwaysEnd;
                }
                ExitMethod after_call = Scan(offset + 1, end, labels);
                return exit_method = SeriesExit(call.exit_method, after_call);
            }
            case OpCode::Id::LOOP: {
                const auto& loop = AddSubroutine(offset + 1, instr.flow_control.dest_offset + 1);
                if (loop.exit_method == ExitMethod::AlwaysEnd) {
                    return exit_method = ExitMethod::AlwaysEnd;
                }
                ExitMethod after_loop = Scan(instr.flow_control.dest_offset + 1, end, labels);
                return exit_method = SeriesExit(loop.exit_method, after_loop);
            }
            case OpCode::Id::CALLC:
            case OpCode::Id::CALLU: {
                const auto calls = ResolveBoolTest(instr, known_bools);
                if (calls && !*calls) {
                    break;
                }
                const auto& call = AddSubroutine(instr.flow_control.dest_offset,
                                                 instr.flow_control.dest_offset +
                                                     instr.flow_control.num_instructions);
                if (calls && call.exit_method == ExitMethod::AlwaysEnd) {
                    return exit_method = ExitMethod::AlwaysEnd;
                }
                ExitMethod after_call = Scan(offset + 1, end, labels);
                if (calls) {
                    return exit_method = SeriesExit(call.exit_method, after_call);
                }
                return exit_method = SeriesExit(
                           ParallelExit(call.exit_method, ExitMethod::AlwaysReturn), after_call);
            }
            case OpCode::Id::IFU:
            case OpCode::Id::IFC: {
                if (const auto first_branch = ResolveBoolTest(instr, known_bools)) {
                    const u32 else_offset = instr.flow_control.dest_offset;
                    const u32 endif_offset = else_offset + instr.flow_control.num_instructions;
                    ExitMethod branch = ExitMethod::AlwaysReturn;
                    if (*first_branch) {
                        branch = AddSubroutine(offset + 1, else_offset).exit_method;
                    } else if (else_offset != endif_offset) {
                        branch = AddSubroutine(else_offset, endif_offset).exit_method;
                    }
                    if (branch == ExitMethod::AlwaysEnd) {
                        return exit_method = ExitMethod::AlwaysEnd;
                    }
                    return exit_method = SeriesExit(branch, Scan(endif_offset, end, labels));
                }
                const auto& if_sub = AddSubroutine(offset + 1, instr.flow_control.dest_offset);
                ExitMethod else_method;
                if (instr.flow_control.num_instructions != 0) {
                    const auto& else_sub = AddSubroutine(instr.flow_control.dest_offset,
                                                         instr.flow_control.dest_offset +
                                                             instr.flow_control.num_instructions);
                    else_method = else_sub.exit_method;
                } else {
                    else_method = ExitMethod::AlwaysReturn;
                }
                ExitMethod both = ParallelExit(if_sub.exit_method, else_method);
                if (both == ExitMethod::AlwaysEnd) {
                    return exit_method = ExitMethod::AlwaysEnd;
                }
                ExitMethod after_call =
                    Scan(instr.flow_control.dest_offset + instr.flow_control.num_instructions, end,
                         labels);
                return exit_method = SeriesExit(both, after_call);
            }
            default:
                break;
            }
        }
        return exit_method = ExitMethod::AlwaysReturn;
    }

    const ProgramCode& program_code;
    const KnownBools known_bools;
    std::set<Subroutine> subroutines;
    std::map<std::pair<u32, u32>, ExitMethod> exit_method_map;
};

struct SubroutineInfo {
    std::set<u32> expanded_labels;
    bool straight_jumps{};
    bool has_loop{};
    Id func_id{};
};

class VertexModule : public Sirit::Module {
public:
    VertexModule(const std::set<Subroutine>& subroutines_, const ProgramCode& program_code_,
                 const SwizzleData& swizzle_data_, const PicaVSConfig& config_,
                 const ExtraVSConfig& extra_)
        : Sirit::Module{SPIRV_VERSION_1_3}, subroutines{subroutines_}, program_code{program_code_},
          swizzle_data{swizzle_data_}, config{config_}, extra{extra_},
          known_bools{config_.state.bool_uniform_mask, config_.state.bool_uniform_values},
          sanitize_mul{extra_.sanitize_mul != 0}, wide{config_.state.wide_top_screen != 0} {}

    void Generate() {
        AnalyzeUsage();
        DefineTypes();
        DefineUniformStructs();
        DefineInterface();
        DefinePrivateGlobals();
        EmitHelpers();
        const Subroutine& main_sub = GetSubroutine(config.state.main_offset, PROGRAM_END);
        const Id main_sub_id = EmitSubroutine(main_sub);
        EmitEntryPoint(main_sub_id);
    }

private:
    const Subroutine& GetSubroutine(u32 begin, u32 end) const {
        auto iter = subroutines.find(Subroutine{begin, end});
        ASSERT(iter != subroutines.end());
        return *iter;
    }

    static u64 SubKey(u32 begin, u32 end) {
        return (u64{begin} << 32) | u64{end};
    }

    bool JumpsGoForward(const Subroutine& subroutine) const {
        for (u32 offset = subroutine.begin; offset < subroutine.end && offset < PROGRAM_END;
             ++offset) {
            const Instruction instr = {program_code[offset]};
            const auto opcode = instr.opcode.Value();
            if (opcode != OpCode::Id::JMPC && opcode != OpCode::Id::JMPU) {
                continue;
            }
            const auto jumps = ResolveBoolTest(instr, known_bools);
            if (jumps && !*jumps) {
                continue;
            }
            if (instr.flow_control.dest_offset.Value() <= offset) {
                return false;
            }
        }
        return true;
    }

    void NoteSourceReg(const SourceRegister& reg, u32 addr_idx) {
        const u32 idx = static_cast<u32>(reg.GetIndex());
        switch (reg.GetRegisterType()) {
        case RegisterType::Input:
            ASSERT(idx < 16);
            used_inputs[idx] = true;
            break;
        case RegisterType::Temporary:
            ASSERT(idx < 16);
            used_temps[idx] = true;
            break;
        case RegisterType::FloatUniform:
            if (addr_idx != 0) {
                uses_offset_reg = true;
                uses_addr_reg = true;
            }
            break;
        default:
            break;
        }
    }

    void NoteDestReg(const DestRegister& reg) {
        if (reg.GetRegisterType() == RegisterType::Temporary) {
            const u32 idx = static_cast<u32>(reg.GetIndex());
            ASSERT(idx < 16);
            used_temps[idx] = true;
        }
    }

    // Dry-run instruction stepper to find exact label expansion (for OpSwitch), input/temp usage,
    // and whether helper functions are needed.
    u32 DryRunRange(u32 begin, u32 end, SubroutineInfo& info) {
        u32 pc = begin;
        const u32 limit = begin > end ? PROGRAM_END : end;
        while (pc < limit) {
            const Instruction instr = {program_code[pc]};
            const auto type = instr.opcode.Value().GetInfo().type;
            if (type == OpCode::Type::Arithmetic) {
                const bool inv =
                    (0 != (instr.opcode.Value().GetInfo().subtype & OpCode::Info::SrcInversed));
                NoteSourceReg(instr.common.GetSrc1(inv),
                              !inv ? instr.common.address_register_index.Value() : 0u);
                const auto eff = instr.opcode.Value().EffectiveOpCode();
                const auto note_src2 = [&] {
                    NoteSourceReg(instr.common.GetSrc2(inv),
                                  inv ? instr.common.address_register_index.Value() : 0u);
                };
                switch (eff) {
                case OpCode::Id::ADD:
                case OpCode::Id::MAX:
                case OpCode::Id::MIN:
                case OpCode::Id::SGE:
                case OpCode::Id::SGEI:
                case OpCode::Id::SLT:
                case OpCode::Id::SLTI:
                    note_src2();
                    NoteDestReg(instr.common.dest.Value());
                    break;
                case OpCode::Id::FLR:
                case OpCode::Id::RCP:
                case OpCode::Id::RSQ:
                case OpCode::Id::MOV:
                case OpCode::Id::EX2:
                case OpCode::Id::LG2:
                    NoteDestReg(instr.common.dest.Value());
                    break;
                case OpCode::Id::MUL:
                case OpCode::Id::DP3:
                case OpCode::Id::DP4:
                case OpCode::Id::DPH:
                case OpCode::Id::DPHI:
                    note_src2();
                    NoteDestReg(instr.common.dest.Value());
                    if (sanitize_mul) {
                        uses_sanitize_mul = true;
                    }
                    break;
                case OpCode::Id::MOVA:
                    uses_addr_reg = true;
                    break;
                case OpCode::Id::CMP:
                    note_src2();
                    uses_cond_code = true;
                    break;
                default:
                    LOG_ERROR(HW_GPU, "Unhandled arithmetic instruction: 0x{:02x} ({}): 0x{:08x}",
                              static_cast<int>(eff), instr.opcode.Value().GetInfo().name,
                              instr.hex);
                    throw DecompileFail("Unhandled instruction");
                }
                ++pc;
            } else if (type == OpCode::Type::MultiplyAdd) {
                const auto eff = instr.opcode.Value().EffectiveOpCode();
                if (eff != OpCode::Id::MAD && eff != OpCode::Id::MADI) {
                    LOG_ERROR(HW_GPU, "Unhandled multiply-add instruction: 0x{:02x} ({}): 0x{:08x}",
                              static_cast<int>(eff), instr.opcode.Value().GetInfo().name,
                              instr.hex);
                    throw DecompileFail("Unhandled instruction");
                }
                const bool inv = eff == OpCode::Id::MADI;
                NoteSourceReg(instr.mad.GetSrc1(inv), 0);
                NoteSourceReg(instr.mad.GetSrc2(inv),
                              !inv ? instr.mad.address_register_index.Value() : 0u);
                NoteSourceReg(instr.mad.GetSrc3(inv),
                              inv ? instr.mad.address_register_index.Value() : 0u);
                if (instr.mad.dest.Value() >= 0x10 && instr.mad.dest.Value() < 0x20) {
                    used_temps[instr.mad.dest.Value().GetIndex()] = true;
                }
                if (sanitize_mul) {
                    uses_sanitize_mul = true;
                }
                ++pc;
            } else {
                switch (instr.opcode.Value()) {
                case OpCode::Id::END:
                    return PROGRAM_END;
                case OpCode::Id::JMPC:
                    uses_cond_code = true;
                    ++pc;
                    break;
                case OpCode::Id::JMPU:
                    if (const auto jumps = ResolveBoolTest(instr, known_bools)) {
                        if (*jumps) {
                            return PROGRAM_END;
                        }
                    }
                    ++pc;
                    break;
                case OpCode::Id::CALL:
                case OpCode::Id::CALLC:
                case OpCode::Id::CALLU: {
                    const auto calls = ResolveBoolTest(instr, known_bools);
                    if (calls && !*calls) {
                        ++pc;
                        break;
                    }
                    if (instr.opcode.Value() == OpCode::Id::CALLC) {
                        uses_cond_code = true;
                    }
                    const auto& call_sub = GetSubroutine(instr.flow_control.dest_offset,
                                                         instr.flow_control.dest_offset +
                                                             instr.flow_control.num_instructions);
                    if ((instr.opcode.Value() == OpCode::Id::CALL || calls) &&
                        call_sub.exit_method == ExitMethod::AlwaysEnd) {
                        return PROGRAM_END;
                    }
                    ++pc;
                    break;
                }
                case OpCode::Id::NOP:
                case OpCode::Id::EMIT:
                case OpCode::Id::SETEMIT:
                    ++pc;
                    break;
                case OpCode::Id::IFC:
                case OpCode::Id::IFU: {
                    const u32 if_offset = pc + 1;
                    const u32 else_offset = instr.flow_control.dest_offset;
                    const u32 endif_offset = else_offset + instr.flow_control.num_instructions;
                    if (const auto first_branch = ResolveBoolTest(instr, known_bools)) {
                        pc = endif_offset;
                        if (*first_branch || else_offset != endif_offset) {
                            const auto& branch_sub = *first_branch
                                                         ? GetSubroutine(if_offset, else_offset)
                                                         : GetSubroutine(else_offset, endif_offset);
                            if (branch_sub.exit_method == ExitMethod::AlwaysEnd) {
                                return PROGRAM_END;
                            }
                        }
                        break;
                    }
                    if (instr.opcode.Value() == OpCode::Id::IFC) {
                        uses_cond_code = true;
                    }
                    const auto& if_sub = GetSubroutine(if_offset, else_offset);
                    pc = else_offset;
                    if (instr.flow_control.num_instructions != 0) {
                        const auto& else_sub = GetSubroutine(else_offset, endif_offset);
                        pc = endif_offset;
                        if (if_sub.exit_method == ExitMethod::AlwaysEnd &&
                            else_sub.exit_method == ExitMethod::AlwaysEnd) {
                            return PROGRAM_END;
                        }
                    }
                    break;
                }
                case OpCode::Id::LOOP: {
                    info.has_loop = true;
                    uses_addr_reg = true;
                    const auto& loop_sub = GetSubroutine(pc + 1, instr.flow_control.dest_offset + 1);
                    pc = instr.flow_control.dest_offset + 1;
                    if (loop_sub.exit_method == ExitMethod::AlwaysEnd) {
                        return PROGRAM_END;
                    }
                    break;
                }
                default:
                    LOG_ERROR(HW_GPU, "Unhandled instruction: 0x{:02x} ({}): 0x{:08x}",
                              static_cast<int>(instr.opcode.Value().EffectiveOpCode()),
                              instr.opcode.Value().GetInfo().name, instr.hex);
                    throw DecompileFail("Unhandled instruction");
                }
            }
        }
        return pc;
    }

    void AnalyzeUsage() {
        for (const auto& sub : subroutines) {
            SubroutineInfo& info = sub_infos[SubKey(sub.begin, sub.end)];
            if (sub.labels.empty()) {
                DryRunRange(sub.begin, sub.end, info);
            } else {
                info.straight_jumps = JumpsGoForward(sub);
                info.expanded_labels = sub.labels;
                info.expanded_labels.insert(sub.begin);
                // Iterate until fixed point in case a label lies inside an IF/LOOP block.
                std::set<u32> visited;
                while (visited.size() != info.expanded_labels.size()) {
                    for (u32 label : std::set<u32>(info.expanded_labels)) {
                        if (!visited.insert(label).second) {
                            continue;
                        }
                        auto next_it = info.expanded_labels.lower_bound(label + 1);
                        const u32 next_label =
                            next_it == info.expanded_labels.end() ? sub.end : *next_it;
                        const u32 compile_end = DryRunRange(label, next_label, info);
                        if (compile_end > next_label && compile_end != PROGRAM_END) {
                            info.expanded_labels.emplace(compile_end);
                        }
                    }
                }
            }
        }
    }

    // ---- Constant & type helpers ----

    Id ConstF32(f32 v) {
        return Constant(f32_id, v);
    }
    Id ConstS32(s32 v) {
        return Constant(i32_id, v);
    }
    Id ConstU32(u32 v) {
        return Constant(u32_id, v);
    }
    Id ConstVec4(f32 x, f32 y, f32 z, f32 w) {
        return ConstantComposite(vec4_id, ConstF32(x), ConstF32(y), ConstF32(z), ConstF32(w));
    }

    void DefineTypes() {
        void_id = TypeVoid();
        bool_id = TypeBool();
        f32_id = TypeFloat(32);
        i32_id = TypeSInt(32);
        u32_id = TypeUInt(32);

        vec2_id = TypeVector(f32_id, 2);
        vec3_id = TypeVector(f32_id, 3);
        vec4_id = TypeVector(f32_id, 4);
        ivec2_id = TypeVector(i32_id, 2);
        ivec3_id = TypeVector(i32_id, 3);
        ivec4_id = TypeVector(i32_id, 4);
        uvec4_id = TypeVector(u32_id, 4);
        bvec2_id = TypeVector(bool_id, 2);
        bvec4_id = TypeVector(bool_id, 4);

        ptr_priv_f32 = TypePointer(spv::StorageClass::Private, f32_id);
        ptr_priv_i32 = TypePointer(spv::StorageClass::Private, i32_id);
        ptr_priv_bool = TypePointer(spv::StorageClass::Private, bool_id);
        ptr_priv_vec4 = TypePointer(spv::StorageClass::Private, vec4_id);
        ptr_priv_ivec3 = TypePointer(spv::StorageClass::Private, ivec3_id);
        ptr_priv_bvec2 = TypePointer(spv::StorageClass::Private, bvec2_id);
        ptr_func_u32 = TypePointer(spv::StorageClass::Function, u32_id);
        ptr_unif_u32 = TypePointer(spv::StorageClass::Uniform, u32_id);
        ptr_unif_f32 = TypePointer(spv::StorageClass::Uniform, f32_id);
        ptr_unif_vec4 = TypePointer(spv::StorageClass::Uniform, vec4_id);
        ptr_unif_uvec4 = TypePointer(spv::StorageClass::Uniform, uvec4_id);
        ptr_out_f32 = TypePointer(spv::StorageClass::Output, f32_id);
        ptr_out_vec4 = TypePointer(spv::StorageClass::Output, vec4_id);
    }

    void DefineUniformStructs() {
        // set = 0, binding = 0: VSPicaUniformData
        const Id i_arr_id = TypeArray(uvec4_id, ConstU32(4u));
        const Id f_arr_id = TypeArray(vec4_id, ConstU32(97u));
        Decorate(i_arr_id, spv::Decoration::ArrayStride, 16u);
        Decorate(f_arr_id, spv::Decoration::ArrayStride, 16u);

        const Id pica_struct_id = TypeStruct(u32_id, i_arr_id, f_arr_id);
        MemberDecorate(pica_struct_id, 0u, spv::Decoration::Offset, 0u);
        MemberDecorate(pica_struct_id, 1u, spv::Decoration::Offset, 16u);
        MemberDecorate(pica_struct_id, 2u, spv::Decoration::Offset, 80u);
        Decorate(pica_struct_id, spv::Decoration::Block);

        pica_uniforms_id = AddGlobalVariable(
            TypePointer(spv::StorageClass::Uniform, pica_struct_id), spv::StorageClass::Uniform);
        Decorate(pica_uniforms_id, spv::Decoration::DescriptorSet, 0u);
        Decorate(pica_uniforms_id, spv::Decoration::Binding, 0u);

        // set = 0, binding = 1: VSUniformData (only needed when !use_geometry_shader)
        if (!extra.use_geometry_shader) {
            boost::container::small_vector<Id, 8> members{
                u32_id,  // 0: enable_clip1 (offset 0)
                u32_id,  // 1: flip_viewport (offset 4)
                f32_id,  // 2: depth_scale (offset 8)
                f32_id,  // 3: depth_offset (offset 12)
                vec4_id, // 4: clip_coef (offset 16)
            };
            boost::container::small_vector<u32, 8> offsets{0u, 4u, 8u, 12u, 16u};
#ifdef ENABLE_FREECAM
            const Id freecam_mat_arr_id = TypeArray(vec4_id, ConstU32(4u));
            Decorate(freecam_mat_arr_id, spv::Decoration::ArrayStride, 16u);
            freecam_mat_member = static_cast<u32>(members.size());
            members.push_back(freecam_mat_arr_id);
            offsets.push_back(32u);
            freecam_skip_2d_member = static_cast<u32>(members.size());
            members.push_back(u32_id);
            offsets.push_back(96u);
            if (wide) {
                wide_member = static_cast<u32>(members.size());
                members.push_back(vec4_id);
                offsets.push_back(112u);
            }
#else
            if (wide) {
                wide_member = static_cast<u32>(members.size());
                members.push_back(vec4_id);
                offsets.push_back(32u);
            }
#endif
            const Id vs_struct_id = TypeStruct(members);
            for (u32 i = 0; i < static_cast<u32>(offsets.size()); ++i) {
                MemberDecorate(vs_struct_id, i, spv::Decoration::Offset, offsets[i]);
            }
            Decorate(vs_struct_id, spv::Decoration::Block);

            vs_data_id = AddGlobalVariable(TypePointer(spv::StorageClass::Uniform, vs_struct_id),
                                           spv::StorageClass::Uniform);
            Decorate(vs_data_id, spv::Decoration::DescriptorSet, 0u);
            Decorate(vs_data_id, spv::Decoration::Binding, 1u);
        }
    }

    Id DefineInput(Id type, u32 location) {
        const Id var = AddGlobalVariable(TypePointer(spv::StorageClass::Input, type),
                                         spv::StorageClass::Input);
        Decorate(var, spv::Decoration::Location, location);
        interface_ids.push_back(var);
        return var;
    }

    Id DefineOutput(Id type, u32 location) {
        const Id var = AddGlobalVariable(TypePointer(spv::StorageClass::Output, type),
                                         spv::StorageClass::Output);
        Decorate(var, spv::Decoration::Location, location);
        interface_ids.push_back(var);
        return var;
    }

    void DefineInterface() {
        for (u32 i = 0; i < 16; ++i) {
            if (!used_inputs[i]) {
                continue;
            }
            const AttribLoadFlags flags = extra.load_flags[i];
            Id in_type = vec4_id;
            if (True(flags & AttribLoadFlags::Float)) {
                in_type = vec4_id;
            } else if (True(flags & AttribLoadFlags::Sint)) {
                in_type = ivec4_id;
            } else if (True(flags & AttribLoadFlags::Uint)) {
                in_type = uvec4_id;
            }
            vs_in_typed_ids[i] = DefineInput(in_type, i);
            vs_in_typed_types[i] = in_type;
        }

        if (extra.use_geometry_shader) {
            for (u32 i = 0; i < config.state.num_outputs; ++i) {
                vs_out_attr_ids[i] = DefineOutput(vec4_id, i);
            }
        } else {
            out_primary_color_id = DefineOutput(vec4_id, ATTRIBUTE_COLOR);
            out_texcoord0_id = DefineOutput(vec2_id, ATTRIBUTE_TEXCOORD0);
            out_texcoord1_id = DefineOutput(vec2_id, ATTRIBUTE_TEXCOORD1);
            out_texcoord2_id = DefineOutput(vec2_id, ATTRIBUTE_TEXCOORD2);
            out_texcoord0_w_id = DefineOutput(f32_id, ATTRIBUTE_TEXCOORD0_W);
            if (extra.use_tangent_basis) {
                out_normquat_id = DefineOutput(vec3_id, ATTRIBUTE_NORMQUAT);
                out_tangent_id = DefineOutput(vec3_id, ATTRIBUTE_TANGENT);
            } else {
                out_normquat_id = DefineOutput(vec4_id, ATTRIBUTE_NORMQUAT);
            }
            out_view_id = DefineOutput(vec3_id, ATTRIBUTE_VIEW);
            out_w_depth_id = DefineOutput(f32_id, ATTRIBUTE_W_DEPTH);

            Id per_vertex_struct;
            if (extra.use_clip_planes) {
                const Id clip_arr_id = TypeArray(f32_id, ConstU32(2u));
                per_vertex_struct = TypeStruct(vec4_id, clip_arr_id);
                MemberDecorate(per_vertex_struct, 0u, spv::Decoration::Invariant);
                MemberDecorate(per_vertex_struct, 0u, spv::Decoration::BuiltIn,
                               static_cast<u32>(spv::BuiltIn::Position));
                MemberDecorate(per_vertex_struct, 1u, spv::Decoration::BuiltIn,
                               static_cast<u32>(spv::BuiltIn::ClipDistance));
            } else {
                per_vertex_struct = TypeStruct(vec4_id);
                MemberDecorate(per_vertex_struct, 0u, spv::Decoration::Invariant);
                MemberDecorate(per_vertex_struct, 0u, spv::Decoration::BuiltIn,
                               static_cast<u32>(spv::BuiltIn::Position));
            }
            Decorate(per_vertex_struct, spv::Decoration::Block);

            gl_per_vertex_id = AddGlobalVariable(
                TypePointer(spv::StorageClass::Output, per_vertex_struct),
                spv::StorageClass::Output);
            interface_ids.push_back(gl_per_vertex_id);
        }
    }

    void DefinePrivateGlobals() {
        for (u32 i = 0; i < 16; ++i) {
            if (used_inputs[i]) {
                vs_in_reg_ids[i] = AddGlobalVariable(ptr_priv_vec4, spv::StorageClass::Private);
            }
            if (used_temps[i]) {
                reg_tmp_ids[i] = AddGlobalVariable(ptr_priv_vec4, spv::StorageClass::Private);
            }
        }
        if (!extra.use_geometry_shader) {
            for (u32 i = 0; i < config.state.num_outputs; ++i) {
                vs_out_attr_ids[i] = AddGlobalVariable(ptr_priv_vec4, spv::StorageClass::Private);
            }
        }
        if (uses_cond_code) {
            cond_code_id = AddGlobalVariable(ptr_priv_bvec2, spv::StorageClass::Private);
        }
        if (uses_addr_reg) {
            addr_regs_id = AddGlobalVariable(ptr_priv_ivec3, spv::StorageClass::Private);
        }
    }

    void EmitHelpers() {
        if (uses_sanitize_mul) {
            const Id fn_type = TypeFunction(vec4_id, vec4_id, vec4_id);
            sanitize_mul_func_id =
                OpFunction(vec4_id, spv::FunctionControlMask::MaskNone, fn_type);
            const Id lhs = OpFunctionParameter(vec4_id);
            const Id rhs = OpFunctionParameter(vec4_id);
            AddLabel(OpLabel());
            const Id product = OpFMul(vec4_id, lhs, rhs);
            const Id zero4 = ConstVec4(0.f, 0.f, 0.f, 0.f);
            const Id s1 = OpSelect(vec4_id, OpIsNan(bvec4_id, rhs), product, zero4);
            const Id s2 = OpSelect(vec4_id, OpIsNan(bvec4_id, lhs), product, s1);
            const Id res = OpSelect(vec4_id, OpIsNan(bvec4_id, product), s2, product);
            OpReturnValue(res);
            OpFunctionEnd();
        }
        if (uses_offset_reg) {
            const Id fn_type = TypeFunction(vec4_id, i32_id, i32_id);
            get_offset_reg_func_id =
                OpFunction(vec4_id, spv::FunctionControlMask::MaskNone, fn_type);
            const Id base_index = OpFunctionParameter(i32_id);
            const Id offset = OpFunctionParameter(i32_id);
            AddLabel(OpLabel());
            const Id ge_min = OpSGreaterThanEqual(bool_id, offset, ConstS32(-128));
            const Id le_max = OpSLessThanEqual(bool_id, offset, ConstS32(127));
            const Id in_range = OpLogicalAnd(bool_id, ge_min, le_max);
            const Id fixed_offset = OpSelect(i32_id, in_range, offset, ConstS32(0));
            const Id sum = OpIAdd(i32_id, base_index, fixed_offset);
            const Id masked = OpBitwiseAnd(i32_id, sum, ConstS32(0x7F));
            const Id idx_u = OpBitcast(u32_id, masked);
            const Id clamped = OpUMin(u32_id, idx_u, ConstU32(96u));
            const Id ptr = OpAccessChain(ptr_unif_vec4, pica_uniforms_id, ConstS32(2), clamped);
            OpReturnValue(OpLoad(vec4_id, ptr));
            OpFunctionEnd();
        }
    }

    // ---- Operand & register helpers ----

    Id LoadSourceReg(const SourceRegister& source_reg, u32 address_register_index) {
        const u32 index = static_cast<u32>(source_reg.GetIndex());
        switch (source_reg.GetRegisterType()) {
        case RegisterType::Input:
            return OpLoad(vec4_id, vs_in_reg_ids[index]);
        case RegisterType::Temporary:
            return OpLoad(vec4_id, reg_tmp_ids[index]);
        case RegisterType::FloatUniform:
            if (address_register_index != 0) {
                const Id addr_ptr = OpAccessChain(ptr_priv_i32, addr_regs_id,
                                                  ConstU32(address_register_index - 1));
                const Id off = OpLoad(i32_id, addr_ptr);
                return OpFunctionCall(vec4_id, get_offset_reg_func_id,
                                      ConstS32(static_cast<s32>(index)), off);
            } else {
                const Id ptr =
                    OpAccessChain(ptr_unif_vec4, pica_uniforms_id, ConstS32(2), ConstU32(index));
                return OpLoad(vec4_id, ptr);
            }
        default:
            UNREACHABLE();
            return ConstVec4(0.f, 0.f, 0.f, 1.f);
        }
    }

    template <SwizzlePattern::Selector (SwizzlePattern::*getter)(int) const>
    Id SwizzleAndNegate(Id vec4_val, const SwizzlePattern& pattern, bool negate) {
        std::array<u32, 4> sel;
        bool identity = true;
        for (int i = 0; i < 4; ++i) {
            const u32 c = static_cast<u32>((pattern.*getter)(i));
            sel[static_cast<std::size_t>(i)] = c;
            if (c != static_cast<u32>(i)) {
                identity = false;
            }
        }
        Id res = identity ? vec4_val
                          : OpVectorShuffle(vec4_id, vec4_val, vec4_val, sel[0], sel[1], sel[2],
                                            sel[3]);
        if (negate) {
            res = OpFNegate(vec4_id, res);
        }
        return res;
    }

    Id DestRegPtr(const DestRegister& dest_reg, bool& is_output_storage) {
        is_output_storage = false;
        const u32 index = static_cast<u32>(dest_reg.GetIndex());
        switch (dest_reg.GetRegisterType()) {
        case RegisterType::Output:
            if (config.state.output_map[index] < config.state.num_outputs) {
                is_output_storage = extra.use_geometry_shader != 0;
                return vs_out_attr_ids[config.state.output_map[index]];
            }
            return Id{0};
        case RegisterType::Temporary:
            return reg_tmp_ids[index];
        default:
            return Id{0};
        }
    }

    Id MadDestRegPtr(DestRegister dest_reg, bool& is_output_storage) {
        is_output_storage = false;
        if (dest_reg < 0x10) {
            const u32 index = static_cast<u32>(dest_reg.GetIndex());
            if (config.state.output_map[index] < config.state.num_outputs) {
                is_output_storage = extra.use_geometry_shader != 0;
                return vs_out_attr_ids[config.state.output_map[index]];
            }
            return Id{0};
        }
        if (dest_reg < 0x20) {
            return reg_tmp_ids[static_cast<u32>(dest_reg.GetIndex())];
        }
        return Id{0};
    }

    void StoreDestVec4(const SwizzlePattern& swizzle, Id dest_ptr, bool is_output_storage,
                       Id value, bool value_is_scalar) {
        if (!Sirit::ValidId(dest_ptr)) {
            return;
        }
        u32 mask = 0;
        u32 count = 0;
        u32 single_comp = 0;
        for (u32 i = 0; i < 4; ++i) {
            if (swizzle.DestComponentEnabled(static_cast<int>(i))) {
                mask |= (1u << i);
                single_comp = i;
                ++count;
            }
        }
        if (count == 0) {
            return;
        }
        if (count == 4) {
            const Id to_store =
                value_is_scalar ? OpCompositeConstruct(vec4_id, value, value, value, value) : value;
            OpStore(dest_ptr, to_store);
            return;
        }
        if (count == 1) {
            const Id elem =
                value_is_scalar ? value : OpCompositeExtract(f32_id, value, single_comp);
            const Id ptr_comp =
                OpAccessChain(is_output_storage ? ptr_out_f32 : ptr_priv_f32, dest_ptr,
                              ConstU32(single_comp));
            OpStore(ptr_comp, elem);
            return;
        }
        // 2 or 3 components enabled: merge with existing vec4 via OpVectorShuffle.
        const Id old_val = OpLoad(vec4_id, dest_ptr);
        const Id src_vec =
            value_is_scalar ? OpCompositeConstruct(vec4_id, value, value, value, value) : value;
        std::array<u32, 4> shuf;
        for (u32 i = 0; i < 4; ++i) {
            shuf[i] = ((mask >> i) & 1u) ? (4u + i) : i;
        }
        const Id merged =
            OpVectorShuffle(vec4_id, old_val, src_vec, shuf[0], shuf[1], shuf[2], shuf[3]);
        OpStore(dest_ptr, merged);
    }

    Id EmitUniformBool(u32 index, bool invert_test = false) {
        const Id b_ptr = OpAccessChain(ptr_unif_u32, pica_uniforms_id, ConstS32(0));
        const Id b_val = OpLoad(u32_id, b_ptr);
        const Id masked = OpBitwiseAnd(u32_id, b_val, ConstU32(1u << index));
        return invert_test ? OpIEqual(bool_id, masked, ConstU32(0u))
                           : OpINotEqual(bool_id, masked, ConstU32(0u));
    }

    Id EmitCondition(Instruction::FlowControlType flow_control) {
        using Op = Instruction::FlowControlType::Op;
        const Id cc = OpLoad(bvec2_id, cond_code_id);
        auto get_comp = [&](u32 comp, bool ref) {
            Id c = OpCompositeExtract(bool_id, cc, comp);
            return ref ? c : OpLogicalNot(bool_id, c);
        };
        switch (flow_control.op) {
        case Op::JustX:
            return get_comp(0u, flow_control.refx.Value() != 0);
        case Op::JustY:
            return get_comp(1u, flow_control.refy.Value() != 0);
        case Op::Or:
            return OpLogicalOr(bool_id, get_comp(0u, flow_control.refx.Value() != 0),
                               get_comp(1u, flow_control.refy.Value() != 0));
        case Op::And:
            return OpLogicalAnd(bool_id, get_comp(0u, flow_control.refx.Value() != 0),
                                get_comp(1u, flow_control.refy.Value() != 0));
        default:
            UNREACHABLE();
            return ConstantFalse(bool_id);
        }
    }

    // ---- Subroutine & instruction emission ----

    struct EmitState {
        bool straight_jumps{};
        u32 straight_label{};
        Id jmp_to_var{};
        Id switch_merge{};
        Id loop_var{};
        bool terminated{};
        std::vector<Id> straight_guard_merges;
    };

    void EmitAddJump(u32 target, EmitState& st) {
        OpStore(st.jmp_to_var, ConstU32(target));
        if (!st.straight_jumps) {
            OpBranch(st.switch_merge);
            st.terminated = true;
        }
    }

    void EmitCallSubroutine(const Subroutine& sub, EmitState& st) {
        const Id callee_id = sub_infos.at(SubKey(sub.begin, sub.end)).func_id;
        ASSERT(Sirit::ValidId(callee_id));
        const Id ended = OpFunctionCall(bool_id, callee_id);
        if (sub.exit_method == ExitMethod::AlwaysEnd) {
            OpReturnValue(ConstantTrue(bool_id));
            st.terminated = true;
        } else if (sub.exit_method == ExitMethod::Conditional) {
            const Id ret_label = OpLabel();
            const Id cont_label = OpLabel();
            OpSelectionMerge(cont_label, spv::SelectionControlMask::MaskNone);
            OpBranchConditional(ended, ret_label, cont_label);
            AddLabel(ret_label);
            OpReturnValue(ConstantTrue(bool_id));
            AddLabel(cont_label);
        }
    }

    u32 EmitInstr(u32 offset, EmitState& st) {
        const Instruction instr = {program_code[offset]};
        const std::size_t swizzle_offset =
            instr.opcode.Value().GetInfo().type == OpCode::Type::MultiplyAdd
                ? instr.mad.operand_desc_id
                : instr.common.operand_desc_id;
        const SwizzlePattern swizzle = {swizzle_data[swizzle_offset]};

        switch (instr.opcode.Value().GetInfo().type) {
        case OpCode::Type::Arithmetic: {
            const bool inv =
                (0 != (instr.opcode.Value().GetInfo().subtype & OpCode::Info::SrcInversed));
            const Id src1_raw =
                LoadSourceReg(instr.common.GetSrc1(inv),
                              !inv ? instr.common.address_register_index.Value() : 0u);
            const Id src1 =
                SwizzleAndNegate<&SwizzlePattern::GetSelectorSrc1>(src1_raw, swizzle,
                                                                   static_cast<bool>(swizzle.negate_src1));

            const auto eff = instr.opcode.Value().EffectiveOpCode();
            auto load_src2 = [&] {
                const Id src2_raw =
                    LoadSourceReg(instr.common.GetSrc2(inv),
                                  inv ? instr.common.address_register_index.Value() : 0u);
                return SwizzleAndNegate<&SwizzlePattern::GetSelectorSrc2>(
                    src2_raw, swizzle, static_cast<bool>(swizzle.negate_src2));
            };

            bool out_storage = false;
            const Id dest_ptr =
                (eff != OpCode::Id::MOVA && eff != OpCode::Id::CMP)
                    ? DestRegPtr(instr.common.dest.Value(), out_storage)
                    : Id{0};

            switch (eff) {
            case OpCode::Id::ADD: {
                const Id src2 = load_src2();
                StoreDestVec4(swizzle, dest_ptr, out_storage, OpFAdd(vec4_id, src1, src2), false);
                break;
            }
            case OpCode::Id::MUL: {
                const Id src2 = load_src2();
                const Id res = sanitize_mul
                                   ? OpFunctionCall(vec4_id, sanitize_mul_func_id, src1, src2)
                                   : OpFMul(vec4_id, src1, src2);
                StoreDestVec4(swizzle, dest_ptr, out_storage, res, false);
                break;
            }
            case OpCode::Id::FLR: {
                StoreDestVec4(swizzle, dest_ptr, out_storage, OpFloor(vec4_id, src1), false);
                break;
            }
            case OpCode::Id::MAX: {
                const Id src2 = load_src2();
                const Id res =
                    sanitize_mul
                        ? OpSelect(vec4_id, OpFOrdGreaterThan(bvec4_id, src1, src2), src1, src2)
                        : OpFMax(vec4_id, src1, src2);
                StoreDestVec4(swizzle, dest_ptr, out_storage, res, false);
                break;
            }
            case OpCode::Id::MIN: {
                const Id src2 = load_src2();
                const Id res =
                    sanitize_mul
                        ? OpSelect(vec4_id, OpFOrdLessThan(bvec4_id, src1, src2), src1, src2)
                        : OpFMin(vec4_id, src1, src2);
                StoreDestVec4(swizzle, dest_ptr, out_storage, res, false);
                break;
            }
            case OpCode::Id::DP3: {
                const Id src2 = load_src2();
                Id dot;
                if (sanitize_mul) {
                    const Id prod = OpFunctionCall(vec4_id, sanitize_mul_func_id, src1, src2);
                    const Id p3 = OpVectorShuffle(vec3_id, prod, prod, 0u, 1u, 2u);
                    dot = OpDot(f32_id, p3,
                                ConstantComposite(vec3_id, ConstF32(1.f), ConstF32(1.f),
                                                  ConstF32(1.f)));
                } else {
                    const Id a3 = OpVectorShuffle(vec3_id, src1, src1, 0u, 1u, 2u);
                    const Id b3 = OpVectorShuffle(vec3_id, src2, src2, 0u, 1u, 2u);
                    dot = OpDot(f32_id, a3, b3);
                }
                StoreDestVec4(swizzle, dest_ptr, out_storage, dot, true);
                break;
            }
            case OpCode::Id::DP4:
            case OpCode::Id::DPH:
            case OpCode::Id::DPHI: {
                const Id src2 = load_src2();
                const Id s1 = (eff == OpCode::Id::DPH || eff == OpCode::Id::DPHI)
                                  ? OpCompositeInsert(vec4_id, ConstF32(1.f), src1, 3u)
                                  : src1;
                Id dot;
                if (sanitize_mul) {
                    const Id prod = OpFunctionCall(vec4_id, sanitize_mul_func_id, s1, src2);
                    dot = OpDot(f32_id, prod, ConstVec4(1.f, 1.f, 1.f, 1.f));
                } else {
                    dot = OpDot(f32_id, s1, src2);
                }
                StoreDestVec4(swizzle, dest_ptr, out_storage, dot, true);
                break;
            }
            case OpCode::Id::RCP: {
                if (Sirit::ValidId(dest_ptr) &&
                    (swizzle.DestComponentEnabled(0) || swizzle.DestComponentEnabled(1) ||
                     swizzle.DestComponentEnabled(2) || swizzle.DestComponentEnabled(3))) {
                    const Id x = OpCompositeExtract(f32_id, src1, 0u);
                    if (!sanitize_mul) {
                        const Id nz = OpFUnordNotEqual(bool_id, x, ConstF32(0.f));
                        const Id then_lbl = OpLabel();
                        const Id merge_lbl = OpLabel();
                        OpSelectionMerge(merge_lbl, spv::SelectionControlMask::MaskNone);
                        OpBranchConditional(nz, then_lbl, merge_lbl);
                        AddLabel(then_lbl);
                        StoreDestVec4(swizzle, dest_ptr, out_storage,
                                      OpFDiv(f32_id, ConstF32(1.f), x), true);
                        OpBranch(merge_lbl);
                        AddLabel(merge_lbl);
                    } else {
                        StoreDestVec4(swizzle, dest_ptr, out_storage,
                                      OpFDiv(f32_id, ConstF32(1.f), x), true);
                    }
                }
                break;
            }
            case OpCode::Id::RSQ: {
                if (Sirit::ValidId(dest_ptr) &&
                    (swizzle.DestComponentEnabled(0) || swizzle.DestComponentEnabled(1) ||
                     swizzle.DestComponentEnabled(2) || swizzle.DestComponentEnabled(3))) {
                    const Id x = OpCompositeExtract(f32_id, src1, 0u);
                    if (!sanitize_mul) {
                        const Id pos = OpFOrdGreaterThan(bool_id, x, ConstF32(0.f));
                        const Id then_lbl = OpLabel();
                        const Id merge_lbl = OpLabel();
                        OpSelectionMerge(merge_lbl, spv::SelectionControlMask::MaskNone);
                        OpBranchConditional(pos, then_lbl, merge_lbl);
                        AddLabel(then_lbl);
                        StoreDestVec4(swizzle, dest_ptr, out_storage, OpInverseSqrt(f32_id, x),
                                      true);
                        OpBranch(merge_lbl);
                        AddLabel(merge_lbl);
                    } else {
                        StoreDestVec4(swizzle, dest_ptr, out_storage, OpInverseSqrt(f32_id, x),
                                      true);
                    }
                }
                break;
            }
            case OpCode::Id::MOVA: {
                for (u32 c = 0; c < 2; ++c) {
                    if (swizzle.DestComponentEnabled(static_cast<int>(c))) {
                        const Id f = OpCompositeExtract(f32_id, src1, c);
                        const Id iv = OpConvertFToS(i32_id, f);
                        const Id ptr = OpAccessChain(ptr_priv_i32, addr_regs_id, ConstU32(c));
                        OpStore(ptr, iv);
                    }
                }
                break;
            }
            case OpCode::Id::MOV: {
                StoreDestVec4(swizzle, dest_ptr, out_storage, src1, false);
                break;
            }
            case OpCode::Id::SGE:
            case OpCode::Id::SGEI: {
                const Id src2 = load_src2();
                const Id cmp = OpFOrdGreaterThanEqual(bvec4_id, src1, src2);
                const Id res = OpSelect(vec4_id, cmp, ConstVec4(1.f, 1.f, 1.f, 1.f),
                                        ConstVec4(0.f, 0.f, 0.f, 0.f));
                StoreDestVec4(swizzle, dest_ptr, out_storage, res, false);
                break;
            }
            case OpCode::Id::SLT:
            case OpCode::Id::SLTI: {
                const Id src2 = load_src2();
                const Id cmp = OpFOrdLessThan(bvec4_id, src1, src2);
                const Id res = OpSelect(vec4_id, cmp, ConstVec4(1.f, 1.f, 1.f, 1.f),
                                        ConstVec4(0.f, 0.f, 0.f, 0.f));
                StoreDestVec4(swizzle, dest_ptr, out_storage, res, false);
                break;
            }
            case OpCode::Id::CMP: {
                using CompareOp = Instruction::Common::CompareOpType::Op;
                const Id src2 = load_src2();
                const CompareOp op_x = instr.common.compare_op.x.Value();
                const CompareOp op_y = instr.common.compare_op.y.Value();
                auto emit_cmp = [&](CompareOp op, Id type, Id a, Id b) -> std::optional<Id> {
                    switch (op) {
                    case CompareOp::Equal:
                        return OpFOrdEqual(type, a, b);
                    case CompareOp::NotEqual:
                        return OpFUnordNotEqual(type, a, b);
                    case CompareOp::LessThan:
                        return OpFOrdLessThan(type, a, b);
                    case CompareOp::LessEqual:
                        return OpFOrdLessThanEqual(type, a, b);
                    case CompareOp::GreaterThan:
                        return OpFOrdGreaterThan(type, a, b);
                    case CompareOp::GreaterEqual:
                        return OpFOrdGreaterThanEqual(type, a, b);
                    default:
                        LOG_ERROR(HW_GPU, "Unknown compare mode {:x}", static_cast<u32>(op));
                        return std::nullopt;
                    }
                };
                if (op_x == op_y) {
                    const Id a2 = OpVectorShuffle(vec2_id, src1, src1, 0u, 1u);
                    const Id b2 = OpVectorShuffle(vec2_id, src2, src2, 0u, 1u);
                    if (const auto res = emit_cmp(op_x, bvec2_id, a2, b2)) {
                        OpStore(cond_code_id, *res);
                    }
                } else {
                    const auto rx = emit_cmp(op_x, bool_id, OpCompositeExtract(f32_id, src1, 0u),
                                             OpCompositeExtract(f32_id, src2, 0u));
                    const auto ry = emit_cmp(op_y, bool_id, OpCompositeExtract(f32_id, src1, 1u),
                                             OpCompositeExtract(f32_id, src2, 1u));
                    if (rx && ry) {
                        OpStore(cond_code_id, OpCompositeConstruct(bvec2_id, *rx, *ry));
                    }
                }
                break;
            }
            case OpCode::Id::EX2: {
                const Id x = OpCompositeExtract(f32_id, src1, 0u);
                StoreDestVec4(swizzle, dest_ptr, out_storage, OpExp2(f32_id, x), true);
                break;
            }
            case OpCode::Id::LG2: {
                const Id x = OpCompositeExtract(f32_id, src1, 0u);
                StoreDestVec4(swizzle, dest_ptr, out_storage, OpLog2(f32_id, x), true);
                break;
            }
            default:
                throw DecompileFail("Unhandled arithmetic instruction");
            }
            break;
        }

        case OpCode::Type::MultiplyAdd: {
            const auto eff = instr.opcode.Value().EffectiveOpCode();
            const bool inv = eff == OpCode::Id::MADI;
            const Id s1_raw = LoadSourceReg(instr.mad.GetSrc1(inv), 0u);
            const Id s1 = SwizzleAndNegate<&SwizzlePattern::GetSelectorSrc1>(
                s1_raw, swizzle, static_cast<bool>(swizzle.negate_src1));
            const Id s2_raw = LoadSourceReg(instr.mad.GetSrc2(inv),
                                            !inv ? instr.mad.address_register_index.Value() : 0u);
            const Id s2 = SwizzleAndNegate<&SwizzlePattern::GetSelectorSrc2>(
                s2_raw, swizzle, static_cast<bool>(swizzle.negate_src2));
            const Id s3_raw = LoadSourceReg(instr.mad.GetSrc3(inv),
                                            inv ? instr.mad.address_register_index.Value() : 0u);
            const Id s3 = SwizzleAndNegate<&SwizzlePattern::GetSelectorSrc3>(
                s3_raw, swizzle, static_cast<bool>(swizzle.negate_src3));

            bool out_storage = false;
            const Id dest_ptr = MadDestRegPtr(instr.mad.dest.Value(), out_storage);
            const Id prod = sanitize_mul ? OpFunctionCall(vec4_id, sanitize_mul_func_id, s1, s2)
                                         : OpFMul(vec4_id, s1, s2);
            StoreDestVec4(swizzle, dest_ptr, out_storage, OpFAdd(vec4_id, prod, s3), false);
            break;
        }

        default: {
            switch (instr.opcode.Value()) {
            case OpCode::Id::END: {
                OpReturnValue(ConstantTrue(bool_id));
                st.terminated = true;
                return PROGRAM_END;
            }
            case OpCode::Id::JMPC:
            case OpCode::Id::JMPU: {
                if (const auto jumps = ResolveBoolTest(instr, known_bools)) {
                    if (*jumps) {
                        EmitAddJump(instr.flow_control.dest_offset.Value(), st);
                        return PROGRAM_END;
                    }
                    break;
                }
                const Id cond =
                    instr.opcode.Value() == OpCode::Id::JMPC
                        ? EmitCondition(instr.flow_control)
                        : EmitUniformBool(instr.flow_control.bool_uniform_id,
                                          (instr.flow_control.num_instructions & 1) != 0);
                const Id then_lbl = OpLabel();
                const Id merge_lbl = OpLabel();
                OpSelectionMerge(merge_lbl, spv::SelectionControlMask::MaskNone);
                OpBranchConditional(cond, then_lbl, merge_lbl);
                AddLabel(then_lbl);
                EmitAddJump(instr.flow_control.dest_offset.Value(), st);
                if (!st.terminated) {
                    OpBranch(merge_lbl);
                }
                AddLabel(merge_lbl);
                st.terminated = false;

                if (st.straight_jumps) {
                    const Id stay = OpIEqual(bool_id, OpLoad(u32_id, st.jmp_to_var),
                                             ConstU32(st.straight_label));
                    const Id body_lbl = OpLabel();
                    const Id guard_merge = OpLabel();
                    OpSelectionMerge(guard_merge, spv::SelectionControlMask::MaskNone);
                    OpBranchConditional(stay, body_lbl, guard_merge);
                    AddLabel(body_lbl);
                    st.straight_guard_merges.push_back(guard_merge);
                }
                break;
            }
            case OpCode::Id::CALL:
            case OpCode::Id::CALLC:
            case OpCode::Id::CALLU: {
                const auto calls = ResolveBoolTest(instr, known_bools);
                if (calls && !*calls) {
                    break;
                }
                const auto& call_sub = GetSubroutine(instr.flow_control.dest_offset,
                                                     instr.flow_control.dest_offset +
                                                         instr.flow_control.num_instructions);
                if (instr.opcode.Value() == OpCode::Id::CALL || calls) {
                    EmitCallSubroutine(call_sub, st);
                    if (call_sub.exit_method == ExitMethod::AlwaysEnd) {
                        return PROGRAM_END;
                    }
                } else {
                    const Id cond = instr.opcode.Value() == OpCode::Id::CALLC
                                        ? EmitCondition(instr.flow_control)
                                        : EmitUniformBool(instr.flow_control.bool_uniform_id);
                    const Id then_lbl = OpLabel();
                    const Id merge_lbl = OpLabel();
                    OpSelectionMerge(merge_lbl, spv::SelectionControlMask::MaskNone);
                    OpBranchConditional(cond, then_lbl, merge_lbl);
                    AddLabel(then_lbl);
                    EmitCallSubroutine(call_sub, st);
                    if (!st.terminated) {
                        OpBranch(merge_lbl);
                    }
                    AddLabel(merge_lbl);
                    st.terminated = false;
                }
                break;
            }
            case OpCode::Id::NOP:
            case OpCode::Id::EMIT:
            case OpCode::Id::SETEMIT:
                break;
            case OpCode::Id::IFC:
            case OpCode::Id::IFU: {
                const u32 if_offset = offset + 1;
                const u32 else_offset = instr.flow_control.dest_offset;
                const u32 endif_offset = else_offset + instr.flow_control.num_instructions;

                if (const auto first_branch = ResolveBoolTest(instr, known_bools)) {
                    if (*first_branch || else_offset != endif_offset) {
                        const auto& branch_sub = *first_branch
                                                     ? GetSubroutine(if_offset, else_offset)
                                                     : GetSubroutine(else_offset, endif_offset);
                        EmitCallSubroutine(branch_sub, st);
                        if (branch_sub.exit_method == ExitMethod::AlwaysEnd) {
                            return PROGRAM_END;
                        }
                    }
                    return endif_offset;
                }

                const Id cond = instr.opcode.Value() == OpCode::Id::IFC
                                    ? EmitCondition(instr.flow_control)
                                    : EmitUniformBool(instr.flow_control.bool_uniform_id);
                const auto& if_sub = GetSubroutine(if_offset, else_offset);
                const Id then_lbl = OpLabel();
                const Id merge_lbl = OpLabel();
                if (instr.flow_control.num_instructions != 0) {
                    const auto& else_sub = GetSubroutine(else_offset, endif_offset);
                    const Id else_lbl = OpLabel();
                    OpSelectionMerge(merge_lbl, spv::SelectionControlMask::MaskNone);
                    OpBranchConditional(cond, then_lbl, else_lbl);

                    AddLabel(then_lbl);
                    st.terminated = false;
                    EmitCallSubroutine(if_sub, st);
                    const bool then_term = st.terminated;
                    if (!then_term) {
                        OpBranch(merge_lbl);
                    }

                    AddLabel(else_lbl);
                    st.terminated = false;
                    EmitCallSubroutine(else_sub, st);
                    const bool else_term = st.terminated;
                    if (!else_term) {
                        OpBranch(merge_lbl);
                    }

                    AddLabel(merge_lbl);
                    if (then_term && else_term) {
                        OpUnreachable();
                        st.terminated = true;
                        return PROGRAM_END;
                    }
                    st.terminated = false;
                    return endif_offset;
                } else {
                    OpSelectionMerge(merge_lbl, spv::SelectionControlMask::MaskNone);
                    OpBranchConditional(cond, then_lbl, merge_lbl);

                    AddLabel(then_lbl);
                    st.terminated = false;
                    EmitCallSubroutine(if_sub, st);
                    if (!st.terminated) {
                        OpBranch(merge_lbl);
                    }

                    AddLabel(merge_lbl);
                    st.terminated = false;
                    return else_offset;
                }
            }
            case OpCode::Id::LOOP: {
                const u32 int_id = instr.flow_control.int_uniform_id.Value();
                const Id iu_ptr =
                    OpAccessChain(ptr_unif_uvec4, pica_uniforms_id, ConstS32(1), ConstU32(int_id));
                const Id iu = OpLoad(uvec4_id, iu_ptr);
                const Id init_z = OpBitcast(i32_id, OpCompositeExtract(u32_id, iu, 1u));
                const Id addr_z_ptr = OpAccessChain(ptr_priv_i32, addr_regs_id, ConstU32(2u));
                OpStore(addr_z_ptr, init_z);
                OpStore(st.loop_var, ConstU32(0u));

                const Id loop_header = OpLabel();
                const Id loop_cond = OpLabel();
                const Id loop_body = OpLabel();
                const Id loop_continue = OpLabel();
                const Id loop_merge = OpLabel();

                OpBranch(loop_header);
                AddLabel(loop_header);
                OpLoopMerge(loop_merge, loop_continue, spv::LoopControlMask::MaskNone);
                OpBranch(loop_cond);

                AddLabel(loop_cond);
                const Id lv = OpLoad(u32_id, st.loop_var);
                const Id bound_x = OpCompositeExtract(u32_id, iu, 0u);
                const Id keep_going = OpULessThanEqual(bool_id, lv, bound_x);
                OpBranchConditional(keep_going, loop_body, loop_merge);

                AddLabel(loop_body);
                st.terminated = false;
                const auto& loop_sub =
                    GetSubroutine(offset + 1, instr.flow_control.dest_offset + 1);
                EmitCallSubroutine(loop_sub, st);
                if (!st.terminated) {
                    OpBranch(loop_continue);
                }

                AddLabel(loop_continue);
                const Id az = OpLoad(i32_id, addr_z_ptr);
                const Id step_z = OpBitcast(i32_id, OpCompositeExtract(u32_id, iu, 2u));
                OpStore(addr_z_ptr, OpIAdd(i32_id, az, step_z));
                const Id lv2 = OpLoad(u32_id, st.loop_var);
                OpStore(st.loop_var, OpIAdd(u32_id, lv2, ConstU32(1u)));
                OpBranch(loop_header);

                AddLabel(loop_merge);
                // Note: even if loop_sub AlwaysEnds, loop_cond can branch to loop_merge if
                // bound_x were somehow not entered (though 0 <= uint is always true), so
                // loop_merge is always structurally reachable and cleanly terminates if needed.
                if (loop_sub.exit_method == ExitMethod::AlwaysEnd) {
                    OpReturnValue(ConstantTrue(bool_id));
                    st.terminated = true;
                    return PROGRAM_END;
                }
                st.terminated = false;
                return instr.flow_control.dest_offset + 1;
            }
            default:
                throw DecompileFail("Unhandled instruction");
            }
            break;
        }
        }
        return offset + 1;
    }

    u32 EmitRange(u32 begin, u32 end, EmitState& st) {
        u32 pc = begin;
        const u32 limit = begin > end ? PROGRAM_END : end;
        while (pc < limit && !st.terminated) {
            pc = EmitInstr(pc, st);
        }
        return pc;
    }

    // Recursively emit all direct callees of `sub` before emitting `sub` itself (post-order DAG).
    void EnsureCalleesEmitted(const Subroutine& sub) {
        const auto scan_range = [&](u32 begin, u32 end) {
            u32 pc = begin;
            const u32 limit = begin > end ? PROGRAM_END : end;
            while (pc < limit) {
                const Instruction instr = {program_code[pc]};
                const auto op = instr.opcode.Value();
                if (op == OpCode::Id::END) {
                    break;
                }
                if (op == OpCode::Id::JMPU) {
                    if (const auto jumps = ResolveBoolTest(instr, known_bools)) {
                        if (*jumps) {
                            break;
                        }
                    }
                    ++pc;
                } else if (op == OpCode::Id::CALL || op == OpCode::Id::CALLC ||
                           op == OpCode::Id::CALLU) {
                    const auto calls = ResolveBoolTest(instr, known_bools);
                    if (!calls || *calls) {
                        const auto& callee = GetSubroutine(instr.flow_control.dest_offset,
                                                           instr.flow_control.dest_offset +
                                                               instr.flow_control.num_instructions);
                        EmitSubroutine(callee);
                        if ((op == OpCode::Id::CALL || calls) &&
                            callee.exit_method == ExitMethod::AlwaysEnd) {
                            break;
                        }
                    }
                    ++pc;
                } else if (op == OpCode::Id::IFC || op == OpCode::Id::IFU) {
                    const u32 if_offset = pc + 1;
                    const u32 else_offset = instr.flow_control.dest_offset;
                    const u32 endif_offset = else_offset + instr.flow_control.num_instructions;
                    if (const auto first_branch = ResolveBoolTest(instr, known_bools)) {
                        if (*first_branch) {
                            const auto& b = GetSubroutine(if_offset, else_offset);
                            EmitSubroutine(b);
                            if (b.exit_method == ExitMethod::AlwaysEnd) {
                                break;
                            }
                        } else if (else_offset != endif_offset) {
                            const auto& b = GetSubroutine(else_offset, endif_offset);
                            EmitSubroutine(b);
                            if (b.exit_method == ExitMethod::AlwaysEnd) {
                                break;
                            }
                        }
                        pc = endif_offset;
                    } else {
                        const auto& if_sub = GetSubroutine(if_offset, else_offset);
                        EmitSubroutine(if_sub);
                        pc = else_offset;
                        if (instr.flow_control.num_instructions != 0) {
                            const auto& else_sub = GetSubroutine(else_offset, endif_offset);
                            EmitSubroutine(else_sub);
                            pc = endif_offset;
                            if (if_sub.exit_method == ExitMethod::AlwaysEnd &&
                                else_sub.exit_method == ExitMethod::AlwaysEnd) {
                                break;
                            }
                        }
                    }
                } else if (op == OpCode::Id::LOOP) {
                    const auto& loop_sub =
                        GetSubroutine(pc + 1, instr.flow_control.dest_offset + 1);
                    EmitSubroutine(loop_sub);
                    pc = instr.flow_control.dest_offset + 1;
                    if (loop_sub.exit_method == ExitMethod::AlwaysEnd) {
                        break;
                    }
                } else {
                    ++pc;
                }
            }
        };

        const SubroutineInfo& info = sub_infos.at(SubKey(sub.begin, sub.end));
        if (sub.labels.empty()) {
            scan_range(sub.begin, sub.end);
        } else {
            for (auto it = info.expanded_labels.begin(); it != info.expanded_labels.end(); ++it) {
                auto next_it = std::next(it);
                const u32 next_label =
                    next_it == info.expanded_labels.end() ? sub.end : *next_it;
                scan_range(*it, next_label);
            }
        }
    }

    Id EmitSubroutine(const Subroutine& sub) {
        SubroutineInfo& info = sub_infos.at(SubKey(sub.begin, sub.end));
        if (Sirit::ValidId(info.func_id)) {
            return info.func_id;
        }
        // Emit all callees first so their Id is defined before OpFunctionCall.
        EnsureCalleesEmitted(sub);

        const Id fn_type = TypeFunction(bool_id);
        const Id func_id = OpFunction(bool_id, spv::FunctionControlMask::MaskNone, fn_type);
        info.func_id = func_id;
        AddLabel(OpLabel());

        EmitState st{};
        st.straight_jumps = info.straight_jumps;
        // All Function-storage OpVariables MUST be at the start of the entry block.
        if (!sub.labels.empty()) {
            st.jmp_to_var = AddLocalVariable(ptr_func_u32, spv::StorageClass::Function);
        }
        if (info.has_loop) {
            st.loop_var = AddLocalVariable(ptr_func_u32, spv::StorageClass::Function);
        }

        if (sub.labels.empty()) {
            EmitRange(sub.begin, sub.end, st);
            if (!st.terminated) {
                OpReturnValue(ConstantFalse(bool_id));
            }
        } else if (info.straight_jumps) {
            OpStore(st.jmp_to_var, ConstU32(sub.begin));
            for (auto it = info.expanded_labels.begin(); it != info.expanded_labels.end(); ++it) {
                const u32 label = *it;
                auto next_it = std::next(it);
                const u32 next_label =
                    next_it == info.expanded_labels.end() ? sub.end : *next_it;

                const Id run_cond =
                    OpULessThanEqual(bool_id, OpLoad(u32_id, st.jmp_to_var), ConstU32(label));
                const Id outer_body = OpLabel();
                const Id outer_merge = OpLabel();
                OpSelectionMerge(outer_merge, spv::SelectionControlMask::MaskNone);
                OpBranchConditional(run_cond, outer_body, outer_merge);

                AddLabel(outer_body);
                OpStore(st.jmp_to_var, ConstU32(label));
                st.straight_label = label;
                st.straight_guard_merges.clear();
                st.terminated = false;

                const u32 compile_end = EmitRange(label, next_label, st);
                if (!st.terminated && compile_end > next_label && compile_end != PROGRAM_END) {
                    EmitAddJump(compile_end, st);
                }
                while (!st.straight_guard_merges.empty()) {
                    const Id gm = st.straight_guard_merges.back();
                    st.straight_guard_merges.pop_back();
                    if (!st.terminated) {
                        OpBranch(gm);
                    }
                    AddLabel(gm);
                    st.terminated = false;
                }
                if (!st.terminated) {
                    OpBranch(outer_merge);
                }
                AddLabel(outer_merge);
                st.terminated = false;
            }
            OpReturnValue(ConstantFalse(bool_id));
        } else {
            OpStore(st.jmp_to_var, ConstU32(sub.begin));

            const Id loop_header = OpLabel();
            const Id loop_body = OpLabel();
            const Id loop_continue = OpLabel();
            const Id loop_merge = OpLabel();
            const Id switch_merge = OpLabel();
            const Id default_label = OpLabel();
            st.switch_merge = switch_merge;

            std::vector<u32> label_values(info.expanded_labels.begin(), info.expanded_labels.end());
            std::vector<Sirit::Literal> switch_literals;
            std::vector<Id> case_labels;
            switch_literals.reserve(label_values.size());
            case_labels.reserve(label_values.size());
            for (u32 lv : label_values) {
                switch_literals.emplace_back(lv);
                case_labels.push_back(OpLabel());
            }

            OpBranch(loop_header);
            AddLabel(loop_header);
            OpLoopMerge(loop_merge, loop_continue, spv::LoopControlMask::MaskNone);
            OpBranch(loop_body);

            AddLabel(loop_body);
            const Id sel = OpLoad(u32_id, st.jmp_to_var);
            OpSelectionMerge(switch_merge, spv::SelectionControlMask::MaskNone);
            OpSwitch(sel, default_label, switch_literals, case_labels);

            for (std::size_t i = 0; i < label_values.size(); ++i) {
                const u32 label = label_values[i];
                const u32 next_label =
                    (i + 1 < label_values.size()) ? label_values[i + 1] : sub.end;
                AddLabel(case_labels[i]);
                st.terminated = false;
                const u32 compile_end = EmitRange(label, next_label, st);
                if (!st.terminated) {
                    if (compile_end > next_label && compile_end != PROGRAM_END) {
                        EmitAddJump(compile_end, st);
                    } else if (i + 1 < label_values.size()) {
                        OpBranch(case_labels[i + 1]);
                    } else {
                        OpBranch(default_label);
                    }
                }
            }

            AddLabel(default_label);
            OpReturnValue(ConstantFalse(bool_id));

            AddLabel(switch_merge);
            OpBranch(loop_continue);

            AddLabel(loop_continue);
            OpBranch(loop_header);

            AddLabel(loop_merge);
            OpReturnValue(ConstantFalse(bool_id));
        }

        OpFunctionEnd();
        return func_id;
    }

    Id EmitSanitizeVertex(Id vtx_pos) {
        const Id z = OpCompositeExtract(f32_id, vtx_pos, 2u);
        const Id w = OpCompositeExtract(f32_id, vtx_pos, 3u);
        const Id ndc_z = OpFDiv(f32_id, z, w);

        const Id c0 = OpLogicalAnd(bool_id, OpFOrdGreaterThan(bool_id, ndc_z, ConstF32(0.f)),
                                   OpFOrdLessThan(bool_id, ndc_z, ConstF32(0.000001f)));
        Id new_z = OpSelect(f32_id, c0, ConstF32(0.f), z);

        const Id c1 = OpLogicalAnd(bool_id, OpFOrdLessThan(bool_id, ndc_z, ConstF32(-1.f)),
                                   OpFOrdGreaterThan(bool_id, ndc_z, ConstF32(-1.00001f)));
        new_z = OpSelect(f32_id, c1, OpFNegate(f32_id, w), new_z);

        return OpCompositeInsert(vec4_id, new_z, vtx_pos, 2u);
    }

    void EmitEntryPoint(Id main_sub_id) {
        AddCapability(spv::Capability::Shader);
        if (!extra.use_geometry_shader && extra.use_clip_planes) {
            AddCapability(spv::Capability::ClipDistance);
        }
        SetMemoryModel(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);

        const Id main_type = TypeFunction(void_id);
        const Id main_func = OpFunction(void_id, spv::FunctionControlMask::MaskNone, main_type);
        AddLabel(OpLabel());

        // 1. Convert typed input attributes to float vec4 (and apply ZeroW if emulated).
        for (u32 i = 0; i < 16; ++i) {
            if (!used_inputs[i]) {
                continue;
            }
            const Id raw = OpLoad(vs_in_typed_types[i], vs_in_typed_ids[i]);
            Id converted = raw;
            if (vs_in_typed_types[i].value == ivec4_id.value) {
                converted = OpConvertSToF(vec4_id, raw);
            } else if (vs_in_typed_types[i].value == uvec4_id.value) {
                converted = OpConvertUToF(vec4_id, raw);
            }
            if (True(extra.load_flags[i] & AttribLoadFlags::ZeroW)) {
                converted = OpCompositeInsert(vec4_id, ConstF32(0.f), converted, 3u);
            }
            OpStore(vs_in_reg_ids[i], converted);
        }

        // 2. Initialize outputs, temps, condition codes, and address registers.
        const Id default_reg = ConstVec4(0.f, 0.f, 0.f, 1.f);
        for (u32 i = 0; i < config.state.num_outputs; ++i) {
            OpStore(vs_out_attr_ids[i], default_reg);
        }
        for (u32 i = 0; i < 16; ++i) {
            if (used_temps[i]) {
                OpStore(reg_tmp_ids[i], default_reg);
            }
        }
        if (uses_cond_code) {
            OpStore(cond_code_id,
                    ConstantComposite(bvec2_id, ConstantFalse(bool_id), ConstantFalse(bool_id)));
        }
        if (uses_addr_reg) {
            OpStore(addr_regs_id,
                    ConstantComposite(ivec3_id, ConstS32(0), ConstS32(0), ConstS32(0)));
        }

        // 3. Execute the PICA vertex shader program.
        OpFunctionCall(bool_id, main_sub_id);

        // 4. Emit vertex outputs (no-op when geometry shader consumes raw vs_out_attr[]).
        if (!extra.use_geometry_shader) {
            const auto semantic_maps = config.state.gs_state.GetSemanticMaps();
            std::array<Id, 16> loaded_attrs{};
            auto load_attr = [&](u32 attrib) -> Id {
                if (!Sirit::ValidId(loaded_attrs[attrib])) {
                    loaded_attrs[attrib] = OpLoad(vec4_id, vs_out_attr_ids[attrib]);
                }
                return loaded_attrs[attrib];
            };
            auto semantic = [&](VSOutputAttributes::Semantic slot_semantic) -> Id {
                const u32 slot = static_cast<u32>(slot_semantic);
                const u32 attrib = semantic_maps[slot].attribute_index;
                const u32 comp = semantic_maps[slot].component_index;
                if (attrib < config.state.num_outputs &&
                    attrib < config.state.gs_state.gs_output_attributes_count) {
                    return OpCompositeExtract(f32_id, load_attr(attrib), comp);
                }
                return ConstF32(1.f);
            };

            Id vtx_pos = OpCompositeConstruct(
                vec4_id, semantic(VSOutputAttributes::POSITION_X),
                semantic(VSOutputAttributes::POSITION_Y), semantic(VSOutputAttributes::POSITION_Z),
                semantic(VSOutputAttributes::POSITION_W));
            vtx_pos = EmitSanitizeVertex(vtx_pos);

            const Id flip_vp = OpINotEqual(
                bool_id, OpLoad(u32_id, OpAccessChain(ptr_unif_u32, vs_data_id, ConstS32(1))),
                ConstU32(0u));
            const Id y_comp = OpCompositeExtract(f32_id, vtx_pos, 1u);
            vtx_pos = OpCompositeInsert(
                vec4_id, OpSelect(f32_id, flip_vp, OpFNegate(f32_id, y_comp), y_comp), vtx_pos, 1u);

            const Id pos_x = OpCompositeExtract(f32_id, vtx_pos, 0u);
            const Id pos_y = OpCompositeExtract(f32_id, vtx_pos, 1u);
            const Id pos_z = OpCompositeExtract(f32_id, vtx_pos, 2u);
            const Id pos_w = OpCompositeExtract(f32_id, vtx_pos, 3u);

            const Id depth_scale =
                OpLoad(f32_id, OpAccessChain(ptr_unif_f32, vs_data_id, ConstS32(2)));
            const Id depth_offset =
                OpLoad(f32_id, OpAccessChain(ptr_unif_f32, vs_data_id, ConstS32(3)));
            const Id w_depth =
                OpFAdd(f32_id, OpFMul(f32_id, pos_z, depth_scale), OpFMul(f32_id, depth_offset, pos_w));
            OpStore(out_w_depth_id, w_depth);

            Id clip_pos =
                OpCompositeConstruct(vec4_id, pos_x, pos_y, OpFNegate(f32_id, pos_z), pos_w);

#ifdef ENABLE_FREECAM
            {
                const Id skip_2d = OpINotEqual(
                    bool_id,
                    OpLoad(u32_id, OpAccessChain(ptr_unif_u32, vs_data_id,
                                                 ConstS32(static_cast<s32>(freecam_skip_2d_member)))),
                    ConstU32(0u));
                const Id cw = OpCompositeExtract(f32_id, clip_pos, 3u);
                const Id is_2d = OpLogicalAnd(
                    bool_id, skip_2d,
                    OpFOrdLessThan(bool_id, OpFAbs(f32_id, OpFSub(f32_id, cw, ConstF32(1.f))),
                                   ConstF32(0.0001f)));
                const auto load_col = [&](u32 c) {
                    return OpLoad(vec4_id,
                                  OpAccessChain(ptr_unif_vec4, vs_data_id,
                                                ConstS32(static_cast<s32>(freecam_mat_member)),
                                                ConstU32(c)));
                };
                Id transformed = OpVectorTimesScalar(vec4_id, load_col(0),
                                                     OpCompositeExtract(f32_id, clip_pos, 0u));
                transformed = OpFAdd(vec4_id, transformed,
                                     OpVectorTimesScalar(vec4_id, load_col(1),
                                                         OpCompositeExtract(f32_id, clip_pos, 1u)));
                transformed = OpFAdd(vec4_id, transformed,
                                     OpVectorTimesScalar(vec4_id, load_col(2),
                                                         OpCompositeExtract(f32_id, clip_pos, 2u)));
                transformed =
                    OpFAdd(vec4_id, transformed, OpVectorTimesScalar(vec4_id, load_col(3), cw));
                clip_pos = OpSelect(
                    vec4_id, OpCompositeConstruct(bvec4_id, is_2d, is_2d, is_2d, is_2d), clip_pos,
                    transformed);
            }
#endif

            if (wide) {
                const Id wide_vec = OpLoad(
                    vec4_id,
                    OpAccessChain(ptr_unif_vec4, vs_data_id, ConstS32(static_cast<s32>(wide_member))));
                const Id cx = OpCompositeExtract(f32_id, clip_pos, 0u);
                const Id cy = OpCompositeExtract(f32_id, clip_pos, 1u);
                const Id cw = OpCompositeExtract(f32_id, clip_pos, 3u);
                const Id is_flat = OpFOrdLessThan(
                    bool_id, OpFAbs(f32_id, OpFSub(f32_id, cw, ConstF32(1.f))), ConstF32(0.0001f));
                const Id new_x = OpSelect(
                    f32_id, is_flat, cx,
                    OpFMul(f32_id, cx, OpCompositeExtract(f32_id, wide_vec, 0u)));
                const Id flat_y = OpFMul(f32_id, cy, OpCompositeExtract(f32_id, wide_vec, 2u));
                const Id snap_h = OpCompositeExtract(f32_id, wide_vec, 3u);
                const Id do_snap = OpFOrdGreaterThan(bool_id, snap_h, ConstF32(0.f));
                const Id safe_h = OpSelect(f32_id, do_snap, snap_h, ConstF32(1.f));
                const Id snapped_flat_y = OpFDiv(
                    f32_id,
                    OpFloor(f32_id,
                            OpFAdd(f32_id, OpFMul(f32_id, flat_y, safe_h), ConstF32(0.5f))),
                    safe_h);
                const Id final_flat_y = OpSelect(f32_id, do_snap, snapped_flat_y, flat_y);
                const Id new_y = OpSelect(
                    f32_id, is_flat, final_flat_y,
                    OpFMul(f32_id, cy, OpCompositeExtract(f32_id, wide_vec, 1u)));
                clip_pos = OpCompositeInsert(vec4_id, new_x, clip_pos, 0u);
                clip_pos = OpCompositeInsert(vec4_id, new_y, clip_pos, 1u);
            }

            OpStore(OpAccessChain(ptr_out_vec4, gl_per_vertex_id, ConstS32(0)), clip_pos);

            if (extra.use_clip_planes) {
                OpStore(OpAccessChain(ptr_out_f32, gl_per_vertex_id, ConstS32(1), ConstS32(0)),
                        OpFNegate(f32_id, pos_z));
                const Id enable_clip1 = OpINotEqual(
                    bool_id, OpLoad(u32_id, OpAccessChain(ptr_unif_u32, vs_data_id, ConstS32(0))),
                    ConstU32(0u));
                const Id clip_coef =
                    OpLoad(vec4_id, OpAccessChain(ptr_unif_vec4, vs_data_id, ConstS32(4)));
                const Id clip1 =
                    OpSelect(f32_id, enable_clip1, OpDot(f32_id, clip_coef, vtx_pos), ConstF32(0.f));
                OpStore(OpAccessChain(ptr_out_f32, gl_per_vertex_id, ConstS32(1), ConstS32(1)),
                        clip1);
            }

            const Id vtx_quat = OpCompositeConstruct(
                vec4_id, semantic(VSOutputAttributes::QUATERNION_X),
                semantic(VSOutputAttributes::QUATERNION_Y),
                semantic(VSOutputAttributes::QUATERNION_Z),
                semantic(VSOutputAttributes::QUATERNION_W));
            if (extra.use_tangent_basis) {
                const auto [basis_normal, basis_tangent] =
                    EmitQuaternionToBasis(*this, bool_id, f32_id, vec3_id, vtx_quat);
                OpStore(out_normquat_id, basis_normal);
                OpStore(out_tangent_id, basis_tangent);
            } else {
                OpStore(out_normquat_id, vtx_quat);
            }

            const Id vtx_color = OpCompositeConstruct(
                vec4_id, semantic(VSOutputAttributes::COLOR_R),
                semantic(VSOutputAttributes::COLOR_G), semantic(VSOutputAttributes::COLOR_B),
                semantic(VSOutputAttributes::COLOR_A));
            OpStore(out_primary_color_id,
                    OpFMin(vec4_id, OpFAbs(vec4_id, vtx_color), ConstVec4(1.f, 1.f, 1.f, 1.f)));

            OpStore(out_texcoord0_id,
                    OpCompositeConstruct(vec2_id, semantic(VSOutputAttributes::TEXCOORD0_U),
                                         semantic(VSOutputAttributes::TEXCOORD0_V)));
            OpStore(out_texcoord1_id,
                    OpCompositeConstruct(vec2_id, semantic(VSOutputAttributes::TEXCOORD1_U),
                                         semantic(VSOutputAttributes::TEXCOORD1_V)));
            OpStore(out_texcoord0_w_id, semantic(VSOutputAttributes::TEXCOORD0_W));
            OpStore(out_view_id,
                    OpCompositeConstruct(vec3_id, semantic(VSOutputAttributes::VIEW_X),
                                         semantic(VSOutputAttributes::VIEW_Y),
                                         semantic(VSOutputAttributes::VIEW_Z)));
            OpStore(out_texcoord2_id,
                    OpCompositeConstruct(vec2_id, semantic(VSOutputAttributes::TEXCOORD2_U),
                                         semantic(VSOutputAttributes::TEXCOORD2_V)));
        }

        OpReturn();
        OpFunctionEnd();
        AddEntryPoint(spv::ExecutionModel::Vertex, main_func, "main", interface_ids);
    }

    const std::set<Subroutine>& subroutines;
    const ProgramCode& program_code;
    const SwizzleData& swizzle_data;
    const PicaVSConfig& config;
    const ExtraVSConfig& extra;
    const KnownBools known_bools;
    const bool sanitize_mul;
    const bool wide;

    std::unordered_map<u64, SubroutineInfo> sub_infos;
    std::array<bool, 16> used_inputs{};
    std::array<bool, 16> used_temps{};
    bool uses_offset_reg{};
    bool uses_sanitize_mul{};
    bool uses_cond_code{};
    bool uses_addr_reg{};

    // Types
    Id void_id{};
    Id bool_id{};
    Id f32_id{};
    Id i32_id{};
    Id u32_id{};
    Id vec2_id{};
    Id vec3_id{};
    Id vec4_id{};
    Id ivec2_id{};
    Id ivec3_id{};
    Id ivec4_id{};
    Id uvec4_id{};
    Id bvec2_id{};
    Id bvec4_id{};

    Id ptr_priv_f32{};
    Id ptr_priv_i32{};
    Id ptr_priv_bool{};
    Id ptr_priv_vec4{};
    Id ptr_priv_ivec3{};
    Id ptr_priv_bvec2{};
    Id ptr_func_u32{};
    Id ptr_unif_u32{};
    Id ptr_unif_f32{};
    Id ptr_unif_vec4{};
    Id ptr_unif_uvec4{};
    Id ptr_out_f32{};
    Id ptr_out_vec4{};

    // Uniforms & interface
    Id pica_uniforms_id{};
    Id vs_data_id{};
#ifdef ENABLE_FREECAM
    u32 freecam_mat_member{};
    u32 freecam_skip_2d_member{};
#endif
    u32 wide_member{};

    boost::container::small_vector<Id, 32> interface_ids;
    std::array<Id, 16> vs_in_typed_ids{};
    std::array<Id, 16> vs_in_typed_types{};
    std::array<Id, 16> vs_in_reg_ids{};
    std::array<Id, 16> vs_out_attr_ids{};
    std::array<Id, 16> reg_tmp_ids{};
    Id cond_code_id{};
    Id addr_regs_id{};

    Id out_primary_color_id{};
    Id out_texcoord0_id{};
    Id out_texcoord1_id{};
    Id out_texcoord2_id{};
    Id out_texcoord0_w_id{};
    Id out_normquat_id{};
    Id out_tangent_id{};
    Id out_view_id{};
    Id out_w_depth_id{};
    Id gl_per_vertex_id{};

    Id sanitize_mul_func_id{};
    Id get_offset_reg_func_id{};
};

} // namespace

std::vector<u32> GenerateVertexShader(const Pica::ShaderSetup& setup, const PicaVSConfig& config,
                                      const ExtraVSConfig& extra) {
    try {
        const auto subroutines =
            ControlFlowAnalyzer(setup.GetProgramCode(), config.state.main_offset,
                                {config.state.bool_uniform_mask, config.state.bool_uniform_values})
                .MoveSubroutines();
        VertexModule module{subroutines, setup.GetProgramCode(), setup.GetSwizzleData(), config,
                            extra};
        module.Generate();
        return module.Assemble();
    } catch (const DecompileFail& exception) {
        LOG_INFO(HW_GPU, "SPIR-V vertex shader generation failed: {}", exception.what());
        return {};
    }
}

namespace {

/// Shared helper base for fixed-function VS/GS stages that emit standard PICA vertex outputs
/// (gl_PerVertex + primary_color, texcoord0..2, texcoord0_w, normquat, view, w_depth) using
/// VSUniformData at set 0, binding 1.
class FixedOutputModule : public Sirit::Module {
public:
    FixedOutputModule(bool use_clip_planes_, bool wide_, bool use_tangent_basis_ = false)
        : Sirit::Module{SPIRV_VERSION_1_3}, use_clip_planes{use_clip_planes_}, wide{wide_},
          use_tangent_basis{use_tangent_basis_} {}

protected:
    Id ConstF32(f32 v) {
        return Constant(f32_id, v);
    }
    Id ConstS32(s32 v) {
        return Constant(i32_id, v);
    }
    Id ConstU32(u32 v) {
        return Constant(u32_id, v);
    }
    Id ConstVec4(f32 x, f32 y, f32 z, f32 w) {
        return ConstantComposite(vec4_id, ConstF32(x), ConstF32(y), ConstF32(z), ConstF32(w));
    }

    void DefineCommonTypesAndOutputs() {
        void_id = TypeVoid();
        bool_id = TypeBool();
        f32_id = TypeFloat(32);
        i32_id = TypeSInt(32);
        u32_id = TypeUInt(32);
        vec2_id = TypeVector(f32_id, 2);
        vec3_id = TypeVector(f32_id, 3);
        vec4_id = TypeVector(f32_id, 4);
        bvec4_id = TypeVector(bool_id, 4);

        ptr_unif_u32 = TypePointer(spv::StorageClass::Uniform, u32_id);
        ptr_unif_f32 = TypePointer(spv::StorageClass::Uniform, f32_id);
        ptr_unif_vec4 = TypePointer(spv::StorageClass::Uniform, vec4_id);
        ptr_out_f32 = TypePointer(spv::StorageClass::Output, f32_id);
        ptr_out_vec4 = TypePointer(spv::StorageClass::Output, vec4_id);
        ptr_in_vec4 = TypePointer(spv::StorageClass::Input, vec4_id);

        // VSUniformData (set = 0, binding = 1)
        boost::container::small_vector<Id, 8> members{
            u32_id,  // 0: enable_clip1 (offset 0)
            u32_id,  // 1: flip_viewport (offset 4)
            f32_id,  // 2: depth_scale (offset 8)
            f32_id,  // 3: depth_offset (offset 12)
            vec4_id, // 4: clip_coef (offset 16)
        };
        boost::container::small_vector<u32, 8> offsets{0u, 4u, 8u, 12u, 16u};
#ifdef ENABLE_FREECAM
        const Id freecam_mat_arr_id = TypeArray(vec4_id, ConstU32(4u));
        Decorate(freecam_mat_arr_id, spv::Decoration::ArrayStride, 16u);
        freecam_mat_member = static_cast<u32>(members.size());
        members.push_back(freecam_mat_arr_id);
        offsets.push_back(32u);
        freecam_skip_2d_member = static_cast<u32>(members.size());
        members.push_back(u32_id);
        offsets.push_back(96u);
        if (wide) {
            wide_member = static_cast<u32>(members.size());
            members.push_back(vec4_id);
            offsets.push_back(112u);
        }
#else
        if (wide) {
            wide_member = static_cast<u32>(members.size());
            members.push_back(vec4_id);
            offsets.push_back(32u);
        }
#endif
        const Id vs_struct_id = TypeStruct(members);
        for (u32 i = 0; i < static_cast<u32>(offsets.size()); ++i) {
            MemberDecorate(vs_struct_id, i, spv::Decoration::Offset, offsets[i]);
        }
        Decorate(vs_struct_id, spv::Decoration::Block);

        vs_data_id = AddGlobalVariable(TypePointer(spv::StorageClass::Uniform, vs_struct_id),
                                       spv::StorageClass::Uniform);
        Decorate(vs_data_id, spv::Decoration::DescriptorSet, 0u);
        Decorate(vs_data_id, spv::Decoration::Binding, 1u);

        // Standard vertex interface outputs
        out_primary_color_id = DefineOutput(vec4_id, ATTRIBUTE_COLOR);
        out_texcoord0_id = DefineOutput(vec2_id, ATTRIBUTE_TEXCOORD0);
        out_texcoord1_id = DefineOutput(vec2_id, ATTRIBUTE_TEXCOORD1);
        out_texcoord2_id = DefineOutput(vec2_id, ATTRIBUTE_TEXCOORD2);
        out_texcoord0_w_id = DefineOutput(f32_id, ATTRIBUTE_TEXCOORD0_W);
        if (use_tangent_basis) {
            out_normquat_id = DefineOutput(vec3_id, ATTRIBUTE_NORMQUAT);
            out_tangent_id = DefineOutput(vec3_id, ATTRIBUTE_TANGENT);
        } else {
            out_normquat_id = DefineOutput(vec4_id, ATTRIBUTE_NORMQUAT);
        }
        out_view_id = DefineOutput(vec3_id, ATTRIBUTE_VIEW);
        out_w_depth_id = DefineOutput(f32_id, ATTRIBUTE_W_DEPTH);

        Id per_vertex_struct;
        if (use_clip_planes) {
            const Id clip_arr_id = TypeArray(f32_id, ConstU32(2u));
            per_vertex_struct = TypeStruct(vec4_id, clip_arr_id);
            MemberDecorate(per_vertex_struct, 0u, spv::Decoration::Invariant);
            MemberDecorate(per_vertex_struct, 0u, spv::Decoration::BuiltIn,
                           static_cast<u32>(spv::BuiltIn::Position));
            MemberDecorate(per_vertex_struct, 1u, spv::Decoration::BuiltIn,
                           static_cast<u32>(spv::BuiltIn::ClipDistance));
        } else {
            per_vertex_struct = TypeStruct(vec4_id);
            MemberDecorate(per_vertex_struct, 0u, spv::Decoration::Invariant);
            MemberDecorate(per_vertex_struct, 0u, spv::Decoration::BuiltIn,
                           static_cast<u32>(spv::BuiltIn::Position));
        }
        Decorate(per_vertex_struct, spv::Decoration::Block);

        gl_per_vertex_id = AddGlobalVariable(
            TypePointer(spv::StorageClass::Output, per_vertex_struct), spv::StorageClass::Output);
        interface_ids.push_back(gl_per_vertex_id);
    }

    Id DefineInput(Id type, u32 location) {
        const Id var = AddGlobalVariable(TypePointer(spv::StorageClass::Input, type),
                                         spv::StorageClass::Input);
        Decorate(var, spv::Decoration::Location, location);
        interface_ids.push_back(var);
        return var;
    }

    Id DefineOutput(Id type, u32 location) {
        const Id var = AddGlobalVariable(TypePointer(spv::StorageClass::Output, type),
                                         spv::StorageClass::Output);
        Decorate(var, spv::Decoration::Location, location);
        interface_ids.push_back(var);
        return var;
    }

    void EmitPositionAndClip(Id raw_pos) {
        // SanitizeVertex
        const Id z = OpCompositeExtract(f32_id, raw_pos, 2u);
        const Id w = OpCompositeExtract(f32_id, raw_pos, 3u);
        const Id ndc_z = OpFDiv(f32_id, z, w);
        const Id c0 = OpLogicalAnd(bool_id, OpFOrdGreaterThan(bool_id, ndc_z, ConstF32(0.f)),
                                   OpFOrdLessThan(bool_id, ndc_z, ConstF32(0.000001f)));
        Id new_z = OpSelect(f32_id, c0, ConstF32(0.f), z);
        const Id c1 = OpLogicalAnd(bool_id, OpFOrdLessThan(bool_id, ndc_z, ConstF32(-1.f)),
                                   OpFOrdGreaterThan(bool_id, ndc_z, ConstF32(-1.00001f)));
        new_z = OpSelect(f32_id, c1, OpFNegate(f32_id, w), new_z);
        Id vtx_pos = OpCompositeInsert(vec4_id, new_z, raw_pos, 2u);

        // flip_viewport
        const Id flip_vp = OpINotEqual(
            bool_id, OpLoad(u32_id, OpAccessChain(ptr_unif_u32, vs_data_id, ConstS32(1))),
            ConstU32(0u));
        const Id y_comp = OpCompositeExtract(f32_id, vtx_pos, 1u);
        vtx_pos = OpCompositeInsert(
            vec4_id, OpSelect(f32_id, flip_vp, OpFNegate(f32_id, y_comp), y_comp), vtx_pos, 1u);

        const Id pos_x = OpCompositeExtract(f32_id, vtx_pos, 0u);
        const Id pos_y = OpCompositeExtract(f32_id, vtx_pos, 1u);
        const Id pos_z = OpCompositeExtract(f32_id, vtx_pos, 2u);
        const Id pos_w = OpCompositeExtract(f32_id, vtx_pos, 3u);

        // w_depth
        const Id depth_scale =
            OpLoad(f32_id, OpAccessChain(ptr_unif_f32, vs_data_id, ConstS32(2)));
        const Id depth_offset =
            OpLoad(f32_id, OpAccessChain(ptr_unif_f32, vs_data_id, ConstS32(3)));
        OpStore(out_w_depth_id, OpFAdd(f32_id, OpFMul(f32_id, pos_z, depth_scale),
                                       OpFMul(f32_id, depth_offset, pos_w)));

        Id clip_pos = OpCompositeConstruct(vec4_id, pos_x, pos_y, OpFNegate(f32_id, pos_z), pos_w);

#ifdef ENABLE_FREECAM
        {
            const Id skip_2d = OpINotEqual(
                bool_id,
                OpLoad(u32_id, OpAccessChain(ptr_unif_u32, vs_data_id,
                                             ConstS32(static_cast<s32>(freecam_skip_2d_member)))),
                ConstU32(0u));
            const Id cw = OpCompositeExtract(f32_id, clip_pos, 3u);
            const Id is_2d = OpLogicalAnd(
                bool_id, skip_2d,
                OpFOrdLessThan(bool_id, OpFAbs(f32_id, OpFSub(f32_id, cw, ConstF32(1.f))),
                               ConstF32(0.0001f)));
            const auto load_col = [&](u32 c) {
                return OpLoad(vec4_id,
                              OpAccessChain(ptr_unif_vec4, vs_data_id,
                                            ConstS32(static_cast<s32>(freecam_mat_member)),
                                            ConstU32(c)));
            };
            Id transformed = OpVectorTimesScalar(vec4_id, load_col(0),
                                                 OpCompositeExtract(f32_id, clip_pos, 0u));
            transformed = OpFAdd(vec4_id, transformed,
                                 OpVectorTimesScalar(vec4_id, load_col(1),
                                                     OpCompositeExtract(f32_id, clip_pos, 1u)));
            transformed = OpFAdd(vec4_id, transformed,
                                 OpVectorTimesScalar(vec4_id, load_col(2),
                                                     OpCompositeExtract(f32_id, clip_pos, 2u)));
            transformed =
                OpFAdd(vec4_id, transformed, OpVectorTimesScalar(vec4_id, load_col(3), cw));
            clip_pos = OpSelect(vec4_id, OpCompositeConstruct(bvec4_id, is_2d, is_2d, is_2d, is_2d),
                                clip_pos, transformed);
        }
#endif

        if (wide) {
            const Id wide_vec = OpLoad(
                vec4_id,
                OpAccessChain(ptr_unif_vec4, vs_data_id, ConstS32(static_cast<s32>(wide_member))));
            const Id cx = OpCompositeExtract(f32_id, clip_pos, 0u);
            const Id cy = OpCompositeExtract(f32_id, clip_pos, 1u);
            const Id cw = OpCompositeExtract(f32_id, clip_pos, 3u);
            const Id is_flat = OpFOrdLessThan(
                bool_id, OpFAbs(f32_id, OpFSub(f32_id, cw, ConstF32(1.f))), ConstF32(0.0001f));
            const Id new_x = OpSelect(f32_id, is_flat, cx,
                                      OpFMul(f32_id, cx, OpCompositeExtract(f32_id, wide_vec, 0u)));
            const Id flat_y = OpFMul(f32_id, cy, OpCompositeExtract(f32_id, wide_vec, 2u));
            const Id snap_h = OpCompositeExtract(f32_id, wide_vec, 3u);
            const Id do_snap = OpFOrdGreaterThan(bool_id, snap_h, ConstF32(0.f));
            const Id safe_h = OpSelect(f32_id, do_snap, snap_h, ConstF32(1.f));
            const Id snapped_flat_y = OpFDiv(
                f32_id,
                OpFloor(f32_id, OpFAdd(f32_id, OpFMul(f32_id, flat_y, safe_h), ConstF32(0.5f))),
                safe_h);
            const Id final_flat_y = OpSelect(f32_id, do_snap, snapped_flat_y, flat_y);
            const Id new_y =
                OpSelect(f32_id, is_flat, final_flat_y,
                         OpFMul(f32_id, cy, OpCompositeExtract(f32_id, wide_vec, 1u)));
            clip_pos = OpCompositeInsert(vec4_id, new_x, clip_pos, 0u);
            clip_pos = OpCompositeInsert(vec4_id, new_y, clip_pos, 1u);
        }

        OpStore(OpAccessChain(ptr_out_vec4, gl_per_vertex_id, ConstS32(0)), clip_pos);

        if (use_clip_planes) {
            OpStore(OpAccessChain(ptr_out_f32, gl_per_vertex_id, ConstS32(1), ConstS32(0)),
                    OpFNegate(f32_id, pos_z));
            const Id enable_clip1 = OpINotEqual(
                bool_id, OpLoad(u32_id, OpAccessChain(ptr_unif_u32, vs_data_id, ConstS32(0))),
                ConstU32(0u));
            const Id clip_coef =
                OpLoad(vec4_id, OpAccessChain(ptr_unif_vec4, vs_data_id, ConstS32(4)));
            const Id clip1 =
                OpSelect(f32_id, enable_clip1, OpDot(f32_id, clip_coef, vtx_pos), ConstF32(0.f));
            OpStore(OpAccessChain(ptr_out_f32, gl_per_vertex_id, ConstS32(1), ConstS32(1)), clip1);
        }
    }

    const bool use_clip_planes;
    const bool wide;
    const bool use_tangent_basis;

    Id void_id{};
    Id bool_id{};
    Id f32_id{};
    Id i32_id{};
    Id u32_id{};
    Id vec2_id{};
    Id vec3_id{};
    Id vec4_id{};
    Id bvec4_id{};

    Id ptr_unif_u32{};
    Id ptr_unif_f32{};
    Id ptr_unif_vec4{};
    Id ptr_out_f32{};
    Id ptr_out_vec4{};
    Id ptr_in_vec4{};

    Id vs_data_id{};
#ifdef ENABLE_FREECAM
    u32 freecam_mat_member{};
    u32 freecam_skip_2d_member{};
#endif
    u32 wide_member{};

    boost::container::small_vector<Id, 32> interface_ids;
    Id out_primary_color_id{};
    Id out_texcoord0_id{};
    Id out_texcoord1_id{};
    Id out_texcoord2_id{};
    Id out_texcoord0_w_id{};
    Id out_normquat_id{};
    Id out_tangent_id{};
    Id out_view_id{};
    Id out_w_depth_id{};
    Id gl_per_vertex_id{};
};

class TrivialVertexModule : public FixedOutputModule {
public:
    TrivialVertexModule(bool use_clip_planes_, bool wide_, bool use_tangent_basis_)
        : FixedOutputModule{use_clip_planes_, wide_, use_tangent_basis_} {}

    void Generate() {
        DefineCommonTypesAndOutputs();

        const Id in_pos = DefineInput(vec4_id, ATTRIBUTE_POSITION);
        const Id in_color = DefineInput(vec4_id, ATTRIBUTE_COLOR);
        const Id in_tc0 = DefineInput(vec2_id, ATTRIBUTE_TEXCOORD0);
        const Id in_tc1 = DefineInput(vec2_id, ATTRIBUTE_TEXCOORD1);
        const Id in_tc2 = DefineInput(vec2_id, ATTRIBUTE_TEXCOORD2);
        const Id in_tc0_w = DefineInput(f32_id, ATTRIBUTE_TEXCOORD0_W);
        const Id in_normquat = DefineInput(vec4_id, ATTRIBUTE_NORMQUAT);
        const Id in_view = DefineInput(vec3_id, ATTRIBUTE_VIEW);

        AddCapability(spv::Capability::Shader);
        if (use_clip_planes) {
            AddCapability(spv::Capability::ClipDistance);
        }
        SetMemoryModel(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);

        const Id main_func =
            OpFunction(void_id, spv::FunctionControlMask::MaskNone, TypeFunction(void_id));
        AddLabel(OpLabel());

        OpStore(out_primary_color_id, OpLoad(vec4_id, in_color));
        OpStore(out_texcoord0_id, OpLoad(vec2_id, in_tc0));
        OpStore(out_texcoord1_id, OpLoad(vec2_id, in_tc1));
        OpStore(out_texcoord2_id, OpLoad(vec2_id, in_tc2));
        OpStore(out_texcoord0_w_id, OpLoad(f32_id, in_tc0_w));
        if (use_tangent_basis) {
            const auto [basis_normal, basis_tangent] =
                EmitQuaternionToBasis(*this, bool_id, f32_id, vec3_id, OpLoad(vec4_id, in_normquat));
            OpStore(out_normquat_id, basis_normal);
            OpStore(out_tangent_id, basis_tangent);
        } else {
            OpStore(out_normquat_id, OpLoad(vec4_id, in_normquat));
        }
        OpStore(out_view_id, OpLoad(vec3_id, in_view));
        EmitPositionAndClip(OpLoad(vec4_id, in_pos));

        OpReturn();
        OpFunctionEnd();
        AddEntryPoint(spv::ExecutionModel::Vertex, main_func, "main", interface_ids);
    }
};

class FixedGeometryModule : public FixedOutputModule {
public:
    FixedGeometryModule(const PicaGSConfigState& state_, const ExtraFixedGSConfig& extra_)
        : FixedOutputModule{extra_.use_clip_planes != 0, true}, state{state_} {}

    void Generate() {
        DefineCommonTypesAndOutputs();

        const Id in_attr_arr_type = TypeArray(vec4_id, ConstU32(3u));
        std::array<Id, 16> in_attr_ids{};
        for (u32 i = 0; i < state.vs_output_attributes_count; ++i) {
            in_attr_ids[i] = DefineInput(in_attr_arr_type, i);
        }

        AddCapability(spv::Capability::Geometry);
        if (use_clip_planes) {
            AddCapability(spv::Capability::ClipDistance);
        }
        SetMemoryModel(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);

        const Id main_func =
            OpFunction(void_id, spv::FunctionControlMask::MaskNone, TypeFunction(void_id));
        AddLabel(OpLabel());

        const auto semantic_maps = state.GetSemanticMaps();
        std::array<std::array<Id, 16>, 3> loaded_attrs{};
        const auto load_attr = [&](u32 vtx, u32 attrib) -> Id {
            if (!Sirit::ValidId(loaded_attrs[vtx][attrib])) {
                const Id ptr = OpAccessChain(ptr_in_vec4, in_attr_ids[attrib], ConstU32(vtx));
                loaded_attrs[vtx][attrib] = OpLoad(vec4_id, ptr);
            }
            return loaded_attrs[vtx][attrib];
        };
        const auto semantic = [&](u32 vtx, VSOutputAttributes::Semantic slot_semantic) -> Id {
            const u32 slot = static_cast<u32>(slot_semantic);
            const u32 attrib = semantic_maps[slot].attribute_index;
            const u32 comp = semantic_maps[slot].component_index;
            if (attrib < state.vs_output_attributes_count &&
                attrib < state.gs_output_attributes_count) {
                return OpCompositeExtract(f32_id, load_attr(vtx, attrib), comp);
            }
            return ConstF32(1.f);
        };
        const auto get_quat = [&](u32 vtx) -> Id {
            return OpCompositeConstruct(vec4_id, semantic(vtx, VSOutputAttributes::QUATERNION_X),
                                        semantic(vtx, VSOutputAttributes::QUATERNION_Y),
                                        semantic(vtx, VSOutputAttributes::QUATERNION_Z),
                                        semantic(vtx, VSOutputAttributes::QUATERNION_W));
        };

        const Id q0 = get_quat(0);
        const Id q1 = get_quat(1);
        const Id q2 = get_quat(2);
        const Id opp1 = OpFOrdLessThan(bool_id, OpDot(f32_id, q0, q1), ConstF32(0.f));
        const Id opp2 = OpFOrdLessThan(bool_id, OpDot(f32_id, q0, q2), ConstF32(0.f));

        const std::array<Id, 3> quats{q0, q1, q2};
        const std::array<Id, 3> opps{ConstantFalse(bool_id), opp1, opp2};

        for (u32 vtx = 0; vtx < 3; ++vtx) {
            const Id raw_pos = OpCompositeConstruct(
                vec4_id, semantic(vtx, VSOutputAttributes::POSITION_X),
                semantic(vtx, VSOutputAttributes::POSITION_Y),
                semantic(vtx, VSOutputAttributes::POSITION_Z),
                semantic(vtx, VSOutputAttributes::POSITION_W));
            EmitPositionAndClip(raw_pos);

            const Id qv = quats[vtx];
            if (vtx == 0) {
                OpStore(out_normquat_id, qv);
            } else {
                const Id opp_v = opps[vtx];
                const Id opp4 = OpCompositeConstruct(bvec4_id, opp_v, opp_v, opp_v, opp_v);
                OpStore(out_normquat_id, OpSelect(vec4_id, opp4, OpFNegate(vec4_id, qv), qv));
            }

            const Id vtx_color = OpCompositeConstruct(
                vec4_id, semantic(vtx, VSOutputAttributes::COLOR_R),
                semantic(vtx, VSOutputAttributes::COLOR_G),
                semantic(vtx, VSOutputAttributes::COLOR_B),
                semantic(vtx, VSOutputAttributes::COLOR_A));
            OpStore(out_primary_color_id,
                    OpFMin(vec4_id, OpFAbs(vec4_id, vtx_color), ConstVec4(1.f, 1.f, 1.f, 1.f)));

            OpStore(out_texcoord0_id,
                    OpCompositeConstruct(vec2_id, semantic(vtx, VSOutputAttributes::TEXCOORD0_U),
                                         semantic(vtx, VSOutputAttributes::TEXCOORD0_V)));
            OpStore(out_texcoord1_id,
                    OpCompositeConstruct(vec2_id, semantic(vtx, VSOutputAttributes::TEXCOORD1_U),
                                         semantic(vtx, VSOutputAttributes::TEXCOORD1_V)));
            OpStore(out_texcoord0_w_id, semantic(vtx, VSOutputAttributes::TEXCOORD0_W));
            OpStore(out_view_id,
                    OpCompositeConstruct(vec3_id, semantic(vtx, VSOutputAttributes::VIEW_X),
                                         semantic(vtx, VSOutputAttributes::VIEW_Y),
                                         semantic(vtx, VSOutputAttributes::VIEW_Z)));
            OpStore(out_texcoord2_id,
                    OpCompositeConstruct(vec2_id, semantic(vtx, VSOutputAttributes::TEXCOORD2_U),
                                         semantic(vtx, VSOutputAttributes::TEXCOORD2_V)));
            OpEmitVertex();
        }
        OpEndPrimitive();

        OpReturn();
        OpFunctionEnd();

        AddEntryPoint(spv::ExecutionModel::Geometry, main_func, "main", interface_ids);
        AddExecutionMode(main_func, spv::ExecutionMode::Triangles);
        AddExecutionMode(main_func, spv::ExecutionMode::Invocations, 1u);
        AddExecutionMode(main_func, spv::ExecutionMode::OutputTriangleStrip);
        AddExecutionMode(main_func, spv::ExecutionMode::OutputVertices, 3u);
    }

private:
    const PicaGSConfigState& state;
};

} // namespace

std::vector<u32> GenerateTrivialVertexShader(bool use_clip_planes, bool wide,
                                             bool use_tangent_basis) {
    TrivialVertexModule module{use_clip_planes, wide, use_tangent_basis};
    module.Generate();
    return module.Assemble();
}

std::vector<u32> GenerateFixedGeometryShader(const PicaFixedGSConfig& config,
                                             const ExtraFixedGSConfig& extra) {
    FixedGeometryModule module{config.state, extra};
    module.Generate();
    return module.Assemble();
}

} // namespace Pica::Shader::Generator::SPIRV
