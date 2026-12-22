// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <optional>
#include <type_traits>
#include <unordered_map>
#include <boost/container/static_vector.hpp>
#include <boost/serialization/binary_object.hpp>
#include "common/vector_math.h"
#include "core/run_ahead_archive.h"
#include "video_core/pica/packed_attribute.h"
#include "video_core/pica_types.h"

namespace Pica {

constexpr u32 MAX_PROGRAM_CODE_LENGTH = 4096;
constexpr u32 MAX_SWIZZLE_DATA_LENGTH = 4096;

using ProgramCode = std::array<u32, MAX_PROGRAM_CODE_LENGTH>;
using SwizzleData = std::array<u32, MAX_SWIZZLE_DATA_LENGTH>;

struct Uniforms {
    alignas(16) std::array<Common::Vec4<f24>, 96> f;
    std::array<bool, 16> b;
    std::array<Common::Vec4<u8>, 4> i;

    static std::size_t GetFloatUniformOffset(u32 index) {
        return offsetof(Uniforms, f) + index * sizeof(Common::Vec4<f24>);
    }

    static std::size_t GetBoolUniformOffset(u32 index) {
        return offsetof(Uniforms, b) + index * sizeof(bool);
    }

    static std::size_t GetIntUniformOffset(u32 index) {
        return offsetof(Uniforms, i) + index * sizeof(Common::Vec4<u8>);
    }

public:
    void SaveRunAhead(Core::RunAheadWriter& w) const {
        w.WritePod(f);
        w.WritePod(b);
        w.WritePod(i);
    }

    bool LoadRunAhead(Core::RunAheadReader& r) {
        return r.ReadPod(f) && r.ReadPod(b) && r.ReadPod(i);
    }

private:
    friend class boost::serialization::access;
    template <class Archive>
    void serialize(Archive& ar, const u32 file_version) {
        ar & f;
        ar & b;
        ar & i;
    }
};

struct ShaderRegs;

/**
 * This structure contains the state information common for all shader units such as uniforms.
 * The geometry shaders has a unique configuration so when enabled it has its own setup.
 */
struct ShaderSetup {
private:
    void MakeProgramCodeDirty() {
        program_code_hash_dirty = true;
        // program_code_pending_fixup = true;
        // has_fixup = false;
    }

    void MakeSwizzleDataDirty() {
        swizzle_data_hash_dirty = true;
    }

public:
    explicit ShaderSetup();
    ~ShaderSetup();

    void WriteUniformBoolReg(u32 value);

    void WriteUniformIntReg(u32 index, const Common::Vec4<u8> values);

    std::optional<u32> WriteUniformFloatReg(ShaderRegs& config, u32 value);

    struct UniformWriteRange {
        u32 first_index;
        u32 count;
    };
    std::optional<UniformWriteRange> WriteUniformFloatRegRange(ShaderRegs& config,
                                                               const u32* values, u32 count);

    u64 GetProgramCodeHash();

    u64 GetSwizzleDataHash();

    void DoProgramCodeFixup();

    /// Bool uniforms that a host shader can treat as constants: bit i of mask says that bool
    /// uniform i has the value in bit i of values whenever the shader is used.
    struct BoolSpecialization {
        u16 mask;
        u16 values;
    };

    /**
     * Returns the bool uniforms that a host shader translated from the current program, run
     * from `entry`, should have compiled in, given the current value of all bool uniforms.
     *
     * Programs test bool uniforms to select code paths (CALLU, IFU, JMPU), typically with one
     * set of values per material. A host shader that knows the values only contains the paths
     * taken, which host shader compilers deal with far better than with a translation of every
     * path in the program. The price is one host shader per set of values, so only a limited
     * number of sets is specialized per program. Draws with other values get an empty mask.
     * Only the bools tested where a run from `entry` can come count (see GetReached).
     */
    BoolSpecialization GetBoolSpecialization(u16 bool_uniforms, u32 entry);

    /// What a run of the current program from one entry point can come to
    struct Reached {
        /// Of the instructions, each with where it lies
        u64 code_hash;
        /// Of the operand descriptors those instructions name, in the instructions' order
        u64 swizzle_hash;
        /// The bool uniforms tested on the way
        u16 tested_bools;
    };

    /**
     * What a run of the current program from `entry` can come to: the instructions on every
     * path from there (both ways at each test, whatever the uniforms hold), the operand
     * descriptors they name and the bool uniforms they test. What a host shader translated
     * from the program is made of, and so what tells two such shaders apart.
     *
     * The whole of the code and descriptor memory does not: it keeps what earlier programs
     * left behind a shorter one loaded over them, and a game that loads a program for each
     * material ends up with the same program in memory that differs from draw to draw past
     * its end (Fire Emblem Echoes: Shadows of Valentia: 185 states of the memory in ten
     * seconds of a battle for 25 programs as far as they are run).
     */
    Reached GetReached(u32 entry);

    inline void UpdateProgramCode(size_t offset, u32 value) {
        u32& inst = program_code[offset];
        u32 old = inst;

        if (old == value)
            return;

        inst = value;
        if (!program_code_hash_dirty) {
            MakeProgramCodeDirty();
        }
        if ((offset + 1) > biggest_program_size) {
            biggest_program_size = offset + 1;
        }
    }

    void UpdateProgramCodeRange(size_t offset, const u32* __restrict values, u32 count);

    void UpdateProgramCode(const ProgramCode& other, u32 other_size = MAX_PROGRAM_CODE_LENGTH) {
        program_code = other;
        biggest_program_size = std::max(biggest_program_size, other_size);
        MakeProgramCodeDirty();
    }

    inline void UpdateSwizzleData(size_t offset, u32 value) {
        u32& data = swizzle_data[offset];
        u32 old = data;

        if (old == value)
            return;

        data = value;
        if (!swizzle_data_hash_dirty) {
            MakeSwizzleDataDirty();
        }
        if ((offset + 1) > biggest_swizzle_size) {
            biggest_swizzle_size = offset + 1;
        }
    }

    void UpdateSwizzleDataRange(size_t offset, const u32* __restrict values, u32 count);

    void UpdateSwizzleData(const SwizzleData& other, u32 other_size = MAX_SWIZZLE_DATA_LENGTH) {
        swizzle_data = other;
        biggest_swizzle_size = std::max(biggest_swizzle_size, other_size);
        MakeSwizzleDataDirty();
    }

    const ProgramCode& GetProgramCode() const {
        // return (has_fixup) ? program_code_fixup : program_code;
        return program_code;
    }

    const SwizzleData& GetSwizzleData() const {
        return swizzle_data;
    }

    u32 GetBiggestProgramSize() const {
        return biggest_program_size;
    }

    u32 GetBiggestSwizzleSize() const {
        return biggest_swizzle_size;
    }

    void SetRequiresShaderFixup(bool _requires_fixup) {
        // requires_fixup = _requires_fixup;
    }

public:
    Uniforms uniforms;
    PackedAttribute uniform_queue;
    u32 entry_point{};
    const void* cached_shader{};
    bool uniforms_dirty = true;
    /// Counts the changes of float uniforms, for what is worked out from their values
    u32 uniforms_epoch = 1;

    // bool requires_fixup = false;
    // bool has_fixup = false;

private:
    ProgramCode program_code{};
    SwizzleData swizzle_data{};
    bool program_code_hash_dirty{true};
    bool swizzle_data_hash_dirty{true};
    u32 biggest_program_size = 0;
    u32 biggest_swizzle_size = 0;
    u64 program_code_hash{0};
    u64 swizzle_data_hash{0};

    /// Most sets of bool uniform values that host shaders are specialized for, per program
    static constexpr std::size_t MAX_BOOL_SPECIALIZATIONS = 32;

    // Derived from the program code, and therefore not part of the serialized state: what was
    // found reachable, by the state of the memory and the entry point, and the sets of bool
    // uniform values host shaders are specialized for, by what is reachable.
    static constexpr std::size_t MAX_KEPT = 1024;
    std::unordered_map<u64, Reached> reached_programs;
    std::unordered_map<u64, boost::container::static_vector<u16, MAX_BOOL_SPECIALIZATIONS>>
        specialized_bools;

    // ProgramCode program_code_fixup{};
    // bool program_code_pending_fixup{true};

public:
    void SaveRunAhead(Core::RunAheadWriter& w) const {
        uniforms.SaveRunAhead(w);
        w.WritePod(uniform_queue);
        const u32 code_len = std::min(biggest_program_size, MAX_PROGRAM_CODE_LENGTH);
        const u32 swiz_len = std::min(biggest_swizzle_size, MAX_SWIZZLE_DATA_LENGTH);
        w.WritePod(code_len);
        w.WritePod(swiz_len);
        if (code_len > 0) {
            w.WriteBytes(program_code.data(), static_cast<std::size_t>(code_len) * sizeof(u32));
        }
        if (swiz_len > 0) {
            w.WriteBytes(swizzle_data.data(), static_cast<std::size_t>(swiz_len) * sizeof(u32));
        }
        w.WritePod(program_code_hash_dirty);
        w.WritePod(swizzle_data_hash_dirty);
        w.WritePod(biggest_program_size);
        w.WritePod(biggest_swizzle_size);
        w.WritePod(program_code_hash);
        w.WritePod(swizzle_data_hash);
    }

    bool LoadRunAhead(Core::RunAheadReader& r) {
        const u32 prev_code_len = std::min(biggest_program_size, MAX_PROGRAM_CODE_LENGTH);
        const u32 prev_swiz_len = std::min(biggest_swizzle_size, MAX_SWIZZLE_DATA_LENGTH);
        if (!uniforms.LoadRunAhead(r) || !r.ReadPod(uniform_queue)) {
            return false;
        }
        u32 code_len = 0;
        u32 swiz_len = 0;
        if (!r.ReadPod(code_len) || !r.ReadPod(swiz_len) || code_len > MAX_PROGRAM_CODE_LENGTH ||
            swiz_len > MAX_SWIZZLE_DATA_LENGTH) {
            return false;
        }
        if (code_len > 0 &&
            !r.ReadBytes(program_code.data(), static_cast<std::size_t>(code_len) * sizeof(u32))) {
            return false;
        }
        if (swiz_len > 0 &&
            !r.ReadBytes(swizzle_data.data(), static_cast<std::size_t>(swiz_len) * sizeof(u32))) {
            return false;
        }
        if (prev_code_len > code_len) {
            std::fill(program_code.begin() + code_len, program_code.begin() + prev_code_len, 0u);
        }
        if (prev_swiz_len > swiz_len) {
            std::fill(swizzle_data.begin() + swiz_len, swizzle_data.begin() + prev_swiz_len, 0u);
        }
        if (!r.ReadPod(program_code_hash_dirty) || !r.ReadPod(swizzle_data_hash_dirty) ||
            !r.ReadPod(biggest_program_size) || !r.ReadPod(biggest_swizzle_size) ||
            !r.ReadPod(program_code_hash) || !r.ReadPod(swizzle_data_hash)) {
            return false;
        }
        uniforms_dirty = true;
        uniforms_epoch++;
        return true;
    }

    friend class boost::serialization::access;
    template <class Archive>
    void serialize(Archive& ar, const u32 file_version) {
        ar & uniforms;
        ar & uniform_queue;
        ar & program_code;
        ar & swizzle_data;
        ar & program_code_hash_dirty;
        ar & swizzle_data_hash_dirty;
        ar & biggest_program_size;
        ar & biggest_swizzle_size;
        ar & program_code_hash;
        ar & swizzle_data_hash;

        // ar & program_code_fixup;
        // ar & program_code_pending_fixup;
        // ar & requires_fixup;
        // ar & has_fixup;
        if (Archive::is_loading::value) {
            uniforms_dirty = true;
            uniforms_epoch++;
        }
    }
};

} // namespace Pica
