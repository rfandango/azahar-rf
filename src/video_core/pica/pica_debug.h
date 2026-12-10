// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include "common/common_types.h"

namespace Memory {
class MemorySystem;
}

namespace Pica {

class PicaCore;
class ShaderEngine;

/**
 * Profile/frame-dump inspection helpers for PICA draws.
 * Compiled out completely when CITRA_ENABLE_TRACE_MARKERS is not defined (zero release cost).
 */
namespace PicaDebug {

#ifdef CITRA_ENABLE_TRACE_MARKERS
void DumpGeometryProgram(PicaCore& pica);
void DumpMeshDraw(PicaCore& pica, Memory::MemorySystem& memory, ShaderEngine& shader_engine,
                  bool is_indexed);
void DumpSmallDraw(PicaCore& pica, Memory::MemorySystem& memory, ShaderEngine& shader_engine,
                   bool is_indexed);
#else
inline void DumpGeometryProgram(PicaCore&) noexcept {}
inline void DumpMeshDraw(PicaCore&, Memory::MemorySystem&, ShaderEngine&, bool) noexcept {}
inline void DumpSmallDraw(PicaCore&, Memory::MemorySystem&, ShaderEngine&, bool) noexcept {}
#endif

} // namespace PicaDebug

} // namespace Pica
