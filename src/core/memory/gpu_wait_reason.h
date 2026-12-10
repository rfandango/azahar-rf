// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include "common/common_types.h"

namespace Memory {

/// What the emulation thread waits for the GPU command-decoding thread for.
/// Lives in a small core header so core/memory does not depend on VideoCore::GPU.
enum class GpuWaitReason : u32 {
    Other,
    Command,      ///< A command that is not handed over is to be executed
    Register,     ///< A register of the emulated GPU is read or written
    BufferSwap,   ///< The game says which of its buffers is to be shown
    VBlank,       ///< A frame is shown
    MemoryAccess, ///< The game reads or writes memory the rasterizer keeps
    MapPages,     ///< The game's memory is mapped anew
    NothingToRun, ///< No thread of the game has anything to do
    // A memory access, by what the game touches (MemorySystem::Impl::AccessKind)
    ReadGpuNewer,         ///< A read of what a surface holds newer than memory
    ReadGpuWritten,       ///< A read of a page that what is still to be decoded may write
    ReadWatched,          ///< A read of a page a draw reads in place
    WriteSurface,         ///< A write into what a surface covers
    WriteWatched,         ///< A write to a page a draw reads in place
    WriteVertexData,      ///< A write to vertex data the decoder read before
    WriteIndexData,       ///< To index data
    WriteTexture,         ///< To a texture it loaded
    WriteCalledList,      ///< To a command list called from others
    WriteOtherReference,  ///< To something else it read
    WriteBesideReference, ///< To a page it reads from, but not to what it read of it
    WriteGpuWritten,      ///< To a page that what is still to be decoded may write
    /// To or from a page that what is still to be decoded may write, but not to or from
    /// what it writes of it, nor what a surface covers: let through without waiting
    BesideGpuWritten,
    Count,
};

} // namespace Memory
