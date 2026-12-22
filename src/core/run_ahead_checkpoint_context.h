// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <memory>
#include <unordered_map>
#include <vector>
#include "common/common_types.h"

namespace FileSys {
class RomFSReader;
}

namespace FileUtil {
class IOFile;
}

namespace Memory {
class MemorySystem;
}

namespace Core {

/// Per-System Run-Ahead checkpoint context exposed via a single thread_local pointer during
/// in-place Run-Ahead checkpoint capture and rollback restore.
///
/// Owns preserved host file handles (RomFS readers and DiskFile IOFiles) with lifetime tied to
/// Core::System / RunAheadController rather than process-global statics, and decouples HLE,
/// FileSys, Audio, and Video serialization hooks from `core/memory.h`.
class RunAheadCheckpointContext {
public:
    RunAheadCheckpointContext();
    ~RunAheadCheckpointContext();

    RunAheadCheckpointContext(const RunAheadCheckpointContext&) = delete;
    RunAheadCheckpointContext& operator=(const RunAheadCheckpointContext&) = delete;

    /// RAII guard activating this context on the calling thread for the duration of a
    /// Run-Ahead checkpoint save or restore.
    class Scope {
    public:
        Scope(RunAheadCheckpointContext& ctx, Memory::MemorySystem* memory) noexcept
            : prev_context(current_context), prev_memory(ctx.active_memory) {
            ctx.active_memory = memory;
            current_context = &ctx;
        }

        ~Scope() {
            if (current_context != nullptr) {
                current_context->active_memory = prev_memory;
            }
            current_context = prev_context;
        }

        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        RunAheadCheckpointContext* prev_context;
        Memory::MemorySystem* prev_memory;
    };

    /// Returns the active checkpoint context on the calling thread, or nullptr outside Run-Ahead
    /// checkpoint capture/restore (including during normal `.cst` save-state operations).
    [[nodiscard]] static RunAheadCheckpointContext* Current() noexcept {
        return current_context;
    }

    /// True while the calling thread is inside an in-place Run-Ahead checkpoint save or restore.
    [[nodiscard]] static bool IsActive() noexcept {
        return current_context != nullptr;
    }

    /// Returns the MemorySystem associated with the active Run-Ahead checkpoint, or nullptr.
    [[nodiscard]] static Memory::MemorySystem* ActiveMemory() noexcept {
        return current_context != nullptr ? current_context->active_memory : nullptr;
    }

    /// Preserves a read-only RomFSReader (open OS/SAF FD + warm LRU cache) across rollbacks.
    u32 PreserveRomFSReader(const std::shared_ptr<FileSys::RomFSReader>& reader);
    [[nodiscard]] std::shared_ptr<FileSys::RomFSReader> LookupRomFSReader(u32 id) const;

    /// Allocates a session-unique preservation ID for an open DiskFile.
    u32 AllocateDiskFileId();
    void StashDiskFile(u32 id, std::unique_ptr<FileUtil::IOFile> io_file);
    [[nodiscard]] std::unique_ptr<FileUtil::IOFile> TakeDiskFile(u32 id);

    /// Drops any stashed DiskFiles without resetting IDs (safe across transient disengages).
    void ClearStashedDiskFiles();

    /// Releases all preserved RomFS readers and DiskFiles and resets IDs (call on Shutdown or
    /// when Run-Ahead is disabled with no active checkpoints).
    void Reset();

private:
    static inline thread_local RunAheadCheckpointContext* current_context = nullptr;

    Memory::MemorySystem* active_memory = nullptr;
    std::vector<std::shared_ptr<FileSys::RomFSReader>> preserved_romfs_readers;
    std::unordered_map<u32, std::unique_ptr<FileUtil::IOFile>> preserved_disk_files;
    u32 next_disk_file_preserve_id = 1;
};

} // namespace Core
