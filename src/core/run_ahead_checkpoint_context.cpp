// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include "common/file_util.h"
#include "core/run_ahead_checkpoint_context.h"

namespace Core {

RunAheadCheckpointContext::RunAheadCheckpointContext() = default;

RunAheadCheckpointContext::~RunAheadCheckpointContext() = default;

u32 RunAheadCheckpointContext::PreserveRomFSReader(
    const std::shared_ptr<FileSys::RomFSReader>& reader) {
    if (!reader) {
        return 0;
    }
    for (std::size_t i = 0; i < preserved_romfs_readers.size(); ++i) {
        if (preserved_romfs_readers[i].get() == reader.get()) {
            return static_cast<u32>(i + 1);
        }
    }
    preserved_romfs_readers.push_back(reader);
    return static_cast<u32>(preserved_romfs_readers.size());
}

std::shared_ptr<FileSys::RomFSReader> RunAheadCheckpointContext::LookupRomFSReader(u32 id) const {
    if (id == 0) {
        return nullptr;
    }
    const std::size_t idx = static_cast<std::size_t>(id - 1);
    if (idx < preserved_romfs_readers.size()) {
        return preserved_romfs_readers[idx];
    }
    return nullptr;
}

u32 RunAheadCheckpointContext::AllocateDiskFileId() {
    const u32 id = next_disk_file_preserve_id++;
    if (next_disk_file_preserve_id == 0) {
        next_disk_file_preserve_id = 1;
    }
    return id;
}

void RunAheadCheckpointContext::StashDiskFile(u32 id, std::unique_ptr<FileUtil::IOFile> io_file) {
    // A file the speculative frame closed is of no use after the rollback: leaving it out makes the
    // restored DiskFile open it again by name.
    if (id == 0 || !io_file || !io_file->IsOpen()) {
        return;
    }
    preserved_disk_files[id] = std::move(io_file);
}

std::unique_ptr<FileUtil::IOFile> RunAheadCheckpointContext::TakeDiskFile(u32 id) {
    if (id == 0) {
        return nullptr;
    }
    auto it = preserved_disk_files.find(id);
    if (it == preserved_disk_files.end()) {
        return nullptr;
    }
    auto res = std::move(it->second);
    preserved_disk_files.erase(it);
    return res;
}

void RunAheadCheckpointContext::ClearStashedDiskFiles() {
    preserved_disk_files.clear();
}

void RunAheadCheckpointContext::Reset() {
    preserved_romfs_readers.clear();
    preserved_disk_files.clear();
    next_disk_file_preserve_id = 1;
}

} // namespace Core
