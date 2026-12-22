// Copyright 2014-2025 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>
#include <boost/serialization/base_object.hpp>
#include <boost/serialization/unique_ptr.hpp>
#include <boost/serialization/vector.hpp>
#include "common/common_types.h"
#include "common/file_util.h"
#include "core/file_sys/archive_backend.h"
#include "core/file_sys/directory_backend.h"
#include "core/file_sys/file_backend.h"
#include "core/hle/result.h"
#include "core/run_ahead_checkpoint_context.h"

namespace FileSys {

class DiskFile : public FileBackend {
public:
    DiskFile(FileUtil::IOFile&& file_, const Mode& mode_,
             std::unique_ptr<DelayGenerator> delay_generator_)
        : file(new FileUtil::IOFile(std::move(file_))) {
        delay_generator = std::move(delay_generator_);
        mode.hex = mode_.hex;
    }
    ~DiskFile() override;

    ResultVal<std::size_t> Read(u64 offset, std::size_t length, u8* buffer) const override;
    ResultVal<std::size_t> Write(u64 offset, std::size_t length, bool flush, bool update_timestamp,
                                 const u8* buffer) override;
    u64 GetSize() const override;
    bool SetSize(u64 size) const override;
    bool Close() override;

    void Flush() const override {
        file->Flush();
    }

protected:
    Mode mode;
    std::unique_ptr<FileUtil::IOFile> file;
    mutable u32 run_ahead_preserve_id = 0;

    DiskFile() = default;

private:
    template <class Archive>
    void serialize(Archive& ar, const unsigned int) {
        ar& boost::serialization::base_object<FileBackend>(*this);
        ar & mode.hex;
        if (auto* ra_ctx = Core::RunAheadCheckpointContext::Current()) {
            if constexpr (Archive::is_saving::value) {
                const bool has_file = file != nullptr;
                ar << has_file;
                if (has_file) {
                    if (run_ahead_preserve_id == 0) {
                        run_ahead_preserve_id = ra_ctx->AllocateDiskFileId();
                    }
                    const u64 pos = file->IsOpen() ? file->Tell() : 0;
                    const std::string& fname = file->Filename();
                    ar << run_ahead_preserve_id << pos << fname;
                }
            } else {
                bool has_file = false;
                ar >> has_file;
                if (has_file) {
                    u32 id = 0;
                    u64 pos = 0;
                    std::string fname;
                    ar >> id >> pos >> fname;
                    run_ahead_preserve_id = id;
                    file = ra_ctx->TakeDiskFile(id);
                    if (!file && !fname.empty()) {
                        const char* open_mode = mode.write_flag ? "r+b" : "rb";
                        file = std::make_unique<FileUtil::IOFile>(fname, open_mode);
                    }
                    if (file && file->IsOpen() && file->Tell() != pos) {
                        file->Seek(static_cast<s64>(pos), SEEK_SET);
                    }
                } else {
                    file.reset();
                    run_ahead_preserve_id = 0;
                }
            }
            return;
        }
        ar & file;
    }
    friend class boost::serialization::access;
};

class DiskDirectory : public DirectoryBackend {
public:
    explicit DiskDirectory(const std::string& path);

    ~DiskDirectory() override {
        Close();
    }

    u32 Read(u32 count, Entry* entries) override;

    bool Close() override {
        return true;
    }

protected:
    FileUtil::FSTEntry directory{};

    // We need to remember the last entry we returned, so a subsequent call to Read will continue
    // from the next one.  This iterator will always point to the next unread entry.
    std::vector<FileUtil::FSTEntry>::iterator children_iterator;

private:
    DiskDirectory() = default;

    template <class Archive>
    void serialize(Archive& ar, const unsigned int) {
        ar& boost::serialization::base_object<DirectoryBackend>(*this);
        ar & directory;
        u64 child_index;
        if (Archive::is_saving::value) {
            child_index = children_iterator - directory.children.begin();
        }
        ar & child_index;
        if (Archive::is_loading::value) {
            children_iterator = directory.children.begin() + child_index;
        }
    }
    friend class boost::serialization::access;
};

} // namespace FileSys

BOOST_CLASS_EXPORT_KEY(FileSys::DiskFile)
BOOST_CLASS_EXPORT_KEY(FileSys::DiskDirectory)
