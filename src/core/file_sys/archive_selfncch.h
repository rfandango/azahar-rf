// Copyright 2017-2024 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <boost/serialization/export.hpp>
#include <boost/serialization/shared_ptr.hpp>
#include <boost/serialization/unordered_map.hpp>
#include <boost/serialization/vector.hpp>
#include "common/common_types.h"
#include "core/file_sys/archive_backend.h"
#include "core/hle/result.h"
#include "core/loader/loader.h"
#include "core/run_ahead_checkpoint_context.h"

namespace FileSys {

struct NCCHData {
    std::shared_ptr<std::vector<u8>> icon;
    std::shared_ptr<std::vector<u8>> logo;
    std::shared_ptr<std::vector<u8>> banner;
    std::shared_ptr<RomFSReader> romfs_file;
    std::shared_ptr<RomFSReader> update_romfs_file;

private:
    template <class Archive>
    void serialize(Archive& ar, const unsigned int) {
        if (auto* ra_ctx = Core::RunAheadCheckpointContext::Current()) {
            if constexpr (Archive::is_saving::value) {
                const u32 r_id = ra_ctx->PreserveRomFSReader(romfs_file);
                const u32 u_id = ra_ctx->PreserveRomFSReader(update_romfs_file);
                ar << r_id << u_id;
            } else {
                u32 r_id = 0;
                u32 u_id = 0;
                ar >> r_id >> u_id;
                romfs_file = ra_ctx->LookupRomFSReader(r_id);
                update_romfs_file = ra_ctx->LookupRomFSReader(u_id);
            }
            return;
        }
        ar & icon;
        ar & logo;
        ar & banner;
        ar & romfs_file;
        ar & update_romfs_file;
    }
    friend class boost::serialization::access;
};

/// File system interface to the SelfNCCH archive
class ArchiveFactory_SelfNCCH final : public ArchiveFactory {
public:
    ArchiveFactory_SelfNCCH() = default;

    /// Registers a loaded application so that we can open its SelfNCCH archive when requested.
    void Register(Loader::AppLoader& app_loader);

    std::string GetName() const override {
        return "SelfNCCH";
    }
    ResultVal<std::unique_ptr<ArchiveBackend>> Open(const Path& path, u64 program_id) override;
    Result Format(const Path& path, const FileSys::ArchiveFormatInfo& format_info, u64 program_id,
                  u32 directory_buckets, u32 file_buckets) override;
    ResultVal<ArchiveFormatInfo> GetFormatInfo(const Path& path, u64 program_id) const override;

    void CopyStaticBlobsFrom(const ArchiveFactory_SelfNCCH& other) {
        for (auto& [pid, data] : ncch_data) {
            if (auto it = other.ncch_data.find(pid); it != other.ncch_data.end()) {
                data.icon = it->second.icon;
                data.logo = it->second.logo;
                data.banner = it->second.banner;
            }
        }
    }

private:
    /// Mapping of ProgramId -> NCCHData
    std::unordered_map<u64, NCCHData> ncch_data;

    template <class Archive>
    void serialize(Archive& ar, const unsigned int) {
        ar& boost::serialization::base_object<ArchiveFactory>(*this);
        ar & ncch_data;
    }
    friend class boost::serialization::access;
};

class ExeFSSectionFile;
class SelfNCCHArchive;

} // namespace FileSys

BOOST_CLASS_EXPORT_KEY(FileSys::ArchiveFactory_SelfNCCH)
BOOST_CLASS_EXPORT_KEY(FileSys::ExeFSSectionFile)
BOOST_CLASS_EXPORT_KEY(FileSys::SelfNCCHArchive)
