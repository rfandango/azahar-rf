// Copyright 2018-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <vector>
#include <cryptopp/aes.h>
#include <cryptopp/modes.h>
#include "common/archives.h"
#include "common/logging/log.h"
#include "core/file_sys/archive_artic.h"
#include "core/file_sys/archive_backend.h"
#include "core/file_sys/romfs_reader.h"
#include "core/hle/service/fs/fs_user.h"
#include "core/loader/loader.h"

SERIALIZE_EXPORT_IMPL(FileSys::DirectRomFSReader)

namespace FileSys {

std::size_t DirectRomFSReader::ReadFile(std::size_t offset, std::size_t length, u8* buffer) {
    const std::size_t file_size = GetSize();
    if (offset >= file_size) {
        return 0;
    }
    length = std::min(length, file_size - offset);
    if (length == 0) {
        return 0; // Crypto++ does not like zero size buffer
    }

    // Reads bigger than the cache line size will probably never hit again; skip cache_mutex
    // completely so large async reads never block small cache hits or CacheReady().
    if (length > cache_line_size) {
        std::scoped_lock io_lock(io_mutex);
        length = file->ReadAtBytes(buffer, length, offset);
        LOG_TRACE(Service_FS, "RomFS Cache SKIP: offset={}, length={}", offset, length);
        return length;
    }

    const SmallSegments segments = BreakupSmallRead(offset, length);
    std::size_t read_progress = 0;

    for (std::size_t i = 0; i < segments.count; ++i) {
        const auto [seg_offset, seg_len] = segments.items[i];
        const std::size_t page = OffsetToPage(seg_offset);
        const std::size_t in_page_offset = seg_offset - page;

        bool hit = false;
        std::size_t copy_amount = 0;
        {
            std::unique_lock cache_lock(cache_mutex);
            if (CachePage* entry = cache.try_get(page)) {
                hit = true;
                copy_amount =
                    (entry->valid_size > in_page_offset)
                        ? std::min(in_page_offset + seg_len, entry->valid_size) - in_page_offset
                        : 0;
                std::memcpy(buffer + read_progress, entry->data.data() + in_page_offset,
                            copy_amount);
            }
        }

        if (hit) {
            LOG_TRACE(Service_FS, "RomFS Cache HIT: page={}, length={}, into={}", page, seg_len,
                      in_page_offset);
            read_progress += copy_amount;
            continue;
        }

        // Cache miss: perform storage I/O outside cache_mutex so CacheReady() and hits stay
        // unblocked while this worker waits on storage.
        const std::size_t page_size = std::min(cache_line_size, file_size - page);
        CachePage fetched{};
        {
            std::scoped_lock io_lock(io_mutex);
            fetched.valid_size = file->ReadAtBytes(fetched.data.data(), page_size, page);
        }
        LOG_TRACE(Service_FS, "RomFS Cache MISS: page={}, length={}, into={}", page, seg_len,
                  in_page_offset);

        copy_amount =
            (fetched.valid_size > in_page_offset)
                ? std::min(in_page_offset + seg_len, fetched.valid_size) - in_page_offset
                : 0;
        std::memcpy(buffer + read_progress, fetched.data.data() + in_page_offset, copy_amount);
        read_progress += copy_amount;
        // A short read leaves a gap. Do not append the next page or cache the partial one.
        if (fetched.valid_size != page_size) {
            return read_progress;
        }

        {
            std::unique_lock cache_lock(cache_mutex);
            auto [already_present, slot] = cache.request(page);
            if (!already_present) {
                slot = fetched;
            }
        }
    }
    return read_progress;
}

bool DirectRomFSReader::AllowsCachedReads() const {
    return true;
}

bool DirectRomFSReader::CacheReady(std::size_t file_offset, std::size_t length) {
    if (length == 0) {
        return true;
    }
    if (length > cache_line_size) {
        return false;
    }
    const std::size_t file_size = GetSize();
    if (file_offset >= file_size) {
        return true;
    }
    length = std::min(length, file_size - file_offset);

    const SmallSegments segments = BreakupSmallRead(file_offset, length);
    std::shared_lock read_guard(cache_mutex);
    for (std::size_t i = 0; i < segments.count; ++i) {
        if (!cache.contains(OffsetToPage(segments.items[i].first))) {
            return false;
        }
    }
    return true;
}

DirectRomFSReader::SmallSegments DirectRomFSReader::BreakupSmallRead(std::size_t offset,
                                                                     std::size_t length) {
    SmallSegments ret{};
    std::size_t curr_offset = offset;
    while (length > 0) {
        const std::size_t next_page = OffsetToPage(curr_offset + cache_line_size);
        const std::size_t curr_page_len = std::min(length, next_page - curr_offset);
        ret.items[ret.count++] = {curr_offset, curr_page_len};
        curr_offset = next_page;
        length -= curr_page_len;
    }
    return ret;
}

ArticRomFSReader::ArticRomFSReader(std::shared_ptr<Network::ArticBase::Client>& cli,
                                   bool is_update_romfs)
    : client(cli), cache(cli) {
    auto req = client->NewRequest("FSUSER_OpenFileDirectly");

    FileSys::Path archive(FileSys::LowPathType::Empty, {});
    std::vector<u8> fileVec(0xC);
    fileVec[0] = static_cast<u8>(is_update_romfs ? 5 : 0);
    FileSys::Path file(FileSys::LowPathType::Binary, fileVec);

    req.AddParameterS32(static_cast<s32>(Service::FS::ArchiveIdCode::SelfNCCH));

    auto archive_buf = ArticArchive::BuildFSPath(archive);
    req.AddParameterBuffer(archive_buf.data(), archive_buf.size());
    auto file_buf = ArticArchive::BuildFSPath(file);
    req.AddParameterBuffer(file_buf.data(), file_buf.size());

    req.AddParameterS32(1);
    req.AddParameterS32(0);

    auto resp = client->Send(req);

    if (!resp.has_value() || !resp->Succeeded()) {
        load_status = Loader::ResultStatus::Error;
        return;
    }
    if (resp->GetMethodResult() != 0) {
        load_status = Loader::ResultStatus::ErrorNotUsed;
        return;
    }

    auto handle_buf = resp->GetResponseBuffer(0);
    if (!handle_buf.has_value() || handle_buf->second != sizeof(s32)) {
        load_status = Loader::ResultStatus::Error;
        return;
    }

    romfs_handle = *reinterpret_cast<s32*>(handle_buf->first);

    req = client->NewRequest("FSFILE_GetSize");

    req.AddParameterS32(romfs_handle);

    resp = client->Send(req);

    if (!resp.has_value() || !resp->Succeeded()) {
        load_status = Loader::ResultStatus::Error;
        return;
    }
    if (resp->GetMethodResult() != 0) {
        load_status = Loader::ResultStatus::ErrorNotUsed;
        return;
    }

    auto size_buf = resp->GetResponseBuffer(0);
    if (!size_buf.has_value() || size_buf->second != sizeof(u64)) {
        load_status = Loader::ResultStatus::Error;
        return;
    }

    data_size = static_cast<size_t>(*reinterpret_cast<u64*>(size_buf->first));
    load_status = Loader::ResultStatus::Success;
}

ArticRomFSReader::~ArticRomFSReader() {
    if (romfs_handle != -1) {
        auto req = client->NewRequest("FSFILE_Close");
        req.AddParameterS32(romfs_handle);
        client->Send(req);
        romfs_handle = -1;
    }
}

std::size_t ArticRomFSReader::ReadFile(std::size_t offset, std::size_t length, u8* buffer) {
    length = std::min(length, static_cast<std::size_t>(data_size) - offset);
    auto res = cache.Read(romfs_handle, offset, length, buffer);
    if (res.Failed())
        return 0;
    return res.Unwrap();
}

bool ArticRomFSReader::AllowsCachedReads() const {
    return true;
}

bool ArticRomFSReader::CacheReady(std::size_t file_offset, std::size_t length) {
    return cache.CacheReady(file_offset, length);
}

void ArticRomFSReader::CloseFile() {
    if (romfs_handle != -1) {
        auto req = client->NewRequest("FSFILE_Close");
        req.AddParameterS32(romfs_handle);
        client->Send(req);
        romfs_handle = -1;
    }
}

} // namespace FileSys
