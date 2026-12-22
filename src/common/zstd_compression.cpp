// Copyright 2020-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Copyright 2019 yuzu Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <zstd.h>
#include <zstd_seekable.h>

#include <boost/serialization/base_object.hpp>
#include <boost/serialization/unique_ptr.hpp>
#include "common/alignment.h"
#include "common/archives.h"
#include "common/assert.h"
#include "common/file_derived.h"
#include "common/logging/log.h"
#include "common/zstd_compression.h"

namespace Common::Compression {
std::vector<u8> CompressDataZSTD(std::span<const u8> source, s32 compression_level) {
    compression_level = std::clamp(compression_level, ZSTD_minCLevel(), ZSTD_maxCLevel());
    const std::size_t max_compressed_size = ZSTD_compressBound(source.size());

    if (ZSTD_isError(max_compressed_size)) {
        LOG_ERROR(Common, "Error determining ZSTD maximum compressed size: {} ({})",
                  ZSTD_getErrorName(max_compressed_size), max_compressed_size);
        return {};
    }

    std::vector<u8> compressed(max_compressed_size);
    ZSTD_CCtx* const cctx = ZSTD_createCCtx();
    if (!cctx) {
        LOG_ERROR(Common, "Failed to allocate ZSTD_CCtx");
        return {};
    }
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, compression_level);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);
    const std::size_t compressed_size = ZSTD_compress2(
        cctx, compressed.data(), compressed.size(), source.data(), source.size());
    ZSTD_freeCCtx(cctx);

    if (ZSTD_isError(compressed_size)) {
        LOG_ERROR(Common, "Error compressing ZSTD data: {} ({})",
                  ZSTD_getErrorName(compressed_size), compressed_size);
        return {};
    }

    compressed.resize(compressed_size);
    return compressed;
}

std::vector<u8> CompressDataZSTDDefault(std::span<const u8> source) {
    return CompressDataZSTD(source, ZSTD_CLEVEL_DEFAULT);
}

std::size_t GetDecompressedSize(std::span<const u8> compressed) {
    return ZSTD_getFrameContentSize(compressed.data(), compressed.size());
}

std::vector<u8> DecompressDataZSTD(std::span<const u8> compressed) {
    const std::size_t decompressed_size = GetDecompressedSize(compressed);

    if (decompressed_size == ZSTD_CONTENTSIZE_UNKNOWN) {
        LOG_ERROR(Common, "ZSTD decompressed size could not be determined.");
        return {};
    }
    if (decompressed_size == ZSTD_CONTENTSIZE_ERROR || ZSTD_isError(decompressed_size)) {
        LOG_ERROR(Common, "Error determining ZSTD decompressed size: {} ({})",
                  ZSTD_getErrorName(decompressed_size), decompressed_size);
        return {};
    }

    std::vector<u8> decompressed(decompressed_size);
    const std::size_t uncompressed_result_size = ZSTD_decompress(
        decompressed.data(), decompressed.size(), compressed.data(), compressed.size());

    if (decompressed_size != uncompressed_result_size) {
        LOG_ERROR(Common, "ZSTD decompression expected {} bytes, got {}", decompressed_size,
                  uncompressed_result_size);
        return {};
    }
    if (ZSTD_isError(uncompressed_result_size)) {
        LOG_ERROR(Common, "Error decompressing ZSTD data: {} ({})",
                  ZSTD_getErrorName(uncompressed_result_size), uncompressed_result_size);
        return {};
    }

    return decompressed;
}

struct ZstdIStreamBuf::Impl {
    static constexpr std::size_t IN_BUF_SIZE = 128 * 1024;
    static constexpr std::size_t OUT_BUF_SIZE = 128 * 1024;

    ZSTD_DStream* dstream{};
    std::function<std::size_t(u8*, std::size_t)> reader;
    std::vector<u8> in_buf;
    std::vector<char> out_buf;
    ZSTD_inBuffer in{};
    bool eof_in{false};
    bool frame_started{false};
    bool frame_complete{false};

    explicit Impl(std::span<const u8> compressed)
        : dstream{ZSTD_createDStream()}, out_buf(OUT_BUF_SIZE),
          in{compressed.data(), compressed.size(), 0}, eof_in{true} {
        if (!dstream) {
            throw std::runtime_error("Failed to create ZSTD_DStream");
        }
        const std::size_t init_res = ZSTD_initDStream(dstream);
        if (ZSTD_isError(init_res)) {
            ZSTD_freeDStream(dstream);
            dstream = nullptr;
            throw std::runtime_error(std::string("ZSTD_initDStream failed: ") +
                                     ZSTD_getErrorName(init_res));
        }
    }

    explicit Impl(std::function<std::size_t(u8*, std::size_t)> reader_)
        : dstream{ZSTD_createDStream()}, reader{std::move(reader_)}, in_buf(IN_BUF_SIZE),
          out_buf(OUT_BUF_SIZE), in{in_buf.data(), 0, 0} {
        if (!dstream) {
            throw std::runtime_error("Failed to create ZSTD_DStream");
        }
        const std::size_t init_res = ZSTD_initDStream(dstream);
        if (ZSTD_isError(init_res)) {
            ZSTD_freeDStream(dstream);
            dstream = nullptr;
            throw std::runtime_error(std::string("ZSTD_initDStream failed: ") +
                                     ZSTD_getErrorName(init_res));
        }
    }

    ~Impl() {
        if (dstream) {
            ZSTD_freeDStream(dstream);
        }
    }

    std::size_t DecompressInto(void* dst, std::size_t max_bytes) {
        ZSTD_outBuffer out{dst, max_bytes, 0};
        while (out.pos < out.size) {
            if (in.pos == in.size) {
                if (eof_in || !reader) {
                    if (frame_started && !frame_complete) {
                        throw std::runtime_error("Truncated ZSTD stream");
                    }
                    break;
                }
                const std::size_t read = reader(in_buf.data(), in_buf.size());
                if (read == std::numeric_limits<std::size_t>::max()) {
                    throw std::runtime_error("I/O error reading ZSTD stream");
                }
                in.src = in_buf.data();
                in.size = read;
                in.pos = 0;
                if (read == 0) {
                    eof_in = true;
                    if (frame_started && !frame_complete) {
                        throw std::runtime_error("Truncated ZSTD stream");
                    }
                    break;
                }
            }
            if (in.pos < in.size) {
                frame_started = true;
                frame_complete = false;
            }
            const std::size_t ret = ZSTD_decompressStream(dstream, &out, &in);
            if (ZSTD_isError(ret)) {
                throw std::runtime_error(std::string("ZSTD_decompressStream failed: ") +
                                         ZSTD_getErrorName(ret));
            }
            if (ret == 0) {
                frame_complete = true;
                if (out.pos > 0) {
                    // Frame finished and we produced bytes; return them (if another frame exists or
                    // EOF follows, the next call will handle it cleanly).
                    break;
                }
            }
        }
        return out.pos;
    }
};

ZstdIStreamBuf::ZstdIStreamBuf(std::span<const u8> compressed)
    : impl{std::make_unique<Impl>(compressed)} {
    setg(impl->out_buf.data(), impl->out_buf.data(), impl->out_buf.data());
}

ZstdIStreamBuf::ZstdIStreamBuf(std::function<std::size_t(u8*, std::size_t)> reader)
    : impl{std::make_unique<Impl>(std::move(reader))} {
    setg(impl->out_buf.data(), impl->out_buf.data(), impl->out_buf.data());
}

ZstdIStreamBuf::~ZstdIStreamBuf() = default;

std::streambuf::int_type ZstdIStreamBuf::underflow() {
    if (gptr() < egptr()) {
        return traits_type::to_int_type(*gptr());
    }
    const std::size_t produced = impl->DecompressInto(impl->out_buf.data(), impl->out_buf.size());
    if (produced == 0) {
        return traits_type::eof();
    }
    setg(impl->out_buf.data(), impl->out_buf.data(), impl->out_buf.data() + produced);
    return traits_type::to_int_type(*gptr());
}

std::streamsize ZstdIStreamBuf::xsgetn(char* dst, std::streamsize count) {
    std::streamsize total = 0;
    while (total < count) {
        const std::streamsize avail = egptr() - gptr();
        if (avail > 0) {
            const std::streamsize take = std::min(avail, count - total);
            std::memcpy(dst + total, gptr(), static_cast<std::size_t>(take));
            gbump(static_cast<int>(take));
            total += take;
            continue;
        }
        const std::size_t remaining = static_cast<std::size_t>(count - total);
        if (remaining >= Impl::OUT_BUF_SIZE) {
            // Decompress large blocks (e.g. 256 MiB FCRAM) straight into caller's buffer.
            const std::size_t produced = impl->DecompressInto(dst + total, remaining);
            if (produced == 0) {
                break;
            }
            total += static_cast<std::streamsize>(produced);
            continue;
        }
        if (underflow() == traits_type::eof()) {
            break;
        }
    }
    return total;
}

void VerifyZstdStream(std::function<std::size_t(u8*, std::size_t)> reader) {
    ZstdIStreamBuf stream{std::move(reader)};
    std::vector<char> scratch(1024 * 1024);
    bool any = false;
    while (stream.sgetn(scratch.data(), static_cast<std::streamsize>(scratch.size())) > 0) {
        any = true;
    }
    if (!any) {
        throw std::runtime_error("Empty ZSTD stream");
    }
}

struct ZstdOStreamBuf::Impl {
    static constexpr std::size_t IN_BUF_SIZE = 128 * 1024;
    static constexpr std::size_t OUT_BUF_SIZE = 128 * 1024;

    ZSTD_CStream* cstream{};
    std::function<std::size_t(const u8*, std::size_t)> writer;
    std::vector<char> in_buf;
    std::vector<u8> out_buf;
    bool frame_ended{false};
    bool failed{false};

    explicit Impl(std::function<std::size_t(const u8*, std::size_t)> writer_)
        : cstream{ZSTD_createCStream()}, writer{std::move(writer_)}, in_buf(IN_BUF_SIZE),
          out_buf(OUT_BUF_SIZE) {
        if (!cstream) {
            throw std::runtime_error("Failed to create ZSTD_CStream");
        }
        // Same frame parameters as CompressDataZSTDDefault: default level, content checksum.
        if (ZSTD_isError(
                ZSTD_CCtx_setParameter(cstream, ZSTD_c_compressionLevel, ZSTD_CLEVEL_DEFAULT)) ||
            ZSTD_isError(ZSTD_CCtx_setParameter(cstream, ZSTD_c_checksumFlag, 1))) {
            ZSTD_freeCStream(cstream);
            cstream = nullptr;
            throw std::runtime_error("Failed to configure ZSTD_CStream parameters");
        }
        // No explicit init: the first ZSTD_compressStream2 call begins the frame, so parameters
        // set above are honored (ZSTD_initCStream would reset them).
    }

    ~Impl() {
        if (cstream) {
            ZSTD_freeCStream(cstream);
        }
    }

    void CompressInto(const void* src, std::size_t len, ZSTD_EndDirective end) {
        if (failed) {
            throw std::runtime_error("ZSTD stream already failed");
        }
        ZSTD_inBuffer in{src, len, 0};
        bool frame_done = false;
        do {
            ZSTD_outBuffer out{out_buf.data(), out_buf.size(), 0};
            const std::size_t ret = ZSTD_compressStream2(cstream, &out, &in, end);
            if (ZSTD_isError(ret)) {
                failed = true;
                throw std::runtime_error(std::string("ZSTD_compressStream2 failed: ") +
                                         ZSTD_getErrorName(ret));
            }
            if (out.pos > 0) {
                const std::size_t written = writer(out_buf.data(), out.pos);
                if (written == std::numeric_limits<std::size_t>::max() || written != out.pos) {
                    failed = true;
                    throw std::runtime_error("I/O error writing ZSTD stream");
                }
            }
            if (end == ZSTD_e_end && ret == 0) {
                frame_done = true;
            }
        } while (in.pos < in.size || (end == ZSTD_e_end && !frame_done));
        if (end == ZSTD_e_end) {
            frame_ended = true;
        }
    }
};

ZstdOStreamBuf::ZstdOStreamBuf(std::function<std::size_t(const u8*, std::size_t)> writer)
    : impl{std::make_unique<Impl>(std::move(writer))} {
    setp(impl->in_buf.data(), impl->in_buf.data() + impl->in_buf.size());
}

ZstdOStreamBuf::~ZstdOStreamBuf() = default;

ZstdOStreamBuf::int_type ZstdOStreamBuf::overflow(int_type ch) {
    if (impl->failed || impl->frame_ended) {
        return traits_type::eof();
    }
    if (ch != traits_type::eof()) {
        if (pptr() == epptr()) {
            // Put area full: drain it to make room for the incoming byte.
            try {
                impl->CompressInto(impl->in_buf.data(), impl->in_buf.size(), ZSTD_e_continue);
            } catch (const std::exception&) {
                return traits_type::eof();
            }
            pbump(-static_cast<int>(impl->in_buf.size()));
        }
        *pptr() = static_cast<char>(ch);
        pbump(1);
    }
    return traits_type::not_eof(ch);
}

std::streamsize ZstdOStreamBuf::xsputn(const char* src, std::streamsize count) {
    if (impl->failed || impl->frame_ended) {
        return 0;
    }
    std::streamsize total = 0;
    while (total < count) {
        const std::size_t avail = static_cast<std::size_t>(epptr() - pptr());
        const std::size_t take =
            std::min<std::size_t>(avail, static_cast<std::size_t>(count - total));
        std::memcpy(pptr(), src + total, take);
        pbump(static_cast<int>(take));
        total += static_cast<std::streamsize>(take);
        if (pptr() == epptr()) {
            try {
                impl->CompressInto(impl->in_buf.data(), impl->in_buf.size(), ZSTD_e_continue);
            } catch (const std::exception&) {
                // Report a short write (< count) even when this chunk filled the put area on the
                // exact final byte so std::ostream sets badbit immediately.
                return total - static_cast<std::streamsize>(take);
            }
            pbump(-static_cast<int>(impl->in_buf.size()));
        }
    }
    return total;
}

int ZstdOStreamBuf::sync() {
    if (impl->failed || impl->frame_ended) {
        return -1;
    }
    try {
        const std::size_t buffered = static_cast<std::size_t>(pptr() - pbase());
        if (buffered > 0) {
            impl->CompressInto(impl->in_buf.data(), buffered, ZSTD_e_continue);
            pbump(-static_cast<int>(buffered));
        }
    } catch (const std::exception&) {
        return -1;
    }
    return 0;
}

bool ZstdOStreamBuf::Complete() {
    if (impl->failed) {
        return false;
    }
    if (impl->frame_ended) {
        return true;
    }
    try {
        const std::size_t buffered = static_cast<std::size_t>(pptr() - pbase());
        if (buffered > 0) {
            impl->CompressInto(impl->in_buf.data(), buffered, ZSTD_e_continue);
            pbump(-static_cast<int>(buffered));
        }
        impl->CompressInto(nullptr, 0, ZSTD_e_end);
        setp(impl->in_buf.data(), impl->in_buf.data() + impl->in_buf.size());
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

} // namespace Common::Compression

namespace FileUtil {

template <typename T>
void ReadFromIStream(std::istringstream& s, T* out, size_t out_size) {
    s.read(reinterpret_cast<char*>(out), out_size);
}

template <typename T>
void WriteToOStream(std::ostringstream& s, const T* out, size_t out_size) {
    s.write(reinterpret_cast<const char*>(out), out_size);
}

Z3DSMetadata::Z3DSMetadata(const std::span<u8>& source_data) {
    if (source_data.empty())
        return;
    std::string buf(reinterpret_cast<const char*>(source_data.data()), source_data.size());
    std::istringstream in(buf, std::ios::binary);

    u8 version;
    ReadFromIStream(in, &version, sizeof(version));

    if (version != METADATA_VERSION) {
        return;
    }

    while (!in.eof()) {
        Item item;
        ReadFromIStream(in, &item, sizeof(Item));
        // If end item is reached, stop processing
        if (item.type == Item::TYPE_END) {
            break;
        }
        // Only binary type supported for now
        if (item.type != Item::TYPE_BINARY) {
            in.ignore(static_cast<std::streamsize>(item.name_len) + item.data_len);
            continue;
        }
        std::string name(item.name_len, '\0');
        std::vector<u8> data(item.data_len);
        ReadFromIStream(in, name.data(), name.size());
        ReadFromIStream(in, data.data(), data.size());
        items.insert({std::move(name), std::move(data)});
    }
}

std::vector<u8> Z3DSMetadata::AsBinary() {
    if (items.empty())
        return {};
    std::ostringstream out;
    u8 version = METADATA_VERSION;
    WriteToOStream(out, &version, sizeof(u8));

    for (const auto& it : items) {
        Item item{
            .type = Item::TYPE_BINARY,
            .name_len = static_cast<u8>(std::min<size_t>(0xFF, it.first.size())),
            .data_len = static_cast<u16>(std::min<size_t>(0xFFFF, it.second.size())),
        };
        WriteToOStream(out, &item, sizeof(item));
        WriteToOStream(out, it.first.data(), item.name_len);
        WriteToOStream(out, it.second.data(), item.data_len);
    }

    // Write end item
    Item end{};
    WriteToOStream(out, &end, sizeof(end));

    std::string out_str = out.str();
    return std::vector<u8>(out_str.begin(), out_str.end());
}

bool CompressZ3DSFile(const std::string& src_file_name, const std::string& dst_file_name,
                      const std::array<u8, 4>& underlying_magic, size_t frame_size,
                      std::function<ProgressCallback>&& update_callback,
                      std::unordered_map<std::string, std::vector<u8>> metadata) {

    IOFile in_file(src_file_name, "rb");
    if (!in_file.IsOpen()) {
        LOG_ERROR(Common_Filesystem, "Failed to open source file: {}", src_file_name);
        return false;
    }

    std::unique_ptr<IOFile> out_file = std::make_unique<IOFile>(dst_file_name, "wb");
    if (!out_file->IsOpen()) {
        LOG_ERROR(Common_Filesystem, "Failed to open destination file: {}", dst_file_name);
        return false;
    }

    if (Z3DSReadIOFile::GetUnderlyingFileMagic(&in_file) != std::nullopt) {
        LOG_ERROR(Common_Filesystem, "Source file is already compressed, nothing to do: {}",
                  src_file_name);
        return false;
    }

    Z3DSWriteIOFile out_compress_file(std::move(out_file), underlying_magic, frame_size);

    for (auto& it : metadata) {
        std::string val_str(it.second.size(), '\0');
        memcpy(val_str.data(), it.second.data(), val_str.size());
        out_compress_file.Metadata().Add(it.first, val_str);
    }

    size_t next_chunk = out_compress_file.GetNextWriteHint();
    std::vector<u8> buffer(next_chunk);
    size_t in_size = in_file.GetSize();
    size_t written = 0;

    while (written != in_size) {
        size_t to_read = ((in_size - written) > next_chunk) ? next_chunk : (in_size - written);
        if (buffer.size() < to_read) {
            buffer.resize(to_read);
        }
        if (in_file.ReadBytes(buffer.data(), to_read) != to_read) {
            LOG_ERROR(Common_Filesystem, "Failed to read from source file");
            return false;
        }
        if (out_compress_file.WriteBytes(buffer.data(), to_read) != to_read) {
            LOG_ERROR(Common_Filesystem, "Failed to write to destination file");
        }
        written += to_read;
        next_chunk = out_compress_file.GetNextWriteHint();
        if (update_callback) {
            update_callback(written, in_size);
        }
    }
    LOG_INFO(Common_Filesystem, "File {} compressed successfully to {}", src_file_name,
             dst_file_name);
    return true;
}

bool DeCompressZ3DSFile(const std::string& src_file_name, const std::string& dst_file_name,
                        std::function<ProgressCallback>&& update_callback) {

    std::unique_ptr<IOFile> in_file = std::make_unique<IOFile>(src_file_name, "rb");
    if (!in_file->IsOpen()) {
        LOG_ERROR(Common_Filesystem, "Failed to open source file: {}", src_file_name);
        return false;
    }

    IOFile out_file(dst_file_name, "wb");
    if (!out_file.IsOpen()) {
        LOG_ERROR(Common_Filesystem, "Failed to open destination file: {}", dst_file_name);
        return false;
    }

    if (Z3DSReadIOFile::GetUnderlyingFileMagic(in_file.get()) == std::nullopt) {
        LOG_ERROR(Common_Filesystem,
                  "Source file is not compressed or is invalid, nothing to do: {}", src_file_name);
        return false;
    }

    Z3DSReadIOFile in_compress_file(std::move(in_file));
    size_t next_chunk = 64 * 1024 * 1024;
    std::vector<u8> buffer(next_chunk);
    size_t in_size = in_compress_file.GetSize();
    size_t written = 0;

    while (written != in_size) {
        size_t to_read = (in_size - written) > next_chunk ? next_chunk : (in_size - written);
        if (buffer.size() < to_read) {
            buffer.resize(to_read);
        }
        if (in_compress_file.ReadBytes(buffer.data(), to_read) != to_read) {
            LOG_ERROR(Common_Filesystem, "Failed to read from source file");
            return false;
        }
        if (out_file.WriteBytes(buffer.data(), to_read) != to_read) {
            LOG_ERROR(Common_Filesystem, "Failed to write to destination file");
        }
        written += to_read;
        if (update_callback) {
            update_callback(written, in_size);
        }
    }
    LOG_INFO(Common_Filesystem, "File {} decompressed successfully to {}", src_file_name,
             dst_file_name);
    return true;
}
} // namespace FileUtil
