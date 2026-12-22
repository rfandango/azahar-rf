// Copyright 2020-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Copyright 2019 yuzu Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <functional>
#include <memory>
#include <span>
#include <streambuf>
#include <unordered_map>
#include <vector>

#include <boost/serialization/array.hpp>
#include <boost/serialization/unordered_map.hpp>
#include "common/archives.h"
#include "common/common_types.h"

namespace Common::Compression {

/**
 * Compresses a source memory region with Zstandard and returns the compressed data in a vector.
 *
 * @param source the uncompressed source memory region.
 * @param compression_level the used compression level. Should be between 1 and 22.
 *
 * @return the compressed data.
 */
[[nodiscard]] std::vector<u8> CompressDataZSTD(std::span<const u8> source, s32 compression_level);

/**
 * Compresses a source memory region with Zstandard with the default compression level and returns
 * the compressed data in a vector.
 *
 * @param source the uncompressed source memory region.
 *
 * @return the compressed data.
 */
[[nodiscard]] std::vector<u8> CompressDataZSTDDefault(std::span<const u8> source);

/**
 * Gets the decompressed size of the specified Zstandard compressed memory region.
 *
 * @param compressed the compressed source memory region.
 *
 * @return the size of the decompressed data.
 */
[[nodiscard]] std::size_t GetDecompressedSize(std::span<const u8> compressed);

/**
 * Decompresses a source memory region with Zstandard and returns the uncompressed data in a vector.
 *
 * @param compressed the compressed source memory region.
 *
 * @return the decompressed data.
 */
[[nodiscard]] std::vector<u8> DecompressDataZSTD(std::span<const u8> compressed);

/**
 * Streaming Zstandard std::streambuf for zero-copy sequential deserialization (e.g. save states).
 * Reads compressed chunks from an IOFile or an in-memory span and decompresses large reads
 * directly into the caller's destination buffer without allocating a full uncompressed buffer.
 */
class ZstdIStreamBuf final : public std::streambuf {
public:
    explicit ZstdIStreamBuf(std::span<const u8> compressed);
    explicit ZstdIStreamBuf(std::function<std::size_t(u8*, std::size_t)> reader);
    ~ZstdIStreamBuf() override;

    ZstdIStreamBuf(const ZstdIStreamBuf&) = delete;
    ZstdIStreamBuf& operator=(const ZstdIStreamBuf&) = delete;

protected:
    int_type underflow() override;
    std::streamsize xsgetn(char* dst, std::streamsize count) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

/**
 * Decompresses a stream to its end without keeping any of it. Throws std::runtime_error if it is
 * empty, damaged (by its content checksum) or cut short, or if the reader fails.
 *
 * @param reader As for ZstdIStreamBuf.
 */
void VerifyZstdStream(std::function<std::size_t(u8*, std::size_t)> reader);

/**
 * Streaming Zstandard std::streambuf for zero-copy sequential serialization (e.g. save states).
 * Compresses everything written through it and forwards the compressed bytes to a sink in
 * bounded chunks, so the full uncompressed state is never held in memory. Pairs with
 * ZstdIStreamBuf(reader) for a streaming round-trip. The frame uses the same parameters as
 * CompressDataZSTDDefault (default level, content checksum), and Complete() must be called
 * before destruction to write the end-of-frame trailer.
 */
class ZstdOStreamBuf final : public std::streambuf {
public:
    /// The sink returns the number of bytes accepted, or std::numeric_limits<std::size_t>::max()
    /// on failure. Anything short of the full chunk is treated as a failure.
    explicit ZstdOStreamBuf(std::function<std::size_t(const u8*, std::size_t)> writer);
    ~ZstdOStreamBuf() override;

    ZstdOStreamBuf(const ZstdOStreamBuf&) = delete;
    ZstdOStreamBuf& operator=(const ZstdOStreamBuf&) = delete;

    /// Ends the frame, flushing all buffered data and the checksummed trailer through the sink.
    /// Returns false if the sink or the compressor failed; throws nothing itself.
    bool Complete();

protected:
    int_type overflow(int_type ch) override;
    std::streamsize xsputn(const char* src, std::streamsize count) override;
    int sync() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace Common::Compression

namespace FileUtil {

using ProgressCallback = void(std::size_t, std::size_t);

bool CompressZ3DSFile(const std::string& src_file, const std::string& dst_file,
                      const std::array<u8, 4>& underlying_magic, size_t frame_size,
                      std::function<ProgressCallback>&& update_callback = nullptr,
                      std::unordered_map<std::string, std::vector<u8>> metadata = {});

bool DeCompressZ3DSFile(const std::string& src_file, const std::string& dst_file,
                        std::function<ProgressCallback>&& update_callback = nullptr);

} // namespace FileUtil