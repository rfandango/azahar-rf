// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <cstring>
#include <istream>
#include <iterator>
#include <limits>
#include <ostream>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/zstd_compression.h"

namespace Common::Compression {

namespace {
std::vector<u8> MakeTestData(std::size_t size, u32 seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<u16> dist(0, 255);
    std::vector<u8> data(size);
    for (auto& byte : data) {
        byte = static_cast<u8>(dist(rng));
    }
    return data;
}

std::vector<u8> CompressToVector(const std::vector<u8>& data) {
    std::vector<u8> compressed;
    ZstdOStreamBuf buf{[&compressed](const u8* src,
                                     std::size_t len) -> std::size_t {
        compressed.insert(compressed.end(), src, src + len);
        return len;
    }};
    std::ostream stream{&buf};
    stream.write(reinterpret_cast<const char*>(data.data()),
                 static_cast<std::streamsize>(data.size()));
    REQUIRE(buf.Complete());
    return compressed;
}

// Streaming frames do not declare their content size, so the one-shot DecompressDataZSTD cannot
// take them; decompress through the matching streaming reader instead.
std::vector<u8> DecompressStreaming(const std::vector<u8>& compressed) {
    ZstdIStreamBuf in{compressed};
    std::istream stream{&in};
    return std::vector<u8>(std::istreambuf_iterator<char>(stream),
                           std::istreambuf_iterator<char>());
}
} // anonymous namespace

TEST_CASE("ZstdOStreamBuf round trips through ZstdIStreamBuf", "[common][zstd]") {
    // Sizes straddle the streambuf's internal 128 KiB input and output buffers.
    const std::vector<std::size_t> sizes{0,       1,
                                         1000,    128 * 1024,
                                         128 * 1024 + 1,
                                         3 * 128 * 1024,
                                         512 * 1024 + 12345};
    for (const std::size_t size : sizes) {
        const auto data = MakeTestData(size, static_cast<u32>(size));
        const auto compressed = CompressToVector(data);
        const auto decompressed = DecompressStreaming(compressed);
        REQUIRE(decompressed == data);
    }
}

TEST_CASE("ZstdOStreamBuf streams into ZstdIStreamBuf", "[common][zstd]") {
    const auto data = MakeTestData(700 * 1024, 42);
    const auto compressed = CompressToVector(data);

    std::size_t offset = 0;
    ZstdIStreamBuf in{[&compressed,
                       &offset](u8* dst, std::size_t len) -> std::size_t {
        const std::size_t n = std::min(len, compressed.size() - offset);
        std::memcpy(dst, compressed.data() + offset, n);
        offset += n;
        return n;
    }};
    std::istream stream{&in};
    std::vector<u8> out(data.size());
    stream.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    REQUIRE(stream.gcount() == static_cast<std::streamsize>(data.size()));
    REQUIRE(out == data);
    REQUIRE(stream.get() == std::istream::traits_type::eof());
}

TEST_CASE("ZstdOStreamBuf reports sink failures", "[common][zstd]") {
    ZstdOStreamBuf buf{[](const u8*,
                          std::size_t) -> std::size_t {
        return std::numeric_limits<std::size_t>::max();
    }};
    std::ostream stream{&buf};
    stream.exceptions(std::ios_base::badbit);

    const std::vector<char> chunk(1 << 20);
    bool threw = false;
    try {
        stream.write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    } catch (const std::exception&) {
        threw = true;
    }
    REQUIRE(threw);
    REQUIRE_FALSE(buf.Complete());
}

TEST_CASE("ZstdOStreamBuf reports exact-boundary sink failure and stays failed", "[common][zstd]") {
    int sink_calls = 0;
    ZstdOStreamBuf buf{[&sink_calls](const u8*, std::size_t) -> std::size_t {
        ++sink_calls;
        return std::numeric_limits<std::size_t>::max();
    }};
    std::ostream stream{&buf};
    stream.exceptions(std::ios_base::badbit);

    // Write 128 KiB random chunks one at a time so the failure occurs on an exact put-area
    // boundary (where total == count unless xsputn reports a short write).
    const auto data = MakeTestData(256 * 1024, 99);
    bool threw = false;
    try {
        for (std::size_t off = 0; off < data.size(); off += 128 * 1024) {
            stream.write(reinterpret_cast<const char*>(data.data() + off), 128 * 1024);
        }
    } catch (const std::exception&) {
        threw = true;
    }
    REQUIRE(threw);
    REQUIRE(sink_calls == 1);
    // Sticky failure: Complete() must fail immediately without re-invoking the sink or re-feeding
    // already-consumed bytes to ZSTD_CStream.
    REQUIRE_FALSE(buf.Complete());
    REQUIRE(sink_calls == 1);
}

} // namespace Common::Compression
