// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <atomic>
#include <cstring>
#include <istream>
#include <thread>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "common/checked.h"
#include "common/zstd_compression.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/memory.h"
#include "core/memory/cell_marks.h"
#include "core/memory/guard_policy.h"
#include "core/memory/guest_write.h"
#include "core/memory/late_writes.h"
#include "core/memory/write_counts.h"

namespace {

struct ScopedRole {
#ifdef AZAHAR_CHECKED
    explicit ScopedRole(Common::Checked::Role role) : prev{Common::Checked::CurrentRole()} {
        Common::Checked::SetRole(role);
    }
    ~ScopedRole() {
        Common::Checked::SetRole(prev);
    }
    Common::Checked::Role prev;
#else
    explicit ScopedRole(Common::Checked::Role) {}
#endif
};

} // namespace

TEST_CASE("MemorySystem GPU guard: arm, volatile promotion, snapshot, and stitched reads",
          "[core][memory][gpu_guard]") {
    Core::System system;
    Memory::MemorySystem memory{system};
    ScopedRole emu_role{Common::Checked::Role::Emulation};
    Common::Checked::SetDecoderBusy(false);

    memory.TrackGpuReferences(true);

    const PAddr page0 = Memory::FCRAM_PADDR + 0x10000;
    const PAddr page1 = page0 + Memory::CITRA_PAGE_SIZE;
    u8* const ptr0 = memory.GetPhysicalPointer(page0);
    u8* const ptr1 = memory.GetPhysicalPointer(page1);
    REQUIRE(ptr0 != nullptr);
    REQUIRE(ptr1 != nullptr);

    std::memset(ptr0, 0x11, Memory::CITRA_PAGE_SIZE);
    std::memset(ptr1, 0x22, Memory::CITRA_PAGE_SIZE);

    // Decoder notes page0 as vertex data (first read)
    {
        ScopedRole dec_role{Common::Checked::Role::Decoder};
        memory.SetGpuReader(false);
        memory.NoteGpuReference(page0, 64, Memory::GpuReference::VertexData);
    }
    const auto first_reads = memory.TakeFirstReadFigures();
    CHECK(first_reads[static_cast<std::size_t>(Memory::GpuReference::VertexData)] == 1);

    // Hand-over arms page0; no volatile pages yet
    std::vector<u32> snap_pages;
    std::vector<u8> snap_bytes;
    memory.ArmGpuReferences(true, false, 1, 1, 0, 0, {}, false, snap_pages, snap_bytes);
    CHECK(snap_pages.empty());

    // Emulation announces write -> disarms and promotes page0 to volatile
    memory.Disarm(page0, 64, true);

    // Hand-over copies volatile page0 into snapshot
    std::memset(ptr0, 0xAA, Memory::CITRA_PAGE_SIZE);
    memory.ArmGpuReferences(true, false, 2, 1, 0, 0, {}, false, snap_pages, snap_bytes);
    REQUIRE(snap_pages.size() == 1);
    REQUIRE(snap_bytes.size() >= Memory::CITRA_PAGE_SIZE);

    // Emulation mutates live FCRAM after hand-over
    std::memset(ptr0, 0x55, Memory::CITRA_PAGE_SIZE);

    // Decoder reads through snapshot: page0 sees 0xAA (snapshot), page1 sees 0x22 (live),
    // and a read straddling page0..page1 stitches snapshot + live seamlessly.
    {
        ScopedRole dec_role{Common::Checked::Role::Decoder};
        memory.UseGpuSnapshot(snap_pages, snap_bytes.data());

        const u8* const in_page0 = memory.GpuRead(page0 + 16, 32);
        REQUIRE(in_page0 != nullptr);
        CHECK(in_page0[0] == 0xAA);
        CHECK(in_page0[31] == 0xAA);

        const u8* const in_page1 = memory.GpuRead(page1, 16);
        REQUIRE(in_page1 != nullptr);
        CHECK(in_page1[0] == 0x22);

        const u8* const stitched = memory.GpuRead(page1 - 8, 16);
        REQUIRE(stitched != nullptr);
        for (int i = 0; i < 8; ++i) {
            CHECK(stitched[i] == 0xAA);
        }
        for (int i = 8; i < 16; ++i) {
            CHECK(stitched[i] == 0x22);
        }

        memory.DropGpuSnapshot();
    }

    const auto [given, read] = memory.TakeSnapshotReadFigures();
    CHECK(given == 1);
    CHECK(read == 1);
}

TEST_CASE("MemorySystem GPU guard: narrow copies, unheld read feedback, and quiet re-arm",
          "[core][memory][gpu_guard]") {
    Core::System system;
    Memory::MemorySystem memory{system};
    ScopedRole emu_role{Common::Checked::Role::Emulation};
    Common::Checked::SetDecoderBusy(false);

    memory.TrackGpuReferences(true);

    const PAddr page_a = Memory::FCRAM_PADDR + 0x20000;
    const PAddr page_b = page_a + Memory::CITRA_PAGE_SIZE;
    std::memset(memory.GetPhysicalPointer(page_a), 0x31, Memory::CITRA_PAGE_SIZE);
    std::memset(memory.GetPhysicalPointer(page_b), 0x42, Memory::CITRA_PAGE_SIZE);

    // Make both pages volatile vertex data
    {
        ScopedRole dec_role{Common::Checked::Role::Decoder};
        memory.SetGpuReader(false);
        memory.NoteGpuReference(page_a, 64, Memory::GpuReference::VertexData);
        memory.NoteGpuReference(page_b, 64, Memory::GpuReference::VertexData);
    }
    std::vector<u32> pages;
    std::vector<u8> bytes;
    memory.ArmGpuReferences(true, false, 1, 1, 0, 0, {}, false, pages, bytes);
    memory.Disarm(page_a, 64, true);
    memory.Disarm(page_b, 64, true);

    REQUIRE(memory.BeginWantedCopies());
    CHECK(memory.HasVolatileIn(page_a, 64));
    CHECK(memory.HasVolatileIn(page_b, 64));

    // Only want page_a in this narrow hand-over -> page_b is skipped
    memory.WantCopyOf(page_a, 64);
    pages.clear();
    memory.ArmGpuReferences(true, false, 2, 1, 0, 0, {}, true, pages, bytes);
    REQUIRE(pages.size() == 1);

    // Decoder reads uncopied volatile page_b -> triggers NoteUnheldRead feedback
    {
        ScopedRole dec_role{Common::Checked::Role::Decoder};
        memory.SetGpuReader(false);
        memory.UseGpuSnapshot(pages, bytes.data());
        (void)memory.GpuRead(page_b, 32);
        memory.DropGpuSnapshot();
    }
    const auto [skipped, unheld] = memory.TakeNarrowFigures();
    CHECK(skipped == 1);
    CHECK(unheld == 1);

    // Next narrow hand-over must now force-copy page_b even when not wanted
    REQUIRE(memory.BeginWantedCopies());
    memory.WantCopyOf(page_a, 64);
    pages.clear();
    memory.ArmGpuReferences(true, false, 3, 2, 0, 0, {}, true, pages, bytes);
    CHECK(pages.size() == 2);

    // Advance VBlanks with page contents unchanged so quiet pages re-arm
    for (int vb = 0; vb < 40; ++vb) {
        memory.ApplyLateWrites();
        pages.clear();
        memory.ArmGpuReferences(true, false, 4 + vb, 4 + vb, 0, 0, {}, false, pages, bytes);
    }
    const auto ages = memory.VolatileAgesNow();
    CHECK(ages.armed_again >= 1);

    // DisarmAll clears armed/shut marks cleanly
    memory.DisarmAll();
}

TEST_CASE("MemorySystem GPU guard: two-thread snapshot isolation under concurrent writes",
          "[core][memory][gpu_guard]") {
    Core::System system;
    Memory::MemorySystem memory{system};
    ScopedRole emu_role{Common::Checked::Role::Emulation};
    Common::Checked::SetDecoderBusy(false);

    memory.TrackGpuReferences(true);

    const PAddr base = Memory::FCRAM_PADDR + 0x40000;
    u8* const live = memory.GetPhysicalPointer(base);
    REQUIRE(live != nullptr);

    // Seed and promote base page to volatile
    std::memset(live, 0x01, Memory::CITRA_PAGE_SIZE);
    {
        ScopedRole dec_role{Common::Checked::Role::Decoder};
        memory.SetGpuReader(false);
        memory.NoteGpuReference(base, 128, Memory::GpuReference::VertexData);
    }
    std::vector<u32> seed_pages;
    std::vector<u8> seed_bytes;
    memory.ArmGpuReferences(true, false, 1, 1, 0, 0, {}, false, seed_pages, seed_bytes);
    memory.Disarm(base, 128, true);

    struct Job {
        std::vector<u32> pages;
        std::vector<u8> bytes;
        u8 expected{};
    };

    static constexpr int ROUNDS = 64;
    std::atomic<int> submitted{0};
    std::atomic<int> completed{0};
    std::atomic<int> mismatches{0};
    std::vector<Job> ring(ROUNDS);

    std::thread decoder([&] {
        ScopedRole dec_role{Common::Checked::Role::Decoder};
        memory.SetGpuReader(false);
        for (int i = 0; i < ROUNDS; ++i) {
            while (submitted.load(std::memory_order_acquire) <= i) {
                std::this_thread::yield();
            }
            const Job& job = ring[i];
            memory.UseGpuSnapshot(job.pages, job.bytes.data());
            const u8* const data = memory.GpuRead(base, 256);
            if (data == nullptr || data[0] != job.expected || data[255] != job.expected) {
                mismatches.fetch_add(1, std::memory_order_relaxed);
            }
            memory.DropGpuSnapshot();
            completed.store(i + 1, std::memory_order_release);
        }
    });

    Common::Checked::SetDecoderBusy(true);
    for (int i = 0; i < ROUNDS; ++i) {
        const u8 pattern = static_cast<u8>(0x20 + (i & 0x7F));
        std::memset(live, pattern, Memory::CITRA_PAGE_SIZE);
        ring[i].expected = pattern;
        memory.ArmGpuReferences(true, false, static_cast<u64>(i + 2),
                                static_cast<u64>(completed.load(std::memory_order_acquire) + 1), 0,
                                0, {}, false, ring[i].pages, ring[i].bytes);
        submitted.store(i + 1, std::memory_order_release);
        // Immediately overwrite live FCRAM while decoder is still reading the snapshot
        std::memset(live, static_cast<u8>(pattern ^ 0xFF), Memory::CITRA_PAGE_SIZE);
    }

    decoder.join();
    Common::Checked::SetDecoderBusy(false);

    CHECK(completed.load() == ROUNDS);
    CHECK(mismatches.load() == 0);
}

TEST_CASE("Memory::WriteCounts and LateWrites standalone behavior",
          "[core][memory][gpu_guard]") {
    Memory::WriteCounts counts;
    counts.Resize(Memory::GPU_CELL_PAGES);

    const PAddr p = Memory::FCRAM_PADDR + 0x30000;
    CHECK(counts.GpuCount(p, 64) == 0);
    counts.NoteGpuWritten(p, 64);
    CHECK(counts.GpuCount(p, 64) == 1);
    // Different 64-byte cell on the same page reports 0
    CHECK(counts.GpuCount(p + 128, 64) == 0);

    counts.NoteCpuWritten(p + 128, 64);
    CHECK(counts.CpuCount(p + 128, 64) == 1);
    CHECK(counts.CpuCount(p, 64) == 0);

    Memory::LateWrites late;
    std::mutex guard_mutex;
    int refreshes = 0;
    late.ExemptReads(p, 128, guard_mutex, [&](PAddr, u32) { refreshes++; });
    CHECK(refreshes == 1);
    CHECK(late.IsExempt(p, 64));
    CHECK_FALSE(late.IsExempt(p + 256, 64));

    std::array<u8, 128> buf{};
    late.Post(p, std::vector<u8>(64, 0x7E));
    late.AdvanceVBlank();
    int written_cb = 0;
    late.Apply([&](PAddr a) { return a == p ? buf.data() : nullptr; },
               [&](PAddr, u32) { refreshes++; }, [&](PAddr, u32) { written_cb++; });
    CHECK(written_cb == 1);
    CHECK(buf[0] == 0x7E);
    CHECK(buf[63] == 0x7E);
    CHECK(buf[64] == 0x00);
}

TEST_CASE("Memory::GuardPolicy and CellMarks standalone behavior",
          "[core][memory][gpu_guard]") {
    using T = Memory::GuardPolicy::Thresholds;

    // Volatile repromotion backoff: doubles up to MOST_LOOKS, resets to 1 after CALM_AFTER
    CHECK(Memory::GuardPolicy::LooksNeededOnRepromotion(1, 10) == 2);
    CHECK(Memory::GuardPolicy::LooksNeededOnRepromotion(32, 10) == T::MOST_LOOKS);
    CHECK(Memory::GuardPolicy::LooksNeededOnRepromotion(64, 10) == T::MOST_LOOKS);
    CHECK(Memory::GuardPolicy::LooksNeededOnRepromotion(64, T::CALM_AFTER + 1) == 1);

    // GPU-written return threshold
    CHECK_FALSE(Memory::GuardPolicy::ShouldGiveBackWritten(T::WRITTEN_FOR));
    CHECK(Memory::GuardPolicy::ShouldGiveBackWritten(T::WRITTEN_FOR + 1));

    // Narrow-copy profitability window: unprofitable window triggers exponential pause backoff
    Memory::GuardPolicy policy;
    CHECK(policy.IsDrawFollowingActive(0));
    for (u32 i = 0; i < T::FOLLOW_WINDOW; ++i) {
        policy.NoteDrawsFollowed(10, 100);
    }
    CHECK_FALSE(policy.IsDrawFollowingActive(100));
    CHECK(policy.PausedUntil() == 100 + T::FOLLOW_PAUSE_FIRST);
    CHECK(policy.IsDrawFollowingActive(100 + T::FOLLOW_PAUSE_FIRST));

    // Second consecutive unprofitable window doubles the pause
    for (u32 i = 0; i < T::FOLLOW_WINDOW; ++i) {
        policy.NoteDrawsFollowed(10, 500);
    }
    CHECK(policy.PausedUntil() == 500 + T::FOLLOW_PAUSE_FIRST * 2);

    // Profitable window keeps draw following active and resets pause duration
    for (u32 i = 0; i < T::FOLLOW_WINDOW; ++i) {
        policy.NoteSavedCopies(5);
        policy.NoteDrawsFollowed(4, 2000);
    }
    CHECK(policy.IsDrawFollowingActive(2000));
    policy.Reset();
    CHECK(policy.PausedUntil() == 0);

    // CellMarks: whole-cell and sub-64-byte edge coverage / written tracking + settle
    Memory::CellMarks marks;
    marks.Resize(4);
    marks.AttachEdges(nullptr);
    std::mutex guard_mutex;

    // Partial byte range [16..47] in cell 0 of page 1 allocates an edge slot
    marks.SetCoveredBytes(guard_mutex, 1, 16, 47, true);
    CHECK(marks.TouchesCovered(1, 20, 30));
    CHECK_FALSE(marks.TouchesCovered(1, 0, 15));
    CHECK_FALSE(marks.TouchesCovered(1, 48, 63));
    CHECK((marks.EdgeCellWord(1) & 1u) != 0);

    // Completing the remaining bytes [0..15] and [48..63] settles the edge back to whole-cell
    marks.SetCoveredBytes(guard_mutex, 1, 0, 15, true);
    marks.SetCoveredBytes(guard_mutex, 1, 48, 63, true);
    CHECK(marks.TouchesCovered(1, 0, 63));
    CHECK((marks.EdgeCellWord(1) & 1u) == 0);

    // Partial written range [80..95] in cell 1 of page 2
    marks.AddWrittenBytes(guard_mutex, 2, 80, 95);
    CHECK(marks.TouchesWritten(2, 80, 95));
    CHECK_FALSE(marks.TouchesWritten(2, 64, 79));
    CHECK_FALSE(marks.TouchesWritten(2, 96, 127));
    CHECK(marks.WritesAllOf(2, 80, 95));
    CHECK_FALSE(marks.WritesAllOf(2, 79, 95));

    // Clearing covered bytes leaves written bytes intact
    marks.ClearCoveredBytes(guard_mutex);
    CHECK_FALSE(marks.TouchesCovered(1, 0, 63));
    CHECK(marks.TouchesWritten(2, 80, 95));
}

TEST_CASE("MemorySystem cross-page scalar Read/Write splits cleanly across page boundaries",
          "[core][memory][gpu_guard]") {
    Core::System system;
    Memory::MemorySystem memory{system};
    auto page_table = std::make_shared<Memory::PageTable>();
    memory.RegisterPageTable(page_table);
    memory.SetCurrentPageTable(page_table);

    // Map two non-adjacent FCRAM pages contiguously in virtual space (0x08000000 and 0x08001000)
    const u32 off_a = 0x50000;
    const u32 off_b = 0x54000; // intentionally non-adjacent to off_a + 0x1000
    const u32 off_guard = off_a + Memory::CITRA_PAGE_SIZE;
    u8* const ptr_a = memory.GetFCRAMPointer(off_a);
    u8* const ptr_b = memory.GetFCRAMPointer(off_b);
    u8* const ptr_guard = memory.GetFCRAMPointer(off_guard);
    std::memset(ptr_a, 0x00, Memory::CITRA_PAGE_SIZE);
    std::memset(ptr_b, 0x00, Memory::CITRA_PAGE_SIZE);
    std::memset(ptr_guard, 0xAA, Memory::CITRA_PAGE_SIZE);

    const VAddr vbase = Memory::HEAP_VADDR;
    memory.MapMemoryRegion(*page_table, vbase, Memory::CITRA_PAGE_SIZE,
                           memory.GetFCRAMRef(off_a));
    memory.MapMemoryRegion(*page_table, vbase + Memory::CITRA_PAGE_SIZE, Memory::CITRA_PAGE_SIZE,
                           memory.GetFCRAMRef(off_b));

    // Unaligned 32-bit write straddling the page boundary (0xFFE..0x1001)
    memory.Write32(vbase + Memory::CITRA_PAGE_SIZE - 2, 0x11223344u);
    CHECK(ptr_a[Memory::CITRA_PAGE_SIZE - 2] == 0x44);
    CHECK(ptr_a[Memory::CITRA_PAGE_SIZE - 1] == 0x33);
    CHECK(ptr_b[0] == 0x22);
    CHECK(ptr_b[1] == 0x11);
    // Physical page physically following ptr_a must NOT be overwritten
    CHECK(ptr_guard[0] == 0xAA);
    CHECK(ptr_guard[1] == 0xAA);
    CHECK(memory.Read32(vbase + Memory::CITRA_PAGE_SIZE - 2) == 0x11223344u);

    // Unaligned 64-bit write straddling the page boundary (0xFFC..0x1003)
    memory.Write64(vbase + Memory::CITRA_PAGE_SIZE - 4, 0x0102030405060708ULL);
    CHECK(ptr_a[Memory::CITRA_PAGE_SIZE - 4] == 0x08);
    CHECK(ptr_b[3] == 0x01);
    CHECK(ptr_guard[0] == 0xAA);
    CHECK(memory.Read64(vbase + Memory::CITRA_PAGE_SIZE - 4) == 0x0102030405060708ULL);

    memory.UnregisterPageTable(page_table);
}

TEST_CASE("ZstdIStreamBuf streams small and large direct-to-destination reads accurately",
          "[common][savestate]") {
    // 512 KiB pattern combining compressible runs and pseudo-random bytes (> 128 KiB OUT_BUF_SIZE)
    constexpr std::size_t TOTAL = 512 * 1024 + 37;
    std::vector<u8> original(TOTAL);
    for (std::size_t i = 0; i < TOTAL; ++i) {
        original[i] = (i & 0x3FF) < 768 ? static_cast<u8>((i >> 10) & 0xFF)
                                        : static_cast<u8>((i * 2654435761u) >> 24);
    }

    const std::vector<u8> compressed = Common::Compression::CompressDataZSTDDefault(original);
    REQUIRE_FALSE(compressed.empty());

    // 1. Span constructor with mixed small + huge (> 128 KiB) + trailing reads
    {
        Common::Compression::ZstdIStreamBuf buf{std::span<const u8>{compressed}};
        std::istream in{&buf};
        std::vector<u8> out(TOTAL);
        in.read(reinterpret_cast<char*>(out.data()), 13);
        REQUIRE(in.gcount() == 13);
        in.read(reinterpret_cast<char*>(out.data() + 13), 256 * 1024);
        REQUIRE(in.gcount() == 256 * 1024);
        in.read(reinterpret_cast<char*>(out.data() + 13 + 256 * 1024),
                static_cast<std::streamsize>(TOTAL - 13 - 256 * 1024));
        REQUIRE(in.gcount() == static_cast<std::streamsize>(TOTAL - 13 - 256 * 1024));
        CHECK(out == original);
    }

    // 2. Chunked callback reader (simulating IOFile::ReadBytes with odd 4099-byte chunks)
    {
        std::size_t pos = 0;
        Common::Compression::ZstdIStreamBuf buf{
            [&](u8* dst, std::size_t max_len) -> std::size_t {
                const std::size_t avail = compressed.size() - pos;
                const std::size_t take = std::min<std::size_t>({avail, max_len, 4099});
                if (take != 0) {
                    std::memcpy(dst, compressed.data() + pos, take);
                    pos += take;
                }
                return take;
            }};
        std::istream in{&buf};
        std::vector<u8> out(TOTAL);
        in.read(reinterpret_cast<char*>(out.data()), 7);
        REQUIRE(in.gcount() == 7);
        in.read(reinterpret_cast<char*>(out.data() + 7),
                static_cast<std::streamsize>(TOTAL - 7));
        REQUIRE(in.gcount() == static_cast<std::streamsize>(TOTAL - 7));
        CHECK(out == original);
    }
}

TEST_CASE("Timing::Reset and MemorySystem::ResetForStateLoad cleanly reinitialize state",
          "[core][savestate]") {
    Core::Timing timing{2, 100, 1000};
    int fired = 0;
    auto* ev = timing.RegisterEvent("test_ev", [&](u64, s64) { fired++; });
    timing.ScheduleEvent(100, ev);
    timing.SetProcessorClockMultiplier(3);

    timing.Reset(4, 100, 2000);
    CHECK(timing.GetTimer(3) != nullptr);
    auto* ev2 = timing.RegisterEvent("test_ev", [&](u64, s64) { fired += 10; });
    REQUIRE(ev2 != nullptr);
    timing.ScheduleEvent(50, ev2);
    CHECK(fired == 0);

    Core::System system;
    Memory::MemorySystem memory{system};
    ScopedRole emu_role{Common::Checked::Role::Emulation};
    Common::Checked::SetDecoderBusy(false);
    memory.TrackGpuReferences(true);
    const PAddr page = Memory::FCRAM_PADDR + 0x20000;
    {
        ScopedRole dec_role{Common::Checked::Role::Decoder};
        memory.SetGpuReader(false);
        memory.NoteGpuReference(page, 128, Memory::GpuReference::VertexData);
    }
    std::vector<u32> pages;
    std::vector<u8> bytes;
    memory.ArmGpuReferences(true, false, 1, 1, 0, 0, {}, false, pages, bytes);
    memory.ResetForStateLoad();
    CHECK(memory.GetCurrentPageTable() == nullptr);
    CHECK(memory.GetPhysicalPointer(page) != nullptr);
}
