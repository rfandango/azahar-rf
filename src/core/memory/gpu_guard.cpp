// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <cstring>
#include <utility>
#include "common/trace_markers.h"
#include "core/memory/gpu_guard.h"

namespace Memory {

void GpuGuard::Resize(std::size_t page_count) {
    reference_noted.resize(page_count);
    reference_kind.resize(page_count);
    reference_cells.resize(page_count);
    written_cells_noted.resize(page_count);
    reference_state.resize(page_count);
    gpu_wrote.resize(page_count);
    looks_taken.resize(page_count);
    armed_again_at.resize(page_count);
    snapshot_slot.resize(page_count);
    snapshot_last_read = std::make_unique<std::atomic<u32>[]>(page_count);
    volatile_flag = std::make_unique<std::atomic<u8>[]>(page_count);
#ifdef AZAHAR_CHECKED
    checked_armed_hash.resize(page_count);
    checked_armed_valid.resize(page_count);
    checked_gpu_touched = std::make_unique<std::atomic<u8>[]>(page_count);
#endif
}

void GpuGuard::Reset() {
    track_references.store(false, std::memory_order_relaxed);
    {
        std::scoped_lock lock{reference_mutex};
        new_references.clear();
        new_transfer_references.clear();
        new_written.clear();
        new_written_stretches.clear();
        unheld_pages.clear();
        forgotten_pages.clear();
    }
    const std::size_t page_count = reference_state.size();
    std::fill(reference_noted.begin(), reference_noted.end(), u8{0});
    gpu_reader = 1;
    std::fill(reference_kind.begin(), reference_kind.end(), u8{0});
    std::fill(reference_cells.begin(), reference_cells.end(), u64{0});
    std::fill(written_cells_noted.begin(), written_cells_noted.end(), u64{0});
    written_bytes_noted.clear();
    std::fill(reference_state.begin(), reference_state.end(), u8{0});
    to_arm.clear();
    to_arm_transfer.clear();
    to_shut.clear();
    std::fill(gpu_wrote.begin(), gpu_wrote.end(), u64{0});
    note_written_anew.store(false, std::memory_order_relaxed);
    next_note_written = 0;
    gpu_written_figures = {};
    gpu_written_pages.clear();
    volatile_pages.clear();
    for (std::size_t i = 0; i < page_count; ++i) {
        volatile_flag[i].store(0, std::memory_order_relaxed);
        snapshot_last_read[i].store(0, std::memory_order_relaxed);
    }
    volatile_count.store(0, std::memory_order_relaxed);
    has_unheld.store(false, std::memory_order_relaxed);
    unheld_reads.store(0, std::memory_order_relaxed);
    for (auto& c : first_reads) {
        c.store(0, std::memory_order_relaxed);
    }
    narrowed_out = 0;
    policy.Reset();
    snapshot_wanted.clear();
    snapshot_bytes_copied = 0;
    snapshot_pages = nullptr;
    snapshot_bytes = nullptr;
    std::fill(snapshot_slot.begin(), snapshot_slot.end(), u16{0});
    snapshot_read.clear();
    snapshot_given_sum.store(0, std::memory_order_relaxed);
    snapshot_read_sum.store(0, std::memory_order_relaxed);
    snapshot_turn.store(1, std::memory_order_relaxed);
    stitched.clear();
    std::fill(looks_taken.begin(), looks_taken.end(), u8{0});
    std::fill(armed_again_at.begin(), armed_again_at.end(), u64{0});
    armed_again_count = 0;
    written_again_count = 0;
    has_forgotten.store(false, std::memory_order_relaxed);
    forgotten_count = 0;
    noted_stretches.fill({});
#ifdef AZAHAR_CHECKED
    std::fill(checked_armed_hash.begin(), checked_armed_hash.end(), u64{0});
    std::fill(checked_armed_valid.begin(), checked_armed_valid.end(), u8{0});
    checked_armed_list.clear();
    checked_armed_cursor = 0;
    for (std::size_t i = 0; i < page_count; ++i) {
        checked_gpu_touched[i].store(0, std::memory_order_relaxed);
    }
#endif
}

void GpuGuard::SetGpuReader(bool transfer) {
    CHECKED_GPU_SIDE("MemorySystem::SetGpuReader");
    gpu_reader = transfer ? 16 : 1;
    if (note_written_anew.load(std::memory_order_relaxed)) [[unlikely]] {
        note_written_anew.store(false, std::memory_order_relaxed);
        for (u8& noted : reference_noted) {
            noted &= static_cast<u8>(~2);
        }
        noted_stretches.fill({});
    }
    if (has_forgotten.load(std::memory_order_relaxed)) [[unlikely]] {
        std::vector<u32> pages;
        {
            std::scoped_lock lock{reference_mutex};
            pages.swap(forgotten_pages);
            has_forgotten.store(false, std::memory_order_relaxed);
        }
        for (const u32 page : pages) {
            reference_noted[page] &= static_cast<u8>(~(1 | 16));
        }
        noted_stretches.fill({});
    }
}

void GpuGuard::NoteGpuReference(PAddr addr, u32 size, GpuReference kind) {
    CHECKED_GPU_SIDE("MemorySystem::NoteGpuReference");
    NoteGpuPages(addr, size, gpu_reader, kind);
}

void GpuGuard::NoteGpuWritten(PAddr addr, u32 size) {
    CHECKED_GPU_SIDE("MemorySystem::NoteGpuWritten");
#ifdef AZAHAR_CHECKED
    if (size != 0) {
        const u64 last = u64{addr} + size - 1;
        for (u64 at = addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
            if (const auto page = CellPage(static_cast<PAddr>(at))) {
                checked_gpu_touched[*page].store(1, std::memory_order_release);
            }
        }
    }
#endif
    NoteGpuPages(addr, size, 2, GpuReference::Other);
}

void GpuGuard::NoteWrittenStretch(std::size_t page, u32 first, u32 last) {
    u64 whole = CellMask(first, last);
    bool fresh = false;
    for (const u32 cell : {first >> 6, last >> 6}) {
        const u64 bit = u64{1} << cell;
        const u64 bytes = ByteMask(std::max(first, cell * 64) - cell * 64,
                                   std::min(last, cell * 64 + 63) - cell * 64);
        if (bytes == ~u64{0} || (whole & bit) == 0) {
            continue;
        }
        whole &= ~bit;
        if ((written_cells_noted[page] & bit) != 0) {
            continue;
        }
        u64& known = written_bytes_noted[static_cast<u32>(page * 64 + cell)];
        if ((known & bytes) != bytes) {
            known |= bytes;
            fresh = true;
        }
    }
    if ((written_cells_noted[page] & whole) != whole) {
        written_cells_noted[page] |= whole;
        fresh = true;
    }
    if (fresh) {
        std::scoped_lock lock{reference_mutex};
        new_written_stretches.push_back({static_cast<u32>(page), first, last});
    }
}

void GpuGuard::NoteGpuPages(PAddr addr, u32 size, u8 bit, GpuReference kind) {
    if (!track_references.load(std::memory_order_relaxed) || size == 0) {
        return;
    }
    const u64 stretch = u64{addr} << 32 | size;
    const u32 what = u32{bit} << 8 | static_cast<u32>(kind);
    NotedStretch& noted = noted_stretches[(stretch * 0x9E3779B97F4A7C15ULL) >> 52];
    if (noted.stretch == stretch && noted.what == what) {
        return;
    }
    noted = {stretch, what};
    const u64 last = u64{addr} + size - 1;
    for (u64 at = addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
        const auto page = CellPage(static_cast<PAddr>(at));
        if (!page) {
            continue;
        }
        const u32 first = at < addr ? addr & CITRA_PAGE_MASK : 0;
        const u32 end =
            at + CITRA_PAGE_SIZE - 1 > last ? static_cast<u32>(last) & CITRA_PAGE_MASK
                                            : CITRA_PAGE_MASK;
        const u64 cells = CellMask(first, end);
        if (bit != 2) {
            reference_cells[*page] |= cells;
            reference_kind[*page] = static_cast<u8>(kind);
        } else {
            NoteWrittenStretch(*page, first, end);
        }
        if ((reference_noted[*page] & bit) != 0) {
            continue;
        }
        reference_noted[*page] |= bit;
        if (bit != 2) {
            first_reads[static_cast<std::size_t>(kind) % first_reads.size()].fetch_add(
                1, std::memory_order_relaxed);
        }
        std::scoped_lock lock{reference_mutex};
        (bit == 1   ? new_references
         : bit == 2 ? new_written
                    : new_transfer_references)
            .push_back(static_cast<u32>(*page));
    }
}

void GpuGuard::AddVolatile(std::size_t page, u64 vblank) {
    if ((reference_state[page] & 32) != 0 ||
        volatile_pages.size() >= Thresholds::MAX_VOLATILE_PAGES) {
        return;
    }
    reference_state[page] |= 32;
    volatile_flag[page].store(1, std::memory_order_relaxed);
    volatile_count.fetch_add(1, std::memory_order_relaxed);
    VolatilePage entry{};
    entry.page = static_cast<u32>(page);
    entry.read_turn = snapshot_last_read[page].load(std::memory_order_relaxed);
    entry.read_vblank = vblank;
    entry.next_look = vblank + (page & 7);
    if (armed_again_at[page] != 0) {
        written_again_count++;
        entry.looks_needed =
            GuardPolicy::LooksNeededOnRepromotion(looks_taken[page], vblank - armed_again_at[page]);
        armed_again_at[page] = 0;
    }
    looks_taken[page] = static_cast<u8>(entry.looks_needed);
    volatile_pages.insert(std::lower_bound(volatile_pages.begin(), volatile_pages.end(), entry,
                                           [](const VolatilePage& a, const VolatilePage& b) {
                                               return a.page < b.page;
                                           }),
                          entry);
}

#ifdef AZAHAR_CHECKED
void GpuGuard::CheckedArmPage(const PageHost& host, std::size_t page) {
    if ((reference_state[page] & 4) != 0 ||
        checked_gpu_touched[page].load(std::memory_order_acquire) != 0) {
        checked_armed_valid[page] = 0;
        return;
    }
    const PAddr addr = CellPageAddress(page);
    if (const u8* const ptr = host.get_physical_ptr(host.ctx, addr)) {
        checked_armed_hash[page] = Common::ComputeHash64(ptr, CITRA_PAGE_SIZE);
        if (checked_armed_valid[page] == 0) {
            checked_armed_valid[page] = 1;
            checked_armed_list.push_back(static_cast<u32>(page));
        }
    }
}

void GpuGuard::CheckedVerifyPage(const PageHost& host, std::size_t page, const char* when) {
    if (checked_armed_valid[page] == 0) {
        return;
    }
    if ((reference_state[page] & 4) != 0 ||
        checked_gpu_touched[page].load(std::memory_order_acquire) != 0) {
        checked_armed_valid[page] = 0;
        return;
    }
    const PAddr addr = CellPageAddress(page);
    const u8* const ptr = host.get_physical_ptr(host.ctx, addr);
    if (ptr == nullptr) {
        checked_armed_valid[page] = 0;
        return;
    }
    const u64 now_hash = Common::ComputeHash64(ptr, CITRA_PAGE_SIZE);
    if (now_hash != checked_armed_hash[page]) {
        checked_armed_valid[page] = 0;
        CHECKED(false,
                "an armed GPU-held page {:08X} changed without an announcement ({}, kind={}, "
                "cells={:016X})",
                addr, when, reference_kind[page], reference_cells[page]);
    }
}

void GpuGuard::CheckedSweepArmed(const PageHost& host) {
    static constexpr std::size_t SWEEP_PER_HANDOVER = 16;
    std::size_t checked = 0;
    while (checked < SWEEP_PER_HANDOVER && !checked_armed_list.empty()) {
        if (checked_armed_cursor >= checked_armed_list.size()) {
            checked_armed_cursor = 0;
        }
        const u32 page = checked_armed_list[checked_armed_cursor];
        if (checked_armed_valid[page] == 0 || (reference_state[page] & 2) == 0) {
            checked_armed_list[checked_armed_cursor] = checked_armed_list.back();
            checked_armed_list.pop_back();
            continue;
        }
        CheckedVerifyPage(host, page, "between hand-overs");
        checked_armed_cursor++;
        checked++;
    }
}
#endif

void GpuGuard::ArmReferences(const PageHost& host, u64 vblank, bool for_list, bool for_transfer,
                             u64 queued_before, u64 done, PAddr source_addr, u32 source_size,
                             std::span<const std::pair<PAddr, u32>> written, bool narrow,
                             std::vector<u32>& snapshot_pages_out,
                             std::vector<u8>& snapshot_bytes_out) {
    CHECKED_ROLE(Emulation, "MemorySystem::ArmGpuReferences");
    if (has_unheld.load(std::memory_order_relaxed)) [[unlikely]] {
        std::vector<u32> unheld;
        {
            std::scoped_lock lock{reference_mutex};
            unheld.swap(unheld_pages);
            has_unheld.store(false, std::memory_order_relaxed);
        }
        for (const u32 page : unheld) {
            const auto entry = std::lower_bound(
                volatile_pages.begin(), volatile_pages.end(), page,
                [](const VolatilePage& one, u32 number) { return one.page < number; });
            if (entry != volatile_pages.end() && entry->page == page) {
                entry->always_until = vblank + Thresholds::ALWAYS_COPIED_FOR;
            }
        }
    }
    std::vector<u32> fresh_list;
    std::vector<u32> fresh_transfer;
    std::vector<u32> fresh_written;
    std::vector<std::array<u32, 3>> fresh_written_stretches;
    {
        std::scoped_lock lock{reference_mutex};
        fresh_list.swap(new_references);
        fresh_transfer.swap(new_transfer_references);
        fresh_written.swap(new_written);
        fresh_written_stretches.swap(new_written_stretches);
    }
    for (const u32 page : fresh_written) {
        gpu_wrote[page] = vblank;
    }
    for (const auto& [page, first, last] : fresh_written_stretches) {
        host.add_written_bytes(host.ctx, page, first, last);
        host.refresh_write_guard(host.ctx, page);
    }
    if (for_transfer && source_size != 0) {
        const u64 last = u64{source_addr} + source_size - 1;
        for (u64 at = source_addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
            const auto page = CellPage(static_cast<PAddr>(at));
            if (page && (reference_state[*page] & 16) == 0) {
                fresh_transfer.push_back(static_cast<u32>(*page));
            }
        }
    }
    for (const auto& [addr, size] : written) {
        if (size == 0) {
            continue;
        }
        const u64 last = u64{addr} + size - 1;
        for (u64 at = addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
            const auto page = CellPage(static_cast<PAddr>(at));
            if (!page) {
                continue;
            }
            const u32 first = at < addr ? addr & CITRA_PAGE_MASK : 0;
            const u32 end =
                at + CITRA_PAGE_SIZE - 1 > last ? static_cast<u32>(last) & CITRA_PAGE_MASK
                                                : CITRA_PAGE_MASK;
            host.add_written_bytes(host.ctx, *page, first, end);
            host.refresh_write_guard(host.ctx, *page);
            gpu_wrote[*page] = vblank;
            if ((reference_state[*page] & 4) == 0) {
                fresh_written.push_back(static_cast<u32>(*page));
            }
        }
    }
    std::vector<u8>& state = reference_state;
    const auto learn = [&](const std::vector<u32>& fresh, std::vector<u32>& waiting, u8 known) {
        for (const u32 page : fresh) {
            if ((state[page] & known) == 0) {
                state[page] |= known;
                waiting.push_back(page);
            }
        }
    };
    learn(fresh_list, to_arm, 1);
    learn(fresh_transfer, to_arm_transfer, 16);
    learn(fresh_written, to_shut, 4);

    bool demoted = false;
    std::vector<u32> forgotten;
    const auto look = [&](VolatilePage& entry, const u8* bytes) {
        if (vblank < entry.next_look) {
            return;
        }
        entry.next_look = vblank + Thresholds::LOOK_EVERY;
        u8& bits = state[entry.page];
        const u32 read_turn = snapshot_last_read[entry.page].load(std::memory_order_relaxed);
        if (read_turn != entry.read_turn) {
            entry.read_turn = read_turn;
            entry.read_vblank = vblank;
        } else if ((bits & 2) == 0 && vblank - entry.read_vblank > Thresholds::FORGET_AFTER) {
            bits &= static_cast<u8>(~(1 | 16 | 32));
            forgotten.push_back(entry.page);
            demoted = true;
            return;
        }
        const u64 checksum = Common::ComputeHash64(bytes, CITRA_PAGE_SIZE);
        if (checksum != entry.checksum) {
            entry.checksum = checksum;
            entry.same = 0;
        } else if (++entry.same >= entry.looks_needed && (bits & 2) == 0) {
            bits &= static_cast<u8>(~32);
            if ((bits & 1) != 0) {
                to_arm.push_back(entry.page);
            }
            if ((bits & 16) != 0) {
                to_arm_transfer.push_back(entry.page);
            }
            armed_again_at[entry.page] = vblank;
            armed_again_count++;
            demoted = true;
        }
    };
    for (VolatilePage& entry : volatile_pages) {
        u8& bits = state[entry.page];
        if ((bits & 2) != 0) {
            if (entry.disarm_after == ~u64{0}) {
                entry.disarm_after = queued_before;
            }
            if (done >= entry.disarm_after) {
                host.mark_region(host.ctx, CellPageAddress(entry.page), CITRA_PAGE_SIZE, false, 2);
                bits &= static_cast<u8>(~2);
            }
        }
        if (!((for_list && (bits & 1) != 0) || (for_transfer && (bits & 16) != 0))) {
            continue;
        }
        if (narrow && !entry.wanted && vblank >= entry.always_until) {
            const auto kind = static_cast<GpuReference>(reference_kind[entry.page]);
            if (kind == GpuReference::VertexData || kind == GpuReference::IndexData) {
                narrowed_out++;
                policy.NoteSavedCopies(1);
                if (volatile_flag[entry.page].load(std::memory_order_relaxed) == 2) {
                    volatile_flag[entry.page].store(1, std::memory_order_relaxed);
                }
                look(entry, host.get_physical_ptr(host.ctx, CellPageAddress(entry.page)));
                continue;
            }
        }
        snapshot_wanted.push_back(&entry);
    }
    if (!snapshot_wanted.empty()) {
        const std::size_t count = snapshot_wanted.size();
        if (snapshot_bytes_out.size() < count * CITRA_PAGE_SIZE) {
            snapshot_bytes_out.resize(count * CITRA_PAGE_SIZE);
        }
        snapshot_pages_out.reserve(count);
        u8* copy = snapshot_bytes_out.data();
        for (VolatilePage* const entry : snapshot_wanted) {
            std::memcpy(copy, host.get_physical_ptr(host.ctx, CellPageAddress(entry->page)),
                        CITRA_PAGE_SIZE);
            snapshot_pages_out.push_back(entry->page);
            look(*entry, copy);
            copy += CITRA_PAGE_SIZE;
        }
        snapshot_bytes_copied += count * CITRA_PAGE_SIZE;
        snapshot_wanted.clear();
    }
    if (demoted) {
        std::erase_if(volatile_pages, [&](const VolatilePage& entry) {
            if ((state[entry.page] & 32) != 0) {
                return false;
            }
            volatile_flag[entry.page].store(0, std::memory_order_relaxed);
            volatile_count.fetch_sub(1, std::memory_order_relaxed);
            return true;
        });
    }
    if (!forgotten.empty()) {
        for (const u32 page : forgotten) {
            snapshot_last_read[page].store(0, std::memory_order_relaxed);
        }
        forgotten_count += static_cast<u32>(forgotten.size());
        std::scoped_lock lock{reference_mutex};
        forgotten_pages.insert(forgotten_pages.end(), forgotten.begin(), forgotten.end());
        has_forgotten.store(true, std::memory_order_relaxed);
    }

    std::vector<u32> pages;
    const auto arm = [&](std::vector<u32>& waiting, u8 now, int mark) {
        if (waiting.empty()) {
            return;
        }
        pages.clear();
        for (const u32 page : waiting) {
            if ((state[page] & now) == 0 && (mark != 2 || (state[page] & 32) == 0)) {
                state[page] |= now;
                pages.push_back(page);
#ifdef AZAHAR_CHECKED
                if (mark == 2) {
                    CheckedArmPage(host, page);
                } else if (mark == 3) {
                    checked_armed_valid[page] = 0;
                }
#endif
            }
        }
        waiting.clear();
        std::sort(pages.begin(), pages.end());
        std::size_t run_start = 0;
        for (std::size_t i = 1; i <= pages.size(); i++) {
            if (i == pages.size() || pages[i] != pages[i - 1] + 1 ||
                pages[i] == (FCRAM_N3DS_SIZE >> CITRA_PAGE_BITS)) {
                host.mark_region(host.ctx, CellPageAddress(pages[run_start]),
                                 static_cast<u32>((i - run_start) << CITRA_PAGE_BITS), true, mark);
                run_start = i;
            }
        }
    };
    if (for_list) {
        arm(to_arm, 2, 2);
    }
    if (for_transfer) {
        arm(to_arm_transfer, 2, 2);
    }
    arm(to_shut, 8, 3);
#ifdef AZAHAR_CHECKED
    CheckedSweepArmed(host);
#endif
}

void GpuGuard::Disarm(const PageHost& host, u64 vblank, PAddr addr, u32 size, bool written) {
    if (size == 0 || !track_references.load(std::memory_order_relaxed)) {
        return;
    }
    const u64 last = u64{addr} + size - 1;
    for (u64 at = addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
        const auto page = CellPage(static_cast<PAddr>(at));
        if (!page || (reference_state[*page] & (2 | 8)) == 0) {
            continue;
        }
        u8& bits = reference_state[*page];
        if (written && (bits & 2) != 0) {
#ifdef AZAHAR_CHECKED
            CheckedVerifyPage(host, *page, "before an announced write");
            checked_armed_valid[*page] = 0;
#endif
            host.mark_region(host.ctx, static_cast<PAddr>(at), CITRA_PAGE_SIZE, false, 2);
            bits &= static_cast<u8>(~2);
            AddVolatile(*page, vblank);
            if ((bits & 32) == 0) {
                if ((bits & 1) != 0) {
                    to_arm.push_back(static_cast<u32>(*page));
                }
                if ((bits & 16) != 0) {
                    to_arm_transfer.push_back(static_cast<u32>(*page));
                }
            }
        }
#ifdef AZAHAR_CHECKED
        if (!written && (bits & 2) != 0) {
            checked_armed_valid[*page] = 0;
        }
#endif
        if ((bits & 8) != 0) {
            host.mark_region(host.ctx, static_cast<PAddr>(at), CITRA_PAGE_SIZE, false, 3);
            bits &= static_cast<u8>(~8);
            if (written && GuardPolicy::ShouldGiveBackWritten(vblank - gpu_wrote[*page])) {
                bits &= static_cast<u8>(~4);
                gpu_written_figures.given_back++;
            } else {
                to_shut.push_back(static_cast<u32>(*page));
            }
        }
    }
}

void GpuGuard::DisarmAll(const PageHost& host) {
    for (std::size_t page = 0; page < reference_state.size(); page++) {
        u8& bits = reference_state[page];
        if ((bits & (2 | 8)) == 0) {
            continue;
        }
        const PAddr addr = CellPageAddress(page);
        if ((bits & 2) != 0) {
            host.mark_region(host.ctx, addr, CITRA_PAGE_SIZE, false, 2);
            bits &= static_cast<u8>(~2);
            if ((bits & 32) == 0) {
                if ((bits & 1) != 0) {
                    to_arm.push_back(static_cast<u32>(page));
                }
                if ((bits & 16) != 0) {
                    to_arm_transfer.push_back(static_cast<u32>(page));
                }
            }
        }
        if ((bits & 8) != 0) {
            host.mark_region(host.ctx, addr, CITRA_PAGE_SIZE, false, 3);
            bits &= static_cast<u8>(~8);
            to_shut.push_back(static_cast<u32>(page));
        }
    }
    for (VolatilePage& entry : volatile_pages) {
        entry.disarm_after = ~u64{0};
    }
#ifdef AZAHAR_CHECKED
    std::fill(checked_armed_valid.begin(), checked_armed_valid.end(), 0);
    checked_armed_list.clear();
    checked_armed_cursor = 0;
#endif
}

void GpuGuard::WantVolatile(PAddr addr, u32 size, u64 vblank) {
    if (size == 0) {
        return;
    }
    const u64 last = u64{addr} + size - 1;
    for (u64 at = addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
        const auto page = CellPage(static_cast<PAddr>(at));
        if (page && (reference_state[*page] & 2) != 0) {
#ifdef AZAHAR_CHECKED
            checked_armed_valid[*page] = 0;
#endif
            AddVolatile(*page, vblank);
        }
    }
}

bool GpuGuard::BeginWantedCopies(u64 vblank) {
    CHECKED_ROLE(Emulation, "MemorySystem::BeginWantedCopies");
    bool any = false;
    for (VolatilePage& entry : volatile_pages) {
        entry.wanted = false;
        const auto kind = static_cast<GpuReference>(reference_kind[entry.page]);
        any |= kind == GpuReference::VertexData || kind == GpuReference::IndexData;
    }
    return any && policy.IsDrawFollowingActive(vblank);
}

void GpuGuard::NoteDrawsFollowed(u32 draws, u64 vblank) {
    policy.NoteDrawsFollowed(draws, vblank);
}

void GpuGuard::NoteWriteToGpuWritten(PAddr paddr, u32 size, u64 vblank, bool touches_covered) {
    (void)size;
    const auto page = CellPage(paddr);
    if (!page) {
        return;
    }
    const u64 age = vblank - gpu_wrote[*page];
    gpu_written_figures.waited[age <= 2 ? 0 : age <= Thresholds::WRITTEN_FOR ? 1 : 2]++;
    if (!touches_covered) {
        gpu_written_figures.beside_surfaces++;
    }
    if (gpu_written_pages.size() < 4096) {
        gpu_written_pages[static_cast<u32>(*page)]++;
    }
}

MemorySystem::VolatileAges GpuGuard::VolatileAgesNow() {
    MemorySystem::VolatileAges ages{};
    ages.forgotten = std::exchange(forgotten_count, 0);
    ages.armed_again = std::exchange(armed_again_count, 0);
    ages.written_again = std::exchange(written_again_count, 0);
    if (!snapshot_last_read || volatile_pages.empty()) {
        return ages;
    }
    const u32 turn = snapshot_turn.load(std::memory_order_relaxed);
    u32 before = ~u32{0};
    for (const VolatilePage& entry : volatile_pages) {
        const u32 last = snapshot_last_read[entry.page].load(std::memory_order_relaxed);
        const u32 ago = turn - last;
        ages.read[last == 0 ? 3 : ago <= 256 ? 0 : ago <= 2048 ? 1 : 2]++;
        const std::size_t kind = std::min<std::size_t>(reference_kind[entry.page], 4);
        ages.kinds[kind]++;
        ages.kinds_read[kind] += last != 0 && ago <= 256 ? 1 : 0;
        if (before == ~u32{0} || entry.page != before + 1) {
            ages.runs++;
        }
        before = entry.page;
    }
    ages.first = CellPageAddress(volatile_pages.front().page);
    ages.last = CellPageAddress(volatile_pages.back().page);
    return ages;
}

MemorySystem::GpuWrittenFigures GpuGuard::TakeGpuWrittenFigures(u64 vblank) {
    MemorySystem::GpuWrittenFigures figures = std::exchange(gpu_written_figures, {});
    std::vector<std::pair<u32, u32>> pages(gpu_written_pages.begin(), gpu_written_pages.end());
    gpu_written_pages.clear();
    std::sort(pages.begin(), pages.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    for (std::size_t i = 0; i < std::min<std::size_t>(pages.size(), 6); i++) {
        figures.most.push_back(
            {CellPageAddress(pages[i].first), pages[i].second, vblank - gpu_wrote[pages[i].first]});
    }
    return figures;
}

} // namespace Memory
