// Copyright 2014-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <csignal>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <boost/serialization/array.hpp>
#include <boost/serialization/binary_object.hpp>
#include "audio_core/dsp_interface.h"
#include "common/archives.h"
#include "common/assert.h"
#include "common/atomic_ops.h"
#include "common/checked.h"
#include "common/common_types.h"
#include "common/hash.h"
#include "common/hitch_tracker.h"
#include "common/logging/log.h"
#include "common/memory_view.h"
#include "common/optional_helper.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/swap.h"
#include "common/trace_markers.h"
#include "core/arm/arm_interface.h"
#include "core/arm/exception_handler.h"
#include "core/arm/nce/nce_support.h"
#include "core/core.h"
#ifdef ENABLE_GDBSTUB
#include "core/gdbstub/gdbstub.h"
#endif
#include "core/global.h"
#include "core/hle/kernel/process.h"
#include "core/hle/service/plgldr/plgldr.h"
#include "core/memory.h"
#include "core/memory/cell_marks.h"
#include "core/memory/gpu_guard.h"
#include "core/memory/gpu_wait_reason.h"
#include "core/memory/late_writes.h"
#include "core/heuristics/run_ahead_policy.h"
#include "core/memory/page_address.h"
#include "core/memory/write_counts.h"
#include "core/run_ahead_archive.h"
#include "core/run_ahead_checkpoint_context.h"
#include "core/run_ahead_ram.h"
#include "video_core/gpu.h"
#include "video_core/renderer_base.h"

SERIALIZE_EXPORT_IMPL(Memory::MemorySystem::BackingMemImpl<Memory::Region::FCRAM>)
SERIALIZE_EXPORT_IMPL(Memory::MemorySystem::BackingMemImpl<Memory::Region::VRAM>)
SERIALIZE_EXPORT_IMPL(Memory::MemorySystem::BackingMemImpl<Memory::Region::DSP>)
SERIALIZE_EXPORT_IMPL(Memory::MemorySystem::BackingMemImpl<Memory::Region::N3DS>)

#ifndef SIGTRAP
constexpr u32 SIGTRAP = 5;
#endif

#ifndef SIGSEGV
constexpr u32 SIGSEGV = 11;
#endif

namespace Memory {

namespace {

/// The emulated system's memory when host MMU access is in use: one shared piece that page
/// tables show in their views. Set for as long as the MemorySystem that owns it lives.
Common::SharedBacking* host_backing = nullptr;

/// Where the four memories of the emulated system are in it
constexpr std::size_t BACKING_FCRAM = 0;
constexpr std::size_t BACKING_VRAM = BACKING_FCRAM + FCRAM_N3DS_SIZE;
constexpr std::size_t BACKING_N3DS = BACKING_VRAM + VRAM_SIZE;
constexpr std::size_t BACKING_DSP = BACKING_N3DS + N3DS_EXTRA_RAM_SIZE;
/// Behind them, a copy of the kernel's configuration page and shared page for native code
/// execution (which reads emulated memory only from the backing), see GetKernelPagesCopy
constexpr std::size_t BACKING_KERNEL_PAGES = BACKING_DSP + DSP_RAM_SIZE;
/// And for the same: which writes to and reads of pages the rasterizer keeps have to be handed
/// to the emulator, two words a page of main and video memory, see MemorySystem::GetWriteGuard
constexpr std::size_t BACKING_WRITE_GUARD =
    BACKING_KERNEL_PAGES + CONFIG_MEMORY_SIZE + SHARED_PAGE_SIZE;
constexpr std::size_t WRITE_GUARD_PAGES = (FCRAM_N3DS_SIZE + VRAM_SIZE) >> CITRA_PAGE_BITS;
/// And behind that table, for the same and for the emulator's own rules: the cells that a
/// surface covers or the emulated GPU writes only in part, by the byte, five words each, see
/// MemorySystem::Impl::EdgeSlot
constexpr std::size_t EDGE_SLOTS = Memory::CellMarks::EDGE_SLOTS;
constexpr std::size_t EDGE_PROBES = Memory::CellMarks::EDGE_PROBES;
constexpr std::size_t BACKING_EDGES =
    BACKING_WRITE_GUARD +
    ((WRITE_GUARD_PAGES * 2 * sizeof(u64) + CITRA_PAGE_SIZE - 1) &
     ~std::size_t{CITRA_PAGE_MASK});
constexpr std::size_t BACKING_SIZE =
    BACKING_EDGES +
    ((EDGE_SLOTS * 5 * sizeof(u64) + CITRA_PAGE_SIZE - 1) & ~std::size_t{CITRA_PAGE_MASK});

/// A view takes in all 32 bits of an emulated address, and starts at a multiple of that: the
/// lower half of a host address in it is the emulated one. What is reserved before it and behind
/// it is never filled: code that moves host addresses instead of emulated ones (an index of a
/// word of up to 31 bits and a sign, added to an address) faults where it has left the address
/// space, instead of reaching whatever the host has there. Where the host has no room for that
/// much, a little of it keeps accesses right that start in the last bytes of the address space.
constexpr std::size_t HOST_VIEW_SIZE = std::size_t{1} << 32;
constexpr std::size_t HOST_VIEW_GUARD = std::size_t{1} << 33;
constexpr std::size_t HOST_VIEW_SMALL_GUARD = 16 * 1024 * 1024;

/// Whether the recompiled code is to reach the emulated memory through views of it: the
/// host's own address translation in place of a lookup for every access (measured on an
/// Adreno 650 device: 8.5% to 11% fewer cycles of the emulation thread). The way it is done
/// where it has run, Android on arm64; elsewhere not until it has been tried there.
bool WantsHostMmu() {
#if defined(__ANDROID__) && defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

/// Whether the host GPU is to be offered the emulated memory as memory of its own, as on the
/// console, where processor and GPU have one memory. Like the views, the way it is done where
/// it has run.
bool WantsSharedGpuMemory() {
#if defined(__ANDROID__) && defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

/// The emulated memory in one piece is what two things build on: views of it for the
/// recompiled code, and the host GPU taking it as memory of its own
std::unique_ptr<Common::SharedBacking> MakeHostBacking() {
    const bool for_gpu = WantsSharedGpuMemory();
    if (!WantsHostMmu() && !for_gpu) {
        return nullptr;
    }
    // Native code execution maps it in its runner, by a descriptor
    const bool with_descriptor = WantsHostMmu() && Core::NCE::NativeExecutionWanted();
    auto backing = std::make_unique<Common::SharedBacking>(BACKING_SIZE, with_descriptor);
    if (!backing->IsValid()) {
        LOG_WARNING(HW_Memory, "The emulated memory was asked for in one shared piece, but "
                               "this host has no shared memory in pages of 4 KiB for it");
        return nullptr;
    }
    LOG_INFO(HW_Memory, "The emulated memory is one piece of shared memory{}{}",
             WantsHostMmu() ? ", shown again in a view of each address space" : "",
             for_gpu ? ", offered to the host GPU as it is" : "");
    return backing;
}

/// One of the emulated system's memories: a part of the shared backing if there is one, or
/// memory of its own
class RamBlock {
public:
    RamBlock(const Common::SharedBacking* backing, std::size_t offset, std::size_t size) {
        if (backing) {
            pointer = backing->Data() + offset;
        } else {
            own = std::make_unique<u8[]>(size);
            pointer = own.get();
        }
    }

    [[nodiscard]] u8* get() const {
        return pointer;
    }

private:
    std::unique_ptr<u8[]> own;
    u8* pointer = nullptr;
};

} // Anonymous namespace

PageTable::PageTable() {
    // Nothing is mapped until something is
    pointers.raw.fill(nullptr);
    attributes.fill(PageType::Unmapped);
}

PageTable::~PageTable() = default;

PageTable::Pointers::Pointers() {
    if (host_backing) {
        for (const std::size_t guard : {HOST_VIEW_GUARD, HOST_VIEW_SMALL_GUARD}) {
            auto view = std::make_unique<Common::AddressSpaceView>(*host_backing, HOST_VIEW_SIZE,
                                                                   guard, HOST_VIEW_SIZE);
            if (view->IsValid()) {
                host_view = std::move(view);
                host_view_guard = guard;
                host_view_backing = host_backing;
                break;
            }
        }
        if (!host_view) {
            LOG_ERROR(HW_Memory, "No room for a view of an address space: its code will look "
                                 "every address up");
        }
    }
}

PageTable::Pointers::~Pointers() = default;

u8* PageTable::Pointers::HostView() const {
    return host_view ? host_view->Base() : nullptr;
}

std::size_t PageTable::Pointers::HostViewGuard() const {
    return host_view ? host_view_guard : 0;
}

const u8* PageTable::Pointers::HostViewAccess() const {
    return host_view ? host_view->Access() : nullptr;
}

void PageTable::Pointers::BeginChanges() {
    changes_depth++;
}

void PageTable::Pointers::EndChanges() {
    if (changes_depth == 0 || --changes_depth != 0 || changed.empty()) {
        return;
    }
    // Runs of pages next to each other go to the host in one piece
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    std::size_t run_start = 0;
    for (std::size_t i = 1; i <= changed.size(); i++) {
        if (i == changed.size() || changed[i] != changed[i - 1] + 1) {
            ApplyToView(changed[run_start], i - run_start);
            run_start = i;
        }
    }
    changed.clear();
}

void PageTable::Pointers::NoteChange(std::size_t idx) {
    if (changes_depth != 0) {
        changed.push_back(static_cast<u32>(idx));
    } else {
        ApplyToView(idx, 1);
    }
}

void PageTable::Pointers::SetReadOnly(std::size_t idx, u8* memory) {
    if (!host_view) {
        return;
    }
    const auto it = read_only.find(static_cast<u32>(idx));
    if (memory == nullptr) {
        if (it == read_only.end()) {
            return;
        }
        read_only.erase(it);
    } else {
        if (it != read_only.end() && it->second == memory) {
            return;
        }
        read_only[static_cast<u32>(idx)] = memory;
    }
    NoteChange(idx);
}

void PageTable::Pointers::ApplyToView(std::size_t first, std::size_t count, bool skip_unmap) {
    if (!host_view) {
        return;
    }
    WalkRuns(
        first, count,
        [this](std::size_t offset, std::size_t backing_offset, std::size_t length, bool writable) {
            if (writable && host_view_backing != nullptr) {
                if (auto* const ra = Core::RunAheadRamDelta::ActiveFaultInstance(); ra != nullptr)
                    [[unlikely]] {
                    if (ra->IsTracking()) {
                        // Remapping a page writable (e.g. after RasterizerCache un-marks a surface)
                        // replaces our PROT_READ guard on AddressSpaceView; snapshot its pre-write
                        // bytes now so subsequent fastmem stores never bypass the undo log.
                        ra->RecordWritePtr(host_view_backing->Data() + backing_offset, length);
                    }
                    // Ensure newly writable ranges are tracked in mapped_runs and re-armed on the
                    // next speculative frame even if they were unmapped/cached when first armed.
                    ra->NoteViewMappedWritable(host_view->Base(), offset, length);
                }
            }
            host_view->Map(offset, backing_offset, length, writable);
            if (mirror) [[unlikely]] {
                mirror->Map(offset, backing_offset, length, writable);
            }
        },
        [this, skip_unmap](std::size_t offset, std::size_t length) {
            if (skip_unmap) {
                return;
            }
            host_view->Unmap(offset, length);
            if (mirror) [[unlikely]] {
                mirror->Unmap(offset, length);
            }
        });
}

void PageTable::Pointers::SetMirror(PageViewMirror* mirror_) {
    mirror = mirror_;
    if (!mirror || !host_view) {
        return;
    }
    mirror->Reset();
    WalkRuns(
        0, PAGE_TABLE_NUM_ENTRIES,
        [this](std::size_t offset, std::size_t backing_offset, std::size_t length, bool writable) {
            mirror->Map(offset, backing_offset, length, writable);
        },
        [](std::size_t, std::size_t) {});
}

template <typename MapFn, typename UnmapFn>
void PageTable::Pointers::WalkRuns(std::size_t first, std::size_t count, MapFn&& map,
                                   UnmapFn&& unmap) const {
    // Only memory of the backing this view was made for can show in it. Everything else (a
    // page without a pointer: not mapped, cached by the renderer, watched; or memory that is
    // not the emulated system's own) is left empty, so that an access faults and the
    // recompiled code goes the long way.
    const Common::SharedBacking* const backing =
        host_backing == host_view_backing ? host_view_backing : nullptr;
    // A page with a pointer shows its memory, writable; one without, given to SetReadOnly,
    // shows it readable only
    struct Shown {
        std::size_t offset;
        bool writable;
    };
    const auto shown = [&](std::size_t idx) -> std::optional<Shown> {
        const u8* pointer = raw[idx];
        bool writable = true;
        if (!pointer) {
            if (read_only.empty()) {
                return std::nullopt;
            }
            const auto it = read_only.find(static_cast<u32>(idx));
            if (it == read_only.end()) {
                return std::nullopt;
            }
            pointer = it->second;
            writable = false;
        }
        if (!backing || !backing->Contains(pointer)) {
            return std::nullopt;
        }
        const std::size_t offset = static_cast<std::size_t>(pointer - backing->Data());
        if (offset % CITRA_PAGE_SIZE != 0) {
            return std::nullopt;
        }
        return Shown{offset, writable};
    };
    const std::size_t end = first + count;
    std::size_t idx = first;
    while (idx < end) {
        const auto start = shown(idx);
        std::size_t pages = 1;
        if (start) {
            while (idx + pages < end) {
                const auto next = shown(idx + pages);
                if (!next || next->writable != start->writable ||
                    next->offset != start->offset + pages * CITRA_PAGE_SIZE) {
                    break;
                }
                pages++;
            }
            map(idx * CITRA_PAGE_SIZE, start->offset, pages * CITRA_PAGE_SIZE, start->writable);
        } else {
            while (idx + pages < end && !shown(idx + pages)) {
                pages++;
            }
            unmap(idx * CITRA_PAGE_SIZE, pages * CITRA_PAGE_SIZE);
        }
        idx += pages;
    }
}

void PageTable::Clear() {
    pointers.raw.fill(nullptr);
    pointers.refs.fill(MemoryRef());
    attributes.fill(PageType::Unmapped);
    pointers.changed.clear();
    pointers.read_only.clear();
    pointers.ApplyToView(0, PAGE_TABLE_NUM_ENTRIES);
}

class RasterizerCacheMarker {
public:
    void Mark(VAddr addr, bool cached) {
        bool* p = At(addr);
        if (p)
            *p = cached;
    }

    bool IsCached(VAddr addr) {
        bool* p = At(addr);
        if (p)
            return *p;
        return false;
    }

private:
    bool* At(VAddr addr) {
        if (addr >= VRAM_VADDR && addr < VRAM_VADDR_END) {
            return &vram[(addr - VRAM_VADDR) / CITRA_PAGE_SIZE];
        }
        if (addr >= LINEAR_HEAP_VADDR && addr < LINEAR_HEAP_VADDR_END) {
            return &linear_heap[(addr - LINEAR_HEAP_VADDR) / CITRA_PAGE_SIZE];
        }
        if (addr >= NEW_LINEAR_HEAP_VADDR && addr < NEW_LINEAR_HEAP_VADDR_END) {
            return &new_linear_heap[(addr - NEW_LINEAR_HEAP_VADDR) / CITRA_PAGE_SIZE];
        }
        if (addr >= PLUGIN_3GX_FB_VADDR && addr < PLUGIN_3GX_FB_VADDR_END) {
            return &plugin_fb[(addr - PLUGIN_3GX_FB_VADDR) / CITRA_PAGE_SIZE];
        }
        return nullptr;
    }

    std::array<bool, VRAM_SIZE / CITRA_PAGE_SIZE> vram{};
    std::array<bool, LINEAR_HEAP_SIZE / CITRA_PAGE_SIZE> linear_heap{};
    std::array<bool, NEW_LINEAR_HEAP_SIZE / CITRA_PAGE_SIZE> new_linear_heap{};
    std::array<bool, PLUGIN_3GX_FB_SIZE / CITRA_PAGE_SIZE> plugin_fb{};

    static_assert(sizeof(bool) == 1);
    friend class boost::serialization::access;
    template <typename Archive>
    void serialize(Archive& ar, const unsigned int file_version) {
        ar & vram;
        ar & linear_heap;
        ar & new_linear_heap;
        ar & plugin_fb;
    }
};

class MemorySystem::Impl {
public:
    /// With host MMU access in use, the shared memory the four below are parts of
    std::unique_ptr<Common::SharedBacking> backing = MakeHostBacking();
    // Visual Studio would try to allocate these on compile time
    // if they are std::array which would exceed the memory limit.
    RamBlock fcram{backing.get(), BACKING_FCRAM, Memory::FCRAM_N3DS_SIZE};
    RamBlock vram{backing.get(), BACKING_VRAM, Memory::VRAM_SIZE};
    RamBlock n3ds_extra_ram{backing.get(), BACKING_N3DS, Memory::N3DS_EXTRA_RAM_SIZE};
    RamBlock dsp_ram{backing.get(), BACKING_DSP, Memory::DSP_RAM_SIZE};

    Core::System& system;
    std::shared_ptr<PageTable> current_page_table = nullptr;
    /// MemorySystem::SetDebugWatch: the stretch, and the last write into it
    VAddr debug_watch_start = 0;
    VAddr debug_watch_end = 0;
    bool debug_watch_hit = false;
    VAddr debug_watch_address = 0;
    u32 debug_watch_value = 0;

    void NoteWatchedWrite(VAddr vaddr, u32 value) {
        if (vaddr < debug_watch_start || vaddr >= debug_watch_end) {
            return;
        }
        debug_watch_hit = true;
        debug_watch_address = vaddr;
        debug_watch_value = value;
        system.GetRunningCore().PrepareReschedule();
    }
    RasterizerCacheMarker cache_marker;
    /// The pages that are watched for writes, see MemorySystem::RasterizerMarkRegionWatched.
    /// Not kept in a save state: the rasterizer starts over when one is made or loaded.
    RasterizerCacheMarker watch_marker;
    /// The cached pages that may be read without announcing it, see
    /// MemorySystem::RasterizerMarkRegionReadable. Not kept in a save state either.
    RasterizerCacheMarker readable_marker;
    /// The pages armed for a decoder that works behind the game's back, see
    /// MemorySystem::ArmGpuReferences. To the page tables an armed page is a watched one.
    RasterizerCacheMarker armed_marker;
    /// The pages shut for it: what the emulated GPU writes. Neither read nor written directly.
    RasterizerCacheMarker shut_marker;
    /// The marks of pages are changed by one thread at a time: the decoder's cache, and the
    /// emulation thread arming pages and mapping memory
    std::mutex mark_mutex;

    /// What a surface covers and what the emulated GPU writes begins and ends anywhere, and a
    /// cell is 64 bytes: the first and the last cell of an image hold the game's own data as
    /// often as not. Fire Emblem Awakening reads the word 16 bytes in front of its top screen's
    /// framebuffer, the heap's note of the block, 450 times a VBlank: each read went to the
    /// rasterizer to be told there was nothing to fetch, and those that came while commands
    /// were queued that write the framebuffer waited for them first, 2 ms a VBlank.
    ///
    /// So for a cell that is covered or written only in part: which of its bytes are covered
    /// and which written, a bit each, and for native code execution's runner the bytes a store
    /// and a load has to be handed over for (RefreshWriteGuard). A cell without a slot is
    /// whole: covered or written altogether where its bit in surface_cells or written_cells is
    /// set. A slot is found by the cell's number (64 times its page, plus the cell) plus one,
    /// from EdgeHash on, within EDGE_PROBES slots, the search ending at a slot that was never
    /// used; ~0 is a slot given up, which is taken again. Where there is no room for a cell it
    /// stays whole. In the shared memory, behind the runner's table, where there is one.
    /// Cell and sub-64-byte edge coverage table (plan D1 / Phase 2 C-1).
    using EdgeSlot = Memory::CellMarks::EdgeSlot;
    CellMarks cell_marks;

    static constexpr bool WholeCells() {
        return false;
    }
    static u64 ByteMask(u32 first, u32 last) {
        return Memory::ByteMask(first, last);
    }

    /// For native code execution, whose runner makes the accesses that are nobody's business
    /// itself (WriteNeedsAnnouncing and ReadTouchesSurface say which those are; here is the
    /// same for a reader that has only this table). Two words for each page, as surface_cells:
    /// the cells of 64 bytes a write to which has to come to the emulator, and those a read of
    /// which has to. A page that is watched: every cell, for both. A page that is shut
    /// (commands still to be decoded write it) and not armed: for both, what a surface covers
    /// and what the GPU is known to write of it (BesideGpuWritten); shut and armed: every
    /// cell. Otherwise, for a write: what a surface covers, or every cell of an armed page;
    /// for a read: every cell, until the rasterizer has looked at the page and found a surface
    /// on it holding something newer (holds_newer_pages), and then what a surface covers. In
    /// the shared memory, behind the emulated system's own; all cells until something is
    /// known of a page. And whatever else holds, no read of a cell that lies wholly within a
    /// stretch the rasterizer gives the game late (late_ranges, which change under the mutex
    /// for that) has to come: it is of memory as it is. Whoever changes a page's marks or cells
    /// says so afterwards (RefreshWriteGuard), under the mutex: the last to do so has seen
    /// every change.
    u64* write_guard = nullptr;
    std::mutex write_guard_mutex;

    void RefreshWriteGuard(std::size_t cell_page) {
        if (!write_guard || cell_page >= WRITE_GUARD_PAGES) {
            return;
        }
        const std::size_t fcram_pages = FCRAM_N3DS_SIZE >> CITRA_PAGE_BITS;
        std::scoped_lock lock{write_guard_mutex};
        // (the markers know which addresses they have: one outside them is not marked)
        bool watched = false;
        bool shut = false;
        bool armed = false;
        const auto look = [&](VAddr vaddr) {
            watched = watched || watch_marker.IsCached(vaddr);
            shut = shut || shut_marker.IsCached(vaddr);
            armed = armed || armed_marker.IsCached(vaddr);
        };
        if (cell_page < fcram_pages) {
            const u32 offset = static_cast<u32>(cell_page << CITRA_PAGE_BITS);
            look(LINEAR_HEAP_VADDR + offset);
            look(NEW_LINEAR_HEAP_VADDR + offset);
            // a plugin's framebuffer shows main memory at a third address
            watched = watched || plugin_fb_address != 0;
        } else {
            look(VRAM_VADDR + static_cast<u32>((cell_page - fcram_pages) << CITRA_PAGE_BITS));
        }
        const u64 cells = cell_marks.SurfaceCellWord(cell_page);
        const bool shut_by_cells = !armed;
        const bool write_by_cells = !armed;
        const bool read_by_cells =
            cell_page < holds_newer_pages.size() && holds_newer_pages[cell_page] != 0;
        u64 for_write = ~u64{0};
        u64 for_read = ~u64{0};
        if (watched) {
            // (every cell)
        } else if (shut) {
            if (shut_by_cells) {
                for_write = for_read = cells | cell_marks.WrittenCellWord(cell_page);
            }
        } else {
            if (write_by_cells) {
                for_write = cells;
            }
            if (read_by_cells) {
                for_read = cells;
            }
        }
        const PAddr page_start = Memory::CellPageAddress(cell_page);
        // What the game is given late (IsExemptRead): the cells that lie wholly within it
        if (for_read != 0 && !late_writes.Ranges().empty()) {
            for (const LateWrites::Range& range : late_writes.Ranges()) {
                if (late_writes.VBlank() - range.last_vblank >
                        LateWrites::Thresholds::RANGE_VBLANKS ||
                    u64{range.addr} + range.size <= page_start ||
                    range.addr >= u64{page_start} + CITRA_PAGE_SIZE) {
                    continue;
                }
                const u64 from = (std::max<u64>(range.addr, page_start) - page_start + 63) / 64;
                const u64 to =
                    (std::min<u64>(u64{range.addr} + range.size, u64{page_start} + CITRA_PAGE_SIZE) -
                     page_start) /
                    64;
                if (to > from) {
                    for_read &= ~((~u64{0} >> (64 - (to - from))) << from);
                }
            }
        }
        // The cells covered or written only in part: the same rules for the bytes of each
        // (EdgeSlot), and the cell's bit by whether any byte is left. The bytes before the
        // bits: the runner looks at a cell's bytes only where its bit is set.
        const bool whole_cells = WholeCells();
        for (u64 partial = cell_marks.EdgeCellWord(cell_page); partial != 0;
             partial &= partial - 1) {
            const u32 cell = static_cast<u32>(std::countr_zero(partial));
            EdgeSlot* const slot = cell_marks.FindEdge(static_cast<u32>(cell_page * 64 + cell));
            if (!slot) {
                continue;
            }
            u64 write_bytes = ~u64{0};
            u64 read_bytes = ~u64{0};
            if (!whole_cells) {
                const u64 covered = slot->covered.load(std::memory_order_relaxed);
                const u64 written = slot->written.load(std::memory_order_relaxed);
                if (watched) {
                    // (every byte)
                } else if (shut) {
                    if (shut_by_cells) {
                        write_bytes = read_bytes = covered | written;
                    }
                } else {
                    if (write_by_cells) {
                        write_bytes = covered;
                    }
                    if (read_by_cells) {
                        read_bytes = covered;
                    }
                }
                const u64 cell_start = u64{page_start} + cell * 64;
                for (const LateWrites::Range& range : late_writes.Ranges()) {
                    if (late_writes.VBlank() - range.last_vblank >
                            LateWrites::Thresholds::RANGE_VBLANKS ||
                        u64{range.addr} + range.size <= cell_start ||
                        range.addr >= cell_start + 64) {
                        continue;
                    }
                    const u64 from = std::max<u64>(range.addr, cell_start) - cell_start;
                    const u64 to =
                        std::min<u64>(u64{range.addr} + range.size, cell_start + 64) - cell_start;
                    read_bytes &= ~ByteMask(static_cast<u32>(from), static_cast<u32>(to - 1));
                }
                const u64 bit = u64{1} << cell;
                for_write = write_bytes != 0 ? for_write | bit : for_write & ~bit;
                for_read = read_bytes != 0 ? for_read | bit : for_read & ~bit;
            }
            slot->for_write.store(write_bytes, std::memory_order_relaxed);
            slot->for_read.store(read_bytes, std::memory_order_relaxed);
        }
        write_guard[2 * cell_page] = for_write;
        write_guard[2 * cell_page + 1] = for_read;
    }

    /// RefreshWriteGuard for every page a stretch lies on
    void RefreshWriteGuardOver(PAddr addr, u32 size) {
        if (!write_guard || size == 0) {
            return;
        }
        const u64 last = u64{addr} + size - 1;
        for (u64 at = addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
            if (const auto page = CellPage(static_cast<PAddr>(at))) {
                RefreshWriteGuard(*page);
            }
        }
    }

    /// For a profiling build's count of the accesses that came to the emulator: what the page
    /// at `vaddr` is by its marks, a bit each: 1 cached, 2 readable, 4 watched, 8 armed, 16
    /// shut, 32 found to hold something newer, 64 the address's cell is one a surface covers,
    /// 128 one the GPU is known to write, 256 the table for the runner has it for writes, 512
    /// for reads, 1024 the address's byte is one a surface covers, 2048 one the GPU is known to
    /// write
    u32 DescribePage(VAddr vaddr, PAddr paddr) {
        u32 bits = (cache_marker.IsCached(vaddr) ? 1u : 0u) |
                   (readable_marker.IsCached(vaddr) ? 2u : 0u) |
                   (watch_marker.IsCached(vaddr) ? 4u : 0u) |
                   (armed_marker.IsCached(vaddr) ? 8u : 0u) |
                   (shut_marker.IsCached(vaddr) ? 16u : 0u);
        if (const auto page = CellPage(paddr)) {
            const u64 cell = u64{1} << ((paddr & CITRA_PAGE_MASK) >> 6);
            bits |= (*page < holds_newer_pages.size() && holds_newer_pages[*page] != 0 ? 32u : 0u) |
                    ((cell_marks.SurfaceCellWord(*page) & cell) != 0 ? 64u : 0u) |
                    ((cell_marks.WrittenCellWord(*page) & cell) != 0 ? 128u : 0u);
            if (write_guard) {
                bits |= ((write_guard[2 * *page] & cell) != 0 ? 256u : 0u) |
                        ((write_guard[2 * *page + 1] & cell) != 0 ? 512u : 0u);
            }
            const u32 cell_of_page = (paddr & CITRA_PAGE_MASK) >> 6;
            const u64 byte = u64{1} << (paddr & 63);
            bits |= ((cell_marks.CoveredBytes(*page, cell_of_page) & byte) != 0 ? 1024u : 0u) |
                    ((cell_marks.WrittenBytes(*page, cell_of_page) & byte) != 0 ? 2048u : 0u);
        }
        return bits;
    }

    /// Whether a page that was found to be plain and without a pointer, which none is, is so all
    /// the same. The marks of a page are changed by the thread that decodes GPU commands, the
    /// type and the pointer one after the other, and another thread may come to see the second
    /// change before the first. They are to be believed while nobody changes them.
    bool IsPlainWithoutPointer(PageTable& page_table, VAddr vaddr) {
        std::scoped_lock lock{mark_mutex};
        const std::size_t page = vaddr >> CITRA_PAGE_BITS;
        return page_table.pointers[page] == nullptr &&
               page_table.attributes[page] == PageType::Memory;
    }
    /// Extracted GPU bookkeeping components (plan D1), owned by value for zero runtime cost.
    WriteCounts write_counts;
    LateWrites late_writes;
    GpuGuard gpu_guard;

    /// What an access that reaches the rasterizer is to: for telling apart what the game
    /// waits for the decoder for
    Memory::GpuWaitReason AccessKind(VAddr vaddr, PAddr paddr, u32 size, FlushMode mode) {
        using Reason = Memory::GpuWaitReason;
        const bool write = mode != FlushMode::Flush;
        Reason found = Reason::MemoryAccess;
        u32 done = 0;
        while (done < size) {
            const VAddr v = vaddr + done;
            const u32 in_page = (paddr + done) & CITRA_PAGE_MASK;
            const u32 take = std::min(size - done, CITRA_PAGE_SIZE - in_page);
            const auto page = CellPage(paddr + done);
            done += take;
            if (shut_marker.IsCached(v)) {
                return write ? Reason::WriteGpuWritten : Reason::ReadGpuWritten;
            }
            if (!write) {
                if (cache_marker.IsCached(v) && !readable_marker.IsCached(v)) {
                    return Reason::ReadGpuNewer;
                }
                if (watch_marker.IsCached(v)) {
                    found = Reason::ReadWatched;
                }
                continue;
            }
            const u64 mask = CellMask(in_page, in_page + take - 1);
            if (page && cell_marks.TouchesCovered(*page, in_page, in_page + take - 1)) {
                return Reason::WriteSurface;
            }
            const bool armed = page && armed_marker.IsCached(v);
            if (armed && gpu_guard.ReferenceTouchesCells(*page, mask)) {
                switch (gpu_guard.ReferenceKind(*page)) {
                case GpuReference::VertexData:
                    return Reason::WriteVertexData;
                case GpuReference::IndexData:
                    return Reason::WriteIndexData;
                case GpuReference::Texture:
                    return Reason::WriteTexture;
                case GpuReference::CalledList:
                    return Reason::WriteCalledList;
                default:
                    return Reason::WriteOtherReference;
                }
            }
            if (watch_marker.IsCached(v)) {
                found = Reason::WriteWatched;
            } else if (armed && found == Reason::MemoryAccess) {
                found = Reason::WriteBesideReference;
            }
        }
        return found;
    }

    /// For the log: a write is about to wait for the decoder because of where it goes
    void NoteWriteToGpuWritten(PAddr paddr, u32 size) {
        const auto page = CellPage(paddr);
        if (!page) {
            return;
        }
        const u32 in_page = paddr & CITRA_PAGE_MASK;
        const u32 last = std::min<u32>(in_page + size, CITRA_PAGE_SIZE) - 1;
        gpu_guard.NoteWriteToGpuWritten(paddr, size, late_writes.VBlank(),
                                        cell_marks.TouchesCovered(*page, in_page, last));
    }

    /// Whether a read goes straight to a cached page's memory: nothing newer is held of it,
    /// and nothing that is still to be decoded writes it
    bool ReadsDirect(VAddr vaddr) {
        return readable_marker.IsCached(vaddr) && !shut_marker.IsCached(vaddr);
    }

    bool IsExemptRead(PAddr paddr, u32 size) const {
        return late_writes.IsExempt(paddr, size);
    }

    /// Whether the rasterizer has to be asked before `size` bytes are read. Not for pages
    /// that are only armed: what the decoder reads from them is what is in memory.
    bool ReadNeedsAnnouncing(VAddr vaddr, u32 size) {
        if (size == 0) {
            return true;
        }
        const u64 last = u64{vaddr} + size - 1;
        for (u64 at = vaddr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
            const VAddr page = static_cast<VAddr>(at);
            if (cache_marker.IsCached(page) || watch_marker.IsCached(page) ||
                shut_marker.IsCached(page)) {
                return true;
            }
        }
        return false;
    }

    static PAddr CellPageAddress(std::size_t page) {
        const std::size_t fcram_pages = FCRAM_N3DS_SIZE >> CITRA_PAGE_BITS;
        if (page < fcram_pages) {
            return FCRAM_PADDR + static_cast<PAddr>(page << CITRA_PAGE_BITS);
        }
        return VRAM_PADDR + static_cast<PAddr>((page - fcram_pages) << CITRA_PAGE_BITS);
    }
    /// The word of surface_cells for the page the address is in, if that is main or video
    /// memory
    static std::optional<std::size_t> CellPage(PAddr paddr) {
        if (paddr >= FCRAM_PADDR && paddr < FCRAM_N3DS_PADDR_END) {
            return static_cast<std::size_t>((paddr - FCRAM_PADDR) >> CITRA_PAGE_BITS);
        }
        if (paddr >= VRAM_PADDR && paddr < VRAM_PADDR_END) {
            return static_cast<std::size_t>((FCRAM_N3DS_SIZE >> CITRA_PAGE_BITS) +
                                            ((paddr - VRAM_PADDR) >> CITRA_PAGE_BITS));
        }
        return std::nullopt;
    }

    /// The bits of the cells that the bytes `first` to `last` of a page lie in
    static u64 CellMask(u32 first, u32 last) {
        return (~u64{0} >> (63 - (last >> 6))) & (~u64{0} << (first >> 6));
    }

    /// Whether the rasterizer has to be told of a write of `size` bytes to a cached page: it
    /// touches what a surface covers, or a page that is watched for what a draw reads in
    /// place, or nothing is known of where it goes
    bool WriteNeedsAnnouncing(VAddr vaddr, PAddr paddr, u32 size) {
        if (cell_marks.Empty() || size == 0) {
            return true;
        }
        u32 done = 0;
        while (done < size) {
            const auto page = CellPage(paddr + done);
            if (!page || watch_marker.IsCached(vaddr + done) ||
                armed_marker.IsCached(vaddr + done) || shut_marker.IsCached(vaddr + done)) {
                return true;
            }
            const u32 in_page = (paddr + done) & CITRA_PAGE_MASK;
            const u32 take = std::min(size - done, CITRA_PAGE_SIZE - in_page);
            if (cell_marks.TouchesCovered(*page, in_page, in_page + take - 1)) {
                return true;
            }
            done += take;
        }
        return false;
    }

    /// Whether a read of `size` bytes on cached pages touches what a surface covers (of which
    /// the host GPU may hold something newer), or a page that is watched or that queued
    /// commands write, or nothing is known of where it goes. A surface seldom begins and ends
    /// with a page, and what shares its first and last page is the game's own data: Kid
    /// Icarus: Uprising keeps what it reads 150 times a frame in front of its framebuffer,
    /// and each of those reads waited for the decoding thread and went to the rasterizer to
    /// be told there was nothing to fetch (6% of the emulation thread).
    ///
    /// Only on pages the rasterizer has said it cannot let the game read freely
    /// (holds_newer_pages): a read that is announced is also what lets the rasterizer look at
    /// the page and, with nothing newer anywhere on it, mark it readable, after which reads
    /// of it come here no more. Left unannounced on any page, the reads of pages that could
    /// be made readable all came by the slow way for good (Xenoblade Chronicles: 9% of the
    /// emulation thread). And one in 256 is announced all the same, so that a page whose
    /// surface has since been written back is found out.
    bool ReadTouchesSurface(VAddr vaddr, PAddr paddr, u32 size) {
        if (cell_marks.Empty() || holds_newer_pages.empty() || size == 0) {
            return true;
        }
        u32 done = 0;
        while (done < size) {
            const auto page = CellPage(paddr + done);
            if (!page || holds_newer_pages[*page] == 0 || watch_marker.IsCached(vaddr + done) ||
                shut_marker.IsCached(vaddr + done)) {
                return true;
            }
            const u32 in_page = (paddr + done) & CITRA_PAGE_MASK;
            const u32 take = std::min(size - done, CITRA_PAGE_SIZE - in_page);
            if (cell_marks.TouchesCovered(*page, in_page, in_page + take - 1)) {
                return true;
            }
            done += take;
        }
        return (++unannounced_reads & 255) == 0;
    }
    /// Whether an access is to a page that commands still to be decoded write (shut), but
    /// touches nothing of it that the emulated GPU is known to write (written_cells), nor what
    /// a surface covers, on no page that is watched or armed: then it has nothing to wait for
    /// and nothing to tell the rasterizer. A shut page made every access to it wait for all the
    /// queued commands: Captain Toad: Treasure Tracker keeps data of its own in the page beside
    /// what the GPU writes and touches it five times a VBlank, 3.5 ms of waiting a VBlank on the
    /// RP5 and more on a slower device. Cells the GPU writes for the first time are unguarded
    /// that first time, as a page it writes for the first time is.
    bool BesideGpuWritten(VAddr vaddr, PAddr paddr, u32 size) {
        if (size == 0 || cell_marks.Empty()) {
            return false;
        }
        bool shut_seen = false;
        u32 done = 0;
        while (done < size) {
            const VAddr v = vaddr + done;
            const auto page = CellPage(paddr + done);
            const u32 in_page = (paddr + done) & CITRA_PAGE_MASK;
            const u32 take = std::min(size - done, CITRA_PAGE_SIZE - in_page);
            done += take;
            if (!page || watch_marker.IsCached(v) || armed_marker.IsCached(v)) {
                return false;
            }
            if (cell_marks.TouchesCovered(*page, in_page, in_page + take - 1)) {
                return false;
            }
            if (shut_marker.IsCached(v)) {
                if (cell_marks.TouchesWritten(*page, in_page, in_page + take - 1)) {
                    return false;
                }
                shut_seen = true;
            }
        }
        return shut_seen;
    }

    /// For each page (as surface_cells): set by the rasterizer when it looked at the page for
    /// a read and found a surface on it holding something newer than memory; cleared when the
    /// page is marked readable. Emulation thread.
    std::vector<u8> holds_newer_pages;
    u32 unannounced_reads{};

    std::vector<std::shared_ptr<PageTable>> page_table_list;

    std::shared_ptr<BackingMem> fcram_mem;
    std::shared_ptr<BackingMem> vram_mem;
    std::shared_ptr<BackingMem> n3ds_extra_ram_mem;
    std::shared_ptr<BackingMem> dsp_mem;

    PAddr plugin_fb_address{};

    Impl(Core::System& system_);
    ~Impl();

    const u8* GetPtr(Region r) const {
        switch (r) {
        case Region::VRAM:
            return vram.get();
        case Region::DSP:
            return dsp_ram.get();
        case Region::FCRAM:
            return fcram.get();
        case Region::N3DS:
            return n3ds_extra_ram.get();
        default:
            UNREACHABLE();
        }
    }

    u8* GetPtr(Region r) {
        switch (r) {
        case Region::VRAM:
            return vram.get();
        case Region::DSP:
            return dsp_ram.get();
        case Region::FCRAM:
            return fcram.get();
        case Region::N3DS:
            return n3ds_extra_ram.get();
        default:
            UNREACHABLE();
        }
    }

    u32 GetSize(Region r) const {
        switch (r) {
        case Region::VRAM:
            return VRAM_SIZE;
        case Region::DSP:
            return DSP_RAM_SIZE;
        case Region::FCRAM:
            return FCRAM_N3DS_SIZE;
        case Region::N3DS:
            return N3DS_EXTRA_RAM_SIZE;
        default:
            UNREACHABLE();
        }
    }

    u32 GetPC() const noexcept {
        return system.GetRunningCore().GetPC();
    }

    template <bool UNSAFE>
    void ReadBlockImpl(const Kernel::Process& process, const VAddr src_addr, void* dest_buffer,
                       const std::size_t size) {
        auto& page_table = *process.vm_manager.page_table;

        std::size_t remaining_size = size;
        std::size_t page_index = src_addr >> CITRA_PAGE_BITS;
        std::size_t page_offset = src_addr & CITRA_PAGE_MASK;

        while (remaining_size > 0) {
            const std::size_t copy_amount = std::min(CITRA_PAGE_SIZE - page_offset, remaining_size);
            const VAddr current_vaddr =
                static_cast<VAddr>((page_index << CITRA_PAGE_BITS) + page_offset);

            switch (page_table.attributes[page_index]) {
            case PageType::Unmapped: {
                LOG_ERROR(
                    HW_Memory,
                    "unmapped ReadBlock @ 0x{:08X} (start address = 0x{:08X}, size = {}) at PC "
                    "0x{:08X}",
                    current_vaddr, src_addr, size, GetPC());
                std::memset(dest_buffer, 0, copy_amount);
                break;
            }
            case PageType::Memory: {
                const u8* page = page_table.pointers[page_index];
                if (!page) [[unlikely]] {
                    // Marked for the rasterizer since the look at its type, by the thread
                    // that decodes GPU commands
                    RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                                 FlushMode::Flush);
                    page = GetPointerForRasterizerCache(current_vaddr & ~CITRA_PAGE_MASK).GetPtr();
                }
                std::memcpy(dest_buffer, page + page_offset, copy_amount);
                break;
            }
            case PageType::MemoryWatchpoint: {
                auto it = page_table.watchpoint_pages_map.find(page_index);
                ASSERT_MSG(it != page_table.watchpoint_pages_map.end(),
                           "Missing memory for watchpoint page");

                const u8* src_ptr = it->second.memory.GetPtr() + page_offset;
                std::memcpy(dest_buffer, src_ptr, copy_amount);
                break;
            }
            case PageType::RasterizerCachedMemory:
            case PageType::RasterizerCachedMemoryWatchpoint: {
                if constexpr (!UNSAFE) {
                    if (!ReadsDirect(current_vaddr)) {
                        RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                                     FlushMode::Flush);
                    }
                }
                std::memcpy(dest_buffer, RasterizerCachePointer(current_vaddr), copy_amount);
                break;
            }
            default:
                UNREACHABLE();
            }

            page_index++;
            page_offset = 0;
            dest_buffer = static_cast<u8*>(dest_buffer) + copy_amount;
            remaining_size -= copy_amount;
        }
    }

    template <bool UNSAFE>
    void WriteBlockImpl(const Kernel::Process& process, const VAddr dest_addr,
                        const void* src_buffer, const std::size_t size) {
        auto& page_table = *process.vm_manager.page_table;
        std::size_t remaining_size = size;
        std::size_t page_index = dest_addr >> CITRA_PAGE_BITS;
        std::size_t page_offset = dest_addr & CITRA_PAGE_MASK;

        while (remaining_size > 0) {
            const std::size_t copy_amount = std::min(CITRA_PAGE_SIZE - page_offset, remaining_size);
            const VAddr current_vaddr =
                static_cast<VAddr>((page_index << CITRA_PAGE_BITS) + page_offset);

            switch (page_table.attributes[page_index]) {
            case PageType::Unmapped: {
                LOG_ERROR(
                    HW_Memory,
                    "unmapped WriteBlock @ 0x{:08X} (start address = 0x{:08X}, size = {}) at PC "
                    "0x{:08X}",
                    current_vaddr, dest_addr, size, GetPC());
                break;
            }
            case PageType::Memory: {
                u8* page = page_table.pointers[page_index];
                if (!page) [[unlikely]] {
                    // Marked for the rasterizer since the look at its type, by the thread
                    // that decodes GPU commands
                    RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                                 FlushMode::Invalidate);
                    page = GetPointerForRasterizerCache(current_vaddr & ~CITRA_PAGE_MASK).GetPtr();
                }
                RecordRunAheadPtr(page + page_offset, copy_amount);
                std::memcpy(page + page_offset, src_buffer, copy_amount);
                break;
            }
            case PageType::MemoryWatchpoint: {
                auto it = page_table.watchpoint_pages_map.find(page_index);
                ASSERT_MSG(it != page_table.watchpoint_pages_map.end(),
                           "Missing memory for watchpoint page");

                u8* dest_ptr = it->second.memory.GetPtr() + page_offset;
                RecordRunAheadPtr(dest_ptr, copy_amount);
                std::memcpy(dest_ptr, src_buffer, copy_amount);
                break;
            }
            case PageType::RasterizerCachedMemory:
            case PageType::RasterizerCachedMemoryWatchpoint: {
                if constexpr (!UNSAFE) {
                    RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                                 FlushMode::Invalidate);
                }
                u8* dest_ptr = RasterizerCachePointer(current_vaddr);
                RecordRunAheadPtr(dest_ptr, copy_amount);
                std::memcpy(dest_ptr, src_buffer, copy_amount);
                break;
            }
            default:
                UNREACHABLE();
            }

            page_index++;
            page_offset = 0;
            src_buffer = static_cast<const u8*>(src_buffer) + copy_amount;
            remaining_size -= copy_amount;
        }
    }

    /// As GetPointerForRasterizerCache, the bare pointer: no count of the memory's users is
    /// taken, which is two atomic operations on a way a game can go ten thousand times a
    /// frame
    u8* RasterizerCachePointer(VAddr addr) const {
        if (addr >= LINEAR_HEAP_VADDR && addr < LINEAR_HEAP_VADDR_END) [[likely]] {
            return fcram_mem->GetPtr() + (addr - LINEAR_HEAP_VADDR);
        }
        if (addr >= NEW_LINEAR_HEAP_VADDR && addr < NEW_LINEAR_HEAP_VADDR_END) {
            return fcram_mem->GetPtr() + (addr - NEW_LINEAR_HEAP_VADDR);
        }
        if (addr >= VRAM_VADDR && addr < VRAM_VADDR_END) {
            return vram_mem->GetPtr() + (addr - VRAM_VADDR);
        }
        if (addr >= PLUGIN_3GX_FB_VADDR && addr < PLUGIN_3GX_FB_VADDR_END && plugin_fb_address) {
            return fcram_mem->GetPtr() +
                   (addr - PLUGIN_3GX_FB_VADDR + plugin_fb_address - FCRAM_PADDR);
        }
        UNREACHABLE();
        return nullptr;
    }

    MemoryRef GetPointerForRasterizerCache(VAddr addr) const {
        if (addr >= LINEAR_HEAP_VADDR && addr < LINEAR_HEAP_VADDR_END) {
            return {fcram_mem, addr - LINEAR_HEAP_VADDR};
        }
        if (addr >= NEW_LINEAR_HEAP_VADDR && addr < NEW_LINEAR_HEAP_VADDR_END) {
            return {fcram_mem, addr - NEW_LINEAR_HEAP_VADDR};
        }
        if (addr >= VRAM_VADDR && addr < VRAM_VADDR_END) {
            return {vram_mem, addr - VRAM_VADDR};
        }
        if (addr >= PLUGIN_3GX_FB_VADDR && addr < PLUGIN_3GX_FB_VADDR_END && plugin_fb_address) {
            return {fcram_mem, addr - PLUGIN_3GX_FB_VADDR + plugin_fb_address - FCRAM_PADDR};
        }

        UNREACHABLE();
        return MemoryRef{};
    }

    void RasterizerFlushVirtualRegion(VAddr start, u32 size, FlushMode mode) {
        const VAddr end = start + size;

        auto CheckRegion = [&](VAddr region_start, VAddr region_end, PAddr paddr_region_start) {
            if (start >= region_end || end <= region_start) {
                // No overlap with region
                return;
            }

            auto& renderer = system.GPU().Renderer();
            VAddr overlap_start = std::max(start, region_start);
            VAddr overlap_end = std::min(end, region_end);
            PAddr physical_start = paddr_region_start + (overlap_start - region_start);
            u32 overlap_size = overlap_end - overlap_start;

            // A write that touches nothing a surface covers is nobody's business
            if (mode == FlushMode::Invalidate &&
                !WriteNeedsAnnouncing(overlap_start, physical_start, overlap_size)) {
                return;
            }
            // Nor is a read of pages that are only armed, or not marked at all
            if (mode == FlushMode::Flush && !ReadNeedsAnnouncing(overlap_start, overlap_size)) {
                return;
            }
            // Nor one of what merely shares a page with a surface
            if (mode == FlushMode::Flush &&
                !ReadTouchesSurface(overlap_start, physical_start, overlap_size)) {
                return;
            }
            // Nor one of what the rasterizer gives the game late: memory as it is
            if (mode == FlushMode::Flush && !late_writes.Ranges().empty() &&
                IsExemptRead(physical_start, overlap_size)) {
                return;
            }
            // Nor one beside what the commands still to be decoded write, on a page they write
            if (BesideGpuWritten(overlap_start, physical_start, overlap_size)) {
                system.GPU().NoteAccess(VideoCore::GPU::WaitReason::BesideGpuWritten);
                return;
            }

            // The rasterizer is about to be used from here: not while the thread that decodes
            // commands is at it
            const VideoCore::GPU::WaitReason kind =
                AccessKind(overlap_start, physical_start, overlap_size, mode);
            if (kind == VideoCore::GPU::WaitReason::WriteBesideReference) {
                // On a page the decoder reads from, but not what it reads of it: nothing the
                // decoder or the rasterizer has to know of. While the decoder has work the
                // page stays as it is, for what it does read of it; otherwise the page is
                // free until commands are handed over again.
                system.GPU().NoteAccess(kind);
                if (!system.GPU().HasPendingWork()) {
                    system.Memory().Disarm(physical_start, overlap_size, true);
                } else {
                    system.Memory().WantVolatile(physical_start, overlap_size);
                }
                return;
            }
            if (kind == VideoCore::GPU::WaitReason::WriteGpuWritten &&
                system.GPU().HasPendingWork()) {
                NoteWriteToGpuWritten(physical_start, overlap_size);
            }
            system.GPU().WaitIdle(kind);
            system.GPU().NoteGameAccess(physical_start, overlap_size, mode != FlushMode::Flush);

            auto* rasterizer = renderer.Rasterizer();
            Common::Hitches::NoteGpuCall(mode == FlushMode::Flush
                                             ? Common::Hitches::GpuCall::MemoryRead
                                             : Common::Hitches::GpuCall::MemoryWrite);
            switch (mode) {
            // The decoder has been waited for: what is read or written here is free to be
            // until commands are handed over again
            case FlushMode::Flush:
                rasterizer->FlushRegion(physical_start, overlap_size);
                system.Memory().Disarm(physical_start, overlap_size, false);
                break;
            case FlushMode::Invalidate:
                rasterizer->InvalidateRegion(physical_start, overlap_size);
                system.Memory().Disarm(physical_start, overlap_size, true);
                break;
            case FlushMode::FlushAndInvalidate:
                rasterizer->FlushAndInvalidateRegion(physical_start, overlap_size);
                system.Memory().Disarm(physical_start, overlap_size, true);
                break;
            }
        };

        CheckRegion(LINEAR_HEAP_VADDR, LINEAR_HEAP_VADDR_END, FCRAM_PADDR);
        CheckRegion(NEW_LINEAR_HEAP_VADDR, NEW_LINEAR_HEAP_VADDR_END, FCRAM_PADDR);
        CheckRegion(VRAM_VADDR, VRAM_VADDR_END, VRAM_PADDR);
        if (plugin_fb_address) {
            CheckRegion(PLUGIN_3GX_FB_VADDR, PLUGIN_3GX_FB_VADDR_END, plugin_fb_address);
        }
    }

    Core::RunAheadRamDelta* run_ahead_ram = nullptr;

    void RecordRunAheadPtr(const void* ptr, std::size_t size) const {
        if (run_ahead_ram != nullptr) [[unlikely]] {
            run_ahead_ram->RecordWritePtr(ptr, size);
        }
    }

    void RecordRunAheadPAddr(PAddr addr, u32 size) const {
        if (run_ahead_ram != nullptr) [[unlikely]] {
            run_ahead_ram->RecordWritePAddr(addr, size);
        }
    }

    u32 GetPreservedPageTableIndex(const std::shared_ptr<PageTable>& pt) const {
        if (!pt) {
            return std::numeric_limits<u32>::max();
        }
        for (std::size_t i = 0; i < page_table_list.size(); ++i) {
            if (page_table_list[i] == pt) {
                return static_cast<u32>(i);
            }
        }
        return std::numeric_limits<u32>::max();
    }

    std::shared_ptr<PageTable> GetPreservedPageTable(u32 index) const {
        if (index < page_table_list.size()) {
            return page_table_list[index];
        }
        return nullptr;
    }

private:
    friend class boost::serialization::access;
    template <class Archive>
    void serialize(Archive& ar, const unsigned int file_version) {
        bool save_n3ds_ram = Settings::values.is_new_3ds.GetValue();
        ar & save_n3ds_ram;
        ar& boost::serialization::make_binary_object(vram.get(), Memory::VRAM_SIZE);
        ar& boost::serialization::make_binary_object(
            fcram.get(), save_n3ds_ram ? Memory::FCRAM_N3DS_SIZE : Memory::FCRAM_SIZE);
        ar& boost::serialization::make_binary_object(
            n3ds_extra_ram.get(), save_n3ds_ram ? Memory::N3DS_EXTRA_RAM_SIZE : 0);
        ar& boost::serialization::make_binary_object(dsp_ram.get(), Memory::DSP_RAM_SIZE);
        ar & cache_marker;
        ar & page_table_list;
        // dsp is set from Core::System at startup
        ar & current_page_table;
        ar & fcram_mem;
        ar & vram_mem;
        ar & n3ds_extra_ram_mem;
        ar & dsp_mem;
        ar & plugin_fb_address;
    }
};

// We use this rather than BufferMem because we don't want new objects to be allocated when
// deserializing. This avoids unnecessary memory thrashing.
template <Region R>
class MemorySystem::BackingMemImpl : public BackingMem {
public:
    BackingMemImpl() : impl(*Core::Global<Core::System>().Memory().impl) {}
    explicit BackingMemImpl(MemorySystem::Impl& impl_) : impl(impl_) {}
    u8* GetPtr() override {
        return impl.GetPtr(R);
    }
    const u8* GetPtr() const override {
        return impl.GetPtr(R);
    }
    std::size_t GetSize() const override {
        return impl.GetSize(R);
    }

private:
    MemorySystem::Impl& impl;

    template <class Archive>
    void serialize(Archive& ar, const unsigned int) {
        ar& boost::serialization::base_object<BackingMem>(*this);
    }
    friend class boost::serialization::access;
};

MemorySystem::Impl::Impl(Core::System& system_)
    : system{system_}, fcram_mem(std::make_shared<BackingMemImpl<Region::FCRAM>>(*this)),
      vram_mem(std::make_shared<BackingMemImpl<Region::VRAM>>(*this)),
      n3ds_extra_ram_mem(std::make_shared<BackingMemImpl<Region::N3DS>>(*this)),
      dsp_mem(std::make_shared<BackingMemImpl<Region::DSP>>(*this)) {
    // Looked at on one thread while another sets them: never grown later
    cell_marks.Resize(GPU_CELL_PAGES);
    write_counts.Resize(GPU_CELL_PAGES);
    gpu_guard.Resize(GPU_CELL_PAGES);
    if (backing) {
        // The runner's table is kept where there is a runner to read it: the memory was made
        // with a descriptor for it. Kept for nobody, it cost a lock and a look at the page's
        // marks for every page of every command's targets and of every surface.
        if (backing->Descriptor() >= 0) {
            write_guard = reinterpret_cast<u64*>(backing->Data() + BACKING_WRITE_GUARD);
            std::fill_n(write_guard, WRITE_GUARD_PAGES * 2, ~u64{0});
        }
        cell_marks.AttachEdges(reinterpret_cast<EdgeSlot*>(backing->Data() + BACKING_EDGES));
    } else {
        cell_marks.AttachEdges(nullptr);
    }
    // The page tables made from here on get their views of it
    if (WantsHostMmu()) {
        host_backing = backing.get();
    }
}

MemorySystem::Impl::~Impl() {
    if (backing && host_backing == backing.get()) {
        host_backing = nullptr;
    }
}

MemorySystem::MemorySystem(Core::System& system) : impl(std::make_unique<Impl>(system)) {}
MemorySystem::~MemorySystem() = default;

template <class Archive>
void MemorySystem::serialize(Archive& ar, const unsigned int file_version) {
    ar&* impl.get();
}

SERIALIZE_IMPL(MemorySystem)

void MemorySystem::SetCurrentPageTable(const std::shared_ptr<PageTable>& page_table) {
    if (impl->current_page_table != page_table) {
        impl->current_page_table = page_table;
    }
}

std::shared_ptr<PageTable> MemorySystem::GetCurrentPageTable() const {
    return impl->current_page_table;
}

bool MemorySystem::IsCurrentPageTable(const std::shared_ptr<PageTable>& page_table) const {
    return impl->current_page_table == page_table;
}

bool MemorySystem::UsesHostMmu() const {
    return impl->backing != nullptr && host_backing == impl->backing.get();
}

std::span<u8> MemorySystem::GetHostPool() const {
    if (!impl->backing) {
        return {};
    }
    return {impl->backing->Data(), impl->backing->Size()};
}

int MemorySystem::GetHostPoolDescriptor() const {
    return impl->backing ? impl->backing->Descriptor() : -1;
}

std::optional<std::size_t> MemorySystem::GetKernelPagesCopy() const {
    if (!impl->backing) {
        return std::nullopt;
    }
    return BACKING_KERNEL_PAGES;
}

u32 MemorySystem::DescribePageForDebug(VAddr vaddr) {
    PAddr paddr = 0;
    if (vaddr >= NEW_LINEAR_HEAP_VADDR && vaddr < NEW_LINEAR_HEAP_VADDR_END) {
        paddr = vaddr - NEW_LINEAR_HEAP_VADDR + FCRAM_PADDR;
    } else if (vaddr >= LINEAR_HEAP_VADDR && vaddr < LINEAR_HEAP_VADDR_END) {
        paddr = vaddr - LINEAR_HEAP_VADDR + FCRAM_PADDR;
    } else if (vaddr >= VRAM_VADDR && vaddr < VRAM_VADDR_END) {
        paddr = vaddr - VRAM_VADDR + VRAM_PADDR;
    }
    return impl->DescribePage(vaddr, paddr);
}

std::optional<MemorySystem::WriteGuard> MemorySystem::GetWriteGuard() const {
    if (!impl->write_guard) {
        return std::nullopt;
    }
    return WriteGuard{
        .offset = BACKING_WRITE_GUARD,
        .pages = WRITE_GUARD_PAGES,
        .fcram_offset = BACKING_FCRAM,
        .fcram_size = FCRAM_N3DS_SIZE,
        .vram_offset = BACKING_VRAM,
        .vram_size = VRAM_SIZE,
        .linear_address = LINEAR_HEAP_VADDR,
        .linear_size = LINEAR_HEAP_SIZE,
        .new_linear_address = NEW_LINEAR_HEAP_VADDR,
        .new_linear_size = NEW_LINEAR_HEAP_SIZE,
        .vram_address = VRAM_VADDR,
        .edge_offset = BACKING_EDGES,
        .edge_slots = EDGE_SLOTS,
        .edge_probes = EDGE_PROBES,
    };
}

void MemorySystem::CloseHostPoolDescriptor() {
    if (impl->backing) {
        impl->backing->CloseDescriptor();
    }
}

void MemorySystem::MirrorPageTable(PageTable& page_table, PageViewMirror* mirror) {
    std::scoped_lock mark_lock{impl->mark_mutex};
    page_table.pointers.SetMirror(mirror);
}

void MemorySystem::RasterizerFlushVirtualRegion(VAddr start, u32 size, FlushMode mode) {
    impl->RasterizerFlushVirtualRegion(start, size, mode);
}

PAddr& Memory::MemorySystem::Plugin3GXFramebufferAddress() {
    return impl->plugin_fb_address;
}

void MemorySystem::RegisterWatchpoint(const Kernel::Process& process, VAddr addr, u32 size) {
    auto& page_table = *process.vm_manager.page_table;

    VAddr current = addr;
    VAddr end = addr + size;

    while (current < end) {
        const VAddr page_base = (current & ~CITRA_PAGE_MASK);
        const VAddr page_index = page_base >> CITRA_PAGE_BITS;

        auto it = page_table.watchpoint_pages_map.find(page_index);
        if (it != page_table.watchpoint_pages_map.end()) {
            // Nothing to do, only increment count.
            it->second.watchpoint_count++;
        } else {
            MemoryRef mem;
            PageType& type = page_table.attributes[page_index];

            switch (type) {
            case PageType::Memory:
                mem = page_table.pointers.Ref(page_index);
                type = PageType::MemoryWatchpoint;
                page_table.pointers[page_index] = nullptr;
                break;
            case PageType::RasterizerCachedMemory:
                mem = GetPointerForRasterizerCache(page_base);
                type = PageType::RasterizerCachedMemoryWatchpoint;
                break;
            default:
                LOG_ERROR(HW_Memory, "Cannot get pointer to register watchpoint for page 0x{:08X}",
                          page_base);
                continue;
            }

            page_table.watchpoint_pages_map.insert(
                {page_index,
                 PageTable::WatchpointPageInfo{.watchpoint_count = 1, .memory = std::move(mem)}});
        }

        current = page_base + CITRA_PAGE_SIZE;
    }
}

void MemorySystem::SetDebugWatch(VAddr start, u32 size) {
    impl->debug_watch_start = start;
    impl->debug_watch_end = start + size;
    impl->debug_watch_hit = false;
}

bool MemorySystem::TakeDebugWatchHit(VAddr& address, u32& value) {
    if (!impl->debug_watch_hit) {
        return false;
    }
    impl->debug_watch_hit = false;
    address = impl->debug_watch_address;
    value = impl->debug_watch_value;
    return true;
}

void MemorySystem::UnregisterWatchpoint(const Kernel::Process& process, VAddr addr, u32 size) {
    auto& page_table = *process.vm_manager.page_table;

    VAddr current = addr;
    VAddr end = addr + size;

    while (current < end) {
        const VAddr page_base = (current & ~CITRA_PAGE_MASK);
        const VAddr page_index = page_base >> CITRA_PAGE_BITS;

        auto it = page_table.watchpoint_pages_map.find(page_index);
        if (it != page_table.watchpoint_pages_map.end()) {
            if (--it->second.watchpoint_count == 0) {

                PageType& type = page_table.attributes[page_index];

                switch (type) {
                case PageType::MemoryWatchpoint:
                    type = PageType::Memory;
                    page_table.pointers[page_index] = it->second.memory;
                    break;
                case PageType::RasterizerCachedMemoryWatchpoint:
                    type = PageType::RasterizerCachedMemory;
                    break;
                default:
                    LOG_ERROR(HW_Memory, "Invalid watchpoint page type for page 0x{:08X}: {}",
                              page_base, static_cast<u8>(type));
                }

                page_table.watchpoint_pages_map.erase(page_index);
            }
        } else {
            LOG_ERROR(HW_Memory, "No watchpoint found on page 0x{:08X}", page_base);
        }

        current = page_base + CITRA_PAGE_SIZE;
    }
}

void MemorySystem::MapPages(PageTable& page_table, u32 base, u32 size, MemoryRef memory,
                            PageType type) {
    LOG_DEBUG(HW_Memory, "Mapping {} onto {:08X}-{:08X}", (void*)memory.GetPtr(),
              base * CITRA_PAGE_SIZE, (base + size) * CITRA_PAGE_SIZE);

    if (impl->system.IsPoweredOn()) {
        // The page tables are about to change: not while the thread that decodes commands
        // marks pages in them
        impl->system.GPU().WaitIdle(VideoCore::GPU::WaitReason::MapPages);
        RasterizerFlushVirtualRegion(base << CITRA_PAGE_BITS, size * CITRA_PAGE_SIZE,
                                     IsRunAheadCheckpointMode() ? FlushMode::Invalidate
                                                                : FlushMode::FlushAndInvalidate);
    }

    // The host's view of the address space follows in runs of pages, not page by page
    std::scoped_lock mark_lock{impl->mark_mutex};
    page_table.pointers.BeginChanges();
    u32 end = base + size;
    while (base != end) {
        ASSERT_MSG(base < PAGE_TABLE_NUM_ENTRIES, "out of range mapping at {:08X}", base);

        page_table.attributes[base] = type;
        page_table.pointers[base] = memory;

        // If the memory to map is already rasterizer-cached, mark the page
        const bool cached = impl->cache_marker.IsCached(base * CITRA_PAGE_SIZE);
        const bool shut = impl->shut_marker.IsCached(base * CITRA_PAGE_SIZE);
        const bool watched = impl->watch_marker.IsCached(base * CITRA_PAGE_SIZE) ||
                             impl->armed_marker.IsCached(base * CITRA_PAGE_SIZE);
        if (type == PageType::Memory && (cached || watched || shut)) {
            page_table.attributes[base] = PageType::RasterizerCachedMemory;
            page_table.pointers[base] = nullptr;
            const bool read_through =
                !shut &&
                (cached ? impl->readable_marker.IsCached(base * CITRA_PAGE_SIZE) : watched);
            page_table.pointers.SetReadOnly(base, read_through ? memory.GetPtr() : nullptr);
        } else {
            page_table.pointers.SetReadOnly(base, nullptr);
        }

        base += 1;
        if (memory != nullptr && memory.GetSize() > CITRA_PAGE_SIZE)
            memory += CITRA_PAGE_SIZE;
    }
    page_table.pointers.EndChanges();
}

void MemorySystem::MapMemoryRegion(PageTable& page_table, VAddr base, u32 size, MemoryRef target) {
    ASSERT_MSG((size & CITRA_PAGE_MASK) == 0, "non-page aligned size: {:08X}", size);
    ASSERT_MSG((base & CITRA_PAGE_MASK) == 0, "non-page aligned base: {:08X}", base);
    MapPages(page_table, base / CITRA_PAGE_SIZE, size / CITRA_PAGE_SIZE, target, PageType::Memory);
}

void MemorySystem::UnmapRegion(PageTable& page_table, VAddr base, u32 size) {
    ASSERT_MSG((size & CITRA_PAGE_MASK) == 0, "non-page aligned size: {:08X}", size);
    ASSERT_MSG((base & CITRA_PAGE_MASK) == 0, "non-page aligned base: {:08X}", base);
    MapPages(page_table, base / CITRA_PAGE_SIZE, size / CITRA_PAGE_SIZE, nullptr,
             PageType::Unmapped);
}

MemoryRef MemorySystem::GetPointerForRasterizerCache(VAddr addr) const {
    return impl->GetPointerForRasterizerCache(addr);
}

void MemorySystem::RegisterPageTable(std::shared_ptr<PageTable> page_table) {
    // The list is gone through by whoever marks pages, on another thread too
    std::scoped_lock mark_lock{impl->mark_mutex};
    impl->page_table_list.push_back(page_table);
}

void MemorySystem::UnregisterPageTable(std::shared_ptr<PageTable> page_table) {
    std::scoped_lock mark_lock{impl->mark_mutex};
    auto it = std::find(impl->page_table_list.begin(), impl->page_table_list.end(), page_table);
    if (it != impl->page_table_list.end()) {
        impl->page_table_list.erase(it);
    }
}

template <typename T>
void MemorySystem::UnmappedAccess(const VAddr vaddr, const T value, bool read) {
    const std::string mode = (read ? "Read" : "Write");
    const std::string value_str = read ? std::string("") : fmt::format(" 0x{:08X}", value);
    const std::string message = fmt::format("unmapped {}{}{} @ 0x{:08X} at PC 0x{:08X}", mode,
                                            sizeof(T) * 8, value_str, vaddr, impl->GetPC());
#ifdef ENABLE_GDBSTUB
    if (GDBStub::IsConnected()) {
        GDBStub::Break(SIGSEGV);
    }
#endif
    LOG_ERROR(HW_Memory, "{}", message);
    if (Settings::values.enable_exception_handler) {
        Core::LogException(impl->system, read ? Core::ExceptionType::UnmappedRead
                                              : Core::ExceptionType::UnmappedWrite);
    }
}

template <typename T>
T MemorySystem::Read(const std::shared_ptr<PageTable>& page_table, const VAddr vaddr) {
    constexpr bool is_optional = is_optional_type<T>;
    using ReadType = optional_inner_or_type<T>;

    constexpr size_t read_size = sizeof(ReadType);

    const u8* page_pointer = page_table->pointers[vaddr >> CITRA_PAGE_BITS];
    if (page_pointer) {
        const u32 offset = vaddr & CITRA_PAGE_MASK;
        if constexpr (read_size > 1) {
            if (offset > CITRA_PAGE_SIZE - read_size) [[unlikely]] {
                std::array<u8, read_size> bytes;
                const std::size_t first = CITRA_PAGE_SIZE - offset;
                std::memcpy(bytes.data(), &page_pointer[offset], first);
                for (std::size_t i = first; i < read_size; ++i) {
                    bytes[i] = Read<u8>(page_table, vaddr + static_cast<VAddr>(i));
                }
                ReadType value;
                std::memcpy(&value, bytes.data(), read_size);
                return value;
            }
        }
        // NOTE: Avoid adding any extra logic to this fast-path block
        ReadType value;
        std::memcpy(&value, &page_pointer[offset], read_size);
        return value;
    }

    // Custom Luma3ds mapping (bit 31 set) Bypasses page tables for FCRAM/MMIO
    constexpr VAddr LUMA_ALIAS_BIT = 0x80000000u;

    if (vaddr & LUMA_ALIAS_BIT) [[unlikely]] {
        const PAddr paddr = vaddr & ~LUMA_ALIAS_BIT;

        // FCRAM (0x2xxxxxxx)
        if ((paddr & 0xF0000000) == Memory::FCRAM_PADDR) {
            ReadType value;
            std::memcpy(&value, GetFCRAMPointer(paddr - Memory::FCRAM_PADDR), read_size);
            return value;
        }

        // MMIO (0x1xxxxxxx, >= IO_AREA_PADDR) - Strictly 32-bit
        if ((paddr & 0xF0000000) == 0x10000000 && paddr >= Memory::IO_AREA_PADDR) [[unlikely]] {
            return static_cast<ReadType>(impl->system.GPU().ReadReg(
                static_cast<VAddr>(paddr) - Memory::IO_AREA_PADDR + 0x1EC00000));
        }
        // Fallthrough: Standard page table lookup
    }

    PageType type = page_table->attributes[vaddr >> CITRA_PAGE_BITS];
    switch (type) {
    case PageType::Unmapped: {

        UnmappedAccess<ReadType>(vaddr, 0, true);

        if constexpr (is_optional) {
            return std::nullopt;
        } else {
            return T{};
        }
    }
    case PageType::Memory:
        if (!impl->IsPlainWithoutPointer(*page_table, vaddr)) {
            return Read<T>(page_table, vaddr);
        }
        ASSERT_MSG(false, "Mapped memory page without a pointer @ {:08X}", vaddr);
        break;
    case PageType::MemoryWatchpoint: {
        auto it = page_table->watchpoint_pages_map.find(vaddr >> CITRA_PAGE_BITS);
        ASSERT_MSG(it != page_table->watchpoint_pages_map.end(),
                   "Missing memory for watchpoint page");

        ReadType value;
        std::memcpy(&value, it->second.memory.GetPtr() + (vaddr & CITRA_PAGE_MASK), read_size);

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, read_size, GDBStub::BreakpointType::Read)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        return value;
    }
    [[likely]] case PageType::RasterizerCachedMemory: {
        // Not for a page the rasterizer holds nothing newer of
        // (nor for one that is only armed: asked here, not after the whole way to the check)
        if ((!impl->ReadsDirect(vaddr) || !impl->ReadsDirect(vaddr + read_size - 1)) &&
            impl->ReadNeedsAnnouncing(vaddr, read_size)) {
            RasterizerFlushVirtualRegion(vaddr, read_size, FlushMode::Flush);
        }

        ReadType value;
        std::memcpy(&value, impl->RasterizerCachePointer(vaddr), read_size);
        return value;
    }
    case PageType::RasterizerCachedMemoryWatchpoint: {
        RasterizerFlushVirtualRegion(vaddr, read_size, FlushMode::Flush);

        ReadType value;
        std::memcpy(&value, impl->RasterizerCachePointer(vaddr), read_size);

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, read_size, GDBStub::BreakpointType::Read)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        return value;
    }
    default:
        UNREACHABLE();
    }

    if constexpr (is_optional) {
        return std::nullopt;
    } else {
        return T{};
    }
}

template <typename T>
void MemorySystem::Write(const std::shared_ptr<PageTable>& page_table, const VAddr vaddr,
                         const T data) {
    u8* page_pointer = page_table->pointers[vaddr >> CITRA_PAGE_BITS];
    if (page_pointer) {
        const u32 offset = vaddr & CITRA_PAGE_MASK;
        if constexpr (sizeof(T) > 1) {
            if (offset > CITRA_PAGE_SIZE - sizeof(T)) [[unlikely]] {
                std::array<u8, sizeof(T)> bytes;
                std::memcpy(bytes.data(), &data, sizeof(T));
                const std::size_t first = CITRA_PAGE_SIZE - offset;
                impl->RecordRunAheadPtr(&page_pointer[offset], first);
                std::memcpy(&page_pointer[offset], bytes.data(), first);
                for (std::size_t i = first; i < sizeof(T); ++i) {
                    Write<u8>(page_table, vaddr + static_cast<VAddr>(i), bytes[i]);
                }
                return;
            }
        }
        // NOTE: Avoid adding any extra logic to this fast-path block
        impl->RecordRunAheadPtr(&page_pointer[offset], sizeof(T));
        std::memcpy(&page_pointer[offset], &data, sizeof(T));
        return;
    }

    // Custom Luma3ds mapping (bit 31 set) Bypasses page tables for FCRAM/MMIO
    constexpr VAddr LUMA_ALIAS_BIT = 0x80000000u;

    if (vaddr & LUMA_ALIAS_BIT) [[unlikely]] {
        const PAddr paddr = vaddr & ~LUMA_ALIAS_BIT;

        // FCRAM (0x2xxxxxxx)
        if ((paddr & 0xF0000000) == Memory::FCRAM_PADDR) {
            InvalidatePhysicalRegion(paddr, sizeof(T));
            std::memcpy(GetFCRAMPointer(paddr - Memory::FCRAM_PADDR), &data, sizeof(T));
            return;
        }

        // MMIO (0x1xxxxxxx, >= IO_AREA_PADDR) - Strictly 32-bit
        if ((paddr & 0xF0000000) == 0x10000000 && paddr >= Memory::IO_AREA_PADDR) [[unlikely]] {
            ASSERT(sizeof(data) == sizeof(u32));
            impl->system.GPU().WriteReg(static_cast<VAddr>(paddr) - Memory::IO_AREA_PADDR +
                                            0x1EC00000,
                                        static_cast<u32>(data));
            return;
        }
        // Fallthrough: Standard page table lookup
    }

    PageType type = page_table->attributes[vaddr >> CITRA_PAGE_BITS];
    switch (type) {
    case PageType::Unmapped:
        (void)UnmappedAccess<T>(vaddr, data, false);
        return;
    case PageType::Memory:
        if (!impl->IsPlainWithoutPointer(*page_table, vaddr)) {
            Write<T>(page_table, vaddr, data);
            return;
        }
        ASSERT_MSG(false, "Mapped memory page without a pointer @ {:08X}", vaddr);
        break;
    case PageType::MemoryWatchpoint: {
        auto it = page_table->watchpoint_pages_map.find(vaddr >> CITRA_PAGE_BITS);
        ASSERT_MSG(it != page_table->watchpoint_pages_map.end(),
                   "Missing memory for watchpoint page");

        std::memcpy(it->second.memory.GetPtr() + (vaddr & CITRA_PAGE_MASK), &data, sizeof(T));
#ifdef CITRA_ENABLE_TRACE_MARKERS
        impl->NoteWatchedWrite(vaddr, static_cast<u32>(data));
#endif

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, sizeof(T), GDBStub::BreakpointType::Write)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        break;
    }
    [[likely]] case PageType::RasterizerCachedMemory: {
        RasterizerFlushVirtualRegion(vaddr, sizeof(T), FlushMode::Invalidate);
        u8* dest = impl->RasterizerCachePointer(vaddr);
        impl->RecordRunAheadPtr(dest, sizeof(T));
        std::memcpy(dest, &data, sizeof(T));
        break;
    }
    case PageType::RasterizerCachedMemoryWatchpoint: {
        RasterizerFlushVirtualRegion(vaddr, sizeof(T), FlushMode::Invalidate);
        std::memcpy(impl->RasterizerCachePointer(vaddr), &data, sizeof(T));
#ifdef CITRA_ENABLE_TRACE_MARKERS
        impl->NoteWatchedWrite(vaddr, static_cast<u32>(data));
#endif

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, sizeof(T), GDBStub::BreakpointType::Write)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        break;
    }
    default:
        UNREACHABLE();
    }
}

template <typename T>
bool MemorySystem::WriteExclusive(const VAddr vaddr, const T data, const T expected) {
    u8* page_pointer = impl->current_page_table->pointers[vaddr >> CITRA_PAGE_BITS];

    if (page_pointer) {
        impl->RecordRunAheadPtr(&page_pointer[vaddr & CITRA_PAGE_MASK], sizeof(T));
        const auto volatile_pointer =
            reinterpret_cast<volatile T*>(&page_pointer[vaddr & CITRA_PAGE_MASK]);
        return Common::AtomicCompareAndSwap(volatile_pointer, data, expected);
    }

    PageType type = impl->current_page_table->attributes[vaddr >> CITRA_PAGE_BITS];
    switch (type) {
    case PageType::Unmapped:
        (void)UnmappedAccess<T>(vaddr, data, false);
        return true;
    case PageType::Memory:
        if (!impl->IsPlainWithoutPointer(*impl->current_page_table, vaddr)) {
            return WriteExclusive<T>(vaddr, data, expected);
        }
        ASSERT_MSG(false, "Mapped memory page without a pointer @ {:08X}", vaddr);
        return true;
    case PageType::MemoryWatchpoint: {
        auto it = impl->current_page_table->watchpoint_pages_map.find(vaddr >> CITRA_PAGE_BITS);
        ASSERT_MSG(it != impl->current_page_table->watchpoint_pages_map.end(),
                   "Missing memory for watchpoint page");

        const auto volatile_pointer =
            reinterpret_cast<volatile T*>(it->second.memory.GetPtr() + (vaddr & CITRA_PAGE_MASK));

        bool ret = Common::AtomicCompareAndSwap(volatile_pointer, data, expected);

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, sizeof(T), GDBStub::BreakpointType::Write)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        return ret;
    }
    [[likely]] case PageType::RasterizerCachedMemory: {
        RasterizerFlushVirtualRegion(vaddr, sizeof(T), FlushMode::Invalidate);
        u8* dest = impl->RasterizerCachePointer(vaddr);
        impl->RecordRunAheadPtr(dest, sizeof(T));
        const auto volatile_pointer = reinterpret_cast<volatile T*>(dest);
        return Common::AtomicCompareAndSwap(volatile_pointer, data, expected);
    }
    case PageType::RasterizerCachedMemoryWatchpoint: {
        RasterizerFlushVirtualRegion(vaddr, sizeof(T), FlushMode::Invalidate);
        const auto volatile_pointer =
            reinterpret_cast<volatile T*>(impl->RasterizerCachePointer(vaddr));

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, sizeof(T), GDBStub::BreakpointType::Write)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        return Common::AtomicCompareAndSwap(volatile_pointer, data, expected);
    }
    default:
        UNREACHABLE();
    }
    return true;
}

bool MemorySystem::IsValidVirtualAddress(const Kernel::Process& process, const VAddr vaddr) {
    auto& page_table = *process.vm_manager.page_table;

    auto page_pointer = page_table.pointers[vaddr >> CITRA_PAGE_BITS];
    if (page_pointer) {
        return true;
    }

    if (page_table.attributes[vaddr >> CITRA_PAGE_BITS] != PageType::Unmapped) {
        return true;
    }

    return false;
}

bool MemorySystem::IsValidPhysicalAddress(const PAddr paddr) {
    return GetPhysicalRef(paddr);
}

u8* MemorySystem::GetPointer(const VAddr vaddr) {
    u8* page_pointer = impl->current_page_table->pointers[vaddr >> CITRA_PAGE_BITS];
    if (page_pointer) {
        return page_pointer + (vaddr & CITRA_PAGE_MASK);
    }

    if (impl->current_page_table->attributes[vaddr >> CITRA_PAGE_BITS] ==
            PageType::RasterizerCachedMemory ||
        impl->current_page_table->attributes[vaddr >> CITRA_PAGE_BITS] ==
            PageType::RasterizerCachedMemoryWatchpoint) {
        return GetPointerForRasterizerCache(vaddr);
    }

    // Its marks were changed between the two looks at it, by the thread that decodes GPU
    // commands
    if (u8* const again = impl->current_page_table->pointers[vaddr >> CITRA_PAGE_BITS]) {
        return again + (vaddr & CITRA_PAGE_MASK);
    }

    LOG_ERROR(HW_Memory, "unknown GetPointer @ 0x{:08x} at PC 0x{:08X}", vaddr, impl->GetPC());
    return nullptr;
}

const u8* MemorySystem::GetPointer(const VAddr vaddr) const {
    const u8* page_pointer = impl->current_page_table->pointers[vaddr >> CITRA_PAGE_BITS];
    if (page_pointer) {
        return page_pointer + (vaddr & CITRA_PAGE_MASK);
    }

    if (impl->current_page_table->attributes[vaddr >> CITRA_PAGE_BITS] ==
            PageType::RasterizerCachedMemory ||
        impl->current_page_table->attributes[vaddr >> CITRA_PAGE_BITS] ==
            PageType::RasterizerCachedMemoryWatchpoint) {
        return GetPointerForRasterizerCache(vaddr);
    }

    if (const u8* const again = impl->current_page_table->pointers[vaddr >> CITRA_PAGE_BITS]) {
        return again + (vaddr & CITRA_PAGE_MASK);
    }

    LOG_ERROR(HW_Memory, "unknown GetPointer @ 0x{:08x}", vaddr);
    return nullptr;
}

std::string MemorySystem::ReadCString(VAddr vaddr, std::size_t max_length) {
    std::string string;
    string.reserve(max_length);
    for (std::size_t i = 0; i < max_length; ++i) {
        char c = Read8(vaddr);
        if (c == '\0') {
            break;
        }

        string.push_back(c);
        ++vaddr;
    }

    string.shrink_to_fit();
    return string;
}

MemorySystem::PhysMemRegionInfo MemorySystem::GetPhysMemRegionInfo(PAddr address) {
    // Nothing is remembered from one call to the next. This is called by more than one thread,
    // and the answer of the call before, kept in a member and handed out again when the address
    // fits, could be changed by another thread between the check and the handing out: main
    // memory's start with an address in video memory, a pointer far outside both.
    //
    // Note: the region end check is inclusive because the user can pass in an address that
    // represents an open right bound
    const auto within = [address](PAddr start, u32 size) {
        return address >= start && address <= start + size;
    };
    if (within(FCRAM_PADDR, FCRAM_N3DS_SIZE)) {
        return {&impl->fcram_mem, FCRAM_PADDR, FCRAM_N3DS_SIZE};
    }
    if (within(VRAM_PADDR, VRAM_SIZE)) {
        return {&impl->vram_mem, VRAM_PADDR, VRAM_SIZE};
    }
    if (within(DSP_RAM_PADDR, DSP_RAM_SIZE)) {
        return {&impl->dsp_mem, DSP_RAM_PADDR, DSP_RAM_SIZE};
    }
    if (within(N3DS_EXTRA_RAM_PADDR, N3DS_EXTRA_RAM_SIZE)) {
        return {&impl->n3ds_extra_ram_mem, N3DS_EXTRA_RAM_PADDR, N3DS_EXTRA_RAM_SIZE};
    }
    LOG_ERROR(HW_Memory, "Unknown GetPhysMemRegionInfo @ {:#08X} at PC {:#08X}", address,
              impl->GetPC());
    return {};
}

u32 MemorySystem::PhysicalBytesFrom(PAddr address) const {
    const auto left = [address](PAddr start, u32 size) -> u32 {
        return address >= start && address - start < size ? size - (address - start) : 0;
    };
    if (const u32 bytes = left(FCRAM_PADDR, FCRAM_N3DS_SIZE)) {
        return bytes;
    }
    if (const u32 bytes = left(VRAM_PADDR, VRAM_SIZE)) {
        return bytes;
    }
    if (const u32 bytes = left(DSP_RAM_PADDR, DSP_RAM_SIZE)) {
        return bytes;
    }
    return left(N3DS_EXTRA_RAM_PADDR, N3DS_EXTRA_RAM_SIZE);
}

u8* MemorySystem::GetPhysicalPointer(PAddr address) {
    auto target_mem = GetPhysMemRegionInfo(address);

    if (!target_mem.valid()) [[unlikely]] {
        return {nullptr};
    }

    u32 offset_into_region = address - target_mem.region_start;
    return target_mem.backing_mem->get()->GetPtr() + offset_into_region;
}

MemoryRef MemorySystem::GetPhysicalRef(PAddr address) {
    const auto& target_mem = GetPhysMemRegionInfo(address);

    if (!target_mem.valid()) [[unlikely]] {
        return {nullptr};
    }

    u32 offset_into_region = address - target_mem.region_start;
    return {*target_mem.backing_mem, offset_into_region};
}

std::vector<VAddr> MemorySystem::PhysicalToVirtualAddressForRasterizer(PAddr addr) {
    if (addr >= VRAM_PADDR && addr < VRAM_PADDR_END) {
        return {addr - VRAM_PADDR + VRAM_VADDR};
    }
    // NOTE: Order matters here.
    PAddr plg_fb_addr = Plugin3GXFramebufferAddress();
    if (plg_fb_addr && addr >= plg_fb_addr && addr < plg_fb_addr + PLUGIN_3GX_FB_SIZE) {
        return {addr - plg_fb_addr + PLUGIN_3GX_FB_VADDR};
    }
    if (addr >= FCRAM_PADDR && addr < FCRAM_PADDR_END) {
        return {addr - FCRAM_PADDR + LINEAR_HEAP_VADDR, addr - FCRAM_PADDR + NEW_LINEAR_HEAP_VADDR};
    }
    if (addr >= FCRAM_PADDR_END && addr < FCRAM_N3DS_PADDR_END) {
        return {addr - FCRAM_PADDR + NEW_LINEAR_HEAP_VADDR};
    }
    // While the physical <-> virtual mapping is 1:1 for the regions supported by the cache,
    // some games (like Pokemon Super Mystery Dungeon) will try to use textures that go beyond
    // the end address of VRAM, causing the Virtual->Physical translation to fail when flushing
    // parts of the texture.
    LOG_ERROR(HW_Memory,
              "Trying to use invalid physical address for rasterizer: {:08X} at PC 0x{:08X}", addr,
              impl->GetPC());
    return {};
}

void MemorySystem::RasterizerMarkRegionCached(PAddr start, u32 size, bool cached) {
    MarkRegionForRasterizer(start, size, cached, 0);
}

void MemorySystem::RasterizerMarkRegionWatched(PAddr start, u32 size, bool watched) {
    MarkRegionForRasterizer(start, size, watched, 1);
}

void MemorySystem::MarkRegionForRasterizer(PAddr start, u32 size, bool set, int mark) {
    if (start == 0) {
        return;
    }
    // `mark`: 0 cached, 1 watched, 2 armed, 3 shut
    std::scoped_lock mark_lock{impl->mark_mutex};

    u32 num_pages = ((start + size - 1) >> CITRA_PAGE_BITS) - (start >> CITRA_PAGE_BITS) + 1;
    PAddr paddr = start;

    // The host's views of the address spaces follow in runs of pages, not page by page
    for (auto& page_table : impl->page_table_list) {
        page_table->pointers.BeginChanges();
    }
    SCOPE_EXIT({
        for (auto& page_table : impl->page_table_list) {
            page_table->pointers.EndChanges();
        }
    });

    for (unsigned i = 0; i < num_pages; ++i, paddr += CITRA_PAGE_SIZE) {
        for (VAddr vaddr : PhysicalToVirtualAddressForRasterizer(paddr)) {
            (mark == 0   ? impl->cache_marker
             : mark == 1 ? impl->watch_marker
             : mark == 2 ? impl->armed_marker
                         : impl->shut_marker)
                .Mark(vaddr, set);
            if (mark == 0 && !set) {
                // No longer cached: nothing is left to be readable in spite of
                impl->readable_marker.Mark(vaddr, false);
            }
            // A page is taken out of the direct way by either mark and put back when it has
            // neither
            const bool cached = impl->cache_marker.IsCached(vaddr);
            const bool watched = impl->watch_marker.IsCached(vaddr) ||
                                 impl->armed_marker.IsCached(vaddr) ||
                                 impl->shut_marker.IsCached(vaddr);
            const std::size_t idx = vaddr >> CITRA_PAGE_BITS;
            for (auto& page_table : impl->page_table_list) {
                PageType& page_type = page_table->attributes[idx];

                if (cached || watched) {
                    switch (page_type) {
                    case PageType::Unmapped:
                        // It is not necessary for a process to have this region mapped into its
                        // address space, for example, a system module need not have a VRAM mapping.
                        break;
                    case PageType::Memory:
                    case PageType::MemoryWatchpoint:
                        page_type = (page_type == PageType::Memory)
                                        ? PageType::RasterizerCachedMemory
                                        : PageType::RasterizerCachedMemoryWatchpoint;
                        page_table->pointers[idx] = nullptr;
                        break;
                    case PageType::RasterizerCachedMemory:
                    case PageType::RasterizerCachedMemoryWatchpoint:
                        // By the other of the two marks already
                        break;
                    default:
                        UNREACHABLE();
                    }
                } else {
                    switch (page_type) {
                    case PageType::Unmapped:
                    case PageType::Memory:
                    case PageType::MemoryWatchpoint:
                        break;
                    case PageType::RasterizerCachedMemory:
                    case PageType::RasterizerCachedMemoryWatchpoint: {
                        // The pointer first, then the type: another thread that reads the two
                        // while this goes on must not find a plain page without a pointer
                        const PageType plain = (page_type == PageType::RasterizerCachedMemory)
                                                   ? PageType::Memory
                                                   : PageType::MemoryWatchpoint;
                        if (plain == PageType::Memory) {
                            page_table->pointers[idx] =
                                GetPointerForRasterizerCache(vaddr & ~CITRA_PAGE_MASK);
                        }
                        page_type = plain;
                        break;
                    }
                    default:
                        UNREACHABLE();
                    }
                }

                ApplyReadThrough(*page_table, vaddr);
            }
        }
        if (const auto page = Impl::CellPage(paddr)) {
            impl->RefreshWriteGuard(*page);
        }
    }
}

void MemorySystem::ApplyReadThrough(PageTable& page_table, VAddr vaddr) {
    // What reads a page that is only watched, or cached with nothing newer held of it, need
    // not be told of: recompiled code that reaches memory through a view reads it there
    const std::size_t idx = vaddr >> CITRA_PAGE_BITS;
    const bool cached = impl->cache_marker.IsCached(vaddr);
    const bool read_through =
        page_table.attributes[idx] == PageType::RasterizerCachedMemory &&
        !impl->shut_marker.IsCached(vaddr) &&
        (cached ? impl->readable_marker.IsCached(vaddr)
                : impl->watch_marker.IsCached(vaddr) || impl->armed_marker.IsCached(vaddr));
    page_table.pointers.SetReadOnly(
        idx,
        read_through ? GetPointerForRasterizerCache(vaddr & ~CITRA_PAGE_MASK).GetPtr() : nullptr);
}

void MemorySystem::RasterizerSetSurfaceCells(PAddr start, u32 size, bool covered) {
    if (size == 0) {
        return;
    }
    if (impl->cell_marks.Empty()) {
        impl->cell_marks.Resize(GPU_CELL_PAGES);
    }
    u32 done = 0;
    while (done < size) {
        const u32 in_page = (start + done) & CITRA_PAGE_MASK;
        const u32 take = std::min(size - done, CITRA_PAGE_SIZE - in_page);
        if (const auto page = Impl::CellPage(start + done)) {
            impl->cell_marks.SetCoveredBytes(impl->write_guard_mutex, *page, in_page,
                                             in_page + take - 1, covered);
            impl->RefreshWriteGuard(*page);
        }
        done += take;
    }
}

void MemorySystem::RasterizerClearSurfaceCells() {
    impl->cell_marks.ClearCoveredBytes(impl->write_guard_mutex);
    std::fill(impl->holds_newer_pages.begin(), impl->holds_newer_pages.end(), u8{0});
    for (std::size_t page = 0; page < WRITE_GUARD_PAGES; page++) {
        impl->RefreshWriteGuard(page);
    }
}

void MemorySystem::RasterizerNotePageHoldsNewer(PAddr start) {
    if (impl->holds_newer_pages.empty()) {
        impl->holds_newer_pages.resize((FCRAM_N3DS_SIZE + VRAM_SIZE) >> CITRA_PAGE_BITS);
    }
    if (const auto page = Impl::CellPage(start)) {
        impl->holds_newer_pages[*page] = 1;
        impl->RefreshWriteGuard(*page);
    }
}

void MemorySystem::TrackGpuReferences(bool track) {
    impl->gpu_guard.SetTrackReferences(track);
}

void MemorySystem::NoteGpuReference(PAddr addr, u32 size, GpuReference kind) {
    impl->gpu_guard.NoteGpuReference(addr, size, kind);
}

void MemorySystem::NoteCpuWritten(PAddr addr, u32 size) {
    impl->write_counts.NoteCpuWritten(addr, size);
}

u32 MemorySystem::CpuWriteCount(PAddr addr, u32 size) const {
    return impl->write_counts.CpuCount(addr, size);
}

void MemorySystem::NoteGpuWritten(PAddr addr, u32 size) {
    RecordRunAheadWritePAddr(addr, size);
    impl->write_counts.NoteGpuWritten(addr, size);
    impl->gpu_guard.NoteGpuWritten(addr, size);
}

u32 MemorySystem::GpuWriteCount(PAddr addr, u32 size) const {
    return impl->write_counts.GpuCount(addr, size);
}

void MemorySystem::SetGpuReader(bool transfer) {
    impl->gpu_guard.SetGpuReader(transfer);
}

void MemorySystem::ArmGpuReferences(bool for_list, bool for_transfer, u64 queued_before, u64 done,
                                    PAddr source_addr, u32 source_size,
                                    std::span<const std::pair<PAddr, u32>> written, bool narrow,
                                    std::vector<u32>& snapshot_pages,
                                    std::vector<u8>& snapshot_bytes) {
    const GpuGuard::PageHost host{
        [](void* ctx, PAddr addr, u32 size, bool mark, int kind) {
            static_cast<MemorySystem*>(ctx)->MarkRegionForRasterizer(addr, size, mark, kind);
        },
        [](void* ctx, std::size_t page, u32 first, u32 last) {
            auto* impl = static_cast<MemorySystem*>(ctx)->impl.get();
            impl->cell_marks.AddWrittenBytes(impl->write_guard_mutex, page, first, last);
        },
        [](void* ctx, std::size_t page) {
            static_cast<MemorySystem*>(ctx)->impl->RefreshWriteGuard(page);
        },
        [](void* ctx, PAddr addr) {
            return static_cast<MemorySystem*>(ctx)->GetPhysicalPointer(addr);
        },
        this,
    };
    impl->gpu_guard.ArmReferences(host, impl->late_writes.VBlank(), for_list, for_transfer,
                                  queued_before, done, source_addr, source_size, written, narrow,
                                  snapshot_pages, snapshot_bytes);
}

void MemorySystem::Disarm(PAddr addr, u32 size, bool written) {
    const GpuGuard::PageHost host{
        [](void* ctx, PAddr a, u32 s, bool m, int k) {
            static_cast<MemorySystem*>(ctx)->MarkRegionForRasterizer(a, s, m, k);
        },
        nullptr,
        nullptr,
        [](void* ctx, PAddr a) { return static_cast<MemorySystem*>(ctx)->GetPhysicalPointer(a); },
        this,
    };
    impl->gpu_guard.Disarm(host, impl->late_writes.VBlank(), addr, size, written);
}

MemorySystem::GpuWrittenFigures MemorySystem::TakeGpuWrittenFigures() {
    return impl->gpu_guard.TakeGpuWrittenFigures(impl->late_writes.VBlank());
}

void MemorySystem::ExemptReads(PAddr addr, u32 size) {
    CHECKED_ROLE(Emulation, "MemorySystem::ExemptReads");
    impl->late_writes.ExemptReads(addr, size, impl->write_guard_mutex,
                                  [this](PAddr a, u32 s) { impl->RefreshWriteGuardOver(a, s); });
}

void MemorySystem::PostLateWrite(PAddr addr, std::vector<u8>&& bytes) {
    impl->late_writes.Post(addr, std::move(bytes));
}

void MemorySystem::ApplyLateWrites() {
    CHECKED_ROLE(Emulation, "MemorySystem::ApplyLateWrites");
    const u64 vblank = impl->late_writes.AdvanceVBlank();
    impl->gpu_guard.OnVBlank(vblank);
    impl->late_writes.Apply(
        [this](PAddr a) { return GetPhysicalPointer(a); },
        [this](PAddr a, u32 s) { impl->RefreshWriteGuardOver(a, s); },
        [this](PAddr a, u32 s) {
#ifdef AZAHAR_CHECKED
            impl->gpu_guard.CheckedClearArmedRange(a, s);
#else
            (void)a;
            (void)s;
#endif
        });
}

void MemorySystem::DisarmAll() {
    const GpuGuard::PageHost host{
        [](void* ctx, PAddr a, u32 s, bool m, int k) {
            static_cast<MemorySystem*>(ctx)->MarkRegionForRasterizer(a, s, m, k);
        },
        nullptr,
        nullptr,
        nullptr,
        this,
    };
    impl->gpu_guard.DisarmAll(host);
}

void MemorySystem::ResetForStateLoad() {
    {
        std::scoped_lock mark_lock{impl->mark_mutex};
        impl->page_table_list.clear();
        impl->current_page_table.reset();
        impl->cache_marker = {};
        impl->readable_marker = {};
        impl->watch_marker = {};
        impl->armed_marker = {};
        impl->shut_marker = {};
    }
    impl->holds_newer_pages.clear();
    impl->unannounced_reads = 0;
    impl->plugin_fb_address = 0;
    impl->cell_marks.Reset(impl->write_guard_mutex);
    impl->write_counts.Reset();
    impl->late_writes.Reset(impl->write_guard_mutex);
    impl->gpu_guard.Reset();
    if (impl->write_guard) {
        std::scoped_lock lock{impl->write_guard_mutex};
        std::fill_n(impl->write_guard, WRITE_GUARD_PAGES * 2, ~u64{0});
    }
}

void MemorySystem::InvalidatePhysicalRegion(PAddr addr, u32 size) {
    if (size == 0 || !impl->system.IsPoweredOn()) {
        return;
    }
    impl->RecordRunAheadPAddr(addr, size);
    const auto flush_range = [this](VAddr vaddr, u32 len) {
        const u64 last = u64{vaddr} + len - 1;
        bool any_marked = false;
        for (u64 at = vaddr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
            const VAddr page = static_cast<VAddr>(at);
            if (impl->cache_marker.IsCached(page) || impl->watch_marker.IsCached(page) ||
                impl->armed_marker.IsCached(page) || impl->shut_marker.IsCached(page)) {
                any_marked = true;
                break;
            }
        }
        if (any_marked) {
            RasterizerFlushVirtualRegion(vaddr, len, FlushMode::Invalidate);
        }
    };
    const u64 last = u64{addr} + size - 1;
    if (addr >= FCRAM_PADDR && last < FCRAM_N3DS_PADDR_END) {
        if (addr < FCRAM_PADDR_END && last >= FCRAM_PADDR_END) {
            const u32 low_size = FCRAM_PADDR_END - addr;
            flush_range(addr - FCRAM_PADDR + LINEAR_HEAP_VADDR, low_size);
            flush_range(NEW_LINEAR_HEAP_VADDR + FCRAM_SIZE, size - low_size);
            return;
        }
        const VAddr vaddr = addr < FCRAM_PADDR_END
                                ? (addr - FCRAM_PADDR + LINEAR_HEAP_VADDR)
                                : (addr - FCRAM_PADDR + NEW_LINEAR_HEAP_VADDR);
        flush_range(vaddr, size);
        return;
    }
    if (addr >= VRAM_PADDR && last < VRAM_PADDR_END) {
        flush_range(addr - VRAM_PADDR + VRAM_VADDR, size);
    }
}

void MemorySystem::WantVolatile(PAddr addr, u32 size) {
    impl->gpu_guard.WantVolatile(addr, size, impl->late_writes.VBlank());
}

bool MemorySystem::BeginWantedCopies() {
    return impl->gpu_guard.BeginWantedCopies(impl->late_writes.VBlank());
}

void MemorySystem::NoteDrawsFollowed(u32 draws) {
    impl->gpu_guard.NoteDrawsFollowed(draws, impl->late_writes.VBlank());
}

bool MemorySystem::HasVolatileIn(PAddr addr, u32 size) const {
    return impl->gpu_guard.HasVolatileIn(addr, size);
}

void MemorySystem::WantCopyOf(PAddr addr, u32 size) {
    impl->gpu_guard.WantCopyOf(addr, size);
}

std::pair<u64, u64> MemorySystem::TakeNarrowFigures() {
    return impl->gpu_guard.TakeNarrowFigures();
}

std::array<u32, 5> MemorySystem::TakeFirstReadFigures() {
    return impl->gpu_guard.TakeFirstReadFigures();
}

void MemorySystem::UseGpuSnapshot(const std::vector<u32>& pages, const u8* bytes) {
    impl->gpu_guard.UseSnapshot(pages, bytes);
}

void MemorySystem::DropGpuSnapshot() {
    impl->gpu_guard.DropSnapshot();
}

const u8* MemorySystem::GpuRead(PAddr addr, u32 size) {
    return impl->gpu_guard.GpuRead(addr, size, GetPhysicalPointer(addr));
}

std::pair<u64, u64> MemorySystem::TakeSnapshotReadFigures() {
    return impl->gpu_guard.TakeSnapshotReadFigures();
}

MemorySystem::VolatileAges MemorySystem::VolatileAgesNow() {
    return impl->gpu_guard.VolatileAgesNow();
}

std::pair<u32, u64> MemorySystem::TakeSnapshotFigures() {
    return impl->gpu_guard.TakeSnapshotFigures();
}

void MemorySystem::RasterizerMarkRegionReadable(PAddr start, u32 size, bool readable) {
    if (start == 0 || size == 0) {
        return;
    }
    std::scoped_lock mark_lock{impl->mark_mutex};
    const u32 num_pages = ((start + size - 1) >> CITRA_PAGE_BITS) - (start >> CITRA_PAGE_BITS) + 1;
    PAddr paddr = start & ~CITRA_PAGE_MASK;

    for (auto& page_table : impl->page_table_list) {
        page_table->pointers.BeginChanges();
    }
    SCOPE_EXIT({
        for (auto& page_table : impl->page_table_list) {
            page_table->pointers.EndChanges();
        }
    });

    for (u32 i = 0; i < num_pages; ++i, paddr += CITRA_PAGE_SIZE) {
        if (const auto page = Impl::CellPage(paddr);
            page && *page < impl->holds_newer_pages.size()) {
            // Looked at anew at the next read that is announced
            impl->holds_newer_pages[*page] = 0;
            impl->RefreshWriteGuard(*page);
        }
        for (VAddr vaddr : PhysicalToVirtualAddressForRasterizer(paddr)) {
            // Only of a cached page can this be said
            impl->readable_marker.Mark(vaddr, readable && impl->cache_marker.IsCached(vaddr));
            for (auto& page_table : impl->page_table_list) {
                ApplyReadThrough(*page_table, vaddr);
            }
        }
    }
}

u8 MemorySystem::Read8(const VAddr addr) {
    return Read<u8>(impl->current_page_table, addr);
}

u8 MemorySystem::Read8(const Kernel::Process& process, VAddr addr) {
    return Read<u8>(process.vm_manager.page_table, addr);
}

u16 MemorySystem::Read16(const VAddr addr) {
    return Read<u16_le>(impl->current_page_table, addr);
}

u16 MemorySystem::Read16(const Kernel::Process& process, VAddr addr) {
    return Read<u16_le>(process.vm_manager.page_table, addr);
}

u32 MemorySystem::Read32(const VAddr addr) {
    return Read<u32_le>(impl->current_page_table, addr);
}

u32 MemorySystem::Read32(const Kernel::Process& process, VAddr addr) {
    return Read<u32_le>(process.vm_manager.page_table, addr);
}

u64 MemorySystem::Read64(const VAddr addr) {
    return Read<u64_le>(impl->current_page_table, addr);
}

u64 MemorySystem::Read64(const Kernel::Process& process, VAddr addr) {
    return Read<u64_le>(process.vm_manager.page_table, addr);
}

std::optional<u32> MemorySystem::Read32OrNullopt(VAddr addr) {
    return Read<std::optional<u32_le>>(impl->current_page_table, addr);
}

std::optional<u32> MemorySystem::Read32OrNullopt(const Kernel::Process& process, VAddr addr) {
    return Read<std::optional<u32_le>>(process.vm_manager.page_table, addr);
}

void MemorySystem::ReadBlock(const Kernel::Process& process, const VAddr src_addr,
                             void* dest_buffer, const std::size_t size) {
    return impl->ReadBlockImpl<false>(process, src_addr, dest_buffer, size);
}

void MemorySystem::ReadBlock(VAddr src_addr, void* dest_buffer, std::size_t size) {
    const auto& process = *impl->system.Kernel().GetCurrentProcess();
    return impl->ReadBlockImpl<false>(process, src_addr, dest_buffer, size);
}

void MemorySystem::Write8(const VAddr addr, const u8 data) {
    Write<u8>(impl->current_page_table, addr, data);
}

void MemorySystem::Write8(const Kernel::Process& process, const VAddr addr, const u8 data) {
    Write<u8>(process.vm_manager.page_table, addr, data);
}

void MemorySystem::Write16(const VAddr addr, const u16 data) {
    Write<u16_le>(impl->current_page_table, addr, data);
}

void MemorySystem::Write16(const Kernel::Process& process, const VAddr addr, const u16 data) {
    Write<u16_le>(process.vm_manager.page_table, addr, data);
}

void MemorySystem::Write32(const VAddr addr, const u32 data) {
    Write<u32_le>(impl->current_page_table, addr, data);
}

void MemorySystem::Write32(const Kernel::Process& process, const VAddr addr, const u32 data) {
    Write<u32_le>(process.vm_manager.page_table, addr, data);
}

void MemorySystem::Write64(const VAddr addr, const u64 data) {
    Write<u64_le>(impl->current_page_table, addr, data);
}

void MemorySystem::Write64(const Kernel::Process& process, const VAddr addr, const u64 data) {
    Write<u64_le>(process.vm_manager.page_table, addr, data);
}

bool MemorySystem::WriteExclusive8(const VAddr addr, const u8 data, const u8 expected) {
    return WriteExclusive<u8>(addr, data, expected);
}

bool MemorySystem::WriteExclusive16(const VAddr addr, const u16 data, const u16 expected) {
    return WriteExclusive<u16_le>(addr, data, expected);
}

bool MemorySystem::WriteExclusive32(const VAddr addr, const u32 data, const u32 expected) {
    return WriteExclusive<u32_le>(addr, data, expected);
}

bool MemorySystem::WriteExclusive64(const VAddr addr, const u64 data, const u64 expected) {
    return WriteExclusive<u64_le>(addr, data, expected);
}

void MemorySystem::WriteBlock(const Kernel::Process& process, const VAddr dest_addr,
                              const void* src_buffer, const std::size_t size) {
    return impl->WriteBlockImpl<false>(process, dest_addr, src_buffer, size);
}

void MemorySystem::WriteBlock(const VAddr dest_addr, const void* src_buffer,
                              const std::size_t size) {
    auto& process = *impl->system.Kernel().GetCurrentProcess();
    return impl->WriteBlockImpl<false>(process, dest_addr, src_buffer, size);
}

void MemorySystem::ZeroBlock(const Kernel::Process& process, const VAddr dest_addr,
                             const std::size_t size) {
    auto& page_table = *process.vm_manager.page_table;
    std::size_t remaining_size = size;
    std::size_t page_index = dest_addr >> CITRA_PAGE_BITS;
    std::size_t page_offset = dest_addr & CITRA_PAGE_MASK;

    while (remaining_size > 0) {
        const std::size_t copy_amount = std::min(CITRA_PAGE_SIZE - page_offset, remaining_size);
        const VAddr current_vaddr =
            static_cast<VAddr>((page_index << CITRA_PAGE_BITS) + page_offset);

        switch (page_table.attributes[page_index]) {
        case PageType::Unmapped: {
            LOG_ERROR(HW_Memory,
                      "unmapped ZeroBlock @ 0x{:08X} (start address = 0x{:08X}, size = {}) at PC "
                      "0x{:08X}",
                      current_vaddr, dest_addr, size, impl->GetPC());
            break;
        }
        case PageType::Memory: {
            u8* page = page_table.pointers[page_index];
            if (!page) [[unlikely]] {
                // Marked for the rasterizer since the look at its type, by the thread that
                // decodes GPU commands
                RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                             FlushMode::Invalidate);
                page = GetPointerForRasterizerCache(current_vaddr & ~CITRA_PAGE_MASK).GetPtr();
            }
            impl->RecordRunAheadPtr(page + page_offset, copy_amount);
            std::memset(page + page_offset, 0, copy_amount);
            break;
        }
        case PageType::MemoryWatchpoint: {
            auto it = page_table.watchpoint_pages_map.find(page_index);
            ASSERT_MSG(it != page_table.watchpoint_pages_map.end(),
                       "Missing memory for watchpoint page");

            u8* dest_ptr = it->second.memory.GetPtr() + page_offset;
            impl->RecordRunAheadPtr(dest_ptr, copy_amount);
            std::memset(dest_ptr, 0, copy_amount);
            break;
        }
        case PageType::RasterizerCachedMemory:
        case PageType::RasterizerCachedMemoryWatchpoint: {
            RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                         FlushMode::Invalidate);
            u8* dest_ptr = GetPointerForRasterizerCache(current_vaddr).GetPtr();
            impl->RecordRunAheadPtr(dest_ptr, copy_amount);
            std::memset(dest_ptr, 0, copy_amount);
            break;
        }
        default:
            UNREACHABLE();
        }

        page_index++;
        page_offset = 0;
        remaining_size -= copy_amount;
    }
}

void MemorySystem::CopyBlock(const Kernel::Process& process, VAddr dest_addr, VAddr src_addr,
                             const std::size_t size) {
    CopyBlock(process, process, dest_addr, src_addr, size);
}

void MemorySystem::CopyBlock(const Kernel::Process& dest_process,
                             const Kernel::Process& src_process, VAddr dest_addr, VAddr src_addr,
                             std::size_t size) {
    auto& page_table = *src_process.vm_manager.page_table;
    std::size_t remaining_size = size;
    std::size_t page_index = src_addr >> CITRA_PAGE_BITS;
    std::size_t page_offset = src_addr & CITRA_PAGE_MASK;

    while (remaining_size > 0) {
        const std::size_t copy_amount = std::min(CITRA_PAGE_SIZE - page_offset, remaining_size);
        const VAddr current_vaddr =
            static_cast<VAddr>((page_index << CITRA_PAGE_BITS) + page_offset);

        switch (page_table.attributes[page_index]) {
        case PageType::Unmapped: {
            LOG_ERROR(HW_Memory,
                      "unmapped CopyBlock @ 0x{:08X} (start address = 0x{:08X}, size = {}) at PC "
                      "0x{:08X}",
                      current_vaddr, src_addr, size, impl->GetPC());
            ZeroBlock(dest_process, dest_addr, copy_amount);
            break;
        }
        case PageType::Memory: {
            const u8* page = page_table.pointers[page_index];
            if (!page) [[unlikely]] {
                // Marked for the rasterizer since the look at its type, by the thread that
                // decodes GPU commands
                RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                             FlushMode::Flush);
                page = GetPointerForRasterizerCache(current_vaddr & ~CITRA_PAGE_MASK).GetPtr();
            }
            WriteBlock(dest_process, dest_addr, page + page_offset, copy_amount);
            break;
        }
        case PageType::MemoryWatchpoint: {
            auto it = page_table.watchpoint_pages_map.find(page_index);
            ASSERT_MSG(it != page_table.watchpoint_pages_map.end(),
                       "Missing memory for watchpoint page");

            const u8* src_ptr = it->second.memory.GetPtr() + page_offset;
            WriteBlock(dest_process, dest_addr, src_ptr, copy_amount);
            break;
        }
        case PageType::RasterizerCachedMemory:
        case PageType::RasterizerCachedMemoryWatchpoint: {
            if (!impl->ReadsDirect(current_vaddr)) {
                RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                             FlushMode::Flush);
            }
            WriteBlock(dest_process, dest_addr, GetPointerForRasterizerCache(current_vaddr),
                       copy_amount);
            break;
        }
        default:
            UNREACHABLE();
        }

        page_index++;
        page_offset = 0;
        dest_addr += static_cast<VAddr>(copy_amount);
        src_addr += static_cast<VAddr>(copy_amount);
        remaining_size -= copy_amount;
    }
}

u32 MemorySystem::GetFCRAMOffset(const u8* pointer) const {
    ASSERT(pointer >= impl->fcram.get() && pointer <= impl->fcram.get() + Memory::FCRAM_N3DS_SIZE);
    return static_cast<u32>(pointer - impl->fcram.get());
}

u8* MemorySystem::GetFCRAMPointer(std::size_t offset) {
    ASSERT(offset <= Memory::FCRAM_N3DS_SIZE);
    return impl->fcram.get() + offset;
}

const u8* MemorySystem::GetFCRAMPointer(std::size_t offset) const {
    ASSERT(offset <= Memory::FCRAM_N3DS_SIZE);
    return impl->fcram.get() + offset;
}

MemoryRef MemorySystem::GetFCRAMRef(std::size_t offset) const {
    ASSERT(offset <= Memory::FCRAM_N3DS_SIZE);
    return MemoryRef(impl->fcram_mem, offset);
}

u8* MemorySystem::GetDspMemory(std::size_t offset) const {
    ASSERT(offset <= Memory::DSP_RAM_SIZE);
    return impl->dsp_ram.get() + offset;
}

void MemorySystem::SetRunAheadRamDelta(Core::RunAheadRamDelta* delta) {
    run_ahead_ram_ptr = delta;
    impl->run_ahead_ram = delta;
}

void MemorySystem::ConfigureRunAheadRamDelta(Core::RunAheadRamDelta& delta) const {
    const bool is_n3ds = Settings::values.is_new_3ds.GetValue();
    std::vector<Core::RunAheadRamDelta::Region> regions;
    regions.push_back({impl->fcram.get(),
                       is_n3ds ? Memory::FCRAM_N3DS_SIZE : Memory::FCRAM_SIZE,
                       Memory::FCRAM_PADDR, true, false});
    regions.push_back({impl->vram.get(), Memory::VRAM_SIZE, Memory::VRAM_PADDR, true, false});
    if (is_n3ds) {
        regions.push_back(
            {impl->n3ds_extra_ram.get(), Memory::N3DS_EXTRA_RAM_SIZE, 0u, false, false});
    }
    // DSP RAM (512 KiB) is always pre-copied upfront so raw DSP HLE pointers never miss.
    regions.push_back({impl->dsp_ram.get(), Memory::DSP_RAM_SIZE, 0u, false, true});
    delta.Configure(regions, Core::RunAheadPolicy::Thresholds::MAX_DIRTY_PAGES,
                    Core::RunAheadPolicy::Thresholds::MAX_HOT_PAGES);
}

void MemorySystem::UpdateRunAheadFaultView(Core::RunAheadRamDelta& delta) const {
    if (!impl->current_page_table) {
        delta.SetFaultView({});
        return;
    }
    u8* const view_base = impl->current_page_table->pointers.HostView();
    if (view_base == nullptr) {
        delta.SetFaultView({});
        return;
    }
    delta.SetFaultView(Core::RunAheadRamDelta::FaultView{
        .view_base = view_base,
        .view_size = HOST_VIEW_SIZE,
        .page_ptrs = impl->current_page_table->GetPointerArray().data(),
    });
}

void MemorySystem::RecordRunAheadWritePtrSlow(const void* ptr, std::size_t size) const {
    impl->RecordRunAheadPtr(ptr, size);
}

void MemorySystem::RecordRunAheadWritePAddrSlow(PAddr addr, u32 size) const {
    impl->RecordRunAheadPAddr(addr, size);
}

void MemorySystem::SaveRunAheadState(Core::RunAheadWriter& w) const {
    const u32 current_pt_idx = impl->GetPreservedPageTableIndex(impl->current_page_table);
    w.WritePod(current_pt_idx);
    w.WritePod(impl->plugin_fb_address);
}

bool MemorySystem::LoadRunAheadState(Core::RunAheadReader& r) {
    u32 current_pt_idx = 0;
    if (!r.ReadPod(current_pt_idx) || !r.ReadPod(impl->plugin_fb_address)) {
        return false;
    }
    impl->current_page_table = impl->GetPreservedPageTable(current_pt_idx);
    return true;
}

bool MemorySystem::IsRunAheadCheckpointMode() const {
    return Core::RunAheadCheckpointContext::ActiveMemory() == this;
}

u32 MemorySystem::GetPreservedPageTableIndex(const std::shared_ptr<PageTable>& pt) const {
    return impl->GetPreservedPageTableIndex(pt);
}

std::shared_ptr<PageTable> MemorySystem::GetPreservedPageTable(u32 index) const {
    return impl->GetPreservedPageTable(index);
}

u32 MemorySystem::ActivePreservedPageTableIndex(const std::shared_ptr<PageTable>& pt) {
    auto* const mem = Core::RunAheadCheckpointContext::ActiveMemory();
    return mem ? mem->GetPreservedPageTableIndex(pt) : std::numeric_limits<u32>::max();
}

std::shared_ptr<PageTable> MemorySystem::ActivePreservedPageTable(u32 index) {
    auto* const mem = Core::RunAheadCheckpointContext::ActiveMemory();
    return mem ? mem->GetPreservedPageTable(index) : nullptr;
}

} // namespace Memory
