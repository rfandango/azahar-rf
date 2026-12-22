// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#include <algorithm>
#include <cstring>
#include "core/heuristics/run_ahead_policy.h"
#include "core/run_ahead_ram.h"

#if defined(__linux__) || defined(__ANDROID__)
#include <csignal>
#include <sys/mman.h>
#define AZAHAR_RUNAHEAD_POSIX_MPROTECT 1
#endif

namespace Core {

namespace {

std::atomic<RunAheadRamDelta*> g_active_fault_instance{nullptr};

#ifdef AZAHAR_RUNAHEAD_POSIX_MPROTECT
struct sigaction g_prev_sigsegv {};
std::atomic<bool> g_sigsegv_installed{false};

void RunAheadSigsegvHandler(int sig, siginfo_t* info, void* ucontext) {
    if (sig == SIGSEGV && info != nullptr) {
        if (RunAheadRamDelta* instance = g_active_fault_instance.load(std::memory_order_acquire)) {
            if (instance->HandleFault(info->si_addr)) {
                return;
            }
        }
    }
    if ((g_prev_sigsegv.sa_flags & SA_SIGINFO) != 0 && g_prev_sigsegv.sa_sigaction != nullptr) {
        g_prev_sigsegv.sa_sigaction(sig, info, ucontext);
        return;
    }
    if (g_prev_sigsegv.sa_handler != SIG_DFL && g_prev_sigsegv.sa_handler != SIG_IGN &&
        g_prev_sigsegv.sa_handler != nullptr) {
        g_prev_sigsegv.sa_handler(sig);
        return;
    }
    // Re-raise with default action if unhandled.
    struct sigaction dfl {};
    dfl.sa_handler = SIG_DFL;
    sigaction(sig, &dfl, nullptr);
    raise(sig);
}
#endif

} // namespace

RunAheadRamDelta::RunAheadRamDelta() = default;

RunAheadRamDelta::~RunAheadRamDelta() {
    Reset();
    UninstallSignalHandlerIfNeeded();
}

RunAheadRamDelta* RunAheadRamDelta::ActiveFaultInstance() {
    return g_active_fault_instance.load(std::memory_order_acquire);
}

void RunAheadRamDelta::Configure(std::span<const Region> new_regions,
                                 std::uint32_t max_undo_pages_, std::uint32_t max_hot_pages_) {
    Reset();
    regions.assign(new_regions.begin(), new_regions.end());
    region_page_offsets.clear();
    total_pages = 0;
    for (const auto& r : regions) {
        region_page_offsets.push_back(total_pages);
        total_pages += static_cast<std::uint32_t>(r.size >> PAGE_BITS);
    }

    max_undo_pages = std::max<std::uint32_t>(max_undo_pages_, 1);
    max_hot_pages = max_hot_pages_;

    for (auto& slot : slots) {
        slot.slab.clear();
        slot.entries.clear();
        slot.count = 0;
        slot.pre_captured_count = 0;
        slot.overflowed = false;
    }
    // Pre-allocate slot 0 upfront; slots 1..MAX_SLOTS-1 allocate lazily only when depth > 1.
    slots[0].slab.resize(static_cast<std::size_t>(max_undo_pages) * PAGE_SIZE);
    slots[0].entries.resize(max_undo_pages);
    ring_head = 0;
    ring_count = 0;
    active_slot_idx = 0;
    has_active_slot = false;
    active_slab_ptr = slots[0].slab.data();
    active_entries_ptr = slots[0].entries.data();

    unprotected_view_pages.resize(max_undo_pages * MAX_SLOTS);
    dirty_flags = std::make_unique<std::atomic<u8>[]>(total_pages);
    for (std::uint32_t i = 0; i < total_pages; ++i) {
        dirty_flags[i].store(0, std::memory_order_relaxed);
    }
    is_hot.assign(total_pages, 0);
    dirty_streak.assign(total_pages, 0);
    clean_streak.assign(total_pages, 0);
    page_view_ptr.assign(total_pages, nullptr);
    hot_pages.clear();
    hot_pages.reserve(max_hot_pages);
    hot_pages_sorted = true;
}

void RunAheadRamDelta::SetFaultView(const FaultView& view) {
    if (view.view_base == fault_view.view_base && view.view_size == fault_view.view_size &&
        view.page_ptrs == fault_view.page_ptrs) {
        return;
    }
    if (view_armed) {
        DisarmColdProtection();
    }
    fault_view = view;
    std::fill(page_view_ptr.begin(), page_view_ptr.end(), nullptr);
    RebuildMappedRuns();
    if (fault_view.view_base != nullptr && fault_view.page_ptrs != nullptr) {
        InstallSignalHandlerIfNeeded();
    }
}

void RunAheadRamDelta::InvalidateFaultView() {
    if (view_armed) {
        DisarmColdProtection();
    }
    passthrough_unprotect.store(false, std::memory_order_release);
    fault_view = {};
    mapped_runs.clear();
    std::fill(page_view_ptr.begin(), page_view_ptr.end(), nullptr);
}

void RunAheadRamDelta::RebuildMappedRuns() {
    mapped_runs.clear();
    if (fault_view.view_base == nullptr || fault_view.page_ptrs == nullptr) {
        return;
    }
    constexpr std::size_t NUM_VPAGES = 1u << (32 - PAGE_BITS);
    std::size_t run_start = 0;
    bool in_run = false;
    for (std::size_t vp = 0; vp < NUM_VPAGES; ++vp) {
        u8* const ptr = fault_view.page_ptrs[vp];
        bool mapped = false;
        if (ptr != nullptr) {
            std::uint32_t gp{};
            u8* bp{};
            u32 pa{};
            bool gv{};
            mapped = FindGlobalPageByPtr(ptr, gp, bp, pa, gv);
        }
        if (mapped) {
            if (!in_run) {
                run_start = vp;
                in_run = true;
            }
        } else if (in_run) {
            mapped_runs.push_back(MappedRun{run_start, vp});
            in_run = false;
        }
    }
    if (in_run) {
        mapped_runs.push_back(MappedRun{run_start, NUM_VPAGES});
    }
}

void RunAheadRamDelta::InstallSignalHandlerIfNeeded() {
#ifdef AZAHAR_RUNAHEAD_POSIX_MPROTECT
    g_active_fault_instance.store(this, std::memory_order_release);
    bool expected = false;
    if (g_sigsegv_installed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        struct sigaction sa {};
        sa.sa_sigaction = RunAheadSigsegvHandler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigaction(SIGSEGV, &sa, &g_prev_sigsegv);
    }
#endif
}

void RunAheadRamDelta::UninstallSignalHandlerIfNeeded() {
    RunAheadRamDelta* expected = this;
    g_active_fault_instance.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
}

bool RunAheadRamDelta::FindGlobalPageByPtr(const u8* ptr, std::uint32_t& out_global_page,
                                           u8*& out_backing_page, u32& out_paddr,
                                           bool& out_gpu_visible) const {
    for (std::size_t i = 0; i < regions.size(); ++i) {
        const auto& r = regions[i];
        if (r.base != nullptr && ptr >= r.base && ptr < r.base + r.size) {
            const std::size_t offset = static_cast<std::size_t>(ptr - r.base) & ~(PAGE_SIZE - 1);
            const std::uint32_t local_page = static_cast<std::uint32_t>(offset >> PAGE_BITS);
            out_global_page = region_page_offsets[i] + local_page;
            out_backing_page = r.base + offset;
            out_paddr = r.gpu_visible ? (r.paddr_base + static_cast<u32>(offset)) : 0u;
            out_gpu_visible = r.gpu_visible;
            return true;
        }
    }
    return false;
}

bool RunAheadRamDelta::Overflowed() const {
    if (overflowed.load(std::memory_order_acquire)) {
        return true;
    }
    for (std::uint32_t s = 0; s < ring_count; ++s) {
        if (slots[(ring_head + s) % MAX_SLOTS].overflowed) {
            return true;
        }
    }
    return false;
}

bool RunAheadRamDelta::CapturePage(std::uint32_t global_page, u8* backing_ptr, u32 paddr,
                                   bool gpu_visible, bool always_hot, bool from_fault) {
    if (global_page >= total_pages || !dirty_flags || active_slab_ptr == nullptr ||
        active_entries_ptr == nullptr) {
        return false;
    }
    auto& flag = dirty_flags[global_page];
    if (flag.load(std::memory_order_acquire) == 2) {
        return true; // Already captured this frame.
    }
    u8 expected = 0;
    if (!flag.compare_exchange_strong(expected, 1, std::memory_order_acq_rel,
                                      std::memory_order_acquire)) {
        // Another thread (e.g. GPU decoder vs Emulation thread) is mid-copy; wait ~150ns
        // so the caller cannot mutate backing_ptr before the pre-write snapshot finishes.
        while (flag.load(std::memory_order_acquire) == 1) {
        }
        return true;
    }
    const std::uint32_t slot_pos = undo_count.fetch_add(1, std::memory_order_acq_rel);
    if (slot_pos >= max_undo_pages) {
        overflowed.store(true, std::memory_order_release);
        flag.store(2, std::memory_order_release);
        return false;
    }
    active_entries_ptr[slot_pos] = UndoEntry{
        .global_page = global_page,
        .backing_ptr = backing_ptr,
        .paddr = paddr,
        .gpu_visible = gpu_visible,
        .always_hot = always_hot,
        .from_fault = from_fault,
    };
    std::memcpy(active_slab_ptr + static_cast<std::size_t>(slot_pos) * PAGE_SIZE, backing_ptr,
                PAGE_SIZE);
    flag.store(2, std::memory_order_release);
    return true;
}

void RunAheadRamDelta::BeginSpeculation() {
    if (has_active_slot) {
        SealActiveSlot();
    }
    if (ring_count >= MAX_SLOTS) {
        overflowed.store(true, std::memory_order_release);
        return;
    }
    active_slot_idx = (ring_head + ring_count) % MAX_SLOTS;
    ++ring_count;
    has_active_slot = true;

    auto& slot = slots[active_slot_idx];
    const std::size_t required_slab = static_cast<std::size_t>(max_undo_pages) * PAGE_SIZE;
    if (slot.slab.size() != required_slab) {
        slot.slab.resize(required_slab);
    }
    if (slot.entries.size() != max_undo_pages) {
        slot.entries.resize(max_undo_pages);
    }
    slot.count = 0;
    slot.pre_captured_count = 0;
    slot.overflowed = false;
    active_slab_ptr = slot.slab.data();
    active_entries_ptr = slot.entries.data();

    passthrough_unprotect.store(false, std::memory_order_release);
    undo_count.store(0, std::memory_order_relaxed);
    overflowed.store(false, std::memory_order_relaxed);
    frame_faults.store(0, std::memory_order_relaxed);

    // 1. Pre-capture always-hot regions (e.g. 512 KiB DSP RAM) so raw DSP pointers never fault.
    // `tracking` is false here (emulation thread owns the active slot exclusively), so we avoid
    // per-page atomic CAS/fence overhead and copy contiguous always-hot regions in one bulk memcpy.
    std::uint32_t pos = 0;
    for (std::size_t i = 0; i < regions.size(); ++i) {
        const auto& r = regions[i];
        if (!r.always_hot || r.base == nullptr) {
            continue;
        }
        const std::uint32_t num_pages = static_cast<std::uint32_t>(r.size >> PAGE_BITS);
        const std::uint32_t base_page = region_page_offsets[i];
        const std::uint32_t take = std::min(num_pages, max_undo_pages - pos);
        if (take > 0) {
            std::memcpy(active_slab_ptr + static_cast<std::size_t>(pos) * PAGE_SIZE, r.base,
                        static_cast<std::size_t>(take) * PAGE_SIZE);
            for (std::uint32_t p = 0; p < take; ++p) {
                const std::uint32_t gp = base_page + p;
                const std::size_t off = static_cast<std::size_t>(p) << PAGE_BITS;
                dirty_flags[gp].store(2, std::memory_order_relaxed);
                active_entries_ptr[pos++] = UndoEntry{
                    .global_page = gp,
                    .backing_ptr = r.base + off,
                    .paddr = r.gpu_visible ? (r.paddr_base + static_cast<u32>(off)) : 0u,
                    .gpu_visible = r.gpu_visible,
                    .always_hot = true,
                    .from_fault = false,
                };
            }
        }
        if (take < num_pages) {
            overflowed.store(true, std::memory_order_relaxed);
            break;
        }
    }

    // 2. Pre-capture learned hot-set pages (zero mprotect, zero SIGSEGV, uncontended copy).
    // Keep hot_pages sorted ascending so contiguous pages coalesce into bulk memcpy runs with
    // sequential prefetcher behavior across both BeginSpeculation and Rollback.
    if (!hot_pages_sorted && hot_pages.size() > 1) {
        std::sort(hot_pages.begin(), hot_pages.end());
        hot_pages_sorted = true;
    }
    std::size_t reg_idx = 0;
    for (std::size_t h = 0; h < hot_pages.size();) {
        const std::uint32_t gp0 = hot_pages[h];
        if (gp0 >= total_pages || dirty_flags[gp0].load(std::memory_order_relaxed) != 0) {
            ++h;
            continue;
        }
        if (pos >= max_undo_pages) {
            overflowed.store(true, std::memory_order_relaxed);
            break;
        }
        while (reg_idx < regions.size() &&
               gp0 >= region_page_offsets[reg_idx] +
                          static_cast<std::uint32_t>(regions[reg_idx].size >> PAGE_BITS)) {
            ++reg_idx;
        }
        if (reg_idx >= regions.size()) {
            break;
        }
        const auto& reg = regions[reg_idx];
        const std::uint32_t reg_start = region_page_offsets[reg_idx];
        const std::uint32_t reg_end = reg_start + static_cast<std::uint32_t>(reg.size >> PAGE_BITS);
        if (gp0 < reg_start) {
            ++h;
            continue;
        }
        // Coalesce contiguous clean hot pages within the same backing region.
        std::uint32_t run_len = 1;
        while (h + run_len < hot_pages.size() && pos + run_len < max_undo_pages) {
            const std::uint32_t gp_next = hot_pages[h + run_len];
            if (gp_next != gp0 + run_len || gp_next >= reg_end ||
                dirty_flags[gp_next].load(std::memory_order_relaxed) != 0) {
                break;
            }
            ++run_len;
        }
        const std::size_t base_off = static_cast<std::size_t>(gp0 - reg_start) << PAGE_BITS;
        std::memcpy(active_slab_ptr + static_cast<std::size_t>(pos) * PAGE_SIZE,
                    reg.base + base_off, static_cast<std::size_t>(run_len) * PAGE_SIZE);
        for (std::uint32_t k = 0; k < run_len; ++k) {
            const std::uint32_t gp = gp0 + k;
            const std::size_t off = base_off + (static_cast<std::size_t>(k) << PAGE_BITS);
            dirty_flags[gp].store(2, std::memory_order_relaxed);
            active_entries_ptr[pos++] = UndoEntry{
                .global_page = gp,
                .backing_ptr = reg.base + off,
                .paddr = reg.gpu_visible ? (reg.paddr_base + static_cast<u32>(off)) : 0u,
                .gpu_visible = reg.gpu_visible,
                .always_hot = false,
                .from_fault = false,
            };
        }
        h += run_len;
    }
    undo_count.store(pos, std::memory_order_release);
    pre_captured_count = pos;

    // 3. Arm hardware write-protection on cold AddressSpaceView pages (POSIX/Android).
    if (!view_armed) {
        DrainPendingWritableRuns(/*protect_cold_pages=*/false);
        ArmColdProtection();
    } else {
        RearmUnprotectedPages();
        DrainPendingWritableRuns(/*protect_cold_pages=*/true);
    }
    tracking.store(true, std::memory_order_release);
}

void RunAheadRamDelta::RecordWritePtr(const void* ptr, std::size_t size) {
    if (!tracking.load(std::memory_order_acquire) || ptr == nullptr || size == 0) {
        return;
    }
    const u8* cur = static_cast<const u8*>(ptr);
    const u8* const end = cur + size;
    while (cur < end) {
        std::uint32_t gp{};
        u8* backing_page{};
        u32 paddr{};
        bool gpu_vis{};
        if (!FindGlobalPageByPtr(cur, gp, backing_page, paddr, gpu_vis)) {
            return;
        }
        CapturePage(gp, backing_page, paddr, gpu_vis);
        cur = backing_page + PAGE_SIZE;
    }
}

void RunAheadRamDelta::RecordWritePAddr(u32 paddr, std::size_t size) {
    if (!tracking.load(std::memory_order_acquire) || size == 0) {
        return;
    }
    const u64 req_start = paddr;
    const u64 req_end = req_start + size;
    for (std::size_t i = 0; i < regions.size(); ++i) {
        const auto& r = regions[i];
        if (!r.gpu_visible || r.base == nullptr) {
            continue;
        }
        const u64 reg_start = r.paddr_base;
        const u64 reg_end = reg_start + r.size;
        const u64 ov_start = std::max(req_start, reg_start);
        const u64 ov_end = std::min(req_end, reg_end);
        if (ov_start >= ov_end) {
            continue;
        }
        const std::size_t first_off =
            static_cast<std::size_t>(ov_start - reg_start) & ~(PAGE_SIZE - 1);
        const std::size_t last_off = static_cast<std::size_t>(ov_end - reg_start);
        const std::uint32_t base_page = region_page_offsets[i];
        for (std::size_t off = first_off; off < last_off; off += PAGE_SIZE) {
            const std::uint32_t local_page = static_cast<std::uint32_t>(off >> PAGE_BITS);
            CapturePage(base_page + local_page, r.base + off,
                        r.paddr_base + static_cast<u32>(off), true);
        }
    }
}

bool RunAheadRamDelta::HandleFault(void* fault_addr) {
#ifdef AZAHAR_RUNAHEAD_POSIX_MPROTECT
    const bool is_tracking = tracking.load(std::memory_order_acquire);
    const bool is_passthrough = !is_tracking && passthrough_unprotect.load(std::memory_order_acquire);
    if ((!is_tracking && !is_passthrough) || fault_view.view_base == nullptr ||
        fault_view.page_ptrs == nullptr) {
        return false;
    }
    const auto addr_u = reinterpret_cast<std::uintptr_t>(fault_addr);
    const auto base_u = reinterpret_cast<std::uintptr_t>(fault_view.view_base);
    if (addr_u < base_u || addr_u >= base_u + fault_view.view_size) {
        return false;
    }
    const std::size_t vaddr = static_cast<std::size_t>(addr_u - base_u);
    const std::size_t vpage = vaddr >> PAGE_BITS;
    u8* const backing_ptr = fault_view.page_ptrs[vpage];
    if (backing_ptr == nullptr) {
        // Unmapped or rasterizer-cached page: let Dynarmic's fastmem handler deal with it.
        return false;
    }
    void* const view_page_ptr =
        reinterpret_cast<void*>(base_u + (vpage << PAGE_BITS));
    if (is_tracking) {
        std::uint32_t gp{};
        u8* backing_page{};
        u32 paddr{};
        bool gpu_vis{};
        if (!FindGlobalPageByPtr(backing_ptr, gp, backing_page, paddr, gpu_vis)) {
            return false;
        }
        if (gp < page_view_ptr.size()) {
            page_view_ptr[gp] = view_page_ptr;
        }
        // Capture original bytes before allowing the store to proceed.
        CapturePage(gp, backing_page, paddr, gpu_vis, /*always_hot=*/false, /*from_fault=*/true);
    }

    // Unprotect this view page so the faulting store retries cleanly with zero Dynarmic deopt.
    if (mprotect(view_page_ptr, PAGE_SIZE, PROT_READ | PROT_WRITE) != 0) {
        return false;
    }
    const std::uint32_t u_idx = unprotected_view_count.fetch_add(1, std::memory_order_acq_rel);
    if (u_idx < unprotected_view_pages.size()) {
        unprotected_view_pages[u_idx] = view_page_ptr;
    } else {
        // Unprotected tracking buffer saturated; fall back to full cold-run re-arm next frame.
        view_armed = false;
    }
    if (is_tracking) {
        frame_faults.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
#else
    (void)fault_addr;
    return false;
#endif
}

void RunAheadRamDelta::NoteViewMappedWritable(const u8* view_base, std::size_t vaddr_offset,
                                              std::size_t length) {
    if (view_base == nullptr || view_base != fault_view.view_base || length == 0) {
        return;
    }
    const std::size_t start_vp = vaddr_offset >> PAGE_BITS;
    const std::size_t end_vp = (vaddr_offset + length + PAGE_SIZE - 1) >> PAGE_BITS;
    std::scoped_lock lock{pending_runs_mutex};
    pending_writable_runs.push_back(MappedRun{start_vp, end_vp});
}

void RunAheadRamDelta::MergeMappedRun(std::size_t start_vp, std::size_t end_vp) {
    if (start_vp >= end_vp) {
        return;
    }
    auto it = std::lower_bound(
        mapped_runs.begin(), mapped_runs.end(), start_vp,
        [](const MappedRun& run, std::size_t val) { return run.end_vp < val; });
    if (it != mapped_runs.end() && it->start_vp <= start_vp && it->end_vp >= end_vp) {
        return; // Already completely covered.
    }
    mapped_runs.insert(it, MappedRun{start_vp, end_vp});
    std::sort(mapped_runs.begin(), mapped_runs.end(),
              [](const MappedRun& a, const MappedRun& b) { return a.start_vp < b.start_vp; });
    std::size_t out = 0;
    for (std::size_t i = 0; i < mapped_runs.size(); ++i) {
        if (out > 0 && mapped_runs[i].start_vp <= mapped_runs[out - 1].end_vp) {
            mapped_runs[out - 1].end_vp =
                std::max(mapped_runs[out - 1].end_vp, mapped_runs[i].end_vp);
        } else {
            mapped_runs[out++] = mapped_runs[i];
        }
    }
    mapped_runs.resize(out);
}

void RunAheadRamDelta::DrainPendingWritableRuns(bool protect_cold_pages) {
    std::vector<MappedRun> drained;
    {
        std::scoped_lock lock{pending_runs_mutex};
        if (pending_writable_runs.empty()) {
            return;
        }
        drained.swap(pending_writable_runs);
    }
    for (const MappedRun& run : drained) {
        MergeMappedRun(run.start_vp, run.end_vp);
#ifdef AZAHAR_RUNAHEAD_POSIX_MPROTECT
        if (protect_cold_pages && fault_view.view_base != nullptr &&
            fault_view.page_ptrs != nullptr) {
            std::size_t sub_start = run.start_vp;
            bool in_sub = false;
            const auto flush_sub = [&](std::size_t sub_end) {
                if (!in_sub) {
                    return;
                }
                void* const addr = fault_view.view_base + (sub_start << PAGE_BITS);
                const std::size_t len = (sub_end - sub_start) << PAGE_BITS;
                mprotect(addr, len, PROT_READ);
                in_sub = false;
            };
            for (std::size_t vp = run.start_vp; vp < run.end_vp; ++vp) {
                u8* const ptr = fault_view.page_ptrs[vp];
                bool should_protect = false;
                if (ptr != nullptr) {
                    std::uint32_t gp{};
                    u8* bp{};
                    u32 pa{};
                    bool gv{};
                    if (FindGlobalPageByPtr(ptr, gp, bp, pa, gv) &&
                        dirty_flags[gp].load(std::memory_order_acquire) == 0) {
                        should_protect = true;
                    }
                }
                if (should_protect) {
                    if (!in_sub) {
                        sub_start = vp;
                        in_sub = true;
                    }
                } else {
                    flush_sub(vp);
                }
            }
            flush_sub(run.end_vp);
        }
#else
        (void)protect_cold_pages;
#endif
    }
}

void RunAheadRamDelta::ArmColdProtection() {
#ifdef AZAHAR_RUNAHEAD_POSIX_MPROTECT
    if (fault_view.view_base == nullptr || fault_view.page_ptrs == nullptr) {
        return;
    }
    // Walk only cached mapped VMA runs (typically 4-10 runs instead of 1M vpages),
    // mprotecting coalesced cold (non-dirty, non-hot) sub-runs to PROT_READ.
    for (const MappedRun& run : mapped_runs) {
        std::size_t sub_start = run.start_vp;
        bool in_sub = false;
        const auto flush_sub = [&](std::size_t sub_end) {
            if (!in_sub) {
                return;
            }
            void* const addr = fault_view.view_base + (sub_start << PAGE_BITS);
            const std::size_t len = (sub_end - sub_start) << PAGE_BITS;
            mprotect(addr, len, PROT_READ);
            in_sub = false;
        };
        for (std::size_t vp = run.start_vp; vp < run.end_vp; ++vp) {
            u8* const ptr = fault_view.page_ptrs[vp];
            bool should_protect = false;
            if (ptr != nullptr) {
                std::uint32_t gp{};
                u8* bp{};
                u32 pa{};
                bool gv{};
                if (FindGlobalPageByPtr(ptr, gp, bp, pa, gv) &&
                    dirty_flags[gp].load(std::memory_order_acquire) == 0) {
                    should_protect = true;
                }
            }
            if (should_protect) {
                if (!in_sub) {
                    sub_start = vp;
                    in_sub = true;
                }
            } else {
                flush_sub(vp);
            }
        }
        flush_sub(run.end_vp);
    }
    unprotected_view_count.store(0, std::memory_order_relaxed);
    view_armed = true;
#endif
}

void RunAheadRamDelta::RearmUnprotectedPages() {
#ifdef AZAHAR_RUNAHEAD_POSIX_MPROTECT
    if (fault_view.view_base == nullptr || fault_view.page_ptrs == nullptr) {
        return;
    }
    // Only re-protect view pages that faulted on the previous speculative frame and were NOT
    // promoted into the pre-copied hot set. Sort and coalesce contiguous cold 4 KiB pages into
    // single mprotect() calls to minimize cross-CPU TLB shootdowns.
    const std::uint32_t n = std::min(unprotected_view_count.load(std::memory_order_acquire),
                                     static_cast<std::uint32_t>(unprotected_view_pages.size()));
    const auto base_u = reinterpret_cast<std::uintptr_t>(fault_view.view_base);
    std::uint32_t cold_count = 0;
    for (std::uint32_t i = 0; i < n; ++i) {
        void* const vp_ptr = unprotected_view_pages[i];
        if (vp_ptr == nullptr) {
            continue;
        }
        const std::size_t vp =
            static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(vp_ptr) - base_u) >>
            PAGE_BITS;
        u8* const ptr = fault_view.page_ptrs[vp];
        if (ptr == nullptr) {
            continue;
        }
        std::uint32_t gp{};
        u8* bp{};
        u32 pa{};
        bool gv{};
        if (FindGlobalPageByPtr(ptr, gp, bp, pa, gv) &&
            dirty_flags[gp].load(std::memory_order_acquire) == 0) {
            unprotected_view_pages[cold_count++] = vp_ptr;
        }
    }
    if (cold_count > 1) {
        std::sort(unprotected_view_pages.begin(), unprotected_view_pages.begin() + cold_count);
    }
    std::uint32_t i = 0;
    while (i < cold_count) {
        const auto run_start = reinterpret_cast<std::uintptr_t>(unprotected_view_pages[i]);
        auto run_end = run_start + PAGE_SIZE;
        ++i;
        while (i < cold_count) {
            const auto next = reinterpret_cast<std::uintptr_t>(unprotected_view_pages[i]);
            if (next == run_end) {
                run_end += PAGE_SIZE;
                ++i;
            } else if (next < run_end) {
                ++i; // Duplicate entry.
            } else {
                break;
            }
        }
        mprotect(reinterpret_cast<void*>(run_start), static_cast<std::size_t>(run_end - run_start),
                 PROT_READ);
    }
    unprotected_view_count.store(0, std::memory_order_relaxed);
#endif
}

void RunAheadRamDelta::DisarmColdProtection() {
#ifdef AZAHAR_RUNAHEAD_POSIX_MPROTECT
    DrainPendingWritableRuns(/*protect_cold_pages=*/false);
    if (!view_armed || fault_view.view_base == nullptr || fault_view.page_ptrs == nullptr) {
        view_armed = false;
        return;
    }
    for (const MappedRun& run : mapped_runs) {
        std::size_t sub_start = run.start_vp;
        bool in_sub = false;
        const auto flush_sub = [&](std::size_t sub_end) {
            if (!in_sub) {
                return;
            }
            void* const addr = fault_view.view_base + (sub_start << PAGE_BITS);
            const std::size_t len = (sub_end - sub_start) << PAGE_BITS;
            mprotect(addr, len, PROT_READ | PROT_WRITE);
            in_sub = false;
        };
        for (std::size_t vp = run.start_vp; vp < run.end_vp; ++vp) {
            if (fault_view.page_ptrs[vp] != nullptr) {
                if (!in_sub) {
                    sub_start = vp;
                    in_sub = true;
                }
            } else {
                flush_sub(vp);
            }
        }
        flush_sub(run.end_vp);
    }
    unprotected_view_count.store(0, std::memory_order_relaxed);
    view_armed = false;
#endif
}

void RunAheadRamDelta::ClearDirtyFlagsForSlot(const UndoSlot& slot) {
    if (!dirty_flags) {
        return;
    }
    for (std::uint32_t i = 0; i < slot.count; ++i) {
        dirty_flags[slot.entries[i].global_page].store(0, std::memory_order_relaxed);
    }
    if (slot.overflowed) {
        for (std::uint32_t p = 0; p < total_pages; ++p) {
            dirty_flags[p].store(0, std::memory_order_relaxed);
        }
    }
}

void RunAheadRamDelta::SealActiveSlot() {
    if (!has_active_slot) {
        return;
    }
    tracking.store(false, std::memory_order_release);
    last_fault_count = frame_faults.load(std::memory_order_relaxed);
    auto& slot = slots[active_slot_idx];
    slot.count = std::min(undo_count.load(std::memory_order_acquire), max_undo_pages);
    slot.pre_captured_count = std::min(pre_captured_count, slot.count);
    slot.overflowed = overflowed.load(std::memory_order_acquire);
    ClearDirtyFlagsForSlot(slot);
    has_active_slot = false;
    undo_count.store(0, std::memory_order_relaxed);
    pre_captured_count = 0;
    overflowed.store(false, std::memory_order_relaxed);
}

void RunAheadRamDelta::UpdateHotSet(const UndoSlot& slot) {
    const std::uint32_t count = slot.count;
    const bool software_only = (fault_view.view_base == nullptr);
    const std::uint32_t pre_count = std::min(slot.pre_captured_count, count);

    // 1. Always scan newly dirtied tail entries [pre_count..count) (typically 2-10 pages).
    // When hardware mprotect/SIGSEGV is active, ONLY promote pages captured via HandleFault():
    // GPU/HLE RecordWritePtr/RecordWritePAddr pages never fault, so pre-copying them wastes
    // ~2-3 MiB/frame of memcpy bandwidth for zero fault reduction.
    for (std::uint32_t i = pre_count; i < count; ++i) {
        const auto& e = slot.entries[i];
        if (e.always_hot || is_hot[e.global_page] != 0) {
            continue;
        }
        if (!e.from_fault && !software_only) {
            continue;
        }
        clean_streak[e.global_page] = 0;
        if (dirty_streak[e.global_page] < 255) {
            ++dirty_streak[e.global_page];
        }
        if (dirty_streak[e.global_page] >= RunAheadPolicy::Thresholds::HOT_PROMOTE_STREAK &&
            hot_pages.size() < max_hot_pages) {
            is_hot[e.global_page] = 1;
            hot_pages.push_back(e.global_page);
            hot_pages_sorted = false;
        }
    }

    // 2. Periodically scan pre-captured hot pages with memcmp to demote idle pages.
    ++commit_count;
    constexpr std::uint32_t CHECK_INTERVAL = RunAheadPolicy::Thresholds::HOT_DEMOTE_CHECK_INTERVAL;
    if ((commit_count % CHECK_INTERVAL) != 0) {
        return;
    }

    constexpr std::uint32_t DEMOTE_CHECKS =
        std::max<std::uint32_t>(1, RunAheadPolicy::Thresholds::HOT_DEMOTE_IDLE / CHECK_INTERVAL);
    for (std::uint32_t i = 0; i < pre_count; ++i) {
        const auto& e = slot.entries[i];
        if (e.always_hot || is_hot[e.global_page] == 0) {
            continue;
        }
        const u8* saved = slot.slab.data() + static_cast<std::size_t>(i) * PAGE_SIZE;
        if (std::memcmp(e.backing_ptr, saved, PAGE_SIZE) != 0) {
            clean_streak[e.global_page] = 0;
            if (dirty_streak[e.global_page] < 255) {
                ++dirty_streak[e.global_page];
            }
        } else {
            dirty_streak[e.global_page] = 0;
            if (clean_streak[e.global_page] < 255) {
                ++clean_streak[e.global_page];
            }
        }
    }

    // Compact hot_pages by removing demoted pages and queue ONLY those specific view pages for
    // re-protection in RearmUnprotectedPages() instead of forcing a full ArmColdProtection() scan.
    bool need_full_rearm = false;
    hot_pages.erase(
        std::remove_if(hot_pages.begin(), hot_pages.end(),
                       [this, &need_full_rearm](std::uint32_t gp) {
                           if (clean_streak[gp] >= DEMOTE_CHECKS) {
                               is_hot[gp] = 0;
                               clean_streak[gp] = 0;
                               dirty_streak[gp] = 0;
                               void* const vp_ptr =
                                   (gp < page_view_ptr.size()) ? page_view_ptr[gp] : nullptr;
                               if (vp_ptr != nullptr) {
                                   const std::uint32_t u_idx = unprotected_view_count.fetch_add(
                                       1, std::memory_order_acq_rel);
                                   if (u_idx < unprotected_view_pages.size()) {
                                       unprotected_view_pages[u_idx] = vp_ptr;
                                   } else {
                                       need_full_rearm = true;
                                   }
                               } else if (fault_view.view_base != nullptr) {
                                   need_full_rearm = true;
                               }
                               return true;
                           }
                           return false;
                       }),
        hot_pages.end());
    if (need_full_rearm) {
        view_armed = false;
    }
}

void RunAheadRamDelta::Commit(bool keep_armed) {
    tracking.store(false, std::memory_order_release);
    passthrough_unprotect.store(false, std::memory_order_release);
    if (!keep_armed) {
        DisarmColdProtection();
    }
    if (has_active_slot) {
        last_fault_count = frame_faults.load(std::memory_order_relaxed);
        auto& slot = slots[active_slot_idx];
        slot.count = std::min(undo_count.load(std::memory_order_acquire), max_undo_pages);
        slot.pre_captured_count = std::min(pre_captured_count, slot.count);
        slot.overflowed = overflowed.load(std::memory_order_acquire);
        UpdateHotSet(slot);
        ClearDirtyFlagsForSlot(slot);
        has_active_slot = false;
    }
    undo_count.store(0, std::memory_order_relaxed);
    pre_captured_count = 0;
    overflowed.store(false, std::memory_order_relaxed);

    if (!keep_armed) {
        for (auto& slot : slots) {
            slot.count = 0;
            slot.pre_captured_count = 0;
            slot.overflowed = false;
        }
        ring_head = 0;
        ring_count = 0;
        unprotected_view_count.store(0, std::memory_order_relaxed);
    } else if (ring_count > 0) {
        // O(1) discard of the oldest committed slot; newer sealed slots stay intact for N > 1.
        auto& oldest = slots[ring_head];
        oldest.count = 0;
        oldest.pre_captured_count = 0;
        oldest.overflowed = false;
        ring_head = (ring_head + 1) % MAX_SLOTS;
        --ring_count;
    }
}

void RunAheadRamDelta::Rollback(std::vector<RestoredPage>* out_restored, bool keep_armed) {
    tracking.store(false, std::memory_order_release);
    if (has_active_slot) {
        last_fault_count = frame_faults.load(std::memory_order_relaxed);
        auto& slot = slots[active_slot_idx];
        slot.count = std::min(undo_count.load(std::memory_order_acquire), max_undo_pages);
        slot.pre_captured_count = std::min(pre_captured_count, slot.count);
        slot.overflowed = overflowed.load(std::memory_order_acquire);
        ClearDirtyFlagsForSlot(slot);
        has_active_slot = false;
    }

    if (keep_armed && view_armed && fault_view.view_base != nullptr) {
        // Keep cold protection armed across the canonical re-simulation frame: pages already
        // unprotected stay writable, and any newly written cold page unprotects without copying.
        passthrough_unprotect.store(true, std::memory_order_release);
    } else {
        passthrough_unprotect.store(false, std::memory_order_release);
        DisarmColdProtection();
    }

    if (out_restored != nullptr) {
        out_restored->clear();
        std::size_t total_entries = 0;
        for (std::uint32_t s = 0; s < ring_count; ++s) {
            total_entries += slots[(ring_head + s) % MAX_SLOTS].count;
        }
        out_restored->reserve(total_entries);
    }

    // Replay buffered undo slots from OLDEST to NEWEST, using `dirty_flags` as an O(1)
    // "already restored" bitset. The oldest slot that captured a page holds its canonical
    // pre-speculation bytes; any newer slot's copy of the same page is superseded and skipped
    // without touching RAM or running a redundant memcmp/memcpy (cuts 2f rollback RAM work ~2x).
    for (std::uint32_t s = 0; s < ring_count; ++s) {
        auto& slot = slots[(ring_head + s) % MAX_SLOTS];
        for (std::uint32_t i = 0; i < slot.count; ++i) {
            const auto& e = slot.entries[i];
            if (dirty_flags[e.global_page].load(std::memory_order_relaxed) != 0) {
                continue;
            }
            dirty_flags[e.global_page].store(1, std::memory_order_relaxed);
            const u8* saved = slot.slab.data() + static_cast<std::size_t>(i) * PAGE_SIZE;
#if defined(__GNUC__) || defined(__clang__)
            if (i + 2 < slot.count) {
                __builtin_prefetch(slot.entries[i + 2].backing_ptr, 0, 0);
                __builtin_prefetch(saved + 2 * PAGE_SIZE, 0, 0);
            }
#endif
            if (e.from_fault || std::memcmp(e.backing_ptr, saved, PAGE_SIZE) != 0) {
                std::memcpy(e.backing_ptr, saved, PAGE_SIZE);
                if (out_restored != nullptr && e.gpu_visible) {
                    out_restored->push_back(RestoredPage{
                        .paddr = e.paddr,
                        .size = static_cast<u32>(PAGE_SIZE),
                        .gpu_visible = true,
                    });
                }
            }
        }
    }
    // Clear the temporary restored markers and reset all slots.
    for (std::uint32_t s = 0; s < ring_count; ++s) {
        auto& slot = slots[(ring_head + s) % MAX_SLOTS];
        for (std::uint32_t i = 0; i < slot.count; ++i) {
            dirty_flags[slot.entries[i].global_page].store(0, std::memory_order_relaxed);
        }
        slot.count = 0;
        slot.pre_captured_count = 0;
        slot.overflowed = false;
    }

    if (out_restored != nullptr && out_restored->size() > 1) {
        // Sort ascending by paddr so GPU RasterizerCache invalidation coalesces contiguous spans.
        std::sort(out_restored->begin(), out_restored->end(),
                  [](const RestoredPage& a, const RestoredPage& b) { return a.paddr < b.paddr; });
    }

    ring_head = 0;
    ring_count = 0;
    undo_count.store(0, std::memory_order_relaxed);
    pre_captured_count = 0;
    if (!keep_armed || !view_armed) {
        unprotected_view_count.store(0, std::memory_order_relaxed);
    }
    overflowed.store(false, std::memory_order_relaxed);
}

void RunAheadRamDelta::Reset() {
    tracking.store(false, std::memory_order_release);
    passthrough_unprotect.store(false, std::memory_order_release);
    DisarmColdProtection();
    {
        std::scoped_lock lock{pending_runs_mutex};
        pending_writable_runs.clear();
    }
    if (dirty_flags) {
        for (std::uint32_t p = 0; p < total_pages; ++p) {
            dirty_flags[p].store(0, std::memory_order_relaxed);
        }
    }
    for (auto& slot : slots) {
        slot.count = 0;
        slot.pre_captured_count = 0;
        slot.overflowed = false;
    }
    ring_head = 0;
    ring_count = 0;
    active_slot_idx = 0;
    has_active_slot = false;
    std::fill(is_hot.begin(), is_hot.end(), 0);
    std::fill(dirty_streak.begin(), dirty_streak.end(), 0);
    std::fill(clean_streak.begin(), clean_streak.end(), 0);
    std::fill(page_view_ptr.begin(), page_view_ptr.end(), nullptr);
    hot_pages.clear();
    hot_pages_sorted = true;
    undo_count.store(0, std::memory_order_relaxed);
    pre_captured_count = 0;
    commit_count = 0;
    unprotected_view_count.store(0, std::memory_order_relaxed);
    overflowed.store(false, std::memory_order_relaxed);
    frame_faults.store(0, std::memory_order_relaxed);
    last_fault_count = 0;
}

} // namespace Core
