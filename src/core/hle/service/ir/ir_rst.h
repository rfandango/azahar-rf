// Copyright 2014 Citra Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included..

#pragma once

#include <atomic>
#include <memory>
#include "common/bit_field.h"
#include "common/common_types.h"
#include "common/swap.h"
#include "core/frontend/input.h"
#include "core/hle/service/service.h"

namespace Kernel {
class Event;
class SharedMemory;
} // namespace Kernel

namespace Core {
struct TimingEventType;
};

namespace Service::HID {
class ArticBaseController;
};

namespace Service::IR {

union PadState {
    u32_le hex{};

    BitField<14, 1, u32> zl;
    BitField<15, 1, u32> zr;

    BitField<24, 1, u32> c_stick_right;
    BitField<25, 1, u32> c_stick_left;
    BitField<26, 1, u32> c_stick_up;
    BitField<27, 1, u32> c_stick_down;
};

/// Interface to "ir:rst" service
class IR_RST final : public ServiceFramework<IR_RST> {
public:
    explicit IR_RST(Core::System& system);
    ~IR_RST();
    void ReloadInputDevices();

    void UseArticController(const std::shared_ptr<Service::HID::ArticBaseController>& ac) {
        artic_controller = ac;
    }

    void SampleLiveExtraInput(u32& out_buttons, s16& out_c_stick_x, s16& out_c_stick_y);
    void SetRunAheadFrozenExtraInput(u32 buttons, s16 c_stick_x, s16 c_stick_y);
    void ClearRunAheadFrozenExtraInput();

    /// Transfers host ZL/ZR/C-Stick devices across an in-place Run-Ahead rollback.
    void MoveInputDevicesFrom(IR_RST& other) {
        zl_button = std::move(other.zl_button);
        zr_button = std::move(other.zr_button);
        c_stick = std::move(other.c_stick);
        is_device_reload_pending.store(other.is_device_reload_pending.load(),
                                       std::memory_order_relaxed);
    }

    std::string_view GetRunAheadFamily(std::string_view) const override {
        return "ir:rst";
    }
    bool IsAlwaysActiveForRunAhead() const override {
        return true;
    }
    bool NeedsRunAheadHostTransfer() const override {
        return true;
    }
    void TransferHostStateFrom(Kernel::SessionRequestHandler& prev) override {
        MoveInputDevicesFrom(static_cast<IR_RST&>(prev));
    }

private:
    /**
     * GetHandles service function
     *  No input
     *  Outputs:
     *      1 : Result of function, 0 on success, otherwise error code
     *      2 : Handle translation descriptor
     *      3 : Shared memory handle
     *      4 : Event handle
     */
    void GetHandles(Kernel::HLERequestContext& ctx);

    /**
     * Initialize service function
     *  Inputs:
     *      1 : pad state update period in ms
     *      2 : bool output raw c-stick data
     *  Outputs:
     *      1 : Result of function, 0 on success, otherwise error code
     */
    void Initialize(Kernel::HLERequestContext& ctx);

    /**
     * Shutdown service function
     *  No input
     *  Outputs:
     *      1 : Result of function, 0 on success, otherwise error code
     */
    void Shutdown(Kernel::HLERequestContext& ctx);

    void LoadInputDevices();
    void UnloadInputDevices();
    void UpdateCallback(std::uintptr_t user_data, s64 cycles_late);

    Core::System& system;
    std::shared_ptr<Kernel::Event> update_event;
    std::shared_ptr<Kernel::SharedMemory> shared_memory;
    u32 next_pad_index{0};
    Core::TimingEventType* update_callback_id;
    std::unique_ptr<Input::ButtonDevice> zl_button;
    std::unique_ptr<Input::ButtonDevice> zr_button;
    std::unique_ptr<Input::AnalogDevice> c_stick;
    std::atomic<bool> is_device_reload_pending{true};
    bool raw_c_stick{false};
    int update_period{0};

    std::shared_ptr<Service::HID::ArticBaseController> artic_controller = nullptr;
    bool run_ahead_frozen_active{false};
    u32 run_ahead_frozen_buttons{0};
    s16 run_ahead_frozen_c_stick_x{0};
    s16 run_ahead_frozen_c_stick_y{0};

    template <class Archive>
    void serialize(Archive& ar, const unsigned int);
    friend class boost::serialization::access;
};

} // namespace Service::IR

BOOST_CLASS_EXPORT_KEY(Service::IR::IR_RST)
SERVICE_CONSTRUCT(Service::IR::IR_RST)
