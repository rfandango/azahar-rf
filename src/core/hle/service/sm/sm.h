// Copyright 2017-2025 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <boost/container/small_vector.hpp>
#include <boost/serialization/shared_ptr.hpp>
#include <boost/serialization/split_member.hpp>
#include <boost/serialization/string.hpp>
#include <boost/serialization/unordered_map.hpp>
#include "core/hle/kernel/client_port.h"
#include "core/hle/kernel/hle_ipc.h"
#include "core/hle/kernel/object.h"
#include "core/hle/kernel/server_port.h"
#include "core/hle/result.h"
#include "core/hle/service/service.h"
#include "core/run_ahead_checkpoint_context.h"

namespace Core {
class System;
}

namespace Kernel {
class ClientSession;
class SessionRequestHandler;
} // namespace Kernel

namespace Service::SM {

class SRV;

constexpr Result ResultServiceNotRegistered(1, ErrorModule::SRV, ErrorSummary::WouldBlock,
                                            ErrorLevel::Temporary); // 0xD0406401
constexpr Result ResultMaxConnectionsReached(2, ErrorModule::SRV, ErrorSummary::WouldBlock,
                                             ErrorLevel::Temporary); // 0xD0406402
constexpr Result ResultInvalidNameSize(5, ErrorModule::SRV, ErrorSummary::WrongArgument,
                                       ErrorLevel::Permanent); // 0xD9006405
constexpr Result ResultAccessDenied(6, ErrorModule::SRV, ErrorSummary::InvalidArgument,
                                    ErrorLevel::Permanent); // 0xD8E06406
constexpr Result ResultNameContainsNul(7, ErrorModule::SRV, ErrorSummary::WrongArgument,
                                       ErrorLevel::Permanent); // 0xD9006407
constexpr Result ResultAlreadyRegistered(ErrorDescription::AlreadyExists, ErrorModule::OS,
                                         ErrorSummary::WrongArgument,
                                         ErrorLevel::Permanent); // 0xD9001BFC

class ServiceManager {
public:
    static void InstallInterfaces(Core::System& system);

    explicit ServiceManager(Core::System& system);

    Result RegisterService(std::shared_ptr<Kernel::ServerPort>* out_server_port, std::string name,
                           u32 max_sessions);
    Result GetServicePort(std::shared_ptr<Kernel::ClientPort>* out_client_port,
                          const std::string& name);
    Result ConnectToService(std::shared_ptr<Kernel::ClientSession>* out_client_session,
                            const std::string& name);
    // For IPC Recorder
    std::string GetServiceNameByPortId(u32 port) const;

    const std::unordered_map<std::string, std::shared_ptr<Kernel::ClientPort>>&
    GetRegisteredServices() const {
        return registered_services;
    }

    static constexpr u32 MAX_RUN_AHEAD_SLOTS = 4;

    /// Selects which checkpoint ring slot `save()` records its serialized service set into.
    void SetRunAheadCheckpointSlot(u32 slot_idx) const {
        run_ahead_checkpoint_slot = slot_idx % MAX_RUN_AHEAD_SLOTS;
    }

    /// Prepares ServiceManager for an in-place Run-Ahead rollback to `slot_idx`: preserves all
    /// idle services that were omitted from that slot's checkpoint, stashes active handlers that
    /// declare `NeedsRunAheadHostTransfer()`, and drops all other active services immediately.
    void PrepareForRunAheadRestore(u32 slot_idx) {
        const auto& serialized_services =
            run_ahead_serialized_slots[slot_idx % MAX_RUN_AHEAD_SLOTS];
        preserved_idle_services.clear();
        preserved_idle_services.reserve(registered_services.size());
        previous_transfer_handlers.clear();
        for (auto& [name, port] : registered_services) {
            if (serialized_services.find(name) == serialized_services.end()) {
                preserved_idle_services.emplace(name, std::move(port));
                continue;
            }
            if (port) {
                if (const auto server = port->GetServerPort();
                    server && server->hle_handler &&
                    server->hle_handler->NeedsRunAheadHostTransfer()) {
                    previous_transfer_handlers.emplace_back(name, server->hle_handler);
                }
            }
        }
        registered_services.clear();
        registered_services_inverse.clear();
    }

    /// Transfers preserved host resources (input devices, cameras, mic, FS async worker, AM
    /// caches, CFG buffer) from replaced active handlers into the newly deserialized handlers,
    /// deduplicating shared `Module` instances via `GetRunAheadModuleKey()`, and then drops the
    /// old handler references while `RunAheadCheckpointContext` is still active.
    void FinishRunAheadRestore() {
        boost::container::small_vector<const void*, 16> transferred_modules;
        for (const auto& [name, prev_handler] : previous_transfer_handlers) {
            if (!prev_handler) {
                continue;
            }
            const auto it = registered_services.find(name);
            if (it == registered_services.end() || !it->second) {
                continue;
            }
            const auto server = it->second->GetServerPort();
            const auto& new_handler = server ? server->hle_handler : nullptr;
            if (!new_handler || new_handler == prev_handler) {
                continue;
            }
            const void* const key = new_handler->GetRunAheadModuleKey();
            bool already_done = false;
            for (const void* seen : transferred_modules) {
                if (seen == key) {
                    already_done = true;
                    break;
                }
            }
            if (!already_done) {
                transferred_modules.push_back(key);
                new_handler->TransferHostStateFrom(*prev_handler);
            }
        }
        previous_transfer_handlers.clear();
    }

    /// Clears any stashed Run-Ahead restore state (e.g. if deserialization threw an exception).
    void DiscardRunAheadRestoreState() {
        previous_transfer_handlers.clear();
        preserved_idle_services.clear();
    }

    /// Reconciles live host resources (camera capture, microphone sampling) after a full `.cst`
    /// savestate load, deduplicating shared service modules via `GetRunAheadModuleKey()`.
    void ReconcileHostResourcesAfterStateLoad() {
        boost::container::small_vector<const void*, 16> reconciled_modules;
        for (const auto& [name, port] : registered_services) {
            if (!port) {
                continue;
            }
            const auto server = port->GetServerPort();
            const auto& handler = server ? server->hle_handler : nullptr;
            if (!handler) {
                continue;
            }
            const void* const key = handler->GetRunAheadModuleKey();
            bool already_done = false;
            for (const void* seen : reconciled_modules) {
                if (seen == key) {
                    already_done = true;
                    break;
                }
            }
            if (!already_done) {
                reconciled_modules.push_back(key);
                handler->ReconcileHostResourcesAfterStateLoad();
            }
        }
    }

    template <typename T>
    std::shared_ptr<T> GetService(const std::string& service_name) const {
        static_assert(std::is_base_of_v<Kernel::SessionRequestHandler, T>,
                      "Not a base of ServiceFrameworkBase");
        auto service = registered_services.find(service_name);
        if (service == registered_services.end()) {
            LOG_DEBUG(Service, "Can't find service: {}", service_name);
            return nullptr;
        }
        auto port = service->second->GetServerPort();
        if (port == nullptr) {
            return nullptr;
        }
        return std::static_pointer_cast<T>(port->hle_handler);
    }

private:
    Core::System& system;
    std::weak_ptr<SRV> srv_interface;

    /// Map of registered services, retrieved using GetServicePort or ConnectToService.
    std::unordered_map<std::string, std::shared_ptr<Kernel::ClientPort>> registered_services;

    // For IPC Recorder
    /// client port Object id -> service name
    std::unordered_map<u32, std::string> registered_services_inverse;

    /// Names of active services included in each Run-Ahead checkpoint ring slot.
    mutable std::array<std::unordered_set<std::string>, MAX_RUN_AHEAD_SLOTS>
        run_ahead_serialized_slots;
    mutable u32 run_ahead_checkpoint_slot = 0;
    /// Idle services preserved in place across an in-place Run-Ahead rollback.
    std::unordered_map<std::string, std::shared_ptr<Kernel::ClientPort>> preserved_idle_services;
    /// Replaced active handlers that own transferable host state across an in-place rollback.
    std::vector<std::pair<std::string, std::shared_ptr<Kernel::SessionRequestHandler>>>
        previous_transfer_handlers;

    static std::string_view ResolveRunAheadFamily(std::string_view name,
                                                  const Kernel::SessionRequestHandler* handler) {
        if (handler != nullptr) {
            return handler->GetRunAheadFamily(name);
        }
        const auto pos = name.find(':');
        return pos == std::string_view::npos ? name : name.substr(0, pos);
    }

    template <class Archive>
    void save(Archive& ar, const unsigned int file_version) const {
        DEBUG_SERIALIZATION_POINT;
        if (Core::RunAheadCheckpointContext::IsActive()) {
            std::unordered_set<std::string_view> active_families;
            for (const auto& [name, port] : registered_services) {
                if (!port) {
                    continue;
                }
                const auto server = port->GetServerPort();
                const auto* const handler = server ? server->hle_handler.get() : nullptr;
                const std::string_view fam = ResolveRunAheadFamily(name, handler);
                if (active_families.find(fam) != active_families.end()) {
                    continue;
                }
                const bool always_active =
                    handler != nullptr && handler->IsAlwaysActiveForRunAhead();
                const bool has_waiters = server && (!server->pending_sessions.empty() ||
                                                    !server->GetWaitingThreads().empty());
                if (always_active || port->GetActiveSessions() > 0 || port.use_count() > 1 ||
                    has_waiters) {
                    active_families.insert(fam);
                }
            }
            auto& serialized_services = run_ahead_serialized_slots[run_ahead_checkpoint_slot];
            serialized_services.clear();
            u32 active_count = 0;
            for (const auto& [name, port] : registered_services) {
                const auto server = port ? port->GetServerPort() : nullptr;
                const auto* const handler = server ? server->hle_handler.get() : nullptr;
                if (active_families.find(ResolveRunAheadFamily(name, handler)) !=
                    active_families.end()) {
                    serialized_services.insert(name);
                    ++active_count;
                }
            }
            ar << active_count;
            for (const auto& [name, port] : registered_services) {
                if (serialized_services.find(name) != serialized_services.end()) {
                    ar << name;
                    ar << port;
                }
            }
            return;
        }
        ar << registered_services;
    }

    template <class Archive>
    void load(Archive& ar, const unsigned int file_version) {
        DEBUG_SERIALIZATION_POINT;
        if (Core::RunAheadCheckpointContext::IsActive()) {
            u32 active_count = 0;
            ar >> active_count;
            registered_services.clear();
            registered_services.reserve(active_count + preserved_idle_services.size());
            for (u32 i = 0; i < active_count; ++i) {
                std::string name;
                std::shared_ptr<Kernel::ClientPort> port;
                ar >> name;
                ar >> port;
                registered_services.emplace(std::move(name), std::move(port));
            }
            for (auto& [name, port] : preserved_idle_services) {
                registered_services.emplace(name, std::move(port));
            }
            preserved_idle_services.clear();
            registered_services_inverse.clear();
            registered_services_inverse.reserve(registered_services.size());
            for (const auto& pair : registered_services) {
                if (pair.second) {
                    registered_services_inverse.emplace(pair.second->GetObjectId(), pair.first);
                }
            }
            return;
        }
        ar >> registered_services;
        registered_services_inverse.clear();
        registered_services_inverse.reserve(registered_services.size());
        for (const auto& pair : registered_services) {
            registered_services_inverse.emplace(pair.second->GetObjectId(), pair.first);
        }
    }

    BOOST_SERIALIZATION_SPLIT_MEMBER()

    friend class boost::serialization::access;
};

} // namespace Service::SM
