// Copyright 2017-2025 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include "common/common_types.h"
#include "core/hle/kernel/process.h"
#include "core/hle/service/fs/archive.h"
#include "core/hle/service/service.h"

namespace Core {
class System;
}

namespace Loader {
class AppLoader;
}

namespace Service::NS {

/// Opens the file of a title, or returns nullptr if there is none. May run on another thread than
/// the emulation's.
std::shared_ptr<Loader::AppLoader> OpenTitle(Core::System& system, FS::MediaType media_type,
                                             u64 title_id);

/// Loads and launches the title identified by title_id in the specified media type, from the
/// loader that OpenTitle has returned for it if there is one.
std::shared_ptr<Kernel::Process> LaunchTitle(Core::System& system, FS::MediaType media_type,
                                             u64 title_id,
                                             std::shared_ptr<Loader::AppLoader> loader = nullptr);

/// Reboots the system to the specified title.
void RebootToTitle(Core::System& system, FS::MediaType media_type, u64 title_id,
                   std::optional<Kernel::MemoryMode> mem_mode);

} // namespace Service::NS
