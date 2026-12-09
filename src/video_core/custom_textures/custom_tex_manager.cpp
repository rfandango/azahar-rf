// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <charconv>
#include <limits>
#include <optional>
#include <string_view>
#include <json.hpp>
#include "common/file_util.h"
#include "common/literals.h"
#include "common/memory_detect.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "common/string_util.h"
#include "common/texture.h"
#include "core/core.h"
#include "core/frontend/image_interface.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/process.h"
#include "video_core/custom_textures/custom_tex_manager.h"
#include "video_core/rasterizer_cache/surface_params.h"
#include "video_core/rasterizer_cache/utils.h"

namespace VideoCore {

namespace {

MICROPROFILE_DEFINE(CustomTexManager_TickFrame, "CustomTexManager", "TickFrame",
                    MP_RGB(54, 16, 32));

constexpr std::size_t MAX_UPLOADS_PER_TICK = 8;

using namespace Common::Literals;

bool IsPow2(u32 value) {
    return value != 0 && (value & (value - 1)) == 0;
}

std::optional<u64> ParseTextureHash(std::string_view digits) {
    if (digits.starts_with("0x") || digits.starts_with("0X")) {
        digits.remove_prefix(2);
    }
    u64 hash{};
    const char* const end = digits.data() + digits.size();
    const auto parsed = std::from_chars(digits.data(), end, hash, 16);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        return std::nullopt;
    }
    return hash;
}

std::string NormalizePackPath(std::string_view path) {
    std::string normalized;
    normalized.reserve(path.size());
    while (!path.empty()) {
        const auto separator = path.find_first_of("/\\");
        const auto component = path.substr(0, separator);
        if (component == "..") {
            if (normalized.empty()) {
                return {};
            }
            const auto slash = normalized.rfind('/');
            normalized.resize(slash == std::string::npos ? 0 : slash);
        } else if (!component.empty() && component != ".") {
            if (!normalized.empty()) {
                normalized += '/';
            }
            normalized += component;
        }
        if (separator == std::string_view::npos) {
            break;
        }
        path.remove_prefix(separator + 1);
    }
    return normalized;
}

CustomFileFormat MakeFileFormat(std::string_view ext) {
    if (ext == "png") {
        return CustomFileFormat::PNG;
    } else if (ext == "dds") {
        return CustomFileFormat::DDS;
    } else if (ext == "ktx") {
        return CustomFileFormat::KTX;
    }
    return CustomFileFormat::None;
}

MapType MakeMapType(std::string_view ext) {
    if (ext == "norm") {
        return MapType::Normal;
    }
    LOG_ERROR(Render, "Unknown material extension {}", ext);
    return MapType::Color;
}

} // Anonymous namespace

CustomTexManager::CustomTexManager(Core::System& system_)
    : system{system_}, image_interface{*system.GetImageInterface()},
      async_custom_loading{Settings::values.async_custom_loading.GetValue()} {}

CustomTexManager::~CustomTexManager() = default;

void CustomTexManager::TickFrame() {
    MICROPROFILE_SCOPE(CustomTexManager_TickFrame);
    if (!textures_loaded) {
        return;
    }
    std::size_t num_uploads = 0;
    for (auto it = async_uploads.begin(); it != async_uploads.end();) {
        if (num_uploads >= MAX_UPLOADS_PER_TICK) {
            return;
        }
        switch (it->material->state) {
        case DecodeState::Decoded: {
            const auto result = it->func();
            if (result == CustomUploadResult::WaitForBase) {
                ++it;
                continue;
            }
            num_uploads += result == CustomUploadResult::Uploaded;
            [[fallthrough]];
        }
        case DecodeState::Failed:
            it = async_uploads.erase(it);
            continue;
        default:
            it++;
            break;
        }
    }
}

void CustomTexManager::FindCustomTextures() {
    if (textures_loaded) {
        return;
    }
    if (!workers) {
        CreateWorkers();
    }

    const u64 title_id = system.Kernel().GetCurrentProcess()->codeset->program_id;
    const std::string load_path =
        fmt::format("{}textures/{:016X}/", GetUserPath(FileUtil::UserPath::LoadDir), title_id);
    const auto textures = GetTextures(load_path);
    if (!ReadConfig(title_id)) {
        use_new_hash = false;
        skip_mipmap = true;
    }

    custom_textures.reserve(textures.size());
    const auto register_texture = [this](std::unique_ptr<CustomTexture> texture) {
        for (const u64 hash : texture->hashes) {
            auto& material = material_map[hash];
            if (!material) {
                material = std::make_unique<Material>();
            }
            material->hash = hash;
            material->AddMapTexture(texture.get());
        }
        custom_textures.emplace_back(std::move(texture));
    };

    for (const FileUtil::FSTEntry& file : textures) {
        if (file.isDirectory) {
            continue;
        }
        auto texture = std::make_unique<CustomTexture>(image_interface);
        if (!ParseFilename(file, texture.get())) {
            continue;
        }
        if (texture->file_format == CustomFileFormat::KTX && !ktx_mip_mappings.empty() &&
            file.physicalName.starts_with(load_path)) {
            const auto relative_path =
                NormalizePackPath(std::string_view{file.physicalName}.substr(load_path.size()));
            const auto entry = ktx_mip_mappings.find(relative_path);
            if (entry != ktx_mip_mappings.end()) {
                // Use the bounded reader for level zero of a mapped chain as well.
                texture->ktx_mip = 0;
                auto& levels = entry->second;
                if (levels[0].empty()) {
                    texture->hashes.clear();
                }
                for (const u64 hash : levels[0]) {
                    if (std::find(texture->hashes.begin(), texture->hashes.end(), hash) ==
                        texture->hashes.end()) {
                        texture->hashes.push_back(hash);
                    }
                }
                for (u32 level = 1; level < levels.size(); ++level) {
                    if (levels[level].empty()) {
                        continue;
                    }
                    auto mip = std::make_unique<CustomTexture>(image_interface);
                    mip->path = texture->path;
                    mip->file_format = texture->file_format;
                    mip->type = texture->type;
                    mip->ktx_mip = level;
                    mip->hashes = std::move(levels[level]);
                    register_texture(std::move(mip));
                }
                ktx_mip_mappings.erase(entry);
            }
        }
        if (texture->IsParsed()) {
            register_texture(std::move(texture));
        }
    }
    for (const auto& entry : ktx_mip_mappings) {
        LOG_ERROR(Render, "KTX file {} referenced by pack.json was not found", entry.first);
    }
    ktx_mip_mappings.clear();
    textures_loaded = true;
}

bool CustomTexManager::ParseFilename(const FileUtil::FSTEntry& file, CustomTexture* texture) {
    auto parts = Common::SplitString(file.virtualName, '.');
    if (parts.size() > 3) {
        LOG_ERROR(Render, "Invalid filename {}, ignoring", file.virtualName);
        return false;
    }
    // The last string should always be the file extension.
    const CustomFileFormat file_format = MakeFileFormat(parts.back());
    if (file_format == CustomFileFormat::None) {
        return false;
    }
    if (file_format == CustomFileFormat::DDS && skip_mipmap) {
        LOG_ERROR(Render, "Mipmap skip is incompatible with DDS textures, skipping!");
        return false;
    }
    texture->file_format = file_format;
    parts.pop_back();

    // This means the texture is a material type other than color.
    texture->type = MapType::Color;
    if (parts.size() > 1) {
        texture->type = MakeMapType(parts.back());
        parts.pop_back();
    }

    // First look if this file is mapped to any number of hashes.
    std::vector<u64>& hashes = texture->hashes;
    const auto it = path_to_hash_map.find(file.virtualName);
    if (it != path_to_hash_map.end()) {
        hashes = it->second;
    }

    // It's also possible for pack creators to retain the default texture name
    // still map the texture to another hash. Support that as well.
    u32 width;
    u32 height;
    u32 format;
    unsigned long long hash{};
    const bool is_parsed = std::sscanf(parts.back().c_str(), "tex1_%ux%u_%llX_%u", &width, &height,
                                       &hash, &format) == 4;
    const bool is_mapped =
        !hashes.empty() && std::find(hashes.begin(), hashes.end(), hash) != hashes.end();
    if (is_parsed && !is_mapped) {
        hashes.push_back(hash);
    }

    texture->path = file.physicalName;
    return true;
}

void CustomTexManager::PrepareDumping(u64 title_id) {
    // If a pack exists in the load folder that uses the old hash, dump textures using the old hash.
    // This occurs either if a configuration file doesn't exist or that file sets the old hash.
    const std::string load_path =
        fmt::format("{}textures/{:016X}/", GetUserPath(FileUtil::UserPath::LoadDir), title_id);
    if (FileUtil::Exists(load_path) && !ReadConfig(title_id, true)) {
        use_new_hash = false;
    }

    // Write template config file
    const std::string dump_path =
        fmt::format("{}textures/{:016X}/", GetUserPath(FileUtil::UserPath::DumpDir), title_id);
    const std::string pack_config = dump_path + "pack.json";
    if (FileUtil::Exists(pack_config)) {
        return;
    }

    nlohmann::ordered_json json;
    json["author"] = "citra";
    json["version"] = "1.0.0";
    json["description"] = "A graphics pack";

    auto& options = json["options"];
    options["skip_mipmap"] = false;
    options["flip_png_files"] = true;
    options["use_new_hash"] = true;

    FileUtil::IOFile file{pack_config, "w"};
    const std::string output = json.dump(4);
    file.WriteString(output);
}

void CustomTexManager::PreloadTextures(const std::atomic_bool& stop_run,
                                       const VideoCore::DiskResourceLoadCallback& callback) {
    u64 size_sum = 0;
    std::size_t preloaded = 0;
    const u64 sys_mem = Common::GetMemInfo().total_physical_memory;
    const u64 recommended_min_mem = 2_GiB;

    // keep 2GiB memory for system stability if system RAM is 4GiB+ - use half of memory in other
    // cases
    const u64 max_mem =
        (sys_mem / 2 < recommended_min_mem) ? (sys_mem / 2) : (sys_mem - recommended_min_mem);

    workers->QueueWork([&]() {
        for (auto& [hash, material] : material_map) {
            if (size_sum > max_mem) {
                LOG_WARNING(Render, "Aborting texture preload due to insufficient memory");
                return;
            }
            if (stop_run) {
                return;
            }
            material->LoadFromDisk(flip_png_files);
            size_sum += material->size;
            if (callback) {
                callback(VideoCore::LoadCallbackStage::Preload, preloaded, custom_textures.size(),
                         "");
            }
            preloaded++;
        }
    });
    workers->WaitForRequests();
    async_custom_loading = false;
}

void CustomTexManager::DumpTexture(const SurfaceParams& params, u32 level, std::span<u8> data,
                                   u64 data_hash) {
    const u64 program_id = system.Kernel().GetCurrentProcess()->codeset->program_id;
    const u32 data_size = static_cast<u32>(data.size());
    const u32 width = params.width;
    const u32 height = params.height;
    const PixelFormat format = params.pixel_format;

    std::string dump_path = fmt::format(
        "{}textures/{:016X}/", FileUtil::GetUserPath(FileUtil::UserPath::DumpDir), program_id);
    if (!FileUtil::CreateFullPath(dump_path)) {
        LOG_ERROR(Render, "Unable to create {}", dump_path);
        return;
    }

    dump_path +=
        fmt::format("tex1_{}x{}_{:016X}_{}_mip{}.png", width, height, data_hash, format, level);
    if (dumped_textures.contains(data_hash) || FileUtil::Exists(dump_path)) {
        return;
    }

    // Make sure the texture size is a power of 2.
    // If not, the surface is probably a framebuffer
    if (!IsPow2(width) || !IsPow2(height)) {
        LOG_WARNING(Render, "Not dumping {:016X} because size isn't a power of 2 ({}x{})",
                    data_hash, width, height);
        return;
    }

    const u32 decoded_size = width * height * 4;
    std::vector<u8> pixels(data_size + decoded_size);
    std::memcpy(pixels.data(), data.data(), data_size);

    auto dump = [this, width, height, params, data_size, decoded_size, pixels = std::move(pixels),
                 dump_path = std::move(dump_path)]() mutable {
        const std::span encoded = std::span{pixels}.first(data_size);
        const std::span decoded = std::span{pixels}.last(decoded_size);
        DecodeTexture(params, params.addr, params.end, encoded, decoded,
                      params.type == SurfaceType::Color);
        Common::FlipRGBA8Texture(decoded, width, height);
        image_interface.EncodePNG(dump_path, width, height, decoded);
    };
    if (!workers) {
        CreateWorkers();
    }
    workers->QueueWork(std::move(dump));
    dumped_textures.insert(data_hash);
}

Material* CustomTexManager::GetMaterial(u64 data_hash) {
    const auto it = material_map.find(data_hash);
    if (it == material_map.end()) {
        LOG_WARNING(Render, "Unable to find replacement for surface with hash {:016X}", data_hash);
        return nullptr;
    }
    return it->second.get();
}

bool CustomTexManager::Decode(const void* owner, Material* material,
                              std::function<CustomUploadResult()>&& upload) {
    if (!async_custom_loading) {
        material->LoadFromDisk(flip_png_files);
        return material->IsDecoded() && upload() == CustomUploadResult::Uploaded;
    }
    if (material->IsFailed()) {
        return false;
    }
    if (material->IsUnloaded()) {
        material->state = DecodeState::Pending;
        workers->QueueWork([material, this] { material->LoadFromDisk(flip_png_files); });
    }
    async_uploads.push_back({
        .owner = owner,
        .material = material,
        .func = std::move(upload),
    });
    return false;
}

void CustomTexManager::CancelUploads(const void* owner) {
    async_uploads.remove_if([owner](const AsyncUpload& upload) { return upload.owner == owner; });
}

bool CustomTexManager::ReadConfig(u64 title_id, bool options_only) {
    const std::string load_path =
        fmt::format("{}textures/{:016X}/", GetUserPath(FileUtil::UserPath::LoadDir), title_id);
    if (!FileUtil::Exists(load_path)) {
        FileUtil::CreateFullPath(load_path);
    }

    const std::string config_path = load_path + "pack.json";
    FileUtil::IOFile config_file{config_path, "r"};
    if (!config_file.IsOpen()) {
        LOG_INFO(Render, "Unable to find pack config file, using legacy defaults");
        return false;
    }
    std::string config(config_file.GetSize(), '\0');
    const std::size_t read_size = config_file.ReadBytes(config.data(), config.size());
    if (!read_size) {
        return false;
    }

    const auto json = nlohmann::json::parse(config, nullptr, false, true);
    const auto options_it = json.find("options");
    if (options_it == json.end() || !options_it->is_object() ||
        !options_it->contains("skip_mipmap") || !(*options_it)["skip_mipmap"].is_boolean() ||
        !options_it->contains("flip_png_files") || !(*options_it)["flip_png_files"].is_boolean() ||
        !options_it->contains("use_new_hash") || !(*options_it)["use_new_hash"].is_boolean()) {
        LOG_ERROR(Render, "Invalid texture options in {}", config_path);
        return false;
    }
    const auto& options = *options_it;
    skip_mipmap = options["skip_mipmap"].get<bool>();
    flip_png_files = options["flip_png_files"].get<bool>();
    use_new_hash = options["use_new_hash"].get<bool>();

    if (options_only) {
        return true;
    }

    const auto chains = json.find("ktx_mipmaps");
    if (chains != json.end() && chains->is_object()) {
        if (skip_mipmap && !chains->empty()) {
            LOG_ERROR(Render, "ktx_mipmaps requires skip_mipmap to be false");
        } else {
            for (const auto& chain : chains->items()) {
                const auto& key = chain.key();
                if (key.starts_with('/') || key.starts_with('\\') ||
                    (key.size() >= 2 && key[1] == ':')) {
                    LOG_ERROR(Render, "KTX mip mapping requires a relative path: {}", key);
                    continue;
                }
                auto file = NormalizePackPath(key);
                const auto& levels = chain.value();
                if (!file.ends_with(".ktx") || !levels.is_array() || levels.empty() ||
                    levels.size() > std::numeric_limits<u32>::digits) {
                    LOG_ERROR(Render, "Invalid KTX mip mapping for {}", key);
                    continue;
                }
                std::vector<std::vector<u64>> mapped_levels(levels.size());
                for (std::size_t mip = 0; mip < levels.size(); ++mip) {
                    const auto parse = [&](const nlohmann::json& value) {
                        if (value.is_string()) {
                            if (const auto hash =
                                    ParseTextureHash(value.get_ref<const std::string&>())) {
                                mapped_levels[mip].push_back(*hash);
                                return;
                            }
                        }
                        LOG_ERROR(Render, "Invalid hash for KTX mip {} in {}", mip, file);
                    };
                    const auto& value = levels[mip];
                    if (value.is_array()) {
                        for (const auto& hash : value) {
                            parse(hash);
                        }
                    } else if (!value.is_null()) {
                        parse(value);
                    }
                }
                if (!ktx_mip_mappings.try_emplace(std::move(file), std::move(mapped_levels)).second) {
                    LOG_ERROR(Render, "Duplicate KTX mip mapping for {}", key);
                }
            }
        }
    }

    const auto textures = json.find("textures");
    if (textures == json.end() || !textures->is_object()) {
        return true;
    }
    for (const auto& material : textures->items()) {
        const auto& key = material.key();
        const auto hash = ParseTextureHash(key);
        if (!hash) {
            LOG_ERROR(Render, "Key {} is invalid, skipping", key);
            continue;
        }
        const auto parse = [&](const nlohmann::json& value) {
            if (value.is_string()) {
                const std::string filename{
                    FileUtil::GetFilename(value.get_ref<const std::string&>())};
                path_to_hash_map[filename].push_back(*hash);
                return;
            }
            LOG_ERROR(Render, "Material with key {} has an invalid texture mapping", key);
        };
        const auto& value = material.value();
        if (value.is_array()) {
            for (const auto& file : value) {
                parse(file);
            }
        } else {
            parse(value);
        }
    }
    return true;
}

std::vector<FileUtil::FSTEntry> CustomTexManager::GetTextures(const std::string& load_path) {
    if (!FileUtil::Exists(load_path)) {
        FileUtil::CreateFullPath(load_path);
    }

    FileUtil::FSTEntry texture_dir;
    std::vector<FileUtil::FSTEntry> textures;
    FileUtil::ScanDirectoryTree(load_path, texture_dir, 64);
    FileUtil::GetAllFilesFromNestedEntries(texture_dir, textures);
    return textures;
}

void CustomTexManager::CreateWorkers() {
    const std::size_t num_workers = std::max(std::thread::hardware_concurrency(), 2U) >> 1;
    workers = std::make_unique<Common::ThreadWorker>(num_workers, "Custom textures");
}

} // namespace VideoCore
