# Azahar RF

**Azahar RF is an experimental fork of Azahar, the Nintendo 3DS emulator. It targets Adreno GPUs only.**

- **Adreno only:** it is made for Android devices with a Qualcomm Adreno GPU. Other GPUs are neither supported nor tested.
- **Experimental:** expect bugs, and things that change from one build to the next.
- **Not an official Azahar release:** please don't report problems with it to the Azahar project.

Builds are on the [Releases](https://github.com/rfandango/azahar-rf/releases) page. They come with a Vulkan driver for Adreno GPUs, based on Mesa's Turnip, and install next to Azahar.

## Custom textures with KTX1 mipmaps

Add `ktx_mipmaps` to `pack.json` in the game's texture directory. Each path is relative to that directory, and each array index selects a mip level in the KTX file. For each level, supply a hexadecimal hash of an original game texture, an array of hashes that share the same replacement, or `null` to skip that level. Set `skip_mipmap` to `false` and keep the texture pack's existing `use_new_hash` setting.

```json
{
  "options": { "skip_mipmap": false, "use_new_hash": false, "flip_png_files": true },
  "ktx_mipmaps": {
    "environment/terrain.ktx": ["20082F9870422111", "A9F92A521A12B809"]
  }
}
```

Existing `textures` mappings and filename-based replacements still work. Use only one replacement per original texture hash and map type.

*Azahar RF is not affiliated with or endorsed by Nintendo or the Azahar project.*
