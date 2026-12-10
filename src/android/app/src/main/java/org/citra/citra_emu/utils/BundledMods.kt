// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

package org.citra.citra_emu.utils

import android.app.Activity
import android.content.Context
import android.os.Build
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import org.citra.citra_emu.BuildConfig
import org.citra.citra_emu.NativeLibrary
import org.citra.citra_emu.features.settings.model.BooleanSetting
import org.citra.citra_emu.features.settings.model.CitraSettings
import org.citra.citra_emu.features.settings.model.StringSetting

/**
 * The app's built-in mods: patches that come in the APK (assets/bundled_mods, one folder a title
 * and one a mod in it: mod.ini and, for most, code.ips). They are unpacked to the app's own storage
 * for the core, which puts the ones ticked for a game on its Mods screen into the game when it
 * starts, if they fit the game's version (FileSys::BundledMods). The game's setting names them
 * joined by '+' ("fps60+freecam"): at most one frame-rate mod, and any add-ons.
 */
object BundledMods {
    private const val ASSETS = "bundled_mods"
    private val modsCache = ConcurrentHashMap<String, List<Mod>>()

    data class Mod(
        /** The folder's name: what the game's settings keep as its choice */
        val id: String,
        val name: String,
        /** The frame rate it gives */
        val fps: Int,
        /** The emulated display's rate it needs, in multiples of 60 Hz */
        val refresh: Int,
        /** Which release of the game it is for */
        val version: String,
        val description: String,
        /**
         * An add-on (the free camera): ticked on its own, with or without a frame-rate mod. The
         * others are frame-rate mods, of which a game has one at a time.
         */
        val addon: Boolean,
        /** Companion add-on for the 16:9 Top Screen setting (mod.ini "wide = 1") */
        val wide: Boolean,
        /** Whose work or research it builds on, shown with it */
        val credit: String,
        /** All exheader SHA-256 hashes (primary + variants) this mod supports */
        val exheaderHashes: Set<String> = emptySet(),
        /** Maps supported exheader SHA-256 hash -> IPS asset filename ("" if none) */
        val variantIpsFiles: Map<String, String> = emptyMap()
    )

    /**
     * Unpacks the mods (again only after the app is installed or updated) and tells the core where.
     * The stamp is the version code and the install's time: a build installed over another with the
     * same version code brings its own mods too.
     */
    fun install(context: Context) {
        val root = File(context.filesDir, ASSETS)
        val stamp = File(root, ".version")
        val installed = try {
            context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
        } catch (_: Exception) {
            0L
        }
        val version = "${BuildConfig.VERSION_CODE}/$installed"
        try {
            if (!stamp.exists() || stamp.readText() != version) {
                root.deleteRecursively()
                copyAssets(context, ASSETS, root)
                root.mkdirs()
                stamp.writeText(version)
            }
        } catch (e: Exception) {
            Log.error("[BundledMods] Could not unpack the built-in mods: ${e.message}")
        }
        NativeLibrary.setBundledModsRoot(root.absolutePath)
    }

    private fun copyAssets(context: Context, path: String, to: File) {
        val children = context.assets.list(path) ?: return
        if (children.isEmpty()) {
            to.parentFile?.mkdirs()
            context.assets.open(path).use { input ->
                to.outputStream().use { output -> input.copyTo(output) }
            }
            return
        }
        to.mkdirs()
        for (child in children) {
            copyAssets(context, "$path/$child", File(to, child))
        }
    }

    /** The mods there are for a game, slowest frame rate first */
    fun modsFor(context: Context, titleId: Long): List<Mod> =
        modsFor(context, String.format("%016X", titleId))

    /** The mods there are for a game (gameId: 16 hex digits), slowest frame rate first */
    fun modsFor(context: Context, gameId: String?): List<Mod> {
        if (gameId.isNullOrEmpty()) {
            return emptyList()
        }
        val key = gameId.uppercase()
        return modsCache.getOrPut(key) {
            val dir = "$ASSETS/$key"
            val ids = try {
                context.assets.list(dir) ?: emptyArray()
            } catch (_: Exception) {
                emptyArray()
            }
            ids.mapNotNull { id -> read(context, "$dir/$id/mod.ini", id) }.sortedBy { it.fps }
        }
    }

    /**
     * Keeps a game's 16:9 companion add-on(s) in FPS_MOD in sync with its per-game WIDE_TOP_SCREEN
     * override. When there is no per-game WIDE_TOP_SCREEN override, 16:9 add-on ids are removed
     * from FPS_MOD so the game cleanly follows the global 16:9 setting at boot.
     */
    fun syncWideMod(context: Context, settings: CitraSettings) {
        if (!settings.isPerApp()) {
            return
        }
        val mods = modsFor(context, settings.gameId)
        val wideIds = mods.filter { it.wide }.map { it.id }.toSet()
        if (wideIds.isEmpty()) {
            return
        }
        val current = if (settings.hasOverride(StringSetting.FPS_MOD)) {
            settings.get(StringSetting.FPS_MOD)
        } else {
            ""
        }
        val parts = current.split('+').filter { it.isNotEmpty() }
        val fps = parts.firstOrNull { part -> mods.any { it.id == part && !it.addon } } ?: ""
        val addons = parts.filter { part ->
            mods.any { it.id == part && it.addon && !it.wide }
        }.toMutableSet()
        if (settings.hasOverride(BooleanSetting.WIDE_TOP_SCREEN) &&
            settings.get(BooleanSetting.WIDE_TOP_SCREEN)
        ) {
            addons.addAll(wideIds)
        }
        val updated = (listOf(fps).filter { it.isNotEmpty() } + addons.sorted()).joinToString("+")
        if (updated.isEmpty()) {
            settings.clearOverride(StringSetting.FPS_MOD)
        } else {
            settings.setOverride(StringSetting.FPS_MOD, updated)
        }
    }

    /** The mods chosen for a game (gameId: 16 hex digits; value: the setting's, "fps60+freecam") */
    fun chosen(context: Context, gameId: String?, value: String): List<Mod> {
        if (gameId.isNullOrEmpty()) {
            return emptyList()
        }
        return value.split('+').filter { it.isNotEmpty() }.mapNotNull { id ->
            read(context, "$ASSETS/${gameId.uppercase()}/$id/mod.ini", id)
        }
    }

    /** Reads an IPS patch asset for a built-in mod, or null if absent. */
    fun ipsBytes(context: Context, gameId: String, modId: String, fileName: String): ByteArray? {
        if (fileName.isEmpty()) return null
        return try {
            context.assets.open("$ASSETS/${gameId.uppercase()}/$modId/$fileName").use {
                it.readBytes()
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun read(context: Context, path: String, id: String): Mod? {
        val lines = try {
            context.assets.open(path).bufferedReader().readLines()
        } catch (_: Exception) {
            return null
        }
        val values = mutableMapOf<String, String>()
        val hashes = mutableSetOf<String>()
        val variantIps = mutableMapOf<String, String>()
        for (raw in lines) {
            val cleaned = raw.substringBefore(';').substringBefore('#')
            if (!cleaned.contains('=')) continue
            val key = cleaned.substringBefore('=').trim()
            val value = cleaned.substringAfter('=').trim()
            if (key == "variant") {
                val parts = value.split(Regex("\\s+")).filter { it.isNotEmpty() }
                if (parts.size >= 2) {
                    val hash = parts[0].lowercase()
                    val ips = if (parts[1] == "-") "" else parts[1]
                    hashes.add(hash)
                    variantIps[hash] = ips
                }
            } else {
                values[key] = value
            }
        }
        val primaryHash = values["exheader"]?.lowercase().orEmpty()
        if (primaryHash.isNotEmpty()) {
            hashes.add(primaryHash)
            variantIps.putIfAbsent(primaryHash, "code.ips")
        }
        return Mod(
            id = id,
            name = values["name"] ?: id,
            fps = values["fps"]?.toIntOrNull() ?: 60,
            refresh = values["refresh"]?.toIntOrNull()?.coerceIn(1, 2) ?: 1,
            version = values["version"] ?: "",
            description = values["description"] ?: "",
            addon = (values["addon"] ?: "0") != "0",
            wide = (values["wide"] ?: "0") != "0",
            credit = values["credit"] ?: "",
            exheaderHashes = hashes,
            variantIpsFiles = variantIps
        )
    }

    /** Whether this screen can refresh at 120 Hz (what a mod with refresh 2 needs to be seen) */
    fun screenDoes120Hz(activity: Activity): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            return false
        }
        val modes = activity.display?.supportedModes ?: return false
        return modes.any { it.refreshRate >= 119f }
    }
}
