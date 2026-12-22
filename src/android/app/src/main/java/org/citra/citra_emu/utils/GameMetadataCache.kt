// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

package org.citra.citra_emu.utils

import android.content.Context
import androidx.preference.PreferenceManager
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.json.Json
import org.citra.citra_emu.CitraApplication
import org.citra.citra_emu.model.Game

/**
 * Compact binary metadata cache for scanned ROMs and installed titles.
 *
 * Stored in `context.cacheDir` (instead of multi-megabyte JSON inside `SharedPreferences`)
 * and keyed by stable document/title identity plus `(size, lastModified, updateStamp)` so
 * startup and library reloads only parse newly added or modified files via JNI.
 */
object GameMetadataCache {
    private const val CACHE_FILENAME = "game_metadata_cache_v2.bin"
    private const val MAGIC = 0x415A4743 // "AZGC"
    private const val VERSION = 2
    private const val MAX_ENTRIES = 10000
    private const val MAX_ICON_INTS = 65536

    data class Entry(
        val key: String,
        val size: Long,
        val lastModified: Long,
        val updateStamp: Long,
        val game: Game
    )

    private val lock = Any()

    @Volatile
    private var loaded = false

    @Volatile
    private var entries: Map<String, Entry> = emptyMap()

    private fun cacheFile(context: Context): File = File(context.cacheDir, CACHE_FILENAME)

    fun loadEntries(context: Context = CitraApplication.appContext): Map<String, Entry> {
        if (loaded) {
            return entries
        }
        synchronized(lock) {
            if (loaded) {
                return entries
            }
            val fromDisk = readBinary(cacheFile(context))
            entries = fromDisk ?: emptyMap()
            loaded = true
            return entries
        }
    }

    /**
     * Loads cached games for instant startup display, falling back to legacy `SharedPreferences`
     * `KEY_GAMES` once if the binary cache has not been populated yet.
     */
    fun loadInitialGames(context: Context = CitraApplication.appContext): List<Game> {
        val cached = loadEntries(context)
        if (cached.isNotEmpty()) {
            val result = ArrayList<Game>(cached.size)
            val seenTitleIds = HashSet<Long>(cached.size)
            for (entry in cached.values) {
                val game = entry.game
                if (game.isInstalled || game.titleId == 0L || seenTitleIds.add(game.titleId)) {
                    result.add(game)
                }
            }
            return result
        }
        // One-time fallback to legacy SharedPreferences cache before first v2 scan writes it.
        val prefs = PreferenceManager.getDefaultSharedPreferences(context)
        val stored = prefs.getStringSet(GameHelper.KEY_GAMES, emptySet()) ?: return emptyList()
        if (stored.isEmpty()) {
            return emptyList()
        }
        val legacy = ArrayList<Game>(stored.size)
        for (raw in stored) {
            try {
                legacy.add(Json.decodeFromString<Game>(raw))
            } catch (_: Exception) {
                // Skip malformed legacy entry
            }
        }
        return legacy
    }

    /**
     * Returns whether a cached [Entry] matches a live scanned file's fingerprint and can be reused
     * without re-opening the ROM in JNI.
     */
    fun canReuse(
        entry: Entry?,
        size: Long,
        lastModified: Long,
        updateStamp: Long,
        expectedFilename: String,
        expectedInstalled: Boolean,
        expectedUriString: String?,
        isGooglePlayBuild: Boolean
    ): Boolean {
        if (entry == null) return false
        if (size <= 0L || lastModified <= 0L) return false
        if (entry.size != size || entry.lastModified != lastModified) return false
        if (entry.updateStamp != updateStamp) return false
        val game = entry.game
        if (!game.valid) return false
        if (game.isInstalled != expectedInstalled) return false
        if (game.filename != expectedFilename) return false
        if (!expectedInstalled) {
            if (isGooglePlayBuild) {
                if (expectedUriString != null && game.path != expectedUriString) return false
            } else {
                // Vanilla builds store native paths prefixed with '!'
                if (!game.path.startsWith("!") || game.path.length <= 1) return false
            }
        }
        return true
    }

    /**
     * Persists [newEntries] atomically if anything changed since the last cached snapshot.
     * Also clears the legacy bloated `SharedPreferences` `KEY_GAMES` entry once persisted.
     */
    fun saveIfChanged(
        newEntries: Map<String, Entry>,
        context: Context = CitraApplication.appContext
    ): Boolean {
        synchronized(lock) {
            val previous = if (loaded) entries else (readBinary(cacheFile(context)) ?: emptyMap())
            val changed = !entriesEqual(previous, newEntries) || !cacheFile(context).exists()
            entries = newEntries
            loaded = true
            if (!changed) {
                return false
            }
            writeBinary(cacheFile(context), newEntries)
            // Remove legacy multi-MB SharedPreferences XML blob once the binary cache exists.
            val prefs = PreferenceManager.getDefaultSharedPreferences(context)
            if (prefs.contains(GameHelper.KEY_GAMES)) {
                prefs.edit().remove(GameHelper.KEY_GAMES).apply()
            }
            return true
        }
    }

    private fun entriesEqual(a: Map<String, Entry>, b: Map<String, Entry>): Boolean {
        if (a.size != b.size) return false
        for ((key, entryA) in a) {
            val entryB = b[key] ?: return false
            if (entryA.size != entryB.size ||
                entryA.lastModified != entryB.lastModified ||
                entryA.updateStamp != entryB.updateStamp ||
                entryA.game.path != entryB.game.path ||
                entryA.game.title != entryB.game.title ||
                entryA.game.description != entryB.game.description ||
                entryA.game.company != entryB.game.company ||
                entryA.game.regions != entryB.game.regions ||
                entryA.game.titleId != entryB.game.titleId ||
                entryA.game.mediaType != entryB.game.mediaType ||
                entryA.game.filename != entryB.game.filename ||
                entryA.game.fileType != entryB.game.fileType ||
                entryA.game.isCompressed != entryB.game.isCompressed ||
                entryA.game.isInstalled != entryB.game.isInstalled ||
                entryA.game.isSystemTitle != entryB.game.isSystemTitle ||
                entryA.game.isVisibleSystemTitle != entryB.game.isVisibleSystemTitle ||
                entryA.game.isInsertable != entryB.game.isInsertable ||
                entryA.game.valid != entryB.game.valid ||
                !entryA.game.icon.contentEquals(entryB.game.icon)
            ) {
                return false
            }
        }
        return true
    }

    private fun readBinary(file: File): Map<String, Entry>? {
        if (!file.exists() || !file.isFile) {
            return null
        }
        return try {
            DataInputStream(BufferedInputStream(FileInputStream(file), 32768)).use { input ->
                val magic = input.readInt()
                val version = input.readInt()
                val googlePlay = input.readBoolean()
                if (magic != MAGIC ||
                    version != VERSION ||
                    googlePlay != BuildUtil.isGooglePlayBuild
                ) {
                    return null
                }
                val count = input.readInt()
                if (count < 0 || count > MAX_ENTRIES) {
                    return null
                }
                val map = LinkedHashMap<String, Entry>(count)
                for (i in 0 until count) {
                    val key = input.readUTF()
                    val size = input.readLong()
                    val lastModified = input.readLong()
                    val updateStamp = input.readLong()

                    val valid = input.readBoolean()
                    val title = input.readUTF()
                    val description = input.readUTF()
                    val path = input.readUTF()
                    val titleId = input.readLong()
                    val mediaTypeVal = input.readInt()
                    val mediaType = Game.MediaType.fromInt(mediaTypeVal) ?: Game.MediaType.GAME_CARD
                    val company = input.readUTF()
                    val regions = input.readUTF()
                    val isInstalled = input.readBoolean()
                    val isSystemTitle = input.readBoolean()
                    val isVisibleSystemTitle = input.readBoolean()
                    val isInsertable = input.readBoolean()
                    val iconLen = input.readInt()
                    if (iconLen < -1 || iconLen > MAX_ICON_INTS) {
                        return null
                    }
                    val icon = if (iconLen < 0) {
                        null
                    } else {
                        IntArray(iconLen) { input.readInt() }
                    }
                    val fileType = input.readUTF()
                    val isCompressed = input.readBoolean()
                    val filename = input.readUTF()

                    val game = Game(
                        valid = valid,
                        title = title,
                        description = description,
                        path = path,
                        titleId = titleId,
                        mediaType = mediaType,
                        company = company,
                        regions = regions,
                        isInstalled = isInstalled,
                        isSystemTitle = isSystemTitle,
                        isVisibleSystemTitle = isVisibleSystemTitle,
                        isInsertable = isInsertable,
                        icon = icon,
                        fileType = fileType,
                        isCompressed = isCompressed,
                        filename = filename
                    )
                    map[key] = Entry(key, size, lastModified, updateStamp, game)
                }
                map
            }
        } catch (e: Exception) {
            Log.warning("[GameMetadataCache] Failed to read cache, will rebuild: ${e.message}")
            null
        }
    }

    private fun writeBinary(file: File, map: Map<String, Entry>) {
        val tmp = File(file.parentFile, "$CACHE_FILENAME.tmp")
        try {
            DataOutputStream(BufferedOutputStream(FileOutputStream(tmp), 32768)).use { out ->
                out.writeInt(MAGIC)
                out.writeInt(VERSION)
                out.writeBoolean(BuildUtil.isGooglePlayBuild)
                out.writeInt(map.size)
                for (entry in map.values) {
                    val g = entry.game
                    out.writeUTF(entry.key)
                    out.writeLong(entry.size)
                    out.writeLong(entry.lastModified)
                    out.writeLong(entry.updateStamp)

                    out.writeBoolean(g.valid)
                    out.writeUTF(g.title)
                    out.writeUTF(g.description)
                    out.writeUTF(g.path)
                    out.writeLong(g.titleId)
                    out.writeInt(g.mediaType.value)
                    out.writeUTF(g.company)
                    out.writeUTF(g.regions)
                    out.writeBoolean(g.isInstalled)
                    out.writeBoolean(g.isSystemTitle)
                    out.writeBoolean(g.isVisibleSystemTitle)
                    out.writeBoolean(g.isInsertable)
                    val icon = g.icon
                    if (icon == null) {
                        out.writeInt(-1)
                    } else {
                        out.writeInt(icon.size)
                        for (px in icon) {
                            out.writeInt(px)
                        }
                    }
                    out.writeUTF(g.fileType)
                    out.writeBoolean(g.isCompressed)
                    out.writeUTF(g.filename)
                }
                out.flush()
            }
            if (!tmp.renameTo(file)) {
                tmp.copyTo(file, overwrite = true)
                tmp.delete()
            }
        } catch (e: Exception) {
            Log.warning("[GameMetadataCache] Failed to write cache: ${e.message}")
            tmp.delete()
        }
    }
}
