// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

package org.citra.citra_emu.utils

import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.net.Uri
import android.os.SystemClock
import androidx.core.net.toUri
import androidx.core.os.BundleCompat
import androidx.preference.PreferenceManager
import java.io.File
import org.citra.citra_emu.CitraApplication
import org.citra.citra_emu.NativeLibrary
import org.citra.citra_emu.R
import org.citra.citra_emu.model.CheapDocument
import org.citra.citra_emu.model.Game
import org.citra.citra_emu.model.GameInfo

object GameHelper {
    const val KEY_GAMES = "Games"

    /** Set in the ID of a system title made for the New 3DS */
    private const val NEW_3DS_TITLE_ID_FLAG = 0x20000000L

    private const val UPDATE_TITLES_REL_PATH =
        "sdmc/Nintendo 3DS/00000000000000000000000000000000/" +
            "00000000000000000000000000000000/title/0004000e"

    // Since the game val in GetGame is tied to the JNI we need to cache the game list in order to use it elsewhere
    @Volatile
    var cachedGameList = mutableListOf<Game>()

    private val scanLock = Any()
    private lateinit var preferences: SharedPreferences

    fun getGames(): List<Game> = synchronized(scanLock) {
        val startMs = SystemClock.elapsedRealtime()
        val games = mutableListOf<Game>()
        val context = CitraApplication.appContext
        preferences = PreferenceManager.getDefaultSharedPreferences(context)

        val previousCache = GameMetadataCache.loadEntries(context)
        val nextCache = LinkedHashMap<String, GameMetadataCache.Entry>()
        val updateStamps = collectInstalledUpdateStamps()
        val userRawRoot = DirectoryInitialization.userRootRawDir()

        var cacheHits = 0
        var parsedCount = 0

        val found = mutableSetOf<String>()
        val seenTitleIds = mutableSetOf<Long>()
        GameFolders.folders.forEach {
            addGamesRecursive(
                games = games,
                found = found,
                seenTitleIds = seenTitleIds,
                files = FileUtil.listFiles(it),
                depth = 3,
                previousCache = previousCache,
                nextCache = nextCache,
                updateStamps = updateStamps,
                onHit = { cacheHits++ },
                onParsed = { parsedCount++ }
            )
        }

        NativeLibrary.getInstalledGamePaths().forEach { installed ->
            val key = "installed:${installed.mediaType.value}:${installed.path}"
            val rawFile = when {
                installed.path.startsWith("/") && File(installed.path).isFile -> {
                    File(installed.path)
                }

                userRawRoot != null -> File(userRawRoot, installed.path.removePrefix("/"))

                else -> null
            }
            val isRawFile = rawFile != null && rawFile.isFile
            val size = if (isRawFile) rawFile.length() else -1L
            val lastModified = if (isRawFile) rawFile.lastModified() else -1L
            val filename = installed.path.substringAfterLast('/')
            val existing = previousCache[key]
            val updateStamp =
                existing?.game?.titleId?.let { updateStampFor(it, updateStamps) } ?: 0L

            val game = if (GameMetadataCache.canReuse(
                    entry = existing,
                    size = size,
                    lastModified = lastModified,
                    updateStamp = updateStamp,
                    expectedFilename = filename,
                    expectedInstalled = true,
                    expectedUriString = null,
                    isGooglePlayBuild = BuildUtil.isGooglePlayBuild
                )
            ) {
                cacheHits++
                existing!!.game
            } else {
                parsedCount++
                getGame(
                    uri = Uri.parse(installed.path),
                    isInstalled = true,
                    addedToLibrary = true,
                    mediaType = installed.mediaType,
                    knownFilename = filename
                )
            }
            games.add(game)
            if (size > 0L && lastModified > 0L) {
                nextCache[key] = GameMetadataCache.Entry(
                    key = key,
                    size = size,
                    lastModified = lastModified,
                    updateStamp = updateStampFor(game.titleId, updateStamps),
                    game = game
                )
            }
        }

        val removedCount = (previousCache.keys - nextCache.keys).size
        GameMetadataCache.saveIfChanged(nextCache, context)
        cachedGameList = games.toMutableList()

        val elapsedMs = SystemClock.elapsedRealtime() - startMs
        Log.info(
            "[GameHelper] Library scan: ${games.size} games " +
                "($cacheHits cached, $parsedCount parsed, $removedCount removed) in $elapsedMs ms"
        )
        return games.toList()
    }

    private fun updateStampFor(titleId: Long, updateStamps: Map<Long, Long>): Long {
        if (titleId == 0L) return 0L
        return updateStamps[titleId and 0xFFFFFFFFL] ?: 0L
    }

    /**
     * Collects a lightweight per-title fingerprint of installed game updates (`title/0004000e`)
     * so installing, updating, or removing a patch automatically invalidates that title's cached
     * icon/title metadata.
     */
    private fun collectInstalledUpdateStamps(): Map<Long, Long> {
        val root = DirectoryInitialization.userRootRawDir() ?: return emptyMap()
        val updatesDir = File(root, UPDATE_TITLES_REL_PATH)
        val children = updatesDir.listFiles() ?: return emptyMap()
        val stamps = HashMap<Long, Long>(children.size)
        for (titleDir in children) {
            if (!titleDir.isDirectory) continue
            val tidLow = titleDir.name.toLongOrNull(16) ?: continue
            val contentDir = File(titleDir, "content")
            val contentFiles = contentDir.listFiles() ?: continue
            var stamp = 17L
            for (f in contentFiles) {
                if (!f.isFile) continue
                stamp = stamp * 31L + f.name.hashCode()
                stamp = stamp * 31L + f.length()
                stamp = stamp * 31L + f.lastModified()
            }
            stamps[tidLow] = stamp
        }
        return stamps
    }

    private fun addGamesRecursive(
        games: MutableList<Game>,
        found: MutableSet<String>,
        seenTitleIds: MutableSet<Long>,
        files: Array<CheapDocument>,
        depth: Int,
        previousCache: Map<String, GameMetadataCache.Entry>,
        nextCache: MutableMap<String, GameMetadataCache.Entry>,
        updateStamps: Map<Long, Long>,
        onHit: () -> Unit,
        onParsed: () -> Unit
    ) {
        if (depth <= 0) {
            return
        }

        files.forEach { doc ->
            val filename = doc.filename
            if (filename.isEmpty() || filename.startsWith(".")) {
                return@forEach
            }
            if (doc.isDirectory) {
                addGamesRecursive(
                    games = games,
                    found = found,
                    seenTitleIds = seenTitleIds,
                    files = FileUtil.listFiles(doc.uri),
                    depth = depth - 1,
                    previousCache = previousCache,
                    nextCache = nextCache,
                    updateStamps = updateStamps,
                    onHit = onHit,
                    onParsed = onParsed
                )
            } else {
                // (Once, also where one of the folders lies within another or two folders hold copies)
                if (Game.extensions.contains(doc.extension)) {
                    val docKey = GameFolders.identify(doc.uri)
                    if (!found.add(docKey)) {
                        return@forEach
                    }

                    val existing = previousCache[docKey]
                    val updateStamp =
                        existing?.game?.titleId?.let { updateStampFor(it, updateStamps) } ?: 0L
                    val game = if (GameMetadataCache.canReuse(
                            entry = existing,
                            size = doc.size,
                            lastModified = doc.lastModified,
                            updateStamp = updateStamp,
                            expectedFilename = filename,
                            expectedInstalled = false,
                            expectedUriString = doc.uri.toString(),
                            isGooglePlayBuild = BuildUtil.isGooglePlayBuild
                        )
                    ) {
                        onHit()
                        existing!!.game
                    } else {
                        onParsed()
                        getGame(
                            uri = doc.uri,
                            isInstalled = false,
                            addedToLibrary = true,
                            mediaType = Game.MediaType.GAME_CARD,
                            knownFilename = filename
                        )
                    }

                    if (doc.size > 0L && doc.lastModified > 0L) {
                        nextCache[docKey] = GameMetadataCache.Entry(
                            key = docKey,
                            size = doc.size,
                            lastModified = doc.lastModified,
                            updateStamp = updateStampFor(game.titleId, updateStamps),
                            game = game
                        )
                    }

                    if (game.titleId == 0L || seenTitleIds.add(game.titleId)) {
                        games.add(game)
                    }
                }
            }
        }
    }

    fun getGame(
        uri: Uri,
        isInstalled: Boolean,
        addedToLibrary: Boolean,
        mediaType: Game.MediaType,
        knownFilename: String? = null
    ): Game {
        val filePath = uri.toString()
        var nativePath: String? = null
        var gameInfo: GameInfo?
        if (BuildUtil.isGooglePlayBuild || FileUtil.isNativePath(filePath) ||
            filePath.startsWith("!")
        ) {
            gameInfo = GameInfo(filePath)
        } else {
            nativePath = if (uri.scheme == "fd") {
                uri.toString()
            } else {
                "!" + NativeLibrary.getNativePath(uri)
            }
            gameInfo = GameInfo(nativePath)
        }

        val valid = gameInfo.isValid()
        if (!valid) {
            gameInfo = null
        }

        val isEncrypted = gameInfo?.isEncrypted() == true
        val resolvedFilename = knownFilename ?: if (FileUtil.isNativePath(filePath)) {
            CitraApplication.documentsTree.getFilename(filePath)
        } else {
            FileUtil.getFilename(Uri.parse(filePath))
        }

        val newGame = Game(
            valid,
            (
                gameInfo?.getTitle() ?: resolvedFilename
                ).replace("[\\t\\n\\r]+".toRegex(), " "),
            filePath.replace("\n", " "),
            // TODO: This next line can be deduplicated but I don't want to right now -OS
            if (BuildUtil.isGooglePlayBuild || FileUtil.isNativePath(filePath) ||
                filePath.startsWith("!")
            ) {
                filePath
            } else {
                nativePath!!
            },
            gameInfo?.getTitleID() ?: 0,
            mediaType,
            gameInfo?.getCompany() ?: "",
            if (isEncrypted) {
                CitraApplication.appContext.getString(R.string.unsupported_encrypted)
            } else {
                gameInfo?.getRegions()
                    ?: ""
            },
            isInstalled,
            gameInfo?.isSystemTitle() ?: false,
            gameInfo?.getIsVisibleSystemTitle() ?: false,
            gameInfo?.getIsInsertable() ?: false,
            gameInfo?.getIcon(),
            gameInfo?.getFileType() ?: "",
            gameInfo?.getFileType()?.contains("(Z)") ?: false,
            resolvedFilename
        )

        if (addedToLibrary) {
            val prefs = if (::preferences.isInitialized) {
                preferences
            } else {
                PreferenceManager.getDefaultSharedPreferences(CitraApplication.appContext)
            }
            val addedTime = prefs.getLong(newGame.keyAddedToLibraryTime, 0L)
            if (addedTime == 0L) {
                prefs.edit()
                    .putLong(newGame.keyAddedToLibraryTime, System.currentTimeMillis())
                    .apply()
            }
        }

        return newGame
    }

    /**
     * Takes out what the library would show twice: the file of a title that is installed as well,
     * and, of a system title installed for both console models, the version for the other one (as
     * the HOME Menu's list does, see RemoveOtherModelVersions).
     *
     * Versions for other regions are titles of their own, with IDs of their own, and stay.
     */
    fun withoutDuplicates(games: List<Game>, isNew3ds: Boolean): List<Game> {
        val installed = games.filter { it.isInstalled && it.valid && it.titleId != 0L }
            .mapTo(HashSet()) { it.titleId }
        return games.filterNot {
            if (it.isInstalled) {
                val isForNew3ds = (it.titleId and NEW_3DS_TITLE_ID_FLAG) != 0L
                it.isSystemTitle && isForNew3ds != isNew3ds &&
                    installed.contains(it.titleId xor NEW_3DS_TITLE_ID_FLAG)
            } else {
                installed.contains(it.titleId)
            }
        }
    }

    fun getGameFromIntent(context: Context, intent: Intent): Game? {
        val parcelable = try {
            intent.extras?.let { BundleCompat.getParcelable(it, "game", Game::class.java) }
        } catch (e: Exception) {
            Log.error("[GameHelper] Failed to retrieve game data: ${e.message}")
            null
        }
        if (parcelable != null) return parcelable

        val uri = getLaunchUri(intent) ?: return null
        return try {
            if (BuildUtil.isGooglePlayBuild || uri.toString().startsWith("!")) {
                getGame(
                    uri,
                    isInstalled = false,
                    addedToLibrary = false,
                    mediaType = Game.MediaType.GAME_CARD
                )
            } else {
                context.contentResolver.openFileDescriptor(uri, "r")?.use { fd ->
                    getGame(
                        "fd://${fd.fd}".toUri(),
                        isInstalled = false,
                        addedToLibrary = false,
                        mediaType = Game.MediaType.GAME_CARD
                    )
                }
            }
        } catch (e: Exception) {
            Log.error("[GameHelper] Failed to resolve game from intent: ${e.message}")
            null
        }
    }

    fun getLaunchUri(intent: Intent): Uri? = try {
        val game = intent.extras?.let { extras ->
            BundleCompat.getParcelable(extras, "game", Game::class.java)
        }
        if (game != null) {
            game.launchIntent.data
        } else {
            intent.data ?: intent.getStringExtra("SelectedGame")?.toUri()
        }
    } catch (e: Exception) {
        Log.error("[GameHelper] Failed to parse URI from intent: ${e.message}")
        null
    }
}
