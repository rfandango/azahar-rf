// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

package org.citra.citra_emu.features.settings.utils

import android.content.Context
import android.net.Uri
import android.provider.DocumentsContract
import androidx.core.content.edit
import androidx.documentfile.provider.DocumentFile
import androidx.preference.PreferenceManager
import java.io.BufferedReader
import java.io.File
import java.io.FileInputStream
import java.io.FileNotFoundException
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.InputStreamReader
import java.io.OutputStream
import org.citra.citra_emu.CitraApplication
import org.citra.citra_emu.NativeLibrary
import org.citra.citra_emu.R
import org.citra.citra_emu.features.settings.model.AbstractSetting
import org.citra.citra_emu.features.settings.model.BooleanSetting
import org.citra.citra_emu.features.settings.model.CitraSettings
import org.citra.citra_emu.features.settings.model.FloatSetting
import org.citra.citra_emu.features.settings.model.InputMappingSetting
import org.citra.citra_emu.features.settings.model.IntListSetting
import org.citra.citra_emu.features.settings.model.IntSetting
import org.citra.citra_emu.features.settings.model.StringSetting
import org.citra.citra_emu.features.settings.ui.SettingsActivityView
import org.citra.citra_emu.utils.DirectoryInitialization
import org.citra.citra_emu.utils.DirectoryInitialization.userDirectory
import org.citra.citra_emu.utils.Log
import org.ini4j.Wini

/**
 * Contains static methods for interacting with .ini files in which settings are stored.
 */
object SettingsFile {
    const val FILE_NAME_CONFIG = "config"
    const val CUSTOM_DIR_NAME_CONFIG = "custom"

    private val allSettings: List<AbstractSetting<*>> by lazy {
        BooleanSetting.values().toList() +
            IntSetting.values().toList() +
            FloatSetting.values().toList() +
            StringSetting.values().toList() +
            IntListSetting.values().toList() +
            InputMappingSetting.values().toList()
    }

    private fun findSettingByKey(key: String): AbstractSetting<*>? =
        allSettings.firstOrNull { it.key == key }

    /**
     * Reads a given .ini file from disk and updates a instance of the Settings class appropriately
     *
     * @param ini          The ini file to load the settings from
     * @param settings     The Settings instance to edit
     * @param isCustomGame
     * @param view         The current view.
     * @return An Observable that emits a HashMap of the file's contents, then completes.
     */
    private fun openInput(ini: DocumentFile): InputStream? =
        if (ini.uri.scheme == "file") {
            ini.uri.path?.let { FileInputStream(File(it)) }
        } else {
            CitraApplication.appContext.contentResolver.openInputStream(ini.uri)
        }

    private fun openOutputTruncate(ini: DocumentFile): OutputStream? =
        if (ini.uri.scheme == "file") {
            ini.uri.path?.let { FileOutputStream(File(it), false) }
        } else {
            CitraApplication.appContext.contentResolver.openOutputStream(ini.uri, "wt")
        }

    fun readFile(
        ini: DocumentFile,
        settings: CitraSettings,
        isCustomGame: Boolean,
        view: SettingsActivityView?
    ) {
        var reader: BufferedReader? = null
        try {
            val inputStream = openInput(ini)
            reader = BufferedReader(InputStreamReader(inputStream))
            var currentSection: String? = null
            var line: String?
            while (reader.readLine().also { line = it } != null) {
                if (line!!.startsWith("[") && line.endsWith("]")) {
                    currentSection = line.substring(1, line.length - 1)
                } else if (currentSection != null) {
                    val pair = parseLineToKeyValuePair(line) ?: continue
                    val (key, rawValue) = pair
                    val descriptor = findSettingByKey(key) ?: continue
                    // ignore empty strings, do not load them at all
                    if (rawValue.isEmpty()) continue
                    loadSettingInto(settings, descriptor, rawValue, isCustomGame)
                }
            }
        } catch (e: FileNotFoundException) {
            Log.error("[SettingsFile] File not found: " + ini.uri + e.message)
            view?.onSettingsFileNotFound()
        } catch (e: IOException) {
            Log.error("[SettingsFile] Error reading from: " + ini.uri + e.message)
            view?.onSettingsFileNotFound()
        } finally {
            if (reader != null) {
                try {
                    reader.close()
                } catch (e: IOException) {
                    Log.error("[SettingsFile] Error closing: " + ini.uri + e.message)
                }
            }
        }
    }

    /**
     * Load global settings from the config file into the settings instance
     */
    fun loadGlobalSettings(settings: CitraSettings, view: SettingsActivityView? = null) {
        val ini = getSettingsFile(FILE_NAME_CONFIG)
        if (ini == null) {
            Log.error("[SettingsFile] Global config file not found; continuing with defaults")
            view?.onSettingsFileNotFound()
            return
        }
        readFile(ini, settings, false, view)
    }

    /**
     * Load custom settings into the settings instance, sets gameId. Does not
     * touch the global settings, so load them first if you need to.
     */
    fun loadCustomSettings(
        settings: CitraSettings,
        gameId: String,
        view: SettingsActivityView? = null
    ) {
        settings.gameId = gameId
        val file = findPerAppSettingsFile(gameId) ?: return
        readFile(file, settings, true, view)
    }

    /**
     * Uses the settings object to parse the raw string and store it in the correct map
     */
    private fun <T> loadSettingInto(
        settings: CitraSettings,
        setting: AbstractSetting<T>,
        rawValue: String,
        isCustomGame: Boolean
    ) {
        // empty strings should be left null regardless of setting interpretation
        if (rawValue.isEmpty()) return
        val value = setting.valueFromString(rawValue) ?: return
        if (isCustomGame) {
            settings.setOverride(setting, value)
        } else {
            settings.setGlobal(setting, value)
        }
    }

    /**
     * Saves a the global settings from a Settings instance
     * to the global .ini file on disk. If unsuccessful, outputs an error
     * telling why it failed.
     *
     * @param settings The Settings instance we are saving
     * @param view     The current view.
     */
    fun saveGlobalFile(settings: CitraSettings, view: SettingsActivityView? = null) {
        val ini = getSettingsFile(FILE_NAME_CONFIG)
        if (ini == null) {
            Log.error("[SettingsFile] File not found: $FILE_NAME_CONFIG.ini")
            view?.showToastMessage(
                CitraApplication.appContext
                    .getString(R.string.error_saving, FILE_NAME_CONFIG, "file not found"),
                false
            )
            return
        }
        try {
            val inputStream = openInput(ini)
            val writer = Wini(inputStream)
            inputStream!!.close()

            for (setting in allSettings) {
                val value = settings.getGlobalOrNull(setting)
                writeSettingToWini(writer, setting, value)
            }

            val outputStream = openOutputTruncate(ini)
            writer.store(outputStream)
            outputStream!!.flush()
            outputStream.close()
        } catch (e: Exception) {
            Log.error("[SettingsFile] File not found: $FILE_NAME_CONFIG.ini: ${e.message}")
            view?.showToastMessage(
                CitraApplication.appContext
                    .getString(R.string.error_saving, FILE_NAME_CONFIG, e.message),
                false
            )
        }
    }

    /**
     * Deletes the global settings file and re-creates it from defaults
     */
    fun deleteAndResetSettingsFile() {
        val rawRoot = DirectoryInitialization.userRootRawDir()
        val deleted = if (rawRoot != null) {
            val f = File(File(rawRoot, FILE_NAME_CONFIG), "$FILE_NAME_CONFIG.ini")
            !f.exists() || f.delete()
        } else {
            CitraApplication.documentsTree.deleteDocument(
                "/$FILE_NAME_CONFIG/$FILE_NAME_CONFIG.ini"
            ) || (getSettingsFile(FILE_NAME_CONFIG)?.delete() == true)
        }
        if (!deleted) {
            throw IOException("Failed to delete $FILE_NAME_CONFIG.ini")
        }
        // Set the root of the document tree before we create a new config file or the native code
        // will fail when creating the file.
        if (DirectoryInitialization.setCitraUserDirectory()) {
            CitraApplication.documentsTree.setRoot(Uri.parse(DirectoryInitialization.userPath))
            NativeLibrary.createConfigFile()
        } else {
            throw IllegalStateException(
                "Azahar directory unavailable when accessing config file!"
            )
        }
    }

    /**
     * Save the per-game overrides to a per-game config file
     */

    fun saveCustomFile(settings: CitraSettings, view: SettingsActivityView? = null) {
        if (!settings.isPerApp()) {
            return
        }
        if (settings.getAllOverrides().isEmpty()) {
            deletePerAppFile(settings.gameId)
            return
        }
        val ini = getOrCreatePerAppSettingsFile(settings.gameId!!)
        if (ini == null) {
            Log.error("[SettingsFile] Unable to access custom file for ${settings.gameId}")
            view?.onSettingsFileNotFound()
            return
        }
        try {
            val writer = Wini()

            val overrides = settings.getAllOverrides()
            for (descriptor in allSettings) {
                val value = overrides[descriptor.key] ?: continue
                writeSettingToWini(writer, descriptor, value)
            }

            val outputStream = openOutputTruncate(ini)
            writer.store(outputStream)
            outputStream?.flush()
            outputStream?.close()
        } catch (e: Exception) {
            Log.error(
                "[SettingsFile] Error saving custom file for ${settings.gameId}: ${e.message}"
            )
            view?.onSettingsFileNotFound()
        }
    }

    fun <T> saveSetting(setting: AbstractSetting<T>, settings: CitraSettings) {
        if (settings.hasOverride(setting)) {
            // Currently a per-game setting, keep it that way
            val ini = getOrCreatePerAppSettingsFile(settings.gameId!!) ?: run {
                Log.error("[SettingsFile] Unable to open custom config for ${settings.gameId}")
                return
            }
            writeSingleSettingToFile(ini, setting, settings.get(setting))
        } else {
            // Currently global, save to global file
            val ini = getSettingsFile(FILE_NAME_CONFIG) ?: run {
                Log.error("[SettingsFile] Unable to open global config for ${setting.key}")
                return
            }
            writeSingleSettingToFile(ini, setting, settings.getGlobalOrNull(setting))
        }
    }

    private fun <T> writeSingleSettingToFile(
        ini: DocumentFile,
        setting: AbstractSetting<T>,
        value: T?
    ) {
        try {
            val inputStream = openInput(ini)
            val writer = if (inputStream != null) Wini(inputStream) else Wini()
            inputStream?.close()
            writeSettingToWini(writer, setting, value as Any?)
            val outputStream = openOutputTruncate(ini)
            writer.store(outputStream)
            outputStream!!.flush()
            outputStream.close()
        } catch (e: Exception) {
            Log.error("[SettingsFile] Error saving setting ${setting.key}: ${e.message}")
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun <T> writeSettingToWini(writer: Wini, descriptor: AbstractSetting<T>, value: Any?) {
        val printValue = if (value == null) {
            ""
        } else {
            descriptor.valueToString(value as T)
        }
        writer.put(descriptor.section, descriptor.key, printValue)
    }

    private fun parseLineToKeyValuePair(line: String): Pair<String, String>? {
        val splitLine = line.split("=".toRegex(), limit = 2)
        if (splitLine.size != 2) return null
        val key = splitLine[0].trim()
        val value = splitLine[1].trim()
        if (findSettingByKey(key) !is InputMappingSetting && value.isEmpty()) return null
        return Pair(key, value)
    }

    private fun resolveDirectSafDocument(relativePath: String): DocumentFile? {
        val dirPath = userDirectory ?: return null
        return try {
            val treeUri = Uri.parse(dirPath)
            val treeDocId = DocumentsContract.getTreeDocumentId(treeUri)
            val docUri = DocumentsContract.buildDocumentUriUsingTree(
                treeUri,
                "$treeDocId/$relativePath"
            )
            val doc = DocumentFile.fromSingleUri(CitraApplication.appContext, docUri)
            if (doc != null && doc.exists()) doc else null
        } catch (_: Exception) {
            null
        }
    }

    fun getSettingsFile(fileName: String): DocumentFile? {
        val rawRoot = DirectoryInitialization.userRootRawDir()
        if (rawRoot != null) {
            val file = File(File(rawRoot, FILE_NAME_CONFIG), "$fileName.ini")
            if (file.isFile) {
                return DocumentFile.fromFile(file)
            }
        }
        val context = CitraApplication.appContext
        val treeUri = CitraApplication.documentsTree.getUri("/$FILE_NAME_CONFIG/$fileName.ini")
        if (treeUri != Uri.EMPTY) {
            DocumentFile.fromSingleUri(context, treeUri)?.let { return it }
        }
        resolveDirectSafDocument("$FILE_NAME_CONFIG/$fileName.ini")?.let { return it }
        val dirPath = userDirectory ?: return null
        val root = DocumentFile.fromTreeUri(context, Uri.parse(dirPath)) ?: return null
        val configDirectory = root.findFile(FILE_NAME_CONFIG) ?: return null
        return configDirectory.findFile("$fileName.ini")
    }

    fun perAppFileExists(gameId: String): Boolean = findPerAppSettingsFile(gameId) != null

    private fun findPerAppSettingsFile(gameId: String): DocumentFile? {
        val rawRoot = DirectoryInitialization.userRootRawDir()
        if (rawRoot != null) {
            val file = File(File(File(rawRoot, FILE_NAME_CONFIG), CUSTOM_DIR_NAME_CONFIG), "$gameId.ini")
            return if (file.isFile) DocumentFile.fromFile(file) else null
        }
        val context = CitraApplication.appContext
        val treeUri = CitraApplication.documentsTree.getUri(
            "/$FILE_NAME_CONFIG/$CUSTOM_DIR_NAME_CONFIG/$gameId.ini"
        )
        if (treeUri != Uri.EMPTY) {
            DocumentFile.fromSingleUri(context, treeUri)?.let { return it }
        }
        resolveDirectSafDocument("$FILE_NAME_CONFIG/$CUSTOM_DIR_NAME_CONFIG/$gameId.ini")?.let {
            return it
        }
        val dirPath = userDirectory ?: return null
        val root = DocumentFile.fromTreeUri(context, Uri.parse(dirPath)) ?: return null
        val configDir = root.findFile(FILE_NAME_CONFIG) ?: return null
        val customDir = configDir.findFile(CUSTOM_DIR_NAME_CONFIG) ?: return null
        return customDir.findFile("$gameId.ini")
    }

    private fun getOrCreatePerAppSettingsFile(gameId: String): DocumentFile? {
        val rawRoot = DirectoryInitialization.userRootRawDir()
        if (rawRoot != null) {
            val customDir = File(File(rawRoot, FILE_NAME_CONFIG), CUSTOM_DIR_NAME_CONFIG)
            if (!customDir.exists() && !customDir.mkdirs()) {
                return null
            }
            val file = File(customDir, "$gameId.ini")
            if (!file.exists()) {
                try {
                    file.createNewFile()
                } catch (e: IOException) {
                    Log.error("[SettingsFile] Failed to create ${file.path}: ${e.message}")
                    return null
                }
            }
            return DocumentFile.fromFile(file)
        }
        findPerAppSettingsFile(gameId)?.let { return it }
        val context = CitraApplication.appContext
        val customDirPath = "/$FILE_NAME_CONFIG/$CUSTOM_DIR_NAME_CONFIG"
        val customDirUri = CitraApplication.documentsTree.folderUriHelper(
            customDirPath,
            createIfNotExists = true
        )
        if (customDirUri != null &&
            CitraApplication.documentsTree.createFile(customDirPath, "$gameId.ini")
        ) {
            val createdUri = CitraApplication.documentsTree.getUri("$customDirPath/$gameId.ini")
            if (createdUri != Uri.EMPTY) {
                DocumentFile.fromSingleUri(context, createdUri)?.let { return it }
            }
        }
        val dirPath = userDirectory ?: return null
        val root = DocumentFile.fromTreeUri(context, Uri.parse(dirPath)) ?: return null
        val configDir = root.findFile(FILE_NAME_CONFIG)
            ?: root.createDirectory(FILE_NAME_CONFIG)
            ?: return null
        val customDir = configDir.findFile(CUSTOM_DIR_NAME_CONFIG)
            ?: configDir.createDirectory(CUSTOM_DIR_NAME_CONFIG)
            ?: return null
        return customDir.findFile("$gameId.ini") ?: customDir.createFile("*/*", "$gameId.ini")
    }

    fun deletePerAppFile(gameId: String?) {
        if (gameId != null) {
            val rawRoot = DirectoryInitialization.userRootRawDir()
            if (rawRoot != null) {
                File(File(File(rawRoot, FILE_NAME_CONFIG), CUSTOM_DIR_NAME_CONFIG), "$gameId.ini")
                    .delete()
                return
            }
            val deleted = CitraApplication.documentsTree.deleteDocument(
                "/$FILE_NAME_CONFIG/$CUSTOM_DIR_NAME_CONFIG/$gameId.ini"
            )
            if (!deleted) {
                findPerAppSettingsFile(gameId)?.delete()
            }
        }
    }

    private const val PREF_NATIVE_EXECUTION_RESET = "NativeExecution_ResetToOff"

    /**
     * Switches native code execution off once where it is stored as on: in the global settings
     * file and in every game's own. The builds that brought the setting had it on unless
     * switched off, and a game came out wrong with it (Asphalt 3D); it is off unless switched
     * on now, and a device that has it stored as on (the switch was set there) starts from off
     * as well. Done the first time a build with this in it gets to its settings, and
     * remembered: after that the switch is the user's again.
     *
     * To be called with the global settings loaded into [settings], before the core reads the
     * files for a game: what is stored is taken out of the files and of [settings], a game's
     * own value that [settings] may hold with them.
     */
    fun resetNativeExecutionOnce(settings: CitraSettings) {
        val preferences =
            PreferenceManager.getDefaultSharedPreferences(CitraApplication.appContext)
        if (preferences.getBoolean(PREF_NATIVE_EXECUTION_RESET, false)) {
            return
        }
        val setting = BooleanSetting.USE_NATIVE_EXECUTION
        try {
            var cleared = 0
            if (settings.getGlobalOrNull(setting) == true) {
                settings.clearGlobal(setting)
                val ini = getSettingsFile(FILE_NAME_CONFIG)
                if (ini != null) {
                    writeSingleSettingToFile(ini, setting, null)
                    cleared++
                }
            }
            settings.clearOverride(setting)
            val rawRoot = DirectoryInitialization.userRootRawDir()
            val customDir = if (rawRoot != null) {
                val dir = File(File(rawRoot, FILE_NAME_CONFIG), CUSTOM_DIR_NAME_CONFIG)
                if (dir.isDirectory) DocumentFile.fromFile(dir) else null
            } else {
                val customDirUri = CitraApplication.documentsTree.folderUriHelper(
                    "/$FILE_NAME_CONFIG/$CUSTOM_DIR_NAME_CONFIG",
                    createIfNotExists = false
                )
                if (customDirUri != null) {
                    DocumentFile.fromTreeUri(CitraApplication.appContext, customDirUri)
                } else {
                    userDirectory?.let {
                        DocumentFile.fromTreeUri(CitraApplication.appContext, Uri.parse(it))
                    }?.findFile(FILE_NAME_CONFIG)?.findFile(CUSTOM_DIR_NAME_CONFIG)
                }
            }
            for (file in customDir?.listFiles() ?: emptyArray()) {
                if (file.isFile && file.name?.endsWith(".ini") == true &&
                    removeSettingFromFile(file, setting)
                ) {
                    cleared++
                }
            }
            preferences.edit { putBoolean(PREF_NATIVE_EXECUTION_RESET, true) }
            Log.info(
                "[SettingsFile] Native code execution: switched off once where it was stored " +
                    "as on ($cleared settings files changed)"
            )
        } catch (e: Exception) {
            // (not remembered as done: tried again at the next start)
            Log.error("[SettingsFile] Native code execution could not be reset: ${e.message}")
        }
    }

    /**
     * Takes a setting out of a game's own settings file, and the file away with it if that was
     * all it held. Returns whether the file had the setting with a value.
     */
    private fun removeSettingFromFile(ini: DocumentFile, setting: AbstractSetting<*>): Boolean {
        val inputStream = openInput(ini) ?: return false
        val writer = Wini(inputStream)
        inputStream.close()
        val section = writer[setting.section] ?: return false
        if (section[setting.key].isNullOrEmpty()) {
            return false
        }
        section.remove(setting.key)
        if (section.isEmpty()) {
            writer.remove(section)
        }
        if (writer.isEmpty()) {
            ini.delete()
            return true
        }
        val outputStream = openOutputTruncate(ini)
        writer.store(outputStream)
        outputStream?.flush()
        outputStream?.close()
        return true
    }

    fun deletePerAppSettingsDirectory() {
        val rawRoot = DirectoryInitialization.userRootRawDir()
        if (rawRoot != null) {
            val dir = File(File(rawRoot, FILE_NAME_CONFIG), CUSTOM_DIR_NAME_CONFIG)
            if (dir.exists() && !dir.deleteRecursively()) {
                throw IOException("Failed to delete per-app settings directory")
            }
            return
        }
        val root =
            DocumentFile.fromTreeUri(CitraApplication.appContext, Uri.parse(userDirectory))
        val configDir = root?.findFile(FILE_NAME_CONFIG)
        val customDir = configDir?.findFile(CUSTOM_DIR_NAME_CONFIG)
        customDir ?: return
        if (!customDir.delete()) {
            throw IOException("Failed to delete per-app settings directory")
        }
    }
}
