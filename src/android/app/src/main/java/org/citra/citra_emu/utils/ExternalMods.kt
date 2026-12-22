// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

package org.citra.citra_emu.utils

import android.content.Context
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import java.io.File
import java.security.MessageDigest
import org.citra.citra_emu.CitraApplication
import org.citra.citra_emu.R

/**
 * Manages per-game external mod folders stored under:
 *   <user_dir>/load/mods/<TITLE_ID>/external/<mod_id>/
 *
 * Each imported mod lives in its own subdirectory so multiple external mods can be inspected,
 * toggled on/off independently, checked for conflicts, and removed without touching other mods.
 */
object ExternalMods {
    private const val MOD_NAME_FILE = "mod_name.txt"
    private const val EXHEADER_SIZE = 0x800
    private const val EXHEADER_BSS_OFFSET = 0x3C
    private const val MAX_TRACKED_ROMFS_FILES = 5000

    private val RECOGNIZED_MOD_FILES = setOf(
        "code.ips",
        "code.bps",
        "code.bin",
        "exheader.bin",
        "romfs.bin",
        "banner.bnr",
        "icon.bin",
        "logo.bcma.lz"
    )
    private val RECOGNIZED_MOD_DIRS = setOf("exefs", "romfs", "romfs_ext")
    private val GENERIC_FOLDER_NAMES = setOf("citra", "3ds", "azahar", "exefs", "romfs", "mod", "mods")

    enum class CodePatchType {
        NONE,
        IPS,
        BPS,
        CODE_BIN
    }

    data class Mod(
        val id: String,
        val name: String,
        val hasExheader: Boolean,
        val exheaderHash: String?,
        val codePatchType: CodePatchType,
        val codePatchUri: Uri?,
        val hasRomfsBin: Boolean,
        val hasLayeredRomfs: Boolean,
        val romfsFiles: Set<String>,
        val summary: String
    )

    data class ImportResult(
        val mod: Mod? = null,
        val error: String? = null
    )

    data class Conflict(
        val otherName: String,
        val reason: String
    )

    private fun userRoot(context: Context): DocumentFile? {
        DirectoryInitialization.userRootRawDir()?.let { return DocumentFile.fromFile(it) }
        val userPath = DirectoryInitialization.userPath ?: return null
        if (userPath.isEmpty()) return null
        return DocumentFile.fromTreeUri(context, Uri.parse(userPath))
    }

    private fun refreshDocumentsTree() {
        val userPath = DirectoryInitialization.userPath
        if (!userPath.isNullOrEmpty()) {
            CitraApplication.documentsTree.setRoot(Uri.parse(userPath))
        }
    }

    private fun getOrCreateDir(parent: DocumentFile, name: String, create: Boolean): DocumentFile? {
        val existing = parent.findFile(name)
        if (existing != null && existing.isDirectory) return existing
        if (!create) return null
        return parent.createDirectory(name)
    }

    private fun externalRoot(context: Context, gameId: String, create: Boolean): DocumentFile? {
        val root = userRoot(context) ?: return null
        val loadDir = getOrCreateDir(root, "load", create) ?: return null
        val modsDir = getOrCreateDir(loadDir, "mods", create) ?: return null
        val gameDir = getOrCreateDir(modsDir, gameId.uppercase(), create) ?: return null
        return getOrCreateDir(gameDir, "external", create)
    }

    private fun gameModsRoot(context: Context, gameId: String): DocumentFile? {
        val root = userRoot(context) ?: return null
        val loadDir = root.findFile("load")?.takeIf { it.isDirectory } ?: return null
        val modsDir = loadDir.findFile("mods")?.takeIf { it.isDirectory } ?: return null
        return modsDir.findFile(gameId.uppercase())?.takeIf { it.isDirectory }
    }

    /** Whether unmanaged legacy mod files sit directly in load/mods/<TITLE_ID>/. */
    fun hasLegacyLooseMods(context: Context, gameId: String): Boolean {
        val dir = gameModsRoot(context, gameId) ?: return false
        return dir.listFiles().any { child ->
            val n = child.name?.lowercase() ?: return@any false
            if (n == "external") return@any false
            if (child.isDirectory) n in RECOGNIZED_MOD_DIRS else n in RECOGNIZED_MOD_FILES
        }
    }

    /** Lists all managed external mods for a game, sorted alphabetically by display name. */
    fun list(context: Context, gameId: String): List<Mod> {
        val extRoot = externalRoot(context, gameId, create = false) ?: return emptyList()
        return extRoot.listFiles()
            .filter { it.isDirectory && !it.name.isNullOrEmpty() }
            .mapNotNull { inspectModDir(context, it) }
            .sortedBy { it.name.lowercase() }
    }

    /** Deletes a managed external mod folder and refreshes the SAF cache. */
    fun delete(context: Context, gameId: String, modId: String): Boolean {
        val extRoot = externalRoot(context, gameId, create = false) ?: return false
        val target = extRoot.findFile(modId) ?: return false
        val deleted = target.delete()
        if (deleted) {
            refreshDocumentsTree()
        }
        return deleted
    }

    /**
     * Imports a user-selected mod folder (SAF tree URI) into
     * load/mods/<TITLE_ID>/external/<safe_id>/.
     */
    fun importFolder(context: Context, gameId: String, treeUri: Uri): ImportResult {
        val picked = DocumentFile.fromTreeUri(context, treeUri)
            ?: return ImportResult(error = context.getString(R.string.mods_external_open_failed))
        if (!picked.isDirectory) {
            return ImportResult(error = context.getString(R.string.mods_external_open_failed))
        }

        val sourceDir = resolveModContentDir(picked, gameId)
            ?: return ImportResult(error = context.getString(R.string.mods_external_no_files))

        val extRoot = externalRoot(context, gameId, create = true)
            ?: return ImportResult(error = context.getString(R.string.mods_external_storage_error))

        val displayName = deriveDisplayName(picked, treeUri, gameId)
        val safeId = makeUniqueId(extRoot, displayName)
        val destDir = extRoot.createDirectory(safeId)
            ?: return ImportResult(error = context.getString(R.string.mods_external_storage_error))

        val copiedOk = try {
            copyDirectoryRecursive(context, sourceDir, destDir)
            writeTextFile(context, destDir, MOD_NAME_FILE, displayName)
            true
        } catch (e: Exception) {
            Log.error("[ExternalMods] Import failed: ${e.message}")
            destDir.delete()
            false
        }

        if (!copiedOk) {
            return ImportResult(error = context.getString(R.string.mods_external_copy_failed))
        }

        refreshDocumentsTree()
        val imported = inspectModDir(context, destDir)
            ?: return ImportResult(error = context.getString(R.string.mods_external_copy_failed))
        return ImportResult(mod = imported)
    }

    private fun hasRecognizedModContent(dir: DocumentFile): Boolean {
        val children = dir.listFiles()
        for (child in children) {
            val name = child.name?.lowercase() ?: continue
            if (child.isDirectory && name in RECOGNIZED_MOD_DIRS) {
                if (child.listFiles().isNotEmpty()) return true
            } else if (!child.isDirectory && name in RECOGNIZED_MOD_FILES) {
                return true
            }
        }
        return false
    }

    /**
     * Finds the actual directory containing mod files: either the picked directory itself,
     * `<picked>/<TITLE_ID>`, `<picked>/luma/titles/<TITLE_ID>`, or a single child subfolder
     * wrapping the mod.
     */
    private fun resolveModContentDir(picked: DocumentFile, gameId: String): DocumentFile? {
        if (hasRecognizedModContent(picked)) return picked

        val tid = gameId.uppercase()
        picked.listFiles()
            .firstOrNull { it.isDirectory && it.name.equals(tid, ignoreCase = true) }
            ?.takeIf { hasRecognizedModContent(it) }
            ?.let { return it }

        val lumaTitle = picked.findFile("luma")
            ?.takeIf { it.isDirectory }
            ?.findFile("titles")
            ?.takeIf { it.isDirectory }
            ?.listFiles()
            ?.firstOrNull { it.isDirectory && it.name.equals(tid, ignoreCase = true) }
        if (lumaTitle != null && hasRecognizedModContent(lumaTitle)) {
            return lumaTitle
        }

        val subDirs = picked.listFiles().filter { it.isDirectory }
        val files = picked.listFiles().filter { !it.isDirectory }
        if (subDirs.size == 1 && files.isEmpty() && hasRecognizedModContent(subDirs[0])) {
            return subDirs[0]
        }
        return null
    }

    private fun deriveDisplayName(picked: DocumentFile, treeUri: Uri, gameId: String): String {
        val rawName = picked.name?.trim().orEmpty()
        val lower = rawName.lowercase()
        val isGeneric = rawName.isEmpty() ||
            lower in GENERIC_FOLDER_NAMES ||
            lower == gameId.lowercase()
        if (isGeneric) {
            // Try combining the parent path segment from the SAF tree URI for clarity
            // (e.g. ".../mm3d_project_restoration/v110/citra" -> "v110 - citra")
            val docId = runCatching {
                android.provider.DocumentsContract.getTreeDocumentId(treeUri)
            }.getOrNull()
            if (!docId.isNullOrEmpty()) {
                val pathPart = docId.substringAfter(':', docId)
                val segments = pathPart.split('/').filter { it.isNotEmpty() }
                if (segments.size >= 2) {
                    val parent = segments[segments.size - 2]
                    val leaf = segments.last()
                    if (!parent.equals("Download", ignoreCase = true) &&
                        !parent.equals("Downloads", ignoreCase = true) &&
                        !parent.equals("Documents", ignoreCase = true)
                    ) {
                        return if (leaf.equals(gameId, ignoreCase = true)) parent else "$parent ($leaf)"
                    }
                }
            }
        }
        return rawName.ifEmpty { "External Mod" }
    }

    private fun makeUniqueId(extRoot: DocumentFile, displayName: String): String {
        val base = displayName
            .replace(Regex("[^A-Za-z0-9._ -]"), "_")
            .replace('+', '_')
            .trim()
            .ifEmpty { "mod" }
            .take(64)
        if (extRoot.findFile(base) == null) return base
        var idx = 2
        while (extRoot.findFile("${base}_$idx") != null) {
            idx++
        }
        return "${base}_$idx"
    }

    private fun copyDirectoryRecursive(context: Context, src: DocumentFile, dst: DocumentFile) {
        for (child in src.listFiles()) {
            val name = child.name ?: continue
            if (child.isDirectory) {
                val subDst = dst.findFile(name)?.takeIf { it.isDirectory }
                    ?: dst.createDirectory(name)
                    ?: throw IllegalStateException("Cannot create directory $name")
                copyDirectoryRecursive(context, child, subDst)
            } else {
                val created = createExactFile(dst, name)
                    ?: throw IllegalStateException("Cannot create file $name")
                context.contentResolver.openInputStream(child.uri)?.use { input ->
                    context.contentResolver.openOutputStream(created.uri, "wt")?.use { output ->
                        input.copyTo(output)
                    } ?: throw IllegalStateException("Cannot open output for $name")
                } ?: throw IllegalStateException("Cannot open input for $name")
            }
        }
    }

    private fun createExactFile(parent: DocumentFile, name: String): DocumentFile? {
        if (parent.uri.scheme == "file") {
            val dirPath = parent.uri.path ?: return null
            val file = File(dirPath, name)
            return try {
                if (file.exists()) file.delete()
                file.createNewFile()
                DocumentFile.fromFile(file)
            } catch (_: Exception) {
                null
            }
        }
        parent.findFile(name)?.delete()
        val mime = if (name.endsWith(".txt", ignoreCase = true)) {
            "text/plain"
        } else {
            "application/octet-stream"
        }
        val created = parent.createFile(mime, name) ?: return null
        if (created.name != name) {
            created.renameTo(name)
        }
        return created
    }

    private fun writeTextFile(context: Context, parent: DocumentFile, name: String, content: String) {
        val file = createExactFile(parent, name) ?: return
        context.contentResolver.openOutputStream(file.uri, "wt")?.use { out ->
            out.write(content.toByteArray(Charsets.UTF_8))
        }
    }

    private fun inspectModDir(context: Context, dir: DocumentFile): Mod? {
        val id = dir.name ?: return null
        val childrenByName = dir.listFiles()
            .filter { !it.name.isNullOrEmpty() }
            .associateBy { it.name!!.lowercase() }

        val displayName = childrenByName[MOD_NAME_FILE]?.let { file ->
            runCatching {
                context.contentResolver.openInputStream(file.uri)?.bufferedReader()?.use {
                    it.readText().trim()
                }
            }.getOrNull()?.takeIf { it.isNotEmpty() }
        } ?: id

        val exheaderFile = childrenByName["exheader.bin"]?.takeIf { !it.isDirectory }
        val exheaderHash = exheaderFile?.let { computeExheaderHash(context, it.uri) }

        val exefsDir = childrenByName["exefs"]?.takeIf { it.isDirectory }
        val exefsChildren = exefsDir?.listFiles()
            ?.filter { !it.name.isNullOrEmpty() && !it.isDirectory }
            ?.associateBy { it.name!!.lowercase() }
            ?: emptyMap()

        // Match C++ load priority: code.bin overrides, otherwise exefs/code.{ips,bps} then code.{ips,bps}
        val codeBin = exefsChildren["code.bin"] ?: childrenByName["code.bin"]?.takeIf { !it.isDirectory }
        val codeIps = exefsChildren["code.ips"] ?: childrenByName["code.ips"]?.takeIf { !it.isDirectory }
        val codeBps = exefsChildren["code.bps"] ?: childrenByName["code.bps"]?.takeIf { !it.isDirectory }

        val (codePatchType, codePatchUri) = when {
            codeBin != null -> CodePatchType.CODE_BIN to codeBin.uri
            codeIps != null -> CodePatchType.IPS to codeIps.uri
            codeBps != null -> CodePatchType.BPS to codeBps.uri
            else -> CodePatchType.NONE to null
        }

        val hasRomfsBin = childrenByName["romfs.bin"]?.let { !it.isDirectory } == true
        val romfsDir = childrenByName["romfs"]?.takeIf { it.isDirectory }
        val romfsExtDir = childrenByName["romfs_ext"]?.takeIf { it.isDirectory }
        val romfsFiles = mutableSetOf<String>()
        if (romfsDir != null) {
            collectRelativeFiles(romfsDir, "", romfsFiles)
        }
        if (romfsExtDir != null) {
            collectRelativeFiles(romfsExtDir, "", romfsFiles)
        }
        val hasLayeredRomfs = romfsDir != null || romfsExtDir != null

        val parts = mutableListOf<String>()
        when (codePatchType) {
            CodePatchType.IPS -> parts += context.getString(R.string.mods_part_code_ips)
            CodePatchType.BPS -> parts += context.getString(R.string.mods_part_code_bps)
            CodePatchType.CODE_BIN -> parts += context.getString(R.string.mods_part_code_bin)
            CodePatchType.NONE -> Unit
        }
        if (exheaderFile != null) {
            parts += context.getString(R.string.mods_part_exheader)
        }
        if (hasRomfsBin) {
            parts += context.getString(R.string.mods_part_romfs_bin)
        } else if (hasLayeredRomfs) {
            parts += context.getString(R.string.mods_part_romfs_files, romfsFiles.size)
        }
        val summary = if (parts.isEmpty()) {
            context.getString(R.string.mods_part_other)
        } else {
            parts.joinToString(" · ")
        }

        return Mod(
            id = id,
            name = displayName,
            hasExheader = exheaderFile != null,
            exheaderHash = exheaderHash,
            codePatchType = codePatchType,
            codePatchUri = codePatchUri,
            hasRomfsBin = hasRomfsBin,
            hasLayeredRomfs = hasLayeredRomfs,
            romfsFiles = romfsFiles,
            summary = summary
        )
    }

    private fun collectRelativeFiles(dir: DocumentFile, prefix: String, out: MutableSet<String>) {
        if (out.size >= MAX_TRACKED_ROMFS_FILES) return
        for (child in dir.listFiles()) {
            if (out.size >= MAX_TRACKED_ROMFS_FILES) return
            val name = child.name ?: continue
            val rel = if (prefix.isEmpty()) name else "$prefix/$name"
            if (child.isDirectory) {
                collectRelativeFiles(child, rel, out)
            } else {
                // Strip LayeredFS ext suffixes so .ips/.bps/.stub match the target RomFS path
                val normalized = rel
                    .removeSuffix(".ips")
                    .removeSuffix(".bps")
                    .removeSuffix(".stub")
                    .lowercase()
                out.add(normalized)
            }
        }
    }

    /**
     * Computes SHA-256 of the first 0x800 bytes of exheader.bin with the .bss size field
     * (0x3C..0x3F) zeroed, matching FileSys::BundledMods::ExheaderHash in C++.
     */
    private fun computeExheaderHash(context: Context, uri: Uri): String? {
        val bytes = ByteArray(EXHEADER_SIZE)
        val read = runCatching {
            context.contentResolver.openInputStream(uri)?.use { input ->
                var total = 0
                while (total < EXHEADER_SIZE) {
                    val n = input.read(bytes, total, EXHEADER_SIZE - total)
                    if (n <= 0) break
                    total += n
                }
                total
            } ?: 0
        }.getOrDefault(0)
        if (read < EXHEADER_SIZE) return null
        for (i in 0 until 4) {
            bytes[EXHEADER_BSS_OFFSET + i] = 0
        }
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        return digest.joinToString("") { "%02x".format(it) }
    }

    /** Parses IPS patch byte stretches (offset, length), matching Loader::BootCode::IpsStretches. */
    fun parseIpsStretches(ips: ByteArray): List<Pair<Int, Int>> {
        val stretches = mutableListOf<Pair<Int, Int>>()
        if (ips.size < 8) return stretches
        if (ips[0] != 'P'.code.toByte() || ips[1] != 'A'.code.toByte() ||
            ips[2] != 'T'.code.toByte() || ips[3] != 'C'.code.toByte() ||
            ips[4] != 'H'.code.toByte()
        ) {
            return stretches
        }
        var cursor = 5
        val end = ips.size - 3
        while (cursor + 5 <= ips.size && cursor < end) {
            if (ips[cursor] == 'E'.code.toByte() &&
                ips[cursor + 1] == 'O'.code.toByte() &&
                ips[cursor + 2] == 'F'.code.toByte()
            ) {
                break
            }
            val offset = ((ips[cursor].toInt() and 0xFF) shl 16) or
                ((ips[cursor + 1].toInt() and 0xFF) shl 8) or
                (ips[cursor + 2].toInt() and 0xFF)
            var length = ((ips[cursor + 3].toInt() and 0xFF) shl 8) or
                (ips[cursor + 4].toInt() and 0xFF)
            if (length == 0) {
                if (cursor + 8 > ips.size) break
                length = ((ips[cursor + 5].toInt() and 0xFF) shl 8) or
                    (ips[cursor + 6].toInt() and 0xFF)
                cursor += 8
            } else {
                cursor += 5 + length
            }
            if (length > 0) {
                stretches.add(offset to length)
            }
        }
        return stretches
    }

    private fun stretchesOverlap(a: List<Pair<Int, Int>>, b: List<Pair<Int, Int>>): Boolean {
        for ((aAt, aSize) in a) {
            val aEnd = aAt.toLong() + aSize.toLong()
            for ((bAt, bSize) in b) {
                val bEnd = bAt.toLong() + bSize.toLong()
                if (aAt < bEnd && bAt < aEnd) return true
            }
        }
        return false
    }

    private fun readUriBytes(context: Context, uri: Uri): ByteArray? = runCatching {
        context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
    }.getOrNull()

    /**
     * Checks whether enabling [candidateExternal] conflicts with any already-enabled external or
     * built-in mods.
     */
    fun checkConflictsForExternal(
        context: Context,
        gameId: String,
        candidateExternal: Mod,
        enabledExternals: List<Mod>,
        enabledBuiltIns: List<BundledMods.Mod>
    ): List<Conflict> {
        val conflicts = mutableListOf<Conflict>()
        for (other in enabledExternals) {
            if (other.id == candidateExternal.id) continue
            conflicts += checkExternalPair(context, candidateExternal, other)
        }
        for (builtIn in enabledBuiltIns) {
            conflicts += checkBuiltInVsExternal(context, gameId, builtIn, candidateExternal, builtInIsCandidate = false)
        }
        return conflicts
    }

    /**
     * Checks whether enabling [candidateBuiltIn] conflicts with any already-enabled external or
     * built-in mods (excluding other mutually-exclusive FPS mods that will be auto-deselected).
     */
    fun checkConflictsForBuiltIn(
        context: Context,
        gameId: String,
        candidateBuiltIn: BundledMods.Mod,
        otherEnabledBuiltIns: List<BundledMods.Mod>,
        enabledExternals: List<Mod>
    ): List<Conflict> {
        val conflicts = mutableListOf<Conflict>()
        for (ext in enabledExternals) {
            conflicts += checkBuiltInVsExternal(context, gameId, candidateBuiltIn, ext, builtInIsCandidate = true)
        }
        val candidateIps = BundledMods.ipsBytes(context, gameId, candidateBuiltIn.id, "code.ips")
        if (candidateIps != null) {
            val candidateStretches = parseIpsStretches(candidateIps)
            for (other in otherEnabledBuiltIns) {
                if (other.id == candidateBuiltIn.id) continue
                val otherIps = BundledMods.ipsBytes(context, gameId, other.id, "code.ips") ?: continue
                if (stretchesOverlap(candidateStretches, parseIpsStretches(otherIps))) {
                    conflicts += Conflict(
                        other.name,
                        context.getString(R.string.mods_conflict_code_overlap)
                    )
                }
            }
        }
        return conflicts
    }

    private fun checkExternalPair(context: Context, a: Mod, b: Mod): List<Conflict> {
        val issues = mutableListOf<String>()

        if (a.hasExheader && b.hasExheader) {
            issues += context.getString(R.string.mods_conflict_exheader)
        }

        if (a.codePatchType != CodePatchType.NONE && b.codePatchType != CodePatchType.NONE) {
            if (a.codePatchType == CodePatchType.IPS && b.codePatchType == CodePatchType.IPS) {
                val aBytes = a.codePatchUri?.let { readUriBytes(context, it) }
                val bBytes = b.codePatchUri?.let { readUriBytes(context, it) }
                if (aBytes != null && bBytes != null &&
                    stretchesOverlap(parseIpsStretches(aBytes), parseIpsStretches(bBytes))
                ) {
                    issues += context.getString(R.string.mods_conflict_code_overlap)
                }
            } else {
                issues += context.getString(R.string.mods_conflict_code_binary)
            }
        }

        if (a.hasRomfsBin && b.hasRomfsBin) {
            issues += context.getString(R.string.mods_conflict_romfs_bin)
        } else if (a.hasRomfsBin && b.hasLayeredRomfs || b.hasRomfsBin && a.hasLayeredRomfs) {
            issues += context.getString(R.string.mods_conflict_romfs_bin_layered)
        } else if (a.romfsFiles.isNotEmpty() && b.romfsFiles.isNotEmpty()) {
            val shared = a.romfsFiles.intersect(b.romfsFiles)
            if (shared.isNotEmpty()) {
                val sample = shared.first()
                issues += context.getString(
                    R.string.mods_conflict_romfs_files,
                    shared.size,
                    sample
                )
            }
        }

        return issues.map { Conflict(b.name, it) }
    }

    private fun checkBuiltInVsExternal(
        context: Context,
        gameId: String,
        builtIn: BundledMods.Mod,
        ext: Mod,
        builtInIsCandidate: Boolean
    ): List<Conflict> {
        val otherName = if (builtInIsCandidate) ext.name else builtIn.name
        val issues = mutableListOf<String>()

        if (ext.hasExheader && builtIn.exheaderHashes.isNotEmpty()) {
            val matchedHash = ext.exheaderHash?.takeIf { it in builtIn.exheaderHashes }
            if (matchedHash == null) {
                issues += context.getString(R.string.mods_conflict_builtin_exheader, builtIn.name)
            } else if (ext.codePatchType == CodePatchType.IPS) {
                val variantIpsName = builtIn.variantIpsFiles[matchedHash].orEmpty()
                val builtInIps = BundledMods.ipsBytes(context, gameId, builtIn.id, variantIpsName)
                val extIps = ext.codePatchUri?.let { readUriBytes(context, it) }
                if (builtInIps != null && extIps != null &&
                    stretchesOverlap(parseIpsStretches(builtInIps), parseIpsStretches(extIps))
                ) {
                    issues += context.getString(R.string.mods_conflict_code_overlap)
                }
            }
            // If matchedHash != null and ext is BPS (e.g. Project Restoration + MM 60/120 FPS),
            // this built-in mod has a dedicated variant for it: fully compatible!
            return issues.map { Conflict(otherName, it) }
        }

        // External mod has no exheader.bin: check code patch compatibility
        val builtInHasCodePatch = builtIn.variantIpsFiles.values.any { it.isNotEmpty() } &&
            BundledMods.ipsBytes(context, gameId, builtIn.id, "code.ips") != null
        if (builtInHasCodePatch && ext.codePatchType != CodePatchType.NONE) {
            if (ext.codePatchType == CodePatchType.IPS) {
                val builtInIps = BundledMods.ipsBytes(context, gameId, builtIn.id, "code.ips")
                val extIps = ext.codePatchUri?.let { readUriBytes(context, it) }
                if (builtInIps != null && extIps != null &&
                    stretchesOverlap(parseIpsStretches(builtInIps), parseIpsStretches(extIps))
                ) {
                    issues += context.getString(R.string.mods_conflict_code_overlap)
                }
            } else {
                issues += context.getString(R.string.mods_conflict_builtin_code_binary, builtIn.name)
            }
        }

        return issues.map { Conflict(otherName, it) }
    }
}
