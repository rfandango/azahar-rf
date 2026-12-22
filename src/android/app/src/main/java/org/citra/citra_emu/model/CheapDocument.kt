// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

package org.citra.citra_emu.model

import android.net.Uri
import android.provider.DocumentsContract

/**
 * A struct that is much more "cheaper" than DocumentFile.
 * Only contains the information we needed.
 */
class CheapDocument(
    val filename: String,
    val mimeType: String,
    val uri: Uri,
    val size: Long = -1L,
    val lastModified: Long = -1L
) {
    val isDirectory: Boolean
        get() = mimeType == DocumentsContract.Document.MIME_TYPE_DIR

    val extension: String
        get() {
            val dot = filename.lastIndexOf('.')
            return if (dot >= 0 && dot + 1 < filename.length) {
                filename.substring(dot + 1).lowercase()
            } else {
                ""
            }
        }
}
