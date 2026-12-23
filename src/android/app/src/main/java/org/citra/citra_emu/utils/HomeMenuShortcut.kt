// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

package org.citra.citra_emu.utils

import android.content.Context
import android.content.Intent
import android.content.pm.ShortcutInfo
import android.content.pm.ShortcutManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.drawable.Icon
import android.net.Uri
import androidx.core.content.ContextCompat
import androidx.core.net.toUri
import org.citra.citra_emu.NativeLibrary
import org.citra.citra_emu.R
import org.citra.citra_emu.activities.EmulationActivity
import org.citra.citra_emu.model.Game

/**
 * Shortcuts on the launcher that boot the 3DS HOME Menu.
 *
 * They name the region and not the file, which is looked up when the shortcut is used: its path
 * changes with the system files and with the user directory.
 */
object HomeMenuShortcut {
    const val SCHEME = "homemenu"

    private const val ICON_SIZE = 432
    private const val ICON_BACKGROUND = 0xFF2B2B2B.toInt()

    /** Returns whether the launcher takes the request; it then asks the user itself. */
    fun requestPin(context: Context, region: Int): Boolean {
        val manager = context.getSystemService(ShortcutManager::class.java) ?: return false
        if (!manager.isRequestPinShortcutSupported) {
            return false
        }
        val intent = Intent(context, EmulationActivity::class.java).apply {
            action = Intent.ACTION_VIEW
            data = "$SCHEME:$region".toUri()
            putExtra("launchedFromShortcut", true)
        }
        val shortcut = ShortcutInfo.Builder(context, "home_menu_$region")
            .setShortLabel(context.getString(R.string.home_menu))
            .setIcon(Icon.createWithAdaptiveBitmap(drawIcon(context)))
            .setIntent(intent)
            .build()
        return manager.requestPinShortcut(shortcut, null)
    }

    /** The HOME Menu that a shortcut's URI stands for, or null if it is not installed (any more). */
    fun getGame(context: Context, uri: Uri): Game? {
        val region = uri.schemeSpecificPart.toIntOrNull() ?: return null
        val path = NativeLibrary.getHomeMenuPath(region)
        if (path.isEmpty()) {
            return null
        }
        return Game(
            title = context.getString(R.string.home_menu),
            path = path,
            filename = ""
        )
    }

    private fun drawIcon(context: Context): Bitmap {
        val bitmap = Bitmap.createBitmap(ICON_SIZE, ICON_SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        canvas.drawColor(ICON_BACKGROUND)
        // Launchers cut off up to a sixth on each side
        val inset = ICON_SIZE * 3 / 10
        ContextCompat.getDrawable(context, R.drawable.ic_home)?.mutate()?.apply {
            setTint(Color.WHITE)
            setBounds(inset, inset, ICON_SIZE - inset, ICON_SIZE - inset)
            draw(canvas)
        }
        return bitmap
    }
}
