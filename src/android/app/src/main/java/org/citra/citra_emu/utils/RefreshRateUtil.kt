// Copyright 2025-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

package org.citra.citra_emu.utils
import android.app.Activity
import android.os.Build
import org.citra.citra_emu.NativeLibrary

object RefreshRateUtil {
    // Since Android 15, the OS automatically runs apps categorized as games with a
    // 60hz refresh rate by default, regardless of the refresh rate set by the user.
    //
    // This function sets the refresh rate to either the maximum allowed refresh rate or
    // 60hz depending on the value of the `sixtyHz` parameter.
    //
    // Note: This isn't always the maximum refresh rate that the display is *capable of*,
    // but is instead the refresh rate chosen by the user in the Android system settings.
    // For example, if the user selected 120hz in the settings, but the display is capable
    // of 144hz, 120hz will be treated as the maximum within this function.
    fun enforceRefreshRate(activity: Activity, sixtyHz: Boolean = false) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            return
        }

        val display = activity.display
        val window = activity.window

        display?.let {
            // Get all supported modes and find the one with the highest refresh rate
            val supportedModes = it.supportedModes
            val maxRefreshRate = supportedModes.maxByOrNull { mode -> mode.refreshRate }

            if (maxRefreshRate == null) {
                return
            }

            var newModeId: Int?
            if (sixtyHz) {
                newModeId = supportedModes.firstOrNull { mode -> mode.refreshRate == 60f }?.modeId
            } else {
                // Set the preferred display mode to the one with the highest refresh rate
                newModeId = maxRefreshRate.modeId
            }

            if (newModeId == null) {
                return
            }

            window.attributes.preferredDisplayModeId = newModeId
        }
        reportDisplayRefreshInfo(activity)
    }

    // The display mode whose refresh rate is the nearest to `hz` (one at or above it if there is
    // one), for the emulated display: 60 Hz as the 3DS's, 120 Hz for frame-rate patches
    // (Emulated Refresh Rate). Also once the window is there.
    fun enforceRefreshRate(activity: Activity, hz: Float) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            return
        }
        val modes = activity.display?.supportedModes ?: return
        val atOrAbove = modes.filter { it.refreshRate >= hz - 0.5f }
        val mode = (if (atOrAbove.isNotEmpty()) atOrAbove else modes.toList())
            .minByOrNull { kotlin.math.abs(it.refreshRate - hz) } ?: return
        val attributes = activity.window.attributes
        if (attributes.preferredDisplayModeId != mode.modeId) {
            attributes.preferredDisplayModeId = mode.modeId
            activity.window.attributes = attributes
        }
        reportDisplayRefreshInfo(activity)
    }

    fun reportDisplayRefreshInfo(activity: Activity) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            return
        }
        val display = activity.display ?: return
        val activeHz = display.mode?.refreshRate ?: display.refreshRate
        val maxHz = display.supportedModes.maxOfOrNull { it.refreshRate } ?: activeHz
        try {
            NativeLibrary.setDisplayRefreshInfo(activeHz, maxHz)
        } catch (_: UnsatisfiedLinkError) {
        }
    }
}
