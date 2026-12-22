// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

package org.citra.citra_emu.display

import android.content.Context
import android.os.Build
import android.view.WindowManager
import org.citra.citra_emu.NativeLibrary
import org.citra.citra_emu.R
import org.citra.citra_emu.features.settings.model.BooleanSetting
import org.citra.citra_emu.features.settings.model.CitraSettings
import org.citra.citra_emu.features.settings.model.IntListSetting
import org.citra.citra_emu.features.settings.model.IntSetting
import org.citra.citra_emu.features.settings.utils.SettingsFile
import org.citra.citra_emu.utils.EmulationMenuSettings

class ScreenAdjustmentUtil(private val context: Context, private val windowManager: WindowManager) {
    fun swapScreen() {
        val isEnabled = !EmulationMenuSettings.swapScreens
        val displayRotation = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            context.display.rotation
        } else {
            @Suppress("DEPRECATION")
            windowManager.defaultDisplay.rotation
        }
        EmulationMenuSettings.swapScreens = isEnabled
        NativeLibrary.swapScreens(
            isEnabled,
            displayRotation
        )
        CitraSettings.activeSettings.setByCurrentState(BooleanSetting.SWAP_SCREEN, isEnabled)
        SettingsFile.saveSetting(BooleanSetting.SWAP_SCREEN, CitraSettings.activeSettings)
    }

    fun cycleLayouts() {
        val landscapeLayoutsToCycle = CitraSettings.activeSettings.get(
            IntListSetting.LAYOUTS_TO_CYCLE
        )
        val landscapeValues =
            if (landscapeLayoutsToCycle.isNotEmpty()) {
                landscapeLayoutsToCycle.toIntArray()
            } else {
                context.resources.getIntArray(
                    R.array.landscapeValues
                )
            }
        val portraitValues = context.resources.getIntArray(R.array.portraitValues)

        if (NativeLibrary.isPortraitMode()) {
            val currentLayout = CitraSettings.activeSettings.get(IntSetting.PORTRAIT_SCREEN_LAYOUT)
            val pos = portraitValues.indexOf(currentLayout)
            val layoutOption = portraitValues[(pos + 1) % portraitValues.size]
            changePortraitOrientation(layoutOption)
        } else {
            val currentLayout = CitraSettings.activeSettings.get(IntSetting.SCREEN_LAYOUT)
            val pos = landscapeValues.indexOf(currentLayout)
            val layoutOption = landscapeValues[(pos + 1) % landscapeValues.size]
            changeScreenOrientation(layoutOption)
        }
    }

    fun changePortraitOrientation(layoutOption: Int) {
        CitraSettings.activeSettings.setByCurrentState(
            IntSetting.PORTRAIT_SCREEN_LAYOUT,
            layoutOption
        )
        SettingsFile.saveSetting(IntSetting.PORTRAIT_SCREEN_LAYOUT, CitraSettings.activeSettings)
        NativeLibrary.reloadSettings()
        NativeLibrary.updateFramebuffer(NativeLibrary.isPortraitMode())
    }

    fun changeScreenOrientation(layoutOption: Int) {
        CitraSettings.activeSettings.setByCurrentState(IntSetting.SCREEN_LAYOUT, layoutOption)
        SettingsFile.saveSetting(IntSetting.SCREEN_LAYOUT, CitraSettings.activeSettings)
        NativeLibrary.reloadSettings()
        NativeLibrary.updateFramebuffer(NativeLibrary.isPortraitMode())
    }

    fun changeSecondaryOrientation(layoutOption: Int) {
        CitraSettings.activeSettings.setByCurrentState(
            IntSetting.SECONDARY_DISPLAY_LAYOUT,
            layoutOption
        )
        SettingsFile.saveSetting(IntSetting.SECONDARY_DISPLAY_LAYOUT, CitraSettings.activeSettings)
        NativeLibrary.reloadSettings()
        NativeLibrary.updateFramebuffer(NativeLibrary.isPortraitMode())
    }

    fun enableSecondaryDisplay(layoutOption: Int) {
        CitraSettings.activeSettings.setByCurrentState(
            BooleanSetting.ENABLE_SECONDARY_DISPLAY,
            true
        )
        SettingsFile.saveSetting(
            BooleanSetting.ENABLE_SECONDARY_DISPLAY,
            CitraSettings.activeSettings
        )
        changeSecondaryOrientation(layoutOption)
    }

    fun disableSecondaryDisplay() {
        CitraSettings.activeSettings.setByCurrentState(
            BooleanSetting.ENABLE_SECONDARY_DISPLAY,
            false
        )
        SettingsFile.saveSetting(
            BooleanSetting.ENABLE_SECONDARY_DISPLAY,
            CitraSettings.activeSettings
        )
    }

    /**
     * Shows the next frames so, without storing it: that is for [saveScreenUpscaling].
     */
    fun changeScreenUpscaling(
        upscaling: Int,
        sharpness: Int,
        bottomScreen: Boolean,
        outputResolution: Int,
        supersampling: Boolean
    ) {
        val settings = CitraSettings.activeSettings
        settings.setByCurrentState(IntSetting.SCREEN_UPSCALING, upscaling)
        settings.setByCurrentState(IntSetting.SCREEN_UPSCALING_SHARPNESS, sharpness)
        settings.setByCurrentState(BooleanSetting.SCREEN_UPSCALING_BOTTOM, bottomScreen)
        settings.setByCurrentState(IntSetting.OUTPUT_RESOLUTION, outputResolution)
        settings.setByCurrentState(BooleanSetting.SCREEN_SUPERSAMPLING, supersampling)
        // (Only these, as reloading all settings interrupts the sound)
        NativeLibrary.setScreenUpscaling(
            upscaling,
            sharpness,
            bottomScreen,
            outputResolution,
            supersampling
        )
    }

    fun saveScreenUpscaling() {
        val settings = CitraSettings.activeSettings
        SettingsFile.saveSetting(IntSetting.SCREEN_UPSCALING, settings)
        SettingsFile.saveSetting(IntSetting.SCREEN_UPSCALING_SHARPNESS, settings)
        SettingsFile.saveSetting(BooleanSetting.SCREEN_UPSCALING_BOTTOM, settings)
        SettingsFile.saveSetting(IntSetting.OUTPUT_RESOLUTION, settings)
        SettingsFile.saveSetting(BooleanSetting.SCREEN_SUPERSAMPLING, settings)
    }

    /**
     * Applies latency mode and run-ahead frame count live without persisting until
     * [saveLatencySettings] is called.
     */
    fun changeLatencySettings(latencyMode: Int, runAheadFrames: Int) {
        val settings = CitraSettings.activeSettings
        settings.setByCurrentState(IntSetting.LATENCY_MODE, latencyMode)
        settings.setByCurrentState(IntSetting.RUN_AHEAD_FRAMES, runAheadFrames)
        // Update directly to avoid reloadSettings() interrupting audio or recreating surfaces
        NativeLibrary.setLatencySettings(latencyMode, runAheadFrames)
    }

    fun saveLatencySettings() {
        val settings = CitraSettings.activeSettings
        SettingsFile.saveSetting(IntSetting.LATENCY_MODE, settings)
        SettingsFile.saveSetting(IntSetting.RUN_AHEAD_FRAMES, settings)
    }

    fun toggleScreenUpright() {
        val uprightBoolean = CitraSettings.activeSettings.get(BooleanSetting.UPRIGHT_SCREEN)
        CitraSettings.activeSettings.setByCurrentState(
            BooleanSetting.UPRIGHT_SCREEN,
            !uprightBoolean
        )
        SettingsFile.saveSetting(BooleanSetting.UPRIGHT_SCREEN, CitraSettings.activeSettings)
        NativeLibrary.reloadSettings()
        NativeLibrary.updateFramebuffer(NativeLibrary.isPortraitMode())
    }
}
