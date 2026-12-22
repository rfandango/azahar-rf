// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

package org.citra.citra_emu.viewmodel

import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.citra.citra_emu.CitraApplication
import org.citra.citra_emu.R
import org.citra.citra_emu.utils.FileUtil.asDocumentFile
import org.citra.citra_emu.utils.GpuDriverHelper
import org.citra.citra_emu.utils.GpuDriverMetadata

class DriverViewModel : ViewModel() {
    val areDriversLoading get() = _areDriversLoading.asStateFlow()
    private val _areDriversLoading = MutableStateFlow(false)

    val isDriverReady get() = _isDriverReady.asStateFlow()
    private val _isDriverReady = MutableStateFlow(true)

    val isDeletingDrivers get() = _isDeletingDrivers.asStateFlow()
    private val _isDeletingDrivers = MutableStateFlow(false)

    val driverList get() = _driverList.asStateFlow()
    private val _driverList = MutableStateFlow(mutableListOf<Pair<Uri, GpuDriverMetadata>>())

    var previouslySelectedDriver = 0
    var selectedDriver = -1

    private val _selectedDriverMetadata =
        MutableStateFlow(
            GpuDriverHelper.currentDriverData.name
                ?: CitraApplication.appContext.getString(R.string.system_gpu_driver)
        )
    val selectedDriverMetadata: StateFlow<String> get() = _selectedDriverMetadata

    private val _newDriverInstalled = MutableStateFlow(false)
    val newDriverInstalled: StateFlow<Boolean> get() = _newDriverInstalled

    val driversToDelete = mutableListOf<Uri>()

    val isInteractionAllowed
        get() = !areDriversLoading.value && isDriverReady.value && !isDeletingDrivers.value

    init {
        _areDriversLoading.value = true
        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                val drivers = GpuDriverHelper.getDrivers()
                for (i in drivers.indices) {
                    if (GpuDriverHelper.isCurrentDriver(drivers[i])) {
                        setSelectedDriverIndex(i)
                        break
                    }
                }

                _driverList.value = drivers
                _areDriversLoading.value = false
            }
        }
    }

    fun setSelectedDriverIndex(value: Int) {
        if (selectedDriver != -1) {
            previouslySelectedDriver = selectedDriver
        }
        selectedDriver = value
    }

    fun setNewDriverInstalled(value: Boolean) {
        _newDriverInstalled.value = value
    }

    fun addDriver(driverData: Pair<Uri, GpuDriverMetadata>) {
        val driverIndex = _driverList.value.indexOfFirst { it == driverData }
        if (driverIndex == -1) {
            setSelectedDriverIndex(_driverList.value.size)
            _driverList.value.add(driverData)
            _selectedDriverMetadata.value = driverData.second.name
                ?: CitraApplication.appContext.getString(R.string.system_gpu_driver)
        } else {
            setSelectedDriverIndex(driverIndex)
        }
    }

    fun removeDriver(driverData: Pair<Uri, GpuDriverMetadata>) {
        _driverList.value.remove(driverData)
    }

    fun onCloseDriverManager() {
        val pendingDeletes = driversToDelete.toList()
        driversToDelete.clear()
        val driver = driverList.value.getOrNull(selectedDriver)
        val shouldInstall = driver != null && !GpuDriverHelper.isCurrentDriver(driver)

        if (pendingDeletes.isEmpty() && !shouldInstall) {
            return
        }

        if (pendingDeletes.isNotEmpty()) {
            _isDeletingDrivers.value = true
        }
        if (shouldInstall) {
            _isDriverReady.value = false
        }

        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                if (pendingDeletes.isNotEmpty()) {
                    try {
                        for (driverUri in pendingDeletes) {
                            val toDelete = driverUri.asDocumentFile() ?: continue
                            if (toDelete.exists()) {
                                toDelete.delete()
                            }
                        }
                    } finally {
                        _isDeletingDrivers.value = false
                    }
                }

                if (!shouldInstall || driver == null) {
                    return@withContext
                }

                try {
                    if (driver.first == GpuDriverHelper.SYSTEM_DRIVER) {
                        GpuDriverHelper.installSystemDriver()
                        return@withContext
                    }
                    if (driver.first == GpuDriverHelper.BUILT_IN_DRIVER) {
                        GpuDriverHelper.installBuiltInDriver()
                        return@withContext
                    }

                    val driverToInstall = driver.first.asDocumentFile()
                    if (driverToInstall != null && driverToInstall.exists()) {
                        GpuDriverHelper.installCustomDriverPartial(driverToInstall.uri)
                    } else {
                        GpuDriverHelper.installDefaultDriver()
                    }
                } finally {
                    setDriverReady()
                }
            }
        }
    }

    private fun setDriverReady() {
        _isDriverReady.value = true
        _selectedDriverMetadata.value = GpuDriverHelper.currentDriverData.name
            ?: CitraApplication.appContext.getString(R.string.system_gpu_driver)
        // The driver that was selected may not have worked here
        val index = driverList.value.indexOfFirst { GpuDriverHelper.isCurrentDriver(it) }
        if (index != -1 && index != selectedDriver) {
            setSelectedDriverIndex(index)
        }
    }
}
