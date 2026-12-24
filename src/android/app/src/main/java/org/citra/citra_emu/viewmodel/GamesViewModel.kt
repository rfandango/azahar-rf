// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

package org.citra.citra_emu.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.citra.citra_emu.features.settings.model.BooleanSetting
import org.citra.citra_emu.features.settings.model.CitraSettings
import org.citra.citra_emu.model.Game
import org.citra.citra_emu.utils.GameHelper
import org.citra.citra_emu.utils.GameMetadataCache

class GamesViewModel : ViewModel() {
    val games get() = _games.asStateFlow()
    private val _games = MutableStateFlow(emptyList<Game>())

    val searchedGames get() = _searchedGames.asStateFlow()
    private val _searchedGames = MutableStateFlow(emptyList<Game>())

    val isReloading get() = _isReloading.asStateFlow()
    private val _isReloading = MutableStateFlow(false)

    val shouldSwapData get() = _shouldSwapData.asStateFlow()
    private val _shouldSwapData = MutableStateFlow(false)

    val shouldScrollToTop get() = _shouldScrollToTop.asStateFlow()
    private val _shouldScrollToTop = MutableStateFlow(false)

    val searchFocused get() = _searchFocused.asStateFlow()
    private val _searchFocused = MutableStateFlow(false)

    init {
        _isReloading.value = true
        viewModelScope.launch {
            val cachedGames = withContext(Dispatchers.IO) {
                GameMetadataCache.loadInitialGames()
            }
            if (cachedGames.isNotEmpty() && _games.value.isEmpty()) {
                GameHelper.cachedGameList = cachedGames.toMutableList()
                setGames(cachedGames)
            }
            runReloadLoop(directoryChanged = false)
        }
    }

    // All that was found, of which the list shows a part
    private var foundGames = emptyList<Game>()

    fun setGames(games: List<Game>) {
        foundGames = games
        updateShownGames()
    }

    /** Also to be called when the settings can have changed: the console model is among them. */
    fun updateShownGames() {
        val isNew3ds = CitraSettings.activeSettings.get(BooleanSetting.NEW_3DS)
        val sortedList = GameHelper.withoutDuplicates(foundGames, isNew3ds).sortedWith(
            compareBy(
                { it.title.lowercase(Locale.getDefault()) },
                { it.path }
            )
        )
        val filteredList = sortedList.filter {
            if (it.isSystemTitle) {
                it.isVisibleSystemTitle
            } else {
                true
            }
        }

        if (!sameGameList(_games.value, filteredList)) {
            _games.value = filteredList
        }
    }

    private fun sameGameList(a: List<Game>, b: List<Game>): Boolean {
        if (a.size != b.size) return false
        for (i in a.indices) {
            val x = a[i]
            val y = b[i]
            if (x.path != y.path ||
                x.title != y.title ||
                x.description != y.description ||
                x.company != y.company ||
                x.regions != y.regions ||
                x.titleId != y.titleId ||
                x.mediaType != y.mediaType ||
                x.filename != y.filename ||
                x.fileType != y.fileType ||
                x.isCompressed != y.isCompressed ||
                x.isInstalled != y.isInstalled ||
                x.isSystemTitle != y.isSystemTitle ||
                x.isVisibleSystemTitle != y.isVisibleSystemTitle ||
                x.valid != y.valid ||
                !x.icon.contentEquals(y.icon)
            ) {
                return false
            }
        }
        return true
    }

    fun setSearchedGames(games: List<Game>) {
        _searchedGames.value = games
    }

    fun setShouldSwapData(shouldSwap: Boolean) {
        _shouldSwapData.value = shouldSwap
    }

    fun setShouldScrollToTop(shouldScroll: Boolean) {
        _shouldScrollToTop.value = shouldScroll
    }

    fun setSearchFocused(searchFocused: Boolean) {
        _searchFocused.value = searchFocused
    }

    // What to search has changed while it was being searched
    private var reloadAgain = false

    fun reloadGames(directoryChanged: Boolean) {
        if (isReloading.value) {
            reloadAgain = reloadAgain || directoryChanged
            return
        }
        _isReloading.value = true

        viewModelScope.launch {
            runReloadLoop(directoryChanged)
        }
    }

    private suspend fun runReloadLoop(directoryChanged: Boolean) {
        var swapData = directoryChanged
        try {
            do {
                reloadAgain = false
                val scannedGames = withContext(Dispatchers.IO) {
                    GameHelper.getGames()
                }
                setGames(scannedGames)
                swapData = swapData || reloadAgain
            } while (reloadAgain)
        } finally {
            _isReloading.value = false
        }

        if (swapData) {
            setShouldSwapData(true)
        }
    }
}
