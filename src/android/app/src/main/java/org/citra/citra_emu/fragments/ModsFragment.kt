// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

package org.citra.citra_emu.fragments

import android.net.Uri
import android.os.Bundle
import android.util.TypedValue
import android.view.Gravity
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import androidx.fragment.app.Fragment
import androidx.fragment.app.activityViewModels
import androidx.lifecycle.lifecycleScope
import androidx.navigation.findNavController
import androidx.navigation.fragment.navArgs
import com.google.android.material.checkbox.MaterialCheckBox
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.textview.MaterialTextView
import com.google.android.material.transition.MaterialSharedAxis
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.citra.citra_emu.NativeLibrary
import org.citra.citra_emu.R
import org.citra.citra_emu.databinding.FragmentModsBinding
import org.citra.citra_emu.features.settings.model.BooleanSetting
import org.citra.citra_emu.features.settings.model.CitraSettings
import org.citra.citra_emu.features.settings.model.StringSetting
import org.citra.citra_emu.features.settings.utils.SettingsFile
import org.citra.citra_emu.utils.BundledMods
import org.citra.citra_emu.utils.ExternalMods
import org.citra.citra_emu.viewmodel.HomeViewModel

/**
 * A game's mods: the app's built-in mods (BundledMods) and user-imported external mod folders
 * (ExternalMods). Built-in frame-rate mods exclude each other while add-ons and compatible
 * external mods can be enabled together; potential conflicts warn the user on selection.
 */
class ModsFragment : Fragment() {
    private var _binding: FragmentModsBinding? = null
    private val binding get() = _binding!!

    private val homeViewModel: HomeViewModel by activityViewModels()
    private val args by navArgs<ModsFragmentArgs>()

    private val gameId get() = String.format("%016X", args.titleId)

    /** The game's built-in mods: frame-rate mods and add-ons (see BundledMods.Mod.addon) */
    private var mods: List<BundledMods.Mod> = emptyList()

    /** Imported external mods stored under load/mods/<TITLE_ID>/external/ */
    private var externalMods: List<ExternalMods.Mod> = emptyList()
    private var hasLegacyMods: Boolean = false
    private var isImporting: Boolean = false

    private val addExternalModLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
            if (uri != null) {
                importExternalMod(uri)
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enterTransition = MaterialSharedAxis(MaterialSharedAxis.X, true)
        returnTransition = MaterialSharedAxis(MaterialSharedAxis.X, false)
        reenterTransition = MaterialSharedAxis(MaterialSharedAxis.X, false)
    }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentModsBinding.inflate(inflater)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        homeViewModel.setNavigationVisibility(visible = false, animated = true)
        homeViewModel.setStatusBarShadeVisibility(visible = false)

        binding.toolbarMods.subtitle = args.gameTitle
        binding.toolbarMods.setNavigationOnClickListener {
            binding.root.findNavController().popBackStack()
        }
        binding.buttonAddExternalMod.setOnClickListener {
            if (!isImporting) {
                addExternalModLauncher.launch(null)
            }
        }

        mods = BundledMods.modsFor(requireContext(), args.titleId)
        if (mods.isEmpty()) {
            binding.groupMods.visibility = View.GONE
            binding.textNoMods.visibility = View.VISIBLE
        } else {
            showMods()
        }

        refreshExternalMods()
        setInsets()
    }

    override fun onDestroyView() {
        super.onDestroyView()
        _binding = null
    }

    /** The frame-rate mod ("" for none) and the add-ons a setting's value names ("fps60+freecam") */
    private fun split(value: String): Pair<String, Set<String>> {
        val parts = value.split('+').filter { it.isNotEmpty() }
        val fps = parts.firstOrNull { part -> mods.any { it.id == part && !it.addon } } ?: ""
        val addons = parts.filter { part -> mods.any { it.id == part && it.addon } }.toSet()
        return fps to addons
    }

    /** The setting's value for a frame-rate mod and add-ons ("" for none) */
    private fun join(fps: String, addons: Set<String>): String =
        (listOf(fps).filter { it.isNotEmpty() } + addons.sorted()).joinToString("+")

    private fun parseExternalIds(value: String): List<String> =
        value.split('+').filter { it.isNotEmpty() }.distinct()

    private fun enabledExternalModsFrom(settings: CitraSettings): List<ExternalMods.Mod> {
        val enabledIds = parseExternalIds(settings.get(StringSetting.EXTERNAL_MODS)).toSet()
        return externalMods.filter { it.id in enabledIds }
    }

    private fun enabledBuiltInModsFrom(settings: CitraSettings): List<BundledMods.Mod> {
        val (fps, addons) = split(settings.get(StringSetting.FPS_MOD))
        val wideOn = settings.get(BooleanSetting.WIDE_TOP_SCREEN)
        return mods.filter { mod ->
            when {
                mod.wide -> wideOn
                mod.addon -> mod.id in addons
                else -> mod.id == fps
            }
        }
    }

    /** Built-in mods list: frame-rate mods (slowest first), then add-ons */
    private fun showMods() {
        if (_binding == null || mods.isEmpty()) return
        val settings = loadGameSettings()
        val (fps, addons) = split(settings.get(StringSetting.FPS_MOD))
        val wideOn = settings.get(BooleanSetting.WIDE_TOP_SCREEN)
        val does120 = BundledMods.screenDoes120Hz(requireActivity())
        val group = binding.groupMods
        group.removeAllViews()

        for (mod in mods.sortedBy { it.addon }) {
            val on = when {
                mod.wide -> wideOn
                mod.addon -> mod.id in addons
                else -> mod.id == fps
            }
            val after = when {
                mod.wide && on -> join(fps, addons - mod.id)
                mod.wide -> join(fps, addons + mod.id)
                mod.addon && on -> join(fps, addons - mod.id)
                mod.addon -> join(fps, addons + mod.id)
                on -> join("", addons)
                else -> join(mod.id, addons)
            }
            val needs120 = mod.refresh > 1
            val possible = on || !needs120 || does120

            group.addView(
                MaterialCheckBox(requireContext()).apply {
                    text = mod.name
                    isChecked = on
                    isEnabled = possible
                    setOnCheckedChangeListener { _, checked ->
                        if (checked == on) return@setOnCheckedChangeListener
                        if (!checked) {
                            saveBuiltIn(after, if (mod.wide) false else null)
                            binding.root.post { if (_binding != null) showMods() }
                        } else {
                            onEnableBuiltInRequested(mod, after, if (mod.wide) true else null)
                        }
                    }
                }
            )

            val lines = mutableListOf<String>()
            if (mod.description.isNotEmpty()) {
                lines += mod.description
            }
            if (mod.version.isNotEmpty()) {
                lines += getString(R.string.mods_for_version, mod.version)
            }
            if (mod.credit.isNotEmpty()) {
                lines += getString(R.string.mods_credit, mod.credit)
            }
            if (needs120 && !does120) {
                lines += getString(R.string.mods_needs_120hz)
            }
            group.addView(
                MaterialTextView(requireContext()).apply {
                    text = lines.joinToString("\n")
                    setTextAppearance(
                        com.google.android.material.R.style.TextAppearance_Material3_BodySmall
                    )
                    isEnabled = possible
                    alpha = if (possible) 0.8f else 0.5f
                    val indent = (32 * resources.displayMetrics.density).toInt()
                    val gap = (8 * resources.displayMetrics.density).toInt()
                    updatePadding(left = indent, bottom = gap)
                }
            )
        }
    }

    private fun refreshExternalMods() {
        val ctx = context?.applicationContext ?: return
        val tid = gameId
        viewLifecycleOwner.lifecycleScope.launch {
            val (loaded, legacy) = withContext(Dispatchers.IO) {
                ExternalMods.list(ctx, tid) to ExternalMods.hasLegacyLooseMods(ctx, tid)
            }
            if (_binding == null) return@launch
            externalMods = loaded
            hasLegacyMods = legacy
            // Prune any stale external mod IDs whose folders were deleted outside the app
            val validIds = externalMods.map { it.id }.toSet()
            val settings = loadGameSettings()
            val currentIds = parseExternalIds(settings.get(StringSetting.EXTERNAL_MODS))
            val pruned = currentIds.filter { it in validIds }
            if (pruned.size != currentIds.size) {
                saveExternal(pruned)
            }
            showExternalMods()
        }
    }

    private fun showExternalMods() {
        if (_binding == null) return
        val settings = loadGameSettings()
        val enabledIds = parseExternalIds(settings.get(StringSetting.EXTERNAL_MODS))
        val enabledSet = enabledIds.toSet()
        val group = binding.groupExternalMods
        group.removeAllViews()

        if (externalMods.isEmpty()) {
            binding.textNoExternalMods.visibility = View.VISIBLE
        } else {
            binding.textNoExternalMods.visibility = View.GONE
            val density = resources.displayMetrics.density
            val indent = (32 * density).toInt()
            val gap = (8 * density).toInt()
            val btnSize = (40 * density).toInt()

            val selectableBg = TypedValue()
            requireContext().theme.resolveAttribute(
                android.R.attr.selectableItemBackgroundBorderless,
                selectableBg,
                true
            )

            for (mod in externalMods) {
                val on = mod.id in enabledSet
                val row = LinearLayout(requireContext()).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT
                    )
                }
                val checkBox = MaterialCheckBox(requireContext()).apply {
                    text = mod.name
                    isChecked = on
                    layoutParams = LinearLayout.LayoutParams(
                        0,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        1f
                    )
                    setOnCheckedChangeListener { _, checked ->
                        if (checked == on) return@setOnCheckedChangeListener
                        if (!checked) {
                            saveExternal(enabledIds.filter { it != mod.id })
                            binding.root.post { if (_binding != null) showExternalMods() }
                        } else {
                            onEnableExternalRequested(mod, enabledIds)
                        }
                    }
                }
                val deleteButton = ImageButton(requireContext()).apply {
                    setImageResource(R.drawable.ic_delete)
                    setBackgroundResource(selectableBg.resourceId)
                    contentDescription = getString(R.string.mods_delete_content_desc, mod.name)
                    layoutParams = LinearLayout.LayoutParams(btnSize, btnSize)
                    setOnClickListener { confirmDeleteExternalMod(mod) }
                }
                row.addView(checkBox)
                row.addView(deleteButton)
                group.addView(row)

                group.addView(
                    MaterialTextView(requireContext()).apply {
                        text = mod.summary
                        setTextAppearance(
                            com.google.android.material.R.style.TextAppearance_Material3_BodySmall
                        )
                        alpha = 0.8f
                        updatePadding(left = indent, bottom = gap)
                    }
                )
            }
        }

        if (hasLegacyMods) {
            binding.textLegacyModsHint.text = getString(R.string.mods_external_legacy_hint, gameId)
            binding.textLegacyModsHint.visibility = View.VISIBLE
        } else {
            binding.textLegacyModsHint.visibility = View.GONE
        }
    }

    private fun importExternalMod(treeUri: Uri) {
        val ctx = context?.applicationContext ?: return
        val tid = gameId
        isImporting = true
        binding.buttonAddExternalMod.isEnabled = false
        binding.progressImportMod.visibility = View.VISIBLE

        viewLifecycleOwner.lifecycleScope.launch {
            val result = withContext(Dispatchers.IO) {
                ExternalMods.importFolder(ctx, tid, treeUri)
            }
            if (_binding == null) return@launch
            isImporting = false
            binding.buttonAddExternalMod.isEnabled = true
            binding.progressImportMod.visibility = View.GONE

            val imported = result.mod
            if (imported == null) {
                Toast.makeText(
                    requireContext(),
                    result.error ?: getString(R.string.mods_external_copy_failed),
                    Toast.LENGTH_LONG
                ).show()
                return@launch
            }

            // Reload list and attempt to auto-enable (checking conflicts first)
            val updatedList = withContext(Dispatchers.IO) {
                ExternalMods.list(ctx, tid)
            }
            if (_binding == null) return@launch
            externalMods = updatedList
            val settings = loadGameSettings()
            val currentExtIds = parseExternalIds(settings.get(StringSetting.EXTERNAL_MODS))
            val enabledExternals = enabledExternalModsFrom(settings)
            val enabledBuiltIns = enabledBuiltInModsFrom(settings)
            val conflicts = withContext(Dispatchers.IO) {
                ExternalMods.checkConflictsForExternal(
                    ctx,
                    tid,
                    imported,
                    enabledExternals,
                    enabledBuiltIns
                )
            }
            if (_binding == null) return@launch

            Toast.makeText(
                requireContext(),
                getString(R.string.mods_external_added, imported.name),
                Toast.LENGTH_SHORT
            ).show()

            if (conflicts.isEmpty()) {
                saveExternal(currentExtIds + imported.id)
                showExternalMods()
            } else {
                showExternalMods()
                showConflictDialog(
                    modName = imported.name,
                    conflicts = conflicts,
                    negativeText = getString(R.string.mods_conflict_keep_disabled),
                    onConfirm = {
                        saveExternal(currentExtIds + imported.id)
                        if (_binding != null) showExternalMods()
                    },
                    onCancel = {
                        if (_binding != null) showExternalMods()
                    }
                )
            }
        }
    }

    private fun onEnableBuiltInRequested(
        candidate: BundledMods.Mod,
        afterValue: String,
        wideToggle: Boolean?
    ) {
        val ctx = context?.applicationContext ?: return
        val tid = gameId
        val settings = loadGameSettings()
        val enabledExternals = enabledExternalModsFrom(settings)
        // Other built-ins that remain enabled after choosing `candidate`
        val otherBuiltIns = enabledBuiltInModsFrom(settings).filter { other ->
            other.id != candidate.id && (candidate.addon || other.addon)
        }

        viewLifecycleOwner.lifecycleScope.launch {
            val conflicts = withContext(Dispatchers.IO) {
                ExternalMods.checkConflictsForBuiltIn(
                    ctx,
                    tid,
                    candidate,
                    otherBuiltIns,
                    enabledExternals
                )
            }
            if (_binding == null) return@launch
            if (conflicts.isEmpty()) {
                saveBuiltIn(afterValue, wideToggle)
                showMods()
            } else {
                showConflictDialog(
                    modName = candidate.name,
                    conflicts = conflicts,
                    negativeText = getString(android.R.string.cancel),
                    onConfirm = {
                        saveBuiltIn(afterValue, wideToggle)
                        if (_binding != null) showMods()
                    },
                    onCancel = {
                        if (_binding != null) showMods()
                    }
                )
            }
        }
    }

    private fun onEnableExternalRequested(
        candidate: ExternalMods.Mod,
        currentExternalIds: List<String>
    ) {
        val ctx = context?.applicationContext ?: return
        val tid = gameId
        val settings = loadGameSettings()
        val enabledExternals = enabledExternalModsFrom(settings)
        val enabledBuiltIns = enabledBuiltInModsFrom(settings)

        viewLifecycleOwner.lifecycleScope.launch {
            val conflicts = withContext(Dispatchers.IO) {
                ExternalMods.checkConflictsForExternal(
                    ctx,
                    tid,
                    candidate,
                    enabledExternals,
                    enabledBuiltIns
                )
            }
            if (_binding == null) return@launch
            if (conflicts.isEmpty()) {
                saveExternal(currentExternalIds + candidate.id)
                showExternalMods()
            } else {
                showConflictDialog(
                    modName = candidate.name,
                    conflicts = conflicts,
                    negativeText = getString(android.R.string.cancel),
                    onConfirm = {
                        saveExternal(currentExternalIds + candidate.id)
                        if (_binding != null) showExternalMods()
                    },
                    onCancel = {
                        if (_binding != null) showExternalMods()
                    }
                )
            }
        }
    }

    private fun showConflictDialog(
        modName: String,
        conflicts: List<ExternalMods.Conflict>,
        negativeText: String,
        onConfirm: () -> Unit,
        onCancel: () -> Unit
    ) {
        val details = conflicts.joinToString("\n\n") { "• ${it.otherName}: ${it.reason}" }
        MaterialAlertDialogBuilder(requireContext())
            .setTitle(R.string.mods_conflict_title)
            .setMessage(getString(R.string.mods_conflict_message, modName, details))
            .setPositiveButton(R.string.mods_conflict_enable_anyway) { _, _ -> onConfirm() }
            .setNegativeButton(negativeText) { _, _ -> onCancel() }
            .setOnCancelListener { onCancel() }
            .show()
    }

    private fun confirmDeleteExternalMod(mod: ExternalMods.Mod) {
        MaterialAlertDialogBuilder(requireContext())
            .setTitle(R.string.mods_delete_title)
            .setMessage(getString(R.string.mods_delete_message, mod.name))
            .setPositiveButton(R.string.mods_delete_confirm) { _, _ ->
                val ctx = context?.applicationContext ?: return@setPositiveButton
                val tid = gameId
                viewLifecycleOwner.lifecycleScope.launch {
                    withContext(Dispatchers.IO) {
                        ExternalMods.delete(ctx, tid, mod.id)
                    }
                    if (_binding == null) return@launch
                    val settings = loadGameSettings()
                    val remaining = parseExternalIds(settings.get(StringSetting.EXTERNAL_MODS))
                        .filter { it != mod.id }
                    saveExternal(remaining)
                    refreshExternalMods()
                }
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    /** Global settings with this game's own overrides layered on top */
    private fun loadGameSettings(): CitraSettings {
        val settings = CitraSettings()
        SettingsFile.loadGlobalSettings(settings)
        SettingsFile.loadCustomSettings(settings, gameId)
        return settings
    }

    private fun saveBuiltIn(modId: String, wideToggle: Boolean? = null) {
        val settings = loadGameSettings()
        if (modId.isEmpty()) {
            settings.clearOverride(StringSetting.FPS_MOD)
        } else {
            settings.setOverride(StringSetting.FPS_MOD, modId)
        }
        if (wideToggle != null) {
            settings.setOverride(BooleanSetting.WIDE_TOP_SCREEN, wideToggle)
        }
        SettingsFile.saveCustomFile(settings)
        if (CitraSettings.activeSettings.gameId == gameId) {
            if (modId.isEmpty()) {
                CitraSettings.activeSettings.clearOverride(StringSetting.FPS_MOD)
            } else {
                CitraSettings.activeSettings.setOverride(StringSetting.FPS_MOD, modId)
            }
            if (wideToggle != null) {
                CitraSettings.activeSettings.setOverride(BooleanSetting.WIDE_TOP_SCREEN, wideToggle)
                NativeLibrary.reloadSettings()
            }
        }
    }

    private fun saveExternal(modIds: List<String>) {
        val value = modIds.distinct().joinToString("+")
        val settings = loadGameSettings()
        if (value.isEmpty()) {
            settings.clearOverride(StringSetting.EXTERNAL_MODS)
        } else {
            settings.setOverride(StringSetting.EXTERNAL_MODS, value)
        }
        SettingsFile.saveCustomFile(settings)
        if (CitraSettings.activeSettings.gameId == gameId) {
            if (value.isEmpty()) {
                CitraSettings.activeSettings.clearOverride(StringSetting.EXTERNAL_MODS)
            } else {
                CitraSettings.activeSettings.setOverride(StringSetting.EXTERNAL_MODS, value)
            }
        }
    }

    private fun setInsets() = ViewCompat.setOnApplyWindowInsetsListener(
        binding.root
    ) { _: View, windowInsets: WindowInsetsCompat ->
        val barInsets = windowInsets.getInsets(WindowInsetsCompat.Type.systemBars())
        val cutoutInsets = windowInsets.getInsets(WindowInsetsCompat.Type.displayCutout())
        val leftInsets = barInsets.left + cutoutInsets.left
        val rightInsets = barInsets.right + cutoutInsets.right

        val mlpAppBar = binding.toolbarMods.layoutParams as ViewGroup.MarginLayoutParams
        mlpAppBar.leftMargin = leftInsets
        mlpAppBar.rightMargin = rightInsets
        binding.toolbarMods.layoutParams = mlpAppBar

        val mlpList = binding.scrollMods.layoutParams as ViewGroup.MarginLayoutParams
        mlpList.leftMargin = leftInsets
        mlpList.rightMargin = rightInsets
        binding.scrollMods.layoutParams = mlpList

        binding.scrollMods.updatePadding(bottom = barInsets.bottom)
        windowInsets
    }
}
