import AppKit
import SwiftUI

/// Native dark-mode Settings window following the Zen-Whisper + Brushed Steel + Liquid Glass design.
struct SettingsView: View {
    @Bindable var appState: LocalmocoAppState
    let permissions: PermissionsManager
    let onRetryHotkey: () -> Void
    @State private var newVocabTerm: String = ""
    @State private var modelCache = ModelCacheManager()

    var body: some View {
        let palette = appState.finish.palette

        HStack(spacing: 0) {
            sidebar(palette: palette)
                .padding(10)

            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    content(for: appState.selectedSettingsTab, palette: palette)
                }
                .frame(maxWidth: 520, alignment: .leading)
                .padding(.horizontal, 28)
                .padding(.vertical, 24)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        }
        .frame(minWidth: 740, minHeight: 500)
        .background(palette.canvasBackground)
        .preferredColorScheme(.dark)
    }

    // MARK: - Inset Liquid Glass Sidebar

    private func sidebar(palette: FinishPalette) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(SettingsTab.allCases) { tab in
                let isSelected = appState.selectedSettingsTab == tab
                Button {
                    appState.selectedSettingsTab = tab
                } label: {
                    Text(tab.rawValue)
                        .font(.system(size: 13, weight: isSelected ? .medium : .regular))
                        .foregroundStyle(isSelected ? palette.textPrimary : palette.textSecondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 7)
                        .background(
                            isSelected ? palette.activeSidebarPill : Color.clear,
                            in: RoundedRectangle(cornerRadius: 8, style: .continuous)
                        )
                }
                .buttonStyle(.plain)
            }

            Spacer()

            Divider()
                .overlay(palette.hairlineBorder)
                .padding(.vertical, 6)

            VStack(alignment: .leading, spacing: 4) {
                privacyStatusIndicator(palette: palette)
                Text("<40 MB idle · <400 ms p50")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(palette.textMuted)
            }
            .padding(.horizontal, 8)
            .padding(.bottom, 4)
        }
        // Top clearance keeps the first tab cleanly below the macOS `.hiddenTitleBar` traffic lights.
        .padding(.top, 36)
        .padding(.horizontal, 10)
        .padding(.bottom, 10)
        .frame(width: 184)
        .frame(maxHeight: .infinity)
        .liquidGlassSidebar()
    }

    // MARK: - Tab Content

    @ViewBuilder
    private func content(for tab: SettingsTab, palette: FinishPalette) -> some View {
        switch tab {
        case .general:
            generalTab(palette: palette)
        case .audio:
            audioTab(palette: palette)
        case .models:
            modelsTab(palette: palette)
        case .context:
            contextTab(palette: palette)
        case .privacy:
            privacyTab(palette: palette)
        case .history:
            historyTab(palette: palette)
        }
    }

    private func generalTab(palette: FinishPalette) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            sectionHeader(
                "General",
                subtitle: "Global shortcut, metallic finish, and floating dictation overlay.",
                palette: palette
            )

            settingsGroup(palette: palette) {
                settingRow(
                    "Push-to-Talk Key",
                    subtitle: "Hold to dictate, release to insert at your cursor.",
                    palette: palette,
                    showDivider: false
                ) {
                    keyCap(appState.pushToTalkLabel, palette: palette)
                }
                settingRow(
                    "Hands-Free Toggle",
                    subtitle: "Double-tap for longer dictation; press Esc to cancel.",
                    palette: palette
                ) {
                    Text(appState.handsFreeLabel)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(palette.textSecondary)
                }
                settingRow(
                    "Overlay Position",
                    subtitle: "Floats over full-screen Spaces without stealing focus.",
                    palette: palette
                ) {
                    Picker("", selection: $appState.hudPlacement) {
                        ForEach(HUDPlacementOption.allCases) { option in
                            Text(option.rawValue).tag(option)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 145)
                }
                toggleRow(
                    "Show Live Words While Speaking",
                    subtitle: "Turn off for a minimal ribbon-only glass capsule.",
                    isOn: $appState.showLiveWordsInHUD,
                    palette: palette
                )
            }

            settingsGroup(palette: palette) {
                settingRow(
                    "Metallic Finish",
                    subtitle: "Applies to the Settings canvas and Liquid Mercury Ribbon.",
                    palette: palette,
                    showDivider: false
                ) {
                    Picker("", selection: $appState.finish) {
                        ForEach(SteelFinish.allCases) { option in
                            Text(option.rawValue).tag(option)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 145)
                }
                toggleRow(
                    "Subtle Sound Cues",
                    subtitle: "Quiet tactile click on start and finish.",
                    isOn: $appState.soundCuesEnabled,
                    palette: palette
                )
                toggleRow(
                    "Launch at Login",
                    subtitle: "Runs quietly in the menu bar under 40 MB idle RAM.",
                    isOn: $appState.launchAtLogin,
                    palette: palette
                )
            }
        }
    }

    private func audioTab(palette: FinishPalette) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            sectionHeader(
                "Voice & Audio",
                subtitle: "Captured locally at 16 kHz mono PCM and discarded immediately after dictation.",
                palette: palette
            )

            HStack(spacing: 16) {
                Text("Live Input")
                    .font(.system(size: 12.5))
                    .foregroundStyle(palette.textSecondary)
                Spacer()
                LiquidMercuryRibbonView(
                    palette: palette,
                    amplitude: appState.liveAmplitude,
                    isActive: appState.liveAmplitude > 0.01
                )
                .frame(width: 180, height: 26)
                Spacer()
                Text("16 kHz")
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundStyle(palette.textMuted)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
            .settingsCard(palette: palette)

            settingsGroup(palette: palette) {
                settingRow(
                    "Microphone",
                    subtitle: "CoreAudio input device.",
                    palette: palette,
                    showDivider: false
                ) {
                    Picker("", selection: $appState.selectedMicrophone) {
                        ForEach(appState.availableMicrophones, id: \.self) { mic in
                            Text(mic).tag(mic)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 195)
                }
                settingRow(
                    "Language Mode",
                    subtitle: "Built-in Apple on-device speech supports English (en-US). Multilingual & EN + 中文 unlock with Qwen3-ASR.",
                    palette: palette
                ) {
                    let availableModes = LanguageModeOption.allCases.filter(\.isLiveBackendAvailable)
                    Picker("", selection: $appState.languageMode) {
                        ForEach(availableModes) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .disabled(availableModes.count <= 1)
                    .frame(width: 195)
                }
            }

            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text("Stage-0 Audio Frontend")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(palette.textSecondary)
                    Text("Preview · ONNX runtime pending")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(palette.statusWarning)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                }

                settingsGroup(palette: palette) {
                    toggleRow(
                        "Clear Voice (Noise Suppression)",
                        subtitle: "GTCRN (0.5 MB · 7 MB RAM · 0.41 ms) or DeepFilterNet3 (8.6 MB). Disabled until ONNX runtime is linked.",
                        isOn: $appState.clearVoiceEnabled,
                        palette: palette,
                        showDivider: false
                    )
                    settingRow(
                        "Denoiser Model",
                        subtitle: "Benchmarked: GTCRN (-14.5pp WER @ 0 dB white) · DeepFilterNet3 (-44 dB floor).",
                        palette: palette
                    ) {
                        Picker("", selection: $appState.selectedEnhancerModelID) {
                            ForEach(appState.enhancerModels) { model in
                                Text("\(model.name) (\(model.sizeLabel))").tag(model.id)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 215)
                    }
                    toggleRow(
                        "Neural VAD (Silero v6.3)",
                        subtitle: "2.2 MB · 0.06 ms/chunk · 0.92 F1 vs 0.71 energy gating. Disabled until ONNX runtime is linked.",
                        isOn: $appState.neuralVadEnabled,
                        palette: palette
                    )
                    toggleRow(
                        "Smart Turn (Hands-Free)",
                        subtitle: "8.7 MB · 17 ms CPU · 23 languages for 2× Right ⌘ pauses. Disabled until ONNX + Hands-Free turn wiring lands.",
                        isOn: $appState.smartTurnEnabled,
                        palette: palette
                    )
                }
                .disabled(true)
                .opacity(0.65)
            }

            DisclosureGroup(isExpanded: $appState.showAdvancedAudio) {
                VStack(alignment: .leading, spacing: 12) {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("VAD Sensitivity (Core Fallback)")
                                .font(.system(size: 12.5))
                                .foregroundStyle(palette.textSecondary)
                            Spacer()
                            Text("\(Int(appState.vadSensitivity * 100))%")
                                .font(.system(size: 12, design: .monospaced))
                                .foregroundStyle(palette.textPrimary)
                        }
                        Slider(value: $appState.vadSensitivity, in: 0.1...0.95)
                        Text("Configures Rust core EnergyVad when Apple speech engines are unavailable; higher detects quieter speech.")
                            .font(.system(size: 11.5))
                            .foregroundStyle(palette.textMuted)
                    }

                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Hands-Free Silence Timeout")
                                .font(.system(size: 12.5))
                                .foregroundStyle(palette.textSecondary)
                            Text("Pending live Hands-Free wiring")
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(palette.textMuted)
                            Spacer()
                            Text("\(Int(appState.silenceTimeoutMs.rounded())) ms")
                                .font(.system(size: 12, design: .monospaced))
                                .foregroundStyle(palette.textPrimary)
                        }
                        Slider(value: $appState.silenceTimeoutMs, in: 500...2_500, step: 50)
                            .disabled(true)
                        Text("Disabled until macOS Hands-Free capture routes through the Rust turn-detection loop.")
                            .font(.system(size: 11.5))
                            .foregroundStyle(palette.textMuted)
                    }
                    .opacity(0.65)
                }
                .padding(.top, 8)
            } label: {
                Text("Advanced audio settings (VAD & turn timeout)")
                    .font(.system(size: 12.5))
                    .foregroundStyle(palette.textMuted)
            }
        }
    }

    private func modelsTab(palette: FinishPalette) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(alignment: .top) {
                sectionHeader(
                    "Models",
                    subtitle: "Downloaded on demand and SHA-256 verified locally.",
                    palette: palette
                )
                Spacer()
                Text(appState.languageMode.rawValue)
                    .font(.system(size: 11.5))
                    .foregroundStyle(palette.textSecondary)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .settingsCard(palette: palette)
            }

            HStack(spacing: 12) {
                Text("Local Cache: \(modelCache.formattedTotalCacheSize)")
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(palette.textSecondary)
                Spacer()
                Button("Open Folder") {
                    modelCache.openCacheFolder()
                }
                .buttonStyle(.plain)
                .font(.system(size: 11.5))
                .foregroundStyle(palette.textSecondary)
                Button("Refresh") {
                    Task { await refreshModelCacheStatuses() }
                }
                .buttonStyle(.plain)
                .font(.system(size: 11.5))
                .foregroundStyle(palette.textSecondary)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
            .settingsCard(palette: palette)

            if let errorMessage = modelCache.lastErrorMessage {
                Text(errorMessage)
                    .font(.system(size: 12))
                    .foregroundStyle(palette.statusError)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .settingsCard(palette: palette)
            }

            modelList(
                title: "Speech Recognition",
                models: appState.asrModels,
                selectedID: $appState.selectedAsrModelID,
                palette: palette
            )

            modelList(
                title: "Local Cleanup",
                models: appState.cleanupModels,
                selectedID: $appState.selectedCleanupModelID,
                palette: palette
            )

            modelList(
                title: "Audio Frontend (Stage-0)",
                models: appState.enhancerModels + appState.vadModels + appState.turnModels,
                selectedID: nil,
                palette: palette
            )

            let cachedLegacyModels = appState.legacyCatalogModels.filter { entry in
                guard let status = modelCache.statuses[entry.id] else { return false }
                switch status {
                case .installed, .corrupted:
                    return true
                case .builtIn, .missing, .unknown:
                    return false
                }
            }
            if !cachedLegacyModels.isEmpty {
                legacyCachedModelsList(models: cachedLegacyModels, palette: palette)
            }

            settingsGroup(palette: palette) {
                toggleRow(
                    "Keep Cleanup Model Warm",
                    subtitle: "Auto-unloads after \(DictationCoordinator.idleUnloadDelayMinutes) minutes idle to stay under 40 MB RAM.",
                    isOn: $appState.keepCleanupWarm,
                    palette: palette,
                    showDivider: false
                )
            }
        }
        .task {
            await refreshModelCacheStatuses()
        }
    }

    private var allManagedModelIDs: [String] {
        (
            appState.asrModels
                + appState.cleanupModels
                + appState.enhancerModels
                + appState.vadModels
                + appState.turnModels
        ).map(\.id) + appState.legacyCatalogModels.map(\.id)
    }

    private func legacyCachedModelsList(
        models: [LocalmocoAppState.LegacyModelEntry],
        palette: FinishPalette
    ) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Cached Legacy Models")
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(palette.textSecondary)

            VStack(spacing: 0) {
                ForEach(Array(models.enumerated()), id: \.element.id) { index, entry in
                    if index > 0 {
                        Divider().overlay(palette.hairlineBorder)
                    }

                    HStack(spacing: 10) {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 8) {
                                Text(entry.name)
                                    .font(.system(size: 13, weight: .medium))
                                    .foregroundStyle(palette.textPrimary)
                                if let cacheStatus = modelCache.statuses[entry.id] {
                                    Text(cacheStatus.displayLabel)
                                        .font(.system(size: 11))
                                        .foregroundStyle(cacheStatusColor(for: cacheStatus, palette: palette))
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                                }
                            }
                            Text("No longer in curated picker · remove to reclaim disk space")
                                .font(.system(size: 11))
                                .foregroundStyle(palette.textMuted)
                        }
                        Spacer()
                        Button("Remove") {
                            let allIDs = allManagedModelIDs
                            Task { await modelCache.remove(modelID: entry.id, allModelIDs: allIDs) }
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 11.5))
                        .foregroundStyle(palette.statusError)
                        .disabled(modelCache.busyModelIDs.contains(entry.id))
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                }
            }
            .settingsCard(palette: palette)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
    }

    private func refreshModelCacheStatuses() async {
        appState.llamaServerAvailable = LocalLlamaCleanupRunner.findServerBinary() != nil
        await modelCache.refresh(modelIDs: allManagedModelIDs)
    }

    private func modelList(
        title: String,
        models: [ModelOption],
        selectedID: Binding<String>?,
        palette: FinishPalette
    ) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(palette.textSecondary)

            VStack(spacing: 0) {
                ForEach(Array(models.enumerated()), id: \.element.id) { index, model in
                    let isLlamaCleanup = model.runtimeLabel == "llama.cpp Metal"
                    let isInstalledOnDisk: Bool = {
                        if case .installed = modelCache.statuses[model.id] { return true }
                        return false
                    }()
                    let isRuntimeReady = model.isLiveRuntimeAvailable
                        && (!isLlamaCleanup || (appState.llamaServerAvailable && isInstalledOnDisk))
                    let canSelect = selectedID != nil && isRuntimeReady
                    let isSelected = canSelect && selectedID?.wrappedValue == model.id
                    let verdict = model.compatibility(with: appState.languageMode)

                    if index > 0 {
                        Divider().overlay(palette.hairlineBorder)
                    }

                    HStack(spacing: 10) {
                        let rowSummary = HStack(spacing: 12) {
                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 8) {
                                    Text(model.name)
                                        .font(.system(size: 13, weight: .medium))
                                        .foregroundStyle(palette.textPrimary)
                                    Text(model.languageTag.rawValue)
                                        .font(.system(size: 11))
                                        .foregroundStyle(badgeColor(for: verdict, palette: palette))
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                                    if model.id == "apple-speech-analyzer" {
                                        Text(appState.speechAnalyzerAvailable ? "Ready (macOS 26)" : "Fallback (SFSpeech)")
                                            .font(.system(size: 11))
                                            .foregroundStyle(appState.speechAnalyzerAvailable ? palette.statusVerified : palette.statusWarning)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                                    } else if let cacheStatus = modelCache.statuses[model.id] {
                                        let badgeText: String = if !model.isLiveRuntimeAvailable && isInstalledOnDisk {
                                            "\(cacheStatus.displayLabel) · Cache only"
                                        } else {
                                            cacheStatus.displayLabel
                                        }
                                        Text(badgeText)
                                            .font(.system(size: 11))
                                            .foregroundStyle(cacheStatusColor(for: cacheStatus, palette: palette))
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                                    }
                                    if isLlamaCleanup && !appState.llamaServerAvailable {
                                        Text("Needs llama.cpp")
                                            .font(.system(size: 11))
                                            .foregroundStyle(palette.statusWarning)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(Color.white.opacity(0.04), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                                    } else if (model.id == "silero-vad-v6" || model.id == "smart-turn-v3") && !appState.onnxRuntimeAvailable {
                                        Text("Needs onnxruntime")
                                            .font(.system(size: 11))
                                            .foregroundStyle(palette.statusWarning)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(Color.white.opacity(0.04), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                                    } else if model.id == LocalParakeetCoreMLRunner.modelID && !LocalParakeetCoreMLRunner.isSupportedOS {
                                        Text("Requires macOS 15+")
                                            .font(.system(size: 11))
                                            .foregroundStyle(palette.statusWarning)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(Color.white.opacity(0.04), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                                    } else if !model.isLiveRuntimeAvailable && selectedID != nil {
                                        Text("Runner pending")
                                            .font(.system(size: 11))
                                            .foregroundStyle(palette.textMuted)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(Color.white.opacity(0.04), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                                    }
                                }
                                if let metrics = model.metrics {
                                    modelMetricsStrip(model: model, metrics: metrics, palette: palette)
                                }
                                Text(model.summaryLine)
                                    .font(.system(size: 11))
                                    .foregroundStyle(palette.textMuted)
                                if case let .limited(reason) = verdict {
                                    Text("Limited: \(reason)")
                                        .font(.system(size: 11.5))
                                        .foregroundStyle(palette.statusWarning)
                                } else if case let .incompatible(reason) = verdict {
                                    Text("Incompatible: \(reason)")
                                        .font(.system(size: 11.5))
                                        .foregroundStyle(palette.statusError)
                                }
                            }
                            Spacer()
                        }

                        if canSelect, let selectedID {
                            Button {
                                selectedID.wrappedValue = model.id
                            } label: {
                                rowSummary.contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        } else {
                            rowSummary
                        }

                        if modelCache.verifyingModelIDs.contains(model.id) {
                            Text("Verifying…")
                                .font(.system(size: 11.5))
                                .foregroundStyle(palette.textSecondary)
                        } else if let progress = modelCache.downloadProgress[model.id] {
                            HStack(spacing: 8) {
                                Text("\(Int((progress * 100).rounded()))%")
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .foregroundStyle(palette.textSecondary)
                                Button("Cancel") {
                                    modelCache.cancelDownload(modelID: model.id)
                                }
                                .buttonStyle(.plain)
                                .font(.system(size: 11.5))
                                .foregroundStyle(palette.textMuted)
                            }
                        } else if let status = modelCache.statuses[model.id],
                                  case .installed = status
                        {
                            Button("Remove") {
                                let allIDs = allManagedModelIDs
                                if appState.selectedCleanupModelID == model.id {
                                    appState.selectedCleanupModelID = "rules-only"
                                }
                                Task { await modelCache.remove(modelID: model.id, allModelIDs: allIDs) }
                            }
                            .buttonStyle(.plain)
                            .font(.system(size: 11.5))
                            .foregroundStyle(palette.textMuted)
                            .disabled(modelCache.busyModelIDs.contains(model.id))
                        } else if let status = modelCache.statuses[model.id],
                                  case .corrupted = status
                        {
                            HStack(spacing: 8) {
                                if LocalmocoCore.modelDownloadInfo(modelID: model.id) != nil {
                                    Button("Retry") {
                                        let allIDs = allManagedModelIDs
                                        Task { await modelCache.download(modelID: model.id, allModelIDs: allIDs) }
                                    }
                                    .buttonStyle(.plain)
                                    .font(.system(size: 11.5, weight: .medium))
                                    .foregroundStyle(palette.textPrimary)
                                    .disabled(modelCache.busyModelIDs.contains(model.id))
                                }
                                Button("Remove") {
                                    let allIDs = allManagedModelIDs
                                    Task { await modelCache.remove(modelID: model.id, allModelIDs: allIDs) }
                                }
                                .buttonStyle(.plain)
                                .font(.system(size: 11.5))
                                .foregroundStyle(palette.statusError)
                                .disabled(modelCache.busyModelIDs.contains(model.id))
                            }
                        } else if let status = modelCache.statuses[model.id],
                                  case .missing = status,
                                  LocalmocoCore.modelDownloadInfo(modelID: model.id) != nil
                        {
                            Button("Download") {
                                let allIDs = allManagedModelIDs
                                Task { await modelCache.download(modelID: model.id, allModelIDs: allIDs) }
                            }
                            .buttonStyle(.plain)
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(palette.textPrimary)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                            .disabled(modelCache.busyModelIDs.contains(model.id))
                        }

                        if canSelect, let selectedID {
                            Button {
                                selectedID.wrappedValue = model.id
                            } label: {
                                radioIndicator(selected: isSelected, palette: palette)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(isSelected ? palette.activeSidebarPill : Color.clear)
                    .opacity(verdict == .compatible ? 1.0 : 0.65)
                }
            }
            .settingsCard(palette: palette)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
    }

    private func contextTab(palette: FinishPalette) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            sectionHeader(
                "Context & Style",
                subtitle: "Strictly local window context adapts tone and technical spelling.",
                palette: palette
            )

            settingsGroup(palette: palette) {
                toggleRow(
                    "Adaptive App Tone",
                    subtitle: "Casual in Slack, structured in Mail, code-aware in Cursor.",
                    isOn: $appState.adaptiveAppTone,
                    palette: palette,
                    showDivider: false
                )
                toggleRow(
                    "Surrounding Caret Text",
                    subtitle: "Reads nearby local text via Accessibility for spacing and casing.",
                    isOn: $appState.surroundingCaretContext,
                    palette: palette
                )
                toggleRow(
                    "IDE File & Symbol Hints",
                    subtitle: "Uses active filename and local identifiers when coding.",
                    isOn: $appState.ideSymbolHints,
                    palette: palette
                )
            }

            VStack(alignment: .leading, spacing: 10) {
                Text("Custom Vocabulary")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(palette.textPrimary)

                HStack(spacing: 8) {
                    TextField("Add term (e.g. Localmoco, UniFFI)", text: $newVocabTerm)
                        .textFieldStyle(.roundedBorder)
                        .onSubmit(submitVocabularyTerm)
                    Button("Add", action: submitVocabularyTerm)
                        .disabled(newVocabTerm.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }

                LazyVGrid(columns: [GridItem(.adaptive(minimum: 120), spacing: 6)], alignment: .leading, spacing: 6) {
                    ForEach(appState.customVocabulary, id: \.self) { term in
                        HStack(spacing: 5) {
                            Text(term)
                                .font(.system(size: 12, design: .monospaced))
                                .foregroundStyle(palette.textSecondary)
                                .lineLimit(1)
                            Button {
                                appState.removeVocabularyTerm(term)
                            } label: {
                                Image(systemName: "xmark")
                                    .font(.system(size: 9, weight: .semibold))
                                    .foregroundStyle(palette.textMuted)
                            }
                            .buttonStyle(.plain)
                            .help("Remove \(term)")
                        }
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(Color.black.opacity(0.24), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(palette.hairlineBorder, lineWidth: 1)
                        )
                    }
                }
            }
            .padding(14)
            .settingsCard(palette: palette)
        }
    }

    private func privacyTab(palette: FinishPalette) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(alignment: .top) {
                sectionHeader(
                    "Privacy",
                    subtitle: "Audio and window context stay on your Mac by default.",
                    palette: palette
                )
                Spacer()
                privacyStatusIndicator(palette: palette)
            }

            VStack(spacing: 0) {
                HStack {
                    Text("macOS Permissions")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(palette.textPrimary)
                    Spacer()
                    Button("Refresh") {
                        permissions.refresh()
                        onRetryHotkey()
                    }
                    .buttonStyle(.plain)
                    .font(.system(size: 11.5))
                    .foregroundStyle(palette.textSecondary)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)

                permissionRow(
                    "Microphone",
                    detail: "16 kHz local audio capture",
                    status: permissions.microphone,
                    palette: palette,
                    action: { permissions.requestMicrophone() }
                )
                permissionRow(
                    "Speech Recognition",
                    detail: "100% on-device live streaming ASR",
                    status: permissions.speechRecognition,
                    palette: palette,
                    action: { permissions.requestSpeechRecognition() }
                )
                permissionRow(
                    "Accessibility",
                    detail: "Active-app context & text insertion",
                    status: permissions.accessibility,
                    palette: palette,
                    action: { permissions.requestAccessibility() }
                )
                permissionRow(
                    "Input Monitoring",
                    detail: "Global Right ⌘ Push-to-Talk",
                    status: permissions.inputMonitoring,
                    palette: palette,
                    action: {
                        permissions.requestInputMonitoring()
                        onRetryHotkey()
                    }
                )
            }
            .settingsCard(palette: palette)

            VStack(spacing: 0) {
                HStack {
                    Text("Never-Cloud App Blocklist")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(palette.textPrimary)
                    Spacer()
                    Text("Always Local")
                        .font(.system(size: 11.5))
                        .foregroundStyle(palette.textMuted)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)

                ForEach(appState.blockedApps) { app in
                    Divider().overlay(palette.hairlineBorder)
                    HStack {
                        Text(app.name)
                            .font(.system(size: 13))
                            .foregroundStyle(palette.textPrimary)
                        Text(app.id)
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundStyle(palette.textMuted)
                        Spacer()
                        Text("Local")
                            .font(.system(size: 11.5))
                            .foregroundStyle(palette.statusVerified)
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)
                }
            }
            .settingsCard(palette: palette)

            DisclosureGroup(isExpanded: $appState.showCloudBoostDrawer) {
                VStack(alignment: .leading, spacing: 12) {
                    Toggle("Enable Confidence-Gated Cloud Boost", isOn: $appState.allowCloudBoost)
                        .font(.system(size: 13))
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("Escalation Threshold")
                                .font(.system(size: 12))
                                .foregroundStyle(palette.textSecondary)
                            Spacer()
                            Text(String(format: "< %.2f", appState.cloudEscalationThreshold))
                                .font(.system(size: 12, design: .monospaced))
                                .foregroundStyle(palette.textPrimary)
                        }
                        Slider(value: $appState.cloudEscalationThreshold, in: 0.50...0.95)
                            .disabled(!appState.allowCloudBoost)
                    }
                    .opacity(appState.allowCloudBoost ? 1.0 : 0.45)
                }
                .padding(.top, 8)
            } label: {
                Text("Optional cloud refinement boost (Off by default)")
                    .font(.system(size: 12.5))
                    .foregroundStyle(palette.textMuted)
            }
        }
    }

    private func historyTab(palette: FinishPalette) -> some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .bottom) {
                sectionHeader(
                    "History",
                    subtitle: "Stored locally only. Click any entry to copy.",
                    palette: palette
                )
                Spacer()
                HStack(spacing: 12) {
                    Toggle("Show raw ASR", isOn: $appState.showRawASRInHistory)
                        .font(.system(size: 12))
                        .foregroundStyle(palette.textSecondary)
                    if !appState.history.isEmpty {
                        Button("Clear") {
                            _ = appState.clearHistory()
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 12))
                        .foregroundStyle(palette.textMuted)
                    }
                }
            }

            if let errorMessage = appState.historyErrorMessage {
                HStack(spacing: 10) {
                    Text(errorMessage)
                        .font(.system(size: 12))
                        .foregroundStyle(palette.statusError)
                    Spacer()
                    Button("Retry") {
                        _ = appState.clearHistory()
                    }
                    .controlSize(.small)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .settingsCard(palette: palette)
            }

            if appState.history.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("No dictations yet")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(palette.textPrimary)
                    Text("Hold \(appState.pushToTalkLabel) in any app to start dictating locally.")
                        .font(.system(size: 12))
                        .foregroundStyle(palette.textMuted)
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
                .settingsCard(palette: palette)
            } else {
                VStack(spacing: 0) {
                    ForEach(Array(appState.history.enumerated()), id: \.element.id) { index, item in
                        if index > 0 {
                            Divider().overlay(palette.hairlineBorder)
                        }
                        Button {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(item.cleanedText, forType: .string)
                        } label: {
                            VStack(alignment: .leading, spacing: 6) {
                                HStack(spacing: 4) {
                                    Text("\(item.appName) ·")
                                        .font(.system(size: 11.5))
                                        .foregroundStyle(palette.textMuted)
                                    Text(item.timestamp, style: .relative)
                                        .font(.system(size: 11.5))
                                        .foregroundStyle(palette.textMuted)
                                    Spacer()
                                    Text("\(item.latencyMs) ms · On-Device")
                                        .font(.system(size: 11.5, design: .monospaced))
                                        .foregroundStyle(palette.textMuted)
                                }
                                if appState.showRawASRInHistory {
                                    Text(item.rawText)
                                        .font(.system(size: 12))
                                        .foregroundStyle(palette.textMuted)
                                        .padding(.bottom, 2)
                                }
                                Text(item.cleanedText)
                                    .font(.system(size: 13))
                                    .foregroundStyle(palette.textPrimary)
                                    .multilineTextAlignment(.leading)
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 11)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                }
                .settingsCard(palette: palette)
            }
        }
    }

    // MARK: - Reusable Primitives

    private func privacyStatusIndicator(palette: FinishPalette) -> some View {
        HStack(spacing: 6) {
            Circle()
                .fill(appState.allowCloudBoost ? palette.statusWarning : palette.statusVerified)
                .frame(width: 6, height: 6)
            Text(appState.privacyStatusLabel)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(appState.allowCloudBoost ? palette.statusWarning : palette.statusVerified)
        }
    }

    private func badgeColor(for verdict: ModelCompatibility, palette: FinishPalette) -> Color {
        switch verdict {
        case .compatible: palette.textSecondary
        case .limited: palette.statusWarning
        case .incompatible: palette.statusError
        }
    }

    private func modelMetricsStrip(
        model: ModelOption,
        metrics: ModelMetrics,
        palette: FinishPalette
    ) -> some View {
        let ramTint: Color = model.ramMB >= 1000
            ? palette.statusError
            : (model.meetsRamTarget ? palette.statusVerified : palette.statusWarning)

        return HStack(spacing: 12) {
            metricPipCell(
                label: "Q",
                score: metrics.qualityScore,
                value: metrics.qualityLabel,
                fill: palette.accentFill,
                palette: palette
            )
            metricPipCell(
                label: "S",
                score: metrics.speedScore,
                value: model.latencyLabel,
                fill: palette.accentFill,
                palette: palette
            )
            metricPipCell(
                label: "RAM",
                score: model.ramScore,
                value: model.ramLabel,
                fill: ramTint,
                palette: palette
            )
            if metrics.source == .reference {
                Text("Ref")
                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(palette.textMuted)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1)
                    .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 4, style: .continuous))
            }
        }
        .padding(.vertical, 2)
    }

    private func metricPipCell(
        label: String,
        score: Int,
        value: String,
        fill: Color,
        palette: FinishPalette
    ) -> some View {
        HStack(spacing: 4) {
            Text(label)
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .foregroundStyle(palette.textMuted)
            HStack(spacing: 2) {
                ForEach(1 ... 5, id: \.self) { index in
                    RoundedRectangle(cornerRadius: 1, style: .continuous)
                        .fill(index <= score ? fill : Color.white.opacity(0.11))
                        .frame(width: 4, height: 7)
                }
            }
            Text(value)
                .font(.system(size: 10.5, design: .monospaced))
                .foregroundStyle(palette.textSecondary)
                .lineLimit(1)
        }
    }

    private func cacheStatusColor(
        for status: LocalmocoCore.ModelCacheStatus,
        palette: FinishPalette
    ) -> Color {
        switch status {
        case .builtIn, .installed: palette.statusVerified
        case .missing: palette.textMuted
        case .corrupted: palette.statusError
        case .unknown: palette.statusWarning
        }
    }

    private func sectionHeader(_ title: String, subtitle: String, palette: FinishPalette) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(palette.textPrimary)
            Text(subtitle)
                .font(.system(size: 12))
                .foregroundStyle(palette.textMuted)
        }
    }

    private func settingsGroup<Content: View>(
        palette: FinishPalette,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(spacing: 0, content: content)
            .padding(.horizontal, 14)
            .settingsCard(palette: palette)
    }

    private func toggleRow(
        _ title: String,
        subtitle: String,
        isOn: Binding<Bool>,
        palette: FinishPalette,
        showDivider: Bool = true
    ) -> some View {
        settingRow(title, subtitle: subtitle, palette: palette, showDivider: showDivider) {
            Toggle("", isOn: isOn)
                .labelsHidden()
                .toggleStyle(.switch)
        }
    }

    private func settingRow<Control: View>(
        _ title: String,
        subtitle: String,
        palette: FinishPalette,
        showDivider: Bool = true,
        @ViewBuilder control: () -> Control
    ) -> some View {
        VStack(spacing: 0) {
            if showDivider {
                Divider().overlay(palette.hairlineBorder)
            }
            HStack(spacing: 16) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(palette.textPrimary)
                    Text(subtitle)
                        .font(.system(size: 12))
                        .foregroundStyle(palette.textMuted)
                }
                Spacer()
                control()
            }
            .padding(.vertical, 11)
        }
    }

    private func keyCap(_ label: String, palette: FinishPalette) -> some View {
        Text(label)
            .font(.system(size: 12, weight: .medium, design: .monospaced))
            .foregroundStyle(palette.textPrimary)
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(palette.strongBorder, lineWidth: 1)
            )
    }

    private func radioIndicator(selected: Bool, palette: FinishPalette) -> some View {
        ZStack {
            Circle()
                .strokeBorder(selected ? palette.accentFill : palette.strongBorder, lineWidth: 1.25)
                .frame(width: 16, height: 16)
            if selected {
                Circle()
                    .fill(palette.accentFill)
                    .frame(width: 8, height: 8)
            }
        }
    }

    private func permissionRow(
        _ title: String,
        detail: String,
        status: PermissionStatus,
        palette: FinishPalette,
        action: @escaping () -> Void
    ) -> some View {
        VStack(spacing: 0) {
            Divider().overlay(palette.hairlineBorder)
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.system(size: 13))
                        .foregroundStyle(palette.textPrimary)
                    Text(detail)
                        .font(.system(size: 11.5))
                        .foregroundStyle(palette.textMuted)
                }
                Spacer()
                if status == .granted {
                    Text("Granted")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(palette.statusVerified)
                } else {
                    Button("Grant", action: action)
                        .controlSize(.small)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
        }
    }

    private func submitVocabularyTerm() {
        if appState.addVocabularyTerm(newVocabTerm) {
            newVocabTerm = ""
        }
    }
}
