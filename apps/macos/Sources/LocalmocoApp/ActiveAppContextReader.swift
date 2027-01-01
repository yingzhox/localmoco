import AppKit
import ApplicationServices
import CoreGraphics

/// Strictly local snapshot of the frontmost macOS application and focused element at dictation start.
struct LocalAppContext: @unchecked Sendable {
    let processID: pid_t
    let appID: String
    let appName: String
    let surroundingText: String?
    /// Original focused `AXUIElement` captured at session start so injection can verify
    /// focus has not moved to another app or input field before inserting text.
    let focusedElement: AXUIElement?
}

/// Reads active-application context and injects cleaned dictation text via `AXUIElement`,
/// falling back to a privacy-safe (`currentHostOnly` + transient/concealed) `⌘V` paste
/// when direct AX insertion is unsupported.
@MainActor
enum ActiveAppContextReader {
    private static let maxSurroundingChars = 200
    private static let vKeyVirtualCode: CGKeyCode = 9
    private static let transientPasteboardType = NSPasteboard.PasteboardType("org.nspasteboard.TransientType")
    private static let concealedPasteboardType = NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType")

    static func captureSnapshot(includeSurroundingText: Bool) -> LocalAppContext {
        guard let frontApp = NSWorkspace.shared.frontmostApplication else {
            return LocalAppContext(
                processID: 0,
                appID: "",
                appName: "Unknown",
                surroundingText: nil,
                focusedElement: nil
            )
        }

        let pid = frontApp.processIdentifier
        let appID = frontApp.bundleIdentifier ?? ""
        let appName = frontApp.localizedName ?? "Unknown"
        let focused = AXIsProcessTrusted() ? focusedUIElement(forPID: pid) : nil
        let surrounding = includeSurroundingText ? readFocusedTextSnippet(focused: focused) : nil

        return LocalAppContext(
            processID: pid,
            appID: appID,
            appName: appName,
            surroundingText: surrounding,
            focusedElement: focused
        )
    }

    /// Injects `text` at the current cursor position only if focus still matches `expectedContext`.
    /// Returns `false` if focus moved to a different app or input field, preventing unintended overwrites.
    @discardableResult
    static func injectText(_ text: String, expectedContext: LocalAppContext) -> Bool {
        guard !text.isEmpty, AXIsProcessTrusted() else { return false }
        guard verifyFocusMatches(expectedContext) else { return false }

        if injectViaAccessibility(text, expectedPID: expectedContext.processID) {
            return true
        }
        return injectViaPasteboardFallback(text)
    }

    private static func verifyFocusMatches(_ expected: LocalAppContext) -> Bool {
        guard expected.processID > 0,
              let currentApp = NSWorkspace.shared.frontmostApplication,
              currentApp.processIdentifier == expected.processID
        else {
            return false
        }

        if let originalFocused = expected.focusedElement {
            guard let currentFocused = focusedUIElement(forPID: expected.processID) else {
                return false
            }
            if !CFEqual(originalFocused, currentFocused) {
                return false
            }
        }
        return true
    }

    private static func readFocusedTextSnippet(focused: AXUIElement?) -> String? {
        guard let focused else { return nil }

        var selectedValue: CFTypeRef?
        if AXUIElementCopyAttributeValue(focused, kAXSelectedTextAttribute as CFString, &selectedValue) == .success,
           let selected = selectedValue as? String,
           !selected.isEmpty
        {
            return String(selected.prefix(maxSurroundingChars))
        }

        var fullValue: CFTypeRef?
        guard AXUIElementCopyAttributeValue(focused, kAXValueAttribute as CFString, &fullValue) == .success,
              let full = fullValue as? String,
              !full.isEmpty
        else {
            return nil
        }

        // Slice up to `maxSurroundingChars` before the active caret when `kAXSelectedTextRangeAttribute` is available.
        var rangeRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(focused, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
           let axVal = rangeRef,
           CFGetTypeID(axVal) == AXValueGetTypeID()
        {
            let typedVal = unsafeDowncast(axVal as AnyObject, to: AXValue.self)
            var cfRange = CFRange(location: 0, length: 0)
            if AXValueGetValue(typedVal, .cfRange, &cfRange), cfRange.location >= 0 {
                let utf16 = full.utf16
                let caret = min(cfRange.location, utf16.count)
                if caret == 0 {
                    // Valid empty prefix at the start of the document; do not fall through to document tail.
                    return nil
                }
                let startOffset = max(0, caret - maxSurroundingChars)
                let startIdx = utf16.index(utf16.startIndex, offsetBy: startOffset)
                let endIdx = utf16.index(utf16.startIndex, offsetBy: caret)
                let snippet = String(full[startIdx..<endIdx])
                return snippet.isEmpty ? nil : snippet
            }
        }

        return String(full.suffix(maxSurroundingChars))
    }

    private static func injectViaAccessibility(_ text: String, expectedPID: pid_t) -> Bool {
        guard let focused = focusedUIElement(forPID: expectedPID) else { return false }
        let result = AXUIElementSetAttributeValue(
            focused,
            kAXSelectedTextAttribute as CFString,
            text as CFTypeRef
        )
        return result == .success
    }

    private static func injectViaPasteboardFallback(_ text: String) -> Bool {
        guard let source = CGEventSource(stateID: .hidSystemState),
              let vKeyDown = CGEvent(keyboardEventSource: source, virtualKey: vKeyVirtualCode, keyDown: true),
              let vKeyUp = CGEvent(keyboardEventSource: source, virtualKey: vKeyVirtualCode, keyDown: false)
        else {
            return false
        }

        let pasteboard = NSPasteboard.general
        let savedItems = snapshotPasteboard(pasteboard)

        // Prevent Universal Clipboard / Handoff from syncing dictated text off-device,
        // and mark as transient/concealed so third-party clipboard managers ignore it.
        pasteboard.prepareForNewContents(with: .currentHostOnly)
        let item = NSPasteboardItem()
        item.setString(text, forType: .string)
        item.setData(Data(), forType: transientPasteboardType)
        item.setData(Data(), forType: concealedPasteboardType)
        guard pasteboard.writeObjects([item]) else {
            restorePasteboard(pasteboard, items: savedItems)
            return false
        }

        let injectedChangeCount = pasteboard.changeCount
        vKeyDown.flags = .maskCommand
        vKeyUp.flags = .maskCommand
        vKeyDown.post(tap: .cghidEventTap)
        vKeyUp.post(tap: .cghidEventTap)

        // Always restore (or clear if initially empty) once the target app has processed ⌘V.
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(300))
            // Only restore if the user has not copied something else in the meantime.
            guard pasteboard.changeCount == injectedChangeCount else { return }
            restorePasteboard(pasteboard, items: savedItems)
        }
        return true
    }

    private static func snapshotPasteboard(_ pasteboard: NSPasteboard) -> [[NSPasteboard.PasteboardType: Data]] {
        guard let items = pasteboard.pasteboardItems else { return [] }
        return items.map { item in
            var dict: [NSPasteboard.PasteboardType: Data] = [:]
            for type in item.types {
                if let data = item.data(forType: type) {
                    dict[type] = data
                }
            }
            return dict
        }
    }

    private static func restorePasteboard(
        _ pasteboard: NSPasteboard,
        items: [[NSPasteboard.PasteboardType: Data]]
    ) {
        pasteboard.clearContents()
        let restored: [NSPasteboardItem] = items.map { dict in
            let item = NSPasteboardItem()
            for (type, data) in dict {
                item.setData(data, forType: type)
            }
            return item
        }
        if !restored.isEmpty {
            pasteboard.writeObjects(restored)
        }
    }

    private static func focusedUIElement(forPID pid: pid_t? = nil) -> AXUIElement? {
        let root: AXUIElement = if let pid {
            AXUIElementCreateApplication(pid)
        } else {
            AXUIElementCreateSystemWide()
        }
        var focusedRef: CFTypeRef?
        let status = AXUIElementCopyAttributeValue(
            root,
            kAXFocusedUIElementAttribute as CFString,
            &focusedRef
        )
        guard status == .success, let ref = focusedRef else { return nil }
        guard CFGetTypeID(ref) == AXUIElementGetTypeID() else { return nil }
        return unsafeDowncast(ref as AnyObject, to: AXUIElement.self)
    }
}
