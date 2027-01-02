import AppKit
import ApplicationServices

/// Strictly local snapshot of the frontmost macOS application and focused element at dictation start.
struct LocalAppContext: @unchecked Sendable {
    let processID: pid_t
    let appID: String
    let appName: String
    let windowTitle: String?
    let surroundingText: String?
    /// Original focused `AXUIElement` captured at session start so injection can verify
    /// focus has not moved to another app or input field before inserting text.
    let focusedElement: AXUIElement?
}

/// Reads active-application context and injects cleaned dictation text directly into the
/// verified focused `AXUIElement`. When focus cannot be verified or direct AX insertion is
/// unsupported, injection returns `false` so the coordinator preserves the transcript in
/// local History rather than posting an unconfined system-wide paste.
@MainActor
enum ActiveAppContextReader {
    private static let maxSurroundingChars = 200

    static func captureSnapshot(
        includeSurroundingText: Bool,
        includeWindowTitle: Bool = true
    ) -> LocalAppContext {
        guard let frontApp = NSWorkspace.shared.frontmostApplication else {
            return LocalAppContext(
                processID: 0,
                appID: "",
                appName: "Unknown",
                windowTitle: nil,
                surroundingText: nil,
                focusedElement: nil
            )
        }

        let pid = frontApp.processIdentifier
        let appID = frontApp.bundleIdentifier ?? ""
        let appName = frontApp.localizedName ?? "Unknown"
        let isTrusted = AXIsProcessTrusted()
        let focused = isTrusted ? focusedUIElement(forPID: pid) : nil
        let shouldReadWindowTitle = isTrusted && includeWindowTitle && isSupportedCodeEditor(bundleID: appID)
        let windowTitle = shouldReadWindowTitle ? focusedWindowTitle(forPID: pid) : nil
        let surrounding = includeSurroundingText ? readFocusedTextSnippet(focused: focused) : nil

        return LocalAppContext(
            processID: pid,
            appID: appID,
            appName: appName,
            windowTitle: windowTitle,
            surroundingText: surrounding,
            focusedElement: focused
        )
    }

    /// Injects `text` directly into the originally focused `AXUIElement` only when both the
    /// frontmost PID and focused element still match `expectedContext`.
    /// Returns `false` if no focused element was captured, focus moved, or direct AX write fails,
    /// leaving the transcript in local History instead of risking an unconfined paste.
    @discardableResult
    static func injectText(_ text: String, expectedContext: LocalAppContext) -> Bool {
        guard !text.isEmpty, AXIsProcessTrusted() else { return false }
        guard let verifiedElement = verifiedFocusedElement(for: expectedContext) else {
            return false
        }
        return injectViaAccessibility(text, into: verifiedElement)
    }

    private static func verifiedFocusedElement(for expected: LocalAppContext) -> AXUIElement? {
        guard expected.processID > 0,
              let originalFocused = expected.focusedElement,
              let currentApp = NSWorkspace.shared.frontmostApplication,
              currentApp.processIdentifier == expected.processID,
              let currentFocused = focusedUIElement(forPID: expected.processID),
              CFEqual(originalFocused, currentFocused)
        else {
            return nil
        }
        return originalFocused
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

        // Fast path: query the caret range first and request only the `maxSurroundingChars` window
        // before the caret via `kAXStringForRangeParameterizedAttribute` so we avoid copying
        // multi-megabyte documents across AX IPC in editors like Cursor, VS Code, or Chrome.
        var caretRange: CFRange?
        var rangeRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(focused, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
           let axVal = rangeRef,
           CFGetTypeID(axVal) == AXValueGetTypeID()
        {
            let typedVal = unsafeDowncast(axVal as AnyObject, to: AXValue.self)
            var cfRange = CFRange(location: 0, length: 0)
            if AXValueGetValue(typedVal, .cfRange, &cfRange), cfRange.location >= 0 {
                if cfRange.location == 0 {
                    // Valid empty prefix at the start of the document; do not fall through to document tail.
                    return nil
                }
                caretRange = cfRange
                let startOffset = max(0, cfRange.location - maxSurroundingChars)
                var windowRange = CFRange(location: startOffset, length: cfRange.location - startOffset)
                if let rangeParam = AXValueCreate(.cfRange, &windowRange) {
                    var snippetRef: CFTypeRef?
                    if AXUIElementCopyParameterizedAttributeValue(
                        focused,
                        kAXStringForRangeParameterizedAttribute as CFString,
                        rangeParam,
                        &snippetRef
                    ) == .success,
                       let snippet = snippetRef as? String
                    {
                        return snippet.isEmpty ? nil : snippet
                    }
                }
            }
        }

        // Fallback for apps that do not implement `kAXStringForRangeParameterizedAttribute`.
        var fullValue: CFTypeRef?
        guard AXUIElementCopyAttributeValue(focused, kAXValueAttribute as CFString, &fullValue) == .success,
              let full = fullValue as? String,
              !full.isEmpty
        else {
            return nil
        }

        if let cfRange = caretRange {
            let utf16 = full.utf16
            let caret = min(cfRange.location, utf16.count)
            let startOffset = max(0, caret - maxSurroundingChars)
            let startIdx = utf16.index(utf16.startIndex, offsetBy: startOffset)
            let endIdx = utf16.index(utf16.startIndex, offsetBy: caret)
            let snippet = String(full[startIdx..<endIdx])
            return snippet.isEmpty ? nil : snippet
        }

        return String(full.suffix(maxSurroundingChars))
    }

    private static func injectViaAccessibility(_ text: String, into element: AXUIElement) -> Bool {
        let result = AXUIElementSetAttributeValue(
            element,
            kAXSelectedTextAttribute as CFString,
            text as CFTypeRef
        )
        return result == .success
    }

    /// Restricts window-title symbol extraction to recognized IDEs, code editors, and terminals
    /// so prose apps (e.g. Mail, Safari, Notes) never turn ordinary titles into vocabulary hints.
    private static func isSupportedCodeEditor(bundleID: String) -> Bool {
        guard !bundleID.isEmpty else { return false }
        let lower = bundleID.lowercased()
        let exactIDs: Set<String> = [
            "com.todesktop.230313mzl4w4u92", // Cursor
            "com.todesktop.cursor",
            "com.microsoft.vscode",
            "com.microsoft.vscodeinsiders",
            "com.vscodium",
            "com.apple.dt.xcode",
            "dev.zed.zed",
            "dev.zed.zed-preview",
            "com.exafunction.windsurf",
            "com.google.antigravity",
            "com.mitchellh.ghostty",
            "com.apple.terminal",
            "com.googlecode.iterm2",
            "dev.warp.warp-stable",
            "org.alacritty",
            "net.kovidgoyal.kitty",
            "com.github.wez.wezterm",
            "com.panic.nova",
        ]
        if exactIDs.contains(lower) {
            return true
        }
        return lower.hasPrefix("com.jetbrains.") || lower.hasPrefix("com.sublimetext.")
    }

    private static func focusedWindowTitle(forPID pid: pid_t) -> String? {
        let appElement = AXUIElementCreateApplication(pid)
        var windowRef: CFTypeRef?
        let status = AXUIElementCopyAttributeValue(
            appElement,
            kAXFocusedWindowAttribute as CFString,
            &windowRef
        )
        guard status == .success,
              let ref = windowRef,
              CFGetTypeID(ref) == AXUIElementGetTypeID()
        else {
            return nil
        }
        let windowElement = unsafeDowncast(ref as AnyObject, to: AXUIElement.self)
        var titleRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            windowElement,
            kAXTitleAttribute as CFString,
            &titleRef
        ) == .success,
            let title = titleRef as? String
        else {
            return nil
        }
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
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
