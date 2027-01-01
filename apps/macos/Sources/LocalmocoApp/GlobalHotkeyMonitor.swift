import CoreGraphics
import Foundation

/// Global hotkey monitor backed by `CGEventTap` (requires Input Monitoring).
///
/// - Hold **Right ⌘** (`keyCode == 54`): Push-to-Talk (`onStart` on press, `onFinish` on release).
/// - Pressing any other key while holding Right ⌘ (e.g. `Right ⌘ + C/V/Tab`) cancels dictation so normal shortcuts work.
/// - Double-tap **Right ⌘** (two quick taps < 250 ms each within 320 ms): Hands-Free toggle.
/// - Press **Esc** (`keyCode == 53`) while active: cancels immediately (`onCancel`).
@MainActor
final class GlobalHotkeyMonitor {
    private static let rightCommandKeyCode: Int64 = 54
    private static let escapeKeyCode: Int64 = 53
    /// Device-specific Right Command flag (`NX_DEVICERCMDKEYMASK`) so Left ⌘ never interferes.
    private static let rightCommandDeviceMask: UInt64 = 0x0000_0010
    private static let maxTapDurationSeconds: TimeInterval = 0.25
    private static let doubleTapWindowSeconds: TimeInterval = 0.32

    private nonisolated(unsafe) var eventTap: CFMachPort?
    private nonisolated(unsafe) var runLoopSource: CFRunLoopSource?
    private var isRightCommandDown = false
    private var isSessionActive = false
    private var isHandsFreeMode = false
    private var pressStartDate: Date?
    private var lastQuickTapReleaseDate: Date?

    var onStart: (@MainActor () -> Void)?
    var onFinish: (@MainActor () -> Void)?
    var onCancel: (@MainActor () -> Void)?

    var isRunning: Bool { eventTap != nil }

    deinit {
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
        }
        if let source = runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
        }
    }

    /// Attempts to install the global `CGEventTap`. Returns `false` if Input Monitoring permission is missing.
    @discardableResult
    func start() -> Bool {
        guard eventTap == nil else { return true }

        let mask = (1 << CGEventType.flagsChanged.rawValue) | (1 << CGEventType.keyDown.rawValue)
        let userInfo = Unmanaged.passUnretained(self).toOpaque()

        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: CGEventMask(mask),
            callback: Self.eventTapCallback,
            userInfo: userInfo
        ) else {
            return false
        }

        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)

        self.eventTap = tap
        self.runLoopSource = source
        return true
    }

    func stop() {
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
        }
        if let source = runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
        }
        eventTap = nil
        runLoopSource = nil
        resetSessionState()
    }

    /// Keeps hotkey tracking synchronized when the coordinator cancels or fails to start audio.
    func resetSessionState() {
        isRightCommandDown = false
        isSessionActive = false
        isHandsFreeMode = false
        pressStartDate = nil
        lastQuickTapReleaseDate = nil
    }

    private func handleEvent(type: CGEventType, keyCode: Int64, rightCommandActive: Bool) {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            if let tap = eventTap {
                CGEvent.tapEnable(tap: tap, enable: true)
            }
            return
        }

        if type == .keyDown {
            if keyCode == Self.escapeKeyCode, isSessionActive {
                isSessionActive = false
                isHandsFreeMode = false
                lastQuickTapReleaseDate = nil
                onCancel?()
                return
            }

            // If the user presses another key while holding Right ⌘ (e.g. Right ⌘ + C/V/Tab),
            // treat it as a normal macOS keyboard shortcut and cancel dictation.
            if isRightCommandDown && isSessionActive && !isHandsFreeMode {
                isSessionActive = false
                pressStartDate = nil
                lastQuickTapReleaseDate = nil
                onCancel?()
            }
            return
        }

        guard type == .flagsChanged, keyCode == Self.rightCommandKeyCode else { return }

        if rightCommandActive && !isRightCommandDown {
            isRightCommandDown = true
            handleRightCommandPressed()
        } else if !rightCommandActive && isRightCommandDown {
            isRightCommandDown = false
            handleRightCommandReleased()
        }
    }

    private func handleRightCommandPressed() {
        let now = Date()
        pressStartDate = now

        if isHandsFreeMode && isSessionActive {
            isHandsFreeMode = false
            isSessionActive = false
            lastQuickTapReleaseDate = nil
            onFinish?()
            return
        }

        if let lastRelease = lastQuickTapReleaseDate,
           now.timeIntervalSince(lastRelease) <= Self.doubleTapWindowSeconds
        {
            isHandsFreeMode = true
            isSessionActive = true
            lastQuickTapReleaseDate = nil
            onStart?()
            return
        }

        isHandsFreeMode = false
        isSessionActive = true
        onStart?()
    }

    private func handleRightCommandReleased() {
        let now = Date()
        let holdDuration = pressStartDate.map { now.timeIntervalSince($0) } ?? .infinity
        pressStartDate = nil

        if isHandsFreeMode {
            return
        }

        guard isSessionActive else {
            lastQuickTapReleaseDate = nil
            return
        }

        isSessionActive = false
        if holdDuration <= Self.maxTapDurationSeconds {
            // Short tap: cancel capture instead of injecting, and arm the double-tap window.
            lastQuickTapReleaseDate = now
            onCancel?()
        } else {
            lastQuickTapReleaseDate = nil
            onFinish?()
        }
    }

    private static let eventTapCallback: CGEventTapCallBack = { _, type, event, userInfo in
        guard let userInfo else { return Unmanaged.passUnretained(event) }
        let keyCode = event.getIntegerValueField(.keyboardEventKeycode)
        let rightCommandActive = (event.flags.rawValue & rightCommandDeviceMask) != 0
        let monitor = Unmanaged<GlobalHotkeyMonitor>.fromOpaque(userInfo).takeUnretainedValue()
        // The tap source is attached to `CFRunLoopGetMain()`, so this runs on the main thread.
        MainActor.assumeIsolated {
            monitor.handleEvent(type: type, keyCode: keyCode, rightCommandActive: rightCommandActive)
        }
        return Unmanaged.passUnretained(event)
    }
}
