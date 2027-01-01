# Localmoco for macOS

The SwiftUI and AppKit preview runs as a menu bar app on macOS 14 or later. It uses sample data and keeps settings in memory until you quit. It does not record audio, download models, or type into other apps.

## Run the preview

Use Swift 6 (Xcode 16 or later) from the repository root.

```sh
swift run --package-path apps/macos Localmoco
```

Look for the Localmoco keycap-wave icon in the menu bar — an outlined keycap with a status dot when idle ([MenuBarIdleTemplate.svg](../../docs/design/brand/MenuBarIdleTemplate.svg)) that switches to a solid cutout keycap ([MenuBarActiveTemplate.svg](../../docs/design/brand/MenuBarActiveTemplate.svg)) while listening, streaming, or refining. Localmoco runs without a Dock icon. The **Preview HUD State** menu is available in debug builds.

| To try | Choose from the Localmoco menu |
| --- | --- |
| Show or hide the floating panel | **Toggle Dictation HUD** |
| See the animated meter and timer | **Preview HUD State → Listening** |
| Show a sample transcript | **Preview HUD State → Streaming + Context** |
| Preview the end of a session | **Preview HUD State → Refining Locally** or **Inserted Confirmation** |
| See how a protected app hides the transcript | **Preview HUD State → Privacy-Locked (Ghostty)** |
| Change the finish or panel position | **Settings… → General** |
| Exit the preview | **Quit Localmoco** |

After changing the position, hide and reopen the panel. **Near Cursor** currently falls back to **Bottom Center**. The shortcuts shown in Settings are placeholders.

## Build without launching

```sh
swift build --package-path apps/macos
```

Swift Package Manager builds the executable directly. To work on the app bundle, use [XcodeGen](https://github.com/yonaskolb/XcodeGen) with [project.yml](project.yml).

```sh
xcodegen generate --spec apps/macos/project.yml
```

The [app state](Sources/LocalmocoApp/AppState.swift) supplies preview data until the [Rust bindings](../../crates/localmoco-ffi) are connected. Keep dictation logic in the [shared core](../../crates/localmoco-core).
