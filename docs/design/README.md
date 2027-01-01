# Localmoco design study

Open [index.html](index.html) directly in a browser. Press **1–4** to keep the current task and change the design. **Compare** shows all four, and picking a quadrant expands it. This is an offline macOS design prototype. All input, insertion, permission prompts and model transfers are simulated. Reloading clears changes.

## What I’d ship

**Iris** for everyday settings, **Tide** for the menu bar, and a small **Signal** meter in microphone diagnostics. Keep a single visual system. Use Iris type, icon weight, corner radii and lavender across all three. Borrow Tide’s short list of everyday actions and Signal’s level scale. Keep the orb and full signal path out of the default experience.

The primary interface is the moment between pressing a key and seeing text appear at the caret. The idle app needs a menu-bar icon. Open a window for setup, troubleshooting or deliberate changes. Keep the floating panel hidden until the user starts dictating. The study pins it under Settings to compare treatments.

| Direction | Design choice | Best fit | Trade-off to test |
| --- | --- | --- | --- |
| Iris | Persistent sidebar, grouped rows, violet microphone trace | People who expect familiar Mac preferences | Can an occasional user find the setting they need without search? |
| Signal | Top tabs, visible recognition and cleanup sequence, calibrated meter | People comparing models or diagnosing input | Does the technical vocabulary slow down first use? |
| Folio | Warm surfaces, serif headings, numbered sections, original landscape | Long writing sessions and vocabulary work | Can the decorative elements stay quiet beside a document? |
| Tide | Small command palette with values in the first level, details one level deeper | Frequent microphone and language changes | Is discovering deeper settings worth the extra click? |

## Review tasks

1. In **Setup**, try Continue before granting access. Allow both permissions, choose 中文 + English and review the proposed model switch. The example moves from 758 MB to 990 MB. Run the practice sentence.
2. Under **Dictation**, test an input, change the sample shortcut and hide live words. Select **In app** and play the demo. Test with Space held down while the preview background has focus. Release to insert or press Escape to cancel. Space is only a prototype shortcut.
3. Set **Overlay** to Near cursor. Check the same placement in Notes with each direction. Try the No speech, Can’t insert, Mic blocked and Protected app examples in the state picker.
4. Under **Models**, choose Rules only to remove the warm model controls. Switch back to Qwen 3.5 and change the idle timeout. The sample catalog is a subset of the Rust registry.
5. Add a term under **Vocabulary**, including a duplicate or a long name. Open **Privacy** and inspect the local-only list. Try ⌘ K and search for “memory”. Return to **Menu bar** for a quick language change.

## Interaction decisions for a native implementation

| Moment | What the user sees | What the app should do |
| --- | --- | --- |
| Idle | Menu-bar or tray icon only | No mic access. Unload idle weights on the configured schedule. |
| Press | A meter and a visible listening state | Preserve focus and capture the intended app and field. Start streaming immediately. |
| Speech | One line of optional words with a subdued last phrase | Distinguish partial recognition from settled text. Bound the width and keep the newest words visible. Never write partial text into the target. |
| Release | Meter stops. Show “Finishing…” only when needed. | Finalize, clean and insert without waiting for an animation. Target release to insertion below 400 ms at p50. |
| Success | A brief check or just the inserted text | Dismiss automatically. The study holds the state for inspection. |
| Escape or silence | “Canceled” or “No speech detected” | Discard audio. Skip insertion. Suggest testing the microphone after repeated silence. |
| Focus lost | “Couldn’t insert text” and Recover | Keep the result in memory temporarily. Require review of the target before retrying. Offer discard. Do not silently overwrite the clipboard. |
| Protected app | Shield and “Always local” | Suppress the text preview. Resolve privacy rules from OS app identifiers. Cloud remains unavailable even with low confidence. |
| Secure text field | “Dictation unavailable here” | Proposed extra safeguard. Do not capture or insert in password fields. Verify OS detection on each platform. |

### Settings, models and trust

- Use the OS device picker and a real shortcut recorder with conflict feedback. The example uses fixture devices and shortcut choices. Do not register the example shortcut until conflicts have been checked.
- Start with English, live words, bottom center and 15-minute idle unload. Keep recognition and cleanup as independent choices. Show download size, language limitations and memory implications before applying a change.
- Check disk space, allow cancellation, then verify the model checksum before activation. Preserve the previous working pair on failure. The catalog contains entries without pinned hashes, so actual download readiness must be verified separately.
- Map an app picker to bundle IDs or executable names. Group the two 1Password identifiers as a single visible entry. Free text here only demonstrates list editing.
- Cloud refinement stays off. If supported later, disclose the provider, retention, data fields and routing policy before explicit opt-in. A request below the default 78% confidence threshold is only eligible when the app is permitted. Avoid a persistent transcript history by default.

### Dimensions and behavior

- Iris uses an 842 × 530 pt reference window, 215 pt sidebar, 14 pt body, 12 pt supporting text, 27 pt heading and 52 pt rows. Main surface `#1B1B21`, foreground `#F4F3F7`, secondary `#ADAEB8`, accent `#C2AFFF`. Adapt to system text size and high contrast.
- Begin with the existing 180 × 38 pt non-activating panel. Allow up to 480 × 52 pt for live words, clamp to the visible display, and anchor 32 pt above the work area by default. Protect the caret, selection, notch, taskbar and input method candidate window. Reposition on display changes.
- Use 100–150 ms opacity transitions. Stop the meter on release. Reduced motion replaces waveform animation with a stable mic state. With reduced transparency use opaque surfaces. Announce listening, completion and errors once, without announcing interim words.
- On macOS retain the menu-bar accessory and non-key NSPanel. On Windows use tray actions, WinUI navigation, Segoe UI, native key names and a non-activating overlay. The screens here explore macOS. Windows needs a separate focus, scaling and IME review.
- Rust owns real session state, privacy decisions and model validation. Keep OS integration and rendering native. The browser study is disposable design documentation with no runtime dependency.

## Reference notes

[Arc UI’s dictation button](https://uiarc.dev/components/dictation-button) informed the meter and provisional words. [Settings command](https://uiarc.dev/components/blocks/settings-command) and [Shortcut recorder](https://uiarc.dev/components/shortcut-recorder) suggested direct setting search and keycaps. [Raycast](https://www.raycast.com/) informed the keyboard-first palette. [Superwhisper](https://superwhisper.com/) informed the separation of local dictation, vocabulary and shortcuts. Illustrations and controls in this study were drawn for Localmoco.
