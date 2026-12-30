# Fork Maintenance Notes

## Scope
- This fork (`usyless/piper1-gpl`) is maintained **only for the C++20 `libpiper` library** (`libpiper/`).
- Primary consumer: `ttsussy` (at `C:\Users\usy\Documents\Projects\ttsussy`), running on **Raspberry Pi 3B+ (Linux)**.
- Consumer setup: static `libpiper` (`BUILD_SHARED_LIBS OFF`, `LIBPIPER_FULL_AUDIOCHUNK OFF`), bundled ONNX Runtime (`1.25.1`), `.ort` and split `.encoder.ort`/`.decoder.ort` streaming voices.

## Upstream Sync Tracking
- **Upstream repository:** `https://github.com/OHF-Voice/piper1-gpl.git` (`main`)
- **Last reviewed upstream commit:** `30dbae43de808be99772ec9b5563dde1b3cec483` (2026-12-28)
- **Last reviewed `libpiper/` upstream commit:** `77b439096b59bc96c2bbb4df66814041de4ec719` (2026-12-03)

When checking for new upstream changes, fetch upstream `main` and inspect commits since the last reviewed commit:
```bash
git fetch https://github.com/OHF-Voice/piper1-gpl.git main:refs/remotes/upstream/main
git log --oneline 30dbae43de808be99772ec9b5563dde1b3cec483..upstream/main -- libpiper/
```
Update the commit hashes above after each upstream review/sync.

## Intentionally Skipped Upstream Changes
- C API (`piper.h`), C++ CLI (`libpiper/src/main/`), WAV output, GTest suite, docs/formatting changes.
- Windows / MSVC / MSYS2 / MinGW build fixes.
- ONNX Runtime `< 1.22` compatibility (`GetOutputNames()` is available in bundled ORT `1.25.1`).
- Heavy optional phonemizers: Japanese (`open_jtalk`) and Chinese (`pinyin`).
- Language-specific `espeak-ng` patches for unused languages (Kyrgyz, Uzbek, Assamese, Odia, Bengali); `espeak-ng` is pinned directly to a newer commit in `libpiper/CMakeLists.txt`.

## Pinned Dependencies (`libpiper/CMakeLists.txt`)
- `espeak-ng`: `dd0b123d39750baf8935893ee0b63220ddaa4abb` (2026-12-30)
- `onnxruntime`: `1.25.1`
