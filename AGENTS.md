# AGENTS.md — Thoth

## Scope & language
- Single-purpose CLI video/audio transcriber (`faster-whisper`). Keep code, CLI output, docs, and commits in **English**.
- PDF extraction belongs to `seshat`, HLS downloading to `khnum`, and Jellyfin projection to `maat`.

## Local runtime
- On this workstation, run with the shared root venv (`H:\Cursos\venv\Scripts\python.exe`, which holds `torch cu126` + `faster-whisper`, ~4.4 GB). Avoid installing dependencies into the global Python or duplicating a heavy venv inside this folder.

## Invariants & gotchas
- **Windows CUDA DLL order:** `enable_cuda_dlls()` must execute before `from faster_whisper import WhisperModel` so CTranslate2 can load the CUDA/cuDNN DLLs bundled inside `torch/lib`.
- **Windows console encoding:** keep `reconfigure(encoding="utf-8", errors="replace")` on `sys.stdout` and `sys.stderr` at the start of `main()`. Windows consoles/redirects often default to `cp1252` and crash on Unicode characters in filenames (such as `U+200D`).
- **Idempotency:** skip files whose `.txt` already exists unless `--force` is passed; delete partial `.txt`/`.srt` on `KeyboardInterrupt`.
- **Defaults:** recursive folder scan, auto language detection, `large-v3` on GPU / `small` on CPU, and `consolidated.txt` in folder mode.

## Verification
- After changing `thoth.py`, run `H:\Cursos\venv\Scripts\python.exe thoth.py --help` and test against a short media file (or verify skip behavior on an already-transcribed folder).
