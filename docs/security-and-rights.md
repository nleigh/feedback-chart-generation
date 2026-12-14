# Security, Public Scope & Acceptable Use

## Independence & Scope Notice

This repository is an independent, open-source audio-to-tablature and `.feedpak` / MusicXML chart generation project. It is **not** affiliated with, endorsed by, or sponsored by any commercial rhythm game publisher or third-party model and tool provider.

The repository contains **no proprietary game archive formats, extractors, builders, or converters**, and includes **no online media downloaders**. All charting workflows operate strictly on local audio files supplied directly by the user.

## Public Source Scope (`public-scope-v2`)

The public repository distributes **source code, synthetic tests, configuration templates, and documentation** for developers and musicians working with independently authorized local audio inputs:

- **Included**: Audio/DSP processing, ML inference & training architectures, FeedPak v2 packaging & validation, MusicXML/GP5 export, FastAPI local job/Studio backend, and React Chart Studio UI.
- **Excluded from Repository**: Audio recordings, proprietary game archives, datasets, trained model checkpoints/weights, credentials, and browser sessions.
- **Experimental Status**: While unit, packaging, and security containment tests run in CI, end-to-end musical transcription quality and distributed multi-tenant operations remain under active qualification (see [ROADMAP.md](../ROADMAP.md)).

## Acceptable-Use & Input Permissions Policy

1. **Authorized Inputs Only**: Only process audio recordings, stems, compositions, or lyrics for which you hold the necessary rights or explicit permission (such as original recordings, licensed stems, or appropriately authorized personal media in your jurisdiction).
2. **No Unauthorized Redistribution**: Generated `.feedpak` containers, separated stems, transcriptions, and datasets inherit the rights obligations of their underlying audio and musical works. Do not publish or redistribute derived packages or trained weights without verifying upstream rights and model license terms.
3. **Third-Party Provenance**: Retain all license notices in `LICENSE`, `THIRD_PARTY_NOTICES.md`, and `licenses/`. Review external binary licenses (`ffmpeg`, model weights) separately before distributing compiled bundles or containers.

## Security Containment Controls

- **Archive Path-Traversal Protection**: All archive and file staging routes through `src/security/safepath.py` (`safe_join()` with `os.path.commonpath` verification) and isolated `tempfile.TemporaryDirectory()` staging.
- **Subprocess & Model Safety**: External tools (`ffmpeg`, `ffprobe`) execute via argument lists without shell interpolation, and model downloads verify SHA-256 digests against explicit lockfiles.
- **Local-First API Defaults**: `src/api/runner.py` binds to `127.0.0.1` by default; non-loopback deployments require explicit `API_AUTH_REQUIRED=true` bearer tokens, upload size caps (`MAX_UPLOAD_MB`), and rate limits.
- **Vulnerability Reporting**: See [SECURITY.md](../SECURITY.md).
