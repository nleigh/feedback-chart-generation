# Third-Party Notices

The root [MIT License](LICENSE) applies solely to original code authored in this repository. It does not relicense third-party libraries, external binaries, upstream patches, or model weights.

## Clean-Room & Adapted Source

### 1. Clean-Room Spectrogram Frontend (`src/ml/crnn_transcriber.py`)
- `SpectrogramConvFrontend` (aliased as `TabCNN` for checkpoint compatibility) is an original clean-room PyTorch implementation of a standard 5-stage 2D Conv-BatchNorm-ReLU-MaxPool frequency encoder authored under the repository's MIT License.

### 2. Sony `hFT-Transformer` Port (`src/ml/stage1_hft.py`)
- Ported from `sony/hFT-Transformer` ([reviewed source revision](https://github.com/sony/hFT-Transformer/tree/226992b071b379b29232cd3df99c9b263cc8c312)) under the upstream **MIT License** (`LICENSE-CODE`). See [licenses/SONY_HFT_TRANSFORMER_MIT.txt](licenses/SONY_HFT_TRANSFORMER_MIT.txt).
- Upstream pretrained MAESTRO-V3 checkpoints are **not** bundled and are governed separately by **CC BY-NC-SA 4.0**.

### 3. Kong Stage-1 CRNN

The architecture and event regression in `src/ml/tart_stage1.py` follow
[Qiuqiang Kong's piano transcription inference implementation](https://github.com/qiuqiangkong/piano_transcription_inference/tree/566057930a8423aa31b91296e7002c513269446d).
The relevant reference is the inference architecture, including the velocity,
onset and frame branches. See the [MIT notice](licenses/KONG_PIANO_TRANSCRIPTION_MIT.txt).
This reference identifies the reviewed implementation. The original development
revision of the port is undocumented. Model and training data terms are separate.

### 4. TART and AudioFret compatibility

The native Python inference path implements interfaces for the
[TART research system](https://arxiv.org/abs/2510.02597) by Akshaj Gupta et al.
See [Guitar-Transcription at the reviewed revision](https://github.com/Akshaj1234512/Guitar-Transcription/tree/e8a03da2855ab1529f932981edc79a6119e755c7).
No express upstream redistribution license was identified at that revision.
The upstream checkout, patch, tokenizer files and weights are excluded.
The native decoder generates a lexical event vocabulary at runtime in
`src/ml/audiofret_vocabulary.py`. Optional external tools and checkpoint files
must be obtained independently with permission. This project grants no rights
to upstream code, models, training data or third-party audio.

## Optional Runtime Dependencies & External Tools (Not Bundled in Source)

- **PyGuitarPro** (optional `.gp5` exporter): Licensed under **LGPL-3.0**; imported dynamically only when GP5 export is requested.
- **FFmpeg / FFprobe**: Discovered from the host `PATH` or OS packages; governed by [FFmpeg licensing terms](https://ffmpeg.org/legal.html) depending on build configuration.
- **Pretrained & Fine-Tuned Model Checkpoints**: External model weights (`BS-Roformer`, `Demucs`, `TART` / `AudioFret`, `MuScriptor`, `YourMT3+`, `hFT-Transformer`, `Beat This!`, `Gemma`, `Qwen`) are not distributed in this repository and remain subject to their respective upstream model licenses and terms of use (including **CC BY-NC 4.0 + gated terms** for `MuScriptor/muscriptor-large` and **CC BY-NC-SA 4.0** for `hFT-Transformer` MAESTRO-V3 weights).
