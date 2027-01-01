# Stem Fission Large

Use `--separator stem_fission` to replace the bass, drums and vocals
estimates in a chart. The six-stem BS-Roformer checkpoint still supplies
guitar, piano and other instruments. Guitar fusion runs before the three
tracks are replaced. Automatic separation stays unchanged.

Listen to the new bass stem against the original mix. Low guitar notes
can appear on both tracks. On a solo recording, consider `--stem-mode minimal`
for single-song playback or keep the automatic separator.

## Set up the optional worker

Start with the [charting environment](getting-started.md) and configure
`MODELS_DIR`. For charting, also install the six-stem BS-Roformer model
and its runtime. The standalone four-track command below only needs
the Stem Fission worker and its own weights.

The worker runs [Stem Fission](https://github.com/facebookresearch/stem-fission/tree/68b464ecb92f6d6b60747e52a46279b77e401db5)
in a separate Python environment. These commands select CUDA 12.8 wheels
on Windows. The adapter reads and writes with SoundFile and passes samples
directly to the model, so the upstream command-line decoder is unnecessary.

```powershell
uv venv --python .venv\Scripts\python.exe .venv-stem-fission
$worker = ".venv-stem-fission\Scripts\python.exe"
uv pip install --python $worker --torch-backend cu128 torch==2.11.0 torchaudio==2.11.0 numpy soundfile
uv pip install --python $worker --no-deps "git+https://github.com/facebookresearch/stem-fission@68b464ecb92f6d6b60747e52a46279b77e401db5"
```

On Linux use `.venv/bin/python` and `.venv-stem-fission/bin/python`.
For an existing worker installation, set `STEM_FISSION_PYTHON` to the
absolute interpreter path.

Obtain the [four v1-Large checkpoints](https://huggingface.co/facebook/stem-fission/tree/main)
from the publisher under the applicable terms and put them in the
`stem-fission` subdirectory of `MODELS_DIR`. Keep the original file names.

- `stem-fission-v1-Large-encoder-8045edcd.pt`
- `stem-fission-v1-Large-bass-ebeedc44.pt`
- `stem-fission-v1-Large-drums-d6cba0a7.pt`
- `stem-fission-v1-Large-vocals-9b7b98a7.pt`

Verify the environment and all four SHA-256 digests without starting GPU
inference. An exception identifies a missing runtime or invalid checkpoint.

```powershell
& .venv\Scripts\python.exe -c "from src.audio.stem_fission_runner import verified_identity; print(verified_identity()['model'])"
```

To check both separators, the worker's CUDA availability and the rest
of the charting environment, set `separator: stem_fission` in a local
pipeline YAML file and pass its path to
`feedback-chart-generation doctor --pipeline-config selection.yaml`.

## Run separation

Use authorised local audio. Run while the GPU is free of other inference
servers. Both routes use CUDA FP32 at `highest` quality. For recordings
over ten minutes use `chart-long` so the worker processes short segments.

```powershell
& .venv\Scripts\feedback-chart-generation.exe chart mix.wav --separator stem_fission --qa-mode none
& .venv\Scripts\feedback-chart-generation.exe chart-long concert.wav --separator stem_fission --qa-mode none
```

For a four-track audition of a short mono or stereo file, give the runner
a dedicated output folder. It writes `bass.wav`, `vocals.wav`, `drums.wav`
and `other.wav` as stereo float audio on the input timeline. Here `other.wav`
includes guitar and piano. Adding it to the six chart stems would duplicate
those instruments.

```powershell
& .venv\Scripts\python.exe -m src.audio.stem_fission_runner mix.wav output/stem-fission
```

The runner compares the recording, worker code, runtime, weights and all
four output hashes with `stem_fission.json`. A mismatch triggers a fresh
pass that replaces the four named files. Keep any manual edits elsewhere.

Add `--compare-roformer` to the standalone command to run BS-Roformer
separately on the mix, the residual and the residual plus bass. Compare
guitar and piano on the same passages in each result. These comparisons
do not change the source used for charting.
