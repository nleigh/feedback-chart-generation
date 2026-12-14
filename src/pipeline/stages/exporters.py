"""Built-in chart format adapters."""

from __future__ import annotations

from pathlib import Path

from src.pipeline.contracts import (
    ExportArtifact,
    PipelineConfig,
    RefinedArrangementBundle,
)


class FeedPakExporter:
    """Publish the validated FeedPak package."""

    name = "feedpak"

    def export(
        self, bundle: RefinedArrangementBundle, output_dir: Path, config: PipelineConfig
    ) -> ExportArtifact:
        """Write the package using the existing atomic publisher."""
        from src.ml.tab_note_utils import write_validated_feedpak

        path = output_dir / f"{bundle.stem_name}.feedpak"
        write_validated_feedpak(
            path,
            bundle.manifest,
            bundle.arrangement_documents,
            stem_files=bundle.stems,
            stem_blobs=bundle.sidecars,
            chord_display=True,
        )
        return ExportArtifact(self.name, path)


class MusicXmlExporter:
    """Publish the lead arrangement with the established MusicXML encoder."""

    name = "musicxml"

    def export(
        self, bundle: RefinedArrangementBundle, output_dir: Path, config: PipelineConfig
    ) -> ExportArtifact:
        """Serialize the finalized lead arrangement to MusicXML."""
        from src.ml.chart_arrangement_enhancer import export_musicxml

        lead = bundle.arrangements[0]
        path = output_dir / f"{bundle.stem_name}.musicxml"
        path.write_text(
            export_musicxml(
                lead["notes"],
                bundle.beats,
                title=bundle.title,
                artist=bundle.artist,
                open_midi=lead["open_midi"],
                meter_map=bundle.meter,
            ),
            encoding="utf-8",
        )
        return ExportArtifact(self.name, path)


class GuitarProExporter:
    """Publish finalized playable arrangements in GP5."""

    name = "gp5"

    def export(
        self, bundle: RefinedArrangementBundle, output_dir: Path, config: PipelineConfig
    ) -> ExportArtifact:
        """Write and round-trip the chart with PyGuitarPro."""
        from src.formatting.gp5_exporter import export_gp5

        path = output_dir / f"{bundle.stem_name}.gp5"
        diagnostics = export_gp5(
            path,
            bundle.arrangements,
            beats=bundle.beats,
            time_signatures=bundle.meter.get("time_signature_events"),
            title=bundle.title,
            artist=bundle.artist,
            bpm=float(bundle.meter.get("estimated_bpm", config.bpm)),
        )
        return ExportArtifact(self.name, path, diagnostics)
