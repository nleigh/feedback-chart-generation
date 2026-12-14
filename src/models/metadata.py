from __future__ import annotations


from pydantic import BaseModel, ConfigDict, Field


class SongMetadata(BaseModel):
    """Core metadata describing a single track processed by the charting pipeline.

    This model is the canonical representation of song-level information flowing
    through the pipeline.  Downstream components (stem separation, transcription,
    manifest generation) consume an instance of this class to populate output
    artefacts and provide traceability back to the source material.

    Example payload::

        {
            "title": "Master of Puppets",
            "artist": "Metallica",
            "album": "Master of Puppets",
            "year": 1986,
            "tempo": 212.0
        }
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "title": "Master of Puppets",
                "artist": "Metallica",
                "album": "Master of Puppets",
                "year": 1986,
                "tempo": 212.0,
            }
        }
    )

    title: str = Field(
        ...,
        description="Official title of the track as it appears in-game.",
        examples=["Master of Puppets", "Enter Sandman", "Black Mass"],
    )
    artist: str = Field(
        ...,
        description="Primary performing artist or band.",
        examples=["Metallica", "Foo Fighters", "Megadeth"],
    )
    album: str = Field(
        ...,
        description="Album on which the track was originally released.",
        examples=["Master of Puppets", "The Colour and the Shape"],
    )
    year: int = Field(
        ...,
        description="Year the album was originally released.",
        ge=1900,
        le=2100,
        examples=[1986, 1997, 2009],
    )
    tempo: float = Field(
        ...,
        description="Base tempo of the track in beats-per-minute (BPM).",
        gt=0.0,
        examples=[212.0, 157.0, 120.5],
    )
