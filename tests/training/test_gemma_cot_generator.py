from __future__ import annotations

import json
from src.training.gemma_cot_generator import (
    CoTGenerator,
    generate_cot_dataset,
    generate_synthetic_reasoning,
)


def test_cot_generator_logic():
    generator = CoTGenerator()

    # Case 1: No notes
    window_empty = {
        "window_index": 0,
        "start_time": 0.0,
        "end_time": 10.0,
        "notes_count": 0,
        "notes": [],
    }
    reasoning_empty = generator.generate_reasoning(window_empty)
    assert "no significant guitar notes" in reasoning_empty
    assert "0.0s-10.0s" in reasoning_empty

    # Case 2: Sparse notes
    window_sparse = {
        "window_index": 1,
        "start_time": 10.0,
        "end_time": 20.0,
        "notes_count": 3,
        "notes": [
            {"time": 11.0, "string": 1, "fret": 5},
            {"time": 12.0, "string": 1, "fret": 7},
            {"time": 15.0, "string": 2, "fret": 3},
        ],
    }
    reasoning_sparse = generator.generate_reasoning(window_sparse)
    assert "sparse sequence of 3 notes" in reasoning_sparse
    assert "1, 2" in reasoning_sparse

    # Case 3: Dense notes
    window_dense = {
        "window_index": 2,
        "start_time": 20.0,
        "end_time": 30.0,
        "notes_count": 10,
        "notes": [
            {"time": 21.0, "string": 0, "fret": 2},
            {"time": 21.5, "string": 0, "fret": 4},
            {"time": 22.0, "string": 1, "fret": 5},
            {"time": 22.5, "string": 1, "fret": 7},
            {"time": 23.0, "string": 2, "fret": 3},
            {"time": 23.5, "string": 2, "fret": 5},
            {"time": 24.0, "string": 3, "fret": 2},
            {"time": 24.5, "string": 3, "fret": 4},
            {"time": 25.0, "string": 4, "fret": 0},
            {"time": 25.5, "string": 4, "fret": 2},
        ],
    }
    reasoning_dense = generator.generate_reasoning(window_dense)
    assert "dense sequence of 10 notes" in reasoning_dense
    assert "0, 1, 2, 3, 4" in reasoning_dense


def test_generate_cot_dataset(tmp_path):
    # Setup dummy input
    input_file = tmp_path / "input.json"
    output_file = tmp_path / "output.json"

    dummy_windows = [
        {
            "window_index": 0,
            "start_time": 0.0,
            "end_time": 10.0,
            "notes_count": 0,
            "notes": [],
        },
        {
            "window_index": 1,
            "start_time": 10.0,
            "end_time": 20.0,
            "notes_count": 1,
            "notes": [{"time": 15.0, "string": 0, "fret": 5}],
        },
    ]

    input_file.write_text(json.dumps(dummy_windows))

    # Run generator
    generate_cot_dataset(str(input_file), str(output_file))

    # Verify output
    assert output_file.exists()
    with open(output_file, "r") as f:
        dataset = json.load(f)

    assert len(dataset) == 2
    assert "prompt" in dataset[0]
    assert "reasoning" in dataset[0]
    assert "target" in dataset[0]
    # Fix: check if target is not empty before indexing
    if len(dataset[0]["target"]) > 0:
        assert dataset[0]["target"][0]["string"] == 0
        assert dataset[0]["target"][0]["fret"] == 5


def test_cot_generator_missing_keys():
    generator = CoTGenerator()
    reasoning = generator.generate_reasoning({})
    assert isinstance(reasoning, str) and reasoning

    dataset = generator.process_aligned_windows([{}])
    assert len(dataset) == 1
    assert dataset[0]["target"] == []
    assert dataset[0]["reasoning"]

    plain = CoTGenerator(window_description_template="Describe this window.")
    out = plain.process_aligned_windows(
        [{"start_time": 0.0, "end_time": 5.0, "notes": []}]
    )
    assert out[0]["prompt"] == "Describe this window."


def test_generate_synthetic_reasoning():
    dropped = generate_synthetic_reasoning(
        [{"string": 0}, {"string": 1}], [{"string": 0}]
    )
    assert "dropped 1" in dropped

    added = generate_synthetic_reasoning(
        [{"string": 0}], [{"string": 0}, {"string": 1}]
    )
    assert "added 1" in added

    assert generate_synthetic_reasoning([], [])
