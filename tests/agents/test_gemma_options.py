from __future__ import annotations

from typing import Any

import pytest

from src.agents.gemma_options import thinking_options


class TestThinkingOptions:
    """Avoid coercing configuration strings into a different experimental mode."""

    @pytest.mark.parametrize("invalid", ["false", "true", 0, 1, [], {}])
    def test_rejects_non_boolean_configuration(self, invalid: Any) -> None:
        with pytest.raises(ValueError, match="boolean"):
            thinking_options(invalid)
