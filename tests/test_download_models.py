from unittest.mock import patch

import pytest

from download_models import download_models


@pytest.mark.parametrize("hf_token", ["", "   "])
def test_download_models_ignores_blank_hf_token(tmp_path, monkeypatch, hf_token: str) -> None:
    monkeypatch.setenv("HF_TOKEN", hf_token)

    with patch("download_models.snapshot_download") as snapshot_download:
        result = download_models(target_dir=tmp_path)

    assert result == tmp_path
    assert snapshot_download.call_args.kwargs["token"] is None
