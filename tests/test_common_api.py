"""Common API contract: synthetic CPU/files only; no jobs or real credentials."""
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from molgap.common import transport


@pytest.fixture
def kaggle():
    if not (Path(__file__).resolve().parents[1] / "platforms/kaggle/platform.json").is_file():
        pytest.skip("SDK tests need the Kaggle plugin")
    from molgap.common import kaggle
    return kaggle


@pytest.mark.parametrize("value", ["READY"])
def test_sdk_status_uses_real_positional_signature(kaggle, value):
    class Api:
        def dataset_status(self, ref, /):
            assert ref == "owner/source"
            return value
    assert kaggle.dataset_status(Api(), "owner/source") == {"status": value.lower()}


@pytest.mark.parametrize("value", [None, {"status": "ready"}])
def test_malformed_sdk_status_is_not_a_ready_source(kaggle, value):
    with pytest.raises(ValueError):
        kaggle.dataset_status(NS(dataset_status=lambda _: value), "owner/source")


def test_unknown_sdk_state_never_leaks_a_signed_url_or_retries(kaggle):
    calls = []
    def fail(ref):
        calls.append(ref)
        raise RuntimeError("secret signed-url")
    with pytest.raises(RuntimeError) as error:
        kaggle.dataset_status(NS(dataset_status=fail), "owner/source")
    assert "signed-url" not in str(error.value) and len(calls) == 1
    class Missing(Exception):
        status = 404
    def missing(_):
        raise Missing()
    assert kaggle.dataset_status(NS(dataset_status=missing), "owner/source") is None


def test_explicit_account_client_ignores_global_oauth_without_environment_changes(kaggle, tmp_path, monkeypatch):
    import os
    before = dict(os.environ)
    clients = []
    class Api:
        config_values = {"username": "global-account", "token": "global-oauth"}
        def _load_config(self):
            raise AssertionError("Explicit credentials must not load global config")
    def client(**kwargs):
        value = NS(credentials=kwargs, _http_client=NS(_session=NS(auth="global-oauth"), _signed_in=False))
        clients.append(value)
        return value
    api_module = ModuleType("kaggle.api.kaggle_api_extended")
    api_module.KaggleApi = Api
    sdk_module = ModuleType("kagglesdk")
    sdk_module.KaggleClient = client
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", api_module)
    monkeypatch.setitem(sys.modules, "kagglesdk", sdk_module)
    key = tmp_path / "synthetic-key.json"
    key.write_text(json.dumps({"username": "requested", "key": "synthetic-not-a-real-key"}))
    api = kaggle.api_for_credentials(key)
    assert api.config_values == {"username": "requested", "key": "synthetic-not-a-real-key"}
    assert Api.config_values == {"username": "global-account", "token": "global-oauth"}
    for _ in range(2):
        c = api.build_kaggle_client()
        c._http_client._try_fill_auth()
        assert c._http_client._session.auth == ("requested", "synthetic-not-a-real-key")
        assert c._http_client._signed_in is True
    assert clients[0] is not clients[1] and dict(os.environ) == before


class Response:
    status_code = 200
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def iter_content(self, size):
        yield b"synthetic bytes"


def _download(tmp_path, **overrides):
    arguments = dict(urls={"remote.json": "synthetic-url"},
        required={"remote.json": ("kept.json", hashlib.sha256(b"synthetic bytes").hexdigest())},
        destination=tmp_path / "retained", http_session=NS(get=lambda *a, **k: Response()))
    arguments.update(overrides)
    return transport.download_pinned_files(**arguments)


def test_transport_is_atomic_pinned_and_idempotent(tmp_path):
    first = _download(tmp_path)
    second = _download(tmp_path, http_session=NS(get=lambda *a, **k: pytest.fail("repeat download")))
    assert first[0]["state"] == "RETAINED" and second[0]["state"] == "ALREADY_RETAINED"
    assert (tmp_path / "retained/kept.json").read_bytes() == b"synthetic bytes"
    assert len(list((tmp_path / "retained").iterdir())) == 1


def test_transport_never_publishes_hash_mismatch_or_overwrites_conflict(tmp_path):
    with pytest.raises(ValueError, match="hash"):
        _download(tmp_path, required={"remote.json": ("kept.json", "a"*64)})
    assert list((tmp_path / "retained").iterdir()) == []
    (tmp_path / "retained/kept.json").write_bytes(b"existing")
    with pytest.raises(ValueError, match="conflicts"):
        _download(tmp_path)
    assert (tmp_path / "retained/kept.json").read_bytes() == b"existing"


@pytest.mark.parametrize("binding", [
    ("../outside.json", "a"*64), ("C:/outside.json", "a"*64), ("kept.json", "not-a-hash"),
])
def test_invalid_pins_fail_before_download_or_destination_creation(tmp_path, binding):
    with pytest.raises(ValueError):
        _download(tmp_path, required={"remote.json": binding})
    assert not (tmp_path / "retained").exists()


def test_transport_rejects_aliases_and_unselected_urls(tmp_path):
    with pytest.raises(ValueError):
        _download(tmp_path, required={"a.json": ("x.json", "a"*64), "b.json": ("X.json", "b"*64)})
    with pytest.raises(ValueError):
        _download(tmp_path, urls={"remote.json": "url", "extra.json": "url"})
    assert not (tmp_path / "retained").exists()
