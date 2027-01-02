"""
Setup detection, provider configuration and wizard controls.

Unit scenarios are offline. Server discovery and model-listing integration
scenarios use owned loopback HTTP endpoints.
"""

import subprocess
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
import pytest
import requests

from desktop_app.whisper_models import wizard_model_options
from desktop_app.setup_wizard import (
    check_ollama_cli,
    check_ollama_server,
    get_required_models,
    check_installed_models,
    check_ollama_status,
    resolve_ollama_path,
    should_show_setup_wizard,
    OllamaStatus,
    MCPPage,
    SearchProvidersPage,
    ProviderChoicePage,
    OpenAICompatiblePage,
)
from desktop_app.mcp_catalogue import get_wizard_entries
from desktop_app import setup_wizard
from jarvis.config import DEFAULT_CHAT_MODEL
from jarvis.llm import ollama
from jarvis.utils.location import (
    get_location_context,
    is_location_available,
    _is_private_ip,
)


@pytest.fixture
def stub_openai_server(owned_loopback_http):
    """A minimal in-process server answering GET /v1/models, for exercising
    the wizard's model-fetch against a real HTTP endpoint."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            if self.path.endswith("/models"):
                body = json.dumps({"data": [{"id": "stub-chat"}, {"id": "stub-embed"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    base = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield base, httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3)
        assert not thread.is_alive()


@pytest.fixture
def unavailable_openai_endpoint(owned_loopback_http):
    """Reserve an owned port without listening so failure cannot hit another service."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as stream:
        stream.bind(("127.0.0.1", 0))
        yield f"http://127.0.0.1:{stream.getsockname()[1]}/v1"


@pytest.fixture
def real_executable_probe(tmp_path):
    """Observe independent filesystem probes while a detection scenario runs."""
    executable = sys.executable
    absent_file = str(tmp_path / 'absent-executable')

    def probe():
        return (shutil.which(executable), os.path.isfile(executable),
                os.access(executable, os.X_OK), os.access(absent_file, os.X_OK))

    expected = probe()
    assert expected == (executable, True, True, False)
    with ThreadPoolExecutor(max_workers=1) as worker:
        yield lambda: (worker.submit(probe).result(timeout=5), expected)


@pytest.mark.unit
@pytest.mark.usefixtures('no_network')
class TestCheckOllamaCli:
    """Tests for Ollama CLI detection."""

    @pytest.fixture(autouse=True)
    def detection_modules(self, monkeypatch):
        """Keep detection stubs local to the wizard's imported modules."""
        monkeypatch.setattr(setup_wizard, 'shutil', SimpleNamespace(**vars(shutil)))
        monkeypatch.setattr(setup_wizard, 'os', SimpleNamespace(**{
            **vars(os), 'path': SimpleNamespace(**vars(os.path)),
        }))

    def test_detects_ollama_in_path(self, real_executable_probe):
        """When ollama is in PATH, returns True with path."""
        with patch.object(setup_wizard.shutil, 'which', return_value='/usr/local/bin/ollama'):
            is_installed, path = check_ollama_cli()

            assert is_installed is True
            assert path == "/usr/local/bin/ollama"
            actual, expected = real_executable_probe()
            assert actual == expected

    def test_returns_false_when_not_installed(self, real_executable_probe):
        """When ollama is not installed anywhere, returns False."""
        with patch.object(setup_wizard.shutil, 'which', return_value=None), \
                patch.object(setup_wizard.os.path, 'isfile', return_value=False):
            is_installed, path = check_ollama_cli()

            assert is_installed is False
            assert path is None
            actual, expected = real_executable_probe()
            assert actual == expected

    def test_checks_macos_homebrew_path(self, real_executable_probe):
        """On macOS, checks Homebrew installation path."""
        with patch.object(setup_wizard.shutil, 'which', return_value=None), \
                patch.object(setup_wizard.os.path, 'isfile', side_effect=lambda p: p == '/opt/homebrew/bin/ollama'), \
                patch.object(setup_wizard.os, 'access', return_value=True):
            is_installed, path = check_ollama_cli()

            assert is_installed is True
            assert path == "/opt/homebrew/bin/ollama"
            actual, expected = real_executable_probe()
            assert actual == expected


@pytest.fixture
def real_http_protocol_probe():
    """Exercise independent HTTP protocol validation without opening a socket."""
    with ThreadPoolExecutor(max_workers=1) as worker:
        yield lambda: worker.submit(requests.get, 'jarvis-test://unsupported-transport', timeout=1).result(timeout=5)


@pytest.mark.unit
@pytest.mark.usefixtures('no_network')
class TestCheckOllamaServer:
    """Tests for Ollama server detection."""

    @pytest.fixture(autouse=True)
    def detection_transport(self, monkeypatch, mock_config):
        """Use owned configuration and isolate the backend HTTP stub."""
        mock_config.ollama_base_url = 'http://wizard-test.invalid:11434'
        monkeypatch.setattr(setup_wizard, 'load_settings', lambda: mock_config)

    def test_detects_running_server(self, real_http_protocol_probe):
        """When server is running, returns True with version."""
        mock_response = requests.Response()
        mock_response.status_code = 200
        mock_response._content = json.dumps({'version': '0.1.23'}).encode()

        with patch.object(ollama.http, 'get', return_value=mock_response):
            is_running, version = check_ollama_server()

            assert is_running is True
            assert version == "0.1.23"
            with pytest.raises(requests.exceptions.InvalidSchema):
                real_http_protocol_probe()

    def test_returns_false_when_server_not_running(self, real_http_protocol_probe):
        """When server is not responding, returns False."""
        with patch.object(ollama.http, 'get', side_effect=requests.exceptions.ConnectionError('Connection refused')):
            is_running, version = check_ollama_server()

            assert is_running is False
            assert version is None
            with pytest.raises(requests.exceptions.InvalidSchema):
                real_http_protocol_probe()

    def test_handles_timeout(self, real_http_protocol_probe):
        """When request times out, returns False."""
        with patch.object(ollama.http, 'get', side_effect=requests.exceptions.Timeout):
            is_running, version = check_ollama_server()

            assert is_running is False
            assert version is None
            with pytest.raises(requests.exceptions.InvalidSchema):
                real_http_protocol_probe()


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestGetRequiredModels:
    """Tests for getting required models from config."""

    def test_returns_models_from_config(self):
        """Returns chat and embed models from config."""
        mock_settings = MagicMock()
        mock_settings.ollama_chat_model = "llama2:7b"
        mock_settings.ollama_embed_model = "nomic-embed-text"
        mock_settings.fast_model = "gemma4:e2b"

        with patch("desktop_app.setup_wizard.load_settings", return_value=mock_settings):
            models = get_required_models()

            assert "llama2:7b" in models
            assert "nomic-embed-text" in models

    def test_includes_fast_model_when_different_from_chat(self):
        """Includes the fast model when it differs from the chat model."""
        mock_settings = MagicMock()
        mock_settings.ollama_chat_model = "gpt-oss:20b"  # Different from fast model
        mock_settings.ollama_embed_model = "nomic-embed-text"
        mock_settings.fast_model = "gemma4:e2b"

        with patch("desktop_app.setup_wizard.load_settings", return_value=mock_settings):
            models = get_required_models()

            # Should have 3 models: chat, embed, and the fast model
            assert len(models) == 3
            assert "gpt-oss:20b" in models
            assert "nomic-embed-text" in models
            assert "gemma4:e2b" in models  # the fast model is always required

    def test_fast_model_equal_to_chat_is_not_duplicated(self):
        """When the fast model is the chat model, the pull list stays at two
        entries — no duplicate download of the same model."""
        mock_settings = MagicMock()
        mock_settings.ollama_chat_model = "gemma4:e2b"
        mock_settings.ollama_embed_model = "nomic-embed-text"
        mock_settings.fast_model = "gemma4:e2b"

        with patch("desktop_app.setup_wizard.load_settings", return_value=mock_settings):
            models = get_required_models()
            assert len(models) == 2
            assert models.count("gemma4:e2b") == 1

    def test_returns_defaults_on_config_error(self):
        """Returns default models if config can't be loaded."""
        with patch("desktop_app.setup_wizard.load_settings", side_effect=Exception("Config error")):
            models = get_required_models()

            from jarvis.config import DEFAULT_CHAT_MODEL, DEFAULT_FAST_MODEL
            assert set(models) == {DEFAULT_CHAT_MODEL, DEFAULT_FAST_MODEL, "nomic-embed-text"}

    def _cfg(self, **over):
        from types import SimpleNamespace
        base = dict(
            llm_provider="ollama",
            embedding_provider="",
            ollama_chat_model="gemma4:e2b",
            ollama_embed_model="nomic-embed-text",
            fast_model="gemma4:e2b",
        )
        base.update(over)
        return SimpleNamespace(**base)

    def test_pure_ollama_requires_chat_embed_judge(self):
        """The default local setup needs the chat model, embed model, and
        (distinct) intent-judge model — all pulled from Ollama."""
        cfg = self._cfg(llm_provider="ollama", ollama_chat_model="gpt-oss:20b")
        with patch("desktop_app.setup_wizard.load_settings", return_value=cfg):
            models = get_required_models()
        assert models == ["gpt-oss:20b", "nomic-embed-text", "gemma4:e2b"]

    def test_pure_openai_requires_no_ollama_models(self):
        """Chat, judge, and embeddings all remote: nothing to pull locally."""
        cfg = self._cfg(llm_provider="openai_compatible", embedding_provider="")
        with patch("desktop_app.setup_wizard.load_settings", return_value=cfg):
            models = get_required_models()
        assert models == []

    def test_openai_chat_with_ollama_embeddings_requires_only_embed_model(self):
        """The advanced split: chat/judge remote, embeddings on Ollama. Only
        the embedding model must be present locally — not the remote chat
        model name, not the intent-judge model."""
        cfg = self._cfg(
            llm_provider="openai_compatible",
            embedding_provider="ollama",
            ollama_chat_model="some-remote-model",
        )
        with patch("desktop_app.setup_wizard.load_settings", return_value=cfg):
            models = get_required_models()
        assert models == ["nomic-embed-text"]

    def test_ollama_chat_with_openai_embeddings_skips_embed_model(self):
        """Chat/judge on Ollama, embeddings remote: pull chat + judge, not
        the Ollama embed model."""
        cfg = self._cfg(
            llm_provider="ollama",
            embedding_provider="openai_compatible",
            ollama_chat_model="gpt-oss:20b",
        )
        with patch("desktop_app.setup_wizard.load_settings", return_value=cfg):
            models = get_required_models()
        assert models == ["gpt-oss:20b", "gemma4:e2b"]


@pytest.fixture
def real_child_process_probe():
    """Run an independent Python child without site hooks or user imports."""
    command = [sys.executable, '-I', '-S', '-c', "print('independent child')"]
    with ThreadPoolExecutor(max_workers=1) as worker:
        yield lambda: worker.submit(subprocess.run, command, capture_output=True, text=True, timeout=5).result(timeout=10)


@pytest.mark.unit
@pytest.mark.usefixtures('no_network')
class TestCheckInstalledModels:
    """Tests for checking installed Ollama models."""

    @pytest.fixture(autouse=True)
    def detection_processes(self, monkeypatch):
        """Keep process and executable lookup stubs local to the wizard."""
        monkeypatch.setattr(setup_wizard, 'subprocess', SimpleNamespace(**vars(subprocess)))
        monkeypatch.setattr(setup_wizard, 'shutil', SimpleNamespace(**vars(shutil)))

    def test_parses_ollama_list_output(self, real_child_process_probe):
        """Correctly parses 'ollama list' output."""
        mock_result = subprocess.CompletedProcess(['/usr/bin/ollama', 'list'], 0, stdout="""NAME                       ID              SIZE      MODIFIED
llama2:7b                  abc123          3.8 GB    2 days ago
nomic-embed-text:latest    def456          274 MB    1 week ago
""")

        with patch.object(setup_wizard.subprocess, 'run', return_value=mock_result):
            models = check_installed_models("/usr/bin/ollama")

            assert "llama2:7b" in models
            assert "nomic-embed-text:latest" in models
            child = real_child_process_probe()
            assert (child.returncode, child.stdout) == (0, 'independent child\n')

    def test_returns_empty_on_error(self, real_child_process_probe):
        """Returns empty list if ollama list fails."""
        mock_result = subprocess.CompletedProcess(['/wizard/test/ollama', 'list'], 1, stdout='')

        with patch.object(setup_wizard.subprocess, 'run', return_value=mock_result):
            models = check_installed_models('/wizard/test/ollama')

            assert models == []
            child = real_child_process_probe()
            assert (child.returncode, child.stdout) == (0, 'independent child\n')

    def test_handles_subprocess_exception(self, real_child_process_probe):
        """Returns empty list if subprocess raises exception."""
        with patch.object(setup_wizard.subprocess, 'run', side_effect=FileNotFoundError('Command not found')):
            models = check_installed_models('/wizard/test/ollama')

            assert models == []
            child = real_child_process_probe()
            assert (child.returncode, child.stdout) == (0, 'independent child\n')

    def test_falls_back_to_check_ollama_cli_when_path_unset(self, real_child_process_probe, real_executable_probe):
        """When PATH does not contain ollama (e.g. frozen macOS .app launch),
        falls back to check_ollama_cli() so the resolved binary is invoked
        instead of plain "ollama" which would fail with FileNotFoundError."""
        mock_result = subprocess.CompletedProcess(['/usr/local/bin/ollama', 'list'], 0,
            stdout='NAME    ID    SIZE    MODIFIED\nllama2:7b    abc    3.8 GB    1d\n')

        with patch.object(setup_wizard.shutil, 'which', return_value=None), \
                patch.object(setup_wizard, 'check_ollama_cli', return_value=(True, '/usr/local/bin/ollama')), \
                patch.object(setup_wizard.subprocess, 'run', return_value=mock_result) as run:
            models = check_installed_models()

            assert "llama2:7b" in models
            args, _ = run.call_args
            assert args[0][0] == "/usr/local/bin/ollama"
            actual, expected = real_executable_probe()
            assert actual == expected
            child = real_child_process_probe()
            assert (child.returncode, child.stdout) == (0, 'independent child\n')


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestResolveOllamaPath:
    """Tests for the ollama CLI path resolver."""

    def test_prefers_path_lookup(self):
        with patch("desktop_app.setup_wizard.shutil.which", return_value="/opt/homebrew/bin/ollama"):
            assert resolve_ollama_path() == "/opt/homebrew/bin/ollama"

    def test_falls_back_to_check_ollama_cli(self):
        with patch("desktop_app.setup_wizard.shutil.which", return_value=None):
            with patch(
                "desktop_app.setup_wizard.check_ollama_cli",
                return_value=(True, "/usr/local/bin/ollama"),
            ):
                assert resolve_ollama_path() == "/usr/local/bin/ollama"

    def test_returns_literal_when_nothing_resolves(self):
        with patch("desktop_app.setup_wizard.shutil.which", return_value=None):
            with patch(
                "desktop_app.setup_wizard.check_ollama_cli",
                return_value=(False, None),
            ):
                assert resolve_ollama_path() == "ollama"


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestCheckOllamaStatus:
    """Tests for complete Ollama status check."""

    def test_fully_setup_status(self):
        """Returns correct status when everything is set up."""
        with patch("desktop_app.setup_wizard.check_ollama_cli", return_value=(True, "/usr/bin/ollama")):
            with patch("desktop_app.setup_wizard.check_ollama_server", return_value=(True, "0.1.23")):
                with patch("desktop_app.setup_wizard.get_required_models", return_value=["llama2:7b"]):
                    with patch("desktop_app.setup_wizard.check_installed_models", return_value=["llama2:7b"]):
                        status = check_ollama_status()

                        assert status.is_cli_installed is True
                        assert status.is_server_running is True
                        assert status.missing_models == []
                        assert status.is_fully_setup is True

    def test_missing_cli_status(self):
        """Returns correct status when CLI is not installed."""
        with patch("desktop_app.setup_wizard.check_ollama_cli", return_value=(False, None)):
            with patch("desktop_app.setup_wizard.check_ollama_server", return_value=(False, None)):
                with patch("desktop_app.setup_wizard.get_required_models", return_value=["llama2:7b"]):
                    status = check_ollama_status()

                    assert status.is_cli_installed is False
                    assert status.is_fully_setup is False
                    assert "llama2:7b" in status.missing_models

    def test_missing_models_status(self):
        """Returns correct status when models are missing."""
        with patch("desktop_app.setup_wizard.check_ollama_cli", return_value=(True, "/usr/bin/ollama")):
            with patch("desktop_app.setup_wizard.check_ollama_server", return_value=(True, "0.1.23")):
                with patch("desktop_app.setup_wizard.get_required_models", return_value=["llama2:7b", "codellama"]):
                    with patch("desktop_app.setup_wizard.check_installed_models", return_value=["llama2:7b"]):
                        status = check_ollama_status()

                        assert status.is_cli_installed is True
                        assert status.is_server_running is True
                        assert "codellama" in status.missing_models
                        assert status.is_fully_setup is False


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestShouldShowSetupWizard:
    """Tests for wizard display logic."""

    def test_returns_false_when_fully_setup(self):
        """Returns False when everything is configured."""
        mock_status = OllamaStatus(
            is_cli_installed=True,
            cli_path="/usr/bin/ollama",
            is_server_running=True,
            server_version="0.1.23",
            installed_models=["llama2:7b"],
            missing_models=[],
        )

        with patch("desktop_app.setup_wizard.check_ollama_status", return_value=mock_status):
            assert should_show_setup_wizard() is False

    def test_returns_true_when_cli_missing(self):
        """Returns True when CLI is not installed."""
        mock_status = OllamaStatus(
            is_cli_installed=False,
            is_server_running=False,
            missing_models=["llama2:7b"],
        )

        with patch("desktop_app.setup_wizard.check_ollama_status", return_value=mock_status):
            assert should_show_setup_wizard() is True

    def test_returns_false_when_server_not_running_but_cli_installed(self):
        """Returns False when server is not running but CLI is installed.

        The app can auto-start the server, so no wizard needed.
        """
        mock_status = OllamaStatus(
            is_cli_installed=True,
            cli_path="/usr/bin/ollama",
            is_server_running=False,
            missing_models=[],
        )

        with patch("desktop_app.setup_wizard.check_ollama_status", return_value=mock_status):
            assert should_show_setup_wizard() is False

    def test_returns_true_when_models_missing(self):
        """Returns True when required models are missing."""
        mock_status = OllamaStatus(
            is_cli_installed=True,
            cli_path="/usr/bin/ollama",
            is_server_running=True,
            server_version="0.1.23",
            installed_models=[],
            missing_models=["llama2:7b"],
        )

        with patch("desktop_app.setup_wizard.check_ollama_status", return_value=mock_status):
            assert should_show_setup_wizard() is True

    def test_returns_false_for_openai_compatible_provider(self):
        """An OpenAI-compatible user has opted out of the local Ollama
        stack, so the Ollama-centric wizard must never auto-show even if
        the Ollama CLI is absent."""
        from types import SimpleNamespace
        missing_cli = OllamaStatus(
            is_cli_installed=False,
            is_server_running=False,
            missing_models=["llama2:7b"],
        )
        cfg = SimpleNamespace(llm_provider="openai_compatible")
        with patch("desktop_app.setup_wizard.load_settings", return_value=cfg), \
             patch("desktop_app.setup_wizard.check_ollama_status", return_value=missing_cli):
            assert should_show_setup_wizard() is False

    def test_returns_true_when_force_server_check_and_server_down(self):
        """Returns True for force_server_check when CLI is installed but
        server is not running (auto-start already failed)."""
        mock_status = OllamaStatus(
            is_cli_installed=True,
            cli_path="/usr/bin/ollama",
            is_server_running=False,
            missing_models=[],
        )
        with patch("desktop_app.setup_wizard.check_ollama_status", return_value=mock_status):
            assert should_show_setup_wizard(force_server_check=True) is True

    def test_force_server_check_still_returns_true_when_cli_missing(self):
        """force_server_check does not suppress other triggers (CLI missing)."""
        mock_status = OllamaStatus(
            is_cli_installed=False,
            is_server_running=False,
            missing_models=[],
        )
        with patch("desktop_app.setup_wizard.check_ollama_status", return_value=mock_status):
            assert should_show_setup_wizard(force_server_check=True) is True

    def test_force_server_check_ignored_for_openai_compatible(self):
        """force_server_check is dead code when llm_provider is
        openai_compatible — the early return prevents it from firing."""
        from types import SimpleNamespace
        cfg = SimpleNamespace(llm_provider="openai_compatible")
        mock_status = OllamaStatus(
            is_cli_installed=True,
            is_server_running=False,
            missing_models=[],
        )
        with patch("desktop_app.setup_wizard.load_settings", return_value=cfg), \
             patch("desktop_app.setup_wizard.check_ollama_status", return_value=mock_status):
            assert should_show_setup_wizard(force_server_check=True) is False

    def test_force_server_check_still_returns_false_when_everything_ok(self):
        """force_server_check still returns False when everything is fine."""
        mock_status = OllamaStatus(
            is_cli_installed=True,
            cli_path="/usr/bin/ollama",
            is_server_running=True,
            server_version="0.1.23",
            installed_models=["llama2:7b"],
            missing_models=[],
        )
        with patch("desktop_app.setup_wizard.check_ollama_status", return_value=mock_status):
            assert should_show_setup_wizard(force_server_check=True) is False


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestProviderChoicePage:
    """The first real wizard decision: which runtime serves the LLM."""

    def test_validate_writes_openai_compatible_provider(self):
        """Selecting the OpenAI-compatible card persists llm_provider."""
        import tempfile, json
        from pathlib import Path
        page = ProviderChoicePage.__new__(ProviderChoicePage)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{}")
            cfg_path = Path(f.name)
        try:
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page._selected = "openai_compatible"
                assert page.validatePage() is True
            saved = json.loads(cfg_path.read_text())
            assert saved["llm_provider"] == "openai_compatible"
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_validate_removes_provider_override_for_ollama(self):
        """Selecting Ollama clears the openai_compatible overrides so the
        Ollama settings become authoritative again (no stale base URL /
        model / key left pointing at a former OpenAI-compatible server)."""
        import tempfile, json
        from pathlib import Path
        page = ProviderChoicePage.__new__(ProviderChoicePage)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({
                "llm_provider": "openai_compatible",
                "llm_base_url": "http://localhost:1234/v1",
                "llm_api_key": "sk-x",
                "llm_chat_model": "lmstudio/gemma",
                "embedding_model": "text-embedding-3-small",
            }, f)
            cfg_path = Path(f.name)
        try:
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page._selected = "ollama"
                assert page.validatePage() is True
            saved = json.loads(cfg_path.read_text())
            assert saved.get("llm_provider", "ollama") == "ollama"
            for stale in ("llm_base_url", "llm_api_key", "llm_chat_model",
                          "embedding_model", "embedding_base_url", "embedding_api_key"):
                assert stale not in saved, f"{stale} must be cleared on the Ollama path"
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_nextid_routes_openai_to_config_page(self):
        """OpenAI-compatible selection jumps to the connection-config page."""
        page = ProviderChoicePage.__new__(ProviderChoicePage)
        page._selected = "openai_compatible"
        wizard = MagicMock()
        wizard.openai_compat_page_id = 42
        page.wizard = MagicMock(return_value=wizard)
        with patch("desktop_app.setup_wizard.SetupWizard", MagicMock):
            assert page.nextId() == 42

    def test_preselects_openai_from_existing_config(self, qapp):
        """Re-running the wizard reflects the saved provider: an existing
        openai_compatible config preselects the OpenAI card."""
        import tempfile, json
        from pathlib import Path
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"llm_provider": "openai_compatible"}, f)
            cfg_path = Path(f.name)
        try:
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page = ProviderChoicePage()  # __init__ calls _preselect_from_config
            assert page._selected == "openai_compatible"
            assert page._openai_radio.isChecked() is True
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_preselects_ollama_by_default(self, qapp):
        """A config without llm_provider (the default install) preselects Ollama."""
        import tempfile, json
        from pathlib import Path
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{}")
            cfg_path = Path(f.name)
        try:
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page = ProviderChoicePage()
            assert page._selected == "ollama"
            assert page._ollama_radio.isChecked() is True
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_radios_are_mutually_exclusive(self, qapp):
        """The two provider radios live in separate cards, so they need a
        shared QButtonGroup to be mutually exclusive — checking one must
        uncheck the other (and update the selection)."""
        import tempfile
        from pathlib import Path
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{}")
            cfg_path = Path(f.name)
        try:
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page = ProviderChoicePage()
            # Default: Ollama selected, OpenAI not.
            assert page._ollama_radio.isChecked() and not page._openai_radio.isChecked()
            page._openai_radio.setChecked(True)
            assert page._openai_radio.isChecked()
            assert not page._ollama_radio.isChecked(), "radios must be mutually exclusive"
            assert page._selected == "openai_compatible"
            page._ollama_radio.setChecked(True)
            assert not page._openai_radio.isChecked()
            assert page._selected == "ollama"
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_openai_card_describes_a_local_server(self, qapp):
        """The OpenAI-compatible card must not imply the option is cloud /
        less private: its copy clarifies it points at a local server."""
        import tempfile
        from pathlib import Path
        from PyQt6.QtWidgets import QLabel
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{}")
            cfg_path = Path(f.name)
        try:
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page = ProviderChoicePage()
            blob = " ".join(lbl.text().lower() for lbl in page.findChildren(QLabel))
            assert "local" in blob and "network" in blob, (
                "provider copy should make clear the OpenAI-compatible option "
                "is also local"
            )
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_nextid_ollama_routes_to_welcome(self):
        """Ollama selection goes to the Welcome/status page."""
        page = ProviderChoicePage.__new__(ProviderChoicePage)
        page._selected = "ollama"
        wizard = MagicMock()
        wizard.welcome_page_id = 5
        page.wizard = MagicMock(return_value=wizard)
        with patch("desktop_app.setup_wizard.SetupWizard", MagicMock):
            assert page.nextId() == 5

    def test_wizard_starts_on_whisper(self, qapp):
        """Whisper setup is the first step — it has no LLM dependencies
        and informs VRAM calculations on the Models page."""
        import tempfile
        from pathlib import Path
        from desktop_app.setup_wizard import SetupWizard
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{}")
            cfg_path = Path(f.name)
        try:
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                wiz = SetupWizard()
            assert wiz.startId() == wiz.mlx_whisper_page_id
        finally:
            cfg_path.unlink(missing_ok=True)


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestWelcomePageFlow:
    """The Welcome/status page is reached only on the Ollama branch."""

    def test_nextid_enters_ollama_flow(self):
        from desktop_app.setup_wizard import WelcomePage
        page = WelcomePage.__new__(WelcomePage)
        wizard = MagicMock()
        wizard.ollama_entry_page_id = MagicMock(return_value=9)
        page.wizard = MagicMock(return_value=wizard)
        with patch("desktop_app.setup_wizard.SetupWizard", MagicMock):
            assert page.nextId() == 9


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestOpenAICompatiblePage:
    """Collects the OpenAI-compatible connection details."""

    def test_incomplete_without_base_url_and_model(self):
        page = OpenAICompatiblePage.__new__(OpenAICompatiblePage)
        page._base_url = ""
        page._chat_model = ""
        assert page._is_ready("", "") is False
        assert page._is_ready("http://localhost:1234/v1", "") is False
        assert page._is_ready("", "gemma") is False
        assert page._is_ready("http://localhost:1234/v1", "gemma") is True

    def test_validate_writes_connection_fields(self):
        import tempfile, json
        from pathlib import Path
        page = OpenAICompatiblePage.__new__(OpenAICompatiblePage)
        page._use_ollama_embed = SimpleNamespace(isVisible=lambda: False, isChecked=lambda: False)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"llm_provider": "openai_compatible"}, f)
            cfg_path = Path(f.name)
        try:
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page._read_inputs = MagicMock(return_value=(
                    "http://localhost:1234/v1", "sk-secret", "lmstudio/gemma", "text-embed-3", "",
                ))
                assert page.validatePage() is True
            saved = json.loads(cfg_path.read_text())
            assert saved["llm_provider"] == "openai_compatible"
            assert saved["llm_base_url"] == "http://localhost:1234/v1"
            assert saved["llm_api_key"] == "sk-secret"
            assert saved["llm_chat_model"] == "lmstudio/gemma"
            assert saved["embedding_model"] == "text-embed-3"
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_validate_omits_empty_optional_fields(self):
        """API key and embedding model are optional; empty values are not
        persisted, keeping config.json minimal."""
        import tempfile, json
        from pathlib import Path
        page = OpenAICompatiblePage.__new__(OpenAICompatiblePage)
        page._use_ollama_embed = SimpleNamespace(isVisible=lambda: False, isChecked=lambda: False)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{}")
            cfg_path = Path(f.name)
        try:
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page._read_inputs = MagicMock(return_value=(
                    "http://localhost:1234/v1", "", "lmstudio/gemma", "", "",
                ))
                assert page.validatePage() is True
            saved = json.loads(cfg_path.read_text())
            assert "llm_api_key" not in saved
            assert "embedding_model" not in saved
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_nextid_skips_ollama_pages(self):
        """After configuring the remote provider, the wizard jumps straight
        to dictation — the Ollama install/server/models pages are
        irrelevant."""
        page = OpenAICompatiblePage.__new__(OpenAICompatiblePage)
        wizard = MagicMock()
        wizard.dictation_page_id = 8
        page.wizard = MagicMock(return_value=wizard)
        with patch("desktop_app.setup_wizard.SetupWizard", MagicMock):
            assert page.nextId() == 8

    def test_initialize_page_prefills_from_existing_config(self, qapp):
        """Re-running the wizard restores the user's saved connection
        details into the form fields so they are not re-typed."""
        import tempfile, json
        from pathlib import Path
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({
                "llm_provider": "openai_compatible",
                "llm_base_url": "http://lmstudio:1234/v1",
                "llm_api_key": "sk-saved",
                "llm_chat_model": "lmstudio/gemma",
                "embedding_model": "text-embed-3",
            }, f)
            cfg_path = Path(f.name)
        try:
            page = OpenAICompatiblePage()
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page.initializePage()
            assert page._base_url_input.text() == "http://lmstudio:1234/v1"
            assert page._api_key_input.text() == "sk-saved"
            assert page._chat_model_combo.currentText() == "lmstudio/gemma"
            assert page._embed_model_combo.currentText() == "text-embed-3"
            # The API key field stays masked even when pre-filled.
            from PyQt6.QtWidgets import QLineEdit
            assert page._api_key_input.echoMode() == QLineEdit.EchoMode.Password
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_model_fields_are_editable_dropdowns(self, qapp):
        """Chat + embedding models are editable combo boxes: a guided list to
        pick from, but power users can still type a model id."""
        from PyQt6.QtWidgets import QComboBox
        page = OpenAICompatiblePage()
        assert isinstance(page._chat_model_combo, QComboBox)
        assert isinstance(page._embed_model_combo, QComboBox)
        assert page._chat_model_combo.isEditable()
        assert page._embed_model_combo.isEditable()

    def test_populate_models_fills_dropdowns_preserving_current(self, qapp):
        """Fetched models populate the dropdowns; a value the user already
        typed is preserved as the current selection. Embedding combo gets a
        blank '(none)' entry."""
        page = OpenAICompatiblePage()
        page._chat_model_combo.setCurrentText("my-typed-model")
        page._populate_models(["a-model", "b-model"])
        chat_items = [page._chat_model_combo.itemText(i)
                      for i in range(page._chat_model_combo.count())]
        embed_items = [page._embed_model_combo.itemText(i)
                       for i in range(page._embed_model_combo.count())]
        assert chat_items == ["a-model", "b-model"]
        assert embed_items[0] == "" and "a-model" in embed_items
        assert page._chat_model_combo.currentText() == "my-typed-model"

    def test_on_models_fetched_status_messages(self, qapp):
        """The status line reflects success vs failure honestly."""
        page = OpenAICompatiblePage()
        page._on_models_fetched(True, ["m1", "m2"])
        assert "Connected" in page._connect_status.text() and "2" in page._connect_status.text()
        page._on_models_fetched(False, [])
        assert "Couldn't load models" in page._connect_status.text()

    def test_editing_base_url_refreshes_completeness(self, qapp):
        """Editing the base URL must re-evaluate the Next button: the base URL
        is half of isComplete, so a change to it (not just the chat model) has
        to fire completeChanged, otherwise Next can stick in a stale state."""
        page = OpenAICompatiblePage()
        page._chat_model_combo.setCurrentText("some-model")
        page._base_url_input.setText("")  # incomplete: no base URL
        assert page.isComplete() is False

        fired = []
        page.completeChanged.connect(lambda: fired.append(True))
        page._base_url_input.setText("http://localhost:1234/v1")

        assert fired, "editing the base URL should emit completeChanged"
        assert page.isComplete() is True

    def test_classify_models_splits_embed_from_chat(self):
        chat, embed = OpenAICompatiblePage._classify_models(
            ["qwen2.5-7b-instruct", "nomic-embed-text", "text-embedding-3-small", "gemma-2b"])
        assert chat == ["qwen2.5-7b-instruct", "gemma-2b"]
        assert embed == ["nomic-embed-text", "text-embedding-3-small"]

    def test_populate_models_applies_sensible_defaults(self, qapp):
        """With nothing chosen yet, the first chat model and the first embed
        model are preselected so the common case is just Connect then Next."""
        page = OpenAICompatiblePage()
        page._populate_models(["llama-3-8b", "nomic-embed-text", "phi-3"])
        assert page._chat_model_combo.currentText() == "llama-3-8b"
        assert page._embed_model_combo.currentText() == "nomic-embed-text"

    def test_populate_models_preserves_user_choice_over_default(self, qapp):
        page = OpenAICompatiblePage()
        page._chat_model_combo.setCurrentText("my-model")
        page._populate_models(["llama-3-8b", "phi-3"])
        assert page._chat_model_combo.currentText() == "my-model"

    def test_preset_prefills_base_url(self, qapp):
        """Choosing an app preset fills in its default base URL."""
        page = OpenAICompatiblePage()
        # index 1 is the first known server (LM Studio)
        label, url = OpenAICompatiblePage._KNOWN_SERVERS[0]
        page._preset_combo.setCurrentIndex(1)
        assert page._base_url_input.text() == url

    def test_capability_summary_reports_each_feature(self):
        ok = SimpleNamespace(reachable=True, chat=True, tools=True, embeddings=True)
        summary = OpenAICompatiblePage._capability_summary(ok)
        assert "✅ Chat" in summary and "✅ Tool calling" in summary and "✅ Embeddings" in summary

        no_embed = SimpleNamespace(reachable=True, chat=True, tools=True, embeddings=False)
        assert "No embeddings" in OpenAICompatiblePage._capability_summary(no_embed)

        unreachable = SimpleNamespace(reachable=False, chat=False, tools=False, embeddings=False)
        assert "Couldn't" in OpenAICompatiblePage._capability_summary(unreachable)

    def test_on_capabilities_offers_ollama_embeddings_when_server_cannot_embed(self, qapp):
        # isHidden() reflects the requested visibility flag without the page
        # being shown on screen (isVisible() needs a shown ancestor).
        page = OpenAICompatiblePage()
        page._on_capabilities(
            SimpleNamespace(reachable=True, chat=True, tools=True, embeddings=False))
        assert page._use_ollama_embed.isHidden() is False

    def test_on_capabilities_hides_offer_when_embeddings_work(self, qapp):
        page = OpenAICompatiblePage()
        page._use_ollama_embed.setVisible(True)
        page._on_capabilities(
            SimpleNamespace(reachable=True, chat=True, tools=True, embeddings=True))
        assert page._use_ollama_embed.isHidden() is True

    def test_validate_writes_ollama_embedding_split(self):
        """When the user opts to embed via Ollama, the config routes embeddings
        to Ollama and drops the remote embedding model."""
        import tempfile, json
        from pathlib import Path
        page = OpenAICompatiblePage.__new__(OpenAICompatiblePage)
        page._use_ollama_embed = SimpleNamespace(isVisible=lambda: True, isChecked=lambda: True)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{}")
            cfg_path = Path(f.name)
        try:
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page._read_inputs = MagicMock(return_value=(
                    "http://localhost:9876/v1", "", "qwen-27b", "some-embed", "",
                ))
                assert page.validatePage() is True
            saved = json.loads(cfg_path.read_text())
            assert saved["embedding_provider"] == "ollama"
            assert "embedding_model" not in saved
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_connect_with_empty_base_url_warns_without_starting_worker(self, qapp):
        page = OpenAICompatiblePage()
        page._base_url_input.setText("")
        page._on_connect()
        assert "base URL" in page._connect_status.text()
        assert page._fetch_worker is None

    def test_populate_models_all_embeddings_does_not_default_chat_to_embed(self, qapp):
        """A server that only lists embedding models must not auto-select an
        embedding model as the chat model."""
        page = OpenAICompatiblePage()
        page._populate_models(["nomic-embed-text", "text-embedding-3-small"])
        assert page._chat_model_combo.currentText() == ""

    def test_initialize_page_starts_discovery_only_without_saved_url(self, qapp):
        import tempfile, json
        from pathlib import Path
        page = OpenAICompatiblePage()

        # Empty config (no saved URL) -> discovery runs.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{}")
            empty_cfg = Path(f.name)
        # Saved custom URL -> discovery is skipped, saved value kept.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"llm_base_url": "http://saved:9/v1"}, f)
            saved_cfg = Path(f.name)
        try:
            page._start_discovery = MagicMock()
            with patch("jarvis.config.get_config_path", return_value=empty_cfg):
                page.initializePage()
            assert page._start_discovery.call_count == 1

            page._start_discovery.reset_mock()
            with patch("jarvis.config.get_config_path", return_value=saved_cfg):
                page.initializePage()
            assert page._start_discovery.call_count == 0
            assert page._base_url_input.text() == "http://saved:9/v1"
        finally:
            empty_cfg.unlink(missing_ok=True)
            saved_cfg.unlink(missing_ok=True)

    def test_on_discovered_prefills_default_but_not_a_custom_url(self, qapp):
        page = OpenAICompatiblePage()
        # Still on the default URL -> discovery prefills the found server.
        page._base_url_input.setText(OpenAICompatiblePage._DEFAULT_BASE_URL)
        page._on_discovered([("Jan", "http://localhost:1337/v1")])
        assert page._base_url_input.text() == "http://localhost:1337/v1"
        assert "Found" in page._connect_status.text()

        # User typed a custom URL -> discovery must not clobber it.
        page._base_url_input.setText("http://mine:5/v1")
        page._on_discovered([("Jan", "http://localhost:1337/v1")])
        assert page._base_url_input.text() == "http://mine:5/v1"


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestOllamaStatusDataclass:
    """Tests for OllamaStatus dataclass behavior."""

    def test_is_fully_setup_property(self):
        """is_fully_setup returns True only when all conditions are met."""
        # All good
        status = OllamaStatus(
            is_cli_installed=True,
            is_server_running=True,
            missing_models=[],
        )
        assert status.is_fully_setup is True

        # Missing CLI
        status = OllamaStatus(
            is_cli_installed=False,
            is_server_running=True,
            missing_models=[],
        )
        assert status.is_fully_setup is False

        # Server not running
        status = OllamaStatus(
            is_cli_installed=True,
            is_server_running=False,
            missing_models=[],
        )
        assert status.is_fully_setup is False

        # Missing models
        status = OllamaStatus(
            is_cli_installed=True,
            is_server_running=True,
            missing_models=["some-model"],
        )
        assert status.is_fully_setup is False

    def test_default_values(self):
        """Dataclass initializes with correct defaults."""
        status = OllamaStatus()

        assert status.is_cli_installed is False
        assert status.cli_path is None
        assert status.is_server_running is False
        assert status.server_version is None
        assert status.installed_models == []
        assert status.missing_models == []


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestLocationDetectionForWizard:
    """Tests for location detection utilities used in setup wizard."""

    def test_private_ip_detection(self):
        """Private IPs are correctly identified."""
        # RFC 1918 private ranges
        assert _is_private_ip("10.0.0.1") is True
        assert _is_private_ip("10.255.255.255") is True
        assert _is_private_ip("172.16.0.1") is True
        assert _is_private_ip("172.31.255.255") is True
        assert _is_private_ip("192.168.0.1") is True
        assert _is_private_ip("192.168.255.255") is True

        # Loopback
        assert _is_private_ip("127.0.0.1") is True

        # Public IPs (8.8.8.8 is Google DNS, 1.1.1.1 is Cloudflare)
        assert _is_private_ip("8.8.8.8") is False
        assert _is_private_ip("1.1.1.1") is False

    def test_location_context_returns_unknown_when_unavailable(self):
        """Location context returns 'Unknown' when detection fails."""
        # Disable auto-detect to avoid network calls, no config IP
        with patch("jarvis.utils.location._get_external_ip_automatically", return_value=None):
            with patch("jarvis.utils.location._get_local_network_ip", return_value="192.168.1.1"):
                context = get_location_context(config_ip=None, auto_detect=True)
                # Should return Unknown since 192.168.x.x can't be geolocated
                assert "Unknown" in context or "error" in context.lower()

    @pytest.mark.parametrize("library_available,database_exists,expected", [
        (False, True, False),
        (True, False, False),
        (True, True, True),
    ])
    def test_location_availability_check(
            self, monkeypatch, tmp_path, library_available, database_exists, expected):
        """Location needs both the optional library and a local database."""
        from jarvis.utils import location

        database = tmp_path / "owned-geoip.mmdb"
        if database_exists:
            database.touch()
        monkeypatch.setattr(location, "GEOIP2_AVAILABLE", library_available)
        monkeypatch.setattr(location, "_get_database_path", lambda: database)
        assert is_location_available() is expected

    def test_location_context_with_config_ip(self):
        """When config IP is provided and valid, uses it for location."""
        mock_location = {
            "city": "San Francisco",
            "region": "California",
            "country": "United States",
            "timezone": "America/Los_Angeles",
        }

        with patch("jarvis.utils.location.get_location_info", return_value=mock_location):
            context = get_location_context(config_ip="203.0.113.45")

            assert "San Francisco" in context
            assert "California" in context
            assert "United States" in context


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestModelOptions:
    """Tests for model selection options in setup wizard."""

    def test_model_options_available(self):
        """Model options include both recommended and lightweight options."""
        from desktop_app.setup_wizard import ModelsPage

        assert "qwen3.8:27b" in ModelsPage.MODEL_OPTIONS
        assert DEFAULT_CHAT_MODEL in ModelsPage.MODEL_OPTIONS

    def test_model_options_have_required_fields(self):
        """Each model option has required info fields."""
        from desktop_app.setup_wizard import ModelsPage

        for model_id, info in ModelsPage.MODEL_OPTIONS.items():
            assert "name" in info, f"Model {model_id} missing 'name'"
            assert "description" in info, f"Model {model_id} missing 'description'"
            assert "size" in info, f"Model {model_id} missing 'size'"
            assert "vram" in info, f"Model {model_id} missing 'vram'"

    def test_model_options_uses_centralized_config(self):
        """ModelsPage.MODEL_OPTIONS should reference the centralized config."""
        from desktop_app.setup_wizard import ModelsPage
        from jarvis.config import SUPPORTED_CHAT_MODELS

        # Verify they're the same object (not just equal values)
        assert ModelsPage.MODEL_OPTIONS is SUPPORTED_CHAT_MODELS


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestModelsPageUI:
    """Tests for the dropdown-based model selection UI in ModelsPage."""

    def test_uses_combobox_for_chat_model(self, qapp):
        from desktop_app.setup_wizard import ModelsPage
        from PyQt6.QtWidgets import QComboBox
        page = ModelsPage()
        assert isinstance(page._chat_combo, QComboBox)
        assert page._chat_combo.count() == len(ModelsPage.MODEL_OPTIONS)

    def test_uses_combobox_for_fast_model(self, qapp):
        from desktop_app.setup_wizard import ModelsPage
        from PyQt6.QtWidgets import QComboBox
        page = ModelsPage()
        assert isinstance(page._fast_combo, QComboBox)
        assert page._fast_combo.count() == len(ModelsPage._FAST_MODEL_IDS)

    def test_defaults_to_unlinked(self, qapp):
        from desktop_app.setup_wizard import ModelsPage
        page = ModelsPage()
        assert page._linked is False
        assert page._link_cb.isChecked() is False

    def test_default_fast_model_is_gemma4_e2b(self, qapp):
        from desktop_app.setup_wizard import ModelsPage
        with patch("desktop_app.setup_wizard.detect_total_vram_mb", return_value=None):
            page = ModelsPage()
        assert page._fast_model == "gemma4:e2b"
        assert page._fast_combo.currentData() == "gemma4:e2b"

    def test_default_chat_model_is_default_config_model(self, qapp):
        from desktop_app.setup_wizard import ModelsPage
        from jarvis.config import DEFAULT_CHAT_MODEL
        # Unknown VRAM keeps the default recommendation regardless of the
        # machine running the tests.
        with patch("desktop_app.setup_wizard.detect_total_vram_mb", return_value=None):
            page = ModelsPage()
        assert page._chat_model == DEFAULT_CHAT_MODEL
        assert page._chat_combo.currentData() == DEFAULT_CHAT_MODEL

    def test_initialize_page_stays_unlinked(self, qapp):
        from desktop_app.setup_wizard import ModelsPage
        page = ModelsPage()
        page.initializePage()
        assert page._linked is False
        assert page._link_cb.isChecked() is False

    def test_linked_mode_syncs_both_combos(self, qapp):
        from desktop_app.setup_wizard import ModelsPage
        page = ModelsPage()
        page._link_cb.setChecked(True)
        assert page._linked is True
        idx = page._chat_combo.findData("qwen3.5:0.8b")
        assert idx >= 0
        page._chat_combo.setCurrentIndex(idx)
        assert page._fast_model == "qwen3.5:0.8b"
        assert page._fast_combo.currentData() == "qwen3.5:0.8b"

    def test_unlinked_mode_allows_independent_selection(self, qapp):
        from desktop_app.setup_wizard import ModelsPage
        with patch("desktop_app.setup_wizard.detect_total_vram_mb", return_value=None):
            page = ModelsPage()
        assert page._linked is False
        idx = page._fast_combo.findData("qwen3.5:0.8b")
        assert idx >= 0
        page._fast_combo.setCurrentIndex(idx)
        assert page._fast_model == "qwen3.5:0.8b"
        assert page._chat_model != "qwen3.5:0.8b"

    def test_auto_downgrades_fast_model_when_smaller_chat_selected(self, qapp):
        from desktop_app.setup_wizard import ModelsPage
        page = ModelsPage()
        idx = page._chat_combo.findData("qwen3.5:0.8b")
        assert idx >= 0
        page._chat_combo.setCurrentIndex(idx)
        assert page._fast_model == "qwen3.5:0.8b"

    def test_fast_combo_uses_data_keys_for_fast_suitable_models(self, qapp):
        from desktop_app.setup_wizard import ModelsPage
        page = ModelsPage()
        datas = [page._fast_combo.itemData(i) for i in range(page._fast_combo.count())]
        for d in datas:
            assert d in ModelsPage._FAST_MODEL_IDS


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestOpenAICompatiblePageDefaults:
    """Tests for default link state and fast model in OpenAI compatible page."""

    def test_defaults_to_unlinked(self, qapp):
        from desktop_app.setup_wizard import OpenAICompatiblePage
        page = OpenAICompatiblePage()
        assert page._openai_linked is False
        assert page._openai_link_cb.isChecked() is False

    def test_fast_model_selector_visible_by_default(self, qapp):
        from desktop_app.setup_wizard import OpenAICompatiblePage
        page = OpenAICompatiblePage()
        assert page._openai_linked is False
        assert page._fast_label.isHidden() is False
        assert page._fast_model_combo.isHidden() is False

    def test_fast_model_defaults_to_gemma4_e2b_when_in_model_list(self, qapp):
        from desktop_app.setup_wizard import OpenAICompatiblePage
        page = OpenAICompatiblePage()
        page._populate_models(["gemma4:e2b", "llama-3-8b", "nomic-embed-text"])
        assert page._fast_model_combo.currentText() == "gemma4:e2b"

    def test_fast_model_stays_empty_when_gemma4_not_available(self, qapp):
        from desktop_app.setup_wizard import OpenAICompatiblePage
        page = OpenAICompatiblePage()
        page._populate_models(["llama-3-8b", "phi-3", "nomic-embed-text"])
        assert page._fast_model_combo.currentText() == ""

    def test_link_toggle_shows_hides_fast_selector(self, qapp):
        from desktop_app.setup_wizard import OpenAICompatiblePage
        page = OpenAICompatiblePage()
        assert page._fast_label.isHidden() is False
        page._openai_link_cb.setChecked(True)
        assert page._fast_label.isHidden() is True
        assert page._fast_model_combo.isHidden() is True


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestWizardMemoryBudget:
    """Model-memory guidance stays useful on both provider paths."""

    def test_ollama_still_shows_its_memory_budget(self, qapp):
        from desktop_app.setup_wizard import ModelsPage

        with patch("desktop_app.setup_wizard.detect_total_vram_mb", return_value=None):
            page = ModelsPage()
        assert "Total VRAM Required" in page._vram_label.text()
        assert "Whisper" in page._vram_detail.text() or "whisper" in page._vram_detail.text()

    def test_openai_known_models_prefill_editable_estimates(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox, QLabel
        from jarvis.config import SUPPORTED_CHAT_MODELS
        from jarvis.utils.vram import required_vram_mb

        known_model = next(iter(SUPPORTED_CHAT_MODELS))
        page = OpenAICompatiblePage()
        page._chat_model_combo.setCurrentText(known_model)
        page._embed_model_combo.setCurrentText("nomic-embed-text")

        chat = page.findChild(QDoubleSpinBox, "memory_chat")
        embed = page.findChild(QDoubleSpinBox, "memory_embed")
        summary = page.findChild(QLabel, "memory_summary")
        assert chat.value() == required_vram_mb(known_model) / 1024
        assert embed.value() == 1
        assert "estimate" in summary.text().lower()

        before = summary.text()
        chat.setValue(chat.value() + 2)
        assert summary.text() != before
        assert f"{chat.value() + embed.value():.1f} GB" in summary.text()

    def test_openai_unknown_model_needs_an_estimate_before_a_total(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox, QLabel

        page = OpenAICompatiblePage()
        page._chat_model_combo.setCurrentText("custom-model")
        chat = page.findChild(QDoubleSpinBox, "memory_chat")
        summary = page.findChild(QLabel, "memory_summary")
        assert chat.value() == 0
        assert "add" in summary.text().lower()

        chat.setValue(6.5)
        assert "6.5 GB" in summary.text()

    def test_openai_linked_model_is_not_counted_twice(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox, QLabel

        page = OpenAICompatiblePage()
        page._chat_model_combo.setCurrentText("custom-model")
        page.findChild(QDoubleSpinBox, "memory_chat").setValue(4)
        page._fast_model_combo.setCurrentText("custom-model")
        page.findChild(QDoubleSpinBox, "memory_fast").setValue(4)
        summary = page.findChild(QLabel, "memory_summary")
        assert "4.0 GB" in summary.text()
        assert "8.0 GB" not in summary.text()

    def test_remote_server_budget_does_not_compare_with_local_gpu(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox, QLabel

        with patch("desktop_app.setup_wizard.detect_total_vram_mb", return_value=1024):
            page = OpenAICompatiblePage()
        page._base_url_input.setText("http://model-host:8000/v1")
        page._chat_model_combo.setCurrentText("custom-model")
        page.findChild(QDoubleSpinBox, "memory_chat").setValue(8)
        summary = page.findChild(QLabel, "memory_summary").text().lower()
        assert "server" in summary
        assert "locally" in summary
        assert "over" not in summary

    def test_local_server_warns_when_shared_gpu_budget_is_exceeded(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox, QLabel

        with patch("desktop_app.setup_wizard.detect_total_vram_mb", return_value=1024):
            page = OpenAICompatiblePage()
        page._base_url_input.setText("http://127.0.0.1:8000/v1")
        page._chat_model_combo.setCurrentText("custom-model")
        page.findChild(QDoubleSpinBox, "memory_chat").setValue(8)
        summary = page.findChild(QLabel, "memory_summary").text().lower()
        assert "share a gpu" in summary
        assert "over" in summary

    def test_fetched_models_refresh_known_estimates(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox
        from jarvis.config import SUPPORTED_CHAT_MODELS
        from jarvis.utils.vram import required_vram_mb

        model_id = next(iter(SUPPORTED_CHAT_MODELS))
        page = OpenAICompatiblePage()
        page._populate_models([model_id])
        assert page.findChild(QDoubleSpinBox, "memory_chat").value() == (
            required_vram_mb(model_id) / 1024
        )

    def test_remote_ollama_embedding_uses_local_budget(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox, QLabel

        settings = SimpleNamespace(
            whisper_model="small",
            ollama_embed_model="nomic-embed-text",
            ollama_base_url="http://localhost:11434",
        )
        with patch("desktop_app.setup_wizard.load_settings", return_value=settings):
            page = OpenAICompatiblePage()
        page._base_url_input.setText("http://model-host:8000/v1")
        page._chat_model_combo.setCurrentText("custom-model")
        page.findChild(QDoubleSpinBox, "memory_chat").setValue(4)
        page._embed_model_combo.setCurrentText("custom-embed")
        page.findChild(QDoubleSpinBox, "memory_embed").setValue(3)
        page._use_ollama_embed.setChecked(True)
        assert page.findChild(QDoubleSpinBox, "memory_embed").value() == 1
        summary = page.findChild(QLabel, "memory_summary").text()
        assert "Server model estimate: 4.0 GB" in summary
        assert "locally" in summary

    def test_ollama_fallback_uses_configured_model_and_endpoint(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox, QLabel

        settings = SimpleNamespace(
            whisper_model="small",
            ollama_embed_model="custom-embed",
            ollama_base_url="http://embed-host:11434",
        )
        with patch("desktop_app.setup_wizard.load_settings", return_value=settings):
            page = OpenAICompatiblePage()
        page._base_url_input.setText("http://model-host:8000/v1")
        page._chat_model_combo.setCurrentText("custom-chat")
        page.findChild(QDoubleSpinBox, "memory_chat").setValue(4)
        page._use_ollama_embed.setChecked(True)

        embed = page.findChild(QDoubleSpinBox, "memory_embed")
        summary = page.findChild(QLabel, "memory_summary")
        assert embed.value() == 0
        assert "embeddings" in summary.text().lower()
        embed.setValue(3)
        assert "Server model estimate: 4.0 GB" in summary.text()
        assert "Ollama embeddings: 3.0 GB" in summary.text()
        assert "Whisper ~2.0 GB locally" in summary.text()

    def test_remote_ollama_embedding_is_not_charged_to_local_gpu(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox, QLabel

        settings = SimpleNamespace(
            whisper_model="small",
            ollama_embed_model="custom-embed",
            ollama_base_url="http://embed-host:11434",
        )
        with patch("desktop_app.setup_wizard.load_settings", return_value=settings):
            with patch("desktop_app.setup_wizard.detect_total_vram_mb", return_value=8192):
                page = OpenAICompatiblePage()
        page._base_url_input.setText("http://localhost:8000/v1")
        page._chat_model_combo.setCurrentText("custom-chat")
        page.findChild(QDoubleSpinBox, "memory_chat").setValue(4)
        page._use_ollama_embed.setChecked(True)
        page.findChild(QDoubleSpinBox, "memory_embed").setValue(3)

        summary = page.findChild(QLabel, "memory_summary").text()
        assert "Combined ~6.0 GB" in summary
        assert "Ollama embeddings: 3.0 GB on its server" in summary
        assert "over" not in summary

    def test_local_ollama_embedding_appears_in_combined_breakdown(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox, QLabel

        settings = SimpleNamespace(
            whisper_model="small",
            ollama_embed_model="nomic-embed-text",
            ollama_base_url="http://localhost:11434",
        )
        with patch("desktop_app.setup_wizard.load_settings", return_value=settings):
            page = OpenAICompatiblePage()
        page._base_url_input.setText("http://localhost:8000/v1")
        page._chat_model_combo.setCurrentText("custom-chat")
        page.findChild(QDoubleSpinBox, "memory_chat").setValue(4)
        page._use_ollama_embed.setChecked(True)
        summary = page.findChild(QLabel, "memory_summary").text()
        assert "Ollama embeddings: 1.0 GB locally" in summary
        assert "Combined ~7.0 GB" in summary

    def test_manual_estimate_survives_model_comparison(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox

        page = OpenAICompatiblePage()
        chat = page.findChild(QDoubleSpinBox, "memory_chat")
        page._chat_model_combo.setCurrentText("candidate-one")
        chat.setValue(6.5)
        page._chat_model_combo.setCurrentText("candidate-two")
        assert chat.value() == 0
        page._chat_model_combo.setCurrentText("candidate-one")
        assert chat.value() == 6.5

    def test_whisper_budget_refreshes_after_returning_from_voice_step(self, qapp):
        from PyQt6.QtWidgets import QDoubleSpinBox, QLabel

        with patch("desktop_app.setup_wizard.load_settings",
                   return_value=SimpleNamespace(whisper_model="small")):
            page = OpenAICompatiblePage()
        page._base_url_input.setText("http://localhost:8000/v1")
        page._chat_model_combo.setCurrentText("custom-model")
        page.findChild(QDoubleSpinBox, "memory_chat").setValue(4)
        summary = page.findChild(QLabel, "memory_summary")
        assert "Whisper ~2.0 GB" in summary.text()

        saved = {
            "llm_base_url": "http://localhost:8000/v1",
            "llm_chat_model": "custom-model",
        }
        with patch("desktop_app.setup_wizard.load_settings",
                   return_value=SimpleNamespace(whisper_model="medium")):
            with patch("jarvis.config._load_json", return_value=saved):
                page.initializePage()
        assert "Whisper ~5.0 GB" in summary.text()


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestDefaultModelDetection:
    """Regression tests: the default small model must be detected as missing when not
    installed, triggering the setup wizard install prompt.

    Uses DEFAULT_CHAT_MODEL from config so these tests stay valid when the default
    model changes — no hardcoded model names here.
    """

    EMBED_MODEL = "nomic-embed-text"

    def test_small_model_missing_detected_in_status(self):
        """When the default chat model is not installed, check_ollama_status reports it as missing."""
        required = [DEFAULT_CHAT_MODEL, self.EMBED_MODEL]
        with patch("desktop_app.setup_wizard.check_ollama_cli", return_value=(True, "/usr/bin/ollama")):
            with patch("desktop_app.setup_wizard.check_ollama_server", return_value=(True, "0.3.0")):
                with patch("desktop_app.setup_wizard.get_required_models", return_value=required):
                    with patch("desktop_app.setup_wizard.check_installed_models", return_value=[self.EMBED_MODEL]):
                        status = check_ollama_status()

                        assert DEFAULT_CHAT_MODEL in status.missing_models
                        assert status.is_fully_setup is False

    def test_small_model_installed_not_in_missing(self):
        """When the default chat model is installed, check_ollama_status does not list it as missing."""
        required = [DEFAULT_CHAT_MODEL, self.EMBED_MODEL]
        with patch("desktop_app.setup_wizard.check_ollama_cli", return_value=(True, "/usr/bin/ollama")):
            with patch("desktop_app.setup_wizard.check_ollama_server", return_value=(True, "0.3.0")):
                with patch("desktop_app.setup_wizard.get_required_models", return_value=required):
                    with patch("desktop_app.setup_wizard.check_installed_models", return_value=required):
                        status = check_ollama_status()

                        assert status.missing_models == []
                        assert status.is_fully_setup is True

    def test_wizard_shown_when_small_model_missing(self):
        """should_show_setup_wizard returns True when the default chat model is not installed."""
        mock_status = OllamaStatus(
            is_cli_installed=True,
            cli_path="/usr/bin/ollama",
            is_server_running=True,
            server_version="0.3.0",
            installed_models=[self.EMBED_MODEL],
            missing_models=[DEFAULT_CHAT_MODEL],
        )

        with patch("desktop_app.setup_wizard.check_ollama_status", return_value=mock_status):
            assert should_show_setup_wizard() is True

    def test_wizard_not_shown_when_small_model_installed(self):
        """should_show_setup_wizard returns False when the default chat model is present."""
        mock_status = OllamaStatus(
            is_cli_installed=True,
            cli_path="/usr/bin/ollama",
            is_server_running=True,
            server_version="0.3.0",
            installed_models=[DEFAULT_CHAT_MODEL, self.EMBED_MODEL],
            missing_models=[],
        )

        with patch("desktop_app.setup_wizard.check_ollama_status", return_value=mock_status):
            assert should_show_setup_wizard() is False

    def test_latest_tag_stripped_before_comparison(self):
        """Ollama appends ':latest' to model names; the status check must strip it so
        '<model>:latest' is not incorrectly treated as missing when '<model>' is required."""
        required = [DEFAULT_CHAT_MODEL, self.EMBED_MODEL]
        with patch("desktop_app.setup_wizard.check_ollama_cli", return_value=(True, "/usr/bin/ollama")):
            with patch("desktop_app.setup_wizard.check_ollama_server", return_value=(True, "0.3.0")):
                with patch("desktop_app.setup_wizard.get_required_models", return_value=required):
                    # Simulate Ollama reporting "<model>:latest" in its model list
                    mock_result = MagicMock()
                    mock_result.returncode = 0
                    mock_result.stdout = (
                        "NAME                       ID              SIZE      MODIFIED\n"
                        f"{DEFAULT_CHAT_MODEL}:latest    abc123          2.0 GB    1 day ago\n"
                        f"{self.EMBED_MODEL}:latest    def456          274 MB    1 week ago\n"
                    )
                    with patch("subprocess.run", return_value=mock_result):
                        status = check_ollama_status()

                        assert DEFAULT_CHAT_MODEL not in status.missing_models
                        assert status.is_fully_setup is True


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestWhisperModelOptions:
    """Tests for whisper model selection options in setup wizard."""

    def test_whisper_multilingual_model_options_available(self):
        """Multilingual whisper model options include recommended and lightweight options."""
        model_ids = [m[0] for m in wizard_model_options()]
        assert "small" in model_ids
        assert "tiny" in model_ids
        assert "large-v3-turbo" in model_ids

    def test_whisper_english_model_options_available(self):
        """English-only whisper model options include recommended and lightweight options."""
        model_ids = [m[0] for m in wizard_model_options(True)]
        assert "small.en" in model_ids
        assert "tiny.en" in model_ids
        assert "medium.en" in model_ids
        # Note: large models don't have .en variants
        assert not any("large" in m for m in model_ids)

    def test_whisper_multilingual_model_options_have_required_fields(self):
        """Each multilingual whisper model option has required info fields."""
        for model_tuple in wizard_model_options():
            assert len(model_tuple) == 5, f"Whisper model tuple should have 5 elements: {model_tuple}"
            model_id, name, file_size, ram, desc = model_tuple
            assert model_id, "Model ID should not be empty"
            assert name, "Model name should not be empty"
            assert file_size, "Model file size should not be empty"
            assert ram, "Model RAM requirement should not be empty"
            assert desc, "Model description should not be empty"
            # Multilingual models should NOT have .en suffix
            assert not model_id.endswith(".en"), f"Multilingual model should not end with .en: {model_id}"

    def test_turbo_hidden_when_faster_whisper_unsupported(self):
        """large-v3-turbo is filtered from options when faster-whisper is too old."""
        from desktop_app.setup_wizard import WhisperSetupPage

        page = MagicMock(spec=WhisperSetupPage)
        page._is_english_only = False
        page._is_apple_silicon = False

        with patch("jarvis.listening.whisper_capabilities.is_faster_whisper_turbo_supported", return_value=False):
            options = WhisperSetupPage._get_current_model_options(page)
        model_ids = [m[0] for m in options]
        assert "large-v3-turbo" not in model_ids
        assert "small" in model_ids

    def test_turbo_shown_when_faster_whisper_supported(self):
        """large-v3-turbo is available when faster-whisper supports it."""
        from desktop_app.setup_wizard import WhisperSetupPage

        page = MagicMock(spec=WhisperSetupPage)
        page._is_english_only = False
        page._is_apple_silicon = False

        with patch("jarvis.listening.whisper_capabilities.is_faster_whisper_turbo_supported", return_value=True):
            options = WhisperSetupPage._get_current_model_options(page)
        model_ids = [m[0] for m in options]
        assert "large-v3-turbo" in model_ids

    def test_turbo_hidden_on_apple_without_usable_mlx(self):
        """Turbo is hidden when Apple Silicon falls back to old faster-whisper."""
        from desktop_app.setup_wizard import WhisperSetupPage

        page = MagicMock(spec=WhisperSetupPage)
        page._is_english_only = False
        page._is_apple_silicon = True

        with patch("jarvis.listening.whisper_capabilities.is_faster_whisper_turbo_supported", return_value=False), \
             patch("desktop_app.setup_wizard.check_mlx_whisper_installed", return_value=False), \
             patch("desktop_app.setup_wizard.load_settings", return_value=SimpleNamespace(whisper_backend="auto")):
            options = WhisperSetupPage._get_current_model_options(page)
        model_ids = [m[0] for m in options]
        assert "large-v3-turbo" not in model_ids

    def test_turbo_shown_on_apple_with_usable_mlx(self):
        """Apple Silicon auto mode exposes turbo when MLX imports successfully."""
        from desktop_app.setup_wizard import WhisperSetupPage

        page = MagicMock(spec=WhisperSetupPage)
        page._is_english_only = False
        page._is_apple_silicon = True

        with patch("jarvis.listening.whisper_capabilities.is_faster_whisper_turbo_supported", return_value=False), \
             patch("desktop_app.setup_wizard.check_mlx_whisper_installed", return_value=True), \
             patch("desktop_app.setup_wizard.load_settings", return_value=SimpleNamespace(whisper_backend="auto")):
            options = WhisperSetupPage._get_current_model_options(page)
        model_ids = [m[0] for m in options]
        assert "large-v3-turbo" in model_ids

    def test_turbo_shown_on_apple_without_mlx_when_faster_whisper_supports_it(self):
        """Apple Silicon can still expose turbo through a newer faster-whisper."""
        from desktop_app.setup_wizard import WhisperSetupPage

        page = MagicMock(spec=WhisperSetupPage)
        page._is_english_only = False
        page._is_apple_silicon = True

        with patch("jarvis.listening.whisper_capabilities.is_faster_whisper_turbo_supported", return_value=True), \
             patch("desktop_app.setup_wizard.check_mlx_whisper_installed", return_value=False), \
             patch("desktop_app.setup_wizard.load_settings", return_value=SimpleNamespace(whisper_backend="auto")):
            options = WhisperSetupPage._get_current_model_options(page)
        model_ids = [m[0] for m in options]
        assert "large-v3-turbo" in model_ids

    def test_turbo_hidden_when_mlx_is_explicitly_disabled(self):
        """An explicit faster-whisper backend must not inherit Apple MLX support."""
        from desktop_app.setup_wizard import WhisperSetupPage

        page = MagicMock(spec=WhisperSetupPage)
        page._is_english_only = False
        page._is_apple_silicon = True

        with patch("jarvis.listening.whisper_capabilities.is_faster_whisper_turbo_supported", return_value=False), \
             patch("desktop_app.setup_wizard.check_mlx_whisper_installed", return_value=True), \
             patch("desktop_app.setup_wizard.load_settings", return_value=SimpleNamespace(whisper_backend="faster-whisper")):
            options = WhisperSetupPage._get_current_model_options(page)
        model_ids = [m[0] for m in options]
        assert "large-v3-turbo" not in model_ids

    def test_unavailable_turbo_selection_displays_medium(self, qapp):
        """An existing turbo choice displays the runtime fallback in the wizard."""
        from desktop_app.setup_wizard import WhisperSetupPage

        with patch("jarvis.listening.whisper_capabilities.is_faster_whisper_turbo_supported", return_value=False):
            page = WhisperSetupPage()
            page._is_apple_silicon = False
            page._is_english_only = False
            page._selected_whisper_model = "large-v3-turbo"

            page._rebuild_slider_ui()

        model_ids = [model[0] for model in page._get_current_model_options()]
        assert page._selected_whisper_model == "medium"
        assert page._model_slider.value() == model_ids.index("medium")

    def test_mlx_install_refreshes_model_options(self):
        """Installing MLX rebuilds the slider so its turbo option is current."""
        from desktop_app.setup_wizard import WhisperSetupPage

        page = MagicMock(spec=WhisperSetupPage)
        page.progress = MagicMock()
        page.install_mlx_btn = MagicMock()
        page._refresh_mlx_status = MagicMock()
        page._rebuild_slider_ui = MagicMock()

        WhisperSetupPage._on_mlx_installed(page, True, "installed")

        page._refresh_mlx_status.assert_called_once_with()
        page._rebuild_slider_ui.assert_called_once_with()

    def test_whisper_english_model_options_have_required_fields(self):
        """Each English-only whisper model option has required info fields."""
        for model_tuple in wizard_model_options(True):
            assert len(model_tuple) == 5, f"Whisper model tuple should have 5 elements: {model_tuple}"
            model_id, name, file_size, ram, desc = model_tuple
            assert model_id, "Model ID should not be empty"
            assert name, "Model name should not be empty"
            assert file_size, "Model file size should not be empty"
            assert ram, "Model RAM requirement should not be empty"
            assert desc, "Model description should not be empty"
            # English-only models should have .en suffix
            assert model_id.endswith(".en"), f"English model should end with .en: {model_id}"


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestWhisperSetupPageSliderRebuild:
    """Regression tests for WhisperSetupPage slider rebuild lifecycle.

    On macOS, promoting a child QLabel to a top-level widget (via
    setParent(None)) during a QWizard page transition could trigger
    a SIGABRT ('Fatal Python error: Aborted') while the next page
    was being shown.  These tests guarantee that the slider labels
    stay parented to their containers throughout rebuilds — the
    safe pattern for clearing items out of a layout.
    """

    @pytest.mark.parametrize("refresh", ["language", "initialise"])
    def test_rebuild_displays_only_current_labels_before_deferred_deletion(self, qapp, refresh):
        """Repeated refreshes must display one label set in each slider row."""
        from PyQt6.QtWidgets import QLabel
        from desktop_app.setup_wizard import WhisperSetupPage

        page = WhisperSetupPage()
        page.resize(640, 600)
        page.show()
        qapp.processEvents()

        for english_only in (False, True, False):
            if refresh == "language":
                page._on_language_changed(english_only)
            else:
                page.initializePage()
            # Layout and paint events can run before deleteLater is delivered,
            # as they do inside the wizard's nested event loop.
            qapp.processEvents()
            options = page._get_current_model_options()
            for container, expected in (
                (page._labels_container, [option[1] for option in options]),
                (page._size_container, [f"{option[2]} / {option[3]}" for option in options]),
            ):
                visible = [label for label in container.findChildren(QLabel) if label.isVisible()]
                assert [label.text() for label in visible] == expected
                for left, right in zip(visible, visible[1:]):
                    assert not left.geometry().intersects(right.geometry())

    def test_slider_labels_keep_container_parent_after_rebuild(self, qapp):
        """Newly-built slider labels must remain children of their containers.

        If any label ends up reparented to None it becomes a top-level
        widget, which on macOS triggers a native window creation that
        can abort during wizard page transitions.
        """
        from desktop_app.setup_wizard import WhisperSetupPage

        page = WhisperSetupPage()

        # Toggle language mode — this fires _rebuild_slider_ui which
        # clears the old labels and inserts a new set.
        page._on_language_changed(True)
        page._on_language_changed(False)

        labels_container = page._labels_container
        size_container = page._size_container

        for i in range(page._labels_layout.count()):
            item = page._labels_layout.itemAt(i)
            w = item.widget()
            if w is not None:
                assert w.parent() is labels_container, (
                    "Slider name labels must stay parented to their "
                    "container — a None parent promotes them to top-level "
                    "widgets, which crashes QWizard transitions on macOS."
                )

        for i in range(page._size_layout.count()):
            item = page._size_layout.itemAt(i)
            w = item.widget()
            if w is not None:
                assert w.parent() is size_container, (
                    "Slider size labels must stay parented to their "
                    "container — a None parent promotes them to top-level "
                    "widgets, which crashes QWizard transitions on macOS."
                )

    def test_initialize_page_can_be_called_multiple_times(self, qapp):
        """initializePage must be safely re-callable.

        QWizard calls initializePage each time a page is shown.  The
        first call (right after construction) has to clear the initial
        labels that __init__ built, and subsequent calls must not
        crash or leak top-level widgets.
        """
        from desktop_app.setup_wizard import WhisperSetupPage

        page = WhisperSetupPage()

        # Re-initialise a few times — this mirrors back/forward
        # navigation between wizard pages.
        for _ in range(3):
            page.initializePage()

        # All remaining labels in the layouts are still properly
        # parented (not promoted to top-level).
        for layout, container in [
            (page._labels_layout, page._labels_container),
            (page._size_layout, page._size_container),
        ]:
            for i in range(layout.count()):
                item = layout.itemAt(i)
                w = item.widget()
                if w is not None:
                    assert w.parent() is container


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestMCPPage:
    """Tests for the MCP servers wizard page."""

    def test_mcp_page_is_always_complete(self):
        """MCP page should always be completeable (nothing is required)."""
        # MCPPage.isComplete is hardcoded to True — the page is always optional
        page = MCPPage.__new__(MCPPage)
        assert page.isComplete() is True

    @pytest.mark.parametrize("config", [{}, OSError("Unavailable")])
    def test_empty_or_unavailable_settings_select_no_servers(self, qapp, config):
        with patch("jarvis.config._load_json", return_value=config) as read:
            if isinstance(config, OSError):
                read.side_effect = config
            with patch.object(MCPPage, "_is_node_available", return_value=True):
                page = MCPPage()
        assert all(not cb.isChecked() for cb in page._checkboxes.values())

    def test_wizard_entries_available(self):
        """Wizard-featured catalogue entries are available for the MCP page."""
        entries = get_wizard_entries()
        assert len(entries) >= 1
        # All entries should have display names and descriptions
        for e in entries:
            assert e.display_name
            assert e.description

    def test_validate_page_saves_selected_mcps(self, qapp, tmp_path, monkeypatch):
        path = tmp_path / "config.json"
        monkeypatch.setenv("JARVIS_CONFIG_PATH", str(path))
        with patch.object(MCPPage, "_is_node_available", return_value=True):
            page = MCPPage()
        entry = get_wizard_entries()[0]
        page._checkboxes[entry.name].click()
        assert page.validatePage()
        assert json.loads(path.read_text())["mcps"] == {entry.name: entry.to_config()}

    def test_is_node_available_returns_true_when_npx_found(self):
        """_is_node_available returns True when _resolve_command succeeds."""
        with patch("jarvis.tools.external.mcp_client._resolve_command", return_value="/usr/bin/npx"):
            assert MCPPage._is_node_available() is True

    def test_is_node_available_returns_false_when_npx_missing(self):
        """_is_node_available returns False when _resolve_command raises."""
        with patch("jarvis.tools.external.mcp_client._resolve_command", side_effect=FileNotFoundError("not found")):
            assert MCPPage._is_node_available() is False

    def test_validate_page_preserves_existing_non_wizard_mcps(self, qapp, tmp_path, monkeypatch):
        path = tmp_path / "config.json"
        monkeypatch.setenv("JARVIS_CONFIG_PATH", str(path))
        custom = {"transport": "stdio", "command": "node", "args": []}
        path.write_text(json.dumps({"mcps": {"custom-server": custom}}))
        with patch.object(MCPPage, "_is_node_available", return_value=True):
            page = MCPPage()
        page._checkboxes[get_wizard_entries()[0].name].click()
        assert page.validatePage()
        assert json.loads(path.read_text())["mcps"]["custom-server"] == custom


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
class TestSearchProvidersPage:
    """Tests for the Search Providers wizard page (Brave + Wikipedia)."""

    def _make_page(self, brave_key: str, wiki_enabled: bool) -> SearchProvidersPage:
        page = SearchProvidersPage.__new__(SearchProvidersPage)
        brave_input = MagicMock()
        brave_input.text.return_value = brave_key
        wiki_check = MagicMock()
        wiki_check.isChecked.return_value = wiki_enabled
        page._brave_input = brave_input
        page._wiki_check = wiki_check
        return page

    def test_page_is_always_complete(self):
        page = SearchProvidersPage.__new__(SearchProvidersPage)
        assert page.isComplete() is True

    def test_validate_writes_brave_key_when_provided(self):
        import json
        import tempfile
        from pathlib import Path
        from jarvis.config import _load_json

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({}, f)
            cfg_path = Path(f.name)
        try:
            page = self._make_page(brave_key="BSA-abc123", wiki_enabled=True)
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                assert page.validatePage() is True
            saved = _load_json(cfg_path)
            # Default non-default-only write: Brave present, Wikipedia omitted.
            assert saved.get("brave_search_api_key") == "BSA-abc123"
            assert "wikipedia_fallback_enabled" not in saved
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_validate_omits_empty_brave_key(self):
        """Empty Brave key must NOT write an empty-string entry — matches
        the settings-window minimal-diff invariant."""
        import json
        import tempfile
        from pathlib import Path
        from jarvis.config import _load_json

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({}, f)
            cfg_path = Path(f.name)
        try:
            page = self._make_page(brave_key="   ", wiki_enabled=True)
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page.validatePage()
            saved = _load_json(cfg_path)
            assert "brave_search_api_key" not in saved
            assert "wikipedia_fallback_enabled" not in saved
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_validate_persists_wikipedia_disable_only(self):
        """Wikipedia defaults to True, so only write it when user disables it."""
        import json
        import tempfile
        from pathlib import Path
        from jarvis.config import _load_json

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({}, f)
            cfg_path = Path(f.name)
        try:
            page = self._make_page(brave_key="", wiki_enabled=False)
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page.validatePage()
            saved = _load_json(cfg_path)
            assert saved.get("wikipedia_fallback_enabled") is False
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_validate_removes_existing_brave_key_when_cleared(self):
        """If user blanks the Brave key, the entry must be removed, not kept."""
        import json
        import tempfile
        from pathlib import Path
        from jarvis.config import _load_json

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"brave_search_api_key": "old-key"}, f)
            cfg_path = Path(f.name)
        try:
            page = self._make_page(brave_key="", wiki_enabled=True)
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page.validatePage()
            saved = _load_json(cfg_path)
            assert "brave_search_api_key" not in saved
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_validate_preserves_unrelated_keys(self):
        """validatePage must not clobber unrelated config entries."""
        import json
        import tempfile
        from pathlib import Path
        from jarvis.config import _load_json

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"ollama_chat_model": "gpt-oss:20b", "mcps": {"x": {}}}, f)
            cfg_path = Path(f.name)
        try:
            page = self._make_page(brave_key="BSA-key", wiki_enabled=False)
            with patch("jarvis.config.get_config_path", return_value=cfg_path):
                page.validatePage()
            saved = _load_json(cfg_path)
            assert saved["ollama_chat_model"] == "gpt-oss:20b"
            assert saved["mcps"] == {"x": {}}
        finally:
            cfg_path.unlink(missing_ok=True)


@pytest.mark.integration
class TestOpenAICompatibleServer:
    """Setup discovery and listing use only owned HTTP endpoints."""

    def test_initialize_page_defaults_base_url_for_first_run(self, qapp, tmp_path, monkeypatch, stub_openai_server):
        """First-run defaults and discovery use the owned local server."""
        base, _ = stub_openai_server
        cfg_path = tmp_path / "config.json"
        cfg_path.write_text("{}", encoding="utf-8")
        monkeypatch.setenv("JARVIS_CONFIG_PATH", str(cfg_path))
        monkeypatch.setattr(OpenAICompatiblePage, "_DEFAULT_BASE_URL", base)
        monkeypatch.setattr(OpenAICompatiblePage, "_KNOWN_SERVERS", [("Owned", base)])
        page = OpenAICompatiblePage()
        page.initializePage()
        assert page._base_url_input.text() == OpenAICompatiblePage._DEFAULT_BASE_URL
        assert page._chat_model_combo.currentText() == ""
        assert page._discovery_worker.wait(3000)
        qapp.processEvents()
        assert "Found Owned" in page._connect_status.text()
        assert base in page._connect_status.text()

    def test_fetch_models_returns_server_model_ids(self, stub_openai_server):
        """_fetch_models hits /v1/models on the configured server."""
        base, _ = stub_openai_server
        models = OpenAICompatiblePage._fetch_models(base, "", timeout=3)
        assert "stub-chat" in models and "stub-embed" in models

    def test_fetch_models_failsoft_on_unreachable_server(self, unavailable_openai_endpoint):
        """An unreachable server yields an empty list (never raises), so the
        user can still type a model id by hand."""
        models = OpenAICompatiblePage._fetch_models(unavailable_openai_endpoint, "", timeout=1)
        assert models == []

    def test_discover_servers_finds_running_server(self, stub_openai_server, unavailable_openai_endpoint):
        """Discovery returns reachable loopback servers and skips dead ports."""
        base, _ = stub_openai_server
        found = OpenAICompatiblePage._discover_servers(
            [("Stub", base), ("Dead", unavailable_openai_endpoint)], timeout=2)
        assert found == [("Stub", base)]


@pytest.mark.unit
def test_mcp_quick_pick_preserves_a_changed_command(qapp, tmp_path, monkeypatch):
    path = tmp_path / 'config.json'
    monkeypatch.setenv('JARVIS_CONFIG_PATH', str(path))
    monkeypatch.setattr(MCPPage, '_is_node_available', staticmethod(lambda: True))
    entry = get_wizard_entries()[0]
    path.write_text(json.dumps({'mcps': {entry.name: entry.to_config()}}))
    page = MCPPage()
    box = page._checkboxes[entry.name]
    assert box.isChecked() and box.isEnabled()
    box.click()
    assert page.validatePage()
    assert entry.name not in json.loads(path.read_text()).get('mcps', {})

    changed = {'mcps': {entry.name: {'command': 'another-server'}}}
    path.write_text(json.dumps(changed))
    assert page.validatePage()
    assert json.loads(path.read_text()) == changed


@pytest.mark.unit
def test_setup_does_not_restore_revoked_server(qapp, tmp_path, monkeypatch):
    path = tmp_path / 'config.json'
    monkeypatch.setenv('JARVIS_CONFIG_PATH', str(path))
    monkeypatch.setattr(MCPPage, '_is_node_available', staticmethod(lambda: True))
    entry = get_wizard_entries()[0]
    path.write_text(json.dumps({'mcps': {entry.name: entry.to_config()}}))
    page = MCPPage()
    assert page._checkboxes[entry.name].isChecked()
    path.write_text('{}')
    assert page.validatePage()
    assert not json.loads(path.read_text()).get('mcps')


@pytest.mark.unit
def test_setup_warns_when_server_choice_cannot_be_saved(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    path = tmp_path / 'config.json'
    monkeypatch.setenv('JARVIS_CONFIG_PATH', str(path))
    monkeypatch.setattr(MCPPage, '_is_node_available', staticmethod(lambda: True))
    page = MCPPage()
    entry = get_wizard_entries()[0]
    page._checkboxes[entry.name].click()
    messages = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda parent, title, text: messages.append(text))
    with patch('jarvis.config._save_json', return_value=False):
        assert not page.validatePage()
    assert messages and not path.exists()
    assert page.validatePage()
    assert json.loads(path.read_text())['mcps'][entry.name] == entry.to_config()


@pytest.mark.unit
def test_mcp_quick_pick_does_not_replace_unreadable_settings(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    path = tmp_path / 'config.json'
    monkeypatch.setenv('JARVIS_CONFIG_PATH', str(path))
    monkeypatch.setattr(MCPPage, '_is_node_available', staticmethod(lambda: True))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: None)
    page = MCPPage()
    page._checkboxes[get_wizard_entries()[0].name].click()
    path.write_text('{"mcps":')
    assert not page.validatePage()
    assert path.read_text() == '{"mcps":'


@pytest.mark.unit
class TestBrowserOffer:
    def test_finish_requires_explicit_consent(self, qapp, tmp_path, monkeypatch):
        path = tmp_path / "config.json"
        monkeypatch.setenv("JARVIS_CONFIG_PATH", str(path))
        page = setup_wizard.CompletePage()
        assert not page.features.browser_check.isChecked()
        assert "chrome-devtools" not in {entry.name for entry in get_wizard_entries()}
        assert page.validatePage()
        assert not path.exists()
        page.features.browser_check.setChecked(True)
        assert not path.exists()
        other = {"mcps": {"custom": {"command": "custom"}}, "unknown": 3}
        path.write_text(json.dumps(other))
        assert page.validatePage()
        assert json.loads(path.read_text()) == {**other, "browser_enabled": True}

    def test_preserves_existing_consent_until_revoked(self, qapp, tmp_path, monkeypatch):
        path = tmp_path / "config.json"
        monkeypatch.setenv("JARVIS_CONFIG_PATH", str(path))
        path.write_text('{"browser_enabled": true}')
        page = setup_wizard.CompletePage()
        assert page.features.browser_check.isChecked()
        page.features.browser_check.setChecked(False)
        assert page.validatePage()
        assert not json.loads(path.read_text()).get("browser_enabled")

    def test_invalid_config_blocks_consent(self, qapp, tmp_path, monkeypatch):
        path = tmp_path / "config.json"
        monkeypatch.setenv("JARVIS_CONFIG_PATH", str(path))
        path.write_text('{"browser_enabled": "false"}')
        page = setup_wizard.CompletePage()
        assert not page.features.browser_check.isChecked()
        page.features.browser_check.setChecked(True)
        path.write_text("{")
        with patch.object(setup_wizard.QMessageBox, "warning"):
            assert not page.validatePage()
        assert path.read_text() == "{"


@pytest.mark.unit
class TestFeatureUpdates:
    @pytest.fixture(autouse=True)
    def profile(self, tmp_path, monkeypatch, qapp):
        from desktop_app import feature_setup
        self.path = tmp_path / 'config.json'
        self.path.write_text('{"unrelated": 42}')
        monkeypatch.setenv('JARVIS_CONFIG_PATH', str(self.path))
        monkeypatch.setattr(feature_setup, 'is_macos', lambda: True)
        self.offer = feature_setup.show_new_features

    def test_first_run_requires_a_phrase_and_does_not_prompt_again(self):
        page = setup_wizard.CompletePage()
        choices = page.features
        assert not choices.textedit_check.isChecked()
        choices.textedit_check.click()
        with patch.object(setup_wizard.QMessageBox, 'warning'):
            assert not page.validatePage()
        assert self.read() == {'unrelated': 42}
        choices.phrase.setText('  Metinde bul  ')
        assert page.validatePage()
        assert self.read() == {'unrelated': 42, 'textedit_find_phrase': 'Metinde bul'}
        assert self.offer() is None
        reopened = setup_wizard.CompletePage()
        assert reopened.features.phrase.text() == 'Metinde bul'
        reopened.features.textedit_check.click()
        assert reopened.validatePage()
        assert self.read() == {'unrelated': 42}
        assert self.offer() is None

    def read(self):
        return json.loads(self.path.read_text())

    def test_update_dismissal_discards_ticks_and_is_per_feature(self, monkeypatch):
        from desktop_app import feature_setup
        monkeypatch.setattr(feature_setup, 'is_macos', lambda: False)
        dialog = self.offer()
        assert dialog.isVisible() and not dialog.isModal()
        assert dialog.features.textedit_check is None
        dialog.features.browser_check.click()
        dialog.close()
        assert self.read() == {'unrelated': 42}
        assert self.offer() is None
        monkeypatch.setattr(feature_setup, 'is_macos', lambda: True)
        dialog = self.offer()
        assert dialog.features.browser_check is None
        assert not dialog.features.textedit_check.isChecked()
        dialog.skip_button.click()
        assert self.offer() is None

    @pytest.mark.parametrize('enabled', [True, False])
    def test_configured_browser_is_not_offered_or_overwritten(self, enabled):
        self.path.write_text(json.dumps({'browser_enabled': enabled}))
        dialog = self.offer()
        assert dialog.features.browser_check is None
        dialog.features.textedit_check.click()
        dialog.features.phrase.setText('Cherche ici')
        self.path.write_text(json.dumps({'browser_enabled': enabled, 'other': 7}))
        dialog.save_button.click()
        assert self.read() == {'browser_enabled': enabled, 'other': 7,
                               'textedit_find_phrase': 'Cherche ici'}
        assert self.offer() is None

    def test_update_can_enable_browser_alone(self):
        dialog = self.offer()
        dialog.features.browser_check.click()
        dialog.save_button.click()
        assert self.read() == {'unrelated': 42, 'browser_enabled': True}
        assert self.offer() is None

    def test_update_cannot_override_concurrent_refusal(self):
        dialog = self.offer()
        dialog.features.browser_check.click()
        self.path.write_text('{"browser_enabled": false}')
        with patch.object(setup_wizard.QMessageBox, 'warning'):
            dialog.save_button.click()
        assert dialog.isVisible()
        assert self.read() == {'browser_enabled': False}
        dialog.close()

    def test_broken_settings_do_not_interrupt_startup(self):
        self.path.write_text('{')
        assert self.offer() is None
        assert self.path.read_text() == '{'

    def test_restart_is_offered_only_for_saved_opt_ins(self):
        from desktop_app.app import JarvisSystemTray
        from PyQt6.QtWidgets import QMessageBox
        tray = SimpleNamespace(is_listening=True)
        dialog = self.offer()
        assert not dialog.save_button.isEnabled()
        dialog.features.browser_check.click()
        assert dialog.save_button.isEnabled()
        dialog.save_button.click()
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No):
            JarvisSystemTray._offer_settings_restart(tray)
        assert self.read()['browser_enabled'] is True

    def test_dismissal_belongs_to_one_settings_file(self, monkeypatch):
        self.offer().reject()
        assert self.offer() is None
        monkeypatch.setenv('JARVIS_CONFIG_PATH', str(self.path.with_name('second.json')))
        other = self.offer()
        assert other.isVisible()
        other.reject()

    def test_failed_save_neither_grants_nor_acknowledges(self, monkeypatch):
        from jarvis import config
        dialog = self.offer()
        dialog.features.browser_check.click()
        with monkeypatch.context() as scoped:
            scoped.setattr(config, '_save_json', lambda *args: False)
            with patch.object(setup_wizard.QMessageBox, 'warning'):
                dialog.save_button.click()
        assert dialog.isVisible()
        assert self.read() == {'unrelated': 42}
        retry = self.offer()
        assert not retry.features.browser_check.isChecked()
        retry.close()
        dialog.close()

    def test_automation_servers_are_separate_from_builtin_features(self, monkeypatch):
        from desktop_app.mcp_catalogue import CATALOGUE_BY_NAME
        from PyQt6.QtWidgets import QLabel

        servers = {name: CATALOGUE_BY_NAME[name].to_config()
                   for name in ('chrome-devtools', 'macos')}
        self.path.write_text(json.dumps({'mcps': servers}))
        monkeypatch.setattr(MCPPage, '_is_node_available', staticmethod(lambda: True))
        page = MCPPage()
        assert not set(page._checkboxes).intersection(servers)
        page._checkboxes[get_wizard_entries()[0].name].click()
        assert page.validatePage()
        dialog = self.offer()
        info = ' '.join(label.text() for label in dialog.findChildren(QLabel))
        assert 'MCP Servers' in info and 'Chrome DevTools' in info and 'macOS Automation' in info
        dialog.features.browser_check.click()
        dialog.save_button.click()
        assert all(self.read()['mcps'][key] == value for key, value in servers.items())

    def test_completing_wizard_retires_a_visible_update_offer(self, monkeypatch):
        from desktop_app.app import JarvisSystemTray
        from PyQt6.QtWidgets import QWizard

        dialog = self.offer()
        dialog.features.browser_check.click()
        tray = SimpleNamespace(feature_dialog=dialog, is_listening=False,
                               _set_face_asleep=lambda: None, start_daemon=lambda: None)
        monkeypatch.setattr(setup_wizard, 'SetupWizard', lambda: SimpleNamespace(
            exec=lambda: QWizard.DialogCode.Accepted))
        JarvisSystemTray.show_setup_wizard(tray)
        assert not dialog.isVisible()
        assert self.read() == {'unrelated': 42}

    def test_settings_save_supersedes_stale_offer_without_dismissing_other_features(self, monkeypatch):
        from desktop_app import settings_window
        from desktop_app.app import JarvisSystemTray
        from PyQt6.QtWidgets import QDialog

        dialog = self.offer()
        tray = SimpleNamespace(feature_dialog=dialog, _refresh_task_interface=lambda: None,
                               _offer_settings_restart=lambda: None)

        def save_settings():
            self.path.write_text('{"browser_enabled": true}')
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(settings_window, 'SettingsWindow', lambda: SimpleNamespace(exec=save_settings))
        JarvisSystemTray.show_settings(tray)
        assert not dialog.isVisible()
        later = self.offer()
        assert later.features.browser_check is None
        assert later.features.textedit_check is not None
        later.close()
