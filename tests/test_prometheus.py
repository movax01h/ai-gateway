from unittest.mock import patch

import pytest
from prometheus_client import REGISTRY, CollectorRegistry

from ai_gateway.config import Config, ConfigFastApi
from ai_gateway.prometheus import start_metrics_server


@pytest.fixture(name="config")
def config_fixture():
    return Config(
        _env_file=None,
        fastapi=ConfigFastApi(metrics_host="127.0.0.1", metrics_port=9100),
    )


@pytest.fixture(name="mock_start_http_server")
def mock_start_http_server_fixture():
    with patch("ai_gateway.prometheus.start_http_server") as mock_start_http_server:
        yield mock_start_http_server


def test_start_metrics_server(config, mock_start_http_server, monkeypatch):
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)

    start_metrics_server(config)

    mock_start_http_server.assert_called_once_with(
        addr="127.0.0.1", port=9100, registry=REGISTRY
    )


def test_start_metrics_server_with_multiprocess_dir(
    config, mock_start_http_server, monkeypatch, tmp_path
):
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))

    with patch(
        "ai_gateway.prometheus.multiprocess.MultiProcessCollector"
    ) as mock_collector:
        start_metrics_server(config)

    registry = mock_start_http_server.call_args.kwargs["registry"]
    assert isinstance(registry, CollectorRegistry)
    assert registry is not REGISTRY
    mock_collector.assert_called_once_with(registry)
    mock_start_http_server.assert_called_once_with(
        addr="127.0.0.1", port=9100, registry=registry
    )
