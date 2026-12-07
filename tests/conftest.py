"""Keep offline tests isolated from network access and API credentials."""

import socket

import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch, request):
    for key in ("OPENROUTER_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    if any(request.node.get_closest_marker(marker) for marker in ("live", "smoke", "gpu", "docker")):
        return

    def denied(*args, **kwargs):
        raise OSError("Mạng bị chặn trong kiểm thử ngoại tuyến.")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)


@pytest.fixture
def implement():
    def call(func, *args, **kwargs):
        try:
            return func(*args, **kwargs)
        except NotImplementedError as error:
            pytest.fail(f"Hoàn thành hàm học viên và đối chiếu ví dụ của checkpoint. {error}", pytrace=False)

    return call
