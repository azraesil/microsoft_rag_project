"""
conftest.py — Test ortamı hazırlığı
-------------------------------------
`foundry_local_sdk` paketi gerçek bir Foundry Local kurulumu/donanımı
gerektirir ve CI/test ortamında kurulu olmayabilir. ingest.py ve llm.py
bu paketi modül seviyesinde import ettiği için, testler bu modülleri
import edebilsin diye sahte (stub) bir `foundry_local_sdk` modülünü
sys.modules içine, gerçek import'lardan önce yerleştiriyoruz.

Bu, projenin üretim kodunu değiştirmeden (mock/patch yaklaşımıyla)
saf mantığı (kolon algılama, veri temizleme, cosine similarity, DB
işlemleri vb.) test edebilmemizi sağlar.
"""

import sys
import types


def _install_foundry_stub() -> None:
    if "foundry_local_sdk" in sys.modules:
        return

    stub = types.ModuleType("foundry_local_sdk")

    class Configuration:
        def __init__(self, app_name: str | None = None, **kwargs):
            self.app_name = app_name

    class _StubManager:
        instance = None
        catalog = None

        @classmethod
        def initialize(cls, config):
            cls.instance = cls()

    stub.Configuration = Configuration  # type: ignore[attr-defined]
    stub.FoundryLocalManager = _StubManager  # type: ignore[attr-defined]

    sys.modules["foundry_local_sdk"] = stub


_install_foundry_stub()
