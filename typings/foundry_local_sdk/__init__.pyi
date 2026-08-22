from typing import Optional, Dict, Any, List

class Configuration:
    class WebService:
        urls: Optional[str]
        external_url: Optional[str]
        def __init__(
            self,
            urls: Optional[str] = None,
            external_url: Optional[str] = None,
        ) -> None: ...

    app_name: str
    foundry_local_core_path: Optional[str]
    app_data_dir: Optional[str]
    model_cache_dir: Optional[str]
    logs_dir: Optional[str]
    log_level: Any
    web: Optional["Configuration.WebService"]
    additional_settings: Optional[Dict[str, str]]

    def __init__(
        self,
        app_name: str,
        foundry_local_core_path: Optional[str] = None,
        app_data_dir: Optional[str] = None,
        model_cache_dir: Optional[str] = None,
        logs_dir: Optional[str] = None,
        log_level: Any = None,
        web: Optional["Configuration.WebService"] = None,
        additional_settings: Optional[Dict[str, str]] = None,
    ) -> None: ...
    def validate(self) -> None: ...
    def as_dictionary(self) -> Dict[str, str]: ...

class FoundryLocalManager:
    instance: "FoundryLocalManager"
    catalog: Any
    urls: Optional[str]

    @staticmethod
    def initialize(config: Configuration) -> None: ...
    def __init__(self, config: Configuration) -> None: ...

__version__: str
__all__ = ["Configuration", "FoundryLocalManager", "__version__"]
