"""Prepare the private folder one managed oMLX server reads its model and settings from.

- `OmlxHome`: the folders of one deployment's home.
- `omlx_home_for`: name the home of one deployment alias.
- `create_omlx_home`: write the model link and the model's settings.
- `remove_omlx_home`: delete the home after its server stops.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import orjson
from pydantic import BaseModel

from agentperf_local.common.durable_files import NewFile, write_new_file
from agentperf_local.common.json_records import json_record
from agentperf_local.common.json_types import JsonObject

OMLX_HOME_PREFIX = "agentperf-omlx-"
OMLX_MODELS_DIRECTORY = "models"
OMLX_BASE_DIRECTORY = "base"
OMLX_MODEL_SETTINGS_FILENAME = "model_settings.json"
# The model settings format oMLX 0.8.4 writes and reads without a warning.
OMLX_MODEL_SETTINGS_VERSION = 3
PRIVATE_DIRECTORY_MODE = 0o700


class OmlxModelSettings(BaseModel, frozen=True):
    """Hold the settings oMLX applies to the one served model.

    Pinning loads the model at startup, and /health answers 503 until it has loaded.
    oMLX turns Lightning MTP on for a checkpoint with a draft only when the model has
    no saved settings, so the recipe's choice is written either way.
    """

    max_context_window: int
    is_pinned: bool
    mtp_enabled: bool

    def to_json(self) -> JsonObject:
        """Return the settings as JSON data; json_record calls it for each model in the file."""
        return json_record(self)


class OmlxSettingsFile(BaseModel, frozen=True):
    """Hold model_settings.json: the format version and each model's settings by id."""

    version: int
    models: dict[str, OmlxModelSettings]


class OmlxHome(BaseModel, frozen=True):
    """Name the folders of one managed oMLX server's private home.

    oMLX names each model after its folder under --model-dir, and reads the context
    limit of a model only from model_settings.json under --base-path. No serve flag
    sets either, so the launcher writes both into a new folder per deployment. A
    private base path also keeps the user's own ~/.omlx settings and caches out of
    the run.
    """

    root: Path
    # Whether the server drafts with the checkpoint's bundled DSpark head (oMLX's Lightning MTP).
    lightning_mtp: bool

    @property
    def models_directory(self) -> Path:
        """Return the folder oMLX reads its models from."""
        return self.root / OMLX_MODELS_DIRECTORY

    @property
    def base_directory(self) -> Path:
        """Return the folder oMLX keeps its settings, logs and caches in."""
        return self.root / OMLX_BASE_DIRECTORY


def omlx_home_for(model_alias: str, *, lightning_mtp: bool) -> OmlxHome:
    """Name the home of one deployment; the alias carries a nonce, so the name is new."""
    return OmlxHome(root=Path(tempfile.gettempdir()) / f"{OMLX_HOME_PREFIX}{model_alias}", lightning_mtp=lightning_mtp)


def create_omlx_home(home: OmlxHome, model_path: Path, model_alias: str, *, context_tokens: int) -> None:
    """Create the home: a link to the verified snapshot under the alias, and its settings.

    A folder already at the home's path is an error and is left alone. Anything this
    call created is removed again when a later step fails.
    """
    home.root.mkdir(mode=PRIVATE_DIRECTORY_MODE)
    try:
        home.models_directory.mkdir(mode=PRIVATE_DIRECTORY_MODE)
        home.base_directory.mkdir(mode=PRIVATE_DIRECTORY_MODE)
        (home.models_directory / model_alias).symlink_to(model_path, target_is_directory=True)
        settings = OmlxSettingsFile(
            version=OMLX_MODEL_SETTINGS_VERSION,
            models={
                model_alias: OmlxModelSettings(
                    max_context_window=context_tokens, is_pinned=True, mtp_enabled=home.lightning_mtp
                )
            },
        )
        path = home.base_directory / OMLX_MODEL_SETTINGS_FILENAME
        write_new_file(NewFile(path=path, data=orjson.dumps(json_record(settings))))
    except BaseException:
        remove_omlx_home(home)
        raise


def remove_omlx_home(home: OmlxHome) -> None:
    """Delete the home and the caches oMLX wrote into it; the linked snapshot stays."""
    shutil.rmtree(home.root, ignore_errors=True)
