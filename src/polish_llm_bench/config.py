"""The model registry (`configs/models.yaml`), live-mode requirements and `.env` loading."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from polish_llm_bench.paths import configs_dir


@dataclass(frozen=True)
class ModelSpec:
    """One entry of `configs/models.yaml`.

    `model_env` names an environment variable that holds the model id (an Azure deployment name,
    for example); `base_url_env` and `api_key_env` point an OpenAI-compatible adapter at a server.
    `tool_mode` is "native" or "prompt". `token_param` picks the output-limit parameter of
    OpenAI-style APIs (`max_completion_tokens` unless set). `max_output_tokens` overrides the task
    default, `params` go into the provider request unchanged, and `pricing` is a key in
    `configs/pricing.yaml` (None when there is no list price).
    """

    name: str
    provider: str
    model: str | None = None
    model_env: str | None = None
    base_url_env: str | None = None
    api_key_env: str | None = None
    tool_mode: str = "native"
    token_param: str | None = None
    max_output_tokens: int | None = None
    params: dict = field(default_factory=dict)
    pricing: str | None = None
    notes: str = ""


def load_models(path: Path | None = None) -> list[ModelSpec]:
    path = path or configs_dir() / "models.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [ModelSpec(**entry) for entry in raw["models"]]


def select_models(models: list[ModelSpec], names: str | None) -> list[ModelSpec]:
    if not names or names == "all":
        return models
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    by_name = {m.name: m for m in models}
    unknown = [n for n in wanted if n not in by_name]
    if unknown:
        raise ValueError(f"unknown model(s): {', '.join(unknown)}; known: {', '.join(by_name)}")
    return [by_name[n] for n in wanted]


def resolve_model(spec: ModelSpec, env: Mapping[str, str]) -> str:
    if spec.model_env and env.get(spec.model_env):
        return env[spec.model_env]
    return spec.model or spec.name


def _config_home(env: Mapping[str, str]) -> Path | None:
    if env.get("XDG_CONFIG_HOME"):
        return Path(env["XDG_CONFIG_HOME"])
    if env.get("HOME"):
        return Path(env["HOME"]) / ".config"
    return None


def _aws_missing(env: Mapping[str, str]) -> list[str]:
    missing = []
    if not (env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION")):
        missing.append("AWS_REGION")
    home = Path(env["HOME"]) if env.get("HOME") else None
    has_files = home is not None and (
        (home / ".aws" / "credentials").exists() or (home / ".aws" / "config").exists()
    )
    if not (env.get("AWS_ACCESS_KEY_ID") or env.get("AWS_PROFILE") or has_files):
        missing.append("AWS credentials (AWS_PROFILE or AWS_ACCESS_KEY_ID)")
    return missing


def missing_env(spec: ModelSpec, env: Mapping[str, str]) -> list[str]:
    """What live mode still needs for this model. An empty list means it can run."""
    kind = spec.provider
    if kind == "heuristic":
        return []
    if kind == "anthropic":
        config_home = _config_home(env)
        signed_in = config_home is not None and (config_home / "anthropic").exists()
        keys = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")
        if signed_in or any(env.get(k) for k in keys):
            return []
        return ["ANTHROPIC_API_KEY (or sign in with `ant auth login`)"]
    if kind in ("anthropic_bedrock", "bedrock"):
        return _aws_missing(env)
    if kind == "vertex":
        missing = [] if env.get("GOOGLE_CLOUD_PROJECT") else ["GOOGLE_CLOUD_PROJECT"]
        config_home = _config_home(env)
        adc = (
            config_home is not None
            and (config_home / "gcloud" / "application_default_credentials.json").exists()
        )
        if not (adc or env.get("GOOGLE_APPLICATION_CREDENTIALS")):
            missing.append(
                "Google Application Default Credentials (gcloud auth application-default login)"
            )
        return missing
    if kind == "openai":
        return [] if env.get("OPENAI_API_KEY") else ["OPENAI_API_KEY"]
    if kind == "azure_openai":
        needed = ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", spec.model_env or ""]
        return [v for v in needed if v and not env.get(v)]
    if kind == "openai_compatible":
        return [] if env.get(spec.base_url_env or "") else [spec.base_url_env or "base_url_env"]
    return [f"unknown provider {kind!r}"]


def read_dotenv(path: Path) -> dict[str, str]:
    """KEY=VALUE lines; comments and blank values are skipped. No variable expansion."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            values[key.strip()] = value
    return values


def live_environment(dotenv: Path) -> dict[str, str]:
    """os.environ plus `.env` (the process environment wins). `.env` values are also exported,
    so SDKs that read the environment themselves (boto3, google-auth) see them."""
    for key, value in read_dotenv(dotenv).items():
        os.environ.setdefault(key, value)
    return dict(os.environ)
