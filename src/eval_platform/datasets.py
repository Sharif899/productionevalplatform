"""Versioned evaluation assets: datasets, rubrics, suites, and configs.

Every edit creates a NEW version with its own SHA256 content hash.
Nothing ever mutates a version in place, so a run always keeps the exact
inputs it started with, even if the dataset or rubric is edited later.
Suites pin dataset and rubric version ids, which is what makes a suite
frozen and comparable across runs.
"""

from __future__ import annotations

import json

from .auth import log_audit, require_role
from .errors import NotFound, ValidationError
from .store import Store, content_hash


def _get_versioned(
    store: Store,
    org_id: str,
    table: str,
    id_column: str,
    asset_id: str,
    version: int | None,
) -> dict:
    """Return one version row of a versioned asset, latest when unset."""
    if version is None:
        row = store.fetchone(
            f"SELECT * FROM {table} WHERE {id_column} = ? AND org_id = ?"
            " ORDER BY version DESC LIMIT 1",
            (asset_id, org_id),
        )
    else:
        row = store.fetchone(
            f"SELECT * FROM {table} WHERE {id_column} = ? AND org_id = ?"
            " AND version = ?",
            (asset_id, org_id, version),
        )
    if row is None:
        raise NotFound(f"Versioned asset not found: {asset_id}")
    return row


def _next_version(store: Store, table: str, id_column: str, asset_id: str) -> int:
    row = store.fetchone(
        f"SELECT MAX(version) AS m FROM {table} WHERE {id_column} = ?",
        (asset_id,),
    )
    return (row["m"] or 0) + 1


def create_dataset(
    store: Store,
    org_id: str,
    user_id: str,
    name: str,
    items: list[dict],
) -> dict:
    """Create a dataset with its first version."""
    require_role(store, user_id, org_id, "create_run")
    if not name or not name.strip():
        raise ValidationError("Dataset name is required.")
    if not isinstance(items, list) or not items:
        raise ValidationError("A dataset needs at least one item.")
    for item in items:
        if "id" not in item or "prompt" not in item:
            raise ValidationError("Each dataset item needs an id and a prompt.")
    dataset_id = store.insert(
        "datasets", {"org_id": org_id, "name": name.strip()}
    )
    version_id = store.insert(
        "dataset_versions",
        {
            "dataset_id": dataset_id,
            "org_id": org_id,
            "version": 1,
            "content_hash": content_hash(items),
            "content_json": json.dumps(items),
        },
    )
    log_audit(
        store, org_id, user_id, "dataset_created", "dataset", dataset_id,
        {"name": name.strip(), "version": 1},
    )
    return {
        "dataset_id": dataset_id,
        "version_id": version_id,
        "version": 1,
        "content_hash": content_hash(items),
    }


def update_dataset(
    store: Store,
    org_id: str,
    user_id: str,
    dataset_id: str,
    items: list[dict],
) -> dict:
    """Save edited items as a NEW dataset version. Old versions are kept."""
    require_role(store, user_id, org_id, "create_run")
    if not store.fetchone(
        "SELECT id FROM datasets WHERE id = ? AND org_id = ?", (dataset_id, org_id)
    ):
        raise NotFound(f"Dataset not found: {dataset_id}")
    if not isinstance(items, list) or not items:
        raise ValidationError("A dataset needs at least one item.")
    version = _next_version(store, "dataset_versions", "dataset_id", dataset_id)
    version_id = store.insert(
        "dataset_versions",
        {
            "dataset_id": dataset_id,
            "org_id": org_id,
            "version": version,
            "content_hash": content_hash(items),
            "content_json": json.dumps(items),
        },
    )
    log_audit(
        store, org_id, user_id, "dataset_updated", "dataset", dataset_id,
        {"version": version},
    )
    return {
        "dataset_id": dataset_id,
        "version_id": version_id,
        "version": version,
        "content_hash": content_hash(items),
    }


def get_dataset_version(
    store: Store, org_id: str, dataset_id: str, version: int | None = None
) -> dict:
    """Return a dataset version with its items decoded."""
    row = _get_versioned(
        store, org_id, "dataset_versions", "dataset_id", dataset_id, version
    )
    row["items"] = json.loads(row["content_json"])
    return row


def create_rubric(
    store: Store, org_id: str, user_id: str, name: str, rubric: dict
) -> dict:
    """Create a rubric with its first version."""
    require_role(store, user_id, org_id, "create_run")
    _validate_rubric(rubric)
    rubric_id = store.insert(
        "rubrics", {"org_id": org_id, "name": name.strip()}
    )
    version_id = store.insert(
        "rubric_versions",
        {
            "rubric_id": rubric_id,
            "org_id": org_id,
            "version": 1,
            "content_hash": content_hash(rubric),
            "content_json": json.dumps(rubric),
        },
    )
    log_audit(
        store, org_id, user_id, "rubric_created", "rubric", rubric_id,
        {"name": name.strip(), "version": 1},
    )
    return {
        "rubric_id": rubric_id,
        "version_id": version_id,
        "version": 1,
        "content_hash": content_hash(rubric),
    }


def update_rubric(
    store: Store, org_id: str, user_id: str, rubric_id: str, rubric: dict
) -> dict:
    """Save an edited rubric as a NEW version. Old versions are kept."""
    require_role(store, user_id, org_id, "create_run")
    _validate_rubric(rubric)
    if not store.fetchone(
        "SELECT id FROM rubrics WHERE id = ? AND org_id = ?", (rubric_id, org_id)
    ):
        raise NotFound(f"Rubric not found: {rubric_id}")
    version = _next_version(store, "rubric_versions", "rubric_id", rubric_id)
    version_id = store.insert(
        "rubric_versions",
        {
            "rubric_id": rubric_id,
            "org_id": org_id,
            "version": version,
            "content_hash": content_hash(rubric),
            "content_json": json.dumps(rubric),
        },
    )
    log_audit(
        store, org_id, user_id, "rubric_updated", "rubric", rubric_id,
        {"version": version},
    )
    return {
        "rubric_id": rubric_id,
        "version_id": version_id,
        "version": version,
        "content_hash": content_hash(rubric),
    }


def get_rubric_version(
    store: Store, org_id: str, rubric_id: str, version: int | None = None
) -> dict:
    """Return a rubric version with its content decoded."""
    row = _get_versioned(
        store, org_id, "rubric_versions", "rubric_id", rubric_id, version
    )
    row["content"] = json.loads(row["content_json"])
    return row


def _validate_rubric(rubric: dict) -> None:
    """Check a rubric has dimensions, anchors, and a pass threshold."""
    if not isinstance(rubric, dict):
        raise ValidationError("A rubric must be an object.")
    dimensions = rubric.get("dimensions")
    if not isinstance(dimensions, list) or not dimensions:
        raise ValidationError("A rubric needs at least one dimension.")
    for dim in dimensions:
        if "name" not in dim or "anchors" not in dim:
            raise ValidationError(
                "Each rubric dimension needs a name and score anchors."
            )
    if "pass_threshold" not in rubric:
        raise ValidationError("A rubric needs a pass_threshold.")
    for rule in rubric.get("critical_failure_rules", []):
        if "dimension" not in rule or "label" not in rule:
            raise ValidationError(
                "Each critical failure rule needs a dimension and a label."
            )


def create_model_config(
    store: Store,
    org_id: str,
    user_id: str,
    name: str,
    provider_base_url: str,
    model_id: str,
    env_key_ref: str,
) -> dict:
    """Create a model config. The API key is never stored, only the name
    of the environment variable that holds it."""
    require_role(store, user_id, org_id, "manage_model_config")
    if not provider_base_url or not model_id or not env_key_ref:
        raise ValidationError(
            "A model config needs a provider base URL, a model ID, and "
            "the name of the environment variable holding the API key."
        )
    config_id = store.insert(
        "model_configs",
        {
            "org_id": org_id,
            "name": name.strip(),
            "provider_base_url": provider_base_url.rstrip("/"),
            "model_id": model_id.strip(),
            "env_key_ref": env_key_ref.strip(),
        },
    )
    log_audit(
        store, org_id, user_id, "model_config_created", "model_config",
        config_id, {"name": name.strip(), "model_id": model_id.strip()},
    )
    return store.fetchone("SELECT * FROM model_configs WHERE id = ?", (config_id,))


def get_model_config(store: Store, org_id: str, config_id: str) -> dict:
    """Return a model config for this organization, or raise NotFound."""
    row = store.fetchone(
        "SELECT * FROM model_configs WHERE id = ? AND org_id = ?",
        (config_id, org_id),
    )
    if row is None:
        raise NotFound(f"Model config not found: {config_id}")
    return row


def create_prompt_config(
    store: Store,
    org_id: str,
    user_id: str,
    name: str,
    template: str,
    system_prompt: str = "",
) -> dict:
    """Create a prompt config at version 1."""
    require_role(store, user_id, org_id, "create_run")
    if "{prompt}" not in template:
        raise ValidationError("A prompt template must contain {prompt}.")
    content = {"template": template, "system_prompt": system_prompt}
    config_id = store.insert(
        "prompt_configs",
        {
            "org_id": org_id,
            "name": name.strip(),
            "version": 1,
            "template": template,
            "system_prompt": system_prompt,
            "content_hash": content_hash(content),
        },
    )
    return store.fetchone(
        "SELECT * FROM prompt_configs WHERE id = ?", (config_id,)
    )


def update_prompt_config(
    store: Store,
    org_id: str,
    user_id: str,
    config_id: str,
    template: str,
    system_prompt: str | None = None,
) -> dict:
    """Save an edited prompt template as a NEW version."""
    require_role(store, user_id, org_id, "create_run")
    if "{prompt}" not in template:
        raise ValidationError("A prompt template must contain {prompt}.")
    current = store.fetchone(
        "SELECT * FROM prompt_configs WHERE id = ? AND org_id = ?",
        (config_id, org_id),
    )
    if current is None:
        raise NotFound(f"Prompt config not found: {config_id}")
    new_version = current["version"] + 1
    if system_prompt is None:
        system_prompt = current.get("system_prompt", "")
    content = {"template": template, "system_prompt": system_prompt}
    store.insert(
        "prompt_configs",
        {
            "id": config_id,
            "org_id": org_id,
            "name": current["name"],
            "version": new_version,
            "template": template,
            "system_prompt": system_prompt,
            "content_hash": content_hash(content),
        },
    )
    return store.fetchone(
        "SELECT * FROM prompt_configs WHERE id = ? AND version = ?",
        (config_id, new_version),
    )


def get_prompt_config(
    store: Store, org_id: str, config_id: str, version: int | None = None
) -> dict:
    """Return a prompt config version, latest when unset."""
    if version is None:
        row = store.fetchone(
            "SELECT * FROM prompt_configs WHERE id = ? AND org_id = ?"
            " ORDER BY version DESC LIMIT 1",
            (config_id, org_id),
        )
    else:
        row = store.fetchone(
            "SELECT * FROM prompt_configs WHERE id = ? AND org_id = ?"
            " AND version = ?",
            (config_id, org_id, version),
        )
    if row is None:
        raise NotFound(f"Prompt config not found: {config_id}")
    return row


def create_suite(
    store: Store,
    org_id: str,
    user_id: str,
    name: str,
    dataset_version_ids: list[str],
    rubric_version_ids: list[str],
) -> dict:
    """Create a suite pinning specific dataset and rubric versions."""
    require_role(store, user_id, org_id, "create_run")
    if not dataset_version_ids or not rubric_version_ids:
        raise ValidationError(
            "A suite needs at least one dataset version and one rubric version."
        )
    for version_id in dataset_version_ids:
        if not store.fetchone(
            "SELECT id FROM dataset_versions WHERE id = ? AND org_id = ?",
            (version_id, org_id),
        ):
            raise NotFound(f"Dataset version not found: {version_id}")
    for version_id in rubric_version_ids:
        if not store.fetchone(
            "SELECT id FROM rubric_versions WHERE id = ? AND org_id = ?",
            (version_id, org_id),
        ):
            raise NotFound(f"Rubric version not found: {version_id}")
    suite_id = store.insert("suites", {"org_id": org_id, "name": name.strip()})
    payload = {
        "dataset_version_ids": dataset_version_ids,
        "rubric_version_ids": rubric_version_ids,
    }
    version_id = store.insert(
        "suite_versions",
        {
            "suite_id": suite_id,
            "org_id": org_id,
            "version": 1,
            "dataset_version_ids_json": json.dumps(dataset_version_ids),
            "rubric_version_ids_json": json.dumps(rubric_version_ids),
            "content_hash": content_hash(payload),
        },
    )
    return {
        "suite_id": suite_id,
        "version_id": version_id,
        "version": 1,
        "content_hash": content_hash(payload),
    }


def get_suite_version(
    store: Store, org_id: str, suite_id: str, version: int | None = None
) -> dict:
    """Return a suite version with its pinned version ids decoded."""
    row = _get_versioned(
        store, org_id, "suite_versions", "suite_id", suite_id, version
    )
    row["dataset_version_ids"] = json.loads(row["dataset_version_ids_json"])
    row["rubric_version_ids"] = json.loads(row["rubric_version_ids_json"])
    return row


def resolve_suite_items(store: Store, org_id: str, suite_version: dict) -> list[dict]:
    """Flatten a suite version into its items, each tagged with the
    dataset and version it came from."""
    items: list[dict] = []
    for version_id in suite_version["dataset_version_ids"]:
        row = store.fetchone(
            "SELECT * FROM dataset_versions WHERE id = ? AND org_id = ?",
            (version_id, org_id),
        )
        if row is None:
            raise NotFound(f"Dataset version not found: {version_id}")
        for item in json.loads(row["content_json"]):
            flat = dict(item)
            flat["_dataset_id"] = row["dataset_id"]
            flat["_dataset_version"] = row["version"]
            flat["_dataset_version_id"] = version_id
            items.append(flat)
    return items


def list_suites(store: Store, org_id: str) -> list[dict]:
    """Return every suite in an organization."""
    return store.fetchall(
        "SELECT * FROM suites WHERE org_id = ? ORDER BY created_at",
        (org_id,),
    )
