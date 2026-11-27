"""Organizations, users, roles, and the audit log.

Roles, most to least privilege:
Administrator: manage users and roles, model configs, release gate
  overrides, and every action below.
Evaluator: create and run evaluations, create datasets, rubrics, and
  suites, and compare runs.
Reviewer: submit human review judgments and request adjudication.
Viewer: read only access to data in their own organization.

Every check also verifies the user belongs to the organization, so a
user in one tenant can never act on another tenant's data. Sensitive
administrative actions are written to the audit log.
"""

from __future__ import annotations

from .errors import NotFound, PermissionDenied, ValidationError
from .store import Store

ROLES = ("administrator", "evaluator", "reviewer", "viewer")

# Which roles may perform each sensitive action. Anything not listed here
# is open to every member of the organization (read access) or is checked
# inline by the caller.
ACTION_ROLES = {
    "manage_users": {"administrator"},
    "manage_model_config": {"administrator"},
    "create_run": {"administrator", "evaluator"},
    "cancel_run": {"administrator", "evaluator"},
    "resume_run": {"administrator", "evaluator"},
    "submit_judgment": {"administrator", "evaluator", "reviewer"},
    "request_adjudication": {"administrator", "evaluator", "reviewer"},
    "adjudicate": {"administrator", "reviewer"},
    "override_gate": {"administrator", "reviewer"},
    "create_gate": {"administrator", "evaluator"},
    "compare_runs": {"administrator", "evaluator", "reviewer", "viewer"},
}


def create_org(store: Store, name: str) -> dict:
    """Create a new organization and return it."""
    if not name or not name.strip():
        raise ValidationError("Organization name is required.")
    org_id = store.insert("orgs", {"name": name.strip()})
    return store.fetchone("SELECT * FROM orgs WHERE id = ?", (org_id,))


def create_user(
    store: Store,
    org_id: str,
    email: str,
    display_name: str,
    role: str = "viewer",
) -> dict:
    """Create a user in an organization with the given role."""
    if role not in ROLES:
        raise ValidationError(f"Unknown role: {role}")
    if not store.fetchone("SELECT id FROM orgs WHERE id = ?", (org_id,)):
        raise NotFound(f"Organization not found: {org_id}")
    if not email or "@" not in email:
        raise ValidationError("A valid email address is required.")
    user_id = store.insert(
        "users",
        {
            "org_id": org_id,
            "email": email.strip().lower(),
            "display_name": display_name.strip(),
        },
    )
    store.insert(
        "memberships",
        {"user_id": user_id, "org_id": org_id, "role": role},
    )
    log_audit(
        store,
        org_id,
        actor_user_id=None,
        action="user_created",
        target_type="user",
        target_id=user_id,
        detail={"email": email.strip().lower(), "role": role},
    )
    return store.fetchone("SELECT * FROM users WHERE id = ?", (user_id,))


def get_role(store: Store, user_id: str, org_id: str) -> str | None:
    """Return the user's role in the organization, or None."""
    row = store.fetchone(
        "SELECT role FROM memberships WHERE user_id = ? AND org_id = ?",
        (user_id, org_id),
    )
    return row["role"] if row else None


def require_membership(store: Store, user_id: str, org_id: str) -> str:
    """Return the user's role, or raise when they are not a member."""
    role = get_role(store, user_id, org_id)
    if role is None:
        raise PermissionDenied("User is not a member of this organization.")
    return role


def require_role(store: Store, user_id: str, org_id: str, action: str) -> str:
    """Check the user may perform an action in the organization."""
    role = require_membership(store, user_id, org_id)
    allowed = ACTION_ROLES.get(action, set(ROLES))
    if role not in allowed:
        raise PermissionDenied(
            f"Role {role} may not perform {action} in this organization."
        )
    return role


def set_role(
    store: Store,
    actor_user_id: str,
    user_id: str,
    org_id: str,
    role: str,
) -> dict:
    """Change a user's role. Administrator only; audit logged."""
    require_role(store, actor_user_id, org_id, "manage_users")
    if role not in ROLES:
        raise ValidationError(f"Unknown role: {role}")
    target = store.fetchone(
        "SELECT * FROM memberships WHERE user_id = ? AND org_id = ?",
        (user_id, org_id),
    )
    if target is None:
        raise NotFound("User is not a member of this organization.")
    store.execute(
        "UPDATE memberships SET role = ? WHERE user_id = ? AND org_id = ?",
        (role, user_id, org_id),
    )
    log_audit(
        store,
        org_id,
        actor_user_id=actor_user_id,
        action="role_changed",
        target_type="user",
        target_id=user_id,
        detail={"new_role": role},
    )
    return store.fetchone(
        "SELECT * FROM memberships WHERE user_id = ? AND org_id = ?",
        (user_id, org_id),
    )


def log_audit(
    store: Store,
    org_id: str,
    actor_user_id: str | None,
    action: str,
    target_type: str,
    target_id: str | None,
    detail: dict | None = None,
) -> dict:
    """Append one entry to the audit log and return it."""
    import json

    entry_id = store.insert(
        "audit_log",
        {
            "org_id": org_id,
            "actor_user_id": actor_user_id,
            "action": action,
            "target_type": target_type,
            "target_id": target_id,
            "detail_json": json.dumps(detail or {}),
        },
    )
    return store.fetchone("SELECT * FROM audit_log WHERE id = ?", (entry_id,))


def list_audit(store: Store, org_id: str, limit: int = 100) -> list[dict]:
    """Return the most recent audit entries for an organization."""
    return store.fetchall(
        "SELECT * FROM audit_log WHERE org_id = ? ORDER BY created_at DESC LIMIT ?",
        (org_id, limit),
    )
