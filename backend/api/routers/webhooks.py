"""/webhooks (admin): CRUD + test delivery. The secret is returned only at creation."""

from __future__ import annotations

import secrets
import uuid

from fastapi import APIRouter, Request, Response
from sqlalchemy import select

from backend.api.deps import AdminDep, DbDep, StateDep
from backend.api.errors import APIError, not_found
from backend.api.schemas import WebhookCreatedOut, WebhookCreateIn, WebhookOut, WebhookPatchIn, WebhookTestOut
from backend.core.events import SessionLifecycleEvent
from backend.db.models import Webhook
from backend.events.webhooks import UnsafeTargetError, WebhookDispatcher, check_target

router = APIRouter(prefix="/webhooks", tags=["webhooks"])


def _dispatcher(request: Request) -> WebhookDispatcher:
    dispatcher: WebhookDispatcher = request.app.state.webhooks
    return dispatcher


@router.get("", response_model=list[WebhookOut])
async def list_webhooks(_: AdminDep, db: DbDep) -> list[Webhook]:
    return list((await db.execute(select(Webhook).order_by(Webhook.created_at))).scalars())


@router.post("", response_model=WebhookCreatedOut, status_code=201)
async def create_webhook(
    body: WebhookCreateIn, admin: AdminDep, state: StateDep, db: DbDep, request: Request
) -> WebhookCreatedOut:
    try:
        await check_target(body.url, state.settings.webhook_allow_private_targets)
    except UnsafeTargetError as exc:
        raise APIError(422, "unsafe_target", str(exc)) from None
    hook = Webhook(
        user_id=admin.id,
        url=body.url,
        secret=secrets.token_urlsafe(32),
        event_types=sorted(set(body.event_types)),
        min_level=body.min_level,
        is_active=True,
        failure_count=0,
    )
    db.add(hook)
    await db.commit()
    await db.refresh(hook)
    _dispatcher(request).invalidate()
    return WebhookCreatedOut(**WebhookOut.model_validate(hook).model_dump(), secret=hook.secret)


@router.patch("/{webhook_id}", response_model=WebhookOut)
async def patch_webhook(
    webhook_id: uuid.UUID, body: WebhookPatchIn, _: AdminDep, db: DbDep, request: Request
) -> Webhook:
    hook = await db.get(Webhook, webhook_id)
    if hook is None:
        raise not_found("Webhook")
    if body.is_active is not None:
        hook.is_active = body.is_active
        if body.is_active:
            hook.failure_count = 0
    if body.event_types is not None:
        hook.event_types = sorted(set(body.event_types))
    if body.min_level is not None:
        hook.min_level = body.min_level
    await db.commit()
    await db.refresh(hook)
    _dispatcher(request).invalidate()
    return hook


@router.delete("/{webhook_id}", status_code=204)
async def delete_webhook(webhook_id: uuid.UUID, _: AdminDep, db: DbDep, request: Request) -> Response:
    hook = await db.get(Webhook, webhook_id)
    if hook is None:
        raise not_found("Webhook")
    await db.delete(hook)
    await db.commit()
    _dispatcher(request).invalidate()
    return Response(status_code=204)


@router.post("/{webhook_id}/test", response_model=WebhookTestOut)
async def send_test_delivery(
    webhook_id: uuid.UUID, _: AdminDep, db: DbDep, request: Request
) -> WebhookTestOut:
    hook = await db.get(Webhook, webhook_id)
    if hook is None:
        raise not_found("Webhook")
    event = SessionLifecycleEvent(
        session_id=uuid.UUID(int=0), event="started", status="active", message="VisionGuard test delivery"
    )
    result = await _dispatcher(request).deliver(hook.url, hook.secret, event, retries=0)
    return WebhookTestOut(
        delivered=result.delivered,
        status_code=result.status_code,
        latency_ms=result.latency_ms,
        error=result.error,
    )
