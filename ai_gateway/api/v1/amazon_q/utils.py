from typing import Callable, TypeVar

from fastapi import HTTPException, status
from gitlab_cloud_connector import GitLabUnitPrimitive
from starlette.concurrency import run_in_threadpool

from ai_gateway.integrations.amazon_q.client import (
    AmazonQClient,
    AmazonQClientFactory,
)
from ai_gateway.integrations.amazon_q.errors import AWSException
from lib.context import StarletteUser
from lib.internal_events.client import InternalEventsClient

T = TypeVar("T")


async def run_with_authorized_q_client(
    operation: Callable[[AmazonQClient], T],
    *,
    current_user: StarletteUser,
    internal_event_client: InternalEventsClient,
    amazon_q_client_factory: AmazonQClientFactory,
    role_arn: str,
    internal_event_category: str,
    internal_event_prefix: str = "request",
) -> T:
    """Run `operation` with an Amazon Q client for an authorized user.

    The client factory and the client make blocking HTTP calls to glgo and AWS. They run in a worker thread, so that the
    event loop stays free for other requests.
    """
    if not current_user.can(GitLabUnitPrimitive.AMAZON_Q_INTEGRATION):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Unauthorized to perform action",
        )

    internal_event_client.track_event(
        f"{internal_event_prefix}_{GitLabUnitPrimitive.AMAZON_Q_INTEGRATION}",
        category=internal_event_category,
    )

    def run() -> T:
        q_client = amazon_q_client_factory.get_client(
            current_user=current_user,
            role_arn=role_arn,
        )
        return operation(q_client)

    try:
        return await run_in_threadpool(run)
    except AWSException as e:
        raise e.to_http_exception()
