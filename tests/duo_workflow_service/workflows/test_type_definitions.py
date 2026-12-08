# pylint: disable=unused-variable
import asyncio
from typing import TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from contract.contract_pb2 import OsInformationContext as OsInformationContextProto
from contract.contract_pb2 import (
    ShellInformationContext as ShellInformationContextProto,
)
from duo_workflow_service.workflows.type_definitions import (
    AIO_CANCEL_STOP_WORKFLOW_REQUEST,
    OsInformationContext,
    ShellInformationContext,
    cancel_message,
)


class TestContextContract:
    """Test that Pydantic model fields match protobuf generated class fields."""

    def test_os_information_context(self):
        pydantic_fields = OsInformationContext.model_fields.keys()

        proto_fields = [
            field.name for field in OsInformationContextProto.DESCRIPTOR.fields
        ]

        # Verify that they have the same field names
        assert len(pydantic_fields) == len(proto_fields)
        assert set(pydantic_fields) == set(proto_fields)

        # Verify that the fields have the same type
        test_data = {"platform": "Linux", "architecture": "x86_64"}

        # Create instances
        pydantic_instance = OsInformationContext(**test_data)
        proto_instance = OsInformationContextProto(**test_data)

        # Verify each field can hold the same type of data
        for field_name, field_info in OsInformationContext.model_fields.items():
            # Check field exists in proto
            assert hasattr(proto_instance, field_name)

            # Get values from both instances
            pydantic_value = getattr(pydantic_instance, field_name)
            proto_value = getattr(proto_instance, field_name)

            # Check types match
            assert type(pydantic_value) is type(proto_value)

    def test_shell_information_context(self):
        pydantic_fields = ShellInformationContext.model_fields.keys()

        proto_fields = [
            field.name for field in ShellInformationContextProto.DESCRIPTOR.fields
        ]

        # Verify that they have the same field names
        assert len(pydantic_fields) == len(proto_fields)
        assert set(pydantic_fields) == set(proto_fields)

        # Verify that the fields have the same type
        test_data = {
            "shell_name": "bash",
            "shell_type": "unix",
            "shell_variant": "5.1.8",
            "shell_environment": "native",
            "ssh_session": False,
            "cwd": "/home/user/project",
        }

        # Create instances
        pydantic_instance = ShellInformationContext(**test_data)
        proto_instance = ShellInformationContextProto(**test_data)

        # Verify each field can hold the same type of data
        for field_name, field_info in ShellInformationContext.model_fields.items():
            # Check field exists in proto
            assert hasattr(proto_instance, field_name)

            # Get values from both instances
            pydantic_value = getattr(pydantic_instance, field_name)
            proto_value = getattr(proto_instance, field_name)

            # Check types match
            assert type(pydantic_value) is type(proto_value)


class TestCancelMessage:
    """`cancel_message` reads the message a task was cancelled with, also after LangGraph appended its exit task."""

    @pytest.mark.parametrize(
        "exc,expected",
        [
            (
                asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST),
                AIO_CANCEL_STOP_WORKFLOW_REQUEST,
            ),
            (
                asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST, object()),
                AIO_CANCEL_STOP_WORKFLOW_REQUEST,
            ),
            (asyncio.CancelledError(), None),
            (asyncio.CancelledError(None), None),
            (RuntimeError(AIO_CANCEL_STOP_WORKFLOW_REQUEST), None),
            (None, None),
        ],
        ids=[
            "plain",
            "with_exit_task",
            "no_message",
            "none_message",
            "not_a_cancellation",
            "no_exception",
        ],
    )
    def test_reads_the_first_argument_of_a_cancellation(self, exc, expected):
        assert cancel_message(exc) == expected

    @pytest.mark.asyncio
    async def test_a_cancellation_while_langgraph_unwinds_keeps_its_message(self):
        """The real case: the stop lands while LangGraph's loop waits for the saver on its way out."""
        ran = asyncio.Event()
        saving = asyncio.Event()

        class SlowSaver(InMemorySaver):
            async def aput(self, *args, **kwargs):
                if ran.is_set():
                    saving.set()
                    await asyncio.sleep(0.2)
                return super().put(*args, **kwargs)

        class State(TypedDict):
            x: int

        graph = StateGraph(State)

        def step(state):
            ran.set()
            return {"x": 1}

        graph.add_node("step", step)
        graph.add_edge(START, "step")
        graph.add_edge("step", END)
        compiled = graph.compile(checkpointer=SlowSaver())

        async def run():
            async for _ in compiled.astream(
                {"x": 0}, {"configurable": {"thread_id": "t"}}
            ):
                pass

        task = asyncio.create_task(run())
        await saving.wait()
        task.cancel(AIO_CANCEL_STOP_WORKFLOW_REQUEST)
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await task

        assert str(cancelled.value) != AIO_CANCEL_STOP_WORKFLOW_REQUEST
        assert cancel_message(cancelled.value) == AIO_CANCEL_STOP_WORKFLOW_REQUEST
