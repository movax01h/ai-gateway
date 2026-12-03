from lib.context.tool_call import current_tool_call_id, running_tool_call


def test_running_tool_call_sets_the_current_tool_call_only_while_it_runs():
    with running_tool_call("call-1"):
        assert current_tool_call_id.get() == "call-1"

    assert current_tool_call_id.get() is None


def test_running_tool_call_restores_the_outer_tool_call():
    with running_tool_call("call-1"):
        with running_tool_call("call-2"):
            assert current_tool_call_id.get() == "call-2"

        assert current_tool_call_id.get() == "call-1"
