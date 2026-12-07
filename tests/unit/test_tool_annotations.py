"""MCP tool annotations (readOnlyHint / destructiveHint) on every tool handler.

Clients act on these hints. Claude Code's plan mode, for example, only runs an
MCP tool without a permission prompt when the tool declares
``readOnlyHint: true``, so a read tool without it prompts on every call, and a
write tool wrongly marked read-only would skip the prompt.

If you add or rename a handler, update ``EXPECTED`` deliberately.
"""

import pytest

from mcp_logseq import tools
from mcp_logseq.server import _WRITE_TOOL_NAMES
from mcp_logseq.tools.base import READ_ONLY, WRITE_ADDITIVE, WRITE_DESTRUCTIVE
from mcp_logseq.vector import index as vector_index

EXPECTED = {
    # Read tools: only Logseq get*/DB.q/datascriptQuery/App.search calls, or
    # (vector) a read-only LanceDB open. sync_vector_db only returns text.
    tools.ListPagesToolHandler: READ_ONLY,
    tools.GetPageContentToolHandler: READ_ONLY,
    tools.GetBlockToolHandler: READ_ONLY,
    tools.SearchToolHandler: READ_ONLY,
    tools.QueryToolHandler: READ_ONLY,
    tools.FindPagesByPropertyToolHandler: READ_ONLY,
    tools.GetPagesFromNamespaceToolHandler: READ_ONLY,
    tools.GetPagesTreeFromNamespaceToolHandler: READ_ONLY,
    tools.GetPageBacklinksToolHandler: READ_ONLY,
    vector_index.VectorSearchToolHandler: READ_ONLY,
    vector_index.VectorDBStatusToolHandler: READ_ONLY,
    vector_index.SyncVectorDBToolHandler: READ_ONLY,
    # Writers that only add content.
    tools.CreatePageToolHandler: WRITE_ADDITIVE,
    tools.InsertNestedBlockToolHandler: WRITE_ADDITIVE,
    # Writers that can overwrite, move or remove existing content.
    tools.UpdatePageToolHandler: WRITE_DESTRUCTIVE,
    tools.UpdateBlockToolHandler: WRITE_DESTRUCTIVE,
    tools.SetBlockPropertiesToolHandler: WRITE_DESTRUCTIVE,
    tools.RenamePageToolHandler: WRITE_DESTRUCTIVE,
    tools.DeletePageToolHandler: WRITE_DESTRUCTIVE,
    tools.DeleteBlockToolHandler: WRITE_DESTRUCTIVE,
}


def _all_handler_classes():
    seen, stack = set(), list(tools.ToolHandler.__subclasses__())
    while stack:
        cls = stack.pop()
        if cls not in seen:
            seen.add(cls)
            stack.extend(cls.__subclasses__())
    # Only the package's own handlers; test stubs subclass ToolHandler too.
    return {c for c in seen if c.__module__.startswith("mcp_logseq.")}


def _tool_name(cls) -> str:
    # Vector handlers take a VectorConfig; __init__ only stores it.
    handler = cls(None) if cls.__module__ == vector_index.__name__ else cls()
    return handler.name


def test_every_handler_has_an_expected_annotation():
    assert _all_handler_classes() == set(EXPECTED)


@pytest.mark.parametrize("cls", list(EXPECTED), ids=lambda c: c.__name__)
def test_handler_declares_expected_annotation(cls):
    assert cls.annotations == EXPECTED[cls]


def test_read_only_split_matches_write_tool_registry():
    """A tool is read-only exactly when the server keeps it under --read-only."""
    for cls, ann in EXPECTED.items():
        name = _tool_name(cls)
        assert ann.read_only_hint is (name not in _WRITE_TOOL_NAMES), name


def test_describe_attaches_annotations_with_wire_names():
    tool = tools.GetPageContentToolHandler().describe()
    wire = tool.model_dump(by_alias=True, exclude_none=True)
    assert wire["annotations"] == {"readOnlyHint": True}

    tool = tools.DeletePageToolHandler().describe()
    wire = tool.model_dump(by_alias=True, exclude_none=True)
    assert wire["annotations"] == {"readOnlyHint": False, "destructiveHint": True}


def test_describe_keeps_an_annotation_the_tool_sets_itself():
    from mcp.types import Tool, ToolAnnotations

    own = ToolAnnotations(read_only_hint=False, destructive_hint=True, title="custom")

    class Custom(tools.ToolHandler):
        annotations = READ_ONLY

        def __init__(self):
            super().__init__("custom")

        def get_tool_description(self):
            return Tool(name=self.name, input_schema={"type": "object"}, annotations=own)

    assert Custom().describe().annotations == own
