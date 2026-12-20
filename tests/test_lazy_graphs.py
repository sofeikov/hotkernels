"""Tests of the prototype's graph tools: the recording mode, the graph as an object, and the page.

They hold what docs/lazy-recording-design.md and docs/lazy-graph-page-design.md
say. The drawing itself runs in a browser and is not tested here. Run with
`uv run --group dev pytest tests/test_lazy_graphs.py`.
"""
from __future__ import annotations

import json
import sys
import weakref

import numpy
import pytest

from prototypes.lazy import LazyArray, array, fuse, gather, get_lazy, graph, record, record_graphs, view
from prototypes.lazy.record import BLOCK, CALL, EARLIER, INPUT, LINE, LINES, OPERATION, REPEAT, REST, STEP

lazy = get_lazy()

# Steps of the loops in these tests: enough for a repeat, and for one that is too long to list.
FEW_STEPS, MANY_STEPS = 4, 30


def scaled(x: LazyArray, factor: float) -> LazyArray:
    """Multiply and shift an array: two operations on one line, inside a function.

    Args:
        x: A lazy array.
        factor: What to multiply by.

    Returns:
        A pending lazy array.
    """
    return x * factor + 1


def kinds(group: record.Group) -> list[str]:
    """List the kinds of a group's members.

    Args:
        group: A group.

    Returns:
        "op" for an operation and the group's kind for a group, in order.
    """
    return ["op" if isinstance(child, int) else child.kind for child in group.children]


def operations(recorded: record.Graph) -> list[record.GraphNode]:
    """Return a graph's operations.

    Args:
        recorded: A graph.

    Returns:
        Its nodes of kind OPERATION, in order.
    """
    return [node for node in recorded.nodes if node.kind == OPERATION]


def test_one_graph_per_computation_with_what_triggered_it():
    """A gather, a call made at once, a write and what is left pending each give one graph, in order, with their lines."""
    first = sys._getframe().f_lineno + 2
    with record_graphs() as recording:
        x = lazy.arange(6.0)
        y = x * 2 + 1
        y.gather()
        top = numpy.argsort(y - 3)
        z = lazy.asarray(numpy.zeros(6))
        late = y / 4
        z[0] = 1.0
        left = z + late
    assert [(each.trigger, each.call) for each in recording.graphs] == [
        (graph.GATHER, "gather"), (graph.AT_ONCE, "np.argsort"), (graph.WRITE, "x[index] = v"),
        (graph.PENDING, "still pending when the block ended")]
    assert [each.index for each in recording.graphs] == [0, 1, 2, 3]
    lines = [first + offset for offset in (2, 3, 6)]
    assert [each.where for each in recording.graphs[:3]] == [f"test_lazy_graphs.py:{line}" for line in lines]
    assert recording.graphs[0].code == "y.gather()"
    assert [[node.name for node in operations(each)] for each in recording.graphs] == [
        ["multiply", "add"], ["subtract"], ["divide"], ["add"]]
    assert recording.dropped == 0 and graph.observer is None
    assert type(top) is LazyArray and left._node.pending


def test_a_value_needed_without_gather_is_a_graph_of_its_own():
    """float() computes what it needs; an array handed to NumPy takes everything pending with it. Both are recorded."""
    with record_graphs() as recording:
        x = lazy.arange(4.0)
        other = x * 3
        total = float((x + 1).sum())
        handed = numpy.asarray(x * 2)
    assert total == 10.0 and handed.tolist() == [0.0, 2.0, 4.0, 6.0] and not other._node.pending
    assert [(each.trigger, each.call) for each in recording.graphs] == [
        (graph.NEEDED, "float()"), (graph.NEEDED, "Conversion to an ndarray")]
    assert [[node.name for node in operations(each)] for each in recording.graphs] == [["add", "sum"], ["multiply", "multiply"]]


def test_a_loop_that_writes_in_place_is_one_graph():
    """Updates in place of an array the layer made are nodes: fifty steps of a loop are computed as one graph."""
    with record_graphs() as recording:
        w = lazy.zeros(3)
        total = lazy.zeros(3)
        for _ in range(50):
            step = 0.1 * (w - 1)
            w -= step
            total += step * step
            total[0] = 0.0
        gather(w, total)
    assert [(each.trigger, len(operations(each))) for each in recording.graphs] == [(graph.GATHER, 50 * 6)]
    written = [node for node in operations(recording.graphs[0]) if node.category == "write"]
    assert len(written) == 150 and {node.name for node in written} == {"x -= y", "x += y", "setitem"}
    assert recording.report().writes == () and kinds(recording.graphs[0].groups) == [REPEAT]


def test_a_node_is_plain_data_and_says_where_it_came_from():
    """Operations carry their line, code, operands and arguments as written; inputs say what made them."""
    weights = numpy.arange(3.0)
    line = sys._getframe().f_lineno + 3
    with record_graphs() as recording:
        x = lazy.ones((2, 3), dtype=numpy.float32)
        total = (x * 2.0 @ weights).sum(axis=0)
        index = numpy.argsort(total)
        picked = total + index
        picked.gather()
    made, later = recording.graphs[0], recording.graphs[1]
    by_name = {node.name: node for node in made.nodes}
    assert set(by_name) == {"np.ones", "ndarray", "multiply", "matmul", "sum"}
    assert (by_name["np.ones"].kind, by_name["np.ones"].category, by_name["ndarray"].kind) == (INPUT, record.ARRAY, INPUT)
    assert by_name["ndarray"].id < 0 and by_name["ndarray"].shape == (3,) and by_name["ndarray"].nbytes == 24
    multiply, matmul, total_node = by_name["multiply"], by_name["matmul"], by_name["sum"]
    assert (multiply.dtype, multiply.shape, multiply.nbytes, multiply.category) == ("float32", (2, 3), 24, "elementwise")
    assert multiply.arguments == (by_name["np.ones"].id, "2.0") and multiply.operands == (by_name["np.ones"].id,)
    assert matmul.operands == (multiply.id, by_name["ndarray"].id) and matmul.category == "matmul"
    assert total_node.arguments == (matmul.id, "axis=0") and total_node.category == "reduction"
    assert total_node.where == f"test_lazy_graphs.py:{line}" and total_node.code == "total = (x * 2.0 @ weights).sum(axis=0)"
    assert made.outputs == (total_node.id,) and all(node.state == record.COMPUTED for node in made.nodes)
    read = {node.name: node for node in later.nodes if node.kind != OPERATION}
    assert (read["sum"].kind, read["sum"].graph, read["sum"].operands) == (EARLIER, 0, ())
    assert (read["np.argsort"].kind, read["np.argsort"].category) == (INPUT, graph.AT_ONCE)
    json.dumps(recording.to_dict())
    with record_graphs() as elements:
        (lazy.arange(4.0)[2] * 2.0).gather()
    # One element of an array that has its values is read without a node: it is an input of what reads it.
    assert len(elements.graphs) == 1 and [node.name for node in elements.graphs[0].nodes] == ["x[index]", "multiply"]
    element = elements.graphs[0].nodes[0]
    assert (element.kind, element.category, element.shape, element.dtype) == (INPUT, record.ARRAY, (), "float64")


def test_groups_follow_lines_calls_and_loops():
    """Operations of one line are a LINE, of one call a CALL, and alike runs that follow each other a REPEAT."""
    with record_graphs() as recording:
        x = lazy.arange(4.0)
        y = scaled(x, 2.0)
        for _ in range(FEW_STEPS):
            y = y - 0.1 * y
            y = scaled(y, 0.5)
        y.gather()
    root = recording.graphs[0].groups
    assert (root.kind, root.operations, kinds(root)) == (BLOCK, 2 + 4 * FEW_STEPS, [CALL, REPEAT])
    call, loop = root.children
    assert (call.label, call.code, call.operations) == ("scaled()", "y = scaled(x, 2.0)", 2)
    assert kinds(call) == [LINE] and call.children[0].label == "return x * factor + 1"
    assert (loop.label, loop.repeats, loop.operations) == (f"× {FEW_STEPS}", FEW_STEPS, 4 * FEW_STEPS)
    assert kinds(loop) == [STEP] * FEW_STEPS and loop.children[2].label == f"step 3 of {FEW_STEPS}"
    assert kinds(loop.children[0]) == [LINE, CALL] and len({step.signature for step in loop.children}) == 1
    assert loop.lines[1] - loop.lines[0] == 1 and loop.where.startswith("test_lazy_graphs.py:")


def test_a_long_loop_lists_its_ends_and_holds_the_rest():
    """A repeat of many steps shows its first two and its last, with the others in one group."""
    with record_graphs() as recording:
        w = lazy.zeros(3)
        for _ in range(MANY_STEPS):
            w = w - 0.1 * (w * 2)
        w.gather()
    loop = recording.graphs[0].groups.children[0]
    assert (loop.kind, loop.repeats) == (REPEAT, MANY_STEPS)
    assert kinds(loop) == [STEP, STEP, REST, STEP] and loop.code == "w = w - 0.1 * (w * 2)"
    rest = loop.children[2]
    assert rest.label == f"steps 3 to {MANY_STEPS - 1}" and rest.operations == 3 * (MANY_STEPS - 3)
    assert len(rest.children) == MANY_STEPS - 3 and loop.operations == 3 * MANY_STEPS


def long_function(x: LazyArray) -> LazyArray:
    """Twenty lines that are not alike, each of two operations: more members than a group shows at once.

    Args:
        x: A lazy array.

    Returns:
        A pending lazy array.
    """
    x = x * 1.5 + 1
    x = x * 2.5 - 2
    x = x / 3.5 + 3
    x = x / 4.5 - 4
    x = x * 5.5 + 5
    x = x * 6.5 - 6
    x = x / 7.5 + 7
    x = x / 8.5 - 8
    x = x * 9.5 + 9
    x = x * 10.5 - 10
    x = x / 11.5 + 11
    x = x / 12.5 - 12
    x = x * 13.5 + 13
    x = x * 14.5 - 14
    x = x / 15.5 + 15
    x = x / 16.5 - 16
    x = x * 17.5 + 17
    x = x * 18.5 - 18
    x = x / 19.5 + 19
    x = x / 20.5 - 20
    return x


def test_a_long_call_is_cut_into_stretches_of_lines():
    """A call that wrote more than sixteen members has them in groups of eight lines that follow each other."""
    with record_graphs() as recording:
        long_function(lazy.arange(4.0)).gather()
    call = recording.graphs[0].groups.children[0]
    assert (call.kind, call.operations, kinds(call)) == (CALL, 40, [LINES, LINES, LINES])
    first, last = call.children[0], call.children[2]
    assert kinds(first) == [LINE] * record.BLOCK_MEMBERS and kinds(last) == [LINE] * 4
    assert first.label == f"lines {first.lines[0]} to {first.lines[1]}" and first.lines[1] - first.lines[0] == 7
    assert first.lines[1] + 1 == call.children[1].lines[0]


def test_a_generator_expression_is_a_line_of_its_function():
    """Operations written inside a generator expression belong to the function it stands in, not to a call."""
    with record_graphs() as recording:
        x = lazy.arange(6.0)
        halves = tuple(x[start:start + 3] * 2 for start in (0, 3))
        gather(*halves)
    root = recording.graphs[0].groups
    assert kinds(root) == [LINE] and root.children[0].operations == 4


def test_graphs_that_are_alike_share_a_signature():
    """A loop that gathers at every step gives one graph per step, alike from the second on."""
    with record_graphs() as recording:
        w = lazy.zeros(3)
        for _ in range(FEW_STEPS):
            w = w - 0.1 * (w * 2)
            w.gather()
    signatures = [each.signature for each in recording.graphs]
    assert len(recording.graphs) == FEW_STEPS and len(set(signatures[1:])) == 1 and signatures[0] != signatures[1]
    assert [node.kind for node in recording.graphs[1].nodes if node.kind != OPERATION] == [EARLIER]


def test_recording_changes_no_result_and_keeps_no_array():
    """A recorded program gives the bits it gives unrecorded, and its graphs survive the arrays."""
    data = numpy.random.default_rng(0).standard_normal((50, 4))

    def program(np):
        """Standardise the columns and take a product; a few operations of each kind."""
        x = np.asarray(data)
        x = (x - x.mean(axis=0)) / x.std(axis=0)
        return (x.T @ x).sum()

    expected = program(numpy)
    with record_graphs() as recording:
        got = program(lazy).gather()
    assert type(got) is type(expected) and got.tobytes() == expected.tobytes()
    del got
    assert sum(len(operations(each)) for each in recording.graphs) == 7
    assert recording._stack == [] and recording._base is None


def test_a_failure_is_recorded_as_failed():
    """A node whose computation raises is in the graph with the state "failed"."""
    with record_graphs() as recording, numpy.errstate(over="raise"):
        big = lazy.array([1e308]) * 10
        with pytest.raises(FloatingPointError):
            big.gather()
    assert [node.state for node in operations(recording.graphs[0])] == [record.FAILED]


def test_dropped_work_is_counted_and_only_one_recording_runs():
    """Operations written and dropped without being computed are counted; a second recording is refused."""
    with record_graphs() as recording:
        unused = lazy.arange(3.0) * 2
        del unused
        with pytest.raises(RuntimeError):
            with record_graphs():
                pass
    assert recording.graphs == [] and recording.dropped == 1


def test_the_pending_graph_of_one_array():
    """x.graph() gives what is pending under x as an object and computes nothing; outside a recording too."""
    x = lazy.arange(4.0)
    y = (x * 2).sum()
    pending = y.graph()
    assert (pending.index, pending.trigger) == (record.NO_INDEX, graph.PENDING) and y._node.pending
    assert [(node.kind, node.name, node.state) for node in pending.nodes] == [
        (INPUT, "array", record.COMPUTED), (OPERATION, "multiply", record.PENDING), (OPERATION, "sum", record.PENDING)]
    assert pending.outputs == (pending.nodes[-1].id,) and pending.groups.label == record.PENDING_LABEL
    assert json.loads(pending.to_json())["nodes"][1]["name"] == "multiply"
    y.gather()
    done = y.graph()
    assert [(node.kind, node.state) for node in done.nodes] == [(INPUT, record.COMPUTED)] and done.groups.operations == 0


def test_a_recording_keeps_what_was_computed_unasked_by_line():
    """A recording has its own count of eager calls, writes and values needed, and reports them."""
    with record_graphs() as recording:
        x = lazy.asarray(numpy.arange(4.0))
        for _ in range(2):
            numpy.argsort(x + 1)
        x[0] = float(x.sum())
    found = recording.report()
    assert [(row.call, row.count) for row in found.eager] == [("np.argsort", 2)]
    assert [row.call for row in found.writes] == ["x[index] = v"] and [row.call for row in found.needed] == ["float()"]
    events = recording.to_dict()["events"]
    assert events[0] == {"kind": graph.AT_ONCE, "call": "np.argsort", "where": events[0]["where"],
                         "code": "numpy.argsort(x + 1)", "count": 2}
    assert events[0]["where"].startswith("test_lazy_graphs.py:")


def page_data(text: str) -> dict:
    """Read the data a page carries.

    Args:
        text: The page's HTML.

    Returns:
        The JSON of its data element.
    """
    return json.loads(text.split('<script id="data" type="application/json">')[1].split("</script>")[0])


def test_a_page_carries_as_much_code_as_it_is_told_to():
    """Whole files by default; only the lines that did something; or no code at all."""
    with record_graphs() as recording:
        x = lazy.arange(3.0)
        y = x * 2 + 1   # a line that is unmistakably this one
        numpy.argsort(y)
    marker = "a line that is unmistakably this one"
    whole = page_data(recording.page())
    mine = next(source for source in whole["sources"] if source["file"] == "test_lazy_graphs.py")
    assert len(mine["text"]) > 200 and mine["text"]["1"].startswith('"""Tests of the prototype')
    lines = page_data(recording.page(source=record.WRITTEN_LINES))
    mine = next(source for source in lines["sources"] if source["file"] == "test_lazy_graphs.py")
    assert len(mine["text"]) == 3 and sum(marker in line for line in mine["text"].values()) == 1
    bare = recording.page(source=record.NO_SOURCE)
    assert marker not in bare and "numpy.argsort(y)" not in bare and page_data(bare)["sources"] == []
    assert page_data(bare)["graphs"][0]["nodes"][1]["where"].startswith("test_lazy_graphs.py:")
    assert record_graphs(source=record.NO_SOURCE).source == record.NO_SOURCE


def test_the_page_holds_the_graphs_and_survives_code_that_ends_a_script(tmp_path):
    """The page is one file: the graphs as JSON, the layout library by URL, and no way for a line of code to break out."""
    target = tmp_path / "graphs.html"
    with record_graphs(target) as recording:
        x = lazy.arange(3.0)
        y = x * 2  # </script><b>
        y.gather()
    text = target.read_text()
    assert text == recording.page() and text.count("</script>") == 3 and view.LAYOUT_LIBRARY_URL in text
    embedded = text.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    data = json.loads(embedded)
    assert data["fold_above"] == record.FOLD_ABOVE and len(data["graphs"]) == 1 and data["events"] == []
    assert data["graphs"][0]["nodes"][1]["code"] == "y = x * 2  # </script><b>"
    assert data["graphs"][0]["groups"]["children"] == [data["graphs"][0]["nodes"][1]["id"]]
    assert recording._repr_html_().startswith("<iframe srcdoc=") and "<b>" not in recording._repr_html_().split("srcdoc=")[1][:200]


@pytest.fixture
def fusion_on():
    """Enable fusion for one test and restore its prior state afterwards."""
    was_enabled = fuse.is_enabled()
    if not was_enabled:
        assert fuse.enable(install=False)
    fuse._flagged.clear()
    try:
        yield
    finally:
        fuse._flagged.clear()
        if not was_enabled:
            fuse.disable()


# Large enough to exceed `fuse.AT_ONCE_BELOW` (`32,768`).
FUSION_N = 40_000


def test_recording_with_fusion_captures_ran_groups_and_unfused_reasons(fusion_on):
    """A fused computation records its FusedGroups, kernels, inner intermediates and unfused explanations."""
    rng = numpy.random.default_rng(1)
    a_raw, b_raw, c_raw = rng.standard_normal(FUSION_N), rng.standard_normal(FUSION_N), rng.standard_normal(FUSION_N)
    with record_graphs() as recording:
        a, b, c = lazy.asarray(a_raw), lazy.asarray(b_raw), lazy.asarray(c_raw)
        shared = a + b
        out1 = shared ** 2 + c
        out2 = lazy.exp(shared * 3.0 - c)
        gather(out1, out2)
    assert recording.fusion.enabled and recording.fusion.at_once_below == fuse.AT_ONCE_BELOW
    (recorded,) = recording.graphs
    assert recorded.fusion_enabled and len(recorded.fusion) == 2
    by_id = {node.id: node for node in recorded.nodes}
    assert all(group.status == fuse.STATUS_RAN and group.kind == fuse.KIND_PROGRAM for group in recorded.fusion)
    assert all(group.kernels and group.inner for group in recorded.fusion)
    assert all(group.root in group.members and set(group.inner).issubset(group.members) for group in recorded.fusion)
    assert any("square" in names for names in recorded.laws.values())
    unfused_by_name = {by_id[node_id].name: reason for node_id, reason in recorded.unfused.items()}
    assert "read by 2 operations" in unfused_by_name["add"]
    assert "exp" in unfused_by_name["exp"]
    data = page_data(recording.page())
    assert data["fusion"]["enabled"] is True and len(data["graphs"][0]["fusion"]) == 2
    assert data["graphs"][0]["fusion_enabled"] is True and data["graphs"][0]["unfused"] and data["graphs"][0]["laws"]


def test_recording_captures_given_up_groups_and_distinct_signatures(fusion_on):
    """Given-up groups record their reason and planned kernels, and do not collapse with clean runs."""
    rng = numpy.random.default_rng(2)
    x_raw = rng.standard_normal(FUSION_N)
    good_d = rng.uniform(0.5, 2.0, FUSION_N)
    bad_d = good_d.copy()
    bad_d[5] = 0.0

    def step(denom):
        """Run one expression whose division may raise a watched divide-by-zero."""
        with numpy.errstate(divide="warn"):
            return ((lazy.asarray(x_raw) * 2.0 + 1.0) / lazy.asarray(denom)).gather()

    with record_graphs() as recording:
        step(good_d)
        step(bad_d)
        # Strided slices with too few operations for the copies they need.
        s1 = lazy.asarray(rng.standard_normal(FUSION_N * 2)[::2])
        s2 = lazy.asarray(rng.standard_normal(FUSION_N * 2)[::2])
        (s1 * 2.0 + s2).gather()
        # Short-row sum on a Fortran-ordered (non-C-order) array is declined for array layout.
        col_major = numpy.asfortranarray(rng.standard_normal((FUSION_N, 3)))
        lazy.sum(lazy.asarray(col_major) + 0.0, axis=-1).gather()

    clean, flagged, copies, layout = recording.graphs
    assert clean.fusion[0].status == fuse.STATUS_RAN
    assert flagged.fusion[0].status == fuse.STATUS_GIVEN_UP and flagged.fusion[0].reason == fuse.REASON_EXCEPTION
    assert flagged.fusion[0].kernels
    assert clean.signature != flagged.signature
    assert copies.fusion[0].status == fuse.STATUS_GIVEN_UP and copies.fusion[0].reason == fuse.REASON_COPIES
    assert layout.fusion[-1].status == fuse.STATUS_GIVEN_UP and layout.fusion[-1].reason == fuse.REASON_LAYOUT


def test_pending_graph_preview_plans_without_computing_or_mutating(fusion_on):
    """`x.graph()` and end-of-block pending graphs preview fusion without mutating nodes or STATS."""
    rng = numpy.random.default_rng(3)
    a_raw, b_raw, c_raw = rng.standard_normal(FUSION_N), rng.standard_normal(FUSION_N), rng.standard_normal(FUSION_N)
    a, b, c = lazy.asarray(a_raw), lazy.asarray(b_raw), lazy.asarray(c_raw)
    pending = (a * 2.0 + b) * c - 1.0
    before_plans = fuse.STATS.plans
    before_op, before_args = pending._node.operation, pending._node.args

    preview = pending.graph()
    assert pending._node.pending
    assert pending._node.operation is before_op and pending._node.args == before_args
    assert fuse.STATS.plans == before_plans
    assert preview.fusion_enabled and len(preview.fusion) == 1
    assert preview.fusion[0].status == fuse.STATUS_PLANNED and len(preview.fusion[0].members) == 4

    # Gathering afterwards still fuses normally and matches NumPy bit for bit.
    expected = (a_raw * 2.0 + b_raw) * c_raw - 1.0
    got = pending.gather()
    assert got.tobytes() == expected.tobytes()

    # End-of-block pending graph also gets a planned fusion preview.
    with record_graphs() as recording:
        still = (lazy.asarray(a_raw) + 0.5 * lazy.asarray(b_raw)) * lazy.asarray(c_raw)
    assert still._node.pending
    (last,) = recording.graphs
    assert last.trigger == graph.PENDING and len(last.fusion) == 1 and last.fusion[0].status == fuse.STATUS_PLANNED


def test_small_array_recording_with_fusion_reports_at_once_counts(fusion_on):
    """When fusion is on and arrays stay below AT_ONCE_BELOW, the C core bypasses the graph and counts them."""
    with record_graphs() as recording:
        x = lazy.arange(16.0)
        for _ in range(5):
            x = x * 2.0 + 1.0
        x.gather()
    assert recording.fusion.enabled is True
    assert recording.fusion.at_once_below == fuse.AT_ONCE_BELOW
    data = page_data(recording.page())
    assert data["fusion"]["enabled"] is True
    if array.core_in_use():
        assert recording.graphs == []
        assert recording.fusion.small_calls >= 10
        assert data["graphs"] == [] and data["fusion"]["small_calls"] >= 10
    else:
        assert len(recording.graphs) == 1 and recording.graphs[0].fusion == ()
        assert all("fewer than" in reason for reason in recording.graphs[0].unfused.values())


def test_fusion_recording_keeps_no_live_node_alive(fusion_on):
    """Recording fusion outcomes stores plain node IDs only and never retains intermediate Nodes."""
    rng = numpy.random.default_rng(4)
    a_raw, b_raw = rng.standard_normal(FUSION_N), rng.standard_normal(FUSION_N)
    with record_graphs() as recording:
        a, b = lazy.asarray(a_raw), lazy.asarray(b_raw)
        mid = a * 2.0
        ref = weakref.ref(mid._node)
        out = mid + b
        del mid
        out.gather()
    assert ref() is None
    assert len(recording.graphs) == 1 and recording.graphs[0].fusion[0].status == fuse.STATUS_RAN


def test_recording_captures_replanned_pending_mask_fused_group(fusion_on):
    """Graph recording captures fused groups planned after a pending mask selection resolves, keeping no Node alive."""
    rng = numpy.random.default_rng(5)
    n = FUSION_N * 3  # Half selected (~1.5 * FUSION_N) stays well above MIN_ELEMENTS.
    a_raw, b_raw, c_raw = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)
    with record_graphs() as recording:
        a, b, c = lazy.asarray(a_raw) + 0.0, lazy.asarray(b_raw), lazy.asarray(c_raw)
        m = a < 0.0
        assert m._node.pending
        mid = a[m] * 0.5
        ref = weakref.ref(mid._node)
        out = mid + b[m] * c[m]
        del mid
        got = out.gather()
    want = a_raw[a_raw < 0.0] * 0.5 + b_raw[a_raw < 0.0] * c_raw[a_raw < 0.0]
    assert got.tobytes() == want.tobytes()
    assert ref() is None
    assert len(recording.graphs) == 1
    groups = recording.graphs[0].fusion
    program_groups = [group for group in groups if group.kind == fuse.KIND_PROGRAM]
    assert len(program_groups) == 1
    assert program_groups[0].status == fuse.STATUS_RAN and len(program_groups[0].members) == 3 and program_groups[0].kernels
    assert any(group.kind == fuse.KIND_BITMASK and group.status == fuse.STATUS_RAN for group in groups)
