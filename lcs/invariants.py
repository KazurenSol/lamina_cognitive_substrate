def assert_anchor_from_field(snapshot, anchor_id, memory):
    # anchor must exist because of field observation
    assert anchor_id in memory.anchors, "Anchor not derived from field"

def assert_graph_from_anchors(prev, curr, graph):
    if prev is None:
        return
    # graph edge must only exist between observed anchors
    assert graph.graph.has_node(prev), "Prev node missing in graph"
    assert graph.graph.has_node(curr), "Curr node missing in graph"

def assert_composite_has_pos_ctx(comp, graph):
    if comp is None:
        return

    assert graph.graph.has_node(comp), f"Composite node {comp} missing in graph"
    assert "pos_ctx" in graph.graph.nodes[comp], f"Composite {comp} missing pos_ctx"