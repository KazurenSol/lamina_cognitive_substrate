def split_node(graph, node):
    # create a new node variant
    new_node = node + "_ctx"

    if not graph.has_node(new_node):
        graph.add_node(new_node)

    # redirect weakest edge to new node
    outgoing = list(graph.out_edges(node, data=True))
    if not outgoing:
        return node

    weakest = min(outgoing, key=lambda e: e[2]["weight"])
    _, target, _ = weakest

    # remove weak edge and reassign to new node
    graph.remove_edge(node, target)
    graph.add_edge(new_node, target, weight=0.1)

    return new_node


def detect_ambiguity(graph, node, threshold=2):
    if node is None:
        return False
    if node not in graph:
        return False

    outgoing = list(graph.out_edges(node))
    return len(outgoing) >= threshold