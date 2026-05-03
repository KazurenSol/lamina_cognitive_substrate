import numpy as np
from lcs import anchors
from lcs.field import Field2D
from lcs.anchors import AnchorMemory
from lcs.debug import print_anchor_stats
from lcs.graph import CognitiveGraph
from lcs.visualize import FieldVisualizer
from lcs.error import prediction_error
from lcs.graph_vis import GraphVisualizer
from lcs.latent import detect_ambiguity
from lcs.latent import split_node
from lcs.debug import print_composites
from lcs.anchors import AnchorMemory, CompositeAnchorMemory
from lcs.invariants import (
    assert_anchor_from_field,
    assert_graph_from_anchors,
    assert_composite_has_pos_ctx,
)

DEV_VIS = True  # toggle visualization here
DEV_GRAPH = True  # toggle graph visualization here


def pattern_a():
    p = np.zeros((8, 8))
    p[1:3, 1:3] = 1
    return p


def pattern_b():
    p = np.zeros((8, 8))
    p[1:3, 5:7] = 1
    return p


def pattern_c():
    p = np.zeros((8, 8))
    p[5:7, 3:5] = 1
    return p


def run():
    field = Field2D(8, 8)
    memory = AnchorMemory()
    comp_mem = CompositeAnchorMemory()
    graph = CognitiveGraph()

    vis = FieldVisualizer(enabled=DEV_VIS)
    gvis = GraphVisualizer(enabled=DEV_GRAPH)

    def make_scene(*patterns):
        scene = np.zeros((8, 8))
        for p in patterns:
            scene = np.maximum(scene, p)
        return scene

    sequence = [
        make_scene(pattern_a()),
        make_scene(pattern_b()),
        make_scene(pattern_c()),
        make_scene(pattern_a(), pattern_b()),
        make_scene(pattern_b(), pattern_c()),
        make_scene(pattern_a(), pattern_c()),
    ]

    prev_comp = None

    for epoch in range(10):
        print(f"\nEPOCH {epoch}")

        for pattern in sequence:
            field.inject_pattern(pattern)

            for _ in range(3):
                field.tick()
                vis.update(field.snapshot())
                gvis.update(graph.graph)

            snapshot = field.snapshot()
            anchors = memory.observe(snapshot)
            vis.update(snapshot, anchor_ids=anchors, anchor_memory=memory)

            for a in anchors:
                assert_anchor_from_field(snapshot, a, memory)

            comp = comp_mem.observe(anchors, memory)

            if comp is not None:
                full_key = comp_mem.id_index.get(comp)
                if full_key is not None:
                    data = comp_mem.composites[full_key]
                    graph.set_node_pos_ctx(comp, data.get("pos_ctx"))
                    graph.graph.nodes[comp]["shape"] = data.get("shape")
                    graph.graph.nodes[comp]["relations"] = data.get("relations")
                    assert_composite_has_pos_ctx(comp, graph)

            prediction = graph.predict_next(prev_comp) if prev_comp is not None else None

            if prev_comp is not None and comp is not None:
                correct = prediction == comp
                graph.observe_transition(prev_comp, comp, correct=correct)

            if comp is not None and not graph.graph.has_node(comp):
                graph.graph.add_node(comp)

            if prev_comp is not None and comp is not None:
                assert_graph_from_anchors(prev_comp, comp, graph)

            if comp is not None:
                outgoing = list(graph.graph.out_edges(comp, data=True))
                if len(outgoing) > 1:
                    print(f"\n[AMBIGUITY @ {comp}]")
                    for u, v, d in sorted(outgoing, key=lambda e: -e[2]["weight"]):
                        print(f"  {u} -> {v}  w={d['weight']:.2f}")

                if detect_ambiguity(graph.graph, comp):
                    print(f"[LATENT] splitting node {comp}")
                    new_comp = split_node(graph.graph, comp)
                    print(f"[LATENT] created context node {new_comp}")
                    comp = new_comp

            error = prediction_error(prediction, comp)
            print(f"anchors={anchors} comp={comp} predicts={prediction} error={error}")

            if comp is not None:
                prev_comp = comp

    print_anchor_stats(memory)
    print_composites(comp_mem)

    vis.close()
    gvis.close()

if __name__ == "__main__":
    run()