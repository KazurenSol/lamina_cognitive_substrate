# Edit file: lcs/graph.py

import networkx as nx

class CognitiveGraph:
    def __init__(self, lr: float = 1.0, decay: float = 0.5):
        self.graph = nx.DiGraph()
        self.lr = lr
        self.decay = decay

    def observe_transition(self, source: str, target: str, correct: bool = True) -> None:
        if not self.graph.has_node(source):
            self.graph.add_node(source)

        if not self.graph.has_node(target):
            self.graph.add_node(target)

        if not self.graph.has_edge(source, target):
            self.graph.add_edge(source, target, weight=0.0)

        if correct:
            self.graph[source][target]["weight"] += self.lr
        else:
            self.graph[source][target]["weight"] *= self.decay

    def predict_next(self, source: str):
        if source not in self.graph:
            return None

        outgoing = list(self.graph.out_edges(source, data=True))
        if not outgoing:
            return None

        best = max(outgoing, key=lambda e: e[2]["weight"])
        return best[1]
    
    def observe_step(self, prev_set, curr_set, correct: bool = True):
        if prev_set is None or curr_set is None:
            return

        for p in prev_set:
            for c in curr_set:
                if not self.graph.has_node(p):
                    self.graph.add_node(p)
                if not self.graph.has_node(c):
                    self.graph.add_node(c)

                if not self.graph.has_edge(p, c):
                    self.graph.add_edge(p, c, weight=0.0)

                if correct:
                    self.graph[p][c]["weight"] += self.lr
                else:
                    self.graph[p][c]["weight"] *= self.decay

    def set_node_pos_ctx(self, node, pos_ctx):
        if not self.graph.has_node(node):
            self.graph.add_node(node)
        self.graph.nodes[node]["pos_ctx"] = pos_ctx