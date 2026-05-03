import matplotlib.pyplot as plt
import networkx as nx


class GraphVisualizer:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        if self.enabled:
            plt.ion()
            self.fig, self.ax = plt.subplots()

    def update(self, graph: nx.DiGraph):
        if not self.enabled:
            return

        self.ax.clear()

        pos = nx.spring_layout(graph, seed=42)

        # color nodes: base vs context (_ctx)
        node_colors = []
        for n in graph.nodes():
            s = str(n)
            if s.endswith("_ctx"):
                node_colors.append("orange")
            elif s.startswith("C"):
                node_colors.append("lightgreen")
            elif s.startswith("A"):
                node_colors.append("skyblue")
            else:
                node_colors.append("gray")

        weights = [graph[u][v]["weight"] for u, v in graph.edges()]

        labels = {}
        for n in graph.nodes():
            pos_ctx = graph.nodes[n].get("pos_ctx")
            labels[n] = f"{n}\n{pos_ctx}" if pos_ctx else str(n)

        for n in graph.nodes():
            shape = graph.nodes[n].get("shape")
            rel = graph.nodes[n].get("relations")

            if shape or rel:
                labels[n] = f"{labels.get(n, n)}\nS:{shape}\nR:{rel}"

        nx.draw(
            graph,
            pos,
            ax=self.ax,
            with_labels=False,
            labels=labels,
            node_size=900,
            font_size=6,
            node_color=node_colors,
            width=[0.5 + min(w, 3) for w in weights],
            arrows=True,
            arrowstyle="->",
        )

        nx.draw_networkx_labels(graph, pos, labels=labels, ax=self.ax, font_size=6)

        self.fig.canvas.draw()
        plt.pause(0.001)

    def close(self):
        if self.enabled:
            plt.ioff()
            plt.show()