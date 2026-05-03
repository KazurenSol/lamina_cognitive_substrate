import matplotlib.pyplot as plt
import matplotlib.patches as patches

class FieldVisualizer:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        if self.enabled:
            plt.ion()
            self.fig, self.ax = plt.subplots()
            self.img = None

    def update(self, snapshot, anchor_ids=None, anchor_memory=None):
        if not self.enabled:
            return

        if self.img is None:
            self.img = self.ax.imshow(snapshot, cmap="viridis", vmin=0.0, vmax=1.0)
            self.fig.colorbar(self.img)
        else:
            self.img.set_data(snapshot)

        # clear old patches
        for p in list(self.ax.patches):
            p.remove()

        # draw anchor bounding boxes
        if anchor_ids and anchor_memory:
            for aid in anchor_ids:
                data = anchor_memory.anchors.get(aid)
                if not data or "bbox" not in data:
                    continue
                minx, miny, maxx, maxy = data["bbox"]
                rect = patches.Rectangle(
                    (minx, miny),
                    maxx - minx + 1,
                    maxy - miny + 1,
                    linewidth=1,
                    edgecolor="red",
                    facecolor="none",
                )
                self.ax.add_patch(rect)

        plt.draw()
        plt.pause(0.001)

    def close(self):
        if self.enabled:
            plt.ioff()
            plt.show()