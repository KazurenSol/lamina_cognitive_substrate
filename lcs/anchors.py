import numpy as np


class AnchorMemory:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.anchors = {}
        self.next_id = 0

    def _extract_regions(self, snapshot):
        regions = []
        visited = np.zeros_like(snapshot, dtype=bool)
        h, w = snapshot.shape

        def dfs(x, y, region):
            if x < 0 or y < 0 or x >= w or y >= h:
                return
            if visited[y, x] or snapshot[y, x] <= self.threshold:
                return

            visited[y, x] = True
            region.append((x, y))

            dfs(x + 1, y, region)
            dfs(x - 1, y, region)
            dfs(x, y + 1, region)
            dfs(x, y - 1, region)

        for y in range(h):
            for x in range(w):
                if not visited[y, x] and snapshot[y, x] > self.threshold:
                    region = []
                    dfs(x, y, region)
                    if region:
                        regions.append(region)

        return regions

    def observe(self, snapshot):
        regions = self._extract_regions(snapshot)
        anchor_ids = []

        for region in regions:
            xs = [p[0] for p in region]
            ys = [p[1] for p in region]

            cx = float(np.mean(xs))
            cy = float(np.mean(ys))
            size = len(region)

            minx, maxx = min(xs), max(xs)
            miny, maxy = min(ys), max(ys)

            signature = (round(cx, 1), round(cy, 1), size)

            match = None
            for aid, data in self.anchors.items():
                if data["signature"] == signature:
                    match = aid
                    break

            if match is None:
                aid = f"A{self.next_id}"
                self.next_id += 1
                self.anchors[aid] = {
                    "count": 0,
                    "stability": 0.0,
                    "signature": signature,
                    "pos": (cx, cy),
                    "bbox": (minx, miny, maxx, maxy),
                }
                match = aid
            else:
                self.anchors[match]["bbox"] = (minx, miny, maxx, maxy)

            self.anchors[match]["count"] += 1
            self.anchors[match]["stability"] = min(
                1.0,
                self.anchors[match]["count"] / 10.0
            )

            anchor_ids.append(match)

        return anchor_ids


class CompositeAnchorMemory:
    def __init__(self):
        self.composites = {}
        self.id_index = {}
        self.next_id = 0

    def observe(self, anchor_ids, anchor_memory):
        if not anchor_ids:
            return None

        positions = []
        for aid in anchor_ids:
            pos = anchor_memory.anchors.get(aid, {}).get("pos", (-1.0, -1.0))
            bx = int(pos[0] // 2)
            by = int(pos[1] // 2)
            positions.append((bx, by))

        dists = []
        for i in range(len(anchor_ids)):
            for j in range(i + 1, len(anchor_ids)):
                a = anchor_ids[i]
                b = anchor_ids[j]

                ax, ay = anchor_memory.anchors[a]["pos"]
                bx, by = anchor_memory.anchors[b]["pos"]

                dists.append(abs(bx - ax) + abs(by - ay))

        scale = max(dists) if dists else 1
        scale = max(scale, 1)

        relations = []
        for i in range(len(anchor_ids)):
            for j in range(i + 1, len(anchor_ids)):
                a = anchor_ids[i]
                b = anchor_ids[j]

                ax, ay = anchor_memory.anchors[a]["pos"]
                bx, by = anchor_memory.anchors[b]["pos"]

                dx = (bx - ax) / scale
                dy = (by - ay) / scale

                qx = int(round(dx * 4))
                qy = int(round(dy * 4))

                relations.append((qx, qy))

        relations_key = tuple(sorted(relations))
        shape_key = relations_key

        key = tuple(sorted(anchor_ids))
        pos_key = tuple(sorted(positions))
        full_key = (key, pos_key, shape_key, relations_key)
        if full_key not in self.composites:
            # require minimum anchors to form composite
            if len(anchor_ids) < 2:
                return None
            cid = f"C{self.next_id}"
            self.next_id += 1

            self.composites[full_key] = {
                "id": cid,
                "count": 0,
                "stability": 0.0,
                "members": key,
                "pos_ctx": pos_key,
                "relations": relations_key,
                "shape": shape_key,
            }

            self.id_index[cid] = full_key

        comp = self.composites[full_key]
        comp["count"] += 1
        comp["stability"] = min(1.0, comp["count"] / 10.0)

        return comp["id"]