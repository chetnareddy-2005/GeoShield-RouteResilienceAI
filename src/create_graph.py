import math
import networkx as nx


def create_road_graph(skeleton):
    """
    Creates a weighted road graph from a skeleton image.

    Parameters:
        skeleton (numpy.ndarray):
            Binary skeleton image (True/False or 0/1)

    Returns:
        networkx.Graph:
            Weighted road graph
    """

    G = nx.Graph()

    rows, cols = skeleton.shape

    for y in range(rows):
        for x in range(cols):

            if not skeleton[y, x]:
                continue

            G.add_node((x, y))

            # 8-connected neighbourhood
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:

                    # Skip the current pixel
                    if dx == 0 and dy == 0:
                        continue

                    nx_ = x + dx
                    ny_ = y + dy

                    if (
                        0 <= nx_ < cols and
                        0 <= ny_ < rows and
                        skeleton[ny_, nx_]
                    ):

                        # Euclidean distance
                        distance = math.sqrt(dx**2 + dy**2)

                        G.add_edge(
                            (x, y),
                            (nx_, ny_),
                            weight=distance
                        )

    return G