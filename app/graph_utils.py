import networkx as nx
import numpy as np
import os
import cv2
from skimage.morphology import skeletonize


def create_graph(mask):
    print("Mask Sum:", mask.sum())

    skeleton = skeletonize(mask > 0)

    skeleton_pixels = int(skeleton.sum())
    print("Skeleton Sum:", skeleton.astype(np.uint8).sum())
    print("Number of Skeleton Pixels:", skeleton_pixels)

    debug_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "outputs", "debug_skeleton.png")
    )
    os.makedirs(os.path.dirname(debug_path), exist_ok=True)
    cv2.imwrite(debug_path, (skeleton * 255).astype(np.uint8))
    print("Skeleton saved to:", debug_path)


    G = nx.Graph()


    y_coords, x_coords = np.nonzero(skeleton)
    coords = set(zip(x_coords, y_coords))

    for x, y in coords:
        G.add_node((x, y))
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx_, ny_ = x + dx, y + dy
                if (nx_, ny_) in coords:
                    G.add_edge((x, y), (nx_, ny_))



    print("Nodes:", G.number_of_nodes())
    print("Edges:", G.number_of_edges())
    return G, skeleton