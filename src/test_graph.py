import cv2
from skimage.morphology import skeletonize

from src.create_graph import create_road_graph


mask = cv2.imread(
    "data/train/104_mask.png",
    0
)

mask = cv2.resize(mask, (256, 256))

binary = mask > 0

skeleton = skeletonize(binary)

G = create_road_graph(skeleton)

print("Nodes :", G.number_of_nodes())
print("Edges :", G.number_of_edges())

print("\nSample Edge Weights:\n")

for u, v, data in list(G.edges(data=True))[:10]:
    print(f"{u} <-> {v} | {data['weight']:.3f}")