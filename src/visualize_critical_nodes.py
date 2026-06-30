import cv2
import networkx as nx
import matplotlib.pyplot as plt

from skimage.morphology import skeletonize

mask = cv2.imread(
    "data/train/388_mask.png",
    0
)

mask = cv2.resize(mask, (256,256))

binary = mask > 0

skeleton = skeletonize(binary)

G = nx.Graph()

rows, cols = skeleton.shape

for y in range(rows):
    for x in range(cols):

        if skeleton[y,x]:

            G.add_node((x,y))

            for dx in [-1,0,1]:
                for dy in [-1,0,1]:

                    nx_ = x + dx
                    ny_ = y + dy

                    if (
                        0 <= nx_ < cols
                        and
                        0 <= ny_ < rows
                    ):

                        if skeleton[ny_,nx_]:

                            G.add_edge(
                                (x,y),
                                (nx_,ny_)
                            )

centrality = nx.betweenness_centrality(G)

top_nodes = sorted(
    centrality.items(),
    key=lambda x:x[1],
    reverse=True
)

plt.figure(figsize=(8,8))

plt.imshow(mask,cmap="gray")

for node,score in top_nodes[:10]:

    x,y = node

    plt.scatter(
        x,
        y,
        s=100
    )

plt.title(
    "Top 10 Critical Nodes"
)

plt.show()