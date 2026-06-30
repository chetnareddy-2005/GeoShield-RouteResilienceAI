import networkx as nx

def calculate_resilience(G):

    if G is None:
        return 0, "No Graph", None, {}

    if G.number_of_nodes() == 0:
        return 0, "No Roads Detected", None, {}

    k = min(50, G.number_of_nodes())
    centrality = nx.betweenness_centrality(G, k=k, seed=42)

    if len(centrality) == 0:
        return 0, "No Roads Detected", None, {}

    critical_node = max(
        centrality,
        key=centrality.get
    )

    largest_before = len(
        max(
            nx.connected_components(G),
            key=len
        )
    )

    G2 = G.copy()

    G2.remove_node(
        critical_node
    )

    if G2.number_of_nodes() == 0:
        return 0, "High Risk", critical_node, centrality

    largest_after = len(
        max(
            nx.connected_components(G2),
            key=len
        )
    )

    score = (
        largest_after /
        largest_before
    ) * 100

    if score >= 80:
        risk = "Low Risk"
    elif score >= 60:
        risk = "Medium Risk"
    else:
        risk = "High Risk"

    return score, risk, critical_node, centrality