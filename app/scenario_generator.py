import random
import networkx as nx

def simulate_failure(G, failure_rate=0.1):
    """
    Simulates a disaster scenario by randomly failing a percentage of nodes 
    (representing blockages or flood impacts).
    
    Args:
        G (nx.Graph): The original road network graph.
        failure_rate (float): The percentage of nodes to fail (0.0 to 1.0).
        
    Returns:
        failed_G (nx.Graph): The network graph after the simulated failures.
        resilience_score (float): The remaining connectivity percentage.
    """
    if G is None or G.number_of_nodes() == 0:
        return None, 0.0

    # Calculate initial connectivity
    largest_before = len(max(nx.connected_components(G), key=len))
    
    # Create failure scenario graph
    failed_G = G.copy()
    
    # Determine how many nodes to fail
    num_nodes_to_fail = int(failed_G.number_of_nodes() * failure_rate)
    
    if num_nodes_to_fail > 0:
        # Randomly select nodes to fail
        nodes_to_remove = random.sample(list(failed_G.nodes()), num_nodes_to_fail)
        failed_G.remove_nodes_from(nodes_to_remove)
    
    # Calculate post-failure connectivity
    if failed_G.number_of_nodes() == 0:
        return failed_G, 0.0
        
    largest_after = len(max(nx.connected_components(failed_G), key=len))
    
    # Calculate resilience score
    resilience_score = (largest_after / largest_before) * 100
    
    return failed_G, resilience_score
