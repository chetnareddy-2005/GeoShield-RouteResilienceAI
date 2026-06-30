import sys
import os
import cv2

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.graph_utils import create_graph
from app.resilience_utils import calculate_resilience

def main():
    print("Testing Resilience Module...")
    mask_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "test_mask.png")
    
    # Load output mask
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Error: Could not load {mask_path}. Run test_prediction.py first.")
        return
        
    # Run create_graph()
    G, _ = create_graph(mask)
    
    if G.number_of_nodes() == 0:
        print("Graph has no nodes, cannot test resilience.")
        return
        
    # Run calculate_resilience()
    score, risk, critical_node, centrality = calculate_resilience(G)
    
    print(f"Resilience Score: {score:.2f}%")
    print(f"Risk Level: {risk}")
    print(f"Critical Node: {critical_node}")
    print(f"Total Centrality Values Computed: {len(centrality)}")

if __name__ == "__main__":
    main()
