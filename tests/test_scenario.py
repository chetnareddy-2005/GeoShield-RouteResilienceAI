import sys
import os
import cv2

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.graph_utils import create_graph
from app.scenario_generator import simulate_failure

def main():
    print("Testing Scenario Module...")
    mask_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "test_mask.png")
    
    # Load output mask
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Error: Could not load {mask_path}. Run test_prediction.py first.")
        return
        
    # Run create_graph()
    G, _ = create_graph(mask)
    
    if G.number_of_nodes() == 0:
        print("Graph has no nodes, cannot test scenario.")
        return
        
    print(f"Initial nodes: {G.number_of_nodes()}")
    
    # Run simulate_failure()
    failed_G, score = simulate_failure(G, failure_rate=0.1)
    
    if failed_G is not None:
        print(f"Remaining nodes after 10% failure: {failed_G.number_of_nodes()}")
    print(f"Resilience score after failure: {score:.2f}%")

if __name__ == "__main__":
    main()
