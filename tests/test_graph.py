import sys
import os
import cv2

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.graph_utils import create_graph

def main():
    print("Testing Graph Module...")
    mask_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "test_mask.png")
    output_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "test_skeleton.png")
    
    # Load output mask
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Error: Could not load {mask_path}. Run test_prediction.py first.")
        return
        
    # Run create_graph()
    G, skeleton = create_graph(mask)
    
    # Print number of nodes and edges
    print("Number of Nodes:", G.number_of_nodes())
    print("Number of Edges:", G.number_of_edges())
    
    # Save the skeleton image (scale boolean/0-1 to 255 for visibility)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    skeleton_img = (skeleton * 255).astype("uint8")
    cv2.imwrite(output_path, skeleton_img)
    print(f"Saved skeleton image to {output_path}")

if __name__ == "__main__":
    main()
