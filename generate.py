import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

# Create figure
fig, ax = plt.subplots(figsize=(8, 6))
ax.set_xlim(0, 5)
ax.set_ylim(0, 5)
ax.set_axis_off()

# Define mesh nodes (x, y coordinates)
nodes = np.array([[1, 1], [4, 1], [2.5, 4], [1.5, 2.5], [3.5, 2.5]])
elements = [[0, 1, 2], [0, 3, 4], [1, 4, 2], [3, 4, 0]]  # Triangular elements

# Plot mesh
segments = []
for elem in elements:
    for i in range(3):
        j = (i + 1) % 3
        segments.append([nodes[elem[i]], nodes[elem[j]]])
lc = LineCollection(segments, colors='black', linewidths=2)
ax.add_collection(lc)

# Label nodes
for i, (x, y) in enumerate(nodes):
    ax.text(x, y, f'Node {i}', ha='center', va='bottom')
ax.text(2.5, 0.5, 'Load Applied', ha='center', va='top')

# Save the image
plt.savefig('test_mesh_geometry.png', bbox_inches='tight')
plt.close()
print("Image saved as 'test_mesh_geometry.png'")