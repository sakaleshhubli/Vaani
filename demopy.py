import numpy as np
import faiss

# Create sample vectors (10 vectors, each of 4 dimensions)
data = np.random.random((10, 4)).astype('float32')

# Build index (L2 = Euclidean distance)
index = faiss.IndexFlatL2(4)
index.add(data)

print("Total vectors in index:", index.ntotal)

# Search for nearest neighbors
query = np.random.random((1, 4)).astype('float32')
distances, indices = index.search(query, k=3)

print("Query:", query)
print("Closest indices:", indices)
print("Distances:", distances)
