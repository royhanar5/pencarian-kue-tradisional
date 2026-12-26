
import faiss
from pathlib import Path

index_path = Path("hasil_eksperimen/runs/Skenario3_DINOv2.faiss")

index = faiss.read_index(str(index_path))

print("Jumlah vektor FAISS:", index.ntotal)
print("Dimensi fitur:", index.d)
