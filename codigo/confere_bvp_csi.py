import os, glob
from inventario import listar

BVP_DIR = "dados/bvp_oficial/BVP/20181211-VS/6-link"

csi, _ = listar()
chaves_csi = set(csi.keys())

chaves_bvp = set()
for f in glob.glob(f"{BVP_DIR}/user*/*.mat"):
    p = os.path.basename(f).split("-")
    chaves_bvp.add((p[0], p[1], p[2], p[3], p[4]))

print("CSI:", len(chaves_csi), "| BVP:", len(chaves_bvp))
so_csi = sorted(chaves_csi - chaves_bvp)
so_bvp = sorted(chaves_bvp - chaves_csi)
print("\nNo CSI mas sem BVP:", len(so_csi))
for k in so_csi:
    print("  ", k, "| receptores no CSI:", len(csi[k]))
print("\nNo BVP mas sem CSI:", len(so_bvp))
for k in so_bvp:
    print("  ", k)
