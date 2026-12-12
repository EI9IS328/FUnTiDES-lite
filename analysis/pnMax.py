import numpy as np
import sys 

# Remplacer par le chemin exact si le fichier est dans le dossier 'snapshots'
fichier_bin = sys.argv[1] 

# Lecture du fichier binaire brut
# L'option dtype=np.float32 est indispensable car le C++ écrit des float simples
pn_max = np.fromfile(fichier_bin, dtype=np.float32)

print(f"Nombre total de nœuds : {pn_max.shape[0]}")
print(f"Valeur maximale absolue atteinte dans tout le domaine : {np.max(pn_max)}")
print(f"Aperçu des premières valeurs : {pn_max[:10]}")