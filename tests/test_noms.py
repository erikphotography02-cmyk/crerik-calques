"""Vérifie qu'un texte avec des signes spéciaux (★, emoji, accents) ne bloque pas l'enregistrement."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import export, moteur
from psd_tools import PSDImage

res = moteur.Resultat(20, 20, np.zeros((20, 20, 3), np.uint8))
info = {"texte": "★ Bon été 🎉", "cx": 5, "cy": 5, "largeur": 5, "hauteur": 5, "angle": 0, "couleur": "#ffffff"}
res.calques = [moteur.Calque("Fond reconstruit", "Fond", np.zeros((20, 20, 4), np.uint8), 0, 0),
               moteur.Calque("★ Bon été 🎉 – Lyonnais «ok»", "Textes", np.full((5, 5, 4), 255, np.uint8), 2, 2, info)]
d = tempfile.mkdtemp()
sortie = export.tout_enregistrer(res, d, "essai ★")
noms = [l.name for l in PSDImage.open(sortie["psd"]).descendants()]
print(noms)
assert any("Bon été" in n for n in noms)
print("OK : signes spéciaux acceptés")
