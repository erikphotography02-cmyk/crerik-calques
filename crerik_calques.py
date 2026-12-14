"""Crerik Calques - point d'entrée.

Utilisation normale : double-clic (fenêtre).
Mode sans fenêtre  : CrerikCalques.exe --decomposer "C:\\chemin\\image.jpg"
"""
import multiprocessing
import os
import sys


def sans_fenetre(chemin):
    from app import export, moteur
    img = moteur.lire_image(chemin)
    res = moteur.decomposer(img, progression=lambda t, f: print(f"{int(f * 100):3d} %  {t}", flush=True))
    base = os.path.splitext(os.path.basename(chemin))[0]
    dossier = os.path.join(os.path.dirname(os.path.abspath(chemin)), base + " - calques")
    print(export.tout_enregistrer(res, dossier, base))
    print(f"{len(res.calques)} calques, écart avec l'original : {res.ecart_max:.2f}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if len(sys.argv) > 2 and sys.argv[1] == "--decomposer":
        sans_fenetre(sys.argv[2])
    else:
        from app.fenetre import lancer
        lancer()
