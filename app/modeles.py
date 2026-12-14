"""Téléchargement et chargement des modèles d'IA (une seule fois, au premier lancement)."""
import os
import sys
import urllib.request

MODELES = {
    # détourage des sujets / objets (DIS - IS-Net)
    "isnet": {
        "fichier": "isnet-general-use.onnx",
        "urls": ["https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"],
        "taille_mo": 170,
    },
    # remplissage du fond (LaMa)
    "lama": {
        "fichier": "lama_fp32.onnx",
        "urls": ["https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"],
        "taille_mo": 200,
    },
}


def dossier_modeles():
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    d = os.path.join(base, "CrerikCalques", "modeles")
    os.makedirs(d, exist_ok=True)
    return d


def chemin_modele(nom):
    # 1) modèle livré à côté du programme (dossier "modeles"), 2) dossier utilisateur
    ici = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
    for d in (os.path.join(ici, "modeles"), os.path.join(ici, "..", "modeles"), dossier_modeles()):
        p = os.path.join(d, MODELES[nom]["fichier"])
        if os.path.exists(p) and os.path.getsize(p) > 1_000_000:
            return p
    return None


def telecharger(nom, progression=None):
    """Télécharge le modèle s'il manque. progression(texte, fraction 0-1)."""
    p = chemin_modele(nom)
    if p:
        return p
    info = MODELES[nom]
    dest = os.path.join(dossier_modeles(), info["fichier"])
    tmp = dest + ".part"
    derniere_erreur = None
    for url in info["urls"]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CrerikCalques/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                lu = 0
                while True:
                    bloc = r.read(1 << 20)
                    if not bloc:
                        break
                    f.write(bloc)
                    lu += len(bloc)
                    if progression and total:
                        progression(f"Téléchargement du modèle {nom} ({lu >> 20} / {total >> 20} Mo)", lu / total)
            os.replace(tmp, dest)
            return dest
        except Exception as e:  # on essaie l'adresse suivante
            derniere_erreur = e
            if os.path.exists(tmp):
                os.remove(tmp)
    raise RuntimeError(f"Impossible de télécharger le modèle « {nom} » : {derniere_erreur}")
