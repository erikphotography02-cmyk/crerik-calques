"""Crerik Calques - point d'entrée.

Utilisation normale : double-clic (fenêtre).
Mode sans fenêtre  : CrerikCalques.exe --decomposer "C:\\chemin\\image.jpg"

Toute erreur est notée dans %LOCALAPPDATA%\\CrerikCalques\\journal.txt
"""
import datetime
import multiprocessing
import os
import sys
import traceback


def dossier_journal():
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    d = os.path.join(base, "CrerikCalques")
    os.makedirs(d, exist_ok=True)
    return d


JOURNAL = os.path.join(dossier_journal(), "journal.txt")


def noter(texte):
    try:
        with open(JOURNAL, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {texte}\n")
    except OSError:
        pass


class Sortie:
    """En mode fenêtre, Windows n'a pas de console : on écrit dans le journal."""
    def write(self, s):
        if s.strip():
            noter(s.rstrip())

    def flush(self):
        pass


def erreur_globale(type_, valeur, tb):
    texte = "".join(traceback.format_exception(type_, valeur, tb))
    noter("ERREUR\n" + texte)
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
        if QApplication.instance():
            QMessageBox.critical(None, "Crerik Calques – problème",
                                 f"Une erreur est survenue :\n\n{valeur}\n\n"
                                 f"Le détail est enregistré dans :\n{JOURNAL}\n\n"
                                 "Envoyez ce fichier pour obtenir de l'aide.")
    except Exception:
        pass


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
    if sys.stdout is None or getattr(sys, "frozen", False):
        sys.stdout = sys.stderr = Sortie()
    sys.excepthook = erreur_globale
    noter(f"Démarrage {' '.join(sys.argv[1:])} (Windows {sys.getwindowsversion().major if hasattr(sys, 'getwindowsversion') else '-'})")
    try:
        if len(sys.argv) > 2 and sys.argv[1] == "--decomposer":
            sans_fenetre(sys.argv[2])
            noter("Décomposition terminée sans erreur")
        else:
            from app.fenetre import lancer
            lancer()
    except SystemExit:
        raise
    except Exception:
        erreur_globale(*sys.exc_info())
        sys.exit(1)
