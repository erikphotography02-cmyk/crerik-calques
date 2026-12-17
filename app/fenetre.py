"""Fenêtre principale de Crerik Calques."""
import os
import sys
import traceback

import numpy as np
from PySide6.QtCore import QObject, QRectF, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QDesktopServices, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QFrame, QGraphicsPixmapItem,
                               QGraphicsRectItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar,
                               QPushButton, QSlider, QVBoxLayout, QWidget, QGraphicsEllipseItem, QButtonGroup)

from . import export, moteur

VERSION = "1.6"
FORMATS = "Images et PDF (*.jpg *.jpeg *.png *.webp *.tif *.tiff *.bmp *.pdf)"
APERCU_MAX = 1800


def vers_qimage(rgb_ou_rgba):
    a = np.ascontiguousarray(rgb_ou_rgba)
    h, w = a.shape[:2]
    if a.shape[2] == 4:
        return QImage(a.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
    return QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy()


# ----------------------------------------------------------------------------- travail en arrière-plan
class Travail(QObject):
    progression = Signal(str, float)
    fini = Signal(object, object)       # résultat, fichiers enregistrés
    erreur = Signal(str)

    def __init__(self, image, rectangles, options, dossier, base):
        super().__init__()
        self.image, self.rectangles, self.options = image, rectangles, options
        self.dossier, self.base = dossier, base

    def lancer(self):
        try:
            res = moteur.decomposer(self.image, self.rectangles,
                                    avec_textes=self.options["textes"], avec_sujets=self.options["sujets"],
                                    tres_precis=self.options["precis"],
                                    progression=lambda t, f: self.progression.emit(t, f))
            self.progression.emit("Enregistrement des fichiers…", 0.95)
            sorties = export.tout_enregistrer(res, self.dossier, self.base, psd=self.options["psd"],
                                              png=self.options["png"], textes=self.options["jsx"])
            self.fini.emit(res, sorties)
        except Exception as e:
            traceback.print_exc()          # va dans le journal
            self.erreur.emit(f"{e}\n\nDétail enregistré dans %LOCALAPPDATA%\\CrerikCalques\\journal.txt")


# ----------------------------------------------------------------------------- zone d'image
class Vue(QGraphicsView):
    fichier_depose = Signal(str)
    rectangle_ajoute = Signal(QRectF)
    trait_fini = Signal(list)          # liste de points (x, y) en coordonnées image

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setAcceptDrops(True)
        self.setBackgroundBrush(QColor("#2b2b2b"))
        self.setFrameShape(QFrame.NoFrame)
        self.pix = None
        self.mode_selection = False
        self.mode_pinceau = None          # None, "ajouter" ou "enlever"
        self.rayon = 20
        self._trait = []
        self._traces = []
        self._debut = None
        self._rect_temp = None
        self.message_vide()

    def message_vide(self):
        s = self.scene()
        s.clear()
        self.pix = None
        t = s.addText("Glissez une photo ou une affiche ici\n\nou cliquez sur « Ouvrir une image »")
        t.setDefaultTextColor(QColor("#dddddd"))
        f = QFont(); f.setPointSize(16); t.setFont(f)

    def montrer(self, qimage, echelle):
        s = self.scene()
        s.clear()
        self.pix = QGraphicsPixmapItem(QPixmap.fromImage(qimage))
        self.pix.setScale(echelle)
        s.addItem(self.pix)
        s.setSceneRect(self.pix.sceneBoundingRect())
        self.fitInView(self.pix, Qt.KeepAspectRatio)

    def changer_image(self, qimage):
        if self.pix:
            self.pix.setPixmap(QPixmap.fromImage(qimage))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.pix:
            self.fitInView(self.pix, Qt.KeepAspectRatio)

    # glisser-déposer
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            if u.isLocalFile():
                self.fichier_depose.emit(u.toLocalFile())
                break

    # dessin des rectangles de sélection
    def _poser(self, p):
        self._trait.append((p.x(), p.y()))
        r = self.rayon
        it = QGraphicsEllipseItem(p.x() - r, p.y() - r, 2 * r, 2 * r)
        c = QColor("#00c853") if self.mode_pinceau == "ajouter" else QColor("#ff1744")
        c.setAlpha(90)
        it.setBrush(QBrush(c)); it.setPen(QPen(Qt.NoPen))
        self.scene().addItem(it)
        self._traces.append(it)

    def mousePressEvent(self, e):
        if self.mode_pinceau and self.pix and e.button() == Qt.LeftButton:
            self._trait = []
            self._poser(self.mapToScene(e.position().toPoint()))
            return
        if self.mode_selection and self.pix and e.button() == Qt.LeftButton:
            self._debut = self.mapToScene(e.position().toPoint())
            self._rect_temp = self.scene().addRect(QRectF(self._debut, self._debut), QPen(QColor("#ff9800"), 0))
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self.mode_pinceau and self._trait:
            self._poser(self.mapToScene(e.position().toPoint()))
            return
        if self._rect_temp is not None:
            p = self.mapToScene(e.position().toPoint())
            self._rect_temp.setRect(QRectF(self._debut, p).normalized())
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self.mode_pinceau and self._trait:
            for it in self._traces:
                self.scene().removeItem(it)
            self._traces = []
            pts, self._trait = self._trait, []
            self.trait_fini.emit(pts)
            return
        if self._rect_temp is not None:
            r = self._rect_temp.rect()
            self.scene().removeItem(self._rect_temp)
            self._rect_temp = None
            if r.width() > 5 and r.height() > 5:
                self.rectangle_ajoute.emit(r)
            return
        super().mouseReleaseEvent(e)


# ----------------------------------------------------------------------------- fenêtre
class Fenetre(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Crerik Calques {VERSION} – décomposer une photo ou une affiche en calques")
        self.resize(1400, 860)
        self.chemin = None
        self.image = None          # BGR
        self.echelle = 1.0         # aperçu -> image réelle
        self.rectangles = []       # en coordonnées image
        self.items_rect = []
        self.resultat = None
        self.sorties = None
        self.fil = None

        self.vue = Vue()
        self.vue.fichier_depose.connect(self.ouvrir)
        self.vue.rectangle_ajoute.connect(self.ajouter_rectangle)
        self.vue.trait_fini.connect(self.peindre)
        self.historique = []

        grand = QFont(); grand.setPointSize(12)
        titre = QFont(); titre.setPointSize(13); titre.setBold(True)

        def bouton(texte, action, principal=False):
            b = QPushButton(texte)
            b.setFont(grand)
            b.setMinimumHeight(44)
            if principal:
                b.setStyleSheet("QPushButton{background:#2e7d32;color:white;border-radius:6px;padding:6px}"
                                "QPushButton:disabled{background:#9e9e9e}")
            b.clicked.connect(action)
            return b

        def etiquette(texte, f=grand):
            l = QLabel(texte); l.setFont(f); l.setWordWrap(True)
            return l

        def case(texte, coche=True):
            c = QCheckBox(texte); c.setFont(grand); c.setChecked(coche)
            return c

        panneau = QVBoxLayout()
        panneau.addWidget(bouton("📂  Ouvrir une image", self.choisir))
        panneau.addSpacing(8)
        panneau.addWidget(etiquette("1. Ce qu'il faut chercher", titre))
        self.c_textes = case("Les textes")
        self.c_sujets = case("Les personnes, logos et objets")
        self.c_precis = case("Détourage très précis (plus lent)")
        panneau.addWidget(self.c_textes)
        panneau.addWidget(self.c_sujets)
        panneau.addWidget(self.c_precis)
        self.b_selection = bouton("✏️  Entourer un élément à la main", self.basculer_selection)
        self.b_selection.setCheckable(True)
        panneau.addWidget(self.b_selection)
        self.l_rect = etiquette("Aucun élément entouré.")
        panneau.addWidget(self.l_rect)
        panneau.addWidget(bouton("Effacer les éléments entourés", self.effacer_rectangles))
        panneau.addSpacing(8)
        panneau.addWidget(etiquette("2. Ce qu'il faut créer", titre))
        self.c_psd = case("Un fichier PSD avec calques")
        self.c_png = case("Chaque élément en PNG")
        self.c_jsx = case("Textes modifiables (script Photoshop)")
        for c in (self.c_psd, self.c_png, self.c_jsx):
            panneau.addWidget(c)
        panneau.addSpacing(8)
        self.b_go = bouton("▶  Décomposer", self.lancer, principal=True)
        self.b_go.setEnabled(False)
        panneau.addWidget(self.b_go)
        self.barre = QProgressBar(); self.barre.setRange(0, 100); self.barre.setValue(0)
        panneau.addWidget(self.barre)
        self.l_etat = etiquette("")
        panneau.addWidget(self.l_etat)
        panneau.addSpacing(8)
        panneau.addWidget(etiquette("3. Les calques", titre))
        self.liste = QListWidget(); self.liste.setFont(grand)
        self.liste.itemChanged.connect(self.maj_apercu)
        panneau.addWidget(self.liste, 1)
        panneau.addWidget(etiquette("4. Retoucher le détourage", titre))
        panneau.addWidget(etiquette("Cliquez sur un calque dans la liste, puis peignez sur l'image."))
        ligne = QHBoxLayout()
        self.b_ajout = bouton("🖌 Ajouter", lambda: self.choisir_pinceau("ajouter"))
        self.b_retrait = bouton("🧽 Enlever", lambda: self.choisir_pinceau("enlever"))
        for b in (self.b_ajout, self.b_retrait):
            b.setCheckable(True); b.setEnabled(False); ligne.addWidget(b)
        self.groupe_pinceau = QButtonGroup(self); self.groupe_pinceau.setExclusive(False)
        panneau.addLayout(ligne)
        self.l_taille = etiquette("Taille du pinceau : 20")
        panneau.addWidget(self.l_taille)
        self.taille = QSlider(Qt.Horizontal); self.taille.setRange(2, 300); self.taille.setValue(20)
        self.taille.valueChanged.connect(self.changer_taille)
        panneau.addWidget(self.taille)
        self.b_annuler = bouton("↩ Annuler le dernier coup", self.annuler_trait)
        self.b_annuler.setEnabled(False)
        panneau.addWidget(self.b_annuler)
        self.b_sauver = bouton("💾  Enregistrer les retouches", self.sauver_retouches)
        self.b_sauver.setEnabled(False)
        panneau.addWidget(self.b_sauver)
        self.b_dossier = bouton("📁  Ouvrir le dossier des résultats", self.ouvrir_dossier)
        self.b_dossier.setEnabled(False)
        panneau.addWidget(self.b_dossier)

        cote_int = QWidget(); cote_int.setLayout(panneau)
        from PySide6.QtWidgets import QScrollArea
        cote = QScrollArea(); cote.setWidget(cote_int); cote.setWidgetResizable(True); cote.setFixedWidth(420)
        centre = QWidget(); h = QHBoxLayout(centre)
        h.addWidget(self.vue, 1); h.addWidget(cote)
        self.setCentralWidget(centre)

        aide = QAction("Aide", self); aide.triggered.connect(self.aide)
        self.menuBar().addAction(aide)

    # ------------------------------------------------------------------ image
    def choisir(self):
        p, _ = QFileDialog.getOpenFileName(self, "Choisir une photo ou une affiche", "", FORMATS)
        if p:
            self.ouvrir(p)

    def ouvrir(self, chemin):
        self.page = 0
        try:
            if chemin.lower().endswith(".pdf"):
                n = moteur.pages_pdf(chemin)
                if n > 1:
                    from PySide6.QtWidgets import QInputDialog
                    num, ok = QInputDialog.getInt(self, "Affiche PDF", f"Ce PDF a {n} pages.\nQuelle page voulez-vous décomposer ?", 1, 1, n)
                    if not ok:
                        return
                    self.page = num - 1
                self.l_etat.setText("Préparation de la page du PDF (300 ppp)…")
                QApplication.processEvents()
            img = moteur.lire_image(chemin, self.page)
        except Exception as e:
            QMessageBox.warning(self, "Image illisible", f"Je n'arrive pas à ouvrir ce fichier.\n\n{e}")
            return
        self.chemin, self.image = chemin, img
        self.resultat = None
        self.liste.clear()
        self.effacer_rectangles()
        self.b_dossier.setEnabled(False)
        self.b_go.setEnabled(True)
        self.barre.setValue(0)
        h, w = img.shape[:2]
        self.l_etat.setText(f"{os.path.basename(chemin)} – {w} × {h} pixels")
        self.vue.montrer(self._apercu_rgb(img[..., ::-1]), self.echelle)

    def _apercu_rgb(self, rgb):
        h, w = rgb.shape[:2]
        f = min(1.0, APERCU_MAX / max(h, w))
        self.echelle = 1 / f
        if f < 1:
            import cv2
            rgb = cv2.resize(np.ascontiguousarray(rgb), (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        return vers_qimage(rgb)

    # ------------------------------------------------------------------ sélections à la main
    def basculer_selection(self):
        self.vue.mode_selection = self.b_selection.isChecked()
        self.vue.setCursor(Qt.CrossCursor if self.vue.mode_selection else Qt.ArrowCursor)
        if self.vue.mode_selection:
            self.l_etat.setText("Dessinez un rectangle autour de l'élément avec la souris.")

    def ajouter_rectangle(self, r):
        if self.image is None:
            return
        self.rectangles.append((r.x(), r.y(), r.width(), r.height()))   # coordonnées de la scène = image réelle
        it = QGraphicsRectItem(r); it.setPen(QPen(QColor("#ff9800"), 0)); self.vue.scene().addItem(it)
        self.items_rect.append(it)
        self.l_rect.setText(f"{len(self.rectangles)} élément(s) entouré(s) à la main.")

    def effacer_rectangles(self):
        for it in self.items_rect:
            if it.scene():
                it.scene().removeItem(it)
        self.items_rect, self.rectangles = [], []
        self.l_rect.setText("Aucun élément entouré.")

    # ------------------------------------------------------------------ décomposition
    def lancer(self):
        if self.image is None:
            return
        base = os.path.splitext(os.path.basename(self.chemin))[0]
        if self.chemin.lower().endswith(".pdf") and moteur.pages_pdf(self.chemin) > 1:
            base += f" - page {self.page + 1}"
        dossier = os.path.join(os.path.dirname(self.chemin), base + " - calques")
        options = {"textes": self.c_textes.isChecked(), "sujets": self.c_sujets.isChecked(),
                   "precis": self.c_precis.isChecked(),
                   "psd": self.c_psd.isChecked(), "png": self.c_png.isChecked(), "jsx": self.c_jsx.isChecked()}
        self.options, self.dossier, self.base = options, dossier, base
        self.b_go.setEnabled(False)
        self.barre.setValue(1)
        self.fil = QThread()
        self.travail = Travail(self.image, list(self.rectangles), options, dossier, base)
        self.travail.moveToThread(self.fil)
        self.fil.started.connect(self.travail.lancer)
        self.travail.progression.connect(self.sur_progression)
        self.travail.fini.connect(self.sur_fin)
        self.travail.erreur.connect(self.sur_erreur)
        self.travail.fini.connect(self.fil.quit)
        self.travail.erreur.connect(self.fil.quit)
        self.fil.start()

    def sur_progression(self, texte, f):
        self.l_etat.setText(texte)
        self.barre.setValue(int(f * 100))

    def sur_erreur(self, msg):
        self.b_go.setEnabled(True)
        self.barre.setValue(0)
        QMessageBox.critical(self, "Problème", f"La décomposition n'a pas pu se terminer.\n\n{msg}")

    def sur_fin(self, res, sorties):
        self.resultat, self.sorties = res, sorties
        self.b_go.setEnabled(True)
        self.b_dossier.setEnabled(True)
        self.barre.setValue(100)
        self.effacer_rectangles()
        self.liste.blockSignals(True)
        self.liste.clear()
        for i, c in enumerate(reversed(res.calques)):           # le haut de la pile en premier
            it = QListWidgetItem(f"{c.nom}   ({c.groupe})")
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked)
            it.setData(Qt.UserRole, len(res.calques) - 1 - i)
            self.liste.addItem(it)
        self.liste.blockSignals(False)
        self.historique = []
        for b in (self.b_ajout, self.b_retrait):
            b.setEnabled(True)
        genre = "affiche à fond uni" if res.mode == "graphique" else "photo"
        self.l_etat.setText(f"Terminé ({genre}) : {len(res.calques)} calques. Décochez un calque pour voir ce qu'il y a dessous.")
        self.maj_apercu()

    def maj_apercu(self, *_):
        res = self.resultat
        if res is None:
            return
        visibles = set()
        for i in range(self.liste.count()):
            it = self.liste.item(i)
            if it.checkState() == Qt.Checked:
                visibles.add(it.data(Qt.UserRole))
        compo = np.full((res.hauteur, res.largeur, 3), 255, np.float32)
        for i, c in enumerate(res.calques):
            if i not in visibles:
                continue
            h, w = c.rgba.shape[:2]
            a = c.rgba[..., 3:4].astype(np.float32) / 255
            zone = compo[c.y:c.y + h, c.x:c.x + w]
            zone[:] = c.rgba[..., :3] * a + zone * (1 - a)
        self.vue.changer_image(self._apercu_rgb(compo.astype(np.uint8)))

    # ------------------------------------------------------------------ retouche au pinceau
    def choisir_pinceau(self, mode):
        actif = (self.b_ajout if mode == "ajouter" else self.b_retrait).isChecked()
        (self.b_retrait if mode == "ajouter" else self.b_ajout).setChecked(False)
        self.vue.mode_pinceau = mode if actif else None
        self.vue.mode_selection = False
        self.b_selection.setChecked(False)
        self.vue.setCursor(Qt.CrossCursor if actif else Qt.ArrowCursor)
        if actif:
            self.l_etat.setText("Peignez sur l'image. Vert = ajouter au calque choisi, rouge = enlever.")

    def changer_taille(self, v):
        self.vue.rayon = v
        self.l_taille.setText(f"Taille du pinceau : {v}")

    def calque_choisi(self):
        it = self.liste.currentItem()
        if it is None or self.resultat is None:
            return None
        c = self.resultat.calques[it.data(Qt.UserRole)]
        return None if c.groupe == "Fond" else c

    def peindre(self, points):
        import cv2
        c = self.calque_choisi()
        if c is None:
            QMessageBox.information(self, "Retouche", "Cliquez d'abord sur un calque dans la liste (pas le fond).")
            return
        res = self.resultat
        # le calque passe à la taille de l'image entière (on peut peindre partout)
        if c.rgba.shape[:2] != (res.hauteur, res.largeur):
            plein = np.zeros((res.hauteur, res.largeur, 4), np.uint8)
            h, w = c.rgba.shape[:2]
            plein[c.y:c.y + h, c.x:c.x + w] = c.rgba
            c.rgba, c.x, c.y = plein, 0, 0
        self.historique.append((c, c.rgba.copy()))
        self.historique = self.historique[-20:]
        r = self.vue.rayon
        trace = np.zeros((res.hauteur, res.largeur), np.uint8)
        pts = np.array(points, np.int32)
        for i, (x, y) in enumerate(pts):
            cv2.circle(trace, (int(x), int(y)), int(r), 255, -1, cv2.LINE_AA)
            if i:
                cv2.line(trace, tuple(pts[i - 1]), (int(x), int(y)), 255, int(2 * r), cv2.LINE_AA)
        douce = cv2.GaussianBlur(trace.astype(np.float32) / 255, (0, 0), max(1.0, r * 0.15))
        a = c.rgba[..., 3].astype(np.float32) / 255
        if self.vue.mode_pinceau == "ajouter":
            neuf = douce > a
            c.rgba[..., :3][neuf] = res.original_rgb[neuf]      # vraies couleurs de la photo
            a = np.maximum(a, douce)
        else:
            a = a * (1 - douce)
        c.rgba[..., 3] = np.round(a * 255).astype(np.uint8)
        self.b_annuler.setEnabled(True)
        self.b_sauver.setEnabled(True)
        self.maj_apercu()

    def annuler_trait(self):
        if self.historique:
            c, ancien = self.historique.pop()
            c.rgba = ancien
            self.maj_apercu()
        self.b_annuler.setEnabled(bool(self.historique))

    def sauver_retouches(self):
        try:
            self.sorties = export.tout_enregistrer(self.resultat, self.dossier, self.base, psd=self.options["psd"],
                                                   png=self.options["png"], textes=self.options["jsx"])
            self.b_sauver.setEnabled(False)
            self.l_etat.setText("Retouches enregistrées.")
        except Exception as e:
            QMessageBox.critical(self, "Problème", f"Impossible d'enregistrer.\n\n{e}")

    def ouvrir_dossier(self):
        if self.sorties:
            d = os.path.dirname(self.sorties.get("psd") or self.sorties.get("png") or "")
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    def aide(self):
        QMessageBox.information(self, "Aide", (
            "1. Ouvrez ou glissez une photo ou une affiche (JPG, PNG, TIFF… ou PDF).\n"
            "2. Si un élément n'est pas trouvé tout seul (un panneau, un mot…), cliquez sur "
            "« Entourer un élément à la main » et dessinez un rectangle autour.\n"
            "3. Cliquez sur « Décomposer ».\n"
            "4. Pour corriger un détourage : cliquez sur le calque dans la liste, choisissez "
            "« Ajouter » ou « Enlever », peignez sur l'image, puis « Enregistrer les retouches ».\n\n"
            "Les résultats sont rangés dans un dossier « … - calques », à côté de votre image.\n\n"
            "Textes modifiables : ouvrez le PSD dans Photoshop, puis Fichier > Scripts > Parcourir… "
            "et choisissez le fichier « textes modifiables.jsx ».\n\n"
            "Au premier lancement, le logiciel télécharge ses deux IA (environ 370 Mo). "
            "Ensuite, il fonctionne sans internet.\n\n"
            "Crerik Calques – Crerik-photography, avec l'IA Claude."))


def lancer():
    app = QApplication(sys.argv)
    app.setApplicationName("Crerik Calques")
    f = app.font(); f.setPointSize(11); app.setFont(f)
    w = Fenetre()
    w.show()
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        w.ouvrir(sys.argv[1])
    sys.exit(app.exec())
