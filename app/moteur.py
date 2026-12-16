"""Moteur de décomposition d'une photo ou d'une affiche en calques.

Étapes :
  1. repérage des textes (OCR)
  2. détourage des sujets et des objets (IA IS-Net)
  3. éléments ajoutés à la main (rectangle -> GrabCut)
  4. reconstruction du fond derrière tout ce qui est retiré (IA LaMa)
  5. calcul des calques pour que leur superposition redonne EXACTEMENT l'image d'origine
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import modeles


# ----------------------------------------------------------------------------- outils
def K(n):
    n = max(1, int(n)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def u8(a):
    return np.clip(a, 0, 255).astype(np.uint8)


def pages_pdf(chemin):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(chemin)
    try:
        return len(doc)
    finally:
        doc.close()


def lire_pdf(chemin, page=0, dpi=300, cote_max=8000):
    """Transforme une page de PDF en image (300 ppp, plus grand côté limité à 8000 px)."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(chemin)
    try:
        p = doc[page]
        l, h = p.get_size()                              # en points (1/72 de pouce)
        echelle = min(dpi / 72, cote_max / max(l, h))
        img = p.render(scale=echelle, fill_color=(255, 255, 255, 255)).to_numpy()
    finally:
        doc.close()
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    return cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR) if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def lire_image(chemin, page=0):
    if chemin.lower().endswith(".pdf"):
        return lire_pdf(chemin, page)
    data = np.fromfile(chemin, dtype=np.uint8)          # accepte les accents dans les chemins Windows
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Format d'image non reconnu")
    if img.dtype != np.uint8:                            # 16 bits -> 8 bits
        img = (img / 257).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:                              # transparence -> posée sur blanc
        a = img[..., 3:4].astype(np.float32) / 255
        img = u8(img[..., :3] * a + 255 * (1 - a))
    return img


def pushpull(img, trou):
    """Remplissage lisse (de secours) : moyenne multi-échelle des pixels connus."""
    valide = (trou == 0)
    niveaux = []
    cur = img * valide[..., None]
    w = valide.astype(np.float32)
    while min(cur.shape[:2]) > 4:
        niveaux.append((cur, w))
        cur, w = cv2.pyrDown(cur), cv2.pyrDown(w)
    res = cur / np.maximum(w, 1e-6)[..., None]
    for cur, w in reversed(niveaux):
        up = cv2.resize(res, (cur.shape[1], cur.shape[0]), interpolation=cv2.INTER_LINEAR)
        ww = np.clip(w * 3, 0, 1)[..., None]
        res = (cur / np.maximum(w, 1e-6)[..., None]) * ww + up * (1 - ww)
    return np.where(trou[..., None] > 0, res, img)


def alpha_min(o, b):
    """Plus petit alpha permettant de retrouver exactement o par-dessus b."""
    haut = np.where(o > b, (o - b) / np.maximum(255 - b, 1e-3), 0)
    bas = np.where(o < b, (b - o) / np.maximum(b, 1e-3), 0)
    return np.clip(np.maximum(haut, bas).max(2), 0, 1)


def finaliser(alpha_est, cible, dessous, support):
    """Calcule couleur + alpha (8 bits) du calque pour que alpha*couleur + (1-alpha)*dessous = cible."""
    a = np.maximum(alpha_est, alpha_min(cible, dessous) * (support > 0))
    a = np.where(support > 0, a, 0)
    a8 = np.round(a * 255) / 255
    a8 = np.where((a8 == 0) & (a > 0), 1 / 255, a8)
    am = a8[..., None]
    fg = dessous + (cible - dessous) / np.maximum(am, 1e-3)
    fg = np.where(am > 0, fg, cible)
    return np.clip(np.round(fg), 0, 255), a8


def proj_alpha(o, b, t):
    v = t - b
    return np.clip(((o - b) * v).sum(2) / np.maximum((v * v).sum(2), 1.0), 0, 1)


# ----------------------------------------------------------------------------- structures
@dataclass
class Calque:
    nom: str
    groupe: str            # "Fond", "Sujets", "Éléments", "Textes"
    rgba: np.ndarray       # image recadrée (RGBA, ordre RGB)
    x: int
    y: int
    texte: dict = None     # infos pour le texte modifiable


@dataclass
class Resultat:
    largeur: int
    hauteur: int
    original_rgb: np.ndarray
    calques: list = field(default_factory=list)   # du bas vers le haut
    ecart_max: float = 0.0


# ----------------------------------------------------------------------------- IA
class Detoureur:
    def __init__(self, progression=None):
        import onnxruntime as ort
        p = modeles.telecharger("isnet", progression)
        self.s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])

    def __call__(self, bgr):
        H, W = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
        x = (im.astype(np.float32) / max(float(im.max()), 1e-6) - 0.5).transpose(2, 0, 1)[None]
        out = self.s.run(None, {self.s.get_inputs()[0].name: x})[0][0, 0]
        out = (out - out.min()) / max(float(out.max() - out.min()), 1e-6)
        return cv2.resize(out.astype(np.float32), (W, H), interpolation=cv2.INTER_LANCZOS4).clip(0, 1)


def filtre_guide(bgr, p, r=9, eps=1e-3):
    """Recale les bords du masque sur les vrais contours de l'image (cheveux, doigts)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    box = lambda a: cv2.boxFilter(a, -1, (r, r))
    mI, mp = box(g), box(p)
    a = (box(g * p) - mI * mp) / (box(g * g) - mI * mI + eps)
    b = mp - a * mI
    q = np.clip(box(a) * g + box(b), 0, 1)
    bord = cv2.dilate(((p > 0.03) & (p < 0.97)).astype(np.uint8), K(7)) > 0
    return np.where(bord, q, p)


def affiner_detourage(bgr, p, detoureur, progression=None, tuiles=True):
    """Second passage de l'IA, recadré sur chaque grand sujet : bords bien plus précis."""
    H, W = p.shape
    m = (p > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    grands = [i for i in range(1, n) if st[i, 4] >= H * W * 0.03]
    out = p.copy()
    for k, i in enumerate(grands):
        x, y, w, h = st[i, :4]
        if w * h > 0.8 * H * W:          # le sujet remplit déjà l'image : rien à gagner
            continue
        mg = int(0.08 * max(w, h)) + 8
        x0, y0, x1, y1 = max(0, x - mg), max(0, y - mg), min(W, x + w + mg), min(H, y + h + mg)
        if progression:
            progression("Détourage précis des personnes…", 0.12 + 0.08 * k / max(len(grands), 1))
        pc = detoureur(bgr[y0:y1, x0:x1])
        # fondu près des bords du recadrage (sauf aux bords de l'image)
        fy = np.ones(y1 - y0, np.float32); fx = np.ones(x1 - x0, np.float32)
        r = max(4, mg // 2)
        if y0 > 0: fy[:r] = np.linspace(0, 1, r)
        if y1 < H: fy[-r:] = np.linspace(1, 0, r)
        if x0 > 0: fx[:r] = np.linspace(0, 1, r)
        if x1 < W: fx[-r:] = np.linspace(1, 0, r)
        f = fy[:, None] * fx[None, :]
        out[y0:y1, x0:x1] = pc * f + out[y0:y1, x0:x1] * (1 - f)
        # grandes photos (ex. 45 Mpx) : troisième passage par tuiles, le long des bords seulement
        if tuiles and max(x1 - x0, y1 - y0) > 1600:
            if progression:
                progression("Détourage très précis des contours…", 0.2)
            out[y0:y1, x0:x1] = affiner_bords_tuiles(bgr[y0:y1, x0:x1], out[y0:y1, x0:x1], detoureur)
    return filtre_guide(bgr, out)


def affiner_bords_tuiles(bgr, p, detoureur, taille=1024):
    """Repasse l'IA en pleine résolution sur des tuiles posées le long du contour.
    Le résultat n'est accepté que dans une bande étroite autour du contour déjà trouvé."""
    H, W = p.shape
    reduc = max(H, W) / 1024.0                       # finesse du passage précédent
    largeur = int(max(6, 2.5 * reduc))               # bande où l'on accepte la correction
    dur = (p > 0.5).astype(np.uint8)
    contour = cv2.morphologyEx(dur, cv2.MORPH_GRADIENT, K(3))
    contour |= ((p > 0.05) & (p < 0.95)).astype(np.uint8)
    bande = cv2.dilate(contour, K(2 * largeur + 1))
    if bande.sum() == 0:
        return p
    acc = np.zeros((H, W), np.float32)
    poids = np.zeros((H, W), np.float32)
    pas = int(taille * 0.7)
    fen = np.outer(np.hanning(taille), np.hanning(taille)).astype(np.float32) + 1e-3
    for ty in range(0, max(H - taille, 0) + pas, pas):
        for tx in range(0, max(W - taille, 0) + pas, pas):
            y0, x0 = min(ty, max(H - taille, 0)), min(tx, max(W - taille, 0))
            y1, x1 = min(y0 + taille, H), min(x0 + taille, W)
            if bande[y0:y1, x0:x1].sum() == 0:
                continue
            tuile = bgr[y0:y1, x0:x1]
            pt = detoureur(tuile)
            # une tuile sans contexte peut se tromper : on la recale sur le masque connu
            ref = p[y0:y1, x0:x1]
            if np.abs((pt > 0.5).astype(np.float32) - (ref > 0.5)).mean() > 0.15:
                continue
            w = fen[:y1 - y0, :x1 - x0]
            acc[y0:y1, x0:x1] += pt * w
            poids[y0:y1, x0:x1] += w
    ok = (poids > 0.05) & (bande > 0)
    fin = np.where(ok, acc / np.maximum(poids, 1e-6), p)
    douce = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), max(2, largeur / 3))
    return fin * douce + p * (1 - douce)


class Remplisseur:
    """Reconstruit le fond dans les trous : LaMa si disponible, sinon méthode simple."""

    def __init__(self, progression=None):
        self.s = None
        try:
            import onnxruntime as ort
            p = modeles.telecharger("lama", progression)
            self.s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        except Exception as e:
            self.erreur = str(e)

    def _lama(self, crop_bgr, crop_mask):
        h, w = crop_mask.shape
        img = cv2.resize(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_AREA)
        m = (cv2.resize(crop_mask, (512, 512), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
        noms = [i.name for i in self.s.get_inputs()]
        entree = {noms[0]: (img.astype(np.float32) / 255).transpose(2, 0, 1)[None],
                  noms[1]: m[None, None]}
        out = self.s.run(None, entree)[0][0].transpose(1, 2, 0)
        if out.max() <= 1.5:
            out = out * 255
        out = cv2.cvtColor(u8(out), cv2.COLOR_RGB2BGR)
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    def __call__(self, img, trou, progression=None):
        img = img.astype(np.float32).copy()
        if trou.max() == 0:
            return img
        H, W = trou.shape
        zones = cv2.dilate(trou, K(max(31, min(H, W) // 60)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(zones, 8)
        for i in range(1, n):
            x, y, w, h = st[i, :4]
            m = max(64, int(0.6 * max(w, h)))
            x0, y0 = max(0, x - m), max(0, y - m)
            x1, y1 = min(W, x + w + m), min(H, y + h + m)
            t = trou[y0:y1, x0:x1] * (lab[y0:y1, x0:x1] == i)
            if t.max() == 0:
                continue
            crop = img[y0:y1, x0:x1]
            rempli = None
            if self.s is not None:
                try:
                    rempli = self._lama(u8(crop), t)
                except Exception:
                    self.s = None          # modèle inutilisable : méthode de secours pour la suite
            if rempli is None:
                rempli = cv2.inpaint(u8(crop), t, 5, cv2.INPAINT_TELEA).astype(np.float32)
                rempli = np.where(t[..., None] > 0, (rempli + pushpull(crop, t)) / 2, crop)
            # hors du trou, on garde exactement les pixels d'origine (LaMa travaille en 512 px et les adoucit)
            rempli = np.where(t[..., None] > 0, rempli, crop)
            douce = cv2.GaussianBlur(t.astype(np.float32), (0, 0), 1.5)[..., None]
            douce = np.maximum(douce, (t > 0)[..., None].astype(np.float32))
            img[y0:y1, x0:x1] = crop * (1 - douce) + rempli * douce
            if progression:
                progression("Reconstruction du fond", i / max(n - 1, 1))
        return np.clip(img, 0, 255)          # le lissage peut dépasser 0-255 : on reste dans les couleurs réelles


def lecteur_texte():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


# ----------------------------------------------------------------------------- textes
def detecter_textes(bgr, ocr, score_min=0.5):
    H, W = bgr.shape[:2]
    f = min(1.0, 3000 / max(H, W))
    petit = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else bgr
    res, _ = ocr(petit)
    lignes = []
    for poly, txt, score in (res or []):
        if float(score) < score_min or not str(txt).strip():
            continue
        p = np.array(poly, np.float32) / f
        lignes.append({"poly": p, "texte": str(txt).strip(), "score": float(score)})
    return lignes


def masque_texte(O, ligne):
    """Masque des lettres d'une ligne de texte, couleur du texte, infos de placement."""
    H, W = O.shape[:2]
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(ligne["poly"])
    if rw < rh:                                  # on veut la largeur dans le sens de la ligne
        rw, rh, ang = rh, rw, ang - 90
    h = rh
    zone = np.zeros((H, W), np.uint8)
    box = cv2.boxPoints(((cx, cy), (rw + 1.2 * h, rh + 0.5 * h), ang)).astype(np.int32)
    cv2.fillPoly(zone, [box], 1)
    anneau = cv2.dilate(zone, K(max(5, h * 0.25))) - zone
    if anneau.sum() < 10 or zone.sum() < 10:
        return None
    B = np.median(O[anneau > 0], axis=0)
    d = np.linalg.norm(O - B, axis=2)
    dz = d[zone > 0]
    seuil, _ = cv2.threshold(u8(dz * (255 / max(dz.max(), 1))).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    seuil = max(seuil * max(dz.max(), 1) / 255, 28)
    lettres = ((d > seuil) & (zone > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(lettres, 8)
    propre = np.zeros_like(lettres)
    for i in range(1, n):
        if st[i, 4] >= max(3, h * h * 0.002):
            propre[lab == i] = 1
    if propre.sum() < 5:
        return None
    sel = O[propre > 0]
    dd = np.linalg.norm(sel - B, axis=1)
    T = sel[dd >= np.percentile(dd, 80)].mean(0)
    info = {"texte": ligne["texte"], "cx": float(cx), "cy": float(cy), "largeur": float(rw), "hauteur": float(h),
            "angle": float(ang), "couleur": "#%02x%02x%02x" % (int(T[2]), int(T[1]), int(T[0]))}
    info["aire"] = float(rw * rh)
    return propre, T, info


# ----------------------------------------------------------------------------- décomposition
def decomposer(bgr, rectangles=(), avec_textes=True, avec_sujets=True, progression=None, tres_precis=True):
    """bgr : image (uint8). rectangles : [(x, y, l, h), ...] éléments choisis à la main."""
    def prog(t, f):
        if progression:
            progression(t, f)

    O = bgr.astype(np.float32)
    H, W = bgr.shape[:2]
    diag = math.hypot(H, W)

    # 1. sujets et objets (IA) --------------------------------------------------
    p = None
    if avec_sujets:
        prog("Détourage des sujets…", 0.08)
        det = Detoureur(progression)
        p = affiner_detourage(bgr, det(bgr), det, progression, tuiles=tres_precis)

    # 2. textes -----------------------------------------------------------------
    textes = []
    if avec_textes:
        prog("Lecture des textes…", 0.25)
        lignes = detecter_textes(bgr, lecteur_texte())
        brut = [r for r in (masque_texte(O, l) for l in lignes) if r]
        # un pixel n'appartient qu'à une seule ligne : les petites lignes passent d'abord
        brut.sort(key=lambda r: r[2]["aire"])
        pris = np.zeros((H, W), np.uint8)
        for m, T, info in brut:
            m = m & (1 - pris)
            if m.sum() < 5:
                continue
            pris |= m
            textes.append((m, T, info))

    # 3. découpage des objets ---------------------------------------------------
    objets = []   # (nom, groupe, alpha_estimé, masque dur)
    selections = []
    for k, (x, y, w, h) in enumerate(rectangles, 1):
        prog("Éléments choisis à la main…", 0.35)
        x, y = max(0, int(x)), max(0, int(y))
        w, h = int(min(w, W - x)), int(min(h, H - y))
        if w < 4 or h < 4:
            continue
        m = np.zeros((H, W), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(bgr, m, (x, y, w, h), bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
            c = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
        except cv2.error:
            c = np.zeros((H, W), np.uint8)
        if c.sum() < 0.05 * w * h:
            c = np.zeros((H, W), np.uint8); c[y:y + h, x:x + w] = 1
        c = cv2.morphologyEx(c, cv2.MORPH_CLOSE, K(5))
        selections.append((f"Sélection {k}", c))
    toutes_sel = np.zeros((H, W), np.uint8)
    for _, c in selections:
        toutes_sel |= c

    if p is not None:
        brut_dur = ((p > 0.5) & (toutes_sel == 0)).astype(np.uint8)
        n0, lab0, st0, _ = cv2.connectedComponentsWithStats(brut_dur, 8)
        # petits éléments (logos, pictos) : un texte posé dedans en fait partie
        coques = []
        for i in range(1, n0):
            if H * W * 0.002 <= st0[i, 4] < H * W * 0.03:
                plein = np.zeros((H, W), np.uint8)
                cv2.fillConvexPoly(plein, cv2.convexHull(cv2.findNonZero((lab0 == i).astype(np.uint8))), 1)
                if st0[i, 4] > 0.55 * plein.sum():      # forme pleine (logo, picto), pas un mot
                    coques.append(plein)
        garde = []
        for m, T, info in textes:
            dedans = any(cq[int(np.clip(info["cy"], 0, H - 1)), int(np.clip(info["cx"], 0, W - 1))] for cq in coques)
            if dedans:
                continue
            for cq in coques:                      # le texte ne mord pas sur un logo voisin
                m = m & (1 - cq)
            if m.sum() >= 5:
                garde.append((m, T, info))
        textes = garde
        trou_txt0 = np.zeros((H, W), np.uint8)
        for m, T, info in textes:
            trou_txt0 |= cv2.dilate(m, K(5))
        dur = (brut_dur & (trou_txt0 == 0)).astype(np.uint8)
        for cq in coques:
            dur |= (cq & brut_dur)
        dur = cv2.morphologyEx(dur, cv2.MORPH_OPEN, K(3))
        n, lab, st, _ = cv2.connectedComponentsWithStats(dur, 8)
        comps = sorted([i for i in range(1, n) if st[i, 4] >= H * W * 0.002], key=lambda i: -st[i, 4])
        ns = ne = 0
        for i in comps:
            c = (lab == i).astype(np.uint8)
            grand = st[i, 4] >= H * W * 0.03
            if grand:
                ns += 1
                nom = "Sujet principal" if ns == 1 else f"Sujet {ns}"
            else:
                ne += 1
                nom = f"Élément {ne}"
                for cq in coques:
                    if (cq & c).sum() > 0.5 * c.sum():
                        c = np.maximum(c, cq * (p > 0.02).astype(np.uint8))
                        c = np.maximum(c, cv2.erode(cq, K(9)))
            zone = cv2.dilate(c, K(diag * 0.006)) & (1 - toutes_sel)
            a = np.maximum(p * zone, cv2.erode(c, K(3)).astype(np.float32))
            a[a < 0.02] = 0
            objets.append((nom, "Sujets" if grand else "Éléments", a, c))
    for nom, c in selections:
        a = cv2.GaussianBlur(c.astype(np.float32), (0, 0), 0.8)
        objets.append((nom, "Éléments", a, c))

    trou_txt = np.zeros((H, W), np.uint8)
    for m, T, info in textes:
        trou_txt |= cv2.dilate(m, K(max(7, info["hauteur"] * 0.18)))

    # 4. fond -------------------------------------------------------------------
    rempl = Remplisseur(progression)
    prog("Reconstruction derrière les textes…", 0.45)
    O_sans_txt = rempl(O, trou_txt) if trou_txt.max() else O.copy()
    trou_obj = np.zeros((H, W), np.uint8)
    for nom, g, a, c in objets:
        trou_obj |= cv2.dilate(((a > 0.02) | (c > 0)).astype(np.uint8), K(diag * 0.006))
    prog("Reconstruction du fond derrière les sujets…", 0.6)
    F = rempl(O_sans_txt, trou_obj) if trou_obj.max() else O_sans_txt.copy()

    # 5. calques exacts -----------------------------------------------------------
    prog("Création des calques…", 0.85)
    res = Resultat(W, H, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    res.calques.append(Calque("Fond reconstruit", "Fond", _rgba(F, np.ones((H, W), np.float32)), 0, 0))
    compo = F.copy()

    def ajouter(nom, groupe, a_est, cible, support, info=None):
        nonlocal compo
        c, a = finaliser(a_est, cible, compo, support)
        compo = c * a[..., None] + compo * (1 - a[..., None])
        ys, xs = np.where(a > 0)
        if len(xs) == 0:
            return
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        res.calques.append(Calque(nom, groupe, _rgba(c[y0:y1, x0:x1], a[y0:y1, x0:x1]), int(x0), int(y0), info))

    for nom, g, a, c in objets:
        sup = cv2.dilate(((a > 0.02) | (c > 0)).astype(np.uint8), K(diag * 0.006))
        ajouter(nom, g, a, O_sans_txt, sup)
    for k, (m, T, info) in enumerate(textes, 1):
        sup = cv2.dilate(m, K(max(7, info["hauteur"] * 0.18)))
        a_est = proj_alpha(O, compo, np.broadcast_to(T.astype(np.float32), O.shape)) * cv2.dilate(m, K(3))
        nom = info["texte"][:40] or f"Texte {k}"
        ajouter(nom, "Textes", a_est, O, sup, info)

    res.ecart_max = float(np.abs(compo - O).max())
    prog("Terminé", 1.0)
    return res


def _rgba(bgr_f, a):
    rgb = cv2.cvtColor(u8(np.round(bgr_f)), cv2.COLOR_BGR2RGB)
    return np.dstack([rgb, np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)])
