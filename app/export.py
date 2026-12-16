"""Enregistrement : PSD (ou PSB) avec calques, PNG par élément, script pour textes modifiables."""
import json
import os
import re

import numpy as np
from PIL import Image


def nom_fichier(s):
    s = re.sub(r"[^\w .\-]", "", s, flags=re.UNICODE).strip()
    return s[:60] or "calque"


def nom_calque(s):
    """Photoshop range les noms de calques dans un vieil alphabet (Mac Roman) :
    on enlève les signes qu'il ne connaît pas (★, emoji…), les accents français restent."""
    propre = "".join(c for c in s if c.encode("mac_roman", errors="ignore"))
    propre = " ".join(propre.split()).strip()
    return propre[:60] or "Calque"


def enregistrer_psd(res, chemin):
    from psd_tools import PSDImage
    from psd_tools.api.layers import Group, PixelLayer

    grand = max(res.largeur, res.hauteur) > 30000
    if grand and not chemin.lower().endswith(".psb"):
        chemin = os.path.splitext(chemin)[0] + ".psb"
    psd = PSDImage.new("RGB", (res.largeur, res.hauteur))   # passe seul en PSB au-delà de 30 000 px

    ref = PixelLayer.frompil(Image.fromarray(res.original_rgb), psd, nom_calque("Image d'origine (référence)"), 0, 0)
    ref.visible = False
    groupes = {}
    for c in res.calques:
        if c.groupe == "Fond":
            PixelLayer.frompil(Image.fromarray(c.rgba, "RGBA").convert("RGB"), psd, nom_calque(c.nom), c.y, c.x)
            continue
        if c.groupe not in groupes:
            groupes[c.groupe] = Group.new(psd, nom_calque(c.groupe), open_folder=True)
        PixelLayer.frompil(Image.fromarray(c.rgba, "RGBA"), groupes[c.groupe], nom_calque(c.nom), c.y, c.x)
    psd.save(chemin)
    return chemin


def enregistrer_png(res, dossier):
    os.makedirs(dossier, exist_ok=True)
    for ancien in os.listdir(dossier):          # on retire les PNG d'un essai précédent
        if re.match(r"^\d\d - .*\.png$", ancien):
            os.remove(os.path.join(dossier, ancien))
    noms = []
    for i, c in enumerate(res.calques):
        if c.groupe == "Fond":
            img = Image.fromarray(c.rgba, "RGBA").convert("RGB")
        else:  # chaque élément sur toute la taille de l'image, pour garder sa place
            img = Image.new("RGBA", (res.largeur, res.hauteur), (0, 0, 0, 0))
            img.paste(Image.fromarray(c.rgba, "RGBA"), (c.x, c.y))
        n = f"{i:02d} - {nom_fichier(c.nom)}.png"
        img.save(os.path.join(dossier, n))
        noms.append(n)
    return noms


def enregistrer_script_textes(res, chemin_jsx):
    """Script Photoshop : ajoute un calque de texte MODIFIABLE par ligne, dans un groupe masqué."""
    textes = [c.texte for c in res.calques if c.texte]
    if not textes:
        return None
    lignes = [
        "// Crerik Calques - textes modifiables",
        "// Dans Photoshop : ouvrez le PSD, puis Fichier > Scripts > Parcourir... et choisissez ce fichier.",
        "#target photoshop",
        "app.preferences.rulerUnits = Units.PIXELS;",
        "app.preferences.typeUnits = TypeUnits.PIXELS;",
        "var doc = app.activeDocument;",
        "var g = doc.layerSets.add(); g.name = 'Textes modifiables';",
        "var data = " + json.dumps(textes, ensure_ascii=False) + ";",
        "for (var i = 0; i < data.length; i++) {",
        "  var t = data[i];",
        "  var l = g.artLayers.add(); l.kind = LayerKind.TEXT; l.name = t.texte;",
        "  var ti = l.textItem; ti.contents = t.texte;",
        "  ti.size = new UnitValue(Math.max(4, t.hauteur * 0.78), 'px');",
        "  var c = new SolidColor(); c.rgb.hexValue = t.couleur.substring(1); ti.color = c;",
        "  ti.justification = Justification.CENTER;",
        "  ti.position = [new UnitValue(t.cx, 'px'), new UnitValue(t.cy + t.hauteur * 0.28, 'px')];",
        "  if (Math.abs(t.angle) > 0.5) { l.rotate(t.angle, AnchorPosition.MIDDLECENTER); }",
        "}",
        "g.visible = false;",
        "alert('Textes ajoutés dans le groupe « Textes modifiables » (masqué).\\n"
        "Affichez-le et masquez le groupe « Textes » pour modifier les mots. Pensez à choisir la police.');",
    ]
    with open(chemin_jsx, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lignes))
    with open(os.path.splitext(chemin_jsx)[0] + ".txt", "w", encoding="utf-8") as f:
        f.write("Textes trouvés dans l'image (à vérifier, les accents peuvent manquer) :\n\n")
        for t in textes:
            f.write(f"- {t['texte']}   (couleur {t['couleur']})\n")
    return chemin_jsx


def tout_enregistrer(res, dossier, base, psd=True, png=True, textes=True):
    os.makedirs(dossier, exist_ok=True)
    sortie = {}
    if psd:
        sortie["psd"] = enregistrer_psd(res, os.path.join(dossier, base + " - calques.psd"))
    if png:
        d = os.path.join(dossier, base + " - éléments PNG")
        enregistrer_png(res, d)
        sortie["png"] = d
    if textes:
        j = enregistrer_script_textes(res, os.path.join(dossier, base + " - textes modifiables.jsx"))
        if j:
            sortie["jsx"] = j
    return sortie
