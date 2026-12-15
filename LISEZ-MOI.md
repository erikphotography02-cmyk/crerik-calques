# Crerik Calques

Logiciel gratuit pour Windows qui **décompose une photo ou une affiche en calques**.
Créé par Crerik-photography, avec l'IA Claude.

## Ce qu'il fait

1. Il **lit les textes** de l'image et met chaque ligne dans son propre calque.
2. Il **détoure les personnes, les logos et les objets**.
3. Il **reconstruit le fond** derrière tout ce qu'il a retiré.
4. Il enregistre :
   - un **PSD** avec les calques rangés (Fond, Sujets, Éléments, Textes), plus l'image d'origine masquée ;
   - **chaque élément en PNG** transparent, à sa place ;
   - un **script de textes modifiables** pour Photoshop (`.jsx`) et la liste des textes trouvés (`.txt`).

Tous les calques affichés redonnent **exactement** l'image d'origine.

## Utilisation

1. Ouvrez ou glissez une image ou un **PDF** dans la fenêtre (un PDF de plusieurs pages : choisissez la page).
2. Si un élément n'est pas trouvé tout seul (un panneau, un mot…), cliquez sur
   **« Entourer un élément à la main »** et dessinez un rectangle autour. Vous pouvez en dessiner plusieurs.
3. Cliquez sur **« Décomposer »**. La case **« Détourage très précis »** repasse l'IA en pleine
   résolution le long des contours (cheveux, doigts) : idéal pour les grandes photos, mais plus lent.
4. **Retoucher un détourage :** cliquez sur le calque dans la liste, choisissez le pinceau
   **Ajouter** (vert) ou **Enlever** (rouge), réglez la taille et peignez sur l'image.
   « Annuler le dernier coup » revient en arrière. Puis **« Enregistrer les retouches »**.
5. Les résultats sont dans le dossier **« nom de l'image - calques »**, à côté de l'image.

**Textes modifiables :** ouvrez le PSD dans Photoshop, puis *Fichier > Scripts > Parcourir…*
et choisissez le fichier `… - textes modifiables.jsx`. Un groupe « Textes modifiables » (masqué) est ajouté.
Affichez-le, masquez le groupe « Textes », puis choisissez la police. Vérifiez les mots :
la lecture automatique peut oublier des accents.

**Premier lancement :** le logiciel télécharge ses deux IA (environ 370 Mo, une seule fois).
Ensuite, il marche sans internet. Elles sont rangées dans `%LOCALAPPDATA%\CrerikCalques\modeles`.

## Limites

- Ce qui était caché derrière un élément est **inventé** par l'IA, pas retrouvé.
- Les polices d'origine ne sont pas reconnues.
- Un élément collé à un autre (ex. un panneau posé sur une personne) peut sortir avec lui :
  entourez-le à la main pour le séparer.

## Créer l'installateur (.exe) avec GitHub

1. Sur GitHub, créez un dépôt (par exemple `crerik-calques`).
2. Envoyez-y **tout le contenu** de ce dossier, y compris le dossier caché `.github`.
3. Onglet **Actions** > « Construire l'installateur Windows » > **Run workflow**.
4. Après 10 à 15 minutes, ouvrez la construction terminée : en bas, téléchargez
   **CrerikCalques-Installation** (un .zip qui contient l'installateur `.exe`).

Pour publier une version : créez une *release* avec une étiquette `v1.0` ; l'installateur y sera joint automatiquement.

## Pour les développeurs

```
pip install -r requirements.txt
python crerik_calques.py                       # fenêtre
python crerik_calques.py --decomposer image.jpg   # sans fenêtre
```
Modèles utilisés : IS-Net (détourage), LaMa (remplissage), RapidOCR (lecture des textes).
