from pathlib import Path
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# path vari
DATASET_DIR = Path("data/hands")
METADATA_DIR = Path("data/metadata")
MODEL_PATH = Path("models/hand_landmarker.task")

OUTPUT_DIR = Path("output/final_full_dataset")
SAVE_OVERLAYS = True  
ROI_DIR = OUTPUT_DIR / "rois"
OVERLAY_DIR = OUTPUT_DIR / "overlays"
MASK_DIR = OUTPUT_DIR / "masks"

ROI_DIR.mkdir(parents=True, exist_ok=True)
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
MASK_DIR.mkdir(parents=True, exist_ok=True)

# MCP, PIP, DIP, TIP per ogni dito tranne il pollice poiché non possiede PIP e DIP
DORSAL_FINGERS = {
    "index":  (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring":   (13, 14, 15, 16),
    "pinky":  (17, 18, 19, 20),
}
ROI_TYPES = ("mcp", "pip", "dip", "nail")

# collegamenti tra landmark per disegnare scheletro mano
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def normalize(vector):
    """
    Restituisce un vettore unitario; rifiuta vettori di lunghezza quasi nulla.
    """
    length = np.linalg.norm(vector)
    if length < 1e-6:
        raise ValueError("Landmark troppo vicini")
    return vector / length


def get_roi(image, center, x_axis, y_axis, width, height, output_size=224):
    """
    Ritaglia una ROI orientata e la normalizza a output_size x output_size.
    Center e gli assi definiscono il rettangolo sull’immagine originale.
    Restituisce il ritaglio e i quattro vertici (in pixel) per i controlli.
    """
    x_axis = normalize(x_axis)
    y_axis = normalize(y_axis)

    # semi-assi che permettono di costruire i quattro angoli del rettangolo.
    half_x = x_axis * width / 2
    half_y = y_axis * height / 2

    corners = np.float32([
        center - half_x - half_y,
        center + half_x - half_y,
        center + half_x + half_y,
        center - half_x + half_y
    ])

    destination = np.float32([
        [0, 0],
        [output_size - 1, 0],
        [output_size - 1, output_size - 1],
        [0, output_size - 1]
    ])

    # trasforma il quadrilatero originale in un quadrato di dim. fissa.
    matrix = cv2.getPerspectiveTransform(corners, destination)

    roi = cv2.warpPerspective(
        image,
        matrix,
        (output_size, output_size),
        borderMode=cv2.BORDER_CONSTANT, # il bianco riempie eventuali zone esterne 
        borderValue=(255, 255, 255)
    )

    return roi, corners


def extract_palm_roi(image, points):
    """
    Definisce la ROI centrale del palmo usando landmark vicini alle dita.
    Non dipende dal landmark del polso poiché è spesso fuori inquadratura.
    """
    index_mcp = points[5]
    middle_mcp = points[9]
    pinky_mcp = points[17]
    middle_pip = points[10]

    # punto medio tra le basi di indice e mignolo
    base_center = (index_mcp + pinky_mcp) / 2

    x_axis = normalize(pinky_mcp - index_mcp)

    finger_direction = normalize(middle_pip - middle_mcp)

    y_axis = np.array([-x_axis[1], x_axis[0]])

    # orienta l’asse longitudinale verso il polso
    if np.dot(y_axis, finger_direction) > 0:
        y_axis = -y_axis

    palm_width = np.linalg.norm(pinky_mcp - index_mcp)

    # coefficienti empirici scelti in base ai test (posizione e ampiezza ROI)
    # proporzionali alla larghezza del palmo
    center = base_center + y_axis * palm_width * 0.45

    return get_roi(
        image,
        center,
        x_axis,
        y_axis,
        width=palm_width * 0.75,
        height=palm_width * 0.65
    )


def extract_dorsal_roi(image, points, joint_ids, region):
    """
    Estrae una ROI dorsale orientata, con dimensioni differenziate.
    """
    mcp_id, pip_id, dip_id, tip_id = joint_ids
    mcp, pip, dip, tip = (points[i] for i in joint_ids)

    # assi locali
    finger_axis = normalize(tip - mcp)
    across_axis = np.array([-finger_axis[1], finger_axis[0]])

    proximal = float(np.linalg.norm(pip - mcp))
    middle = float(np.linalg.norm(dip - pip))
    distal = float(np.linalg.norm(tip - dip))
    if min(proximal, middle, distal) < 1e-6:
        raise ValueError("Segmento del dito troppo corto")

    # trova il vicino piu' prossimo tra le altre tre dita.
    # la distanza serve solo da limite superiore della larghezza.
    finger_ids = (5, 9, 13, 17)
    if mcp_id not in finger_ids:
        raise ValueError(f"Dito non previsto: MCP {mcp_id}")

    position = finger_ids.index(mcp_id)

    def min_neighbor_distance(landmark_id):
        neighbors = []
        if position > 0:
            neighbors.append(landmark_id - 4)
        if position < len(finger_ids) - 1:
            neighbors.append(landmark_id + 4)
        return min(float(np.linalg.norm(points[landmark_id] - points[n])) for n in neighbors)

    if region == "mcp":
        center = mcp
        width = min(proximal * 0.50, min_neighbor_distance(mcp_id) * 0.62)
        height = proximal * 0.45
    elif region == "pip":
        center = pip
        width = proximal * 0.55
        height = proximal * 0.65
    elif region == "dip":
        center = dip
        width = min(middle * 0.62, min_neighbor_distance(dip_id) * 0.70)
        height = middle * 0.65
    elif region == "nail":
        center = dip + 0.75 * (tip - dip)
        width = min(distal * 0.80, min_neighbor_distance(tip_id) * 0.70)
        height = distal * 0.85
    else:
        raise ValueError(f"Regione dorsale sconosciuta: {region}")

    return get_roi(
        image, center, across_axis, finger_axis,
        width=width, height=height
    )


def draw_landmarks(image, points):
    """
    Disegna collegamenti, punti e indici dei 21 landmark sull’overlay.
    """
    for start, end in CONNECTIONS:
        a = tuple(np.round(points[start]).astype(int))
        b = tuple(np.round(points[end]).astype(int))
        cv2.line(image, a, b, (255, 180, 0), 2)

    for index, point in enumerate(points):
        x, y = np.round(point).astype(int)
        cv2.circle(image, (x, y), 5, (0, 255, 0), -1)
        cv2.putText(
            image,
            str(index),
            (x + 7, y - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 200),
            1
        )


def roi_inside_image(corners, image):
    """
    Verifica che tutti i vertici della ROI siano dentro l’immagine.
    """
    height, width = image.shape[:2]

    return np.all(
        (corners[:, 0] >= 0) &
        (corners[:, 0] < width) &
        (corners[:, 1] >= 0) &
        (corners[:, 1] < height)
    )


# parametri per il calcolo del punteggio di plausibilità dei landmark dell'intera mano
PLAUSIBLE_THRESHOLD = 0.80  # accettazione automatica
REJECT_THRESHOLD = 0.50  # sotto questa soglia non si estraggono ROI
VISIBLE_DIGIT_IDS = tuple(range(1, 21))  # indici dei landmark delle dita che devono essere sempre all'interno dell'immagine
MIN_PALM_RATIO = 0.12  # dimensione relativa minima del palmo
OUTSIDE_IDS = list(range(5, 21))  # landmark da considerare nel calcolo della penalità "outside" escludendo pollice e polso
OUTSIDE_MARGIN = 0.01  # tolleranza 1% del lato dell'immagine

FINGERS = {
    "thumb":  (1, 2, 3, 4),
    "index":  (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring":   (13, 14, 15, 16),
    "pinky":  (17, 18, 19, 20),
}

# peso di ciascuna penalità nel punteggio finale.
PENALTY_WEIGHTS = {
    "collapse":  0.5,   # punte delle dita vicine tra loro
    "order":     0.3,   # MCP non in ordine indice→mignolo
    "direction": 0.3,   # dita adiacenti non "parallele"
    "bones":     0.3,   # falangi troppo corte/lunghe rispetto al palmo
    "length":    0.2,   # lunghezza del dito fuori range
    "outside":   0.5,   # landmark delle dita lontani dall'immagine
    "size":      1.0    # dimensione del palmo insufficiente
}


def plausibility_score(points, image_shape):
    """
    Punteggio in [0, 1] sulla verosimiglianza anatomica dei 21 landmark.
    Usa solo rapporti rispetto alla larghezza del palmo (MCP 5 - MCP 17),
    non dipendendo dalla scala né dal polso spesso fuori inquadratura.
    Restituisce (score, dizionario delle penalità).
    """
    if (points is None or points.shape != (21, 2)
            or not np.all(np.isfinite(points))):
        return 0.0, {"invalid": 1.0}

    def d(a, b):
        return float(np.linalg.norm(points[a] - points[b]))

    palm_w = d(5, 17)
    if palm_w < 1e-6:
        return 0.0, {"invalid": 1.0}

    four = ("index", "middle", "ring", "pinky")
    mcps = [FINGERS[f][0] for f in four]
    tips = [FINGERS[f][3] for f in four]
    pairs = [(0, 1), (1, 2), (2, 3)]  # dita adiacenti

    pen = {}

    # collasso: le punte non devono avvicinarsi molto più delle basi
    vals = []
    for i, j in pairs:
        ratio = d(tips[i], tips[j]) / max(d(mcps[i], mcps[j]), 1e-6)
        vals.append(np.clip((0.5 - ratio) / 0.5, 0.0, 1.0))
    pen["collapse"] = float(np.mean(vals))

    # lunghezza di ogni falange rispetto alla larghezza del palmo
    bad = total = 0
    for ids in FINGERS.values():
        for a, b in zip(ids[:-1], ids[1:]):
            total += 1
            bad += not (0.10 <= d(a, b) / palm_w <= 1.0)
    pen["bones"] = bad / total

    # distanza MCP→punta (dita lunghe) in un range plausibile
    bad = sum(not (0.5 <= d(FINGERS[f][0], FINGERS[f][3]) / palm_w <= 1.8) for f in four)
    pen["length"] = bad / 4

    # direzioni MCP→punta di dita adiacenti: coseno >= 0.5 (< 60°)
    dirs = [points[t] - points[m] for m, t in zip(mcps, tips)]
    bad = 0
    for i, j in pairs:
        denom = np.linalg.norm(dirs[i]) * np.linalg.norm(dirs[j])
        cos = float(np.dot(dirs[i], dirs[j]) / denom) if denom > 1e-6 else -1.0
        bad += cos < 0.5
    pen["direction"] = bad / 3

    # ordine degli MCP lungo l'asse indice→mignolo (5 < 9 < 13 < 17).
    axis = (points[17] - points[5]) / palm_w
    t = [float(np.dot(points[m] - points[5], axis)) / palm_w for m in mcps]
    pen["order"] = sum(t[k + 1] <= t[k] for k in range(3)) / 3

    # landmark fuori dall'immagine
    h, w = image_shape[:2]
    mx, my = OUTSIDE_MARGIN * w, OUTSIDE_MARGIN * h
    q = points[OUTSIDE_IDS]
    outside = ((q[:, 0] < -mx) | (q[:, 0] > w - 1 + mx) | (q[:, 1] < -my) | (q[:, 1] > h - 1 + my))
    pen["outside"] = float(min(1.0, outside.sum() / 2))

    # controllo dimensione generale della mano in base alla dim. del palmo che deve essere verosimile
    palm_ratio = palm_w / max(h, w)
    pen["size"] = float(np.clip((MIN_PALM_RATIO - palm_ratio) / MIN_PALM_RATIO, 0.0, 1.0))
    score = 1.0 - sum(PENALTY_WEIGHTS[k] * v for k, v in pen.items())
    return float(max(0.0, score)), pen


def detect_once(resized, angle, rotation, landmarker, orig_w, orig_h):
    """
    Un tentativo per ogni rotazione. Restituisce (punti_originali, conf) o None.
    """
    rotated = resized if rotation is None else cv2.rotate(resized, rotation)
    rgb = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = landmarker.detect(mp_image)
    if not result.hand_landmarks:
        return None

    rotated_h, rotated_w = rotated.shape[:2]
    resized_h, resized_w = resized.shape[:2]
    points = np.array([[p.x * rotated_w, p.y * rotated_h] for p in result.hand_landmarks[0]], dtype=np.float32)

    # inversione della rotazione
    if angle == 90:
        points = np.column_stack([points[:, 1], resized_h - 1 - points[:, 0]])
    elif angle == 180:
        points = np.column_stack([resized_w - 1 - points[:, 0], resized_h - 1 - points[:, 1]])
    elif angle == 270:
        points = np.column_stack([resized_w - 1 - points[:, 1], points[:, 0]])

    points[:, 0] *= orig_w / resized_w
    points[:, 1] *= orig_h / resized_h

    # confidence score di MediaPipe usato come spareggio tra candidati (NON usato atm)
    conf = result.handedness[0][0].score if result.handedness else 0.0
    return points.astype(np.float32), float(conf)


# parametri per la validazione dei landmark tramite segmentazione
MASK_MIN_FRACTION = 0.03  # superficie minima maschera (3% dell'immagine)
MASK_MAX_FRACTION = 0.75  # superficie massima della maschera
MASK_MARGIN_PALM = 0.025  # margine di tolleranza della maschera palmare
MASK_MIN_INSIDE = 15  # n.minimo di landmark che devono trovarsi all'interno della maschera
MIN_CHROMA_THR = 5.0  # distanza cromatica per distinguere mano e sfondo


def _fill_holes(mask):
    """
    Riempie i buchi interni della maschera binaria,
    preservando lo sfondo esterno.
    """
    h, w = mask.shape
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(padded, flood, (0, 0), 255)
    holes = cv2.bitwise_not(padded)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def hand_mask(image):
    """
    Crea una maschera della mano per distanza di colore (a,b) dallo sfondo.
    Restituisce (maschera, motivo).
    """
    h, w = image.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    # colore dello sfondo: mediana dei pixel piu' chiari della cornice
    b = max(3, int(0.03 * min(h, w)))
    ring = np.zeros((h, w), bool)
    ring[:b] = ring[-b:] = True
    ring[:, :b] = ring[:, -b:] = True
    border = lab[ring]
    bright = border[border[:, 0] >= np.percentile(border[:, 0], 50)]
    bg = np.median(bright, axis=0)

    # distanza di colore dallo sfondo nei soli canali a,b
    dist = np.hypot(lab[..., 1] - bg[1], lab[..., 2] - bg[2])
    d8 = np.clip(dist * 8, 0, 255).astype(np.uint8)
    otsu_thr, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(otsu_thr), MIN_CHROMA_THR * 8)
    mask = np.where(d8 > thr, 255, 0).astype(np.uint8)

    # pulizia
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = _fill_holes(mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None, "no_component"
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = np.where(labels == main, 255, 0).astype(np.uint8)
    fraction = np.count_nonzero(mask) / float(mask.size)
    if not (MASK_MIN_FRACTION <= fraction <= MASK_MAX_FRACTION):
        return None, "implausible_mask_area"
    return mask, "valid"


def save_mask_diagnostic(image, image_path, aspect, points=None):
    """
    Salva la maschera binaria utilizzata, evidenziando i landmark sulle dita:
    verde --> dentro la maschera, rosso --> fuori
    """
    mask, reason = hand_mask(image)
    name = f"{image_path.stem}_{aspect.replace(' ', '_')}"
    annotated_path = MASK_DIR / f"{name}_mask_landmarks.png"

    if mask is None:
        return reason
    marked = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    if points is not None and np.shape(points) == (21, 2) and np.isfinite(points).all():
        h, w = mask.shape
        palm_w = float(np.linalg.norm(points[17] - points[5]))
        if DRAW_FINGER_HULLS and TIP_CHECK == "finger":
            for finger in FINGER_LANES:
                hull = _finger_hull(mask, points, finger, palm_w)
                if hull is not None:
                    cv2.polylines(marked, [hull.astype(np.int32)], True, (255, 160, 0), 1, cv2.LINE_AA)
        outside = set(_outside_ids(mask, points, mask.shape)[0])
        for i in range(5, 21):
            x, y = (int(round(float(z))) for z in points[i])
            color = (0, 0, 255) if i in outside else (0, 200, 0)
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(marked, (x, y), 5, color, -1, cv2.LINE_AA)
                cv2.putText(marked, str(i), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(marked, f"QC mask / {reason}", (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(annotated_path), marked):    
        raise OSError(f"Salvataggio preview maschera fallito: {annotated_path}")
    return reason


TIP_IDS = (8, 12, 16, 20)  # landmark delle punte delle 4 dita
TIP_CHECK = "finger"
MASK_MAX_OUTSIDE = 16 - MASK_MIN_INSIDE  # landmark fuori tollerati (qui 1)
DRAW_FINGER_HULLS = False  # True: disegna il contorno di ogni dito nella preview
FINGER_LANES = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
LANE_MIN_PIXELS = 200  # sotto questa soglia il dito e' non verificabile


def _finger_hull(mask, points, finger, palm_w):
    """
    Calcola l'inviluppo convesso dei pixel della maschera
    appartenenti alla regione finale di un dito, definita da
    una corsia orientata lungo l'asse MCP-DIP, la cui larghezza
    dipende dalla distanza laterale dalle dita adiacenti.
    La corsia viene costruita senza utilizzare la posizione
    del TIP poiché è il landmark che si vuole validare.
    Restituisce i vertici dell'inviluppo convesso
    (N x 1 x 2, float32) oppure None.
    """
    mcp_id, dip_id = finger[0], finger[2]
    mcp, dip = points[mcp_id], points[dip_id]
    axis = dip - mcp  # asse del dito
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return None
    u = axis / length
    v = np.array([-u[1], u[0]], dtype=np.float32)

    dip_ids = (7, 11, 15, 19)
    pos = dip_ids.index(dip_id)
    neighbours = [dip_ids[k] for k in (pos - 1, pos + 1) if 0 <= k < 4]
    # distanza laterale perpendicolare al dito dai DIP vicini
    spacing = min(abs(float(np.dot(dip - points[n], v))) for n in neighbours)
    half = float(np.clip(0.5 * spacing, 0.08 * palm_w, 0.25 * palm_w))
    # Estensione longitudinale della corsia a partire dal DIP
    # pari al 70% della larghezza di riferimento del palmo.
    a_max = 0.7 * palm_w

    corners = np.array([dip + v * half, dip - v * half, dip + u * a_max + v * half, dip + u * a_max - v * half])
    h, w = mask.shape[:2]
    x0 = int(max(0, np.floor(corners[:, 0].min())))
    x1 = int(min(w, np.ceil(corners[:, 0].max()) + 1))
    y0 = int(max(0, np.floor(corners[:, 1].min())))
    y1 = int(min(h, np.ceil(corners[:, 1].max()) + 1))
    if x1 <= x0 or y1 <= y0:
        return None
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    if xs.size == 0:
        return None
    pts = np.column_stack([xs + x0, ys + y0]).astype(np.float32)
    rel = pts - dip
    a = rel @ u
    s = rel @ v
    keep = (a >= -0.1 * palm_w) & (a <= a_max) & (np.abs(s) <= half)
    if int(keep.sum()) < LANE_MIN_PIXELS:
        return None
    return cv2.convexHull(pts[keep])


def _outside_ids(mask, points, image_shape):
    """
    Restituisce gli ID dei landmark esterni alla regione
    della mano, il numero di landmark controllati,
    le distanze con segno delle punte dal rispettivo
    inviluppo convesso e gli ID delle punte non verificabili.
    """
    h, w = image_shape[:2]
    palm_w = float(np.linalg.norm(points[17] - points[5]))
    margin = int(np.clip(round(palm_w * MASK_MARGIN_PALM), 2, 16))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
    tolerant = cv2.dilate(mask, kernel)

    outside = []
    for i in range(5, 21):
        if TIP_CHECK == "finger" and i in TIP_IDS:
            continue
        x, y = (int(round(float(v))) for v in points[i])
        if not (0 <= x < w and 0 <= y < h and tolerant[y, x] != 0):
            outside.append(i)

    tip_margins = {}
    unverifiable = []
    if TIP_CHECK == "finger":
        for finger in FINGER_LANES:
            tip_id = finger[3]
            tip = points[tip_id]
            if not (0 <= float(tip[0]) < w and 0 <= float(tip[1]) < h):
                outside.append(tip_id)
                tip_margins[tip_id] = None
                continue
            hull = _finger_hull(mask, points, finger, palm_w)
            if hull is None:
                # segnala come 'non verificabile'.
                unverifiable.append(tip_id)
                tip_margins[tip_id] = None
                x, y = np.rint(tip).astype(int)
                if not (0 <= x < w and 0 <= y < h and tolerant[y, x] != 0):
                    outside.append(tip_id)
                continue
            m = float(cv2.pointPolygonTest(hull, (float(tip[0]), float(tip[1])), True))
            tip_margins[tip_id] = m
            if m < -margin:
                outside.append(tip_id)
    return sorted(outside), 16, tip_margins, unverifiable


def check_landmarks_in_mask(mask, points, image_shape):
    """
    Controlla 16 punti delle dita con tolleranza vicino al bordo.
    """
    if mask is None:
        return {"status": "unavailable", "inside": None, "outside": None}
    if points is None or points.shape != (21, 2) or not np.isfinite(points).all():
        return {"status": "mismatch", "inside": 0, "outside": 16}

    outside, checked, tip_margins, unverifiable = _outside_ids(mask, points, image_shape)
    vals = [m for m in tip_margins.values() if m is not None]
    status = ("unverifiable" if unverifiable else
              "ok" if len(outside) <= MASK_MAX_OUTSIDE else "mismatch")
    return {"status": status, "inside": checked - len(outside),
            "outside": len(outside), "tip_margin_min": round(min(vals), 1) if vals else None,
            "tip_unverifiable_ids": unverifiable}


# soglie euristiche per individuare errori geometrici gravi come palmi collassati o landmark troppo vicini.
SEVERE_MIN_PALM_FRACTION = 0.035  # largh. minima palmo (3.5% del lato maggiore dell'immagine)
SEVERE_MIN_BONE_FRACTION = 0.005  # lungh. minima segmento osseo (0.5% della larghezza del palmo)


def severe_landmark_error(points, image_shape):
    """
    Rifiuta coordinate non valide o scheletri collassati.
    """
    if (points is None or np.shape(points) != (21, 2) or not np.all(np.isfinite(points))):
        return "invalid_coordinates"
    height, width = image_shape[:2]
    palm_w = float(np.linalg.norm(points[17] - points[5]))
    if palm_w < SEVERE_MIN_PALM_FRACTION * max(height, width):
        return "collapsed_palm"
    for ids in FINGERS.values():
        for a, b in zip(ids[:-1], ids[1:]):
            if float(np.linalg.norm(points[a] - points[b])) < SEVERE_MIN_BONE_FRACTION * palm_w:
                return "degenerate_bone"
    return None


def classify_candidate(points, image_shape, mask):
    """
    Classifica il candidato come ok, review o rejected.
    Restituisce lo stato e le informazioni diagnostiche
    relative ai controlli di qualità.
    """
    severe = severe_landmark_error(points, image_shape)
    if severe:
        return "rejected", {"reason": severe, "score": 0.0,
                            "penalties": {"severe": 1.0},
                            "silhouette": {"status": "unavailable", "inside": None,
                                           "outside": None}, "outside_ids": []}

    score, penalties = plausibility_score(points, image_shape)
    silhouette = check_landmarks_in_mask(mask, points, image_shape)
    reasons = []
    if score < PLAUSIBLE_THRESHOLD:
        reasons.append("geometry_review")
    if silhouette["status"] == "mismatch":
        reasons.append("silhouette_review")
    elif silhouette["status"] == "unavailable":
        reasons.append("mask_unavailable")
    elif silhouette["status"] == "unverifiable":
        reasons.append("tip_unverifiable_review")

    outside_ids = (_outside_ids(mask, points, image_shape)[0]
                   if mask is not None else [])

    status = "review" if reasons else "ok"
    return status, {"reason": ";".join(reasons) or "none", "score": score,
                    "penalties": penalties, "silhouette": silhouette,
                    "outside_ids": outside_ids}


def landmarks_outside_frame(points, image_shape, indices=VISIBLE_DIGIT_IDS):
    """
    Indici dei landmark fuori dall'immagine. Controlla tutti i landmark
    delle dita (1-20) tranne il polso (0) poiché non viene utilizzato
    nel calcolo delle feature geometriche.
    """
    if points is None or np.shape(points) != (21, 2) or not np.isfinite(points).all():
        return list(indices)
    h, w = image_shape[:2]
    return [int(i) for i in indices if not (0 <= float(points[i, 0]) < w and 0 <= float(points[i, 1]) < h)]


def detect_with_rotations(image, landmarker, aspect):
    """
    Rileva i landmark della mano provando diverse risoluzioni
    e rotazioni dell'immagine.
    Accetta il primo candidato che supera i controlli di qualità.
    Se nessun candidato li supera completamente seleziona il migliore
    tra quelli classificati come review, purché il suo punteggio
    raggiunga la soglia minima di plausibilità.
    Per le immagini dorsali richiede inoltre che i landmark delle
    quattro dita (5-20) siano tutti all'interno dell'inquadratura.
    In caso di rifiuto, conserva le informazioni diagnostiche
    senza utilizzare i landmark per l'estrazione delle ROI.
    Restituisce (landmark, dimensione massima, rotazione, punteggio di
    plausibilità, informazioni diagnostiche).
    """
    height, width = image.shape[:2]
    mask, mask_reason = hand_mask(image)
    sizes = (640, 960, 1280)
    rotations = (
        (0, None),
        (90, cv2.ROTATE_90_CLOCKWISE),
        (180, cv2.ROTATE_180),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
    )
    attempts = 0
    detections = 0
    best_review = None
    best_rejected = None
    best_out_of_frame = None
    dorsal = aspect.startswith("dorsal")

    def pack(candidate, selection_reason, quality, attempts, detections):
        """
        Organizza le informazioni del candidato selezionato per il CSV.
        """
        points, size, angle, qc, _confidence = candidate
        sil = qc["silhouette"]
        info = {
            "selection_reason": selection_reason,
            "landmark_qc": quality,
            "qc_reason": qc["reason"],
            "mask_status": sil["status"],
            "mask_reason": mask_reason,
            "mask_inside": sil["inside"],
            "mask_outside": sil["outside"],
            "mask_outside_ids": qc["outside_ids"],
            "mask_tip_margin_min": sil.get("tip_margin_min"),
            "mask_tip_unverifiable_ids": sil.get("tip_unverifiable_ids", []),
            "detection_attempts": attempts,
            "detections": detections,
            "geometry_ok": qc["score"] >= PLAUSIBLE_THRESHOLD,
            "plausibility_score": round(float(qc["score"]), 3),
            "geometry_penalties": json.dumps(qc["penalties"], ensure_ascii=False),
        }
        return points, size, angle, qc["score"], info

    def reject_candidate(candidate, reason):
        """
        Restituisce le informazioni del candidato rifiutato,
        conservando i landmark per l'analisi degli errori e la generazione
        delle anteprime. Restituisce None.
        """
        points, size, angle, qc, _confidence = candidate
        sil = qc["silhouette"]
        return None, None, None, None, {
            "selection_reason": reason,
            "landmark_qc": "rejected",
            "qc_reason": reason,
            "mask_status": sil["status"],
            "mask_reason": mask_reason,
            "mask_inside": sil["inside"],
            "mask_outside": sil["outside"],
            "mask_outside_ids": qc["outside_ids"],
            "mask_tip_margin_min": sil.get("tip_margin_min"),
            "mask_tip_unverifiable_ids": sil.get("tip_unverifiable_ids", []),
            "detection_attempts": attempts,
            "detections": detections,
            "geometry_ok": False,
            "plausibility_score": round(float(qc["score"]), 3),
            "geometry_penalties": json.dumps(qc["penalties"], ensure_ascii=False),
            "rejected_points": points.tolist(),
            "image_outside_ids": landmarks_outside_frame(points, image.shape),
        }

    for size in sizes:
        scale = min(1.0, size / max(height, width))
        resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for angle, rotation in rotations:
            attempts += 1
            det = detect_once(resized, angle, rotation, landmarker, width, height)
            if det is None:
                continue
            detections += 1
            points, confidence = det
            quality, qc = classify_candidate(points, image.shape, mask)
            candidate = (points, size, angle, qc, confidence)
            if dorsal and landmarks_outside_frame(points, image.shape, indices=range(5, 21)):
                if best_out_of_frame is None or qc["score"] > best_out_of_frame[3]["score"]:
                    best_out_of_frame = candidate
                continue

            if quality == "ok":
                return pack(candidate, "accepted_first" if attempts == 1 else "accepted_after_retry", quality, attempts, detections)
            if quality == "review":
                def review_rank(c):
                    q = c[3]
                    sil = q["silhouette"]
                    return (q["score"],
                            sil["inside"] if sil["inside"] is not None else -1)
                if best_review is None or review_rank(candidate) > review_rank(best_review):
                    best_review = candidate
            elif best_rejected is None or qc["score"] > best_rejected[3]["score"]:
                best_rejected = candidate

    if best_review is not None:
        if best_review[3]["score"] < REJECT_THRESHOLD:
            return reject_candidate(best_review, "rejected_low_score")
        return pack(best_review, "review_after_retries", "review",
                    attempts, detections)

    if best_out_of_frame is not None and dorsal:
        return reject_candidate(best_out_of_frame, "rejected_dorsal_out_of_frame")
    if best_rejected is not None:
        return reject_candidate(best_rejected, "rejected_severe_geometry")

    return None, None, None, None, {
        "selection_reason": "no_detection", "landmark_qc": "not_evaluated",
        "qc_reason": "no_detection", "mask_status": "unavailable",
        "mask_reason": mask_reason, "mask_inside": None, "mask_outside": None,
        "mask_outside_ids": [], "detection_attempts": attempts,
        "detections": 0, "geometry_ok": False,
        "image_outside_ids": [],
    }


def extract_geometry_features(points):
    """
    Calcola 16 descrittori geometrici 2D da 21 landmark della mano.
    Le distanze sono normalizzate rispetto alla distanza fra gli MCP
    di indice (5) e mignolo (17) per attenuare l'effetto della scala.
    Le misure dipendono comunque da posa e prospettiva della mano.
    """
    def dist(a, b):
        """
        Calcola la distanza euclidea tra due landmark.
        """
        return float(np.linalg.norm(points[a] - points[b]))

    reference = dist(5, 17)
    if not np.isfinite(reference) or reference < 1e-6:
        raise ValueError("Riferimento geometrico non valido")

    # lunghezza proiettata di ciascun dito: somma dei segmenti ossei.
    chains = {
        "thumb": [1, 2, 3, 4],
        "index": [5, 6, 7, 8],
        "middle": [9, 10, 11, 12],
        "ring": [13, 14, 15, 16],
        "pinky": [17, 18, 19, 20],
    }
    lengths = {
        finger: sum(dist(a, b) for a, b in zip(ids[:-1], ids[1:]))
        for finger, ids in chains.items()
    }

    features = {
        f"length_{finger}_norm": length / reference
        for finger, length in lengths.items()
    }

    # distanze normalizzate fra basi (MCP) delle dita adiacenti.
    for name, a, b in [
        ("index_middle", 5, 9),
        ("middle_ring", 9, 13),
        ("ring_pinky", 13, 17),
    ]:
        features[f"mcp_{name}_norm"] = dist(a, b) / reference

    # rapporti rispetto al dito medio, per confrontare proporzioni.
    middle_length = lengths["middle"]
    if middle_length < 1e-6:
        raise ValueError("Lunghezza dito medio non valida")
    for finger in ("thumb", "index", "ring", "pinky"):
        features[f"ratio_{finger}_middle"] = lengths[finger] / middle_length

    # angoli di apertura tra dita vicine (sensibili alla posa).
    directions = {
        finger: points[ids[-1]] - points[ids[0]]
        for finger, ids in chains.items()
    }
    for first, second in [
        ("thumb", "index"),
        ("index", "middle"),
        ("middle", "ring"),
        ("ring", "pinky"),
    ]:
        a = normalize(directions[first])
        b = normalize(directions[second])
        cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))
        features[f"angle_{first}_{second}_deg"] = float(
            np.degrees(np.arccos(cosine))
        )

    if not np.all(np.isfinite(list(features.values()))):
        raise ValueError("Feature geometriche non finite")
    return features


def process_image(image_path, aspect, landmarker):
    """
    Esegue il preprocessing di un'immagine: si occupa del rilevamento dei
    landmark, dell'estrazione delle feature geometriche e delle ROI, e della
    generazione degli overlay. Per il palmo ci si aspetta 1 ROI, per il dorso 
    16 ROI. Restituisce un dizionario contenente i risultati dell'elaborazione
    e le informazioni varie utilizzate per la generazione del CSV.
    """ 
    image = cv2.imread(str(image_path))

    expected = 1 if aspect.startswith("palmar") else 16

    stats = {
        "hand_detected": False,
        "roi_expected": expected,
        "roi_saved": 0,
        "roi_discarded": 0,
        "max_size": None,
        "rotation": None,
        "status": "unknown",
        "geometry_status": "not_attempted"
    }

    if image is None:
        print(f"Impossibile aprire: {image_path}")
        stats["status"] = "image_error"
        return stats

    # Rileva e seleziona i landmark della mano provando diverse risoluzioni e rotazioni dell'immagine.
    points, max_size, angle, score, qc = detect_with_rotations(image, landmarker, aspect)

    # registra i risultati dei quality control geometrici e se i landmark
    # sono all'interno o meno alla maschera della mano
    stats["detection_attempts"] = qc["detection_attempts"]
    stats["selection_reason"] = qc["selection_reason"]
    stats["silhouette_status"] = qc["mask_status"]
    stats["silhouette_reason"] = qc["mask_reason"]
    stats["silhouette_inside"] = qc["mask_inside"]
    stats["silhouette_outside"] = qc["mask_outside"]
    stats["geometry_ok"] = qc["geometry_ok"]
    stats["plausibility_score"] = qc.get("plausibility_score")
    stats["landmark_qc"] = qc["landmark_qc"]
    stats["qc_reason"] = qc["qc_reason"]
    stats["geometry_penalties"] = qc.get("geometry_penalties")
    stats["silhouette_outside_ids"] = ";".join(map(str, qc["mask_outside_ids"]))
    stats["tip_margin_min"] = qc.get("mask_tip_margin_min")
    stats["tip_unverifiable_ids"] = ";".join(map(str, qc.get("mask_tip_unverifiable_ids", [])))

    # verifica che i landmark non siano fuori inquadratura
    outside_image = (landmarks_outside_frame(points, image.shape) if points is not None
                     else qc.get("image_outside_ids", []))
    
    stats["image_outside_ids"] = ";".join(map(str, outside_image))
    stats["geometry_measurable"] = bool(points is not None and not outside_image)
    stats["roi_eligible"] = bool(points is not None)

    # genera maschera 
    preview_points = points
    if preview_points is None and qc.get("rejected_points") is not None:
        preview_points = np.asarray(qc["rejected_points"], dtype=np.float32)
    try:
        stats["mask_preview_reason"] = save_mask_diagnostic(
            image, image_path, aspect, preview_points)

        stats["mask_preview_status"] = (
            "saved" if stats["mask_preview_reason"] == "valid"
            else "unavailable"
        )
    except (cv2.error, OSError) as error:
        stats["mask_preview_status"] = "write_error"
        stats["mask_preview_reason"] = str(error)
        print(f"Errore nella preview della maschera: {image_path.name}: {error}")

    if points is None:
        print(f"Nessun candidato accettato: {image_path.name} ({qc['selection_reason']})")
        failure = qc["selection_reason"]
        stats["status"] = ("no_hand" if failure == "no_detection" else
                           "rejected_low_score" if failure == "rejected_low_score" else
                           "dorsal_out_of_frame" if failure == "rejected_dorsal_out_of_frame" else
                           "implausible_landmarks")
        stats["roi_details"] = {}
        stats["hand_detected"] = qc["detections"] > 0
        if SAVE_OVERLAYS:
            aspect_name = aspect.replace(" ", "_")
            overlay_path = OVERLAY_DIR / f"{image_path.stem}_{aspect_name}_overlay.jpg"
            marked = image.copy()
            rejected_points = qc.get("rejected_points")
            if rejected_points is not None:
                draw_landmarks(marked, np.asarray(rejected_points, dtype=np.float32))
            cv2.putText(marked, stats["status"].upper(), (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3, cv2.LINE_AA)
            stats["overlay_status"] = (
                "no_hand_original_saved" if cv2.imwrite(str(overlay_path), marked,
                           [cv2.IMWRITE_JPEG_QUALITY, 85]) else "write_error"
            )
        return stats

    stats["hand_detected"] = True
    stats["max_size"] = max_size
    stats["rotation"] = angle
    stats["plausibility_score"] = round(float(score), 3)
    stats["landmarks_plausible"] = bool(score >= PLAUSIBLE_THRESHOLD)

    # estrae feature geometriche solo se tutti i landmark tranne il polso sono all'interno dell'immagine
    if outside_image:
        stats["geometry_status"] = "not_measurable_out_of_frame"
        stats["geometry_measurable"] = False
    else:
        try:
            stats["geometry_features"] = extract_geometry_features(points)
            stats["geometry_status"] = "success"
        except ValueError as error:
            stats["geometry_status"] = "invalid_geometry"
            stats["geometry_measurable"] = False
            print(f"Geometria non valida: {image_path.name} - {error}")

    # coord. vengono salvate in pixel in modod a ricostruirle senza rieseguire il rilevamento con mediapipe
    stats["landmarks_xy"] = points.tolist()

    overlay = image.copy()
    roi_status = {}
    roi_results = {}

    # estrazione ROI palmo
    if aspect.startswith("palmar"):
        try:
            roi_results["palm_center"] = extract_palm_roi(image, points)
        except (ValueError, cv2.error) as error:
            stats["roi_discarded"] += 1
            roi_status["palm_center"] = "extraction_error"
            print(f"ROI palmare non calcolabile: {image_path.name}: {error}")

    # estrazione 16 ROI dorsali
    elif aspect.startswith("dorsal"):
        for finger, joint_ids in DORSAL_FINGERS.items():
            for region in ROI_TYPES:
                name = f"{finger}_{region}"
                try:
                    roi_results[name] = extract_dorsal_roi(
                        image, points, joint_ids, region
                    )
                except (ValueError, cv2.error) as error:
                    stats["roi_discarded"] += 1
                    roi_status[name] = "extraction_error"
                    print(f"ROI non calcolabile: {image_path.name} - {name}: {error}")

    aspect_name = aspect.replace(" ", "_")
    prefix = f"{image_path.stem}_{aspect_name}"

    # colori OpenCV in BGR: viola MCP, verde PIP, arancione DIP,
    # giallo unghia e ciano per il palmo. Le ROI fuori bordo sono rosse.
    region_colors = {
        "mcp": (180, 70, 220),
        "pip": (40, 190, 40),
        "dip": (20, 150, 255),
        "nail": (0, 225, 225),
        "palm_center": (255, 200, 30),
    }
    # abbreviazioni
    finger_codes = {"index": "I", "middle": "M", "ring": "R", "pinky": "P"}

    # verifica validità di ogni ROI estratta
    for name, (roi, corners) in roi_results.items():
        region = name.rsplit("_", 1)[-1] if aspect.startswith("dorsal") else "palm_center"
        valid = roi_inside_image(corners, image)
        roi_path = ROI_DIR / f"{prefix}_{name}.jpg"
        if not valid:
            stats["roi_discarded"] += 1
            roi_status[name] = "out_of_bounds"
            print(f"ROI fuori dai confini: {image_path.name} - {name}")
        elif not cv2.imwrite(str(roi_path), roi):
            stats["roi_discarded"] += 1
            roi_status[name] = "write_error"
            print(f"Errore salvataggio ROI: {roi_path}")
        else:
            stats["roi_saved"] += 1
            roi_status[name] = "saved"

        # disegna contorno ROI sull'immagine dell'overlay
        polygon = np.round(corners).astype(np.int32)
        color = region_colors[region] if roi_status[name] == "saved" else (0, 0, 255)
        cv2.polylines(overlay, [polygon], True, color, 2)
        label = name
        if region != "palm_center":
            finger = name.rsplit("_", 1)[0]
            label = f"{finger_codes[finger]}-{region.upper()}"
        x, y = (int(v) for v in polygon[0])
        x = max(2, min(image.shape[1] - 2, x))
        y = max(15, min(image.shape[0] - 4, y))
        cv2.putText(overlay, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

    # disegna i landmark sopra i contorni
    draw_landmarks(overlay, points)
    if qc["landmark_qc"] == "review":
        cv2.putText(overlay, "QC: REVIEW", (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 140, 255), 2, cv2.LINE_AA)

    if SAVE_OVERLAYS:
        overlay_path = OVERLAY_DIR / f"{prefix}_overlay.jpg"
        if not cv2.imwrite(str(overlay_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            print(f"Impossibile salvare overlay: {overlay_path}")
            stats["overlay_status"] = "write_error"
        else:
            stats["overlay_status"] = "saved"

    # esiti
    if stats["roi_saved"] == stats["roi_expected"]:
        stats["status"] = "success"
    elif stats["roi_saved"] > 0:
        stats["status"] = "partial"
    else:
        stats["status"] = "no_valid_roi"
    stats["roi_details"] = roi_status

    # flag per valutare l'utilizzabilità delle info visive
    stats["visual_usable"] = bool(
        qc["landmark_qc"] != "rejected"
        and stats["roi_saved"] == stats["roi_expected"]
    )
    # flag per valutare l'utilizzabilità delle info geometriche
    stats["geometry_usable"] = bool(
        qc["landmark_qc"] != "rejected"
        and stats["geometry_status"] == "success"
        and stats.get("geometry_features") is not None
    )
    return stats


def atomic_csv(frame, path):
    """
    Scrive un CSV temporaneo e lo sostituisce solo quando è completo.
    """
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


REPORT_COLUMNS = [
    "imageName", "id", "aspectOfHand",
    "status", "landmark_qc", "qc_reason", "selection_reason",
    "plausibility_score", "detection_attempts", "rotation",
    "roi_expected", "roi_saved", "visual_usable",
    "geometry_status", "geometry_usable", "image_outside_ids",
    "silhouette_status", "silhouette_outside_ids",
]
METADATA_COLUMNS = ["imageName", "id", "aspectOfHand"]
GEOMETRY_COLUMNS = [
    "length_thumb_norm", "length_index_norm", "length_middle_norm",
    "length_ring_norm", "length_pinky_norm",
    "mcp_index_middle_norm", "mcp_middle_ring_norm", "mcp_ring_pinky_norm",
    "ratio_thumb_middle", "ratio_index_middle", "ratio_ring_middle",
    "ratio_pinky_middle", "angle_thumb_index_deg",
    "angle_index_middle_deg", "angle_middle_ring_deg",
    "angle_ring_pinky_deg",
]

# genera le colonne contenenti le coord x e y in pixel dei 21 landmark 
LANDMARK_COLUMNS = [f"lm{i}_{axis}" for i in range(21) for axis in ("x", "y")]


def export_reports(records):
    """
    Produce 3 CSV:
    - report: una riga per immagine, flag distinti visual_usable / geometry_usable
    - geometry: misure per ogni acquisizione valida geometricamente, anche senza ROI
    - landmarks: coordinate MediaPipe dei candidati conservati.
    """
    report, geometry, landmarks = [], [], []
    for item in records:
        metadata = {k: item.get(k) for k in METADATA_COLUMNS}
        stats = item["stats"]
        expected = stats.get("roi_expected", 0)
        saved = stats.get("roi_saved", 0)
        status = stats.get("status")
        qc_rejected = stats.get("landmark_qc") == "rejected" or status in {
            "rejected_low_score", "dorsal_out_of_frame", "implausible_landmarks",
            "no_hand", "processing_error", "image_error",
        }
        visual_usable = bool(
            not qc_rejected and expected in (1, 16)
            and saved == expected and status == "success"
        )
        geometry_usable = bool(
            not qc_rejected and stats.get("geometry_status") == "success"
            and stats.get("geometry_features") is not None
        )
        report_row = {**metadata, **{k: stats.get(k) for k in REPORT_COLUMNS
                                    if k not in METADATA_COLUMNS},
                      "visual_usable": visual_usable,
                      "geometry_usable": geometry_usable}
        report.append(report_row)

        features = stats.get("geometry_features")
        if geometry_usable:
            geometry.append({**metadata, **features})

        points = stats.get("landmarks_xy")
        if points is not None:
            coords = {f"lm{i}_{axis}": xy[j]
                      for i, xy in enumerate(points)
                      for j, axis in enumerate(("x", "y"))}
            landmarks.append({**metadata, **coords})

    atomic_csv(pd.DataFrame(report, columns=REPORT_COLUMNS),
               OUTPUT_DIR / "preprocessing_report.csv")
    atomic_csv(pd.DataFrame(geometry, columns=METADATA_COLUMNS + GEOMETRY_COLUMNS),
               OUTPUT_DIR / "geometry_features.csv")
    atomic_csv(pd.DataFrame(landmarks, columns=METADATA_COLUMNS + LANDMARK_COLUMNS),
               OUTPUT_DIR / "landmarks.csv")


def main():
    """
    Elabora il dataset.
    """
    parser = argparse.ArgumentParser(description="Preprocessing 11k Hands")
    parser.add_argument(
        "--pilot", type=int, default=0, metavar="N",
        help="Elabora prima N palmi e N dorsi (esempio: --pilot 10)"
    )
    parser.add_argument(
        "--images", nargs="+", metavar="NOME_O_FILE",
        help="Elabora solo queste immagini: nomi (es. Hand_0000038.jpg) "
             "oppure un file .txt con un nome per riga"
    )
    args = parser.parse_args()
    if args.pilot < 0:
        parser.error("--pilot deve essere >= 0")

    csv_files = sorted(METADATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Nessun CSV in {METADATA_DIR}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Modello MediaPipe mancante: {MODEL_PATH}")

    df = pd.read_csv(csv_files[0])
    required = {"imageName", "id", "aspectOfHand", "accessories"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Colonne mancanti nel CSV: {sorted(missing)}")
    if df["imageName"].duplicated().any():
        raise ValueError("Il CSV contiene nomi immagine duplicati: verificare il dataset")

    image_files = {path.name: path for path in DATASET_DIR.rglob("*.jpg")}
    df = df[df["imageName"].isin(image_files)].copy()
    df = df[df["aspectOfHand"].str.startswith(("palmar", "dorsal"), na=False)]

    if args.images:
        names = []
        for item in args.images:
            if item.endswith(".txt"):
                names += [line.strip() for line in
                          Path(item).read_text(encoding="utf-8").splitlines()
                          if line.strip()]
            else:
                names.append(item)
        not_found = set(names) - set(df["imageName"])
        if not_found:
            print(f"Attenzione: non trovate (o non palmar/dorsal): {sorted(not_found)}")
        df = df[df["imageName"].isin(names)]
    elif args.pilot:
        a = df[df["aspectOfHand"].str.startswith("palmar")].head(args.pilot)
        b = df[df["aspectOfHand"].str.startswith("dorsal")].head(args.pilot)
        df = pd.concat([a, b], ignore_index=True)
    journal_path = OUTPUT_DIR / "processed_images.jsonl"
    records_by_name = {}
    if journal_path.exists():
        with journal_path.open("r", encoding="utf-8") as journal:
            for number, line in enumerate(journal, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    records_by_name[item["imageName"]] = item
                except (json.JSONDecodeError, KeyError) as error:
                    raise ValueError(
                        f"Registro danneggiato alla riga {number}: {error}"
                    ) from error

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )

    selected = list(df.itertuples(index=False))
    pending = [row for row in selected if row.imageName not in records_by_name]
    print(f"Immagini individuate: {len(selected)}")
    print(f"Immagini già elaborate nel registro: {len(selected)-len(pending)}")
    print(f"Immagini da elaborare: {len(pending)}")
    print(f"Cartella di output: {OUTPUT_DIR}")

    try:
        if pending:
            with vision.HandLandmarker.create_from_options(options) as landmarker:
                for index, row in enumerate(pending, 1):
                    print(f"\n[{index}/{len(pending)}] {row.imageName}")
                    image_path = image_files[row.imageName]
                    try:
                        stats = process_image(image_path, row.aspectOfHand, landmarker)
                    except (ValueError, cv2.error) as error:
                        print(f"Errore nell'elaborazione: {error}")
                        stats = {
                            "hand_detected": False,
                            "roi_expected": 1 if row.aspectOfHand.startswith("palmar") else 16,
                            "roi_saved": 0,
                            "roi_discarded": 0,
                            "max_size": None,
                            "rotation": None,
                            "status": "processing_error",
                            "geometry_status": "not_attempted",
                            "roi_details": {},
                        }
                    item = {
                        "imageName": row.imageName,
                        "id": row.id,
                        "aspectOfHand": row.aspectOfHand,
                        "accessories": None if pd.isna(row.accessories) else str(row.accessories),
                        "stats": stats,
                    }
                    # journal append-only: dopo ogni immagine il progresso è salvato.
                    with journal_path.open("a", encoding="utf-8") as journal:
                        journal.write(json.dumps(item, ensure_ascii=False) + "\n")
                        journal.flush()
                        os.fsync(journal.fileno())
                    records_by_name[row.imageName] = item
                    if index % 25 == 0:
                        export_reports(list(records_by_name.values()))
                        print(f"Report aggiornati dopo {index} nuove immagini")
    except KeyboardInterrupt:
        print("\nInterruzione ricevuta: progresso nel registro conservato")
    finally:
        export_reports(list(records_by_name.values()))

    results_df = pd.read_csv(OUTPUT_DIR / "preprocessing_report.csv")
    if results_df.empty:
        print("Nessun risultato da mostrare. Controlla --images e il dataset.")
        return
    print("\n===== RISULTATI ATTUALI =====")
    print(f"Immagini presenti nel registro: {len(results_df)}")
    print(f"Mani rilevate: {sum(bool(r['stats'].get('hand_detected', False)) for r in records_by_name.values())}")
    print(f"ROI salvate: {results_df['roi_saved'].sum()}")
    print(f"Acquisizioni con ROI complete: {int(results_df['visual_usable'].sum())}")
    print(f"Acquisizioni con geometria valida: {int(results_df['geometry_usable'].sum())}")
    print("Stati:")
    print(results_df["status"].value_counts().to_string())
    print(f"Report: {OUTPUT_DIR / 'preprocessing_report.csv'}")
    print(f"Geometria: {OUTPUT_DIR / 'geometry_features.csv'}")
    print(f"Landmark: {OUTPUT_DIR / 'landmarks.csv'}")
    print(f"Overlay: {OVERLAY_DIR}")


if __name__ == "__main__":
    main()
