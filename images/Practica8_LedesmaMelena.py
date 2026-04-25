import cv2
import numpy as np
import matplotlib.pyplot as plt
# from scipy import ndimage
import math

centroides = [
    [68,82],[153,82],[242,82],[334,82],
    [68,250],[153,250],[242,250],[334,250],
    [68,426],[153,426],[242,426],[334,426],[411,426],
    [506,426],[545,426],[687,426]
]

rutas = [
    'imagen0.jpg',
    'imagen1.jpg',
    'imagen2.jpg',
    'imagen3.jpg',
]

# =========================
# IMAGEN 4 (COMENTADA)
# =========================
# imagen4_color = cv2.imread('imagen4.jpg')
# imagen4_gray = cv2.cvtColor(imagen4_color, cv2.COLOR_BGR2GRAY)
# imagen4_suavizada = cv2.GaussianBlur(imagen4_gray, (5, 5), 0)

# Lee imágenes y convertir a escala de grises
imagenes_grises = [cv2.imread(ruta, cv2.IMREAD_GRAYSCALE) for ruta in rutas]

plt.figure(figsize=(12, 8))
for i in range(4):
    plt.subplot(2, 2, i+1)
    plt.imshow(imagenes_grises[i], cmap='gray')
    plt.title(f'Imagen {i}')
    plt.axis('off')
plt.tight_layout()
plt.show()

# Sustracción de fondo
fondo = imagenes_grises[0]
diferencias = [cv2.absdiff(img, fondo) for img in imagenes_grises[1:]]

plt.figure(figsize=(12, 4))
for i in range(3):
    plt.subplot(1, 3, i+1)
    plt.imshow(diferencias[i], cmap='gray')
    plt.title(f'Sustracción Fondo - Img {i+1}')
    plt.axis('off')
plt.tight_layout()
plt.show()

umbralizadas = [cv2.threshold(diff, 50, 255, cv2.THRESH_BINARY)[1] for diff in diferencias]

plt.figure(figsize=(12, 4))
for i in range(3):
    plt.subplot(1, 3, i+1)
    plt.imshow(umbralizadas[i], cmap='gray')
    plt.title(f'Umbralizada Img {i+1}')
    plt.axis('off')
plt.tight_layout()
plt.show()

img = umbralizadas[0]
sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
sobel_total = cv2.magnitude(sobel_x, sobel_y)

plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.imshow(img, cmap='gray')
plt.title('Imagen Binaria')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(sobel_total, cmap='gray')
plt.title('Bordes con Sobel')
plt.axis('off')

plt.tight_layout()
plt.show()

imagenes_color = [cv2.imread(ruta) for ruta in rutas]

for i, binaria in enumerate(umbralizadas):
    imagen_con_resaltado = imagenes_color[i + 1].copy()

    ancho_rect = 60
    alto_rect = 120
    umbral_faltante = 0.1  

    for idx, (cx, cy) in enumerate(centroides):
        region_margin_x = ancho_rect // 2
        region_margin_y = alto_rect // 2

        y1 = max(cy - region_margin_y, 0)
        y2 = min(cy + region_margin_y, binaria.shape[0])
        x1 = max(cx - region_margin_x, 0)
        x2 = min(cx + region_margin_x, binaria.shape[1])

        region = binaria[y1:y2, x1:x2]  
        promedio = np.mean(region)

        if promedio > umbral_faltante:

            x1r = cx - ancho_rect // 2
            y1r = cy - alto_rect // 2
            x2r = cx + ancho_rect // 2
            y2r = cy + alto_rect // 2

            cv2.rectangle(imagen_con_resaltado,
                          (x1r, y1r),
                          (x2r, y2r),
                          (0, 0, 255), thickness=-1)

            cv2.putText(imagen_con_resaltado, str(idx + 1),
                        (cx - 10, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255, 255, 255), 3)

    plt.figure(figsize=(6, 6))
    plt.imshow(cv2.cvtColor(imagen_con_resaltado, cv2.COLOR_BGR2RGB))
    plt.title(f'Imagen {i + 1} - Imagenes filtradas')
    plt.axis('off')
    plt.show()

# =========================
# TODO IMAGEN 4 DESACTIVADO
# =========================

# imagen4_color = cv2.imread('imagen4.jpg')
# imagen4_color_rotada = cv2.rotate(imagen4_color, cv2.ROTATE_180)
# imagen4_color_redimensionada = cv2.resize(imagen4_color_rotada, (fondo.shape[1], fondo.shape[0]))

# imagen4_gray = cv2.cvtColor(imagen4_color_redimensionada, cv2.COLOR_BGR2GRAY)
# imagen4_suavizada = cv2.GaussianBlur(imagen4_gray, (5, 5), 0)

# orb = cv2.ORB_create(5000)
# kp1, des1 = orb.detectAndCompute(fondo, None)
# kp2, des2 = orb.detectAndCompute(imagen4_suavizada, None)

# bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
# matches = bf.match(des1, des2)
# matches = sorted(matches, key=lambda x: x.distance)

# good_matches = matches[:200]

# pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
# pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

# H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)

# imagen4_alineada = cv2.warpPerspective(imagen4_suavizada, H, (fondo.shape[1], fondo.shape[0]))
# imagen4_color_alineada = cv2.warpPerspective(imagen4_color_redimensionada, H, (fondo.shape[1], fondo.shape[0]))

# diff4 = cv2.absdiff(imagen4_alineada, fondo)

# umbral_adaptativo = cv2.adaptiveThreshold(diff4, 255,
#                                           cv2.ADAPTIVE_THRESH_MEAN_C,
#                                           cv2.THRESH_BINARY, 11, 2)

# kernel = np.ones((3, 3), np.uint8)
# umbral4_limpio = cv2.morphologyEx(umbral_adaptativo, cv2.MORPH_OPEN, kernel)

# imagen4_resaltada = imagen4_color_alineada.copy()

# for idx, (cx, cy) in enumerate(centroides):
#     y1 = max(cy - alto_rect // 2, 0)
#     y2 = min(cy + alto_rect // 2, umbral4_limpio.shape[0])
#     x1 = max(cx - ancho_rect // 2, 0)
#     x2 = min(cx + ancho_rect // 2, umbral4_limpio.shape[1])

#     region = umbral4_limpio[y1:y2, x1:x2]
#     promedio = np.mean(region) / 255  

#     if promedio > 0.2 and promedio < 0.5:
#         cv2.rectangle(imagen4_resaltada,
#                       (cx - ancho_rect // 2, cy - alto_rect // 2),
#                       (cx + ancho_rect // 2, cy + alto_rect // 2),
#                       (0, 0, 255), thickness=-1)

# plt.figure(figsize=(6, 6))
# plt.imshow(cv2.cvtColor(imagen4_resaltada, cv2.COLOR_BGR2RGB))
# plt.title('Imagen 4 - Integrados Faltantes')
# plt.axis('off')
# plt.show()