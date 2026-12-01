import sys
from pathlib import Path
import cv2
import numpy as np

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def criar_mascara_azul(img: np.ndarray) -> np.ndarray:
    """Retorna máscara binária das regiões azuis."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    azul_baixo = np.array([90, 50, 40], dtype=np.uint8)
    azul_alto = np.array([135, 255, 255], dtype=np.uint8)
    return cv2.inRange(hsv, azul_baixo, azul_alto)


def recortar_area_azul(
    img: np.ndarray,
    proporcao_area_minima: float = 0.10,
    margem_interna: int = 4,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """
    Isola e recorta a região principal de fundo azul para descartar bordas externas.
    Retorna (imagem_recortada, (x1, y1, x2, y2)) na imagem original.
    """
    altura, largura, _ = img.shape
    area_total = altura * largura

    mascara_azul = criar_mascara_azul(img)

    # Fecha buracos internos (como as sementes sobre o fundo azul)
    kernel_fechar = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    mascara_fechada = cv2.morphologyEx(
        mascara_azul, cv2.MORPH_CLOSE, kernel_fechar, iterations=2
    )
    kernel_abrir = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mascara_fechada = cv2.morphologyEx(
        mascara_fechada, cv2.MORPH_OPEN, kernel_abrir, iterations=1
    )

    contornos, _ = cv2.findContours(
        mascara_fechada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contornos:
        return img, (0, 0, largura, altura)

    maior_contorno = max(contornos, key=cv2.contourArea)
    area_maior = cv2.contourArea(maior_contorno)

    # Se não houver uma área azul expressiva, mantém a imagem original
    if area_maior < area_total * proporcao_area_minima:
        return img, (0, 0, largura, altura)

    x, y, w, h = cv2.boundingRect(maior_contorno)
    x1 = max(0, x + margem_interna)
    y1 = max(0, y + margem_interna)
    x2 = min(largura, x + w - margem_interna)
    y2 = min(altura, y + h - margem_interna)

    if x2 <= x1 or y2 <= y1:
        return img, (0, 0, largura, altura)

    return img[y1:y2, x1:x2], (x1, y1, x2, y2)


def rotacionar_recorte_em_pe(
    img: np.ndarray,
    mascara_cnt: np.ndarray,
    cnt: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    padding: int = 12,
    orientacao_por_massa: bool = True,
) -> np.ndarray:
    """Recorta com margem e rotaciona para que o eixo maior fique na vertical."""
    altura_img, largura_img, _ = img.shape

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(largura_img, x + w + padding)
    y2 = min(altura_img, y + h + padding)

    recorte = img[y1:y2, x1:x2]
    mascara_recorte = mascara_cnt[y1:y2, x1:x2]

    cnt_local = cnt.copy()
    cnt_local[:, 0, 0] -= x1
    cnt_local[:, 0, 1] -= y1

    rect = cv2.minAreaRect(cnt_local)
    (_, _), (box_w, box_h), angulo = rect

    if box_w >= box_h:
        angulo_rotacao = angulo + 90.0
    else:
        angulo_rotacao = angulo

    rad = np.deg2rad(angulo_rotacao)
    cos_a = abs(np.cos(rad))
    sin_a = abs(np.sin(rad))

    rh, rw = recorte.shape[:2]
    novo_w = int(np.ceil(rw * cos_a + rh * sin_a))
    novo_h = int(np.ceil(rw * sin_a + rh * cos_a))

    matriz = cv2.getRotationMatrix2D((rw / 2.0, rh / 2.0), angulo_rotacao, 1.0)
    matriz[0, 2] += (novo_w - rw) / 2.0
    matriz[1, 2] += (novo_h - rh) / 2.0

    rotacionada = cv2.warpAffine(
        recorte,
        matriz,
        (novo_w, novo_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if orientacao_por_massa:
        mascara_rot = cv2.warpAffine(
            mascara_recorte,
            matriz,
            (novo_w, novo_h),
            flags=cv2.INTER_NEAREST,
            borderValue=0,
        )
        m = cv2.moments(mascara_rot)
        if m["m00"] > 0:
            centro_y = m["m01"] / m["m00"]
            if centro_y < (novo_h / 2.0):
                rotacionada = cv2.rotate(rotacionada, cv2.ROTATE_180)

    return rotacionada


def recortar_sementes_imagem(
    caminho_imagem: Path,
    pasta_saida: Path,
    padding: int = 12,
    area_minima: int = 300,
    area_maxima: int | None = None,
    alinhar_em_pe: bool = True,
    orientacao_por_massa: bool = True,
    salvar_preview: bool = True,
    margem_interna_azul: int = 4,
) -> list[Path]:
    """1) Recorta a área azul; 2) Detecta, rotaciona e salva as sementes."""
    img_original = cv2.imread(str(caminho_imagem))
    if img_original is None:
        raise ValueError(f"Não foi possível carregar a imagem: {caminho_imagem}")

    # Passo 1: isolar e recortar apenas a região do fundo azul
    img_azul, (bx1, by1, bx2, by2) = recortar_area_azul(
        img_original,
        margem_interna=margem_interna_azul,
    )

    altura, largura, _ = img_azul.shape
    mascara_azul = criar_mascara_azul(img_azul)
    mascara_sementes = cv2.bitwise_not(mascara_azul)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mascara_limpa = cv2.morphologyEx(mascara_sementes, cv2.MORPH_OPEN, kernel, iterations=1)
    mascara_limpa = cv2.morphologyEx(mascara_limpa, cv2.MORPH_CLOSE, kernel, iterations=2)

    contornos, _ = cv2.findContours(
        mascara_limpa, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    tolerancia_linha = 35
    itens = []
    for cnt in contornos:
        area = cv2.contourArea(cnt)
        if area < area_minima:
            continue
        if area_maxima is not None and area > area_maxima:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 10 or h < 10:
            continue
        itens.append((x, y, w, h, cnt))

    itens.sort(key=lambda item: (item[1] // tolerancia_linha, item[0]))

    pasta_saida.mkdir(parents=True, exist_ok=True)

    preview = img_azul.copy()
    arquivos_salvos: list[Path] = []

    for idx, (x, y, w, h, cnt) in enumerate(itens, start=1):
        if alinhar_em_pe:
            mascara_cnt = np.zeros((altura, largura), dtype=np.uint8)
            cv2.drawContours(mascara_cnt, [cnt], -1, 255, thickness=cv2.FILLED)

            recorte = rotacionar_recorte_em_pe(
                img=img_azul,
                mascara_cnt=mascara_cnt,
                cnt=cnt,
                x=x,
                y=y,
                w=w,
                h=h,
                padding=padding,
                orientacao_por_massa=orientacao_por_massa,
            )
        else:
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(largura, x + w + padding)
            y2 = min(altura, y + h + padding)
            recorte = img_azul[y1:y2, x1:x2]

        nome_arquivo = pasta_saida / f"soja_{idx}.jpg"
        cv2.imwrite(str(nome_arquivo), recorte, [cv2.IMWRITE_JPEG_QUALITY, 95])
        arquivos_salvos.append(nome_arquivo)

        if salvar_preview:
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect).astype(np.int32)
            cv2.polylines(preview, [box], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.putText(
                preview,
                str(idx),
                (x, max(15, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    if salvar_preview:
        cv2.imwrite(str(pasta_saida / "area_azul.jpg"), img_azul, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(pasta_saida / "preview_deteccoes.jpg"), preview)

        # Preview também na imagem original mostrando o recorte azul
        preview_original = img_original.copy()
        cv2.rectangle(preview_original, (bx1, by1), (bx2, by2), (0, 255, 255), 3)
        cv2.imwrite(str(pasta_saida / "preview_area_azul_original.jpg"), preview_original)

    return arquivos_salvos


def processar_diretorio(
    origem: str,
    destino: str,
    padding: int = 12,
    area_minima: int = 300,
    area_maxima: int | None = None,
    alinhar_em_pe: bool = True,
    orientacao_por_massa: bool = True,
    salvar_preview: bool = True,
    margem_interna_azul: int = 4,
) -> dict[str, list[Path]]:
    """Itera sobre as imagens de `origem` e salva os recortes em `destino`."""
    dir_origem = Path(origem)
    dir_destino = Path(destino)

    if not dir_origem.exists() or not dir_origem.is_dir():
        raise FileNotFoundError(f"Diretório de origem inválido: {origem}")

    dir_destino.mkdir(parents=True, exist_ok=True)

    imagens = sorted(
        p for p in dir_origem.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSOES_IMAGEM
    )

    resultados: dict[str, list[Path]] = {}
    total_sementes = 0

    for caminho_img in imagens:
        subpasta_saida = dir_destino / caminho_img.stem
        try:
            salvos = recortar_sementes_imagem(
                caminho_imagem=caminho_img,
                pasta_saida=subpasta_saida,
                padding=padding,
                area_minima=area_minima,
                area_maxima=area_maxima,
                alinhar_em_pe=alinhar_em_pe,
                orientacao_por_massa=orientacao_por_massa,
                salvar_preview=salvar_preview,
                margem_interna_azul=margem_interna_azul,
            )
            resultados[caminho_img.name] = salvos
            total_sementes += len(salvos)
            print(f"[OK] {caminho_img.name}: {len(salvos)} sementes -> {subpasta_saida}")
        except Exception as erro:
            resultados[caminho_img.name] = []
            print(f"[ERRO] {caminho_img.name}: {erro}")

    print(f"Concluído. {len(imagens)} imagem(ns) analisada(s), {total_sementes} semente(s) recortada(s).")
    return resultados


if __name__ == "__main__":
    origem = sys.argv[1]
    destino = sys.argv[2]

    processar_diretorio(
        origem=origem,
        destino=destino,
        padding=4,
        area_minima=150,
        alinhar_em_pe=True,
        orientacao_por_massa=True,
        salvar_preview=True,
        margem_interna_azul=2,
    )