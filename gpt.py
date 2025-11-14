import io

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


# ===================================================
#               CONFIG (위만 손대면 됨)
# ===================================================

# 실행 모드: "embed", "reveal_image", "reveal_pdf"
# MODE = "embed"
# MODE = "reveal_image"
MODE = "reveal_pdf"


# ----------------- 공통 워터마크 설정 -----------------
WATERMARK_TEXT = "M12DF2"

# ----------------- PDF 워터마크 삽입 설정 -----------------
EMBED_INPUT_PDF = "original.pdf"
EMBED_OUTPUT_PDF = "watermarked.pdf"

# 타일 크기
TILE_WIDTH = 1024
TILE_HEIGHT = 512

# 폰트 크기 (타일 짧은 변 대비 비율)
FONT_SCALE = 0.12  # 0.0 ~ 1.0

# 텍스트 회전 각도
FONT_ANGLE = -5.0  # degree

# 투명도 (1~255, 낮을수록 덜 보임)
FONT_ALPHA = 4

# 색 기울기 (10~80 G/B를 얼마나 깎을지, 붉은 기운 조절)
FONT_COLOR_SHIFT = 50

# 폰트 파일 경로 (None이면 기본 폰트 시도)
FONT_PATH = None  # 예: r"C:\Windows\Fonts\malgun.ttf"

# 텍스트 반복 개수 (최대 WM_OFFSETS 길이만큼 사용)
WM_REPEAT_COUNT = 4

# 텍스트 배치 오프셋 (cx,cy 기준 방향 벡터)
# (x계수, y계수) / 텍스트 크기 기준
WM_OFFSETS = [
    (-1.0, 0.0),  # 왼쪽
    (1.0, 0.0),   # 오른쪽
    (0.0, -1.0),  # 위
    (0.0, 1.0),   # 아래
]

# 오프셋 스케일링 인자 (텍스트 크기에 곱해짐)
WM_OFFSET_X_FACTOR = 0.8
WM_OFFSET_Y_FACTOR = 1.2

# 텍스트가 너무 작을 때 최소 여유 (타일 크기 기준 비율)
WM_MIN_TILE_X_MARGIN = 0.12
WM_MIN_TILE_Y_MARGIN = 0.12

"""
페이지 범위 설정 (여기서 숫자는 "사람 기준 페이지 번호" = 1페이지부터 시작):

EMBED_START_PAGE = 0
EMBED_END_PAGE   = 0  인 경우 → 모든 페이지에 워터마크.

그 외의 경우 (page_count = 전체 페이지 수):

- START:

    - EMBED_START_PAGE <= 0 → 1페이지부터
    - EMBED_START_PAGE >  0 → 해당 페이지 번호부터 (1 기반)
      예: 3 → 3페이지부터

- END:

    - EMBED_END_PAGE == 0  → 마지막 페이지까지
    - EMBED_END_PAGE >  0  → 해당 페이지 번호까지 (inclusive)
      예: 5 → 5페이지까지
    - EMBED_END_PAGE <  0  → 끝에서부터 역으로
        end_page = page_count + EMBED_END_PAGE
        예: page_count=100, EMBED_END_PAGE=-1 → 99페이지까지

범위가 뒤집히면(start>end) 자동으로 swap해서 정상 범위로 맞춘다.
"""
EMBED_START_PAGE = 3
EMBED_END_PAGE = 0

# ----------------- 이미지 reveal 설정 -----------------
REVEAL_IMAGE_INPUT = "screenshot.png"
REVEAL_IMAGE_OUTPUT = "revealed.png"

# ----------------- PDF reveal 설정 -----------------
REVEAL_PDF_INPUT = EMBED_OUTPUT_PDF   # watermarked.pdf
REVEAL_PDF_DPI = 96                   # 96~120 정도 권장 (150은 과하긴 함)
REVEAL_PDF_OUTPUT = "revealed.pdf"    # 모든 페이지 reveal 적용된 새 PDF

# reveal 시 JPEG 설정 (용량 줄이기용)
REVEAL_JPEG_QUALITY = 65              # 50~70 사이 추천
REVEAL_JPEG_OPTIMIZE = True

# ----------------- reveal 공통 -----------------
# 감마 (0<x<1 낮을수록 워터마크 더 밝게 강조)
REVEAL_GAMMA = 0.4


# ===================================================
#               구현부 (굳이 안 건드려도 됨)
# ===================================================

def create_watermark_tile_color(
    text,
    tile_width,
    tile_height,
    font_scale,
    angle,
    alpha,
    color_shift,
    font_path,
):
    """
    text를 분홍 계열로 여러 번 찍은 RGBA 워터마크 타일 이미지를 만든다.
    - 흰 배경에서는 육안으로 거의 구분이 안 되도록 알파/색을 조절.
    - 중앙 주변에 WM_REPEAT_COUNT 만큼 배치 후 전체를 회전시킨다.
    """
    # 폰트 준비
    size = max(8, int(min(tile_width, tile_height) * font_scale))
    font = None
    if font_path:
        try:
            font = ImageFont.truetype(font_path, size)
        except Exception:
            font = None
    if font is None:
        try:
            font = ImageFont.truetype("arial.ttf", size)
        except Exception:
            font = ImageFont.load_default()

    # 텍스트 bbox
    bbox = font.getbbox(text)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # 회전 여유를 위해 2배짜리 캔버스
    big_w, big_h = tile_width * 2, tile_height * 2
    big = Image.new("RGBA", (big_w, big_h), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(big)

    # 연한 분홍 + 알파
    shift = int(color_shift)
    r = 255
    g = max(0, 255 - shift)
    b = max(0, 255 - shift)
    color = (r, g, b, alpha)

    cx = big_w // 2
    cy = big_h // 2

    # 텍스트 크기 기준으로 간격 계산 (겹침 방지)
    base_dx = max(text_w * WM_OFFSET_X_FACTOR, tile_width * WM_MIN_TILE_X_MARGIN)
    base_dy = max(text_h * WM_OFFSET_Y_FACTOR, tile_height * WM_MIN_TILE_Y_MARGIN)

    offsets = WM_OFFSETS[: max(0, min(WM_REPEAT_COUNT, len(WM_OFFSETS)))]

    if not offsets:
        offsets = [(0.0, 0.0)]

    for ox, oy in offsets:
        dx = int(base_dx * ox)
        dy = int(base_dy * oy)
        tx = cx - text_w // 2 + dx
        ty = cy - text_h // 2 + dy
        bdraw.text((tx, ty), text, font=font, fill=color)

    # 회전 후 중앙 크롭
    rotated = big.rotate(angle, expand=True)
    rw, rh = rotated.size
    left = rw // 2 - tile_width // 2
    top = rh // 2 - tile_height // 2
    cropped = rotated.crop((left, top, left + tile_width, top + tile_height))

    return cropped


def _compute_page_range(page_count):
    """
    EMBED_START_PAGE, EMBED_END_PAGE (1 기반 페이지 번호)를
    PyMuPDF에서 쓰는 0 기반 인덱스 범위로 변환한다.
    """
    pc = page_count

    # 0,0 → 전체
    if EMBED_START_PAGE == 0 and EMBED_END_PAGE == 0:
        return 0, pc - 1

    # ---- START (1 기반) ----
    if EMBED_START_PAGE <= 0:
        start_page = 1
    else:
        start_page = min(EMBED_START_PAGE, pc)

    start_idx = start_page - 1  # 0 기반으로 변환

    # ---- END (1 기반 / 네거티브) ----
    if EMBED_END_PAGE == 0:
        end_page = pc
    elif EMBED_END_PAGE > 0:
        end_page = min(EMBED_END_PAGE, pc)
    else:
        end_page = pc + EMBED_END_PAGE
        if end_page < 1:
            end_page = 1

    end_idx = end_page - 1  # 0 기반

    if end_idx < start_idx:
        start_idx, end_idx = end_idx, start_idx

    return start_idx, end_idx


def embed_watermark_to_pdf():
    """
    상단 CONFIG 값을 이용해 PDF에 워터마크를 삽입한다.
    """
    wm_img = create_watermark_tile_color(
        text=WATERMARK_TEXT,
        tile_width=TILE_WIDTH,
        tile_height=TILE_HEIGHT,
        font_scale=FONT_SCALE,
        angle=FONT_ANGLE,
        alpha=FONT_ALPHA,
        color_shift=FONT_COLOR_SHIFT,
        font_path=FONT_PATH,
    )

    buf = io.BytesIO()
    wm_img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()

    doc = fitz.open(EMBED_INPUT_PDF)

    start, end = _compute_page_range(doc.page_count)

    for page_index in range(start, end + 1):
        page = doc[page_index]
        page.insert_image(
            page.rect,
            stream=png_bytes,
            keep_proportion=False,
            overlay=True,
        )

    doc.save(EMBED_OUTPUT_PDF)
    doc.close()
    print(f"[embed] 완료: {EMBED_OUTPUT_PDF} (pages {start}..{end})")


def reveal_color_from_pil(img, gamma):
    """
    RGB 이미지에서 (R + B)/2 - G 채널 차이를 이용해
    붉게 틴트된 워터마크 텍스트만 강하게 보이도록 만든다.
    """
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    diff = (r + b) / 2.0 - g
    diff = np.maximum(diff, 0.0)

    p99 = float(np.percentile(diff, 99))
    if p99 <= 0:
        p99 = 1.0

    diff_norm = diff / p99
    diff_norm = np.clip(diff_norm, 0.0, 1.0)

    if gamma > 0:
        diff_norm = np.power(diff_norm, gamma)

    out = (diff_norm * 255.0).astype(np.uint8)

    out_img = Image.fromarray(out, mode="L")
    out_img = ImageOps.autocontrast(out_img)

    return out_img


def reveal_watermark_from_image_file():
    img = Image.open(REVEAL_IMAGE_INPUT)
    out = reveal_color_from_pil(img, gamma=REVEAL_GAMMA)
    out.save(REVEAL_IMAGE_OUTPUT)
    print(f"[reveal-image] 저장: {REVEAL_IMAGE_OUTPUT}")


def reveal_watermark_from_pdf():
    """
    REVEAL_PDF_INPUT 전체 페이지에 대해 워터마크 reveal을 적용하고,
    동일한 페이지 수를 가진 REVEAL_PDF_OUTPUT(PDF)을 생성한다.
    각 페이지는 그레이스케일 JPEG로 저장해서 용량을 줄인다.
    """
    src = fitz.open(REVEAL_PDF_INPUT)
    out_doc = fitz.open()

    zoom = REVEAL_PDF_DPI / 72.0
    mat = fitz.Matrix(zoom, zoom)

    page_count = src.page_count

    for page_index in range(page_count):
        page = src[page_index]

        # 원본 페이지 렌더링
        pix = page.get_pixmap(matrix=mat, alpha=False)
        mode = "RGBA" if pix.alpha else "RGB"
        img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)

        # 워터마크 reveal → 그레이스케일
        revealed = reveal_color_from_pil(img, gamma=REVEAL_GAMMA)

        # JPEG 바이트로 변환 (용량 절약)
        buf = io.BytesIO()
        revealed.save(
            buf,
            format="JPEG",
            quality=REVEAL_JPEG_QUALITY,
            optimize=REVEAL_JPEG_OPTIMIZE,
        )
        jpeg_bytes = buf.getvalue()

        # 새 페이지(원본과 같은 물리 크기)에 JPEG 삽입
        new_page = out_doc.new_page(width=page.rect.width, height=page.rect.height)
        new_page.insert_image(new_page.rect, stream=jpeg_bytes, keep_proportion=False)

    src.close()
    out_doc.save(REVEAL_PDF_OUTPUT)
    out_doc.close()
    print(f"[reveal-pdf] 저장: {REVEAL_PDF_OUTPUT} (pages={page_count})")


if __name__ == "__main__":
    if MODE == "embed":
        embed_watermark_to_pdf()
    elif MODE == "reveal_image":
        reveal_watermark_from_image_file()
    elif MODE == "reveal_pdf":
        reveal_watermark_from_pdf()
    else:
        print(f"알 수 없는 MODE: {MODE} (embed / reveal_image / reveal_pdf 중 하나여야 함)")
