import io

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


# ===================================================
#               CONFIG (위만 손대면 됨)
# ===================================================

# 실행 모드: "embed", "reveal_image", "reveal_pdf"
# MODE = "embed"
MODE = "reveal_image"
# MODE = "reveal_pdf"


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

# 투명도 (1~255, 낮을수록 덜 보임), default: 4
FONT_ALPHA = 4

# 색 기울기 (10~80 G/B를 얼마나 깎을지, 붉은 기운 조절), default: 40
FONT_COLOR_SHIFT = 40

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
페이지 범위 설정:

EMBED_START_PAGE = 0
EMBED_END_PAGE   = 0  인 경우 → 모든 페이지에 워터마크.

그 외의 경우:
- start >= 0  → 해당 인덱스부터
- start < 0   → page_count + start (파이썬 네거티브 인덱스)

- end == 0    → 마지막 페이지까지
- end > 0     → 해당 인덱스까지 (inclusive)
- end < 0     → page_count + end - 1
                예: end = -1  → 마지막페이지-1 인덱스까지
"""
EMBED_START_PAGE = 3
EMBED_END_PAGE = 0

# ----------------- 이미지 reveal 설정 -----------------
REVEAL_IMAGE_INPUT = "screenshot.png"
REVEAL_IMAGE_OUTPUT = "revealed.png"

# ----------------- PDF reveal 설정 -----------------
REVEAL_PDF_INPUT = EMBED_OUTPUT_PDF
REVEAL_PDF_PAGE = 10
REVEAL_PDF_DPI = 150
REVEAL_PDF_OUTPUT = "revealed_page.png"

# ----------------- reveal 공통 -----------------
# 감마 (0<x<1 낮을수록 워터마크 더 밝게 강조) default: 0.4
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
    text를 아주 연한 분홍색으로 여러 번 찍은 RGBA 워터마크 타일 이미지를 만든다.
    - 흰 배경에서는 육안으로 거의 구분이 안 되도록 알파/색을 낮게 설정.
    - 중앙 주변에 WM_REPEAT_COUNT 만큼 배치 후 전체를 회전시킨다.
    """
    tile = Image.new("RGBA", (tile_width, tile_height), (0, 0, 0, 0))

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

    # 텍스트 bbox (Pillow 10 대응)
    bbox = font.getbbox(text)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # 회전 여유를 위해 2배짜리 캔버스
    big_w, big_h = tile_width * 2, tile_height * 2
    big = Image.new("RGBA", (big_w, big_h), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(big)

    # 아주 연한 분홍 + 낮은 알파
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
    EMBED_START_PAGE, EMBED_END_PAGE 설정을 실제 인덱스 범위로 변환.
    규칙은 상단 주석 참고.
    """
    # 기본: 0,0 이면 전체
    if EMBED_START_PAGE == 0 and EMBED_END_PAGE == 0:
        return 0, page_count - 1

    # start 처리
    if EMBED_START_PAGE >= 0:
        start = EMBED_START_PAGE
    else:
        start = page_count + EMBED_START_PAGE  # 네거티브 인덱싱
    start = max(0, min(start, page_count - 1))

    # end 처리
    if EMBED_END_PAGE == 0:
        # 0은 "끝까지" 의미 (start만 지정된 케이스 지원)
        end = page_count - 1
    elif EMBED_END_PAGE > 0:
        end = EMBED_END_PAGE
    else:
        # 예: end=-1 → 마지막페이지-1 까지
        end = page_count + EMBED_END_PAGE - 1
    end = max(0, min(end, page_count - 1))

    # 범위 뒤집힌 경우 자동 보정
    if end < start:
        start, end = end, start

    return start, end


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
    doc = fitz.open(REVEAL_PDF_INPUT)
    if not (0 <= REVEAL_PDF_PAGE < doc.page_count):
        doc.close()
        raise IndexError("REVEAL_PDF_PAGE out of range")

    page = doc[REVEAL_PDF_PAGE]
    zoom = REVEAL_PDF_DPI / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    mode = "RGBA" if pix.alpha else "RGB"
    img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
    doc.close()

    out = reveal_color_from_pil(img, gamma=REVEAL_GAMMA)
    out.save(REVEAL_PDF_OUTPUT)
    print(f"[reveal-pdf] 저장: {REVEAL_PDF_OUTPUT}")


if __name__ == "__main__":
    if MODE == "embed":
        embed_watermark_to_pdf()
    elif MODE == "reveal_image":
        reveal_watermark_from_image_file()
    elif MODE == "reveal_pdf":
        reveal_watermark_from_pdf()
    else:
        print(f"알 수 없는 MODE: {MODE} (embed / reveal_image / reveal_pdf 중 하나여야 함)")
