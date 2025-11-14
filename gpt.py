import argparse
import io

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter


# -----------------------------
# 워터마크 타일 이미지 생성
# -----------------------------
def create_watermark_tile(
    text,
    tile_width=800,
    tile_height=400,
    font_size=36,
    alpha=24,
    angle=-30,
    font_path=None,
):
    """
    text를 대각선으로 반복한 RGBA 타일 이미지를 만든다.
    배경은 완전 투명, 글자만 약한 붉은 톤으로 alpha를 가진다.
    """
    # 완전 투명 배경
    img = Image.new("RGBA", (tile_width, tile_height), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)

    # 폰트 로딩
    font = None
    if font_path:
        try:
            font = ImageFont.truetype(font_path, font_size)
        except Exception:
            font = None
    if font is None:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

    # 텍스트 색: 살짝 붉은 톤 + 낮은 알파
    # R > G 이기 때문에, 나중에 R-G를 키우면 글자가 올라온다.
    text_color = (255, 200, 200, alpha)

    # 텍스트를 타일 전체에 반복해서 찍는다
    step_x = int(font_size * 6)
    step_y = int(font_size * 3)

    for y in range(-tile_height, tile_height * 2, step_y):
        for x in range(-tile_width, tile_width * 2, step_x):
            draw.text((x, y), text, font=font, fill=text_color)

    # 전체를 회전해서 대각선 패턴으로 만들기
    rotated = img.rotate(angle, expand=True)

    # 다시 중앙 기준으로 tile_width x tile_height 크기로 크롭
    w, h = rotated.size
    left = max(0, (w - tile_width) // 2)
    top = max(0, (h - tile_height) // 2)
    right = left + tile_width
    bottom = top + tile_height
    cropped = rotated.crop((left, top, right, bottom))

    return cropped


# -----------------------------
# PDF에 워터마크 삽입
# -----------------------------
def embed_watermark_to_pdf(
    input_pdf,
    output_pdf,
    text,
    tile_width=800,
    tile_height=400,
    font_size=36,
    alpha=24,
    angle=-30,
    font_path=None,
    first_page=None,
    last_page=None,
):
    """
    input_pdf 전체(또는 일부 페이지)에 워터마크 타일 이미지를
    overlay로 덮어서 output_pdf로 저장한다.
    """
    wm_img = create_watermark_tile(
        text=text,
        tile_width=tile_width,
        tile_height=tile_height,
        font_size=font_size,
        alpha=alpha,
        angle=angle,
        font_path=font_path,
    )

    buf = io.BytesIO()
    # 무손실 PNG, 투명 알파 그대로 유지
    wm_img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()

    doc = fitz.open(input_pdf)

    start = first_page if first_page is not None else 0
    end = last_page if last_page is not None else doc.page_count - 1
    start = max(0, start)
    end = min(doc.page_count - 1, end)

    for page_index in range(start, end + 1):
        page = doc[page_index]
        # 페이지 전체 rect 위에 타일 이미지를 늘려서 덮기
        page.insert_image(
            page.rect,
            stream=png_bytes,
            keep_proportion=False,
            overlay=True,
        )

    doc.save(output_pdf)
    doc.close()


# -----------------------------
# 워터마크 노출용 공통 처리
# -----------------------------
def reveal_watermark_from_pil_image(img):
    """
    스크린샷/렌더링 이미지를 받아서 워터마크가 잘 드러나도록
    R-G 채널 차이를 강조한 그레이스케일 이미지를 반환한다.
    """
    rgb = img.convert("RGB")
    arr = np.asarray(rgb).astype(np.int16)

    r = arr[:, :, 0]
    g = arr[:, :, 1]

    # 워터마크 텍스트는 R > G 가 되도록 색을 넣었기 때문에,
    # R - G를 키우면 글자가 올라온다.
    diff = r - g
    diff = np.clip(diff, 0, None)  # 음수는 0으로

    max_val = diff.max()
    if max_val > 0:
        diff = (diff.astype(np.float32) * (255.0 / max_val))
    diff = np.clip(diff, 0, 255).astype(np.uint8)

    out = Image.fromarray(diff, mode="L")

    # 약간의 블러로 노이즈를 줄이고, 자동 콘트라스트로 극대화
    out = out.filter(ImageFilter.GaussianBlur(radius=0.8))
    out = ImageOps.autocontrast(out)

    return out


def reveal_watermark_from_image_file(image_path, output_path):
    img = Image.open(image_path)
    out = reveal_watermark_from_pil_image(img)
    out.save(output_path)


def reveal_watermark_from_pdf(
    pdf_path,
    page_index=0,
    dpi=150,
    output_path="revealed.png",
):
    doc = fitz.open(pdf_path)
    if not (0 <= page_index < doc.page_count):
        doc.close()
        raise IndexError("page_index out of range")

    page = doc[page_index]
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    mode = "RGBA" if pix.alpha else "RGB"
    img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
    doc.close()

    out = reveal_watermark_from_pil_image(img)
    out.save(output_path)


# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="PDF 비가시 텍스트 워터마크 삽입/노출 스크립트"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # embed
    p_embed = sub.add_parser("embed", help="PDF에 희미한 텍스트 워터마크 삽입")
    p_embed.add_argument("--input", required=True, help="입력 PDF 경로")
    p_embed.add_argument("--output", required=True, help="출력 PDF 경로")
    p_embed.add_argument("--text", required=True, help="워터마크 텍스트 (예: USER-123)")
    p_embed.add_argument("--tile-width", type=int, default=800)
    p_embed.add_argument("--tile-height", type=int, default=400)
    p_embed.add_argument("--font-size", type=int, default=36)
    p_embed.add_argument(
        "--alpha",
        type=int,
        default=24,
        help="텍스트 불투명도 (1~255, 낮을수록 덜 보임)",
    )
    p_embed.add_argument(
        "--angle",
        type=float,
        default=-30.0,
        help="텍스트 패턴 회전 각도",
    )
    p_embed.add_argument(
        "--font-path",
        type=str,
        default=None,
        help="TTF 폰트 경로 (미지정 시 기본 폰트 사용)",
    )
    p_embed.add_argument(
        "--first-page",
        type=int,
        default=None,
        help="워터마크 삽입 시작 페이지 (0 기반, 미지정 시 0)",
    )
    p_embed.add_argument(
        "--last-page",
        type=int,
        default=None,
        help="워터마크 삽입 끝 페이지 (0 기반, 미지정 시 마지막)",
    )

    # reveal-image
    p_reveal_img = sub.add_parser(
        "reveal-image", help="스크린샷/이미지에서 워터마크를 시각적으로 노출"
    )
    p_reveal_img.add_argument("--image", required=True, help="입력 이미지 경로")
    p_reveal_img.add_argument(
        "--output",
        default="revealed.png",
        help="워터마크가 강조된 출력 이미지 경로",
    )

    # reveal-pdf
    p_reveal_pdf = sub.add_parser(
        "reveal-pdf", help="PDF 페이지를 렌더링해 워터마크를 시각적으로 노출"
    )
    p_reveal_pdf.add_argument("--input", required=True, help="입력 PDF 경로")
    p_reveal_pdf.add_argument(
        "--page",
        type=int,
        default=0,
        help="렌더링할 페이지 인덱스 (0 기반)",
    )
    p_reveal_pdf.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="PDF 렌더링 DPI",
    )
    p_reveal_pdf.add_argument(
        "--output",
        default="revealed.png",
        help="워터마크가 강조된 출력 이미지 경로",
    )

    args = parser.parse_args()

    if args.command == "embed":
        embed_watermark_to_pdf(
            input_pdf=args.input,
            output_pdf=args.output,
            text=args.text,
            tile_width=args.tile_width,
            tile_height=args.tile_height,
            font_size=args.font_size,
            alpha=args.alpha,
            angle=args.angle,
            font_path=args.font_path,
            first_page=args.first_page,
            last_page=args.last_page,
        )
        print("워터마크 삽입 완료:", args.output)

    elif args.command == "reveal-image":
        reveal_watermark_from_image_file(
            image_path=args.image,
            output_path=args.output,
        )
        print("워터마크 노출 이미지 저장:", args.output)

    elif args.command == "reveal-pdf":
        reveal_watermark_from_pdf(
            pdf_path=args.input,
            page_index=args.page,
            dpi=args.dpi,
            output_path=args.output,
        )
        print("워터마크 노출 이미지 저장:", args.output)


if __name__ == "__main__":
    main()
