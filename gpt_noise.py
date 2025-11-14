import argparse
import hashlib
import io

import fitz  # PyMuPDF
import numpy as np
from PIL import Image


# -----------------------------
# 비트 <-> 바이트 유틸
# -----------------------------
def int_to_bits(value, bit_len):
    return [(value >> (bit_len - 1 - i)) & 1 for i in range(bit_len)]


def bits_to_int(bits):
    v = 0
    for b in bits:
        v = (v << 1) | (b & 1)
    return v


def bytes_to_bits(b):
    out = []
    for byte in b:
        for i in range(8):
            out.append((byte >> (7 - i)) & 1)
    return out


def bits_to_bytes(bits):
    if len(bits) % 8 != 0:
        bits = bits[: len(bits) - (len(bits) % 8)]
    out = bytearray()
    for i in range(0, len(bits), 8):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | (bits[i + j] & 1)
        out.append(byte)
    return bytes(out)


# -----------------------------
# 워터마크 이미지 생성 / 복원
# -----------------------------
def _rng_from_key(secret_key):
    h = hashlib.sha256(secret_key.encode("utf-8")).digest()
    seed = int.from_bytes(h[:8], "big", signed=False)
    return np.random.default_rng(seed)


def create_watermark_image(
    message,
    secret_key,
    rows=64,
    cols=64,
    tile_size=4,
    amplitude=8,
    alpha=24,
    repeat=16,
    debug=False,
):
    """
    message를 비가시 워터마크로 인코딩한 RGBA 이미지(PIL.Image)를 만든다.
    repeat은 동일 비트를 몇 번 반복해서 심을지(다수결 에러 보정용).
    기본값 기준으로 실제 쓸 수 있는 메시지는 대략 30바이트 이하다.
    """
    if not (0 < alpha <= 255):
        raise ValueError("alpha must be in 1..255")
    if amplitude <= 0:
        raise ValueError("amplitude must be > 0")
    if repeat < 1:
        raise ValueError("repeat must be >= 1")

    msg_bytes = message.encode("utf-8")
    capacity_bits = rows * cols
    effective_bits = capacity_bits // repeat  # 반복 고려한 실질 비트 수
    max_msg_bytes = max(0, (effective_bits - 16) // 8)  # 16비트는 길이용 헤더

    if len(msg_bytes) > max_msg_bytes:
        raise ValueError(
            f"message too long: {len(msg_bytes)} bytes > {max_msg_bytes} bytes "
            f"for grid {rows}x{cols} with repeat={repeat}"
        )

    # 앞 16비트에 길이 저장
    length_bits = int_to_bits(len(msg_bytes), 16)
    data_bits = bytes_to_bits(msg_bytes)
    base_bits = length_bits + data_bits

    # 반복 부호화
    bits = []
    for b in base_bits:
        bits.extend([b] * repeat)

    # 남는 공간은 0으로 패딩
    if len(bits) < capacity_bits:
        bits.extend([0] * (capacity_bits - len(bits)))
    elif len(bits) > capacity_bits:
        bits = bits[:capacity_bits]

    h = rows * tile_size
    w = cols * tile_size

    img = np.zeros((h, w, 4), dtype=np.uint8)

    # 기본 배경은 흰색, debug면 조금 회색
    base_rgb = 255
    if debug:
        base_rgb = 230

    img[..., 0:3] = base_rgb
    img[..., 3] = alpha

    rng = _rng_from_key(secret_key)

    for idx, bit in enumerate(bits):
        r = idx // cols
        c = idx % cols
        y0 = r * tile_size
        x0 = c * tile_size
        y1 = y0 + tile_size
        x1 = x0 + tile_size

        # ±1 노이즈 패턴
        noise = rng.choice([-1, 1], size=(tile_size, tile_size, 1))
        sign = 1 if bit == 1 else -1

        patch = img[y0:y1, x0:x1, 0:3].astype(np.int16)

        # 기본 워터마크
        patch = patch - amplitude * sign * noise

        if debug:
            # 디버그에서는 더 세게 한 번 더 때려박아서 확 보이게
            patch = patch - 2 * amplitude * sign * noise

        patch = np.clip(patch, 0, 255).astype(np.uint8)
        img[y0:y1, x0:x1, 0:3] = patch

    return Image.fromarray(img, mode="RGBA")


def decode_from_image(
    pil_image,
    secret_key,
    rows=64,
    cols=64,
    tile_size=4,
    repeat=16,
):
    """
    워터마크가 들어간 스크린샷/이미지에서 message를 복원.
    embed 때 사용한 rows, cols, tile_size, repeat 값을 그대로 써야 한다.
    """
    if repeat < 1:
        raise ValueError("repeat must be >= 1")

    target_w = cols * tile_size
    target_h = rows * tile_size

    gray = pil_image.convert("L").resize((target_w, target_h), Image.BILINEAR)
    arr = np.asarray(gray).astype(np.float32)

    rng = _rng_from_key(secret_key)
    capacity_bits = rows * cols
    raw_bits = []

    for idx in range(capacity_bits):
        r = idx // cols
        c = idx % cols
        y0 = r * tile_size
        x0 = c * tile_size
        y1 = y0 + tile_size
        x1 = x0 + tile_size

        noise = rng.choice([-1, 1], size=(tile_size, tile_size))
        block = arr[y0:y1, x0:x1]

        # 블록 평균을 빼서 배경/조명 영향 줄임
        block = block - block.mean()

        corr = float((block * noise).mean())
        # corr 부호에 따라 bit 결정 (임계값은 0)
        bit = 0 if corr > 0 else 1
        raw_bits.append(bit)

    # 반복 부호 해제: repeat개씩 묶어서 다수결
    groups = capacity_bits // repeat
    if groups <= 16:
        raise ValueError("repeat too large for given rows*cols")

    collapsed_bits = []
    for i in range(groups):
        chunk = raw_bits[i * repeat : (i + 1) * repeat]
        ones = sum(chunk)
        zeros = len(chunk) - ones
        bit = 1 if ones > zeros else 0
        collapsed_bits.append(bit)

    # 앞 16비트는 메시지 길이
    length_bits = collapsed_bits[:16]
    msg_len = bits_to_int(length_bits)
    needed_bits = 16 + msg_len * 8
    if needed_bits > len(collapsed_bits):
        raise ValueError("decoded length exceeds available bits (길이 헤더가 깨진 듯)")

    data_bits = collapsed_bits[16 : 16 + msg_len * 8]
    msg_bytes = bits_to_bytes(data_bits)
    try:
        return msg_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return msg_bytes.decode("utf-8", errors="replace")


# -----------------------------
# PDF 삽입 / 추출 헬퍼
# -----------------------------
def embed_watermark_to_pdf(
    input_pdf,
    output_pdf,
    message,
    secret_key,
    rows=64,
    cols=64,
    tile_size=4,
    amplitude=8,
    alpha=24,
    repeat=16,
    first_page=None,
    last_page=None,
    debug=False,
):
    """
    input_pdf 전체(또는 일부)에 워터마크 넣어서 output_pdf로 저장.
    debug=True면 워터마크를 사람이 확 보이게 강화한다.
    repeat은 스크린샷/압축 등으로 깨지는 비트를 버티기 위한 반복 횟수.
    """
    if debug:
        # 기본 값보다 훨씬 세게: 너무 세면 알아서 줄이면 됨
        amplitude = max(amplitude * 2, amplitude + 8)
        alpha = min(255, max(alpha, 200))
        print(f"[DEBUG] using visible watermark: amplitude={amplitude}, alpha={alpha}")

    wm_img = create_watermark_image(
        message=message,
        secret_key=secret_key,
        rows=rows,
        cols=cols,
        tile_size=tile_size,
        amplitude=amplitude,
        alpha=alpha,
        repeat=repeat,
        debug=debug,
    )

    buf = io.BytesIO()
    # PNG는 무손실이라 워터마크 패턴이 그대로 들어간다.
    wm_img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()

    doc = fitz.open(input_pdf)

    start = first_page if first_page is not None else 0
    end = last_page if last_page is not None else doc.page_count - 1
    start = max(0, start)
    end = min(doc.page_count - 1, end)

    for page_index in range(start, end + 1):
        page = doc[page_index]
        # 페이지 전체를 덮는 overlay (페이지 크기 비율에 맞춰 자동 스케일)
        page.insert_image(
            page.rect,
            stream=png_bytes,
            keep_proportion=False,
            overlay=True,
        )

    doc.save(output_pdf)
    doc.close()


def extract_from_pdf_page(
    pdf_path,
    secret_key,
    page_index=0,
    rows=64,
    cols=64,
    tile_size=4,
    repeat=16,
    dpi=150,
):
    """
    PDF 페이지를 이미지로 렌더링해서 워터마크 복원.
    """
    doc = fitz.open(pdf_path)
    if not (0 <= page_index < doc.page_count):
        raise IndexError("page_index out of range")

    page = doc[page_index]
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    mode = "RGBA" if pix.alpha else "RGB"
    img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
    doc.close()

    return decode_from_image(
        img,
        secret_key,
        rows=rows,
        cols=cols,
        tile_size=tile_size,
        repeat=repeat,
    )


# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="PDF 비가시 워터마크 삽입/복원 스크립트 (디버그용 가시 워터마크 지원)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # embed
    p_embed = sub.add_parser("embed", help="PDF에 비가시 워터마크 삽입")
    p_embed.add_argument("--input", required=True, help="입력 PDF 경로")
    p_embed.add_argument("--output", required=True, help="출력 PDF 경로")
    p_embed.add_argument("--message", required=True, help="워터마크에 넣을 문자열")
    p_embed.add_argument("--secret-key", required=True, help="워터마크 시드용 비밀 키")
    p_embed.add_argument("--rows", type=int, default=64)
    p_embed.add_argument("--cols", type=int, default=64)
    p_embed.add_argument("--tile-size", type=int, default=4)
    p_embed.add_argument("--amplitude", type=int, default=8)
    p_embed.add_argument("--alpha", type=int, default=24)
    p_embed.add_argument("--repeat", type=int, default=16, help="동일 비트 반복 횟수(에러 보정)")
    p_embed.add_argument("--first-page", type=int, default=None)
    p_embed.add_argument("--last-page", type=int, default=None)
    p_embed.add_argument(
        "--debug",
        action="store_true",
        help="디버그용: 사람이 보일 정도로 워터마크를 진하게 삽입",
    )

    # extract-image
    p_ex_img = sub.add_parser(
        "extract-image", help="스크린샷/이미지에서 워터마크 추출"
    )
    p_ex_img.add_argument("--image", required=True, help="스크린샷 이미지 경로")
    p_ex_img.add_argument("--secret-key", required=True, help="워터마크 시드용 비밀 키")
    p_ex_img.add_argument("--rows", type=int, default=64)
    p_ex_img.add_argument("--cols", type=int, default=64)
    p_ex_img.add_argument("--tile-size", type=int, default=4)
    p_ex_img.add_argument("--repeat", type=int, default=16, help="embed 때와 동일한 반복 횟수")

    # extract-pdf
    p_ex_pdf = sub.add_parser("extract-pdf", help="PDF에서 워터마크 추출")
    p_ex_pdf.add_argument("--input", required=True, help="워터마크된 PDF 경로")
    p_ex_pdf.add_argument("--page", type=int, default=0, help="페이지 인덱스 (0 기반)")
    p_ex_pdf.add_argument("--secret-key", required=True, help="워터마크 시드용 비밀 키")
    p_ex_pdf.add_argument("--rows", type=int, default=64)
    p_ex_pdf.add_argument("--cols", type=int, default=64)
    p_ex_pdf.add_argument("--tile-size", type=int, default=4)
    p_ex_pdf.add_argument("--repeat", type=int, default=16, help="embed 때와 동일한 반복 횟수")
    p_ex_pdf.add_argument("--dpi", type=int, default=150)

    args = parser.parse_args()

    if args.command == "embed":
        embed_watermark_to_pdf(
            input_pdf=args.input,
            output_pdf=args.output,
            message=args.message,
            secret_key=args.secret_key,
            rows=args.rows,
            cols=args.cols,
            tile_size=args.tile_size,
            amplitude=args.amplitude,
            alpha=args.alpha,
            repeat=args.repeat,
            first_page=args.first_page,
            last_page=args.last_page,
            debug=args.debug,
        )
        print(f"워터마크 삽입 완료: {args.output}")

    elif args.command == "extract-image":
        img = Image.open(args.image)
        msg = decode_from_image(
            img,
            args.secret_key,
            rows=args.rows,
            cols=args.cols,
            tile_size=args.tile_size,
            repeat=args.repeat,
        )
        print("복원된 워터마크 메시지:")
        print(msg)

    elif args.command == "extract-pdf":
        msg = extract_from_pdf_page(
            pdf_path=args.input,
            secret_key=args.secret_key,
            page_index=args.page,
            rows=args.rows,
            cols=args.cols,
            tile_size=args.tile_size,
            repeat=args.repeat,
            dpi=args.dpi,
        )
        print("복원된 워터마크 메시지:")
        print(msg)


if __name__ == "__main__":
    main()
