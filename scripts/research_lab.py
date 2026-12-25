#!/usr/bin/env python3
"""Offline perceptual-quality and WebP encoder research lab for sumi."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import flip_evaluator as flip
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PADDING = 20
TEXT_SIZE = 60
TEXT_PADDING_FROM_EDGE = 190
TEXT_PADDING_FROM_BOTTOM = 80
AMBIENT_SHADOW_ALPHA = 90
CONTACT_SHADOW_ALPHA = 190

DISCORD_DARK = (49, 51, 56)  # #313338
OLED_BLACK = (0, 0, 0)
DISCORD_LIGHT = (255, 255, 255)


def srgb_to_linear(val: np.ndarray) -> np.ndarray:
    """Exact sRGB [0, 1] -> linear [0, 1]."""
    return np.where(val <= 0.04045, val / 12.92, ((val + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(val: np.ndarray) -> np.ndarray:
    """Exact linear [0, 1] -> sRGB [0, 1]."""
    val = np.clip(val, 0.0, 1.0)
    return np.where(val <= 0.0031308, val * 12.92, 1.055 * (val ** (1.0 / 2.4)) - 0.055)


def zero_hidden_rgb(rgba: np.ndarray) -> np.ndarray:
    out = rgba.copy()
    out[out[..., 3] == 0, :3] = 0
    return out


def bleed_hidden_rgb(rgba: np.ndarray, iterations: int = 8) -> np.ndarray:
    """Push opaque edge RGB outward into transparent pixels to avoid dark fringes."""
    out = rgba.astype(np.float32)
    valid = out[..., 3] > 0

    for _ in range(iterations):
        if valid.all():
            break
        rgb_sum = np.zeros(out.shape[:2] + (3,), dtype=np.float32)
        count = np.zeros(out.shape[:2], dtype=np.float32)

        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            shifted_rgb = np.roll(np.roll(out[..., :3], dy, axis=0), dx, axis=1)
            shifted_valid = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            if dy == -1:
                shifted_valid[-1, :] = False
            elif dy == 1:
                shifted_valid[0, :] = False
            if dx == -1:
                shifted_valid[:, -1] = False
            elif dx == 1:
                shifted_valid[:, 0] = False
            mask = shifted_valid & ~valid
            rgb_sum[mask] += shifted_rgb[mask]
            count[mask] += 1.0

        fill = (~valid) & (count > 0)
        out[fill, :3] = rgb_sum[fill] / count[fill, None]
        valid[fill] = True

    return np.clip(out, 0, 255).astype(np.uint8)


def composite_over(rgba: np.ndarray, bg_rgb: tuple[int, int, int]) -> np.ndarray:
    """Straight-alpha composite onto a solid RGB background."""
    src = rgba.astype(np.float32)
    alpha = src[..., 3:4] / 255.0
    bg = np.array(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
    rgb = src[..., :3] * alpha + bg * (1.0 - alpha)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def blend_glyph_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    x: int,
    y: int,
    fg_rgb: tuple[int, int, int],
    scale_alpha: float,
    linear_light: bool,
) -> None:
    """Composite a grayscale glyph coverage mask onto an RGBA canvas."""
    h, w = canvas.shape[:2]
    mh, mw = mask.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + mw, w), min(y + mh, h)
    if x0 >= x1 or y0 >= y1:
        return

    cov = (mask[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32) / 255.0) * scale_alpha
    cov = cov[..., None]
    dst = canvas[y0:y1, x0:x1].astype(np.float32) / 255.0
    dst_rgb = dst[..., :3]
    dst_a = dst[..., 3:4]
    fg = (np.array(fg_rgb, dtype=np.float32) / 255.0).reshape(1, 1, 3)

    if linear_light:
        dst_lin = srgb_to_linear(dst_rgb)
        fg_lin = srgb_to_linear(fg)
        out_rgb = linear_to_srgb(fg_lin * cov + dst_lin * (1.0 - cov))
    else:
        out_rgb = fg * cov + dst_rgb * (1.0 - cov)

    out_a = cov + dst_a * (1.0 - cov)
    canvas[y0:y1, x0:x1, :3] = np.clip(np.rint(out_rgb * 255.0), 0, 255).astype(np.uint8)
    canvas[y0:y1, x0:x1, 3:4] = np.clip(np.rint(out_a * 255.0), 0, 255).astype(np.uint8)


def render_print_number(
    canvas: np.ndarray,
    text: str,
    right_edge: int,
    bottom_y: int,
    font_path: Path,
    linear_light: bool,
) -> tuple[int, int, int, int]:
    """Match sumi's 3-pass print-number draw and return the drawn bbox."""
    font = ImageFont.truetype(str(font_path), TEXT_SIZE)
    ref_width = font.getlength("#00")
    right_padding = TEXT_PADDING_FROM_EDGE - ref_width
    text_width = font.getlength(text)
    pos_x = int(round(right_edge - right_padding - text_width))
    pos_y = bottom_y

    bbox = font.getbbox(text)
    pad = 6
    mw = max(1, int(bbox[2] - bbox[0]) + pad * 2)
    mh = max(1, int(bbox[3] - bbox[1]) + pad * 2)
    mask_img = Image.new("L", (mw, mh), 0)
    ImageDraw.Draw(mask_img).text((pad - bbox[0], pad - bbox[1]), text, fill=255, font=font)
    mask = np.asarray(mask_img)

    draw_x = pos_x + int(bbox[0]) - pad
    draw_y = pos_y + int(bbox[1]) - pad

    blend_glyph_mask(
        canvas, mask, draw_x + 2, draw_y + 2, (0, 0, 0), AMBIENT_SHADOW_ALPHA / 255.0, linear_light
    )
    blend_glyph_mask(
        canvas, mask, draw_x + 1, draw_y + 1, (0, 0, 0), CONTACT_SHADOW_ALPHA / 255.0, linear_light
    )
    blend_glyph_mask(canvas, mask, draw_x, draw_y, (255, 255, 255), 1.0, linear_light)

    return (
        max(0, draw_x),
        max(0, draw_y),
        min(canvas.shape[1], draw_x + mw),
        min(canvas.shape[0], draw_y + mh),
    )


def build_drop_canvas(
    left_rgba: np.ndarray,
    right_rgba: np.ndarray,
    left_print: str,
    right_print: str,
    font_path: Path,
    bleed_alpha: bool,
    linear_text: bool,
) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int]]:
    prep = bleed_hidden_rgb if bleed_alpha else zero_hidden_rgb
    left = prep(left_rgba)
    right = prep(right_rgba)

    lh, lw = left.shape[:2]
    rh, rw = right.shape[:2]
    width = lw + rw + PADDING * 3
    height = max(lh, rh) + PADDING * 2
    canvas = np.zeros((height, width, 4), dtype=np.uint8)

    left_x = PADDING
    right_x = lw + PADDING * 2
    card_y = PADDING
    canvas[card_y : card_y + lh, left_x : left_x + lw] = left
    canvas[card_y : card_y + rh, right_x : right_x + rw] = right

    print_y = height - TEXT_SIZE - TEXT_PADDING_FROM_BOTTOM
    left_box = render_print_number(
        canvas, f"#{left_print}", left_x + lw, print_y, font_path, linear_text
    )
    right_box = render_print_number(
        canvas, f"#{right_print}", right_x + rw, print_y, font_path, linear_text
    )
    return canvas, left_box, right_box


def save_png(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr).save(path)


def encode_cwebp(
    src_png: Path,
    dst_webp: Path,
    *,
    q: int = 92,
    m: int = 0,
    segments: int = 4,
    alpha_q: int = 100,
    alpha_filter: str = "none",
    sns: int | None = None,
    f: int | None = None,
    sharpness: int | None = None,
) -> tuple[float, int]:
    cmd = [
        "cwebp",
        "-quiet",
        "-preset",
        "picture",
        "-q",
        str(q),
        "-m",
        str(m),
        "-segments",
        str(segments),
        "-alpha_q",
        str(alpha_q),
        "-alpha_filter",
        alpha_filter,
        "-pass",
        "1",
    ]
    if sns is not None:
        cmd.extend(["-sns", str(sns)])
    if f is not None:
        cmd.extend(["-f", str(f)])
    if sharpness is not None:
        cmd.extend(["-sharpness", str(sharpness)])
    cmd.extend([str(src_png), "-o", str(dst_webp)])

    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    ms = (time.perf_counter() - t0) * 1000.0
    return ms, dst_webp.stat().st_size


def decode_webp(webp_path: Path) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_png = Path(tmp.name)
    try:
        subprocess.run(["dwebp", "-quiet", str(webp_path), "-o", str(tmp_png)], check=True)
        return np.asarray(Image.open(tmp_png).convert("RGBA"))
    finally:
        tmp_png.unlink(missing_ok=True)


def run_flip_pair(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    ref_f = ref_rgb.astype(np.float32) / 255.0
    test_f = test_rgb.astype(np.float32) / 255.0
    err_map, mean_err, _params = flip.evaluate(ref_f, test_f, "LDR")
    p99 = float(np.percentile(err_map, 99))
    max_err = float(np.max(err_map))
    return err_map, float(mean_err), p99, max_err


def save_flip_heatmap(err_map: np.ndarray, path: Path, title: str, vmax: float | None = None) -> None:
    if vmax is None:
        vmax = max(0.05, float(np.percentile(err_map, 99.5)))
    fig, ax = plt.subplots(figsize=(10, 7), dpi=120)
    im = ax.imshow(err_map, cmap="magma", vmin=0.0, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("FLIP error (lower = better)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_cvvdp(ref_png: Path, test_png: Path, display: str) -> str:
    if shutil.which("cvvdp") is None:
        return "skipped (cvvdp not installed)"
    cmd = ["cvvdp", "--test", str(test_png), "--ref", str(ref_png), "--display", display, "--device", "cpu"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    output = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode != 0:
        return f"failed (exit {proc.returncode}): {output.splitlines()[-1] if output else 'no output'}"
    for line in reversed(output.splitlines()):
        if "JOD" in line or "cvvdp" in line.lower():
            return line.strip()
    return output.splitlines()[-1] if output else "completed (no summary line)"


def resize_naive_straight(rgba: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Naive straight-alpha bilinear resize (exposes zeroed-RGB dark halos)."""
    return np.asarray(Image.fromarray(rgba, mode="RGBA").resize(size, Image.Resampling.BILINEAR))


def resize_premultiplied(rgba: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Premultiplied-alpha bilinear resize (what well-behaved renderers do)."""
    f = rgba.astype(np.float32) / 255.0
    a = f[..., 3:4]
    premul = np.concatenate([f[..., :3] * a, a], axis=-1)
    ch = [
        np.asarray(
            Image.fromarray(np.clip(np.rint(premul[..., i] * 255.0), 0, 255).astype(np.uint8)).resize(
                size, Image.Resampling.BILINEAR
            )
        ).astype(np.float32)
        / 255.0
        for i in range(4)
    ]
    pa = ch[3][..., None]
    rgb_stack = np.stack(ch[:3], axis=-1)
    rgb = np.divide(rgb_stack, pa, out=np.zeros_like(rgb_stack), where=pa > 1e-4)
    out = np.concatenate([rgb, pa], axis=-1)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def find_corner_crop(alpha: np.ndarray, box_size: int = 120) -> tuple[int, int, int, int]:
    """Locate the top-left rounded corner of the left card."""
    ys, xs = np.where(alpha > 0)
    if len(ys) == 0:
        return (0, 0, min(box_size, alpha.shape[1]), min(box_size, alpha.shape[0]))
    y0 = max(0, int(ys.min()) - 10)
    x0 = max(0, int(xs.min()) - 10)
    return (x0, y0, min(alpha.shape[1], x0 + box_size), min(alpha.shape[0], y0 + box_size))


def rewrite_discord_proxy_url(raw_url: str, width: int | None, fmt: str | None) -> str:
    parts = urllib.parse.urlsplit(raw_url)
    host = parts.netloc
    if host == "cdn.discordapp.com":
        host = "media.discordapp.net"
    query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    filtered = [(k, v) for k, v in query if k not in ("width", "height", "format")]
    if width is not None:
        filtered.append(("width", str(width)))
    if fmt is not None:
        filtered.append(("format", fmt))
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, urllib.parse.urlencode(filtered), ""))


def download_image(url: str, dest: Path) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    req = urllib.request.Request(url, headers={"User-Agent": "sumi-research-lab/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        dest.write_bytes(resp.read())


@dataclass
class SweepRow:
    label: str
    kb: float
    encode_ms: float
    flip_mean: float
    flip_p99: float
    text_flip: float


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cards-dir", default="assets")
    parser.add_argument("--left-card", default="IMG_8376")
    parser.add_argument("--right-card", default="IMG_8377")
    parser.add_argument("--left-print", default="123")
    parser.add_argument("--right-print", default="808")
    parser.add_argument("--font", default="assets/LexendDeca-Bold.ttf")
    parser.add_argument("--discord-url", default="")
    parser.add_argument("--run-cvvdp", action="store_true")
    parser.add_argument("--out-dir", default="research_out")
    args = parser.parse_args()

    for tool in ("cwebp", "dwebp"):
        if shutil.which(tool) is None:
            print(f"error: required tool '{tool}' not found in PATH", file=sys.stderr)
            return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cards_dir = Path(args.cards_dir)
    left_path = cards_dir / f"{args.left_card}.webp"
    right_path = cards_dir / f"{args.right_card}.webp"
    font_path = Path(args.font)
    for p in (left_path, right_path, font_path):
        if not p.exists():
            print(f"error: missing file '{p}'", file=sys.stderr)
            return 1

    left_rgba = np.asarray(Image.open(left_path).convert("RGBA"))
    right_rgba = np.asarray(Image.open(right_path).convert("RGBA"))

    ref_zero_srgb, left_box, _right_box = build_drop_canvas(
        left_rgba, right_rgba, args.left_print, args.right_print, font_path, bleed_alpha=False, linear_text=False
    )
    ref_bleed_srgb, _, _ = build_drop_canvas(
        left_rgba, right_rgba, args.left_print, args.right_print, font_path, bleed_alpha=True, linear_text=False
    )
    ref_zero_linear, _, _ = build_drop_canvas(
        left_rgba, right_rgba, args.left_print, args.right_print, font_path, bleed_alpha=False, linear_text=True
    )

    ref_png = out_dir / "ref_zero_srgb.png"
    save_png(ref_zero_srgb, ref_png)
    ref_bg_rgb = composite_over(ref_zero_srgb, DISCORD_DARK)
    ref_bg_png = out_dir / "ref_on_discord_dark.png"
    save_png(ref_bg_rgb, ref_bg_png)

    # 1. FLIP: prod vs legacy
    prod_webp = out_dir / "prod_q92_m0_seg4_aq100_af0.webp"
    legacy_webp = out_dir / "legacy_q80_m0_seg1_aq85_af0.webp"
    prod_ms, prod_bytes = encode_cwebp(ref_png, prod_webp, q=92, m=0, segments=4, alpha_q=100, alpha_filter="none")
    legacy_ms, legacy_bytes = encode_cwebp(ref_png, legacy_webp, q=80, m=0, segments=1, alpha_q=85, alpha_filter="none")

    prod_rgba = decode_webp(prod_webp)
    legacy_rgba = decode_webp(legacy_webp)
    prod_bg = composite_over(prod_rgba, DISCORD_DARK)
    legacy_bg = composite_over(legacy_rgba, DISCORD_DARK)
    prod_bg_png = out_dir / "prod_on_discord_dark.png"
    legacy_bg_png = out_dir / "legacy_on_discord_dark.png"
    save_png(prod_bg, prod_bg_png)
    save_png(legacy_bg, legacy_bg_png)

    prod_map, prod_mean, prod_p99, prod_max = run_flip_pair(ref_bg_rgb, prod_bg)
    legacy_map, legacy_mean, legacy_p99, legacy_max = run_flip_pair(ref_bg_rgb, legacy_bg)
    shared_vmax = max(0.05, float(np.percentile(legacy_map, 99.5)))
    save_flip_heatmap(prod_map, out_dir / "flip_heatmap_prod.png", f"Prod Q92 M0 seg4 aq100 af0 (mean={prod_mean:.4f}, p99={prod_p99:.4f})", vmax=shared_vmax)
    save_flip_heatmap(legacy_map, out_dir / "flip_heatmap_legacy.png", f"Legacy Q80 M0 seg1 aq85 af0 (mean={legacy_mean:.4f}, p99={legacy_p99:.4f})", vmax=shared_vmax)

    lx0, ly0, lx1, ly1 = left_box
    pad = 24
    zx0, zy0 = max(0, lx0 - pad), max(0, ly0 - pad)
    zx1, zy1 = min(ref_bg_rgb.shape[1], lx1 + pad), min(ref_bg_rgb.shape[0], ly1 + pad)
    save_flip_heatmap(prod_map[zy0:zy1, zx0:zx1], out_dir / "flip_zoom_text_prod.png", f"FLIP zoom: #{args.left_print} (prod Q92)", vmax=shared_vmax)

    cx0, cy0, cx1, cy1 = find_corner_crop(ref_zero_srgb[..., 3])
    save_flip_heatmap(prod_map[cy0:cy1, cx0:cx1], out_dir / "flip_zoom_corner_prod.png", "FLIP zoom: card corner (prod Q92)", vmax=shared_vmax)

    # 2. CVVDP (optional because CPU PyTorch install is heavy)
    cvvdp_results: dict[str, str] = {}
    if args.run_cvvdp:
        for display in ("standard_fhd", "standard_4k"):
            cvvdp_results[f"prod_{display}"] = run_cvvdp(ref_bg_png, prod_bg_png, display)
            cvvdp_results[f"legacy_{display}"] = run_cvvdp(ref_bg_png, legacy_bg_png, display)

    # 3. Discord CDN resize / generation-loss test (real URL if provided, else local simulation)
    discord_rows: list[str] = []
    if args.discord_url.strip():
        raw_url = args.discord_url.strip()
        try:
            orig_dl = out_dir / "discord_orig.bin"
            download_image(raw_url, orig_dl)
            orig_arr = np.asarray(Image.open(orig_dl).convert("RGBA"))
            orig_bg = composite_over(orig_arr, DISCORD_DARK)
            for target_w in (800, 400):
                target_h = max(1, round(orig_arr.shape[0] * (target_w / orig_arr.shape[1])))
                proxy_url = rewrite_discord_proxy_url(raw_url, width=target_w, fmt="webp")
                dl_path = out_dir / f"discord_w{target_w}.webp"
                download_image(proxy_url, dl_path)
                proxy_arr = np.asarray(Image.open(dl_path).convert("RGBA"))
                proxy_bg = composite_over(proxy_arr, DISCORD_DARK)
                lanczos_ref = np.asarray(
                    Image.fromarray(orig_bg).resize((proxy_bg.shape[1], proxy_bg.shape[0]), Image.Resampling.LANCZOS)
                )
                _, mean_err, p99_err, _ = run_flip_pair(lanczos_ref, proxy_bg)
                discord_rows.append(
                    f"| Discord proxy `{proxy_bg.shape[1]}x{proxy_bg.shape[0]}` webp | {dl_path.stat().st_size / 1024:.1f} KB | {mean_err:.4f} | {p99_err:.4f} |"
                )
        except Exception as exc:  # report cleanly without breaking remaining experiments
            discord_rows.append(f"| Discord URL fetch failed | — | — | `{exc}` |")
    else:
        for target_w in (800, 400):
            target_h = max(1, round(ref_bg_rgb.shape[0] * (target_w / ref_bg_rgb.shape[1])))
            ref_down = np.asarray(Image.fromarray(ref_bg_rgb).resize((target_w, target_h), Image.Resampling.LANCZOS))
            prod_down = np.asarray(Image.fromarray(prod_bg).resize((target_w, target_h), Image.Resampling.LANCZOS))
            _, mean_err, p99_err, _ = run_flip_pair(ref_down, prod_down)
            discord_rows.append(
                f"| Simulated Lanczos `{target_w}x{target_h}` (prod vs ref) | — | {mean_err:.4f} | {p99_err:.4f} |"
            )

    # 4. Alpha edge-bleed test (zeroed hidden RGB vs color-bled hidden RGB)
    bleed_rows: list[str] = []
    half_size = (max(1, ref_zero_srgb.shape[1] // 2), max(1, ref_zero_srgb.shape[0] // 2))
    zero_down_naive = resize_naive_straight(ref_zero_srgb, half_size)
    bleed_down_naive = resize_naive_straight(ref_bleed_srgb, half_size)
    zero_down_premul = resize_premultiplied(ref_zero_srgb, half_size)

    for bg_name, bg_rgb in (("Discord Dark `#313338`", DISCORD_DARK), ("OLED Black `#000000`", OLED_BLACK), ("Light `#FFFFFF`", DISCORD_LIGHT)):
        gt = composite_over(zero_down_premul, bg_rgb)
        naive_zero = composite_over(zero_down_naive, bg_rgb)
        naive_bleed = composite_over(bleed_down_naive, bg_rgb)
        _, z_mean, z_p99, _ = run_flip_pair(gt, naive_zero)
        _, b_mean, b_p99, _ = run_flip_pair(gt, naive_bleed)
        bleed_rows.append(f"| {bg_name} | {z_mean:.5f} (p99 {z_p99:.4f}) | {b_mean:.5f} (p99 {b_p99:.4f}) |")

    # Save visual corner comparison on Light bg (worst case for dark halos)
    scx0, scy0, scx1, scy1 = find_corner_crop(zero_down_premul[..., 3], box_size=90)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=140)
    for ax, arr, title in (
        (axes[0], composite_over(zero_down_premul, DISCORD_LIGHT), "Premultiplied ref (clean)"),
        (axes[1], composite_over(zero_down_naive, DISCORD_LIGHT), "Zeroed RGB + naive resize"),
        (axes[2], composite_over(bleed_down_naive, DISCORD_LIGHT), "Color-bled RGB + naive resize"),
    ):
        ax.imshow(arr[scy0:scy1, scx0:scx1], interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("Alpha edge-bleed test (2x downscale on #FFFFFF)")
    fig.tight_layout()
    fig.savefig(out_dir / "alpha_bleed_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 5. libwebp sns_strength / filter_strength / filter_sharpness sweep
    sweep_configs: list[tuple[str, dict[str, object]]] = [
        ("legacy Q80 seg1 aq85", {"q": 80, "m": 0, "segments": 1, "alpha_q": 85}),
        ("prod default (Q92)", {"q": 92, "m": 0, "segments": 4, "alpha_q": 100}),
    ]
    for sns in (0, 50, 80, 100):
        for f_str in (0, 20, 60):
            sweep_configs.append(
                (f"sns={sns} f={f_str} sh=0", {"q": 92, "m": 0, "segments": 4, "alpha_q": 100, "sns": sns, "f": f_str, "sharpness": 0})
            )
    for sh in (2, 4, 7):
        sweep_configs.append(
            (f"sns=50 f=60 sh={sh}", {"q": 92, "m": 0, "segments": 4, "alpha_q": 100, "sns": 50, "f": 60, "sharpness": sh})
        )

    sweep_rows: list[SweepRow] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        for idx, (label, kwargs) in enumerate(sweep_configs):
            out_w = tmp_dir / f"s_{idx}.webp"
            ms, nbytes = encode_cwebp(ref_png, out_w, **kwargs)
            dec = decode_webp(out_w)
            bg = composite_over(dec, DISCORD_DARK)
            err_map, mean_err, p99_err, _ = run_flip_pair(ref_bg_rgb, bg)
            text_err = float(np.mean(err_map[ly0:ly1, lx0:lx1]))
            sweep_rows.append(
                SweepRow(
                    label=label,
                    kb=nbytes / 1024.0,
                    encode_ms=ms,
                    flip_mean=mean_err,
                    flip_p99=p99_err,
                    text_flip=text_err,
                )
            )

    sweep_rows.sort(key=lambda r: (r.flip_mean, r.kb))

    fig, ax = plt.subplots(figsize=(9, 6), dpi=130)
    for row in sweep_rows:
        color = "#ef233c" if row.label.startswith("prod") else "#4ea8de"
        if row.label.startswith("legacy"):
            color = "#adb5bd"
        ax.scatter(row.kb, row.flip_mean, color=color, s=55)
        ax.annotate(row.label, (row.kb, row.flip_mean), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("Encoded size (KB) — lower is better")
    ax.set_ylabel("Mean FLIP error — lower is better")
    ax.set_title("libwebp sns_strength / filter_strength / sharpness sweep (Q92 M0 seg4 aq100 af0)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "codec_sweep.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Linear-light vs sRGB print-number alpha blending
    srgb_bg = composite_over(ref_zero_srgb, DISCORD_DARK)
    lin_bg = composite_over(ref_zero_linear, DISCORD_DARK)
    text_diff_map, text_flip_mean, text_flip_p99, _ = run_flip_pair(
        srgb_bg[zy0:zy1, zx0:zx1], lin_bg[zy0:zy1, zx0:zx1]
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), dpi=140)
    axes[0].imshow(srgb_bg[zy0:zy1, zx0:zx1], interpolation="nearest")
    axes[0].set_title("sRGB blend (current sumi)")
    axes[0].axis("off")
    axes[1].imshow(lin_bg[zy0:zy1, zx0:zx1], interpolation="nearest")
    axes[1].set_title("Linear-light blend")
    axes[1].axis("off")
    im = axes[2].imshow(text_diff_map, cmap="magma", interpolation="nearest")
    axes[2].set_title(f"FLIP diff (mean={text_flip_mean:.4f})")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.suptitle(f"Print number #{args.left_print} blending comparison")
    fig.tight_layout()
    fig.savefig(out_dir / "text_blend_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Write JSON + Markdown summary
    report = {
        "cards": {"left": args.left_card, "right": args.right_card, "prints": [args.left_print, args.right_print]},
        "flip": {
            "prod": {"kb": prod_bytes / 1024.0, "ms": prod_ms, "mean": prod_mean, "p99": prod_p99, "max": prod_max},
            "legacy": {"kb": legacy_bytes / 1024.0, "ms": legacy_ms, "mean": legacy_mean, "p99": legacy_p99, "max": legacy_max},
        },
        "cvvdp": cvvdp_results,
        "codec_sweep": [asdict(r) for r in sweep_rows],
        "text_blend_linear_vs_srgb": {"mean_flip": text_flip_mean, "p99_flip": text_flip_p99},
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    md = [
        "# sumi research lab results",
        "",
        f"Cards: `{args.left_card}` (#{args.left_print}) + `{args.right_card}` (#{args.right_print}) | Ref: `{ref_zero_srgb.shape[1]}x{ref_zero_srgb.shape[0]}`",
        "",
        "## 1. NVIDIA FLIP (lower is better)",
        "| config | size | encode | mean FLIP | p99 FLIP | max FLIP |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **prod** `Q92 M0 seg4 aq100 af0` | {prod_bytes / 1024:.1f} KB | {prod_ms:.1f} ms | {prod_mean:.5f} | {prod_p99:.4f} | {prod_max:.4f} |",
        f"| legacy `Q80 M0 seg1 aq85 af0` | {legacy_bytes / 1024:.1f} KB | {legacy_ms:.1f} ms | {legacy_mean:.5f} | {legacy_p99:.4f} | {legacy_max:.4f} |",
        "",
    ]
    if cvvdp_results:
        md.append("## 2. ColorVideoVDP (CPU)")
        for k, v in cvvdp_results.items():
            md.append(f"- `{k}`: {v}")
        md.append("")
    md.extend([
        "## 3. Discord resize / proxy check",
        "| variant | size | mean FLIP | p99 FLIP |",
        "| :--- | ---: | ---: | ---: |",
        *discord_rows,
        "",
        "## 4. Alpha edge-bleed (naive 2× downscale vs premultiplied ref)",
        "| background | zeroed RGB (current) | color-bled RGB |",
        "| :--- | ---: | ---: |",
        *bleed_rows,
        "",
        "## 5. `libwebp` `sns_strength` / `filter_strength` / `sharpness` sweep (sorted by mean FLIP)",
        "| config | size | encode | mean FLIP | p99 FLIP | text FLIP |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| `{r.label}` | {r.kb:.1f} KB | {r.encode_ms:.1f} ms | {r.flip_mean:.5f} | {r.flip_p99:.4f} | {r.text_flip:.5f} |"
            for r in sweep_rows
        ],
        "",
        "## 6. Linear-light vs sRGB print-number blend",
        f"- ROI FLIP difference (`#{args.left_print}`): mean `{text_flip_mean:.5f}`, p99 `{text_flip_p99:.4f}` (inspect `text_blend_comparison.png` in the uploaded artifact).",
        "",
        "Generated PNGs in the `research-lab-outputs` artifact: `flip_heatmap_prod.png`, `flip_heatmap_legacy.png`, `flip_zoom_text_prod.png`, `flip_zoom_corner_prod.png`, `alpha_bleed_comparison.png`, `codec_sweep.png`, `text_blend_comparison.png`, and `report.json`.",
        "",
    ])
    summary = "\n".join(md)
    (out_dir / "summary.md").write_text(summary)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
