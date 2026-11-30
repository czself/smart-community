"""Annotated evidence images: boxes, Chinese labels with confidence, a banner.

PIL draws the text (Noto Sans SC from the package fonts/), OpenCV only converts.
Labels go above their box; a label that would overlap an earlier one is lifted
by one line (up to three times), so close neighbours stay readable.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLOURS = {
    'community': (37, 220, 120), 'non_community': (255, 59, 48), 'unknown': (255, 167, 38),
    'other': (150, 150, 150), 'plate': (0, 200, 255), 'red': (255, 40, 40), 'yellow': (255, 200, 0),
    'green': (40, 230, 90), 'none': (200, 200, 200),
}


def _overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


class Annotator:
    def __init__(self, font_path, label_size=22, banner_size=26):
        self.font = ImageFont.truetype(font_path, label_size)
        self.small = ImageFont.truetype(font_path, max(12, label_size - 6))
        self.banner_font = ImageFont.truetype(font_path, banner_size)

    def draw(self, image_bgr, items, banner=(), footer=None):
        """items: dicts with xyxy, colour (key or RGB), label, width (px), optional polygon, small."""
        img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img, 'RGBA')
        W, H = img.size
        banner_boxes, y = [], 8
        for line in banner:   # reserve the banner area first, labels keep clear of it
            tw, th = draw.textbbox((0, 0), line, font=self.banner_font)[2:]
            banner_boxes.append(((6, y - 2, 6 + tw + 12, y + th + 8), line))
            y += th + 12
        placed = [b for b, _ in banner_boxes]
        for it in items:
            colour = COLOURS.get(it.get('colour'), it.get('colour')) if isinstance(it.get('colour'), str) else it.get('colour', (255, 255, 0))
            x1, y1, x2, y2 = (float(v) for v in it['xyxy'])
            width = int(it.get('width', 3))
            if it.get('polygon') is not None:
                pts = [tuple(map(float, p)) for p in it['polygon']]
                draw.line(pts + [pts[0]], fill=colour, width=width)
            else:
                draw.rectangle((x1, y1, x2, y2), outline=colour, width=width)
            label = it.get('label')
            if not label:
                continue
            font = self.small if it.get('small') else self.font
            tw, th = draw.textbbox((0, 0), label, font=font)[2:]
            tx = min(max(0, x1), W - tw - 6)
            ty = y1 - th - 8
            box = None
            tries = [ty - k * (th + 8) for k in range(4)] + [y2 + 4]     # above (lifted), then below
            for ty in tries:
                cand = (tx, ty, tx + tw + 6, ty + th + 6)
                if cand[1] >= 0 and cand[3] <= H and not any(_overlap(cand, p) for p in placed):
                    box = cand
                    break
            if box is None:  # inside the box, at its bottom
                ty = min(H - th - 6, y2 - th - 8)
                box = (tx, ty, tx + tw + 6, ty + th + 6)
            placed.append(box)
            draw.rectangle(box, fill=(16, 28, 37, 215))
            draw.text((box[0] + 3, box[1] + 1), label, font=font, fill=colour)
        for box, line in banner_boxes:
            draw.rectangle(box, fill=(0, 0, 0, 170))
            draw.text((12, box[1] + 2), line, font=self.banner_font, fill=(255, 255, 255))
        if footer:
            tw, th = draw.textbbox((0, 0), footer, font=self.small)[2:]
            draw.rectangle((6, H - th - 14, 6 + tw + 12, H - 4), fill=(0, 0, 0, 160))
            draw.text((12, H - th - 11), footer, font=self.small, fill=(230, 230, 230))
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
