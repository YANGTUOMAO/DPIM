"""Deterministic black-on-white typography; no extra instructions or answer scaffold."""
from copy import deepcopy
import hashlib
import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, __version__ as PIL_VERSION

FONT = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
WIDTH = 896
MARGIN = 40
FONT_SIZE = 28
LINE_HEIGHT = 40


def digest(data):
    return hashlib.sha256(data).hexdigest()


def render(question, font):
    # Wrap by measured glyph width, including words longer than the entire line.
    probe = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    lines = []
    for paragraph in question.split('\n'):
        line = ''
        for char in paragraph:
            candidate = line + char
            if probe.textlength(candidate, font=font) > WIDTH - 2 * MARGIN:
                split = line.rfind(' ')
                if split > 0:
                    lines.append(line[:split])
                    line = line[split + 1:] + char
                else:
                    lines.append(line)
                    line = char
            else:
                line = candidate
        lines.append(line)
    image = Image.new('RGB', (WIDTH, max(224, 2 * MARGIN + LINE_HEIGHT * len(lines))), 'white')
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((MARGIN, MARGIN + index * LINE_HEIGHT), line, fill='black', font=font, anchor='lt')
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


def validate_image(row):
    path = Path(row['image_path'])
    if digest(path.read_bytes()) != row['image_sha256']:
        raise ValueError(f'Image changed since manifest preparation: {path}')


def prepare_images(train, test, image_dir):
    from minicpm.s2h.pipeline import read_json, save
    from minicpm.common import output_path
    image_dir = output_path(image_dir)
    settings = dict(renderer_version=1, width=WIDTH, margin=MARGIN, font_size=FONT_SIZE,
                    line_height=LINE_HEIGHT, font=str(FONT), font_sha256=digest(FONT.read_bytes()),
                    pillow=PIL_VERSION, background='white', foreground='black', text='question only')
    pairs = deepcopy({'train': train, 'test': test})
    source = dict(settings=settings, pairs=pairs)
    manifest_path = image_dir / 'manifest.json'
    previous = read_json(manifest_path) if manifest_path.exists() else None
    if previous and previous['source'] != source:
        raise ValueError('Image source/rendering configuration changed; use a different --image-dir')
    font = ImageFont.truetype(str(FONT), FONT_SIZE)
    records = {}
    for split, group in pairs.items():
        for pair in group:
            for kind, row in pair.items():
                # Keep the original extension in the ID to avoid filename collisions.
                key = f"{split}/{kind}/{row['sample_id']}.png"
                path = image_dir / key
                if previous and key in previous['records'] and path.exists():
                    info = previous['records'][key]
                    if digest(path.read_bytes()) != info['image_sha256']:
                        raise ValueError(f'Cached image was modified: {path}')
                else:
                    data = render(row['question'], font)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    # Atomic writes follow the same strategy as pipeline checkpoints.
                    import tempfile
                    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                        temporary = Path(handle.name)
                        handle.write(data)
                    try:
                        temporary.replace(path)
                    finally:
                        temporary.unlink(missing_ok=True)
                    info = dict(image_path=str(path), image_sha256=digest(data))
                records[key] = info
                row.update(info)
    # Keep original metadata separate from the image-enriched inference manifest.
    save(manifest_path, dict(source=dict(settings=settings, pairs={'train': train, 'test': test}), records=records))
    return pairs['train'], pairs['test']
