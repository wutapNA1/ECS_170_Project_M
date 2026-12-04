'''
Small drawing library used by the Stage 4 figures (Pillow only, no matplotlib needed).

Primitives: `line_chart`, `bar_chart`, `architecture_diagram`.

Changes with respect to the first version:

  * Real dashed lines (the old code skipped every second epoch-to-epoch segment, which made
    the validation curves look like missing data) and a dashed legend sample.
  * `shared_y=True` (default) gives every panel of a figure the same y range, so the models
    can be compared by eye.  An explicit y_min / y_max of a panel still wins.
  * x ticks: the last epoch is always labelled and never collides with the previous label.
  * Tick labels cannot be rounded wrongly (0.25 is printed as 0.25).
  * `vlines` per panel mark the epoch whose weights are kept.
  * Everything is drawn at `scale` times the nominal size (default 2), with fonts scaled the
    same way, so the text stays legible when the PNG is shrunk to the page width.
  * First and last points are inset from the frame.
  * The architecture diagram states the facts of the code: same encoder implementation but
    different hidden sizes, both dropouts, the loss, and a colour legend; the vocabulary sizes
    are arguments.
  * Fonts are searched on Windows, macOS and Linux.
'''

import math
import os

from PIL import Image, ImageDraw, ImageFont

PALETTE = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14),
           (148, 103, 189), (140, 86, 75), (23, 190, 207), (227, 119, 194)]

_FONT_FOLDERS = ['C:/Windows/Fonts', os.environ.get('WINDIR', 'C:/Windows') + '/Fonts',
                 '/Library/Fonts', '/System/Library/Fonts/Supplemental',
                 '/usr/share/fonts/truetype/dejavu', '/usr/share/fonts/dejavu', '']


# --------------------------------------------------------------------------------------
# text helpers
# --------------------------------------------------------------------------------------
def _font(size, bold=False):
    size = int(round(size))
    names = (['arialbd.ttf', 'Arial Bold.ttf', 'segoeuib.ttf', 'DejaVuSans-Bold.ttf'] if bold
             else ['arial.ttf', 'Arial.ttf', 'segoeui.ttf', 'DejaVuSans.ttf'])
    for name in names:
        for folder in _FONT_FOLDERS:
            path = os.path.join(folder, name) if folder else name
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _text_size(text, font):
    left, top, right, bottom = font.getbbox(text)
    return right - left, bottom - top


def _text(draw, x, y, text, font, fill=(0, 0, 0), anchor='la'):
    '''Draw one line of text; anchor: first letter l/m/r, second letter a (top) / m / b'''
    left, top, right, bottom = font.getbbox(text)
    width, height = right - left, bottom - top
    if anchor[0] == 'm':
        x -= width / 2.0
    elif anchor[0] == 'r':
        x -= width
    if anchor[1] == 'm':
        y -= height / 2.0
    elif anchor[1] == 'b':
        y -= height
    draw.text((x - left, y - top), text, font=font, fill=fill)


def _nice_step(span, target=6):
    if span <= 0:
        return 1.0
    raw = span / float(target)
    exponent = int(math.floor(math.log10(raw)))
    fraction = raw / (10.0 ** exponent)
    for candidate in (1.0, 2.0, 2.5, 5.0, 10.0):
        if fraction <= candidate + 1e-9:
            return candidate * (10.0 ** exponent)
    return 10.0 * (10.0 ** exponent)


def _format_tick(value):
    '''Shortest exact label: 0.25 -> "0.25", 3.0 -> "3"'''
    if abs(value) < 1e-9:
        return '0'
    return ('%.6f' % value).rstrip('0').rstrip('.')


def _vertical_text(image, text, font, center, fill=(60, 60, 60)):
    '''Draw `text` rotated by 90 degrees, centred on `center`'''
    text = str(text)
    if not text:
        return
    bbox = font.getbbox(text)
    patch = Image.new('RGBA', (max(bbox[2] - bbox[0], 1) + 4, max(bbox[3] - bbox[1], 1) + 6),
                      (255, 255, 255, 0))
    ImageDraw.Draw(patch).text((2 - bbox[0], 3 - bbox[1]), text, font=font, fill=fill)
    rotated = patch.rotate(90, expand=True)
    image.paste(rotated, (int(round(center[0] - rotated.width / 2.0)),
                          int(round(center[1] - rotated.height / 2.0))), rotated)


def _dashed_line(draw, points, color, width, dash, gap):
    '''Dashes that run continuously along the polyline, across the segment corners'''
    pattern_position, drawing = 0.0, True
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        if length == 0:
            continue
        travelled = 0.0
        while travelled < length:
            remaining = (dash if drawing else gap) - pattern_position
            step = min(remaining, length - travelled)
            if drawing:
                a, b = travelled / length, (travelled + step) / length
                draw.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                           (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)], fill=color, width=width)
            travelled += step
            pattern_position += step
            if pattern_position >= (dash if drawing else gap) - 1e-9:
                drawing = not drawing
                pattern_position = 0.0


def _save(image, png_path, scale):
    folder = os.path.dirname(png_path)
    if folder and not os.path.exists(folder):
        os.makedirs(folder)
    image.save(png_path, dpi=(96 * scale, 96 * scale))
    return png_path


# --------------------------------------------------------------------------------------
# line chart
# --------------------------------------------------------------------------------------
def _y_range(values, y_min, y_max):
    low, high = min(values), max(values)
    non_negative = low >= 0.0
    if high - low < 1e-9:
        low, high = low - 0.5, high + 0.5
    padding = (high - low) * 0.10
    low, high = low - padding, high + padding
    if non_negative:
        low = max(low, 0.0)
    if y_min is not None:
        low = float(y_min)
    if y_max is not None:
        high = float(y_max)
    if high - low < 1e-9:
        high = low + 1.0
    step = _nice_step(high - low)
    low = math.floor(round(low / step, 9)) * step
    high = math.ceil(round(high / step, 9)) * step
    return low, high, step


def line_chart(panels, png_path, title=None, x_label='epoch', figure_size=(1260, 520),
               scale=2, shared_y=True):
    '''
    Draw one or more line-chart panels side by side.

    panels: list of dicts with the keys
        title    : panel title,
        series   : list of dicts {label, values, color (optional), dashed (optional)},
        y_label  : y axis label,
        y_min / y_max : optional fixed axis limits for this panel,
        vlines   : optional list of {x (1-based epoch), label (optional), color (optional)}.
    '''
    S = float(scale)
    width, height = int(figure_size[0] * S), int(figure_size[1] * S)
    image = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font_title, font_panel = _font(22 * S, True), _font(19 * S, True)
    font_label, font_tick = _font(15 * S), _font(13 * S)

    if title:
        _text(draw, width / 2.0, 14 * S, str(title), font_title, anchor='ma')

    n_panel = max(1, len(panels))
    gap, margin_left, margin_right = 70 * S, 88 * S, 28 * S
    panel_width = (width - margin_left - margin_right - gap * (n_panel - 1)) / float(n_panel)
    top, bottom = 82 * S, height - 62 * S

    shared_values = [float(value) for panel in panels for entry in panel.get('series', [])
                     for value in entry.get('values', []) if value == value]
    shared_limits = (_y_range(shared_values, None, None) if (shared_y and shared_values) else None)

    for panel_index, panel in enumerate(panels):
        left = margin_left + panel_index * (panel_width + gap)
        right = left + panel_width

        series = [entry for entry in panel.get('series', []) if entry.get('values')]
        values = [float(value) for entry in series for value in entry['values'] if value == value]
        if not values:
            continue
        if shared_limits is not None and panel.get('y_min') is None and panel.get('y_max') is None:
            low, high, step = shared_limits
        else:
            own_low, own_high, step = _y_range(values, panel.get('y_min'), panel.get('y_max'))
            if shared_limits is not None:
                own_low = panel['y_min'] if panel.get('y_min') is not None else shared_limits[0]
                own_high = panel['y_max'] if panel.get('y_max') is not None else shared_limits[1]
                step = _nice_step(own_high - own_low)
            low, high = own_low, own_high
        n_tick = max(1, int(round((high - low) / step)))

        for index in range(n_tick + 1):
            y = bottom - (bottom - top) * index / float(n_tick)
            draw.line([(left, y), (right, y)], fill=(226, 226, 226), width=max(1, int(S)))
            _text(draw, left - 8 * S, y, _format_tick(low + step * index), font_tick,
                  fill=(70, 70, 70), anchor='rm')

        n_point = max(len(entry['values']) for entry in series)
        inset = 12 * S
        plot_left, plot_right = left + inset, right - inset

        def x_of(index):
            return plot_left + (plot_right - plot_left) * index / float(max(n_point - 1, 1))

        stride = max(1, int(math.ceil(n_point / 9.0)))
        ticks = list(range(0, n_point, stride))
        if ticks and ticks[-1] != n_point - 1:
            if (n_point - 1) - ticks[-1] <= stride / 2.0:
                ticks.pop()             # the last label would touch the previous one
            ticks.append(n_point - 1)
        for index in ticks:
            draw.line([(x_of(index), top), (x_of(index), bottom)], fill=(242, 242, 242),
                      width=max(1, int(S)))
            _text(draw, x_of(index), bottom + 8 * S, str(index + 1), font_tick,
                  fill=(70, 70, 70), anchor='ma')

        draw.rectangle([left, top, right, bottom], outline=(90, 90, 90), width=int(2 * S))

        for line in panel.get('vlines', []) or []:
            index = float(line['x']) - 1.0
            if 0 <= index <= n_point - 1:
                x = x_of(index)
                color = line.get('color') or (110, 110, 110)
                _dashed_line(draw, [(x, top), (x, bottom)], color, max(1, int(1.5 * S)),
                             6 * S, 4 * S)
                if line.get('label'):
                    _text(draw, x + 4 * S, bottom - 6 * S, str(line['label']), font_tick,
                          fill=color, anchor='lb')

        for series_index, entry in enumerate(series):
            color = entry.get('color') or PALETTE[series_index % len(PALETTE)]
            points = []
            for index, value in enumerate(entry['values']):
                value = float(value)
                if value != value:
                    continue
                points.append((x_of(index), bottom - (bottom - top) * (value - low) / (high - low)))
            if entry.get('dashed') and len(points) > 1:
                _dashed_line(draw, points, color, int(3 * S), 9 * S, 5 * S)
            elif len(points) > 1:
                draw.line(points, fill=color, width=int(3 * S), joint='curve')
            for x, y in points:
                draw.ellipse([x - 3 * S, y - 3 * S, x + 3 * S, y + 3 * S], fill=color)

        _text(draw, (left + right) / 2.0, top - 32 * S, str(panel.get('title', '')), font_panel,
              anchor='ma')
        _text(draw, (left + right) / 2.0, bottom + 32 * S, x_label, font_label, anchor='ma')
        _vertical_text(image, panel.get('y_label', ''), font_label,
                       (left - 52 * S, (top + bottom) / 2.0))

        if len(series) > 1:
            entries = [(entry.get('label', 'series ' + str(index)),
                        entry.get('color') or PALETTE[index % len(PALETTE)],
                        bool(entry.get('dashed'))) for index, entry in enumerate(series)]
            legend_width = max(_text_size(label, font_label)[0] for label, _, _ in entries) + 54 * S
            legend_height = 24 * S * len(entries) + 10 * S
            legend_x, legend_y = right - legend_width - 6 * S, top + 8 * S
            draw.rectangle([legend_x, legend_y, right - 6 * S, legend_y + legend_height],
                           fill=(255, 255, 255), outline=(200, 200, 200))
            for index, (label, color, dashed) in enumerate(entries):
                y = legend_y + 7 * S + index * 24 * S
                if dashed:
                    _dashed_line(draw, [(legend_x + 10 * S, y + 8 * S), (legend_x + 36 * S, y + 8 * S)],
                                 color, int(3 * S), 7 * S, 4 * S)
                else:
                    draw.line([(legend_x + 10 * S, y + 8 * S), (legend_x + 36 * S, y + 8 * S)],
                              fill=color, width=int(3 * S))
                _text(draw, legend_x + 42 * S, y, label, font_label)

    return _save(image, png_path, scale)


# --------------------------------------------------------------------------------------
# bar chart
# --------------------------------------------------------------------------------------
def bar_chart(categories, groups, png_path, title=None, y_label='', figure_size=(1100, 500),
              value_format='%.3f', scale=2):
    '''Grouped bars; one group of bars per entry of `groups` ({label, values, color})'''
    S = float(scale)
    width, height = int(figure_size[0] * S), int(figure_size[1] * S)
    image = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font_title, font_label, font_tick = _font(22 * S, True), _font(15 * S), _font(13 * S)

    if title:
        _text(draw, width / 2.0, 14 * S, str(title), font_title, anchor='ma')

    left, right, top, bottom = 90 * S, width - 30 * S, 90 * S, height - 70 * S
    values = [float(value) for group in groups for value in group['values'] if value == value]
    high = max(values) if values else 1.0
    high = high * 1.18 if high > 0 else 1.0
    step = _nice_step(high)
    high = math.ceil(round(high / step, 9)) * step
    n_tick = max(1, int(round(high / step)))

    for index in range(n_tick + 1):
        y = bottom - (bottom - top) * index / float(n_tick)
        draw.line([(left, y), (right, y)], fill=(226, 226, 226), width=max(1, int(S)))
        _text(draw, left - 8 * S, y, _format_tick(step * index), font_tick, fill=(70, 70, 70),
              anchor='rm')
    draw.rectangle([left, top, right, bottom], outline=(90, 90, 90), width=int(2 * S))
    _vertical_text(image, y_label, font_label, (left - 52 * S, (top + bottom) / 2.0))

    n_category, n_group = max(1, len(categories)), max(1, len(groups))
    slot = (right - left) / float(n_category)
    bar_width = slot * 0.72 / n_group
    for category_index, category in enumerate(categories):
        base_x = left + slot * (category_index + 0.5)
        for group_index, group in enumerate(groups):
            value = float(group['values'][category_index])
            color = group.get('color') or PALETTE[group_index % len(PALETTE)]
            x0 = base_x - (bar_width * n_group) / 2.0 + group_index * bar_width
            y0 = bottom - (bottom - top) * value / high
            draw.rectangle([x0 + 2 * S, y0, x0 + bar_width - 2 * S, bottom], fill=color)
            _text(draw, x0 + bar_width / 2.0, y0 - 6 * S, value_format % value, _font(12 * S),
                  anchor='mb')
        _text(draw, base_x, bottom + 12 * S, str(category), font_tick, anchor='ma')

    if len(groups) > 1:
        for group_index, group in enumerate(groups):
            color = group.get('color') or PALETTE[group_index % len(PALETTE)]
            x = left + 8 * S + group_index * 190 * S
            draw.rectangle([x, top + 12 * S, x + 16 * S, top + 26 * S], fill=color)
            _text(draw, x + 24 * S, top + 12 * S, str(group.get('label', '')), font_tick)

    return _save(image, png_path, scale)


# --------------------------------------------------------------------------------------
# architecture diagram
# --------------------------------------------------------------------------------------
BLUE, ORANGE, GREY = (232, 240, 250), (250, 238, 228), (238, 238, 238)


def _block(draw, box, lines, fonts, fill, outline, S):
    draw.rounded_rectangle(box, radius=int(10 * S), fill=fill, outline=outline, width=int(2 * S))
    x0, y0, x1, y1 = box
    line_height = 24 * S
    y = (y0 + y1) / 2.0 - line_height * len(lines) / 2.0
    for index, line in enumerate(lines):
        _text(draw, (x0 + x1) / 2.0, y + index * line_height, line,
              fonts[0] if index == 0 else fonts[1], anchor='ma')


def _arrow(draw, x, y0, y1, S):
    draw.line([(x, y0), (x, y1)], fill=(90, 90, 90), width=int(2 * S))
    draw.polygon([(x - 6 * S, y1 - 8 * S), (x + 6 * S, y1 - 8 * S), (x, y1)], fill=(90, 90, 90))


def architecture_diagram(png_path, figure_size=(1320, 800), scale=2, classification_vocab=30000,
                         generation_vocab=None, classification_hidden=128, generation_hidden=256,
                         embedding_dim=128, classification_dropout=(0.2, 0.3),
                         generation_dropout=0.5, max_review_tokens=300, max_joke_tokens=64):
    '''
    The two Stage 4 models: the sentiment classifier (left) and the joke generator (right).
    Both call the same encoder implementation (the cell type is the ablation variable); the
    hidden size, the dropout, the head and the loss differ.
    '''
    S = float(scale)
    width, height = int(figure_size[0] * S), int(figure_size[1] * S)
    image = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font_title, font_block, font_small = _font(20 * S, True), _font(15 * S, True), _font(13 * S)
    gen_vocab = ('V = ' + str(generation_vocab)) if generation_vocab else 'V'

    columns = [(40, 620, 'Text classification'), (690, 1270, 'Text generation')]
    classifier = [
        (['Input: token ids (T \u2264 ' + str(max_review_tokens) + ')',
          'vocabulary ' + format(classification_vocab, ','),
          'Embedding (V \u00d7 ' + str(embedding_dim) + ')',
          'dropout ' + str(classification_dropout[0])], BLUE),
        (['Recurrent encoder',
          'RNN / GRU / LSTM, H = ' + str(classification_hidden)], BLUE),
        (['Pooling', 'last state / mean / max',
          'dropout ' + str(classification_dropout[1])], BLUE),
        (['Linear (' + str(classification_hidden) + ' \u00d7 2)', 'cross entropy, 2 classes',
          'negative / positive'], ORANGE),
    ]
    generator = [
        (['Input: token ids (T \u2264 ' + str(max_joke_tokens) + ')', '<bos> w1 w2 ... <eos>',
          'Embedding (V \u00d7 ' + str(embedding_dim) + '), ' + gen_vocab,
          'dropout ' + str(generation_dropout)], BLUE),
        (['Recurrent encoder',
          'RNN / GRU / LSTM, H = ' + str(generation_hidden),
          'dropout ' + str(generation_dropout) + ' on the output'], BLUE),
        (['Linear (' + str(generation_hidden) + ' \u00d7 V)',
          'cross entropy over V words, <pad> ignored'], ORANGE),
        (['Sampling (inference only)', 'temperature + top-k',
          'next word \u2192 append'], GREY),
    ]

    for (x0, x1, title), blocks in zip(columns, [classifier, generator]):
        _text(draw, (x0 + x1) / 2.0 * S, 16 * S, title, font_title, anchor='ma')
        box_height, gap, top = 112 * S, 36 * S, 64 * S
        center = (x0 + x1) / 2.0 * S
        for index, (lines, fill) in enumerate(blocks):
            y0 = top + index * (box_height + gap)
            box = ((x0 + 40) * S, y0, (x1 - 40) * S, y0 + box_height)
            _block(draw, box, lines, (font_block, font_small), fill, (70, 100, 140), S)
            if index < len(blocks) - 1:
                _arrow(draw, center, y0 + box_height, y0 + box_height + gap, S)

    legend_y = height - 74 * S
    for index, (color, label) in enumerate([(BLUE, 'trained layers'),
                                            (ORANGE, 'output layer and loss'),
                                            (GREY, 'not trained')]):
        x = (260 + index * 280) * S
        draw.rectangle([x, legend_y, x + 22 * S, legend_y + 16 * S], fill=color,
                       outline=(70, 100, 140))
        _text(draw, x + 30 * S, legend_y, label, font_small)
    _text(draw, width / 2.0, height - 36 * S,
          'Same encoder implementation (the cell type is the ablation variable); '
          'hidden size, dropout, head and loss differ.',
          _font(14 * S), fill=(80, 80, 80), anchor='ma')
    return _save(image, png_path, scale)