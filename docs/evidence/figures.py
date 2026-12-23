"""Render the two quantitative figures from the published evidence. Stdlib only."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BLUE, GREEN, MUTED = '#244bd1', '#087965', '#516176'


def chart(filename, title, panels, foot):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 396">',
             '<rect width="960" height="396" fill="#f5f7fb"/>']

    def label(x, y, text, size=18, color='#132339', bold=400):
        parts.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" '
                     f'font-weight="{bold}" font-size="{size}" fill="{color}">{text}</text>')

    label(26, 43, title, 26, bold=700)
    for i, (heading, rows, maximum) in enumerate(panels):
        x = 26 + i * 468
        label(x, 90, heading, 19, MUTED, 700)
        for j, (name, value, result, color) in enumerate(rows):
            y = 140 + 54 * j
            label(x, y, name)
            width = 218 * value / maximum
            parts.append(f'<rect x="{x+113}" y="{y-17}" width="{width:.2f}" height="19" fill="{color}"/>')
            label(x + 345, y, result, 18, color, 700)
    label(26, 363, foot, 17, MUTED)
    (ROOT / filename).write_text('\n'.join(parts + ['</svg>']) + '\n')


with (ROOT / 'sweep.csv').open() as f:
    runs = list(csv.DictReader(f))
panels = []
for mix, n in [('light', 12), ('heavy', 120)]:
    rows = []
    for key, name in [('fixed_pools', 'Fixed'), ('monolithic_shared', 'Shared'),
                      ('cost_aware_borrowing', 'Borrow'), ('naive_overflow', 'Overflow')]:
        row, = [r for r in runs if (r['mix'], r['n'], r['seed'], r['factor'], r['policy'])
                == (mix, str(n), '101', '1', key)]
        total = int(row['total'])
        rows.append((name, total, f'{total} / {32+n}', BLUE))
    panels.append((f'32 agent turns + {n} {mix} documents', rows, 32+n))
chart('pools.svg', 'Simulated  /  Share of work completed on time', panels,
      'Each bar uses its own workload total. Both the number and size of document requests change.')

cells = json.loads((ROOT / 'corrected/summary.json').read_text())['cells']
panels = []
for phase, heading in [('fit', '4,096 context  /  six repeats per size'),
                       ('holdout', '2,048 context  /  four repeats per size')]:
    rows = [(f"{r['p']:,} tok", r['step'], f"{r['step']:.2f} ms", GREEN)
            for r in cells if r['phase'] == phase]
    panels.append((heading, rows, 260))
chart('steps.svg', 'Measured  /  Median step time with four active decoders', panels,
      'Rows show incoming prompt length. Same 0–260 ms scale on both sides. One L4, eager execution.')
