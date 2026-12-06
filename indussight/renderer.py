"""
High-Craft Supersampled Procedural Renderer (`renderer.py`).

Renders `SceneSpec` into crisp 1360x900 industrial control panel & P&ID images
using 2x supersampling (2720x1800 -> Lanczos downsample), while recording exact
element bounding boxes and foreground/background sample coordinates for the
independent 4-gate solvability validator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .scene import BBox, GaugeSpec, SceneSpec


CANVAS_W = 1360
CANVAS_H = 900
SS = 2  # 2x supersampling factor


@dataclass
class ContrastProbe:
    name: str
    fg_xy: Tuple[int, int]
    bg_xy: Tuple[int, int]
    expected_min_ratio: float = 2.6


@dataclass
class RenderMetadata:
    width: int = CANVAS_W
    height: int = CANVAS_H
    bboxes: List[BBox] = field(default_factory=list)
    contrast_probes: List[ContrastProbe] = field(default_factory=list)
    gauge_centers: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    valve_centers: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    manifold_centers: Dict[str, Tuple[float, float]] = field(default_factory=dict)


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    candidates: List[str] = []
    if mono:
        candidates.extend(["consolab.ttf" if bold else "consola.ttf", "courbd.ttf" if bold else "cour.ttf"])
    elif bold:
        candidates.extend(["arialbd.ttf", "segoeuib.ttf", "calibrib.ttf"])
    else:
        candidates.extend(["arial.ttf", "segoeui.ttf", "calibri.ttf"])

    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int],
) -> Tuple[float, float, float, float]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = xy[0] - tw / 2.0 - bbox[0]
    ty = xy[1] - th / 2.0 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=fill)
    return (xy[0] - tw / 2.0, xy[1] - th / 2.0, xy[0] + tw / 2.0, xy[1] + th / 2.0)


def _draw_section_frame(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    title: str,
    subtitle: str = "",
) -> None:
    draw.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=12 * SS,
        fill=(22, 28, 36),
        outline=(64, 78, 96),
        width=2 * SS,
    )
    # Header strip inside panel
    hdr_h = 32 * SS
    draw.rounded_rectangle(
        (x1 + 2 * SS, y1 + 2 * SS, x2 - 2 * SS, y1 + hdr_h),
        radius=10 * SS,
        fill=(31, 41, 55),
    )
    draw.line((x1 + 2 * SS, y1 + hdr_h, x2 - 2 * SS, y1 + hdr_h), fill=(56, 72, 92), width=2 * SS)

    f_title = _load_font(13 * SS, bold=True)
    f_sub = _load_font(11 * SS, mono=True)
    draw.text((x1 + 14 * SS, y1 + 8 * SS), title, font=f_title, fill=(226, 232, 240))
    if subtitle:
        sb = draw.textbbox((0, 0), subtitle, font=f_sub)
        sw = sb[2] - sb[0]
        draw.text((x2 - sw - 14 * SS, y1 + 9 * SS), subtitle, font=f_sub, fill=(148, 163, 184))

    # Corner rivets
    for rx, ry in [(x1 + 8 * SS, y2 - 8 * SS), (x2 - 8 * SS, y2 - 8 * SS)]:
        draw.ellipse((rx - 3 * SS, ry - 3 * SS, rx + 3 * SS, ry + 3 * SS), fill=(71, 85, 105))


def _render_gauges(
    draw: ImageDraw.ImageDraw,
    scene: SceneSpec,
    meta: RenderMetadata,
) -> None:
    x1, y1, x2, y2 = 20 * SS, 68 * SS, 924 * SS, 426 * SS
    _draw_section_frame(
        draw,
        x1,
        y1,
        x2,
        y2,
        "SECTION A · ANALOG PRESSURE / PROCESS GAUGES",
        "MECHANICAL BOURDON DIALS (PRIMARY REFERENCE)",
    )

    n = len(scene.gauges)
    inner_x1 = x1 + 18 * SS
    inner_x2 = x2 - 18 * SS
    slot_w = (inner_x2 - inner_x1) / n
    cy = y1 + 178 * SS
    radius = (88 if n == 4 else 98) * SS

    f_tick = _load_font((10 if n == 4 else 11) * SS, bold=True, mono=True)
    f_unit = _load_font(12 * SS, bold=True, mono=True)
    f_tag = _load_font(13 * SS, bold=True, mono=True)
    f_sub = _load_font(9 * SS, bold=False)

    for idx, g in enumerate(scene.gauges):
        cx = inner_x1 + slot_w * (idx + 0.5)
        meta.gauge_centers[g.gauge_id] = (cx / SS, cy / SS, radius / SS)

        # Metallic outer bezel + ivory high-contrast dial face
        draw.ellipse(
            (cx - radius - 8 * SS, cy - radius - 8 * SS, cx + radius + 8 * SS, cy + radius + 8 * SS),
            fill=(51, 65, 85),
            outline=(100, 116, 139),
            width=2 * SS,
        )
        draw.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            fill=(245, 247, 250),
            outline=(30, 41, 59),
            width=3 * SS,
        )

        # Redline danger zone arc along outer rim
        red_frac = (g.redline_val - g.min_val) / float(g.max_val - g.min_val)
        red_start_deg = g.start_angle_deg + red_frac * g.sweep_angle_deg
        red_end_deg = g.start_angle_deg + g.sweep_angle_deg
        arc_r = radius - 8 * SS
        draw.arc(
            (cx - arc_r, cy - arc_r, cx + arc_r, cy + arc_r),
            start=red_start_deg,
            end=red_end_deg,
            fill=(220, 38, 38),
            width=7 * SS,
        )

        # Minor & major ticks
        num_minor = int((g.max_val - g.min_val) / g.minor_step)
        for step_i in range(num_minor + 1):
            v = g.min_val + step_i * g.minor_step
            frac = (v - g.min_val) / float(g.max_val - g.min_val)
            ang_deg = g.start_angle_deg + frac * g.sweep_angle_deg
            ang_rad = math.radians(ang_deg)
            is_major = (v - g.min_val) % g.major_step == 0

            r_outer = radius - 6 * SS
            r_inner = radius - (20 * SS if is_major else 12 * SS)
            tx1 = cx + r_inner * math.cos(ang_rad)
            ty1 = cy + r_inner * math.sin(ang_rad)
            tx2 = cx + r_outer * math.cos(ang_rad)
            ty2 = cy + r_outer * math.sin(ang_rad)
            tick_color = (185, 28, 28) if v >= g.redline_val else (15, 23, 42)
            draw.line((tx1, ty1, tx2, ty2), fill=tick_color, width=(3 if is_major else 1) * SS)

            if is_major:
                r_lbl = radius - 34 * SS
                lx = cx + r_lbl * math.cos(ang_rad)
                ly = cy + r_lbl * math.sin(ang_rad)
                tb = _draw_centered_text(draw, (lx, ly), str(int(v)), f_tick, tick_color)
                meta.bboxes.append(
                    BBox(tb[0] / SS, tb[1] / SS, tb[2] / SS, tb[3] / SS, f"{g.gauge_id}_tick_{v}", "gauge_tick")
                )

        # Unit label in lower-middle opening of the 270° sweep (around 90° = straight down)
        ub = _draw_centered_text(draw, (cx, cy + radius * 0.48), g.unit, f_unit, (51, 65, 85))
        meta.bboxes.append(BBox(ub[0] / SS, ub[1] / SS, ub[2] / SS, ub[3] / SS, f"{g.gauge_id}_unit", "gauge_unit"))

        # Needle polygon (tapered high-contrast crimson-red pointer)
        n_rad = math.radians(g.needle_angle_deg)
        perp_rad = n_rad + math.pi / 2.0
        tip_r = radius - 14 * SS
        tail_r = 18 * SS
        half_w = 4.2 * SS

        tip = (cx + tip_r * math.cos(n_rad), cy + tip_r * math.sin(n_rad))
        tail_l = (
            cx - tail_r * math.cos(n_rad) + half_w * math.cos(perp_rad),
            cy - tail_r * math.sin(n_rad) + half_w * math.sin(perp_rad),
        )
        tail_r_pt = (
            cx - tail_r * math.cos(n_rad) - half_w * math.cos(perp_rad),
            cy - tail_r * math.sin(n_rad) - half_w * math.sin(perp_rad),
        )
        draw.polygon([tip, tail_l, tail_r_pt], fill=(217, 28, 36), outline=(127, 29, 29))

        # Record contrast probe on needle midpoint vs adjacent dial face
        mid_r = radius * 0.42
        n_px = int((cx + mid_r * math.cos(n_rad)) / SS)
        n_py = int((cy + mid_r * math.sin(n_rad)) / SS)
        bg_off = 14  # pixels perpendicular on ivory dial face
        bg_px = int(n_px + bg_off * math.cos(perp_rad))
        bg_py = int(n_py + bg_off * math.sin(perp_rad))
        meta.contrast_probes.append(
            ContrastProbe(name=f"needle_{g.gauge_id}", fg_xy=(n_px, n_py), bg_xy=(bg_px, bg_py), expected_min_ratio=2.2)
        )

        # Center brass/dark cap
        draw.ellipse((cx - 9 * SS, cy - 9 * SS, cx + 9 * SS, cy + 9 * SS), fill=(30, 41, 59), outline=(148, 163, 184), width=2 * SS)

        # Bolted Nameplate below gauge
        plate_w = (82 if n == 4 else 92) * SS
        py1 = cy + radius + 16 * SS
        py2 = py1 + 42 * SS
        draw.rounded_rectangle(
            (cx - plate_w, py1, cx + plate_w, py2),
            radius=6 * SS,
            fill=(15, 23, 42),
            outline=(100, 116, 139),
            width=2 * SS,
        )
        _draw_centered_text(draw, (cx, py1 + 14 * SS), g.gauge_id, f_tag, (56, 189, 248))
        _draw_centered_text(draw, (cx, py1 + 31 * SS), g.subsystem, f_sub, (203, 213, 225))
        meta.bboxes.append(
            BBox((cx - plate_w) / SS, py1 / SS, (cx + plate_w) / SS, py2 / SS, g.gauge_id, "nameplate")
        )


def _render_digital_plc(
    draw: ImageDraw.ImageDraw,
    scene: SceneSpec,
    meta: RenderMetadata,
) -> None:
    x1, y1, x2, y2 = 938 * SS, 68 * SS, 1340 * SS, 426 * SS
    _draw_section_frame(
        draw,
        x1,
        y1,
        x2,
        y2,
        "SECTION B · PLC TELEMETRY",
        "TRANSMITTER READOUT",
    )

    f_hdr = _load_font(11 * SS, bold=True, mono=True)
    f_ch = _load_font(13 * SS, bold=True, mono=True)
    f_val = _load_font(19 * SS, bold=True, mono=True)
    f_note = _load_font(10 * SS, mono=True)

    # Table column headers
    hy = y1 + 46 * SS
    draw.text((x1 + 18 * SS, hy), "CHAN / SENSOR", font=f_hdr, fill=(148, 163, 184))
    draw.text((x2 - 155 * SS, hy), "DIGITAL VALUE", font=f_hdr, fill=(148, 163, 184))

    rows_top = y1 + 70 * SS
    avail_h = (y2 - 42 * SS) - rows_top
    row_h = avail_h / len(scene.digital_channels)

    for idx, ch in enumerate(scene.digital_channels):
        ry1 = rows_top + idx * row_h + 4 * SS
        ry2 = rows_top + (idx + 1) * row_h - 6 * SS
        draw.rounded_rectangle(
            (x1 + 14 * SS, ry1, x2 - 14 * SS, ry2),
            radius=8 * SS,
            fill=(11, 17, 26),
            outline=(45, 58, 76),
            width=2 * SS,
        )

        cy = (ry1 + ry2) / 2.0
        draw.text((x1 + 26 * SS, cy - 15 * SS), ch.channel_id, font=f_ch, fill=(226, 232, 240))
        draw.text((x1 + 26 * SS, cy + 3 * SS), f"LINK -> {ch.linked_gauge_id}", font=f_note, fill=(125, 211, 252))

        # 7-segment style recessed numeric box
        vx1, vy1, vx2, vy2 = x2 - 172 * SS, ry1 + 8 * SS, x2 - 24 * SS, ry2 - 8 * SS
        draw.rounded_rectangle((vx1, vy1, vx2, vy2), radius=5 * SS, fill=(6, 24, 20), outline=(20, 83, 45), width=1 * SS)

        val_str = f"{ch.displayed_value:.1f}" if not float(ch.displayed_value).is_integer() else f"{int(ch.displayed_value)}"
        disp_text = f"{val_str} {ch.unit}"
        tb = _draw_centered_text(draw, ((vx1 + vx2) / 2.0, (vy1 + vy2) / 2.0), disp_text, f_val, (74, 222, 128))
        meta.bboxes.append(BBox(tb[0] / SS, tb[1] / SS, tb[2] / SS, tb[3] / SS, f"plc_{ch.channel_id}", "plc_value"))

    draw.text(
        (x1 + 16 * SS, y2 - 26 * SS),
        "NOTE: VERIFY DIGITAL CHANNELS AGAINST ANALOG DIALS",
        font=f_note,
        fill=(251, 191, 36),
    )


def _draw_valve_symbol(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    valve_id: str,
    is_open: bool,
    meta: RenderMetadata,
) -> None:
    """Draws an unmistakable P&ID bowtie valve + stem + state badge + ID tag."""
    w = 22 * SS
    h = 15 * SS
    fill_col = (22, 163, 74) if is_open else (220, 38, 38)
    edge_col = (187, 247, 208) if is_open else (254, 202, 202)

    # Left & right triangles meeting at (cx, cy)
    draw.polygon([(cx - w, cy - h), (cx - w, cy + h), (cx, cy)], fill=fill_col, outline=edge_col, width=2 * SS)
    draw.polygon([(cx + w, cy - h), (cx + w, cy + h), (cx, cy)], fill=fill_col, outline=edge_col, width=2 * SS)

    # Stem & actuator handle orientation: parallel bar if OPEN, perpendicular crossbar + X if CLOSED
    draw.line((cx, cy, cx, cy - 22 * SS), fill=(226, 232, 240), width=3 * SS)
    if is_open:
        draw.line((cx - 14 * SS, cy - 22 * SS, cx + 14 * SS, cy - 22 * SS), fill=(74, 222, 128), width=4 * SS)
    else:
        draw.line((cx - 10 * SS, cy - 26 * SS, cx + 10 * SS, cy - 18 * SS), fill=(248, 113, 113), width=4 * SS)
        draw.line((cx - 10 * SS, cy - 18 * SS, cx + 10 * SS, cy - 26 * SS), fill=(248, 113, 113), width=4 * SS)

    # Label pill below valve
    f_v = _load_font(11 * SS, bold=True, mono=True)
    state_txt = "OPEN" if is_open else "SHUT"
    pill_txt = f"{valve_id}:{state_txt}"
    pw, ph = 46 * SS, 18 * SS
    py1 = cy + 19 * SS
    draw.rounded_rectangle(
        (cx - pw, py1, cx + pw, py1 + ph),
        radius=5 * SS,
        fill=(15, 23, 42),
        outline=fill_col,
        width=2 * SS,
    )
    _draw_centered_text(draw, (cx, py1 + ph / 2.0), pill_txt, f_v, (241, 245, 249))
    meta.bboxes.append(
        BBox((cx - pw) / SS, py1 / SS, (cx + pw) / SS, (py1 + ph) / SS, f"valve_{valve_id}", "valve_label")
    )
    meta.valve_centers[valve_id] = (cx / SS, cy / SS)


def _render_flow_schematic(
    draw: ImageDraw.ImageDraw,
    scene: SceneSpec,
    meta: RenderMetadata,
) -> None:
    x1, y1, x2, y2 = 20 * SS, 440 * SS, 868 * SS, 880 * SS
    _draw_section_frame(
        draw,
        x1,
        y1,
        x2,
        y2,
        "SECTION C · P&ID VALVE-FLOW TOPOLOGY",
        "GREEN [OPEN]=FLOW  |  RED [SHUT]=BLOCKED  |  ARC=NO-CONNECT BRIDGE",
    )

    fn = scene.flow_network
    num_lanes = len(fn.manifolds)

    top_pad = y1 + 78 * SS
    bot_pad = y2 - 48 * SS
    lane_ys = [
        top_pad + i * ((bot_pad - top_pad) / max(1, num_lanes - 1))
        for i in range(num_lanes)
    ]

    src_x = x1 + 66 * SS
    v1_x = x1 + 265 * SS
    junc_x = x1 + 435 * SS
    v2_x = x1 + 605 * SS
    man_x = x2 - 68 * SS

    pipe_col = (148, 163, 184)
    pipe_w = 6 * SS

    # Compute source header vertical span
    split_idx = num_lanes // 2 + num_lanes % 2
    src_groups = [list(range(0, split_idx)), list(range(split_idx, num_lanes))]
    f_node = _load_font(12 * SS, bold=True, mono=True)

    # 1. Draw supply headers & horizontal lane pipes
    for s_idx, lanes in enumerate(src_groups):
        if not lanes:
            continue
        sy = sum(lane_ys[l] for l in lanes) / len(lanes)
        header_x = src_x + 54 * SS
        # Vertical manifold bar connecting lanes fed by this source
        draw.line((header_x, lane_ys[lanes[0]], header_x, lane_ys[lanes[-1]]), fill=(56, 189, 248), width=pipe_w)
        draw.line((src_x + 34 * SS, sy, header_x, sy), fill=(56, 189, 248), width=pipe_w)

        # Pressurized source tank box
        bx1, by1, bx2, by2 = src_x - 38 * SS, sy - 20 * SS, src_x + 38 * SS, sy + 20 * SS
        draw.rounded_rectangle((bx1, by1, bx2, by2), radius=6 * SS, fill=(3, 105, 161), outline=(125, 211, 252), width=2 * SS)
        _draw_centered_text(draw, (src_x, sy), fn.sources[s_idx], f_node, (240, 249, 255))
        meta.bboxes.append(BBox(bx1 / SS, by1 / SS, bx2 / SS, by2 / SS, fn.sources[s_idx], "source_box"))

        for l in lanes:
            ly = lane_ys[l]
            draw.line((header_x, ly, man_x - 38 * SS, ly), fill=pipe_col, width=pipe_w)
            # Flow direction arrows along lane
            for ax in (x1 + 165 * SS, x1 + 515 * SS, x1 + 705 * SS):
                draw.polygon([(ax + 8 * SS, ly), (ax - 5 * SS, ly - 6 * SS), (ax - 5 * SS, ly + 6 * SS)], fill=(203, 213, 225))

    # 2. Draw cross-tie header pipes at junction X (with unmistakable bridge hops over skipped lanes!)
    drawn_ties = set()
    for e in fn.edges:
        if e.src.startswith("J-") and e.dst.startswith("J-"):
            la = int(e.src.split("-")[1])
            lb = int(e.dst.split("-")[1])
            pair = (min(la, lb), max(la, lb))
            if pair in drawn_ties:
                continue
            drawn_ties.add(pair)
            ya, yb = lane_ys[pair[0]], lane_ys[pair[1]]
            if pair[1] - pair[0] == 1:
                draw.line((junc_x, ya, junc_x, yb), fill=pipe_col, width=pipe_w)
            else:
                # Non-connecting bridge hop over intermediate lane!
                mid_lane = pair[0] + 1
                mid_y = lane_ys[mid_lane]
                gap = 18 * SS
                draw.line((junc_x, ya, junc_x, mid_y - gap), fill=pipe_col, width=pipe_w)
                draw.line((junc_x, mid_y + gap, junc_x, yb), fill=pipe_col, width=pipe_w)
                # Draw semicircular bridge jump to the right of junc_x
                draw.arc(
                    (junc_x - gap, mid_y - gap, junc_x + gap, mid_y + gap),
                    start=270,
                    end=90,
                    fill=(250, 204, 21),
                    width=pipe_w,
                )

            # Soldered junction dots ONLY at connected endpoints
            for jy in (ya, yb):
                draw.ellipse((junc_x - 7 * SS, jy - 7 * SS, junc_x + 7 * SS, jy + 7 * SS), fill=(248, 250, 252), outline=(30, 41, 59), width=2 * SS)

    # 3. Draw Output Manifolds (neutral slate styling so model MUST trace topology!)
    for l, m_id in enumerate(fn.manifolds):
        ly = lane_ys[l]
        bx1, by1, bx2, by2 = man_x - 38 * SS, ly - 19 * SS, man_x + 38 * SS, ly + 19 * SS
        draw.rounded_rectangle((bx1, by1, bx2, by2), radius=6 * SS, fill=(30, 41, 59), outline=(148, 163, 184), width=2 * SS)
        _draw_centered_text(draw, (man_x, ly), m_id, f_node, (248, 250, 252))
        meta.bboxes.append(BBox(bx1 / SS, by1 / SS, bx2 / SS, by2 / SS, m_id, "manifold_box"))
        meta.manifold_centers[m_id] = (man_x / SS, ly / SS)

    # 4. Draw all valves on top of pipes
    for vid, vnode in fn.valves.items():
        vx = v1_x if vnode.col == 0 else v2_x
        vy = lane_ys[vnode.row]
        _draw_valve_symbol(draw, vx, vy, vid, vnode.is_open, meta)


def _render_annunciator(
    draw: ImageDraw.ImageDraw,
    scene: SceneSpec,
    meta: RenderMetadata,
) -> None:
    x1, y1, x2, y2 = 882 * SS, 440 * SS, 1340 * SS, 880 * SS
    _draw_section_frame(
        draw,
        x1,
        y1,
        x2,
        y2,
        "SECTION D · ALARM MATRIX",
        f"{scene.annunciator_rows}x{scene.annunciator_cols} STATUS GRID",
    )

    rows = scene.annunciator_rows
    cols = scene.annunciator_cols

    grid_x1 = x1 + 42 * SS
    grid_y1 = y1 + 66 * SS
    grid_x2 = x2 - 16 * SS
    grid_y2 = y2 - 18 * SS

    cell_w = (grid_x2 - grid_x1) / cols
    cell_h = (grid_y2 - grid_y1) / rows

    f_axis = _load_font(11 * SS, bold=True, mono=True)
    f_code = _load_font(10 * SS, bold=True, mono=True)
    f_state = _load_font(12 * SS, bold=True, mono=True)

    # Column & row coordinate headers
    for c in range(1, cols + 1):
        cx = grid_x1 + (c - 0.5) * cell_w
        _draw_centered_text(draw, (cx, grid_y1 - 14 * SS), f"C{c}", f_axis, (148, 163, 184))
    for r in range(1, rows + 1):
        ry = grid_y1 + (r - 0.5) * cell_h
        _draw_centered_text(draw, (x1 + 22 * SS, ry), f"R{r}", f_axis, (148, 163, 184))

    palette = {
        "CRIT": ((127, 29, 29), (248, 113, 113), (254, 226, 226)),
        "WARN": ((120, 53, 15), (251, 191, 36), (254, 243, 199)),
        "OK":   ((20, 83, 45), (74, 222, 128), (220, 252, 231)),
        "OFF":  ((30, 41, 59), (100, 116, 139), (148, 163, 184)),
    }

    for tile in scene.annunciator_tiles:
        tx1 = grid_x1 + (tile.col - 1) * cell_w + 4 * SS
        ty1 = grid_y1 + (tile.row - 1) * cell_h + 4 * SS
        tx2 = grid_x1 + tile.col * cell_w - 4 * SS
        ty2 = grid_y1 + tile.row * cell_h - 4 * SS

        bg_col, border_col, txt_col = palette[tile.state]
        draw.rounded_rectangle((tx1, ty1, tx2, ty2), radius=6 * SS, fill=bg_col, outline=border_col, width=2 * SS)

        tcx = (tx1 + tx2) / 2.0
        tcy = (ty1 + ty2) / 2.0
        _draw_centered_text(draw, (tcx, tcy - 11 * SS), tile.code, f_code, txt_col)
        _draw_centered_text(draw, (tcx, tcy + 10 * SS), tile.state, f_state, txt_col)
        meta.bboxes.append(
            BBox(tx1 / SS, ty1 / SS, tx2 / SS, ty2 / SS, f"tile_{tile.coord_label}", "annunciator_tile")
        )


def _apply_perturbations(img: Image.Image, scene: SceneSpec) -> Image.Image:
    p = scene.perturbation
    if p.profile == "clean":
        return img

    if p.profile == "specular_glare":
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        w, h = img.size
        alpha = int(255 * p.glare_intensity)
        # Diagonal soft reflection streak across glass bezel
        band_w = 190
        offset = int((scene.seed % 320) - 80)
        pts = [
            (180 + offset, 0),
            (180 + offset + band_w, 0),
            (offset + band_w - 140, h),
            (offset - 140, h),
        ]
        odraw.polygon(pts, fill=(255, 255, 255, alpha))
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=28))
        composed = Image.alpha_composite(img.convert("RGBA"), overlay)
        return composed.convert("RGB")

    if p.profile == "camera_skew":
        # Subtle handheld rotation with dark industrial border fill
        rotated = img.rotate(p.skew_deg, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(12, 16, 22))
        return rotated

    if p.profile == "low_light_grain":
        dimmed = ImageEnhance.Brightness(img).enhance(p.brightness_scale)
        arr = np.asarray(dimmed, dtype=np.float32)
        rng_np = np.random.default_rng(scene.seed + 99173)
        noise = rng_np.normal(0.0, p.noise_sigma, size=arr.shape).astype(np.float32)
        noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy, mode="RGB")

    if p.profile == "motion_defocus":
        return img.filter(ImageFilter.GaussianBlur(radius=p.blur_radius))

    return img


def render_scene(
    scene: SceneSpec,
    output_path: Optional[Path] = None,
) -> Tuple[Image.Image, RenderMetadata]:
    """
    Renders `SceneSpec` to a `(1360, 900)` RGB PIL Image and returns `(image, metadata)`.
    """
    hi_w, hi_h = CANVAS_W * SS, CANVAS_H * SS
    canvas = Image.new("RGB", (hi_w, hi_h), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)
    meta = RenderMetadata()

    # Top industrial nameplate header
    draw.rectangle((0, 0, hi_w, 54 * SS), fill=(23, 31, 44))
    draw.line((0, 54 * SS, hi_w, 54 * SS), fill=(245, 158, 11), width=3 * SS)

    f_brand = _load_font(16 * SS, bold=True)
    f_meta = _load_font(12 * SS, bold=True, mono=True)
    draw.text(
        (22 * SS, 16 * SS),
        f"INDUSSIGHT CONTROL & PIPING TELEMETRY PANEL  //  UNIT {scene.panel_serial}",
        font=f_brand,
        fill=(248, 250, 252),
    )
    right_tag = f"SEED:{scene.seed}  |  TIER:{scene.difficulty.upper()}  |  COND:{scene.perturbation.profile.upper()}"
    rb = draw.textbbox((0, 0), right_tag, font=f_meta)
    draw.text((hi_w - (rb[2] - rb[0]) - 22 * SS, 19 * SS), right_tag, font=f_meta, fill=(251, 191, 36))

    # Render all 4 functional subsystems
    _render_gauges(draw, scene, meta)
    _render_digital_plc(draw, scene, meta)
    _render_flow_schematic(draw, scene, meta)
    _render_annunciator(draw, scene, meta)

    # Downsample 2x -> 1x with Lanczos anti-aliasing
    final_img = canvas.resize((CANVAS_W, CANVAS_H), resample=Image.Resampling.LANCZOS)
    final_img = _apply_perturbations(final_img, scene)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        final_img.save(output_path, format="PNG")

    return final_img, meta
