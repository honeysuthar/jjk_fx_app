"""
effects.py
----------
Each fx_* function draws its effect onto a blank same-size overlay and
additively blends it onto the incoming frame. Keeping them pure
(frame in -> frame out) makes each one independently testable.
"""

import math
import random
import cv2
import numpy as np


def add_glow(frame, overlay):
    """Additively blend a glow overlay onto frame."""
    return cv2.add(frame, overlay)


def _lightning_path(p1, p2, rng, displace=80, depth=6):
    """Recursive midpoint-displacement lightning bolt between two points.
    Returns a list of (x, y) points from p1 to p2 with jagged fractal detail."""
    if depth <= 0 or displace < 2:
        return [p1, p2]
    mx = (p1[0] + p2[0]) / 2 + rng.uniform(-displace, displace)
    my = (p1[1] + p2[1]) / 2 + rng.uniform(-displace, displace)
    mid = (mx, my)
    left = _lightning_path(p1, mid, rng, displace * 0.55, depth - 1)
    right = _lightning_path(mid, p2, rng, displace * 0.55, depth - 1)
    return left[:-1] + right


def _draw_bolt(overlay, path, color, thickness=3):
    """Draw a single jagged bolt polyline. No random stub forks — any
    branching now happens by spawning a whole second bolt that itself
    travels to a screen edge (see fx_ram_lightning), so nothing dead-ends
    mid-air."""
    pts = [(int(x), int(y)) for x, y in path]
    for i in range(len(pts) - 1):
        cv2.line(overlay, pts[i], pts[i + 1], color, thickness, lineType=cv2.LINE_AA)


def _edge_point(w, h, rng, pad=20):
    """A random point sitting on (just outside) the frame boundary, so
    bolts aimed at it visibly run off the edge of the screen."""
    side = rng.choice(("top", "bottom", "left", "right"))
    if side == "top":
        return (rng.uniform(0, w), -pad)
    if side == "bottom":
        return (rng.uniform(0, w), h + pad)
    if side == "left":
        return (-pad, rng.uniform(0, h))
    return (w + pad, rng.uniform(0, h))


def _ray_to_edge(sx, sy, ang, w, h):
    """Point where a ray from (sx, sy) heading at angle `ang` exits the
    [0,w]x[0,h] frame box -- used to make cracks/bolts travel all the way
    to the edge of the screen instead of stopping partway."""
    dx, dy = math.cos(ang), math.sin(ang)
    candidates = []
    if dx > 1e-6:
        candidates.append((w - sx) / dx)
    elif dx < -1e-6:
        candidates.append((0 - sx) / dx)
    if dy > 1e-6:
        candidates.append((h - sy) / dy)
    elif dy < -1e-6:
        candidates.append((0 - sy) / dy)
    positive = [c for c in candidates if c > 0]
    if not positive:
        return sx, sy
    tmin = min(positive)
    return sx + dx * tmin, sy + dy * tmin


def _radial_vignette(w, h, strength=0.55, base_dim=0.9):
    """Darkening mask, ~1.0 at center fading toward `1-strength` at the
    corners, so full-screen lightning has something dark to pop against."""
    y, x = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    max_dist = math.hypot(cx, cy)
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / max_dist
    mask = (1.0 - strength * np.clip(dist, 0, 1) ** 2) * base_dim
    return mask.astype(np.float32)


def _draw_glass_shards(frame, w, h, t, rng, n=32):
    """Small glass-shard outlines drifting across the frame. Only the edge
    and a glint are drawn (no filled interior), so the frame shows through
    each shard like real glass instead of a solid opaque speck."""
    shard_rng = random.Random(4321)  # stable identities frame-to-frame
    shard_layer = np.zeros_like(frame)
    for i in range(n):
        seed_x = shard_rng.uniform(0, w)
        drift_x = shard_rng.uniform(-20, 20)
        speed = shard_rng.uniform(0.15, 0.45)   # screen-heights per second
        size = shard_rng.uniform(5, 13)
        angle0 = shard_rng.uniform(0, 2 * math.pi)
        phase = shard_rng.uniform(0, 1)

        life = (t * speed + phase) % 1.0
        px = (seed_x + drift_x * t) % w
        py = h - life * h * 1.2
        if py < -10:
            continue
        ang = angle0 + t * 3.0
        tri = np.array([
            [px, py - size],
            [px - size * 0.55, py + size * 0.55],
            [px + size * 0.55, py + size * 0.55],
        ], dtype=np.float32)
        rot = cv2.getRotationMatrix2D((px, py), math.degrees(ang), 1.0)
        tri = cv2.transform(np.array([tri]), rot)[0].astype(np.int32)
        cv2.polylines(shard_layer, [tri], isClosed=True, color=(230, 210, 190),
                      thickness=1, lineType=cv2.LINE_AA)
        cv2.line(shard_layer, tuple(tri[0]), tuple(tri[1]), (255, 250, 240), 1, lineType=cv2.LINE_AA)
    # Additive + low alpha: interior stays see-through, only edges/glints show.
    return cv2.addWeighted(frame, 1.0, shard_layer, 0.5, 0)


def _draw_cube_debris(layer, cx, cy, size, rng, rot):
    """A cluster of 2-4 angular brown rock chunks stuck together (like a
    chunk of rubble rather than a single clean shape), each with a warm
    lighter-brown rim so the cluster reads as debris, not a floating
    hexagon."""
    n_chunks = rng.randint(2, 4)
    # BGR browns, dark-to-mid so they read as rock rather than gold.
    brown_fills = [(18, 42, 68), (24, 54, 88), (14, 34, 56), (28, 58, 92)]
    rim_color = (35, 95, 150)  # lighter warm-brown rim

    for c in range(n_chunks):
        if c == 0:
            chunk_cx, chunk_cy = cx, cy
        else:
            chunk_ang = rng.uniform(0, 2 * math.pi)
            chunk_dist = size * rng.uniform(0.15, 0.55)
            chunk_cx = cx + math.cos(chunk_ang) * chunk_dist
            chunk_cy = cy + math.sin(chunk_ang) * chunk_dist

        chunk_size = size * rng.uniform(0.55, 0.95)
        n_verts = rng.randint(6, 9)
        pts = []
        for v in range(n_verts):
            ang = 2 * math.pi * v / n_verts + rot + c * 0.7
            rad = chunk_size * rng.uniform(0.7, 1.15)
            pts.append((int(chunk_cx + math.cos(ang) * rad),
                        int(chunk_cy + math.sin(ang) * rad * 0.85)))
        pts = np.array([pts], dtype=np.int32)
        fill = brown_fills[c % len(brown_fills)]
        cv2.fillPoly(layer, pts, fill, lineType=cv2.LINE_AA)
        cv2.polylines(layer, pts, True, rim_color, 1, lineType=cv2.LINE_AA)


def _draw_erupting_debris(overlay, w, h, t, n=26):
    """Rock chunks blown outward from a point at the bottom of the screen
    like a thrown bomb: launched in a wide fan (a loose V, not a strict
    symmetric one) that reaches up toward the top of the frame, arcing
    under gravity, then scattering and settling to lie on the bottom of
    the screen for the rest of the cycle before the next eruption."""
    rock_rng = random.Random(8181)
    g = 1400.0  # px/s^2
    origin_x = w * 0.5
    period = 3.0  # eruption + settle + reset

    # Vertical velocity is sized off screen height (not off a shared
    # launch "speed" budget) so every rock's apex actually reaches near
    # the top of the frame, no matter how wide its horizontal angle is.
    vy0_min = math.sqrt(2 * g * h * 0.95)
    vy0_max = math.sqrt(2 * g * h * 1.15)

    for i in range(n):
        # Wide fan of launch angles off vertical -> loose V shape.
        angle_deg = rock_rng.uniform(-58, 58)
        angle = math.radians(angle_deg)
        vy0 = rock_rng.uniform(vy0_min, vy0_max)
        # Horizontal spread scales with the vertical speed and angle so
        # wide-angle rocks still travel outward while reaching full height.
        vx = math.tan(angle) * vy0 * rock_rng.uniform(0.7, 1.0)
        size = rock_rng.uniform(16, 34)  # bigger chunks
        stagger = rock_rng.uniform(0, 0.12)  # near-simultaneous "bomb" burst
        rot_speed = rock_rng.uniform(-3, 3)
        launch_x = origin_x + rock_rng.uniform(-25, 25)
        # Where each rock finally settles, with some horizontal scatter.
        settle_scatter = rock_rng.uniform(-40, 40)

        t_flight = 2 * vy0 / g  # time for the ballistic arc back to ground
        cycle_t = (t + stagger) % period

        if cycle_t <= t_flight:
            local_t = cycle_t
            y = h - (vy0 * local_t - 0.5 * g * local_t ** 2)
            x = launch_x + vx * local_t
        else:
            # Settled: lies at the bottom of the screen until the next burst.
            x = launch_x + vx * t_flight + settle_scatter * min(
                1.0, (cycle_t - t_flight) / 0.3
            )
            y = h - rock_rng.uniform(0, 10)

        y = min(y, h - 4)
        _draw_cube_debris(overlay, x, y, size, random.Random(i * 99), t * rot_speed + i)
    return overlay


def _draw_dust_burst(overlay, w, h, t, n=150):
    """Heavy dust and grit blasting upward from the ground and drifting
    outward across the whole screen."""
    dust_rng = random.Random(2468)
    for i in range(n):
        launch_x = dust_rng.uniform(0, w)
        speed = dust_rng.uniform(70, 300)
        drift = dust_rng.uniform(-90, 90)
        size = dust_rng.uniform(2, 7)
        period = dust_rng.uniform(1.0, 2.4)
        phase = dust_rng.uniform(0, 1)

        life = ((t / period) + phase) % 1.0
        y = h - life * speed * period
        x = launch_x + drift * life
        alpha = (1.0 - life) * 0.85
        if alpha <= 0.02:
            continue
        r = max(1, int(size * (0.5 + 0.5 * (1 - life))))
        color = (int(65 * alpha), int(85 * alpha), int(105 * alpha))
        cv2.circle(overlay, (int(x), int(y)), r, color, -1, lineType=cv2.LINE_AA)
    return overlay


def _draw_ground_dust_cloud(overlay, w, h, t, n=22):
    """Soft billowing smoke/dust clouds hugging the bottom edge, like the
    aftermath of a blast."""
    cloud_rng = random.Random(3333)
    for i in range(n):
        cx = cloud_rng.uniform(0, w)
        base_y = h - cloud_rng.uniform(0, 45)
        size = cloud_rng.uniform(45, 95)
        puff = 0.75 + 0.25 * math.sin(t * 2.2 + i)
        color = (int(45 * puff * 0.45), int(60 * puff * 0.45), int(75 * puff * 0.45))
        cv2.circle(overlay, (int(cx), int(base_y)), int(size * puff), color, -1, lineType=cv2.LINE_AA)
    return overlay


def _draw_gold_sparks(overlay, w, h, t, n=70, color=(50, 170, 255), seed=4242):
    """Fine twinkling sparks scattered across the frame (gold by
    default; `color`/`seed` let other seals reuse this for their own
    palette, e.g. SNAKE's green embers)."""
    spark_rng = random.Random(seed)
    for i in range(n):
        sx = spark_rng.uniform(0, w)
        sy = spark_rng.uniform(0, h)
        speed = spark_rng.uniform(0.6, 2.2)
        twinkle = 0.5 + 0.5 * math.sin(t * speed * 5 + i * 3.1)
        if twinkle < 0.45:
            continue
        size = spark_rng.uniform(1, 2.5)
        alpha = twinkle
        spark_color = tuple(int(c * alpha) for c in color)
        cv2.circle(overlay, (int(sx), int(sy)), max(1, int(size)), spark_color, -1, lineType=cv2.LINE_AA)
    return overlay


def _draw_bolt_fading(overlay, path, base_color, pulse, thickness=2):
    """Draw a bolt/crack that's brightest and thickest near its start and
    tapers away toward its end, instead of a uniform line -- reads as a
    crack radiating from a source rather than a drawn stroke."""
    n = len(path)
    for i in range(n - 1):
        frac = i / max(1, n - 1)
        fade = (1.0 - frac * 0.8) * pulse
        color = tuple(max(0, int(c * fade)) for c in base_color)
        th = max(1, int(thickness * (1.0 - frac * 0.6)))
        p1 = (int(path[i][0]), int(path[i][1]))
        p2 = (int(path[i + 1][0]), int(path[i + 1][1]))
        cv2.line(overlay, p1, p2, color, th, lineType=cv2.LINE_AA)


def _draw_energy_cracks(overlay, w, h, center, t, base_color=(35, 160, 255), seed=555):
    """Electric fissures fracturing outward from around the fist, each
    starting from a slightly different point and heading a different
    direction/length so they read as an irregular fracture network
    rather than a symmetric starburst. Brightness/width tapers off
    along each crack, and secondary branches split off partway. The
    pattern itself is fixed (stable seed) so it reads as the environment
    actually cracking -- only the glow pulses. `base_color` and `seed`
    are parameterized so other seals (e.g. SNAKE's green veins) can
    reuse this without matching BOAR's gold pattern exactly."""
    crack_rng = random.Random(seed)
    cx, cy = center
    pulse = 0.7 + 0.3 * math.sin(t * 6)
    max_len = math.hypot(w, h) * 0.8

    for _ in range(15):
        start_ang = crack_rng.uniform(0, 2 * math.pi)
        start_r = crack_rng.uniform(18, 55)
        sx = cx + math.cos(start_ang) * start_r
        sy = cy + math.sin(start_ang) * start_r

        travel_ang = start_ang + crack_rng.uniform(-0.7, 0.7)
        # Reach all the way to the screen edge along this direction.
        ex, ey = _ray_to_edge(sx, sy, travel_ang, w, h)
        length = math.hypot(ex - sx, ey - sy)

        path = _lightning_path((sx, sy), (ex, ey), crack_rng, displace=length * 0.14, depth=7)
        _draw_bolt_fading(overlay, path, base_color, pulse, thickness=2)

        for _b in range(crack_rng.randint(1, 2)):
            if len(path) < 5:
                continue
            idx = crack_rng.randint(len(path) // 4, 3 * len(path) // 4)
            branch_ang = travel_ang + crack_rng.uniform(-1.1, 1.1)
            # Branches also run out to the edge, so nothing dead-ends mid-frame.
            bex, bey = _ray_to_edge(path[idx][0], path[idx][1], branch_ang, w, h)
            blen = math.hypot(bex - path[idx][0], bey - path[idx][1])
            bpath = _lightning_path(path[idx], (bex, bey), crack_rng, displace=blen * 0.16, depth=5)
            _draw_bolt_fading(overlay, bpath, base_color, pulse, thickness=1)
    return overlay


def _apply_screen_shake(frame, t, period, rng):
    """Camera shake pulsing on a steady beat, strongest right at each
    pulse and decaying through the rest of the cycle."""
    phase = (t % period) / period
    decay = max(0.0, 1.0 - phase / 0.35)
    amp = 9 * decay
    if amp < 0.5:
        return frame
    h, w = frame.shape[:2]
    dx, dy = rng.uniform(-amp, amp), rng.uniform(-amp, amp)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def fx_boar_shockwave(frame, center, t, rng):
    """Golden cursed-energy blast: electric gold fissures crack outward
    across the whole scene, rock chunks erupt dramatically from the
    bottom of the screen like a bomb blast, heavy dust flies everywhere,
    and the screen shakes on a steady pulsing beat."""
    h, w = frame.shape[:2]
    period = 1.0

    # Darken the surroundings and push them warm/gold so the energy pops.
    frame_f = frame.astype(np.float32) / 255.0
    frame_f = np.power(frame_f, 1.3)
    frame = (frame_f * 255.0).astype(np.uint8)
    vignette = _radial_vignette(w, h, strength=0.55, base_dim=0.8)
    frame = (frame.astype(np.float32) * vignette[..., None]).astype(np.uint8)
    tint = np.full_like(frame, (15, 30, 50))  # warm dark amber tint
    frame = cv2.addWeighted(frame, 0.85, tint, 0.15, 0)

    overlay = np.zeros_like(frame)
    overlay = _draw_energy_cracks(overlay, w, h, center, t)
    overlay = _draw_ground_dust_cloud(overlay, w, h, t)
    overlay = _draw_erupting_debris(overlay, w, h, t)
    overlay = _draw_dust_burst(overlay, w, h, t)
    overlay = _draw_gold_sparks(overlay, w, h, t)

    glow = cv2.GaussianBlur(overlay, (0, 0), 5)
    overlay = cv2.add(overlay, (glow.astype(np.float32) * 0.4).astype(np.uint8))

    frame = add_glow(frame, overlay)
    frame = _apply_screen_shake(frame, t, period, rng)
    return frame


def fx_ram_lightning(frame, center, t, rng):
    """Full-screen anime-storm lightning: fractal trunks running from a
    screen edge to the seal, each with 1-2 branches that split off partway
    and continue on to *another* screen edge (so nothing dead-ends
    mid-frame), a dark cold-blue vignette, bloom/glow, transparent glass
    shards drifting through, and an occasional strike-flash."""
    h, w = frame.shape[:2]
    overlay = np.zeros_like(frame)

    # Darken the base frame (more at the corners) and push shadows toward
    # a dark blue/purple storm-sky tone. A plain multiply isn't enough
    # against a bright indoor frame, so a gamma curve crunches the
    # midtones/highlights down first, then the vignette + tint go on top.
    frame_f = frame.astype(np.float32) / 255.0
    frame_f = np.power(frame_f, 1.6)  # gamma > 1 darkens without crushing to black
    frame = (frame_f * 255.0).astype(np.uint8)

    vignette = _radial_vignette(w, h, strength=0.68, base_dim=0.7)
    frame = (frame.astype(np.float32) * vignette[..., None]).astype(np.uint8)
    tint = np.full_like(frame, (60, 12, 40))  # BGR: dark blue-purple shadow tint
    frame = cv2.addWeighted(frame, 0.8, tint, 0.2, 0)

    # All-blue palette: white-hot core through to deep electric blue —
    # no violet/magenta.
    blue_palette = [
        (255, 250, 235),  # near-white blue-hot core
        (255, 225, 160),  # bright sky blue
        (255, 195, 90),   # deeper electric blue
    ]

    # --- fractal trunks, re-rolled a few times a second so they read as
    # discrete "strikes" instead of one static filament. Fewer, thinner
    # lines than before so bloom doesn't stack them into a solid white
    # blob and wash out the blue. ---
    strike_id = int(t * 6)
    bolt_rng = random.Random(strike_id * 1000 + 7)

    n_trunks = 3
    for _ in range(n_trunks):
        anchor = _edge_point(w, h, bolt_rng)
        path = _lightning_path(anchor, center, bolt_rng, displace=w * 0.15, depth=6)
        _draw_bolt(overlay, path, bolt_rng.choice(blue_palette), thickness=3)

        # One branch splits off partway down the trunk and keeps going all
        # the way to another screen edge — never a short dangling stub.
        idx = bolt_rng.randint(max(1, len(path) // 4), max(2, 3 * len(path) // 4))
        branch_start = path[idx]
        branch_end = _edge_point(w, h, bolt_rng)
        branch_path = _lightning_path(branch_start, branch_end, bolt_rng,
                                       displace=w * 0.09, depth=5)
        _draw_bolt(overlay, branch_path, bolt_rng.choice(blue_palette), thickness=2)

    # --- bloom: blur a copy of the lightning and add a *scaled-down* copy
    # back for glow, instead of full-strength, so overlapping bolts don't
    # clip straight to solid white and lose their color. ---
    glow_layer = cv2.GaussianBlur(overlay, (0, 0), 8)
    overlay = cv2.add(overlay, (glow_layer.astype(np.float32) * 0.5).astype(np.uint8))

    frame = add_glow(frame, overlay)

    # --- drifting transparent glass-shard particles across the whole frame ---
    frame = _draw_glass_shards(frame, w, h, t, rng)

    # --- brief white-blue flash right as a new strike lands ---
    flash_phase = (t * 6) % 1.0
    if flash_phase < 0.05:
        flash_alpha = (0.05 - flash_phase) / 0.05 * 0.22
        flash_color = np.full_like(frame, (int(255 * flash_alpha), int(245 * flash_alpha), int(225 * flash_alpha)))
        frame = cv2.add(frame, flash_color)

    return frame


def _draw_starfield(w, h, t, n=150):
    """Scattered twinkling stars across the whole frame -- stable seeded
    positions so they read as a fixed night sky, only brightness pulses.
    Brighter stars occasionally get a small 4-point sparkle cross."""
    star_rng = random.Random(9001)
    layer = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(n):
        sx = star_rng.uniform(0, w)
        sy = star_rng.uniform(0, h)
        base_size = star_rng.uniform(0.6, 2.3)
        speed = star_rng.uniform(0.6, 2.5)
        phase = star_rng.uniform(0, 2 * math.pi)
        twinkle = 0.5 + 0.5 * math.sin(t * speed + phase)
        if twinkle < 0.15:
            continue
        size = max(1, int(base_size * (0.6 + 0.4 * twinkle)))
        color = (int(160 + 60 * twinkle), int(60 + 40 * twinkle), int(200 + 55 * twinkle))  # dark purple
        cv2.circle(layer, (int(sx), int(sy)), size, color, -1, lineType=cv2.LINE_AA)
        if base_size > 1.7 and twinkle > 0.7:
            cv2.line(layer, (int(sx - size * 3), int(sy)), (int(sx + size * 3), int(sy)),
                      color, 1, lineType=cv2.LINE_AA)
            cv2.line(layer, (int(sx), int(sy - size * 3)), (int(sx), int(sy + size * 3)),
                      color, 1, lineType=cv2.LINE_AA)
    return layer


# Simplified real constellation shapes, as normalized (0..1) points plus
# the edges (star-to-star line segments) that actually trace their
# familiar outline -- used instead of connecting random points, so the
# result reads as a recognizable constellation rather than a random
# zigzag.
_CONSTELLATION_TEMPLATES = [
    {  # Big Dipper / Plough (Ursa Major)
        "points": [(0.05, 0.65), (0.22, 0.55), (0.40, 0.50), (0.55, 0.35),
                   (0.72, 0.30), (0.68, 0.10), (0.48, 0.15)],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 3)],
    },
    {  # Cassiopeia (W shape)
        "points": [(0.0, 0.55), (0.22, 0.05), (0.48, 0.45), (0.72, 0.0), (1.0, 0.5)],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4)],
    },
    {  # Orion (belt + shoulders + feet hourglass)
        "points": [(0.15, 0.0), (0.85, 0.05), (0.30, 0.45), (0.5, 0.5),
                   (0.7, 0.42), (0.2, 1.0), (0.78, 0.95)],
        "edges": [(0, 2), (1, 4), (2, 3), (3, 4), (2, 5), (4, 6)],
    },
    {  # Southern Cross
        "points": [(0.5, 0.0), (0.5, 1.0), (0.05, 0.45), (0.95, 0.55)],
        "edges": [(0, 1), (2, 3)],
    },
    {  # Ursa Minor / Little Dipper
        "points": [(0.5, 0.05), (0.35, 0.15), (0.25, 0.35), (0.35, 0.55),
                   (0.55, 0.6), (0.65, 0.4), (0.55, 0.2)],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1)],
    },
    {  # Leo (sickle head + triangle body)
        "points": [(0.1, 0.5), (0.25, 0.3), (0.45, 0.25), (0.55, 0.35), (0.5, 0.55),
                   (0.75, 0.6), (0.9, 0.5), (0.7, 0.75)],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (4, 5), (5, 6), (6, 7), (7, 4)],
    },
    {  # Scorpius (curved hook tail)
        "points": [(0.1, 0.1), (0.2, 0.25), (0.35, 0.3), (0.5, 0.4),
                   (0.6, 0.55), (0.55, 0.7), (0.4, 0.8), (0.3, 0.7)],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)],
    },
    {  # Cygnus / Northern Cross
        "points": [(0.5, 0.0), (0.5, 1.0), (0.05, 0.4), (0.95, 0.45), (0.5, 0.45)],
        "edges": [(0, 4), (4, 1), (2, 4), (4, 3)],
    },
    {  # Pegasus (Great Square + tail)
        "points": [(0.2, 0.15), (0.85, 0.1), (0.85, 0.7), (0.15, 0.75), (0.0, 0.9)],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4)],
    },
    {  # Gemini (the twins -- two roughly parallel star chains joined at the top)
        "points": [(0.15, 0.05), (0.20, 0.35), (0.10, 0.65), (0.05, 0.95),
                   (0.55, 0.0), (0.65, 0.30), (0.75, 0.60), (0.85, 0.9)],
        "edges": [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7), (0, 4)],
    },
    {  # Taurus (V-shaped face/horns of the bull)
        "points": [(0.5, 0.55), (0.25, 0.35), (0.1, 0.05), (0.75, 0.35),
                   (0.9, 0.0), (0.4, 0.75), (0.6, 0.8)],
        "edges": [(2, 1), (1, 0), (0, 3), (3, 4), (0, 5), (0, 6)],
    },
    {  # Aquila (the eagle -- central spine with outstretched wings)
        "points": [(0.5, 0.05), (0.5, 0.45), (0.15, 0.6), (0.85, 0.65), (0.5, 0.95)],
        "edges": [(0, 1), (1, 2), (1, 3), (1, 4)],
    },
    {  # Draco (long winding dragon body)
        "points": [(0.02, 0.25), (0.18, 0.4), (0.32, 0.28), (0.48, 0.45),
                   (0.62, 0.32), (0.78, 0.5), (0.9, 0.38), (0.72, 0.65), (0.55, 0.58)],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (5, 7), (7, 8)],
    },
    {  # Canis Major (the great dog, with Sirius as the nose)
        "points": [(0.5, 0.05), (0.28, 0.4), (0.72, 0.4), (0.35, 0.75), (0.65, 0.75), (0.5, 0.95)],
        "edges": [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5)],
    },
    {  # Auriga (the charioteer -- a pentagon of stars)
        "points": [(0.5, 0.0), (0.9, 0.35), (0.72, 0.85), (0.28, 0.85), (0.1, 0.35)],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)],
    },
]


def _jittered_grid_points(w, h, rng, cols=3, rows=3, jitter_frac=0.28):
    """One point per grid cell, each placed at a modest random jitter
    from its cell center. Guarantees every region of the screen (left,
    right, top, bottom, middle) gets a point -- true random dart-throwing
    can accidentally leave a region empty -- while the jitter keeps the
    result from reading as a neat aligned grid. jitter_frac is kept
    small enough that a point can never jitter past its own cell
    boundary, so neighboring cells' constellations can't drift into
    each other and cluster."""
    cell_w, cell_h = w / cols, h / rows
    cells = [(c, r) for r in range(rows) for c in range(cols)]
    rng.shuffle(cells)
    points = []
    for (c, r) in cells:
        cx = (c + 0.5) * cell_w + rng.uniform(-jitter_frac, jitter_frac) * cell_w
        cy = (r + 0.5) * cell_h + rng.uniform(-jitter_frac, jitter_frac) * cell_h
        points.append((cx, cy))
    span = 0.8 * min(cell_w, cell_h)
    return points, span


def _draw_constellations(w, h, t):
    """Fifteen different, recognizable constellation shapes (Big Dipper,
    Cassiopeia, Orion, Southern Cross, Ursa Minor, Leo, Scorpius, Cygnus,
    Pegasus, Gemini, Taurus, Aquila, Draco, Canis Major, Auriga -- each
    real, each unique, no repeats), placed one per cell of a 5x3 grid
    (matching the constellation count exactly, so every cell is filled
    and none are empty) with only a modest jitter and a conservative
    on-screen size, so every region of the screen ends up covered while
    neighboring constellations stay clearly separated instead of
    crowding or overlapping into a single cluster. Each cluster gently
    pulses brighter/dimmer."""
    layer = np.zeros((h, w, 3), dtype=np.uint8)
    group_rng = random.Random(4567)
    base_color = (220, 100, 200)  # pale dark-purple (BGR)

    templates = list(_CONSTELLATION_TEMPLATES)
    group_rng.shuffle(templates)
    n = len(templates)
    cols, rows = (5, 3) if w >= h else (3, 5)
    centers, span = _jittered_grid_points(w, h, group_rng, cols=cols, rows=rows,
                                           jitter_frac=0.22)
    span *= 0.7  # keep each shape well inside its cell -- no cross-cell overlap

    for gi, ((cx, cy), template) in enumerate(zip(centers, templates)):
        angle = group_rng.uniform(-0.35, 0.35)
        flip = -1.0 if group_rng.random() < 0.5 else 1.0
        cos_a, sin_a = math.cos(angle), math.sin(angle)

        pts = []
        for (nx, ny) in template["points"]:
            # Center template on its own bounding box, mirror, rotate, scale.
            lx, ly = (nx - 0.5) * flip, (ny - 0.5)
            rx = lx * cos_a - ly * sin_a
            ry = lx * sin_a + ly * cos_a
            px = cx + rx * span
            py = cy + ry * span
            pts.append((px, py))

        pulse = 0.55 + 0.45 * math.sin(t * 1.6 + gi * 2.1)
        col_ = tuple(max(0, int(c * pulse)) for c in base_color)
        for (a, b) in template["edges"]:
            p1 = (int(pts[a][0]), int(pts[a][1]))
            p2 = (int(pts[b][0]), int(pts[b][1]))
            cv2.line(layer, p1, p2, col_, 1, lineType=cv2.LINE_AA)
        for (px, py) in pts:
            cv2.circle(layer, (int(px), int(py)), 2, base_color, -1, lineType=cv2.LINE_AA)
    return layer


def _draw_energy_wisps(w, h, t, n=6):
    """Soft flowing streaks of light drifting across the frame like faint
    nebula/energy trails, blurred for a misty glow."""
    layer = np.zeros((h, w, 3), dtype=np.uint8)
    wisp_rng = random.Random(3210)
    for i in range(n):
        y0 = wisp_rng.uniform(0, h)
        amp = wisp_rng.uniform(30, 90)
        speed = wisp_rng.uniform(0.3, 0.8)
        phase = wisp_rng.uniform(0, 2 * math.pi)
        thickness = wisp_rng.randint(1, 2)
        pts = []
        for xx in range(0, w, 14):
            yy = y0 + math.sin(xx * 0.01 + t * speed + phase) * amp
            pts.append((xx, int(yy)))
        pts = np.array([pts], dtype=np.int32)
        cv2.polylines(layer, pts, False, (210, 60, 180), thickness, lineType=cv2.LINE_AA)
    return cv2.GaussianBlur(layer, (0, 0), 6)


def _rotate_pts(pts, cx, cy, angle):
    """Rotate a list of (x, y) points around (cx, cy) by `angle` radians."""
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rotated = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        rx = dx * cos_a - dy * sin_a
        ry = dx * sin_a + dy * cos_a
        rotated.append((int(cx + rx), int(cy + ry)))
    return rotated


def _draw_portal_triangle(overlay, c1, c2, t):
    """Six-pointed star hovering between the two palms: an upward and a
    downward triangle, outline only (transparent interior, no fill, no
    center dot), each spinning a full circle in opposite directions."""
    mx, my = (c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2
    dist = math.hypot(c2[0] - c1[0], c2[1] - c1[1])
    size = max(110, dist * 1.2)  # bigger

    # Base triangles, one pointing down, one pointing up, sharing a center.
    tri_down = [
        (mx - size * 0.5, my - size * 0.35),
        (mx + size * 0.5, my - size * 0.35),
        (mx, my + size * 0.7),
    ]
    tri_up = [
        (mx - size * 0.5, my + size * 0.35),
        (mx + size * 0.5, my + size * 0.35),
        (mx, my - size * 0.7),
    ]

    # Full continuous rotation, opposite directions.
    spin_speed = 1.1  # rad/s
    angle1 = t * spin_speed
    angle2 = -t * spin_speed
    tri_down_rot = _rotate_pts(tri_down, mx, my, angle1)
    tri_up_rot = _rotate_pts(tri_up, mx, my, angle2)

    rim_color = (230, 70, 210)  # bright dark-purple/magenta glow (BGR)

    for tri in (tri_down_rot, tri_up_rot):
        arr = np.array([tri], dtype=np.int32)
        cv2.polylines(overlay, arr, True, rim_color, 2, lineType=cv2.LINE_AA)

    return overlay


def fx_tiger_sphere(frame, c1, c2, t):
    """Cosmic-portal effect: the scene turns into a dark-purple night sky
    scattered with twinkling stars and faint constellations, soft light
    wisps drifting through, and a spinning six-pointed star outline
    hovering in the gap between the two palms."""
    h, w = frame.shape[:2]

    frame_f = frame.astype(np.float32) / 255.0
    frame_f = np.power(frame_f, 1.35)
    frame = (frame_f * 255.0).astype(np.uint8)
    vignette = _radial_vignette(w, h, strength=0.5, base_dim=0.75)
    frame = (frame.astype(np.float32) * vignette[..., None]).astype(np.uint8)
    tint = np.full_like(frame, (55, 8, 45))  # BGR: deep night-sky dark-purple tint
    frame = cv2.addWeighted(frame, 0.8, tint, 0.2, 0)

    overlay = np.zeros_like(frame)
    overlay = cv2.add(overlay, _draw_starfield(w, h, t))
    overlay = cv2.add(overlay, _draw_constellations(w, h, t))
    overlay = cv2.add(overlay, _draw_energy_wisps(w, h, t))
    overlay = _draw_portal_triangle(overlay, c1, c2, t)

    glow = cv2.GaussianBlur(overlay, (0, 0), 8)
    overlay = cv2.add(overlay, (glow.astype(np.float32) * 0.35).astype(np.uint8))

    return add_glow(frame, overlay)


def _draw_electric_snake(overlay, cx, cy, scale, t, rng, color):
    """A single glowing wireframe snake: body spirals outward from
    (cx, cy) like a neon circuit trace, tapering from a thin tail to a
    thick rearing head with an open jaw, two fangs, and a bright eye.
    Small per-point jitter driven by `t` makes it flicker like it's
    made of live current rather than sitting static on screen."""
    n = 46
    coils = rng.uniform(1.6, 2.4)
    start_ang = rng.uniform(0, 2 * math.pi)
    wobble_phase = rng.uniform(0, 10)
    base_r = 90 * scale

    pts = []
    for i in range(n):
        frac = i / (n - 1)
        ang = start_ang + frac * coils * 2 * math.pi
        r = base_r * (0.12 + 0.9 * frac)
        jitter = math.sin(t * 5 + i * 0.7 + wobble_phase) * 3 * scale
        x = cx + math.cos(ang) * r + jitter
        y = cy + math.sin(ang) * r * 0.82 + jitter * 0.6
        pts.append((x, y))

    for i in range(len(pts) - 1):
        frac = i / (len(pts) - 1)
        pulse = 0.6 + 0.4 * math.sin(t * 6 + i * 0.3)
        th = max(1, int((1 + frac * 5) * scale * pulse))
        c = tuple(max(0, int(cc * pulse)) for cc in color)
        p1 = (int(pts[i][0]), int(pts[i][1]))
        p2 = (int(pts[i + 1][0]), int(pts[i + 1][1]))
        cv2.line(overlay, p1, p2, c, th, lineType=cv2.LINE_AA)

    # Head at the outer (thick) end of the spiral.
    hx, hy = pts[-1]
    prev = pts[-2]
    head_ang = math.atan2(hy - prev[1], hx - prev[0])
    head_len = 34 * scale
    jaw_spread = 0.55

    upper = (hx + math.cos(head_ang - jaw_spread) * head_len,
             hy + math.sin(head_ang - jaw_spread) * head_len)
    lower = (hx + math.cos(head_ang + jaw_spread) * head_len,
             hy + math.sin(head_ang + jaw_spread) * head_len)
    jaw_th = max(2, int(4 * scale))
    cv2.line(overlay, (int(hx), int(hy)), (int(upper[0]), int(upper[1])), color, jaw_th, cv2.LINE_AA)
    cv2.line(overlay, (int(hx), int(hy)), (int(lower[0]), int(lower[1])), color, jaw_th, cv2.LINE_AA)

    fang_len = 12 * scale
    for base, dir_ang in ((upper, head_ang - jaw_spread), (lower, head_ang + jaw_spread)):
        fx_ = base[0] + math.cos(dir_ang + 1.4) * fang_len
        fy_ = base[1] + math.sin(dir_ang + 1.4) * fang_len
        cv2.line(overlay, (int(base[0]), int(base[1])), (int(fx_), int(fy_)), color, 1, cv2.LINE_AA)

    eye_pulse = 0.6 + 0.4 * math.sin(t * 8)
    eye_x = hx + math.cos(head_ang) * (8 * scale)
    eye_y = hy + math.sin(head_ang) * (8 * scale)
    eye_color = tuple(min(255, int(c * 1.3 * eye_pulse)) for c in color)
    cv2.circle(overlay, (int(eye_x), int(eye_y)), max(2, int(3 * scale)), eye_color, -1, cv2.LINE_AA)


def fx_snake_aura(frame, c1, c2, t):
    """Full-screen cursed-energy effect: the whole scene darkens into a
    green-black haze laced with electric veins radiating from between
    the palms, coiled wireframe snakes with open jaws lurking in the
    corners and background, drifting green embers, and a pulsing
    energy orb held between the hands."""
    h, w = frame.shape[:2]
    mx, my = (c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2
    green = (40, 230, 70)  # BGR bright cursed-green

    # Darken the scene and push it toward a sickly green-black.
    frame_f = frame.astype(np.float32) / 255.0
    frame_f = np.power(frame_f, 1.4)
    frame = (frame_f * 255.0).astype(np.uint8)
    vignette = _radial_vignette(w, h, strength=0.6, base_dim=0.72)
    frame = (frame.astype(np.float32) * vignette[..., None]).astype(np.uint8)
    tint = np.full_like(frame, (20, 55, 20))  # BGR: dark green tint
    frame = cv2.addWeighted(frame, 0.78, tint, 0.22, 0)

    overlay = np.zeros_like(frame)

    # Electric veins fracturing outward across the whole frame from the
    # point between the palms.
    overlay = _draw_energy_cracks(overlay, w, h, (mx, my), t,
                                   base_color=(50, 220, 60), seed=777)

    # Coiled electric snakes tucked into the corners/edges, plus one big
    # one looping through the background behind the caster, so the
    # motif reads everywhere on screen rather than just at the hands.
    snake_spots = [
        (w * 0.10, h * 0.16, 0.85, 11),
        (w * 0.90, h * 0.20, 0.80, 22),
        (w * 0.08, h * 0.85, 0.90, 33),
        (w * 0.92, h * 0.88, 0.85, 44),
        (w * 0.50, h * 0.52, 1.35, 55),
    ]
    for sx, sy, scale, seed in snake_spots:
        _draw_electric_snake(overlay, sx, sy, scale, t, random.Random(seed), green)

    overlay = _draw_gold_sparks(overlay, w, h, t, n=90, color=(40, 220, 70), seed=888)

    glow = cv2.GaussianBlur(overlay, (0, 0), 8)
    overlay = cv2.add(overlay, (glow.astype(np.float32) * 0.4).astype(np.uint8))

    frame = add_glow(frame, overlay)

    # Pulsing energy orb held between the palms, drawn last so it stays
    # crisp against the softened background glow.
    orb_layer = np.zeros_like(frame)
    pulse = 0.5 + 0.5 * math.sin(t * 4)
    r = int(50 + pulse * 20)
    for k in range(3):
        cv2.circle(orb_layer, (mx, my), r - k * 12, green, 3, lineType=cv2.LINE_AA)
    orb_layer = cv2.GaussianBlur(orb_layer, (0, 0), 6)
    frame = add_glow(frame, orb_layer)

    return frame


def _draw_fullscreen_inferno(w, h, t, n=55):
    """Layer of big, soft, rising fire blobs covering the whole width of
    the frame, orange core -> deep red edges. Stable identities (seeded
    rng) so each flame column flickers in place instead of teleporting."""
    fire_rng = random.Random(999)
    layer = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(n):
        x0 = fire_rng.uniform(-0.05 * w, 1.05 * w)
        speed = fire_rng.uniform(0.5, 1.3)      # screen-heights per second
        phase = fire_rng.uniform(0, 1)
        sway_amp = fire_rng.uniform(8, 45)
        sway_speed = fire_rng.uniform(1.5, 3.5)
        max_size = fire_rng.uniform(35, 90)

        life = (t * speed + phase) % 1.0        # 0 at base, 1 at full rise
        py = h - life * h * 1.25 + 60
        px = x0 + math.sin(t * sway_speed + i * 1.7) * sway_amp * life

        cool = life  # 0 = hot base, 1 = cooled tip
        size = max_size * (1.0 - 0.6 * cool)
        # BGR: stays orange/red throughout, green channel fades as it cools
        color = (0, int(70 + 140 * (1 - cool)), int(200 + 55 * (1 - cool)))
        cv2.circle(layer, (int(px), int(py)), max(2, int(size)), color, -1,
                   lineType=cv2.LINE_AA)

    layer = cv2.GaussianBlur(layer, (0, 0), 13)
    return layer


def _draw_meteors(w, h, t, rng, n=16):
    """Burning meteor-storm: black uneven-rock chunks streaking from the
    top-right toward the bottom-left, each trailing a fire tail built from
    clustered dots that's wide right behind the rock and narrows to a
    point at the tail's end. Meteors fall in staggered clumps of 2-3 (not
    all at once), like a real storm rather than a synced barrage."""
    meteor_rng = random.Random(4242)

    # Fixed fall direction: top-right -> bottom-left.
    dirx, diry = -0.75, 0.66
    dnorm = math.hypot(dirx, diry)
    dirx, diry = dirx / dnorm, diry / dnorm

    # Group meteors into staggered waves of 2-3 so they arrive in clumps
    # spread across the cycle instead of all falling together.
    wave_sizes = []
    remaining = n
    while remaining > 0:
        size = min(meteor_rng.choice([2, 2, 3]), remaining)
        wave_sizes.append(size)
        remaining -= size
    num_waves = len(wave_sizes)
    wave_period = 1.0 / num_waves

    layer = np.zeros((h, w, 3), dtype=np.uint8)

    for wi, size in enumerate(wave_sizes):
        wave_phase = wi * wave_period
        for _ in range(size):
            jitter = meteor_rng.uniform(-0.015, 0.015)
            phase = (wave_phase + jitter) % 1.0
            speed = meteor_rng.uniform(0.85, 1.05)
            start_x = meteor_rng.uniform(0.55 * w, 1.3 * w)
            start_y = meteor_rng.uniform(-0.35 * h, 0.25 * h)
            travel = meteor_rng.uniform(1.15 * h, 1.6 * h)
            rock_r = meteor_rng.uniform(6, 12)
            tail_len = meteor_rng.uniform(90, 170)
            n_verts = meteor_rng.randint(6, 9)
            seed = meteor_rng.randint(0, 1_000_000)

            life = (t * speed + phase) % 1.0
            hx = start_x + dirx * travel * life
            hy = start_y + diry * travel * life

            # --- fire tail: dot clusters, wide near the rock, narrowing
            # to nothing at the far end, trailing back opposite the
            # direction of travel (i.e. toward upper-right). ---
            tail_rng = random.Random(seed)
            n_segs = 16
            for s in range(n_segs):
                frac = s / n_segs  # 0 = right behind rock, 1 = tail tip
                seg_dist = frac * tail_len
                base_tx = hx - dirx * seg_dist
                base_ty = hy - diry * seg_dist
                seg_width = rock_r * (1.0 - frac) * 1.5 + 1.0
                cool = frac
                color = (0, int(60 + 150 * (1 - cool)), int(150 + 105 * (1 - cool)))
                for _c in range(3):
                    jx = tail_rng.uniform(-seg_width, seg_width)
                    jy = tail_rng.uniform(-seg_width, seg_width)
                    dot_r = max(1, int(seg_width * tail_rng.uniform(0.3, 0.6)))
                    cv2.circle(layer, (int(base_tx + jx), int(base_ty + jy)),
                               dot_r, color, -1, lineType=cv2.LINE_AA)

            # --- rock: irregular dark polygon ("uneven sphere") with a
            # thin warm rim so it reads as a burning chunk, not a hole. ---
            poly_rng = random.Random(seed + 1)
            pts = []
            for v in range(n_verts):
                ang = 2 * math.pi * v / n_verts
                rad = rock_r * poly_rng.uniform(0.7, 1.15)
                pts.append((int(hx + math.cos(ang) * rad), int(hy + math.sin(ang) * rad)))
            pts = np.array([pts], dtype=np.int32)
            cv2.fillPoly(layer, pts, (12, 14, 16), lineType=cv2.LINE_AA)
            cv2.polylines(layer, pts, True, (0, 70, 170), 2, lineType=cv2.LINE_AA)

    return layer


def _draw_palm_glow(overlay, center, t):
    """Makes the seal-caster's palm itself look like it's igniting: embers
    lifting off the hand, no solid glowing orb over the palm."""
    x, y = center
    n_embers = 24
    for i in range(n_embers):
        life = (t * 2.2 + i / n_embers) % 1.0
        px = x + math.sin(t * 3 + i * 1.3) * 22 * (1 - life)
        py = y - life * 120
        size = max(1, int(9 * (1 - life)))
        color = (0, int(150 + 90 * (1 - life)), 255)
        cv2.circle(overlay, (int(px), int(py)), size, color, -1, lineType=cv2.LINE_AA)
    return overlay


def fx_bird_flame(frame, center, t, rng):
    """Full-screen inferno: the whole frame becomes a wall of rising fire
    with a white-hot base, warm dark-red vignette/tint, burning meteors
    raining down everywhere, plus a concentrated flame column still
    rising from the seal-caster's palm."""
    h, w = frame.shape[:2]

    # Darken + push the base frame toward a warm ember tone so the fire
    # colors pop instead of washing out against a bright room.
    frame_f = frame.astype(np.float32) / 255.0
    frame_f = np.power(frame_f, 1.5)
    frame = (frame_f * 255.0).astype(np.uint8)
    vignette = _radial_vignette(w, h, strength=0.6, base_dim=0.75)
    frame = (frame.astype(np.float32) * vignette[..., None]).astype(np.uint8)
    tint = np.full_like(frame, (10, 30, 60))  # BGR: warm dark ember tint
    frame = cv2.addWeighted(frame, 0.82, tint, 0.18, 0)

    overlay = np.zeros_like(frame)
    overlay = cv2.add(overlay, _draw_fullscreen_inferno(w, h, t))
    overlay = cv2.add(overlay, _draw_meteors(w, h, t, rng))

    # The palm itself glows/ignites, on top of the background inferno, so
    # the seal-caster's hand reads as the source.
    overlay = _draw_palm_glow(overlay, center, t)

    # Bloom
    glow_layer = cv2.GaussianBlur(overlay, (0, 0), 10)
    overlay = cv2.add(overlay, (glow_layer.astype(np.float32) * 0.45).astype(np.uint8))

    frame = add_glow(frame, overlay)

    # Occasional bright flash, as if a meteor just impacted somewhere off-screen.
    flash_phase = (t * 1.3) % 1.0
    if flash_phase < 0.04:
        flash_alpha = (0.04 - flash_phase) / 0.04 * 0.18
        flash_color = np.full_like(frame, (int(40 * flash_alpha), int(120 * flash_alpha), int(255 * flash_alpha)))
        frame = cv2.add(frame, flash_color)

    return frame


# Maps seal name -> renderer. main.py uses this to dispatch without a
# long if/elif chain, and it's the single place to register new seals.
RENDERERS = {
    "BOAR": lambda frame, info, t, rng: fx_boar_shockwave(frame, info["center"], t, rng),
    "RAM": lambda frame, info, t, rng: fx_ram_lightning(frame, info["center"], t, rng),
    "TIGER": lambda frame, info, t, rng: fx_tiger_sphere(frame, info["c1"], info["c2"], t),
    "SNAKE": lambda frame, info, t, rng: fx_snake_aura(frame, info["c1"], info["c2"], t),
    "BIRD": lambda frame, info, t, rng: fx_bird_flame(frame, info["center"], t, rng),
}


class EffectState:
    """Tracks which seal effect is active across frames and fades it in/out
    smoothly, instead of snapping on the instant a seal is (mis)detected or
    lost. main.py calls `update(...)` once per frame with the latest seal
    detection, then `render(frame)` to get the composited frame back.

    Fading matters a lot for RAM in particular: it's now a full-screen
    effect, and cutting straight from "no lightning" to "lightning across
    the whole frame" on a single flickery detection looks like a glitch
    rather than a strike.
    """

    def __init__(self, fade_speed=6.0, seed=42):
        # fade_speed: alpha units per second (6.0 -> ~0.17s to fully fade)
        self.fade_speed = fade_speed
        self.rng = random.Random(seed)
        self.alpha = 0.0
        self.active_seal = None   # seal currently rendering (incl. fade-out)
        self.active_info = {}
        self.t = 0.0

    def update(self, seal, info, t, dt, w, h):
        self.t = t
        detected = seal in RENDERERS

        if detected:
            # A (new) seal is being held — switch/refresh the active effect.
            self.active_seal = seal
            self.active_info = info
            target = 1.0
        else:
            # Nothing detected right now: keep whatever was last active so
            # it can fade out, rather than cutting it instantly.
            target = 0.0

        step = self.fade_speed * dt
        if self.alpha < target:
            self.alpha = min(target, self.alpha + step)
        else:
            self.alpha = max(target, self.alpha - step)

        if self.alpha <= 0.0:
            self.active_seal = None
            self.active_info = {}

    def render(self, frame):
        if self.active_seal is None or self.alpha <= 0.001:
            return frame

        effect_frame = RENDERERS[self.active_seal](
            frame.copy(), self.active_info, self.t, self.rng
        )

        if self.alpha >= 0.999:
            return effect_frame

        return cv2.addWeighted(effect_frame, self.alpha, frame, 1.0 - self.alpha, 0)