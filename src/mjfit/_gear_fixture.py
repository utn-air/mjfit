"""Square fixture with a free gear and one or two hinged anchors."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

from . import _mjcf as mj
from . import _polygon as pg
from . import shapes
from ._gear import AXLE_RGBA, FLOOR_GAP, FLANK_SAMPLES, RGBA
from ._gear import _dimensions, _half_angle, _outline, _pieces


def gear_fixture(
    *,
    teeth=(16, 20, 24),
    module: float = 0.00275,
    pressure_angle: float = 22.5,
    tooth_width: float = 0.46,
    face_width: float = 0.0115,
    backlash=(0.0005,),
    bore_clearance: float = 0.000875,
    shaft_radius: float = 0.005,
    shaft_stickout: float = 0.0065,
    free_mass: float = 0.165,
    fixture_friction: float = 1.0,
    shaft_friction: float = 1.0,
    anchor_friction: float = 0.45,
    contact_time: float = 0.005,
    damping: float = 0.001,
    hinge_frictionloss: float = 0.001,
    motor: bool = False,
) -> str:
    """Generate a fixture, its shafts and anchors, and one free gear.

    Args:
        teeth: Two or three counts in anchor, free, optional anchor order.
        module: Shared gear module in meters.
        pressure_angle: Shared pressure angle in degrees.
        tooth_width: Tooth thickness as a fraction of circular pitch.
        face_width: Gear disc thickness in meters.
        backlash: Tangential backlash at the operating pitch circle, in meters;
            one value or one per anchor.
        bore_clearance: Radial shaft-to-bore clearance in meters.
        shaft_radius: Radius of each shaft in meters.
        shaft_stickout: Shaft height above the gear disc in meters.
        free_mass: Free gear mass including boss in kilograms.
        fixture_friction: Fixture plate sliding friction.
        shaft_friction: Shaft sliding friction.
        anchor_friction: Anchor sliding friction.
        contact_time: Fixture contact time constant in seconds.
        damping: Anchor hinge damping in N m s/rad.
        hinge_frictionloss: Anchor hinge friction loss in N m.
        motor: Add a debug motor to the first anchor.

    Returns:
        MJCF containing the fixture, hinged anchor gears and free gear.
    """
    raw = np.atleast_1d(teeth)
    counts = [int(t) for t in raw]
    if len(counts) not in (2, 3) or any(t != n for t, n in zip(counts, raw)):
        raise ValueError('teeth must contain two or three integers.')
    if not math.isfinite(face_width) or face_width <= 0:
        raise ValueError('face_width must be finite and positive.')
    dims = [_dimensions(t, module, math.radians(pressure_angle), 1.0, 1.25, tooth_width)
            for t in counts]
    gaps = np.atleast_1d(backlash).astype(float)
    if len(gaps) not in (1, len(counts) - 1):
        raise ValueError('backlash needs one value or one per anchor.')
    gaps = np.broadcast_to(gaps, (len(counts) - 1,))
    distances = [_distance_for_backlash(dims[i], dims[1], value)
                 for i, value in zip(([0, 2] if len(counts) == 3 else [0]), gaps)]
    if len(counts) == 2:
        xs = [-distances[0] / 2, distances[0] / 2]
        ys = [0.0, 0.0]
        phases = [0.0, math.pi + math.pi / counts[1]]
    else:
        ys = [-dims[0]['outer_radius'], 0.0, -dims[2]['outer_radius']]
        if any(distance <= dims[i]['outer_radius'] for i, distance in zip((0, 2), distances)):
            raise ValueError('The free gear is too small to mesh on the anchor tangent.')
        xs = [-math.sqrt(distances[0] ** 2 - ys[0] ** 2), 0.0,
              math.sqrt(distances[1] ** 2 - ys[2] ** 2)]
        alpha = math.atan2(-ys[0], -xs[0])
        beta = math.atan2(ys[2], xs[2])
        phases = [alpha, alpha + math.pi + math.pi / counts[1], 0.0]
        phases[2] = beta + math.pi - (math.pi - counts[1] * (beta - phases[1])) / counts[2]
    return _assembly(dims, xs, ys, phases, face_width, shaft_radius, bore_clearance,
                     shaft_stickout, damping, motor, shaft_friction, fixture_friction,
                     anchor_friction, free_mass, contact_time, hinge_frictionloss)


def _assembly(dims, xs, ys, phases, width, shaft_radius, bore_clearance, shaft_stickout,
              damping, motor, shaft_friction, fixture_friction, anchor_friction,
              free_mass, contact_time, hinge_frictionloss):
    """Physical shafts, one free bored gear and one or two hinged anchors."""
    scale, boss_radius, boss_height, bore_sides = 1.0, 0.01, 0.018, 64
    fixture_thickness, fixture_margin = 0.01, 0.005
    friction, condim, timestep, armature, motor_gear = 0.8, 3, 0.001, 1e-5, 0.05
    if shaft_radius <= 0 or bore_clearance < 0 or boss_height <= 0 or shaft_stickout <= 0:
        raise ValueError('shaft_radius, boss_height and shaft_stickout must be positive; '
                         'bore_clearance must be nonnegative.')
    shaft_radius, bore_radius = shaft_radius * scale, (shaft_radius + bore_clearance) * scale
    boss_radius, boss_height = boss_radius * scale, boss_height * scale
    if boss_radius <= bore_radius or any(bore_radius >= d['root_radius'] for d in dims):
        raise ValueError('The bore must fit inside the boss and both gear roots.')
    if not math.isfinite(free_mass) or free_mass <= 0:
        raise ValueError('free_mass must be finite and positive.')
    if contact_time is not None and (not math.isfinite(contact_time) or contact_time <= 0):
        raise ValueError('contact_time must be finite and positive.')
    if not math.isfinite(hinge_frictionloss) or hinge_frictionloss < 0:
        raise ValueError('hinge_frictionloss must be finite and nonnegative.')
    hole = shapes.circle(bore_radius, n=bore_sides)
    if max(np.linalg.norm(hole, axis=1)) >= min(boss_radius, *(d['root_radius'] for d in dims)):
        raise ValueError('The polygonal bore must fit inside the boss and gear roots.')
    boss = shapes.circle(boss_radius, n=bore_sides)
    model = mj.Model('gear_assembly')
    ET.SubElement(model.section('size'), 'size', memory='128M')
    ET.SubElement(model.section('option'), 'option', timestep=mj.num(timestep),
                  integrator='implicitfast', solver='PGS')
    defaults = model.contact_defaults(friction=friction, condim=condim, visual_classes=True)
    if contact_time is not None:
        defaults.find('geom').set('solref', mj.vec((contact_time, 1.0)))
    def friction_override(value):
        if value is None:
            return {}
        if not math.isfinite(value) or value < 0:
            raise ValueError('Contact friction must be finite and nonnegative.')
        triple = list(mj.friction_triple(friction))
        triple[0] = value
        return {'friction': mj.vec(triple), 'priority': '1'}

    shaft_contact = friction_override(shaft_friction)
    floor_contact = friction_override(fixture_friction)
    anchor_contact = friction_override(anchor_friction)
    meshes = mj.Meshes(model, None)
    wb = model.section('worldbody')
    x_min = min(x - d['outer_radius'] for x, d in zip(xs, dims))
    x_max = max(x + d['outer_radius'] for x, d in zip(xs, dims))
    y_min = min(y - d['outer_radius'] for y, d in zip(ys, dims))
    y_max = max(y + d['outer_radius'] for y, d in zip(ys, dims))
    half = max(x_max - x_min, y_max - y_min) / 2 + fixture_margin * scale
    center = ((x_min + x_max) / 2, (y_min + y_max) / 2)
    height = fixture_thickness * scale
    fixture = ET.SubElement(wb, 'body', name='gear_fixture', childclass=mj.CLASS)
    ET.SubElement(fixture, 'geom', name='fixture_plate', type='box',
                  pos=mj.vec((*center, height / 2)), size=mj.vec((half, half, height / 2)),
                  rgba='0.65 0.67 0.7 1', contype='2', conaffinity='3', **floor_contact)
    bottom = height + FLOOR_GAP * scale
    shaft_height = FLOOR_GAP * scale + width + shaft_stickout * scale
    for k, (d, x, y, phase) in enumerate(zip(dims, xs, ys, phases)):
        rho = 7800.0
        name = f'gear_{"abc"[k]}'
        shaft = ET.SubElement(fixture, 'body', name=f'{name}_shaft_body', pos=mj.vec((x, y, height)))
        ET.SubElement(shaft, 'geom', name=f'{name}_shaft', type='cylinder',
                      size=mj.vec((shaft_radius, shaft_height / 2)),
                      pos=mj.vec((0, 0, shaft_height / 2)), rgba=AXLE_RGBA,
                      **{'class': mj.CLASS, **shaft_contact})
        body = ET.SubElement(wb if k == 1 else fixture, 'body', name=name, childclass=mj.CLASS,
                             pos=mj.vec((x, y, bottom + width / 2)))
        if k != 1:
            ET.SubElement(body, 'joint', name=f'{name}_hinge', type='hinge',
                          axis='0 0 1', damping=mj.num(damping), armature=mj.num(armature),
                          frictionloss=mj.num(hinge_frictionloss))
            ET.SubElement(model.section('contact'), 'exclude', body1=f'{name}_shaft_body',
                          body2=name)
        else:
            ET.SubElement(body, 'freejoint', name=f'{name}_free')
            # The support points approximate disc/plate contact without creating
            # hundreds of redundant contacts against the decomposed disc.
            support_r = min(0.001 * scale, width / 4)
            for i in range(3):
                angle = i * 2 * math.pi / 3
                radius = d['root_radius'] * 0.7
                ET.SubElement(body, 'geom', name=f'{name}_support_{i}', type='sphere',
                              size=mj.num(support_r), density='0', group='3',
                              contype='2', conaffinity='2',
                              pos=mj.vec((radius * math.cos(angle), radius * math.sin(angle),
                                          -width / 2 + support_r)))
        outline = _outline(d, phase)
        solids = [(outline, [hole] if k == 1 else [], -width / 2, width / 2)]
        if k == 1:
            solids.append((boss, [hole], width / 2, width / 2 + boss_height))
        visual = meshes.solid(f'{name}_visual', solids)
        ET.SubElement(body, 'geom', name=f'{name}_visual', type='mesh', mesh=visual,
                      rgba=RGBA[1 if k == 1 else 0], **{'class': mj.VISUAL})
        gear_pieces = _pieces(outline, d['root_radius'])
        # The usual decomposition starts with the root disc. The fallback is
        # a solid fan, so triangulate the complete outline around the bore.
        root = gear_pieces[0]
        if k != 1:
            roots = np.flatnonzero(np.abs(np.linalg.norm(outline, axis=1) - d['root_radius'])
                                   < 1e-9 * max(d['root_radius'], 1e-3))
            disc_pieces = []
            for a, b in zip(roots, np.roll(roots, -1)):
                run = outline[a:b + 1] if b > a else np.vstack([outline[a:], outline[:b + 1]])
                if len(run) > 2:
                    disc_pieces.extend(pg.convex_pieces(run))
            ET.SubElement(body, 'geom', name=f'{name}_disc_center', type='cylinder',
                          size=mj.vec((d['root_radius'], width / 2)), density=mj.num(rho),
                          **{'class': mj.COLLISION, **anchor_contact})
        elif pg.points_inside(root, np.zeros((1, 2)))[0] and pg.contains(root, hole):
            # Keep the seam inside the root polygon, away from the bore.
            ring_radius = pg.min_rim(root, np.zeros((1, 2))) * 0.99
            if ring_radius <= np.linalg.norm(hole[0]):
                raise ValueError('The bore leaves insufficient room for radial wedges.')
            ring = hole * (ring_radius / np.linalg.norm(hole[0]))
            disc_pieces = _ring_wedges(hole, ring) + pg.triangulate(root, [ring])
            disc_pieces += gear_pieces[1:]
        else:
            disc_pieces = pg.triangulate(outline, [hole])
        layers = [('disc', disc_pieces, -width / 2, width / 2)]
        if k == 1:
            boss_pieces = _ring_wedges(hole, boss)
            layers.append(('boss', boss_pieces, width / 2,
                           width / 2 + boss_height))
            volume = sum(abs(pg.signed_area(piece)) * (z1 - z0)
                         for _, pieces, z0, z1 in layers for piece in pieces)
            rho = free_mass / volume
        for layer, pieces, z0, z1 in layers:
            for i, piece in enumerate(pieces):
                mesh = meshes.prism(f'{name}_{layer}_{i}', piece, z0, z1)
                ET.SubElement(body, 'geom', name=mesh, type='mesh', mesh=mesh,
                              density=mj.num(rho),
                              **{'class': mj.COLLISION, **(anchor_contact if k != 1 else
                                 {'contype': '4', 'conaffinity': '1'})})
    if motor:
        ET.SubElement(model.section('actuator'), 'motor', name='drive_gear_a',
                      joint='gear_a_hinge', gear=mj.num(motor_gear), ctrlrange='-1 1')
    return model.to_xml()


def _ring_wedges(inner: np.ndarray, outer: np.ndarray) -> list[np.ndarray]:
    """Tile a concentric annulus with one convex quadrilateral per bore edge."""
    return [np.array([inner[i], outer[i], outer[(i + 1) % len(inner)],
                      inner[(i + 1) % len(inner)]]) for i in range(len(inner))]


def _operating_backlash(a: dict, b: dict, distance: float) -> float:
    """Tangential gap at operating pitch circles for the polygonal tooth flanks."""
    ra = distance * a['teeth'] / (a['teeth'] + b['teeth'])
    rb = distance - ra
    return (2 * math.pi * ra / a['teeth']
            - 2 * ra * _polygon_half_angle(ra, a) - 2 * rb * _polygon_half_angle(rb, b))


def _polygon_half_angle(radius: float, d: dict) -> float:
    """Angle where a sampled straight flank intersects a given pitch circle."""
    start = max(d['root_radius'], d['base_radius'])
    if radius <= start:
        return _half_angle(start, d)
    fraction = (radius - start) / (d['outer_radius'] - start)
    index = min(int(fraction * FLANK_SAMPLES), FLANK_SAMPLES - 1)
    r0 = start + (d['outer_radius'] - start) * index / FLANK_SAMPLES
    r1 = start + (d['outer_radius'] - start) * (index + 1) / FLANK_SAMPLES
    p = np.array([r0 * math.cos(_half_angle(r0, d)), r0 * math.sin(_half_angle(r0, d))])
    q = np.array([r1 * math.cos(_half_angle(r1, d)), r1 * math.sin(_half_angle(r1, d))])
    v = q - p
    aa, bb = np.dot(v, v), 2 * np.dot(p, v)
    t = (-bb + math.sqrt(max(0.0, bb * bb - 4 * aa * (np.dot(p, p) - radius * radius)))) / (2 * aa)
    point = p + t * v
    return math.atan2(point[1], point[0])


def _distance_for_backlash(a: dict, b: dict, backlash: float) -> float:
    if not math.isfinite(backlash) or backlash < 0:
        raise ValueError('backlash must be finite and nonnegative.')
    ratio_a = a['teeth'] / (a['teeth'] + b['teeth'])
    lower = max(a['outer_radius'] + b['root_radius'],
                b['outer_radius'] + a['root_radius'],
                a['base_radius'] / ratio_a, b['base_radius'] / (1 - ratio_a)) + 1e-10
    upper = min(a['outer_radius'] / ratio_a, b['outer_radius'] / (1 - ratio_a)) - 1e-10
    if not _operating_backlash(a, b, lower) <= backlash <= _operating_backlash(a, b, upper):
        raise ValueError('Requested backlash cannot be attained with these gear dimensions.')
    for _ in range(60):
        mid = (lower + upper) / 2
        if _operating_backlash(a, b, mid) < backlash:
            lower = mid
        else:
            upper = mid
    return (lower + upper) / 2


