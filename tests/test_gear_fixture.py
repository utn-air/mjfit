"""Gear fixture geometry and contact-driven motion."""

import mujoco
import numpy as np
import pytest

import mjfit
from mjfit import _gear_fixture


@pytest.mark.parametrize('teeth', [(18, 24), (16, 20, 24)])
def test_fixture_geometry(teeth):
    m = mujoco.MjModel.from_xml_string(mjfit.gear_fixture(teeth=teeth))
    plate = m.geom('fixture_plate')
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'floor') == -1
    assert m.nu == 0
    assert plate.type[0] == mujoco.mjtGeom.mjGEOM_BOX
    assert plate.size[0] == pytest.approx(plate.size[1])
    assert m.body('gear_b').mass[0] == pytest.approx(0.165, rel=1e-5)
    for i, count in enumerate(teeth):
        name = f'gear_{"abc"[i]}'
        body = m.body(name)
        assert m.body(f'{name}_shaft_body').parentid[0] == m.body('gear_fixture').id
        radius = (count / 2 + 1) * 0.00275
        for axis in (0, 1):
            assert abs(body.pos[axis] - plate.pos[axis]) + radius <= plate.size[axis]
        if i != 1:
            assert body.parentid[0] == m.body('gear_fixture').id
    assert m.body('gear_b').parentid[0] == 0
    d = mujoco.MjData(m)
    d.qpos[m.joint('gear_b_free').qposadr[0] + 2] = 0.01 + 0.0115 / 2 - 0.0001
    mujoco.mj_forward(m, d)
    assert any(plate.id in (c.geom1, c.geom2) for c in d.contact[:d.ncon])


@pytest.mark.parametrize('drive', [1, -1])
def test_three_gears_transfer_motion(drive):
    m = mujoco.MjModel.from_xml_string(mjfit.gear_fixture(
        teeth=(16, 20, 24), motor=True, free_mass=0.202, bore_clearance=0.00075,
        fixture_friction=0.5, shaft_friction=0.5, anchor_friction=0.4,
        damping=0.0032, hinge_frictionloss=0.0))
    d = mujoco.MjData(m)
    d.ctrl[0] = drive
    yaw = []
    pairs = set()
    for _ in range(2000):
        mujoco.mj_step(m, d)
        q = d.joint('gear_b_free').qpos[3:]
        yaw.append(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                              1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        for c in d.contact[:d.ncon]:
            pairs.add(frozenset((m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])))
    a = d.joint('gear_a_hinge').qpos[0]
    b = np.unwrap(yaw)[-1]
    c = d.joint('gear_c_hinge').qpos[0]
    assert a * drive > 3
    assert b / a == pytest.approx(-16 / 20, abs=0.04)
    assert c / a == pytest.approx(16 / 24, abs=0.04)
    assert frozenset((m.body('gear_a').id, m.body('gear_b').id)) in pairs
    assert frozenset((m.body('gear_b').id, m.body('gear_c').id)) in pairs
    assert all(w.number == 0 for w in d.warning)


def test_backlash_and_input_validation():
    teeth = (16, 20, 24)
    gaps = (0.00045, 0.00055)
    m = mujoco.MjModel.from_xml_string(mjfit.gear_fixture(teeth=teeth, backlash=gaps))
    dims = [_gear_fixture._dimensions(t, .00275, np.radians(22.5), 1, 1.25, .46)
            for t in teeth]
    for i, gap in zip((0, 2), gaps):
        distance = np.linalg.norm(m.body(f'gear_{"abc"[i]}').pos[:2] - m.body('gear_b').pos[:2])
        assert _gear_fixture._operating_backlash(dims[i], dims[1], distance) == pytest.approx(gap)
    with pytest.raises(ValueError, match='two or three'):
        mjfit.gear_fixture(teeth=(20,))
    with pytest.raises(ValueError, match='backlash'):
        mjfit.gear_fixture(backlash=(0.0005, 0.0005, 0.0005))
