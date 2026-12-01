"""Guard delivery timing, correlated angle features and all policy sensor consumers."""

from types import SimpleNamespace

import torch
from test_leg_student import sensor_context

from bicycle_sim.rl.leg_student import observable_leg_state, read_leg_sensors
from bicycle_sim.rl.sensor_robustness import (
    SensorStream,
    base_bc_input,
    pack_sensors,
    unpack_sensors,
    upper_bc_input,
)


def test_delay_holds_first_packet_then_delivers_exact_acquisition_age():
    stream = SensorStream(["ideal", "delay20", "noise_delay40"], 1, seed=4)
    acquired = []
    for step in range(6):
        raw = torch.ones(3, 98) * step
        raw[:, :3] = torch.tensor([0.0, 0.0, -1.0])
        stream.push(raw)
        acquired.append(stream.acquired.clone())
        assert stream.source_step.tolist() == [step, max(0, step - 1), max(0, step - 2)]
        for i, age in enumerate([0, 1, 2]):
            torch.testing.assert_close(
                stream.current[i], acquired[max(0, step - age)][i], atol=0, rtol=0
            )


def test_noise_is_seeded_clipped_and_gravity_stays_unit_length():
    a, b = [SensorStream(["noise"], 10, seed=42) for _ in range(2)]
    raw = torch.zeros(10, 98)
    raw[:, 2] = -1
    a.push(raw)
    b.push(raw)
    torch.testing.assert_close(a.current, b.current, atol=0, rtol=0)
    torch.testing.assert_close(torch.linalg.vector_norm(a.current[:, :3], dim=-1), torch.ones(10))
    assert torch.all((a.current[:, 3:] - raw[:, 3:]).abs() <= 3 * a.std[3:] + 1e-8)
    before = a.current.clone()
    unpack_sensors(a.current)
    torch.testing.assert_close(before, a.current, atol=0, rtol=0)


def test_supplied_packet_removes_dependency_on_live_policy_sensors():
    leg = sensor_context()
    m = {k: v.clone() for k, v in read_leg_sensors(leg).items()}
    expected = observable_leg_state(leg, m)
    leg.inner.q.fill_(torch.nan)
    leg.inner.v.fill_(torch.nan)
    leg.inner.sim = SimpleNamespace()
    torch.testing.assert_close(observable_leg_state(leg, m), expected, atol=0, rtol=0)


def test_shared_crank_measurement_reaches_student_base_and_phase_error():
    leg = sensor_context()
    packet = pack_sensors(read_leg_sensors(leg))
    packet[:, 94] = 7.2  # unwrapped encoder angle, crossing 2*pi
    robot_q = leg.inner.maps["robot_q"].tolist()
    robot_leg = [robot_q.index(q) for q in leg.inner.maps["robot_q"][:12].tolist()]
    raw = base_bc_input(leg, packet, robot_leg)
    x = observable_leg_state(leg, unpack_sensors(packet))
    torch.testing.assert_close(raw[:, 24], (packet[:, 94] - leg.origin_crank).sin())
    torch.testing.assert_close(raw[:, 25], (packet[:, 94] - leg.origin_crank).cos())
    torch.testing.assert_close(x[:, 94], packet[:, 94].cos())
    torch.testing.assert_close(x[:, 95], packet[:, 94].sin())
    torch.testing.assert_close(x[:, 172], (leg.phase - (packet[:, 94] - leg.origin_crank)) / 0.9)
    torch.testing.assert_close(x[:, 94].square() + x[:, 95].square(), torch.ones(3))


def test_ideal_stream_preserves_features_and_upper_roll_gyro():
    leg = sensor_context()
    packet = pack_sensors(read_leg_sensors(leg))
    stream = SensorStream(["ideal"], 3)
    stream.push(packet)
    torch.testing.assert_close(stream.current, packet, atol=0, rtol=0)
    torch.testing.assert_close(
        observable_leg_state(leg),
        observable_leg_state(leg, unpack_sensors(stream.current)),
        atol=0,
        rtol=0,
    )
    upper = upper_bc_input(stream.current)
    torch.testing.assert_close(upper[:, 0], torch.zeros(3), atol=0, rtol=0)
    torch.testing.assert_close(upper[:, 1], packet[:, 3], atol=0, rtol=0)


def test_shared_noise_matches_pairs_across_profiles_and_keeps_routes_separate():
    stream = SensorStream(["ideal", "leg_noise", "upper_noise", "noise"], 2, shared_noise=True)
    raw = torch.zeros(8, 98)
    raw[:, 2] = -1
    for _ in range(3):
        stream.push(raw)
        torch.testing.assert_close(stream.acquired[2:4], stream.acquired[4:6], atol=0, rtol=0)
        torch.testing.assert_close(stream.acquired[2:4], stream.acquired[6:8], atol=0, rtol=0)
        leg, upper = stream.packet_for("leg"), stream.packet_for("upper")
        torch.testing.assert_close(leg[4:6], raw[4:6], atol=0, rtol=0)
        torch.testing.assert_close(upper[2:4], raw[2:4], atol=0, rtol=0)
        assert not torch.equal(leg[2:4], raw[2:4])
        assert not torch.equal(upper[4:6], raw[4:6])


def test_bypassed_consumer_keeps_current_sample_even_with_stream_delay():
    stream = SensorStream(["ideal", "delay20"], 1)
    stream.routes["upper"][1] = False
    for step in range(3):
        raw = torch.ones(2, 98) * step
        raw[:, :3] = torch.tensor([0.0, 0.0, -1.0])
        stream.push(raw)
        torch.testing.assert_close(stream.packet_for("upper"), raw, atol=0, rtol=0)
        assert stream.ideal_mask("upper").all()
    assert stream.packet_for("leg")[1, 6] == 1
