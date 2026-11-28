"""Read-only package/trajectory/model audit; never run foreign policies or dynamics."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DEMO = Path('/home/firedust/Downloads/bicycle_riding_demo(1)/zero_support_riding')
OUT = ROOT / 'reports/zero_support_demo_review.json'


def model_summary(m):
    return {
        'dimensions': [m.nq, m.nv, m.nu], 'equalities': m.neq,
        'mass_kg': float(m.body_mass.sum()), 'physics_dt_s': m.opt.timestep,
        'cone': 'pyramidal' if m.opt.cone == 0 else 'elliptic',
        'impratio': m.opt.impratio,
        'wheel_pairs': [{
            'name': m.pair(i).name, 'friction': m.pair_friction[i].tolist(),
            'solreffriction': m.pair_solreffriction[i].tolist(),
        } for i in range(m.npair)],
        'chain_slip_limited': bool(m.tendon_limited[m.tendon('chain_slip').id]),
        'freewheel_velocity_bias': m.actuator_biasprm[m.actuator('freewheel').id].tolist(),
        'steer_actuators': np.flatnonzero(m.actuator_trnid[:, 0] == m.joint('steer').id).tolist(),
        'leg_and_arm_kp': {name: float(m.actuator_gainprm[m.actuator(name).id, 0])
            for name in ['left_hip_pitch_joint', 'left_shoulder_pitch_joint']},
    }


manifest = json.loads((DEMO / 'manifest.json').read_text())
mismatches = [name for name, expected in manifest['files_sha256'].items()
    if not (DEMO / name).is_file() or hashlib.sha256((DEMO / name).read_bytes()).hexdigest() != expected]
assert not mismatches, mismatches
m = mujoco.MjModel.from_xml_path(str(DEMO / 'model.xml'))
ours = mujoco.MjModel.from_binary_path(str(ROOT / 'output/phase2/d_unassisted_joint_mpc_body_v2/scene.mjb'))
states = np.load(DEMO / 'recordings/states.npz')
initial = np.load(DEMO / 'recordings/initial_states.npz')
evaluation = json.loads((DEMO / 'recordings/evaluation.json').read_text())
acceptance = json.loads((DEMO / 'recordings/acceptance.json').read_text())
cq = int(m.joint('crank_spin').qposadr[0])
cv = int(m.joint('crank_spin').dofadr[0])
rv = int(m.joint('rear_wheel_spin').dofadr[0])
tail = states['time_s'] >= 25
groups = []
for start, label in [(0, 'initial_normal'), (8, 'sac_normal')]:
    ids = slice(start, start + 8)
    turns = (states['qpos'][-1, ids, cq] - initial['qpos'][ids, cq]) / (2 * np.pi)
    groups.append({
        'group': label, 'net_crank_turns_mean': float(turns.mean()),
        'net_crank_turns_range': [float(turns.min()), float(turns.max())],
        'tail_crank_speed_rad_s': float(states['qvel'][tail, ids, cv].mean()),
        'tail_rear_speed_rad_s': float(states['qvel'][tail, ids, rv].mean()),
        'tail_drive_slip_2crank_minus_rear_rad_s': float(
            (2 * states['qvel'][tail, ids, cv] - states['qvel'][tail, ids, rv]).mean()),
    })
arms = [m.actuator(f'{side}_{part}_joint').id for side in ['left', 'right']
    for part in ['shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw']]
legs = [m.actuator(f'{side}_{part}_joint').id for side in ['left', 'right']
    for part in ['hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll']]
waist = [m.actuator(f'waist_{axis}_joint').id for axis in ['yaw', 'roll', 'pitch']]
delta = states['ctrl'] - initial['ctrl'][None]
commands = np.concatenate([initial['ctrl'][None], states['ctrl']], 0)[:, :16, legs]
rates = abs(np.diff(commands, axis=0)) / 0.02
data = mujoco.MjData(m)
initial_speed = []
for world in range(8):
    data.qpos[:] = initial['qpos'][world]
    mujoco.mj_kinematics(m, data)
    rotation = data.xmat[m.body('bike_frame').id].reshape(3, 3)
    initial_speed.append(float(rotation[:, 0] @ initial['qvel'][world, :3]))

# Inspect only safe tensor/basic-type checkpoints; no untrusted pickle execution.
base = torch.load(DEMO / 'policies/leg_student/model.pt', map_location='cpu', weights_only=True)
candidate = torch.load(DEMO / 'policies/leg_observable_sac/model.pt', map_location='cpu', weights_only=True)
changed = {k: float(abs(v - candidate['model_state_dict'][k]).max())
    for k, v in base['model_state_dict'].items() if not torch.equal(v, candidate['model_state_dict'][k])}
upper = torch.load(DEMO / 'policies/upper_bc/upper_policy.pt', map_location='cpu', weights_only=True)
network = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.ELU(),
    torch.nn.Linear(64, 64), torch.nn.ELU(), torch.nn.Linear(64, 1))
network.load_state_dict({k.removeprefix('net.base.network.'): v
    for k, v in upper['policy_state_dict'].items() if k.startswith('net.base.network.')})
rolls = [-0.02, -0.01, 0, 0.01, 0.02]
x = torch.tensor([[r / .1, 0] for r in rolls])
with torch.no_grad():
    response = (.5 * (network(x) - network(-x))).tanh()[:, 0].tolist()

report = {
    'scope': 'source read + safe checkpoint inspection + saved-state kinematics only; no mj_step or GPU replay',
    'package': str(DEMO), 'integrity': {'files': len(manifest['files_sha256']), 'mismatches': mismatches},
    'models': {'demo_saved_xml': model_summary(m), 'ours_v2_saved_model': model_summary(ours)},
    'normal_groups_recomputed': groups, 'initial_body_forward_speed_mps': initial_speed,
    'normal_command_measurements': {
        'max_arm_offset_from_initial_rad': float(abs(delta[:, :16, arms]).max()),
        'max_waist_offset_from_initial_rad': float(abs(delta[:, :16, waist]).max()),
        'leg_target_rate_max_rad_s': float(rates.max()),
        'leg_target_rate_p99_rad_s': float(np.percentile(rates, 99)),
        'fraction_leg_coordinates_over_2_5_rad_s': float((rates > 2.5 + 1e-5).mean()),
        'fraction_control_steps_any_leg_over_2_5_rad_s': float((rates > 2.5 + 1e-5).any(-1).mean()),
    },
    'leg_student_vs_sac_changed_state_keys': changed,
    'upper_neural_no_simulation_probe': {'roll_rad': rolls, 'roll_rate_rad_s': 0, 'normalized_command': response},
    'groups_reported': [{k: g[k] for k in [
        'group', 'episodes', 'completed', 'strict_contact', 'mean_end_speed_mps',
        'mean_max_roll_deg', 'mean_left_contact', 'mean_right_contact', 'stall_detected',
    ]} for g in acceptance['groups']],
    'reported_acceptance': {k: acceptance[k] for k in ['overall_passed', 'formal_demo_promoted', 'stall_recovery_validated']},
    'notes': [
        'No foot-contact work/power metric was recomputed for this audit.',
        'Normal groups are 8 selected moving starts, not zero-speed starts or broad robustness tests.',
        'Full training history and raw arm-identification experiments are not in the demonstration bundle.',
        'Current code separates force-free physical support from structural control priors; these are different concepts.',
    ],
}
OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'output': str(OUT), 'integrity': report['integrity'],
    'changed_leg_state_keys': changed, 'trajectory_groups': groups}, ensure_ascii=False, indent=2))
