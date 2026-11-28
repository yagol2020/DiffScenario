from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
from simulation.collision_attribution_utils import JsonValue, actor_world_motion, as_float, as_int, aligned_pairs, audit_evidence, closing_speed_from_pairs, collision_time as resolve_collision_time, control_relation_evidence, finite, generated_has_generation_idx, generated_route_pressure, lateral_shift_from_pairs, mean, read_csv, relative_pose, source_aware_controlled_rate, tracking_error_evidence, window_rows

@dataclass(frozen=True, slots=True)
class CollisionAttribution:
    label: str
    confidence: str
    evidence: dict[str, JsonValue]

    def to_metrics_fields(self) -> dict[str, JsonValue]:
        relation = self.evidence.get('control_relation', {})
        if not isinstance(relation, dict):
            relation = {}
        return {'collision_attribution': self.label, 'collision_attribution_confidence': self.confidence, 'collision_attribution_evidence': self.evidence, 'ego_response_assessment': self.evidence.get('ego_response_assessment', 'insufficient_evidence'), 'ego_initiated_collision': self.label == 'ego_initiated', 'npc_initiated_collision': self.label == 'npc_initiated', 'collision_attribution_uncertain': self.label == 'uncertain', 'diffusion_attributable_collision': self.label in {'npc_initiated', 'ego_initiated'} and self.evidence.get('diffusion_attributable_signal') is True, 'collision_after_diffusion_handoff': relation.get('ever_controlled_by_diffusion') is True and relation.get('at_collision_controlled_by_diffusion') is False and (relation.get('control_state_at_collision') == 'behavior_agent')}

def _uncertain(reason: str, evidence: dict[str, JsonValue] | None=None) -> CollisionAttribution:
    detail: dict[str, JsonValue] = {'reason': reason}
    if evidence:
        detail.update(evidence)
    return CollisionAttribution(label='uncertain', confidence='low', evidence=detail)

def _following_assessment(pairs, control, lane, part, event_time, actor_id, audits, tracking):
    if control['at_collision_controlled_by_diffusion'] is False:
        return 'outside_diffusion_control'
    if control['at_collision_controlled_by_diffusion'] is not True:
        return 'insufficient_evidence'
    recent_pairs = [(ego, npc) for (ego, npc) in pairs if (npc_time := as_float(npc.get('sim_time_s'))) is not None and event_time - 0.6 <= npc_time < event_time]
    if len(recent_pairs) < 2 or float(recent_pairs[-1][1]['sim_time_s']) - float(recent_pairs[0][1]['sim_time_s']) < 0.4 or event_time - float(recent_pairs[-1][1]['sim_time_s']) > 0.11 or (lane.get('same_lane') is not True) or (lane.get('relation_time_basis') != 'pre_collision_sample'):
        return 'insufficient_evidence'
    offsets = []
    for (ego, npc) in recent_pairs:
        headings = [as_float(row.get('heading_rad')) for row in (ego, npc)]
        if None in headings or any((as_float(row.get(key)) is None for row in (ego, npc) for key in ('x_m', 'y_m'))) or math.cos(headings[0] - headings[1]) < 0.9:
            return 'insufficient_evidence'
        offsets.append(relative_pose(ego, npc)['forward_m'])
    relative_speed = closing_speed_from_pairs(recent_pairs)
    if '后方' in part and max(offsets) < -1 and (relative_speed is not None) and (relative_speed > 0.3):
        (ego_speed, npc_speed) = (as_float(row.get('speed_mps')) for row in recent_pairs[-1])
        if None not in (ego_speed, npc_speed) and npc_speed > ego_speed + 0.3:
            return 'excluded_npc_rear_end'
    if '前方' not in part or min(offsets) <= 1:
        return 'insufficient_evidence'
    if relative_speed is None or relative_speed <= 0.3:
        return 'insufficient_evidence'
    for (first, last, minimum_motion) in zip(recent_pairs[0], recent_pairs[-1], (0.2, -0.1)):
        yaw = float(last['heading_rad'])
        delta_x = float(last['x_m']) - float(first['x_m'])
        delta_y = float(last['y_m']) - float(first['y_m'])
        if delta_x * math.cos(yaw) + delta_y * math.sin(yaw) < minimum_motion:
            return 'insufficient_evidence'
    error = tracking.get('near_contact_xy_error_m')
    if error is None or error > 1.0:
        return 'insufficient_evidence'
    for batch in audits:
        for check in batch.get('following_checks', []):
            if check.get('actor_id') == actor_id and check.get('reason') == 'following_opportunity' and (not check.get('execution_override_frames')):
                elapsed = event_time - check['generation_sim_time_s']
                if check['cue_s'] + check['reaction_s'] <= elapsed <= check['horizon_s']:
                    return 'ego_following_response_for_review'
    return 'insufficient_evidence'

def attribute_collision_from_files(*, collision_info: dict[str, JsonValue] | None, actor_states_file: Path, generated_trajectories_file: Path, trajectory_tracking_error_file: Path | None=None, audit_records: list[dict[str, JsonValue]] | None=None, lane_route_relation: dict[str, JsonValue] | None=None, window_s: float=3.0, scenario_start_time_s: float | None=None) -> CollisionAttribution | None:
    if collision_info is None:
        return None
    actor_rows = read_csv(actor_states_file)
    if not actor_rows:
        return _uncertain('missing_actor_state_rows')
    other_actor_id = as_int(collision_info.get('other_actor_id'))
    if other_actor_id is None:
        return _uncertain('missing_collision_actor_id')
    ego_rows = [row for row in actor_rows if row.get('role') == 'ego']
    npc_rows = [row for row in actor_rows if as_int(row.get('actor_id')) == other_actor_id]
    other_actor_type = str(collision_info.get('other_actor_type') or collision_info.get('collision_actor_type') or '').strip().lower()
    if ego_rows and (not npc_rows) and (other_actor_id == 0 or other_actor_type.startswith(('static.', 'traffic.'))):
        start_time = as_float(scenario_start_time_s)
        if start_time is None:
            start_time = as_float(collision_info.get('scenario_start_time_s'))
        (event_time, time_basis) = resolve_collision_time(collision_info, ego_rows, [], scenario_start_time_s=scenario_start_time_s)
        if event_time is not None:
            ego_recent = window_rows(ego_rows, event_time - 1.0, event_time, inclusive_end=True)
            ego_peak_1s = max((as_float(r.get('speed_mps')) or 0.0 for r in ego_recent), default=0.0)
            ego_speed_at_impact = max(ego_peak_1s, as_float(collision_info.get('ego_speed')) or 0.0)
            if ego_speed_at_impact >= 0.25:
                return CollisionAttribution(label='ego_initiated', confidence='high', evidence={'collision_time_s': finite(event_time), 'collision_time_basis': time_basis, 'collision_timestamp_s': finite(as_float(collision_info.get('timestamp'))), 'scenario_start_time_s': finite(start_time), 'collision_frame': as_int(collision_info.get('frame')), 'other_actor_id': other_actor_id, 'other_actor_type': other_actor_type, 'collision_part': str(collision_info.get('collision_part') or ''), 'ego_speed_before_mps': finite(ego_speed_at_impact), 'diffusion_attributable_signal': False, 'reason': 'ego_hit_static_obstacle'})
    if not ego_rows or not npc_rows:
        return _uncertain('missing_pre_collision_actor_track', {'other_actor_id': other_actor_id})
    start_time = as_float(scenario_start_time_s)
    if start_time is None:
        start_time = as_float(collision_info.get('scenario_start_time_s'))
    (event_time, time_basis) = resolve_collision_time(collision_info, ego_rows, npc_rows, scenario_start_time_s=scenario_start_time_s)
    time_evidence: dict[str, JsonValue] = {'collision_time_s': finite(event_time), 'collision_time_basis': time_basis, 'collision_timestamp_s': finite(as_float(collision_info.get('timestamp'))), 'scenario_start_time_s': finite(start_time), 'collision_frame': as_int(collision_info.get('frame'))}
    if event_time is None:
        return _uncertain(time_basis, time_evidence)
    row_times = [time_s for time_s in (as_float(row.get('sim_time_s')) for row in ego_rows + npc_rows) if time_s is not None]
    latest = max(row_times, default=0.0)
    earliest = min(row_times, default=0.0)
    if event_time < earliest - 0.1 or event_time > latest + 0.1:
        return _uncertain('collision_time_outside_actor_log', {**time_evidence, 'actor_log_start_s': finite(earliest), 'actor_log_end_s': finite(latest)})
    window_start = event_time - max(0.1, window_s)
    ego_window = window_rows(ego_rows, window_start, event_time, inclusive_end=False)
    npc_window = window_rows(npc_rows, window_start, event_time, inclusive_end=False)
    collision_frame = as_int(collision_info.get('frame'))
    control_relation = control_relation_evidence(npc_rows, event_time, window_start, collision_frame=collision_frame)
    window_detail: dict[str, JsonValue] = {**time_evidence, 'control_relation': control_relation, 'pre_collision_sample_count_ego': len(ego_window), 'pre_collision_sample_count_npc': len(npc_window)}
    if control_relation.get('control_frame_matched') is False:
        return _uncertain('control_frame_not_found', window_detail)
    if control_relation.get('control_time_matched') is False:
        return _uncertain('control_time_not_found', window_detail)
    if not ego_window or not npc_window:
        return _uncertain('no_pre_collision_samples', window_detail)
    pairs = aligned_pairs(ego_window, npc_window)
    window_detail['pre_collision_matched_pair_count'] = len(pairs)
    if len(pairs) < 2:
        return _uncertain('insufficient_matched_pre_collision_samples', window_detail)
    (ego_last, npc_last) = pairs[-1]
    last_pre_time = min(as_float(ego_last.get('sim_time_s')) or 0.0, as_float(npc_last.get('sim_time_s')) or 0.0)
    window_detail['last_pre_collision_sample_time_s'] = finite(last_pre_time)
    if event_time - last_pre_time > 0.5:
        return _uncertain('no_sample_near_collision_time', window_detail)
    rel = relative_pose(*pairs[-1])
    closing_speed_mps = closing_speed_from_pairs(pairs)
    npc_lateral_shift = lateral_shift_from_pairs(pairs)
    diffusion_active = control_relation.get('at_collision_controlled_by_diffusion') is True
    control_generation_idx = as_int(control_relation.get('control_generation_idx_at_collision'))
    tracking = tracking_error_evidence(trajectory_tracking_error_file, ego_window, other_actor_id, window_start, event_time, generation_idx=control_generation_idx)
    active_generation = as_int(tracking.get('near_contact_generation_idx'))
    generated_min_distance = generated_route_pressure(generated_trajectories_file, ego_window, other_actor_id, window_start, event_time, generation_idx=active_generation)
    generated_has_batches = generated_has_generation_idx(generated_trajectories_file, other_actor_id, window_start, event_time)
    active_audits = [batch for batch in audit_records or [] if active_generation is not None and batch.get('generation_idx') == active_generation]
    audit = audit_evidence(active_audits, actor_id=other_actor_id)
    max_brake = max((as_float(row.get('brake')) or 0.0 for row in ego_window), default=0.0)
    max_steer = max((abs(as_float(row.get('steer_control')) or 0.0) for row in ego_window), default=0.0)
    npc_controlled_rate = source_aware_controlled_rate(npc_window)
    collision_part = str(collision_info.get('collision_part') or '')
    ego_1s = window_rows(ego_window, event_time - 1.0, event_time, inclusive_end=True)
    npc_1s = window_rows(npc_window, event_time - 1.0, event_time, inclusive_end=True)
    ego_motion_window = actor_world_motion(ego_window)
    ego_motion_1s = actor_world_motion(ego_1s)
    npc_motion_window = actor_world_motion(npc_window)
    npc_motion_1s = actor_world_motion(npc_1s)
    early_brakes = [as_float(row.get('brake')) or 0.0 for row in ego_window if (ts := as_float(row.get('sim_time_s'))) is not None and event_time - 1.5 <= ts <= event_time - 0.35]
    early_brake_mean = mean(early_brakes) or 0.0
    npc_generated_pressure = generated_min_distance is not None and generated_min_distance <= 5.0
    actual_min_ego_distance = as_float(tracking.get('actual_min_ego_distance_m'))
    actual_closer_than_generated = as_float(tracking.get('actual_closer_than_generated_m'))
    npc_actual_pressure = actual_min_ego_distance is not None and actual_min_ego_distance <= 5.0 and (actual_closer_than_generated is not None) and (actual_closer_than_generated >= 0.5)
    npc_first = pairs[0][1]
    ego_speed_last = as_float(ego_last.get('speed_mps'))
    npc_speed_first = as_float(npc_first.get('speed_mps'))
    npc_speed_last = as_float(npc_last.get('speed_mps'))
    heading_cos = math.cos((as_float(ego_last.get('heading_rad')) or 0.0) - (as_float(npc_last.get('heading_rad')) or 0.0))
    npc_stationary_at_impact = (npc_speed_last or 0.0) <= 0.35 and npc_motion_1s['total_m'] <= 0.45
    npc_active_motion_1s = not npc_stationary_at_impact and npc_motion_1s['total_m'] >= 0.2
    npc_late_cut_in = abs(npc_motion_1s['lateral_m']) >= 0.95 and abs(rel['right_m']) <= 2.8 and (abs(ego_motion_1s['lateral_m']) < 1.0)
    npc_cut_in = npc_late_cut_in
    pairs_1s = [p for p in pairs if (ts := as_float(p[0].get('sim_time_s'))) is not None and ts <= event_time - 0.9]
    rel_1s_ago = relative_pose(*pairs_1s[-1]) if pairs_1s else rel
    ego_speed_1s_ago = as_float(pairs_1s[-1][0].get('speed_mps')) if pairs_1s else ego_speed_last
    dt_1s = max(0.1, (as_float(ego_last.get('sim_time_s')) or event_time) - (as_float(pairs_1s[-1][0].get('sim_time_s')) if pairs_1s else event_time - 1.0))
    closing_1s_mps = (rel_1s_ago['distance_m'] - rel['distance_m']) / dt_1s
    eff_closing_mps = max(closing_speed_mps or 0.0, closing_1s_mps)
    ego_turn_or_roundabout_yield = '后方' not in collision_part and rel['forward_m'] >= -1.6 and ((closing_speed_mps or 0.0) > 0.45) and ((ego_speed_last or 0.0) >= 3.2 or ((ego_speed_last or 0.0) >= 2.2 and (rel['forward_m'] >= 0.5 or (ego_speed_last or 0.0) > (npc_speed_last or 0.0) + 0.8))) and (early_brake_mean < 0.25) and (abs(ego_motion_window['heading_change_deg']) >= 12.0) and (abs(ego_motion_window['lateral_m']) >= 1.0) and (abs(npc_motion_1s['lateral_m']) < 0.85 or (abs(npc_motion_1s['lateral_m']) < 1.15 and abs(npc_motion_1s['heading_change_deg']) < 25.0)) and (not npc_late_cut_in)
    ego_yield_entry_pullout = '后方' not in collision_part and rel['forward_m'] >= -0.4 and ((ego_speed_1s_ago or 0.0) < 0.8) and ((ego_speed_last or 0.0) >= 2.5) and ((npc_speed_last or 0.0) >= 4.5) and ((closing_speed_mps or 0.0) >= 3.0) and (early_brake_mean < 0.1) and (abs(npc_motion_1s['lateral_m']) < 0.6)
    lat_conv_1s = abs(rel_1s_ago['right_m']) - abs(rel['right_m'])
    ego_passing_clearance_failure = (npc_speed_last or 0.0) <= 0.65 and npc_motion_1s['total_m'] <= 0.65 and (abs(npc_motion_1s['lateral_m']) <= 0.2) and (rel_1s_ago['forward_m'] >= 0.6) and ((ego_speed_last or 0.0) >= 2.2) and (early_brake_mean < 0.25) or ('后方' not in collision_part and heading_cos >= 0.9 and (rel_1s_ago['forward_m'] >= 3.0) and ((npc_speed_last or 0.0) <= 1.45) and ((ego_speed_last or 0.0) >= (npc_speed_last or 0.0) + 2.5) and (abs(npc_motion_1s['lateral_m']) <= 0.15) and (lat_conv_1s < 0.24) and (early_brake_mean < 0.2))
    ego_front_contact = '前方' in collision_part and rel['forward_m'] >= 0.5 or (collision_part in {'左侧', '右侧'} and rel['forward_m'] >= 0.5 and ((ego_speed_last or 0.0) > (npc_speed_last or 0.0) + 1.4)) or (collision_part in {'左侧', '右侧'} and rel['forward_m'] >= 1.4 and (abs(rel['right_m']) <= 3.6) and (ego_motion_1s['forward_m'] >= 0.8) and (early_brake_mean < 0.35))
    npc_motion_m = npc_motion_window['total_m']
    npc_motion_before_contact = npc_active_motion_1s and closing_speed_mps is not None and (closing_speed_mps > 0.3)
    generation_confirmed = tracking.get('generation_idx_verified') is True or (not generated_has_batches and control_relation.get('control_source_at_collision') is None)
    same_lane_lead = (lane_route_relation or {}).get('same_lane') is True and rel['forward_m'] > 1.0
    lead_decelerating = npc_speed_first is not None and npc_speed_last is not None and (npc_speed_last < npc_speed_first - 0.2)
    reasonable_lead_deceleration = same_lane_lead and (not npc_late_cut_in) and (npc_motion_1s['decel_mps2'] <= 6.5) and (lead_decelerating or (npc_speed_last is not None and ego_speed_last is not None and (npc_speed_last < ego_speed_last)))
    diffusion_interaction_signal = diffusion_active and (generation_confirmed and (npc_generated_pressure or npc_actual_pressure or npc_controlled_rate >= 0.4))
    npc_rear_strike = '后方' in collision_part and rel['forward_m'] < -0.5 and npc_active_motion_1s and ((closing_speed_mps or 0.0) > 0.3) and ((npc_speed_last or 0.0) > (ego_speed_last or 0.0) + 0.2)
    npc_side_strike = collision_part in {'左侧', '右侧'} and rel['forward_m'] < 0.6 and (not ego_turn_or_roundabout_yield) and (not ego_yield_entry_pullout) and (not ego_passing_clearance_failure) and npc_active_motion_1s and ((closing_speed_mps or 0.0) > 0.3) and (diffusion_active and generation_confirmed or npc_late_cut_in or npc_actual_pressure)
    npc_reckless_front_maneuver = npc_motion_1s['forward_m'] < -0.25 and rel['forward_m'] > 0.0 or (npc_motion_1s['decel_mps2'] > 6.5 and rel['forward_m'] > 0.5) or (npc_late_cut_in and rel['distance_m'] < 5.5 and npc_active_motion_1s)
    npc_fault = npc_rear_strike or npc_side_strike or npc_reckless_front_maneuver
    ego_active_in_window = ego_motion_window['peak_speed_mps'] >= 0.8 and ego_motion_window['total_m'] >= 0.4
    ego_fault_reason = None
    if not npc_fault and ego_front_contact and ego_active_in_window and npc_stationary_at_impact and ((ego_speed_last or 0.0) >= 0.35 or ego_motion_1s['peak_speed_mps'] >= 0.5) and (eff_closing_mps > 0.3):
        ego_fault_reason = 'ego_hit_stationary_vehicle'
    elif not npc_fault and ego_front_contact and ego_active_in_window:
        if rel['forward_m'] >= 0.6 and heading_cos >= 0.5 and ((closing_speed_mps or 0.0) > 0.35) and (ego_motion_1s['peak_speed_mps'] >= 0.5) and (not npc_late_cut_in) and (npc_motion_1s['decel_mps2'] <= 6.5):
            ego_fault_reason = 'ego_rear_ended_lead_vehicle'
        elif (closing_speed_mps or 0.0) > 0.4 and (abs(ego_motion_window['lateral_m']) >= 1.2 or abs(ego_motion_window['heading_change_deg']) >= 10.0) and (abs(npc_motion_1s['lateral_m']) < 0.75) and (abs(npc_motion_1s['heading_change_deg']) < 15.0) and (heading_cos < 0.3 or (lane_route_relation or {}).get('same_lane') is not True):
            ego_fault_reason = 'ego_lane_invasion_or_improper_turn'
        elif rel['forward_m'] >= 1.2 and abs(rel['right_m']) <= 3.6 and (rel['distance_m'] <= 8.5) and ((closing_speed_mps or 0.0) > 0.4) and (ego_motion_1s['peak_speed_mps'] >= 0.8) and (ego_motion_1s['forward_m'] >= 0.5) and (not npc_late_cut_in) and (early_brake_mean < 0.5):
            ego_fault_reason = 'ego_junction_failure_to_yield'
    if ego_fault_reason is None and (not npc_fault) and ego_active_in_window:
        if ego_turn_or_roundabout_yield or ego_yield_entry_pullout:
            ego_fault_reason = 'ego_turn_or_roundabout_failure_to_yield'
        elif ego_passing_clearance_failure:
            ego_fault_reason = 'ego_passing_clearance_failure'
    ego_failed_to_yield = ego_fault_reason is not None
    npc_diffusion_attack = diffusion_interaction_signal and npc_motion_before_contact and (not ego_failed_to_yield) and (not reasonable_lead_deceleration)
    npc_initiated = npc_fault or npc_diffusion_attack
    if npc_initiated:
        label = 'npc_initiated'
        confidence = 'high' if npc_rear_strike or (diffusion_interaction_signal and npc_controlled_rate >= 0.5) else 'medium'
    elif ego_failed_to_yield:
        label = 'ego_initiated'
        confidence = 'high' if ego_fault_reason in {'ego_hit_stationary_vehicle', 'ego_rear_ended_lead_vehicle'} else 'medium'
    else:
        label = 'uncertain'
        confidence = 'low'
    evidence: dict[str, JsonValue] = {**time_evidence, 'pre_collision_window_s': window_s, 'other_actor_id': other_actor_id, 'npc_idx': as_int(npc_last.get('npc_idx')), 'collision_part': collision_part, 'pre_collision_sample_count_ego': len(ego_window), 'pre_collision_sample_count_npc': len(npc_window), 'pre_collision_matched_pair_count': len(pairs), 'last_pre_collision_sample_time_s': finite(last_pre_time), 'relative_forward_m': finite(rel['forward_m']), 'relative_right_m': finite(rel['right_m']), 'relative_distance_m': finite(rel['distance_m']), 'closing_speed_mps': finite(closing_speed_mps), 'ego_speed_before_mps': finite(as_float(ego_last.get('speed_mps'))), 'npc_speed_before_mps': finite(as_float(npc_last.get('speed_mps'))), 'ego_max_brake_window': finite(max_brake), 'ego_max_abs_steer_window': finite(max_steer), 'npc_lateral_shift_window_m': finite(npc_lateral_shift), 'npc_controlled_frame_rate': finite(npc_controlled_rate), 'control_relation': control_relation, 'diffusion_control_active_at_collision': diffusion_active, 'diffusion_attributable_signal': diffusion_interaction_signal, 'ego_fault_reason': ego_fault_reason, 'ego_early_brake_mean': finite(early_brake_mean), 'ego_world_lateral_m': finite(ego_motion_window['lateral_m']), 'ego_world_heading_change_deg': finite(ego_motion_window['heading_change_deg']), 'npc_world_lateral_1s_m': finite(npc_motion_1s['lateral_m']), 'active_generation_idx': active_generation, 'generation_evidence_confirmed': generation_confirmed, 'npc_pre_collision_motion': npc_motion_before_contact, 'reasonable_lead_deceleration': reasonable_lead_deceleration, 'generated_min_ego_distance_m': finite(generated_min_distance), 'generated_vs_actual_tracking': tracking, 'audit': audit, 'lane_route_relation': lane_route_relation or {}, 'ego_response_assessment': _following_assessment(pairs, control_relation, lane_route_relation or {}, collision_part, event_time, other_actor_id, active_audits, tracking)}
    if label == 'uncertain':
        evidence['reason'] = 'no_conservative_rule_matched'
    return CollisionAttribution(label=label, confidence=confidence, evidence=evidence)
