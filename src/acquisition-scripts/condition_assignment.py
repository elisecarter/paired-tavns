import itertools
import json
import os
import random
import tempfile


SCWT_CONDITIONS = ("reinforcement_tavns", "priming_tavns", "sham")
SCWT_ORDERS = tuple(itertools.permutations(SCWT_CONDITIONS))
SCWT_ASSIGNMENTS_FILENAME = "scwt_condition_assignments.json"


def assign_scwt_order(data_dir, participant_id):
    participant_id = participant_id.strip()
    if not participant_id:
        raise ValueError("Participant ID cannot be empty.")

    os.makedirs(data_dir, exist_ok=True)
    assignments_path = os.path.join(data_dir, SCWT_ASSIGNMENTS_FILENAME)
    try:
        with open(assignments_path, encoding="utf-8") as assignments_file:
            registry = json.load(assignments_file)
    except FileNotFoundError:
        registry = {"assignments": {}}

    if not isinstance(registry, dict) or not isinstance(registry.get("assignments"), dict):
        raise ValueError(f"Invalid condition assignment registry: {assignments_path}")

    assignments = registry["assignments"]
    if participant_id in assignments:
        order = assignments[participant_id]
        if not isinstance(order, list) or tuple(order) not in SCWT_ORDERS:
            raise ValueError(f"Invalid saved Stroop condition order for participant {participant_id}.")
        return order

    counts = {order: 0 for order in SCWT_ORDERS}
    for saved_order in assignments.values():
        if not isinstance(saved_order, list) or tuple(saved_order) not in SCWT_ORDERS:
            raise ValueError(f"Invalid condition order in assignment registry: {assignments_path}")
        counts[tuple(saved_order)] += 1

    least_used_count = min(counts.values())
    available_orders = [order for order, count in counts.items() if count == least_used_count]
    assigned_order = list(random.choice(available_orders))
    assignments[participant_id] = assigned_order
    registry["assignments"] = assignments

    file_descriptor, temporary_path = tempfile.mkstemp(dir=data_dir, prefix=".scwt-condition-")
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as assignments_file:
            json.dump(registry, assignments_file, indent=2)
            assignments_file.write("\n")
        os.replace(temporary_path, assignments_path)
    except Exception:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise

    return assigned_order
