def validate_caption(frame_ids, description, available, approved_descriptions):
    if not frame_ids or not set(frame_ids).issubset(available):
        raise ValueError("Unknown frame")
    if description not in approved_descriptions:
        raise ValueError("Unreviewed description")
    return {"frame_ids": frame_ids, "description": description, "state": "hypothesis"}
