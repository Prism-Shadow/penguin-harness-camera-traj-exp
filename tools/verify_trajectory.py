"""Validate a trajectory file before handing it to Blender."""

import argparse
import json
import math
from pathlib import Path


def verify(path):
    data = json.loads(Path(path).read_text())
    ground = data.get("primary_output") == "fixed_ground"
    if ground:
        if (data.get("version") != 2 or data.get("coordinate_system") != "blender_z_up_camera_to_ground_quaternion_wxyz"
                or data.get("reference_frame") != "fixed_ground" or not isinstance(data.get("world"), dict)):
            raise ValueError("Invalid fixed-ground trajectory")
    elif data.get("coordinate_system")!="blender_z_up_camera_to_subject_root_quaternion_wxyz":
        raise ValueError("Unexpected coordinate system")
    fps = data["fps"]
    frames = data["frames"]
    if not isinstance(fps,(int,float)) or not math.isfinite(fps) or fps<=0 or len(frames)<2:
        raise ValueError("Missing frame rate or poses")
    for i,f in enumerate(frames):
        p,q = f["position"],f["quaternion"]
        if ground:
            w = data["world"]
            if data.get("unit") != w.get("unit") or len(w["camera_valid"]) != len(frames):
                raise ValueError("Ground coverage or unit mismatch")
            arrays = w["camera_positions"], w["camera_quaternions"]
            if (f["frame"] != i or not math.isclose(f["t"], i/fps, abs_tol=1e-6)
                    or f.get("observation") not in ("observed","interpolated","missing")
                    or (f["observation"] == "missing") != (p is None)
                    or w["camera_valid"][i] != (p is not None)
                    or p != (arrays[0][i] if arrays[0] is not None else None)
                    or q != (arrays[1][i] if arrays[1] is not None else None)):
                raise ValueError(f"Inconsistent ground pose at frame {i}")
            if p is None:
                continue
        if (f["frame"]!=i or not math.isclose(f["t"],i/fps,abs_tol=1e-6) or
                len(p)!=3 or len(q)!=4 or not all(math.isfinite(v) for v in (*p,*q)) or
                not math.isclose(sum(v*v for v in q),1,abs_tol=1e-4)):
            raise ValueError(f"Invalid pose at frame {i}")
    world = data.get("world")
    world_status = "unobservable"
    if world is not None:
        if (world["coordinate_system"] != "blender_z_up_camera_to_world_quaternion_wxyz"
                or world["unit"] not in ("m", "relative")):
            raise ValueError("Unexpected world coordinate system")
        arrays = [world[key] for key in ("camera_positions", "camera_quaternions", "subject_positions")]
        available = arrays[0] is not None
        if (arrays[1] is not None) != available or not available and arrays[2] is not None:
            raise ValueError("World camera and subject paths are inconsistent")
        world_status = "observable" if available else "unobservable"
        if world.get("status", world_status) != world_status:
            raise ValueError("World status contradicts the available paths")
        if available:
            anchor = world["frame0_anchor"]["frame"]
            if not isinstance(anchor, int) or not 0 <= anchor < len(frames):
                raise ValueError("Invalid world anchor frame")
            # Older metric payloads may include filled estimates in low-confidence frames.
            standing_experiment = "ground_registered" in world.get("diagnostics", {})
            partial = world["unit"] == "relative" or standing_experiment
            if len(arrays[0]) != len(frames) or len(arrays[1]) != len(frames):
                raise ValueError("Incomplete camera arrays")
            if any((p is None) != (q is None) for p,q in zip(arrays[0],arrays[1])):
                raise ValueError("World poses have mismatched gaps")
            if partial and [p is not None for p in arrays[0]] != world.get("camera_valid"):
                raise ValueError("Relative path does not match its coverage mask")
            if standing_experiment and (arrays[0][anchor] is None or sum(world["camera_valid"]) < 2):
                raise ValueError("No supported camera at the reference frame")
            for vectors, dimensions in zip(arrays, (3, 4, 3)):
                if vectors is None:
                    continue
                if len(vectors) != len(frames) or any(
                    v is None or len(v) != dimensions or not all(math.isfinite(x) for x in v)
                    or dimensions == 4 and not math.isclose(sum(x*x for x in v), 1, abs_tol=1e-4)
                    for v in vectors if v is not None or not partial
                ):
                    raise ValueError("Invalid world path")
            origin = world["frame0_anchor"].get("origin")
            if ground:
                anchor_position = arrays[0][anchor]
                if (origin != "camera_projection_on_fixed_floor" or anchor_position[2] <= 0
                        or world.get("ground_source") not in ("measured_rectangle","floor_lattice","parallax_and_verticals","pavement_vanishing_points")
                        or (world["unit"] == "m") != (world["scale_s"] is not None)):
                    raise ValueError("Invalid fixed ground anchor or scale")
                anchor_position = anchor_position[:2]
            elif origin == "ground_contact_pair":
                pair = world.get("metric_reference", {}).get("ground_contact_pair", {})
                points = pair.get("sole_points_m")
                support = pair.get("frames")
                source_first = frames[0].get("source_frame", 0)
                source_last = frames[-1].get("source_frame", len(frames)-1)
                source_anchor = frames[anchor].get("source_frame", anchor)
                if (world["unit"]!="m" or not isinstance(points,list) or len(points)!=2
                        or not all(isinstance(point,list) and len(point)==3
                                   and all(isinstance(value,(int,float)) and math.isfinite(value) for value in point)
                                   and abs(point[2])<=1e-5 for point in points)
                        or not isinstance(support,list) or len(support)!=2
                        or not all(isinstance(index,int) for index in support)
                        or not source_first<=support[0]<=source_anchor<=support[1]<=source_last
                        or math.dist(*points)<=1e-5):
                    raise ValueError("Invalid ground contact pair")
                if pair.get("mode") == "alternating":
                    intervals = pair.get("intervals")
                    if (not isinstance(intervals,list) or len(intervals)!=2
                            or not all(isinstance(span,list) and len(span)==2
                                       and all(isinstance(index,int) for index in span)
                                       for span in intervals)
                            or not support[0]==intervals[0][0]<=intervals[0][1]
                            <intervals[1][0]<=intervals[1][1]==support[1]
                            or source_anchor!=intervals[0][0]):
                        raise ValueError("Invalid alternating ground contacts")
                anchor_position = [sum(component)/2 for component in zip(*points,strict=True)]
            else:
                anchor_array = arrays[2] if origin == "subject_pelvis" else arrays[0]
                anchor_position = anchor_array[anchor] if anchor_array is not None else None
            if anchor_position is None or math.hypot(*anchor_position) > 1e-5:
                raise ValueError("World anchor is not at the origin")
        scale = world["scale_s"]
        if scale is not None and (not math.isfinite(scale) or scale <= 0 or arrays[0] is None):
            raise ValueError("Invalid world scale")
    d = data["diagnostics"]
    summary = {**d, "frames":len(frames), "fps":fps,"intrinsics":data["intrinsics"],
               "duration_s":len(frames)/fps, "world_status":world_status, "world_unit":world.get("unit") if world else None}
    if data.get("primary_output"):
        summary["primary_output"] = data["primary_output"]
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trajectory",type=Path)
    p.add_argument("--summary",type=Path)
    a = p.parse_args()
    result = json.dumps(verify(a.trajectory),ensure_ascii=False,allow_nan=False)+"\n"
    if a.summary:
        a.summary.write_text(result)
    print(result,end="")


if __name__=="__main__":
    main()
