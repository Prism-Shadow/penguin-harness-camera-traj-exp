FROM python:3.11-slim
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_OPENCL_RUNTIME=disabled PYTHONDONTWRITEBYTECODE=1
WORKDIR /camera
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ground_solver.py fixed_floor.py pelvis_solver.py pose_crop.py background_motion.py ground_camera.py ground_fusion.py registered_subject.py world_motion.py floor_lattice.py body_view.py heading.py body_evidence.py inclination.py head_view.py human_heading.py subject_track.py stationary_root.py edge_pass.py scene_vertical.py verify_trajectory.py ./
COPY weights ./weights
ENTRYPOINT ["python", "/camera/ground_solver.py"]
