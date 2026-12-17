MULTI-PERSON STICK FIGURES
Install the MultiStickFigureRenderer folder in ComfyUI/custom_nodes.
Install requirements.txt using ComfyUI's Python environment (Python 3.9–3.12 recommended).
Download the MediaPipe model from:
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
Save it as pose_landmarker_lite.task inside the node folder. Restart ComfyUI.
Load Multi_Stick_Figure_Workflow.json and select video. Requires VideoHelperSuite.
Default 5 simultaneous people, adjustable to 10. Test 72 frames first. Set cap 0 for full clip.
CPU pose detection and per-person face mesh; no diffusion. Original audio passed through VHS.
Limitations: visible people only; occlusions, crossings and small faces may cause missed detections or identity switches. No audio-driven lip sync. Batch memory scales with video length. Not tested on ThinkDiffusion.
