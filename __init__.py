import os
from contextlib import ExitStack
import numpy as np
import torch

class MultiStickFigureRenderer:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'images': ('IMAGE',), 'max_characters': ('INT', {'default': 5, 'min': 1, 'max': 10}), 'head_size': ('FLOAT', {'default': 1.3, 'min': .6, 'max': 2., 'step': .1}), 'expression_gain': ('FLOAT', {'default': 1.8, 'min': .5, 'max': 4., 'step': .1}), 'line_width': ('INT', {'default': 4, 'min': 1, 'max': 12}), 'smoothing': ('FLOAT', {'default': .35, 'min': 0., 'max': .9, 'step': .05})}}
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'render'
    CATEGORY = 'animation/stick figure'
    def render(self, images, max_characters, head_size, expression_gain, line_width, smoothing):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        from scipy.optimize import linear_sum_assignment
        model = os.path.join(os.path.dirname(__file__), 'pose_landmarker_lite.task')
        if not os.path.isfile(model):
            raise RuntimeError('Missing pose_landmarker_lite.task. See README.txt for model download.')
        n,h,w,c = images.shape
        output = torch.empty((n,h,w,3), dtype=torch.float32, device='cpu')
        tracks = {}
        next_id = 0
        def point(v): return tuple(np.rint(v).astype(int))
        def anchor(a): return np.mean(a[[11,12,23,24],:2],axis=0)
        opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.IMAGE, num_poses=max_characters, min_pose_detection_confidence=.4, min_pose_presence_confidence=.4)
        with ExitStack() as stack:
            pose = stack.enter_context(vision.PoseLandmarker.create_from_options(opts))
            face = None
            try:
                face_model = os.path.join(os.path.dirname(__file__), 'face_landmarker.task')
                face_opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=face_model), running_mode=vision.RunningMode.IMAGE, num_faces=1, min_face_detection_confidence=.4, min_face_presence_confidence=.4)
                face = stack.enter_context(vision.FaceLandmarker.create_from_options(face_opts))
                print('[Stick V2.1] Face Landmarker ready')
            except Exception as exc:
                print('[Stick V2.1] Face initialization failed; using body-only fallback:', str(exc)[:500])
            for i in range(n):
                rgb = np.ascontiguousarray((images[i].detach().cpu().numpy().clip(0,1)*255).astype(np.uint8))
                result = pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
                detections = [np.array([[v.x*w,v.y*h,v.visibility or 0] for v in person]) for person in result.pose_landmarks]
                ids = list(tracks)
                assigned = {}
                if ids and detections:
                    costs = np.array([[np.linalg.norm(anchor(tracks[k][0])-anchor(a)) for a in detections] for k in ids])
                    rows,cols = linear_sum_assignment(costs)
                    for r,j in zip(rows,cols):
                        if costs[r,j] < .20*np.hypot(w,h): assigned[j]=ids[r]
                for k in ids:
                    if k not in assigned.values():
                        a,b,miss = tracks[k]
                        if miss >= 4: del tracks[k]
                        else: tracks[k]=(a,b,miss+1)
                canvas = np.full((h,w,3),255,np.uint8)
                for j,a in enumerate(detections):
                    k=assigned.get(j)
                    if k is None:
                        k=next_id; next_id+=1
                    old=tracks.get(k)
                    if old is not None: a[:,:2]=smoothing*old[0][:,:2]+(1-smoothing)*a[:,:2]
                    # Crop around this pose's head, then detect its face independently.
                    center=a[0,:2]; span=max(16,np.linalg.norm(a[7,:2]-a[8,:2])*1.6,np.linalg.norm(a[11,:2]-a[12,:2])*.55)
                    x0=max(0,int(center[0]-span)); x1=min(w,int(center[0]+span)); y0=max(0,int(center[1]-span)); y1=min(h,int(center[1]+span))
                    b=None
                    if face is not None and a[0,2]>.35 and x1-x0>12 and y1-y0>12:
                        try:
                            crop = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[y0:y1,x0:x1]))
                            f = face.detect(crop)
                            if f.face_landmarks and len(f.face_landmarks[0]) >= 455:
                                candidate=np.array([[v.x*(x1-x0)+x0,v.y*(y1-y0)+y0] for v in f.face_landmarks[0]])
                                if np.isfinite(candidate).all() and np.linalg.norm(candidate[1]-center)<span*.65: b=candidate
                        except Exception as exc:
                            print('[Stick V2.1] Face detection failed; using body-only fallback:', str(exc)[:500])
                            face = None
                    if b is not None and old is not None and old[1] is not None: b=smoothing*old[1]+(1-smoothing)*b
                    tracks[k]=(a,b,0)
                    color = [(25,25,25),(35,85,160),(155,55,45),(35,125,85),(115,65,150)][k%5]
                    def line(x,y): cv2.line(canvas,point(x),point(y),color,line_width,cv2.LINE_AA)
                    def ellipse(center,axes,filled=False): cv2.ellipse(canvas,point(center),tuple(max(1,int(v)) for v in axes),0,0,360,(0,0,0),-1 if filled else max(1,line_width//2),cv2.LINE_AA)
                    if a is not None:
                        shoulder=(a[11,:2]+a[12,:2])/2; hip=(a[23,:2]+a[24,:2])/2
                        if min(a[11,2],a[12,2],a[23,2],a[24,2])>.35: line(shoulder,hip)
                        for root,mid,end,origin in [(11,13,15,shoulder),(12,14,16,shoulder),(23,25,27,hip),(24,26,28,hip)]:
                            if min(a[root,2],a[mid,2])>.35: line(origin,a[mid,:2])
                            if min(a[mid,2],a[end,2])>.35:
                                tip=a[mid,:2]+(a[end,:2]-a[mid,:2])*(1.12 if root in (11,12) else 1.)
                                line(a[mid,:2],tip)
                                if root in (11,12): cv2.circle(canvas,point(tip),max(2,line_width),color,-1,cv2.LINE_AA)
                    if b is not None or a is not None:
                        center=(b[10]+b[152])/2 if b is not None else a[0,:2]
                        base=np.linalg.norm(b[10]-b[152])*.55 if b is not None else np.linalg.norm(a[11,:2]-a[12,:2])*.35
                        r=float(np.clip(base*head_size,12,min(w,h)*.4))
                        if a is not None and min(a[11,2],a[12,2])>.35: line(shoulder,center)
                        jaw=0 if b is None else float(np.clip(np.linalg.norm(b[13]-b[14])/max(1,np.linalg.norm(b[234]-b[454]))*expression_gain,0,.5))
                        stretch=1+jaw*.35
                        axes=(max(1,int(r/stretch**.5)),max(1,int(r*stretch)))
                        cv2.ellipse(canvas,point(center),axes,0,0,360,(255,255,255),-1,cv2.LINE_AA)
                        cv2.ellipse(canvas,point(center),axes,0,0,360,color,line_width,cv2.LINE_AA)
                        for side,eye_ids in [(-1,(33,133,159,145,105)),(1,(362,263,386,374,334))]:
                            x,y=center+np.array([side*.36*r,-.15*r]); opening=.22; brow=.2; tilt=0
                            if b is not None:
                                l,q,u,d,brow_idx=eye_ids; ew=max(1,np.linalg.norm(b[l]-b[q])); opening=np.clip(np.linalg.norm(b[u]-b[d])/ew*expression_gain,.025,.65); brow=np.clip((b[u,1]-b[brow_idx,1])/ew*expression_gain,.05,.7); tilt=np.clip((b[brow_idx,1]-b[u,1])/ew,-.5,.5)
                            ey=max(1,r*opening*.85); ellipse((x,y),(.22*r,ey)); ellipse((x,y),(max(1,.065*r),max(1,min(ey*.65,.09*r))),True)
                            by=y-ey-r*(.08+brow*.22); line((x-.23*r,by+side*tilt*r*.18),(x+.23*r,by-side*tilt*r*.18))
                        mouth_open=.025; mouth_width=.27; smile=0
                        if b is not None:
                            fw=max(1,np.linalg.norm(b[234]-b[454])); mouth_open=np.clip(np.linalg.norm(b[13]-b[14])/fw*expression_gain,.015,.38); mouth_width=np.clip(np.linalg.norm(b[61]-b[291])/fw*.85,.16,.43); smile=np.clip(((b[13,1]+b[14,1])/2-(b[61,1]+b[291,1])/2)/fw*expression_gain,-.16,.16)
                        mx,my=center+np.array([0,.37*r]);
                        if mouth_open>.045:
                            ellipse((mx,my),(mouth_width*r,mouth_open*r),True)
                            if mouth_open>.12:
                                cv2.ellipse(canvas,point((mx,my-mouth_open*r*.45)),(max(1,int(mouth_width*r*.65)),max(1,int(mouth_open*r*.18))),0,0,360,(255,255,255),-1,cv2.LINE_AA)
                            if mouth_open>.24:
                                for side in (-1,1):
                                    for dy in (-.5,-.15):
                                        line(center+np.array([side*r*1.12,dy*r]),center+np.array([side*r*1.42,(dy-.15)*r]))
                        else:
                            pts=np.array([[mx+t*mouth_width*r,my+smile*r*(1-t*t)] for t in np.linspace(-1,1,17)],np.int32); cv2.polylines(canvas,[pts],False,(0,0,0),max(1,line_width//2),cv2.LINE_AA)
                output[i]=torch.from_numpy(canvas).float().div_(255)
        return (output,)

NODE_CLASS_MAPPINGS={"MultiStickFigureRenderer":MultiStickFigureRenderer}
NODE_DISPLAY_NAME_MAPPINGS={"MultiStickFigureRenderer":"Multi-Person Expressive Stick Figures V2.1"}
